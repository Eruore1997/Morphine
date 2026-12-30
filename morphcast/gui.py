"""Morphcast desktop app (PySide6).

A single window: source, model, look, output. No chat, no accounts, no APIs —
webcam in, transformed camera out (OBS sees a virtual camera).

    python -m morphcast            # opens this window

Everything heavy (model download, diffusion) happens in a worker thread; the
UI only shows frames and status. MORPHCAST_SELFTEST=1 runs headless offscreen
for CI: renders a few frames and saves a screenshot.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import __version__ as APP_VERSION
from .config import PipelineConfig, looks_table
from .capture import camera_devices, is_virtual_camera
from .engines import ENGINE_INFO, LightweightEngine, build_engine
from .characterswap import ReferenceCharacterSwap
from .faceswap import ReferenceFaceSwap
from .gpu_route import check_token, resolve
from .latency import LatencyMonitor
from .licensing import build_default_gate
from .output import build_output, vcam_status
from .segmentation import PersonMatte
from .stages import Frame

try:
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
    from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit,
        QMainWindow, QPlainTextEdit, QPushButton, QScrollArea, QSlider,
        QStatusBar, QVBoxLayout, QWidget,
    )

    QT_AVAILABLE = True
except ImportError:  # headless machines without Qt still get the CLI
    QT_AVAILABLE = False


# MainWindow must be definable even when Qt is missing (headless CI) —
# so the base class switches to a plain object in that case. Every Qt-based
# class uses one of these fallback bases, so importing this module without
# PySide6 never raises (run_gui prints the friendly message instead).
if QT_AVAILABLE:
    _WindowBase = QMainWindow
    _WorkerBase = QObject
    _LabelBase = QLabel
    _SignalBase = Signal
else:
    _WindowBase = object
    _WorkerBase = object
    _LabelBase = object

    class _SignalBase:                      # inert stand-in for Qt's Signal
        def __init__(self, *args, **kwargs) -> None:
            pass


# -- weights-on-disk status for the MODEL panel --------------------------
_DL_MOD = None   # cached scripts/download_models.py module

# Engines that run from EITHER of these weight bundles: GGUF for smaller
# GPUs, full fp16 for top quality. Ready (and auto-loaded on Start) as soon
# as ANY one bundle is completely on disk — the engine itself falls back to
# the cached GGUF when the fp16 repo is absent (see lucy_edit.load).
WEIGHT_ALTERNATIVES: dict[str, tuple[tuple[str, ...], ...]] = {
    "lucy-edit": (("lucy",), ("lucy-gguf",)),
}


def _dl_module():
    """scripts/download_models.py imported once, for weight status checks."""
    global _DL_MOD
    if _DL_MOD is None:
        import importlib.util

        script = Path(__file__).resolve().parent.parent / "scripts" / "download_models.py"
        if not script.exists():
            return None
        try:
            spec = importlib.util.spec_from_file_location("morphcast_download_models", script)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001 — status is a nicety, never a blocker
            return None
        _DL_MOD = mod
    return _DL_MOD


def _key_states(mod, keys) -> tuple[list[str], list[str]]:
    """Per-weight 'key STATE size' parts; ([], []) when the probe itself fails."""
    parts, missing = [], []
    for key in keys:
        entry = mod.ENTRIES[key]
        try:
            st = mod.repo_state(entry.repo, entry.patterns(None), None)
        except Exception:  # noqa: BLE001
            return [], []
        gb = f" {st['gb']:.1f} GB" if st.get("gb") else ""
        parts.append(f"{key} {st['state']}{gb}")
        if st["state"] in ("MISSING", "EMPTY", "PARTIAL"):
            missing.append(key)
    return parts, missing


def weights_hint(engine_id: str) -> str:
    """One line per needed weight: FOUND / PARTIAL / MISSING + on-disk size.

    This is how "nothing loads" becomes visible BEFORE the Load model click:
    a fresh install shows 'sd-turbo MISSING' right in the MODEL panel, with
    the exact command that fixes it.
    """
    mod = _dl_module()
    if mod is None:
        return ""
    keys = mod.ENGINE_TO_KEYS.get(engine_id)
    if keys is None:
        return ""
    if not keys:
        return "Weights: none needed (runs on CPU)"
    groups = WEIGHT_ALTERNATIVES.get(engine_id)
    if groups is None:
        parts, missing = _key_states(mod, keys)
        if not parts:
            return ""
        line = "Weights: " + "  ·  ".join(parts)
        if missing:
            line += "\nMissing → re-run setup.bat (resumable), then press Load model."
        return line
    # either-bundle engines (lucy-edit): GGUF or fp16 both count
    lines, any_ready = [], False
    for group in groups:
        parts, missing = _key_states(mod, list(group))
        if not parts:
            return ""
        if missing:
            lines.append("Weights: " + "  ·  ".join(parts))
        else:
            any_ready = True
            lines.append("Weights: " + "  ·  ".join(parts) + "   ← enough on its own")
    line = "\n".join(lines)
    if not any_ready:
        line += ("\nEither bundle works (GGUF for smaller GPUs, fp16 for top "
                 "quality) — run setup.bat to fetch one, then press Load model.")
    return line


_CUDA_NOTE: str | None = None


def cuda_note() -> str:
    """One honest line about this machine's ability to run heavy engines.

    "Models don't fire" usually means CPU-only torch (or no torch at all):
    every heavy engine needs CUDA. Cached — importing torch is slow.
    """
    global _CUDA_NOTE
    if _CUDA_NOTE is None:
        try:
            import torch

            _CUDA_NOTE = ("CUDA: available — GPU engines can load" if torch.cuda.is_available()
                          else "CUDA: NOT available (CPU-only torch) — heavy engines cannot load; "
                               "setup.bat installs the CUDA build of torch")
        except Exception:  # noqa: BLE001
            _CUDA_NOTE = "torch: not installed — heavy engines cannot load until setup.bat runs"
    return _CUDA_NOTE


STYLESHEET = """
QMainWindow, QWidget { background: #14161a; color: #e8e8ea; font-size: 13px; }
QComboBox, QPlainTextEdit {
  background: #1d2025; border: 1px solid #2a2e35; border-radius: 6px;
  padding: 5px 8px; color: #e8e8ea;
}
QComboBox QAbstractItemView { background: #1d2025; selection-background-color: #2b5fd9; }
QPushButton {
  background: #2b5fd9; color: white; border: none; border-radius: 6px;
  padding: 7px 14px; font-weight: 600;
}
QPushButton:hover { background: #3a6ce6; }
QPushButton:disabled { background: #2a2e35; color: #8a8f99; }
QPushButton#stop { background: #3a3f47; }
QPushButton#stop:hover { background: #454b54; }
QLabel#info { color: #9aa0ab; font-size: 11.5px; }
QLabel#section { color: #9aa0ab; font-size: 10.5px; font-weight: 700; letter-spacing: 1px; }
QLabel#preview { background: #000; border: 1px solid #2a2e35; border-radius: 8px; }
QStatusBar { background: #101216; color: #9aa0ab; }
QSlider::groove:horizontal { height: 4px; background: #2a2e35; border-radius: 2px; }
QSlider::handle:horizontal { width: 14px; height: 14px; margin: -6px 0; background: #e8e8ea; border-radius: 7px; }
QCheckBox { spacing: 7px; }
QScrollArea { background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: #14161a; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #3a3f47; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


class PreviewLabel(_LabelBase):
    """Video preview; double-click toggles fullscreen."""

    def __init__(self) -> None:
        super().__init__("press Start")
        self.setObjectName("preview")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(360, 240)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        window = self.window()
        if window.isFullScreen():
            window.showNormal()
        else:
            window.showFullScreen()
        super().mouseDoubleClickEvent(event)


class PreviewWindow(_WindowBase):
    """Pop-out preview: floats above other apps, drives the virtual camera.

    The video here is exactly what Zoom / OBS / Discord receive when the
    virtual camera is on — same frames, same transforms.
    """

    virtualcamRequested = _SignalBase(bool)   # True = start, False = stop
    closed = _SignalBase()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Morphcast — pop-out preview")
        self.resize(720, 480)
        self._last_frame = None

        self.video = PreviewLabel()
        self.video.setText("waiting for frames…")

        hint = QLabel("double-click: fullscreen · with the virtual camera on, "
                      "this frame is what Zoom / Discord / Teams see")
        hint.setObjectName("info")
        hint.setWordWrap(True)
        self.vcam_btn = QPushButton("Start virtual camera")
        self.vcam_btn.setObjectName("stop")
        self.vcam_btn.clicked.connect(lambda: self.virtualcamRequested.emit(
            self.vcam_btn.text().startswith("Start")))
        self.top_box = QCheckBox("Always on top")
        self.top_box.toggled.connect(self._set_on_top)

        controls = QWidget()
        row = QHBoxLayout(controls)
        row.setContentsMargins(10, 6, 10, 6)
        row.addWidget(self.vcam_btn)
        row.addWidget(self.top_box)
        row.addWidget(hint, stretch=1)

        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.video, stretch=1)
        lay.addWidget(controls)
        container = QWidget()
        container.setLayout(lay)
        self.setCentralWidget(container)

    def update_frame(self, image: np.ndarray) -> None:
        self._last_frame = image
        rgb = np.ascontiguousarray(image[..., ::-1])
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self.video.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def set_vcam_active(self, active: bool) -> None:
        self.vcam_btn.setText("Stop virtual camera" if active else "Start virtual camera")
        self.vcam_btn.setObjectName("" if active else "stop")
        self.vcam_btn.style().unpolish(self.vcam_btn)
        self.vcam_btn.style().polish(self.vcam_btn)

    def _set_on_top(self, on: bool) -> None:
        self.setWindowFlag(Qt.WindowStaysOnTopHint, on)
        self.show()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_frame is not None:
            self.update_frame(self._last_frame)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.closed.emit()
        super().closeEvent(event)


class Worker(_WorkerBase):
    frameReady = _SignalBase(object)          # np.ndarray (BGR) — transformed OUTPUT
    rawFrameReady = _SignalBase(object)       # np.ndarray (BGR) — raw CAMERA input
    sourceError = _SignalBase(str)            # source died → big visible error, never silent
    statsChanged = _SignalBase(str)
    latencyChanged = _SignalBase(str)         # one-line latency calculator summary
    micStatsChanged = _SignalBase(str)
    statusChanged = _SignalBase(str)
    loadRequested = _SignalBase(str, str, bool, str)   # engine_id, quantization, low_vram, model_id
    loadFinished = _SignalBase()
    lookChanged = _SignalBase(str)                     # look id or free instruction text
    strengthChanged = _SignalBase(int)
    startRequested = _SignalBase(str)                  # source id: "synthetic" or "cam:0"
    stopRequested = _SignalBase()
    outputChanged = _SignalBase(str)                   # preview | virtualcam | mjpeg
    referenceChanged = _SignalBase(str)                # path to reference image ("" clears)
    lipSyncChanged = _SignalBase(bool)                 # lip-sync guard on/off
    micChanged = _SignalBase(str)                      # mic selector: "off" | "default" | device index
    sourceRequested = _SignalBase(str)                 # source id — switches LIVE while running
    faceSwapChanged = _SignalBase(bool)                # reference-photo face swap on/off
    cloudChecked = _SignalBase(str)                    # CLOUD GPU Check-button answer
    cloudProbeDone = _SignalBase()                     # re-enable the Check button

    def __init__(self, cfg: PipelineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.running = False
        self.engine = None
        self.matte = PersonMatte(cfg.engine.width, cfg.engine.height)
        self.output = None
        self._timestamps = 0
        self._last = time.perf_counter()
        self._frames = 0
        self._fps = 0.0
        self._timer = None
        self._frames_iter = None
        self.monitor = LatencyMonitor()   # latency calculator (camera/audio/e2e)
        self._report_path = ""            # one-shot CSV save request from the UI
        self.current_look = "original"
        self.current_strength = 55
        self._vcam_announced = ""    # virtual camera name, announced once live
        self.guard = None
        self.lipsync_enabled = cfg.lip_sync
        self.reference_path = ""
        self.audio = None                 # AudioLipSync (mic of the user's choice)
        self._pending_frame = None        # first frame of a live source swap
        self._source_label = "synthetic"  # human label of the active source (error messages)
        self._matte_warned = False
        self._matte_mode = ""             # "" | "passthrough" | "mediapipe" — announced once
        self.faceswap = ReferenceFaceSwap(cfg.engine.width, cfg.engine.height)
        self.faceswap_enabled = True
        self._swap_announced = False           # "face swap LIVE" fires once
        self._swap_waiting_announced = False   # "look at the camera" fires once per gap
        self._swap_warned = False
        self._no_ref_hinted = False            # one-time "pick a reference" tip
        self.charswap = ReferenceCharacterSwap()
        self._outfit_announced = False          # "outfit swap LIVE" fires once
        self._outfit_waiting_announced = False  # "step back" fires once per gap
        self._outfit_warned = False
        if cfg.lip_sync:
            from .lipsync import LipSyncGuard

            self.guard = LipSyncGuard(cfg.engine.width, cfg.engine.height,
                                      preserve_eyes=cfg.preserve_eyes, enabled=True)

    # -- slots (run in the worker thread) -----------------------------
    def _camera_label(self, source_id: str) -> str:
        """'camera 1 (Logitech C270)' — names come from DirectShow, no probing."""
        if source_id == "synthetic" or ":" not in source_id:
            return "synthetic demo"
        try:
            index = int(source_id.split(":")[1])
        except ValueError:
            return source_id
        try:
            from .capture import dshow_camera_names

            names = dshow_camera_names()
            name = names[index] if 0 <= index < len(names) else ""
        except Exception:  # noqa: BLE001 — a label must never break the loop
            name = ""
        return f"camera {index}" + (f" ({name})" if name else "")

    def on_start(self, source_id: str) -> None:
        if self.running:
            return
        self.running = True
        self._source_label = self._camera_label(source_id)
        self._matte_warned = False
        self._source = self._make_source(source_id)
        self._frames_iter = self._source.frames()
        if self.engine is None:
            self.engine = LightweightEngine(self.cfg.engine.width, self.cfg.engine.height)
            self.statusChanged.emit("baseline engine (no GPU)")
        self.output = None
        if self.cfg.output.target == "virtualcam":
            self.output = build_output("virtualcam", {"virtualcam_device": self.cfg.output.virtualcam_device,
                                                      "fps": self.cfg.output.fps})
        self.statusChanged.emit("running")
        if not self.reference_path and not self._no_ref_hinted:
            # the single most common "no swap" report (v1.9.1 field report):
            # Start with no reference photo and the default look shows the
            # raw camera on purpose — say once what makes the swap visible
            self._no_ref_hinted = True
            self.statusChanged.emit(
                "tip: pick a REFERENCE photo — the CPU swaps put that "
                "character's FACE and OUTFIT on you instantly, no model "
                "needed; the LOOK presets restyle everything else")
        self._timer = QTimer()
        self._timer.timeout.connect(self._tick)
        self._timer.start(max(16, int(1000 / self.cfg.engine.fps)))

    def on_source_change(self, source_id: str) -> None:
        """Swap the frame source LIVE — picking a camera takes effect at once.

        The new source must deliver one frame before the old one is dropped:
        a camera held by another app (or a broken index) keeps the previous
        feed running instead of killing the loop with a StopIteration.
        """
        if not self.running:
            return                        # Start already reads the combo
        try:
            source = self._make_source(source_id)
            frames = source.frames()
            first = next(frames)          # opens the webcam / pulls one frame
        except StopIteration:
            msg = (f"{self._camera_label(source_id)} did not deliver frames — keeping the "
                   "previous source (is another app using it?)")
            self.statusChanged.emit(msg)
            self.sourceError.emit(msg)
            return
        except Exception as exc:  # noqa: BLE001
            msg = f"could not open {self._camera_label(source_id)}: {exc}"
            self.statusChanged.emit(msg)
            self.sourceError.emit(msg)
            return
        old = getattr(self, "_source", None)
        self._source, self._frames_iter = source, frames
        self._pending_frame = first
        if old is not None and hasattr(old, "close"):
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass
        label = source_id if source_id == "synthetic" else f"camera {source_id.split(':')[1]}"
        self.statusChanged.emit(f"source switched: {label}")

    def on_stop(self) -> None:
        self.running = False
        self._vcam_announced = ""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        if self.output is not None:
            self.output.close()
            self.output = None
        self.statusChanged.emit("stopped")

    def on_load(self, engine_id: str, quantization: str, low_vram: bool, model_id: str) -> None:
        try:
            cfg = self.cfg.engine
            cfg.engine = engine_id
            cfg.quantization = quantization
            cfg.low_vram = low_vram
            cfg.model_id = model_id
            # where does the transform run? auto probes both machines and picks
            # the stronger GPU; the cloud box wraps the SAME engine id — only
            # the transport changes (frames over the wire instead of CUDA calls)
            decision = resolve(self.cfg)
            if decision.probed:
                self.statusChanged.emit(decision.reason)
            if decision.target == "cloud":
                from dataclasses import asdict

                from .engines.remote import RemoteEngine

                self.statusChanged.emit(
                    f"loading {ENGINE_INFO[engine_id].label} on the cloud GPU box…")
                engine = RemoteEngine(
                    endpoint=self.cfg.cloud.endpoint, token=self.cfg.cloud.token,
                    worker_engine=engine_id,
                    engine_params={k: v for k, v in asdict(cfg).items() if k != "engine"},
                    width=cfg.width, height=cfg.height,
                    timeout_s=self.cfg.cloud.timeout_s,
                    load_timeout_s=self.cfg.cloud.load_timeout_s,
                    jpeg_quality=self.cfg.cloud.jpeg_quality)
                engine.on_status = self.statusChanged.emit
                engine.load()
            else:
                self.statusChanged.emit(f"loading {ENGINE_INFO[engine_id].label}…")
                engine = build_engine(engine_id, cfg)
                engine.on_status = self.statusChanged.emit
                engine.load()
            if self.reference_path and getattr(engine, "supports_reference", False):
                from .reference import load_reference

                ref = load_reference(self.reference_path, cfg.width, cfg.height)
                if ref is not None:
                    engine.set_reference(ref)
            self.engine = engine  # old engine is dropped and garbage-collected
            where = "cloud GPU box" if decision.target == "cloud" else "this computer"
            self.statusChanged.emit(f"{ENGINE_INFO[engine_id].label} loaded ({where})")
        except Exception as exc:  # noqa: BLE001
            hint = ("" if self.reference_path else
                    " — meanwhile the CPU face swap works without any model: "
                    "pick a REFERENCE photo")
            self.statusChanged.emit(f"load failed: {exc}{hint}")
        finally:
            self.loadFinished.emit()

    def on_look(self, look: str) -> None:
        self.current_look = look

    def on_strength(self, value: int) -> None:
        self.current_strength = value

    def on_output(self, target: str) -> None:
        """Switch output target; takes effect immediately, even mid-run."""
        self.cfg.output.target = target
        if self.output is not None:
            try:
                self.output.close()
            except Exception:  # noqa: BLE001
                pass
            self.output = None

    def on_reference(self, path: str) -> None:
        self.reference_path = path
        engine = self.engine
        if not path:
            if engine is not None and getattr(engine, "supports_reference", False):
                engine.set_reference(None)
            self.faceswap.clear_reference()
            self.charswap.clear_reference()
            self._swap_announced = False
            self._swap_waiting_announced = False
            self._outfit_announced = False
            self._outfit_waiting_announced = False
            self.statusChanged.emit("reference cleared — face + outfit swap off, presets restored")
            return
        from .reference import load_reference

        ref = load_reference(path, self.cfg.engine.width, self.cfg.engine.height)
        if ref is None:
            self.statusChanged.emit(f"could not read reference image: {path}")
            return
        face_found = False
        outfit_found = False
        if self.faceswap_enabled:
            face_found = self.faceswap.set_reference(ref)
            # the character swap: the photo person's OUTFIT warped onto your
            # body (pose-tracked, CPU) — the half the face swap never covered
            outfit_found = self.charswap.set_reference(ref)
        if engine is not None and getattr(engine, "supports_reference", False):
            engine.set_reference(ref)
        self._outfit_announced = False
        self._outfit_waiting_announced = False
        if engine is None:
            # engine not created yet (Start builds the baseline) — say so
            # instead of swallowing the pick silently
            self.statusChanged.emit(
                "reference saved — face + outfit swap + recolour activate "
                "when the pipeline starts")
            return
        pieces = []
        if face_found:
            pieces.append("face swap ON")
        if outfit_found:
            pieces.append("outfit swap ON — CPU character swap: you wear the "
                          "photo's clothes, pose-tracked")
        if pieces:
            extra = " + palette recolour" if getattr(engine, "name", "") == "lightweight" else ""
            self.statusChanged.emit(f"reference active — {' + '.join(pieces)}{extra}")
        elif not self.faceswap_enabled:
            self.statusChanged.emit("reference active — recolour only (face + outfit swap are ticked off)")
        elif not self.faceswap.available or not self.charswap.available:
            self.statusChanged.emit(
                "reference active — recolour only. Face/outfit swap needs "
                "mediapipe: pip install mediapipe (setup.bat does it)")
        else:
            self.statusChanged.emit(
                "reference active — recolour only: no usable face or body in "
                "the photo. Face swap needs a clear, frontal face; outfit swap "
                "needs the person's shoulders AND hips visible")

    def on_faceswap(self, enabled: bool) -> None:
        """The checkbox drives BOTH reference swaps (face + outfit)."""
        self.faceswap_enabled = enabled
        if not enabled:
            self.faceswap.clear_reference()
            self.charswap.clear_reference()
            self._swap_announced = False
            self._outfit_announced = False
            self._outfit_waiting_announced = False
            self.statusChanged.emit("reference swap off — presets + recolour only")
        elif self.reference_path:
            # re-arm with the path the user already picked
            self.on_reference(self.reference_path)

    def on_lipsync(self, enabled: bool) -> None:
        self.lipsync_enabled = enabled
        if self.guard is not None:
            self.guard.enabled = enabled
            self.guard.strength = 1.0
        self.statusChanged.emit("lip-sync guard ON" if enabled else "lip-sync guard OFF")

    def on_mic_changed(self, selector: str) -> None:
        """Switch the lip-sync audio input to any mic the user picks."""
        from .lipsync import AudioLipSync

        if self.audio is not None:
            self.audio.stop()
            self.audio = None
            self.micStatsChanged.emit("")
        if selector == "off":
            self.statusChanged.emit("mic off — camera-based guard only")
            return
        mic_selector = None if selector == "default" else int(selector)
        try:
            self.audio = AudioLipSync(selector=mic_selector).start()
        except RuntimeError as exc:
            self.audio = None
            self.micStatsChanged.emit("mic unavailable — see console")
            self.statusChanged.emit(f"mic error: {exc}")
            return
        self.statusChanged.emit(f"mic: {self.audio.label}")

    def _make_source(self, source_id: str):
        if source_id == "synthetic":
            from .capture import SyntheticSource

            return SyntheticSource(self.cfg.engine.width, self.cfg.engine.height, self.cfg.engine.fps)
        from .capture import WebcamSource

        index = int(source_id.split(":")[1])
        return WebcamSource(index, self.cfg.engine.width, self.cfg.engine.height, self.cfg.engine.fps)

    # -- frame loop -------------------------------------------------------
    def _tick(self) -> None:
        if not self.running:
            return
        monitor = self.monitor
        monitor.start_frame()
        t_grab = time.perf_counter()
        try:
            if self._pending_frame is not None:
                frame, self._pending_frame = self._pending_frame, None
            else:
                frame = next(self._frames_iter)
        except (StopIteration, Exception) as exc:  # noqa: BLE001
            self.running = False
            if self._timer is not None:
                self._timer.stop()
            if isinstance(exc, StopIteration):
                reason = (f"{self._source_label} delivered no frames — the device is "
                          "busy or unavailable")
            else:
                reason = f"{self._source_label}: {str(exc) or exc.__class__.__name__}"
            # make it IMPOSSIBLE to miss: big text on the video panel, not just
            # the status bar. No silent fall-back to the synthetic demo.
            self.sourceError.emit(reason)
            self.statusChanged.emit(f"source stopped — {reason}")
            return
        capture_ms = (time.perf_counter() - t_grab) * 1000.0
        ts = frame.meta.get("ts")
        monitor.note_camera_input(capture_ms,
                                  (time.time() - ts) * 1000.0 if ts else None)
        # raw camera feed — shown side-by-side with the output so the user
        # always sees what the camera sees, whatever the transform does
        self.rawFrameReady.emit(frame.image)
        if self.audio is not None:
            monitor.note_audio_input(age_ms=self.audio.audio_age_ms,
                                     buffer_ms=self.audio.buffered_ms)

        with monitor.stage("matte"):
            if frame.matte is None:
                try:
                    frame = self.matte(frame, self._timestamps)
                except Exception as exc:  # noqa: BLE001
                    # the person matte must never kill the frame loop —
                    # pass the frame through with a full matte (guard no-ops)
                    if not getattr(self, "_matte_warned", False):
                        self._matte_warned = True
                        self.statusChanged.emit(
                            f"matte unavailable, frames pass through: {exc}")
                    frame.matte = np.ones(frame.image.shape[:2], np.float32)
            self._timestamps += 33

        # say ONCE which matte mode the user is in: passthrough (no
        # segmentation model → clean camera, background swap off) vs real
        # segmentation (scenes/background swap active). This is why the
        # display may look 'just the camera' — never a mystery again.
        mode = frame.meta.get("matte_source", "")
        if mode and mode != self._matte_mode:
            self._matte_mode = mode
            if mode == "passthrough":
                self.statusChanged.emit(
                    "no segmentation model yet — background/scene swap off; "
                    "the camera passes through clean. Face + outfit swap are "
                    "NOT affected: pick a REFERENCE photo and both run on "
                    "CPU. The 0.25 MB segmentation file auto-fetches from "
                    "mirrors (Google host → Hugging Face → hf-mirror.com), "
                    "or setup.bat installs it")
            else:
                self.statusChanged.emit(
                    "person segmentation active — background swap enabled")

        engine = self.engine
        swap_applied = False
        if self.faceswap_enabled and self.faceswap.has_reference:
            # the literal "make me look like THIS": the reference photo's
            # face replaces yours, before the look engine grades the frame
            with monitor.stage("faceswap"):
                try:
                    # the checkbox is the on/off switch; the slider keeps its
                    # look-strength meaning (55% default → strong, 100% → full)
                    s = 0.55 + 0.45 * (self.current_strength / 100.0)
                    swapped = self.faceswap.swap(frame.image, s)
                except Exception as exc:  # noqa: BLE001 — never kill the loop
                    if not self._swap_warned:
                        self._swap_warned = True
                        self.statusChanged.emit(f"face swap error: {exc}")
                    swapped = None
            if swapped is not None:
                frame = Frame(image=swapped, matte=frame.matte,
                              meta={**frame.meta, "faceswap": True})
                swap_applied = True
                if not self._swap_announced:
                    self._swap_announced = True
                    self._swap_waiting_announced = False
                    self.statusChanged.emit("face swap LIVE — you are wearing the reference face")
            elif not self._swap_waiting_announced:
                self._swap_waiting_announced = True
                self.statusChanged.emit("face swap waiting — look straight at the camera")

        if self.faceswap_enabled and self.charswap.has_reference:
            # the character swap: the reference outfit warped onto your body,
            # pose-tracked — this is the end-goal path the face swap started
            with monitor.stage("outfit"):
                try:
                    s = 0.55 + 0.45 * (self.current_strength / 100.0)
                    dressed = self.charswap.swap(frame.image, frame.matte, s)
                except Exception as exc:  # noqa: BLE001 — never kill the loop
                    if not self._outfit_warned:
                        self._outfit_warned = True
                        self.statusChanged.emit(f"outfit swap error: {exc}")
                    dressed = None
            if dressed is not None:
                frame = Frame(image=dressed, matte=frame.matte,
                              meta={**frame.meta, "outfitswap": True})
                if not self._outfit_announced:
                    self._outfit_announced = True
                    self._outfit_waiting_announced = False
                    self.statusChanged.emit(
                        "outfit swap LIVE — you are wearing the reference "
                        "outfit (CPU character swap, pose-tracked)")
            elif not self._outfit_waiting_announced:
                self._outfit_waiting_announced = True
                self.statusChanged.emit(
                    "outfit swap waiting — step back so your shoulders AND "
                    "hips are in frame")

        if engine is not None:
            try:
                with monitor.stage("transform"):
                    out = engine.transform(frame, self.current_look, self.current_strength / 100.0)
            except Exception as exc:  # noqa: BLE001
                self.statusChanged.emit(f"engine error: {exc}")
                out = frame
        else:
            out = frame

        if self.guard is not None and self.guard.enabled and not swap_applied:
            # the guard pastes YOUR lips/eyes back into the frame — that would
            # fight a fresh face swap, so it pauses while the swap is applied
            with monitor.stage("lip-guard"):
                out = self.guard.process(out, frame)

        if self.audio is not None and self.audio.capturing:
            state = self.audio.poll()
            if state is not None:
                out.meta["mouth_state"] = state

        if self.output is not None:
            with monitor.stage("output"):
                try:
                    self.output.write(out)
                    name = getattr(self.output, "camera_name", "")
                    if name and name != self._vcam_announced:
                        self._vcam_announced = name
                        self.statusChanged.emit(f"virtual camera live: {name}")
                except Exception as exc:  # noqa: BLE001
                    # failed adapter (e.g. pyvirtualcam missing) must not kill the frame loop
                    try:
                        self.output.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self.output = None
                    self.statusChanged.emit(f"output stopped: {exc}")
        self.frameReady.emit(out.image)

        self._frames += 1
        monitor.finish_frame()

        # one-shot latency report save (requested from the UI thread)
        if self._report_path:
            path, self._report_path = self._report_path, ""
            try:
                rows = monitor.write_csv(path)
                self.statusChanged.emit(f"latency report saved: {path} ({rows} frames)")
            except Exception as exc:  # noqa: BLE001
                self.statusChanged.emit(f"could not save latency report: {exc}")
        now = time.perf_counter()
        if now - self._last >= 1.0:
            self._fps = self._frames / (now - self._last)
            self._frames = 0
            self._last = now
            self.statsChanged.emit(f"{self._fps:.0f} fps · {out.width}×{out.height}")
            self.latencyChanged.emit(monitor.summary_line())
            if self.audio is not None and self.audio.capturing:
                state = self.audio.poll()
                if state is not None:
                    flag = "speaking" if state.speaking else "silent"
                    self.micStatsChanged.emit(
                        f"mic · {state.openness * 100:.0f}% open · {flag} ({state.viseme})"
                    )


class MainWindow(_WindowBase):  # noqa: F821 — _WindowBase is QMainWindow when Qt exists
    def __init__(self, cfg: PipelineConfig, initial_look: str = "original", selftest: bool = False,
                 gate=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.selftest = selftest
        self.setWindowTitle(f"Morphcast v{APP_VERSION}")
        self.setMinimumSize(900, 560)
        self.resize(1240, 780)
        self._last_frame = None   # last rendered frame, repainted on resize
        self._last_input = None   # last raw camera frame, repainted on resize
        self.preview_win = None   # pop-out preview window (PreviewWindow)

        # license gate — the whole app locks when no live license is present
        self.gate = gate if gate is not None else build_default_gate()
        self._license_status = self.gate.evaluate()

        self.thread = QThread()
        self.worker = Worker(cfg)
        self.worker.moveToThread(self.thread)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)

        # -- left column -----------------------------------------------
        left = QVBoxLayout()
        left.setSpacing(10)

        def section(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setObjectName("section")
            return lbl

        left.addWidget(section("SOURCE"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("Synthetic demo (no camera)", "synthetic")
        try:
            devices = camera_devices()
        except Exception:  # noqa: BLE001 — camera listing must never block the window
            devices = []
        for index, name in devices:
            self.source_combo.addItem(f"{index}: {name}", f"cam:{index}")
        if not devices:
            # nothing detected (or no way to check) — keep the classic
            # indices so a working camera can still be selected by hand
            for index in range(4):
                self.source_combo.addItem(f"Webcam {index} (not detected)", f"cam:{index}")
        left.addWidget(self.source_combo)
        if devices:
            print("[morphcast] cameras on this machine: "
                  + "  ·  ".join(f"{i}: {n}" for i, n in devices), flush=True)
        if not selftest and self.source_combo.count() > 1:
            # the app's point is webcam in → transformed out. Preselect the
            # configured camera — unless it is one of the virtual devices
            # (NDI / LiveSwap / OBS / …) whose drivers also break DirectShow —
            # else the first HARDWARE camera (Logitech, Integrated, …).
            # Only CI selftests stay on Synthetic. If the preselected camera
            # then fails, the user sees the NO CAMERA FRAMES panel — the
            # synthetic demo is never silently chosen for them.
            prefer = self.source_combo.findData(f"cam:{self.cfg.camera_index}")
            if prefer > 0 and not is_virtual_camera(self.source_combo.itemText(prefer)):
                self.source_combo.setCurrentIndex(prefer)
            else:
                physical = next((i for i in range(1, self.source_combo.count())
                                 if not is_virtual_camera(self.source_combo.itemText(i))), None)
                self.source_combo.setCurrentIndex(physical if physical is not None else 1)

        left.addWidget(section("MODEL"))
        self.model_combo = QComboBox()
        for engine_id, info in ENGINE_INFO.items():
            self.model_combo.addItem(info.label, engine_id)
        left.addWidget(self.model_combo)
        self.info_label = QLabel()
        self.info_label.setObjectName("info")
        self.info_label.setWordWrap(True)
        left.addWidget(self.info_label)

        self.low_vram_box = QCheckBox("Low VRAM mode (CPU offload)")
        left.addWidget(self.low_vram_box)
        self.quant_combo = QComboBox()
        for q, label in (("none", "No quantization (bf16)"), ("fp8", "FP8 (torchao, Ada/Hopper)"),
                         ("gguf", "GGUF (pre-quantised DiT file)")):
            self.quant_combo.addItem(label, q)
        left.addWidget(self.quant_combo)

        self.load_btn = QPushButton("Load model")
        left.addWidget(self.load_btn)

        left.addWidget(section("CLOUD GPU"))
        self.compute_combo = QComboBox()
        for mode, label in (("auto", "Auto — pick the stronger GPU"),
                            ("local", "This computer"),
                            ("cloud", "Cloud GPU box")):
            self.compute_combo.addItem(label, mode)
        self.compute_combo.setCurrentIndex({"auto": 0, "local": 1, "cloud": 2}.get(cfg.cloud.compute, 0))
        left.addWidget(self.compute_combo)
        self.cloud_endpoint = QLineEdit()
        self.cloud_endpoint.setPlaceholderText("cloud box URL — http://gpu-box-ip:8090")
        if cfg.cloud.endpoint:
            self.cloud_endpoint.setText(cfg.cloud.endpoint)
        left.addWidget(self.cloud_endpoint)
        self.cloud_token = QLineEdit()
        self.cloud_token.setPlaceholderText("shared secret (same --token as the worker)")
        self.cloud_token.setEchoMode(QLineEdit.Password)
        if cfg.cloud.token:
            self.cloud_token.setText(cfg.cloud.token)
        left.addWidget(self.cloud_token)
        cloud_row = QHBoxLayout()
        self.cloud_check_btn = QPushButton("Check")
        self.cloud_check_btn.setObjectName("stop")
        cloud_row.addWidget(self.cloud_check_btn)
        cloud_row.addStretch(1)
        left.addLayout(cloud_row)
        self.cloud_label = QLabel(
            "offload the heavy model to a rented GPU box — this computer keeps the "
            "camera, lip sync and output. The box runs:  python -m morphcast.cloud_worker")
        self.cloud_label.setObjectName("info")
        self.cloud_label.setWordWrap(True)
        left.addWidget(self.cloud_label)

        left.addWidget(section("LOOK"))
        self.look_combo = QComboBox()
        for look_id, look in looks_table().items():
            self.look_combo.addItem(look_id.replace("-", " ").title(), look_id)
        left.addWidget(self.look_combo)
        self.instruction = QPlainTextEdit()
        self.instruction.setPlaceholderText("or type your own instruction…")
        self.instruction.setFixedHeight(64)
        left.addWidget(self.instruction)

        left.addWidget(section("REFERENCE IMAGE"))
        ref_row = QHBoxLayout()
        self.ref_btn = QPushButton("Load image…")
        self.ref_btn.setObjectName("stop")
        self.ref_clear = QPushButton("Clear")
        self.ref_clear.setObjectName("stop")
        self.ref_clear.setEnabled(False)
        ref_row.addWidget(self.ref_btn)
        ref_row.addWidget(self.ref_clear)
        left.addLayout(ref_row)
        self.ref_thumb = QLabel("optional: drop in a picture of the\ncharacter / outfit / scene you want")
        self.ref_thumb.setObjectName("info")
        self.ref_thumb.setAlignment(Qt.AlignCenter)
        self.ref_thumb.setMinimumHeight(56)
        self.ref_thumb.setWordWrap(True)
        left.addWidget(self.ref_thumb)
        self.faceswap_box = QCheckBox(
            "Reference swap — the photo's face AND outfit replace mine (CPU)")
        self.faceswap_box.setChecked(True)
        left.addWidget(self.faceswap_box)

        left.addWidget(section("LIP SYNC"))
        self.lipsync_box = QCheckBox("Preserve my lips & eyes (guard)")
        self.lipsync_box.setChecked(cfg.lip_sync)
        self.lipsync_label = QLabel("Your real mouth movements and blinks stay in every frame, whatever model paints you.")
        self.lipsync_label.setObjectName("info")
        self.lipsync_label.setWordWrap(True)
        left.addWidget(self.lipsync_box)
        left.addWidget(self.lipsync_label)

        left.addWidget(section("AUDIO INPUT (MIC)"))
        self.mic_combo = QComboBox()
        self._populate_mics()
        left.addWidget(self.mic_combo)
        mic_row = QHBoxLayout()
        self.mic_refresh = QPushButton("Refresh")
        self.mic_refresh.setObjectName("stop")
        mic_row.addWidget(self.mic_refresh)
        mic_row.addStretch(1)
        left.addLayout(mic_row)
        self.mic_label = QLabel("Audio-driven mode: pick any mic (USB, headset,\nvirtual cable). The camera guard works without audio.")
        self.mic_label.setObjectName("info")
        self.mic_label.setWordWrap(True)
        left.addWidget(self.mic_label)

        left.addWidget(section("VIRTUAL CAMERA"))
        self.vcam_label = QLabel("checking camera driver…")
        self.vcam_label.setObjectName("info")
        self.vcam_label.setWordWrap(True)
        left.addWidget(self.vcam_label)
        self.vcam_btn = QPushButton("Install camera driver…")
        self.vcam_btn.setObjectName("stop")
        left.addWidget(self.vcam_btn)

        left.addWidget(section("LICENSE"))
        self.license_label = QLabel()
        self.license_label.setObjectName("info")
        self.license_label.setWordWrap(True)
        left.addWidget(self.license_label)
        self.license_input = QPlainTextEdit()
        self.license_input.setPlaceholderText("paste license key (MC1.…)")
        self.license_input.setFixedHeight(48)
        left.addWidget(self.license_input)
        self.license_btn = QPushButton("Activate")
        left.addWidget(self.license_btn)
        dev_row = QHBoxLayout()
        self.device_label = QLabel()
        self.device_label.setObjectName("info")
        self.device_copy = QPushButton("Copy device id")
        self.device_copy.setObjectName("stop")
        dev_row.addWidget(self.device_label)
        dev_row.addWidget(self.device_copy)
        left.addLayout(dev_row)

        left.addWidget(section("LATENCY"))
        self.latency_label = QLabel("press Start to measure")
        self.latency_label.setObjectName("info")
        self.latency_label.setWordWrap(True)
        left.addWidget(self.latency_label)
        self.latency_btn = QPushButton("Save latency report…")
        self.latency_btn.setObjectName("stop")
        left.addWidget(self.latency_btn)

        strength_row = QHBoxLayout()
        strength_row.addWidget(QLabel("Strength"))
        self.strength = QSlider(Qt.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(55)
        strength_row.addWidget(self.strength)
        left.addLayout(strength_row)

        left.addStretch(1)
        panel = QWidget()
        panel.setLayout(left)
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(340)
        # scrollable so no section is ever clipped — small window or fullscreen alike
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(324)
        layout.addWidget(scroll)

        # -- preview: CAMERA (input) | OUTPUT (transformed), side by side --
        # seeing what the camera sees next to the result is how you tell a
        # broken capture apart from a heavy engine still warming up
        videos = QWidget()
        vrow = QHBoxLayout(videos)
        vrow.setContentsMargins(0, 0, 0, 0)
        vrow.setSpacing(12)

        in_col = QVBoxLayout()
        in_col.setSpacing(4)
        in_cap = QLabel("CAMERA — what the camera sees")
        in_cap.setObjectName("section")
        self.input_preview = PreviewLabel()
        self.input_preview.setText("no camera signal")
        in_col.addWidget(in_cap)
        in_col.addWidget(self.input_preview, stretch=1)

        out_col = QVBoxLayout()
        out_col.setSpacing(4)
        out_cap = QLabel("OUTPUT — what OBS / Zoom receive")
        out_cap.setObjectName("section")
        self.preview = PreviewLabel()
        out_col.addWidget(out_cap)
        out_col.addWidget(self.preview, stretch=1)

        vrow.addLayout(in_col, stretch=1)
        vrow.addLayout(out_col, stretch=1)
        layout.addWidget(videos, stretch=1)

        self.setCentralWidget(root)

        # -- toolbar ---------------------------------------------------
        bar = self.statusBar()
        self.status_label = QLabel("ready")
        self.fps_label = QLabel("")
        bar.addWidget(self.status_label)
        bar.addPermanentWidget(self.fps_label)

        self.start_btn = QPushButton("Start")
        self.output_combo = QComboBox()
        self.output_combo.addItem("Preview in app", "preview")
        self.output_combo.addItem("Virtual camera (webcam for Zoom/Discord)", "virtualcam")
        self.output_combo.addItem("Network stream (MJPEG)", "mjpeg")
        self.popout_btn = QPushButton("Pop out preview")
        self.popout_btn.setObjectName("stop")
        toolbar_widget = QWidget()
        toolbar = QHBoxLayout(toolbar_widget)
        toolbar.setContentsMargins(14, 10, 14, 0)
        toolbar.addWidget(self.start_btn)
        toolbar.addWidget(QLabel("Output:"))
        toolbar.addWidget(self.output_combo)
        toolbar.addWidget(self.popout_btn)
        toolbar.addStretch(1)
        tb = QVBoxLayout()
        tb.addWidget(toolbar_widget)
        tb.addWidget(root)
        container = QWidget()
        container.setLayout(tb)
        self.setCentralWidget(container)

        # -- wiring ----------------------------------------------------
        self.thread.start()
        self.load_btn.clicked.connect(self._request_load)
        self.compute_combo.currentIndexChanged.connect(self._apply_compute)
        self.cloud_endpoint.editingFinished.connect(self._apply_cloud_endpoint)
        self.cloud_token.editingFinished.connect(self._apply_cloud_token)
        self.cloud_check_btn.clicked.connect(self._probe_cloud)
        self.worker.cloudChecked.connect(self.cloud_label.setText)
        self.worker.cloudProbeDone.connect(lambda: self.cloud_check_btn.setEnabled(True))
        self.start_btn.clicked.connect(self._toggle_start)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.model_combo.currentIndexChanged.connect(self._update_info)
        self.look_combo.currentIndexChanged.connect(self._apply_look)
        self.instruction.textChanged.connect(self._apply_custom)
        self.strength.valueChanged.connect(self._apply_strength)
        self.output_combo.currentIndexChanged.connect(self._apply_output)
        self.ref_btn.clicked.connect(self._pick_reference)
        self.ref_clear.clicked.connect(self._clear_reference)
        self.faceswap_box.toggled.connect(self._toggle_faceswap)
        self.lipsync_box.toggled.connect(self._toggle_lipsync)
        self.mic_combo.currentIndexChanged.connect(self._apply_mic)
        self.mic_refresh.clicked.connect(self._refresh_mics)
        self.license_btn.clicked.connect(self._activate_license)
        self.device_copy.clicked.connect(self._copy_device_id)
        self.latency_btn.clicked.connect(self._save_latency_report)
        self.popout_btn.clicked.connect(self._toggle_popout)
        self.vcam_btn.clicked.connect(self._install_vcam_driver)
        self.worker.latencyChanged.connect(self.latency_label.setText)

        self.worker.frameReady.connect(self._show_frame)
        self.worker.rawFrameReady.connect(self._show_input_frame)
        self.worker.sourceError.connect(self._show_source_error)
        self.worker.statusChanged.connect(self.status_label.setText)
        self.worker.statsChanged.connect(self.fps_label.setText)
        self.worker.loadRequested.connect(self.worker.on_load)
        self.worker.loadFinished.connect(self._load_done)
        self.worker.startRequested.connect(self.worker.on_start)
        self.worker.stopRequested.connect(self.worker.on_stop)
        self.worker.lookChanged.connect(self.worker.on_look)
        self.worker.strengthChanged.connect(self.worker.on_strength)
        self.worker.outputChanged.connect(self.worker.on_output)
        self.worker.referenceChanged.connect(self.worker.on_reference)
        self.worker.faceSwapChanged.connect(self.worker.on_faceswap)
        self.worker.lipSyncChanged.connect(self.worker.on_lipsync)
        self.worker.micChanged.connect(self.worker.on_mic_changed)
        self.worker.micStatsChanged.connect(self.mic_label.setText)
        self.worker.sourceRequested.connect(self.worker.on_source_change)

        self._update_info(0)
        self._apply_look(self.look_combo.findData(initial_look))
        self._refresh_license_ui()

        # license re-check: the moment the issuer's time runs out, the app locks
        self.license_timer = QTimer(self)
        self.license_timer.timeout.connect(self._check_license)
        self.license_timer.start(30_000)

        # F11 (or double-click the video) toggles fullscreen
        self.fs_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fs_shortcut.activated.connect(self._toggle_fullscreen)

        # virtual camera driver probe — runs a moment after the window shows
        QTimer.singleShot(1200, self._refresh_vcam_status)

        if selftest:
            QTimer.singleShot(300, lambda: self._toggle_start(force=True))
            QTimer.singleShot(1200, lambda: self.look_combo.setCurrentIndex(1))
            QTimer.singleShot(1900, lambda: self.model_combo.setCurrentIndex(2))
            QTimer.singleShot(2600, self._selftest_finish)

    # -- actions -------------------------------------------------------
    def _request_load(self) -> None:
        engine_id = self.model_combo.currentData()
        self.load_btn.setEnabled(False)
        self.load_btn.setText("Loading…")
        self.worker.loadRequested.emit(
            engine_id, self.quant_combo.currentData(), self.low_vram_box.isChecked(), self.cfg.engine.model_id
        )

    def weights_ready(self, engine_id: str) -> bool | None:
        """True = every weight this engine needs is FOUND on disk.

        Engines listed in WEIGHT_ALTERNATIVES (lucy-edit) are ready when ANY
        bundle is complete — GGUF alone is enough; the engine auto-falls
        back to it when the fp16 repo is absent.

        None when the probe cannot run (download script missing) — callers
        keep the manual 'Load model' behaviour instead of guessing.
        """
        mod = _dl_module()
        if mod is None:
            return None
        keys = mod.ENGINE_TO_KEYS.get(engine_id)
        if keys is None:
            return None
        if not keys:
            return True
        groups = WEIGHT_ALTERNATIVES.get(engine_id) or (tuple(keys),)
        for group in groups:
            group_ok = True
            for key in group:
                entry = mod.ENTRIES[key]
                try:
                    st = mod.repo_state(entry.repo, entry.patterns(None), None)
                except Exception:  # noqa: BLE001 — a broken cache path is not fatal
                    return None
                if st.get("state") != "FOUND":
                    group_ok = False
                    break
            if group_ok:
                return True
        return False

    def _maybe_autoload(self) -> None:
        """Start fires the models too — when the weights are actually on disk.

        v1.7 behaviour confused people: Start only ran the CPU baseline and
        the selected model sat idle until a separate 'Load model' click.
        Now: weights FOUND → the selected engine loads immediately (the same
        path as the button, models really do fire on Start); weights
        MISSING → a status line that names the exact fix instead of silence.
        """
        engine_id = self.model_combo.currentData() or "lightweight"
        if engine_id in ("lightweight", "lucy-api"):
            return
        # cloud mode: the BOX loads the weights — the local disk gate does not apply
        cloud_mode = (self.compute_combo.currentData() or "auto") == "cloud"
        ready = True if cloud_mode else self.weights_ready(engine_id)
        if ready is True:
            info = ENGINE_INFO.get(engine_id)
            label = info.label.split(" — ")[0] if info else engine_id
            note = "weights on the cloud box" if cloud_mode else "weights found on disk"
            self.status_label.setText(f"auto-loading {label} ({note})…")
            self.load_btn.setEnabled(False)
            self.load_btn.setText("Loading…")
            self.worker.loadRequested.emit(
                engine_id, self.quant_combo.currentData(),
                self.low_vram_box.isChecked(), self.cfg.engine.model_id)
        elif ready is False:
            self.status_label.setText(
                f"weights for {engine_id} are not on disk — run setup.bat to download "
                "them, then press Load model (the CPU pipeline runs meanwhile)")
        # ready is None: probe unavailable — manual 'Load model' applies

    def _load_done(self) -> None:
        self.load_btn.setEnabled(True)
        self.load_btn.setText("Load model")

    # -- cloud GPU panel ----------------------------------------------------
    def _apply_compute(self, index: int) -> None:
        mode = self.compute_combo.itemData(index)
        self.cfg.cloud.compute = mode or "auto"
        hints = {
            "auto": "auto: on Start the app probes the cloud box and this computer, "
                    "then runs the transform on the stronger GPU",
            "local": "this computer: nothing leaves the machine (the classic build)",
            "cloud": "cloud GPU box: frames go to the worker over the wire — press "
                     "Check to see who is listening",
        }
        self.cloud_label.setText(hints.get(self.cfg.cloud.compute, ""))

    def _apply_cloud_endpoint(self) -> None:
        self.cfg.cloud.endpoint = self.cloud_endpoint.text().strip()

    def _apply_cloud_token(self) -> None:
        self.cfg.cloud.token = self.cloud_token.text().strip()

    def _probe_cloud(self) -> None:
        """Check button: probe the GPU box off the UI thread."""
        self._apply_cloud_endpoint()
        self._apply_cloud_token()
        endpoint = self.cfg.cloud.endpoint
        if not endpoint:
            self.cloud_label.setText(
                "no endpoint yet — enter the cloud box URL (it runs "
                "python -m morphcast.cloud_worker --engine rival-rt)")
            return
        self.cloud_check_btn.setEnabled(False)
        self.cloud_label.setText(f"checking {endpoint} …")
        token, timeout = self.cfg.cloud.token, self.cfg.cloud.probe_timeout_s

        def work() -> None:
            ok, msg = check_token(endpoint, token, timeout)
            self.worker.cloudChecked.emit(("cloud box UP — " + msg) if ok
                                          else ("cloud box DOWN — " + msg))
            self.worker.cloudProbeDone.emit()

        threading.Thread(target=work, daemon=True).start()

    def _on_source_changed(self, index: int) -> None:
        """SOURCE combo: the picked camera applies immediately, even mid-run."""
        if index < 0:
            return
        source_id = self.source_combo.itemData(index)
        if source_id:
            self.worker.sourceRequested.emit(source_id)

    def _toggle_start(self, force: bool = False) -> None:
        if self._license_status is not None and not self._license_status.active:
            self.status_label.setText("app locked — activate a license key first")
            return
        if self.start_btn.text() == "Start" or force:
            source_id = self.source_combo.currentData() or "synthetic"
            self.worker.startRequested.emit(source_id)
            self._maybe_autoload()
            self.start_btn.setText("Stop")
            self.start_btn.setObjectName("stop")
            self.start_btn.style().unpolish(self.start_btn)
            self.start_btn.style().polish(self.start_btn)
            self.preview.setText("")
            self.input_preview.setText("")
        else:
            self.worker.stopRequested.emit()
            self.start_btn.setText("Start")
            self.start_btn.setObjectName("")
            self.start_btn.style().unpolish(self.start_btn)
            self.start_btn.style().polish(self.start_btn)
            if self.preview_win is not None:   # Stop releases the virtual camera too
                self.preview_win.set_vcam_active(False)

    def _update_info(self, index: int) -> None:
        engine_id = self.model_combo.currentData()
        info = ENGINE_INFO.get(engine_id)
        if info:
            text = f"VRAM: {info.vram}\nSpeed: {info.speed}\nLicense: {info.license}"
            if info.reference:
                text += "\nReference image: supported"
            if info.repo:
                text += f"\nWeights: {info.repo}"
        else:
            text = ""
        try:
            hint = weights_hint(engine_id or "")
        except Exception:  # noqa: BLE001 — a status probe must never break the panel
            hint = ""
        if hint:
            text = (text + "\n" + hint) if text else hint
        if engine_id not in ("lightweight", "lucy-api"):
            text = (text + "\n" + cuda_note()) if text else cuda_note()
        self.info_label.setText(text)
        heavy = engine_id not in ("lightweight",)
        self.quant_combo.setEnabled(heavy)
        self.low_vram_box.setEnabled(heavy)

    def _apply_look(self, index: int) -> None:
        if index < 0:
            return
        look_id = self.look_combo.currentData()
        if look_id and look_id in looks_table():
            self.instruction.blockSignals(True)
            self.instruction.setPlainText(looks_table()[look_id]["instruction"])
            self.instruction.blockSignals(False)
            self.worker.lookChanged.emit(look_id)
        elif look_id:
            self.worker.lookChanged.emit(look_id)

    def _apply_custom(self) -> None:
        look_id = self.look_combo.currentData()
        text = self.instruction.toPlainText().strip()
        if text and (not look_id or text != looks_table().get(look_id, {}).get("instruction")):
            self.worker.lookChanged.emit(text)

    def _apply_strength(self, value: int) -> None:
        self.worker.strengthChanged.emit(value)

    def _apply_output(self, index: int) -> None:
        target = self.output_combo.currentData()
        self.worker.outputChanged.emit(target)
        if self.preview_win is not None:   # keep the pop-out's button in sync
            self.preview_win.set_vcam_active(target == "virtualcam")

    # -- reference image ----------------------------------------------
    def _pick_reference(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            self, "Reference image — the character / outfit / scene you want",
            "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not path:
            return
        self._set_reference_thumb(path)
        self.worker.referenceChanged.emit(path)

    def _clear_reference(self) -> None:
        self.ref_thumb.setText("optional: drop in a picture of the\ncharacter / outfit / scene you want")
        self.ref_thumb.setPixmap(QPixmap())
        self.ref_clear.setEnabled(False)
        self.worker.referenceChanged.emit("")

    def _toggle_faceswap(self, enabled: bool) -> None:
        self.worker.faceSwapChanged.emit(enabled)

    def _set_reference_thumb(self, path: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.ref_thumb.setText("could not read that image")
            return
        self.ref_thumb.setPixmap(pixmap.scaledToWidth(260, Qt.SmoothTransformation))
        self.ref_clear.setEnabled(True)

    # -- lip sync -----------------------------------------------------
    def _toggle_lipsync(self, enabled: bool) -> None:
        self.worker.lipSyncChanged.emit(enabled)

    # -- microphone (audio-driven lip sync) -------------------------
    def _populate_mics(self) -> None:
        """Enumerate every input device; degrade gracefully without sounddevice."""
        self.mic_combo.blockSignals(True)
        self.mic_combo.clear()
        self.mic_combo.addItem("Off (camera-based guard only)", "off")
        try:
            from .lipsync import list_microphones

            mics = list_microphones()
        except Exception:  # noqa: BLE001 — sounddevice/PortAudio missing
            self.mic_combo.setEnabled(False)
            self.mic_combo.blockSignals(False)
            return
        self.mic_combo.setEnabled(True)
        self.mic_combo.addItem("System default mic", "default")
        for mic in mics:
            suffix = " — default" if mic["default"] else ""
            self.mic_combo.addItem(f"{mic['name']}{suffix}", str(mic["index"]))
        # honour the config file: preselect the configured mic, else off
        if self.cfg.mic.enabled and self.cfg.mic.device >= 0:
            idx = self.mic_combo.findData(str(self.cfg.mic.device))
            if idx > 0:
                self.mic_combo.setCurrentIndex(idx)
        elif self.cfg.mic.enabled and self.cfg.mic.name:
            lower = self.cfg.mic.name.lower()
            for i in range(self.mic_combo.count()):
                if lower in (self.mic_combo.itemText(i) or "").lower():
                    self.mic_combo.setCurrentIndex(i)
                    break
        else:
            self.mic_combo.setCurrentIndex(0)
        self.mic_combo.blockSignals(False)

    def _refresh_mics(self) -> None:
        self._populate_mics()

    def _apply_mic(self, index: int) -> None:
        if index < 0:
            return
        selector = self.mic_combo.itemData(index)
        if selector is not None:
            self.worker.micChanged.emit(str(selector))

    # -- license (time lock + one-device binding) ------------------
    def _activate_license(self) -> None:
        key = self.license_input.toPlainText().strip()
        if not key:
            self.status_label.setText("paste the full license key first (MC1.….…)")
            return
        self._license_status = self.gate.activate(key)
        self._refresh_license_ui()
        if self._license_status.active:
            self.license_input.clear()
            self.status_label.setText(f"license {self._license_status.license_id} activated — "
                                      f"{self._license_status.remaining_text()}")
        else:
            self.status_label.setText(f"activation failed [{self._license_status.reason}]")

    def _check_license(self) -> None:
        """Runs every 30s: expiry / revocation locks the app mid-session."""
        self._license_status = self.gate.evaluate()
        self._refresh_license_ui()

    def _refresh_license_ui(self) -> None:
        s = self._license_status
        self.device_label.setText(f"this device: {s.device_id}")
        if s.state == "active":
            self.license_label.setText(
                f"{s.license_id} · {s.tier} · {s.remaining_text()} · {s.bound}-bound to this device")
            self.start_btn.setEnabled(True)
            if self.preview.text():
                self.preview.setText("press Start")
            return
        self.license_label.setText(f"APP LOCKED [{s.reason}] — {s.detail}")
        self.start_btn.setEnabled(False)
        if self.worker.running:
            self.worker.stopRequested.emit()
            self.start_btn.setText("Start")
            self.start_btn.setObjectName("")
            self.start_btn.style().unpolish(self.start_btn)
            self.start_btn.style().polish(self.start_btn)
        hint = ("Owner machine? Run once:\n  python issuer/licensectl.py keygen\n  "
                "python issuer/licensectl.py issue --days 3650 --note dev\n"
                "then paste the key here.") if s.reason == "not_configured" else \
            "Paste the license key you were given, then press Activate."
        self.preview.setText(f"MORPHCAST LOCKED\n\n{s.detail}\n\n{hint}")

    def _copy_device_id(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self._license_status.device_id)
        self.status_label.setText("device id copied — send it to the issuer for a bound key")

    # -- latency calculator --------------------------------------------
    def _save_latency_report(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getSaveFileName(
            self, "Save latency report (camera + audio + end-to-end)",
            "morphcast-latency.csv", "CSV (*.csv)")
        if not path:
            return
        self.worker._report_path = path   # consumed inside the worker's next tick
        self.status_label.setText("saving latency report…")

    # -- preview -----------------------------------------------------
    def _show_frame(self, image: np.ndarray) -> None:
        self._last_frame = image
        if self.preview_win is not None:            # video lives in the pop-out
            self.preview_win.update_frame(image)
            return
        self._blit(self.preview, image)

    def _show_input_frame(self, image: np.ndarray) -> None:
        """Raw camera feed for the side-by-side CAMERA panel (always live)."""
        self._last_input = image
        self._blit(self.input_preview, image)

    @staticmethod
    def _blit(label, image: np.ndarray) -> None:
        rgb = np.ascontiguousarray(image[..., ::-1])
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qimg).scaled(
            label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def _show_source_error(self, msg: str) -> None:
        """A source died — put the reason ON the video panels, never silently.

        The Start button flips back to 'Start' so one click retries; the
        synthetic demo is NOT auto-selected (that is how 'synthetic output'
        kept appearing when the real camera was meant to be used).
        """
        self.preview.setText(
            "NO CAMERA FRAMES\n\n" + msg + "\n\n"
            "Close apps that may hold the camera (Zoom / OBS / Teams / NDI),\n"
            "pick another device in SOURCE, then press Start.")
        self.input_preview.setText("no signal")
        self.start_btn.setText("Start")
        self.start_btn.setObjectName("")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        if self.preview_win is not None:
            self.preview_win.video.setText("waiting for frames…")

    # -- pop-out preview + virtual camera ----------------------------
    def _toggle_popout(self) -> None:
        if self.preview_win is not None:
            self.preview_win.close()
            return
        win = PreviewWindow()
        win.virtualcamRequested.connect(self._set_virtualcam)
        win.closed.connect(self._popout_closed)
        if self._last_frame is not None:
            win.update_frame(self._last_frame)
        self.preview_win = win
        win.show()
        self.preview.setText("preview popped out — close that window to dock it back")
        self.popout_btn.setText("Dock preview back")

    def _popout_closed(self) -> None:
        self.preview_win = None
        if self._last_frame is not None:
            self._show_frame(self._last_frame)
        elif self.worker.running:
            self.preview.setText("")
        else:
            self.preview.setText("press Start")
        self.popout_btn.setText("Pop out preview")

    def _set_virtualcam(self, on: bool) -> None:
        if on:
            status = vcam_status()
            if not status["ready"]:
                missing = ("pip install pyvirtualcam" if not status["pyvirtualcam"]
                           else "click 'Install camera driver…' in the left panel")
                self.status_label.setText(f"virtual camera not ready — {missing}")
                if self.preview_win is not None:
                    self.preview_win.set_vcam_active(False)
                self._refresh_vcam_status()
                return
        target = "virtualcam" if on else "preview"
        self.output_combo.blockSignals(True)
        self.output_combo.setCurrentIndex(max(0, self.output_combo.findData(target)))
        self.output_combo.blockSignals(False)
        self._apply_output(self.output_combo.currentIndex())
        if self.preview_win is not None:
            self.preview_win.set_vcam_active(on)
        if on:
            name = vcam_status()["camera_name"]
            self.status_label.setText(f"virtual camera starting — pick \"{name}\" in Zoom / Discord / Teams")
        else:
            self.status_label.setText("virtual camera stopped")

    # -- Morphcast's own virtual camera driver (no OBS needed) -------
    def _refresh_vcam_status(self) -> None:
        try:
            status = vcam_status()
        except Exception as exc:  # noqa: BLE001 — never let a probe kill the UI
            self.vcam_label.setText(f"camera driver probe failed: {exc}")
            return
        if status["ready"]:
            self.vcam_label.setText(
                f"driver ready — other apps see \"{status['camera_name']}\". "
                "Switch Output to 'Virtual camera' or use the button in the pop-out.")
            self.vcam_btn.setText("Re-check driver")
        elif not status["pyvirtualcam"]:
            self.vcam_label.setText(
                "frame sender missing — reopen after running: pip install pyvirtualcam")
            self.vcam_btn.setText("Re-check driver")
        else:
            self.vcam_label.setText(
                "no camera driver yet — one click (+ one UAC prompt) installs "
                "\"Morphcast Camera\" so Zoom / Discord / Teams can pick it. OBS not required.")
            self.vcam_btn.setText("Install camera driver…")

    def _install_vcam_driver(self) -> None:
        script = Path(__file__).resolve().parent.parent / "scripts" / "setup_camera.py"
        if not script.exists():
            self.status_label.setText(f"installer missing: {script}")
            return
        self.status_label.setText(
            "driver installer opening in its own window — confirm the UAC prompt there…")
        try:
            if sys.platform == "win32":
                subprocess.Popen([sys.executable, str(script), "--install"],
                                 creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                subprocess.Popen([sys.executable, str(script), "--install"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"could not start installer: {exc}")
            return
        # the elevated console needs the user's click first — check again later
        QTimer.singleShot(4000, self._refresh_vcam_status)
        QTimer.singleShot(20000, self._refresh_vcam_status)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._last_frame is not None:
            self._show_frame(self._last_frame)   # video follows the window size instantly
        if self._last_input is not None:
            self._blit(self.input_preview, self._last_input)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _selftest_finish(self) -> None:
        shot_path = os.environ.get("MORPHCAST_SHOT", "/tmp/morphcast-gui.png")
        self.grab().save(shot_path)
        print(f"[morphcast] selftest screenshot: {shot_path}")
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.preview_win is not None:
            self.preview_win.close()
        self.worker.stopRequested.emit()
        self.thread.quit()
        self.thread.wait(2000)
        super().closeEvent(event)


def run_gui(cfg: PipelineConfig, initial_look: str = "original",
            selftest: bool | None = None, gate=None) -> int:
    if not QT_AVAILABLE:
        print("PySide6 is not installed — pip install PySide6, or use --headless")
        return 1
    print(f"[morphcast] v{APP_VERSION} — starting desktop app", flush=True)
    selftest = selftest if selftest is not None else os.environ.get("MORPHCAST_SELFTEST") == "1"
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLESHEET)
    window = MainWindow(cfg, initial_look=initial_look, selftest=selftest, gate=gate)
    window.show()
    return app.exec()
