"""Output adapters: preview window, virtual camera, frame dump."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..stages import Frame

# The camera name Zoom / Discord / Teams see once Morphcast's own driver is
# installed (Unity Capture filter registered under a custom name).
MORPHCAST_CAMERA_NAME = "Morphcast Camera"

# Unity Capture filter, device 0 (Source/UnityCaptureFilter.cpp: CLSID_UnityCaptureService;
# extra devices increment the last GUID byte, so device 0 is the fixed one).
UNITY_CAPTURE_CLSID = "{5C2CD55C-92AD-4999-8666-912BD3E70010}"

# backend preference: our rebranded filter first, then OBS's if the user has OBS
WINDOWS_BACKENDS = ("unity", "obs")
OTHER_BACKENDS = ("v4l2loopback",)   # Linux (macOS: obs backend, needs OBS installed)


def candidate_backends() -> tuple[str, ...]:
    return WINDOWS_BACKENDS if sys.platform == "win32" else OTHER_BACKENDS


def _unity_registry_filter() -> str:
    """Windows registry truth for the Unity Capture filter.

    pyvirtualcam's unity backend talks to the filter over shared memory, so a
    Camera object would succeed even with no driver installed. Only the
    registry knows whether the camera actually exists for other apps.
    Returns the FriendlyName (the name apps show) or "".
    """
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            rf"SOFTWARE\Classes\CLSID\{UNITY_CAPTURE_CLSID}") as key:
            name, _ = winreg.QueryValueEx(key, "FriendlyName")
            return str(name)
    except OSError:
        return ""


def probe_obs_backend() -> str:
    """Try to open the OBS virtual camera and return its device name ("" if absent)."""
    try:
        import pyvirtualcam
    except ImportError:
        return ""
    try:
        with pyvirtualcam.Camera(width=320, height=240, fps=5, backend="obs") as cam:
            return str(cam.device)
    except Exception:  # noqa: BLE001 — driver simply not installed
        return ""


def vcam_status() -> dict[str, Any]:
    """What can Morphcast do for virtual-camera output right now?"""
    try:
        import pyvirtualcam  # noqa: F401
        has_pycam = True
    except ImportError:
        has_pycam = False

    drivers: list[dict[str, str]] = []
    if sys.platform == "win32":
        unity_name = _unity_registry_filter()
        if unity_name:
            drivers.append({"backend": "unity", "name": unity_name})
        obs_name = probe_obs_backend()
        if obs_name:
            drivers.append({"backend": "obs", "name": obs_name})
    else:
        if has_pycam:
            try:
                import pyvirtualcam

                with pyvirtualcam.Camera(width=320, height=240, fps=5,
                                         backend="v4l2loopback") as cam:
                    drivers.append({"backend": "v4l2loopback", "name": str(cam.device)})
            except Exception:  # noqa: BLE001
                pass

    return {
        "pyvirtualcam": has_pycam,
        "drivers": drivers,
        "ready": bool(drivers) and has_pycam,
        "camera_name": drivers[0]["name"] if drivers else MORPHCAST_CAMERA_NAME,
        "hint": "" if drivers and has_pycam else (
            "run: python scripts/setup_camera.py  (one click installs the "
            f"{MORPHCAST_CAMERA_NAME} driver)"),
    }


class PreviewOutput:
    """cv2 preview window (needs a desktop session)."""

    name = "preview"

    def __init__(self, window: str = "Morphcast") -> None:
        self.window = window
        self._cv2 = None

    def open(self) -> None:
        import cv2  # lazy

        self._cv2 = cv2
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)

    def write(self, frame: Frame) -> None:
        if self._cv2 is None:
            self.open()
        self._cv2.imshow(self.window, frame.image)
        self._cv2.waitKey(1)

    def close(self) -> None:
        if self._cv2 is not None:
            self._cv2.destroyAllWindows()


class VirtualCamOutput:
    """Publish frames as a system webcam that Zoom / Discord / Teams can pick.

    Drivers, in preference order (Windows):
      1. "Morphcast Camera" — Unity Capture's MIT-licensed filter registered
         under our name (installed by scripts/setup_camera.py, no OBS needed)
      2. "OBS Virtual Camera" — if the user has OBS installed anyway

    pip install pyvirtualcam   (already in requirements.txt)
    """

    name = "virtualcam"

    def __init__(self, device: str = MORPHCAST_CAMERA_NAME, fps: int = 30) -> None:
        self.device = device
        self.fps = fps
        self._cam = None
        self.backend = ""
        self.camera_name = ""   # set on open(); the name apps actually show

    def open(self, width: int, height: int) -> None:
        import pyvirtualcam

        errors: list[str] = []
        for backend in candidate_backends():
            try:
                self._cam = pyvirtualcam.Camera(width=width, height=height, fps=self.fps,
                                                backend=backend)
                self.backend = backend
                self.camera_name = str(self._cam.device) or self.device
                if backend == "unity":
                    # shared-memory backend reports a generic name; show the
                    # FriendlyName other apps really see
                    self.camera_name = _unity_registry_filter() or self.camera_name
                print(f"[morphcast] virtual camera live: {self.camera_name} "
                      f"(backend: {backend})")
                return
            except Exception as exc:  # noqa: BLE001 — try the next backend
                errors.append(f"{backend}: {exc}")
        self._cam = None
        raise RuntimeError(
            "no virtual camera driver found — install Morphcast's own driver with: "
            "python scripts/setup_camera.py  (" + "; ".join(errors) + ")")

    def write(self, frame: Frame) -> None:
        if self._cam is None:
            self.open(frame.width, frame.height)
        rgb = np.ascontiguousarray(frame.image[..., ::-1])
        self._cam.send(rgb)
        self._cam.sleep_until_next_frame()

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None


class FramesOutput:
    """Dump PNGs for inspection / CI (pure numpy + stdlib zlib)."""

    name = "frames"

    def __init__(self, directory: str = "./frames", max_frames: int = 120) -> None:
        self.directory = Path(directory)
        self.max_frames = max_frames
        self.count = 0

    def open(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)

    def write(self, frame: Frame) -> None:
        if self.count >= self.max_frames:
            return
        if not self.directory.exists():
            self.open()
        self._write_png(self.directory / f"frame_{self.count:05d}.png", frame.image)
        self.count += 1

    @staticmethod
    def _write_png(path: Path, bgr: np.ndarray) -> None:
        import struct
        import zlib

        h, w = bgr.shape[:2]
        rgb = bgr[..., ::-1]
        raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 6))
               + chunk(b"IEND", b""))
        path.write_bytes(png)

    def close(self) -> None:
        return None


def build_output(target: str, cfg: dict[str, Any] | None = None) -> Any:
    cfg = cfg or {}
    if target == "preview":
        return PreviewOutput(cfg.get("window", "Morphcast"))
    if target == "virtualcam":
        return VirtualCamOutput(cfg.get("virtualcam_device", MORPHCAST_CAMERA_NAME),
                                cfg.get("fps", 30))
    if target == "frames":
        return FramesOutput(cfg.get("frames_dir", "./frames"), cfg.get("max_frames", 120))
    if target == "mjpeg":
        from .mjpeg import MjpegStreamOutput

        return MjpegStreamOutput(port=cfg.get("mjpeg_port", 8081), fps=cfg.get("fps", 30))
    raise ValueError(f"unknown output target: {target}")
