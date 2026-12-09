"""Microphone input for lip-sync — use ANY mic of your choice.

This module answers one requirement: the lip-sync feature must be able to
take audio from any microphone on the machine — laptop mic, USB mic,
headset, audio interface, virtual cable (VB-Cable / VoiceMeeter / BlackHole)
— picked by the user, not just "device 0".

Three ways to select a mic (same selector format everywhere):

  * GUI      — the AUDIO INPUT combo in the LIP SYNC section (enumerates
               every input device on the machine);
  * CLI      --list-mics shows the devices, --mic "usb headset" or
               --mic-device 2 picks one by name / index;
  * config   {"mic": {"enabled": true, "device": 2}} in morphcast.json
               ("name": "webcam mic" also works, case-insensitive substring).

Implementation: ``sounddevice`` (PortAudio) — cross-platform, no vendor
lock-in, and it sees every Host API (MME/WASAPI/DirectSound on Windows,
CoreAudio on macOS, ALSA/PulseAudio/PipeWire on Linux). Capture runs on a
background thread into a small ring buffer; per-frame lip state (openness,
speaking gate, rough viseme bucket) is derived on the fly so the live loop
never blocks on audio.

What the audio DRIVES, honestly:
  * LipSyncGuard (the default) does not need audio at all — it keeps your
real lips from the camera, which is perfect sync by construction.
  * The mic feed drives audio-driven mode: it is recorded into
``Frame.meta["mouth_state"]`` every frame, shown in the GUI level meter,
and handed to ``MuseTalkLive`` (morphcast/lipsync/audio_driven.py) when
you install it, plus any future audio-driven adapter.

Install (once):
  pip install sounddevice
  Linux only:  sudo apt install libportaudio2      # Windows/macOS wheels bundle PortAudio
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np


# ── PortAudio access ────────────────────────────────────────────────
def _sounddevice():
    try:
        import sounddevice as sd

        return sd
    except Exception as exc:  # noqa: BLE001 — missing package or lib
        raise RuntimeError(
            "Microphone support needs sounddevice + PortAudio:\n"
            "  pip install sounddevice\n"
            "  Linux only: sudo apt install libportaudio2\n"
            "  (Windows and macOS wheels bundle PortAudio)\n"
            f"  underlying import error: {exc}"
        ) from exc


def list_microphones() -> list[dict]:
    """Every input device visible to PortAudio, in a stable order.

    Returns dicts with: index, name, hostapi, channels, samplerate, default.
    Includes mics, interfaces and virtual cables so "any mic of my choice"
really means any.
    """
    sd = _sounddevice()
    try:
        default_in = int(sd.default.device[0])
    except Exception:  # noqa: BLE001 — some systems expose no default
        default_in = -1
    mics: list[dict] = []
    for idx, dev in enumerate(sd.query_devices()):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        try:
            hostapi = sd.query_hostapis(int(dev["hostapi"]))["name"]
        except Exception:  # noqa: BLE001
            hostapi = ""
        mics.append(
            {
                "index": idx,
                "name": str(dev["name"]),
                "hostapi": hostapi,
                "channels": int(dev["max_input_channels"]),
                "samplerate": int(dev["default_samplerate"]),
                "default": idx == default_in,
            }
        )
    return mics


def resolve_microphone(selector: int | str | None) -> int | None:
    """Turn a user-facing selector into a device index (or None = default).

    * None      → system default input device (sounddevice handles it)
    * int       → PortAudio device index, as shown by --list-mics
    * "default" → system default
    * str       → case-insensitive substring of the device name, e.g.
                  "usb", "headset", "webcam", "voicemeeter".
    """
    if selector is None or (isinstance(selector, str) and selector.strip().lower() in ("default", "")):
        return None
    if isinstance(selector, int):
        return selector
    try:
        return int(selector)  # numeric strings count as indices
    except ValueError:
        pass
    wanted = str(selector).strip().lower()
    for mic in list_microphones():
        if wanted in mic["name"].lower():
            return mic["index"]
    raise RuntimeError(
        f'no microphone name matching "{selector}". Run '
        '`python -m morphcast --list-mics` to see the devices on this machine.'
    )


# ── per-frame lip state ────────────────────────────────────────────
@dataclass
class MouthState:
    """What the mic says the mouth should be doing right now."""

    level: float = 0.0        # raw loudness, 0..1 (RMS against a 0.25 ref)
    openness: float = 0.0     # smoothed jaw-opening estimate, 0..1
    speaking: bool = False    # above the gate?
    viseme: str = "sil"       # sil | oo | oh | eh | ee  (heuristic buckets)
    updated_at: float = 0.0   # time.time() of the last audio block


def _viseme_from_centroid(centroid_hz: float) -> str:
    # Rough spectral buckets — honest heuristics, not a phoneme classifier:
    # rounded lips (oo/oh) have low centroid, spread vowels (ee) and
# fricatives sit high.
    if centroid_hz < 450:
        return "oo"
    if centroid_hz < 1_100:
        return "oh"
    if centroid_hz < 2_400:
        return "eh"
    return "ee"


# ── capture ────────────────────────────────────────────────────────
class MicCapture:
    """Threaded mic capture with a tiny ring buffer and live lip state.

    >>> mic = MicCapture("usb headset").start()      # any selector works
    >>> state = mic.mouth_state()                    # per frame, never blocks
    >>> chunk = mic.read_audio(0.5)                  # float32 mono, for adapters
    >>> mic.stop()
    """

    def __init__(self, selector: int | str | None = None, samplerate: int = 16_000,
                 block_ms: int = 40, gate: float = 0.015, seconds_to_keep: float = 2.0) -> None:
        self.selector = selector
        self.samplerate = int(samplerate)
        self.block_ms = int(block_ms)
        self.gate = float(gate)
        self.device_name = ""
        self._stream = None
        self._lock = threading.Lock()
        self._blocks: deque[np.ndarray] = deque(
            maxlen=max(1, int(seconds_to_keep * 1000 / block_ms))
        )
        self._state = MouthState()
        self._device: int | None = None
        self._started = False
        self._last_block_ts = 0.0     # time.time() of the newest audio block

    # ── lifecycle ────────────────────────────────────────────────
    def start(self) -> "MicCapture":
        sd = _sounddevice()
        if self._started:
            return self
        self._device = resolve_microphone(self.selector)
        kwargs: dict = {}
        if self._device is not None:
            kwargs["device"] = self._device
            self.device_name = next(
                (m["name"] for m in list_microphones() if m["index"] == self._device), f"device {self._device}"
            )
        else:
            self.device_name = "system default"
        try:
            self._stream = sd.InputStream(
                samplerate=self.samplerate,
                blocksize=max(64, int(self.samplerate * self.block_ms / 1000)),
                channels=1,
                dtype="float32",
                callback=self._on_audio,
                **kwargs,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 — device busy, unplugged, permissions…
            self._stream = None
            raise RuntimeError(
                f'could not open microphone "{self.device_name}": {exc}\n'
                "check that the device is plugged in, not exclusively used, and "
                "allowed in OS privacy settings"
            ) from exc
        self._started = True
        return self

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001 — already closed by the OS
                pass
        self._stream = None
        self._started = False

    def __enter__(self) -> "MicCapture":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ── audio callback (PortAudio thread) ────────────────────
    def _on_audio(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            # dropped frames etc. — keep going, lip sync is not forensic
            pass
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        self._last_block_ts = time.time()
        rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
        level = float(np.clip(rms / 0.25, 0.0, 1.0))
        target = float(np.clip((rms / max(self.gate, 1e-4) - 1.0), 0.0, 1.0) ** 0.6) if rms > self.gate else 0.0
        with self._lock:
            self._blocks.append(mono)
            # attack fast (mouth opens quickly), release slow (no flutter)
            coef = 0.5 if target > self._state.openness else 0.12
            self._state = MouthState(
                level=level,
                openness=self._state.openness + coef * (target - self._state.openness),
                speaking=rms > self.gate,
                viseme=self._state.viseme if rms <= self.gate else self._viseme(mono, rms),
                updated_at=time.time(),
            )

    def _viseme(self, mono: np.ndarray, rms: float) -> str:
        if rms <= self.gate or mono.size < 64:
            return "sil"
        window = np.hanning(mono.size).astype(np.float32)
        spec = np.abs(np.fft.rfft(mono * window)) + 1e-9
        freqs = np.fft.rfftfreq(mono.size, 1.0 / self.samplerate)
        centroid = float(np.sum(spec * freqs) / np.sum(spec))
        return _viseme_from_centroid(centroid)

    # ── reads ────────────────────────────────────────────────────
    def mouth_state(self) -> MouthState:
        with self._lock:
            return self._state

    def read_audio(self, seconds: float | None = None) -> np.ndarray:
        """Latest audio as float32 mono (last `seconds`, default = buffer)."""
        with self._lock:
            blocks = list(self._blocks)
        if seconds is not None:
            per_block = self.samplerate * self.block_ms / 1000
            take = max(1, int(round(seconds * self.samplerate / per_block)))
            blocks = blocks[-take:]
        if not blocks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(blocks)

    @property
    def is_capturing(self) -> bool:
        return self._started and self._stream is not None

    # ── audio input latency probes (for the latency calculator) ─
    @property
    def audio_age_ms(self) -> float:
        """How stale the newest mic block is, in ms (0 if nothing yet)."""
        if self._last_block_ts <= 0.0:
            return 0.0
        return max(0.0, (time.time() - self._last_block_ts) * 1000.0)

    @property
    def buffered_ms(self) -> float:
        """How much audio sits in the ring buffer for lip sync, in ms."""
        with self._lock:
            n = len(self._blocks)
        return n * self.block_ms


# ── orchestrator for the live loop ──────────────────────────────
@dataclass
class AudioLipSync:
    """Mic-driven lip sync for the live pipeline: start once, poll per frame.

    `selector` accepts anything :func:`resolve_microphone` takes — None,
device index, or a name fragment like "usb" or "headset".
    """

    selector: int | str | None = None
    samplerate: int = 16_000
    block_ms: int = 40
    gate: float = 0.015
    label: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._capture: MicCapture | None = None

    def start(self) -> "AudioLipSync":
        self._capture = MicCapture(
            selector=self.selector, samplerate=self.samplerate,
            block_ms=self.block_ms, gate=self.gate,
        ).start()
        self.label = self._capture.device_name
        return self

    def stop(self) -> None:
        if self._capture is not None:
            self._capture.stop()
            self._capture = None
        self.label = ""

    def poll(self) -> MouthState | None:
        return self._capture.mouth_state() if self._capture else None

    def chunk(self, seconds: float = 0.4) -> np.ndarray:
        return self._capture.read_audio(seconds) if self._capture else np.zeros(0, np.float32)

    @property
    def capturing(self) -> bool:
        return bool(self._capture and self._capture.is_capturing)

    @property
    def audio_age_ms(self) -> float:
        """Audio input latency: staleness of the newest mic block (ms)."""
        return self._capture.audio_age_ms if self._capture else 0.0

    @property
    def buffered_ms(self) -> float:
        """Audio input latency: ring-buffer depth feeding lip sync (ms)."""
        return self._capture.buffered_ms if self._capture else 0.0
