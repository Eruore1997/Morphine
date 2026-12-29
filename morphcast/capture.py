"""Frame sources: webcam (OpenCV), synthetic (CPU-only demos), OBS virtual cam."""

from __future__ import annotations

import math
import os
import sys
import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from .stages import Frame


@contextmanager
def _silent_opencv():
    """Silence OpenCV's native videoio WARN/ERROR spew for a block.

    v1.9.1 field report: with NDI x4 + LiveSwap + ArxNova + DroidCam
    installed, camera enumeration (device x backend probes) printed dozens
    of multi-line `VIDEOIO(DSHOW)... can't capture by index` / `index out
    of bounds` lines at launch — noise that reads as "the app is broken".
    The app reports camera failures itself with device-specific messages,
    so the native lines are pure noise. Restores the previous level.
    """
    prev = None
    try:
        import cv2

        if hasattr(cv2, "setLogLevel"):
            prev = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") else None
            cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_SILENT", 0))
        else:  # older builds expose the logging module under cv2.utils
            utils = getattr(getattr(cv2, "utils", None), "logging", None)
            if utils is not None and hasattr(utils, "setLogLevel"):
                prev = utils.getLogLevel() if hasattr(utils, "getLogLevel") else None
                utils.setLogLevel(utils.LOG_LEVEL_SILENT)
    except Exception:  # noqa: BLE001 — logging must never break capture
        prev = None
    try:
        yield
    finally:
        if prev is not None:
            try:
                import cv2

                if hasattr(cv2, "setLogLevel"):
                    cv2.setLogLevel(prev)
                else:
                    utils = getattr(getattr(cv2, "utils", None), "logging", None)
                    if utils is not None and hasattr(utils, "setLogLevel"):
                        utils.setLogLevel(prev)
            except Exception:  # noqa: BLE001
                pass


class SyntheticSource:
    """CPU-only animated bust. Used for dry-runs and CI so the pipeline is
    testable on machines without a camera or GPU."""

    def __init__(self, width: int = 960, height: int = 540, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self._t = 0.0

    def frames(self) -> Iterator[Frame]:
        while True:
            self._t += 1.0 / self.fps
            yield self._render(self._t)

    def _render(self, t: float) -> Frame:
        w, h = self.width, self.height
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # backdrop gradient (BGR)
        for y in range(h):
            k = y / h
            img[y, :, :] = (int(30 + 44 * k), int(22 + 34 * k), int(16 + 26 * k))

        cx = w // 2 + int(math.sin(t * 0.5) * 10)
        bob = int(math.sin(t * 0.9) * 6)
        head_y = int(h * 0.34) + bob

        yy, xx = np.mgrid[0:h, 0:w]
        torso = ((xx - cx) / (w * 0.20)) ** 2 + ((yy - (h * 0.80 + bob)) / (h * 0.32)) ** 2 <= 1.0
        torso &= yy > h * 0.52
        head = ((xx - cx) / (w * 0.062)) ** 2 + ((yy - head_y) / (h * 0.095)) ** 2 <= 1.0
        neck = (np.abs(xx - cx) < w * 0.022) & (yy > head_y + h * 0.07) & (yy < head_y + h * 0.14)

        person = torso | head | neck
        img[person] = (60, 70, 88)
        img[head] = (132, 161, 201)
        # rim light on the left edge (cyan in BGR)
        edge = person & ~np.roll(person, shift=6, axis=1)
        img[edge] = (200, 180, 60)

        matte = person.astype(np.float32)
        return Frame(image=img, matte=matte, meta={"t": t})


class WebcamSource:
    """OpenCV capture — a camera index OR a network URL.

    `index_or_url` can be an int (local camera) or a string URL that
    OpenCV/FFmpeg understands: http(s) MJPEG pulls, rtsp://, etc. The URL
    form is what makes the cloud-GPU mode possible: the laptop publishes
    its camera over MJPEG (scripts/publish_camera.py) and the GPU box
    pulls it.
    Import is lazy so dry-runs work without cv2.
    """

    def __init__(self, index: int | str = 0, width: int = 960, height: int = 540, fps: int = 30) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap = None
        self.backend_name = "?"   # backend that actually opened the camera

    # ── black-frame diagnosis (v1.7 field report: external webcam "went blank")
    # Some Windows drivers open "successfully" but return solid-black frames
    # forever — the device is held by another app or the backend can't talk
    # to it. Those frames used to be yielded as valid, so the user stared at
    # a black panel. We now count solid-black frames, switch to the next
    # backend automatically, and raise a clear error if every backend is black.
    BLACK_LUMA_MAX = 6          # solid black, not merely a dark room
    BLACK_STREAK_LIMIT = 40     # ~1.3 s of black at 30 fps before switching

    def _backend_order(self) -> list[tuple[int, str]]:
        """Backend candidates for this camera index, best guess first."""
        import cv2  # local import: optional dependency

        names = {cv2.CAP_DSHOW: "dshow", cv2.CAP_MSMF: "msmf",
                 cv2.CAP_ANY: "any", cv2.CAP_FFMPEG: "ffmpeg"}
        order = [camera_backend()]
        preferred = working_backend_for(self.index)
        if preferred is not None and preferred in names.values():
            # camera_devices() already proved this backend delivers frames —
            # start there, skip the broken attempts
            order = [b for b, n in names.items() if n == preferred]
        for other in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            if other not in order:
                order.append(other)
        return [(b, names.get(b, str(b))) for b in order]

    def _open(self, exclude: tuple[str, ...] = ()):
        if self._cap is None:
            import cv2  # local import: optional dependency

            if isinstance(self.index, int):
                # DirectShow on Windows: opens faster than the MSMF default
                # AND its device order matches the DirectShow names listed in
                # the SOURCE panel, so "1: Logitech ..." really is index 1.
                # Broken drivers (NDI webcam, some virtual devices) can throw
                # a C++ exception INSIDE OpenCV on open — the constructor may
                # raise, or return a closed capture while poisoning DirectShow
                # for the rest of the process. So every attempt is wrapped and
                # we fall through DSHOW → MSMF → CAP_ANY before giving up.
                cap = None
                for backend, name in self._backend_order():
                    if name in exclude:
                        continue            # this backend only made black frames
                    candidate = None
                    with _silent_opencv():
                        try:
                            candidate = cv2.VideoCapture(self.index, backend)
                            candidate.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                            candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                            candidate.set(cv2.CAP_PROP_FPS, self.fps)
                        except Exception as exc:  # noqa: BLE001 — driver crash, try next backend
                            print(f"[morphcast] camera {self.index}: backend "
                                  f"{name} raised {exc} — trying next", flush=True)
                            candidate = None
                    if candidate is not None and candidate.isOpened():
                        cap = candidate
                        self.backend_name = name
                        break
                    if candidate is not None:
                        candidate.release()
                if cap is None:
                    # nothing opened — hand back a closed capture on the
                    # first backend so the frame loop reports the failure
                    # cleanly instead of crashing
                    first = self._backend_order()[0]
                    cap = cv2.VideoCapture(self.index, first[0])
                    self.backend_name = first[1]
                self._cap = cap
            else:
                self._cap = cv2.VideoCapture(self.index)
                self.backend_name = "url"
        return self._cap

    @staticmethod
    def _is_black(bgr) -> bool:
        """True for a solid-black frame (lens cap, hijacked device, dead backend)."""
        try:
            return int(bgr.max()) <= WebcamSource.BLACK_LUMA_MAX
        except Exception:  # noqa: BLE001 — odd frame, let it through
            return False

    def frames(self) -> Iterator[Frame]:
        """Frame iterator that survives camera warm-up instead of dying.

        Nearly every Windows camera returns a handful of empty `read()`s
        right after open (sensor/DirectShow settle time). The old loop
        `if not ok: break` quit on the FIRST empty frame, so real cameras
        looked dead and the app fell back to the synthetic demo. We now
        retry for a few seconds, switch backends when a device only makes
        black frames, and raise a clear, device-specific error only if the
        camera truly never delivers.
        """
        cap = self._open()
        label = self.describe()
        if not cap.isOpened():
            raise RuntimeError(
                f"could not open {label} — no device at that index, or another "
                "app holds it (Zoom / OBS / Teams / NDI)")
        blank_since: float | None = None
        blank_budget_s = 6.0
        last_err = ""
        black_streak = 0
        black_backends: list[str] = []      # backends that only produced black
        while True:
            ok, bgr = False, None
            try:
                ok, bgr = cap.read()
            except Exception as exc:  # noqa: BLE001 — a dead capture retries until the budget runs out
                ok, last_err = False, str(exc)
            if ok and self._is_black(bgr):
                # count solid black as NOT having a frame; never show it
                black_streak += 1
                if blank_since is None:
                    blank_since = time.time()
                elapsed_black = time.time() - blank_since
                if black_streak >= self.BLACK_STREAK_LIMIT and elapsed_black >= 1.5:
                    black_streak = 0
                    tried = set(black_backends) | {self.backend_name}
                    remaining = [n for _, n in self._backend_order()
                                 if n not in tried]
                    if remaining:
                        if elapsed_black < blank_budget_s - 1.5:
                            black_backends.append(self.backend_name)
                            print(f"[morphcast] {label}: {self.BLACK_STREAK_LIMIT} black "
                                  f"frames on {self.backend_name} — switching backend",
                                  flush=True)
                            try:
                                cap.release()
                            except Exception:  # noqa: BLE001
                                pass
                            self._cap = None
                            cap = self._open(exclude=tuple(black_backends))
                    elif elapsed_black >= 3.0:
                        raise RuntimeError(
                            f"{label} delivers only black frames on every backend "
                            f"({', '.join(sorted(tried))}) — another app is likely "
                            "holding it (Zoom / OBS / Teams / NDI), or the driver "
                            "needs the camera unplugged and replugged")
                continue
            if ok:
                black_streak = 0
                blank_since = None
                yield Frame(image=bgr, meta={"ts": time.time()})
                continue
            now = time.time()
            if blank_since is None:
                blank_since = now
            elif now - blank_since > blank_budget_s:
                detail = f" (last error: {last_err})" if last_err else ""
                if black_backends:
                    detail = (f" (only black frames on: "
                              f"{', '.join(dict.fromkeys(black_backends))})")
                raise RuntimeError(
                    f"{label} delivered no frames in {blank_budget_s:.0f}s "
                    f"({self.backend_name} backend){detail} — close other apps "
                    "using it (Zoom / OBS / Teams / NDI), or pick another camera")
            time.sleep(0.04)

    def describe(self) -> str:
        """Human label for error messages: camera index + device name when known."""
        if not isinstance(self.index, int):
            return f"source {self.index}"
        names = dshow_camera_names()
        name = names[self.index] if 0 <= self.index < len(names) else ""
        return f"camera {self.index}" + (f" ({name})" if name else "")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class OBSVirtualCamSource(WebcamSource):
    """OBS Virtual Camera presents itself as a normal capture device —
    point it at the OBS camera index on your machine."""

    def __init__(self, index: int = 1, **kwargs) -> None:
        super().__init__(index=index, **kwargs)


# ── camera discovery: (index, human-readable name) pairs ─────────────

# Known virtual-camera products whose drivers are notorious for breaking
# DirectShow index capture (the user's machine had NDI x4 + LiveSwap +
# ArxNova + LiveFaceSwap — DSHOW raised C++ exceptions for every index).
# Used only to PRESELECT a real camera first; every device stays listed.
VIRTUAL_MARKERS = ("ndi", "virtual", "obs ", "obs-", "obs camera", "liveswap",
                   "arxnova", "livefaceswap", "snap camera", "vcam", "manycore",
                   "e2esoft", "iriun", "droidcam", "morphcast camera")


def is_virtual_camera(name: str) -> bool:
    """Heuristic: True for software/webcam-hijacker devices, False for hardware."""
    low = (name or "").lower()
    return any(marker in low for marker in VIRTUAL_MARKERS)


# index → backend name that actually delivered frames during verification
_WORKING_BACKEND: dict[int, str] = {}


def note_working_backend(index: int, backend_name: str) -> None:
    _WORKING_BACKEND[index] = backend_name


def working_backend_for(index: int) -> str | None:
    """Backend name proven to work for this camera index, if we probed it."""
    return _WORKING_BACKEND.get(index)


def camera_backend() -> int:
    """OpenCV backend used for local camera indices.

    Windows defaults to DirectShow (fast open, stable device order that
    matches the names from dshow_camera_names). Override with the
    MORPHCAST_CAMERA_BACKEND env var: dshow | msmf | any | ffmpeg.
    """
    import cv2  # local import: optional dependency

    default = "dshow" if sys.platform == "win32" else "any"
    name = os.environ.get("MORPHCAST_CAMERA_BACKEND", default).strip().lower()
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF,
            "any": cv2.CAP_ANY, "ffmpeg": cv2.CAP_FFMPEG}.get(name, cv2.CAP_ANY)


_BACKEND_NAMES = None   # {cv2 backend id: human name}, built once


def _backend_names() -> dict[int, str]:
    global _BACKEND_NAMES
    if _BACKEND_NAMES is None:
        import cv2  # local import: optional dependency

        _BACKEND_NAMES = {cv2.CAP_DSHOW: "dshow", cv2.CAP_MSMF: "msmf",
                          cv2.CAP_ANY: "any", cv2.CAP_FFMPEG: "ffmpeg"}
    return _BACKEND_NAMES


def dshow_camera_names() -> list[str]:
    """DirectShow video-input device names, in device order (Windows).

    pygrabber is a tiny pure-Python wrapper around comtypes; when it is not
    installed (or this is not Windows) we return [] and the caller falls
    back to probing camera indices with OpenCV.
    """
    try:
        from pygrabber.dshow_graph import FilterGraph

        return [str(n).strip() for n in FilterGraph().get_input_devices()
                if str(n).strip()]
    except Exception:  # noqa: BLE001 — any comtypes/DirectShow hiccup → fallback
        return []


def camera_opens(index: int, settle_s: float = 1.0) -> bool:
    """True when OpenCV can actually grab one frame from a camera index.

    Two things the single-shot version got wrong on real machines:
    1. A single backend attempt — a driver that crashes DirectShow (NDI
       webcam is a known offender) made EVERY probe fail, so verified
       cameras vanished from the list and the app fell back to indices.
       We now try DSHOW → MSMF → CAP_ANY per device.
    2. A single `read()` right after open — most cameras return a few
       empty frames while the sensor settles, which read as "camera
       broken". We now retry reads for up to `settle_s` seconds.
    """
    try:
        import cv2  # local import: optional dependency
    except ImportError:
        return False
    backends = [camera_backend()]
    for other in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        if other not in backends:
            backends.append(other)
    for backend in backends:
        try:
            with _silent_opencv():
                cap = cv2.VideoCapture(index, backend)
                opened = cap.isOpened()
        except Exception:  # noqa: BLE001 — driver crash inside OpenCV: next backend
            continue
        if not opened:
            cap.release()
            continue
        try:
            with _silent_opencv():
                deadline = time.time() + settle_s
                while time.time() < deadline:
                    ok, _frame = cap.read()
                    if ok:
                        cap.release()
                        note_working_backend(index, _backend_names().get(backend, str(backend)))
                        return True
                    time.sleep(0.04)
        except Exception:  # noqa: BLE001 — a broken driver must not break listing
            pass
        cap.release()
    return False


def camera_devices(max_probe: int = 4, max_listed: int = 10) -> list[tuple[int, str]]:
    """Cameras actively available on this machine, as (OpenCV index, name).

    Windows: names come from DirectShow — 'Integrated Webcam', 'OBS Virtual
    Camera', 'Logitech ...' — in the same device order OpenCV walks with the
    DirectShow backend, so the name next to an index is the camera that
    index opens. Each named camera is verified with a real frame grab, so a
    device held hostage by another app drops off the list; if NONE can be
    opened the plain name list is still returned so you can try by hand.

    Without pygrabber (other OS / minimal install): probe indices
    0..max_probe-1 and keep only cameras that deliver a frame, labelled
    'Camera 0', 'Camera 1', ...
    """
    names = dshow_camera_names()[:max_listed]
    if names:
        usable = [(i, n) for i, n in enumerate(names) if camera_opens(i)]
        if usable:
            return usable
        return list(enumerate(names))
    devices: list[tuple[int, str]] = []
    for index in range(max_probe):
        if camera_opens(index):
            devices.append((index, f"Camera {index}"))
    return devices
