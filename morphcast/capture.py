"""Frame sources: webcam (OpenCV), synthetic (CPU-only demos), OBS virtual cam."""

from __future__ import annotations

import math
import time
from typing import Iterator

import numpy as np

from .stages import Frame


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

    def _open(self):
        if self._cap is None:
            import cv2  # local import: optional dependency

            self._cap = cv2.VideoCapture(self.index)
            if isinstance(self.index, int):
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        return self._cap

    def frames(self) -> Iterator[Frame]:
        cap = self._open()
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield Frame(image=bgr, meta={"ts": time.time()})

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class OBSVirtualCamSource(WebcamSource):
    """OBS Virtual Camera presents itself as a normal capture device —
    point it at the OBS camera index on your machine."""

    def __init__(self, index: int = 1, **kwargs) -> None:
        super().__init__(index=index, **kwargs)
