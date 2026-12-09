"""Person matte provider — used when an engine should only touch the person.

MediaPipe selfie segmentation when installed; otherwise a soft centre mask.
Lazily imported so the desktop app runs without mediapipe.
"""

from __future__ import annotations

import numpy as np

from .stages import Frame


class PersonMatte:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._segmenter = None
        self._failed = False

    def _load(self):
        if self._segmenter is None and not self._failed:
            try:
                import os

                import mediapipe as mp

                model_path = os.environ.get("MORPHCAST_SEG_MODEL", "selfie_segmenter.tflite")
                self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(
                    mp.tasks.vision.ImageSegmenterOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                        running_mode=mp.tasks.vision.RunningMode.VIDEO,
                        output_confidence_masks=True,
                    )
                )
            except Exception:
                self._failed = True
        return self._segmenter

    def __call__(self, frame: Frame, timestamp_ms: int) -> Frame:
        h, w = frame.image.shape[:2]
        matte = frame.matte
        seg = self._load()
        if seg is not None:
            try:
                import mediapipe as mp

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image[..., ::-1])
                result = seg.segment_for_video(mp_image, timestamp_ms)
                if result.confidence_masks:
                    m = result.confidence_masks[0].numpy()  # HxW float
                    if m.shape != (h, w):
                        yi = (np.linspace(0, m.shape[0] - 1, h)).astype(int)
                        xi = (np.linspace(0, m.shape[1] - 1, w)).astype(int)
                        m = m[yi][:, xi]
                    matte = m.astype(np.float32)
            except Exception:
                matte = matte if matte is not None else self._fallback(h, w)
        elif matte is None:
            matte = self._fallback(h, w)
        return Frame(image=frame.image, matte=matte, meta=frame.meta)

    @staticmethod
    def _fallback(h: int, w: int) -> np.ndarray:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        head = ((xx - w / 2) / (w * 0.12)) ** 2 + ((yy - h * 0.32) / (h * 0.16)) ** 2 <= 1.0
        body = ((xx - w / 2) / (w * 0.30)) ** 2 + ((yy - h * 0.85) / (h * 0.42)) ** 2 <= 1.0
        m = (head | body).astype(np.float32)
        # soften the edge
        k = 9
        kernel = np.ones((k, k), np.float32) / (k * k)
        from numpy.lib.stride_tricks import sliding_window_view

        padded = np.pad(m, k // 2, mode="edge")
        m = sliding_window_view(padded, (k, k))[:h, :w].dot(kernel.reshape(-1))
        return np.clip(m, 0, 1)
