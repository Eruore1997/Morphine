"""Face-region tracking for the lip-sync guard.

MediaPipe FaceMesh when installed (468 landmarks); otherwise a matte-derived
geometric fallback: the head occupies the upper part of the person matte, and
face proportions give the mouth / eye boxes. The fallback keeps the guard
working on machines without mediapipe and in headless tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe FaceMesh landmark indices
_MOUTH_CORNERS = (61, 291)
_MOUTH_TOP = 13
_MOUTH_BOTTOM = 14
_EYE_CORNERS = ((33, 133), (362, 263))  # (left), (right)


@dataclass
class FaceRegions:
    """Elliptical regions to preserve, in pixel coordinates."""

    mouth: tuple[float, float, float, float]          # cx, cy, rx, ry
    eyes: list[tuple[float, float, float, float]]
    source: str = "fallback"                          # "facemesh" | "fallback"


class MouthTracker:
    """Per-frame mouth / eye localisation. Cheap enough to run at 30 fps."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._mesh = None
        self._failed = False

    # ── MediaPipe path ──────────────────────────────────────────
    def _load_mesh(self):
        if self._mesh is None and not self._failed:
            try:
                import mediapipe as mp

                self._mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.4,
                    min_tracking_confidence=0.4,
                )
            except Exception:  # noqa: BLE001 - mediapipe missing -> fallback
                self._failed = True
        return self._mesh

    def regions(self, image_bgr: np.ndarray, matte: np.ndarray | None = None) -> FaceRegions | None:
        h, w = image_bgr.shape[:2]
        mesh = self._load_mesh()
        if mesh is not None:
            try:
                import mediapipe as mp

                res = mesh.process(mp.Image(image_format=mp.ImageFormat.SRGB,
                                            data=image_bgr[..., ::-1]))
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark
                    return self._from_landmarks(lm, w, h)
            except Exception:  # noqa: BLE001
                pass
        return self._fallback(image_bgr, matte)

    @staticmethod
    def _ellipse(p1, p2, vertical) -> tuple[float, float, float, float]:
        cx = (p1[0] + p2[0]) / 2
        cy = (p1[1] + p2[1]) / 2
        rx = max(abs(p1[0] - p2[0]) / 2, 2.0)
        ry = max(abs(p1[1] - p2[1]) / 2, 2.0)
        if vertical:
            ry = max(ry * 2.2, rx * 0.55)
            rx = max(rx * 1.9, 4.0)
        else:
            rx = max(rx * 2.6, 4.0)
        return cx, cy, rx, ry

    def _from_landmarks(self, lm, w: int, h: int) -> FaceRegions:
        def px(idx: int) -> tuple[float, float]:
            return lm[idx].x * w, lm[idx].y * h

        c1, c2 = px(_MOUTH_CORNERS[0]), px(_MOUTH_CORNERS[1])
        top, bot = px(_MOUTH_TOP), px(_MOUTH_BOTTOM)
        mouth_w = max(abs(c1[0] - c2[0]), abs(top[0] - bot[0])) / 2
        mouth_h = abs(top[1] - bot[1])
        mouth = (min(c1[0], c2[0]) + mouth_w, (top[1] + bot[1]) / 2,
                 max(mouth_w * 1.9, 4.0), max(mouth_h * 2.6, mouth_w * 0.5, 3.0))
        eyes = [self._ellipse(px(a), px(b), vertical=False) for a, b in _EYE_CORNERS]
        return FaceRegions(mouth=mouth, eyes=eyes, source="facemesh")

    # ── geometric fallback (matte-derived) ──────────────────
    def _fallback(self, image_bgr: np.ndarray, matte: np.ndarray | None) -> FaceRegions | None:
        h, w = image_bgr.shape[:2]
        if matte is None or not matte.any():
            return None
        ys, xs = np.nonzero(matte > 0.5)
        if len(ys) < 40:
            return None
        top_y, bot_y = ys.min(), ys.max()
        head_h = max((bot_y - top_y) * 0.42, h * 0.12)
        head_cx = float(np.median(xs))
        mouth_cy = top_y + head_h * 0.78
        rx = max(head_h * 0.24, 5.0)
        ry = max(head_h * 0.11, 3.0)
        eye_ry = max(head_h * 0.09, 3.0)
        eye_rx = max(head_h * 0.17, 4.0)
        eye_cy = top_y + head_h * 0.42
        eyes = [
            (head_cx - rx * 1.15, eye_cy, eye_rx, eye_ry),
            (head_cx + rx * 1.15, eye_cy, eye_rx, eye_ry),
        ]
        return FaceRegions(mouth=(head_cx, mouth_cy, rx, ry), eyes=eyes, source="fallback")
