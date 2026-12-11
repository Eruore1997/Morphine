"""LipSyncGuard — keeps YOUR lips and expressions in the transformed frame.

The guard runs after any engine: it takes the mouth / eye ellipses found on
the original camera frame and composites the original pixels back over the
transformed output with feathered elliptical masks. Result: the character,
outfit or scene changes, but lip movements, blinks and expressions stay the
streamer's — the "still me while talking" guarantee, at full frame rate on
any hardware (a few numpy ops per frame, no model).
"""

from __future__ import annotations

import numpy as np

from ..stages import Frame
from .mouth import FaceRegions, MouthTracker


class LipSyncGuard:
    def __init__(self, width: int, height: int, preserve_eyes: bool = True,
                 feather: float = 0.45, strength: float = 1.0, enabled: bool = True) -> None:
        self.width = width
        self.height = height
        self.preserve_eyes = preserve_eyes
        self.feather = float(np.clip(feather, 0.05, 1.0))
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.enabled = enabled
        self.tracker = MouthTracker(width, height)
        self._mask_cache: dict[tuple, np.ndarray] = {}
        self.last_regions: FaceRegions | None = None

    # ── tracking ──────────────────────────────────────────────────────────
    def track(self, image_bgr: np.ndarray, matte: np.ndarray | None = None) -> FaceRegions | None:
        regions = self.tracker.regions(image_bgr, matte)
        self.last_regions = regions
        return regions

    # ── feathered ellipse mask (cached per geometry) ──────────────────────
    def _ellipse_mask(self, cx: float, cy: float, rx: float, ry: float,
                      shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        key = (int(cx), int(cy), int(rx), int(ry), h, w)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2)
        alpha = np.clip((1.0 - r) / self.feather, 0.0, 1.0)
        # keep the mask inside the frame even when the ellipse is clipped
        mask = alpha * self.strength
        if len(self._mask_cache) > 32:
            self._mask_cache.clear()
        self._mask_cache[key] = mask
        return mask

    # ── the guard itself ──────────────────────────────────────────────────
    def restore(self, transformed_bgr: np.ndarray, original_bgr: np.ndarray,
                regions: FaceRegions | None) -> np.ndarray:
        """Return transformed pixels with the original mouth (and eyes) blended in."""
        if not self.enabled or regions is None:
            return transformed_bgr
        h, w = transformed_bgr.shape[:2]
        out = transformed_bgr.astype(np.float32)
        orig = original_bgr.astype(np.float32)

        total = np.zeros((h, w), dtype=np.float32)
        acc = np.zeros_like(out)
        ellipses = [regions.mouth] + (regions.eyes if self.preserve_eyes else [])
        for (cx, cy, rx, ry) in ellipses:
            if rx <= 0 or ry <= 0 or not (0 <= cx < w and 0 <= cy < h):
                continue
            mask = self._ellipse_mask(cx, cy, rx, ry, (h, w))
            acc += mask[..., None] * orig
            total += mask
        covered = total > 0
        out[covered] = acc[covered] / np.maximum(total[covered][..., None], 1e-6)
        return np.clip(out, 0, 255).astype(np.uint8)

    def process(self, transformed: Frame, original: Frame) -> Frame:
        """Convenience for the live loop: track on the original, restore on the transform."""
        if not self.enabled:
            return transformed
        matte = original.matte
        if original.meta.get("matte_source") == "passthrough":
            # a full-frame passthrough matte is NOT face geometry — deriving
            # mouth/eye ellipses from it would paste a giant wrong region over
            # the output. FaceMesh (when mediapipe is installed) still tracks
            # normally; the matte-derived estimate gets None and no-ops.
            matte = None
        regions = self.track(original.image, matte)
        if regions is None:
            return transformed
        image = self.restore(transformed.image, original.image, regions)
        return Frame(image=image, matte=transformed.matte,
                     meta={**transformed.meta, "lip_guard": regions.source})
