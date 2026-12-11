"""Lightweight engine — the CPU-friendly path that mirrors the browser demo.

No model download, no GPU: person matte compositing plus colour grades.
Environment swaps are procedural backdrops (same five scenes as the web app);
character and outfit swaps are masked colour grades. In production these are
the fallback when a diffusion engine fails to load.
"""

from __future__ import annotations

import math

import numpy as np

from ..stages import Frame
from ..reference import build_palette, focus_reference, palette_transfer
from .base import TransformEngine

PERSON_MEAN_LUMA = 0.35


def _luma(img: np.ndarray) -> np.ndarray:
    return img[..., 2] * 0.299 + img[..., 1] * 0.587 + img[..., 0] * 0.114


def _scene(name: str, h: int, w: int, t: float) -> np.ndarray:
    """Procedural environment backdrops (BGR uint8), matched to the web app."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h

    if name == "studio":
        base = np.stack([16 + 52 * v, 12 + 44 * v, 10 + 30 * v], axis=-1)
        grid = np.abs(((v * 10 - t * 0.12) % 1.0) - 0.5)
        lines = (grid > 0.47).astype(np.float32) * np.clip(1.0 - v, 0, 1)
        base += lines[..., None] * np.array([110, 90, 40], dtype=np.float32) * 0.45
        return np.clip(base, 0, 255).astype(np.uint8)

    if name == "neon-alley":
        img = np.zeros((h, w, 3), dtype=np.float32)
        img += np.array([30, 6, 16], dtype=np.float32)
        for i in range(5):
            x = int(w * (0.10 + i * 0.20))
            tint = [160, 40, 240] if i % 2 else [240, 220, 40]
            band = np.abs(xx - x) < w * 0.02
            img[band] = np.array(tint, dtype=np.float32)
        img += (np.random.rand(h, w, 1) * 12).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)

    if name == "nebula":
        n = (np.sin(u * 9 + t * 0.05) * 0.5 + 0.5) * (np.cos(v * 7 - t * 0.03) * 0.5 + 0.5)
        img = np.stack([60 + 90 * n, 20 + 40 * n, 90 + 120 * n], axis=-1)
        return np.clip(img, 0, 255).astype(np.uint8)

    if name == "emerald-forest":
        rays = (np.sin(u * 22 + t * 0.2) * 0.5 + 0.5) ** 3
        img = np.stack([20 + 30 * rays, 60 + 160 * rays, 40 + 90 * rays], axis=-1)
        return np.clip(img, 0, 255).astype(np.uint8)

    # deep-void
    stars = (np.random.rand(h, w) > 0.998).astype(np.float32)
    img = np.stack([6 + 210 * stars, 8 + 210 * stars, 20 + 210 * stars], axis=-1)
    return np.clip(img, 0, 255).astype(np.uint8)


def _grade(img: np.ndarray, persona: str) -> np.ndarray:
    """Masked colour grades for character / outfit personas (BGR float)."""
    x = img.astype(np.float32) / 255.0
    luma = _luma(x)

    if persona in ("original", "street"):
        return img

    if persona == "neon-ronin":
        out = np.floor(x * 4) / 4
        out = out * 0.82 + x * 0.18
        out[..., 0] += 0.10  # cyan lift (BGR blue channel)
        out[..., 1] += 0.16
    elif persona == "ghost-signal":
        shift = 3
        r = np.roll(x[..., 2], shift, axis=1)
        b = np.roll(x[..., 0], -shift, axis=1)
        out = x.copy()
        out[..., 2], out[..., 0] = r, b
        scan = (0.88 + 0.12 * np.sin(np.arange(x.shape[0]) * 1.6))[:, None, None]
        out = out * scan
    elif persona == "golden-idol":
        out = x * np.array([0.72, 0.98, 1.22], dtype=np.float32)
        out[..., 2] += 0.35 * np.clip(luma - 0.45, 0, 1)
    elif persona == "chrome-frost":
        duo = np.where(luma[..., None] > 0.5,
                       np.array([1.0, 0.92, 0.78], dtype=np.float32),
                       np.array([0.22, 0.10, 0.05], dtype=np.float32))
        out = x * 0.22 + duo * 0.78
    elif persona == "toon-pop":
        out = (np.floor(x * 3) / 3) * 0.88 + x * 0.12
    elif persona == "vhs-static":
        noise = np.random.rand(*x.shape[:2])[..., None]
        out = x * (0.85 + 0.3 * noise)
    elif persona == "golden-hour":
        out = x * np.array([0.76, 1.02, 1.28], dtype=np.float32)
        out[..., 2] += 0.10
    elif persona == "cyber-duotone":
        out = np.where(luma[..., None] > 0.44,
                       np.array([0.52, 0.16, 1.0], dtype=np.float32),
                       np.array([0.28, 0.32, 0.02], dtype=np.float32))
    else:
        out = x

    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class LightweightEngine(TransformEngine):
    """Matte compositing + procedural scenes + colour grades, numpy only.

    With a reference image set, the person is recoloured toward the
    reference's palette (see reference.palette_transfer) instead of the
    fixed look grade — the CPU stand-in for reference conditioning. The
    palette is built ONCE from the reference's subject (focus_reference:
    face crop, centre-crop fallback) and cached — building it per frame
    was both wasteful and, worse, averaged the background into the look.
    The literal face swap lives in morphcast.faceswap and runs in the
    Worker before this engine.
    """

    name = "lightweight"
    kind = "all"
    supports_reference = True

    #: look id -> (environment scene, colour grade)
    LOOK_MAP = {
        "original": ("studio", "original"),
        "neon-ronin": ("neon-alley", "neon-ronin"),
        "golden-idol": ("studio", "golden-idol"),
        "ghost-signal": ("studio", "ghost-signal"),
        "chrome-frost": ("deep-void", "chrome-frost"),
        "street-hoodie": ("studio", "original"),
        "nebula": ("nebula", "original"),
        "emerald-forest": ("emerald-forest", "original"),
    }
    SCENES = {"studio", "neon-alley", "nebula", "emerald-forest", "deep-void"}

    def __init__(self, width: int = 960, height: int = 540) -> None:
        self.width = width
        self.height = height
        self._t = 0.0
        self._reference = None
        self._palette = None          # cached from the focused reference crop

    def load(self) -> None:
        return None

    def set_reference(self, image_bgr) -> None:
        """Activate palette-transfer conditioning from a reference image.

        The palette comes from the subject crop, not the whole photo — a
        reference with a bright background must not wash the camera white.
        """
        if image_bgr is None:
            self._reference = None
            self._palette = None
            return
        self._reference = focus_reference(image_bgr)
        self._palette = build_palette(self._reference)

    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        self._t += 1.0 / 30.0
        img = frame.image
        h, w = img.shape[:2]

        if prompt in self.LOOK_MAP:
            scene_name, grade_id = self.LOOK_MAP[prompt]
        elif prompt in self.SCENES:
            scene_name, grade_id = prompt, "original"
        else:
            scene_name, grade_id = "studio", "original"

        if self._palette is not None:
            # A reference image applies on EVERY look — including Original.
            # It used to be gated behind `prompt != "original"`, so with the
            # default look a freshly picked reference changed nothing at all
            # and read as "the character swap doesn't work". Strength follows
            # the UI slider (0 = no recolour, 1 = full palette replacement).
            graded = palette_transfer(img, matte=None,
                                      strength=strength, palette=self._palette)
        else:
            graded = _grade(img, grade_id)

        matte = frame.matte
        if matte is None:
            matte = np.ones((h, w), dtype=np.float32)
        if matte.shape != (h, w):
            # nearest-neighbour resize without cv2
            yi = (np.linspace(0, matte.shape[0] - 1, h)).astype(int)
            xi = (np.linspace(0, matte.shape[1] - 1, w)).astype(int)
            matte = matte[yi][:, xi]

        # "passthrough" means NO real segmentation exists (PersonMatte found no
        # model). Compositing a procedural scene + rim light through a fake
        # matte was reported as "that synthetic shape around my display" — so
        # without a real matte we keep the actual camera picture: whole-frame
        # colour grade only, background swap and rim light stay off.
        if frame.meta.get("matte_source", "mediapipe") == "passthrough":
            return Frame(image=graded, matte=matte,
                         meta={**frame.meta, "engine": self.name,
                               "persona": prompt, "background": "off"})

        background = _scene(scene_name, h, w, self._t)
        alpha = np.clip(matte, 0, 1)[..., None]

        # rim light from the matte gradient
        gx = np.abs(np.roll(matte, 6, axis=1) - np.roll(matte, -6, axis=1))
        gy = np.abs(np.roll(matte, 6, axis=0) - np.roll(matte, -6, axis=0))
        edge = np.clip(gx + gy, 0, 1)[..., None]
        rim = edge * np.array([220, 200, 90], dtype=np.float32) * 0.55

        out = background.astype(np.float32) * (1 - alpha) + graded.astype(np.float32) * alpha
        out = out + rim * alpha
        out = np.clip(out, 0, 255).astype(np.uint8)

        return Frame(image=out, matte=matte, meta={**frame.meta, "engine": self.name,
                                                   "persona": prompt,
                                                   "background": scene_name})
