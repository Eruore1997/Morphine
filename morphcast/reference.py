"""Reference-image support — "make me look like THIS".

Decart and Delulu let you drop in a picture of the character / outfit /
scene you want. Morphcast does the same locally:

- Heavy engines with native reference conditioning: `qwen-edit`
  (Qwen-Image-Edit-2509, Apache-2.0, accepts image + instruction) builds a
  target *plate* from your webcam frame + the reference, then the live loop
  colour-matches you toward that plate every frame.
- Lightweight engine (CPU): `palette_transfer` recolours the person matte
  toward the reference's luma-binned palette — a real, visible
  reference-driven effect with zero GPU — plus the v1.8 CPU **face swap**
  (see faceswap.py) that puts the reference person's face on you.

The reference image itself never leaves the machine.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np


def load_reference(path: str | Path, width: int | None = None,
                   height: int | None = None) -> np.ndarray | None:
    """Read a reference image (jpg/png) as BGR, optionally resized."""
    p = Path(path)
    if not p.exists():
        return None
    img = _imread(str(p))
    if img is None:
        return None
    if width and height and img.shape[:2] != (height, width):
        img = _resize(img, height, width)
    return img


def _imread(path: str) -> np.ndarray | None:
    try:
        import cv2  # optional dependency

        img = cv2.imread(path)  # BGR
        if img is not None:
            return img
    except Exception:  # noqa: BLE001
        pass
    # stdlib fallback so reference images work without opencv installed
    import struct
    import zlib
    from io import BytesIO

    try:
        from PIL import Image  # optional

        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))[..., ::-1].copy()
    except Exception:  # noqa: BLE001
        pass
    try:  # last resort: PNG via zlib (keeps the demo dependency-free)
        data = Path(path).read_bytes()
        if not data.startswith(b"\x89PNG"):
            return None
        pos, width_i, height_i, rows = 8, 0, 0, {}
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            tag = data[pos + 4:pos + 8]
            if tag == b"IHDR":
                width_i, height_i = struct.unpack(">II", data[pos + 8:pos + 16])
            elif tag == b"IDAT":
                rows.setdefault("idat", []).append(data[pos + 8:pos + 8 + length])
            pos += 12 + length
        if not width_i or "idat" not in rows:
            return None
        raw = zlib.decompress(b"".join(rows["idat"]))
        stride = width_i * 3 + 1
        img = np.zeros((height_i, width_i, 3), dtype=np.uint8)
        for y in range(height_i):
            row = raw[y * stride:(y + 1) * stride]
            img[y] = np.frombuffer(row[1:], dtype=np.uint8).reshape(width_i, 3)[..., ::-1]
        return img
    except Exception:  # noqa: BLE001
        return None


def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    yi = (np.linspace(0, img.shape[0] - 1, h)).astype(int)
    xi = (np.linspace(0, img.shape[1] - 1, w)).astype(int)
    return img[yi][:, xi]


def focus_reference(image_bgr: np.ndarray, margin: float = 0.5) -> np.ndarray:
    """Crop the reference to its subject so palettes describe the PERSON.

    v1.8 bug: palettes were built from the WHOLE reference image. A photo
    with a bright wall / screen around the person produced a white-grey
    palette, so the recolour washed the camera toward white and read as
    "nothing happened". Face crop (FaceMesh) when a face is detectable,
    generous margins to keep hair/shoulders; centre crop as fallback so
    the function always returns something usable.
    """
    h, w = image_bgr.shape[:2]
    bbox = None
    try:
        from .faceswap import detect_face_points

        pts = detect_face_points(image_bgr)
        if pts is not None:
            bbox = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    except Exception:  # noqa: BLE001 — focus is an optimisation, never a blocker
        bbox = None
    if bbox is None:
        cw, ch = max(1, int(w * 0.62)), max(1, int(h * 0.62))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        return image_bgr[y0:y0 + ch, x0:x0 + cw]
    x0, y0, x1, y1 = bbox
    fw, fh = (x1 - x0) * margin, (y1 - y0) * margin
    rx0 = max(0, int(x0 - fw))
    ry0 = max(0, int(y0 - fh))
    rx1 = min(w, int(x1 + fw) + 1)
    ry1 = min(h, int(y1 + fh) + 1)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return image_bgr
    return image_bgr[ry0:ry1, rx0:rx1]


def _luma(img01: np.ndarray) -> np.ndarray:
    return img01[..., 2] * 0.299 + img01[..., 1] * 0.587 + img01[..., 0] * 0.114


def build_palette(reference_bgr: np.ndarray, bins: int = 12) -> np.ndarray:
    """Mean BGR colour of the reference per luma bin (bins, 3) float 0..1."""
    ref = reference_bgr.astype(np.float32) / 255.0
    luma = _luma(ref)
    flat = ref.reshape(-1, 3)
    flat_luma = luma.reshape(-1)
    idx = np.clip((flat_luma * bins).astype(int), 0, bins - 1)
    palette = np.zeros((bins, 3), dtype=np.float32)
    for b in range(bins):
        sel = flat[idx == b]
        if len(sel):
            palette[b] = sel.mean(axis=0)
    # fill empty bins from neighbours
    filled = np.where(palette.sum(axis=1) > 0)[0]
    if len(filled) == 0:
        return np.full((bins, 3), 0.5, dtype=np.float32)
    for b in range(bins):
        if palette[b].sum() == 0:
            nearest = filled[np.argmin(np.abs(filled - b))]
            palette[b] = palette[nearest]
    return palette


def palette_transfer(person_bgr: np.ndarray, reference_bgr: np.ndarray | None = None,
                     matte: np.ndarray | None = None, bins: int = 12,
                     strength: float = 0.85,
                     palette: np.ndarray | None = None) -> np.ndarray:
    """Recolour the person toward the reference's palette, keeping shading.

    Luma bins of the reference give a target colour per brightness level;
    person pixels adopt that colour scaled by their own shading. This is the
    CPU-era stand-in for conditioning — the qwen-edit engine does the true
    reference-conditioned render on a GPU, and the v1.8 faceswap module does
    the literal identity swap on CPU.

    Pass a prebuilt ``palette`` (from ``build_palette`` on a FOCUSED crop)
    to skip rebuilding it every frame — the hot loop calls this 30×/s.
    """
    if palette is None:
        if reference_bgr is None:
            return person_bgr
        palette = build_palette(reference_bgr, bins)
    if strength <= 0:
        return person_bgr          # slider at zero = untouched camera picture
    img = person_bgr.astype(np.float32) / 255.0
    luma = _luma(img)
    idx = np.clip((luma * bins).astype(int), 0, bins - 1)
    target = palette[idx]                              # HxWx3 target colour
    target_luma = np.clip(_luma(target), 0.05, None)[..., None]
    shading = np.clip(luma / target_luma[..., 0], 0.0, 2.2)[..., None]
    recoloured = np.clip(target * shading, 0, 1)

    out = img * (1 - strength) + recoloured * strength
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    if matte is not None:
        m = np.clip(matte, 0, 1)[..., None]
        out = (person_bgr * (1 - m) + out * m).astype(np.uint8)
    return out


class ReferenceState:
    """Thread-safe holder for the current reference image."""

    def __init__(self) -> None:
        self._image: np.ndarray | None = None
        self._lock = threading.Lock()
        self.dirty = False

    def set(self, image: np.ndarray | None) -> None:
        with self._lock:
            self._image = image
            self.dirty = image is not None

    def set_path(self, path: str, width: int | None = None, height: int | None = None) -> bool:
        img = load_reference(path, width, height)
        if img is None:
            return False
        self.set(img)
        return True

    def clear(self) -> None:
        self.set(None)

    def get(self) -> np.ndarray | None:
        with self._lock:
            return self._image.copy() if self._image is not None else None
