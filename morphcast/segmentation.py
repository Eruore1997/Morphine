"""Person matte provider — used when an engine should only touch the person.

MediaPipe selfie segmentation when the model is on disk; otherwise a clean
FULL-FRAME passthrough — never a fake shape.

Why the passthrough matters (v1.7 field report): the old fallback painted a
synthetic head+body ellipse over the real camera feed whenever
selfie_segmenter.tflite was missing, so users saw "that synthetic shape"
wrapped around their own camera picture. The matte now carries a
``matte_source`` marker in ``Frame.meta``:

  * ``"mediapipe"``   — real segmentation, background/scene swap is safe
  * ``"passthrough"`` — no segmentation available: engines must leave the
    camera image alone (colour grades only) and the lip guard must not
    derive face geometry from the matte.

The segmentation model itself (~0.25 MB, Google's official MediaPipe host
with litert-community / hf-mirror.com mirrors for region-blocked networks)
is located in several standard places and auto-downloaded once on first use,
so ``python -m morphcast`` gains real background swap without any manual step.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .stages import Frame

SEG_MODEL_FILENAME = "selfie_segmenter.tflite"
SEG_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "image_segmenter/selfie_segmenter/float16/latest/"
                 "selfie_segmenter.tflite")
# Why a list: the Google host above is unreachable from whole regions (a v1.9.3
# field report: the model stayed MISSING on every run because
# storage.googleapis.com never answered, and the status bar kept saying
# "clean camera passthrough"). Google's own mediapipe-samples now hand out
# this byte-identical file from the litert-community org on Hugging Face, and
# hf-mirror.com is the region-reachable front for the same repo. Same
# filename, same single person-confidence mask the Tasks ImageSegmenter
# returns — only the transport differs, semantics are unchanged.
SEG_MODEL_URLS = (
    SEG_MODEL_URL,
    "https://huggingface.co/litert-community/"
    "MediaPipe-ImageSegmenter-Selfie-Square/resolve/main/selfie_segmenter.tflite",
    "https://hf-mirror.com/litert-community/"
    "MediaPipe-ImageSegmenter-Selfie-Square/resolve/main/selfie_segmenter.tflite",
)
#: per-source timeout — a blocked host must stall one attempt, not the app
SEG_MODEL_TIMEOUT_S = 20
SEG_MODEL_MIN_BYTES = 100_000           # the real model is ~0.25 MB; smaller = error page

#: Frame.meta key marking where the matte came from ("mediapipe" | "passthrough")
MATTE_SOURCE = "matte_source"


# ── model discovery + one-time auto-download ─────────────────────────────

def _candidate_paths() -> list[Path]:
    """Every place selfie_segmenter.tflite may live, most specific first."""
    candidates: list[Path] = []
    env = os.environ.get("MORPHCAST_SEG_MODEL", "").strip()
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [
        here / SEG_MODEL_FILENAME,                    # inside the package
        here.parent / SEG_MODEL_FILENAME,             # project root (dev checkouts)
        here.parent / "models" / SEG_MODEL_FILENAME,  # staged offline installs
        Path.home() / ".morphcast" / "models" / SEG_MODEL_FILENAME,
    ]
    return candidates


def locate_segmenter() -> Path | None:
    """An existing, plausibly complete model file, or None."""
    for path in _candidate_paths():
        try:
            if path.is_file() and path.stat().st_size >= SEG_MODEL_MIN_BYTES:
                return path
        except OSError:            # unreadable home dir / broken symlink
            continue
    return None


def _seg_urls() -> list[str]:
    """Download sources in try order; MORPHCAST_SEG_MODEL_URL wins when set.

    The env override is the manual escape hatch when every built-in source is
    blocked: point it at any URL serving the model (or drop the file on disk
    and point MORPHCAST_SEG_MODEL at the path — locate_segmenter honours that).
    """
    custom = os.environ.get("MORPHCAST_SEG_MODEL_URL", "").strip()
    return ([custom] if custom else []) + list(SEG_MODEL_URLS)


def ensure_segmenter(progress=print) -> Path | None:
    """Find the segmentation model, downloading it once when missing.

    Tries every source in :data:`SEG_MODEL_URLS` (Google's host, then the
    official litert-community copy on Hugging Face, then hf-mirror.com for
    region-blocked networks) before giving up. Returns the path on success,
    None when every source failed — callers then run in clean passthrough
    mode instead of faking a matte. Never raises.
    """
    found = locate_segmenter()
    if found is not None:
        return found
    target = Path.home() / ".morphcast" / "models" / SEG_MODEL_FILENAME
    try:
        if target.exists() and target.stat().st_size < SEG_MODEL_MIN_BYTES:
            target.unlink()        # partial file from a killed download
        import urllib.parse
        import urllib.request

        target.parent.mkdir(parents=True, exist_ok=True)
        progress(f"[morphcast] person-segmentation model ({SEG_MODEL_FILENAME}, "
                 f"~0.25 MB) not on disk — downloading → {target}")
        tmp = target.with_suffix(".part")
        last_error = "no download source attempted"
        for url in _seg_urls():
            host = urllib.parse.urlsplit(url).netloc
            progress(f"[morphcast]   trying {host} …")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "morphcast"})
                with urllib.request.urlopen(req, timeout=SEG_MODEL_TIMEOUT_S) as resp, \
                        open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                if tmp.stat().st_size < SEG_MODEL_MIN_BYTES:
                    raise RuntimeError("downloaded file is too small to be the model")
                tmp.replace(target)
                progress(f"[morphcast] segmentation model ready (from {host}) — "
                         "background swap enabled")
                return target
            except Exception as exc:  # noqa: BLE001 — try the next mirror
                last_error = f"{exc.__class__.__name__}: {exc}"
                progress(f"[morphcast]   {host} failed — {last_error}")
        progress(f"[morphcast] segmentation model unavailable ({last_error}) — "
                 "running clean camera passthrough (background swap off). "
                 "Fix: re-run setup.bat (it retries every source), or set "
                 "MORPHCAST_SEG_MODEL to a local copy of selfie_segmenter.tflite")
        return None
    except Exception as exc:  # noqa: BLE001 — a missing model must never crash the app
        progress(f"[morphcast] segmentation model unavailable ({exc}) — "
                 "running clean camera passthrough (background swap off)")
        return None


class PersonMatte:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self._segmenter = None
        self._failed = False
        self._download_tried = False

    def _model_file(self) -> str | None:
        """Model path from disk, downloading once when missing; None if impossible."""
        path = locate_segmenter()
        if path is not None:
            return str(path)
        if not self._download_tried:
            self._download_tried = True
            path = ensure_segmenter(progress=print)
            if path is not None:
                return str(path)
        return None

    def _load(self):
        if self._segmenter is None and not self._failed:
            try:
                import mediapipe as mp

                model_path = self._model_file()
                if model_path is None:
                    self._failed = True
                    return None
                self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(
                    mp.tasks.vision.ImageSegmenterOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                        running_mode=mp.tasks.vision.RunningMode.VIDEO,
                        output_confidence_masks=True,
                    )
                )
            except Exception:  # noqa: BLE001 — no mediapipe / bad install → passthrough
                self._failed = True
        return self._segmenter

    def __call__(self, frame: Frame, timestamp_ms: int) -> Frame:
        h, w = frame.image.shape[:2]
        matte = frame.matte
        source = "passthrough"
        try:
            seg = self._load()
            if seg is not None:
                try:
                    import mediapipe as mp

                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=frame.image[..., ::-1])
                    result = seg.segment_for_video(mp_image, timestamp_ms)
                    if result.confidence_masks:
                        m = result.confidence_masks[0].numpy()  # HxW float
                        matte = self._fit_matte(m, h, w)
                        source = "mediapipe"
                except Exception:  # noqa: BLE001 — one bad inference never kills the loop
                    pass
            elif matte is None:
                matte = self._fallback(h, w)
                source = "passthrough"
            else:
                source = "passthrough"
        except Exception:  # noqa: BLE001 — the matte must NEVER kill the frame loop
            if matte is None:
                matte = np.ones((h, w), np.float32)
            source = "passthrough"
        return Frame(image=frame.image, matte=matte,
                     meta={**frame.meta, MATTE_SOURCE: source})

    @staticmethod
    def _fit_matte(m: np.ndarray, h: int, w: int) -> np.ndarray:
        if m.shape == (h, w):
            return m.astype(np.float32)
        yi = (np.linspace(0, m.shape[0] - 1, h)).astype(int)
        xi = (np.linspace(0, m.shape[1] - 1, w)).astype(int)
        return m[yi][:, xi].astype(np.float32)

    @staticmethod
    def _fallback(h: int, w: int) -> np.ndarray:
        """No segmentation available → FULL-FRAME passthrough matte.

        This deliberately replaces the old synthetic head+body ellipse: a fake
        shape composited over the real camera picture was reported as "that
        synthetic shape around my display". A full matte makes every engine
        keep the camera image intact (engines check ``Frame.meta[MATTE_SOURCE]``
        and skip background compositing for it).
        """
        return np.ones((h, w), np.float32)
