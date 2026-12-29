"""Qwen-Image-Edit adapter — the reference-image engine.

Qwen-Image-Edit-2509 (Apache-2.0) is the local answer to Decart/Delulu's
"drop in a picture of what I want to become" feature: it edits an image
from an instruction PLUS up to three reference images, so a photo of the
character, outfit or scene becomes the actual target look.

How it fits a live loop (single-image model, not a video model):
1. Background thread renders a target *plate* from your latest webcam frame
   + the reference image + the instruction (re-rendered on prompt/reference
   change, and every `refresh_seconds`).
2. Per frame:
   - outfit/character looks -> your live person matte is colour-matched to
     the plate (palette transfer), so the look follows you in real time;
   - environment looks -> the plate IS the background, your person stays
     untouched.
3. Until the first plate is ready you see the lightweight engine's grade —
   the loop never stalls.

Quantisation: GGUF quants of the 20B transformer exist (e.g.
QuantStack/Qwen-Image-Edit-GGUF, Q5_0 = 14.4 GB on disk) — select
quantization = gguf and pass the file path. fp8 via torchao also works.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..config import looks_table
from ..model_source import mirror_model_id
from ..stages import Frame
from ..reference import build_palette
from .base import TransformEngine
from .lightweight import LightweightEngine


class QwenEditEngine(TransformEngine):
    name = "qwen-edit"
    kind = "all"
    supports_reference = True
    DEFAULT_MODEL = "Qwen/Qwen-Image-Edit-2509"
    # quant file picked when GGUF is selected without an explicit path
    GGUF_FAMILY = "Qwen-Image-Edit"
    PREFERRED_GGUF_QUANT = "Q4_K_M"

    def __init__(self, model_id: str = "", quantization: str = "none", gguf_path: str = "",
                 low_vram: bool = False, width: int = 960, height: int = 540,
                 refresh_seconds: float = 8.0, guidance_scale: float = 4.0,
                 on_status=None) -> None:
        # official default resolves through the configured HF mirror (if any);
        # local paths and custom repos pass through untouched
        self.model_id = mirror_model_id(model_id, self.DEFAULT_MODEL)
        self.quantization = quantization
        self.gguf_path = gguf_path
        self.low_vram = low_vram
        self.width = width
        self.height = height
        self.refresh_seconds = refresh_seconds
        self.guidance_scale = guidance_scale
        self.on_status = on_status or (lambda msg: None)

        self._pipe = None
        self._reference: np.ndarray | None = None
        self._plate: np.ndarray | None = None       # latest edited target (BGR)
        self._plate_palette: np.ndarray | None = None
        self._plate_kind = "outfit"
        self._last_prompt: str | None = None
        self._last_render = 0.0
        self._rendering = False
        self._dirty = False
        self._lock = threading.Lock()
        self._fallback = LightweightEngine(width, height)

    # ── loading ───────────────────────────────────────────────────────────
    def load(self) -> None:
        import torch

        self.on_status(f"loading {self.model_id}…")
        kwargs: dict = {}
        if self.quantization == "gguf":
            if not self.gguf_path:
                # auto-locate a downloaded GGUF in the Hugging Face cache —
                # the GUI has no path box, so "GGUF + setup.bat downloaded the
                # weights" must just work without a config file
                from ..model_source import find_cached_gguf

                found = find_cached_gguf(self.GGUF_FAMILY, self.PREFERRED_GGUF_QUANT)
                if found is None:
                    raise ValueError(
                        "GGUF selected but no Qwen Edit .gguf file is on disk yet — "
                        "run setup.bat (or: python scripts/download_models.py --tier gguf), "
                        "or pass a file with --gguf-path / morphcast.json gguf_path")
                self.gguf_path = str(found)
                self.on_status(f"gguf file: {found.name} ({found.stat().st_size / 1e9:.1f} GB)")
            from diffusers import GGUFQuantizationConfig, QwenImageTransformer2DModel

            transformer = QwenImageTransformer2DModel.from_single_file(
                self.gguf_path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            )
            kwargs["transformer"] = transformer
        try:
            from diffusers import QwenImageEditPlusPipeline

            # dtype (not torch_dtype): deprecated spelling, FutureWarning noise
            self._pipe = QwenImageEditPlusPipeline.from_pretrained(
                self.model_id, dtype=torch.bfloat16, **kwargs)
        except ImportError:
            # older diffusers: 2509 needs the Plus pipeline; fall back to the
            # single-image pipeline (reference ignored with a warning)
            from diffusers import QwenImageEditPipeline

            self._pipe = QwenImageEditPipeline.from_pretrained(
                self.model_id, dtype=torch.bfloat16, **kwargs)
            self.on_status("diffusers lacks QwenImageEditPlusPipeline — reference images ignored")
        if self.low_vram:
            self._pipe.enable_model_cpu_offload()
        else:
            self._pipe.to("cuda")
        self.on_status(f"{self.name} ready")

    # ── reference ─────────────────────────────────────────────────────────
    def set_reference(self, image_bgr) -> None:
        with self._lock:
            self._reference = image_bgr
            self._dirty = image_bgr is not None

    # ── live loop ─────────────────────────────────────────────────────────
    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        look = looks_table().get(prompt)
        kind = look["kind"] if look else "outfit"
        h, w = frame.image.shape[:2]

        with self._lock:
            ref = self._reference
            prompt_changed = (prompt, kind) != (self._last_prompt, self._plate_kind)
            due = (time.monotonic() - self._last_render) > self.refresh_seconds

        if (self._pipe is not None and not self._rendering
                and (prompt_changed or due or self._dirty)):
            self._last_prompt = prompt
            self._plate_kind = kind
            self._dirty = False
            self._last_render = time.monotonic()
            self._start_render(frame.image.copy(), prompt, kind, ref)

        with self._lock:
            plate, palette = self._plate, self._plate_palette

        if palette is not None and kind != "environment":
            # outfit / character: colour-match the live person to the plate
            recoloured = self._match_person(frame.image, palette)
            matte = frame.matte
            if matte is not None:
                m = np.clip(matte, 0, 1)[..., None]
                recoloured = (frame.image * (1 - m) + recoloured * m).astype(np.uint8)
            return Frame(image=recoloured, matte=frame.matte,
                         meta={**frame.meta, "engine": self.name, "plate": True})

        if plate is not None and kind == "environment":
            # environment: the plate is the new world, person stays live
            bg = plate if plate.shape[:2] == (h, w) else self._resize(plate, h, w)
            matte = frame.matte
            if matte is not None:
                m = np.clip(matte, 0, 1)[..., None]
                out = (bg.astype(np.float32) * (1 - m) + frame.image * m).astype(np.uint8)
            else:
                out = bg
            return Frame(image=out, matte=frame.matte,
                         meta={**frame.meta, "engine": self.name, "plate": True})

        # plate not ready (or engine degraded) — lightweight so the loop flows
        out = self._fallback.transform(frame, prompt, strength)
        return out

    @staticmethod
    def _match_person(image_bgr: np.ndarray, palette: np.ndarray) -> np.ndarray:
        img = image_bgr.astype(np.float32) / 255.0
        luma = img[..., 2] * 0.299 + img[..., 1] * 0.587 + img[..., 0] * 0.114
        bins = palette.shape[0]
        idx = np.clip((luma * bins).astype(int), 0, bins - 1)
        target = palette[idx]
        tl = np.clip((target * np.array([0.114, 0.587, 0.299])).sum(axis=-1), 0.05, None)[..., None]
        shading = np.clip(luma / tl, 0.0, 2.2)[..., None]
        out = np.clip(target * shading * 255.0, 0, 255).astype(np.uint8)
        return out

    # ── background plate render ───────────────────────────────────────
    def _start_render(self, frame_bgr: np.ndarray, prompt: str, kind: str,
                      reference: np.ndarray | None) -> None:
        self._rendering = True
        self.on_status("rendering reference plate… (live loop continues)")

        def job() -> None:
            try:
                import torch
                from PIL import Image

                instruction = looks_table().get(prompt, {}).get("instruction", prompt)
                images = [Image.fromarray(frame_bgr[..., ::-1]).resize((832, 480))]
                if reference is not None:
                    images.append(Image.fromarray(reference[..., ::-1]).resize((832, 480)))
                text = (f"Edit the first image: {instruction} "
                        f"Use the second image strictly as the appearance reference. "
                        f"Preserve the person's pose, framing and identity.")
                with torch.inference_mode():
                    result = self._pipe(
                        prompt=text,
                        image=images,
                        height=480, width=832,
                        guidance_scale=self.guidance_scale,
                        num_inference_steps=8,
                    ).images[0]
                plate = np.asarray(result)[..., ::-1].astype(np.uint8)  # RGB->BGR
                with self._lock:
                    self._plate = plate
                    # palette from the plate's SUBJECT — the same
                    # focus_reference fix as the lightweight engine, so a
                    # bright plate background can't wash the person out
                    from ..reference import focus_reference

                    self._plate_palette = build_palette(focus_reference(plate))
                self.on_status("reference plate ready")
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"plate render failed: {exc}")
            finally:
                self._rendering = False

        threading.Thread(target=job, daemon=True).start()

    @staticmethod
    def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
        yi = (np.linspace(0, img.shape[0] - 1, h)).astype(int)
        xi = (np.linspace(0, img.shape[1] - 1, w)).astype(int)
        return img[yi][:, xi]
