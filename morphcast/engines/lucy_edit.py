"""Lucy Edit Dev adapter — Decart's open-weight instruction-guided video editor.

Model: decart-ai/Lucy-Edit-Dev (~5B, Wan2.2 5B architecture, non-commercial
license). It edits short clips from plain-text instructions (outfit changes,
character replacement, scene transforms) while preserving motion and
composition, which is exactly the swap behaviour this app needs.

It is NOT a per-frame effect: one edit renders an 81-frame clip, which can
take from seconds to minutes depending on the GPU. This engine therefore
renders edits in a background thread and plays back the previous edited clip
live while the next one is being generated — swap quality first, latency
second. Use StreamDiffusion for per-frame realtime.

Quantisation:
  fp8  — torchao float8 weight-only on the DiT (Ada/Hopper GPUs)
  gguf — pre-quantised DiT from e.g. befox/Lucy-Edit-Dev-GGUF via diffusers'
         GGUFQuantizationConfig (experimental; see README)
  low_vram — diffusers CPU offload, trades speed for VRAM
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from ..model_source import mirror_model_id
from ..stages import Frame
from .base import TransformEngine


class LucyEditEngine(TransformEngine):
    name = "lucy-edit"
    kind = "all"
    DEFAULT_MODEL = "decart-ai/Lucy-Edit-1.1-Dev"

    def __init__(self, model_id: str = "", quantization: str = "none", gguf_path: str = "",
                 low_vram: bool = False, width: int = 480, height: int = 832,
                 num_frames: int = 81, guidance_scale: float = 5.0,
                 refresh_seconds: float = 8.0, fps: int = 30,
                 on_status=None) -> None:
        # official default resolves through the configured HF mirror (if any);
        # local paths and custom repos pass through untouched
        self.model_id = mirror_model_id(model_id, self.DEFAULT_MODEL)
        self.quantization = quantization
        self.gguf_path = gguf_path
        self.low_vram = low_vram
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.guidance_scale = guidance_scale
        self.refresh_seconds = refresh_seconds
        self.fps = fps
        self.on_status = on_status or (lambda msg: print(f"[morphcast] {msg}"))

        self._pipe = None
        self._buffer: deque[np.ndarray] = deque(maxlen=num_frames)
        self._result_frames: deque[np.ndarray] = deque()   # playback queue (BGR)
        self._last_prompt: str | None = None
        self._last_render: float = 0.0
        self._editing = False
        self._lock = threading.Lock()
        self._matte_composite = False

    # ── loading ───────────────────────────────────────────────────────
    def load(self) -> None:
        import torch
        from diffusers import AutoencoderKLWan

        self.on_status(f"loading {self.model_id}…")
        vae = AutoencoderKLWan.from_pretrained(self.model_id, subfolder="vae", torch_dtype=torch.float32)

        if self.quantization == "gguf":
            if not self.gguf_path:
                raise ValueError("GGUF selected but no .gguf file given")
            from diffusers import GGUFQuantizationConfig
            from diffusers import WanTransformer3DModel

            transformer = WanTransformer3DModel.from_single_file(
                self.gguf_path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            )
            from diffusers import LucyEditPipeline

            self._pipe = LucyEditPipeline.from_pretrained(
                self.model_id, vae=vae, transformer=transformer, torch_dtype=torch.bfloat16
            )
        else:
            from diffusers import LucyEditPipeline

            self._pipe = LucyEditPipeline.from_pretrained(
                self.model_id, vae=vae, torch_dtype=torch.bfloat16
            )

        if self.quantization == "fp8":
            try:
                from torchao.quantization import float8_weight_only, quantize_

                quantize_(self._pipe.transformer, float8_weight_only())
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"fp8 unavailable ({exc}) — running in bf16")

        if self.low_vram:
            self._pipe.enable_model_cpu_offload()
        else:
            self._pipe.to("cuda")
        self.on_status(f"{self.name} ready")

    # ── live-loop interface (never blocks) ────────────────────────────
    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        from ..config import looks_table

        look = looks_table().get(prompt)
        instruction = look["instruction"] if look else prompt  # custom text passes through
        self._matte_composite = bool(look["matte_composite"]) if look else False
        with self._lock:
            self._buffer.append(frame.image.copy())
            prompt_changed = instruction != self._last_prompt
            due = (time.monotonic() - self._last_render) > self.refresh_seconds

        if not self._editing and (prompt_changed or due) and self._pipe is not None:
            self._last_prompt = instruction
            self._last_render = time.monotonic()
            self._start_edit(instruction)

        with self._lock:
            if self._result_frames:
                shown = self._result_frames.popleft()
                self._result_frames.appendleft(shown)  # keep the clip looping
                self._result_frames.rotate(-1)
            else:
                shown = frame.image
        return self._composite(frame, shown)

    def _composite(self, frame: Frame, edited: np.ndarray) -> Frame:
        h, w = frame.image.shape[:2]
        if edited.shape[:2] != (h, w):
            edited = self._resize(edited, h, w)
        matte = frame.matte
        if self._matte_composite and matte is not None:
            m = np.clip(matte, 0, 1)[..., None]
            if m.shape[:2] != (h, w):
                m = self._resize(m, h, w)[..., None] if m.ndim == 2 else m
            out = frame.image * (1 - m) + edited * m
            return Frame(image=np.clip(out, 0, 255).astype(np.uint8), matte=frame.matte, meta=frame.meta)
        return Frame(image=edited.astype(np.uint8), matte=frame.matte, meta=frame.meta)

    # ── background edit ───────────────────────────────────────────────
    def _start_edit(self, prompt: str) -> None:
        with self._lock:
            window = list(self._buffer)
        if len(window) < 2:
            return
        self._editing = True
        self.on_status("rendering Lucy edit… (live playback continues)")
        t0 = time.monotonic()

        def job() -> None:
            try:
                import torch
                from PIL import Image

                frames = [Image.fromarray(f[..., ::-1]).resize((self.width, self.height)) for f in window]
                out = self._pipe(
                    prompt=prompt,
                    video=frames,
                    negative_prompt="",
                    height=self.height,
                    width=self.width,
                    num_frames=self.num_frames,
                    guidance_scale=self.guidance_scale,
                ).frames[0]
                edited = [np.asarray(f)[..., ::-1].astype(np.float32) for f in out]
                with self._lock:
                    self._result_frames.clear()
                    self._result_frames.extend(edited)
                self.on_status(f"edit ready in {time.monotonic() - t0:.0f}s — playing back")
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"Lucy edit failed: {exc}")
            finally:
                self._editing = False

        threading.Thread(target=job, daemon=True).start()

    @staticmethod
    def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
        yi = (np.linspace(0, img.shape[0] - 1, h)).astype(int)
        xi = (np.linspace(0, img.shape[1] - 1, w)).astype(int)
        return img[yi][:, xi]
