"""LTX-Video adapter — keyframe-level morphs and environment generation.

LTX-Video is the better local choice when a swap can take a beat (1–2s) or
when you want a fully generated environment plate rather than a procedural
one. It runs the morph on a downsampled clip, then the pipeline reuses the
result until the next swap.

    pip install ltx-video torch  # CUDA build
    morphcast --engine ltx --source webcam
"""

from __future__ import annotations

import numpy as np

from ..model_source import mirror_model_id
from ..stages import Frame
from .base import TransformEngine


class LTXEngine(TransformEngine):
    name = "ltx"
    kind = "character"

    def __init__(self, model_id: str = "Lightricks/LTX-Video", height: int = 512, width: int = 768) -> None:
        self.model_id = mirror_model_id(model_id, "Lightricks/LTX-Video")
        self.height = height
        self.width = width
        self._pipe = None
        self._last_persona: str | None = None
        self._last_result: np.ndarray | None = None

    def load(self) -> None:
        import torch
        from diffusers import LTXPipeline  # heavy import on purpose

        dtype = torch.bfloat16
        if str(self.model_id).endswith(".safetensors"):
            # single-file checkpoint (e.g. ltxv-2b-0.9.8-distilled.safetensors
            # fetched by scripts/download_models.py)
            self._pipe = LTXPipeline.from_single_file(self.model_id, torch_dtype=dtype)
        else:
            # dtype (not torch_dtype): deprecated spelling, FutureWarning noise.
            # from_single_file above KEEPS torch_dtype — current diffusers still
            # takes the old kwarg there.
            self._pipe = LTXPipeline.from_pretrained(self.model_id, dtype=dtype)
        self._pipe.to("cuda")

    def transform(self, frame: Frame, prompt: str, strength: float = 0.7) -> Frame:
        if self._pipe is None:
            raise RuntimeError("engine not loaded — call load() first")

        # cache: a generated persona plate is reused until the prompt changes,
        # which is what makes a 1-2s generation usable inside a live loop
        if prompt != self._last_persona or self._last_result is None:
            h, w = frame.image.shape[:2]
            rgb = (frame.image[..., ::-1] / 127.5 - 1.0).astype(np.float32)
            out = self._pipe(
                prompt=prompt,
                image=rgb,
                num_inference_steps=8,
                guidance_scale=3.0,
                height=self.height,
                width=self.width,
            ).frames[0][-1]
            plate = np.asarray(out).astype(np.uint8)
            # nearest-neighbour upscale back to frame size
            yi = (np.linspace(0, plate.shape[0] - 1, h)).astype(int)
            xi = (np.linspace(0, plate.shape[1] - 1, w)).astype(int)
            self._last_result = plate[yi][:, xi][..., ::-1]
            self._last_persona = prompt

        result = self._last_result
        matte = frame.matte
        if matte is not None:
            m = matte[..., None]
            result = (frame.image * (1 - m) + result * m).astype(np.uint8)

        return Frame(image=result, matte=matte, meta={**frame.meta, "engine": self.name, "prompt": prompt})
