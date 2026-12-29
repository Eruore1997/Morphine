"""StreamDiffusion adapter — the stage-2 real-time upgrade.

Runs SD-Turbo / LCM img2img on every frame, masked to the person so only the
streamer is re-rendered and the environment stays crisp. Requires an NVIDIA
code; weights load lazily so importing this module never pulls torch.

    pip install streamdiffusion torch torchvision  # CUDA build
    morphcast --engine streamdiffusion --source webcam
"""

from __future__ import annotations

import os

import numpy as np

from ..model_source import mirror_model_id
from ..stages import Frame
from .base import TransformEngine


class StreamDiffusionEngine(TransformEngine):
    name = "streamdiffusion"
    kind = "character"

    def __init__(self, model_id: str = "stabilityai/sd-turbo", width: int = 512, height: int = 512,
                 acceleration: str = "tensorrt", guidance: float = 1.2) -> None:
        # resolves the official id through the configured HF mirror (if any);
        # local paths and custom repos pass through untouched
        self.model_id = mirror_model_id(model_id, "stabilityai/sd-turbo")
        self.width = width
        self.height = height
        self.acceleration = acceleration
        self.guidance = guidance
        self._pipe = None

    def load(self) -> None:
        from diffusers import AutoPipelineForImage2Image  # heavy import on purpose
        import torch

        dtype = torch.float16
        # safety_checker off on purpose: a 20-40 fps pipeline must not run a
        # 1.2 GB classifier, and leaving it to AUTO made diffusers fetch extra
        # components from the Hub AT LOAD TIME — on a rate-limited line that
        # sat at "0/5 [00:00<?, ?it/s]" and read as a hang (v1.9.2 report).
        # dtype (not torch_dtype): the old spelling is deprecated in diffusers
        # and filled the terminal with FutureWarnings on first load.
        kwargs = dict(dtype=dtype, safety_checker=None, requires_safety_checker=False)
        # Local first: setup.bat already placed the fp16 subset in models\hf,
        # so a finished install loads with the network unplugged. Only an
        # incomplete install falls back to the Hub — which then fetches just
        # the missing pieces (finished files are never re-downloaded).
        try:
            self._pipe = AutoPipelineForImage2Image.from_pretrained(
                self.model_id, variant="fp16", local_files_only=True, **kwargs)
        except Exception:  # noqa: BLE001 — no fp16 variant, partial weights, or local dir
            self._pipe = AutoPipelineForImage2Image.from_pretrained(self.model_id, **kwargs)
        self._pipe.to("cuda")
        try:
            self._pipe.unet = torch.compile(self._pipe.unet, mode="reduce-overhead", fullgraph=True)
        except Exception:
            pass  # compile is an optimisation, not a requirement

    def _to_tensor(self, image: np.ndarray) -> "np.ndarray":
        rgb = image[..., ::-1] / 127.5 - 1.0
        return rgb.astype(np.float32)

    def transform(self, frame: Frame, prompt: str, strength: float = 0.55) -> Frame:
        if self._pipe is None:
            raise RuntimeError("engine not loaded — call load() first")
        rgb = self._to_tensor(frame.image)
        out = self._pipe(
            prompt=prompt,
            image=rgb,
            strength=strength,
            guidance_scale=self.guidance,
            num_inference_steps=1,
        ).images[0]
        result = np.asarray(out).astype(np.uint8)[..., ::-1]  # back to BGR

        # keep the person matte authoritative: composite the generated pixels
        # only where the person is, so hair/edges stay stable
        matte = frame.matte
        if matte is not None:
            m = matte[..., None]
            result = (frame.image * (1 - m) + result * m).astype(np.uint8)

        return Frame(image=result, matte=frame.matte, meta={**frame.meta, "engine": self.name, "prompt": prompt})
