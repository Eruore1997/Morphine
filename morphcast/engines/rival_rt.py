"""Rival RT — the open-weight answer to Lucy 2.0's real-time editing.

Two layers under one interface:

- Fluid layer: StreamDiffusion / SD-Turbo restyles every frame at 20-40 fps,
  so the look feels live.
- Identity layer: Lucy Edit Dev renders instruction-guided 81-frame edits in
  a background thread; its person pixels are matte-composited over the fluid
  output the moment a clip is ready, then refreshed every `refresh_seconds`.

Why this is the pick that best rivals Decart's hosted real-time Lucy:
Lucy 2.0's magic is identity-true outfit/character/scene edits at live speed.
No single open model does both yet — StreamDiffusion gives the speed but
drifts on identity, Lucy Edit Dev gives the identity but renders per clip.
Composing them (fluid per-frame + identity keyframes + matte authority +
the lip-sync guard) is the strongest open-weight rival, and every layer
degrades gracefully: no GPU / missing weights drops you to the lightweight
engine instead of crashing.
"""

from __future__ import annotations

import numpy as np

from ..stages import Frame
from .base import TransformEngine
from .lightweight import LightweightEngine


class RivalRTEngine(TransformEngine):
    name = "rival-rt"
    kind = "all"

    def __init__(self, cfg=None, on_status=None) -> None:
        from ..config import EngineConfig

        self.cfg = cfg or EngineConfig()
        self.on_status = on_status or (lambda msg: print(f"[morphcast] {msg}"))
        self._fluid = None          # StreamDiffusionEngine
        self._identity = None       # LucyEditEngine
        self._fallback = LightweightEngine(self.cfg.width, self.cfg.height)

    # ── loading ───────────────────────────────────────────────────────
    def load(self) -> None:
        cfg = self.cfg
        try:
            from .streamdiffusion_engine import StreamDiffusionEngine

            fluid = StreamDiffusionEngine(
                model_id=cfg.model_id or "stabilityai/sd-turbo",
                width=cfg.width, height=cfg.height,
                acceleration=getattr(cfg, "acceleration", "sdpa"),
                guidance=cfg.guidance_scale,
            )
            fluid.load()
            self._fluid = fluid
            self.on_status("rival-rt fluid layer ready (StreamDiffusion)")
        except Exception as exc:  # noqa: BLE001
            self.on_status(f"fluid layer unavailable ({exc}) — identity layer only")

        try:
            from .lucy_edit import LucyEditEngine

            identity = LucyEditEngine(
                model_id=cfg.model_id,
                quantization=cfg.quantization,
                gguf_path=cfg.gguf_path,
                low_vram=cfg.low_vram,
                width=min(cfg.width, 832), height=480,
                num_frames=cfg.num_frames,
                guidance_scale=cfg.guidance_scale,
                refresh_seconds=cfg.refresh_seconds,
                fps=cfg.fps,
                on_status=self.on_status,
            )
            identity.load()
            self._identity = identity
            self.on_status("rival-rt identity layer ready (Lucy Edit Dev)")
        except Exception as exc:  # noqa: BLE001
            self.on_status(f"identity layer unavailable ({exc}) — fluid layer only")

        if self._fluid is None and self._identity is None:
            self.on_status("rival-rt degraded to lightweight (no GPU layers loaded)")

    # ── live loop ─────────────────────────────────────────────────────
    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        if self._fluid is not None:
            try:
                out = self._fluid.transform(frame, prompt, strength * 0.6)
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"fluid layer failed ({exc}) — falling back")
                out = self._fallback.transform(frame, prompt, strength)
        else:
            out = frame

        if self._identity is not None:
            try:
                out = self._identity.transform(out, prompt, strength)
            except Exception as exc:  # noqa: BLE001
                self.on_status(f"identity layer failed ({exc}) — falling back")

        if self._fluid is None and self._identity is None:
            return self._fallback.transform(frame, prompt, strength)
        return out

    def set_reference(self, image_bgr) -> None:
        # Lucy Edit is instruction-only; the reference conditions the
        # lightweight fallback path used when no GPU layer is present.
        self._fallback.set_reference(image_bgr)

    def stats(self) -> dict:
        return {
            "engine": self.name,
            "fluid": self._fluid.name if self._fluid else "off",
            "identity": self._identity.name if self._identity else "off",
        }
