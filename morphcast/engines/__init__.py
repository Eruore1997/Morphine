"""Engine registry — the model chooser the desktop app reads.

Every entry marked local=True is open weights or plain CPU code. No API keys
anywhere. The single future exception is `lucy-api`, a reserved slot for the
hosted no-GPU version (off by design in the local build).

Numbers are honest ballparks for planning; paper-verified datapoints are
marked. The default pick is `rival-rt`: StreamDiffusion gives the per-frame
liveliness, Lucy Edit Dev gives identity-true edits, matte compositing keeps
the best of both.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import TransformEngine
from .lightweight import LightweightEngine


@dataclass(frozen=True)
class EngineInfo:
    label: str
    vram: str
    speed: str
    latency: str
    license: str
    note: str
    repo: str = ""
    realtime: bool = False
    recommended: bool = False
    local: bool = True
    reference: bool = False
    future: bool = False


ENGINE_INFO: dict[str, EngineInfo] = {
    "rival-rt": EngineInfo(
        label="Rival RT — StreamDiffusion + Lucy Edit (recommended)",
        vram="8–16 GB (both layers); 6–8 GB fluid-only",
        speed="20–40 fps fluid + identity edits every few seconds",
        latency="per frame + background keyframe clips",
        license="open source; Lucy layer non-commercial (Decart)",
        repo="stabilityai/sd-turbo + decart-ai/Lucy-Edit-1.1-Dev",
        note="The open-weight rival to Decart's hosted real-time Lucy: per-frame fluidity + identity-true keyframe edits, matte-composited. Each layer degrades gracefully to the baseline.",
        realtime=True,
        recommended=True,
    ),
    "lightweight": EngineInfo(
        label="Lightweight — no GPU (baseline)",
        vram="0 GB (CPU)",
        speed="~30 fps at 720p",
        latency="per frame, realtime",
        license="MIT (this repo)",
        note="Procedural backdrops, colour grades and reference-palette transfer on the person matte. Always works; test the pipeline here or run on machines without a discrete GPU.",
        realtime=True,
        reference=True,
    ),
    "streamdiffusion": EngineInfo(
        label="StreamDiffusion · SD-Turbo (per-frame)",
        vram="6–8 GB",
        speed="20–40 fps typical; up to 91 fps img2img on RTX 4090 (paper)",
        latency="per frame, realtime",
        license="open source",
        repo="stabilityai/sd-turbo",
        note="Always-on per-frame restyle. The realtime workhorse; weaker at identity-preserving outfit swaps than Lucy.",
        realtime=True,
    ),
    "lucy-edit": EngineInfo(
        label="Lucy Edit Dev — Decart, open weights",
        vram="16–24 GB fp16; less with fp8/GGUF quant or CPU offload",
        speed="one 81-frame edit per swap; playback continues while the next renders",
        latency="seconds–minutes per edit (GPU dependent)",
        license="non-commercial (Decart Lucy Edit Dev license)",
        repo="decart-ai/Lucy-Edit-1.1-Dev",
        note="Instruction-guided outfit/character/scene edits with motion preservation — the quality pick for swaps. Quantise (fp8/GGUF) or enable low-VRAM offload for smaller cards.",
    ),
    "ltx": EngineInfo(
        label="LTX-Video (distilled)",
        vram="10–12 GB",
        speed="keyframe morphs, ~1–2 s each",
        latency="per morph",
        license="open weights — see model card",
        repo="Lightricks/LTX-Video",
        note="Middle ground: faster than Lucy, more creative than SD-Turbo, but weaker identity preservation than Lucy Edit.",
    ),
    "qwen-edit": EngineInfo(
        label="Qwen Image Edit — reference-image engine",
        vram="16–20 GB fp16; ~10–14 GB with GGUF (Q5_0 ≈ 14.4 GB on disk)",
        speed="target plate rendered in the background; live loop palette-matches every frame",
        latency="seconds per plate (GPU dependent)",
        license="Apache-2.0",
        repo="Qwen/Qwen-Image-Edit-2509",
        note="The 'make me look like THIS picture' engine: edit your frame from an instruction plus the reference image (character / outfit / scene). True image conditioning, Apache license — no Lucy license worries.",
        reference=True,
    ),
    "lucy-api": EngineInfo(
        label="Lucy 2.0 API — future (hosted no-GPU version)",
        vram="cloud-side",
        speed="real-time on Decart's infra",
        latency="per frame, realtime",
        license="commercial API (per-second billing)",
        repo="decart.ai (API)",
        note="RESERVED SLOT, disabled in the local build by design. When Morphcast ships a hosted version for people without GPUs, this adapter flips on with an API key — no restructuring needed.",
        realtime=True,
        local=False,
        future=True,
    ),
}


def build_engine(engine_id: str, cfg) -> TransformEngine:
    """Instantiate an engine without importing torch up front."""
    if engine_id == "lightweight":
        return LightweightEngine(cfg.width, cfg.height)
    if engine_id == "rival-rt":
        from .rival_rt import RivalRTEngine

        return RivalRTEngine(cfg)
    if engine_id == "streamdiffusion":
        from .streamdiffusion_engine import StreamDiffusionEngine

        return StreamDiffusionEngine(
            model_id=cfg.model_id or "stabilityai/sd-turbo",
            width=cfg.width, height=cfg.height,
            acceleration=getattr(cfg, "acceleration", "sdpa"),
            guidance=cfg.guidance_scale,
        )
    if engine_id == "lucy-edit":
        from .lucy_edit import LucyEditEngine

        return LucyEditEngine(
            model_id=cfg.model_id,
            quantization=cfg.quantization,
            gguf_path=cfg.gguf_path,
            low_vram=cfg.low_vram,
            width=min(cfg.width, 832), height=480,
            num_frames=cfg.num_frames,
            guidance_scale=cfg.guidance_scale,
            refresh_seconds=cfg.refresh_seconds,
            fps=cfg.fps,
        )
    if engine_id == "ltx":
        from .ltx_engine import LTXEngine

        return LTXEngine(model_id=cfg.model_id or "Lightricks/LTX-Video", width=cfg.width, height=cfg.height)
    if engine_id == "qwen-edit":
        from .qwen_edit import QwenEditEngine

        return QwenEditEngine(
            model_id=cfg.model_id,
            quantization=cfg.quantization,
            gguf_path=cfg.gguf_path,
            low_vram=cfg.low_vram,
            width=cfg.width, height=cfg.height,
            refresh_seconds=cfg.refresh_seconds,
            guidance_scale=cfg.guidance_scale,
        )
    if engine_id == "lucy-api":
        from .lucy_api import LucyAPIEngine

        return LucyAPIEngine()
    raise ValueError(f"unknown engine: {engine_id}")


__all__ = ["ENGINE_INFO", "EngineInfo", "build_engine", "LightweightEngine"]
