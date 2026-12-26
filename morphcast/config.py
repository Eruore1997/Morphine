"""Configuration for the Morphcast desktop pipeline.

Everything is plain dataclasses + JSON so the app stays dependency-light.
Override any field with a JSON config file:  morphcast --config morphcast.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class EngineConfig:
    """Which local model handles the transform, and how it is quantised."""

    engine: str = "rival-rt"             # rival-rt | lightweight | streamdiffusion | lucy-edit | ltx | qwen-edit
    model_id: str = ""                   # override per engine (e.g. decart-ai/Lucy-Edit-1.1-Dev)
    quantization: str = "none"           # none | fp8 | gguf   (gguf needs gguf_path)
    gguf_path: str = ""                  # local .gguf file for the Lucy/DiT transformer
    low_vram: bool = False               # diffusers CPU offload for 8-12GB cards
    width: int = 960
    height: int = 540
    fps: int = 30
    # diffusion knobs
    guidance_scale: float = 5.0
    strength: float = 0.55
    num_frames: int = 81                 # Lucy edit window (81 frames = best consistency)
    refresh_seconds: float = 8.0         # re-run an identity edit this often while a look is active


@dataclass
class OutputConfig:
    target: str = "preview"              # preview | virtualcam | frames | mjpeg
    virtualcam_device: str = "Morphcast Camera"   # name other apps see
    fps: int = 30
    frames_dir: str = "./frames"
    mjpeg_port: int = 8081               # http://host:8081/stream.mjpeg for OBS


@dataclass
class MicConfig:
    """Microphone for audio-driven lip sync — any input device on the machine.

    device = -1 and name = "" → system default mic. Otherwise `device` is the
    PortAudio index shown by `python -m morphcast --list-mics`, or `name` is a
    case-insensitive fragment of the device name (e.g. "usb", "headset",
    "voicemeeter", "blackhole"). Virtual cables work like any other mic.
    """

    enabled: bool = False          # off by default: the camera-based guard needs no audio
    device: int = -1               # PortAudio device index (-1 = default)
    name: str = ""                 # device-name fragment (used when device == -1)
    samplerate: int = 16_000
    block_ms: int = 40
    gate: float = 0.015            # speaking threshold (RMS)


@dataclass
class CloudConfig:
    """The rented GPU box running `python -m morphcast.cloud_worker`.

    compute = auto | local | cloud:
      auto  — probe both, the box wins when it has no local rival or ≥2 GB
              more VRAM (an equal 4090 at home saves the hourly bill);
      local — always this computer (the classic build);
      cloud — always the box (falls back to local while it is unreachable).
    """

    compute: str = "auto"                # auto | local | cloud
    endpoint: str = ""                   # http://<gpu-box>:8090 (worker base URL)
    token: str = ""                      # shared secret — same --token as the worker
    timeout_s: float = 4.0               # per-frame request timeout
    load_timeout_s: float = 900.0        # first /load can download GBs of weights
    probe_timeout_s: float = 2.5         # health probe (auto mode, Check button)
    jpeg_quality: int = 85               # frame compression on the wire
    prefer_cloud_margin_mb: int = 2048   # auto: cloud must beat local VRAM by this


@dataclass
class PipelineConfig:
    source: str = "webcam"               # webcam | synthetic
    camera_index: int = 0
    engine: EngineConfig = field(default_factory=EngineConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    mic: MicConfig = field(default_factory=MicConfig)
    cloud: CloudConfig = field(default_factory=CloudConfig)
    # lip-sync guard: keep your real lips/eyes in every transformed frame
    lip_sync: bool = True
    preserve_eyes: bool = True
    # reference image ("make me look like THIS")
    reference_image: str = ""

    @classmethod
    def load(cls, path: str | Path | None = None) -> "PipelineConfig":
        cfg = cls()
        if path:
            data = json.loads(Path(path).read_text())
            for key, value in data.items():
                if key == "engine" and isinstance(value, dict):
                    cfg.engine = EngineConfig(**{**asdict(cfg.engine), **value})
                elif key == "output" and isinstance(value, dict):
                    cfg.output = OutputConfig(**{**asdict(cfg.output), **value})
                elif key == "mic" and isinstance(value, dict):
                    cfg.mic = MicConfig(**{**asdict(cfg.mic), **value})
                elif key == "cloud" and isinstance(value, dict):
                    cfg.cloud = CloudConfig(**{**asdict(cfg.cloud), **value})
                elif hasattr(cfg, key):
                    setattr(cfg, key, value)
        return cfg

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def looks_table() -> dict[str, dict[str, Any]]:
    """Preset looks, written as Lucy-Edit-style instructions.

    Trigger words matter: Change (clothing), Replace (subject), Add (objects),
    Transform to (scene/style). matte_composite=True keeps the original
    background and only replaces the person pixels.
    """
    return {
        "original": {
            "instruction": "keep the person unchanged",
            "kind": "identity",
            "matte_composite": False,
        },
        "neon-ronin": {
            "instruction": ("Replace the person with a cyberpunk ronin in a black haori, "
                            "glowing cyan neon rim light, subtle toon shading, dark visor, "
                            "standing in the same pose"),
            "kind": "character",
            "matte_composite": True,
        },
        "golden-idol": {
            "instruction": ("Change the person's outfit into flowing golden ceremonial robes "
                            "with warm metallic highlights, soft bloom on the highlights, "
                            "identity and pose preserved"),
            "kind": "outfit",
            "matte_composite": True,
        },
        "ghost-signal": {
            "instruction": ("Change the footage to look like a degraded VHS tape recording, "
                            "chroma aberration, scanlines, soft bloom, 1990s camcorder look"),
            "kind": "style",
            "matte_composite": False,
        },
        "chrome-frost": {
            "instruction": ("Replace the person with a polished chrome ice sculpture of the "
                            "same pose, cold blue reflections, frost details, dark studio "
                            "background preserved"),
            "kind": "character",
            "matte_composite": True,
        },
        "street-hoodie": {
            "instruction": ("Change the person's clothes to an oversized black streetwear "
                            "hoodie with a grey beanie, natural fabric folds, neutral "
                            "colour grade, identity preserved"),
            "kind": "outfit",
            "matte_composite": True,
        },
        "nebula": {
            "instruction": ("Transform the background into a drifting purple nebula in deep "
                            "space with slowly moving stars, keep the person unchanged in "
                            "the foreground"),
            "kind": "environment",
            "matte_composite": False,
        },
        "emerald-forest": {
            "instruction": ("Transform the background into an emerald forest clearing with "
                            "god rays through the canopy, keep the person unchanged in the "
                            "foreground"),
            "kind": "environment",
            "matte_composite": True,
        },
    }
