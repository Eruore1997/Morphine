"""Lucy Edit Dev adapter — Decart's open-weight instruction-guided video editor.

Model: decart-ai/Lucy-Edit-1.1-Dev (~5B, Wan2.2 5B architecture, non-commercial
license). It edits short clips from plain-text instructions (outfit changes,
character replacement, scene transforms) while preserving motion and
composition, which is exactly the swap behaviour this app needs.

It is NOT a per-frame effect: one edit renders an 81-frame clip, which can
take from seconds to minutes depending on the GPU. This engine therefore
renders edits in a background thread and plays back the previous edited clip
live while the next one is being generated — swap quality first, latency
second. Use StreamDiffusion for per-frame realtime.

Loading follows the official model card: the Wan VAE must stay fp32 (bf16
output goes black) while the rest of the pipeline runs bf16 on CUDA.

Quantisation:
  fp8  — torchao float8 weight-only on the DiT (Ada/Hopper GPUs)
  gguf — pre-quantised DiT from e.g. befox/Lucy-Edit-Dev-GGUF via diffusers'
         GGUFQuantizationConfig; auto-located in the Hugging Face cache
  low_vram — diffusers CPU offload, trades speed for VRAM

Graceful degradation: until the first clip is ready (or without a GPU) the
lightweight engine drives the loop, so the camera never stalls.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..config import looks_table
from ..model_source import mirror_model_id
from ..stages import Frame
from .base import TransformEngine
from .lightweight import LightweightEngine


class LucyEditEngine(TransformEngine):
    name = "lucy-edit"
    kind = "all"
    DEFAULT_MODEL = "decart-ai/Lucy-Edit-1.1-Dev"
    # quant file picked when GGUF is selected without an explicit path
    GGUF_FAMILY = "Lucy-Edit"
    PREFERRED_GGUF_QUANT = "Q4_K"
    # the model card renders 832x480; Lucy edits are fixed to this window
    RENDER_WIDTH = 832
    RENDER_HEIGHT = 480
    CLIP_FPS = 16                # Wan2.2 clips play back at 16 fps

    def __init__(self, model_id: str = "", quantization: str = "none", gguf_path: str = "",
                 low_vram: bool = False, width: int = 832, height: int = 480,
                 num_frames: int = 81, guidance_scale: float = 5.0,
                 refresh_seconds: float = 8.0, fps: int = 30, on_status=None) -> None:
        # official default resolves through the configured HF mirror (if any);
        # local paths and custom repos pass through untouched
        self.model_id = mirror_model_id(model_id, self.DEFAULT_MODEL)
        self.quantization = quantization if quantization in ("none", "fp8", "gguf") else "none"
        self.gguf_path = gguf_path
        self.low_vram = low_vram
        self.width = width
        self.height = height
        self.num_frames = self._valid_frames(num_frames)
        self.guidance_scale = guidance_scale
        self.refresh_seconds = refresh_seconds
        self.fps = max(1, int(fps))
        self.on_status = on_status or (lambda msg: None)

        self._pipe = None
        self._ring: deque = deque(maxlen=self.num_frames)   # recent live frames (BGR)
        self._clip: list | None = None    # latest edited clip (list of BGR frames)
        self._clip_pos = 0.0              # fractional playback position
        self._clip_prompt: str | None = None
        self._last_prompt: str | None = None
        self._last_render = 0.0
        self._rendering = False
        self._dirty = False
        self._load_note = ""              # e.g. "fell back to cached GGUF"
        self._lock = threading.Lock()
        self._fallback = LightweightEngine(width, height)

    # ── loading ───────────────────────────────────────────────────────
    @staticmethod
    def _valid_frames(n: int) -> int:
        """Wan VAE needs num_frames = 4k + 1 (81 is the model card value)."""
        n = max(5, int(n))
        if (n - 1) % 4 != 0:
            n = ((n - 1) // 4) * 4 + 1
        return n

    @staticmethod
    def _import_pipeline_class():
        """Resolve LucyEditPipeline from the installed diffusers.

        Module-level helper (tests simulate a missing integration without
        torch or diffusers being present). The class first shipped in
        diffusers 0.38 — see the ImportError guidance below, which is what
        v1.9.1 machines actually hit: weights all FOUND on disk, engine
        still refusing to load because diffusers predated the Lucy merge.
        """
        from diffusers import LucyEditPipeline

        return LucyEditPipeline

    def _fp8_config(self):
        try:
            from torchao.quantization import Float8WeightOnlyConfig
        except ImportError as exc:
            raise RuntimeError(
                "fp8 quantization needs torchao — pip install torchao "
                "(Ada/Hopper GPUs), or pick No quantization / GGUF") from exc
        from diffusers import TorchAoConfig

        return TorchAoConfig(quant_type=Float8WeightOnlyConfig())

    def _resolve_gguf(self) -> Path:
        """Explicit path first, then the Hugging Face cache — like qwen-edit."""
        if self.gguf_path:
            path = Path(self.gguf_path)
            if not path.exists():
                raise ValueError(f"gguf_path does not exist: {path}")
            return path
        from ..model_source import find_cached_gguf as _find

        found = _find(self.GGUF_FAMILY, self.PREFERRED_GGUF_QUANT)
        if found is None:
            raise ValueError(
                "GGUF selected but no Lucy Edit .gguf file is on disk yet — "
                "run setup.bat (or: python scripts/download_models.py --tier gguf), "
                "or pass a file with --gguf-path / morphcast.json gguf_path")
        return found

    def _repo_on_disk(self) -> bool:
        """True when the fp16 repo is cached (config + weights present)."""
        from ..model_source import hub_cache_dir, mirror_repo_for

        base = hub_cache_dir()
        candidates = [self.model_id]
        mirrored = mirror_repo_for(self.DEFAULT_MODEL)
        if mirrored and mirrored != self.DEFAULT_MODEL:
            candidates.append(mirrored)
        for repo in candidates:
            snapshots = base / ("models--" + repo.replace("/", "--")) / "snapshots"
            if not snapshots.exists():
                continue
            for p in snapshots.rglob("*"):
                try:
                    if p.is_file() and p.stat().st_size > 50_000_000:
                        return True          # a real weight blob is cached
                except OSError:
                    continue
        return False

    def load(self) -> None:
        import torch

        try:
            pipeline_cls = self._import_pipeline_class()
        except ImportError as exc:
            raise RuntimeError(
                "LucyEditPipeline is missing from this diffusers install — it "
                "first shipped in diffusers 0.38. Fix WITHOUT touching the "
                "weights: re-run setup.bat (upgrades diffusers in place, never "
                "re-downloads models\\hf), or manually: "
                "pip install -U \"diffusers>=0.38\"") from exc

        self.on_status(f"loading {self.model_id}…")
        kwargs: dict = {}
        gguf_file: Path | None = None
        if self.quantization == "gguf":
            gguf_file = self._resolve_gguf()
        elif self.quantization == "none" and not self._repo_on_disk():
            # fp16 repo not on disk: a 34 GB hub download must never start
            # silently. If the GGUF tier was installed, use it and say so.
            try:
                gguf_file = self._resolve_gguf()
                self._load_note = "fp16 repo not on disk — using the cached GGUF"
                self.on_status(self._load_note)
            except ValueError:
                raise RuntimeError(
                    "Lucy Edit weights are not on disk — run setup.bat, or "
                    "python scripts/download_models.py --tier gguf (small GPUs) "
                    "or --tier keyframe (full fp16)") from None

        if gguf_file is not None:
            self.on_status(f"gguf file: {gguf_file.name} ({gguf_file.stat().st_size / 1e9:.1f} GB)")
            from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

            transformer = WanTransformer3DModel.from_single_file(
                str(gguf_file),
                quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16))
            kwargs["transformer"] = transformer
        elif self.quantization == "fp8":
            kwargs["quantization_config"] = self._fp8_config()

        # official recipe: Wan VAE stays fp32 — bf16 VAE output goes black
        from diffusers import AutoencoderKLWan

        # dtype (not torch_dtype): deprecated spelling, FutureWarning noise
        vae = AutoencoderKLWan.from_pretrained(
            self.model_id, subfolder="vae", dtype=torch.float32)
        self._pipe = pipeline_cls.from_pretrained(
            self.model_id, vae=vae, dtype=torch.bfloat16, **kwargs)
        if self.low_vram:
            self._pipe.enable_model_cpu_offload()
        else:
            self._pipe.to("cuda")
        self.on_status(f"{self.name} ready" + (f" ({self._load_note})" if self._load_note else ""))

    # ── live loop ─────────────────────────────────────────────────────
    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        # strength is accepted for the shared engine signature; Lucy is
        # instruction-guided, so it has no per-frame diffusion strength
        look = looks_table().get(prompt)
        kind = look["kind"] if look else "character"

        # keep the ring buffer fresh so the next edit sees current footage
        self._feed(frame.image)

        if kind == "identity":
            # the original look: the camera passes through untouched — never
            # spend GPU minutes re-editing "keep the person unchanged"
            return Frame(image=frame.image, matte=frame.matte,
                         meta={**frame.meta, "engine": self.name})

        if self._pipe is None:
            return self._fallback.transform(frame, prompt, strength)

        with self._lock:
            prompt_changed = prompt != self._last_prompt
            due = (time.monotonic() - self._last_render) > self.refresh_seconds
        if not self._rendering and (prompt_changed or due or self._dirty):
            self._last_prompt = prompt
            self._dirty = False
            self._last_render = time.monotonic()
            self._start_render(prompt)

        with self._lock:
            clip = self._clip
            pos = self._clip_pos
            self._clip_pos = pos + self.CLIP_FPS / self.fps   # real-time playback

        if clip:
            idx = int(pos) % len(clip)
            edited = clip[idx]
            h, w = frame.image.shape[:2]
            if edited.shape[:2] != (h, w):
                edited = self._resize(edited, h, w)
            if kind in ("character", "outfit") and frame.matte is not None:
                # matte authority: the person wears the edit, the room stays live
                m = np.clip(frame.matte, 0, 1)[..., None]
                out = (frame.image * (1 - m) + edited * m).astype(np.uint8)
            else:
                # environment / style looks: the edit IS the whole world
                out = edited
            return Frame(image=out, matte=frame.matte,
                         meta={**frame.meta, "engine": self.name,
                               "clip_frame": idx, "clip_len": len(clip)})

        # first edit still rendering — keep the loop alive on the baseline
        return self._fallback.transform(frame, prompt, strength)

    # ── clip plumbing ─────────────────────────────────────────────
    def _feed(self, image_bgr: np.ndarray) -> None:
        h, w = image_bgr.shape[:2]
        small = image_bgr if (h, w) == (self.RENDER_HEIGHT, self.RENDER_WIDTH) \
            else self._resize(image_bgr, self.RENDER_HEIGHT, self.RENDER_WIDTH)
        with self._lock:
            self._ring.append(small)

    def _start_render(self, prompt: str) -> None:
        self._rendering = True
        self.on_status("rendering identity edit… (the previous clip keeps playing)")
        with self._lock:
            frames = list(self._ring)
        threading.Thread(target=self._render_job, args=(frames, prompt),
                         daemon=True, name="lucy-edit-render").start()

    def _render_job(self, frames: list, prompt: str) -> None:
        try:
            import torch
            from PIL import Image

            if not frames:
                raise RuntimeError("no camera frames buffered yet for the edit")
            video = [Image.fromarray(f[..., ::-1]) for f in self._cycle(frames)]
            instruction = looks_table().get(prompt, {}).get("instruction", prompt)
            with torch.inference_mode():
                result = self._pipe(
                    prompt=instruction,
                    video=video,
                    negative_prompt="",
                    height=self.RENDER_HEIGHT,
                    width=self.RENDER_WIDTH,
                    num_frames=self.num_frames,
                    guidance_scale=self.guidance_scale,
                ).frames[0]
            clip = [np.ascontiguousarray(np.asarray(p).astype(np.uint8)[..., ::-1])
                    for p in result]                      # RGB -> BGR
            if not clip:
                raise RuntimeError("pipeline returned an empty clip")
            self._store_clip(clip, prompt)
            self.on_status(f"identity edit ready — {len(clip)} frames playing")
        except Exception as exc:  # noqa: BLE001 — the live loop must survive
            self.on_status(f"identity edit failed: {exc}")
        finally:
            self._rendering = False

    def _cycle(self, frames: list) -> list:
        """Exactly num_frames input frames — short rings loop back on themselves."""
        if len(frames) >= self.num_frames:
            return frames[-self.num_frames:]
        return [frames[i % len(frames)] for i in range(self.num_frames)]

    def _store_clip(self, clip: list, prompt: str) -> None:
        with self._lock:
            self._clip = clip
            self._clip_pos = 0.0
            self._clip_prompt = prompt

    @staticmethod
    def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
        yi = (np.linspace(0, img.shape[0] - 1, h)).astype(int)
        xi = (np.linspace(0, img.shape[1] - 1, w)).astype(int)
        return np.ascontiguousarray(img[yi][:, xi])

    def stats(self) -> dict:
        with self._lock:
            clip_len = len(self._clip) if self._clip else 0
        return {**super().stats(),
                "loaded": self._pipe is not None,
                "quantization": self.quantization,
                "rendering": self._rendering,
                "clip_frames": clip_len,
                "ring": len(self._ring)}
