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
    # quant file picked when GGUF is selected without an explicit path
    GGUF_FAMILY = "Lucy-Edit"
    PREFERRED_GGUF_QUANT = "Q4_K"
