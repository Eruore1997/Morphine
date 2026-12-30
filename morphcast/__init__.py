"""Morphcast — real-time persona pipeline for live streams.

Local desktop app: capture → matte → transform → lip guard → output.
Pluggable transform engines (all local open weights), reference-image
conditioning, lip-sync guard, virtual camera / MJPEG outputs, a latency
calculator, and owner-signed time-limited license keys (one device at a
time). Compute splits three ways: this computer, a self-hosted cloud GPU
worker (morphcast.cloud_worker), or a hosted API — no accounts, no chat.
"""

__version__ = "1.9.4"

# First import wins the race against huggingface_hub: point the HF cache at
# <app>/models/hf and move any old user-profile cache in before torch,
# diffusers or the downloader ever resolve a path. Never raises.
from . import model_paths as _model_paths

_model_paths.startup()
