"""Morphcast — real-time persona pipeline for live streams.

Local desktop app: capture → matte → transform → lip guard → output.
Pluggable transform engines (all local open weights), reference-image
conditioning, lip-sync guard, virtual camera / MJPEG outputs, a latency
calculator, and owner-signed time-limited license keys (one device at a
time). Compute splits three ways: this computer, a self-hosted cloud GPU
worker (morphcast.cloud_worker), or a hosted API — no accounts, no chat.
"""

__version__ = "1.9.0"
