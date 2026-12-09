"""Lip sync for Morphcast.

Three complementary mechanisms:

1. Live guard (default, real-time, engine-agnostic, needs NO audio):
   ``LipSyncGuard`` tracks your mouth (and optionally eyes) in the ORIGINAL
camera frame and composites those pixels — feathered — back over the
   transformed output. Whatever model repaints you, your lip movements,
   expressions and blinks stay genuinely yours. This is what keeps a
   swapped character "speaking like you" at 30 fps on any GPU.

2. Mic-driven audio mode (``mic.py``, pick ANY microphone):
   ``AudioLipSync`` captures from the mic of your choice — laptop, USB,
headset, virtual cable — and produces a per-frame ``MouthState``
   (openness, speaking gate, rough viseme bucket). The state rides in
   ``Frame.meta["mouth_state"]`` for engines/adapters, drives the GUI level
meter, and feeds audio-driven models such as MuseTalk.

3. Audio-driven re-sync (optional, for rendered clips):
   ``audio_driven`` wraps MuseTalk (real-time, MIT) and LatentSync 1.6
   (offline diffusion, 18 GB VRAM) for re-syncing an edited clip to a voice
track — e.g. dubbing a pre-rendered Lucy edit clip.
"""

from .mic import AudioLipSync, MicCapture, MouthState, list_microphones, resolve_microphone
from .mouth import FaceRegions, MouthTracker
from .preserve import LipSyncGuard

__all__ = [
    "AudioLipSync",
    "MicCapture",
    "MouthState",
    "list_microphones",
    "resolve_microphone",
    "FaceRegions",
    "MouthTracker",
    "LipSyncGuard",
]
