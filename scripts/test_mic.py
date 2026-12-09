"""Self-check for the mic lip-state machinery — no audio device required.

Feeds synthetic audio straight into the PortAudio callback and verifies the
MouthState pipeline: silence gate, loudness -> openness, viseme buckets,
ring-buffer reads, and MuseTalk chunk wiring.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphcast.lipsync.mic import MicCapture, _viseme_from_centroid
from morphcast.config import PipelineConfig

def main() -> int:
    mic = MicCapture(selector="synthetic-test", samplerate=16000, block_ms=40, gate=0.02)
    sr = 16000
    t = np.arange(int(sr * 0.04), dtype=np.float32) / sr

    # 1. silence -> closed, not speaking
    mic._on_audio(np.zeros((t.size, 1), dtype=np.float32), t.size, None, None)
    s = mic.mouth_state()
    assert s.openness < 0.05 and not s.speaking and s.viseme == "sil", s
    print(f"silence    -> openness={s.openness:.3f} speaking={s.speaking} viseme={s.viseme}")

    # 2. loud low tone (rounded-lip proxy: low spectral centroid)
    for _ in range(12):
        mic._on_audio((0.3 * np.sin(2 * np.pi * 180 * t))[:, None], t.size, None, None)
    s = mic.mouth_state()
    assert s.speaking and s.openness > 0.5, s
    assert s.viseme in ("oo", "oh"), s
    print(f"low tone   -> openness={s.openness:.3f} speaking={s.speaking} viseme={s.viseme} level={s.level:.2f}")

    # 3. sibilant high-frequency burst -> 'ee' bucket
    for _ in range(12):
        mic._on_audio((0.3 * np.sin(2 * np.pi * 5000 * t))[:, None], t.size, None, None)
    s = mic.mouth_state()
    assert s.viseme == "ee", s
    print(f"hi tone    -> viseme={s.viseme}")

    # 4. release smoothing: silence decays openness, never below 0
    for _ in range(30):
        mic._on_audio(np.zeros((t.size, 1), dtype=np.float32), t.size, None, None)
    s = mic.mouth_state()
    assert s.openness < 0.2 and not s.speaking, s
    print(f"release    -> openness={s.openness:.3f}")

    # 5. ring buffer read
    buf = mic.read_audio(0.4)
    assert 0 < buf.size <= int(16000 * 0.4 * 1.2), buf.size
    print(f"buffer     -> read_audio(0.4s) returned {buf.size} float32 samples")

    # 6. MuseTalk adapter receives mic audio
    from morphcast.lipsync.audio_driven import MuseTalkLive

    mt = MuseTalkLive()
    mt.attach_mic(mic)
    chunk = mt._audio_chunk()
    assert chunk.dtype == np.float32 and chunk.size > 0
    print(f"musetalk   -> attached mic, _audio_chunk() = {chunk.size} samples")

    # 7. viseme buckets sanity
    assert _viseme_from_centroid(200) == "oo" and _viseme_from_centroid(6000) == "ee"

    # 8. config round-trip with mic section
    import json, tempfile, pathlib
    cfg_json = {"mic": {"enabled": True, "name": "voicemeeter", "samplerate": 48000},
                "lip_sync": True}
    p = pathlib.Path(tempfile.mkdtemp()) / "c.json"
    p.write_text(json.dumps(cfg_json))
    cfg = PipelineConfig.load(p)
    assert cfg.mic.enabled and cfg.mic.name == "voicemeeter" and cfg.mic.samplerate == 48000
    print("config     -> mic section round-trips (enabled, name, samplerate)")

    # 9. resolve_microphone: int / numeric str / name match / default
    from morphcast.lipsync.mic import resolve_microphone
    assert resolve_microphone(None) is None
    assert resolve_microphone("default") is None
    assert resolve_microphone(2) == 2
    assert resolve_microphone("7") == 7
    print("resolver   -> None/'default'/int/numeric-string OK")

    print("\nmic self-check: ALL PASSED")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
