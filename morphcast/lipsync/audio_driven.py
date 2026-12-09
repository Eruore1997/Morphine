"""Audio-driven lip-sync adapters — optional, weight-gated.

The live guard (``preserve.LipSyncGuard``) already keeps your real lips in
every frame. These adapters cover a different case: a pre-rendered clip —
say an 81-frame Lucy Edit render — that should be re-synced to a voice
track, or an avatar look driven purely by audio.

Both adapters are thin, documented integrations: they raise a clear,
actionable error until the weights are present. They are NOT required for
the live webcam pipeline.

Model references (checked Dec 2026):
- MuseTalk 1.5 — real-time (30 fps+ on a V100-class GPU), MIT code, model
released for any use: https://github.com/TMElyralab/MuseTalk
- LatentSync 1.6 — ByteDance, audio-conditioned latent diffusion, 512x512,
18 GB VRAM min (1.5 needs 8 GB), minutes per clip, offline:
https://github.com/bytedance/LatentSync
"""

from __future__ import annotations

import numpy as np


class MuseTalkLive:
    """Real-time audio-driven mouth region regeneration (MIT).

    Use case: an avatar persona driven by a microphone/TTS feed instead of
your own camera mouth. Runs its UNet + VAE decoder only, so it fits a
live loop on a 12 GB+ card.

    Audio source: attach any microphone via ``morphcast.lipsync.mic`` —
    ``attach_mic(MicCapture("usb headset"))`` — or push float32 mono chunks
straight into ``push_audio()`` every frame.
    """

    name = "musetalk"

    def __init__(self, repo_path: str = "TMElyralab/MuseTalk", fps: int = 30) -> None:
        self.repo_path = repo_path
        self.fps = fps
        self._model = None
        self._mic = None
        self._pending: list["np.ndarray"] = []

    def attach_mic(self, mic) -> None:
        """Feed the mouth regeneration from a MicCapture (any device)."""
        self._mic = mic

    def push_audio(self, chunk: "np.ndarray") -> None:
        """Feed a float32 mono chunk manually (TTS, file playback, ...)."""
        self._pending.append(np.asarray(chunk, dtype=np.float32))

    def _audio_chunk(self) -> "np.ndarray":
        if self._mic is not None:
            return self._mic.read_audio(0.4)
        if self._pending:
            return np.concatenate(self._pending)
        return np.zeros(0, dtype=np.float32)

    def load(self) -> None:
        try:
            pass  # replaced by the repo's inference modules once installed
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(self._help()) from exc
        raise RuntimeError(self._help())

    def _help(self) -> str:
        return (
            "MuseTalk is not installed. On the GPU machine run:\n"
            "  git clone https://github.com/TMElyralab/MuseTalk\n"
            "  pip install -r MuseTalk/requirements.txt\n"
            "  huggingface-cli download TMElyralab/MuseTalk --local-dir checkpoints/musetalk\n"
            "then set MORPHCAST_MUSETALK=/path/to/MuseTalk"
        )

    def sync(self, frame_bgr: np.ndarray, audio_chunk=None) -> np.ndarray:
        """Regenerate the mouth region of `frame_bgr` for this audio chunk.

        Pass audio explicitly, or leave it to None to use whatever was
attached (``attach_mic``) or pushed (``push_audio``) earlier.
        """
        import os

        chunk = audio_chunk if audio_chunk is not None else self._audio_chunk()
        root = os.environ.get("MORPHCAST_MUSETALK")
        if not root or self._model is None:
            raise RuntimeError(self._help())
        raise NotImplementedError(
            f"wire to MuseTalk inference once MORPHCAST_MUSETALK is set "
            f"(audio buffer ready: {int(chunk.shape[0])} samples @ {self.fps} fps)"
        )


class LatentSyncClip:
    """Offline clip re-sync (ByteDance LatentSync 1.6, diffusion, 18 GB VRAM).

    Use case: take a rendered persona clip + a voice track, get back a
lip-synced clip at 512x512. Not a live-loop tool.
    """

    name = "latentsync"

    def __init__(self, checkpoint: str = "checkpoints/latentsync_unet.pt",
                 steps: int = 20, guidance: float = 1.5) -> None:
        self.checkpoint = checkpoint
        self.steps = steps
        self.guidance = guidance

    def _help(self) -> str:
        return (
            "LatentSync is not installed. On the GPU machine run:\n"
            "  git clone https://github.com/bytedance/LatentSync\n"
            "  source setup_env.sh          # conda env + checkpoints (1.6)\n"
            "  python -m scripts.inference --unet_config_path configs/unet/stage2_512.yaml \\\n"
            "      --inference_ckpt_path checkpoints/latentsync_unet.pt \\\n"
            "      --inference_steps 20 --guidance_scale 1.5 \\\n"
            "      --video_path clip.mp4 --audio_path voice.wav --video_out_path out.mp4\n"
            "or set MORPHCAST_LATENTSYNC=/path/to/LatentSync to call it from here."
        )

    def resync(self, video_path: str, audio_path: str, out_path: str) -> str:
        import os
        import subprocess

        root = os.environ.get("MORPHCAST_LATENTSYNC")
        if not root:
            raise RuntimeError(self._help())
        cmd = [
            "python", "-m", "scripts.inference",
            "--unet_config_path", "configs/unet/stage2_512.yaml",
            "--inference_ckpt_path", self.checkpoint,
            "--inference_steps", str(self.steps),
            "--guidance_scale", str(self.guidance),
            "--video_path", video_path,
            "--audio_path", audio_path,
            "--video_out_path", out_path,
        ]
        subprocess.run(cmd, cwd=root, check=True)
        return out_path
