# Cloud GPU backup — run Morphcast when your laptop can't

Two scenarios, both planned for:

1. **Laptop too weak for the big models** — keep the camera on the laptop,
   do the GPU work on a rented/second box.
2. **Laptop develops a fault** — the GPU box keeps your looks and output
   alive; OBS consumes the transformed stream over the network.

Nothing here is enabled automatically — you said you'll give the go-ahead
when the build and design feel right. This document exists so that "go" is
one afternoon, not a rewrite.

## Architecture

```
laptop                                GPU box (cloud or spare rig)
┌──────────────────────────┐          ┌─────────────────────────────┐
│ webcam                   │   MJPEG  │ Morphcast (Docker or venv)  │
│  └ scripts/              │ ───────▶ │  capture ← url:http://...   │
│     publish_camera.py    │  :8080   │  engine: rival-rt / lucy…   │
│                          │          │  lip-sync guard             │
│ OBS                      │ ◀─────── │  output:  mjpeg  :8081      │
│  Media Source:           │  MJPEG   └─────────────────────────────┘
│  :8081/stream.mjpeg      │
└──────────────────────────┘
```

- Camera out: `python scripts/publish_camera.py --port 8080`
- GPU box in/out:
  `python -m morphcast --headless --source url:http://<laptop-ip>:8080/stream.mjpeg --engine rival-rt --output mjpeg`
- OBS: add a **Media Source** with `http://<gpu-box>:8081/stream.mjpeg`
  (tick "local file: off"). Latency is ~0.2–0.5 s on a decent link.

If both machines are on the same LAN this just works. Across the internet,
connect them privately (Tailscale, or `ssh -R 8080:localhost:8080 user@gpubox`)
— the MJPEG endpoints have no auth by design and must not be exposed raw.

## Docker (GPU box)

```bash
docker build -t morphcast .
docker run --gpus all -p 8081:8081 morphcast          # pulls camera from host.docker.internal
# or point it at any camera URL:
docker run --gpus all -p 8081:8081 morphcast \
  python3 -m morphcast --headless --source url:http://laptop:8080/stream.mjpeg \
    --engine rival-rt --look neon-ronin --output mjpeg
```

Model weights download into the container layer on first run; mount
`-v /data/hf:/data/hf` (the image sets `HF_HOME=/data/hf`) to keep them
across rebuilds.

## Renting a GPU (RunPod / Vast.ai / Lambda)

- Pick a card with **≥ 24 GB VRAM** for the comfortable path
  (RTX 3090/4090/L40S). Rival-rt with quantised Lucy fits ~12–16 GB.
- Image: any CUDA 12.x + Docker template (RunPod "Pytorch 2.x/cuda-12.x"),
  then use the Dockerfile above, or:
  ```bash
  git clone <your-morphcast> && cd morphcast
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r requirements.txt "diffusers>=0.36" transformers accelerate
  python -m morphcast --headless --source url:... --output mjpeg
  ```
- Expose/forward port **8081** (RunPod: pod settings → HTTP service port;
  Vast: `--ssh` tunnel or on-demand proxy port).
- Typical cost of a 4090-class pod is roughly $0.30–0.70/hour on these
  marketplaces — check current pricing; stop the pod when you're done.
- For "laptop broke" persistence: keep weights on a volume
  (`HF_HOME=/data/hf`) so a fresh pod starts warm in ~1 minute.

## Going back to local

Nothing in the local build changes: the same command with
`--source webcam --output virtualcam` runs it all on your machine again.

## Future: the hosted no-GPU version

When you're ready to serve people without GPUs, the reserved
`lucy-api` engine flips on with `MORPHCAST_LUCY_API_KEY` (Decart Lucy 2.0
real-time API). That build calls an API and bills per second — which is
exactly why it's kept out of the local app.
