# Cloud GPU — offload the model, keep the camera

Two ways to split the work between the machine you sit at and a GPU box
(rented on RunPod/Vast.ai, or a spare rig at home). Both are built and
shipped — pick per situation, switch any time.

1. **Integrated worker mode (v1.9.0, recommended)** — the desktop app keeps
   running on your laptop; only `transform()` is offloaded to the box.
   Virtual camera, lip sync, OBS output: all stay local.
2. **Split-machine MJPEG relay** — the laptop publishes its camera, the box
   runs the whole pipeline headless and serves the transformed stream to
   OBS. Good when the laptop is *very* weak or broken.

---

## Mode 1 — the cloud worker (integrated)

### On the GPU box (once)

```bash
git clone <your-morphcast> && cd morphcast
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt "diffusers>=0.36" transformers accelerate

# keep it private: put a shared secret on the wire
python -m morphcast.cloud_worker --engine rival-rt --port 8090 --token <SECRET>
```

The first `--engine rival-rt` boot downloads the weights (same cache as the
desktop app, `HF_HOME` honoured — mount a volume to keep them across pods).

### On your laptop (once)

GUI → **CLOUD GPU** panel → endpoint `http://<box-ip>:8090`, the same
`<SECRET>`, press **Check** (you should see e.g. `cloud box UP — NVIDIA RTX
4090 (24.0 GB) · engine rival-rt [ready] · 45 ms`), then pick a compute mode:

| Mode | Who runs the transform |
| --- | --- |
| **Auto — pick the stronger GPU** (default) | probed on every Start/Load: no local GPU → box; box beats local VRAM by ≥ 2 GB → box; otherwise your computer (no hourly bill for nothing) |
| **This computer** | local only, box untouched — the classic build |
| **Cloud GPU box** | box only; while it is unreachable the loop passes frames through instead of dying |

CLI equivalent:

```bash
python -m morphcast --cloud-status                 # who would run it, and why
python -m morphcast --headless --engine rival-rt --compute cloud \
    --cloud-endpoint http://<box-ip>:8090 --cloud-token <SECRET> --output virtualcam
```

Reference image ("make me look like THIS") is forwarded to the box
automatically; the lip-sync guard runs on the laptop as always, so your real
mouth and eyes are composited back in *after* the frame comes home.

### Wire protocol (what Check talks)

Stdlib HTTP, keep-alive, JPEG frames — no WebSocket dependency, curl-debuggable:

```
GET  /health                       → JSON {gpu, vram_mb, engine, engine_loaded, frames, version}
POST /load   {json engine spec}    → JSON  (re)arms the engine, returns load_seconds
POST /reference  <jpeg>            → JSON  reference image for the look
POST /clear-reference              → JSON
POST /transform?prompt=…&strength=…
     body: 4-byte BE len + image jpeg + optional matte jpeg  → image/jpeg
```

Auth: `Authorization: Bearer <SECRET>` on every call (constant-time compare).
**Never expose the worker raw to the internet** — use Tailscale/WireGuard or
`ssh -R 8090:localhost:8090 user@box`. Set `MORPHCAST_WORKER_LOG=1` on the
box to see every request line.

### Latency & cost reality check

- LAN gigabit: ~5–15 ms per frame round trip at 960×540 q85 — barely visible.
- WAN (rented box in another region): 40–150 ms per frame — smooth enough at
  15–30 fps; put the box in your region if you can.
- 4090-class pods run ~$0.30–0.70/h on the marketplaces (check current
  pricing; stop the pod when done). Auto mode exists precisely so you do not
  pay that while your own GPU can keep up.

---

## Mode 2 — split-machine MJPEG relay (the laptop is broken or hopeless)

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

Same- LAN it just works; across the internet connect the machines privately
(Tailscale, or `ssh -R 8080:localhost:8080 user@gpubox`) — these MJPEG
endpoints have no auth by design and must not be exposed raw.

## Docker (GPU box)

```bash
docker build -t morphcast .

# Mode 1 — the worker (what the CLOUD GPU panel talks to):
docker run --gpus all -p 8090:8090 morphcast \
  python3 -m morphcast.cloud_worker --engine rival-rt --token <SECRET>

# Mode 2 — pull the camera, serve the transformed stream:
docker run --gpus all -p 8081:8081 morphcast          # pulls camera from host.docker.internal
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
  then use the Dockerfile above, or the pip steps from Mode 1.
- Expose/forward the port — **8090** for the worker, **8081** for the relay
  (RunPod: pod settings → HTTP service port; Vast: `--ssh` tunnel or
  on-demand proxy port).
- Keep weights on a volume (`HF_HOME=/data/hf`) so a fresh pod starts warm
  in ~1 minute.

## Going back to local

Nothing to unwind: pick **This computer** in the CLOUD GPU panel (or drop
`--compute cloud`), and the same engine runs on your own card again. The
worker box does not need to exist for the local build to work.
