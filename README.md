# Morphcast — local persona pipeline

A desktop app for real-time AI persona transformation on your own machine.
**Webcam in → transformed camera out.** No website, no chat, no social
accounts, no API keys — everything runs locally on open weights (or plain
CPU code), with a lip-sync guard so you still look like *you* while you talk.

```
python -m morphcast            # opens the desktop window
```

```
┌────────────┬──────────────────────────────────┐
│ SOURCE     │                                  │
│ webcam 0 ▾ │                                  │
│ MODEL      │        live preview              │
│ rival-rt ▾ │                                  │
│ LOOK       │                                  │
│ neon ▾     │                                  │
│ REFERENCE  │                                  │
│ [Load…]    │                                  │
│ LIP SYNC   │                                  │
│ ☑ guard    │                                  │
│ MIC        │                                  │
│ usb ▾      │                                  │
│ LICENSE    │                                  │
│ 12d left   │                                  │
│ LATENCY    │                                  │
│ E2E 29ms   │                                  │
├────────────┴──────────────────────────────────┤
│ running · 32 fps · 960×540                    │
└───────────────────────────────────────────────┘
```

## The model choice: Rival RT (default)

Decart's hosted Lucy 2.0 does identity-true outfit / character / scene
edits at live speed. No single open-weight model does both today:

- **StreamDiffusion (SD-Turbo)** restyles every frame at 20–40 fps (91 fps
  img2img on a 4090, paper-verified) but drifts on identity;
- **Lucy Edit Dev** — Decart's own open-weight 5B editor — is
  identity-true but renders an 81-frame clip per edit (seconds–minutes).

**Rival RT composes them**: StreamDiffusion restyles per frame so the look
feels live, Lucy Edit Dev renders instruction edits in a background thread
and its person pixels are matte-composited over the fluid output the moment
a clip is ready, refreshed every few seconds. The lip-sync guard keeps your
mouth and eyes on top. Every layer degrades gracefully — no GPU, no
weights, you get the lightweight engine, not a crash.

## All seven engines (all local except the reserved slot)

| Engine | VRAM | Speed | Reference image | License |
| --- | --- | --- | --- | --- |
| **Rival RT** (default) | 8–16 GB both layers; 6–8 GB fluid-only | 20–40 fps fluid + identity clips | via lightweight fallback | open source; Lucy layer non-commercial |
| **Lightweight** (baseline) | 0 GB — CPU | ~30 fps @ 720p | yes — palette transfer | MIT (this repo) |
| **StreamDiffusion · SD-Turbo** | 6–8 GB | 20–40 fps; **91 fps on RTX 4090** (paper) | no | open source |
| **Lucy Edit Dev 1.1** (Decart, open weights) | 16–24 GB fp16; less quantised/offloaded | one 81-frame edit per swap, live playback while the next renders | no (instruction-only) | **non-commercial** (Decart license) |
| **LTX-Video** (2B distilled) | 10–12 GB | keyframe morphs, ~1–2 s | no | open weights — see card |
| **Qwen Image Edit 2509** | 16–20 GB fp16; ~10–14 GB GGUF (Q5_0 ≈ 14.4 GB) | plate rendered in background, live loop palette-matches every frame | **yes — true conditioning** | **Apache-2.0** |
| **Lucy 2.0 API** | cloud-side | real-time on Decart infra | yes (hosted build) | commercial API — **reserved slot, disabled locally by design** |

## Reference image — "make me look like THIS"

Decart and Delulu let you drop in a picture of the target character,
outfit or scene. Morphcast does the same locally:

- **Face swap (CPU, v1.8)**: pick a photo with a clear, frontal face and
  the app puts that face on you in real time — MediaPipe FaceMesh
  landmarks (bundled in the wheel, offline), OpenCV Delaunay warp,
  Poisson `seamlessClone` so the borrowed face takes your lighting. No
  GPU, no extra downloads beyond `mediapipe` (setup.bat installs it).
  Works on every engine; the lip-sync guard pauses while the swap is
  live so it can't fight the new face. No face in the photo? Status bar
  says so and you get the palette recolour instead.
- **Outfit swap (CPU, v1.9.5) — the actual character swap**: the same
  reference photo also DRESSES you. MediaPipe Pose (33 body landmarks,
  bundled in the wheel, offline) finds the photo person's shoulders,
  elbows, wrists and hips once and yours every frame; OpenCV
  piecewise-affine warps the photo's garment — torso pentagon plus four
  pose-tracked sleeve strips — onto your body, gated through the person
  matte so the room stays live and luma-adapted so it takes your
  lighting. Zero GPU, zero extra downloads (same `mediapipe` wheel).
  Status "outfit swap LIVE" means you are wearing the photo's clothes;
  "step back so your shoulders AND hips are in frame" means the torso
  skeleton needs both ends visible. Sleeves swap only when the arm
  joints are visible in BOTH the photo and the camera — otherwise the
  torso alone still swaps.
- **Qwen Image Edit 2509** (Apache-2.0) is the true-conditioning engine:
  it edits your webcam frame from an instruction *plus* the reference
  image and renders a target plate in the background; the live loop then
  colour-matches your person matte toward that plate every frame (outfit /
  character looks) or uses the plate as the world (environment looks).
- **Lightweight** engine honours the reference with no GPU at all:
  luma-binned palette transfer recolours you toward the reference's
  *subject* (v1.8 crops the reference to its face first — a bright
  background can no longer wash the recolour out).
- The image never leaves your machine; there is no upload anywhere.

In the GUI: **REFERENCE IMAGE → Load image…** (png/jpg/webp), Clear to
reset, and the **Reference swap** checkbox right below it (one switch
for the face + outfit swaps). On the CLI: `--reference target.jpg`.

Also new in v1.8: pressing **Start** auto-loads the selected model when
its weights are already on disk (models genuinely fire on Start); if
weights are missing, the status bar names the exact fix, and the MODEL
panel shows whether CUDA/torch can run heavy engines at all.

## Lip sync — your lips stay yours, with audio from ANY mic

Two complementary mechanisms:

1. **The lip-sync guard** (on by default, needs no audio) runs after every
   engine and composites your real mouth — and optionally eyes — from the
   original camera frame back into the output with feathered elliptical
   masks. Lip movements, blinks and expressions stay genuinely yours at
   full frame rate, on any hardware, under any model. Perfect sync by
   construction, because the pixels are yours.

2. **Audio-driven mode** uses your **microphone of choice** — laptop mic,
   USB mic, headset, audio interface, or a virtual cable (VB-Cable,
   VoiceMeeter, BlackHole). It produces a per-frame mouth state (openness,
   speaking gate, rough viseme bucket) that rides in every frame's
   metadata, drives the GUI level meter, and feeds audio-driven adapters
   such as **MuseTalk** (real-time, MIT) when you install them.

### Pick your microphone

**GUI:** LIP SYNC → **AUDIO INPUT (MIC)** combo lists every input device
on the machine (Refresh rescans; plug in a USB mic, hit Refresh, it's
there). The level line under it shows `mic · 42% open · speaking (eh)`.

**CLI:**

```bash
python -m morphcast --list-mics                    # see every input device
python -m morphcast --headless --source webcam --audio-lipsync --mic "usb headset"
python -m morphcast --headless --source webcam --audio-lipsync --mic-device 2
```

**Config** (`morphcast.json`):

```json
{
  "mic": { "enabled": true, "name": "voicemeeter", "samplerate": 16000 }
}
```

`"device": 2` selects by the index shown in `--list-mics`; `"name"` matches
a fragment of the device name, case-insensitive.

For rendered clips there are optional audio-driven adapters in
`morphcast/lipsync/audio_driven.py`:

- **MuseTalk** — real-time mouth regeneration, MIT license; attach the
  chosen mic with `MuseTalkLive().attach_mic(MicCapture("usb headset"))`;
- **LatentSync 1.6** — ByteDance's diffusion re-sync for offline clips
  (512×512, min 18 GB VRAM; 1.5 needs 8 GB).

Neither is required for the live webcam pipeline.

## Latency calculator — where every millisecond goes

The app measures the full round trip continuously: **camera input** (how
long `cap.read()` blocked + how old the frame already was), **audio input**
(mic block staleness + lip-sync buffer depth), and the **whole transformed
output** (matte → transform → lip-guard → output, plus end-to-end p50/p95
and achieved fps).

- **GUI** — the LATENCY panel updates every second; **Save latency report…**
  exports one CSV row per frame (all stages + inputs + e2e).
- **CLI** — a live line every 5s, a final table, and
  `--latency-csv latency.csv` for spreadsheets:

```bash
python -m morphcast --headless --source webcam --latency-csv latency.csv
# [morphcast] E2E 31ms (p95 44) · capture 9.8 · matte 3.1 · transform 12.4 · cam age 38ms · 30.1 fps
```

Use it to size engines against your GPU and to prove the end-to-end budget
before you go live.

## License — time-limited keys, one device at a time

The app is license-gated: **no live license, no pipeline.** Keys are signed
by you (the owner) with Ed25519, carry the validity you choose, and lock the
whole app when the time runs out.

**Owner workflow** (`issuer/licensectl.py` — keep that folder private):

```bash
python issuer/licensectl.py keygen                        # once: issuer keypair
python issuer/licensectl.py issue --days 30 --note "client A" --tier pro
python issuer/licensectl.py issue --hours 2 --note trial --bind-device MCDEV-…
python issuer/licensectl.py inspect                       # ledger: every key, its device, its state
python issuer/licensectl.py revoke MC-7K3A-2Q9F           # kill a leaked key
```

- The **private key** stays in `issuer/private-key.json` (gitignored — back
  it up). The **public half** ships inside the app, so nobody can forge or
  extend a key — not by editing payloads, not by copying files.
- **Shipping to someone?** Send them the app **without the `issuer/` folder**
  — their copy only needs the public key that is already baked in
  (`morphcast/licensing/public_key.b64`), and their installer should skip
  the step-6/6 bootstrap block.
- **Time lock**: the key expires exactly when you signed it to. The app
  re-checks every 30s — the moment it lapses (even mid-session) the pipeline
  stops and the lock screen asks for a new key. `setup.sh` bootstraps a
  10-year dev license on your own machine automatically.
- **One device**: keys are either **hard-bound** (`--bind-device`, signed
  into the token — unforgeable) or **soft-bound** (lock to the first device
  that activates; copying the state folder to another machine is detected
  and rejected). The GUI shows the device id with a copy button so buyers
  can send it to you.
- **Observation**: every activation/run/lock event lands in a chain-hashed
  heartbeat trail. Buyers export it with `python -m morphcast
  --export-audit audit.json`; you import it (`licensectl heartbeat
  audit.json`) and the ledger shows each device that used the key — one key
  on several machines is instantly visible, then `revoke` it. When the
  cloud-hosted phase lands, the same trail POSTs to your endpoint
  (`heartbeat_url` config) for live concurrent-use detection.
- **Rollback shield**: turning the system clock backwards >24h past the
  newest time the app saw locks the app too (`clock_rollback`).

Buyer-side commands: `--activate <KEY>` · `--license-status` ·
`--export-audit audit.json`.

## Install — step by step

**What you need:** Python 3.10+, git, ~6 GB free disk for the realtime
bundle (~126 GB for the full 'all' tier), and for the diffusion
engines an NVIDIA GPU (8 GB VRAM minimum, 12–16 GB comfortable).

> **Do the models come in the zip?** No — on purpose. GitHub hard-caps
> files at 100 MB and the weights run 2.5–58 GB per model, so a repo or a
> zip cannot carry them. Instead one command downloads them at install
> time (resumable, public, no API key, cached locally). Want a single
> pre-packed folder for offline installs? See "Offline install" below.

### 1. Get the code

```bash
git clone <your-repo-url> morphcast        # or unzip morphcast.zip
cd morphcast
```

### 2. Run the one-click installer

Pick the script for your OS — **do not run `setup.sh` on Windows**; it is the
Linux/macOS installer and PowerShell has no `bash`.

| OS | Command |
| --- | --- |
| Windows (PowerShell or CMD) | `.\setup.bat` (NVIDIA GPU auto-detected) |
| Windows (Explorer) | double-click `setup.bat` |
| Linux / macOS | `bash setup.sh --with-gpu` |

That creates `.venv`, installs the core dependencies (numpy, PySide6,
OpenCV, sounddevice, huggingface_hub), **detects your NVIDIA GPU and
installs CUDA torch automatically** (no flag needed — `--no-gpu` skips it,
`--with-gpu` forces it), downloads the default `all` weight
tier — every model, ~120 GB (resumable; re-running setup.bat skips finished
files) — **and bootstraps your license** (step 6/6: creates the issuer
key on first run, mints a 10-year dev license and activates it — owner
machines only; buyers paste a key from you instead). Flags: `--no-gpu` /
`--with-gpu`, `--tier realtime` (~2.5 GB) or `--tier gguf` (~15 GB) for a
smaller bundle (both `--tier gguf` and `--tier=gguf` forms work),
`--no-models` to skip downloads.

When the installer finishes it stays open and offers to launch Morphcast
right away. The window closing right after installation is normal — the
installer only sets things up; it was never the app itself.

### Launching the app (every later session)

| OS | How to start |
| --- | --- |
| Windows (Explorer) | double-click `run.bat` |
| Windows (PowerShell) | `.\run.bat` |
| Linux / macOS | `./run.sh` |

The launcher activates the virtual environment and opens the desktop app.
CLI flags pass straight through, e.g. `.\run.bat --list-mics` or
`.\run.bat --dry-run --frames 60`. If it exits with an error the window
stays open so you can read (and screenshot) the message.

Prefer doing it manually:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# GPU engines, on the NVIDIA rig:
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.36" transformers accelerate
# optional (pyvirtualcam is already in requirements.txt):
pip install mediapipe torchao
pip install git+https://github.com/cumulo-autumn/StreamDiffusion
```

### 3. Download the model weights you will actually use

```bash
python scripts/download_models.py --list          # tiers + sizes
python scripts/download_models.py --status        # what is ALREADY on disk
python scripts/download_models.py --tier realtime # ~2.5 GB, realtime engine only
python scripts/download_models.py --tier gguf     # quantised editors, ~15 GB
python scripts/download_models.py --tier keyframe # full fp16 editors, ~100 GB
python scripts/download_models.py --tier all      # everything, ~120 GB
python scripts/download_models.py --for-engine rival-rt
```

Verified sources (no API keys, all public):

| Tier | Repo | Size |
| --- | --- | --- |
| realtime | `stabilityai/sd-turbo` (fp16 subset) | ≈ 2.5 GB |
| gguf | `befox/Lucy-Edit-Dev-GGUF` (Q4_K) | ≈ 2.9 GB |
| gguf | `QuantStack/Qwen-Image-Edit-2509-GGUF` (Q4_K_M) | ≈ 12 GB |
| keyframe | `decart-ai/Lucy-Edit-1.1-Dev` (full fp32 repo) | 34.2 GB |
| keyframe | `Qwen/Qwen-Image-Edit-2509` | 57.7 GB |
| keyframe | `Lightricks/LTX-Video` (`ltxv-2b-0.9.8-distilled.safetensors` only) | ≈ 11 GB |

Downloads are resumable — if one is interrupted, re-run the same command.
The first run of a diffusion engine will reuse these files (HF cache or
`--root` folder); nothing phones home at runtime.

#### How big is a full install?

The app itself is small; PyTorch's CUDA build and the model weights dominate.
Measured numbers (Windows, Python 3.10):

| Component | Download | On disk |
| --- | --- | --- |
| Morphcast code (this zip) | < 1 MB | < 1 MB |
| Python 3.10 + venv | ~25 MB | ~130 MB |
| Core stack (PySide6 663 MB + OpenCV 165 MB + numpy + mic/license/misc) | ~200 MB | ~830 MB |
| CUDA PyTorch (torch 2.6 cu124, auto-installed when an NVIDIA GPU is detected) | 2.53 GB | ~5 GB |
| diffusers / transformers / accelerate | ~5 MB | ~40 MB |
| SD-Turbo fp16 (realtime tier) | 2.5 GB | 2.5 GB |
| GGUF keyframe engines (Lucy Q4_K + Qwen Q4_K_M) | 14.9 GB | 14.9 GB |
| Full-precision keyframe tier (Lucy + Qwen + LTX) | 102.9 GB | 102.9 GB |

Totals per install path:

| Install | Total on disk |
| --- | --- |
| Baseline (`setup.bat --no-models`, CPU demo engine) | **≈ 1 GB** |
| Recommended realtime rig (`setup.bat --with-gpu`, SD-Turbo) | **≈ 8.5 GB** |
| + quantised keyframe engines (`--tier gguf`) | **≈ 21 GB** |
| Everything, full precision (`--tier all`) | **≈ 126 GB** |

Check your own machine anytime: `python scripts/download_models.py --status`
prints every model's state (FOUND / PARTIAL / MISSING), its real on-disk size
and the exact cache location. That location is **inside the app folder**:
`<app>\models\hf` on every OS (point it anywhere else with
`MORPHCAST_MODELS_DIR`; a pre-set `HF_HOME`/`HF_HUB_CACHE` — Docker image,
cloud worker — always wins and is never touched).

Upgrading from an older build? On the first app start everything found in
the old user-profile cache (`C:\Users\<you>\.cache\huggingface\hub`) is
**moved** into `models\hf` — a rename on the same drive, instant, and never
a re-download. Move it by hand instead with
`python scripts/download_models.py --adopt`, and free leftover
`*.incomplete` partial files with `--prune`.

#### Your own Hugging Face mirror (survives upstream takedowns)

Every weight above lives on someone else's Hugging Face account. If you
want installs to depend on YOUR account instead — in case an upstream repo
disappears, gets gated harder or rate-limits you — Morphcast supports a
**mirror**: the same weights re-uploaded once to your own Hugging Face
repos. Both the downloader and every engine resolve your mirror FIRST and
fall back to the official repo automatically, so a partial mirror never
breaks anything.

Mirrors only apply to *new* machines: weights already finished under the
official repo names are detected on disk and keep loading from there — a
mirror never triggers a second copy of anything you already downloaded
(v1.9.1 fix).

One-time publishing, from a machine that already has the weights:

```powershell
# 1. free account at huggingface.co + a WRITE token at
#    https://huggingface.co/settings/tokens, then:
$env:HF_TOKEN = "hf_..."
# 2. publish what you downloaded (repos are created automatically):
python scripts/publish_models.py --tier realtime --owner YOURNAME
#    --tier gguf / --tier all work too; add --private to keep repos gated
```

That creates one repo per model under your account, named exactly like the
official one: `YOURNAME/sd-turbo`, `YOURNAME/Lucy-Edit-Dev-GGUF`, …

Then point installs at the mirror — any ONE of these is enough:

| Level | How | Who needs it |
| --- | --- | --- |
| Inside the build | rename `morphcast/hf_mirror.json.example` → `hf_mirror.json`, set `"owner": "YOURNAME"` | nobody — ships in the zip, every install auto-uses your mirror |
| One machine | `set MORPHCAST_HF_MIRROR_OWNER=YOURNAME` (PowerShell: `$env:MORPHCAST_HF_MIRROR_OWNER="YOURNAME"`) | that machine only |
| One command | `python scripts/download_models.py --mirror-owner YOURNAME` (`--no-mirror` forces official) | that run only |

Notes:

- Public mirror repos need **no token on install machines** — installation
  stays keyless. With `--private` repos, installs need a READ token:
  `HF_TOKEN=hf_...`.
- If an upstream repo is gated, you accept its terms once when *you*
  download; whoever installs from your mirror never sees that gate.
- Engine `model_id` overrides (local paths, custom repos) always pass
  through untouched — only the official default ids are mirrored.
- Verify anytime: `python -m morphcast --models-status` (or
  `download_models.py --status`) shows the active mirror plus every
  model's FOUND / PARTIAL / MISSING state and real on-disk size.
- License: re-hosting must comply with each model's own license — check
  every model card before publishing (Lucy Edit Dev is non-commercial).
- GitHub vs Hugging Face: the accounts don't sync with each other. The
  practical link is the config file — the zip/GitHub build you distribute
  carries `hf_mirror.json` with your HF username, so your GitHub build and
  your HF weights always travel together.

### 4. Smoke test (no camera needed)

First activate the virtual environment the installer created — `setup.bat`
runs it only inside its own window, so your terminal does not stay activated:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# if PowerShell blocks scripts:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
# CMD instead:                    .venv\Scripts\activate.bat
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Then:

```bash
python -m morphcast --dry-run --frames 60
```

You should see 60 frames processed through the lightweight engine and a
`frames/` folder with PNGs, plus the latency report. On a machine with a
webcam:

```bash
python -m morphcast                # desktop app, pick source/model/look
python -m morphcast --list-mics    # enumerate microphones for lip sync
python -m morphcast --license-status   # license state + device id
python -m morphcast --models-status    # which model weights are on disk
```

### 5. Pop out the preview & go live on your own virtual camera

Click **Pop out preview** (toolbar) — the video moves into a floating window
you can drag to a second monitor, keep **Always on top**, or fullscreen with
a double-click. In that window press **Start virtual camera**: the app now
broadcasts every transformed frame as a webcam named **Morphcast Camera**.
Select it in Zoom / Discord / Teams / OBS like any other camera. Press
**Stop virtual camera** (or the main **Stop** button) to release it.

**Installing the camera driver (one click, no OBS needed).** If the
VIRTUAL CAMERA section in the left panel says no driver is installed yet,
press **Install camera driver…** — Morphcast downloads Unity Capture's
MIT-licensed DirectShow filter (~0.5 MB) and registers it under the name
"Morphcast Camera" (one UAC prompt). After that, every meeting app lists a
normal webcam called **Morphcast Camera**. CLI equivalent:

```bash
python scripts/setup_camera.py --check      # what is installed right now
python scripts/setup_camera.py --install    # download + register (one UAC prompt)
python scripts/setup_camera.py --install --name "My Cam"   # pick your own name
python scripts/setup_camera.py --uninstall
```

Already have OBS installed? Its "OBS Virtual Camera" is detected and used
automatically — no extra driver needed. On Linux the v4l2loopback kernel
module is the driver (`sudo apt install v4l2loopback-dkms && sudo modprobe
v4l2loopback exclusive_caps=1 card_label='Morphcast Camera'`).

Alternatively stream over the network: **Output → Network stream (MJPEG)**,
then in OBS add a *Browser/Media* source pointing at
`http://localhost:8081/stream.mjpeg`.

### Offline install (pre-packed weights folder)

For a machine without fast internet (or to carry everything on one drive):

```bash
python scripts/download_models.py --tier gguf --root ./models
# copy ./models to the target machine, then point the app at the folders:
#   --engine lucy-edit --quantization gguf --gguf-path ./models/befox__Lucy-Edit-Dev-GGUF/lucy-edit-dev-cui-Q4_K.gguf
#   --engine streamdiffusion --model-id ./models/stabilityai__sd-turbo
```

Engines accept a local folder as `model_id` (diffusers loads it directly),
and the config file does the same via `"model_id": "./models/…"`.

## Using it

1. `python -m morphcast`
2. Source: synthetic demo or your webcam.
3. Model: **Rival RT** is preselected → **Load model** (Lightweight needs
   no loading).
4. Look: pick a preset or type your own instruction (Lucy trigger words
   help: **Change** clothing, **Replace** subject, **Add** wearables,
   **Transform to** scene/style).
5. Reference image: optional; use Qwen Edit or Lightweight to condition on
   it.
6. Lip sync: keep the guard on — that's the feature that makes swaps
   watchable. Optional: pick your mic under AUDIO INPUT for audio-driven
   mode.
7. Output: **Preview in app**, **Virtual camera** (a webcam named
   "Morphcast Camera" that Zoom / Discord / Teams pick like any camera —
   driver install is one click, see step 5), or **Network stream (MJPEG)**.

The window is fully resizable from `900×560` up to fullscreen: the video
follows the window size instantly (aspect ratio preserved), the side panel
scrolls so no control is ever clipped, and **F11** — or double-clicking the
video — toggles fullscreen.

Headless variants:

```bash
python -m morphcast --dry-run --frames 60          # CPU smoke test
python -m morphcast --list-engines
python -m morphcast --list-looks
python -m morphcast --list-mics
python -m morphcast --headless --source webcam --engine rival-rt \
    --look neon-ronin --reference me-target.jpg --output virtualcam
python -m morphcast --headless --engine lucy-edit --quantization gguf \
    --gguf-path ~/models/lucy-edit-dev-Q4_K.gguf
python -m morphcast --headless --source webcam --audio-lipsync --mic "headset" \
    --output virtualcam
python -m morphcast --headless --source webcam --output mjpeg --mjpeg-port 8081
python -m morphcast --headless --source webcam --latency-csv latency.csv
python -m morphcast --activate "MC1.….…"     # paste a license key
python -m morphcast --export-audit audit.json # usage trail for the issuer
```

Config file: `python -m morphcast --config morphcast.json` (engine,
quantization, resolution, fps, refresh interval, lip_sync, mic,
reference_image).

## Cloud GPU — offload the model, keep the camera

Built in v1.9.0 as a first-class option in the CLOUD GPU panel: rent a GPU box
(RunPod / Vast.ai / any NVIDIA rig), run `python -m morphcast.cloud_worker
--engine rival-rt --token SECRET` on it, paste `http://<box>:8090` + the same
secret into the app, and pick **Auto — pick the stronger GPU**. On Start the
app probes both machines and runs the transform on the one with more VRAM —
if you later get a computer with a bigger GPU, it simply wins the auto vote
with zero reconfiguration. The cloud choice is per-load, never per-install:
your camera, lip-sync guard, virtual camera and OBS output stay local, and a
dropped connection degrades to passthrough frames instead of killing the stream.

Full wire protocol, Docker, tunnel setup and cost notes are in
[deploy/cloud-gpu.md](deploy/cloud-gpu.md). Quick check from the CLI:
`python -m morphcast --cloud-status`.

## Architecture

```
capture (synthetic / webcam / network url / OBS virtual cam)
   └─ matte (MediaPipe selfie seg, fallback mask)
        └─ mic (your chosen device → per-frame mouth state)  [optional]
             └─ engine.transform(frame, look)
                  ├─ rival-rt      — StreamDiffusion per-frame + Lucy Edit clips
                  ├─ lightweight   — procedural scenes + grades + reference palette
                  ├─ streamdiffusion — per-frame SD-Turbo img2img
                  ├─ lucy-edit     — background 81-frame instruction edits + playback
                  ├─ ltx           — cached keyframe morphs
                  ├─ qwen-edit     — reference-conditioned plates + palette match
                  └─ lucy-api      — RESERVED for the hosted no-GPU version
                       └─ lipsync guard (your mouth/eyes, feathered, every frame)
                            └─ output (in-app preview / Morphcast Camera / MJPEG / PNG frames)
```

The GUI runs the loop in a worker thread; the window only paints frames and
status. Engines share one interface (`load()` / `transform()` /
`set_reference()`), so adding a model = one adapter + one registry entry.

```
license gate (MC1 token · Ed25519 · time lock · device binding)
   └─ build_default_gate().evaluate()   ← at startup + every 30s while running
        └─ locked? → stop the pipeline, show the lock screen / prompt for a key
latency monitor (camera read+age · mic age+buffer · per-stage · e2e p50/p95)
   └─ LATENCY panel (GUI) / 5s console lines + --latency-csv (CLI)
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| App folder looks small — did the models download? | Models live in `<app>\models\hf` (v1.9.1+; older builds used `C:\Users\<you>\.cache\huggingface\hub`, which the first v1.9.1 start moves in automatically). Check, don't guess: `python scripts/download_models.py --status` (or `python -m morphcast --models-status`) shows FOUND / PARTIAL / MISSING per model with real sizes and the exact folder. A ~1 GB app folder without `models\hf` is a complete baseline install and the Lightweight engine runs fine. Missing weights: re-run `setup.bat` or `python scripts/download_models.py --tier all` (resumable). |
| After an update, setup started downloading everything again / disk filled up | v1.9.0 resolved weights through the mirror account first and treated your finished official-name cache as missing — fixed in v1.9.1: finished downloads are always skipped and partial ones resume in place, whichever name they were fetched under. To reclaim the space the double download ate: `python scripts/download_models.py --prune` (deletes `*.incomplete` partial files), then delete any duplicated `models--morphcam--*` folders it flags. |
| `load failed: LucyEditPipeline is missing from this diffusers install` (weights all FOUND, but no swap) | v1.9.1 installs shipped without the diffusers stack — `LucyEditPipeline` first shipped in diffusers **0.38**. Fix without touching the weights: re-run `setup.bat` (installs/upgrades diffusers ≥ 0.38 + transformers/accelerate/gguf in place; `models\hf` is never re-downloaded), or manually `pip install -U "diffusers>=0.38"`. Until it loads, the CPU face swap works with no model at all: pick a REFERENCE photo → "face swap LIVE". |
| First pipeline load prints `'CLIPImageProcessor' requires torchvision (not installed)` and fetches a few files at `0/5` (v1.9.2 and older installed torch **without** torchvision) | Re-run `setup.bat` — v1.9.3 installs `torch + torchvision` together from the same CUDA index and never mixes CPU/CUDA builds. The app itself no longer depends on it: engine loads are local-first (`models\hf`, network unplugged when setup finished) and the realtime pipeline runs with the safety checker off, so load-time hub fetches can't stall the start. |
| The window just closed while loading (no traceback anywhere) | Native crashes (access violations inside torch/Qt) print nothing by default. Since v1.9.3 every run appends to `<app>\morphcast.log` — faulthandler catches the hard exits and writes the Python stack. Re-run the app once, then open `morphcast.log` in the app folder and share the block under the newest `===== morphcast | … =====` header. |
| Status bar keeps saying "no segmentation model" / "clean camera passthrough" and background swap never lights up | v1.9.3-and-older fetched the 0.25 MB person-segmentation file from `storage.googleapis.com`, which whole regions cannot reach — and every retry (setup.bat included) hit the same wall. v1.9.4 walks three sources: Google host → the official `litert-community` copy on Hugging Face → hf-mirror.com, and the log names the source that landed. Escape hatches: `MORPHCAST_SEG_MODEL_URL=<url>` (any link serving the file) or `MORPHCAST_SEG_MODEL=<path>` (a local copy). Face + outfit swap never needed this file: pick a REFERENCE photo and both run on CPU. |
| Status says `outfit swap waiting — step back so your shoulders AND hips are in frame` | The character swap needs the torso skeleton: shoulders AND hips visible in the camera. Step back from the desk or raise the camera. The photo itself needs the person's shoulders + hips too (a face-only crop gives face swap without outfit swap). Sleeves need the arm joints visible in both — hidden arms degrade to torso-only, never garbage. |
| `no microphone name matching "…"` | Run `python -m morphcast --list-mics` and copy the exact fragment; USB mics need a Refresh in the GUI. |
| `Microphone support needs sounddevice` | `pip install sounddevice`; on Linux also `sudo apt install libportaudio2`. macOS: allow mic access in System Settings → Privacy → Microphone for your terminal/app. |
| Mic listed but silent | Check OS privacy settings; some virtual cables need their driver app running. |
| `CUDA out of memory` | Enable **Low VRAM mode**, switch quantization to **GGUF**, or run the quantised tier (`--tier gguf`). |
| Engine load fails with `variant`/missing file | Re-run the downloader for that engine (`--for-engine …`); local dirs without fp16 variants fall back automatically. |
| First model load is slow | Weights are being cached — subsequent loads are from disk. |
| Cloud box shows DOWN | Is the worker running on the box (`python -m morphcast.cloud_worker`)? Same token on both machines? Tunnel/port 8090 forwarded? `python -m morphcast --cloud-status` prints exactly which step failed. |
| `LICENSE LOCKED [missing]` | The app ships license-gated. Owner: run `setup.sh` (auto-bootstraps a dev license) or `issuer/licensectl.py keygen` + `issue`. Buyer: paste the key you received (`--activate <KEY>` or the LICENSE panel). |
| `LICENSE LOCKED [expired]` | The time the issuer gave has run out — paste a new key. `--license-status` shows the exact expiry. |
| `LICENSE LOCKED [wrong_device]` | The key is bound to another machine. Send the issuer your device id (LICENSE panel → **Copy device id**). |
| `LICENSE LOCKED [clock_rollback]` | System clock jumped backwards — set the correct date/time and activate again. |

## Licenses at a glance

| Component | License | Watch out for |
| --- | --- | --- |
| This app | MIT | — |
| Lucy Edit Dev 1.1 weights | Decart non-commercial | fine for hobby/creator streaming; not for paid production without checking |
| Qwen Image Edit 2509 | Apache-2.0 | cleanest swap engine |
| SD-Turbo / SDXL | Stability community | free under $1M revenue |
| MuseTalk | MIT (code + model) | — |
| LatentSync 1.6 | openrail++ | clarify commercial use if you monetise |

## Roadmap

1. **Done — local desktop app.** Rival-rt default, reference image,
   lip-sync guard + any-mic audio input, quantisation flags, virtual cam +
   MJPEG, no accounts.
2. **Done — latency calculator.** Camera/audio input + end-to-end, live
   panel, CSV reports.
3. **Done — licensing.** Owner-signed time-limited keys, one-device
   binding, heartbeat trail + ledger observation, revocation, rollback
   shield.
4. **Persona memory.** Per-look LoRAs for consistent characters across sessions.
5. **Lower-VRAM Lucy.** Deeper GGUF integration + multi-frame playback smoothing.
6. **Done — cloud GPU offload (v1.9.0).** The CLOUD GPU panel +
   `morphcast.cloud_worker`: rent a box, Auto mode runs the transform on the
   stronger GPU (yours or the rented one), frames degrade to passthrough
   while the box is down. `deploy/cloud-gpu.md` has the full guide.
7. **Hosted no-GPU version.** Reserved `lucy-api` slot + Lucy 2.0 API key;
   heartbeat endpoint upgrade for live concurrent-use enforcement.
8. **Self-serve checkout (built, deploy when ready).** `issuer/server/` — a
   small license server: Paystack (cards / bank / USSD / mobile money) and
   crypto via NOWPayments (BTC, ETH, USDT…) confirm payment through signed
   webhooks and mint MC1 keys automatically; `/heartbeats` intake returns
   the live revocation list. Setup guide: `issuer/server/README.md`.
