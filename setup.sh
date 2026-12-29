#!/usr/bin/env bash
# Morphcast one-click installer (Linux / macOS).
#
#   bash setup.sh                     # core + model prompt
#   bash setup.sh --with-gpu          # also install CUDA torch (NVIDIA)
#   bash setup.sh --tier gguf         # install + download this weight tier
#   bash setup.sh --no-models         # skip the model download step
set -euo pipefail

TIER="realtime"
WITH_GPU=0
NO_MODELS=0
for arg in "$@"; do
  case "$arg" in
    --with-gpu) WITH_GPU=1 ;;
    --no-models) NO_MODELS=1 ;;
    --tier=*) TIER="${arg#--tier=}" ;;
    --tier) shift; TIER="$1" ;;
    *) echo "unknown option: $arg"; exit 1 ;;
  esac
done

PYTHON="${PYTHON:-python3}"

echo "── Morphcast installer ────────────────────────────────────────────────"
if ! "$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null; then
  echo "Python 3.10+ is required. Found: $($PYTHON --version 2>&1)"
  echo "Install it (e.g. sudo apt install python3.11-venv) and re-run."
  exit 1
fi

echo "1/6  creating virtual environment (.venv)"
"$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "2/6  upgrading pip"
pip install --upgrade pip wheel >/dev/null

echo "3/6  installing core dependencies"
pip install -r requirements.txt

# ── 3b/6 diffusion-engine libraries ───────────────────────────────
# requirements.txt pins diffusers>=0.38 because LucyEditPipeline first
# shipped there; older installs fail with "load failed: needs a recent
# diffusers" while every weight sits FOUND on disk. pip upgrades the
# libraries in place — model weights in models/hf are never touched.
echo "3b/6 verifying diffusion-engine libraries"
if ! python -c "import diffusers, transformers, accelerate" 2>/dev/null; then
  echo "The diffusion-engine libraries did not install cleanly."
  echo "The Lucy Edit, Qwen and Rival RT engines cannot load without them."
  echo "Fix: check your internet connection, then re-run setup.sh."
  echo "Model weights already in models/hf are NOT re-downloaded."
  exit 1
fi
if ! python -c "from diffusers import LucyEditPipeline" 2>/dev/null; then
  echo "     diffusers lacks LucyEditPipeline (needs 0.38+) — upgrading..."
  pip install -U "diffusers>=0.38"
  python -c "from diffusers import LucyEditPipeline" || \
    echo "     WARNING: Lucy Edit will not load until diffusers 0.38+ installs. Qwen / Rival RT / LTX still work."
fi
python -c "import diffusers; print('     diffusers', diffusers.__version__, '- Lucy/Qwen/Rival engines ready to load')"

if [ "$WITH_GPU" = "1" ]; then
  echo "4/6  installing CUDA torch + torchvision (NVIDIA GPU)"
  # torchvision from the SAME index: diffusers 0.38+ warns
  # "'CLIPImageProcessor' requires torchvision (not installed)" without it,
  # and a CPU torchvision mixed with CUDA torch breaks both.
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
  echo "4/6  skipping CUDA torch (re-run with --with-gpu for diffusion engines)"
fi

echo "5/6  model weights"
if [ "$NO_MODELS" = "0" ]; then
  python scripts/download_models.py --tier "$TIER" || \
    echo "model download failed or was interrupted — it is resumable, just re-run: python scripts/download_models.py --tier $TIER"
  echo
  echo "checking what actually landed on disk..."
  python scripts/download_models.py --status --tier "$TIER" || \
    echo "NOTE: weights are optional for the baseline engine — the app runs without them. Download again anytime."
else
  echo "skipped (--no-models). Later: python scripts/download_models.py --status"
fi

# ── 6/6 license bootstrap ────────────────────────────────────────────────
# Owner machine: on first run this creates YOUR issuer keypair, mints a
# 10-year dev license and activates it. For buyer machines, delete this
# block from the installer you ship — buyers paste a key you send them.
echo "6/6  license"
if [ ! -f issuer/private-key.json ]; then
  python issuer/licensectl.py keygen
fi
if ! python -m morphcast --license-status >/dev/null 2>&1; then
  TOKEN=$(python issuer/licensectl.py issue --days 3650 --note "dev machine" | sed -n 3p)
  python -m morphcast --activate "$TOKEN" || \
    echo "license activation skipped — activate later: python -m morphcast --activate <KEY>"
else
  echo "license already active on this machine:"
  python -m morphcast --license-status | head -2 || true
fi

echo
echo "Done. Disk notes: this app folder (.venv + code) is about 1 GB without CUDA"
echo "torch. Model weights live INSIDE this folder: models/hf/ — on first app"
echo "start anything still in the old user-profile cache (~/.cache/huggingface)"
echo "is moved in automatically, nothing is re-downloaded. Reclaim partial"
echo "downloads with: python scripts/download_models.py --prune"
echo "Activate and run:"
echo "  source .venv/bin/activate"
echo "  python -m morphcast                    # desktop app"
echo "  python -m morphcast --list-mics        # pick a mic for lip sync"
echo "  python -m morphcast --dry-run --frames 60   # no-camera smoke test"
