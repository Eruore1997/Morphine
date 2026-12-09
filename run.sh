#!/usr/bin/env bash
# Morphcast quick launcher (Linux / macOS). Run:  ./run.sh
# Extra CLI flags pass through, e.g.:  ./run.sh --list-mics
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "No .venv found in this folder - run: bash setup.sh"
  exit 1
fi

source .venv/bin/activate
echo "starting Morphcast desktop app - close this window to quit..."
python -m morphcast "$@"
