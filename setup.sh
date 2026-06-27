#!/usr/bin/env bash
# =============================================================================
# One-shot environment setup for the NVIDIA Brev H200 instance (Ubuntu + CUDA).
# Run this ONCE on the GPU box after you SSH in:
#
#     bash setup.sh
#
# Then:  source .venv/bin/activate
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")"

echo "==> Python / venv"
PYBIN="$(command -v python3.11 || command -v python3)"
"$PYBIN" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel

echo "==> Installing requirements (vLLM pulls a matching torch build; this is large)"
pip install -r requirements.txt

echo "==> Environment file"
if [ ! -f .env ]; then
  cp .env.example .env
  echo "    created .env -- edit it and add your HF_TOKEN for gated models."
fi
# shellcheck disable=SC1091
set -a; [ -f .env ] && source .env; set +a

# Persist HF cache to a big disk if HF_HOME is set
if [ -n "${HF_HOME:-}" ]; then
  mkdir -p "$HF_HOME"
  echo "    HF cache -> $HF_HOME"
fi

# Authenticate to Hugging Face (needed for gated Llama / Gemma / MiniCPM)
if [ -n "${HF_TOKEN:-}" ]; then
  echo "==> Logging in to Hugging Face"
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true
else
  echo "    HF_TOKEN not set -- gated models (Llama/Gemma/MiniCPM) will be skipped."
fi

echo ""
echo "==> nvidia-smi"
nvidia-smi || echo "    WARNING: nvidia-smi failed -- is this a GPU instance?"

echo ""
echo "============================================================"
echo " Setup complete."
echo "   1) source .venv/bin/activate"
echo "   2) python scripts/preflight.py        # verify GPU + model access"
echo "   3) put images in data/images/"
echo "   4) (optional) label them in data/ground_truth.csv"
echo "   5) bash scripts/smoke_test.sh         # 1 small model sanity check"
echo "   6) python run_all.py                  # full sweep"
echo "============================================================"
