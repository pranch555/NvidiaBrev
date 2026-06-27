#!/usr/bin/env bash
# Quick sanity check: serve ONE small model and benchmark up to 5 images.
# Confirms vLLM, the served endpoint, the prompt, and JSON parsing all work
# before you commit to a multi-hour full sweep.
set -euo pipefail
cd "$(dirname "$0")/.."

# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && source .venv/bin/activate

MODEL="${1:-qwen2.5-vl-7b}"
echo "Smoke test with: $MODEL"
python run_all.py --only "$MODEL" --max-images 5 --concurrency 2
echo ""
echo "If you see a results table above, the pipeline works. Scale up with run_all.py."
