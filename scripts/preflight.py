#!/usr/bin/env python3
"""Preflight checks before a sweep -- run on the Brev instance.

  python scripts/preflight.py

Verifies: GPU + VRAM, vLLM import, HF auth, gated-model access, and that the
selected models actually exist on the Hub. Fails LOUDLY and early so you don't
discover a gated-access problem 40 minutes into a download.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_models  # noqa: E402


def check_gpu() -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], text=True).strip()
        print(f"[ok] GPU: {out}")
        if "H200" not in out and "H100" not in out:
            print("[warn] expected an H200. Quantized 70B+ models may not fit on smaller cards.")
    except Exception as e:
        print(f"[FAIL] nvidia-smi not available: {e}")


def check_vllm() -> None:
    try:
        import vllm  # noqa
        print(f"[ok] vllm {vllm.__version__}")
    except Exception as e:
        print(f"[FAIL] cannot import vllm: {e}  -> run setup.sh")


def check_hf_auth() -> bool:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import whoami
        who = whoami(token=token)
        print(f"[ok] HF authenticated as: {who.get('name')}")
        return True
    except Exception as e:
        print(f"[warn] not authenticated to HF ({e}). Gated models will be skipped.")
        return False


def check_models(authed: bool) -> None:
    from huggingface_hub import model_info
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    specs = [s for s in load_models() if s.enabled]
    print(f"\nChecking {len(specs)} enabled models on the Hub...")
    for s in specs:
        try:
            model_info(s.model, token=token)
            tag = " (gated, access OK)" if s.gated else ""
            print(f"  [ok] {s.key:<26} {s.model}{tag}")
        except Exception as e:
            hint = " -> accept license on its HF page" if s.gated else ""
            print(f"  [FAIL] {s.key:<26} {s.model}: {type(e).__name__}{hint}")


if __name__ == "__main__":
    print("=== Brev VLM pipeline preflight ===")
    check_gpu()
    check_vllm()
    authed = check_hf_auth()
    check_models(authed)
    print("\nDone. Resolve any [FAIL] lines before running run_all.py.")
