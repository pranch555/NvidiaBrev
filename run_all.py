#!/usr/bin/env python3
"""
Orchestrator: serve each VLM on the H200 one at a time, benchmark it on the box
images, tear it down, then rank them all.

Examples
--------
  # full sweep over every enabled model
  python run_all.py

  # quick pass: only a few models, 20 images
  python run_all.py --only qwen2.5-vl-7b internvl3-8b --max-images 20

  # with ground-truth labels for accuracy ranking
  python run_all.py --ground-truth data/ground_truth.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path
from typing import List

from src.benchmark import find_images, run_benchmark
from src.config import REPO_ROOT, ModelSpec, load_models
from src.metrics import ModelMetrics, load_ground_truth
from src.report import write_reports
from src.serve import VLLMServer, VLLMServerError


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark VLMs for box-defect detection on one H200.")
    p.add_argument("--config", default=str(REPO_ROOT / "config" / "models.yaml"))
    p.add_argument("--images", default=str(REPO_ROOT / "data" / "images"))
    p.add_argument("--ground-truth", default=str(REPO_ROOT / "data" / "ground_truth.csv"))
    p.add_argument("--prompt", default=str(REPO_ROOT / "prompts" / "defect_detection.txt"))
    p.add_argument("--results", default=str(REPO_ROOT / "results"))
    p.add_argument("--only", nargs="*", default=None, help="subset of model keys to run")
    p.add_argument("--skip", nargs="*", default=None, help="model keys to skip")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8, help="throughput-pass concurrency")
    p.add_argument("--max-side", type=int, default=1024, help="resize longest image edge to this")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--port", type=int, default=int(os.environ.get("VLLM_PORT", "8000")))
    p.add_argument("--startup-timeout", type=int, default=1800)
    return p.parse_args()


def select_models(specs: List[ModelSpec], only, skip) -> List[ModelSpec]:
    out = []
    for s in specs:
        if only and s.key not in only:
            continue
        if skip and s.key in skip:
            continue
        if not s.enabled and not (only and s.key in only):
            continue
        out.append(s)
    return out


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)

    prompt = Path(args.prompt).read_text(encoding="utf-8")
    images = find_images(Path(args.images), args.max_images)
    if not images:
        print(f"[error] no images found in {args.images}. Drop .jpg/.png files there first.")
        return 1
    ground_truth = load_ground_truth(Path(args.ground_truth))

    specs = select_models(load_models(args.config), args.only, args.skip)
    if not specs:
        print("[error] no models selected.")
        return 1

    print(f"[plan] {len(specs)} model(s), {len(images)} image(s), "
          f"ground_truth={'yes' if ground_truth else 'NO (speed-only ranking)'}")
    for s in specs:
        gate = " [GATED: needs HF license + token]" if s.gated else ""
        print(f"       - {s.key} ({s.size_b:g}B){gate}")

    all_metrics: List[ModelMetrics] = []
    for i, spec in enumerate(specs, 1):
        print("\n" + "#" * 70)
        print(f"# [{i}/{len(specs)}] {spec.key}  ({spec.model})")
        print("#" * 70)
        try:
            with VLLMServer(spec, port=args.port, startup_timeout=args.startup_timeout) as server:
                m = run_benchmark(
                    base_url=server.base_url,
                    model_key=spec.key,
                    images=images,
                    prompt=prompt,
                    ground_truth=ground_truth,
                    concurrency=args.concurrency,
                    max_side=args.max_side,
                    max_tokens=args.max_tokens,
                    raw_out=results_dir / "raw" / f"{spec.key}.jsonl",
                )
            all_metrics.append(m)
            row = m.as_row()
            print(f"[done] {spec.key}: f1={row['f1']} recall={row['recall']} "
                  f"p50={row['lat_p50_s']}s thrpt={row['throughput_ips']}ips")
        except VLLMServerError as e:
            print(f"[skip] {spec.key} failed to serve: {e}")
        except KeyboardInterrupt:
            print("\n[abort] interrupted by user.")
            break
        except Exception:
            print(f"[skip] {spec.key} crashed during benchmark:")
            traceback.print_exc()
        # Write incrementally so a crash mid-sweep still leaves a usable report.
        if all_metrics:
            write_reports(all_metrics, results_dir)

    if not all_metrics:
        print("[error] no model produced results.")
        return 1
    print("\n[all done] see results/leaderboard.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
