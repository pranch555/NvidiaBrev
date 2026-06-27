"""Benchmark a single (already-serving) model over the image set.

Two passes:
  1. LATENCY pass  -- concurrency=1, measures realistic single-request latency
                      (p50/p95) and produces the predictions used for accuracy.
  2. THROUGHPUT pass -- fires all images through a thread pool at --concurrency,
                      measures images/sec under load (what the line actually sees).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from .client import DefectClient, Prediction
from .metrics import ModelMetrics, compute_metrics

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(images_dir: Path, max_images: Optional[int] = None) -> List[Path]:
    imgs = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    return imgs[:max_images] if max_images else imgs


def run_benchmark(
    base_url: str,
    model_key: str,
    images: List[Path],
    prompt: str,
    ground_truth: Dict[str, bool],
    concurrency: int = 8,
    max_side: int = 1024,
    max_tokens: int = 96,
    raw_out: Optional[Path] = None,
) -> ModelMetrics:
    client = DefectClient(base_url, model_key, prompt, max_side=max_side, max_tokens=max_tokens)

    # --- warmup (compile / cache, excluded from timing) ---
    for img in images[: min(2, len(images))]:
        client.predict(img)

    # --- pass 1: latency (sequential) ---
    latency_preds: List[Prediction] = []
    for img in tqdm(images, desc=f"{model_key} latency", unit="img"):
        latency_preds.append(client.predict(img))

    # --- pass 2: throughput (concurrent burst) ---
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(tqdm(ex.map(client.predict, images), total=len(images),
                  desc=f"{model_key} throughput(c={concurrency})", unit="img"))
    wall = time.perf_counter() - t0
    throughput_ips = len(images) / wall if wall > 0 else 0.0

    # --- persist raw predictions ---
    if raw_out:
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        with open(raw_out, "w", encoding="utf-8") as f:
            for p in latency_preds:
                f.write(json.dumps({
                    "image": p.image,
                    "ok": p.ok,
                    "latency_s": round(p.latency_s, 4),
                    "error": p.error,
                    "completion_tokens": p.completion_tokens,
                    "result": p.result.to_record() if p.result else None,
                    "raw_text": p.raw_text if not p.ok else "",
                }) + "\n")

    return compute_metrics(model_key, latency_preds, throughput_ips, concurrency, ground_truth)
