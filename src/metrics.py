"""Accuracy + latency/throughput metrics for one model's run."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .client import Prediction


def load_ground_truth(path: Optional[Path]) -> Dict[str, bool]:
    """ground_truth.csv -> {filename: is_defective}. Returns {} if no file."""
    gt: Dict[str, bool] = {}
    if not path or not Path(path).exists():
        return gt
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.get("filename") or "").strip()
            if not name:
                continue
            val = str(row.get("defective", "")).strip().lower()
            gt[name] = val in ("1", "true", "yes", "y", "defective")
    return gt


@dataclass
class ModelMetrics:
    key: str
    n_images: int = 0
    n_success: int = 0          # valid JSON returned
    n_json_fail: int = 0
    # latency (concurrency=1 pass), seconds
    lat_mean: float = 0.0
    lat_p50: float = 0.0
    lat_p95: float = 0.0
    # throughput (concurrent pass)
    throughput_ips: float = 0.0   # images per second
    concurrency: int = 1
    # classification vs ground truth (only when GT available)
    has_gt: bool = False
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    avg_completion_tokens: float = 0.0

    def as_row(self) -> Dict[str, object]:
        return {
            "model": self.key,
            "n_images": self.n_images,
            "json_success_rate": round(self.n_success / self.n_images, 3) if self.n_images else 0,
            "accuracy": round(self.accuracy, 3) if self.has_gt else "",
            "precision": round(self.precision, 3) if self.has_gt else "",
            "recall": round(self.recall, 3) if self.has_gt else "",
            "f1": round(self.f1, 3) if self.has_gt else "",
            "lat_p50_s": round(self.lat_p50, 3),
            "lat_p95_s": round(self.lat_p95, 3),
            "lat_mean_s": round(self.lat_mean, 3),
            "throughput_ips": round(self.throughput_ips, 3),
            "concurrency": self.concurrency,
            "avg_out_tokens": round(self.avg_completion_tokens, 1),
            "json_failures": self.n_json_fail,
        }


def _percentile(values: List[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def compute_metrics(
    key: str,
    latency_preds: List[Prediction],
    throughput_ips: float,
    concurrency: int,
    ground_truth: Dict[str, bool],
) -> ModelMetrics:
    m = ModelMetrics(key=key, concurrency=concurrency, throughput_ips=throughput_ips)
    m.n_images = len(latency_preds)
    ok = [p for p in latency_preds if p.ok]
    m.n_success = len(ok)
    m.n_json_fail = m.n_images - m.n_success

    lats = [p.latency_s for p in ok]
    m.lat_mean = float(np.mean(lats)) if lats else 0.0
    m.lat_p50 = _percentile(lats, 50)
    m.lat_p95 = _percentile(lats, 95)
    ctoks = [p.completion_tokens for p in ok if p.completion_tokens]
    m.avg_completion_tokens = float(np.mean(ctoks)) if ctoks else 0.0

    if ground_truth:
        for p in ok:
            if p.image not in ground_truth:
                continue
            m.has_gt = True
            pred = bool(p.result.defective)
            truth = ground_truth[p.image]
            if pred and truth:
                m.tp += 1
            elif pred and not truth:
                m.fp += 1
            elif not pred and truth:
                m.fn += 1
            else:
                m.tn += 1
        total = m.tp + m.fp + m.fn + m.tn
        if total:
            m.accuracy = (m.tp + m.tn) / total
            m.precision = m.tp / (m.tp + m.fp) if (m.tp + m.fp) else 0.0
            m.recall = m.tp / (m.tp + m.fn) if (m.tp + m.fn) else 0.0
            denom = m.precision + m.recall
            m.f1 = 2 * m.precision * m.recall / denom if denom else 0.0
    return m
