"""Aggregate per-model metrics into a CSV + a human-readable leaderboard."""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from .metrics import ModelMetrics


def write_reports(metrics: List[ModelMetrics], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [m.as_row() for m in metrics]
    df = pd.DataFrame(rows)

    csv_path = out_dir / "summary.csv"
    df.to_csv(csv_path, index=False)

    has_gt = any(m.has_gt for m in metrics)

    # Sort: by F1 (accuracy) when we have ground truth, otherwise by throughput.
    if has_gt:
        df_sorted = df.sort_values(by=["f1", "throughput_ips"], ascending=[False, False])
        rank_note = "Ranked by F1 (defect-catch accuracy), then throughput."
    else:
        df_sorted = df.sort_values(by="throughput_ips", ascending=False)
        rank_note = ("No ground_truth.csv found, so models are ranked by THROUGHPUT only. "
                     "Add labels to data/ground_truth.csv to get accuracy rankings.")

    md = ["# VLM Box-Defect Benchmark — Leaderboard", "", rank_note, ""]
    md.append(df_sorted.to_markdown(index=False))
    md += [
        "",
        "## How to read this",
        "- **recall** = fraction of truly-defective boxes the model flagged "
        "(most important — a missed defect ships a bad box).",
        "- **precision** = fraction of flagged boxes that were really defective "
        "(low precision = arm tosses good boxes).",
        "- **f1** = balance of the two. Pick the model with high recall AND acceptable precision.",
        "- **lat_p50_s / lat_p95_s** = single-image latency. Must be < your per-box time budget "
        "on the belt.",
        "- **throughput_ips** = images/sec under concurrent load (whole-line capacity).",
        "- **json_success_rate** = how reliably the model produced parseable output. "
        "Below ~0.98 means it's fighting the schema — discount it.",
    ]
    (out_dir / "leaderboard.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(df_sorted.to_string(index=False))
    print(f"\n[report] {csv_path}")
    print(f"[report] {out_dir / 'leaderboard.md'}")
