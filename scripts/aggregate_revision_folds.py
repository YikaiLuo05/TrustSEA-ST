#!/usr/bin/env python3
"""Aggregate completed revision-fold summaries without selecting on test metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def run(args):
    root = args.fold_root.resolve(); out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(root.glob("her2st_fold*/summary.json")):
        if "pre_frozen" in str(p):
            continue
        d = json.loads(p.read_text())
        tm = d.get("metrics", {}).get("test", {})
        cm = d.get("conformal", {})
        rows.append({
            "fold_dir": str(p.parent), "test_index": d.get("test_index"),
            "pcc_all_mean": tm.get("pcc_all_mean"), "hvg50_pcc": tm.get("hvg50_pcc"),
            "heg50_pcc": tm.get("heg50_pcc"), "mse_all": tm.get("mse_all"),
            "spot_pcc_mean": tm.get("spot_pcc_mean"), "coverage": cm.get("actual_coverage"),
            "coverage_gap": cm.get("coverage_gap"), "interval_width": cm.get("mean_interval_width"),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "fold_metrics.csv", index=False)
    numeric = frame.drop(columns=["test_index"], errors="ignore").select_dtypes("number")
    summary = {
        "n_completed_folds": int(len(frame)),
        "fold_metrics_path": str(out / "fold_metrics.csv"),
        "means": numeric.mean(numeric_only=True).to_dict() if len(frame) else {},
        "std": numeric.std(ddof=1, numeric_only=True).to_dict() if len(frame) > 1 else {},
        "status": "descriptive_aggregation_no_test_based_selection",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
