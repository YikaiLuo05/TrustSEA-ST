#!/usr/bin/env python3
"""Aggregate fixed-checkpoint X2/X3 interventions across completed folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x2-root", required=True, type=Path)
    p.add_argument("--x3-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def _load(root: Path, id_column: str):
    frames = []
    replications = []
    for summary_path in sorted(root.glob("her2st_fold*/results/summary.json")):
        fold = summary_path.parents[1].name
        frame = pd.read_csv(summary_path.parent / "metrics.csv")
        frame.insert(0, "fold", fold)
        if id_column == "mode":
            frame[id_column] = frame[id_column].replace({"regional_query_removed": "center_query_removed"})
        frames.append(frame)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        replication = summary.get("full_replication", summary.get("baseline_replication", {}))
        replications.append({"fold": fold, **replication})
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), replications)


def _aggregate(frame: pd.DataFrame, id_column: str):
    if frame.empty:
        return pd.DataFrame()
    numeric = [c for c in frame.select_dtypes("number").columns]
    mean = frame.groupby(id_column, sort=False)[numeric].mean().add_suffix("_mean")
    std = frame.groupby(id_column, sort=False)[numeric].std(ddof=1).add_suffix("_std")
    count = frame.groupby(id_column, sort=False).size().rename("n_folds")
    return pd.concat([count, mean, std], axis=1).reset_index()


def run(args):
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    x2, x2_rep = _load(args.x2_root.resolve(), "mode")
    x3, x3_rep = _load(args.x3_root.resolve(), "config")
    x2.to_csv(out / "x2_fold_metrics.csv", index=False)
    x3.to_csv(out / "x3_fold_metrics.csv", index=False)
    x2_agg = _aggregate(x2, "mode")
    x3_agg = _aggregate(x3, "config")
    x2_agg.to_csv(out / "x2_summary.csv", index=False)
    x3_agg.to_csv(out / "x3_summary.csv", index=False)
    summary = {
        "x2_completed_folds": int(x2["fold"].nunique()) if not x2.empty else 0,
        "x3_completed_folds": int(x3["fold"].nunique()) if not x3.empty else 0,
        "x2_replication": x2_rep,
        "x3_replication": x3_rep,
        "status": "descriptive_fixed_checkpoint_aggregation_no_test_based_selection",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
