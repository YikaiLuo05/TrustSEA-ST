#!/usr/bin/env python3
"""Aggregate the frozen reviewer-motivated expanded X1 pathway analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x1-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    frames = []
    hashes = set()
    gmt_hashes = set()
    for metrics_path in sorted(args.x1_root.glob(
        "her2st_fold*/results_expanded_pathways/biological_set_metrics.csv"
    )):
        fold = metrics_path.parents[1].name
        frame = pd.read_csv(metrics_path)
        frame = frame[frame["set_type"] == "pathway"].copy()
        frame.insert(0, "fold", fold)
        frames.append(frame)
        summary = json.loads((metrics_path.parent / "summary.json").read_text(encoding="utf-8"))
        hashes.add(summary["config_sha256"])
        gmt_hashes.add(summary["msigdb_gmt_sha256"])
    if not frames:
        raise FileNotFoundError("No expanded pathway metrics were found")
    if len(hashes) != 1 or len(gmt_hashes) != 1:
        raise ValueError("Config/GMT hashes differ across folds")

    all_rows = pd.concat(frames, ignore_index=True)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    all_rows.to_csv(out / "expanded_pathway_metrics_by_fold.csv", index=False)

    summary_rows = []
    for name, group in all_rows.groupby("set_name", sort=False):
        valid = group.dropna(subset=["high20_mean_pcc", "low20_mean_pcc"])
        valid_mse = group.dropna(subset=["high20_mean_mse", "low20_mean_mse"])
        pcc_better = valid["high20_mean_pcc"] > valid["low20_mean_pcc"]
        mse_better = valid_mse["high20_mean_mse"] < valid_mse["low20_mean_mse"]
        summary_rows.append({
            "set_name": name,
            "n_folds": int(len(group)),
            "n_present_min": int(group["n_present"].min()),
            "n_present_max": int(group["n_present"].max()),
            "valid_high_low_pcc_folds": int(len(valid)),
            "high_pcc_better_folds": int(pcc_better.sum()),
            "all_valid_folds_high_pcc_better": bool(len(valid) > 0 and pcc_better.all()),
            "valid_high_low_mse_folds": int(len(valid_mse)),
            "high_mse_lower_folds": int(mse_better.sum()),
            "all_valid_folds_high_mse_lower": bool(len(valid_mse) > 0 and mse_better.all()),
            "mean_high20_pattern_pcc": float(valid["high20_mean_pcc"].mean()) if len(valid) else None,
            "mean_low20_pattern_pcc": float(valid["low20_mean_pcc"].mean()) if len(valid) else None,
            "mean_high20_pattern_mse": float(valid_mse["high20_mean_mse"].mean()) if len(valid_mse) else None,
            "mean_low20_pattern_mse": float(valid_mse["low20_mean_mse"].mean()) if len(valid_mse) else None,
        })
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(out / "expanded_pathway_summary.csv", index=False)
    result = {
        "n_folds": len(frames),
        "n_pathways": len(summary_frame),
        "config_sha256": next(iter(hashes)),
        "msigdb_gmt_sha256": next(iter(gmt_hashes)),
        "pathways_with_consistent_high_pcc_and_lower_mse": summary_frame.loc[
            summary_frame["all_valid_folds_high_pcc_better"]
            & summary_frame["all_valid_folds_high_mse_lower"], "set_name"
        ].tolist(),
        "status": "reviewer_motivated_post_hoc_frozen_eight_pathway_analysis",
    }
    (out / "expanded_pathway_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
