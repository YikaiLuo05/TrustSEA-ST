#!/usr/bin/env python3
"""Aggregate X1 folds and quantify retained-gene confidence stability."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x1-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def run(args):
    root = args.x1_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    gene_frames = {}
    biological_frames = []
    for path in sorted(root.glob("her2st_fold*/results/summary.json")):
        fold = path.parents[1].name
        summary = json.loads(path.read_text(encoding="utf-8"))
        summaries.append({
            "fold": fold,
            "n_spots": summary["n_spots"],
            "n_genes": summary["n_genes"],
            "high20_mean_mse": summary["high20_mean_mse"],
            "low20_mean_mse": summary["low20_mean_mse"],
            "high20_mean_pcc": summary["high20_mean_pcc"],
            "low20_mean_pcc": summary["low20_mean_pcc"],
            "coverage": summary["all_mean_coverage"],
            "confidence_mse_rho": summary["spearman_confidence_mse"],
            "confidence_pcc_rho": summary["spearman_confidence_pcc"],
            "confidence_coverage_rho": summary["spearman_confidence_coverage"],
        })
        gene_frames[fold] = pd.read_csv(path.parent / "gene_level_metrics.csv")
        biological_path = path.parent / "biological_set_metrics.csv"
        if biological_path.exists():
            bio = pd.read_csv(biological_path)
            bio.insert(0, "fold", fold)
            biological_frames.append(bio)

    fold_frame = pd.DataFrame(summaries)
    fold_frame.to_csv(out / "fold_metrics.csv", index=False)
    if biological_frames:
        pd.concat(biological_frames, ignore_index=True).to_csv(
            out / "biological_set_metrics_by_fold.csv", index=False
        )

    pair_rows = []
    for fold_a, fold_b in itertools.combinations(sorted(gene_frames), 2):
        a = gene_frames[fold_a].set_index("gene")
        b = gene_frames[fold_b].set_index("gene")
        shared = a.index.intersection(b.index)
        high_a = set(a.index[a["confidence_stratum"] == "high20"])
        high_b = set(b.index[b["confidence_stratum"] == "high20"])
        union = high_a | high_b
        rho = spearmanr(
            a.loc[shared, "confidence"].to_numpy(float),
            b.loc[shared, "confidence"].to_numpy(float),
            nan_policy="omit",
        )
        pair_rows.append({
            "fold_a": fold_a,
            "fold_b": fold_b,
            "shared_panel_genes": int(len(shared)),
            "panel_jaccard": float(len(shared) / len(a.index.union(b.index))),
            "confidence_spearman_shared_genes": float(rho.statistic),
            "confidence_spearman_p": float(rho.pvalue),
            "high20_intersection": int(len(high_a & high_b)),
            "high20_union": int(len(union)),
            "high20_jaccard": float(len(high_a & high_b) / len(union)) if union else np.nan,
            "high20_overlap_fraction_of_one_fold": float(len(high_a & high_b) / len(high_a)) if high_a else np.nan,
        })
    pair_frame = pd.DataFrame(pair_rows)
    pair_frame.to_csv(out / "pairwise_confidence_stability.csv", index=False)

    metric_columns = [c for c in fold_frame.columns if c != "fold"]
    summary = {
        "n_completed_folds": int(len(fold_frame)),
        "fold_means": {c: float(fold_frame[c].mean()) for c in metric_columns} if len(fold_frame) else {},
        "fold_std": {c: float(fold_frame[c].std(ddof=1)) for c in metric_columns} if len(fold_frame) > 1 else {},
        "pairwise_stability": pair_rows,
        "status": "descriptive_cross_fold_analysis_no_test_based_selection",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
