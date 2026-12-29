#!/usr/bin/env python3
"""Summarize a pre-specified multi-section test run section by section."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trustsea_st._compat.predict import compute_all_metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    sections = list(manifest["test"])
    counts = manifest.get("role_spot_counts", {}).get("test", {})
    if set(sections) != set(counts):
        raise ValueError("Test section spot counts are missing from the split manifest")

    pred = np.load(run_dir / "test" / "test_pred.npy")
    gt = np.load(run_dir / "test" / "test_gt.npy")
    intervals = np.load(run_dir / "conformal" / "intervals.npz")
    lower = intervals["lower"]
    upper = intervals["upper"]
    width = intervals["width"]
    if pred.shape != gt.shape or pred.shape != lower.shape or pred.shape != upper.shape:
        raise ValueError("Saved prediction, ground truth, and interval shapes differ")
    if sum(int(counts[name]) for name in sections) != pred.shape[0]:
        raise ValueError("Manifest test spot counts do not match saved arrays")

    panel = list(manifest["gene_panel"])
    gene_to_index = {gene: index for index, gene in enumerate(panel)}
    hvg = np.asarray([gene_to_index[gene] for gene in manifest["hvg_order"]], dtype=int)
    heg = np.asarray([gene_to_index[gene] for gene in manifest["heg_order"]], dtype=int)
    rows = []
    start = 0
    for section in sections:
        end = start + int(counts[section])
        section_pred = pred[start:end]
        section_gt = gt[start:end]
        metrics = compute_all_metrics(
            ad.AnnData(section_pred),
            ad.AnnData(section_gt),
            top_k=50,
            hvg_indices=hvg,
            heg_indices=heg,
            gene_subset_ranking_source=manifest["gene_subset_ranking_source"],
        )
        covered = (section_gt >= lower[start:end]) & (section_gt <= upper[start:end])
        rows.append({
            "section": section,
            "n_spots": int(end - start),
            "n_genes": int(pred.shape[1]),
            "pcc_all_mean": float(metrics["pcc_all_mean"]),
            "spot_pcc_mean": float(metrics["spot_pcc_mean"]),
            "mse_all": float(metrics["mse_all"]),
            "hvg50_pcc": float(metrics["hvg50_pcc"]),
            "heg50_pcc": float(metrics["heg50_pcc"]),
            "coverage": float(np.mean(covered)),
            "mean_interval_width": float(np.mean(width)),
        })
        start = end

    frame = pd.DataFrame(rows)
    frame.to_csv(out / "section_metrics.csv", index=False)
    numeric = frame.select_dtypes("number").drop(columns=["n_spots", "n_genes"], errors="ignore")
    summary = {
        "run_dir": str(run_dir),
        "n_test_sections": int(len(frame)),
        "means_across_sections": numeric.mean().to_dict(),
        "sd_across_sections": numeric.std(ddof=1).to_dict() if len(frame) > 1 else {},
        "status": "all_pre_specified_test_sections_retained",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
