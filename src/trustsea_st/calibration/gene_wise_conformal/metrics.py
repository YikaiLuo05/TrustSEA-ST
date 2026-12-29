"""Metrics for gene-wise conformal calibration."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def pearson_per_gene(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pred_c = pred - pred.mean(axis=0, keepdims=True)
    gt_c = gt - gt.mean(axis=0, keepdims=True)
    denom = np.sqrt((pred_c**2).sum(axis=0) * (gt_c**2).sum(axis=0))
    out = np.full(pred.shape[1], np.nan, dtype=np.float64)
    valid = denom > 0
    out[valid] = (pred_c[:, valid] * gt_c[:, valid]).sum(axis=0) / denom[valid]
    return out


def summarize_coverage(
    gt: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    width: np.ndarray,
    alpha: float,
) -> tuple[dict, np.ndarray]:
    covered = (gt >= lower) & (gt <= upper)
    per_gene_coverage = covered.mean(axis=0)
    target = 1.0 - float(alpha)
    summary = {
        "alpha": float(alpha),
        "target_coverage": float(target),
        "actual_coverage": float(covered.mean()),
        "coverage_gap": float(abs(covered.mean() - target)),
        "mean_interval_width": float(np.mean(width)),
        "median_interval_width": float(np.median(width)),
        "min_interval_width": float(np.min(width)),
        "max_interval_width": float(np.max(width)),
        "n_spots": int(gt.shape[0]),
        "n_genes": int(gt.shape[1]),
    }
    return summary, per_gene_coverage


def build_gene_rows(
    pred: np.ndarray,
    gt: np.ndarray,
    q: np.ndarray,
    width: np.ndarray,
    confidence: np.ndarray,
    per_gene_coverage: np.ndarray,
    gene_list: list[str] | None,
) -> list[dict]:
    pcc = pearson_per_gene(pred, gt)
    mse = ((pred - gt) ** 2).mean(axis=0)
    rows = []
    for idx in range(pred.shape[1]):
        rows.append(
            {
                "gene_index": idx,
                "gene": gene_list[idx] if gene_list is not None else f"Gene_{idx}",
                "q": float(q[idx]),
                "interval_width": float(width[idx]),
                "confidence": float(confidence[idx]),
                "coverage": float(per_gene_coverage[idx]),
                "mse": float(mse[idx]),
                "pcc": "" if np.isnan(pcc[idx]) else float(pcc[idx]),
            }
        )
    return rows


def selective_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    width: np.ndarray,
    confidence: np.ndarray,
    keep_fractions: list[float],
) -> list[dict]:
    order = np.argsort(-confidence)
    n_genes = pred.shape[1]
    pcc = pearson_per_gene(pred, gt)
    rows = []
    for fraction in keep_fractions:
        fraction = float(fraction)
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"keep fraction must be in (0, 1], got {fraction}.")
        k = max(1, int(np.ceil(n_genes * fraction)))
        idx = order[:k]
        covered = (gt[:, idx] >= lower[:, idx]) & (gt[:, idx] <= upper[:, idx])
        rows.append(
            {
                "keep_fraction": fraction,
                "n_genes": int(k),
                "pcc_mean": float(np.nanmean(pcc[idx])),
                "mse": float(((pred[:, idx] - gt[:, idx]) ** 2).mean()),
                "coverage": float(covered.mean()),
                "mean_interval_width": float(width[idx].mean()),
            }
        )
    return rows


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
