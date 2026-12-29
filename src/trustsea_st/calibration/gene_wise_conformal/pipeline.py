"""End-to-end gene-wise conformal confidence analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .conformal import fit_gene_wise_conformal, predict_gene_wise_intervals
from .metrics import (
    build_gene_rows,
    selective_metrics,
    summarize_coverage,
    write_csv,
)


def _validate_gene_lists(
    calib_gene_list: list[str] | None,
    test_gene_list: list[str] | None,
    n_genes: int,
) -> list[str] | None:
    if calib_gene_list is not None and len(calib_gene_list) != n_genes:
        raise ValueError(
            f"Calibration gene list length {len(calib_gene_list)} != number of genes {n_genes}."
        )
    if test_gene_list is not None and len(test_gene_list) != n_genes:
        raise ValueError(f"Test gene list length {len(test_gene_list)} != number of genes {n_genes}.")
    if calib_gene_list is not None and test_gene_list is not None:
        if list(calib_gene_list) != list(test_gene_list):
            raise ValueError("Calibration and test gene lists do not match.")
    return test_gene_list if test_gene_list is not None else calib_gene_list


def _as_2d(name: str, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [spots, genes], got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or inf values.")
    return arr


def run_confidence_analysis(
    calib_pred: np.ndarray,
    calib_gt: np.ndarray,
    test_pred: np.ndarray,
    test_gt: np.ndarray,
    out_dir: str,
    alpha: float = 0.1,
    keep_fractions: list[float] | tuple[float, ...] = (1.0, 0.8, 0.6, 0.4),
    calib_gene_list: list[str] | None = None,
    test_gene_list: list[str] | None = None,
    spot_coords: np.ndarray | None = None,
    source_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run gene-wise conformal calibration and save TrustSEA-ST reliability outputs."""
    calib_pred = _as_2d("calib_pred", calib_pred)
    calib_gt = _as_2d("calib_gt", calib_gt)
    test_pred = _as_2d("test_pred", test_pred)
    test_gt = _as_2d("test_gt", test_gt)
    if calib_pred.shape != calib_gt.shape:
        raise ValueError(f"calib_pred shape {calib_pred.shape} != calib_gt shape {calib_gt.shape}.")
    if test_pred.shape != test_gt.shape:
        raise ValueError(f"test_pred shape {test_pred.shape} != test_gt shape {test_gt.shape}.")
    if calib_pred.shape[1] != test_pred.shape[1]:
        raise ValueError(
            f"Calibration has {calib_pred.shape[1]} genes but test has {test_pred.shape[1]} genes."
        )

    gene_list = _validate_gene_lists(calib_gene_list, test_gene_list, test_pred.shape[1])
    keep_fractions = [float(v) for v in keep_fractions]

    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    model = fit_gene_wise_conformal(calib_pred, calib_gt, alpha=alpha)
    lower, upper, width = predict_gene_wise_intervals(test_pred, model)
    coverage_summary, per_gene_coverage = summarize_coverage(test_gt, lower, upper, width, alpha)
    gene_rows = build_gene_rows(
        test_pred,
        test_gt,
        model.q,
        width,
        model.gene_confidence,
        per_gene_coverage,
        gene_list,
    )
    selective_rows = selective_metrics(
        test_pred,
        test_gt,
        lower,
        upper,
        width,
        model.gene_confidence,
        keep_fractions,
    )

    np.savez_compressed(
        out / "intervals.npz",
        lower=lower,
        upper=upper,
        width=width,
        q=model.q,
        alpha=np.array(float(alpha)),
    )
    if spot_coords is not None:
        np.save(out / "spot_coords.npy", np.asarray(spot_coords))

    with open(out / "coverage_metrics.json", "w", encoding="utf-8") as f:
        json.dump(coverage_summary, f, indent=2, ensure_ascii=False)
    write_csv(out / "gene_confidence.csv", gene_rows)
    write_csv(out / "selective_metrics.csv", selective_rows)

    config = {
        "method": "gene_wise_conformal",
        "alpha": float(alpha),
        "target_coverage": float(1.0 - float(alpha)),
        "keep_fractions": keep_fractions,
        "calib_shape": list(calib_pred.shape),
        "test_shape": list(test_pred.shape),
        "has_gene_list": gene_list is not None,
        "source_info": source_info or {},
    }
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    summary_lines = [
        "TrustSEA-ST gene-wise conformal calibration",
        f"alpha: {float(alpha):.4f}",
        f"target_coverage: {coverage_summary['target_coverage']:.4f}",
        f"actual_coverage: {coverage_summary['actual_coverage']:.4f}",
        f"coverage_gap: {coverage_summary['coverage_gap']:.4f}",
        f"mean_interval_width: {coverage_summary['mean_interval_width']:.6f}",
        f"n_spots: {coverage_summary['n_spots']}",
        f"n_genes: {coverage_summary['n_genes']}",
    ]
    with open(out / "summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    return {
        "output_dir": str(out),
        "coverage_metrics": coverage_summary,
        "selective_metrics": selective_rows,
        "paths": {
            "intervals": str(out / "intervals.npz"),
            "gene_confidence": str(out / "gene_confidence.csv"),
            "coverage_metrics": str(out / "coverage_metrics.json"),
            "selective_metrics": str(out / "selective_metrics.csv"),
            "config": str(out / "config.json"),
            "summary": str(out / "summary.txt"),
        },
    }
