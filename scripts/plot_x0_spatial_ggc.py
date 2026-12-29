#!/usr/bin/env python3
"""Plot protocol-consistent HER2ST spatial maps and HVG50 GGC matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scprep as scp
from scipy.stats import pearsonr


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x0-root", required=True, type=Path)
    p.add_argument("--her2-data-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--metrics-dir", required=True, type=Path)
    p.add_argument("--genes", default="ERBB2,EPCAM,COL1A1,HLA-DRA")
    return p.parse_args()


def save(fig, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_fold(root, index):
    fold = root / f"her2st_fold{index}"
    genes = (fold / "test" / "gene_list.txt").read_text(encoding="utf-8").splitlines()
    pred = np.load(fold / "test" / "test_pred.npy").astype(float)
    gt = np.load(fold / "test" / "test_gt.npy").astype(float)
    manifest = json.loads((fold / "split_manifest.json").read_text(encoding="utf-8"))
    return fold, genes, pred, gt, manifest


def aligned_coordinates_and_audit(data_root, sample, genes, gt):
    counts = pd.read_csv(data_root / "ST-cnts" / f"{sample}.tsv", sep="\t", index_col=0)
    spots = pd.read_csv(data_root / "ST-spotfiles" / f"{sample}_selection.tsv", sep="\t")
    x = np.rint(spots["x"].to_numpy(float)).astype(int)
    y = np.rint(spots["y"].to_numpy(float)).astype(int)
    spots["spot_id"] = [f"{a}x{b}" for a, b in zip(x, y)]
    spots = spots.drop_duplicates("spot_id").set_index("spot_id")
    aligned = spots.reindex(counts.index.astype(str))
    n_expected = int(gt.shape[0])
    if len(aligned) != n_expected or aligned[["x", "y"]].isna().any().any():
        raise ValueError(
            f"Coordinate alignment failed for {sample}: rows={len(aligned)}, expected={n_expected}, "
            f"missing={int(aligned[['x', 'y']].isna().any(axis=1).sum())}"
        )
    missing_genes = [gene for gene in genes if gene not in counts.columns]
    if missing_genes:
        raise ValueError(f"Raw-count alignment audit is missing genes: {missing_genes[:10]}")
    normalized = counts.loc[:, genes].to_numpy(dtype=float, copy=True)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    normalized = scp.normalize.library_size_normalize(normalized)
    normalized = scp.transform.log(normalized)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
    max_abs_difference = float(np.max(np.abs(normalized - gt)))
    if not np.allclose(normalized, gt, rtol=5e-5, atol=5e-6):
        raise ValueError(
            f"Ground-truth row/gene alignment failed for {sample}: "
            f"max_abs_difference={max_abs_difference:.6g}"
        )
    audit = {
        "test_section": sample,
        "n_spots": n_expected,
        "n_genes": len(genes),
        "coordinate_rows_follow_raw_count_index": True,
        "all_coordinates_matched": True,
        "ground_truth_matches_recomputed_normalized_counts": True,
        "maximum_absolute_expression_difference": max_abs_difference,
        "status": "PASS",
    }
    return aligned["x"].to_numpy(float), aligned["y"].to_numpy(float), audit


def plot_spatial(x0_root, data_root, output_dir, metrics_dir, requested):
    _, genes, pred, gt, manifest = load_fold(x0_root, 0)
    sample = str(manifest["test"])
    missing = [gene for gene in requested if gene not in genes]
    if missing:
        raise ValueError(f"Pre-specified spatial genes missing from fold-0 panel: {missing}")
    x, y, audit = aligned_coordinates_and_audit(data_root, sample, genes, gt)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "spatial_alignment_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    marker_rows = []
    fig, axes = plt.subplots(len(requested), 2, figsize=(7.8, 2.6 * len(requested)))
    for row, gene in enumerate(requested):
        j = genes.index(gene)
        measured_sd = float(np.std(gt[:, j], ddof=1))
        predicted_sd = float(np.std(pred[:, j], ddof=1))
        marker_rows.append({
            "test_section": sample,
            "gene": gene,
            "n_spots": int(pred.shape[0]),
            "gene_pcc": float(pearsonr(gt[:, j], pred[:, j]).statistic),
            "gene_mse": float(np.mean(np.square(gt[:, j] - pred[:, j]))),
            "measured_spatial_sd": measured_sd,
            "predicted_spatial_sd": predicted_sd,
            "predicted_to_measured_sd_ratio": (
                predicted_sd / measured_sd if measured_sd > 0 else float("nan")
            ),
            "selection_source": "pre-specified before plotting",
        })
        both = np.concatenate([gt[:, j], pred[:, j]])
        vmin, vmax = float(np.min(both)), float(np.max(both))
        if vmax <= vmin:
            vmax = vmin + 1.0
        for col, (values, title) in enumerate([(gt[:, j], "Measured"), (pred[:, j], "Predicted")]):
            ax = axes[row, col]
            artist = ax.scatter(x, y, c=values, s=32, marker="s", cmap="viridis",
                                vmin=vmin, vmax=vmax, linewidths=0)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{gene}: {title}", fontsize=10)
            fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.025)
    fig.suptitle(
        f"Leakage-controlled HER2ST {sample} spatial expression maps\n"
        "Genes were specified before plotting; measured and predicted panels share each gene's color scale",
        y=1.005, fontsize=12,
    )
    fig.tight_layout()
    save(fig, output_dir / "figure3_revised_spatial")
    pd.DataFrame(marker_rows).to_csv(metrics_dir / "formal_spatial_marker_metrics.csv", index=False)


def safe_gene_corr(values):
    matrix = np.corrcoef(values, rowvar=False)
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def plot_ggc(x0_root, output_dir, metrics_dir):
    rows = []
    matrices = []
    for index in range(3):
        _, genes, pred, gt, manifest = load_fold(x0_root, index)
        hvg50 = [gene for gene in manifest["hvg_order"][:50] if gene in genes]
        if len(hvg50) != 50:
            raise ValueError(f"Fold {index} has {len(hvg50)} available genes in frozen HVG50")
        indices = [genes.index(gene) for gene in hvg50]
        measured = safe_gene_corr(gt[:, indices])
        predicted = safe_gene_corr(pred[:, indices])
        upper = np.triu_indices(50, k=1)
        ggc = float(pearsonr(measured[upper], predicted[upper]).statistic)
        mae = float(np.mean(np.abs(measured[upper] - predicted[upper])))
        rows.append({
            "fold": f"her2st_fold{index}",
            "test_section": manifest["test"],
            "gene_subset": "training-derived HVG50",
            "n_genes": 50,
            "ggc_upper_triangle_pcc": ggc,
            "ggc_upper_triangle_mae": mae,
        })
        matrices.append((manifest["test"], measured, predicted, np.abs(measured - predicted), ggc))

    frame = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metrics_dir / "formal_ggc_metrics.csv", index=False)
    summary = {
        "n_folds": 3,
        "ggc_pcc_mean": float(frame["ggc_upper_triangle_pcc"].mean()),
        "ggc_pcc_sd": float(frame["ggc_upper_triangle_pcc"].std(ddof=1)),
        "ggc_mae_mean": float(frame["ggc_upper_triangle_mae"].mean()),
        "ggc_mae_sd": float(frame["ggc_upper_triangle_mae"].std(ddof=1)),
        "subset_source": "training-section raw-count HVG ranking frozen within each fold",
    }
    (metrics_dir / "formal_ggc_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    fig = plt.figure(figsize=(10.2, 9.8))
    grid = fig.add_gridspec(
        4, 3, height_ratios=[1, 1, 1, 0.045],
        left=0.04, right=0.96, bottom=0.08, top=0.94,
        wspace=0.12, hspace=0.24,
    )
    axes = np.empty((3, 3), dtype=object)
    for row in range(3):
        for col in range(3):
            axes[row, col] = fig.add_subplot(grid[row, col])
    corr_cax = fig.add_subplot(grid[3, :2])
    error_cax = fig.add_subplot(grid[3, 2])
    corr_image = error_image = None
    for row, (sample, measured, predicted, error, ggc) in enumerate(matrices):
        for col, (matrix, title) in enumerate([
            (measured, "Measured"), (predicted, "Predicted"), (error, "Absolute difference")
        ]):
            ax = axes[row, col]
            if col < 2:
                corr_image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1,
                                       interpolation="nearest")
            else:
                error_image = ax.imshow(matrix, cmap="magma", vmin=0, vmax=1,
                                        interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{sample}: {title}" + (f"\nGGC PCC={ggc:.3f}" if col == 1 else ""),
                         fontsize=9.5)
    fig.colorbar(
        corr_image, cax=corr_cax, orientation="horizontal",
        label="Gene--gene correlation",
    )
    fig.colorbar(
        error_image, cax=error_cax, orientation="horizontal",
        label="Absolute difference",
    )
    fig.suptitle("Leakage-controlled gene--gene correlation structure for training-derived HVG50",
                 y=0.995, fontsize=12)
    save(fig, output_dir / "figure4_revised_ggc")


def main():
    args = parse_args()
    requested = [gene.strip() for gene in args.genes.split(",") if gene.strip()]
    plot_spatial(args.x0_root.resolve(), args.her2_data_root.resolve(),
                 args.output_dir.resolve(), args.metrics_dir.resolve(), requested)
    plot_ggc(args.x0_root.resolve(), args.output_dir.resolve(), args.metrics_dir.resolve())


if __name__ == "__main__":
    main()
