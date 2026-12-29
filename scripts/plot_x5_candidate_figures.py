#!/usr/bin/env python3
"""Plot candidate six-fold confidence and perturbation revision figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BLUE = "#3B6FB6"
ORANGE = "#DD8452"
GREEN = "#55A868"
PURPLE = "#8172B2"
RED = "#C44E52"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x1-aggregate", required=True, type=Path)
    parser.add_argument("--x2-summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def clean(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2, linewidth=0.7)


def panel(axis, label):
    axis.text(-0.12, 1.05, label, transform=axis.transAxes, fontsize=14,
              fontweight="bold", va="top")


def save(fig, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confidence(aggregate: Path, out: Path):
    folds = pd.read_csv(aggregate / "fold_metrics.csv")
    stability = pd.read_csv(aggregate / "pairwise_confidence_stability.csv")
    expected = [f"her2st_fold{i}" for i in (0, 1, 2, 6, 7, 8)]
    folds = folds.set_index("fold").loc[expected].reset_index()
    labels = ["A1", "A2", "A3", "B1", "B2", "B3"]
    x = np.arange(len(folds))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8))
    ax = axes[0, 0]
    ax.bar(x - width / 2, folds["high20_mean_mse"], width,
           label="High confidence", color=BLUE)
    ax.bar(x + width / 2, folds["low20_mean_mse"], width,
           label="Low confidence", color=ORANGE)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Gene MSE")
    ax.legend(frameon=False, fontsize=9)
    clean(ax); panel(ax, "A")

    ax = axes[0, 1]
    ax.bar(x, folds["confidence_mse_rho"], color=PURPLE)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylim(-1, 0.05)
    ax.set_ylabel("Confidence--MSE Spearman rho")
    clean(ax); panel(ax, "B")

    ax = axes[1, 0]
    ax.bar(x - width / 2, folds["high20_mean_pcc"], width,
           label="High confidence", color=BLUE)
    ax.bar(x + width / 2, folds["low20_mean_pcc"], width,
           label="Low confidence", color=ORANGE)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Gene PCC")
    ax.legend(frameon=False, fontsize=9)
    clean(ax); panel(ax, "C")

    ax = axes[1, 1]
    within_a = stability[
        stability["fold_a"].isin(expected[:3]) & stability["fold_b"].isin(expected[:3])
    ]
    within_b = stability[
        stability["fold_a"].isin(expected[3:]) & stability["fold_b"].isin(expected[3:])
    ]
    for xpos, (name, frame, color) in enumerate([
        ("Patient A", within_a, PURPLE), ("Patient B", within_b, GREEN)
    ]):
        values = frame["confidence_spearman_shared_genes"].to_numpy(float)
        jitter = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(np.full(len(values), xpos) + jitter, values, color=color, s=48, zorder=3)
        ax.hlines(values.mean(), xpos - 0.18, xpos + 0.18, color="black", linewidth=2)
    ax.set_xticks([0, 1], ["Patient A", "Patient B"])
    ax.set_ylim(-0.05, 0.85)
    ax.set_ylabel("Within-patient confidence-rank rho")
    clean(ax); panel(ax, "D")

    fig.suptitle("Confidence validation across six leakage-controlled HER2ST section folds",
                 y=1.01, fontsize=14)
    fig.tight_layout()
    save(fig, out / "figure5_x5_sixfold_confidence")
    folds.to_csv(out / "figure5_x5_source_data.csv", index=False)


X2_LABELS = {
    "evidence_residual_removed": "Evidence\nresidual",
    "target_residual_branch_removed": "Target\nbranch",
    "neighbor_residual_branch_removed": "Neighbor\nbranch",
    "center_query_removed": "Center\nquery",
    "neighbor_spot_shuffle": "Neighbor\nshuffle",
    "center_grayscale": "Target\ngrayscale",
    "center_channel_permute": "Target channel\npermutation",
}


def plot_perturbation(summary_path: Path, out: Path):
    frame = pd.read_csv(summary_path)
    frame = frame[frame["mode"] != "full"].reset_index(drop=True)
    x = np.arange(len(frame))
    labels = [X2_LABELS.get(value, value) for value in frame["mode"]]
    specs = [
        ("delta_pcc_all_vs_full_mean", "delta_pcc_all_vs_full_std", "Delta all-gene PCC", BLUE),
        ("delta_spot_pcc_vs_full_mean", "delta_spot_pcc_vs_full_std", "Delta spot PCC", PURPLE),
        ("delta_mse_vs_full_mean", "delta_mse_vs_full_std", "Delta MSE", RED),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8.4), sharex=True)
    for index, (mean_col, sd_col, ylabel, color) in enumerate(specs):
        ax = axes[index]
        ax.bar(x, frame[mean_col], yerr=frame[sd_col], capsize=3,
               color=color, edgecolor="none", alpha=0.92)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(ylabel)
        clean(ax); panel(ax, chr(ord("A") + index))
    axes[-1].set_xticks(x, labels)
    fig.suptitle("Fixed-checkpoint evidence perturbations across six HER2ST folds",
                 y=1.01, fontsize=14)
    fig.text(0.01, 0.005,
             "Bars show mean and sample SD; positive MSE change indicates worse reconstruction.",
             fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out / "figure6_x5_sixfold_perturbation")
    frame.to_csv(out / "figure6_x5_source_data.csv", index=False)


def main():
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plot_confidence(args.x1_aggregate.resolve(), out)
    plot_perturbation(args.x2_summary.resolve(), out)


if __name__ == "__main__":
    main()
