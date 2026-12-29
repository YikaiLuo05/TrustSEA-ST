#!/usr/bin/env python3
"""Create manuscript-ready aggregate X1--X3 revision figures."""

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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x1-root", required=True, type=Path)
    p.add_argument("--x2x3-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def panel_label(axis, label):
    axis.text(-0.13, 1.06, label, transform=axis.transAxes, fontsize=13,
              fontweight="bold", va="top")


def clean(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2, linewidth=0.7)


def save(fig, prefix):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_x1(root, out):
    folds = pd.read_csv(root / "aggregate" / "fold_metrics.csv")
    stability = pd.read_csv(root / "aggregate" / "pairwise_confidence_stability.csv")
    compartment = pd.read_csv(
        root / "her2st_fold0" / "results" / "compartment_contrast_metrics.csv"
    )
    pathways = pd.read_csv(
        root / "aggregate_expanded_pathways" / "expanded_pathway_metrics_by_fold.csv"
    )
    fold_labels = ["A1", "A2", "A3"]
    x = np.arange(3)
    width = 0.36

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.4))
    ax = axes[0, 0]
    ax.bar(x - width / 2, folds["high20_mean_mse"], width, label="High confidence", color=BLUE)
    ax.bar(x + width / 2, folds["low20_mean_mse"], width, label="Low confidence", color=ORANGE)
    ax.set_xticks(x, fold_labels)
    ax.set_ylabel("Gene MSE")
    ax.legend(frameon=False, fontsize=9)
    clean(ax); panel_label(ax, "A")

    ax = axes[0, 1]
    ax.bar(x, folds["confidence_mse_rho"], color=PURPLE)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, fold_labels)
    ax.set_ylim(-1, 0.1)
    ax.set_ylabel("Confidence--MSE Spearman rho")
    clean(ax); panel_label(ax, "B")

    ax = axes[0, 2]
    pairs = ["A1--A2", "A1--A3", "A2--A3"]
    ax.bar(x - width / 2, stability["confidence_spearman_shared_genes"], width,
           label="Confidence-rank rho", color=GREEN)
    ax.bar(x + width / 2, stability["high20_jaccard"], width,
           label="High-quintile Jaccard", color=PURPLE)
    ax.set_xticks(x, pairs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Cross-fold stability")
    ax.legend(frameon=False, fontsize=9)
    clean(ax); panel_label(ax, "C")

    ax = axes[1, 0]
    cx = np.arange(len(compartment))
    labels = ["Adipose", "In situ", "Connective", "Invasive"]
    ax.bar(cx - width / 2, compartment["contrast_pcc_high20"], width,
           label="High confidence", color=BLUE)
    ax.bar(cx + width / 2, compartment["contrast_pcc_low20"], width,
           label="Low confidence", color=ORANGE)
    ax.set_xticks(cx, labels, rotation=18, ha="right")
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("A1 compartment-contrast PCC")
    ax.legend(frameon=False, fontsize=9)
    clean(ax); panel_label(ax, "D")

    for col, (set_name, short_name) in enumerate([
        ("KEGG_ERBB_SIGNALING_PATHWAY", "KEGG ERBB signaling"),
        ("REACTOME_INTERFERON_SIGNALING", "Reactome interferon signaling"),
    ], start=1):
        ax = axes[1, col]
        subset = pathways[pathways["set_name"] == set_name].set_index("fold")
        subset = subset.loc[["her2st_fold0", "her2st_fold1", "her2st_fold2"]]
        ax.bar(x - width / 2, subset["high20_mean_pcc"], width,
               label="High confidence", color=BLUE)
        ax.bar(x + width / 2, subset["low20_mean_pcc"], width,
               label="Low confidence", color=ORANGE)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x, fold_labels)
        ax.set_ylabel("Pathway-pattern PCC")
        ax.set_title(short_name, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        clean(ax); panel_label(ax, chr(ord("D") + col))

    fig.suptitle("Confidence-stratified validation across three leakage-controlled HER2ST folds",
                 y=1.01, fontsize=13)
    fig.tight_layout()
    save(fig, out / "figure5_confidence_validation")


X2_LABELS = {
    "evidence_residual_removed": "Evidence\nresidual",
    "target_residual_branch_removed": "Target\nbranch",
    "neighbor_residual_branch_removed": "Neighbor\nbranch",
    "center_query_removed": "Center\nquery",
    "neighbor_spot_shuffle": "Neighbor\nshuffle",
    "center_grayscale": "Target\ngrayscale",
    "center_channel_permute": "Target channel\npermutation",
}


def plot_x2(root, out):
    frame = pd.read_csv(root / "x2_summary.csv")
    frame = frame[frame["mode"] != "full"].reset_index(drop=True)
    x = np.arange(len(frame))
    labels = [X2_LABELS.get(v, v) for v in frame["mode"]]
    specs = [
        ("delta_pcc_all_vs_full_mean", "delta_pcc_all_vs_full_std", r"$\Delta$ all-gene PCC", BLUE),
        ("delta_spot_pcc_vs_full_mean", "delta_spot_pcc_vs_full_std", r"$\Delta$ spot PCC", PURPLE),
        ("delta_mse_vs_full_mean", "delta_mse_vs_full_std", r"$\Delta$ MSE", RED),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8.4), sharex=True)
    for i, (mean_col, sd_col, ylabel, color) in enumerate(specs):
        ax = axes[i]
        ax.bar(x, frame[mean_col], yerr=frame[sd_col], capsize=3, color=color,
               edgecolor="none", alpha=0.92)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(ylabel)
        clean(ax); panel_label(ax, chr(ord("A") + i))
    axes[-1].set_xticks(x, labels)
    fig.suptitle("Fixed-checkpoint evidence and morphology-path perturbations (three HER2ST folds)",
                 y=1.01, fontsize=13)
    fig.text(0.01, 0.005,
             "Bars show mean and sample SD. Positive MSE change indicates worse reconstruction. "
             "Color probes modify only the raw target path.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out / "figure6_evidence_perturbation")


X3_LABELS = {
    "leave_out_gene2vec": "No\nGene2Vec",
    "leave_out_string": "No\nSTRING",
    "leave_out_msigdb": "No\nMSigDB",
    "leave_out_go": "No\nGO",
    "equal_weight": "Equal\nweights",
    "string_0p2": "STRING\n0.2",
    "string_1p2": "STRING\n1.2",
}


def plot_x3(root, out):
    frame = pd.read_csv(root / "x3_summary.csv")
    frame = frame[frame["config"] != "baseline"].reset_index(drop=True)
    x = np.arange(len(frame))
    labels = [X3_LABELS.get(v, v) for v in frame["config"]]
    specs = [
        ("graph_jaccard_vs_baseline_mean", "graph_jaccard_vs_baseline_std",
         "Graph edge Jaccard vs baseline", PURPLE, False),
        ("delta_spot_pcc_vs_baseline_mean", "delta_spot_pcc_vs_baseline_std",
         r"$\Delta$ spot PCC", BLUE, True),
        ("delta_mse_vs_baseline_mean", "delta_mse_vs_baseline_std",
         r"$\Delta$ MSE", RED, True),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 8.4), sharex=True)
    for i, (mean_col, sd_col, ylabel, color, zero) in enumerate(specs):
        ax = axes[i]
        ax.bar(x, frame[mean_col], yerr=frame[sd_col], capsize=3, color=color,
               edgecolor="none", alpha=0.92)
        if zero:
            ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(ylabel)
        if i == 0:
            ax.set_ylim(0, 1.05)
        clean(ax); panel_label(ax, chr(ord("A") + i))
    axes[-1].set_xticks(x, labels)
    fig.suptitle("Fixed-checkpoint prior relation-graph sensitivity (three HER2ST folds)",
                 y=1.01, fontsize=13)
    fig.text(0.01, 0.005,
             "Bars show mean and sample SD. Checkpoint parameters and Gene2Vec node features are fixed; "
             "only the relation graph changes.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out / "figure7_prior_sensitivity")


def main():
    args = parse_args()
    plot_x1(args.x1_root.resolve(), args.output_dir.resolve())
    plot_x2(args.x2x3_root.resolve(), args.output_dir.resolve())
    plot_x3(args.x2x3_root.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
