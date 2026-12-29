#!/usr/bin/env python3
"""Plot fixed-checkpoint X2 changes relative to the verified full model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "evidence_residual_removed": "Evidence residual\nremoved",
    "target_residual_branch_removed": "Target residual\nbranch removed",
    "neighbor_residual_branch_removed": "Neighbor residual\nbranch removed",
    "center_query_removed": "Center query\nremoved",
    "neighbor_spot_shuffle": "Neighbor--spot\nassignment shuffled",
    "center_grayscale": "Center path\ngrayscale",
    "center_channel_permute": "Center path\nchannels permuted",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["mode"] != "full"]

    labels = [LABELS.get(row["mode"], row["mode"]) for row in rows]
    delta_pcc = [float(row["delta_pcc_all_vs_full"]) for row in rows]
    delta_mse = [float(row["delta_mse_vs_full"]) for row in rows]
    x = list(range(len(rows)))

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True)
    axes[0].bar(x, delta_pcc, color="#3B6FB6")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel(r"$\Delta$ all-gene PCC")
    axes[0].set_title("HER2ST fold 0: fixed-checkpoint perturbations relative to full TrustSEA-ST")

    colors = ["#C44E52" if value > 0 else "#55A868" for value in delta_mse]
    axes[1].bar(x, delta_mse, color=colors)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_ylabel(r"$\Delta$ MSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right")
    axes[1].text(
        0.995,
        0.98,
        "Positive MSE change = worse",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)

    fig.text(
        0.01,
        0.01,
        "Color perturbations affect only the raw target path; cached neighbor and center-query embeddings are unchanged.",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
