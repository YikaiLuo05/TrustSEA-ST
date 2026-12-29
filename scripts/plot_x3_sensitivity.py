#!/usr/bin/env python3
"""Plot fixed-checkpoint prior-graph sensitivity relative to baseline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "leave_out_gene2vec": "No Gene2Vec\nrelations",
    "leave_out_string": "No STRING\nrelations",
    "leave_out_msigdb": "No MSigDB\nrelations",
    "leave_out_go": "No GO\nrelations",
    "equal_weight": "Equal weights",
    "string_0p2": "STRING = 0.2\n(equal ratios)",
    "string_1p2": "STRING = 1.2",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", required=True, type=Path)
    p.add_argument("--output-prefix", required=True, type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["config"] != "baseline"]
    labels = [LABELS.get(row["config"], row["config"]) for row in rows]
    x = list(range(len(rows)))
    delta_pcc = [float(row["delta_pcc_all_vs_baseline"]) for row in rows]
    delta_mse = [float(row["delta_mse_vs_baseline"]) for row in rows]
    graph_jaccard = [float(row["graph_jaccard_vs_baseline"]) for row in rows]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True)
    axes[0].bar(x, delta_pcc, color="#3B6FB6")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel(r"$\Delta$ all-gene PCC")
    axes[0].set_title("HER2ST fold 0: fixed-checkpoint prior relation-graph sensitivity")

    axes[1].bar(x, delta_mse, color=["#C44E52" if v > 0 else "#55A868" for v in delta_mse])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel(r"$\Delta$ MSE")

    axes[2].bar(x, graph_jaccard, color="#8172B2")
    axes[2].set_ylabel("Graph edge Jaccard\nvs baseline")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=25, ha="right")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    fig.text(
        0.01, 0.01,
        "Learned parameters and checkpoint Gene2Vec node features are fixed; only the inference-time relation graph changes.",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
