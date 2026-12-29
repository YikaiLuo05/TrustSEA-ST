#!/usr/bin/env python3
"""Plot leakage-controlled cross-dataset point metrics without legacy baselines."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x0-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-data", required=True, type=Path)
    return parser.parse_args()


def load_results(root: Path):
    her2 = json.loads((root / "aggregate" / "summary.json").read_text(encoding="utf-8"))
    rows = [{
        "dataset": "HER2ST",
        "scope": "mean_sd_three_section_folds",
        "n_folds": int(her2["n_completed_folds"]),
        **{key: float(value) for key, value in her2["means"].items()},
        **{f"{key}_sd": float(value) for key, value in her2["std"].items()},
    }]
    for folder, label in (("dlpfc_fold0", "DLPFC"), ("cscc_fold0", "cSCC")):
        summary = json.loads((root / folder / "summary.json").read_text(encoding="utf-8"))
        metrics = summary["metrics"]["test"]
        rows.append({
            "dataset": label,
            "scope": "single_section_fold0",
            "n_folds": 1,
            "pcc_all_mean": float(metrics["pcc_all_mean"]),
            "hvg50_pcc": float(metrics["hvg50_pcc"]),
            "heg50_pcc": float(metrics["heg50_pcc"]),
            "spot_pcc_mean": float(metrics["spot_pcc_mean"]),
            "mse_all": float(metrics["mse_all"]),
            "coverage": float(summary["conformal"]["actual_coverage"]),
            "interval_width": float(summary["conformal"]["mean_interval_width"]),
        })
    return rows


def write_source_data(path: Path, rows: list[dict]):
    fields = [
        "dataset", "scope", "n_folds", "pcc_all_mean", "hvg50_pcc",
        "heg50_pcc", "spot_pcc_mean", "mse_all", "coverage", "interval_width",
        "pcc_all_mean_sd", "hvg50_pcc_sd", "heg50_pcc_sd",
        "spot_pcc_mean_sd", "mse_all_sd", "coverage_sd", "interval_width_sd",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def plot(rows: list[dict], output_dir: Path):
    labels = [row["dataset"] for row in rows]
    colors = ["#287271", "#D1495B", "#3D5A80"]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4))

    ax = axes[0, 0]
    metrics = [("pcc_all_mean", "All genes"), ("hvg50_pcc", "HVG50"), ("heg50_pcc", "HEG50")]
    x = np.arange(len(labels))
    width = 0.23
    for offset, (key, name) in enumerate(metrics):
        values = [row[key] for row in rows]
        errors = [row.get(f"{key}_sd", np.nan) for row in rows]
        ax.bar(x + (offset - 1) * width, values, width, yerr=errors, capsize=3,
               color=colors[offset], label=name, edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Gene-wise PCC")
    ax.set_title("A  Gene-level correlation")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")

    panels = [
        (axes[0, 1], "spot_pcc_mean", "Spot-wise PCC", "B  Spot-level correlation"),
        (axes[1, 0], "mse_all", "MSE", "C  Reconstruction error"),
        (axes[1, 1], "coverage", "Empirical coverage", "D  Gene-wise conformal coverage"),
    ]
    for ax, key, ylabel, title in panels:
        values = [row[key] for row in rows]
        errors = [row.get(f"{key}_sd", np.nan) for row in rows]
        ax.bar(x, values, yerr=errors, capsize=3, color=colors,
               edgecolor="white", linewidth=0.6, width=0.62)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axhline(0, color="#444444", linewidth=0.8)
        if key == "coverage":
            ax.axhline(0.90, color="#111111", linewidth=1.0, linestyle="--", label="Target 0.90")
            ax.set_ylim(0, 1.02)
            ax.legend(frameon=False, fontsize=8)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
    fig.suptitle("Leakage-controlled section-level results", fontsize=13)
    fig.text(
        0.5, 0.005,
        "HER2ST: mean and sample SD across A1--A3. DLPFC and cSCC: fold-0 point estimates.",
        ha="center", fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "figure2_revised_main_results.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "figure2_revised_main_results.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    rows = load_results(args.x0_root.resolve())
    write_source_data(args.source_data.resolve(), rows)
    plot(rows, args.output_dir.resolve())


if __name__ == "__main__":
    main()
