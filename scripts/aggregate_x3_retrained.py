#!/usr/bin/env python3
"""Compare selected X3 same-seed retraining runs with the fold-0 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--variant", action="append", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(name, root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    metrics = summary["metrics"]["test"]
    epochs_completed = summary.get("runtime_profile", {}).get("training", {}).get("epochs_completed")
    return {
        "variant": name,
        "seed": int(config["seed"]),
        "test_index": int(summary["test_index"]),
        "gene2vec_weight": float(config["gene2vec_weight"]),
        "string_weight": float(config["string_weight"]),
        "msigdb_weight": float(config["msigdb_weight"]),
        "go_weight": float(config["go_weight"]),
        "gene_panel_sha256": digest(root / "gene_panel.txt"),
        "pcc_all_mean": float(metrics["pcc_all_mean"]),
        "spot_pcc_mean": float(metrics["spot_pcc_mean"]),
        "mse_all": float(metrics["mse_all"]),
        "hvg50_pcc": float(metrics["hvg50_pcc"]),
        "heg50_pcc": float(metrics["heg50_pcc"]),
        "best_checkpoint": summary["best_checkpoint"],
        "epochs_completed": int(epochs_completed) if epochs_completed is not None else None,
    }


def main():
    args = parse_args()
    baseline = args.baseline.resolve()
    rows = [record("baseline", baseline)]
    rows.extend(record(path.name, path.resolve()) for path in args.variant)
    base = rows[0]
    for row in rows:
        row["same_seed_as_baseline"] = row["seed"] == base["seed"]
        row["same_test_index_as_baseline"] = row["test_index"] == base["test_index"]
        row["same_gene_panel_as_baseline"] = row["gene_panel_sha256"] == base["gene_panel_sha256"]
        row["delta_pcc_all_vs_baseline"] = row["pcc_all_mean"] - base["pcc_all_mean"]
        row["delta_spot_pcc_vs_baseline"] = row["spot_pcc_mean"] - base["spot_pcc_mean"]
        row["delta_mse_vs_baseline"] = row["mse_all"] - base["mse_all"]
        row["delta_hvg50_pcc_vs_baseline"] = row["hvg50_pcc"] - base["hvg50_pcc"]
        row["delta_heg50_pcc_vs_baseline"] = row["heg50_pcc"] - base["heg50_pcc"]

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "retrained_metrics.csv", index=False)
    comparison = {
        "baseline": str(baseline),
        "rows": rows,
        "fairness_gate": {
            "all_same_seed": all(row["same_seed_as_baseline"] for row in rows),
            "all_same_test_index": all(row["same_test_index_as_baseline"] for row in rows),
            "all_same_gene_panel": all(row["same_gene_panel_as_baseline"] for row in rows),
        },
        "interpretation": (
            "Selected same-seed retraining comparison; one outer fold, so deltas are descriptive "
            "and do not establish universal source or weight optimality."
        ),
    }
    (out / "retrained_summary.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
