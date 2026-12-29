#!/usr/bin/env python3
"""Aggregate every pre-specified X5 extension result without fold selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def mean_sd(frame: pd.DataFrame, excluded: set[str] | None = None):
    excluded = excluded or set()
    numeric = frame.drop(columns=list(excluded), errors="ignore").select_dtypes("number")
    return {
        "mean": numeric.mean().to_dict(),
        "sd": numeric.std(ddof=1).to_dict() if len(frame) > 1 else {},
    }


def main():
    args = parse_args()
    root = args.experiments_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    fold_names = ["her2st_fold6", "her2st_fold7", "her2st_fold8"]

    x0_rows = []
    x1_rows = []
    x2_rows = []
    pathway_frames = []
    for fold in fold_names:
        x0 = json.loads(
            (root / "X0_leakage_controlled_baseline" / fold / "summary.json").read_text()
        )
        test = x0["metrics"]["test"]
        conformal = x0["conformal"]
        x0_rows.append({
            "fold": fold,
            "test_index": x0["test_index"],
            "pcc_all_mean": test["pcc_all_mean"],
            "spot_pcc_mean": test["spot_pcc_mean"],
            "mse_all": test["mse_all"],
            "hvg50_pcc": test["hvg50_pcc"],
            "heg50_pcc": test["heg50_pcc"],
            "coverage": conformal["actual_coverage"],
            "interval_width": conformal["mean_interval_width"],
        })

        x1_dir = root / "X1_confidence_biology" / fold
        x1 = json.loads((x1_dir / "results" / "summary.json").read_text())
        x1_rows.append({
            "fold": fold,
            "confidence_mse_rho": x1["spearman_confidence_mse"],
            "confidence_pcc_rho": x1["spearman_confidence_pcc"],
            "high20_mean_mse": x1["high20_mean_mse"],
            "low20_mean_mse": x1["low20_mean_mse"],
            "high20_mean_pcc": x1["high20_mean_pcc"],
            "low20_mean_pcc": x1["low20_mean_pcc"],
        })
        pathway = pd.read_csv(
            x1_dir / "results_expanded_pathways" / "biological_set_metrics.csv"
        )
        pathway = pathway[pathway["set_type"] == "pathway"].copy()
        pathway.insert(0, "fold", fold)
        pathway_frames.append(pathway)

        x2 = json.loads(
            (root / "X2_morphology_perturbation" / fold / "results" / "summary.json").read_text()
        )
        if not x2["full_replication"]["array_equal"]:
            raise ValueError(f"X2 full replay failed for {fold}")
        for row in x2["rows"]:
            x2_rows.append({"fold": fold, **row})

    x0_frame = pd.DataFrame(x0_rows)
    x1_frame = pd.DataFrame(x1_rows)
    x2_frame = pd.DataFrame(x2_rows)
    pathways = pd.concat(pathway_frames, ignore_index=True)
    x0_frame.to_csv(out / "b_fold_metrics.csv", index=False)
    x1_frame.to_csv(out / "b_confidence_metrics.csv", index=False)
    x2_frame.to_csv(out / "b_x2_metrics.csv", index=False)
    pathways.to_csv(out / "b_pathway_metrics.csv", index=False)

    x2_summary = []
    for mode, frame in x2_frame.groupby("mode", sort=False):
        values = mean_sd(frame, {"fold"})
        x2_summary.append({"mode": mode, **values["mean"], **{
            f"{key}_sd": value for key, value in values["sd"].items()
        }})
    pd.DataFrame(x2_summary).to_csv(out / "b_x2_summary.csv", index=False)

    pathway_summary = []
    for name, frame in pathways.groupby("set_name", sort=False):
        valid = frame.dropna(subset=[
            "high20_mean_pcc", "low20_mean_pcc",
            "high20_mean_mse", "low20_mean_mse",
        ])
        both = (
            (valid["high20_mean_pcc"] > valid["low20_mean_pcc"])
            & (valid["high20_mean_mse"] < valid["low20_mean_mse"])
        )
        pathway_summary.append({
            "set_name": name,
            "n_folds": int(len(frame)),
            "n_valid_folds": int(len(valid)),
            "n_folds_both_better": int(both.sum()),
            "all_three_folds_valid_and_both_better": bool(
                len(frame) == 3 and len(valid) == 3 and both.all()
            ),
        })
    pd.DataFrame(pathway_summary).to_csv(out / "b_pathway_summary.csv", index=False)

    patient = {}
    for direction in ("patient_disjoint_A_to_B", "patient_disjoint_B_to_A"):
        patient[direction] = json.loads(
            (root / "X5_prespecified_extension" / direction / "per_section" / "summary.json")
            .read_text()
        )

    result = {
        "protocol": str(root / "X5_prespecified_extension" / "PROTOCOL.md"),
        "patient_b_section_folds": mean_sd(x0_frame, {"fold", "test_index"}),
        "patient_b_confidence": mean_sd(x1_frame, {"fold"}),
        "prespecified_confidence_gate": {
            "all_three_confidence_mse_rho_negative": bool(
                (x1_frame["confidence_mse_rho"] < 0).all()
            ),
            "all_three_high20_mse_below_low20": bool(
                (x1_frame["high20_mean_mse"] < x1_frame["low20_mean_mse"]).all()
            ),
            "additional_all_three_confidence_pcc_rho_positive": bool(
                (x1_frame["confidence_pcc_rho"] > 0).all()
            ),
            "additional_all_three_high20_pcc_above_low20": bool(
                (x1_frame["high20_mean_pcc"] > x1_frame["low20_mean_pcc"]).all()
            ),
        },
        "b_pathways_consistent_all_three": [
            row["set_name"] for row in pathway_summary
            if row["all_three_folds_valid_and_both_better"]
        ],
        "patient_disjoint": patient,
        "status": "all_pre_specified_x5_conditions_retained",
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
