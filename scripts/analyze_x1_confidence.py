#!/usr/bin/env python3
"""Analyze whether gene-wise conformal confidence tracks biological accuracy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def _corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(pearsonr(a, b).statistic)


def _zscore_columns(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    return (x - mean) / sd


def _pathway_pattern(pred, gt, indices):
    if len(indices) == 0:
        return float("nan"), float("nan")
    pred_pattern = _zscore_columns(pred[:, indices]).mean(axis=1)
    gt_pattern = _zscore_columns(gt[:, indices]).mean(axis=1)
    return _corr(pred_pattern, gt_pattern), float(np.mean((pred_pattern - gt_pattern) ** 2))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_selected_gmt(path: Path, requested_names):
    requested_names = [str(name) for name in requested_names]
    wanted = set(requested_names)
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3 and fields[0] in wanted:
                found[fields[0]] = [gene for gene in fields[2:] if gene]
    missing = [name for name in requested_names if name not in found]
    if missing:
        raise ValueError(f"Requested GMT sets were not found in {path}: {missing}")
    return {name: found[name] for name in requested_names}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument(
        "--compartment-labels", type=Path, default=None,
        help="Optional HER2ST labeled-coordinate TSV for pathology-compartment contrast analysis.",
    )
    p.add_argument("--min-compartment-spots", type=int, default=10)
    return p.parse_args()


def _compartment_contrasts(
    labels_path, run_dir, pred, gt, genes, confidence, high, low, min_spots, out
):
    manifest = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    sample_id = str(manifest["test"])
    labels_path = labels_path.resolve()
    frame = pd.read_csv(labels_path, sep="\t")
    rounded_x = np.rint(frame["x"].to_numpy(float)).astype(int)
    rounded_y = np.rint(frame["y"].to_numpy(float)).astype(int)
    frame["spot_id"] = [f"{x}x{y}" for x, y in zip(rounded_x, rounded_y)]
    frame = frame.drop_duplicates("spot_id").set_index("spot_id")
    data_root = labels_path.parents[2]
    count_path = data_root / "ST-cnts" / f"{sample_id}.tsv"
    if not count_path.exists():
        raise FileNotFoundError(f"Cannot align compartment labels; missing count table {count_path}")
    count_index = pd.read_csv(count_path, sep="\t", usecols=[0], index_col=0).index.astype(str)
    labels = frame.reindex(count_index)["label"]
    if len(labels) != pred.shape[0]:
        raise ValueError(f"Compartment label alignment has {len(labels)} rows for {pred.shape[0]} predictions")
    valid = labels.notna().to_numpy() & (labels.astype(str).to_numpy() != "undetermined")
    label_values = labels.astype(str).to_numpy()
    high_idx = np.asarray(sorted(high), dtype=int)
    low_idx = np.asarray(sorted(low), dtype=int)
    rows = []
    gene_rows = []
    for label in sorted(set(label_values[valid])):
        in_group = valid & (label_values == label)
        out_group = valid & (label_values != label)
        n_group = int(in_group.sum())
        n_rest = int(out_group.sum())
        if n_group < int(min_spots) or n_rest < int(min_spots):
            continue
        gt_delta = gt[in_group].mean(axis=0) - gt[out_group].mean(axis=0)
        pred_delta = pred[in_group].mean(axis=0) - pred[out_group].mean(axis=0)
        abs_error = np.abs(pred_delta - gt_delta)
        rho = spearmanr(confidence, abs_error, nan_policy="omit")
        rows.append({
            "compartment": label,
            "n_compartment_spots": n_group,
            "n_rest_spots": n_rest,
            "contrast_pcc_all_genes": _corr(pred_delta, gt_delta),
            "contrast_pcc_high20": _corr(pred_delta[high_idx], gt_delta[high_idx]),
            "contrast_pcc_low20": _corr(pred_delta[low_idx], gt_delta[low_idx]),
            "contrast_mae_all_genes": float(abs_error.mean()),
            "contrast_mae_high20": float(abs_error[high_idx].mean()),
            "contrast_mae_low20": float(abs_error[low_idx].mean()),
            "spearman_confidence_contrast_abs_error": float(rho.statistic),
            "spearman_confidence_contrast_abs_error_p": float(rho.pvalue),
        })
        for j, gene in enumerate(genes):
            gene_rows.append({
                "compartment": label,
                "gene": gene,
                "confidence": float(confidence[j]),
                "measured_contrast": float(gt_delta[j]),
                "predicted_contrast": float(pred_delta[j]),
                "absolute_contrast_error": float(abs_error[j]),
                "confidence_stratum": "high20" if j in high else "low20" if j in low else "middle60",
            })
    pd.DataFrame(rows).to_csv(out / "compartment_contrast_metrics.csv", index=False)
    pd.DataFrame(gene_rows).to_csv(out / "compartment_gene_contrasts.csv", index=False)
    return {
        "sample_id": sample_id,
        "labels_path": str(labels_path),
        "labels_sha256": _sha256(labels_path),
        "min_compartment_spots": int(min_spots),
        "n_labeled_spots_excluding_undetermined": int(valid.sum()),
        "n_compartments_analyzed": int(len(rows)),
        "compartments": rows,
        "status": "reviewer_motivated_post_hoc_pathology_compartment_analysis",
    }


def run(args):
    run_dir = args.run_dir.resolve()
    config_path = args.config.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    pathway_sets = dict(cfg.get("pathway_sets", {}))
    gmt_path = None
    if cfg.get("msigdb_pathway_names"):
        gmt_path = Path(cfg["msigdb_gmt_path"]).resolve()
        pathway_sets.update(_load_selected_gmt(gmt_path, cfg["msigdb_pathway_names"]))

    genes = (run_dir / "test" / "gene_list.txt").read_text(encoding="utf-8").splitlines()
    pred = np.load(run_dir / "test" / "test_pred.npy").astype(float)
    gt = np.load(run_dir / "test" / "test_gt.npy").astype(float)
    conf = pd.read_csv(run_dir / "conformal" / "gene_confidence.csv")
    if list(conf["gene"].astype(str)) != genes:
        raise ValueError("gene_confidence.csv and test gene list are not in the same order")
    if pred.shape != gt.shape or pred.shape[1] != len(genes):
        raise ValueError(f"array/panel shape mismatch: pred={pred.shape}, gt={gt.shape}, genes={len(genes)}")

    # Recompute the quantities used for the analysis from the saved arrays.
    pcc = np.full(len(genes), np.nan, dtype=float)
    mse = np.mean((pred - gt) ** 2, axis=0)
    q = conf["q"].to_numpy(float)
    confidence = 1.0 / (2.0 * q + 1e-8)
    coverage = np.mean((gt >= pred - q.reshape(1, -1)) & (gt <= pred + q.reshape(1, -1)), axis=0)
    for j in range(len(genes)):
        pcc[j] = _corr(pred[:, j], gt[:, j])

    order = np.argsort(-confidence, kind="mergesort")
    k = max(1, int(np.ceil(0.20 * len(genes))))
    high = set(order[:k].tolist())
    low = set(order[-k:].tolist())
    all_idx = np.arange(len(genes))

    gene_level = pd.DataFrame({
        "gene": genes,
        "panel_index": all_idx,
        "q": q,
        "confidence": confidence,
        "pcc": pcc,
        "mse": mse,
        "coverage": coverage,
        "confidence_rank": np.argsort(np.argsort(-confidence, kind="mergesort"), kind="mergesort") + 1,
        "confidence_stratum": ["high20" if i in high else "low20" if i in low else "middle60" for i in all_idx],
    })
    gene_level.to_csv(out / "gene_level_metrics.csv", index=False)

    marker_rows = []
    resolved = {"marker_sets": {}, "pathway_sets": {}}
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    for kind, sets in (("marker", cfg.get("marker_sets", {})), ("pathway", pathway_sets)):
        for name, requested in sets.items():
            requested = [str(g) for g in requested]
            present = [g for g in requested if g in gene_to_idx]
            missing = [g for g in requested if g not in gene_to_idx]
            indices = [gene_to_idx[g] for g in present]
            resolved[f"{kind}_sets"][name] = {"requested": requested, "present": present, "missing": missing}
            if kind == "marker":
                high_present = [i for i in indices if i in high]
                low_present = [i for i in indices if i in low]
                marker_rows.append({
                    "set_type": kind,
                    "set_name": name,
                    "n_requested": len(requested),
                    "n_present": len(present),
                    "n_missing": len(missing),
                    "mean_confidence": float(np.mean(confidence[indices])) if indices else np.nan,
                    "mean_pcc": float(np.nanmean(pcc[indices])) if indices else np.nan,
                    "mean_mse": float(np.mean(mse[indices])) if indices else np.nan,
                    "high20_fraction": float(len(high_present) / len(indices)) if indices else np.nan,
                    "low20_fraction": float(len(low_present) / len(indices)) if indices else np.nan,
                    "high20_mean_pcc": float(np.nanmean(pcc[high_present])) if high_present else np.nan,
                    "low20_mean_pcc": float(np.nanmean(pcc[low_present])) if low_present else np.nan,
                    "high20_mean_mse": float(np.mean(mse[high_present])) if high_present else np.nan,
                    "low20_mean_mse": float(np.mean(mse[low_present])) if low_present else np.nan,
                })
            else:
                pattern_pcc, pattern_mse = _pathway_pattern(pred, gt, indices)
                high_indices = [i for i in indices if i in high]
                low_indices = [i for i in indices if i in low]
                high_pcc, high_mse = _pathway_pattern(pred, gt, high_indices)
                low_pcc, low_mse = _pathway_pattern(pred, gt, low_indices)
                marker_rows.append({
                    "set_type": kind,
                    "set_name": name,
                    "n_requested": len(requested),
                    "n_present": len(present),
                    "n_missing": len(missing),
                    "mean_confidence": float(np.mean(confidence[indices])) if indices else np.nan,
                    "mean_pcc": pattern_pcc,
                    "mean_mse": pattern_mse,
                    "high20_fraction": float(len(high_indices) / len(indices)) if indices else np.nan,
                    "low20_fraction": float(len(low_indices) / len(indices)) if indices else np.nan,
                    "high20_mean_pcc": high_pcc,
                    "low20_mean_pcc": low_pcc,
                    "high20_mean_mse": high_mse,
                    "low20_mean_mse": low_mse,
                })
    pd.DataFrame(marker_rows).to_csv(out / "biological_set_metrics.csv", index=False)
    (out / "resolved_sets.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")

    rho_mse = spearmanr(confidence, mse, nan_policy="omit")
    rho_pcc = spearmanr(confidence, np.nan_to_num(pcc, nan=0.0), nan_policy="omit")
    rho_cov = spearmanr(confidence, coverage, nan_policy="omit")
    compartment_analysis = None
    if args.compartment_labels is not None:
        compartment_analysis = _compartment_contrasts(
            args.compartment_labels,
            run_dir,
            pred,
            gt,
            genes,
            confidence,
            high,
            low,
            args.min_compartment_spots,
            out,
        )
    summary = {
        "run_dir": str(run_dir),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "msigdb_gmt_path": str(gmt_path) if gmt_path is not None else None,
        "msigdb_gmt_sha256": _sha256(gmt_path) if gmt_path is not None else None,
        "n_spots": int(pred.shape[0]),
        "n_genes": int(pred.shape[1]),
        "high20_genes": int(k),
        "high20_mean_pcc": float(np.nanmean(pcc[order[:k]])),
        "high20_mean_mse": float(np.mean(mse[order[:k]])),
        "low20_mean_pcc": float(np.nanmean(pcc[order[-k:]])),
        "low20_mean_mse": float(np.mean(mse[order[-k:]])),
        "all_mean_pcc": float(np.nanmean(pcc)),
        "all_mean_mse": float(np.mean(mse)),
        "all_mean_coverage": float(np.mean(coverage)),
        "spearman_confidence_mse": float(rho_mse.statistic),
        "spearman_confidence_mse_p": float(rho_mse.pvalue),
        "spearman_confidence_pcc": float(rho_pcc.statistic),
        "spearman_confidence_pcc_p": float(rho_pcc.pvalue),
        "spearman_confidence_coverage": float(rho_cov.statistic),
        "spearman_confidence_coverage_p": float(rho_cov.pvalue),
        "compartment_analysis": compartment_analysis,
        "status": "single_fold_exploratory_pending_replication",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(5.5, 4.2))
        plt.scatter(confidence, mse, s=8, alpha=0.35, color="#2b6cb0", edgecolors="none")
        plt.xlabel("Gene-wise conformal confidence")
        plt.ylabel("Test gene MSE")
        plt.title("Confidence versus gene-level error (HER2ST fold)")
        plt.tight_layout()
        plt.savefig(out / "confidence_vs_mse.png", dpi=220)
        plt.close()
    except Exception as exc:  # plotting is auxiliary to the numeric analysis
        (out / "plot_warning.txt").write_text(f"Plot unavailable: {exc}\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
