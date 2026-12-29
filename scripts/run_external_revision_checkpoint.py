#!/usr/bin/env python3
"""Evaluate one frozen revision checkpoint on two strictly held-out 10x slides."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trustsea_st._compat.predict import compute_all_metrics, test as predict_dataset
from trustsea_st.calibration.gene_wise_conformal.pipeline import run_confidence_analysis
from trustsea_st.config import TrustSEAConfig
from trustsea_st.external_bc import (
    BCExternalSlideDataset,
    build_gene_intersection,
    external_evidence_bank,
)
from trustsea_st.training import build_model, set_reproducible_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision-run", required=True, type=Path)
    parser.add_argument("--bc-h5ad", required=True, type=Path)
    parser.add_argument("--bc-raw-h5ad", required=True, type=Path)
    parser.add_argument("--gene-symbol-map", required=True, type=Path)
    parser.add_argument("--evidence-cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=15000)
    parser.add_argument("--cache-audit-spots", type=int, default=8)
    return parser.parse_args()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _subset_adata(value, indices: list[int], genes: list[str]):
    result = ad.AnnData(np.asarray(value.X)[:, indices].astype(np.float32))
    result.var_names = genes
    if "spatial" in value.obsm:
        result.obsm["spatial"] = np.asarray(value.obsm["spatial"])
    return result


def _scalar_metrics(metrics: dict) -> dict:
    return {
        key: _jsonable(value)
        for key, value in metrics.items()
        if isinstance(value, (str, int, float, bool, np.generic)) or value is None
    }


def _audit_evidence_cache(model, datasets, evidence, device: str, n_spots: int) -> list[dict]:
    rows = []
    encoder = model.pathdino_encoder.to(device)
    encoder.eval()
    for slide, dataset in datasets.items():
        count = min(max(int(n_spots), 1), len(dataset.patches))
        indices = np.linspace(0, len(dataset.patches) - 1, count, dtype=int)
        with torch.inference_mode():
            fresh = encoder(dataset.patches[indices].to(device)).cpu().numpy()
        cached = evidence[slide]["global"][indices].cpu().numpy()
        maximum = float(np.max(np.abs(fresh - cached)))
        passed = bool(np.allclose(fresh, cached, rtol=1e-5, atol=1e-6))
        if not passed:
            raise ValueError(f"PathDINO evidence cache audit failed for {slide}: max_abs={maximum}")
        rows.append({"slide_id": slide, "n_audited_spots": count, "max_abs_difference": maximum, "status": "PASS"})
    return rows


def run(args) -> None:
    set_reproducible_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    run_dir = args.revision_run.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    model_genes = (run_dir / "gene_panel.txt").read_text(encoding="utf-8").splitlines()
    adata = ad.read_h5ad(args.bc_h5ad)
    raw = ad.read_h5ad(args.bc_raw_h5ad)
    eval_genes, symbol_to_indices = build_gene_intersection(raw, model_genes, args.gene_symbol_map)
    eval_indices = [model_genes.index(gene) for gene in eval_genes]
    slides = sorted(str(value) for value in np.unique(adata.obs["slide_id"].astype(str)))
    if len(slides) != 2:
        raise ValueError(f"Expected two external slides, found {slides}")
    datasets = {
        slide: BCExternalSlideDataset(
            adata,
            raw,
            slide,
            model_genes,
            eval_genes,
            symbol_to_indices,
        )
        for slide in slides
    }
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    evidence, evidence_dim, evidence_meta = external_evidence_bank(
        datasets,
        args.evidence_cache_dir,
        source_config["pathdino_weights_path"],
        source_config["pathdino_code_path"],
        device,
        tokens=25,
    )
    cfg = TrustSEAConfig(
        dataset="her2st",
        fold=int(source_config["test_index"]),
        seed=int(source_config["seed"]),
        gpu=args.gpu,
        pathdino_weights_path=source_config["pathdino_weights_path"],
        pathdino_code_path=source_config["pathdino_code_path"],
        prior_fusion_alpha=float(source_config["prior_fusion_alpha"]),
    )
    cfg.apply_dataset_defaults()
    model = build_model(cfg, model_genes, {"train": evidence, "test": evidence}, evidence_dim)
    checkpoint_path = Path(json.loads((run_dir / "summary.json").read_text())["best_checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    model.gene_relation_predictor.embeddings_initialized = True
    cache_audit = _audit_evidence_cache(
        model, datasets, evidence, device, args.cache_audit_spots
    )

    eval_lookup = {gene: index for index, gene in enumerate(eval_genes)}
    hvg_indices = np.asarray([eval_lookup[gene] for gene in manifest["hvg_order"] if gene in eval_lookup])
    heg_indices = np.asarray([eval_lookup[gene] for gene in manifest["heg_order"] if gene in eval_lookup])
    calibration_pred = np.load(run_dir / "calibration" / "calibration_pred.npy")[:, eval_indices]
    calibration_gt = np.load(run_dir / "calibration" / "calibration_gt.npy")[:, eval_indices]

    rows = []
    reliability_rows = []
    for slide in slides:
        loader = DataLoader(datasets[slide], batch_size=1, num_workers=0, shuffle=False)
        pred_full, gt_full = predict_dataset(model, loader, device)
        pred = _subset_adata(pred_full, eval_indices, eval_genes)
        gt = _subset_adata(gt_full, eval_indices, eval_genes)
        slide_dir = output / "slides" / slide
        slide_dir.mkdir(parents=True, exist_ok=True)
        np.save(slide_dir / "test_pred.npy", np.asarray(pred.X, dtype=np.float32))
        np.save(slide_dir / "test_gt.npy", np.asarray(gt.X, dtype=np.float32))
        (slide_dir / "gene_list.txt").write_text("\n".join(eval_genes) + "\n", encoding="utf-8")
        metrics = compute_all_metrics(
            pred,
            gt,
            top_k=50,
            hvg_indices=hvg_indices,
            heg_indices=heg_indices,
            gene_subset_ranking_source="HER2ST fold-0 training raw counts, filtered by external assay schema",
        )
        scalar = _scalar_metrics(metrics)
        (slide_dir / "metrics.json").write_text(json.dumps(scalar, indent=2) + "\n", encoding="utf-8")
        row = {"slide_id": slide, "n_spots": int(pred.shape[0]), "n_genes": len(eval_genes), **scalar}
        rows.append(row)
        conformal = run_confidence_analysis(
            calibration_pred,
            calibration_gt,
            np.asarray(pred.X),
            np.asarray(gt.X),
            out_dir=str(slide_dir / "conformal_from_her2st_A3"),
            alpha=0.1,
            keep_fractions=[1.0, 0.8, 0.6, 0.4, 0.2],
            calib_gene_list=eval_genes,
            test_gene_list=eval_genes,
            source_info={
                "checkpoint_validation_section": manifest["validation"],
                "conformal_calibration_section": manifest["calibration"],
                "external_test_slide": slide,
                "external_slide_used_for_training_validation_or_calibration": False,
            },
        )
        reliability_rows.append({"slide_id": slide, **conformal["coverage_metrics"]})

    _write_csv(output / "external_metrics_by_slide.csv", rows)
    _write_csv(output / "external_reliability_by_slide.csv", reliability_rows)
    numeric = [
        "pcc_all_mean", "hvg50_pcc", "heg50_pcc", "spot_pcc_mean", "mse_all",
    ]
    aggregate = {
        key: {
            "mean": float(np.mean([float(row[key]) for row in rows])),
            "sd": float(np.std([float(row[key]) for row in rows], ddof=1)),
        }
        for key in numeric
    }
    summary = {
        "protocol": "frozen HER2ST revision fold-0 checkpoint; both external slides are test only",
        "revision_run": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_validation_section": manifest["validation"],
        "conformal_calibration_section": manifest["calibration"],
        "external_test_slides": slides,
        "external_slides_used_for_training_validation_or_calibration": False,
        "model_gene_count": len(model_genes),
        "external_mapped_gene_count": len(eval_genes),
        "external_unmapped_genes": [gene for gene in model_genes if gene not in set(eval_genes)],
        "gene_subset_ranking_source": "HER2ST fold-0 training raw counts",
        "external_feature_schema_used_only_for_metric_eligibility": True,
        "expression_preprocessing": (
            f"sum external Ensembl features mapped to the same symbol; library-size normalize "
            f"within the {len(eval_genes)} mapped evaluation genes; log transform"
        ),
        "unmapped_model_targets_zero_filled_for_model_width_and_excluded_from_metrics": True,
        "dataset_audit": [datasets[slide].audit for slide in slides],
        "evidence": evidence_meta,
        "evidence_cache_audit": cache_audit,
        "metrics_by_slide": rows,
        "aggregate_mean_sd_across_two_slides": aggregate,
        "reliability_by_slide": reliability_rows,
    }
    (output / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(parse_args())
