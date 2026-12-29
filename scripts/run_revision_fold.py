#!/usr/bin/env python3
"""Run one leakage-controlled TrustSEA-ST revision fold.

This entry point is intentionally separate from the historical two-way
leave-one-out script.  It creates train/validation/calibration/test views,
freezes a train-only gene panel, trains using validation only, and writes
calibration/test arrays suitable for the gene-wise conformal CLI.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trustsea_st.config import TrustSEAConfig
from trustsea_st.evidence_allocation import load_pathdino_evidence_bank
from trustsea_st.io import dataset_gene_list
from trustsea_st.revision_protocol import build_revision_datasets, save_manifest
from trustsea_st.training import build_model, set_reproducible_seed
from trustsea_st._compat.predict import compute_all_metrics, test as predict_dataset
from trustsea_st.calibration.gene_wise_conformal.pipeline import run_confidence_analysis
from trustsea_st.biological_prior import build_biological_prior_scaffold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("run_revision_fold")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["her2st", "dlpfc", "cscc"], required=True)
    p.add_argument("--test-index", type=int, default=0)
    p.add_argument("--validation-offset", type=int, default=1)
    p.add_argument("--calibration-offset", type=int, default=2)
    p.add_argument("--train-sections", nargs="+", default=None)
    p.add_argument("--validation-sections", nargs="+", default=None)
    p.add_argument("--calibration-sections", nargs="+", default=None)
    p.add_argument("--test-sections", nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--early-stop-patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=12000)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--logger-dir", default="")
    p.add_argument("--run-name", default="")
    p.add_argument("--evidence-embedding-root", required=True)
    p.add_argument("--pathdino-weights-path", required=True)
    p.add_argument("--pathdino-code-path", required=True)
    p.add_argument("--biological-db-root", required=True)
    p.add_argument("--goa-gaf-path", required=True)
    p.add_argument("--msigdb-gmt-path", required=True)
    p.add_argument("--string-gene2protein-map-path", required=True)
    p.add_argument("--gene2vec-weight", type=float, default=0.2)
    p.add_argument("--string-weight", type=float, default=0.8)
    p.add_argument("--msigdb-weight", type=float, default=0.2)
    p.add_argument("--go-weight", type=float, default=0.2)
    p.add_argument("--prior-fusion-alpha", type=float, default=0.531)
    p.add_argument("--max-train-batches", type=int, default=None,
                   help="Only for smoke testing; omit for formal runs.")
    return p.parse_args()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _save_role(
    role: str,
    pred,
    gt,
    gene_list,
    root: Path,
    hvg_indices,
    heg_indices,
    ranking_source: str,
):
    out = root / role
    out.mkdir(parents=True, exist_ok=True)
    pred_arr = np.asarray(pred.X, dtype=np.float32)
    gt_arr = np.asarray(gt.X, dtype=np.float32)
    np.save(out / f"{role}_pred.npy", pred_arr)
    np.save(out / f"{role}_gt.npy", gt_arr)
    (out / "gene_list.txt").write_text("\n".join(map(str, gene_list)) + "\n", encoding="utf-8")
    metrics = compute_all_metrics(
        pred,
        gt,
        top_k=50,
        hvg_indices=hvg_indices,
        heg_indices=heg_indices,
        gene_subset_ranking_source=ranking_source,
    )
    (out / "metrics.json").write_text(json.dumps(_jsonable(metrics), indent=2) + "\n", encoding="utf-8")
    return out, pred_arr, gt_arr, metrics


def _compact_metrics(metrics):
    """Keep scalar metrics in the run summary; full arrays remain on disk."""
    compact = {}
    for key, value in metrics.items():
        if isinstance(value, (np.ndarray, list, tuple, dict)):
            continue
        if isinstance(value, (np.generic, torch.Tensor)):
            value = _jsonable(value)
        if isinstance(value, (int, float, str, bool)) or value is None:
            compact[key] = value
    return compact


def run(args):
    start = time.time()
    runtime_profile = {
        "hardware": {
            "accelerator": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_index": int(args.gpu) if torch.cuda.is_available() else None,
            "gpu_name": torch.cuda.get_device_name(args.gpu) if torch.cuda.is_available() else None,
        }
    }
    # Historical dataset loaders use repository-relative paths (e.g. data/*.npy).
    # Pin the working directory so the protocol is reproducible from any caller.
    os.chdir(ROOT)
    set_reproducible_seed(args.seed)
    cfg = TrustSEAConfig(
        dataset=args.dataset,
        fold=args.test_index,
        seed=args.seed,
        gpu=args.gpu,
        epochs=args.epochs,
        early_stop_patience=args.early_stop_patience,
        output_dir=args.output_dir,
        logger_dir=args.logger_dir or str(Path(args.output_dir) / "tensorboard"),
        run_name=args.run_name,
        pathdino_weights_path=args.pathdino_weights_path,
        pathdino_code_path=args.pathdino_code_path,
        evidence_embedding_root=args.evidence_embedding_root,
        prior_fusion_alpha=args.prior_fusion_alpha,
    )
    cfg.prior.db_root = args.biological_db_root
    cfg.prior.goa_gaf_path = args.goa_gaf_path
    cfg.prior.msigdb_gmt_path = args.msigdb_gmt_path
    cfg.prior.string_gene2protein_map_path = args.string_gene2protein_map_path
    cfg.prior.gene2vec_weight = args.gene2vec_weight
    cfg.prior.string_weight = args.string_weight
    cfg.prior.msigdb_weight = args.msigdb_weight
    cfg.prior.go_weight = args.go_weight
    cfg.apply_dataset_defaults()

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    datasets, manifest = build_revision_datasets(
        args.dataset, args.test_index, cfg.n_genes,
        validation_offset=args.validation_offset,
        calibration_offset=args.calibration_offset,
        neighbor_grid=cfg.evidence.neighbor_grid,
        train_sections=args.train_sections,
        validation_sections=args.validation_sections,
        calibration_sections=args.calibration_sections,
        test_sections=args.test_sections,
    )
    save_manifest(manifest, root / "split_manifest.json")
    (root / "gene_panel.txt").write_text("\n".join(manifest["gene_panel"]) + "\n", encoding="utf-8")
    (root / "config.json").write_text(json.dumps(_jsonable(vars(args)), indent=2) + "\n", encoding="utf-8")

    gene_to_index = {gene: idx for idx, gene in enumerate(manifest["gene_panel"])}
    hvg_indices = np.asarray([gene_to_index[g] for g in manifest["hvg_order"]], dtype=int)
    heg_indices = np.asarray([gene_to_index[g] for g in manifest["heg_order"]], dtype=int)
    hvg_rank = {int(idx): rank + 1 for rank, idx in enumerate(hvg_indices)}
    heg_rank = {int(idx): rank + 1 for rank, idx in enumerate(heg_indices)}
    with (root / "train_gene_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "gene", "panel_index", "training_mean_raw_count",
            "training_variance_raw_count", "hvg_rank", "heg_rank",
        ])
        for idx, gene in enumerate(manifest["gene_panel"]):
            writer.writerow([
                gene,
                idx,
                manifest["train_gene_mean_raw_count"][idx],
                manifest["train_gene_variance_raw_count"][idx],
                hvg_rank[idx],
                heg_rank[idx],
            ])

    train_ids = list(datasets["train"].names)
    eval_ids = list(datasets["validation"].names + datasets["calibration"].names + datasets["test"].names)
    class _IDs:
        names = eval_ids
    train_evidence, train_dim = load_pathdino_evidence_bank(
        datasets["train"], cfg.evidence, args.evidence_embedding_root, "train"
    )
    eval_evidence, eval_dim = load_pathdino_evidence_bank(
        _IDs(), cfg.evidence, args.evidence_embedding_root, "evaluation"
    )
    if train_dim != eval_dim:
        raise ValueError(f"PathDINO feature dimension mismatch: {train_dim} vs {eval_dim}")
    model = build_model(
        cfg,
        manifest["gene_panel"],
        {"train": train_evidence, "test": eval_evidence},
        int(train_dim),
    )
    # Use the same training-derived rankings for validation checkpoint scoring;
    # this prevents even validation-time subset definitions from depending on
    # held-out expression values.
    model.frozen_hvg_indices = hvg_indices
    model.frozen_heg_indices = heg_indices
    prior_sim, prior_emb, prior_meta = build_biological_prior_scaffold(
        gene_list=list(manifest["gene_panel"]),
        dataset_name=args.dataset,
        config=cfg.prior,
        cache_dir=str(root / "prior_cache"),
    )
    model.set_biological_prior_graph(prior_sim, prior_emb, top_k=cfg.prior.topk)

    train_loader = DataLoader(datasets["train"], batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(datasets["validation"], batch_size=1, shuffle=False, num_workers=0)
    callbacks = [
        ModelCheckpoint(
            dirpath=str(root / "checkpoints"), monitor="val_score", mode="max", save_top_k=1,
            save_weights_only=True, filename="{epoch}-{val_score:.4f}",
        ),
        EarlyStopping(monitor="val_score", mode="max", patience=args.early_stop_patience),
    ]
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = [args.gpu] if accelerator == "gpu" else 1
    trainer_kwargs = dict(
        accelerator=accelerator, devices=devices, max_epochs=args.epochs,
        logger=TensorBoardLogger(cfg.logger_dir, name=root.name), callbacks=callbacks,
        check_val_every_n_epoch=1, enable_progress_bar=True,
    )
    if args.max_train_batches is not None:
        trainer_kwargs["limit_train_batches"] = int(args.max_train_batches)
        trainer_kwargs["limit_val_batches"] = 1
    trainer = pl.Trainer(**trainer_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize(args.gpu)
        torch.cuda.reset_peak_memory_stats(args.gpu)
    train_start = time.time()
    trainer.fit(model, train_loader, val_loader)
    if torch.cuda.is_available():
        torch.cuda.synchronize(args.gpu)
    runtime_profile["training"] = {
        "elapsed_seconds": time.time() - train_start,
        "epochs_completed": int(trainer.current_epoch),
        "train_sections": len(train_ids),
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(args.gpu)) if torch.cuda.is_available() else None,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(args.gpu)) if torch.cuda.is_available() else None,
    }
    best_path = callbacks[0].best_model_path
    if best_path:
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    torch.save(model.state_dict(), root / "model_state.pt")

    role_metrics = {}
    role_arrays = {}
    role_runtime = {}
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    for role in ("validation", "calibration", "test"):
        if torch.cuda.is_available():
            torch.cuda.synchronize(args.gpu)
            torch.cuda.reset_peak_memory_stats(args.gpu)
        role_start = time.time()
        pred, gt = predict_dataset(model, DataLoader(datasets[role], batch_size=1, shuffle=False), device)
        if torch.cuda.is_available():
            torch.cuda.synchronize(args.gpu)
        role_runtime[role] = {
            "elapsed_seconds": time.time() - role_start,
            "sections": len(datasets[role].names),
            "spots": int(pred.shape[0]),
            "genes": int(pred.shape[1]),
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(args.gpu)) if torch.cuda.is_available() else None,
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(args.gpu)) if torch.cuda.is_available() else None,
        }
        _, pred_arr, gt_arr, metrics = _save_role(
            role,
            pred,
            gt,
            manifest["gene_panel"],
            root,
            hvg_indices,
            heg_indices,
            manifest["gene_subset_ranking_source"],
        )
        role_metrics[role] = _compact_metrics(metrics)
        role_arrays[role] = (pred_arr, gt_arr)
    runtime_profile["inference"] = role_runtime
    runtime_profile["model"] = {
        "parameters_total": int(sum(p.numel() for p in model.parameters())),
        "parameters_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "model_state_bytes": int((root / "model_state.pt").stat().st_size),
    }

    conformal_dir = root / "conformal"
    calib_pred, calib_gt = role_arrays["calibration"]
    test_pred, test_gt = role_arrays["test"]
    conformal = run_confidence_analysis(
        calib_pred=calib_pred, calib_gt=calib_gt,
        test_pred=test_pred, test_gt=test_gt,
        out_dir=conformal_dir, alpha=cfg.calibration.alpha,
        keep_fractions=list(cfg.calibration.keep_fractions),
        calib_gene_list=manifest["gene_panel"], test_gene_list=manifest["gene_panel"],
        spot_coords=None,
        source_info={"split_manifest": str(root / "split_manifest.json"), "role": "revision_fold"},
    )
    runtime_profile["total_elapsed_seconds"] = time.time() - start
    (root / "runtime_profile.json").write_text(
        json.dumps(runtime_profile, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "dataset": args.dataset, "test_index": args.test_index,
        "split_manifest": str(root / "split_manifest.json"),
        "gene_subset_ranking_source": manifest["gene_subset_ranking_source"],
        "best_checkpoint": best_path,
        "prior_sources": _jsonable(prior_meta.sources_used),
        "metrics": _jsonable(role_metrics),
        "conformal": _jsonable(conformal.get("coverage_metrics", {})),
        "elapsed_seconds": runtime_profile["total_elapsed_seconds"],
        "runtime_profile": runtime_profile,
        "scientific_status": "candidate_revision_result_requires_review",
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
