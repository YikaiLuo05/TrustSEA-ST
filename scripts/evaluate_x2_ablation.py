#!/usr/bin/env python3
"""Evaluate controlled evidence-source and low-level color perturbations."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trustsea_st.biological_prior import build_biological_prior_scaffold
from trustsea_st.config import TrustSEAConfig
from trustsea_st.evidence_allocation import load_pathdino_evidence_bank
from trustsea_st.revision_protocol import build_revision_datasets
from trustsea_st.training import build_model, set_reproducible_seed
from trustsea_st._compat.predict import compute_all_metrics


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=12000)
    return p.parse_args()


def _load_config(run_dir: Path, gpu: int):
    args = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    cfg = TrustSEAConfig(
        dataset=args["dataset"], fold=int(args["test_index"]), seed=int(args["seed"]),
        gpu=gpu, epochs=1, output_dir=str(run_dir),
        pathdino_weights_path=args["pathdino_weights_path"],
        pathdino_code_path=args["pathdino_code_path"],
        evidence_embedding_root=args["evidence_embedding_root"],
        prior_fusion_alpha=float(args.get("prior_fusion_alpha", 0.531)),
    )
    cfg.prior.db_root = args["biological_db_root"]
    cfg.prior.goa_gaf_path = args["goa_gaf_path"]
    cfg.prior.msigdb_gmt_path = args["msigdb_gmt_path"]
    cfg.prior.string_gene2protein_map_path = args["string_gene2protein_map_path"]
    cfg.prior.gene2vec_weight = float(args.get("gene2vec_weight", 0.2))
    cfg.prior.string_weight = float(args.get("string_weight", 0.8))
    cfg.prior.msigdb_weight = float(args.get("msigdb_weight", 0.2))
    cfg.prior.go_weight = float(args.get("go_weight", 0.2))
    cfg.apply_dataset_defaults()
    return cfg, args


def _batch_parts(batch):
    sample_id = batch[-1]
    if isinstance(sample_id, (list, tuple)):
        sample_id = sample_id[0]
    patch, position, _, adj = batch[:4]
    return sample_id, patch, position, adj.squeeze(0)


def _perturb_evidence(evidence, mode, seed):
    out = {k: v.clone() if torch.is_tensor(v) else v for k, v in evidence.items()}
    if mode == "neighbor_spot_shuffle":
        g = torch.Generator(device=out["neighbor"].device)
        g.manual_seed(int(seed))
        perm = torch.randperm(out["neighbor"].shape[0], generator=g, device=out["neighbor"].device)
        out["neighbor"] = out["neighbor"][perm]
        out["mask"] = out["mask"][perm]
    return out


def _perturb_patch(patch, mode):
    if mode == "center_grayscale":
        gray = patch.mean(dim=2, keepdim=True)
        return gray.repeat(1, 1, 3, 1, 1)
    if mode == "center_channel_permute":
        return patch[:, :, [1, 2, 0], :, :]
    return patch


MODEL_ABLATION = {
    "full": "full",
    "evidence_residual_removed": "evidence_residual_removed",
    "target_residual_branch_removed": "target_residual_branch_removed",
    "neighbor_residual_branch_removed": "neighbor_residual_branch_removed",
    "center_query_removed": "center_query_removed",
    "neighbor_spot_shuffle": "full",
    "center_grayscale": "full",
    "center_channel_permute": "full",
}


def _predict(model, dataset, evidence_bank, mode, device, seed):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    pred = None
    with torch.no_grad():
        for batch in loader:
            sample_id, patch, position, adj = _batch_parts(batch)
            patch = _perturb_patch(patch.to(device), mode)
            position = position.to(device)
            adj = adj.to(device)
            evidence = _perturb_evidence(evidence_bank[sample_id], mode, seed)
            evidence = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in evidence.items()}
            out = model(
                patch, position, adj, sample_id=sample_id,
                evidence_precomputed=evidence,
                evidence_ablation_mode=MODEL_ABLATION[mode],
            )[0]
            pred = out.squeeze(0).detach().cpu().numpy()
    return pred


def run(args):
    run_dir = args.run_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(args.seed)
    cfg, run_args = _load_config(run_dir, args.gpu)
    datasets, manifest = build_revision_datasets(
        run_args["dataset"], int(run_args["test_index"]), cfg.n_genes,
        validation_offset=int(run_args.get("validation_offset", 1)),
        calibration_offset=int(run_args.get("calibration_offset", 2)),
        neighbor_grid=cfg.evidence.neighbor_grid,
    )
    evidence, dim = load_pathdino_evidence_bank(
        datasets["test"], cfg.evidence, run_args["evidence_embedding_root"], "test"
    )
    model = build_model(cfg, manifest["gene_panel"], {"train": evidence, "test": evidence}, int(dim))
    hvg_idx = np.asarray([manifest["gene_panel"].index(g) for g in manifest["hvg_order"]], dtype=int)
    heg_idx = np.asarray([manifest["gene_panel"].index(g) for g in manifest["heg_order"]], dtype=int)
    model.frozen_hvg_indices = hvg_idx
    model.frozen_heg_indices = heg_idx
    prior_sim, prior_emb, _ = build_biological_prior_scaffold(
        gene_list=list(manifest["gene_panel"]), dataset_name=run_args["dataset"],
        config=cfg.prior, cache_dir=str(run_dir / "prior_cache"),
    )
    model.set_biological_prior_graph(prior_sim, prior_emb, top_k=cfg.prior.topk)
    state = torch.load(run_dir / "model_state.pt", map_location="cpu")
    model.load_state_dict(state, strict=False)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    gt = np.load(run_dir / "test" / "test_gt.npy")
    baseline_pred = np.load(run_dir / "test" / "test_pred.npy")
    modes = [
        "full",
        "evidence_residual_removed",
        "target_residual_branch_removed",
        "neighbor_residual_branch_removed",
        "center_query_removed",
        "neighbor_spot_shuffle",
        "center_grayscale",
        "center_channel_permute",
    ]
    rows = []
    predictions = {}
    for mode in modes:
        print(f"Evaluating perturbation mode={mode}", flush=True)
        pred = _predict(model, datasets["test"], evidence, mode, device, args.seed)
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"mode={mode} produced non-finite predictions")
        if pred.shape != gt.shape:
            raise ValueError(f"mode={mode} prediction shape {pred.shape} does not match GT {gt.shape}")
        predictions[mode] = pred
        np.save(out / f"prediction_{mode}.npy", pred.astype(np.float32, copy=False))
        ad_pred = __import__("anndata").AnnData(pred)
        ad_gt = __import__("anndata").AnnData(gt)
        metrics = compute_all_metrics(
            ad_pred, ad_gt, top_k=50, hvg_indices=hvg_idx, heg_indices=heg_idx,
            gene_subset_ranking_source=manifest["gene_subset_ranking_source"],
        )
        rows.append({
            "mode": mode,
            "pcc_all_mean": metrics["pcc_all_mean"],
            "spot_pcc_mean": metrics["spot_pcc_mean"],
            "mse_all": metrics["mse_all"],
            "hvg50_pcc": metrics["hvg50_pcc"],
            "heg50_pcc": metrics["heg50_pcc"],
            "hvg50_mse": metrics["hvg50_mse"],
            "heg50_mse": metrics["heg50_mse"],
        })

    full_pred = predictions["full"]
    if full_pred.shape != baseline_pred.shape:
        raise ValueError(
            f"full prediction shape {full_pred.shape} does not match saved baseline {baseline_pred.shape}"
        )
    full_replication = {
        "array_equal": bool(np.array_equal(full_pred, baseline_pred)),
        "allclose_atol_1e-7": bool(np.allclose(full_pred, baseline_pred, rtol=0.0, atol=1e-7)),
        "max_abs_difference": float(np.max(np.abs(full_pred - baseline_pred))),
        "mean_abs_difference": float(np.mean(np.abs(full_pred - baseline_pred))),
    }
    if not full_replication["allclose_atol_1e-7"]:
        raise RuntimeError(
            "X2 full mode does not reproduce the saved fold prediction; "
            f"comparison={full_replication}"
        )

    full_metrics = rows[0]
    for row in rows:
        row["delta_pcc_all_vs_full"] = row["pcc_all_mean"] - full_metrics["pcc_all_mean"]
        row["delta_spot_pcc_vs_full"] = row["spot_pcc_mean"] - full_metrics["spot_pcc_mean"]
        row["delta_mse_vs_full"] = row["mse_all"] - full_metrics["mse_all"]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "gene_list.txt").write_text("\n".join(manifest["gene_panel"]) + "\n", encoding="utf-8")
    config = {
        "run_dir": str(run_dir),
        "modes": modes,
        "seed": args.seed,
        "scope": {
            "branch_ablation": "fixed-checkpoint inference-time intervention after learned projection",
            "neighbor_spot_shuffle": "permutes cached neighbor-token rows and masks across test spots",
            "center_color_perturbations": "target raw image path only; cached neighbor and center-query embeddings remain unchanged",
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = {
        "input_run": str(run_dir),
        "full_replication": full_replication,
        "rows": rows,
        "status": "single_fold_fixed_checkpoint_perturbation_verified_pending_cross_fold_replication",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
