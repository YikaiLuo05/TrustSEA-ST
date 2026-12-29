#!/usr/bin/env python3
"""Inference-time sensitivity of a fixed checkpoint to prior-source weights."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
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

from trustsea_st.biological_prior import build_biological_prior_scaffold
from trustsea_st.config import TrustSEAConfig
from trustsea_st.evidence_allocation import load_pathdino_evidence_bank
from trustsea_st.revision_protocol import build_revision_datasets
from trustsea_st.training import build_model, set_reproducible_seed
from trustsea_st._compat.predict import compute_all_metrics
from trustsea_st.knowledge.biological_scaffold.similarity import fuse_similarity


CONFIGS = {
    "baseline": {"gene2vec": 0.2, "string": 0.8, "msigdb": 0.2, "go": 0.2},
    "leave_out_gene2vec": {"gene2vec": 0.0, "string": 0.8, "msigdb": 0.2, "go": 0.2},
    "leave_out_string": {"gene2vec": 0.2, "string": 0.0, "msigdb": 0.2, "go": 0.2},
    "leave_out_msigdb": {"gene2vec": 0.2, "string": 0.8, "msigdb": 0.0, "go": 0.2},
    "leave_out_go": {"gene2vec": 0.2, "string": 0.8, "msigdb": 0.2, "go": 0.0},
    "equal_weight": {"gene2vec": 1.0, "string": 1.0, "msigdb": 1.0, "go": 1.0},
    "string_0p2": {"gene2vec": 0.2, "string": 0.2, "msigdb": 0.2, "go": 0.2},
    "string_1p2": {"gene2vec": 0.2, "string": 1.2, "msigdb": 0.2, "go": 0.2},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=12000)
    p.add_argument("--configs", nargs="*", default=list(CONFIGS))
    return p.parse_args()


def _load_cfg(run_dir, gpu):
    a = json.loads((run_dir / "config.json").read_text())
    cfg = TrustSEAConfig(
        dataset=a["dataset"], fold=int(a["test_index"]), seed=int(a["seed"]), gpu=gpu,
        epochs=1, output_dir=str(run_dir), pathdino_weights_path=a["pathdino_weights_path"],
        pathdino_code_path=a["pathdino_code_path"], evidence_embedding_root=a["evidence_embedding_root"],
        prior_fusion_alpha=float(a.get("prior_fusion_alpha", 0.531)),
    )
    cfg.prior.db_root = a["biological_db_root"]
    cfg.prior.goa_gaf_path = a["goa_gaf_path"]
    cfg.prior.msigdb_gmt_path = a["msigdb_gmt_path"]
    cfg.prior.string_gene2protein_map_path = a["string_gene2protein_map_path"]
    cfg.apply_dataset_defaults()
    return cfg, a


def _predict(model, dataset, evidence, device):
    pred = None
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
            sid = batch[-1][0] if isinstance(batch[-1], (list, tuple)) else batch[-1]
            out = model(
                batch[0].to(device), batch[1].to(device), batch[3].squeeze(0).to(device),
                sample_id=sid,
                evidence_precomputed={k: (v.to(device) if torch.is_tensor(v) else v) for k, v in evidence[sid].items()},
            )[0]
            pred = out.squeeze(0).cpu().numpy()
    return pred


def run(args):
    run_dir = args.run_dir.resolve(); out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    if "baseline" not in args.configs or args.configs[0] != "baseline":
        raise ValueError("X3 requires baseline as the first configuration for an auditable reference")
    set_reproducible_seed(args.seed)
    cfg, a = _load_cfg(run_dir, args.gpu)
    datasets, manifest = build_revision_datasets(
        a["dataset"], int(a["test_index"]), cfg.n_genes,
        validation_offset=int(a.get("validation_offset", 1)), calibration_offset=int(a.get("calibration_offset", 2)),
        neighbor_grid=cfg.evidence.neighbor_grid,
    )
    evidence, dim = load_pathdino_evidence_bank(datasets["test"], cfg.evidence, a["evidence_embedding_root"], "test")
    model = build_model(cfg, manifest["gene_panel"], {"train": evidence, "test": evidence}, int(dim))
    hvg = np.asarray([manifest["gene_panel"].index(g) for g in manifest["hvg_order"]], dtype=int)
    heg = np.asarray([manifest["gene_panel"].index(g) for g in manifest["heg_order"]], dtype=int)
    model.frozen_hvg_indices = hvg; model.frozen_heg_indices = heg
    state = torch.load(run_dir / "model_state.pt", map_location="cpu")
    model.load_state_dict(state, strict=False)
    fixed_gene_embeddings = state["gene_relation_predictor.gene_embeddings"].detach().clone()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"; model.to(device).eval()
    gt = np.load(run_dir / "test" / "test_gt.npy")
    baseline_saved_pred = np.load(run_dir / "test" / "test_pred.npy")
    rows = []
    predictions = {}
    baseline_graph = None
    cache_root = out / "prior_cache"; cache_root.mkdir(exist_ok=True)

    baseline_weights = CONFIGS["baseline"]
    cfg.prior.gene2vec_weight = baseline_weights["gene2vec"]
    cfg.prior.string_weight = baseline_weights["string"]
    cfg.prior.msigdb_weight = baseline_weights["msigdb"]
    cfg.prior.go_weight = baseline_weights["go"]
    baseline_sim, _, baseline_meta = build_biological_prior_scaffold(
        gene_list=list(manifest["gene_panel"]), dataset_name=f"{a['dataset']}_baseline",
        config=cfg.prior, cache_dir=str(cache_root),
    )
    baseline_cache_files = sorted(cache_root.glob(f"biological_scaffold_{a['dataset']}_baseline_*.pkl"))
    if len(baseline_cache_files) != 1:
        raise RuntimeError(f"Expected one X3 baseline cache, found {baseline_cache_files}")
    with baseline_cache_files[0].open("rb") as handle:
        baseline_cache = pickle.load(handle)
    source_components = baseline_cache.get("source_components")
    if not source_components:
        raise RuntimeError(
            "X3 baseline cache lacks source_components; archive/remove this partial X3 output and rerun"
        )

    for name in args.configs:
        if name not in CONFIGS:
            raise ValueError(f"Unknown config {name}; choices={sorted(CONFIGS)}")
        w = CONFIGS[name]
        cfg.prior.gene2vec_weight = w["gene2vec"]
        cfg.prior.string_weight = w["string"]
        cfg.prior.msigdb_weight = w["msigdb"]
        cfg.prior.go_weight = w["go"]
        if name == "baseline":
            sim = baseline_sim
        else:
            sim = torch.tensor(fuse_similarity(
                sim_gene2vec=source_components["sim_gene2vec"],
                sim_msigdb=source_components["sim_msigdb"],
                sim_string=source_components["sim_string"],
                sim_go=source_components["sim_go"],
                weight_gene2vec=w["gene2vec"],
                weight_msigdb=w["msigdb"],
                weight_string=w["string"],
                weight_go=w["go"],
            ), dtype=torch.float32)
        np.save(out / f"prior_similarity_{name}.npy", sim.detach().cpu().numpy())
        # The trained checkpoint used Gene2Vec vectors as fixed node features.
        # Keep those vectors unchanged so X3 isolates relation-graph weights;
        # otherwise setting the Gene2Vec weight to zero would also erase every
        # node feature and confound two distinct interventions.
        model.set_biological_prior_graph(
            sim.to(device), fixed_gene_embeddings.to(device), top_k=cfg.prior.topk
        )
        graph = model.gene_relation_predictor.gene_adj.detach().cpu().bool()
        graph_no_diag = graph.clone()
        graph_no_diag.fill_diagonal_(False)
        if baseline_graph is None:
            baseline_graph = graph_no_diag.clone()
        intersection = int((graph_no_diag & baseline_graph).sum().item())
        union = int((graph_no_diag | baseline_graph).sum().item())
        graph_jaccard = float(intersection / union) if union else 1.0
        pred = _predict(model, datasets["test"], evidence, device)
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"config={name} produced non-finite predictions")
        if pred.shape != gt.shape:
            raise ValueError(f"config={name} prediction shape {pred.shape} does not match GT {gt.shape}")
        predictions[name] = pred
        np.save(out / f"prediction_{name}.npy", pred.astype(np.float32, copy=False))
        metrics = compute_all_metrics(
            ad.AnnData(pred), ad.AnnData(gt), top_k=50, hvg_indices=hvg, heg_indices=heg,
            gene_subset_ranking_source=manifest["gene_subset_ranking_source"],
        )
        rows.append({
            "config": name, **w,
            "pcc_all_mean": metrics["pcc_all_mean"], "spot_pcc_mean": metrics["spot_pcc_mean"],
            "mse_all": metrics["mse_all"], "hvg50_pcc": metrics["hvg50_pcc"],
            "heg50_pcc": metrics["heg50_pcc"], "hvg50_mse": metrics["hvg50_mse"],
            "heg50_mse": metrics["heg50_mse"],
            "graph_nonself_directed_edges": int(graph_no_diag.sum().item()),
            "graph_jaccard_vs_baseline": graph_jaccard,
            "prior_sources": json.dumps(baseline_meta.sources_used, sort_keys=True),
        })

    baseline_pred = predictions["baseline"]
    if baseline_pred.shape != baseline_saved_pred.shape:
        raise ValueError(
            f"baseline prediction shape {baseline_pred.shape} does not match saved prediction {baseline_saved_pred.shape}"
        )
    baseline_replication = {
        "array_equal": bool(np.array_equal(baseline_pred, baseline_saved_pred)),
        "allclose_atol_1e-7": bool(np.allclose(baseline_pred, baseline_saved_pred, rtol=0.0, atol=1e-7)),
        "max_abs_difference": float(np.max(np.abs(baseline_pred - baseline_saved_pred))),
        "mean_abs_difference": float(np.mean(np.abs(baseline_pred - baseline_saved_pred))),
    }
    if not baseline_replication["allclose_atol_1e-7"]:
        raise RuntimeError(
            "X3 baseline graph does not reproduce the saved fold prediction; "
            f"comparison={baseline_replication}"
        )

    baseline_metrics = rows[0]
    for row in rows:
        row["delta_pcc_all_vs_baseline"] = row["pcc_all_mean"] - baseline_metrics["pcc_all_mean"]
        row["delta_spot_pcc_vs_baseline"] = row["spot_pcc_mean"] - baseline_metrics["spot_pcc_mean"]
        row["delta_mse_vs_baseline"] = row["mse_all"] - baseline_metrics["mse_all"]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "gene_list.txt").write_text("\n".join(manifest["gene_panel"]) + "\n", encoding="utf-8")
    (out / "config.json").write_text(json.dumps({
        "input_run": str(run_dir),
        "configs": args.configs,
        "seed": args.seed,
        "fixed_node_features": "gene_relation_predictor.gene_embeddings from the trained baseline checkpoint",
        "intervention": "replace the fixed relation graph at inference; all learned parameters and node features remain fixed",
    }, indent=2) + "\n")
    summary = {
        "input_run": str(run_dir),
        "baseline_replication": baseline_replication,
        "rows": rows,
        "interpretation": "fixed-checkpoint prior relation-graph sensitivity with checkpoint Gene2Vec node features held fixed; not a retrained ablation",
        "status": "single_fold_fixed_checkpoint_sensitivity_verified_pending_cross_fold_and_retrained_confirmation",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
