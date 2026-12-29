#!/usr/bin/env python3
"""Measure reproducible compute, memory, and storage costs for one fold."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
import sys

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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=12000)
    p.add_argument("--repeats", type=int, default=5)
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


def _sync(device_index: int):
    if torch.cuda.is_available():
        torch.cuda.synchronize(device_index)


def _predict_once(model, dataset, evidence, device):
    pred = None
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch in loader:
            sid = batch[-1][0] if isinstance(batch[-1], (list, tuple)) else batch[-1]
            ev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in evidence[sid].items()}
            pred = model(
                batch[0].to(device), batch[1].to(device), batch[3].squeeze(0).to(device),
                sample_id=sid, evidence_precomputed=ev,
            )[0].squeeze(0).detach().cpu().numpy()
    return pred


def _tensorboard_training_profile(run_dir: Path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return {"available": False}
    candidates = sorted(run_dir.glob("tensorboard/**/*.tfevents.*"))
    if not candidates:
        return {"available": False}
    event_dir = candidates[0].parent
    acc = EventAccumulator(str(event_dir))
    acc.Reload()
    tag = "valid_loss" if "valid_loss" in acc.Tags().get("scalars", []) else None
    if tag is None:
        return {"available": False, "event_file": str(candidates[0])}
    events = acc.Scalars(tag)
    times = np.asarray([e.wall_time for e in events], dtype=float)
    intervals = np.diff(times)
    return {
        "available": True,
        "event_file": str(candidates[0]),
        "logged_validation_epochs": int(len(events)),
        "median_seconds_between_validation_epochs": float(np.median(intervals)) if len(intervals) else None,
        "p25_seconds_between_validation_epochs": float(np.percentile(intervals, 25)) if len(intervals) else None,
        "p75_seconds_between_validation_epochs": float(np.percentile(intervals, 75)) if len(intervals) else None,
    }


def run(args):
    run_dir = args.run_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(args.seed)
    cfg, run_args = _load_config(run_dir, args.gpu)
    t0 = time.perf_counter()
    datasets, manifest = build_revision_datasets(
        run_args["dataset"], int(run_args["test_index"]), cfg.n_genes,
        validation_offset=int(run_args.get("validation_offset", 1)),
        calibration_offset=int(run_args.get("calibration_offset", 2)),
        neighbor_grid=cfg.evidence.neighbor_grid,
    )
    setup_seconds = time.perf_counter() - t0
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
    _sync(args.gpu)

    # One warm-up removes one-time CUDA kernel and allocator costs.
    _predict_once(model, datasets["test"], evidence, device)
    _sync(args.gpu)
    repeat_rows = []
    for repeat in range(int(args.repeats)):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(args.gpu)
        _sync(args.gpu)
        start = time.perf_counter()
        pred = _predict_once(model, datasets["test"], evidence, device)
        _sync(args.gpu)
        elapsed = time.perf_counter() - start
        row = {
            "repeat": repeat,
            "elapsed_seconds": elapsed,
            "spots": int(pred.shape[0]),
            "genes": int(pred.shape[1]),
            "spots_per_second": float(pred.shape[0] / elapsed),
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(args.gpu)) if torch.cuda.is_available() else None,
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(args.gpu)) if torch.cuda.is_available() else None,
        }
        repeat_rows.append(row)
        np.save(out / "prediction_benchmark_last.npy", pred.astype(np.float32, copy=False))

    saved_pred = np.load(run_dir / "test" / "test_pred.npy")
    replication = {
        "array_equal": bool(np.array_equal(pred, saved_pred)),
        "allclose_atol_1e-7": bool(np.allclose(pred, saved_pred, rtol=0.0, atol=1e-7)),
        "max_abs_difference": float(np.max(np.abs(pred - saved_pred))),
    }
    if not replication["allclose_atol_1e-7"]:
        raise RuntimeError(f"Benchmark replay did not reproduce the saved prediction: {replication}")
    with (out / "inference_repeats.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(repeat_rows[0]))
        writer.writeheader()
        writer.writerows(repeat_rows)

    sample_ids = list(datasets["test"].names)
    evidence_files = []
    for sid in sample_ids:
        for branch in ("neighbor/pathdino", "global/pathdino"):
            path = Path(run_args["evidence_embedding_root"]) / branch / f"{sid}.h5"
            evidence_files.append(path)
    all_her2st_files = list(Path(run_args["evidence_embedding_root"]).glob("**/*.h5"))
    storage = {
        "test_evidence_bytes": int(sum(p.stat().st_size for p in evidence_files if p.exists())),
        "all_available_evidence_bytes": int(sum(p.stat().st_size for p in all_her2st_files if p.exists())),
        "model_state_bytes": int((run_dir / "model_state.pt").stat().st_size),
        "checkpoint_bytes": int(sum(p.stat().st_size for p in (run_dir / "checkpoints").glob("*.ckpt"))),
        "prior_cache_bytes": int(sum(p.stat().st_size for p in (run_dir / "prior_cache").glob("*.pkl"))),
    }
    summary = {
        "input_run": str(run_dir),
        "dataset": run_args["dataset"],
        "test_sections": sample_ids,
        "evidence_dim": int(dim),
        "neighbor_grid": int(cfg.evidence.neighbor_grid),
        "parameters_total": int(sum(p.numel() for p in model.parameters())),
        "parameters_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "setup_seconds": setup_seconds,
        "inference_repeats": repeat_rows,
        "prediction_replication": replication,
        "inference_median_seconds": float(np.median([r["elapsed_seconds"] for r in repeat_rows])),
        "inference_p25_seconds": float(np.percentile([r["elapsed_seconds"] for r in repeat_rows], 25)),
        "inference_p75_seconds": float(np.percentile([r["elapsed_seconds"] for r in repeat_rows], 75)),
        "storage": storage,
        "observed_training": _tensorboard_training_profile(run_dir),
        "run_summary_elapsed_seconds": json.loads((run_dir / "summary.json").read_text()).get("elapsed_seconds"),
        "scope_note": "Target/center PathDINO encoding is performed during inference; cached evidence files cover neighbor/global candidates.",
        "status": "complete_benchmark_for_one_fold",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run(parse_args())
