from __future__ import annotations

import datetime as _dt
import logging
import os
import pickle as pk
import random
from typing import Any, Dict

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from .biological_prior import build_biological_prior_scaffold
from .config import TrustSEAConfig
from .evidence_allocation import load_pathdino_evidence_bank
from ._compat.predict import compute_all_metrics, detailed_evaluation_report, pk_load, save_fold_outputs, test
from .io import dataset_gene_list
from .model import TrustSEAST

logger = logging.getLogger(__name__)


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_architecture_tag(tag: str):
    return tuple(map(int, tag.split("-")))


def build_run_dir(config: TrustSEAConfig) -> str:
    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = config.run_name or f"TrustSEA-ST_{config.dataset}_fold{config.fold}"
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    run_dir = os.path.join(config.output_dir, f"{safe_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def load_datasets(config: TrustSEAConfig):
    trainset = pk_load(
        config.fold,
        "train",
        False,
        config.dataset,
        neighs=config.neighbor_count,
        prune=config.prune,
        use_cache=False,
        evidence_neighbor_grid=0,
        smooth=False,
    )
    testset = pk_load(
        config.fold,
        "test",
        False,
        config.dataset,
        neighs=config.neighbor_count,
        prune=config.prune,
        use_cache=False,
        evidence_neighbor_grid=0,
        smooth=False,
    )
    return trainset, testset


def build_model(config: TrustSEAConfig, gene_list, evidence_features, evidence_dim):
    kernel, patch, depth1, depth2, depth3, heads, channel = parse_architecture_tag(config.architecture_tag)
    return TrustSEAST(
        depth1=depth1,
        depth2=depth2,
        depth3=depth3,
        n_genes=config.n_genes,
        learning_rate=config.learning_rate,
        kernel_size=kernel,
        patch_size=patch,
        heads=heads,
        channel=channel,
        dropout=0.2,
        zinb=config.losses.zinb,
        policy=config.policy,
        biological_prior_similarity_threshold=config.prior.similarity_threshold,
        evidence_neighbor_grid=config.evidence.neighbor_grid,
        evidence_auxiliary_loss_weight=config.evidence.auxiliary_loss_weight,
        evidence_correction_depth=config.evidence.fusion_depth,
        evidence_residual_strength=config.evidence.residual_strength,
        evidence_neighbor_encode_chunk_size=config.evidence.neighbor_encode_chunk_size,
        backbone_encode_chunk_size=config.evidence.backbone_encode_chunk_size,
        evidence_precomputed_features=evidence_features,
        evidence_precomputed_dim=evidence_dim,
        pathdino_weights_path=config.pathdino_weights_path,
        pathdino_code_path=config.pathdino_code_path or None,
        pathdino_image_size=config.pathdino_image_size,
        prior_fusion_alpha=config.prior_fusion_alpha,
        gene_embed_dim=200,
        gene_list=gene_list,
        expression_loss_weight=config.losses.expression_reconstruction,
        adj_loss_weight=config.losses.spatial_adjacency,
        pcc_loss_weight=config.losses.pcc_consistency,
        pcc_gene_var_eps=1e-6,
        relative_ranking_loss_weight=config.losses.relative_expression_ranking,
    )


def run_training(config: TrustSEAConfig) -> Dict[str, Any]:
    config.apply_dataset_defaults()
    set_reproducible_seed(config.seed)
    run_dir = build_run_dir(config)
    logger.info("Run directory: %s", run_dir)

    trainset, testset = load_datasets(config)
    train_loader = DataLoader(trainset, batch_size=1, num_workers=0, shuffle=True)
    test_loader = DataLoader(testset, batch_size=1, num_workers=0, shuffle=False)

    train_evidence, train_dim = load_pathdino_evidence_bank(
        trainset,
        config.evidence,
        config.evidence_embedding_root,
        "train",
    )
    test_evidence, test_dim = load_pathdino_evidence_bank(
        testset,
        config.evidence,
        config.evidence_embedding_root,
        "test",
    )
    if train_dim != test_dim:
        raise ValueError(f"PathDINO feature dim mismatch: train={train_dim}, test={test_dim}")
    evidence_features = {"train": train_evidence, "test": test_evidence}

    genes = dataset_gene_list(trainset)
    if not genes:
        raise ValueError("Dataset does not expose a gene list; biological prior scaffold cannot be built.")
    prior_sim, prior_emb, prior_meta = build_biological_prior_scaffold(
        gene_list=list(genes),
        dataset_name=config.dataset,
        config=config.prior,
        cache_dir=os.path.join(run_dir, "prior_cache"),
    )

    model = build_model(config, genes, evidence_features, int(train_dim))
    model.set_biological_prior_graph(prior_sim, prior_emb, top_k=config.prior.topk)

    logger_tb = TensorBoardLogger(config.logger_dir, name=os.path.basename(run_dir))
    callbacks = [
        ModelCheckpoint(
            monitor="val_score",
            mode="max",
            save_top_k=1,
            save_weights_only=True,
            filename="{epoch}-{val_score:.4f}",
        ),
        EarlyStopping(monitor="val_score", mode="max", patience=config.early_stop_patience),
    ]
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = [config.gpu] if accelerator == "gpu" else 1
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=config.epochs,
        logger=logger_tb,
        check_val_every_n_epoch=1,
        callbacks=callbacks,
    )
    trainer.fit(model, train_loader, test_loader)

    best_model_path = callbacks[0].best_model_path
    if best_model_path:
        ckpt = torch.load(best_model_path, map_location="cpu")
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)

    model_dir = os.path.join(run_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"trustsea_st_{config.dataset}_fold{config.fold}.ckpt")
    torch.save(model.state_dict(), model_path)

    pred, gt = test(model, test_loader, f"cuda:{config.gpu}" if torch.cuda.is_available() else "cpu")
    gene_list = dataset_gene_list(testset)
    fold_run_dir, pred_path, gt_path = save_fold_outputs(
        pred,
        gt,
        config.dataset,
        config.fold,
        gene_list=gene_list,
        output_root=run_dir,
        run_tag="trustsea_st",
    )
    detailed_evaluation_report(
        pred,
        gt,
        config.fold,
        run_name="TrustSEA-ST",
        gene_list=gene_list,
        save_dir=fold_run_dir,
        output_path=os.path.join(fold_run_dir, "metrics.txt"),
    )
    metrics = compute_all_metrics(pred, gt, top_k=50)
    summary = {
        "method": "TrustSEA-ST",
        "dataset": config.dataset,
        "fold": config.fold,
        "run_dir": run_dir,
        "model_path": model_path,
        "best_model_path": best_model_path,
        "pred_path": pred_path,
        "gt_path": gt_path,
        "prior_sources": prior_meta.sources_used,
        "metrics": metrics,
    }
    with open(os.path.join(run_dir, "summary.pkl"), "wb") as f:
        pk.dump(summary, f)
    return summary
