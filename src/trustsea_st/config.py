from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


PAPER_DATASET_DEFAULTS: Dict[str, Dict[str, int]] = {
    "her2st": {"n_genes": 785, "prior_topk": 75},
    "dlpfc": {"n_genes": 1000, "prior_topk": 39},
    "cscc": {"n_genes": 1000, "prior_topk": 7},
}


@dataclass
class EvidenceAllocationConfig:
    """Target-conditioned spatial evidence allocation described in the paper."""

    neighbor_grid: int = 5
    fusion_depth: int = 2
    residual_strength: float = 0.25
    auxiliary_loss_weight: float = 0.05
    neighbor_encode_chunk_size: int = 256
    backbone_encode_chunk_size: int = 32


@dataclass
class BiologicalPriorScaffoldConfig:
    """Multi-source biological prior scaffold."""

    db_root: str = "data/biological_database"
    gene2vec_weight: float = 0.2
    string_weight: float = 0.8
    msigdb_weight: float = 0.2
    go_weight: float = 0.2
    similarity_threshold: float = 0.282
    topk: int = 75
    goa_gaf_path: str = "data/biological_database/goa_human.gaf"
    msigdb_gmt_path: str = "data/biological_database/c2.cp.v2025.1.Hs.symbols.gmt"
    string_gene2protein_map_path: str = (
        "data/biological_database/string/gene2protein_symbol_to_ensp.tsv"
    )


@dataclass
class TrainingLossConfig:
    """Main loss weights used for the TrustSEA-ST paper configuration."""

    expression_reconstruction: float = 19.565
    spatial_adjacency: float = 0.317
    pcc_consistency: float = 1.684
    relative_expression_ranking: float = 0.664
    zinb: float = 0.053


@dataclass
class CalibrationConfig:
    """Model-agnostic gene-wise split conformal calibration."""

    alpha: float = 0.10
    keep_fractions: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2)


@dataclass
class TrustSEAConfig:
    """Complete fixed TrustSEA-ST configuration for supplemental-code runs."""

    dataset: str = "her2st"
    fold: int = 0
    seed: int = 12000
    gpu: int = 0
    epochs: int = 400
    learning_rate: float = 1e-5
    early_stop_patience: int = 30
    output_dir: str = "results/trustsea_st"
    logger_dir: str = "logs/trustsea_st"
    run_name: str = ""
    architecture_tag: str = "5-7-3-12-6-16-32"
    prune: str = "Grid"
    neighbor_count: int = 4
    policy: str = "mean"
    # The historical PathDINO224 + weighted prior-fusion experiment used
    # alpha=0.531.  Keep this explicit so the evidence correction is not
    # silently discarded by a replacement prior head.
    prior_fusion_alpha: float = 0.531
    pathdino_weights_path: str = "checkpoints/PathDino512.pth"
    pathdino_code_path: str = "src/trustsea_st/external/pathdino/PathDino.py"
    # The submitted main experiments and cached embeddings use PathDINO-224
    # preprocessing, although the checkpoint filename contains "512".
    pathdino_image_size: int = 224
    evidence_embedding_root: str = ""
    prior: BiologicalPriorScaffoldConfig = field(default_factory=BiologicalPriorScaffoldConfig)
    evidence: EvidenceAllocationConfig = field(default_factory=EvidenceAllocationConfig)
    losses: TrainingLossConfig = field(default_factory=TrainingLossConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def apply_dataset_defaults(self) -> None:
        if self.dataset not in PAPER_DATASET_DEFAULTS:
            valid = ", ".join(sorted(PAPER_DATASET_DEFAULTS))
            raise ValueError(f"Unsupported dataset={self.dataset!r}; expected one of: {valid}")
        self.prior.topk = PAPER_DATASET_DEFAULTS[self.dataset]["prior_topk"]

    @property
    def n_genes(self) -> int:
        return PAPER_DATASET_DEFAULTS[self.dataset]["n_genes"]
