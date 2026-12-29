from __future__ import annotations

import logging
import os

import h5py
import numpy as np

from .config import EvidenceAllocationConfig
from .io import dataset_sample_ids, read_h5_dataset, tensorize_evidence_features

logger = logging.getLogger(__name__)


def load_pathdino_evidence_bank(dataset, config: EvidenceAllocationConfig, root: str, split_name: str):
    """Load precomputed PathDINO evidence tokens for center-neighbor-global evidence allocation."""

    if not root:
        raise ValueError(
            "TrustSEA-ST paper configuration uses PathDINO evidence tokens. "
            "Please pass --evidence-embedding-root pointing to neighbor/pathdino and global/pathdino h5 files."
        )

    sample_ids = dataset_sample_ids(dataset)
    neighbor_dir = os.path.join(root, "neighbor", "pathdino")
    global_dir = os.path.join(root, "global", "pathdino")
    expected_tokens = int(config.neighbor_grid) ** 2
    features = {}
    inferred_dim = None

    for sample_id in sample_ids:
        neighbor_path = os.path.join(neighbor_dir, f"{sample_id}.h5")
        global_path = os.path.join(global_dir, f"{sample_id}.h5")
        if not os.path.exists(neighbor_path) or not os.path.exists(global_path):
            raise FileNotFoundError(
                f"Missing PathDINO evidence features for {split_name}/{sample_id}: "
                f"neighbor={neighbor_path}, global={global_path}"
            )

        with h5py.File(neighbor_path, "r") as f:
            neighbor = read_h5_dataset(f, ("embeddings", "features"))
            mask = f["mask_tb"][:] if "mask_tb" in f else np.ones(neighbor.shape[:2], dtype=np.float32)
        with h5py.File(global_path, "r") as f:
            global_emb = read_h5_dataset(f, ("embeddings", "features"))

        if neighbor.ndim != 3:
            raise ValueError(f"{neighbor_path} expected [N,K,D], got {neighbor.shape}")
        if global_emb.ndim != 2:
            raise ValueError(f"{global_path} expected [N,D], got {global_emb.shape}")
        if neighbor.shape[1] != expected_tokens:
            raise ValueError(f"{sample_id} expected {expected_tokens} neighbor tokens, got {neighbor.shape[1]}")
        if neighbor.shape[0] != global_emb.shape[0]:
            raise ValueError(f"{sample_id} spot mismatch: neighbor={neighbor.shape[0]}, global={global_emb.shape[0]}")

        dim = int(neighbor.shape[-1])
        inferred_dim = dim if inferred_dim is None else inferred_dim
        if dim != inferred_dim or int(global_emb.shape[-1]) != inferred_dim:
            raise ValueError(f"Inconsistent PathDINO feature dimensions for {sample_id}")
        features[sample_id] = tensorize_evidence_features(neighbor, global_emb, mask)

    logger.info("Loaded PathDINO evidence bank for %s: %d samples, dim=%s", split_name, len(features), inferred_dim)
    return features, inferred_dim
