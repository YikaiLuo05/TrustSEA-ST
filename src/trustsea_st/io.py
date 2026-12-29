from __future__ import annotations

import h5py
import numpy as np
import torch


def read_h5_dataset(handle: h5py.File, names: tuple[str, ...]) -> np.ndarray:
    for name in names:
        if name in handle:
            return handle[name][:]
    raise KeyError(f"None of datasets {names} found in {handle.filename}; keys={list(handle.keys())}")


def dataset_gene_list(dataset):
    if hasattr(dataset, "gene_set"):
        return dataset.gene_set
    if hasattr(dataset, "gene_list"):
        return dataset.gene_list
    if hasattr(dataset, "varnames"):
        return dataset.varnames
    return None


def dataset_sample_ids(dataset) -> list[str]:
    sample_ids = list(getattr(dataset, "names", []))
    if not sample_ids and hasattr(dataset, "id2name"):
        sample_ids = [dataset.id2name[i] for i in sorted(dataset.id2name)]
    if not sample_ids:
        raise ValueError("Cannot infer sample ids from dataset.")
    return sample_ids


def tensorize_evidence_features(neighbor: np.ndarray, global_emb: np.ndarray, mask: np.ndarray) -> dict:
    return {
        "neighbor": torch.from_numpy(np.asarray(neighbor, dtype=np.float32)),
        "global": torch.from_numpy(np.asarray(global_emb, dtype=np.float32)),
        "mask": torch.from_numpy(np.asarray(mask, dtype=np.float32)),
    }
