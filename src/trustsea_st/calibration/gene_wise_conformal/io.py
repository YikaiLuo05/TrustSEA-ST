"""I/O helpers for TrustSEA-ST result directories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class RunArrays:
    pred: np.ndarray
    gt: np.ndarray
    gene_list: list[str] | None
    pred_path: str
    gt_path: str
    gene_list_path: str | None
    source_dir: str | None = None


def _unique_match(root: Path, patterns: Iterable[str], label: str) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.rglob(pattern))
    matches = sorted({p.resolve() for p in matches if p.is_file()})
    if not matches:
        raise FileNotFoundError(f"No {label} file found under {root}.")
    if len(matches) > 1:
        preview = "\n".join(str(p) for p in matches[:10])
        extra = "" if len(matches) <= 10 else f"\n... and {len(matches) - 10} more"
        raise ValueError(
            f"Found multiple {label} files under {root}; pass explicit paths instead:\n{preview}{extra}"
        )
    return matches[0]


def _load_gene_list(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=True)
        return [str(v) for v in values.tolist()]
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _find_gene_list(root: Path) -> Path | None:
    npy = sorted({p.resolve() for p in root.rglob("gene_list.npy") if p.is_file()})
    txt = sorted({p.resolve() for p in root.rglob("gene_list.txt") if p.is_file()})
    candidates = npy or txt
    if not candidates:
        return None
    if len(candidates) > 1:
        preview = "\n".join(str(p) for p in candidates[:10])
        raise ValueError(f"Found multiple gene_list files under {root}; pass explicit path:\n{preview}")
    return candidates[0]


def _load_2d_array(name: str, path: Path) -> np.ndarray:
    arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} at {path} must be 2D [spots, genes], got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} at {path} contains NaN or inf values.")
    return arr


def load_arrays_from_paths(
    pred_path: str,
    gt_path: str,
    gene_list_path: str | None = None,
    source_dir: str | None = None,
) -> RunArrays:
    pred_p = Path(pred_path).expanduser().resolve()
    gt_p = Path(gt_path).expanduser().resolve()
    if not pred_p.exists():
        raise FileNotFoundError(f"Prediction file not found: {pred_p}")
    if not gt_p.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {gt_p}")
    gene_p = Path(gene_list_path).expanduser().resolve() if gene_list_path else None
    if gene_p is not None and not gene_p.exists():
        raise FileNotFoundError(f"Gene list file not found: {gene_p}")

    pred = _load_2d_array("pred", pred_p)
    gt = _load_2d_array("gt", gt_p)
    if pred.shape != gt.shape:
        raise ValueError(f"pred shape {pred.shape} != gt shape {gt.shape}.")
    gene_list = _load_gene_list(gene_p)
    if gene_list is not None and len(gene_list) != pred.shape[1]:
        raise ValueError(
            f"gene_list length {len(gene_list)} does not match number of genes {pred.shape[1]}."
        )
    return RunArrays(
        pred=pred,
        gt=gt,
        gene_list=gene_list,
        pred_path=str(pred_p),
        gt_path=str(gt_p),
        gene_list_path=str(gene_p) if gene_p is not None else None,
        source_dir=source_dir,
    )


def load_run_arrays(run_dir: str) -> RunArrays:
    root = Path(run_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Run directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a run directory, got: {root}")
    pred_path = _unique_match(root, ["*_pred.npy"], "prediction")
    gt_path = _unique_match(root, ["*_gt.npy"], "ground-truth")
    gene_list_path = _find_gene_list(root)
    return load_arrays_from_paths(
        str(pred_path),
        str(gt_path),
        str(gene_list_path) if gene_list_path is not None else None,
        source_dir=str(root),
    )
