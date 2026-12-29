"""Leakage-controlled section splits and dataset preparation for the revision.

The submitted compatibility loader was designed for historical leave-one-out
runs and exposes only train/test.  This module keeps that loader intact while
constructing explicit train/validation/calibration/test subsets and a
train-only gene panel for revision experiments.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scprep as scp

from ._compat.predict import pk_load


SECTION_ORDER = {
    "her2st": [f"A{i}" for i in range(1, 7)] + [f"B{i}" for i in range(1, 7)],
    "dlpfc": [
        "151507", "151508", "151509", "151510", "151669", "151670",
        "151671", "151672", "151673", "151674", "151675", "151676",
    ],
    "cscc": [
        "P2_ST_rep1", "P2_ST_rep2", "P2_ST_rep3",
        "P5_ST_rep1", "P5_ST_rep2", "P5_ST_rep3",
        "P9_ST_rep1", "P9_ST_rep2", "P9_ST_rep3",
        "P10_ST_rep1", "P10_ST_rep2", "P10_ST_rep3",
    ],
}

_NON_GENE_COLUMNS = {
    "x", "y", "new_x", "new_y", "pixel_x", "pixel_y", "selected",
    "in_tissue", "row", "col", "barcode", "id", "label",
}


def revision_split(
    dataset: str,
    test_index: int,
    validation_offset: int = 1,
    calibration_offset: int = 2,
) -> dict[str, list[str] | str]:
    """Return a deterministic split manifest independent of expression values."""
    if dataset not in SECTION_ORDER:
        raise ValueError(f"Unknown dataset={dataset!r}")
    order = SECTION_ORDER[dataset]
    n = len(order)
    if not 0 <= int(test_index) < n:
        raise ValueError(f"test_index={test_index} outside [0,{n})")
    test = order[int(test_index)]
    validation = order[(int(test_index) + int(validation_offset)) % n]
    calibration = order[(int(test_index) + int(calibration_offset)) % n]
    if validation == calibration or validation == test or calibration == test:
        raise ValueError("test, validation and calibration sections must be distinct")
    train = [s for s in order if s not in {test, validation, calibration}]
    return {
        "dataset": dataset,
        "section_order": list(order),
        "test": test,
        "validation": validation,
        "calibration": calibration,
        "train": train,
        "validation_offset": int(validation_offset),
        "calibration_offset": int(calibration_offset),
    }


def explicit_revision_split(
    dataset: str,
    train: Iterable[str],
    validation: Iterable[str],
    calibration: Iterable[str],
    test: Iterable[str],
) -> dict[str, list[str] | str]:
    """Validate a pre-specified section split without consulting outcomes."""
    if dataset not in SECTION_ORDER:
        raise ValueError(f"Unknown dataset={dataset!r}")
    roles = {
        "train": list(train),
        "validation": list(validation),
        "calibration": list(calibration),
        "test": list(test),
    }
    for role, names in roles.items():
        if not names:
            raise ValueError(f"Explicit {role} sections must not be empty")

    declared = [name for names in roles.values() for name in names]
    expected = SECTION_ORDER[dataset]
    unknown = sorted(set(declared) - set(expected))
    if unknown:
        raise ValueError(f"Unknown {dataset} sections in explicit split: {unknown}")
    duplicates = sorted({name for name in declared if declared.count(name) > 1})
    if duplicates:
        raise ValueError(f"Sections assigned to multiple roles: {duplicates}")
    missing = [name for name in expected if name not in declared]
    if missing:
        raise ValueError(f"Explicit split does not assign all sections: {missing}")
    return {
        "dataset": dataset,
        "section_order": list(expected),
        **roles,
        "split_source": "pre_specified_explicit_roles",
    }


def _gene_columns(frame: pd.DataFrame) -> list[str]:
    cols = []
    for col in frame.columns:
        if str(col) in _NON_GENE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(str(col))
    return cols


def _aggregate_raw_count_moments(
    meta_dict: dict[str, pd.DataFrame],
    names: Iterable[str],
    columns: list[str],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Return training-only spot count, means, and unbiased variances."""
    names = list(names)
    total = 0
    sums = np.zeros(len(columns), dtype=np.float64)
    sums_sq = np.zeros(len(columns), dtype=np.float64)
    for name in names:
        values = meta_dict[name][columns].to_numpy(dtype=np.float64, copy=False)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        total += values.shape[0]
        sums += values.sum(axis=0)
        sums_sq += np.square(values).sum(axis=0)
    if total < 2:
        raise ValueError("Training sections contain fewer than two spots")
    means = sums / total
    variances = (sums_sq - np.square(sums) / total) / (total - 1)
    return total, means, variances


def _common_gene_columns(
    meta_dict: dict[str, pd.DataFrame],
    names: Iterable[str],
) -> list[str]:
    """Return gene columns present in every named section, in stable order."""
    names = list(names)
    if not names:
        raise ValueError("At least one section is required to define gene eligibility")
    missing = [name for name in names if name not in meta_dict]
    if missing:
        raise KeyError(f"Sections missing from metadata: {missing}")

    first_cols = _gene_columns(meta_dict[names[0]])
    common = set(first_cols)
    for name in names[1:]:
        common.intersection_update(_gene_columns(meta_dict[name]))
    return [column for column in first_cols if column in common]


def train_only_gene_panel(
    meta_dict: dict[str, pd.DataFrame],
    train_names: Iterable[str],
    n_genes: int,
    eligibility_names: Iterable[str] | None = None,
) -> list[str]:
    """Rank an assay-compatible gene panel using training counts only.

    Gene eligibility may use the declared feature schema of all roles so every
    selected target is measurable in train, validation, calibration, and test.
    Expression values from those held-out roles never enter the ranking.
    Variance is accumulated over training sections only, without concatenating
    count matrices.  The returned order is deterministic (variance descending,
    then the first eligible frame's order for ties).
    """
    train_names = list(train_names)
    if not train_names:
        raise ValueError("At least one training section is required")
    eligibility_names = list(eligibility_names) if eligibility_names is not None else train_names
    common_order = _common_gene_columns(meta_dict, eligibility_names)
    if len(common_order) < int(n_genes):
        raise ValueError(
            f"Only {len(common_order)} common numeric genes available for panel size {n_genes}"
        )

    _, _, variances = _aggregate_raw_count_moments(meta_dict, train_names, common_order)
    # Stable sort preserves first-frame order when variance is tied.
    order = np.argsort(-variances, kind="mergesort")
    return [common_order[int(i)] for i in order[: int(n_genes)]]


def _subset_dataset(base, names: list[str], gene_panel: list[str]):
    """Make a shallow dataset view with recomputed train-independent labels."""
    out = copy.copy(base)
    names = list(names)
    available = set(getattr(base, "meta_dict", {}))
    missing = [n for n in names if n not in available]
    if missing:
        raise KeyError(f"Sections not loaded in base dataset: {missing}")
    # Preserve the declared section order, never the historical set order.
    out.names = names
    for attr in (
        "meta_dict", "img_dict", "label", "center_dict", "loc_dict",
        "adj_dict",
    ):
        value = getattr(base, attr, None)
        if isinstance(value, dict):
            setattr(out, attr, {n: value[n] for n in names if n in value})

    out.gene_list = list(gene_panel)
    out.gene_set = list(gene_panel)
    out.exp_dict = {}
    for name in names:
        values = out.meta_dict[name][out.gene_set].to_numpy(dtype=np.float32, copy=True)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        values = scp.normalize.library_size_normalize(values)
        values = scp.transform.log(values)
        out.exp_dict[name] = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    if getattr(out, "ori", False):
        out.ori_dict = {n: out.meta_dict[n][out.gene_set].to_numpy() for n in names}
        out.counts_dict = {}
        for name, values in out.ori_dict.items():
            counts = values.sum(axis=1)
            median = np.median(counts)
            out.counts_dict[name] = counts / median if median > 0 else np.ones_like(counts)

    out.patch_dict = defaultdict(lambda: None)
    out.neighbor_patch_dict = defaultdict(lambda: None)
    out.neighbor_mask_dict = defaultdict(lambda: None)
    out.lengths = [len(out.meta_dict[n]) for n in names]
    out.cumlen = np.cumsum(out.lengths)
    out.id2name = dict(enumerate(names))
    return out


def _merge_dataset_bases(train_base, test_base, section_order: Iterable[str]):
    """Merge complementary historical loader views for explicit role splits."""
    out = copy.copy(train_base)
    for attr in (
        "meta_dict", "img_dict", "label", "center_dict", "loc_dict",
        "adj_dict", "lbl_dict",
    ):
        merged = {}
        for base in (train_base, test_base):
            value = getattr(base, attr, None)
            if isinstance(value, dict):
                merged.update(value)
        if merged:
            setattr(out, attr, merged)
    out.names = [name for name in section_order if name in out.meta_dict]
    return out


def build_revision_datasets(
    dataset: str,
    test_index: int,
    n_genes: int,
    validation_offset: int = 1,
    calibration_offset: int = 2,
    neighbor_grid: int = 5,
    train_sections: Iterable[str] | None = None,
    validation_sections: Iterable[str] | None = None,
    calibration_sections: Iterable[str] | None = None,
    test_sections: Iterable[str] | None = None,
):
    """Load historical raw objects, then return leakage-controlled views."""
    explicit_roles = (
        train_sections, validation_sections, calibration_sections, test_sections
    )
    if any(value is not None for value in explicit_roles):
        if not all(value is not None for value in explicit_roles):
            raise ValueError(
                "train/validation/calibration/test sections must all be supplied together"
            )
        manifest = explicit_revision_split(
            dataset,
            train_sections,
            validation_sections,
            calibration_sections,
            test_sections,
        )
    else:
        manifest = revision_split(dataset, test_index, validation_offset, calibration_offset)
    prune = "NA" if dataset == "cscc" else "Grid"
    train_base = pk_load(
        test_index, "train", flatten=False, dataset=dataset, ori=True, adj=True,
        prune=prune, neighs=4, use_cache=False, evidence_neighbor_grid=neighbor_grid,
        smooth=False,
    )
    test_base = pk_load(
        test_index, "test", flatten=False, dataset=dataset, ori=True, adj=True,
        prune=prune, neighs=4, use_cache=False, evidence_neighbor_grid=neighbor_grid,
        smooth=False,
    )
    merged_meta = dict(train_base.meta_dict)
    merged_meta.update(test_base.meta_dict)
    eligibility_names = list(manifest["section_order"])
    eligible_genes = _common_gene_columns(merged_meta, eligibility_names)
    panel = train_only_gene_panel(
        merged_meta,
        manifest["train"],
        n_genes,
        eligibility_names=eligibility_names,
    )
    train_spots, train_means, train_variances = _aggregate_raw_count_moments(
        merged_meta, manifest["train"], panel
    )
    variance_order = np.argsort(-train_variances, kind="mergesort")
    mean_order = np.argsort(-train_means, kind="mergesort")
    if any(value is not None for value in explicit_roles):
        role_base = _merge_dataset_bases(train_base, test_base, manifest["section_order"])
        role_names = {
            role: list(manifest[role])
            for role in ("train", "validation", "calibration", "test")
        }
        datasets = {
            role: _subset_dataset(role_base, names, panel)
            for role, names in role_names.items()
        }
    else:
        datasets = {
            "train": _subset_dataset(train_base, manifest["train"], panel),
            "validation": _subset_dataset(train_base, [manifest["validation"]], panel),
            "calibration": _subset_dataset(train_base, [manifest["calibration"]], panel),
            "test": _subset_dataset(test_base, [manifest["test"]], panel),
        }
    manifest["role_spot_counts"] = {
        role: {
            name: int(len(dataset.meta_dict[name]))
            for name in dataset.names
        }
        for role, dataset in datasets.items()
    }
    manifest["gene_panel_size"] = len(panel)
    manifest["gene_panel"] = panel
    manifest["gene_panel_eligibility_source"] = (
        "gene-column intersection across all declared sections; expression values not used"
    )
    manifest["gene_panel_eligible_gene_count"] = len(eligible_genes)
    manifest["gene_subset_ranking_source"] = "training_sections_raw_counts"
    manifest["gene_subset_ranking_train_spots"] = int(train_spots)
    manifest["hvg_order"] = [panel[int(i)] for i in variance_order]
    manifest["heg_order"] = [panel[int(i)] for i in mean_order]
    manifest["train_gene_mean_raw_count"] = [float(x) for x in train_means]
    manifest["train_gene_variance_raw_count"] = [float(x) for x in train_variances]
    return datasets, manifest


def save_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
