"""Adapters for strictly held-out 10x breast-cancer evaluation."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scprep as scp
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from ._compat.graph_construction import calcADJ
from ._compat.pathdino_encoder import PathDinoEncoder


def _normalize_ensembl(value: object) -> str:
    return str(value).strip().split(".")[0]


def read_symbol_map(path: str | Path) -> dict[str, str]:
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"Missing header in gene-symbol map: {path}")
        fields = {field.lower(): field for field in reader.fieldnames}
        id_field = next(
            (fields[key] for key in ("ensembl_id", "ensembl", "gene_id", "gene_ids", "id") if key in fields),
            None,
        )
        symbol_field = next(
            (fields[key] for key in ("symbol", "gene_symbol", "gene_name", "name") if key in fields),
            None,
        )
        if id_field is None or symbol_field is None:
            raise ValueError(f"Cannot infer ID/symbol fields in {path}: {reader.fieldnames}")
        mapping = {}
        for row in reader:
            gene_id = _normalize_ensembl(row.get(id_field, ""))
            symbol = str(row.get(symbol_field, "")).strip()
            if gene_id and symbol:
                mapping[gene_id] = symbol
    return mapping


def build_gene_intersection(
    raw: ad.AnnData,
    model_genes: list[str],
    symbol_map_path: str | Path,
) -> tuple[list[str], dict[str, list[int]]]:
    """Return model-ordered genes measurable in the external assay schema."""
    model_set = set(model_genes)
    direct = [str(value) for value in raw.var_names]
    if model_set.intersection(direct):
        symbols = direct
    else:
        mapping = read_symbol_map(symbol_map_path)
        ids = raw.var["gene_ids"].tolist() if "gene_ids" in raw.var else raw.var_names.tolist()
        symbols = [mapping.get(_normalize_ensembl(value), "") for value in ids]

    symbol_to_indices: dict[str, list[int]] = {}
    for index, symbol in enumerate(symbols):
        if symbol in model_set:
            symbol_to_indices.setdefault(symbol, []).append(index)
    common = [gene for gene in model_genes if gene in symbol_to_indices]
    if not common:
        raise ValueError("No mapped overlap between model genes and external assay genes")
    return common, symbol_to_indices


def _expression_for_slide(
    raw: ad.AnnData,
    slide_id: str,
    genes: list[str],
    symbol_to_indices: dict[str, list[int]],
) -> np.ndarray:
    mask = np.asarray(raw.obs["slide_id"].astype(str).values == slide_id)
    selected = sorted({index for gene in genes for index in symbol_to_indices[gene]})
    values = raw[mask, selected].X
    if hasattr(values, "toarray"):
        values = values.toarray()
    values = np.asarray(values, dtype=np.float32)
    local_index = {raw_index: column for column, raw_index in enumerate(selected)}
    expression = np.zeros((values.shape[0], len(genes)), dtype=np.float32)
    for gene_column, gene in enumerate(genes):
        columns = [local_index[index] for index in symbol_to_indices[gene]]
        expression[:, gene_column] = values[:, columns].sum(axis=1)
    expression = scp.normalize.library_size_normalize(expression)
    expression = scp.transform.log(expression)
    return np.nan_to_num(expression, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _prepare_patches(flat: np.ndarray, resize: int | None = None) -> torch.Tensor:
    array = np.asarray(flat)
    if array.ndim == 2:
        side = int(math.sqrt(array.shape[1] / 3))
        if side * side * 3 != array.shape[1]:
            raise ValueError(f"Cannot reshape external patches with shape {array.shape}")
        array = array.reshape(array.shape[0], side, side, 3).transpose(0, 3, 1, 2)
    elif array.ndim == 4 and array.shape[-1] == 3:
        array = array.transpose(0, 3, 1, 2)
    elif array.ndim != 4 or array.shape[1] != 3:
        raise ValueError(f"Unsupported external patch shape: {array.shape}")
    patches = torch.as_tensor(array, dtype=torch.float32)
    if resize is not None and patches.shape[-2:] != (resize, resize):
        patches = F.interpolate(patches, size=(resize, resize), mode="bilinear", align_corners=False)
    return patches.contiguous()


class BCExternalSlideDataset(Dataset):
    """One external slide with model-width targets and an explicit eval mask."""

    def __init__(
        self,
        adata: ad.AnnData,
        raw: ad.AnnData,
        slide_id: str,
        model_genes: list[str],
        eval_genes: list[str],
        symbol_to_indices: dict[str, list[int]],
        patch_key: str = "patches_scale_1.0",
        patch_resize: int | None = None,
        prune: str = "Grid",
        neighs: int = 4,
    ) -> None:
        self.slide_id = str(slide_id)
        self.names = [self.slide_id]
        adata_mask = np.asarray(adata.obs["slide_id"].astype(str).values == self.slide_id)
        raw_mask = np.asarray(raw.obs["slide_id"].astype(str).values == self.slide_id)
        if not adata_mask.any() or not raw_mask.any():
            raise ValueError(f"Slide {slide_id} is missing from processed or raw AnnData")
        adata_names = np.asarray(adata.obs_names[adata_mask]).astype(str)
        raw_names = np.asarray(raw.obs_names[raw_mask]).astype(str)
        if not np.array_equal(adata_names, raw_names):
            raise ValueError(f"Processed/raw spot order differs for external slide {slide_id}")

        obs = adata.obs.loc[adata_mask]
        self.patches = _prepare_patches(adata.obsm[patch_key][adata_mask], resize=patch_resize)
        self.positions = torch.as_tensor(obs[["array_row", "array_col"]].values, dtype=torch.long)
        self.centers = torch.as_tensor(np.asarray(adata.obsm["spatial"][adata_mask]), dtype=torch.float32)
        eval_expression = _expression_for_slide(raw, self.slide_id, eval_genes, symbol_to_indices)
        model_index = {gene: index for index, gene in enumerate(model_genes)}
        self.eval_gene_indices = [model_index[gene] for gene in eval_genes]
        expression = np.zeros((eval_expression.shape[0], len(model_genes)), dtype=np.float32)
        expression[:, self.eval_gene_indices] = eval_expression
        self.expression = torch.as_tensor(expression, dtype=torch.float32)
        self.adj = calcADJ(obs[["array_row", "array_col"]].values, neighs, pruneTag=prune)
        self.audit = {
            "slide_id": self.slide_id,
            "n_spots": int(self.expression.shape[0]),
            "model_gene_count": len(model_genes),
            "eval_gene_count": len(eval_genes),
            "processed_raw_spot_order_identical": True,
            "patch_shape": list(self.patches.shape),
        }

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        if index != 0:
            raise IndexError(index)
        return [
            self.patches,
            self.positions,
            self.expression,
            self.adj,
            self.centers,
            self.slide_id,
        ]


def _validate_evidence(item: dict, n_spots: int, tokens: int) -> int:
    required = {"neighbor", "global", "mask"}
    if not required.issubset(item):
        raise ValueError(f"External evidence is missing keys: {sorted(required - set(item))}")
    neighbor = torch.as_tensor(item["neighbor"]).float()
    center = torch.as_tensor(item["global"]).float()
    mask = torch.as_tensor(item["mask"]).float()
    if neighbor.ndim != 3 or tuple(neighbor.shape[:2]) != (n_spots, tokens):
        raise ValueError(f"External neighbor evidence has shape {tuple(neighbor.shape)}")
    if center.ndim != 2 or center.shape[0] != n_spots or center.shape[1] != neighbor.shape[2]:
        raise ValueError(f"External center evidence has shape {tuple(center.shape)}")
    if tuple(mask.shape) != (n_spots, tokens):
        raise ValueError(f"External evidence mask has shape {tuple(mask.shape)}")
    item.update({"neighbor": neighbor, "global": center, "mask": mask})
    return int(neighbor.shape[2])


def _audit_nearest_spot_tokens(
    datasets: dict[str, BCExternalSlideDataset],
    features: dict[str, dict[str, torch.Tensor]],
    tokens: int,
) -> list[dict]:
    """Require every cached token to match the declared nearest-spot protocol."""
    rows = []
    for slide, dataset in datasets.items():
        item = features[slide]
        center = item["global"]
        neighbor = item["neighbor"]
        mask = item["mask"]
        coordinates = dataset.positions.cpu().numpy().astype(float)
        observed_tokens = min(tokens, len(coordinates))
        _, indices = cKDTree(coordinates).query(coordinates, k=observed_tokens)
        if indices.ndim == 1:
            indices = indices[:, None]
        if observed_tokens < tokens:
            padding = np.repeat(np.arange(len(coordinates))[:, None], tokens - observed_tokens, axis=1)
            indices = np.concatenate([indices, padding], axis=1)
        expected_mask = torch.cat(
            [
                torch.ones((len(coordinates), observed_tokens), dtype=torch.float32),
                torch.zeros((len(coordinates), tokens - observed_tokens), dtype=torch.float32),
            ],
            dim=1,
        )

        maximum = 0.0
        exact = True
        for start in range(0, len(coordinates), 256):
            stop = min(start + 256, len(coordinates))
            expected = center[torch.as_tensor(indices[start:stop], dtype=torch.long)]
            actual = neighbor[start:stop]
            maximum = max(maximum, float(torch.max(torch.abs(actual - expected))))
            exact = exact and bool(torch.equal(actual, expected))
        mask_exact = bool(torch.equal(mask, expected_mask))
        if not exact or not mask_exact:
            raise ValueError(
                f"External evidence cache does not follow the nearest-observed-spot protocol for {slide}: "
                f"token_exact={exact}, mask_exact={mask_exact}, max_abs={maximum}"
            )
        rows.append(
            {
                "slide_id": slide,
                "n_spots": len(coordinates),
                "token_count": int(tokens),
                "token_exact": exact,
                "mask_exact": mask_exact,
                "max_abs_difference": maximum,
                "status": "PASS",
            }
        )
    return rows


def external_evidence_bank(
    datasets: dict[str, BCExternalSlideDataset],
    cache_dir: str | Path,
    weights_path: str,
    code_path: str,
    device: str,
    tokens: int = 25,
    encode_batch_size: int = 32,
) -> tuple[dict[str, dict[str, torch.Tensor]], int, dict]:
    """Load cached evidence or build nearest-observed-spot PathDINO tokens."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    features = {}
    missing = []
    dimension = None
    for slide, dataset in datasets.items():
        path = cache_dir / f"{slide}.pt"
        if path.exists():
            item = torch.load(path, map_location="cpu")
            current_dim = _validate_evidence(item, len(dataset.expression), tokens)
            dimension = current_dim if dimension is None else dimension
            if current_dim != dimension:
                raise ValueError("External evidence dimensions differ across slides")
            features[slide] = item
        else:
            missing.append(slide)

    if missing:
        encoder = PathDinoEncoder(weights_path, code_path, image_size=224, trainable=False).to(device)
        encoder.eval()
        for slide in missing:
            dataset = datasets[slide]
            embeddings = []
            with torch.inference_mode():
                for start in range(0, len(dataset.patches), encode_batch_size):
                    embeddings.append(
                        encoder(dataset.patches[start:start + encode_batch_size].to(device)).cpu()
                    )
            center = torch.cat(embeddings).float()
            coordinates = dataset.positions.cpu().numpy().astype(float)
            _, indices = cKDTree(coordinates).query(coordinates, k=min(tokens, len(coordinates)))
            if indices.ndim == 1:
                indices = indices[:, None]
            neighbor = center[torch.as_tensor(indices, dtype=torch.long)]
            mask = torch.ones(neighbor.shape[:2], dtype=torch.float32)
            if neighbor.shape[1] < tokens:
                pad = tokens - neighbor.shape[1]
                neighbor = torch.cat([neighbor, center[:, None, :].expand(-1, pad, -1)], dim=1)
                mask = torch.cat([mask, torch.zeros((len(center), pad))], dim=1)
            item = {"neighbor": neighbor, "global": center, "mask": mask}
            _validate_evidence(item, len(dataset.expression), tokens)
            torch.save(item, cache_dir / f"{slide}.pt")
            features[slide] = item
            dimension = int(center.shape[1])

    semantic_audit = _audit_nearest_spot_tokens(datasets, features, tokens)

    meta = {
        "method": "nearest_observed_spot_patch_embeddings",
        "token_count": int(tokens),
        "cache_dir": str(cache_dir.resolve()),
        "full_slide_image_available": False,
        "limitation": "External archive lacks a registered WSI; tokens are nearest observed spots, not grid-offset crops.",
        "cache_semantic_audit": semantic_audit,
    }
    return features, int(dimension), meta
