#!/usr/bin/env python3
"""Deterministic checks for external assay mapping and spot-order gates."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustsea_st.external_bc import (
    BCExternalSlideDataset,
    build_gene_intersection,
    external_evidence_bank,
)


def fixture():
    obs = pd.DataFrame(
        {
            "slide_id": ["S1"] * 6,
            "array_row": [0, 0, 0, 1, 1, 1],
            "array_col": [0, 1, 2, 0, 1, 2],
        },
        index=["a", "b", "c", "d", "e", "f"],
    )
    processed = ad.AnnData(np.zeros((6, 1), dtype=np.float32), obs=obs)
    processed.obsm["patches_scale_1.0"] = np.arange(6 * 12, dtype=np.uint8).reshape(6, 12)
    processed.obsm["spatial"] = np.asarray(
        [[1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [2, 3]]
    )
    raw = ad.AnnData(
        np.asarray(
            [[1, 3, 0], [2, 0, 1], [0, 4, 2], [3, 1, 1], [2, 2, 0], [1, 0, 3]],
            dtype=np.float32,
        ),
        obs=obs.copy(),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    return processed, raw


def main():
    processed, raw = fixture()
    model_genes = ["g2", "g1", "not_measured"]
    common, mapping = build_gene_intersection(raw, model_genes, "unused.tsv")
    assert common == ["g2", "g1"], common
    dataset = BCExternalSlideDataset(
        processed,
        raw,
        "S1",
        model_genes,
        common,
        mapping,
    )
    assert dataset.eval_gene_indices == [0, 1]
    assert dataset.expression.shape == (6, 3)
    assert np.allclose(dataset.expression[:, 2].numpy(), 0.0)
    assert dataset.audit["processed_raw_spot_order_identical"] is True
    assert dataset.patches.shape == (6, 3, 2, 2)

    reordered = raw[["b", "a", "c", "d", "e", "f"]].copy()
    try:
        BCExternalSlideDataset(
            processed,
            reordered,
            "S1",
            model_genes,
            common,
            mapping,
        )
    except ValueError as error:
        assert "spot order differs" in str(error)
    else:
        raise AssertionError("External spot-order mismatch was not rejected")

    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        center = torch.arange(6 * 4, dtype=torch.float32).reshape(6, 4)
        torch.save(
            {
                "global": center,
                "neighbor": torch.zeros((6, 3, 4), dtype=torch.float32),
                "mask": torch.ones((6, 3), dtype=torch.float32),
            },
            cache / "S1.pt",
        )
        try:
            external_evidence_bank(
                {"S1": dataset}, cache, "unused.pth", "unused.py", "cpu", tokens=3
            )
        except ValueError as error:
            assert "nearest-observed-spot protocol" in str(error)
        else:
            raise AssertionError("Semantically incompatible evidence cache was not rejected")
    print("EXTERNAL_BC_PROTOCOL_TEST_PASS")


if __name__ == "__main__":
    main()
