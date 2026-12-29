#!/usr/bin/env python3
"""Small deterministic checks for the leakage-controlled split utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustsea_st.revision_protocol import (
    explicit_revision_split,
    revision_split,
    train_only_gene_panel,
)


def main():
    for dataset in ("her2st", "dlpfc", "cscc"):
        split = revision_split(dataset, 0)
        roles = [split["test"], split["validation"], split["calibration"], *split["train"]]
        assert len(roles) == len(set(roles)), (dataset, roles)
        assert split["test"] not in split["train"]
        assert split["validation"] not in split["train"]
        assert split["calibration"] not in split["train"]

    explicit = explicit_revision_split(
        "her2st",
        train=["A1", "A2", "A3", "A4"],
        validation=["A5"],
        calibration=["A6"],
        test=["B1", "B2", "B3", "B4", "B5", "B6"],
    )
    assert explicit["test"] == ["B1", "B2", "B3", "B4", "B5", "B6"]
    assert explicit["split_source"] == "pre_specified_explicit_roles"
    try:
        explicit_revision_split(
            "her2st", train=["A1"], validation=["A1"],
            calibration=["A2"], test=["B1"],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping/incomplete explicit split was accepted")

    # The panel must be determined by training frames, not a held-out frame.
    train = pd.DataFrame({"g1": [0, 1, 2], "g2": [1, 1, 1], "x": [1, 2, 3]})
    held_out = pd.DataFrame({"g1": [1000, 1000], "g2": [0, 0], "x": [4, 5]})
    panel = train_only_gene_panel({"train": train, "held": held_out}, ["train"], 2)
    assert panel == ["g1", "g2"], panel

    # Held-out feature availability may define assay compatibility, but its
    # values must not influence the training-only ranking.
    train_with_extra = pd.DataFrame({
        "g1": [0, 3, 6], "g2": [1, 1, 1], "g3": [0, 20, 40], "x": [1, 2, 3]
    })
    held_a = pd.DataFrame({"g1": [0, 0], "g2": [999, 0], "x": [4, 5]})
    held_b = pd.DataFrame({"g1": [999999, 0], "g2": [0, 0], "x": [4, 5]})
    panel_a = train_only_gene_panel(
        {"train": train_with_extra, "held": held_a}, ["train"], 2,
        eligibility_names=["train", "held"],
    )
    panel_b = train_only_gene_panel(
        {"train": train_with_extra, "held": held_b}, ["train"], 2,
        eligibility_names=["train", "held"],
    )
    assert panel_a == ["g1", "g2"], panel_a
    assert panel_b == panel_a, (panel_a, panel_b)
    print("REVISION_PROTOCOL_TEST_PASS")


if __name__ == "__main__":
    main()
