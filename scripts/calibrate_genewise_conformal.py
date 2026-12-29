#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from trustsea_st.calibration.gene_wise_conformal.io import load_run_arrays
from trustsea_st.calibration.gene_wise_conformal.pipeline import run_confidence_analysis


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run model-agnostic gene-wise split conformal calibration for TrustSEA-ST."
    )
    parser.add_argument("--calibration-run-dir", required=True)
    parser.add_argument("--test-run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--keep-fractions", default="1.0,0.8,0.6,0.4,0.2")
    return parser.parse_args()


def main():
    args = parse_args()
    keep_fractions = [float(x) for x in args.keep_fractions.split(",") if x.strip()]
    calib = load_run_arrays(args.calibration_run_dir)
    test = load_run_arrays(args.test_run_dir)
    result = run_confidence_analysis(
        calib_pred=calib.pred,
        calib_gt=calib.gt,
        test_pred=test.pred,
        test_gt=test.gt,
        out_dir=args.output_dir,
        alpha=args.alpha,
        keep_fractions=keep_fractions,
        calib_gene_list=calib.gene_list,
        test_gene_list=test.gene_list,
        spot_coords=None,
        source_info={
            "calibration_run_dir": args.calibration_run_dir,
            "test_run_dir": args.test_run_dir,
            "alpha": args.alpha,
        },
    )
    cov = result["coverage_metrics"]
    print(
        "Conformal calibration finished: "
        f"coverage={cov['actual_coverage']:.4f}, "
        f"target={cov['target_coverage']:.4f}, "
        f"mean_width={cov['mean_interval_width']:.6f}"
    )


if __name__ == "__main__":
    main()
