#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from trustsea_st.config import TrustSEAConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train TrustSEA-ST with the fixed paper configuration."
    )
    parser.add_argument("--dataset", choices=["her2st", "dlpfc", "cscc"], default="her2st")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--output-dir", default="results/trustsea_st")
    parser.add_argument("--logger-dir", default="logs/trustsea_st")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--evidence-embedding-root", required=True)
    parser.add_argument("--pathdino-weights-path", default="checkpoints/PathDino512.pth")
    parser.add_argument("--pathdino-code-path", default="src/trustsea_st/external/pathdino/PathDino.py")
    parser.add_argument("--biological-db-root", default="data/biological_database")
    parser.add_argument("--goa-gaf-path", default="data/biological_database/goa_human.gaf")
    parser.add_argument("--msigdb-gmt-path", default="data/biological_database/c2.cp.v2025.1.Hs.symbols.gmt")
    parser.add_argument(
        "--string-gene2protein-map-path",
        default="data/biological_database/string/gene2protein_symbol_to_ensp.tsv",
    )
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    config = TrustSEAConfig(
        dataset=args.dataset,
        fold=args.fold,
        gpu=args.gpu,
        seed=args.seed,
        epochs=args.epochs,
        output_dir=args.output_dir,
        logger_dir=args.logger_dir,
        run_name=args.run_name,
        evidence_embedding_root=args.evidence_embedding_root,
        pathdino_weights_path=args.pathdino_weights_path,
        pathdino_code_path=args.pathdino_code_path,
    )
    config.prior.db_root = args.biological_db_root
    config.prior.goa_gaf_path = args.goa_gaf_path
    config.prior.msigdb_gmt_path = args.msigdb_gmt_path
    config.prior.string_gene2protein_map_path = args.string_gene2protein_map_path
    from trustsea_st.training import run_training

    summary = run_training(config)
    print(f"TrustSEA-ST finished: {summary['run_dir']}")
    print(f"Prediction: {summary['pred_path']}")
    print(f"Ground truth: {summary['gt_path']}")


if __name__ == "__main__":
    main()
