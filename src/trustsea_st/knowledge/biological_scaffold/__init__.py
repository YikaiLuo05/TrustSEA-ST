"""biological_scaffold package.

This package builds the offline, reproducible multi-source biological prior
scaffold used by TrustSEA-ST.

Public entrypoint:
- create_biological_prior_scaffold() in biological_scaffold/build_gene_graph.py
"""

from .build_gene_graph import create_biological_prior_scaffold

__all__ = ["create_biological_prior_scaffold"]
