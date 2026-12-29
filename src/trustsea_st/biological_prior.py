from __future__ import annotations

import logging
import os

from .config import BiologicalPriorScaffoldConfig
from .knowledge.biological_scaffold.build_gene_graph import create_biological_prior_scaffold
from .knowledge.biological_scaffold.config import BiologicalScaffoldConfig

logger = logging.getLogger(__name__)


def build_biological_prior_scaffold(
    gene_list: list[str],
    dataset_name: str,
    config: BiologicalPriorScaffoldConfig,
    cache_dir: str,
):
    """Build the multi-source biological prior scaffold used by TrustSEA-ST."""

    os.makedirs(cache_dir, exist_ok=True)
    scaffold_config = BiologicalScaffoldConfig(
        db_root=config.db_root,
        cache_dir=cache_dir,
        similarity_threshold=config.similarity_threshold,
        top_k=config.topk,
        weight_gene2vec=config.gene2vec_weight,
        weight_string=config.string_weight,
        weight_msigdb=config.msigdb_weight,
        weight_go=config.go_weight,
        goa_gaf_path=config.goa_gaf_path,
        msigdb_gmt_path=config.msigdb_gmt_path,
        string_gene2protein_map_path=config.string_gene2protein_map_path,
    )
    sim, emb, meta = create_biological_prior_scaffold(
        gene_list=gene_list,
        config=scaffold_config,
        dataset_name=dataset_name,
    )
    logger.info("Biological prior scaffold: sim=%s emb=%s", tuple(sim.shape), tuple(emb.shape))
    return sim, emb, meta
