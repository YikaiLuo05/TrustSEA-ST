from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict


@dataclass(frozen=True)
class BiologicalScaffoldConfig:
    """Configuration for building multi-source biological prior.

    Design goals:
    - Offline & reproducible
    - Multi-knowledge-base fusion
    - Output compatible with existing biological-prior usage:
      similarity_matrix (GxG) + optional gene_embeddings (GxD)

    Notes:
    - In strict offline mode, cross-ID mapping may be unavailable. In that case,
      some sources (e.g., MSigDB entrez, STRING protein ids) might partially
      contribute depending on overlap with gene_list.
    - GO semantic similarity requires gene->GO annotations (e.g. GOA .gaf).
      This repository ships go-basic.obo but not a GAF mapping; you can add one
      and point goa_gaf_path to enable GO contribution offline.
    """

    # IO
    db_root: str = "data/biological_database"

    # Cache directory for pkl artifacts.
    # Default points to /root/siton-tmp to avoid filling the OS disk (/).
    cache_dir: str = "/root/siton-tmp/trustsea_biological_scaffold_cache"

    # Similarity / adjacency behavior
    similarity_threshold: float = 0.75
    top_k: Optional[int] = None  # if set, use top-k instead of threshold

    # Fusion weights (sum not required)
    weight_gene2vec: float = 1.0
    weight_msigdb: float = 0.3
    weight_string: float = 0.5
    weight_go: float = 0.2

    # GO handling
    go_obo_path: str = "data/biological_database/go-basic.obo"
    goa_gaf_path: Optional[str] = "data/biological_database/goa_human.gaf"  # e.g., data/biological_database/goa_human.gaf
    go_allowed_evidence: Optional[str] = None  # comma-separated, e.g. "EXP,IDA,IPI,IMP,IGI,IEP"

    # MSigDB handling
    # Prefer symbols GMT to maximize overlap with typical dataset gene symbols.
    msigdb_gmt_path: str = "c2.cp.v2025.1.Hs.symbols.gmt"  # relative to db_root or absolute
    msigdb_max_sets_per_gene: int = 200

    # String handling
    string_links_path: str = "string/9606.protein.links.v12.0.txt"  # relative to db_root or absolute
    string_info_path: str = "string/9606.protein.info.v12.0.txt"  # relative to db_root or absolute
    string_gene2protein_map_path: Optional[str] = "data/biological_database/string/gene2protein_symbol_to_ensp.tsv"  # TSV: symbol\tprotein_id (protein_id like 9606.ENSP...)
    string_score_threshold: int = 700  # 0..1000, typical 700 as high-confidence
    string_max_neighbors: int = 50

    # Performance
    compute_chunk_size: int = 256  # chunk size for similarity computation loops

    # Reproducibility
    version: str = "v0.1"

    def to_dict(self) -> Dict[str, object]:
        return {
            "db_root": self.db_root,
            "cache_dir": self.cache_dir,
            "similarity_threshold": self.similarity_threshold,
            "top_k": self.top_k,
            "weight_gene2vec": self.weight_gene2vec,
            "weight_msigdb": self.weight_msigdb,
            "weight_string": self.weight_string,
            "weight_go": self.weight_go,
            "msigdb_gmt_path": self.msigdb_gmt_path,
            "msigdb_max_sets_per_gene": self.msigdb_max_sets_per_gene,
            "string_links_path": self.string_links_path,
            "string_info_path": self.string_info_path,
            "string_gene2protein_map_path": self.string_gene2protein_map_path,
            "string_score_threshold": self.string_score_threshold,
            "string_max_neighbors": self.string_max_neighbors,
            "go_obo_path": self.go_obo_path,
            "goa_gaf_path": self.goa_gaf_path,
            "go_allowed_evidence": self.go_allowed_evidence,
            "compute_chunk_size": self.compute_chunk_size,
            "version": self.version,
        }
