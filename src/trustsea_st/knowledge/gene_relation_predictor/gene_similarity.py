"""
Gene Similarity Calculation Module

This module computes gene-gene functional similarity based on Gene Ontology (GO).
The similarity is calculated using the semantic similarity of GO terms associated
with each gene pair.

Reference:
- TrustSEA-ST biological scaffold similarity
- Gene Ontology: http://geneontology.org/
"""

import os
import time
import pickle
import logging
import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    from goatools.obo_parser import GODag
    HAS_GOATOOLS = True
except ImportError:
    HAS_GOATOOLS = False
    logger.warning("goatools not installed. GO similarity calculation will be limited.")

try:
    import mygene
    HAS_MYGENE = True
except ImportError:
    HAS_MYGENE = False
    logger.warning("mygene not installed. Gene-to-GO mapping will be limited.")


class GeneSimilarityCalculator:
    """
    Calculate gene-gene functional similarity based on Gene Ontology.
    
    The similarity between two genes is computed as the average similarity
    of their associated GO terms, following the biological-scaffold similarity heuristic.
    
    Similarity formula (from biological scaffold paper):
        S_ij = (1 / (n_i * n_j)) * Σ Sim(GO_m, GO_k)
        
    where:
        - n_i, n_j: number of GO terms for genes i and j
        - Sim(GO_m, GO_k): similarity between GO terms
        
    GO term similarity:
        Sim(GO_m, GO_k) = Intersect(GO_m, GO_k) / max(Len(GO_m), Len(GO_k))
        
    where:
        - Intersect: number of shared parent nodes
        - Len: path length from root to the GO term
    """
    
    def __init__(self,
                 go_obo_path: str = None,
                 species: str = 'human',
                 cache_dir: str = None):
        """
        Initialize the gene similarity calculator.
        
        Args:
            go_obo_path: Path to GO OBO file (go-basic.obo)
            species: Species for gene mapping ('human' or 'mouse')
            cache_dir: Directory to cache intermediate results
        """
        self.go_obo_path = go_obo_path
        self.species = species
        self.cache_dir = cache_dir
        
        self.go_dag = None
        self.gene_to_go: Dict[str, List[str]] = {}
        self.ensembl_mapping: Dict[str, List[str]] = {}
        
        if go_obo_path and HAS_GOATOOLS:
            self._load_go_dag()
    
    def _load_go_dag(self) -> None:
        """Load GO DAG from OBO file."""
        if not os.path.exists(self.go_obo_path):
            raise FileNotFoundError(f"GO OBO file not found: {self.go_obo_path}")
        
        logger.info(f"Loading GO DAG from {self.go_obo_path}")
        self.go_dag = GODag(self.go_obo_path)
        logger.info(f"Loaded {len(self.go_dag)} GO terms")
    
    def get_ensembl_ids(self, genes: List[str]) -> Dict[str, List[str]]:
        """
        Get Ensembl IDs for gene symbols.
        
        Args:
            genes: List of gene symbols
            
        Returns:
            Dictionary mapping gene symbols to Ensembl IDs
        """
        if not HAS_MYGENE:
            logger.warning("mygene not available. Returning empty mapping.")
            return {g: [] for g in genes}
        
        mg = mygene.MyGeneInfo()
        ensembl_mapping = defaultdict(list)
        
        logger.info(f"Querying Ensembl IDs for {len(genes)} genes...")
        result = mg.querymany(genes, scopes='symbol', fields='ensembl.gene', 
                             species=self.species)
        
        missing_genes = []
        for item in result:
            gene = item.get('query')
            ensembl_data = item.get('ensembl')
            
            if ensembl_data:
                if isinstance(ensembl_data, list):
                    ensembl_ids = [ens['gene'] for ens in ensembl_data if 'gene' in ens]
                    ensembl_mapping[gene].extend(ensembl_ids)
                elif isinstance(ensembl_data, dict):
                    gene_id = ensembl_data.get('gene')
                    if gene_id:
                        ensembl_mapping[gene].append(gene_id)
                    else:
                        missing_genes.append(gene)
            else:
                missing_genes.append(gene)
        
        if missing_genes:
            logger.warning(f"Ensembl IDs not found for {len(missing_genes)} genes")
        
        self.ensembl_mapping = dict(ensembl_mapping)
        return self.ensembl_mapping
    
    def get_go_terms(self, ensembl_id: str) -> List[str]:
        """
        Get GO terms for an Ensembl ID.
        
        Args:
            ensembl_id: Ensembl gene ID
            
        Returns:
            List of GO term IDs
        """
        if not HAS_MYGENE:
            return []
        
        mg = mygene.MyGeneInfo()
        try:
            result = mg.getgene(ensembl_id, fields='go')
            go_terms = []
            
            if result and 'go' in result:
                for category in ['BP', 'MF', 'CC']:
                    terms = result['go'].get(category, [])
                    if isinstance(terms, dict):
                        go_terms.append(terms['id'])
                    elif isinstance(terms, list):
                        go_terms.extend(term['id'] for term in terms)
            
            return go_terms
        except Exception as e:
            logger.warning(f"Failed to get GO terms for {ensembl_id}: {e}")
            return []
    
    def calculate_go_term_similarity(self,
                                     go_term1: str,
                                     go_term2: str) -> float:
        """
        Calculate similarity between two GO terms.
        
        Following the biological scaffold similarity definition:
            Sim(GO_m, GO_k) = Intersect(GO_m, GO_k) / max(Len(GO_m), Len(GO_k))
        
        Args:
            go_term1: First GO term ID
            go_term2: Second GO term ID
            
        Returns:
            Similarity score between 0 and 1
        """
        if self.go_dag is None:
            return 0.0
        
        if go_term1 not in self.go_dag or go_term2 not in self.go_dag:
            return 0.0
        
        term1 = self.go_dag[go_term1]
        term2 = self.go_dag[go_term2]
        
        # Check if terms are in the same namespace (BP, MF, CC)
        if term1.namespace != term2.namespace:
            return 0.0
        
        # Get all parent nodes
        parents1 = term1.get_all_parents()
        parents2 = term2.get_all_parents()
        
        # Calculate intersection (shared parents)
        intersection = len(parents1 & parents2)
        
        # Get path lengths (depth in DAG)
        len1 = term1.depth
        len2 = term2.depth
        
        if len1 == 0 and len2 == 0:
            return 1.0 if go_term1 == go_term2 else 0.0
        
        max_len = max(len1, len2)
        if max_len == 0:
            return 0.0
        
        similarity = intersection / max_len
        return similarity
    
    def calculate_gene_pair_similarity(self,
                                       gene1: str,
                                       gene2: str,
                                       gene_to_go: Dict[str, List[str]]) -> float:
        """
        Calculate similarity between two genes based on their GO terms.
        
        Following the biological scaffold similarity definition:
            S_ij = (1 / (n_i * n_j)) * Σ Sim(GO_m, GO_k)
        
        Args:
            gene1: First gene symbol
            gene2: Second gene symbol
            gene_to_go: Dictionary mapping genes to GO terms
            
        Returns:
            Similarity score between 0 and 1
        """
        go_terms1 = gene_to_go.get(gene1, [])
        go_terms2 = gene_to_go.get(gene2, [])
        
        if not go_terms1 or not go_terms2:
            return 0.0
        
        n_i = len(go_terms1)
        n_j = len(go_terms2)
        
        total_similarity = 0.0
        non_zero_count = 0
        
        for go1 in go_terms1:
            for go2 in go_terms2:
                sim = self.calculate_go_term_similarity(go1, go2)
                if sim > 0:
                    total_similarity += sim
                    non_zero_count += 1
        
        if non_zero_count == 0:
            return 0.0
        
        # Average over non-zero similarities (as in biological scaffold)
        return total_similarity / non_zero_count
    
    def compute_similarity_matrix(self,
                                  gene_list: List[str],
                                  n_jobs: int = 4,
                                  use_cache: bool = True) -> pd.DataFrame:
        """
        Compute gene-gene similarity matrix.
        
        Args:
            gene_list: List of gene symbols
            n_jobs: Number of parallel jobs
            use_cache: Whether to use cached results
            
        Returns:
            DataFrame with gene similarity matrix (G x G)
        """
        n_genes = len(gene_list)
        logger.info(f"Computing similarity matrix for {n_genes} genes...")
        
        # Check cache
        if use_cache and self.cache_dir:
            cache_path = os.path.join(self.cache_dir, 'gene_similarity_matrix.pkl')
            if os.path.exists(cache_path):
                logger.info(f"Loading cached similarity matrix from {cache_path}")
                with open(cache_path, 'rb') as f:
                    cached_data = pickle.load(f)
                    if set(cached_data['genes']) == set(gene_list):
                        return cached_data['matrix']
        
        # Get GO terms for all genes
        logger.info("Fetching GO terms for genes...")
        gene_to_go = self._get_all_go_terms(gene_list)
        
        # Initialize similarity matrix
        similarity_matrix = np.zeros((n_genes, n_genes), dtype=np.float32)
        np.fill_diagonal(similarity_matrix, 1.0)  # Self-similarity = 1
        
        # Compute pairwise similarities
        gene_pairs = list(combinations(range(n_genes), 2))
        logger.info(f"Computing {len(gene_pairs)} gene pair similarities...")
        
        for i, j in tqdm(gene_pairs, desc="Computing similarities"):
            gene1, gene2 = gene_list[i], gene_list[j]
            sim = self.calculate_gene_pair_similarity(gene1, gene2, gene_to_go)
            similarity_matrix[i, j] = sim
            similarity_matrix[j, i] = sim  # Symmetric
        
        # Create DataFrame
        df = pd.DataFrame(similarity_matrix, index=gene_list, columns=gene_list)
        
        # Cache results
        if use_cache and self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_path = os.path.join(self.cache_dir, 'gene_similarity_matrix.pkl')
            with open(cache_path, 'wb') as f:
                pickle.dump({'genes': gene_list, 'matrix': df}, f)
            logger.info(f"Cached similarity matrix to {cache_path}")
        
        return df
    
    def _get_all_go_terms(self, gene_list: List[str]) -> Dict[str, List[str]]:
        """Get GO terms for all genes."""
        gene_to_go = {}
        
        # First get Ensembl IDs
        if not self.ensembl_mapping:
            self.get_ensembl_ids(gene_list)
        
        # Then get GO terms for each gene
        for gene in tqdm(gene_list, desc="Fetching GO terms"):
            ensembl_ids = self.ensembl_mapping.get(gene, [])
            all_go_terms = set()
            
            for ensembl_id in ensembl_ids:
                go_terms = self.get_go_terms(ensembl_id)
                all_go_terms.update(go_terms)
            
            gene_to_go[gene] = list(all_go_terms)
            
            # Rate limiting to avoid API throttling
            time.sleep(0.1)
        
        return gene_to_go
    
    def build_adjacency_matrix(self,
                               similarity_matrix,
                               threshold: float = None,
                               top_k: int = 10) -> torch.Tensor:
        """
        Build binary adjacency matrix from similarity matrix.
        
        Args:
            similarity_matrix: Gene similarity matrix (DataFrame, numpy array, or torch.Tensor)
            threshold: Similarity threshold (if provided, use thresholding)
            top_k: Number of top similar genes to connect (if threshold not provided)
            
        Returns:
            Binary adjacency matrix as torch.Tensor
        """
        # Handle different input types
        if isinstance(similarity_matrix, pd.DataFrame):
            n_genes = len(similarity_matrix)
            sim_values = similarity_matrix.values.copy()
        elif isinstance(similarity_matrix, torch.Tensor):
            n_genes = similarity_matrix.shape[0]
            sim_values = similarity_matrix.numpy().copy()
        elif isinstance(similarity_matrix, np.ndarray):
            n_genes = similarity_matrix.shape[0]
            sim_values = similarity_matrix.copy()
        else:
            raise TypeError(f"Unsupported type for similarity_matrix: {type(similarity_matrix)}")
        
        if threshold is not None:
            # Threshold-based adjacency
            adj_matrix = (sim_values > threshold).astype(np.float32)
        else:
            # Top-k based adjacency
            adj_matrix = np.zeros_like(sim_values, dtype=np.float32)
            
            for i in range(n_genes):
                # Get top-k similar genes (excluding self)
                similarities = sim_values[i].copy()
                similarities[i] = -np.inf  # Exclude self
                top_indices = np.argsort(similarities)[-top_k:]
                adj_matrix[i, top_indices] = 1.0
        
        # Make symmetric
        adj_matrix = np.maximum(adj_matrix, adj_matrix.T)
        
        # Add self-loops
        np.fill_diagonal(adj_matrix, 1.0)
        
        return torch.tensor(adj_matrix, dtype=torch.float32)
    
    def load_precomputed_matrix(self, path: str) -> pd.DataFrame:
        """
        Load precomputed similarity matrix from file.
        
        Args:
            path: Path to CSV or pickle file
            
        Returns:
            Similarity matrix as DataFrame
        """
        if path.endswith('.csv'):
            return pd.read_csv(path, index_col=0)
        elif path.endswith('.pkl') or path.endswith('.pickle'):
            with open(path, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, pd.DataFrame):
                    return data
                elif isinstance(data, dict) and 'matrix' in data:
                    return data['matrix']
                else:
                    raise ValueError("Invalid pickle format")
        else:
            raise ValueError(f"Unsupported file format: {path}")
    
    def save_similarity_matrix(self,
                               matrix: pd.DataFrame,
                               path: str) -> None:
        """
        Save similarity matrix to file.
        
        Args:
            matrix: Similarity matrix DataFrame
            path: Output path (CSV or pickle)
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if path.endswith('.csv'):
            matrix.to_csv(path)
        elif path.endswith('.pkl') or path.endswith('.pickle'):
            with open(path, 'wb') as f:
                pickle.dump(matrix, f)
        else:
            raise ValueError(f"Unsupported file format: {path}")
        
        logger.info(f"Saved similarity matrix to {path}")


def compute_simple_similarity(gene_list: List[str],
                              gene_embeddings: Dict[str, np.ndarray],
                              method: str = 'cosine') -> pd.DataFrame:
    """
    Compute gene similarity using Gene2Vec embeddings (simpler alternative).
    
    This is a faster alternative when GO-based similarity is not available.
    
    Args:
        gene_list: List of gene symbols
        gene_embeddings: Dictionary of gene embeddings
        method: Similarity method ('cosine' or 'euclidean')
        
    Returns:
        Similarity matrix as DataFrame
    """
    n_genes = len(gene_list)
    embeddings = []
    
    for gene in gene_list:
        if gene in gene_embeddings:
            embeddings.append(gene_embeddings[gene])
        else:
            # Use zero vector for missing genes
            dim = len(next(iter(gene_embeddings.values())))
            embeddings.append(np.zeros(dim))
    
    embeddings = np.array(embeddings)
    
    if method == 'cosine':
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        normalized = embeddings / norms
        similarity = np.dot(normalized, normalized.T)
    elif method == 'euclidean':
        from scipy.spatial.distance import cdist
        distances = cdist(embeddings, embeddings, metric='euclidean')
        similarity = 1 / (1 + distances)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return pd.DataFrame(similarity, index=gene_list, columns=gene_list)


if __name__ == '__main__':
    # Test the module
    import sys
    
    # Test with simple similarity
    print("Testing simple similarity computation...")
    
    test_genes = ['TP53', 'BRCA1', 'EGFR', 'MYC', 'KRAS']
    
    # Create dummy embeddings
    dummy_embeddings = {
        gene: np.random.randn(200).astype(np.float32)
        for gene in test_genes
    }
    
    sim_matrix = compute_simple_similarity(test_genes, dummy_embeddings)
    print(f"Similarity matrix shape: {sim_matrix.shape}")
    print(sim_matrix)
    
    # Test adjacency matrix building
    calculator = GeneSimilarityCalculator()
    adj = calculator.build_adjacency_matrix(sim_matrix, top_k=2)
    print(f"\nAdjacency matrix (top_k=2):")
    print(adj)