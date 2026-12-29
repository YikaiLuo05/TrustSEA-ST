"""
Gene2Vec Embedding Module

This module loads pre-trained Gene2Vec embeddings for genes.
Gene2Vec is a neural embedding method that represents genes as dense vectors
based on gene co-expression patterns.

Reference:
- Du, J., et al. "Gene2vec: distributed representation of genes based on 
  co-expression." BMC genomics 20.1 (2019): 7.
"""

import os
import logging
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class Gene2VecEmbedding:
    """
    Load and manage pre-trained Gene2Vec embeddings.
    
    Gene2Vec embeddings capture gene functional relationships based on
    co-expression patterns across large-scale gene expression datasets.
    
    Attributes:
        embedding_dim: Dimension of gene embeddings (default: 200)
        gene_embeddings: Dictionary mapping gene names to embedding vectors
    """
    
    def __init__(self, 
                 embedding_path: str,
                 embedding_dim: int = 200,
                 normalize: bool = True):
        """
        Initialize Gene2Vec embedding loader.
        
        Args:
            embedding_path: Path to Gene2Vec embedding file
                           (format: gene_name dim1 dim2 ... dimN)
            embedding_dim: Expected embedding dimension (default: 200)
            normalize: Whether to L2-normalize embeddings (default: True)
        """
        self.embedding_path = embedding_path
        self.embedding_dim = embedding_dim
        self.normalize = normalize
        self.gene_embeddings: Dict[str, np.ndarray] = {}
        self.gene2idx: Dict[str, int] = {}  # For compatibility
        
        self._load_embeddings()
        
        # Build gene2idx mapping
        self.gene2idx = {gene: idx for idx, gene in enumerate(self.gene_embeddings.keys())}
    
    @property
    def embed_dim(self) -> int:
        """Alias for embedding_dim for compatibility."""
        return self.embedding_dim
        
    def _load_embeddings(self) -> None:
        """Load embeddings from file."""
        if not os.path.exists(self.embedding_path):
            raise FileNotFoundError(
                f"Gene2Vec embedding file not found: {self.embedding_path}"
            )
        
        logger.info(f"Loading Gene2Vec embeddings from {self.embedding_path}")
        
        with open(self.embedding_path, 'r') as f:
            # Skip header line if present
            first_line = f.readline().strip()
            parts = first_line.split()
            
            # Check if first line is header (contains only 2 numbers: vocab_size, dim)
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                logger.info(f"Skipping header: {first_line}")
            else:
                # First line is data, parse it
                self._parse_embedding_line(first_line)
            
            # Parse remaining lines
            for line in f:
                self._parse_embedding_line(line.strip())
        
        logger.info(f"Loaded {len(self.gene_embeddings)} gene embeddings")
        
        # Validate embedding dimension
        if self.gene_embeddings:
            sample_dim = len(next(iter(self.gene_embeddings.values())))
            if sample_dim != self.embedding_dim:
                logger.warning(
                    f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                    f"got {sample_dim}. Updating embedding_dim."
                )
                self.embedding_dim = sample_dim
    
    def _parse_embedding_line(self, line: str) -> None:
        """Parse a single line of embedding file."""
        if not line:
            return
            
        parts = line.split()
        if len(parts) < 2:
            return
            
        gene_name = parts[0]
        try:
            embedding = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            
            if self.normalize:
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                    
            self.gene_embeddings[gene_name] = embedding
        except ValueError as e:
            logger.warning(f"Failed to parse embedding for gene {gene_name}: {e}")
    
    def get_embedding(self, gene_name: str) -> Optional[np.ndarray]:
        """
        Get embedding for a single gene.
        
        Args:
            gene_name: Gene symbol/name
            
        Returns:
            Embedding vector or None if gene not found
        """
        return self.gene_embeddings.get(gene_name)
    
    def get_embeddings(self, 
                       gene_list: List[str],
                       handle_missing: str = 'zero') -> Tuple[torch.Tensor, List[str]]:
        """
        Get embeddings for a list of genes.
        
        Args:
            gene_list: List of gene names
            handle_missing: How to handle missing genes:
                - 'zero': Use zero vector
                - 'random': Use random vector
                - 'skip': Skip missing genes (returns smaller tensor)
                
        Returns:
            embeddings: Tensor of shape (num_genes, embedding_dim)
            missing_genes: List of genes not found in embeddings
        """
        embeddings = []
        missing_genes = []
        
        for gene in gene_list:
            emb = self.gene_embeddings.get(gene)
            
            if emb is not None:
                embeddings.append(emb)
            else:
                missing_genes.append(gene)
                
                if handle_missing == 'zero':
                    embeddings.append(np.zeros(self.embedding_dim, dtype=np.float32))
                elif handle_missing == 'random':
                    random_emb = np.random.randn(self.embedding_dim).astype(np.float32)
                    if self.normalize:
                        random_emb = random_emb / np.linalg.norm(random_emb)
                    embeddings.append(random_emb)
                elif handle_missing == 'skip':
                    continue
                else:
                    raise ValueError(f"Unknown handle_missing option: {handle_missing}")
        
        if missing_genes:
            logger.warning(
                f"{len(missing_genes)} genes not found in Gene2Vec embeddings: "
                f"{missing_genes[:10]}{'...' if len(missing_genes) > 10 else ''}"
            )
        
        embeddings_tensor = torch.tensor(np.stack(embeddings), dtype=torch.float32)
        return embeddings_tensor, missing_genes
    
    def get_available_genes(self) -> List[str]:
        """Get list of all genes with embeddings."""
        return list(self.gene_embeddings.keys())
    
    def filter_genes(self, gene_list: List[str]) -> List[str]:
        """
        Filter gene list to only include genes with embeddings.
        
        Args:
            gene_list: List of gene names
            
        Returns:
            Filtered list containing only genes with embeddings
        """
        return [g for g in gene_list if g in self.gene_embeddings]
    
    def get_missing_genes(self, gene_list: List[str]) -> List[str]:
        """
        Get list of genes that don't have embeddings.
        
        Args:
            gene_list: List of gene names
            
        Returns:
            List of genes not found in embeddings
        """
        return [g for g in gene_list if g not in self.gene_embeddings]
    
    def __len__(self) -> int:
        """Return number of genes with embeddings."""
        return len(self.gene_embeddings)
    
    def __contains__(self, gene_name: str) -> bool:
        """Check if gene has embedding."""
        return gene_name in self.gene_embeddings


def load_gene_embeddings(file_path: str) -> Dict[str, List[float]]:
    """
    Simple function to load gene embeddings (compatible with biological scaffold).
    
    Args:
        file_path: Path to Gene2Vec file
        
    Returns:
        Dictionary mapping gene names to embedding lists
    """
    gene_dict = {}
    with open(file_path, 'r') as file:
        first_line = file.readline().strip()
        parts = first_line.split()
        
        # Check if header
        if not (len(parts) == 2 and parts[0].isdigit()):
            # First line is data
            gene_name = parts[0]
            embedding = [float(x) for x in parts[1:]]
            gene_dict[gene_name] = embedding
        
        for line in file:
            elements = line.strip().split()
            if len(elements) > 1:
                gene_name = elements[0]
                embedding = [float(x) for x in elements[1:]]
                gene_dict[gene_name] = embedding
                
    return gene_dict


if __name__ == '__main__':
    # Test the module
    import sys
    
    # Default path
    default_path = 'data/gene_relation_predictor/gene2vec_dim_200_iter_9_w2v.txt'
    
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = default_path
    
    if os.path.exists(path):
        print(f"Loading embeddings from {path}")
        embedder = Gene2VecEmbedding(path)
        print(f"Loaded {len(embedder)} gene embeddings")
        print(f"Embedding dimension: {embedder.embedding_dim}")
        
        # Test with some genes
        test_genes = ['TP53', 'BRCA1', 'EGFR', 'UNKNOWN_GENE']
        embeddings, missing = embedder.get_embeddings(test_genes)
        print(f"\nTest genes: {test_genes}")
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Missing genes: {missing}")
    else:
        print(f"File not found: {path}")
        print("Please provide a valid Gene2Vec embedding file path")