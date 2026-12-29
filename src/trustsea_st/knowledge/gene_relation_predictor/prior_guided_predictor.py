"""Biological-prior gene predictor used by TrustSEA-ST.

The module maps spot-level image evidence into gene expression through a
gene-relation scaffold. Gene embeddings are propagated on the scaffold and used
as a prediction matrix for the final expression layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SingleLayerGAT(nn.Module):
    """Single-layer graph attention network for the gene scaffold."""
    
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 num_heads: int = 1,
                 feat_drop: float = 0.5,
                 attn_drop: float = 0.0,
                 negative_slope: float = 0.2):
        """
        Initialize single-layer GAT.
        
        Args:
            input_dim: Input feature dimension (Gene2Vec: 200)
            output_dim: Output feature dimension (should match spot feature dim)
            num_heads: Number of attention heads
            feat_drop: Feature dropout rate
            attn_drop: Attention dropout rate
            negative_slope: LeakyReLU negative slope
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        
        # Linear transformation for features
        self.W = nn.Linear(input_dim, output_dim * num_heads, bias=False)
        
        # Attention parameters
        self.attn_l = nn.Parameter(torch.zeros(1, num_heads, output_dim))
        self.attn_r = nn.Parameter(torch.zeros(1, num_heads, output_dim))
        
        self.feat_drop = nn.Dropout(feat_drop)
        self.attn_drop = nn.Dropout(attn_drop)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.attn_l)
        nn.init.xavier_uniform_(self.attn_r)
    
    def forward(self,
                h: torch.Tensor,
                adj: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of single-layer GAT.
        
        Args:
            h: Node features [N, input_dim]
            adj: Adjacency matrix [N, N] (binary, with self-loops)
            
        Returns:
            Updated node features [N, output_dim]
        """
        N = h.size(0)
        
        # Apply feature dropout
        h = self.feat_drop(h)
        
        # Linear transformation
        Wh = self.W(h)  # [N, output_dim * num_heads]
        Wh = Wh.view(N, self.num_heads, self.output_dim)  # [N, num_heads, output_dim]
        
        # Compute attention scores
        # e_ij = LeakyReLU(a_l^T * Wh_i + a_r^T * Wh_j)
        el = (Wh * self.attn_l).sum(dim=-1)  # [N, num_heads]
        er = (Wh * self.attn_r).sum(dim=-1)  # [N, num_heads]
        
        # Broadcast to get attention matrix
        e = el.unsqueeze(2) + er.unsqueeze(1)  # [N, num_heads, N]
        e = self.leaky_relu(e)
        
        # Mask with adjacency matrix
        # adj: [N, N] -> [N, 1, N]
        adj_expanded = adj.unsqueeze(1)
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj_expanded > 0, e, zero_vec)
        
        # Softmax over neighbors
        attention = F.softmax(attention, dim=-1)  # [N, num_heads, N]
        attention = self.attn_drop(attention)
        
        # Apply attention to features
        # [N, num_heads, N] @ [N, num_heads, output_dim] -> [N, num_heads, output_dim]
        Wh_t = Wh.transpose(0, 1)  # [num_heads, N, output_dim]
        attention_t = attention.transpose(0, 1)  # [num_heads, N, N]
        h_prime = torch.bmm(attention_t, Wh_t)  # [num_heads, N, output_dim]
        h_prime = h_prime.transpose(0, 1)  # [N, num_heads, output_dim]
        
        # Average over heads.
        h_prime = h_prime.mean(dim=1)  # [N, output_dim]
        
        # Apply nonlinearity after scaffold propagation.
        h_prime = F.relu(h_prime)
        
        return h_prime


class BiologicalPriorGenePredictor(nn.Module):
    """Gene predictor constrained by the multi-source biological scaffold."""
    
    def __init__(self,
                 n_genes: int,
                 gene_embed_dim: int = 200,
                 spot_feature_dim: int = 1024,
                 num_heads: int = 1,
                 feat_drop: float = 0.5,
                 similarity_threshold: float = 0.75):
        """
        Initialize the biological-prior-guided gene predictor.
        
        Args:
            n_genes: Number of genes to predict
            gene_embed_dim: Dimension of gene embeddings (Gene2Vec: 200)
            spot_feature_dim: Dimension of spot features from image encoder
            num_heads: Number of attention heads
            feat_drop: Feature dropout rate
            similarity_threshold: Threshold for binary adjacency matrix
        """
        super().__init__()
        self.n_genes = n_genes
        self.gene_embed_dim = gene_embed_dim
        self.spot_feature_dim = spot_feature_dim
        self.similarity_threshold = similarity_threshold
        
        # Input: Gene2Vec embeddings; output: prediction weights.
        self.gat = SingleLayerGAT(
            input_dim=gene_embed_dim,
            output_dim=spot_feature_dim,
            num_heads=num_heads,
            feat_drop=feat_drop
        )
        
        # Learnable gene embeddings (fallback if Gene2Vec not available)
        self.learnable_gene_embed = nn.Parameter(
            torch.randn(n_genes, gene_embed_dim) * 0.02
        )
        
        # Gene adjacency matrix (will be set externally)
        self.register_buffer('gene_adj', torch.eye(n_genes))
        
        # Gene embeddings (will be set externally)
        self.register_buffer('gene_embeddings', torch.zeros(n_genes, gene_embed_dim))
        self.embeddings_initialized = False
    
    def set_biological_prior_graph(self,
                       similarity_matrix: torch.Tensor,
                       gene_embeddings: Optional[torch.Tensor] = None,
                       threshold: Optional[float] = None,
                       top_k: Optional[int] = None) -> None:
        """
        Set the gene graph from similarity matrix.
        
        Apply thresholding, optional row-wise top-k sparsification, and
        self-loops to obtain the scaffold adjacency.
        
        Args:
            similarity_matrix: Gene similarity matrix [n_genes, n_genes]
            gene_embeddings: Gene embeddings [n_genes, gene_embed_dim]
            threshold: Similarity threshold (default: self.similarity_threshold)
            top_k: Number of neighbors to keep per gene (default: None/0 = disabled)
        """
        if similarity_matrix.shape[0] != self.n_genes:
            raise ValueError(f"Similarity matrix size {similarity_matrix.shape[0]} "
                           f"doesn't match n_genes {self.n_genes}")
        
        if threshold is None:
            threshold = self.similarity_threshold
        
        # Convert to binary adjacency matrix.
        adj_matrix = (similarity_matrix > threshold).float()

        # Apply Top-K filtering if enabled
        if top_k is not None and top_k > 0:
            # For each gene, find indices of top_k most similar genes
            # We use the original similarity matrix for ranking
            val, idx = torch.topk(similarity_matrix, k=top_k, dim=1)
            
            # Create a mask for edges that are in the top-k
            topk_mask = torch.zeros_like(adj_matrix, dtype=torch.bool)
            topk_mask.scatter_(1, idx, True)
            
            # Intersect threshold mask with top-k mask
            adj_matrix = adj_matrix * topk_mask.float()
        
        # Add self-loops
        adj_matrix = adj_matrix + torch.eye(self.n_genes, device=similarity_matrix.device)
        adj_matrix = (adj_matrix > 0).float()  # Ensure binary
        
        self.gene_adj = adj_matrix
        
        if gene_embeddings is not None:
            if gene_embeddings.shape[0] != self.n_genes:
                raise ValueError(f"Gene embeddings size {gene_embeddings.shape[0]} "
                               f"doesn't match n_genes {self.n_genes}")
            self.gene_embeddings = gene_embeddings
            self.embeddings_initialized = True
        
        logger.info(f"Gene graph set: {self.n_genes} genes, "
                   f"threshold={threshold}, "
                   f"edges={adj_matrix.sum().item():.0f}")
    
    def get_updated_gene_embeddings(self) -> torch.Tensor:
        """
        Get updated gene embeddings after GAT propagation.
        
        This is the prediction matrix P in the paper.
        
        Returns:
            Updated gene embeddings P [n_genes, spot_feature_dim]
        """
        # Use Gene2Vec embeddings if available, otherwise learnable
        if self.embeddings_initialized:
            gene_features = self.gene_embeddings
        else:
            gene_features = self.learnable_gene_embed
        
        # Apply single-layer scaffold propagation.
        P = self.gat(gene_features, self.gene_adj)  # [n_genes, spot_feature_dim]
        
        return P
    
    def forward(self,
                spot_features: torch.Tensor,
                return_prediction_matrix: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass: predict gene expressions from spot features.
        
        The prediction is computed as H x P^T, where:
            - H (node_embeddings): spot features [batch_size, n_spots, spot_feature_dim]
            - P (updated_gene_embeddings): prediction matrix [n_genes, spot_feature_dim]
            - Ẑ (predicted_expression): predicted expressions [batch_size, n_spots, n_genes]
        
        Args:
            spot_features: Spot features from image encoder
                          [batch_size, n_spots, spot_feature_dim] or
                          [n_spots, spot_feature_dim]
            return_prediction_matrix: Whether to return P matrix
            
        Returns:
            Tuple of (predicted_expressions, prediction_matrix)
        """
        # Get updated gene embeddings (prediction matrix P)
        P = self.get_updated_gene_embeddings()  # [n_genes, spot_feature_dim]
        
        # Predict gene expression: H x P^T.
        if spot_features.dim() == 2:
            # [n_spots, spot_feature_dim] @ [spot_feature_dim, n_genes] -> [n_spots, n_genes]
            predictions = torch.mm(spot_features, P.T)
        elif spot_features.dim() == 3:
            # [batch_size, n_spots, spot_feature_dim] @ [spot_feature_dim, n_genes] -> [batch_size, n_spots, n_genes]
            predictions = torch.matmul(spot_features, P.T)
        else:
            raise ValueError(f"Unexpected spot_features shape: {spot_features.shape}")
        
        if return_prediction_matrix:
            return predictions, P
        else:
            return predictions, None


def compute_adjacency_reconstruction_loss(adj_matrix: torch.Tensor,
                                          embeddings: torch.Tensor) -> torch.Tensor:
    """
    Compute adjacency matrix reconstruction loss.
    
    Reconstruct spatial adjacency from spot embeddings using cosine similarity.
    
    Args:
        adj_matrix: Target adjacency matrix [N, N], values in [0, 1]
        embeddings: Node embeddings [N, D]
        
    Returns:
        Reconstruction loss (MSE)
    """
    # Normalize embeddings to unit vectors (crucial!)
    normalized_embeddings = F.normalize(embeddings, p=2, dim=-1)
    
    # Compute cosine similarity matrix
    cos_sim = torch.mm(normalized_embeddings, normalized_embeddings.t())  # [-1, 1]
    
    # Apply sigmoid to map to [0, 1] (like the paper)
    recon_adj = torch.sigmoid(cos_sim)
    
    # MSE loss
    loss = F.mse_loss(recon_adj, adj_matrix)
    
    return loss
