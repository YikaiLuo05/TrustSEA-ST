"""Core neural implementation for TrustSEA-ST."""

from pathlib import Path
import sys

_PKG_ROOT = Path(__file__).resolve().parents[1]
_COMPAT_DIR = _PKG_ROOT / "_compat"
_KNOWLEDGE_DIR = _PKG_ROOT / "knowledge"
for _path in (_COMPAT_DIR, _KNOWLEDGE_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import anndata as ann
import pytorch_lightning as pl
from gcn import *
from NB_module import *
from transformer import *
from scipy.stats import pearsonr
from typing import Optional, Tuple, Dict, List
import logging

# Import biological-prior scaffold predictor modules
from gene_relation_predictor.prior_guided_predictor import (
    BiologicalPriorGenePredictor,
    compute_adjacency_reconstruction_loss,
)
from pathdino_encoder import get_pathdino_encoder

logger = logging.getLogger(__name__)


class convmixer_block(nn.Module):
    """ConvMixer block for local feature extraction."""
    def __init__(self, dim, kernel_size):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size, groups=dim, padding="same"),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.GELU(),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        x = self.dw(x) + x
        x = self.pw(x)
        return x


class mixer_transformer(nn.Module):
    """Mixer-Transformer architecture combining ConvMixer, Transformer, and GNN."""
    def __init__(self, channel=32, kernel_size=5, dim=1024,
                 depth1=2, depth2=8, depth3=4,
                 heads=8, dim_head=64, mlp_dim=1024, dropout=0.,
                 policy='mean', gcn=True):
        super().__init__()
        self.layer1 = nn.Sequential(
            *[convmixer_block(channel, kernel_size) for i in range(depth1)],
        )
        self.layer2 = nn.Sequential(
            *[attn_block(dim, heads, dim_head, mlp_dim, dropout) for i in range(depth2)]
        )
        self.layer3 = nn.ModuleList([gs_block(dim, dim, policy, gcn) for i in range(depth3)])
        self.jknet = nn.Sequential(
            nn.LSTM(dim, dim, 2),
            SelectItem(0),
        )
        self.down = nn.Sequential(
            nn.Conv2d(channel, channel // 8, 1, 1),
            nn.Flatten(),
        )

    def forward(self, x, ct, adj):
        x = self.down(self.layer1(x))
        g = x.unsqueeze(0)
        g = self.layer2(g + ct).squeeze(0)

        jk = []
        for layer in self.layer3:
            g = layer(g, adj)
            jk.append(g.unsqueeze(0))
        g = torch.cat(jk, 0)
        g = self.jknet(g).mean(0)
        return g


class ViT(nn.Module):
    """Vision Transformer with ConvMixer and GNN."""
    def __init__(self, channel=32, kernel_size=5, dim=1024,
                 depth1=2, depth2=8, depth3=4,
                 heads=8, mlp_dim=1024, dim_head=64, dropout=0.,
                 policy='mean', gcn=True):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.transformer = mixer_transformer(
            channel, kernel_size, dim,
            depth1, depth2, depth3,
            heads, dim_head, mlp_dim, dropout,
            policy, gcn,
        )

    def forward(self, x, ct, adj):
        x = self.dropout(x)
        x = self.transformer(x, ct, adj)
        return x


class PrecomputedEvidenceFeatureProjector(nn.Module):
    """Project pre-extracted neighbor/global pathology embeddings to model dimension."""

    def __init__(
        self,
        input_dim: int,
        dim: int,
        neighbor_grid: int = 5,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.dim = int(dim)
        self.neighbor_grid = int(neighbor_grid)
        self.expected_tokens = self.neighbor_grid * self.neighbor_grid
        self.neighbor_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.dim, self.dim),
        )
        self.global_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.dim, self.dim),
        )
        self.norm_neighbor = nn.LayerNorm(self.dim)
        self.norm_global = nn.LayerNorm(self.dim)
        self.token_pos = nn.Parameter(torch.zeros(1, self.expected_tokens, self.dim))

    def forward(
        self,
        neighbor_embeddings: torch.Tensor,
        global_embeddings: torch.Tensor,
        neighbor_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if neighbor_embeddings.ndim == 4 and neighbor_embeddings.shape[0] == 1:
            neighbor_embeddings = neighbor_embeddings.squeeze(0)
        if global_embeddings.ndim == 3 and global_embeddings.shape[0] == 1:
            global_embeddings = global_embeddings.squeeze(0)
        if neighbor_mask is not None and neighbor_mask.ndim == 3 and neighbor_mask.shape[0] == 1:
            neighbor_mask = neighbor_mask.squeeze(0)

        if neighbor_embeddings.ndim != 3:
            raise ValueError(
                "precomputed neighbor embeddings expect [N,K,D], "
                f"got {tuple(neighbor_embeddings.shape)}"
            )
        if global_embeddings.ndim != 2:
            raise ValueError(
                "precomputed global embeddings expect [N,D], "
                f"got {tuple(global_embeddings.shape)}"
            )
        if neighbor_embeddings.shape[0] != global_embeddings.shape[0]:
            raise ValueError(
                "precomputed neighbor/global spot count mismatch: "
                f"{neighbor_embeddings.shape[0]} vs {global_embeddings.shape[0]}"
            )
        if self.token_pos is not None and neighbor_embeddings.shape[1] != self.expected_tokens:
            raise ValueError(
                f"Light-EvidenceResidualCorrection v2 expects {self.expected_tokens} precomputed neighbor tokens "
                f"from grid={self.neighbor_grid}, got K={neighbor_embeddings.shape[1]}."
            )

        tokens = self.neighbor_proj(neighbor_embeddings)
        if self.token_pos is not None:
            tokens = tokens + self.token_pos[:, :tokens.shape[1], :]
        tokens = self.norm_neighbor(tokens)

        if neighbor_mask is None:
            pooled = tokens.mean(dim=1)
        else:
            mask = neighbor_mask.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
            pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        global_features = self.norm_global(self.global_proj(global_embeddings))
        return pooled, tokens, global_features


class EvidenceResidualCorrectionHead(nn.Module):
    """Allocate spatial evidence and produce residual expression correction."""

    def __init__(
        self,
        dim: int,
        n_genes: int,
        heads: int = 8,
        depth: int = 2,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        depth = max(int(depth), 1)
        heads = max(int(heads), 1)
        if dim % heads != 0:
            heads = 1

        hidden_dim = int(dim * mlp_ratio)
        self.target_layers = nn.ModuleList()
        self.neighbor_layers = nn.ModuleList()
        for _ in range(depth):
            self.target_layers.append(nn.ModuleDict({
                "q_norm": nn.LayerNorm(dim),
                "kv_norm": nn.LayerNorm(dim),
                "attn": nn.MultiheadAttention(
                    embed_dim=dim,
                    num_heads=heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                "ffn": nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, dim),
                    nn.Dropout(dropout),
                ),
            }))
            self.neighbor_layers.append(nn.ModuleDict({
                "q_norm": nn.LayerNorm(dim),
                "kv_norm": nn.LayerNorm(dim),
                "attn": nn.MultiheadAttention(
                    embed_dim=dim,
                    num_heads=heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                "ffn": nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, dim),
                    nn.Dropout(dropout),
                ),
            }))
        self.out_norm = nn.LayerNorm(dim)
        self.pred_head = nn.Linear(dim, n_genes)

    def forward(
        self,
        target_features: torch.Tensor,
        neighbor_tokens: torch.Tensor,
        neighbor_features: torch.Tensor,
        global_features: torch.Tensor,
        neighbor_mask: Optional[torch.Tensor] = None,
        target_tokens: Optional[torch.Tensor] = None,
        use_target_branch: bool = True,
        use_neighbor_branch: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not use_target_branch and not use_neighbor_branch:
            raise ValueError("At least one evidence-residual branch must remain enabled")
        if target_tokens is not None:
            if target_tokens.ndim == 4 and target_tokens.shape[0] == 1:
                target_tokens = target_tokens.squeeze(0)
            elif target_tokens.ndim == 4:
                target_tokens = target_tokens.reshape(-1, target_tokens.shape[-2], target_tokens.shape[-1])
            elif target_tokens.ndim == 2:
                target_tokens = target_tokens.unsqueeze(1)
            if target_tokens.ndim != 3:
                raise ValueError(
                    f"target_tokens expects [N,T,D] or [B,N,T,D], got {tuple(target_tokens.shape)}"
                )

        query_target = global_features.unsqueeze(1)
        query_neighbor = global_features.unsqueeze(1)
        target_kv = target_tokens if target_tokens is not None else target_features.unsqueeze(1)
        if target_tokens is not None:
            query_target = query_target + target_tokens.mean(dim=1, keepdim=True)

        key_padding_mask = None
        if neighbor_mask is not None:
            if neighbor_mask.ndim == 3:
                neighbor_mask = neighbor_mask.reshape(-1, neighbor_mask.shape[-1])
            elif neighbor_mask.ndim != 2:
                raise ValueError(f"neighbor_mask expects [N,K] or [B,N,K], got {tuple(neighbor_mask.shape)}")
            key_padding_mask = ~neighbor_mask.to(device=neighbor_tokens.device).bool()

        for layer_t, layer_n in zip(self.target_layers, self.neighbor_layers):
            if use_target_branch:
                q_t = layer_t["q_norm"](query_target)
                kv_t = layer_t["kv_norm"](target_kv)
                attn_t, _ = layer_t["attn"](q_t, kv_t, kv_t, need_weights=False)
                query_target = query_target + attn_t
                query_target = query_target + layer_t["ffn"](query_target)

            if use_neighbor_branch:
                q_n = layer_n["q_norm"](query_neighbor)
                kv_n = layer_n["kv_norm"](neighbor_tokens)
                attn_n, _ = layer_n["attn"](
                    q_n,
                    kv_n,
                    kv_n,
                    key_padding_mask=key_padding_mask,
                    need_weights=False,
                )
                query_neighbor = query_neighbor + attn_n
                query_neighbor = query_neighbor + layer_n["ffn"](query_neighbor)

        if use_target_branch and use_neighbor_branch:
            fusion_query = query_target + query_neighbor
        elif use_target_branch:
            fusion_query = query_target
        else:
            fusion_query = query_neighbor
        fusion_feature = self.out_norm(fusion_query.squeeze(1))
        pred = self.pred_head(fusion_feature)
        return pred, fusion_feature


class TrustSEACore(pl.LightningModule):
    """
    TrustSEA-ST core model with multi-source biological prior scaffold integration.
    
    This model combines spatial evidence allocation with a multi-source
    biological prior scaffold for gene-relation-aware expression prediction.
    """
    
    def __init__(self,
                 learning_rate: float = 1e-5,
                 fig_size: int = 112,
                 dropout: float = 0.2,
                 n_pos: int = 128,
                 kernel_size: int = 5,
                 patch_size: int = 7,
                 n_genes: int = 785,
                 depth1: int = 2,
                 depth2: int = 8,
                 depth3: int = 4,
                 heads: int = 16,
                 channel: int = 32,
                 zinb: float = 0,
                 policy: str = 'mean',
                 # Biological prior scaffold parameters
                 biological_prior_similarity_threshold: float = 0.75,
                 gene_embed_dim: int = 200,
                 gene_list: Optional[List[str]] = None,
                 # TrustSEA-ST objective weights.
                 expression_loss_weight: float = 10.0,
                 adj_loss_weight: float = 1.0,

                 # Direct PCC optimization (differentiable Pearson correlation loss)
                 pcc_loss_weight: float = 0.0,

                 pcc_gene_var_eps: float = 1e-6,

                 relative_ranking_loss_weight: float = 1.0,
                 prior_fusion_alpha: float = 0.531,
                 pathdino_weights_path: str = 'checkpoints/PathDino512.pth',
                 pathdino_code_path: Optional[str] = None,
                 pathdino_image_size: int = 512,
                 # Spatial evidence allocation and residual correction
                 evidence_neighbor_grid: int = 5,
                 evidence_auxiliary_loss_weight: float = 0.2,
                 evidence_correction_depth: int = 2,
                 evidence_residual_strength: float = 0.2,
                 evidence_neighbor_encode_chunk_size: int = 256,
                 backbone_encode_chunk_size: int = 32,
                 evidence_precomputed_features: dict = None,
                 evidence_precomputed_dim: int = 512,
                 ):
        super().__init__()
        
        # Calculate feature dimension
        dim = (fig_size // patch_size) ** 2 * channel // 8
        self.learning_rate = learning_rate
        self.dim = dim
        
        self.zinb = zinb
        
        # Biological prior scaffold parameters
        self.biological_prior_similarity_threshold = biological_prior_similarity_threshold
        self.gene_list = gene_list
        self.expression_loss_weight = expression_loss_weight
        self.adj_loss_weight = adj_loss_weight
        
        # PCC loss (maximize Pearson correlation)
        self.pcc_loss_weight = float(pcc_loss_weight)
        self.pcc_gene_var_eps = float(pcc_gene_var_eps)

        self.relative_ranking_loss_weight = float(relative_ranking_loss_weight)
        self.prior_fusion_alpha = float(prior_fusion_alpha)
        if not 0.0 <= self.prior_fusion_alpha <= 1.0:
            raise ValueError(f"prior_fusion_alpha must be in [0, 1], got {self.prior_fusion_alpha}")

        # Spatial evidence residual correction
        self.evidence_neighbor_grid = int(evidence_neighbor_grid)
        self.evidence_auxiliary_loss_weight = float(evidence_auxiliary_loss_weight)
        self.evidence_correction_depth = int(evidence_correction_depth)
        self.evidence_residual_strength = float(evidence_residual_strength)
        self.evidence_neighbor_encode_chunk_size = max(int(evidence_neighbor_encode_chunk_size), 1)
        self.backbone_encode_chunk_size = max(int(backbone_encode_chunk_size), 1)
        self.evidence_precomputed_features = evidence_precomputed_features
        self.evidence_precomputed_dim = int(evidence_precomputed_dim)
        self._last_evidence_outputs = None

        self.backbone = "pathdino"
        self.pathdino_weights_path = pathdino_weights_path
        self.pathdino_code_path = pathdino_code_path
        self.pathdino_image_size = int(pathdino_image_size)
        self.pathdino_encoder = get_pathdino_encoder(
            weights_path=pathdino_weights_path,
            code_path=pathdino_code_path,
            image_size=self.pathdino_image_size,
            trainable=False,
        )
        self.pathdino_proj = nn.Linear(self.pathdino_encoder.get_output_dim(), dim)
        self.patch_embedding = None
        logger.info(
            "Using PathDINO backbone: weights=%s, image_size=%d, trainable=False",
            pathdino_weights_path,
            self.pathdino_image_size,
        )
        
        self.x_embed = nn.Embedding(n_pos, dim)
        self.y_embed = nn.Embedding(n_pos, dim)
        
        # Vision Transformer / GCN for spot-level spatial relationship modeling.
        self.vit = ViT(
            channel=channel, kernel_size=kernel_size, heads=heads,
            dim=dim, depth1=depth1, depth2=depth2, depth3=depth3,
            mlp_dim=dim, dropout=dropout, policy=policy, gcn=True,
        )
        
        self.channel = channel
        self.patch_size = patch_size
        self.n_genes = n_genes
        
        # ZINB distribution heads.
        if self.zinb > 0:
            self.mean = nn.Sequential(nn.Linear(dim, n_genes), MeanAct())
            self.disp = nn.Sequential(nn.Linear(dim, n_genes), DispAct())
            self.pi = nn.Sequential(nn.Linear(dim, n_genes), nn.Sigmoid())
        
        # Gene prediction head
        self.gene_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, n_genes),
        )

        self.evidence_precomputed_projector = PrecomputedEvidenceFeatureProjector(
            input_dim=self.evidence_precomputed_dim,
            dim=dim,
            neighbor_grid=self.evidence_neighbor_grid,
            dropout=dropout,
        )
        self.evidence_target_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_genes))
        self.evidence_neighbor_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_genes))
        self.evidence_global_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_genes))
        self.evidence_residual_head = EvidenceResidualCorrectionHead(
            dim=dim,
            n_genes=n_genes,
            heads=heads,
            depth=self.evidence_correction_depth,
            dropout=dropout,
        )
        logger.info(
            "Spatial evidence allocation enabled: source=PathDINO, residual_correction=True, grid=%s",
            self.evidence_neighbor_grid,
        )
        
        # Biological prior scaffold modules.
        self.gene_relation_predictor = None
        self.gene_embeddings = None
        self.gene_similarity_matrix = None
        self.gene_adj = None

        self._init_gene_relation_predictor_v2(
            n_genes=n_genes,
            gene_embed_dim=gene_embed_dim,
            spot_feature_dim=dim,
            similarity_threshold=biological_prior_similarity_threshold,
            gene_list=gene_list,
        )

    @staticmethod
    def _pearson_corr_mean_per_gene(
        pred: torch.Tensor,
        target: torch.Tensor,
        eps: float = 1e-6,
        gene_var_eps: float = 0.0,
    ) -> torch.Tensor:
        """Mean Pearson correlation across genes (columns), computed across spots (rows).

        pred/target: [N, G]
        returns: scalar mean corr (higher is better).

        Notes:
        - When gene_var_eps>0, genes with near-zero variance in target are masked
          out of the average (helps avoid noisy/undefined correlations).
        """
        if pred.ndim != 2 or target.ndim != 2:
            raise ValueError(f"pearson expects 2D tensors [N,G], got pred={tuple(pred.shape)}, target={tuple(target.shape)}")
        if pred.shape != target.shape:
            raise ValueError(f"pearson shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")
        if pred.shape[0] < 2:
            # correlation undefined with <2 samples; return 0 so loss has no effect
            return torch.tensor(0.0, device=pred.device)

        pred = pred.float()
        target = target.float()

        pred_mean = pred.mean(dim=0, keepdim=True)
        target_mean = target.mean(dim=0, keepdim=True)
        pred_centered = pred - pred_mean
        target_centered = target - target_mean

        # CRITICAL FIX: Use sum instead of mean for correct Pearson correlation
        # Formula: r = Σ(x-x̄)(y-ȳ) / √[Σ(x-x̄)² · Σ(y-ȳ)²]
        cov = (pred_centered * target_centered).sum(dim=0)
        pred_var = (pred_centered ** 2).sum(dim=0)
        target_var = (target_centered ** 2).sum(dim=0)
        denom = torch.sqrt(pred_var + eps) * torch.sqrt(target_var + eps)
        corr = cov / (denom + eps)
        corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        if gene_var_eps and gene_var_eps > 0:
            valid = target_var > float(gene_var_eps)
            if valid.any():
                return corr[valid].mean()
            return torch.tensor(0.0, device=pred.device)
        return corr.mean()

    def _compute_relative_expression_ranking_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Listwise relative-expression ranking loss used in the paper.

        The loss compares spot orderings independently for each gene and then
        averages over genes, matching the gene-wise correlation evaluation.
        """
        eps = 1e-8
        if pred.ndim != 2 or target.ndim != 2:
            raise ValueError(f"relative ranking expects 2D tensors [N,G], got pred={tuple(pred.shape)}, target={tuple(target.shape)}")
        if pred.shape != target.shape:
            raise ValueError(f"relative ranking shape mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}")
        if pred.shape[0] < 2:
            return torch.tensor(0.0, device=pred.device)

        scores = pred / 2.0
        log_probs = F.log_softmax(scores, dim=0)
        weights = torch.exp(torch.clamp(target, min=-10, max=10))

        denom_gene = weights.sum(dim=0, keepdim=True).clamp_min(eps)
        target_distribution = weights / denom_gene
        loss_per_gene = -(target_distribution * log_probs).sum(dim=0)
        valid = denom_gene.squeeze(0) > eps
        if valid.any():
            return loss_per_gene[valid].mean()
        return torch.tensor(0.0, device=pred.device)
    
    def _init_gene_relation_predictor_v2(self,
                          n_genes: int,
                          gene_embed_dim: int,
                          spot_feature_dim: int,
                          similarity_threshold: float,
                          gene_list: Optional[List[str]]) -> None:
        """Initialize the fixed biological-prior gene predictor used by TrustSEA-ST."""
        logger.info("Initializing biological-prior gene predictor...")

        self.gene_relation_predictor = BiologicalPriorGenePredictor(
            n_genes=n_genes,
            gene_embed_dim=gene_embed_dim,
            spot_feature_dim=spot_feature_dim,
            num_heads=1,
            feat_drop=0.5,
            similarity_threshold=similarity_threshold,
        )

        logger.info("Biological prior scaffold modules initialized successfully")
    
    def set_biological_prior_graph(self,
                       similarity_matrix: torch.Tensor,
                       gene_embeddings: Optional[torch.Tensor] = None,
                       top_k: Optional[int] = None) -> None:
        """
        Set gene graph for biological-prior-guided prediction.
        
        Args:
            similarity_matrix: Gene similarity matrix [n_genes, n_genes]
            gene_embeddings: Gene embeddings [n_genes, embed_dim]
            top_k: Keep only top-k neighbors (optional)
        """
        self.gene_similarity_matrix = similarity_matrix
        if gene_embeddings is not None:
            self.gene_embeddings = gene_embeddings
        
        # Store top_k to be used in on_fit_start
        self.prior_top_k = top_k
        
        if self.gene_relation_predictor is not None:
            self.gene_relation_predictor.set_biological_prior_graph(
                similarity_matrix, 
                gene_embeddings,
                threshold=self.biological_prior_similarity_threshold,
                top_k=top_k
            )

    def _get_precomputed_evidence_features(self, sample_id: str, split: str) -> Optional[dict]:
        if self.evidence_precomputed_features is None:
            raise ValueError("PathDINO evidence features are required for TrustSEA-ST.")
        if sample_id is None:
            raise ValueError("sample_id is required when using precomputed evidence features.")
        split_features = self.evidence_precomputed_features.get(split)
        if split_features is None or sample_id not in split_features:
            available = sorted((split_features or {}).keys())
            raise ValueError(
                f"Precomputed evidence features not found for {split}/{sample_id}. "
                f"Available sample_ids: {available}"
            )
        return split_features[sample_id]

    def _encode_pathdino_patches_chunked(self, patches_flat: torch.Tensor) -> torch.Tensor:
        """Encode target image patches through PathDino in chunks."""
        chunk_size = max(int(getattr(self, 'backbone_encode_chunk_size', 32)), 1)
        features = []
        self.pathdino_encoder.eval()
        for start in range(0, patches_flat.shape[0], chunk_size):
            chunk = patches_flat[start:start + chunk_size]
            with torch.no_grad():
                feat = self.pathdino_encoder(chunk)
            features.append(feat)
        return torch.cat(features, dim=0)

    def forward(self, patches, centers, adj, sample_id=None,
                neighbor_patches=None, neighbor_mask=None, evidence_precomputed=None,
                evidence_ablation_mode=None):
        """
        Forward pass.
        
        Args:
            patches: Image patches [B, N, C, H, W]
            centers: Spot centers [B, N, 2]
            adj: Spot adjacency matrix [N, N]
            Returns:
            Tuple of (predictions, extra_outputs, hidden_features)
        """
        B, N, C, H, W = patches.shape
        h_target_tokens = None

        patches_flat = patches.reshape(B * N, C, H, W)
        pathdino_feat = self._encode_pathdino_patches_chunked(patches_flat)
        h_pathdino = self.pathdino_proj(pathdino_feat)

        centers_x = self.x_embed(centers[:, :, 0])
        centers_y = self.y_embed(centers[:, :, 1])
        ct = centers_x + centers_y

        g = h_pathdino.unsqueeze(0)
        g = self.vit.transformer.layer2(g + ct).squeeze(0)

        jk = []
        for layer in self.vit.transformer.layer3:
            g = layer(g, adj)
            jk.append(g.unsqueeze(0))
        g = torch.cat(jk, 0)
        h = self.vit.transformer.jknet(g).mean(0)

        h_target = h
        self._last_evidence_outputs = None

        if evidence_precomputed is None:
            split = 'train' if self.training else 'test'
            evidence_precomputed = self._get_precomputed_evidence_features(sample_id, split)
        pre_neighbor = evidence_precomputed['neighbor'].to(device=h_target.device, dtype=h_target.dtype)
        pre_global = evidence_precomputed['global'].to(device=h_target.device, dtype=h_target.dtype)
        neighbor_mask = evidence_precomputed.get('mask', neighbor_mask)
        if neighbor_mask is not None:
            neighbor_mask = neighbor_mask.to(device=h_target.device)
        h_neighbor, h_neighbor_tokens, h_global = self.evidence_precomputed_projector(
            pre_neighbor,
            pre_global,
            neighbor_mask,
        )
        valid_ablation_modes = {
            None,
            "full",
            "evidence_residual_removed",
            "target_residual_branch_removed",
            "neighbor_residual_branch_removed",
            "center_query_removed",
            "regional_query_removed",
        }
        if evidence_ablation_mode not in valid_ablation_modes:
            raise ValueError(
                f"Unknown evidence_ablation_mode={evidence_ablation_mode!r}; "
                f"expected one of {sorted(m for m in valid_ablation_modes if m is not None)}"
            )
        residual_global = (
            torch.zeros_like(h_global)
            if evidence_ablation_mode in {"center_query_removed", "regional_query_removed"}
            else h_global
        )
        if evidence_ablation_mode == "evidence_residual_removed":
            x_residual = torch.zeros(
                h_target.shape[0], self.n_genes,
                device=h_target.device, dtype=h_target.dtype,
            )
            h_residual = torch.zeros_like(h_target)
        else:
            x_residual, h_residual = self.evidence_residual_head(
                h_target,
                h_neighbor_tokens,
                h_neighbor,
                residual_global,
                neighbor_mask,
                target_tokens=h_target_tokens,
                use_target_branch=(evidence_ablation_mode != "target_residual_branch_removed"),
                use_neighbor_branch=(evidence_ablation_mode != "neighbor_residual_branch_removed"),
            )
        h = h_target

        # Gene prediction
        x_base = self.gene_head(h_target)
        x_linear = x_base + self.evidence_residual_strength * x_residual
        x_prior, _ = self.gene_relation_predictor(h)
        # Preserve both evidence-corrected image output and prior-guided
        # output.  The previous supplemental snapshot replaced x_linear with
        # x_prior, so its evidence residual never reached the reported output.
        # The historical paper configuration used weighted fusion with
        # alpha=0.531; make that behavior explicit and auditable.
        x = ((1.0 - self.prior_fusion_alpha) * x_linear
             + self.prior_fusion_alpha * x_prior)
        self._last_evidence_outputs = {
            'pred_image': x_base,
            'pred_evidence_corrected': x_linear,
            'pred_residual': x_residual,
            'pred_prior': x_prior,
            'pred_target': self.evidence_target_head(h_target),
            'pred_neighbor': self.evidence_neighbor_head(h_neighbor),
            'pred_global': self.evidence_global_head(h_global),
        }
        
        # ZINB distribution parameters
        extra = None
        if self.zinb > 0:
            m = self.mean(h)
            d = self.disp(h)
            p = self.pi(h)
            extra = (m, d, p)
        
        return x, extra, h

    def _extract_evidence_neighbors_from_batch(self, batch):
        """Datasets append neighbor_patches and neighbor_mask immediately before sample_id."""
        if (
            len(batch) >= 4
            and torch.is_tensor(batch[-3])
            and torch.is_tensor(batch[-2])
            and batch[-3].dim() == 6
            and batch[-2].dim() == 3
        ):
            return batch[-3], batch[-2]
        return None, None
    
    def training_step(self, batch, batch_idx):
        """Training step for the fixed TrustSEA-ST objective."""
        # DataLoader collates strings into a list; batch_size is fixed to 1.
        sample_id = batch[-1]
        if isinstance(sample_id, (list, tuple)):
            sample_id = sample_id[0]
        neighbor_patches, neighbor_mask = self._extract_evidence_neighbors_from_batch(batch)
        evidence_precomputed = self._get_precomputed_evidence_features(sample_id, 'train')
        
        patch, center, exp, adj, oris, sfs, centers = batch[:7]
        adj = adj.squeeze(0)
        exp = exp.squeeze(0)
        
        outputs = self(
            patch,
            center,
            adj,
            sample_id=sample_id,
            neighbor_patches=neighbor_patches,
            neighbor_mask=neighbor_mask,
            evidence_precomputed=evidence_precomputed,
        )
        pred, extra, h = outputs[:3]
        
        # Expression loss (MSE) - weighted by expression_loss_weight
        expression_loss = F.mse_loss(pred, exp)
        self.log('expression_loss', expression_loss, on_epoch=True, prog_bar=False, logger=True)

        # PCC loss (maximize mean per-gene Pearson correlation)
        pcc_loss = torch.tensor(0.0, device=self.device)
        if self.pcc_loss_weight > 0:
            pcc = self._pearson_corr_mean_per_gene(
                pred,
                exp,
                gene_var_eps=self.pcc_gene_var_eps,
            )
            pcc_loss = -pcc
            self.log('pcc_mean', pcc, on_epoch=True, prog_bar=False, logger=True)
            self.log('pcc_loss', pcc_loss, on_epoch=True, prog_bar=False, logger=True)

        # Adjacency reconstruction loss for the biological prior scaffold.
        adj_loss = compute_adjacency_reconstruction_loss(adj, h)
        self.log('adj_loss', adj_loss, on_epoch=True, prog_bar=False, logger=True)

        # ZINB loss.
        zinb_loss = 0
        if self.zinb > 0:
            m, d, p = extra
            zinb_loss = ZINB_loss(oris.squeeze(0), m, d, p, sfs.squeeze(0))
            self.log('zinb_loss', zinb_loss, on_epoch=True, prog_bar=False, logger=True)

        relative_ranking_loss = torch.tensor(0.0, device=self.device)
        if self.relative_ranking_loss_weight > 0:
            try:
                relative_ranking_loss = self._compute_relative_expression_ranking_loss(pred=pred, target=exp)
            except Exception as e:
                logger.warning(f"Relative ranking loss skipped due to error: {e}")
                relative_ranking_loss = torch.tensor(0.0, device=self.device)
            self.log('relative_ranking_loss', relative_ranking_loss, on_epoch=True, prog_bar=False, logger=True)
        
        evidence_auxiliary_loss = torch.tensor(0.0, device=self.device)
        evidence_outputs = self._last_evidence_outputs
        if evidence_outputs is not None:
            aux_terms = []
            for key in ('pred_target', 'pred_neighbor', 'pred_global'):
                if evidence_outputs.get(key) is not None:
                    aux_terms.append(F.mse_loss(evidence_outputs[key], exp))
            if aux_terms:
                evidence_auxiliary_loss = torch.stack(aux_terms).mean()
                self.log('evidence_auxiliary_loss', evidence_auxiliary_loss, on_epoch=True, prog_bar=False, logger=True)
        
        # Total loss (multi-task optimization)
        loss = (self.expression_loss_weight * expression_loss + 
                self.adj_loss_weight * adj_loss + 
                self.zinb * zinb_loss + 
            self.relative_ranking_loss_weight * relative_ranking_loss +
            self.pcc_loss_weight * pcc_loss +
            self.evidence_auxiliary_loss_weight * evidence_auxiliary_loss)
        
        self.log('total_loss', loss, on_epoch=True, prog_bar=True, logger=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        # DataLoader collates strings into a list; batch_size is fixed to 1.
        sample_id = batch[-1]
        if isinstance(sample_id, (list, tuple)):
            sample_id = sample_id[0]
        neighbor_patches, neighbor_mask = self._extract_evidence_neighbors_from_batch(batch)
        evidence_precomputed = self._get_precomputed_evidence_features(sample_id, 'test')
        
        patch, center, exp, adj, oris, sfs = batch[:6]
        
        outputs = self(
            patch,
            center,
            adj.squeeze(0),
            sample_id=sample_id,
            neighbor_patches=neighbor_patches,
            neighbor_mask=neighbor_mask,
            evidence_precomputed=evidence_precomputed,
        )
        pred, extra, h = outputs[:3]
        
        # Validation loss
        loss = F.mse_loss(pred.squeeze(0), exp.squeeze(0))
        self.log('valid_loss', loss, on_epoch=True, prog_bar=False, logger=True)

        # PCC calculation (NaN-safe, consistent with training)
        pred_2d = pred.squeeze(0)
        exp_2d = exp.squeeze(0)
        R = self._pearson_corr_mean_per_gene(
            pred_2d,
            exp_2d,
            gene_var_eps=self.pcc_gene_var_eps,
        )
        self.log('R', R, on_epoch=True, prog_bar=True, logger=True)
        
        # Additional evaluation metrics
        pred_adata = ann.AnnData(pred.squeeze(0).cpu().numpy())
        exp_adata = ann.AnnData(exp.squeeze(0).cpu().numpy())
        
        # Top50 subset metrics. In the revision protocol the ranking is frozen
        # from training raw counts and injected by run_revision_fold; retain the
        # historical validation-GT fallback only for legacy callers.
        frozen_hvg = getattr(self, "frozen_hvg_indices", None)
        frozen_heg = getattr(self, "frozen_heg_indices", None)
        if frozen_hvg is not None:
            frozen_hvg = np.asarray(frozen_hvg, dtype=int)
        if frozen_heg is not None:
            frozen_heg = np.asarray(frozen_heg, dtype=int)
        gene_var = np.var(exp_adata.X, axis=0)
        top50_hvg = min(50, self.n_genes)
        top50_hvg_indices = (
            frozen_hvg[:top50_hvg]
            if frozen_hvg is not None
            else np.argsort(gene_var)[-top50_hvg:][::-1]
        )
        
        pred_np = pred_2d.detach().cpu().numpy().T
        exp_np = exp_2d.detach().cpu().numpy().T

        r_hvg = []
        for idx in top50_hvg_indices:
            try:
                # Check for NaN/Inf before pearsonr
                pred_gene = pred_np[idx]
                exp_gene = exp_np[idx]
                if np.any(~np.isfinite(pred_gene)) or np.any(~np.isfinite(exp_gene)):
                    r_hvg.append(np.nan)
                else:
                    r_hvg.append(pearsonr(pred_gene, exp_gene)[0])
            except Exception:
                r_hvg.append(np.nan)
        R_hvg = np.nanmean(r_hvg)
        mse_hvg = np.nanmean((pred_adata.X[:, top50_hvg_indices] - exp_adata.X[:, top50_hvg_indices]) ** 2)
        
        # Top50 HEG metrics
        gene_mean = np.mean(exp_adata.X, axis=0)
        top50_heg = min(50, self.n_genes)
        top50_heg_indices = (
            frozen_heg[:top50_heg]
            if frozen_heg is not None
            else np.argsort(gene_mean)[-top50_heg:][::-1]
        )
        
        r_heg = []
        for idx in top50_heg_indices:
            try:
                pred_gene = pred_np[idx]
                exp_gene = exp_np[idx]
                if np.any(~np.isfinite(pred_gene)) or np.any(~np.isfinite(exp_gene)):
                    r_heg.append(np.nan)
                else:
                    r_heg.append(pearsonr(pred_gene, exp_gene)[0])
            except Exception:
                r_heg.append(np.nan)
        R_heg = np.nanmean(r_heg)
        mse_heg = np.nanmean((pred_adata.X[:, top50_heg_indices] - exp_adata.X[:, top50_heg_indices]) ** 2)
        
        # Overall MSE
        mse_all = np.mean((pred_adata.X - exp_adata.X) ** 2)
        
        # Overall PCC across all genes
        r_all = []
        for idx in range(self.n_genes):
            try:
                pred_gene = pred_np[idx]
                exp_gene = exp_np[idx]
                if np.any(~np.isfinite(pred_gene)) or np.any(~np.isfinite(exp_gene)):
                    r_all.append(np.nan)
                else:
                    r_all.append(pearsonr(pred_gene, exp_gene)[0])
            except Exception:
                r_all.append(np.nan)
        R_all = np.nanmean(r_all)

        # Validation score for checkpointing: combine HVG/HEG only (requested by user)
        val_score = (R_hvg + R_heg)

        # Log all metrics
        self.log('val_score', val_score, on_epoch=True, prog_bar=True, logger=True)
        self.log('R_all', R_all, on_epoch=True, prog_bar=False, logger=True)
        self.log('R_top50_hvg', R_hvg, on_epoch=True, prog_bar=False, logger=True)
        self.log('R_top50_heg', R_heg, on_epoch=True, prog_bar=False, logger=True)
        self.log('mse_all', mse_all, on_epoch=True, prog_bar=False, logger=True)
        self.log('mse_top50_hvg', mse_hvg, on_epoch=True, prog_bar=False, logger=True)
        self.log('mse_top50_heg', mse_heg, on_epoch=True, prog_bar=False, logger=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizers and learning rate schedulers."""
        optim = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        StepLR = torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.9)
        optim_dict = {'optimizer': optim, 'lr_scheduler': StepLR}
        return optim_dict
    
    def on_fit_start(self):
        """Called at the beginning of fit."""
        # Move the biological prior graph to the training device
        if self.gene_relation_predictor is not None:
            if self.gene_similarity_matrix is not None:
                if isinstance(self.gene_similarity_matrix, torch.Tensor):
                    sim_matrix = self.gene_similarity_matrix.to(self.device)
                else:
                    sim_matrix = torch.tensor(
                        self.gene_similarity_matrix.values if hasattr(self.gene_similarity_matrix, 'values') 
                        else self.gene_similarity_matrix,
                        dtype=torch.float32,
                        device=self.device
                    )
                
                gene_embed = None
                if self.gene_embeddings is not None:
                    gene_embed = self.gene_embeddings.to(self.device)
                
                self.gene_relation_predictor.set_biological_prior_graph(
                    sim_matrix,
                    gene_embed,
                    threshold=self.biological_prior_similarity_threshold,
                    top_k=getattr(self, 'prior_top_k', None)
                )
