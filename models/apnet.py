"""Original AggNet APNet architecture reproduction.

Reference:
He et al., "AggNet: Advancing protein aggregation analysis through deep learning and protein language model",
Protein Science 2025 (PMCID: PMC11751882). Official repo: https://github.com/Hill-Wenka/AggNet
"""

from typing import Dict, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class APNet(nn.Module):
    """APNet: Amyloid peptide prediction via ESM2 embeddings, AAindex physicochemical features,

    and element-wise residual fusion into an MLP classification head.
    """

    def __init__(
        self,
        embedding_dim: int = 1280,
        aaindex_dim: int = 12,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.aaindex_dim = aaindex_dim
        
        # Physicochemical feature projection matching ESM-2 representation dimension
        self.phys_mlp = nn.Sequential(
            nn.Linear(aaindex_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

        # Classification MLP head with residual connection from ESM2
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            embeddings: (B, L, 1280) or pooled (B, 1280)
            phys_features: (B, L, aaindex_dim) or pooled (B, aaindex_dim)
            attention_mask: (B, L) binary mask (1 for real, 0 for pad)

        Returns:
            Dict containing 'logits', 'probs', and 'fused_features'
        """
        # Pool across sequence length if 3D
        if embeddings.ndim == 3:
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1)
                seq_pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                seq_pooled = embeddings.mean(dim=1)
        else:
            seq_pooled = embeddings

        if phys_features is not None:
            if phys_features.ndim == 3:
                if attention_mask is not None:
                    mask = attention_mask.unsqueeze(-1)
                    phys_pooled = (phys_features * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                else:
                    phys_pooled = phys_features.mean(dim=1)
            else:
                phys_pooled = phys_features
                
            phys_projected = self.phys_mlp(phys_pooled)
            # Element-wise feature fusion with residual connection
            fused = seq_pooled + phys_projected
        else:
            fused = seq_pooled

        logits = self.classifier(fused).squeeze(-1)
        probs = torch.sigmoid(logits)

        return {
            "logits": logits,
            "probs": probs,
            "ap_logits": logits,
            "ap_probs": probs,
            "fused_features": fused
        }
