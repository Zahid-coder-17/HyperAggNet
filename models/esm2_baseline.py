"""ESM-2 + MLP baseline architecture for AP and APR prediction."""

from typing import Dict, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESM2MLPBaseline(nn.Module):
    """Pretrained ESM2 representation with MLP prediction heads."""

    def __init__(
        self,
        embedding_dim: int = 1280,
        hidden_dims: Tuple[int, ...] = (512, 128),
        dropout: float = 0.2,
        activation: str = "gelu",
    ):
        super().__init__()
        self.embedding_dim = embedding_dim

        act_fn = nn.GELU if activation.lower() == "gelu" else nn.ReLU

        # AP (Peptide-level) classification head
        ap_layers = []
        in_d = embedding_dim
        for h_d in hidden_dims:
            ap_layers.extend([
                nn.Linear(in_d, h_d),
                nn.LayerNorm(h_d),
                act_fn(),
                nn.Dropout(dropout)
            ])
            in_d = h_d
        ap_layers.append(nn.Linear(in_d, 1))
        self.ap_head = nn.Sequential(*ap_layers)

        # APR (Residue-level) classification head
        apr_layers = []
        in_d = embedding_dim
        for h_d in hidden_dims:
            apr_layers.extend([
                nn.Linear(in_d, h_d),
                nn.LayerNorm(h_d),
                act_fn(),
                nn.Dropout(dropout)
            ])
            in_d = h_d
        apr_layers.append(nn.Linear(in_d, 1))
        self.apr_head = nn.Sequential(*apr_layers)

    def forward(
        self,
        embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        task: str = "both",  # "ap", "apr", or "both"
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            embeddings: (B, L, embedding_dim)
            attention_mask: (B, L)
            task: which head to compute

        Returns:
            Dict containing 'ap_logits', 'ap_probs', 'apr_logits', 'apr_probs'
        """
        B, L, D = embeddings.shape
        out = {}

        if task in ("ap", "both"):
            # Global sequence pooling
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1)
                pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                pooled = embeddings.mean(dim=1)

            ap_logits = self.ap_head(pooled).squeeze(-1)
            out["ap_logits"] = ap_logits
            out["ap_probs"] = torch.sigmoid(ap_logits)

        if task in ("apr", "both"):
            # Per-residue predictions
            apr_logits = self.apr_head(embeddings).squeeze(-1)  # (B, L)
            if attention_mask is not None:
                apr_logits = apr_logits.masked_fill(attention_mask == 0, -1e4)
            apr_probs = torch.sigmoid(apr_logits)
            if attention_mask is not None:
                apr_probs = apr_probs * attention_mask
            out["apr_logits"] = apr_logits
            out["apr_probs"] = apr_probs

        return out
