"""HyperAggNet: Complete Adaptive Hypernetwork-Based Grouped Query Attention Model.

Integrates multi-channel biological feature fusion (sequence, AAindex, structure),
12-layer HyperGQE Transformer encoder with adaptive query modulation,
APNet peptide classification head, and APRNet residue-level prediction head.
"""

from typing import Dict, Optional, Tuple, Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import BiologicalFeatureFusion
from .hypergqe_attention import HyperGQEBlock
from .transformer_baseline import RMSNorm, precompute_rope_freqs


class HyperAggNet(nn.Module):
    """HyperAggNet Architecture for Protein Aggregation Prediction."""

    def __init__(
        self,
        seq_dim: int = 1280,
        aaindex_dim: int = 12,
        structure_dim: int = 16,
        hidden_dim: int = 512,
        num_layers: int = 12,
        query_heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        rank: int = 16,
        num_experts: int = 4,
        hyper_pooling: str = "attention",
        dynamic_scaling: bool = True,
        alpha_init: float = 0.01,
        ffn_dim: int = 1365,
        dropout: float = 0.1,
        use_sequence: bool = True,
        use_aaindex: bool = True,
        use_structure: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.num_layers = num_layers

        # Multi-channel biological feature fusion
        self.fusion = BiologicalFeatureFusion(
            seq_dim=seq_dim,
            aaindex_dim=aaindex_dim,
            structure_dim=structure_dim,
            output_dim=hidden_dim,
            fusion_type="gated_residual",
            use_sequence=use_sequence,
            use_aaindex=use_aaindex,
            use_structure=use_structure,
            dropout=dropout,
        )

        # 12 HyperGQE encoder layers
        self.blocks = nn.ModuleList([
            HyperGQEBlock(
                hidden_dim=hidden_dim,
                query_heads=query_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                rank=rank,
                num_experts=num_experts,
                hyper_pooling=hyper_pooling,
                dynamic_scaling=dynamic_scaling,
                alpha_init=alpha_init,
                ffn_dim=ffn_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(hidden_dim)

        # APNet prediction head (Peptide-level binary classification)
        self.ap_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # APRNet prediction head (Residue-level APR classification)
        # Includes local context 1D convolution for continuous APR segment modeling
        self.apr_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, 128, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, 1, kernel_size=3, padding=1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        struct_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        task: str = "both",  # "ap", "apr", or "both"
        return_attention_weights: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            embeddings: (B, L, seq_dim)
            phys_features: (B, L, aaindex_dim)
            struct_features: (B, L, structure_dim)
            attention_mask: (B, L)
            task: "ap", "apr", or "both"
            return_attention_weights: Whether to collect layer-wise attention weights

        Returns:
            Dict containing 'ap_logits', 'ap_probs', 'apr_logits', 'apr_probs', 'hidden_states', 'diagnostics'
        """
        B, L, _ = embeddings.shape
        device = embeddings.device

        # Precompute RoPE frequencies for current max length
        freqs_cos, freqs_sin = precompute_rope_freqs(self.head_dim, max_len=max(256, L), device=device)

        # Multi-channel biological feature fusion
        h = self.fusion(embeddings, phys_features, struct_features)  # (B, L, hidden_dim)

        # Global sequence context for hypernetwork modulation
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)
            context = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            context = h.mean(dim=1)

        layer_diagnostics = []
        for block in self.blocks:
            h, diag = block(
                h,
                context=context,
                attention_mask=attention_mask,
                freqs_cos=freqs_cos,
                freqs_sin=freqs_sin,
                return_attention_weights=return_attention_weights,
            )
            layer_diagnostics.append(diag)

        h = self.final_norm(h)
        out = {
            "hidden_states": h,
            "layer_diagnostics": layer_diagnostics,
        }

        # AP Head: Global pooling -> MLP
        if task in ("ap", "both"):
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1)
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                pooled = h.mean(dim=1)

            ap_logits = self.ap_head(pooled).squeeze(-1)
            out["ap_logits"] = ap_logits
            out["ap_probs"] = torch.sigmoid(ap_logits)

        # APR Head: 1D convolution across residue sequence
        if task in ("apr", "both"):
            h_perm = h.permute(0, 2, 1)  # (B, hidden_dim, L)
            apr_logits = self.apr_conv(h_perm).squeeze(1)  # (B, L)
            if attention_mask is not None:
                apr_logits = apr_logits.masked_fill(attention_mask == 0, -1e4)
            apr_probs = torch.sigmoid(apr_logits)
            if attention_mask is not None:
                apr_probs = apr_probs * attention_mask

            out["apr_logits"] = apr_logits
            out["apr_probs"] = apr_probs

        return out
