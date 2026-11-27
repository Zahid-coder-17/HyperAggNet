"""Multi-channel biological feature fusion module.

Supports four experimental configurations:
A. Sequence only
B. Sequence + AAindex
C. Sequence + structure
D. Sequence + AAindex + structure (All channels)
"""

from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiologicalFeatureFusion(nn.Module):
    """Fuses sequence embeddings, AAindex physicochemical properties, and structural features."""

    def __init__(
        self,
        seq_dim: int = 1280,
        aaindex_dim: int = 12,
        structure_dim: int = 16,
        output_dim: int = 512,
        fusion_type: str = "gated_residual",
        use_sequence: bool = True,
        use_aaindex: bool = True,
        use_structure: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_dim = seq_dim
        self.aaindex_dim = aaindex_dim
        self.structure_dim = structure_dim
        self.output_dim = output_dim
        self.fusion_type = fusion_type
        self.use_sequence = use_sequence
        self.use_aaindex = use_aaindex
        self.use_structure = use_structure

        # Projections to common hidden dimension
        if self.use_sequence:
            self.seq_proj = nn.Linear(seq_dim, output_dim)
        else:
            self.seq_proj = None

        if self.use_aaindex:
            self.phys_proj = nn.Sequential(
                nn.Linear(aaindex_dim, output_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim),
            )
        else:
            self.phys_proj = None

        if self.use_structure:
            self.struct_proj = nn.Sequential(
                nn.Linear(structure_dim, output_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim, output_dim),
            )
        else:
            self.struct_proj = None

        # Gated fusion weights
        if fusion_type == "gated_residual":
            num_active = sum([self.use_sequence, self.use_aaindex, self.use_structure])
            gate_in_dim = output_dim * max(1, num_active)
            self.gate = nn.Sequential(
                nn.Linear(gate_in_dim, max(1, num_active)),
                nn.Softmax(dim=-1)
            )
        
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        embeddings: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        struct_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (B, L, seq_dim)
            phys_features: (B, L, aaindex_dim)
            struct_features: (B, L, structure_dim)

        Returns:
            Fused tensor of shape (B, L, output_dim)
        """
        active_tensors = []
        
        if self.use_sequence and self.seq_proj is not None:
            seq_rep = self.seq_proj(embeddings)
            active_tensors.append(seq_rep)
            
        if self.use_aaindex and self.phys_proj is not None:
            if phys_features is None:
                # Handle missing features without leakage
                phys_features = torch.zeros(
                    embeddings.shape[0], embeddings.shape[1], self.aaindex_dim,
                    device=embeddings.device, dtype=embeddings.dtype
                )
            phys_rep = self.phys_proj(phys_features)
            active_tensors.append(phys_rep)

        if self.use_structure and self.struct_proj is not None:
            if struct_features is None:
                struct_features = torch.zeros(
                    embeddings.shape[0], embeddings.shape[1], self.structure_dim,
                    device=embeddings.device, dtype=embeddings.dtype
                )
            struct_rep = self.struct_proj(struct_features)
            active_tensors.append(struct_rep)

        if len(active_tensors) == 1:
            fused = active_tensors[0]
        elif self.fusion_type == "gated_residual":
            stacked = torch.stack(active_tensors, dim=-1)  # (B, L, D, num_active)
            cat_rep = torch.cat(active_tensors, dim=-1)     # (B, L, D * num_active)
            gates = self.gate(cat_rep).unsqueeze(-2)       # (B, L, 1, num_active)
            fused = (stacked * gates).sum(dim=-1)          # (B, L, D)
            # Add residual sequence representation if sequence was active
            if self.use_sequence:
                fused = fused + active_tensors[0]
        else:
            # Default element-wise sum
            fused = sum(active_tensors)

        return self.dropout(self.norm(fused))
