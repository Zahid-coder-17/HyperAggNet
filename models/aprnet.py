"""Original AggNet APRNet architecture reproduction.

Evaluates full proteins via sliding 6-residue peptide windows, evaluates sequential
propensities with APNet, and combines them with residue structural accessibility (RSA).
"""

from typing import Dict, Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .apnet import APNet


class APRNet(nn.Module):
    """APRNet: Residue-level aggregation-prone region (APR) prediction.

    Combines sliding 6-mer peptide propensities with structural accessibility features.
    """

    def __init__(
        self,
        apnet: Optional[APNet] = None,
        embedding_dim: int = 1280,
        structure_dim: int = 16,
        hidden_dim: int = 128,
        window_size: int = 6,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.apnet = apnet if apnet is not None else APNet(embedding_dim=embedding_dim)
        self.window_size = window_size
        self.structure_dim = structure_dim

        # Structural gating channel
        self.struct_proj = nn.Sequential(
            nn.Linear(structure_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # 1D Convolutional smoothing layer across sequence for residue APR segmentation
        self.segment_conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 1, kernel_size=3, padding=1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        struct_features: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            embeddings: (B, L, 1280)
            phys_features: (B, L, 12)
            struct_features: (B, L, 16)
            attention_mask: (B, L)

        Returns:
            Dict containing 'residue_logits', 'residue_probs', 'protein_prob'
        """
        B, L, D = embeddings.shape
        device = embeddings.device

        # Compute sliding window sequential propensity scores using unfolded 6-mers
        if L < self.window_size:
            pad_len = self.window_size - L
            emb_pad = F.pad(embeddings, (0, 0, 0, pad_len))
            phys_pad = F.pad(phys_features, (0, 0, 0, pad_len)) if phys_features is not None else None
            L_eff = self.window_size
        else:
            emb_pad = embeddings
            phys_pad = phys_features
            L_eff = L

        # Unfold into sliding windows: shape (B, num_windows, D, window_size) -> (B, num_windows, window_size, D)
        num_windows = L_eff - self.window_size + 1
        windows_emb = emb_pad.unfold(dimension=1, size=self.window_size, step=1)  # (B, num_windows, D, W)
        windows_emb = windows_emb.permute(0, 1, 3, 2).contiguous()  # (B, num_windows, W, D)

        if phys_pad is not None:
            windows_phys = phys_pad.unfold(dimension=1, size=self.window_size, step=1)
            windows_phys = windows_phys.permute(0, 1, 3, 2).contiguous()
        else:
            windows_phys = None

        # Flatten batch and windows for APNet scoring
        flat_emb = windows_emb.view(-1, self.window_size, D)
        flat_phys = windows_phys.view(-1, self.window_size, windows_phys.shape[-1]) if windows_phys is not None else None
        
        ap_out = self.apnet(flat_emb, flat_phys)
        window_probs = ap_out["probs"].view(B, num_windows)  # (B, num_windows)

        # Map window scores back to residue-level propensity via overlapping average
        residue_seq_scores = torch.zeros(B, L, device=device)
        counts = torch.zeros(B, L, device=device)

        for w_idx in range(num_windows):
            r_start = w_idx
            r_end = min(L, w_idx + self.window_size)
            residue_seq_scores[:, r_start:r_end] += window_probs[:, w_idx:w_idx+1]
            counts[:, r_start:r_end] += 1.0

        residue_seq_scores = residue_seq_scores / counts.clamp(min=1.0)  # (B, L)

        # Structural accessibility modulation
        if struct_features is not None:
            struct_scores = self.struct_proj(struct_features).squeeze(-1)  # (B, L)
        else:
            struct_scores = torch.zeros_like(residue_seq_scores)

        # Stack sequence propensity and structural scores into 1D CNN
        stacked = torch.stack([residue_seq_scores, struct_scores], dim=1)  # (B, 2, L)
        residue_logits = self.segment_conv(stacked).squeeze(1)  # (B, L)

        if attention_mask is not None:
            residue_logits = residue_logits.masked_fill(attention_mask == 0, -1e4)

        residue_probs = torch.sigmoid(residue_logits)
        if attention_mask is not None:
            residue_probs = residue_probs * attention_mask

        # Protein-level aggregation propensity is maximum residue APR score
        protein_prob = residue_probs.max(dim=1).values

        return {
            "residue_logits": residue_logits,
            "residue_probs": residue_probs,
            "protein_prob": protein_prob,
            "window_probs": window_probs
        }
