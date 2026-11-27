"""Attention-specific analysis and diagnostics for HyperGQE and baselines."""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_attention_entropy(attn_weights: torch.Tensor) -> float:
    """Computes Shannon entropy of attention distributions across tokens.

    Lower entropy indicates sharp, focused residue attention; higher indicates diffuse attention.
    attn_weights: shape (..., L, L)
    """
    eps = 1e-12
    p = attn_weights.clamp(min=eps)
    entropy = -torch.sum(p * torch.log(p), dim=-1)  # (..., L)
    return float(entropy.mean().item())


def compute_head_diversity(attn_weights: torch.Tensor) -> float:
    """Computes average pairwise cosine dissimilarity between attention heads.

    attn_weights: shape (B, num_heads, L, L) or (B, kv_heads, group_size, L, L)
    """
    if attn_weights.ndim == 5:
        B, kv, grp, L, _ = attn_weights.shape
        attn = attn_weights.view(B, kv * grp, L * L)
    elif attn_weights.ndim == 4:
        B, H, L, _ = attn_weights.shape
        attn = attn_weights.view(B, H, L * L)
    else:
        return 0.0

    H_total = attn.shape[1]
    if H_total <= 1:
        return 0.0

    # Normalize vectors
    attn_norm = F.normalize(attn, p=2, dim=-1)  # (B, H, L*L)
    cosine_sim = torch.matmul(attn_norm, attn_norm.transpose(-1, -2))  # (B, H, H)

    # Average off-diagonal elements
    mask = ~torch.eye(H_total, dtype=torch.bool, device=attn.device).unsqueeze(0)
    avg_similarity = cosine_sim[mask.expand_as(cosine_sim)].mean().item()
    return float(1.0 - avg_similarity)  # Diversity = 1 - similarity


def compute_expert_utilization(expert_weights: torch.Tensor) -> Tuple[float, List[float]]:
    """Computes normalized Shannon entropy of expert routing across the dataset.

    expert_weights: (N, num_experts)
    Returns:
        Tuple of (normalized_entropy_score [0, 1], list of per-expert mean activations)
    """
    if expert_weights is None or len(expert_weights) == 0:
        return 1.0, [1.0]

    mean_usage = expert_weights.mean(dim=0).cpu().numpy()
    eps = 1e-12
    p = np.clip(mean_usage, eps, 1.0)
    p = p / p.sum()

    num_experts = len(p)
    if num_experts == 1:
        return 1.0, mean_usage.tolist()

    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(num_experts)
    utilization = float(entropy / max_entropy)
    return utilization, [float(x) for x in mean_usage]


def compute_attention_apr_correlation(
    attn_weights: torch.Tensor,
    apr_ground_truth: np.ndarray,
) -> float:
    """Measures correlation between residue attention column-sums and experimental APR masks.

    Residues forming amyloid fibrils should receive significantly higher incoming attention.
    """
    # Average across batch and heads: shape (L, L)
    if attn_weights.ndim >= 3:
        while attn_weights.ndim > 2:
            attn_weights = attn_weights.mean(dim=0)

    # Incoming attention for each residue j: sum_i attn[i, j]
    incoming_attn = attn_weights.sum(dim=0).cpu().numpy()
    L = min(len(incoming_attn), len(apr_ground_truth))

    if L == 0 or np.std(apr_ground_truth[:L]) == 0 or np.std(incoming_attn[:L]) == 0:
        return 0.0

    corr = np.corrcoef(incoming_attn[:L], apr_ground_truth[:L])[0, 1]
    return float(np.nan_to_num(corr, nan=0.0))
