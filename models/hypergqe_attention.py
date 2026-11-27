"""HyperGQE: Hypernetwork-Conditioned Grouped Query Attention mechanism.

Adaptive query modulation via low-rank context projection conditioned on protein-level representation:
z = Pool(X)
Delta Q_h = (X U_h)(z V_h)
Q'_h = Q_h + alpha_h * Delta Q_h
"""

from typing import Dict, Optional, Tuple, Any, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_baseline import RMSNorm, SwiGLU, apply_rotary_pos_emb, precompute_rope_freqs


class AttentionPooling(nn.Module):
    """Multi-head attention pooling for protein-level global context representation."""

    def __init__(self, dim: int = 512, num_heads: int = 4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x.shape[0]
        q = self.query.expand(B, -1, -1)
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None
        out, _ = self.mha(q, x, x, key_padding_mask=key_padding_mask)
        return out.squeeze(1)  # (B, dim)


class HyperGQEAttention(nn.Module):
    """Hypernetwork-conditioned Grouped Query Attention layer.

    Combines grouped-query keys and values with low-rank hypernetwork-driven
    adaptive query modulation conditioned on global protein context.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        query_heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        rank: int = 16,
        num_experts: int = 4,
        hyper_pooling: str = "attention",
        dynamic_scaling: bool = True,
        alpha_init: float = 0.01,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert query_heads % kv_heads == 0, "query_heads must be divisible by kv_heads"
        self.hidden_dim = hidden_dim
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.group_size = query_heads // kv_heads
        self.rank = rank
        self.num_experts = num_experts
        self.hyper_pooling_type = hyper_pooling
        self.dynamic_scaling = dynamic_scaling
        self.scale = 1.0 / math.sqrt(head_dim)

        # Standard GQA projections
        self.q_proj = nn.Linear(hidden_dim, query_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(query_heads * head_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Global Context Pooling z = Pool(X)
        if hyper_pooling == "attention":
            self.pooler = AttentionPooling(dim=hidden_dim, num_heads=4)
        else:
            self.pooler = None  # Uses mean pooling

        # Low-rank hypernetwork query adaptation projections
        # U_h: maps residue representations X (B, L, D) to rank r for each head
        # We parameterize U as a tensor of shape (query_heads, hidden_dim, rank)
        self.U = nn.Parameter(torch.randn(query_heads, hidden_dim, rank) * (1.0 / math.sqrt(hidden_dim)))

        # V_h: maps global context z (B, D) to (rank, head_dim) for each head
        # Parameterized as linear layer generating (query_heads * rank * head_dim)
        self.v_hyper = nn.Linear(hidden_dim, query_heads * rank * head_dim)

        # Multi-expert mixture routing (optional dynamic expert gating)
        if num_experts > 1:
            self.expert_router = nn.Sequential(
                nn.Linear(hidden_dim, num_experts),
                nn.Softmax(dim=-1)
            )
            # Expert scaling matrix
            self.expert_scales = nn.Parameter(torch.ones(num_experts, query_heads))

        # Query adaptation scaling factor alpha_h
        if dynamic_scaling:
            self.alpha_net = nn.Sequential(
                nn.Linear(hidden_dim, query_heads),
                nn.Tanh()
            )
            self.base_alpha = nn.Parameter(torch.full((query_heads,), alpha_init))
        else:
            self.alpha = nn.Parameter(torch.full((query_heads,), alpha_init))

    def get_context(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes global context vector z = Pool(X)."""
        if self.pooler is not None:
            return self.pooler(x, attention_mask)
        else:
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1)
                return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            return x.mean(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cos: Optional[torch.Tensor] = None,
        freqs_sin: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Args:
            x: Residue representations (B, L, hidden_dim)
            context: Optional pre-pooled context z (B, hidden_dim)
            attention_mask: (B, L) binary mask (1 for real, 0 for pad)
            freqs_cos, freqs_sin: RoPE frequency tensors
            return_attention_weights: Whether to log attention weights & adaptation magnitudes

        Returns:
            Tuple of (output_tensor, diagnostics_dict)
        """
        B, L, D = x.shape

        # 1. Compute or extract protein-level context z
        if context is None:
            z = self.get_context(x, attention_mask)  # (B, D)
        else:
            z = context

        # 2. Standard base Query, Key, Value projections
        # Q: (B, query_heads, L, head_dim)
        q = self.q_proj(x).view(B, L, self.query_heads, self.head_dim).permute(0, 2, 1, 3)
        # K, V: (B, kv_heads, L, head_dim)
        k = self.k_proj(x).view(B, L, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, L, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)

        # 3. Low-Rank Adaptive Query Modulation: Delta Q_h = (X U_h)(z V_h)
        # Compute X U:
        # x is (B, L, D), U is (H_Q, D, r) -> x_u is (B, H_Q, L, r)
        x_u = torch.einsum("bld,hdr->bhlr", x, self.U)  # r is rank index
        
        # Compute z V:
        # z is (B, D) -> v_raw is (B, H_Q, r, head_dim)
        z_v = self.v_hyper(z).view(B, self.query_heads, self.rank, self.head_dim)

        # Matrix multiply: (B, H_Q, L, r) @ (B, H_Q, r, head_dim) -> (B, H_Q, L, head_dim)
        delta_q = torch.matmul(x_u, z_v)

        # 4. Compute scaling factor alpha_h
        if self.dynamic_scaling:
            scale_mod = self.alpha_net(z)  # (B, H_Q)
            alpha_h = (self.base_alpha.unsqueeze(0) * (1.0 + scale_mod)).view(B, self.query_heads, 1, 1)
        else:
            alpha_h = self.alpha.view(1, self.query_heads, 1, 1)

        # Apply multi-expert weighting if configured
        expert_weights = None
        if self.num_experts > 1:
            expert_weights = self.expert_router(z)  # (B, num_experts)
            expert_mod = torch.einsum("be,eh->bh", expert_weights, self.expert_scales).view(B, self.query_heads, 1, 1)
            alpha_h = alpha_h * expert_mod

        # Adapted Query Q' = Q + alpha * Delta Q
        q_adapted = q + alpha_h * delta_q

        # 5. Apply RoPE Positional Encoding
        if freqs_cos is not None and freqs_sin is not None:
            cos_slice = freqs_cos[:L].unsqueeze(0).unsqueeze(0)
            sin_slice = freqs_sin[:L].unsqueeze(0).unsqueeze(0)
            q_adapted = apply_rotary_pos_emb(q_adapted, cos_slice, sin_slice)
            k = apply_rotary_pos_emb(k, cos_slice, sin_slice)

        # 6. Grouped Key-Value Attention
        # Reshape Q into groups: (B, kv_heads, group_size, L, head_dim)
        q_grouped = q_adapted.view(B, self.kv_heads, self.group_size, L, self.head_dim)
        k_expanded = k.unsqueeze(2)  # (B, kv_heads, 1, L, head_dim)
        v_expanded = v.unsqueeze(2)  # (B, kv_heads, 1, L, head_dim)

        # Attention scores per group: (B, kv_heads, group_size, L, L)
        scores = torch.matmul(q_grouped, k_expanded.transpose(-1, -2)) * self.scale

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
            scores = scores.masked_fill(mask == 0, -1e4)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_drop = self.dropout(attn_weights)

        # Attention output: (B, kv_heads, group_size, L, head_dim)
        out_grouped = torch.matmul(attn_weights_drop, v_expanded)

        # Recombine to full query heads
        out = out_grouped.view(B, self.query_heads, L, self.head_dim).permute(0, 2, 1, 3).contiguous()
        out = out.view(B, L, self.query_heads * self.head_dim)
        output = self.o_proj(out)

        # Logging diagnostics
        diagnostics = {
            "query_correction_norm": delta_q.norm(dim=-1).mean().detach(),
            "alpha_mean": alpha_h.mean().detach(),
            "expert_weights": expert_weights.detach() if expert_weights is not None else None,
        }
        if return_attention_weights:
            diagnostics["attention_weights"] = attn_weights.detach()

        return output, diagnostics


class HyperGQEBlock(nn.Module):
    """HyperGQE Transformer encoder block with RMSNorm and SwiGLU."""

    def __init__(
        self,
        hidden_dim: int = 512,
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
    ):
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.attn = HyperGQEAttention(
            hidden_dim=hidden_dim,
            query_heads=query_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            rank=rank,
            num_experts=num_experts,
            hyper_pooling=hyper_pooling,
            dynamic_scaling=dynamic_scaling,
            alpha_init=alpha_init,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ffn_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cos: Optional[torch.Tensor] = None,
        freqs_sin: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        norm_x = self.norm1(x)
        attn_out, diag = self.attn(
            norm_x,
            context=context,
            attention_mask=attention_mask,
            freqs_cos=freqs_cos,
            freqs_sin=freqs_sin,
            return_attention_weights=return_attention_weights,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, diag
