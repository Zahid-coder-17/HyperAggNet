"""Grouped Query Attention (GQA) baseline architecture."""

from typing import Dict, Optional, Tuple, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer_baseline import RMSNorm, SwiGLU, apply_rotary_pos_emb, precompute_rope_freqs


class GQALayer(nn.Module):
    """Grouped Query Attention layer with KV sharing and RoPE.

    Avoids physical expansion of KV tensors to retain GQA memory savings.
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        query_heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert query_heads % kv_heads == 0, "query_heads must be divisible by kv_heads"
        self.hidden_dim = hidden_dim
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.group_size = query_heads // kv_heads
        self.scale = 1.0 / math.sqrt(head_dim)

        self.q_proj = nn.Linear(hidden_dim, query_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(query_heads * head_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cos: Optional[torch.Tensor] = None,
        freqs_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.query_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(B, L, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, L, self.kv_heads, self.head_dim).permute(0, 2, 1, 3)

        if freqs_cos is not None and freqs_sin is not None:
            cos_slice = freqs_cos[:L].unsqueeze(0).unsqueeze(0)
            sin_slice = freqs_sin[:L].unsqueeze(0).unsqueeze(0)
            q = apply_rotary_pos_emb(q, cos_slice, sin_slice)
            k = apply_rotary_pos_emb(k, cos_slice, sin_slice)

        # Reshape q to group structure: (B, kv_heads, group_size, L, head_dim)
        q_grouped = q.view(B, self.kv_heads, self.group_size, L, self.head_dim)
        k_expanded = k.unsqueeze(2)  # (B, kv_heads, 1, L, head_dim)
        v_expanded = v.unsqueeze(2)  # (B, kv_heads, 1, L, head_dim)

        # Attention scores computed per group: (B, kv_heads, group_size, L, L)
        scores = torch.matmul(q_grouped, k_expanded.transpose(-1, -2)) * self.scale

        if attention_mask is not None:
            # Mask: (B, 1, 1, 1, L)
            mask = attention_mask.unsqueeze(1).unsqueeze(2).unsqueeze(3)
            scores = scores.masked_fill(mask == 0, -1e4)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        out_grouped = torch.matmul(attn_weights, v_expanded)  # (B, kv_heads, group_size, L, head_dim)

        # Merge groups back to full query heads
        out = out_grouped.view(B, self.query_heads, L, self.head_dim).permute(0, 2, 1, 3).contiguous()
        out = out.view(B, L, self.query_heads * self.head_dim)
        return self.o_proj(out)


class GQABlock(nn.Module):
    """GQA Transformer block with RMSNorm and SwiGLU."""

    def __init__(
        self,
        hidden_dim: int = 512,
        query_heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        ffn_dim: int = 1365,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.attn = GQALayer(hidden_dim, query_heads, kv_heads, head_dim, dropout)
        self.norm2 = RMSNorm(hidden_dim)
        self.ffn = SwiGLU(hidden_dim, ffn_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cos: Optional[torch.Tensor] = None,
        freqs_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attention_mask, freqs_cos, freqs_sin)
        x = x + self.ffn(self.norm2(x))
        return x


class GQABaseline(nn.Module):
    """Full GQA encoder baseline model."""

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 512,
        num_layers: int = 12,
        query_heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 64,
        ffn_dim: int = 1365,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            GQABlock(hidden_dim, query_heads, kv_heads, head_dim, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(hidden_dim)
        self.head_dim = head_dim

        self.ap_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )
        self.apr_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        task: str = "both",
    ) -> Dict[str, torch.Tensor]:
        B, L, _ = embeddings.shape
        device = embeddings.device
        freqs_cos, freqs_sin = precompute_rope_freqs(self.head_dim, max_len=max(256, L), device=device)

        h = self.input_proj(embeddings)
        for block in self.blocks:
            h = block(h, attention_mask, freqs_cos, freqs_sin)
        h = self.final_norm(h)

        out = {"hidden_states": h}
        if task in ("ap", "both"):
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1)
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            else:
                pooled = h.mean(dim=1)
            ap_logits = self.ap_head(pooled).squeeze(-1)
            out["ap_logits"] = ap_logits
            out["ap_probs"] = torch.sigmoid(ap_logits)

        if task in ("apr", "both"):
            apr_logits = self.apr_head(h).squeeze(-1)
            if attention_mask is not None:
                apr_logits = apr_logits.masked_fill(attention_mask == 0, -1e4)
            apr_probs = torch.sigmoid(apr_logits)
            if attention_mask is not None:
                apr_probs = apr_probs * attention_mask
            out["apr_logits"] = apr_logits
            out["apr_probs"] = apr_probs

        return out
