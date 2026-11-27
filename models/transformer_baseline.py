"""Standard Transformer Encoder baseline with RoPE, SwiGLU, and RMSNorm/LayerNorm."""

from typing import Dict, Optional, Tuple, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


def apply_rotary_pos_emb(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Position Embeddings to tensor x of shape (B, H, L, d_h)."""
    # x: (B, H, L, d_h)
    d_h = x.shape[-1]
    half_d = d_h // 2
    x1 = x[..., :half_d]
    x2 = x[..., half_d:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * freqs_cos) + (rotated * freqs_sin)


def precompute_rope_freqs(head_dim: int, max_len: int = 2048, base: float = 10000.0, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes RoPE cos and sin tables."""
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    seq_idx = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(seq_idx, theta)  # (max_len, head_dim / 2)
    freqs_full = torch.cat([freqs, freqs], dim=-1)  # (max_len, head_dim)
    return freqs_full.cos(), freqs_full.sin()


class StandardMHSALayer(nn.Module):
    """Multi-Head Self-Attention layer with RoPE."""

    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, head_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cos: Optional[torch.Tensor] = None,
        freqs_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if freqs_cos is not None and freqs_sin is not None:
            q = apply_rotary_pos_emb(q, freqs_cos[:L].unsqueeze(0).unsqueeze(0), freqs_sin[:L].unsqueeze(0).unsqueeze(0))
            k = apply_rotary_pos_emb(k, freqs_cos[:L].unsqueeze(0).unsqueeze(0), freqs_sin[:L].unsqueeze(0).unsqueeze(0))

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if attention_mask is not None:
            # Mask shape: (B, 1, 1, L)
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(mask == 0, -1e4)

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        out = torch.matmul(attn_weights, v)  # (B, num_heads, L, head_dim)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, L, self.num_heads * self.head_dim)
        return self.o_proj(out)


class TransformerEncoderBlock(nn.Module):
    """Transformer encoder block with pre-RMSNorm and SwiGLU."""

    def __init__(self, hidden_dim: int = 512, num_heads: int = 8, head_dim: int = 64, ffn_dim: int = 1365, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.attn = StandardMHSALayer(hidden_dim, num_heads, head_dim, dropout)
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


class TransformerBaseline(nn.Module):
    """Complete Standard Transformer baseline for AP and APR prediction."""

    def __init__(
        self,
        input_dim: int = 1280,
        hidden_dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        head_dim: int = 64,
        ffn_dim: int = 1365,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(hidden_dim, num_heads, head_dim, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(hidden_dim)
        self.head_dim = head_dim

        # Prediction heads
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
