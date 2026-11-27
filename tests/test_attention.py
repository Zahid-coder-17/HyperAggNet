"""Unit tests for Standard MHSA, GQA, and HyperGQE attention mechanisms."""

import pytest
import torch
from hyperaggnet.models.transformer_baseline import StandardMHSALayer, precompute_rope_freqs
from hyperaggnet.models.gqa import GQALayer
from hyperaggnet.models.hypergqe_attention import HyperGQEAttention, AttentionPooling


def test_standard_mhsa_shape_and_rope():
    B, L, D = 2, 16, 512
    num_heads, head_dim = 8, 64
    layer = StandardMHSALayer(hidden_dim=D, num_heads=num_heads, head_dim=head_dim)
    cos, sin = precompute_rope_freqs(head_dim, max_len=L)
    
    x = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    mask[0, 10:] = 0  # padding
    
    out = layer(x, attention_mask=mask, freqs_cos=cos, freqs_sin=sin)
    assert out.shape == (B, L, D), f"Expected {(B, L, D)}, got {out.shape}"


def test_gqa_kv_sharing_and_shape():
    B, L, D = 2, 16, 512
    query_heads, kv_heads, head_dim = 8, 2, 64
    gqa = GQALayer(hidden_dim=D, query_heads=query_heads, kv_heads=kv_heads, head_dim=head_dim)
    cos, sin = precompute_rope_freqs(head_dim, max_len=L)
    
    x = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    
    out = gqa(x, attention_mask=mask, freqs_cos=cos, freqs_sin=sin)
    assert out.shape == (B, L, D), f"Expected {(B, L, D)}, got {out.shape}"


def test_hypergqe_attention_and_query_modulation():
    B, L, D = 2, 16, 512
    query_heads, kv_heads, head_dim = 8, 2, 64
    rank = 16
    
    hyper_attn = HyperGQEAttention(
        hidden_dim=D,
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rank=rank,
        num_experts=4,
        dynamic_scaling=True,
    )
    cos, sin = precompute_rope_freqs(head_dim, max_len=L)
    
    x = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    mask[1, 12:] = 0
    
    out, diag = hyper_attn(
        x,
        attention_mask=mask,
        freqs_cos=cos,
        freqs_sin=sin,
        return_attention_weights=True,
    )
    
    assert out.shape == (B, L, D), f"Expected {(B, L, D)}, got {out.shape}"
    assert "query_correction_norm" in diag
    assert "alpha_mean" in diag
    assert "attention_weights" in diag
    assert diag["query_correction_norm"] > 0
    assert diag["attention_weights"].shape == (B, kv_heads, query_heads // kv_heads, L, L)


def test_attention_pooling():
    B, L, D = 3, 20, 512
    pooler = AttentionPooling(dim=D, num_heads=4)
    x = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    mask[0, 15:] = 0
    
    pooled = pooler(x, mask)
    assert pooled.shape == (B, D)
