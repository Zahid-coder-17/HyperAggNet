"""Unit tests verifying forward passes across all baseline and proposed models."""

import pytest
import torch
from hyperaggnet.models.apnet import APNet
from hyperaggnet.models.aprnet import APRNet
from hyperaggnet.models.esm2_baseline import ESM2MLPBaseline
from hyperaggnet.models.transformer_baseline import TransformerBaseline
from hyperaggnet.models.gqa import GQABaseline
from hyperaggnet.models.hyperaggnet import HyperAggNet


def test_apnet_forward():
    B, L, D = 4, 6, 1280
    model = APNet(embedding_dim=D, aaindex_dim=12)
    emb = torch.randn(B, L, D)
    phys = torch.randn(B, L, 12)
    
    out = model(emb, phys)
    assert "logits" in out and "probs" in out
    assert out["logits"].shape == (B,)
    assert out["probs"].shape == (B,)
    assert (out["probs"] >= 0.0).all() and (out["probs"] <= 1.0).all()


def test_aprnet_sliding_window_forward():
    B, L, D = 2, 24, 1280
    model = APRNet(embedding_dim=D, structure_dim=16, window_size=6)
    emb = torch.randn(B, L, D)
    phys = torch.randn(B, L, 12)
    struct = torch.randn(B, L, 16)
    mask = torch.ones(B, L)
    
    out = model(emb, phys, struct, attention_mask=mask)
    assert "residue_logits" in out
    assert "residue_probs" in out
    assert "protein_prob" in out
    assert out["residue_logits"].shape == (B, L)
    assert out["residue_probs"].shape == (B, L)
    assert out["protein_prob"].shape == (B,)


def test_esm2_mlp_forward():
    B, L, D = 2, 10, 1280
    model = ESM2MLPBaseline(embedding_dim=D)
    emb = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    
    out = model(emb, attention_mask=mask, task="both")
    assert out["ap_logits"].shape == (B,)
    assert out["apr_logits"].shape == (B, L)


def test_transformer_baseline_forward():
    B, L, D = 2, 8, 1280
    model = TransformerBaseline(input_dim=D, hidden_dim=256, num_layers=2, num_heads=4, head_dim=64)
    emb = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    
    out = model(emb, attention_mask=mask, task="both")
    assert out["ap_logits"].shape == (B,)
    assert out["apr_logits"].shape == (B, L)


def test_gqa_baseline_forward():
    B, L, D = 2, 8, 1280
    model = GQABaseline(input_dim=D, hidden_dim=256, num_layers=2, query_heads=4, kv_heads=2, head_dim=64)
    emb = torch.randn(B, L, D)
    mask = torch.ones(B, L)
    
    out = model(emb, attention_mask=mask, task="both")
    assert out["ap_logits"].shape == (B,)
    assert out["apr_logits"].shape == (B, L)


def test_hyperaggnet_forward():
    B, L, D = 2, 12, 1280
    model = HyperAggNet(
        seq_dim=D,
        aaindex_dim=12,
        structure_dim=16,
        hidden_dim=256,
        num_layers=2,
        query_heads=4,
        kv_heads=2,
        head_dim=64,
        rank=8,
        num_experts=2,
    )
    emb = torch.randn(B, L, D)
    phys = torch.randn(B, L, 12)
    struct = torch.randn(B, L, 16)
    mask = torch.ones(B, L)
    
    out = model(emb, phys, struct, attention_mask=mask, task="both")
    assert "ap_logits" in out
    assert "apr_logits" in out
    assert out["ap_logits"].shape == (B,)
    assert out["apr_logits"].shape == (B, L)
    assert len(out["layer_diagnostics"]) == 2
