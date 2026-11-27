"""Unit tests for gradient flow across all HyperAggNet components."""

import pytest
import torch
from hyperaggnet.models.hyperaggnet import HyperAggNet


def test_hyperaggnet_gradient_flow():
    B, L, D = 2, 8, 1280
    model = HyperAggNet(
        seq_dim=D,
        aaindex_dim=12,
        structure_dim=16,
        hidden_dim=128,
        num_layers=2,
        query_heads=4,
        kv_heads=2,
        head_dim=32,
        rank=8,
        num_experts=2,
    )
    
    emb = torch.randn(B, L, D, requires_grad=True)
    phys = torch.randn(B, L, 12, requires_grad=True)
    struct = torch.randn(B, L, 16, requires_grad=True)
    mask = torch.ones(B, L)
    
    out = model(emb, phys, struct, attention_mask=mask, task="both")
    loss = out["ap_logits"].sum() + out["apr_logits"].sum()
    loss.backward()
    
    # Verify gradient on inputs
    assert emb.grad is not None and not torch.isnan(emb.grad).any()
    assert phys.grad is not None and not torch.isnan(phys.grad).any()
    assert struct.grad is not None and not torch.isnan(struct.grad).any()
    
    # Verify gradient on HyperGQE specific parameters
    for i, block in enumerate(model.blocks):
        attn = block.attn
        assert attn.U.grad is not None, f"U grad missing in layer {i}"
        assert attn.v_hyper.weight.grad is not None, f"v_hyper grad missing in layer {i}"
        assert not torch.isnan(attn.U.grad).any()
        assert not torch.isnan(attn.v_hyper.weight.grad).any()
        assert attn.U.grad.norm() > 0, f"U grad is zero in layer {i}"
