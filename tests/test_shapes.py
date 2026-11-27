"""Unit tests for dynamic tensor shapes, variable sequence lengths, and masking."""

import pytest
import torch
from hyperaggnet.models.hyperaggnet import HyperAggNet
from hyperaggnet.datasets.collate import dynamic_pad_collate


def test_variable_sequence_lengths():
    D = 1280
    model = HyperAggNet(seq_dim=D, hidden_dim=128, num_layers=2, query_heads=4, kv_heads=2, head_dim=32, rank=8)
    
    lengths = [6, 15, 42, 100]
    for L in lengths:
        emb = torch.randn(1, L, D)
        mask = torch.ones(1, L)
        out = model(emb, attention_mask=mask, task="both")
        assert out["ap_logits"].shape == (1,)
        assert out["apr_logits"].shape == (1, L)


def test_dynamic_pad_collate():
    batch = [
        {
            "sequence": "STVIIE",
            "tokens": torch.tensor([1, 2, 3, 4, 5, 6]),
            "embeddings": torch.randn(6, 1280),
            "phys_features": torch.randn(6, 12),
            "struct_features": torch.randn(6, 16),
            "length": 6,
            "label": torch.tensor(1.0),
        },
        {
            "sequence": "KLVFFAEDVGSNKGAIIGL",
            "tokens": torch.randint(1, 20, (19,)),
            "embeddings": torch.randn(19, 1280),
            "phys_features": torch.randn(19, 12),
            "struct_features": torch.randn(19, 16),
            "length": 19,
            "label": torch.tensor(1.0),
        }
    ]
    
    collated = dynamic_pad_collate(batch)
    assert collated["embeddings"].shape == (2, 19, 1280)
    assert collated["attention_mask"].shape == (2, 19)
    assert collated["attention_mask"][0, :6].sum() == 6
    assert collated["attention_mask"][0, 6:].sum() == 0  # padded
    assert collated["attention_mask"][1].sum() == 19
