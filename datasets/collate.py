"""Dynamic batching, padding, and attention mask collation."""

from typing import List, Dict, Any
import torch
import torch.nn.functional as F


def dynamic_pad_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collates a list of dataset items with dynamic sequence-length padding.

    Pads sequences up to the maximum sequence length within the specific batch,
    substantially optimizing memory consumption compared to fixed global padding.
    """
    batch_size = len(batch)
    lengths = [item["length"] for item in batch]
    max_len = max(lengths)
    
    # Check dimensionality of embeddings
    emb_dim = batch[0]["embeddings"].shape[-1]
    phys_dim = batch[0]["phys_features"].shape[-1]
    struct_dim = batch[0]["struct_features"].shape[-1]

    # Pre-allocate padded tensors
    padded_tokens = torch.zeros((batch_size, max_len), dtype=torch.int64)
    padded_embeddings = torch.zeros((batch_size, max_len, emb_dim), dtype=torch.float32)
    padded_phys = torch.zeros((batch_size, max_len, phys_dim), dtype=torch.float32)
    padded_struct = torch.zeros((batch_size, max_len, struct_dim), dtype=torch.float32)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.float32)
    
    has_labels = "label" in batch[0]
    has_res_labels = "residue_labels" in batch[0]
    
    labels = torch.zeros(batch_size, dtype=torch.float32) if has_labels else None
    padded_res_labels = torch.zeros((batch_size, max_len), dtype=torch.float32) if has_res_labels else None

    sequences = []
    for i, item in enumerate(batch):
        L = item["length"]
        sequences.append(item["sequence"])
        
        padded_tokens[i, :L] = item["tokens"]
        padded_embeddings[i, :L, :] = item["embeddings"]
        padded_phys[i, :L, :] = item["phys_features"]
        padded_struct[i, :L, :] = item["struct_features"]
        attention_mask[i, :L] = 1.0
        
        if has_labels:
            labels[i] = item["label"]
        if has_res_labels:
            padded_res_labels[i, :L] = item["residue_labels"]

    collated: Dict[str, Any] = {
        "sequences": sequences,
        "tokens": padded_tokens,
        "embeddings": padded_embeddings,
        "phys_features": padded_phys,
        "struct_features": padded_struct,
        "attention_mask": attention_mask,
        "lengths": torch.tensor(lengths, dtype=torch.int64),
    }

    if has_labels:
        collated["label"] = labels
    if has_res_labels:
        collated["residue_labels"] = padded_res_labels

    return collated
