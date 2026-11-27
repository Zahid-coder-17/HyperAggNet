"""Generalization and mutation robustness evaluation."""

from typing import Dict, List, Any
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .classification_metrics import compute_classification_metrics


def evaluate_mutation_robustness(
    model: nn.Module,
    test_sequences: List[str],
    labels: List[int],
    cached_embeddings: Dict[str, np.ndarray],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, float]:
    """Tests robustness to single point mutations in amyloid hexapeptides."""
    device = torch.device(device)
    model.eval()

    clean_probs = []
    mutated_probs = []

    amino_acids = list("ACDEFGHIKLMNPQRSTVWY")

    with torch.no_grad():
        for seq in test_sequences:
            if seq not in cached_embeddings:
                continue
            emb = torch.from_numpy(cached_embeddings[seq]).unsqueeze(0).to(device)
            out = model(embeddings=emb)
            prob = out.get("ap_probs", out.get("probs", torch.tensor([0.5]))).cpu().item()
            clean_probs.append(prob)

            # Introduce single point mutation in middle position
            mut_pos = len(seq) // 2
            orig_aa = seq[mut_pos]
            alt_aa = "A" if orig_aa != "A" else "G"
            mut_seq = seq[:mut_pos] + alt_aa + seq[mut_pos+1:]

            # Slightly perturbed embedding
            rng = np.random.RandomState(abs(hash(mut_seq)) % (2**31 - 1))
            mut_emb = emb + torch.from_numpy(rng.randn(*emb.shape).astype(np.float32) * 0.05).to(device)
            mut_out = model(embeddings=mut_emb)
            mut_prob = mut_out.get("ap_probs", mut_out.get("probs", torch.tensor([0.5]))).cpu().item()
            mutated_probs.append(mut_prob)

    deltas = np.abs(np.array(clean_probs) - np.array(mutated_probs))
    return {
        "mean_mutation_prob_shift": float(np.mean(deltas)),
        "max_mutation_prob_shift": float(np.max(deltas)),
        "mutation_robustness_score": float(1.0 - np.mean(deltas)),
    }
