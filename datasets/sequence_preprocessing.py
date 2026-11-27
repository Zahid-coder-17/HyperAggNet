"""Sequence validation, normalization, and homology leakage prevention."""

from typing import List, Tuple, Set, Dict, Optional
import re
import numpy as np


STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
EXTENDED_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBXZU")


def validate_sequence(seq: str, allow_extended: bool = False) -> Tuple[bool, str]:
    """Validate that sequence contains only biological amino acid letters.

    Args:
        seq: Amino acid sequence string.
        allow_extended: If True, allow B, X, Z, U; otherwise strict standard 20.

    Returns:
        Tuple of (is_valid, cleaned_sequence)
    """
    cleaned = re.sub(r"\s+", "", seq).upper()
    if not cleaned:
        return False, ""
    
    valid_set = EXTENDED_AMINO_ACIDS if allow_extended else STANDARD_AMINO_ACIDS
    is_valid = all(aa in valid_set for aa in cleaned)
    return is_valid, cleaned


def clean_and_canonicalize(sequences: List[str]) -> List[str]:
    """Canonicalize sequences, replacing uncommon residues with 'X' if needed."""
    cleaned_seqs = []
    for s in sequences:
        _, c = validate_sequence(s, allow_extended=True)
        # Map non-standard to X
        canonical = "".join(aa if aa in STANDARD_AMINO_ACIDS else "X" for aa in c)
        cleaned_seqs.append(canonical)
    return cleaned_seqs


def calculate_sequence_identity(seq1: str, seq2: str) -> float:
    """Calculate normalized global sequence identity using Needleman-Wunsch style match count.
    
    For short peptides (e.g. hexapeptides), direct positional matching is used.
    For variable-length sequences, a dynamic programming alignment identity is computed.
    """
    if seq1 == seq2:
        return 1.0
    l1, l2 = len(seq1), len(seq2)
    if l1 == 0 or l2 == 0:
        return 0.0

    if l1 == l2:
        # Fast positional match for equal length peptides
        matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
        return matches / float(l1)

    # Dynamic programming alignment for general proteins
    dp = np.zeros((l1 + 1, l2 + 1), dtype=np.int32)
    for i in range(1, l1 + 1):
        for j in range(1, l2 + 1):
            match = 1 if seq1[i - 1] == seq2[j - 1] else 0
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + match)
    
    aligned_matches = dp[l1, l2]
    # Standard global sequence identity normalized by maximum sequence length
    return float(aligned_matches) / max(l1, l2)


def check_homology_leakage(
    train_seqs: List[str],
    test_seqs: List[str],
    threshold: float = 0.30
) -> List[Tuple[int, int, float]]:
    """Check if any test sequence shares sequence identity exceeding threshold with train sequences.

    Returns:
        List of (test_idx, train_idx, identity) violations.
    """
    violations = []
    for test_idx, test_s in enumerate(test_seqs):
        for train_idx, train_s in enumerate(train_seqs):
            ident = calculate_sequence_identity(test_s, train_s)
            if ident > threshold:
                violations.append((test_idx, train_idx, ident))
    return violations
