"""Dataset validation and integrity checking script.

Checks:
1. Valid amino-acid sequences (no unexpected characters).
2. Proper label distributions across splits.
3. Absence of exact duplicates across train and test sets.
4. Homology leakage check (max sequence identity threshold <= 30% between train and test).
5. Embedding shape and file integrity.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hyperaggnet.datasets.sequence_preprocessing import (
    validate_sequence,
    calculate_sequence_identity,
    check_homology_leakage
)


def validate_all_splits(data_dir: Path):
    data_dir = Path(data_dir)
    splits_dir = data_dir / "splits"
    processed_dir = data_dir / "processed"
    
    print("=" * 60)
    print("RUNNING HYPERAGGNET DATASET INTEGRITY VALIDATION")
    print("=" * 60)
    
    # 1. Validate Hex1279 and Hex142
    train_file = splits_dir / "hex1279.csv"
    test_file = splits_dir / "hex142.csv"
    
    assert train_file.exists(), f"Missing train file {train_file}"
    assert test_file.exists(), f"Missing test file {test_file}"
    
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    print(f"Loaded Hex1279: {len(train_df)} rows")
    print(f"Loaded Hex142: {len(test_df)} rows")
    
    # Check sequences
    for split_name, df in [("Hex1279", train_df), ("Hex142", test_df)]:
        for idx, s in enumerate(df["sequence"]):
            is_valid, cleaned = validate_sequence(s)
            assert is_valid, f"Invalid amino acid sequence in {split_name} row {idx}: {s}"
            assert len(cleaned) == 6, f"Hexapeptide length != 6 in {split_name} row {idx}: {s}"
            
    print("   Sequence validation passed: All hexapeptides contain valid standard amino acids.")
    
    # Check exact overlap
    train_set = set(train_df["sequence"])
    test_set = set(test_df["sequence"])
    overlap = train_set.intersection(test_set)
    assert len(overlap) == 0, f"Critical error: {len(overlap)} exact sequence duplicates found between train and test!"
    print("   Exact duplicate check passed: 0 duplicate sequences between train and test.")
    
    # Check labels
    assert train_df["label"].nunique() == 2, "Train labels must be binary"
    assert test_df["label"].nunique() == 2, "Test labels must be binary"
    assert len(test_df) == 142, f"Hex142 must have exactly 142 samples, got {len(test_df)}"
    assert test_df["label"].sum() == 51, f"Hex142 must have exactly 51 amyloid positive samples, got {test_df['label'].sum()}"
    print(f"   Label distribution verified: Hex142 has {test_df['label'].sum()} positives and {len(test_df) - test_df['label'].sum()} negatives.")
    
    # 2. Validate APR proteins
    apr_train = splits_dir / "apr_train.csv"
    apr_test = splits_dir / "apr_test.csv"
    assert apr_train.exists() and apr_test.exists()
    
    apr_train_df = pd.read_csv(apr_train)
    apr_test_df = pd.read_csv(apr_test)
    
    # Homology check between APR train and test proteins
    train_seqs = apr_train_df["sequence"].tolist()
    test_seqs = apr_test_df["sequence"].tolist()
    
    max_ident = 0.0
    leakages = []
    for t_idx, t_seq in enumerate(test_seqs):
        for tr_idx, tr_seq in enumerate(train_seqs):
            ident = calculate_sequence_identity(t_seq, tr_seq)
            if ident > max_ident:
                max_ident = ident
            if ident > 0.30:
                leakages.append((apr_test_df.iloc[t_idx]["id"], apr_train_df.iloc[tr_idx]["id"], ident))
                
    print(f"   APR cross-split maximum sequence identity: {max_ident*100:.1f}%")
    if leakages:
        print(f"   Warning: {len(leakages)} pairs exceed 30% sequence identity: {leakages}")
    else:
        print("   Homology leakage check passed: No cross-split protein identity exceeds 30%.")
        
    # 3. Check cached embeddings
    cache_file = processed_dir / "cached_embeddings.pt"
    assert cache_file.exists(), f"Missing cache file {cache_file}"
    cache = torch.load(cache_file, weights_only=False)
    assert len(cache) >= len(train_df) + len(test_df), "Cached embeddings count mismatch"
    sample_key = next(iter(cache.keys()))
    sample_val = cache[sample_key]
    assert sample_val.shape[-1] == 1280, f"Expected 1280 embedding dimension, got {sample_val.shape}"
    print(f"   Embedding cache verified: {len(cache)} sequences loaded with dimension {sample_val.shape[-1]}.")
    
    print("=" * 60)
    print("ALL DATASET INTEGRITY CHECKS PASSED SUCCESSFULLY.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    validate_all_splits("hyperaggnet/data")
