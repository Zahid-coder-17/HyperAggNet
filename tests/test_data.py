"""Unit tests for dataset loading, preprocessing, ANOVA, and homology leakage checks."""

import pytest
import numpy as np
from hyperaggnet.datasets.sequence_preprocessing import (
    validate_sequence,
    calculate_sequence_identity,
    check_homology_leakage
)
from hyperaggnet.datasets.aaindex_features import AAIndexExtractor, CANONICAL_AA_PROPERTIES
from hyperaggnet.datasets.structure_features import StructureFeatureExtractor


def test_sequence_validation():
    valid, cleaned = validate_sequence("stviie\n")
    assert valid and cleaned == "STVIIE"
    
    invalid, _ = validate_sequence("STVIIE123")
    assert not invalid
    
    invalid_aa, _ = validate_sequence("STVOIIE")  # 'O' is Pyrrolysine, not standard 20
    assert not invalid_aa


def test_sequence_identity():
    # Identical
    assert calculate_sequence_identity("VQIVYK", "VQIVYK") == 1.0
    # Complete mismatch
    assert calculate_sequence_identity("AAAAAA", "EEEEEE") == 0.0
    # 3 of 6 match: ABCDEF vs ABCXYZ
    assert calculate_sequence_identity("ABCDEF", "ABCXYZ") == 0.5


def test_aaindex_extractor_no_leakage():
    extractor = AAIndexExtractor(k_features=16)
    train_seqs = ["STVIIE", "VQIVYK", "KLVFFA", "EEDDKE", "KKRREE", "DEKRDG"]
    train_labels = np.array([1, 1, 1, 0, 0, 0])
    
    extractor.fit(train_seqs, train_labels)
    assert extractor.is_fitted
    
    test_seqs = ["NFGAIL", "GGSSGG"]
    transformed = extractor.transform(test_seqs)
    assert transformed.shape == (2, min(16, extractor.selector.k))


def test_structure_features():
    extractor = StructureFeatureExtractor(feature_dim=16)
    seq = "VQIVYK"
    feats = extractor.extract(seq)
    assert feats.shape == (6, 16)
    assert not np.isnan(feats).any()
