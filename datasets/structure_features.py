"""Residue-level structural feature extraction and accessibility representation.

Provides Relative Solvent Accessibility (RSA), predicted secondary structure (Helix, Sheet, Coil),
and handles missing structural data safely without data leakage.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch


# Statistical average accessible surface area (Tien et al., 2013) for theoretical max ASA (in Angstroms^2)
MAX_ASA: Dict[str, float] = {
    "A": 121.0, "R": 265.0, "N": 187.0, "D": 187.0, "C": 148.0,
    "E": 214.0, "Q": 214.0, "G": 97.0,  "H": 216.0, "I": 195.0,
    "L": 191.0, "K": 230.0, "M": 203.0, "F": 228.0, "P": 154.0,
    "S": 143.0, "T": 163.0, "W": 264.0, "Y": 255.0, "V": 165.0,
    "X": 180.0
}


class StructureFeatureExtractor:
    """Extracts structural features including RSA and Secondary Structure probabilities."""

    def __init__(self, feature_dim: int = 16):
        self.feature_dim = feature_dim

    def compute_mock_or_real_rsa(self, sequence: str, raw_asa: Optional[List[float]] = None) -> np.ndarray:
        """Compute Relative Solvent Accessibility (RSA = ASA / MAX_ASA).
        
        If raw_asa is not available, uses an empirical biophysical approximation
        based on residue hydrophobicity and flank exposure.
        """
        L = len(sequence)
        rsa = np.zeros(L, dtype=np.float32)
        
        if raw_asa is not None and len(raw_asa) == L:
            for i, (aa, asa) in enumerate(zip(sequence, raw_asa)):
                max_val = MAX_ASA.get(aa, 180.0)
                rsa[i] = min(1.0, max(0.0, asa / max_val))
        else:
            # Empirical exposure estimation: hydrophobic residues tend to be buried (low RSA),
            # charged/polar tend to be exposed (high RSA), termini have higher baseline exposure
            from .aaindex_features import CANONICAL_AA_PROPERTIES
            for i, aa in enumerate(sequence):
                props = CANONICAL_AA_PROPERTIES.get(aa, CANONICAL_AA_PROPERTIES["X"])
                hydropathy = props[0]  # Kyte-Doolittle (-4.5 to +4.5)
                # Normalize hydropathy to [0, 1] where 1 is hydrophilic / exposed
                base_exp = 1.0 - (hydropathy + 4.5) / 9.0
                # Terminal bonus
                term_bonus = 0.2 if (i < 3 or i >= L - 3) else 0.0
                rsa[i] = np.clip(base_exp + term_bonus, 0.05, 0.95)
                
        return rsa

    def compute_secondary_structure(self, sequence: str) -> np.ndarray:
        """Estimate 3-state secondary structure probabilities (Helix, Sheet, Coil) of shape (L, 3)."""
        from .aaindex_features import CANONICAL_AA_PROPERTIES
        L = len(sequence)
        ss = np.zeros((L, 3), dtype=np.float32)
        
        for i, aa in enumerate(sequence):
            props = CANONICAL_AA_PROPERTIES.get(aa, CANONICAL_AA_PROPERTIES["X"])
            p_helix = props[2]
            p_sheet = props[3]
            p_turn = props[4]
            total = p_helix + p_sheet + p_turn + 1e-6
            ss[i, 0] = p_helix / total
            ss[i, 1] = p_sheet / total
            ss[i, 2] = p_turn / total
            
        return ss

    def extract(self, sequence: str, raw_asa: Optional[List[float]] = None) -> np.ndarray:
        """Extract full residue-level structural feature matrix of shape (L, feature_dim)."""
        L = len(sequence)
        rsa = self.compute_mock_or_real_rsa(sequence, raw_asa)[:, None]  # (L, 1)
        ss = self.compute_secondary_structure(sequence)  # (L, 3)
        
        # Local window averaged RSA (smoothing window size 5)
        rsa_smooth = np.convolve(rsa.squeeze(1), np.ones(5) / 5.0, mode='same')[:, None]
        
        # Binary exposure flag (RSA >= 0.25 is classically exposed)
        is_exposed = (rsa >= 0.25).astype(np.float32)
        
        base_features = np.concatenate([rsa, rsa_smooth, is_exposed, ss], axis=1)  # (L, 6)
        
        # Pad or project to feature_dim
        if base_features.shape[1] < self.feature_dim:
            pad = np.zeros((L, self.feature_dim - base_features.shape[1]), dtype=np.float32)
            features = np.concatenate([base_features, pad], axis=1)
        else:
            features = base_features[:, :self.feature_dim]
            
        return features
