"""AAindex physicochemical properties extraction and ANOVA feature selection.

Extracts physicochemical descriptors for amino acids from established AAindex profiles
and performs ANOVA-based feature selection exclusively on the training split to avoid leakage.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler


# Canonical physicochemical indices curated from AAindex:
# 1. KYTJ820101: Hydropathy index (Kyte-Doolittle)
# 2. EISD840101: Consensus normalized hydrophobicity scale (Eisenberg et al.)
# 3. CHOP780201: Normalized frequency of alpha-helix (Chou-Fasman)
# 4. CHOP780202: Normalized frequency of beta-sheet (Chou-Fasman)
# 5. CHOP780203: Normalized frequency of beta-turn (Chou-Fasman)
# 6. FAUJ880101: Hydrophobic parameter pi (Fauchere-Pliska)
# 7. ZIMJ680101: Hydrophobicity value (Zimmerman et al.)
# 8. BIGC670101: Residue volume (Bigelow)
# 9. CHAM820101: Polarizability parameter (Charton-Charton)
# 10. GRAR740101: Chemical composition (Grantham)
# 11. ISOELECTRIC: Isoelectric point (pI)
# 12. CHARGE_PH7: Net charge at neutral pH

CANONICAL_AA_PROPERTIES: Dict[str, List[float]] = {
    # AA: [Kyte-Doolittle, Eisenberg, Chou-Helix, Chou-Sheet, Chou-Turn, Fauchere, Zimmerman, Volume, Pol, Grantham, pI, Charge]
    "A": [ 1.80,  0.62, 1.42, 0.83, 0.74,  0.31,  0.00,  88.6, 0.046,  0.00, 6.00,  0.0],
    "C": [ 2.50,  0.29, 0.70, 1.19, 1.19,  1.54,  1.48, 108.5, 0.128, 112.0, 5.07,  0.0],
    "D": [-3.50, -0.90, 1.01, 0.54, 1.46, -0.77, 49.70, 111.1, 0.105,  45.0, 2.77, -1.0],
    "E": [-3.50, -0.74, 1.51, 0.37, 0.74, -0.64, 49.90, 138.4, 0.151,  45.0, 3.22, -1.0],
    "F": [ 2.80,  1.19, 1.13, 1.38, 0.60,  1.79,  0.35, 189.9, 0.290, 142.0, 5.48,  0.0],
    "G": [-0.40,  0.48, 0.57, 0.75, 1.56,  0.00,  0.00,  60.1, 0.000, 109.0, 5.97,  0.0],
    "H": [-3.20, -0.40, 1.00, 0.87, 0.95,  0.13, 51.60, 153.2, 0.230,  29.0, 7.59,  0.1],
    "I": [ 4.50,  1.38, 1.08, 1.60, 0.47,  1.80,  0.13, 166.7, 0.186,  96.0, 6.02,  0.0],
    "K": [-3.90, -1.50, 1.16, 0.74, 1.01, -0.99, 49.50, 168.6, 0.219, 102.0, 9.74,  1.0],
    "L": [ 3.80,  1.06, 1.21, 1.30, 0.59,  1.70,  0.13, 166.7, 0.186,  96.0, 5.98,  0.0],
    "M": [ 1.90,  0.64, 1.45, 1.05, 0.60,  1.23,  1.43, 162.9, 0.221,  94.0, 5.74,  0.0],
    "N": [-3.50, -0.78, 0.67, 0.89, 1.56, -0.60, 51.60, 114.1, 0.134,  91.0, 5.41,  0.0],
    "P": [-1.60,  0.12, 0.57, 0.55, 1.52,  0.72,  0.31, 112.7, 0.131,  42.0, 6.30,  0.0],
    "Q": [-3.50, -0.85, 1.11, 1.10, 0.98, -0.22, 49.50, 143.8, 0.180,  91.0, 5.65,  0.0],
    "R": [-4.50, -2.53, 0.98, 0.93, 0.95, -1.01, 52.00, 173.4, 0.291, 102.0, 10.76, 1.0],
    "S": [-0.80, -0.18, 0.77, 0.75, 1.43, -0.04,  0.00,  89.0, 0.062, 142.0, 5.68,  0.0],
    "T": [-0.70, -0.05, 0.83, 1.19, 0.96,  0.26,  0.11, 116.1, 0.108, 142.0, 5.60,  0.0],
    "V": [ 4.20,  1.08, 1.06, 1.70, 0.50,  1.22,  0.13, 140.0, 0.140,  64.0, 5.96,  0.0],
    "W": [-0.90,  0.81, 1.08, 1.37, 0.96,  2.25,  0.35, 227.8, 0.409, 142.0, 5.89,  0.0],
    "Y": [-1.30,  0.26, 0.69, 1.47, 1.14,  0.96,  0.35, 193.6, 0.298, 142.0, 5.66,  0.0],
    # Unknown/Padding placeholder
    "X": [ 0.00,  0.00, 1.00, 1.00, 1.00,  0.00, 10.00, 130.0, 0.150,  80.0, 6.00,  0.0]
}


class AAIndexExtractor:
    """Extracts physicochemical descriptors and performs ANOVA feature selection."""

    def __init__(self, k_features: int = 32):
        self.k_features = k_features
        self.raw_dim = len(next(iter(CANONICAL_AA_PROPERTIES.values())))
        self.scaler = StandardScaler()
        self.selector = SelectKBest(score_func=f_classif, k=k_features)
        self.is_fitted = False

    def extract_sequence_features(self, sequence: str) -> np.ndarray:
        """Extract residue-level physicochemical matrix of shape (L, raw_dim)."""
        feats = []
        for aa in sequence:
            p = CANONICAL_AA_PROPERTIES.get(aa, CANONICAL_AA_PROPERTIES["X"])
            feats.append(p)
        return np.array(feats, dtype=np.float32)

    def extract_peptide_profile(self, sequence: str) -> np.ndarray:
        """Extract flattened and summary physicochemical profile for peptide (e.g. 6-mer)."""
        res_mat = self.extract_sequence_features(sequence)  # (L, raw_dim)
        mean_p = np.mean(res_mat, axis=0)
        std_p = np.std(res_mat, axis=0)
        flat_p = res_mat.flatten()
        return np.concatenate([mean_p, std_p, flat_p], axis=0)

    def fit(self, sequences: List[str], labels: np.ndarray) -> "AAIndexExtractor":
        """Fit scaler and ANOVA selector strictly on training sequences and labels."""
        profiles = np.array([self.extract_peptide_profile(s) for s in sequences], dtype=np.float32)
        scaled = self.scaler.fit_transform(profiles)
        
        # Adjust k_features if input features < k
        actual_k = min(self.k_features, scaled.shape[1])
        self.selector.set_params(k=actual_k)
        self.selector.fit(scaled, labels)
        self.is_fitted = True
        return self

    def transform(self, sequences: List[str]) -> np.ndarray:
        """Transform sequences using fitted scaler and ANOVA selector."""
        profiles = np.array([self.extract_peptide_profile(s) for s in sequences], dtype=np.float32)
        if not self.is_fitted:
            # Fallback for inference before fit
            return self.scaler.fit_transform(profiles)
        scaled = self.scaler.transform(profiles)
        return self.selector.transform(scaled)

    def fit_transform(self, sequences: List[str], labels: np.ndarray) -> np.ndarray:
        return self.fit(sequences, labels).transform(sequences)
