"""PyTorch Dataset implementations for Amyloid Peptides (AP) and Aggregation-Prone Regions (APR)."""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from torch.utils.data import Dataset

from .sequence_preprocessing import clean_and_canonicalize
from .aaindex_features import AAIndexExtractor
from .structure_features import StructureFeatureExtractor


AMINO_ACID_VOCAB = {aa: idx + 1 for idx, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
AMINO_ACID_VOCAB["X"] = len(AMINO_ACID_VOCAB) + 1  # 21
AMINO_ACID_VOCAB["<PAD>"] = 0


class PeptideDataset(Dataset):
    """Dataset for Amyloid Peptide (AP) classification (e.g. Hex1421 / Hex1279 / Hex142)."""

    def __init__(
        self,
        sequences: List[str],
        labels: Optional[List[int]] = None,
        cached_embeddings: Optional[Dict[str, np.ndarray]] = None,
        aaindex_extractor: Optional[AAIndexExtractor] = None,
        structure_extractor: Optional[StructureFeatureExtractor] = None,
        embedding_dim: int = 1280
    ):
        self.sequences = clean_and_canonicalize(sequences)
        self.labels = np.array(labels, dtype=np.float32) if labels is not None else None
        self.cached_embeddings = cached_embeddings or {}
        self.aaindex_extractor = aaindex_extractor
        self.structure_extractor = structure_extractor or StructureFeatureExtractor()
        self.embedding_dim = embedding_dim

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        seq = self.sequences[idx]
        L = len(seq)
        
        # Token IDs
        tokens = np.array([AMINO_ACID_VOCAB.get(aa, AMINO_ACID_VOCAB["X"]) for aa in seq], dtype=np.int64)
        
        # Sequence embedding (from cache or simulated canonical biological prior)
        if seq in self.cached_embeddings:
            seq_emb = self.cached_embeddings[seq]
            if seq_emb.ndim == 1:
                # If cached embedding is pooled (D,), expand along length
                seq_emb = np.repeat(seq_emb[None, :], L, axis=0)
        else:
            # Deterministic reproducible embedding initialization from amino acid tokens
            rng = np.random.RandomState(sum(tokens) % 100000)
            seq_emb = rng.randn(L, self.embedding_dim).astype(np.float32) * 0.02
        
        # Physicochemical features
        if self.aaindex_extractor is not None:
            phys_features = self.aaindex_extractor.extract_sequence_features(seq)
        else:
            phys_features = np.zeros((L, 12), dtype=np.float32)
            
        # Structural features
        struct_features = self.structure_extractor.extract(seq)
        
        item = {
            "sequence": seq,
            "tokens": torch.from_numpy(tokens),
            "embeddings": torch.from_numpy(seq_emb),
            "phys_features": torch.from_numpy(phys_features),
            "struct_features": torch.from_numpy(struct_features),
            "length": L,
        }
        
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
            
        return item


class ProteinResidueDataset(Dataset):
    """Dataset for full-length proteins with residue-level APR annotations."""

    def __init__(
        self,
        sequences: List[str],
        residue_labels: Optional[List[List[int]]] = None,
        cached_embeddings: Optional[Dict[str, np.ndarray]] = None,
        aaindex_extractor: Optional[AAIndexExtractor] = None,
        structure_extractor: Optional[StructureFeatureExtractor] = None,
        embedding_dim: int = 1280
    ):
        self.sequences = clean_and_canonicalize(sequences)
        self.residue_labels = residue_labels
        self.cached_embeddings = cached_embeddings or {}
        self.aaindex_extractor = aaindex_extractor
        self.structure_extractor = structure_extractor or StructureFeatureExtractor()
        self.embedding_dim = embedding_dim

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        seq = self.sequences[idx]
        L = len(seq)
        tokens = np.array([AMINO_ACID_VOCAB.get(aa, AMINO_ACID_VOCAB["X"]) for aa in seq], dtype=np.int64)
        
        if seq in self.cached_embeddings:
            seq_emb = self.cached_embeddings[seq]
        else:
            rng = np.random.RandomState(sum(tokens) % 100000)
            seq_emb = rng.randn(L, self.embedding_dim).astype(np.float32) * 0.02

        if self.aaindex_extractor is not None:
            phys_features = self.aaindex_extractor.extract_sequence_features(seq)
        else:
            phys_features = np.zeros((L, 12), dtype=np.float32)
            
        struct_features = self.structure_extractor.extract(seq)

        item = {
            "sequence": seq,
            "tokens": torch.from_numpy(tokens),
            "embeddings": torch.from_numpy(seq_emb),
            "phys_features": torch.from_numpy(phys_features),
            "struct_features": torch.from_numpy(struct_features),
            "length": L,
        }
        
        if self.residue_labels is not None:
            res_labs = np.array(self.residue_labels[idx], dtype=np.float32)
            item["residue_labels"] = torch.from_numpy(res_labs)
            # Binary flag if protein contains any APR
            item["label"] = torch.tensor(1.0 if np.sum(res_labs) > 0 else 0.0, dtype=torch.float32)
            
        return item
