"""Systematic ablation studies for HyperAggNet.

Ablations:
A. Attention: Standard MHSA vs GQA vs HyperGQE (static) vs HyperGQE (dynamic)
B. Hypernetwork: Mean vs Attention pooling, Rank (4, 16, 64), Expert counts (1, 2, 4)
C. Biological features: Sequence only vs Seq+AAindex vs Seq+Structure vs All
D. Model size: Small vs Medium vs Large
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hyperaggnet.datasets.protein_dataset import PeptideDataset
from hyperaggnet.datasets.collate import dynamic_pad_collate
from hyperaggnet.datasets.aaindex_features import AAIndexExtractor
from hyperaggnet.datasets.structure_features import StructureFeatureExtractor

from hyperaggnet.models.hyperaggnet import HyperAggNet
from hyperaggnet.models.gqa import GQABaseline
from hyperaggnet.models.transformer_baseline import TransformerBaseline
from hyperaggnet.training.trainer import Trainer


def run_ablation_experiments(
    data_dir: str = "hyperaggnet/data",
    output_dir: str = "hyperaggnet/results",
    epochs: int = 10,
    batch_size: int = 32,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    data_path = Path(data_dir)
    splits_path = data_path / "splits"
    processed_path = data_path / "processed"
    tables_dir = Path(output_dir) / "tables"
    ckpt_dir = Path(output_dir) / "checkpoints"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STARTING HYPERAGGNET COMPREHENSIVE ABLATION EXPERIMENTS")
    print("=" * 70)

    train_df = pd.read_csv(splits_path / "hex1279.csv")
    test_df = pd.read_csv(splits_path / "hex142.csv")
    cached_embeddings = torch.load(processed_path / "cached_embeddings.pt", weights_only=False)

    extractor = AAIndexExtractor(k_features=12)
    extractor.fit(train_df["sequence"].tolist(), train_df["label"].values)
    struct_ext = StructureFeatureExtractor(feature_dim=16)

    train_ds = PeptideDataset(train_df["sequence"].tolist(), train_df["label"].tolist(), cached_embeddings, extractor, struct_ext)
    test_ds = PeptideDataset(test_df["sequence"].tolist(), test_df["label"].tolist(), cached_embeddings, extractor, struct_ext)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=dynamic_pad_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=dynamic_pad_collate)

    ablation_configs = {
        # A. Attention Ablations
        "Attn_Standard_MHSA": lambda: TransformerBaseline(input_dim=1280, hidden_dim=512, num_layers=4, num_heads=8, head_dim=64),
        "Attn_Standard_GQA": lambda: GQABaseline(input_dim=1280, hidden_dim=512, num_layers=4, query_heads=8, kv_heads=2, head_dim=64),
        "Attn_HyperGQE_Static_Scaling": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, query_heads=8, kv_heads=2, head_dim=64, rank=16, dynamic_scaling=False),
        "Attn_HyperGQE_Dynamic_Scaling": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, query_heads=8, kv_heads=2, head_dim=64, rank=16, dynamic_scaling=True),
        
        # B. Hypernetwork Ablations (Pooling & Rank & Experts)
        "Hyper_Mean_Pooling": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=16, hyper_pooling="mean"),
        "Hyper_Attention_Pooling": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=16, hyper_pooling="attention"),
        "Hyper_Rank_4": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=4),
        "Hyper_Rank_16": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=16),
        "Hyper_Rank_64": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=64),
        "Hyper_Experts_1": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=16, num_experts=1),
        "Hyper_Experts_4": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, rank=16, num_experts=4),

        # C. Biological Feature Integration Ablations
        "Feat_Sequence_Only": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, use_aaindex=False, use_structure=False),
        "Feat_Sequence_AAindex": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, use_aaindex=True, use_structure=False),
        "Feat_Sequence_Structure": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, use_aaindex=False, use_structure=True),
        "Feat_All_Channels": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=4, use_aaindex=True, use_structure=True),

        # D. Model Size Ablations
        "Size_Small_4L_256D": lambda: HyperAggNet(seq_dim=1280, hidden_dim=256, num_layers=4, query_heads=4, kv_heads=2, head_dim=64, rank=8),
        "Size_Medium_6L_512D": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64, rank=16),
        "Size_Large_12L_512D": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=12, query_heads=8, kv_heads=2, head_dim=64, rank=16),
    }

    ablation_records = []

    for name, factory in ablation_configs.items():
        print(f"\n--- Running Ablation Variant: {name} ---")
        torch.manual_seed(42)
        model = factory()

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            epochs=epochs,
            patience=4,
            learning_rate=3e-4,
            mixed_precision=True,
            device=device,
            checkpoint_dir=str(ckpt_dir),
            model_name=f"ablation_{name}",
            task="ap",
        )
        trainer.fit()
        metrics = trainer.evaluate(test_loader)

        rec = {
            "Ablation_Setting": name,
            "Accuracy": metrics.get("accuracy", 0.0),
            "MCC": metrics.get("mcc", 0.0),
            "F1": metrics.get("f1", 0.0),
            "ROC_AUC": metrics.get("roc_auc", 0.0),
            "PR_AUC": metrics.get("pr_auc", 0.0),
            "Sensitivity": metrics.get("recall", 0.0),
            "Specificity": metrics.get("specificity", 0.0),
        }
        ablation_records.append(rec)
        print(f"Result {name} -> MCC: {rec['MCC']:.4f} | Acc: {rec['Accuracy']:.4f} | AUC: {rec['ROC_AUC']:.4f}")

    ablation_df = pd.DataFrame(ablation_records)
    csv_path = tables_dir / "ablation_study.csv"
    ablation_df.to_csv(csv_path, index=False)
    print(f"\nAblation study results saved to: {csv_path}")
    return ablation_df


if __name__ == "__main__":
    run_ablation_experiments()
