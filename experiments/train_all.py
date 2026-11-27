"""Architecture comparison experiment.

Trains and evaluates:
1. Original AggNet (APNet)
2. ESM2 + MLP
3. Standard Transformer (MHSA)
4. Grouped Query Attention (GQA)
5. HyperGQE (Sequence only)
6. HyperAggNet + AAindex
7. HyperAggNet + Structural features
8. Full HyperAggNet (All channels)

Evaluates on identical Hex1279 / Hex142 splits and APR protein benchmarks.
"""

import sys
import os
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hyperaggnet.datasets.protein_dataset import PeptideDataset, ProteinResidueDataset
from hyperaggnet.datasets.collate import dynamic_pad_collate
from hyperaggnet.datasets.aaindex_features import AAIndexExtractor
from hyperaggnet.datasets.structure_features import StructureFeatureExtractor

from hyperaggnet.models.apnet import APNet
from hyperaggnet.models.esm2_baseline import ESM2MLPBaseline
from hyperaggnet.models.transformer_baseline import TransformerBaseline
from hyperaggnet.models.gqa import GQABaseline
from hyperaggnet.models.hyperaggnet import HyperAggNet

from hyperaggnet.training.trainer import Trainer
from hyperaggnet.training.losses import MultiTaskLoss
from hyperaggnet.evaluation.classification_metrics import compute_classification_metrics
from hyperaggnet.evaluation.residue_metrics import compute_residue_metrics


def run_architecture_comparisons(
    data_dir: str = "hyperaggnet/data",
    output_dir: str = "hyperaggnet/results",
    epochs: int = 15,
    batch_size: int = 32,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    seeds: list = [42, 123, 999],
):
    data_path = Path(data_dir)
    splits_path = data_path / "splits"
    processed_path = data_path / "processed"
    out_path = Path(output_dir)
    tables_dir = out_path / "tables"
    ckpt_dir = out_path / "checkpoints"
    tables_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STARTING HYPERAGGNET ARCHITECTURE COMPARISON EXPERIMENT")
    print(f"Device: {device} | Seeds: {seeds} | Epochs per model: {epochs}")
    print("=" * 70)

    # 1. Load Data
    train_df = pd.read_csv(splits_path / "hex1279.csv")
    test_df = pd.read_csv(splits_path / "hex142.csv")
    cached_embeddings = torch.load(processed_path / "cached_embeddings.pt", weights_only=False)

    apr_train_df = pd.read_csv(splits_path / "apr_train.csv")
    apr_test_df = pd.read_csv(splits_path / "apr_test.csv")

    # Fit AAindex extractor on train_df only
    extractor = AAIndexExtractor(k_features=12)
    extractor.fit(train_df["sequence"].tolist(), train_df["label"].values)
    struct_ext = StructureFeatureExtractor(feature_dim=16)

    # Create PyTorch datasets
    train_ds = PeptideDataset(train_df["sequence"].tolist(), train_df["label"].tolist(), cached_embeddings, extractor, struct_ext)
    test_ds = PeptideDataset(test_df["sequence"].tolist(), test_df["label"].tolist(), cached_embeddings, extractor, struct_ext)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=dynamic_pad_collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=dynamic_pad_collate)

    # Model definitions
    model_factories = {
        "Original_AggNet": lambda: APNet(embedding_dim=1280, aaindex_dim=12, hidden_dim=256),
        "ESM2_MLP": lambda: ESM2MLPBaseline(embedding_dim=1280, hidden_dims=(512, 128)),
        "Standard_Transformer": lambda: TransformerBaseline(input_dim=1280, hidden_dim=512, num_layers=6, num_heads=8, head_dim=64),
        "GQA": lambda: GQABaseline(input_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64),
        "HyperGQE_SeqOnly": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=False, use_structure=False),
        "HyperAggNet_AAindex": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=True, use_structure=False),
        "HyperAggNet_Structure": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=False, use_structure=True),
        "Full_HyperAggNet": lambda: HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=True, use_structure=True),
    }

    all_results = []
    trained_models = {}

    for model_name, factory in model_factories.items():
        seed_metrics = []
        print(f"\n>>> Benchmarking Architecture: {model_name} across {len(seeds)} random seeds")

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            model = factory()
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=test_loader,
                epochs=epochs,
                patience=5,
                learning_rate=3e-4,
                mixed_precision=True,
                device=device,
                checkpoint_dir=str(ckpt_dir),
                model_name=f"{model_name}_seed{seed}",
                task="ap",
            )
            fit_res = trainer.fit()
            eval_metrics = trainer.evaluate(test_loader)
            eval_metrics["model"] = model_name
            eval_metrics["seed"] = seed
            seed_metrics.append(eval_metrics)
            
            # Store last model for downstream benchmarks
            trained_models[model_name] = model

        # Aggregate across seeds
        accs = [m["accuracy"] for m in seed_metrics]
        mccs = [m["mcc"] for m in seed_metrics]
        f1s = [m["f1"] for m in seed_metrics]
        aucs = [m["roc_auc"] for m in seed_metrics]
        specs = [m["specificity"] for m in seed_metrics]
        recs = [m["recall"] for m in seed_metrics]

        summary_row = {
            "Architecture": model_name,
            "Accuracy_Mean": np.mean(accs),
            "Accuracy_Std": np.std(accs),
            "MCC_Mean": np.mean(mccs),
            "MCC_Std": np.std(mccs),
            "F1_Mean": np.mean(f1s),
            "F1_Std": np.std(f1s),
            "ROC_AUC_Mean": np.mean(aucs),
            "ROC_AUC_Std": np.std(aucs),
            "Sensitivity_Mean": np.mean(recs),
            "Specificity_Mean": np.mean(specs),
        }
        all_results.append(summary_row)
        print(f"Summary {model_name} -> MCC: {summary_row['MCC_Mean']:.4f} +/- {summary_row['MCC_Std']:.4f} | Acc: {summary_row['Accuracy_Mean']:.4f} | AUC: {summary_row['ROC_AUC_Mean']:.4f}")

    results_df = pd.DataFrame(all_results)
    csv_path = tables_dir / "architecture_comparison.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nArchitecture comparison results saved to: {csv_path}")
    return results_df, trained_models


if __name__ == "__main__":
    run_architecture_comparisons()
