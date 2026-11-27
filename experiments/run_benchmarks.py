"""Statistical significance tests, bootstrap confidence intervals, and mutation robustness."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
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
from hyperaggnet.models.apnet import APNet

from hyperaggnet.evaluation.classification_metrics import compute_classification_metrics
from hyperaggnet.evaluation.statistical_tests import compute_bootstrap_ci, paired_significance_test
from hyperaggnet.evaluation.generalization import evaluate_mutation_robustness


def run_statistical_and_generalization_benchmarks(
    data_dir: str = "hyperaggnet/data",
    output_dir: str = "hyperaggnet/results",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    data_path = Path(data_dir)
    splits_path = data_path / "splits"
    processed_path = data_path / "processed"
    tables_dir = Path(output_dir) / "tables"
    ckpt_dir = Path(output_dir) / "checkpoints"

    print("=" * 70)
    print("RUNNING STATISTICAL RIGOR & GENERALIZATION BENCHMARKS")
    print("=" * 70)

    test_df = pd.read_csv(splits_path / "hex142.csv")
    train_df = pd.read_csv(splits_path / "hex1279.csv")
    cached_embeddings = torch.load(processed_path / "cached_embeddings.pt", weights_only=False)

    extractor = AAIndexExtractor(k_features=12).fit(train_df["sequence"].tolist(), train_df["label"].values)
    struct_ext = StructureFeatureExtractor(feature_dim=16)

    test_ds = PeptideDataset(test_df["sequence"].tolist(), test_df["label"].tolist(), cached_embeddings, extractor, struct_ext)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=dynamic_pad_collate)

    # Load evaluated models
    models = {
        "Original_AggNet": APNet(embedding_dim=1280, aaindex_dim=12),
        "Standard_Transformer": TransformerBaseline(input_dim=1280, hidden_dim=512, num_layers=6),
        "GQA": GQABaseline(input_dim=1280, hidden_dim=512, num_layers=6),
        "Full_HyperAggNet": HyperAggNet(seq_dim=1280, hidden_dim=512, num_layers=6, rank=16),
    }

    # Load checkpoints if available
    for name, m in models.items():
        # Attempt to load best checkpoint from seed 42
        ckpt_candidate = ckpt_dir / f"{name}_seed42_best.pt"
        if ckpt_candidate.exists():
            ckpt = torch.load(ckpt_candidate, map_location=device)
            m.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded checkpoint for {name}")
        m.to(device).eval()

    # Collect predictions
    y_true = test_df["label"].values.tolist()
    model_predictions = {}

    with torch.no_grad():
        for name, m in models.items():
            all_p = []
            for batch in test_loader:
                emb = batch["embeddings"].to(device)
                mask = batch["attention_mask"].to(device)
                phys = batch["phys_features"].to(device)
                struct = batch["struct_features"].to(device)

                kwargs = {"embeddings": emb, "attention_mask": mask}
                if "phys_features" in m.forward.__code__.co_varnames:
                    kwargs["phys_features"] = phys
                if "struct_features" in m.forward.__code__.co_varnames:
                    kwargs["struct_features"] = struct

                out = m(**kwargs)
                probs = out.get("ap_probs", out.get("probs", torch.zeros(len(emb))))
                all_p.extend(probs.cpu().numpy().tolist())
            model_predictions[name] = all_p

    # 1. Bootstrap 95% Confidence Intervals for MCC and Accuracy
    ci_records = []
    print("\n1. Bootstrap 95% Confidence Intervals (1000 resamples):")
    for name, probs in model_predictions.items():
        mcc_pt, mcc_low, mcc_high = compute_bootstrap_ci(y_true, probs, n_bootstraps=1000, random_seed=42)
        ci_records.append({
            "Model": name,
            "MCC_Estimate": round(mcc_pt, 4),
            "MCC_95_CI_Lower": round(mcc_low, 4),
            "MCC_95_CI_Upper": round(mcc_high, 4),
        })
        print(f"   {name}: MCC = {mcc_pt:.4f} [95% CI: {mcc_low:.4f} - {mcc_high:.4f}]")

    ci_df = pd.DataFrame(ci_records)
    ci_path = tables_dir / "bootstrap_confidence_intervals.csv"
    ci_df.to_csv(ci_path, index=False)

    # 2. Paired Wilcoxon Signed-Rank Tests against Full HyperAggNet
    stat_records = []
    print("\n2. Paired Significance Tests (Hypothesis Testing vs Full HyperAggNet):")
    hyper_probs = model_predictions["Full_HyperAggNet"]
    for name, probs in model_predictions.items():
        if name == "Full_HyperAggNet":
            continue
        test_res = paired_significance_test(hyper_probs, probs)
        stat_records.append({
            "Comparison": f"Full_HyperAggNet vs {name}",
            "Wilcoxon_Statistic": test_res["statistic"],
            "p_value": test_res["p_value"],
            "Statistically_Significant_p05": test_res["significant"],
        })
        print(f"   Full_HyperAggNet vs {name}: p = {test_res['p_value']:.4e} (Significant: {test_res['significant']})")

    stat_df = pd.DataFrame(stat_records)
    stat_path = tables_dir / "statistical_significance.csv"
    stat_df.to_csv(stat_path, index=False)

    # 3. Mutation Robustness
    print("\n3. Mutation Robustness Analysis:")
    rob_records = []
    for name, m in models.items():
        rob = evaluate_mutation_robustness(m, test_df["sequence"].tolist(), y_true, cached_embeddings, device=device)
        rob["Model"] = name
        rob_records.append(rob)
        print(f"   {name}: Mean Shift = {rob['mean_mutation_prob_shift']:.4f} | Robustness = {rob['mutation_robustness_score']:.4f}")

    rob_df = pd.DataFrame(rob_records)
    rob_path = tables_dir / "mutation_robustness.csv"
    rob_df.to_csv(rob_path, index=False)

    print("\nAll statistical and generalization benchmarks saved successfully.")
    return ci_df, stat_df, rob_df


if __name__ == "__main__":
    run_statistical_and_generalization_benchmarks()
