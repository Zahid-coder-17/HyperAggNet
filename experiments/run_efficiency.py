"""Computational efficiency benchmarking across models.

Measures parameter counts, estimated FLOPs, inference latency, throughput, and peak VRAM.
"""

import sys
from pathlib import Path
import pandas as pd
import torch

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hyperaggnet.models.apnet import APNet
from hyperaggnet.models.esm2_baseline import ESM2MLPBaseline
from hyperaggnet.models.transformer_baseline import TransformerBaseline
from hyperaggnet.models.gqa import GQABaseline
from hyperaggnet.models.hyperaggnet import HyperAggNet
from hyperaggnet.evaluation.efficiency import measure_model_efficiency


def run_efficiency_benchmarks(
    output_dir: str = "hyperaggnet/results",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("RUNNING COMPUTATIONAL EFFICIENCY BENCHMARKS")
    print(f"Device: {device}")
    print("=" * 70)

    # Standard batch of hexapeptides
    B, L, D = 32, 6, 1280
    sample_input = {
        "embeddings": torch.randn(B, L, D),
        "phys_features": torch.randn(B, L, 12),
        "struct_features": torch.randn(B, L, 16),
        "attention_mask": torch.ones(B, L),
    }

    models = {
        "Original_AggNet (APNet)": APNet(embedding_dim=D, aaindex_dim=12, hidden_dim=256),
        "ESM2_MLP": ESM2MLPBaseline(embedding_dim=D, hidden_dims=(512, 128)),
        "Standard_Transformer (12L, MHSA)": TransformerBaseline(input_dim=D, hidden_dim=512, num_layers=12, num_heads=8, head_dim=64),
        "GQA (12L, 8Q, 2KV)": GQABaseline(input_dim=D, hidden_dim=512, num_layers=12, query_heads=8, kv_heads=2, head_dim=64),
        "HyperGQE (12L, Rank-16)": HyperAggNet(seq_dim=D, hidden_dim=512, num_layers=12, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=False, use_structure=False),
        "Full_HyperAggNet (12L, Multimodal)": HyperAggNet(seq_dim=D, hidden_dim=512, num_layers=12, query_heads=8, kv_heads=2, head_dim=64, rank=16, use_aaindex=True, use_structure=True),
    }

    efficiency_records = []

    for name, model in models.items():
        print(f"Benchmarking efficiency for {name}...")
        # Adapt inputs to model forward signatures
        mod_input = {k: v for k, v in sample_input.items() if k in model.forward.__code__.co_varnames}
        res = measure_model_efficiency(model, mod_input, warmup_runs=10, benchmark_runs=50, device=device)
        res["Model"] = name
        efficiency_records.append(res)
        print(f"   Params: {res['total_parameters']:,} | Latency: {res['latency_ms']} ms | Throughput: {res['throughput_seq_per_sec']} seq/s | VRAM: {res['peak_vram_mb']} MB")

    eff_df = pd.DataFrame(efficiency_records)
    # Reorder columns
    cols = ["Model", "total_parameters", "trainable_parameters", "estimated_flops", "latency_ms", "throughput_seq_per_sec", "peak_vram_mb"]
    eff_df = eff_df[cols]

    csv_path = tables_dir / "efficiency_benchmark.csv"
    eff_df.to_csv(csv_path, index=False)
    print(f"\nEfficiency benchmark saved to: {csv_path}")
    return eff_df


if __name__ == "__main__":
    run_efficiency_benchmarks()
