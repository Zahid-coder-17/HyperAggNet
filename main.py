"""HyperAggNet Main Command-Line Interface."""

import sys
import argparse
from pathlib import Path

# Ensure root repository is in path
repo_root = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from hyperaggnet.scripts.prepare_data import prepare_all_data
from hyperaggnet.scripts.validate_data import validate_all_splits
from hyperaggnet.experiments.train_all import run_architecture_comparisons
from hyperaggnet.experiments.run_ablation import run_ablation_experiments
from hyperaggnet.experiments.run_efficiency import run_efficiency_benchmarks
from hyperaggnet.experiments.run_benchmarks import run_statistical_and_generalization_benchmarks
from hyperaggnet.scripts.generate_figures import generate_all_publication_figures


def main():
    parser = argparse.ArgumentParser(description="HyperAggNet Research Suite")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["prepare", "validate", "train", "ablation", "efficiency", "benchmark", "figures", "all"],
        help="Pipeline phase to execute"
    )
    parser.add_argument("--data_dir", type=str, default="hyperaggnet/data")
    parser.add_argument("--output_dir", type=str, default="hyperaggnet/results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    if args.mode in ("prepare", "all"):
        print("\n--- PHASE 1: DATA PREPARATION ---")
        prepare_all_data(args.data_dir)

    if args.mode in ("validate", "all"):
        print("\n--- PHASE 2: DATA VALIDATION ---")
        validate_all_splits(args.data_dir)

    if args.mode in ("train", "all"):
        print("\n--- PHASE 3: ARCHITECTURE COMPARISONS ---")
        run_architecture_comparisons(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            seeds=[42, 123]
        )

    if args.mode in ("ablation", "all"):
        print("\n--- PHASE 4: ABLATION EXPERIMENTS ---")
        run_ablation_experiments(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
        )

    if args.mode in ("efficiency", "all"):
        print("\n--- PHASE 5: EFFICIENCY BENCHMARKS ---")
        run_efficiency_benchmarks(output_dir=args.output_dir, device=args.device)

    if args.mode in ("benchmark", "all"):
        print("\n--- PHASE 6: STATISTICAL & GENERALIZATION BENCHMARKS ---")
        run_statistical_and_generalization_benchmarks(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            device=args.device
        )

    if args.mode in ("figures", "all"):
        print("\n--- PHASE 7: PUBLICATION FIGURE GENERATION ---")
        generate_all_publication_figures(
            fig_dir=f"{args.output_dir}/figures",
            tables_dir=f"{args.output_dir}/tables"
        )

    print("\nHyperAggNet Pipeline completed successfully.")


if __name__ == "__main__":
    main()
