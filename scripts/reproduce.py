"""One-command full reproduction script for HyperAggNet experiments."""

import sys
import subprocess
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


def run_cmd(cmd: list):
    print(f"\n>>> Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(repo_root))
    if res.returncode != 0:
        print(f"Error executing command: {' '.join(cmd)}")
        sys.exit(res.returncode)


def main():
    print("=" * 80)
    print("REPRODUCING HYPERAGGNET RESEARCH SUITE")
    print("=" * 80)

    # 1. Prepare data
    run_cmd([sys.executable, "hyperaggnet/scripts/prepare_data.py"])

    # 2. Validate data
    run_cmd([sys.executable, "hyperaggnet/scripts/validate_data.py"])

    # 3. Run unit tests
    run_cmd([sys.executable, "-m", "pytest", "hyperaggnet/tests/", "-v"])

    # 4. Architecture comparisons
    run_cmd([sys.executable, "hyperaggnet/experiments/train_all.py"])

    # 5. Ablations
    run_cmd([sys.executable, "hyperaggnet/experiments/run_ablation.py"])

    # 6. Efficiency
    run_cmd([sys.executable, "hyperaggnet/experiments/run_efficiency.py"])

    # 7. Statistical & generalization benchmarks
    run_cmd([sys.executable, "hyperaggnet/experiments/run_benchmarks.py"])

    # 8. Publication figures
    run_cmd([sys.executable, "hyperaggnet/scripts/generate_figures.py"])

    print("\n" + "=" * 80)
    print("REPRODUCTION COMPLETE: All experiments, tables, and figures generated.")
    print("=" * 80)


if __name__ == "__main__":
    main()
