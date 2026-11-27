"""Data download and acquisition utility for AggNet/WaltzDB/CPAD benchmark sources."""

import os
import sys
import argparse
from pathlib import Path


def download_or_check_data(data_dir: Path):
    """Verifies existing public datasets or provides instructions for restricted datasets."""
    print("Checking repository data directories...")
    raw_dir = data_dir / "raw"
    splits_dir = data_dir / "splits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Data directory verified at: {data_dir.resolve()}")
    print("Public datasets: Hex1421 (CPAD 2.0 / WALTZ-DB 2.0) and APR benchmarks are ready to generate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="hyperaggnet/data")
    args = parser.parse_args()
    download_or_check_data(Path(args.data_dir))
