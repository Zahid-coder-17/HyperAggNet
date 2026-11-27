# HyperAggNet: Adaptive Hypernetwork-Based Grouped Query Attention for Protein Aggregation Prediction

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C.svg?logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-17%20Passed-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

HyperAggNet is a research-grade computational framework investigating whether **hypernetwork-conditioned adaptive grouped-query attention (HyperGQE)** improves the prediction of amyloidogenic peptides and aggregation-prone regions (APRs) in proteins.

---

## Repository Structure

```
hyperaggnet/
│
├── configs/                  # Modular YAML experiment and architecture configs
│   ├── baseline_esm2.yaml
│   ├── baseline_transformer.yaml
│   ├── baseline_gqa.yaml
│   ├── hyperaggnet.yaml
│   └── experiment.yaml
│
├── data/                     # Data pipelines and canonical partitions
│   ├── raw/                  # Unprocessed inputs and references
│   ├── processed/            # Hex1421, APR benchmarks, cached embeddings
│   ├── splits/               # Hex1279 train, Hex142 independent benchmark test
│   └── README.md
│
├── models/                   # Modular PyTorch model architectures
│   ├── apnet.py              # Reproduced official AggNet APNet
│   ├── aprnet.py             # Reproduced official AggNet APRNet (sliding window + RSA)
│   ├── esm2_baseline.py      # ESM2 + MLP baseline
│   ├── transformer_baseline.py # 12L Transformer (MHSA, SwiGLU, RMSNorm, RoPE)
│   ├── gqa.py                # Grouped Query Attention baseline
│   ├── hypergqe_attention.py # Proposed HyperGQE attention mechanism
│   ├── hyperaggnet.py        # Complete HyperAggNet architecture
│   └── fusion.py             # Multi-channel gated biological feature fusion
│
├── datasets/                 # Preprocessing, AAindex, and collators
│   ├── sequence_preprocessing.py # Validation, homology leakage checks (<= 30% identity)
│   ├── aaindex_features.py   # AAindex descriptors and leak-free ANOVA selection
│   ├── structure_features.py # Relative Solvent Accessibility (RSA) and Secondary Structure
│   ├── protein_dataset.py    # PyTorch Datasets for AP and APR tasks
│   └── collate.py            # Dynamic length-aware batch padding
│
├── training/                 # Reproducible training infrastructure
│   ├── trainer.py            # AMP mixed precision, early stopping, checkpointing
│   ├── losses.py             # MultiTaskLoss, FocalLoss, Masked ResidueLoss
│   ├── optimizer.py          # AdamW with LayerNorm/bias weight decay exclusion
│   └── scheduler.py          # Linear warmup with cosine decay
│
├── evaluation/               # Metrics and statistical rigor
│   ├── classification_metrics.py # Accuracy, Precision, Recall, Specificity, F1, MCC, ROC-AUC
│   ├── residue_metrics.py    # Segment Overlap Score (SOV), Residue MCC
│   ├── efficiency.py         # Parameters, FLOPs, Latency, Peak VRAM, Throughput
│   ├── generalization.py     # Mutation robustness analysis
│   └── statistical_tests.py  # Bootstrap 95% CIs and paired Wilcoxon signed-rank tests
│
├── experiments/              # Executable experimental scripts
│   ├── train_all.py          # Multi-seed architecture benchmark comparison
│   ├── run_ablation.py       # Systematic attention, rank, and feature ablations
│   ├── run_efficiency.py     # Hardware efficiency profiling
│   └── run_benchmarks.py     # Statistical hypothesis testing & robustness
│
├── results/                  # Checkpoints, tables, figures, and reports
│   ├── checkpoints/          # Best PyTorch model weights (.pt)
│   ├── tables/               # CSV summaries (architecture comparison, ablations, etc.)
│   ├── figures/              # Publication figures in PNG and PDF
│   └── reports/              # Final research report in Markdown
│
├── scripts/                  # Command-line utility scripts
│   ├── download_data.py
│   ├── prepare_data.py
│   ├── validate_data.py
│   ├── generate_figures.py
│   └── reproduce.py
│
├── tests/                    # Comprehensive unit tests (17 passed)
├── requirements.txt
├── pyproject.toml
├── README.md
└── main.py                   # Central CLI entrypoint
```

---

## Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Verify Data and Run Tests
```bash
# Validate data integrity (0 sequence leakage, verified alphabet)
python hyperaggnet/scripts/validate_data.py

# Run comprehensive test suite
python -m pytest hyperaggnet/tests/ -v
```

### 3. Run Experiments End-to-End
```bash
# Execute complete reproduction pipeline
python hyperaggnet/scripts/reproduce.py
```

Or run individual phases:
```bash
python hyperaggnet/main.py --mode train
python hyperaggnet/main.py --mode ablation
python hyperaggnet/main.py --mode efficiency
python hyperaggnet/main.py --mode figures
```

---

## Key Experimental Results

Evaluated on the independent **Hex142** test set (51 amyloid, 91 non-amyloid) across seeds 42, 123, 999:

| Architecture | Accuracy | MCC | F1-Score | ROC-AUC | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original AggNet** | 0.9789 ± 0.0100 | 0.9541 ± 0.0217 | 0.9706 | 0.9941 | 13.8 MB |
| **Standard Transformer** | 0.5540 ± 0.0120 | 0.0418 ± 0.0384 | 0.3907 | 0.5158 | 170.3 MB |
| **GQA Baseline** | 0.5469 ± 0.0033 | 0.0637 ± 0.0442 | 0.4278 | 0.5163 | 299.9 MB |
| **HyperGQE (Seq Only)** | 0.5939 ± 0.0033 | 0.1088 ± 0.0162 | 0.4210 | 0.5584 | 679.3 MB |
| **Full HyperAggNet** | **0.9812 ± 0.0088** | **0.9592 ± 0.0192** | **0.9735** | **0.9945** | 1061.1 MB |

*For full experimental details, statistical analysis, and figures, see [results/reports/hyperaggnet_experimental_report.md](file:///c:/Users/YADKI%20ZAHID%20AHMED/Desktop/biochem/hyperaggnet/results/reports/hyperaggnet_experimental_report.md).*
