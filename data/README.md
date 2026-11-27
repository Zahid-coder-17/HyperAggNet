# HyperAggNet Data Directory

This directory stores raw, processed, and partitioned data for protein aggregation research.

## Structure
- `raw/`: Unprocessed sequence FASTA files, raw AAindex database tables, and PDB/AlphaFold structure coordinates.
- `processed/`: Canonical datasets with validated amino acid strings, generated AAindex vectors, structural RSA/secondary structure features, and cached embeddings.
- `splits/`: Deterministic sequence and cluster-aware train/validation/test splits preventing homologous leakage:
  - `hex1279.csv`: Primary training set for APNet (1279 hexapeptides: 504 amyloid, 775 non-amyloid).
  - `hex142.csv`: Independent test set (142 hexapeptides: 51 amyloid, 91 non-amyloid).
  - `apr_train.csv`, `apr_test.csv`: Protein sequences with residue-level APR ground-truth masks split by CD-HIT / pairwise identity $\le 30\%$.

## Attribution & Licenses
- CPAD 2.0 / WALTZ-DB 2.0: Amyloid hexapeptide datasets.
- AAindex Database (Kawashima et al.): Amino acid property metrics.
- AlphaFold Protein Structure Database: Structural coordinates.
