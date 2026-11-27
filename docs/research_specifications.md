# Technical Reproduction & Research Specification: HyperAggNet

## 1. Technical Reproduction Specification (AggNet Baseline)

### 1.1 Source Reference
- **Paper**: "AggNet: Advancing protein aggregation analysis through deep learning and protein language model" (*Protein Science*, 2025; PMCID: PMC11751882).
- **Official Repository**: `https://github.com/Hill-Wenka/AggNet`
- **Core Modules**:
  1. **APNet**: Binary classification for amyloid vs. non-amyloid peptides (primarily hexapeptides).
  2. **APRNet**: Residue-level aggregation-prone region (APR) identification on full proteins.

### 1.2 Architectural Reconstruction of APNet
- **Input Channels**:
  - **ESM-2 Embeddings**: `esm2_t33_650M_UR50D` representation (1280 dimensions per residue). For hexapeptides, representations are pooled into a single 1280-dimensional peptide vector.
  - **Physicochemical Properties (AAindex)**: Amino acid descriptors from the AAindex database (566 index properties). 
  - **ANOVA Feature Selection**: One-way ANOVA performed exclusively on the training split to select top non-redundant informative physicochemical dimensions.
  - **Dimensionality Matching & Fusion**: AAindex features are projected via a dedicated MLP to match the embedding dimension $D=1280$. Fused via element-wise addition with residual connection:
    $$F_{fused} = F_{ESM} + \text{MLP}_{phys}(F_{AAindex})$$
  - **Classification Head**: Multi-layer perceptron (Linear(1280, 256) $\to$ BatchNorm/LayerNorm $\to$ ReLU $\to$ Dropout(0.2) $\to$ Linear(256, 1) $\to$ Sigmoid) predicting amyloid propensity score $P \in [0, 1]$.

### 1.3 Architectural Reconstruction of APRNet
- **Sliding-Window Hexapeptide Evaluation**: For a sequence of length $L$, sliding 6-mer windows $W_i = S[i : i+6]$ are extracted for $i \in [0, L-6]$.
- **Propensity Profile**: Each 6-mer is scored by APNet to yield propensity profile $P_{AP}(i)$. Residue-level aggregation scores are aggregated across overlapping windows (e.g. max or mean pooling).
- **Structural Channel**: AlphaFold2 predicted structures or DSSP-derived Relative Solvent Accessibility (RSA) and secondary structure annotations. Residues buried within stable folds with low RSA are less prone to aggregate unless exposed.
- **Fusion**: Sequential aggregation propensity is gated by structural accessibility:
  $$P_{APR}(i) = \sigma(W_{seq} P_{AP}(i) + W_{struct} \text{RSA}(i) + b)$$
  followed by peak/threshold detection for continuous APR segments ($\ge 5$ residues).

### 1.4 Documented Deviations & Adaptations
1. **ESM-2 Variant Flexibility**: While AggNet defaults to `esm2_t33_650M_UR50D`, the framework supports `esm2_t12_35M_UR50D` and cached 650M embeddings to ensure deterministic execution within 6GB VRAM bounds.
2. **Feature Imputation & Standardization**: Rigorous training-set-only fit for ANOVA and Z-score normalization to prevent test set leakage.

---

## 2. Dataset Inventory

### 2.1 Peptide-Level Amyloid Classification (AP Dataset)
- **Primary Benchmark**: `Hex1421` dataset derived from CPAD 2.0 and WALTZ-DB 2.0.
  - **Hex1279**: Training & validation split (1,279 experimentally verified hexapeptides: 504 positive amyloid-forming, 775 negative non-amyloid).
  - **Hex142**: Independent test set (142 hexapeptides: 51 amyloid, 91 non-amyloid).
- **Validation**: 5-fold cross-validation on Hex1279, stratified by label.

### 2.2 Protein-Level Aggregation-Prone Region Identification (APR Dataset)
- **Benchmark Sequences**: Curated protein sequences with experimentally verified APRs (e.g., AmyLoad, WaltzDB proteins, α-synuclein, Tau repeat domain, Aβ42, Superoxide dismutase 1 (SOD1), PrP, p53 core domain).
- **Annotations**: Per-residue binary ground-truth labels ($y_i \in \{0, 1\}$).
- **Homology Splitting**: Sequence-identity clustering at 30% sequence identity threshold using pairwise alignments to guarantee zero homologous leakage between training and testing proteins.

---

## 3. Baseline Architecture Specification

1. **Original AggNet**:
   - Re-implementation faithful to He et al. (2025).
   - ESM2 (1280-dim) + ANOVA-selected AAindex + residual element-wise fusion + MLP head.
2. **ESM2 + MLP**:
   - ESM2 backbone (frozen and fine-tuned modes).
   - Per-residue and sequence-pooled representations fed to a 2-layer MLP head.
3. **Standard Transformer Baseline**:
   - 12 layers, hidden dimension $D=512$, $H=8$ heads ($d_h=64$).
   - Standard Multi-Head Self-Attention (MHSA).
   - SwiGLU feed-forward network ($d_{ff} = \frac{8}{3} D \approx 1365$).
   - RMSNorm pre-normalization.
   - Rotary Position Embeddings (RoPE).
4. **Grouped Query Attention (GQA) Baseline**:
   - Same depth (12 layers) and hidden dimension ($D=512$).
   - Query heads: $H_Q=8$; Key/Value heads: $H_{KV}=2$ ($d_h=64$).
   - KV sharing factor: $G = H_Q / H_{KV} = 4$.
   - SwiGLU, RMSNorm, RoPE.

---

## 4. HyperAggNet Implementation Plan

### 4.1 HyperGQE Attention Mechanism
- **Residue representations**: $X \in \mathbb{R}^{B \times L \times D}$.
- **Protein-level context**: $z = \text{Pool}(X) \in \mathbb{R}^{B \times D}$, supporting:
  - Mean pooling across non-padded residues.
  - Multi-Head Attention pooling with learned queries.
- **Adaptive Query Modulation**:
  For each query head $h \in \{1, \dots, H_Q\}$:
  $$\Delta Q_h = (X U_h)(z V_h)$$
  where $U_h \in \mathbb{R}^{D \times r}$, $V_h \in \mathbb{R}^{D \times (r \cdot d_h)}$, with rank $r=16$.
  Tensor contraction produces $\Delta Q_h \in \mathbb{R}^{B \times L \times d_h}$.
  $$Q'_h = Q_h + \alpha_h \Delta Q_h$$
  where $\alpha_h$ is a learnable or hypernetwork-generated scale factor initialized to small values (e.g., $10^{-2}$) for stable training convergence.
- **Grouped KV Attention**:
  - Keys and values projected to $H_{KV}=2$ heads: $K \in \mathbb{R}^{B \times H_{KV} \times L \times d_h}$, $V \in \mathbb{R}^{B \times H_{KV} \times L \times d_h}$.
  - Query heads partitioned into groups of size $G = H_Q / H_{KV} = 4$.
  - Scaled dot-product attention computed without allocating replicated full-size $H_Q$ KV tensors.

### 4.2 Multi-Channel Biological Fusion
- **Channel 1 (Sequence)**: Token embeddings / ESM2 representations.
- **Channel 2 (Physicochemical)**: 566 AAindex descriptors + charge + hydropathy, projected via MLP.
- **Channel 3 (Structure)**: Relative Solvent Accessibility (RSA) and predicted secondary structure.
- **Gated Cross-Modal Fusion**: Residual gating layer balancing sequence and biophysical priors.

### 4.3 Multi-Task Prediction Heads
- **AP Head**: Global sequence pooling $\to$ MLP $\to$ Logits / Propensity.
- **APR Head**: Residue-level projection $\to$ 1D depthwise convolution for local neighborhood aggregation $\to$ Per-residue binary logits.

---

## 5. Compute Feasibility Assessment

### 5.1 Hardware Environment
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (6.0 GB VRAM).
- **Host OS**: Windows (PowerShell 7+ / PyTorch 2.11.0+cu128).

### 5.2 Memory Budgeting & Safety Strategy
- **Peak VRAM Limit**: 6.0 GB ($< 5.0$ GB target utilization to prevent Windows desktop DWM crashes).
- **Execution Strategy**:
  1. **Pre-computed & Cached ESM2 Embeddings**: Embeddings are computed in FP16 batched mode and cached to disk (`.pt` files). Training HyperAggNet, GQA, and Transformer models on cached embeddings requires $< 1.5$ GB VRAM even with batch size 32.
  2. **Mixed Precision (AMP)**: `torch.cuda.amp.autocast(dtype=torch.float16)` used during all training passes.
  3. **Gradient Checkpointing & Dynamic Padding**: Sequences in each batch are padded only to the maximum sequence length in that batch rather than a global fixed maximum, drastically reducing attention matrix memory ($O(L^2)$).
  4. **Gradient Accumulation**: Allows effective batch size of 64 or 128 while keeping physical batch size at 16 or 32.
