# TrustSEA-ST

Official implementation for **TrustSEA-ST: Target-Conditioned Spatial Evidence Correction for H&E-Based Virtual Spatial Transcriptomics**.

<p align="center">
  <img src="assets/framework.png" alt="TrustSEA-ST Architecture" width="95%">
</p>

## Overview

TrustSEA-ST predicts spatially resolved gene expression from routine hematoxylin and eosin (H&E) whole-slide histology by decomposing prediction into an explicit spatial base estimate and a target-conditioned contextual residual correction, constrained by a multi-source biological prior scaffold and paired with post hoc gene-wise conformal calibration:

- **Spatial encoding backbone**: Frozen pathology foundation encoder ([PathDINO](src/trustsea_st/external/pathdino/PathDino.py), $224\times224 \to 384$-D) projected to $1024$-D, augmented with learnable 2D spot coordinates and encoded by 12 Transformer layers, 6 GraphSAGE layers (mean aggregation), and a 2-layer LSTM jumping-knowledge (JKNet) aggregation to produce $h_i \in \mathbb{R}^{1024}$ and base estimate $\hat{y}_i^{\mathrm{base}} = D_{\mathrm{base}}(h_i)$.
- **Target-conditioned evidence allocation & residual correction**: Conditioned on a center-derived global PathDINO query $q_i = h_i^{\mathrm{global}}$, two independent 2-layer, 16-head cross-attention branches aggregate the target representation $T_i=\{h_i\}$ and validity-masked $5\times5$ neighboring microenvironment tokens $H_i^{\mathrm{micro}}$ into an explicit expression residual $\Delta\hat{y}_i^{\mathrm{evi}}$, updating the base estimate with fixed strength $\alpha_{\mathrm{evi}}=0.25$.
- **Biological prior scaffold**: Gene2Vec, STRING, MSigDB, and Gene Ontology similarity matrices are fused (fixed coefficients $0.2, 0.8, 0.2, 0.2$), sparsified ($\tau = 0.282$, row-wise top-$k$ $= 75/39/7$ for HER2ST/DLPFC/cSCC + self-loops), and propagated via a 1-layer GAT before fusing with the image-side estimate ($\beta = 0.531$).
- **Gene-wise conformal calibration**: Model-agnostic post hoc calibration on held-out calibration residuals produces gene-wise $90\%$ prediction intervals $[\hat{y}_{i,g}-q_g, \hat{y}_{i,g}+q_g]$ and confidence scores $c_g = 1/(2q_g+\epsilon)$.

## Repository Structure

```text
TrustSEA-ST/
├── assets/
│   └── framework.png                              # Architecture overview figure
├── configs/
│   └── paper_defaults.txt                         # Fixed configuration hyperparameters
├── scripts/
│   ├── run_revision_fold.py                       # Leakage-controlled train/val/cal/test entry point
│   ├── train_trustsea_st.py                       # Section-level training entry point
│   ├── run_external_revision_checkpoint.py        # External 10x Genomics breast cancer test evaluation
│   ├── calibrate_genewise_conformal.py            # Gene-wise conformal calibration & selective metrics
│   ├── evaluate_x2_ablation.py                    # Controlled inference-time evidence perturbations
│   ├── evaluate_x3_prior_sensitivity.py           # Prior-weight sensitivity evaluation
│   ├── benchmark_x4_compute.py                    # Compute/memory throughput profiler
│   └── ...                                        # Aggregation, plotting, and protocol test scripts
├── src/trustsea_st/
│   ├── model.py & models/core.py                  # TrustSEA-ST model, dual-branch CA, losses
│   ├── evidence_allocation.py                     # Target, 5x5 masked neighbor, and center-query paths
│   ├── biological_prior.py & knowledge/           # Multi-source prior graph builder & GAT predictor
│   ├── calibration/gene_wise_conformal/           # Gene-wise conformal calibration pipeline
│   ├── revision_protocol.py & external_bc.py      # Dataset split manifests & external test adapters
│   └── _compat/                                   # Internal dataset, GraphSAGE, ZINB & PathDINO utils
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

> **Note**: This repository does not redistribute datasets, pretrained PathDINO weights, precomputed feature caches, or biological knowledge-base raw dumps. Please download them from their respective public sources and pass paths via CLI arguments.

## Installation

Python $\ge 3.10$ is recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

## Data & External Resources

1. **Spatial Transcriptomics Benchmarks**:
   - **HER2ST** (`her2st`): [almaan/her2st](https://github.com/almaan/her2st)
   - **DLPFC** (`dlpfc`): Bioconductor `spatialLIBD`
   - **cSCC** (`cscc`): NCBI GEO `GSE144239`
   - **External Test Sections**: 10x Genomics Human Breast Cancer (Block A Section 1 & Section 2)
2. **Pathology Backbone**: Pretrained PathDINO weights (default path `checkpoints/PathDino512.pth` in `config.py`) and [PathDino.py](src/trustsea_st/external/pathdino/PathDino.py).
3. **Biological Prior Databases**: Gene2Vec embeddings, STRING v12.0 links/aliases (with gene-symbol-to-ENSP map), MSigDB (`c2.cp.v2025.1.Hs`), and Gene Ontology (`go-basic.obo` + human `goa_human.gaf`).

Precomputed PathDINO evidence embeddings under `--evidence-embedding-root` follow:

```text
<evidence-embedding-root>/
├── neighbor/pathdino/<sample_id>.h5
└── global/pathdino/<sample_id>.h5
```

## Usage

### 1. Train & Evaluate a Section Fold

**Standard LOSO entry point** (matches the main paper defaults: 400 epochs, early-stopping patience 30, LR `1e-5`):

```bash
python scripts/train_trustsea_st.py \
  --dataset her2st \
  --fold 0 \
  --epochs 400 \
  --seed 12000 \
  --gpu 0 \
  --output-dir results/trustsea_st \
  --evidence-embedding-root path/to/pathdino_embeddings \
  --pathdino-weights-path path/to/PathDino512.pth \
  --biological-db-root path/to/biological_database \
  --goa-gaf-path path/to/goa_human.gaf \
  --msigdb-gmt-path path/to/c2.cp.v2025.1.Hs.symbols.gmt \
  --string-gene2protein-map-path path/to/gene2protein_symbol_to_ensp.tsv
```

**Disjoint four-role entry point** (mutually exclusive train / validation / calibration / test sections, used in the six-section confidence-stratified analysis):

```bash
python scripts/run_revision_fold.py \
  --dataset her2st \
  --test-index 0 \
  --epochs 100 \
  --early-stop-patience 20 \
  --seed 12000 \
  --gpu 0 \
  --output-dir results/her2st_fold0 \
  --evidence-embedding-root path/to/pathdino_embeddings \
  --pathdino-weights-path path/to/PathDino512.pth \
  --pathdino-code-path src/trustsea_st/external/pathdino/PathDino.py \
  --biological-db-root path/to/biological_database \
  --goa-gaf-path path/to/goa_human.gaf \
  --msigdb-gmt-path path/to/c2.cp.v2025.1.Hs.symbols.gmt \
  --string-gene2protein-map-path path/to/gene2protein_symbol_to_ensp.tsv
```

Default hyperparameters matching the manuscript are documented in [configs/paper_defaults.txt](configs/paper_defaults.txt) and [src/trustsea_st/config.py](src/trustsea_st/config.py).

### 2. Gene-Wise Conformal Calibration

```bash
python scripts/calibrate_genewise_conformal.py \
  --calibration-run-dir path/to/calibration_fold_outputs \
  --test-run-dir path/to/test_fold_outputs \
  --output-dir results/trustsea_st_conformal
```

### 3. External Same-Block Test Evaluation

Evaluate a frozen HER2ST checkpoint strictly for testing on the two external 10x Genomics breast cancer sections:

```bash
python scripts/run_external_revision_checkpoint.py --help
```

### 4. Protocol Self-Tests

```bash
python scripts/test_revision_protocol.py
python scripts/test_external_bc_protocol.py
```

## Citation

If you find this code useful in your research, please consider citing our work:

```bibtex
@article{zhang2026trustseast,
  title={TrustSEA-ST: Target-Conditioned Spatial Evidence Correction for H\&E-Based Virtual Spatial Transcriptomics},
  author={Zhang, Peng and Luo, Yikai and Zhang, Jiarui and Shan, Hongming and Wang, Wenjian},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  note={Under review}
}
```
