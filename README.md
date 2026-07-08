# Binary Particle Detection (PyTorch MLPs)

Feedforward neural networks for Higgs boson signal vs. background classification on the [UCI HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) dataset (11 million rows, 28 kinematic features). Eight MLP configurations were trained: five increasing ReLU depth/width ladders and three activation ablations at `[128, 64]`. All runs use validation early stopping and a held-out 20k test set.

**License:** [MIT](LICENSE)

## Results

Headline metrics come from the completed full run on UCI HIGGS (`artifacts/section2_results.json`). The `--quick` smoke mode uses smaller subsamples and is not comparable.

| Run | Hidden layers | Activation | Test accuracy | Train time (s) |
|-----|---------------|------------|---------------|----------------|
| S1_1x32 | [32] | ReLU | 0.7270 | 525 |
| S2_1x64 | [64] | ReLU | 0.7353 | 525 |
| S3_2x128_64 | [128, 64] | ReLU | 0.7613 | 1381 |
| S4_3x256_128_64 | [256, 128, 64] | ReLU | 0.7674 | 1882 |
| **S5_4x512_256_128_64** | [512, 256, 128, 64] | **ReLU** | **0.7712** | 1530 |
| Act_ReLU | [128, 64] | ReLU | 0.7586 | 1309 |
| Act_Tanh | [128, 64] | Tanh | 0.7504 | 1140 |
| Act_GELU | [128, 64] | GELU | 0.7598 | 1127 |

**Best:** S5_4x512_256_128_64 (0.7712 test accuracy). **Worst:** S1_1x32 (0.7270).

The UCI HIGGS file contains 11 million labeled rows with approximately balanced classes. Evaluation uses a stratified 2M-row training pool with 1.92M fit rows, 80k validation, and a 20k held-out test set. Tuning and model selection use validation loss on the 80k validation split; headline metric is test accuracy. Confusion matrices load saved checkpoints from the main training run (no separate retrain).

## Pipeline

```mermaid
flowchart LR
  CSV[HIGGS.csv] --> IO[Streaming load + stratified indices]
  IO --> SPLIT[2M pool / 20k test; 1.92M fit / 80k val]
  SPLIT --> NORM[Z-score on fit only]
  NORM --> TRAIN[8 MLP runs + early stopping]
  TRAIN --> EVAL[Test metrics + figures]
```

**Design choices**

- **Stratified splits** preserve class balance in train-pool, validation, and test.
- **Z-score normalization** is fit on the 1.92M fit subset only; validation and test use the same transform.
- **Early stopping** on validation loss (patience 5, min delta 1e-4) with best-weight restore; ties on flat loss prefer higher validation accuracy.
- **BCEWithLogitsLoss** with a single output logit; Adam (lr 1e-3, weight decay 1e-5), batch size 8192, ReduceLROnPlateau scheduler.
- **Dropout** (0.1) on S3 through S5 and all activation ablations; S1 and S2 omit dropout to preserve a clear underfit baseline.
- **Architecture ladder** increases capacity monotonically; activation study fixes width at `[128, 64]`.
- **S1 and S2** use a 30-epoch cap; deeper runs allow up to 60 epochs.

## Key figures

![Accuracy vs training time](figures/accuracy_vs_training_time.png)

![Size ladder](figures/size_ladder_accuracy_time.png)

![Activation study](figures/activation_study.png)

![Confusion matrix, best model](figures/confusion_matrix_best.png)

## Quick start

**Requirements:** Python 3.10+ (tested on 3.13). Full pipeline runtime is about 1 to 2.5 hours on GPU with mixed precision (hardware-dependent); smoke test completes in minutes.

```bash
git clone https://github.com/Rhines7/particle-detection-mlp-pytorch.git
cd particle-detection-mlp-pytorch
pip install -r requirements.txt
```

### 1. Set up data

Download UCI HIGGS into `data/HIGGS.csv` (see [data/README.md](data/README.md)).

```bash
python -c "from particle.config import resolve_data_path; p=resolve_data_path(); print('OK' if p.is_file() else 'Missing data:', p)"
```

### 2. Run the pipeline

```bash
# Full protocol (8 models; GPU recommended)
python particle_detector.py

# Reuse prepared arrays after first prep
python particle_detector.py --skip-prep

# Smoke test: 200k-row subsample, 2 models, 5 epochs max
python particle_detector.py --quick

# Regenerate figures from committed JSON only (no training)
python particle_detector.py --figures-only
```

### 3. Read the report

Written report: [docs/report.tex](docs/report.tex) · compiled PDF: [docs/report.pdf](docs/report.pdf)

## Project structure

```text
particle-detection-mlp-pytorch/
├── particle_detector.py      # Entry script (thin facade)
├── particle_detector.ipynb   # Phase tour (imports entry script only)
├── particle/                 # Implementation package
├── artifacts/                # Committed JSON/CSV metrics; local .npy caches gitignored
├── figures/                  # PNG outputs
├── docs/                     # LaTeX report
├── data/README.md            # HIGGS download and setup
└── tests/                    # Optional smoke tests
```

| Path | Description |
|------|-------------|
| `particle_detector.py` | Public API re-exports and `python particle_detector.py` entry |
| `particle/` | Config, streaming I/O, preprocessing, PyTorch models, viz, pipeline |
| `artifacts/section2_results.json` | Full-run test metrics for all eight models |
| `artifacts/section3_hyperparameter_table.csv` | Hyperparameters and timing per run |
| `figures/` | PNG plots for README and report |
| `docs/report.tex` | LaTeX write-up |
| `data/README.md` | UCI HIGGS download and verify |

## Tech stack

Python · PyTorch · NumPy · scikit-learn · matplotlib

## Limitations

- Full training is hardware-dependent; wall-clock times in the results table are from one CPU reference run.
- Tabular MLPs reach about 77% test accuracy on this split of HIGGS with a 2M-row training pool; this is a controlled architecture study, not a literature SOTA benchmark.
- Raw data (~8 GB) is not in the repository.

## Author

Robert Hines (2026)
