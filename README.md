# Binary Particle Detection (PyTorch MLPs)

Feedforward neural networks for binary particle detection from 28 tabular features (`f0`–`f26`, `mass`) on a seven-million-row labeled dataset. Eight MLP configurations—five increasing ReLU depth/width ladders plus three activation ablations at `[128, 64]`—are trained with validation early stopping and evaluated on a held-out 20k test set.

## Results (full protocol)

Headline metrics below come from the completed full run (`artifacts/section2_results.json`). The `--quick` smoke mode uses smaller subsamples and is not comparable.

| Run | Hidden layers | Activation | Test accuracy | Train time (s) |
|-----|---------------|------------|---------------|----------------|
| S1_1x32 | [32] | ReLU | 0.8716 | 381 |
| S2_1x64 | [64] | ReLU | 0.8737 | 356 |
| S3_2x128_64 | [128, 64] | ReLU | 0.8794 | 214 |
| S4_3x256_128_64 | [256, 128, 64] | ReLU | 0.8818 | 233 |
| S5_4x512_256_128_64 | [512, 256, 128, 64] | ReLU | 0.8815 | 205 |
| Act_ReLU | [128, 64] | ReLU | 0.8817 | 400 |
| Act_Tanh | [128, 64] | Tanh | 0.8798 | 372 |
| **Act_GELU** | [128, 64] | **GELU** | **0.8834** | 388 |

**Best:** Act_GELU (0.8834 test accuracy). **Worst:** S1_1x32 (0.8716).

Confusion matrices (Section 3 retrain): GELU overall accuracy 0.8826; S1 overall 0.8703—slightly below the JSON table due to run-to-run variance.

## Pipeline

```mermaid
flowchart LR
  CSV[all_train.csv] --> IO[Streaming load + stratified indices]
  IO --> SPLIT[800k pool / 20k test; 720k fit / 80k val]
  SPLIT --> NORM[Z-score on fit only]
  NORM --> TRAIN[8 MLP runs + early stopping]
  TRAIN --> EVAL[Test metrics + figures]
```

## Design choices

- **Stratified splits** preserve ~50/50 class balance in train-pool, validation, and test.
- **Z-score normalization** is fit on the 720k fit subset only; validation and test use the same transform.
- **Early stopping** on validation loss (patience 5, min delta 1e-4) with best-weight restore.
- **BCEWithLogitsLoss** with a single output logit; Adam (lr 1e-3, weight decay 1e-5), batch size 4096.
- **Architecture ladder** increases capacity monotonically; activation study fixes width at `[128, 64]`.

## Figures

![Accuracy vs training time](figures/accuracy_vs_training_time.png)

![Size ladder](figures/size_ladder_accuracy_time.png)

![Activation study](figures/activation_study.png)

![Confusion matrix — best model](figures/confusion_matrix_best.png)

Full write-up: [docs/report.tex](docs/report.tex) (compile with `pdflatex` in `docs/` for PDF)

## Quick start

```bash
git clone https://github.com/Rhines7/particle-detection-mlp-pytorch.git
cd particle-detection-mlp-pytorch
pip install -r requirements.txt
```

Place `all_train.csv` under `data/` (see [data/README.md](data/README.md)).

```bash
# Full pipeline (hours; GPU recommended)
python particle_detector.py

# Smoke test (~minutes): 200k-row subsample, 2 models, 5 epochs max
python particle_detector.py --quick

# Regenerate figures from committed JSON only
python particle_detector.py --figures-only
```

Tested with **Python 3.13**.

## Project structure

```text
particle-detection-mlp-pytorch/
├── particle_detector.py      # Entry script
├── particle_detector.ipynb   # Phase tour (imports package only)
├── particle/
│   ├── config.py
│   ├── io.py
│   ├── preprocess.py
│   ├── model.py
│   ├── viz.py
│   └── pipeline.py
├── artifacts/
│   ├── section2_results.json
│   └── section3_hyperparameter_table.csv
├── figures/                  # PNG outputs
├── docs/report.tex           # LaTeX report
└── data/README.md            # Raw data setup
```

## Tech stack

Python · PyTorch · NumPy · scikit-learn · matplotlib

## Limitations

- Full training takes hours on CPU and is hardware-dependent; wall-clock times in the table are from one machine.
- Tabular MLPs plateau near ~88% test accuracy; no broader hyperparameter search beyond the fixed ladder and activation trio.
- Confusion-matrix retrain metrics can differ slightly from the main JSON run (stochastic optimization).
- Raw data (~5 GB) is not in the repository.

## Author

Robert Hines (2026) · MIT License
