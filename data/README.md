# Data setup (UCI HIGGS)

Raw data is **not** stored in this repository (~8 GB uncompressed CSV).

**Source:** [UCI Machine Learning Repository: HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) (CC BY 4.0).  
**Reference:** Baldi, Sadowski, and Whiteson (2014), *Nature Communications*.

## Expected layout

```text
data/
└── HIGGS.csv          # headerless UCI file
```

## File format

- **11,000,000** data rows, **no header row**
- Column 0: class label (`1` = signal, `0` = background)
- Columns 1--28: numeric features (21 low-level kinematic + 7 high-level derived masses)

## How to obtain

Download and decompress from UCI:

```bash
# Linux / macOS (from repo root)
mkdir -p data
curl -L -o data/HIGGS.csv.gz https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz
gunzip -f data/HIGGS.csv.gz
```

```powershell
# Windows PowerShell (from repo root)
New-Item -ItemType Directory -Force -Path data
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz" -OutFile "data\HIGGS.csv.gz"
# Decompress with tar (Windows 10+) or 7-Zip, then rename to data\HIGGS.csv
tar -xf data\HIGGS.csv.gz -C data
```

Override path with `PARTICLE_DATA_PATH` if the file lives elsewhere:

```powershell
$env:PARTICLE_DATA_PATH = "C:\path\to\HIGGS.csv"
```

`resolve_data_path()` checks `PARTICLE_DATA_PATH`, then `data/HIGGS.csv`.

## Verify

```bash
python -c "from particle.config import resolve_data_path; p=resolve_data_path(); print('OK' if p.is_file() else 'Missing data:', p)"
```

## Run

```bash
pip install -r requirements.txt
python particle_detector.py
```

Smoke test (small subsample, minutes not hours):

```bash
python particle_detector.py --quick
```

After switching to HIGGS, delete stale `artifacts/*.npy` (if any) and run without `--skip-prep` once.
