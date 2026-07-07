# Data setup

Raw training data is **not** stored in this repository (~5 GB CSV).

## Expected layout

```text
data/
└── all_train.csv
```

The file has a `#`-prefixed header row and seven million data rows:

```text
# label,f0,f1,...,f26,mass
```

- **label:** `0` = non-detection, `1` = detection  
- **Features:** `f0`–`f26` and `mass` (28 numeric inputs)

## How to obtain the file

1. Use the dataset provided for the Quantifying the World case study, **or**
2. Symlink or copy from a local copy (example on Windows PowerShell, run from repo root):

```powershell
New-Item -ItemType Directory -Force -Path data
cmd /c mklink /H data\all_train.csv "..\Case Study 6\all_train.csv"
```

If links are not permitted, set an environment variable instead:

```powershell
$env:PARTICLE_DATA_PATH = "C:\path\to\all_train.csv"
```

The pipeline also checks `../Case Study 6/all_train.csv` relative to the repo when `data/all_train.csv` is absent.

## Verify

```bash
python -c "from particle.config import DATA_PATH; print('OK' if DATA_PATH.is_file() else 'Missing data')"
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
