# Portfolio Audit — Case Study 6 (pre-refactor)

## Executive summary

**Ready for GitHub?** No. Analysis is complete; the course folder lacks portfolio layout, git hygiene, and a package-based entry point. Raw data (~6.6 GB) must never be committed.

This audit informed the sibling repo `particle-detection-mlp-pytorch/`.

## Scorecard (Case Study 6 folder, pre-refactor)

| Dimension | Pass | Partial | Fail | Notes |
|-----------|:----:|:-------:|:----:|-------|
| Target directory layout | | | X | Notebook monolith; no package |
| Thin entry script + `__all__` | | | X | No `.py` files |
| Package `__init__` mirrors API | | | X | — |
| Notebook imports entry script only | | | X | Two notebooks; direct imports |
| README all 9 sections | | | X | Missing |
| `data/README.md` complete | | | X | Missing |
| `.gitignore` excludes raw data | | | X | No gitignore |
| MIT LICENSE, Robert Hines | | | X | Missing |
| `requirements.txt` with pins | | | X | Missing |
| Figures committed (PNG) | | X | | PNGs not present in tree at audit time |
| `docs/report.tex` + PDF | | X | | Root-level tex; wrong author |
| Metrics: README = pipeline | | | X | No README |
| No course/rubric language | | | X | Plan, rubrics, report phrasing |
| Human authorship | | X | | Some rubric markdown in notebook |
| Git initialized + remote | | | X | Not a git repo |

## Discrepancies

| Claim | Actual | Severity | Action |
|-------|--------|----------|--------|
| Act_GELU test acc 0.8834 (JSON) | CM retrain 0.8826 | Minor | Note retrain variance in README |
| S4 test acc 0.8818 (report) | JSON 0.88175 | Minor | Round to 0.8818 |
| S1 worst acc 0.8716 (JSON) | CM retrain 0.8703 | Minor | Document in Limitations |
| Figures in `artifacts/` | PNGs absent at audit | Cosmetic | Regenerate from JSON in new repo |

## Narrative issues

- Report author `Quantifying the World` → `Robert Hines`
- Phrases: "mandatory for course credit", "rubric's computer power", "satisfy the reporting requirements"
- Notebook uses "Section N", "§", "Rubric alignment"

## Repo blockers

- `all_train.csv` (~4.9 GB), `cs6_data.gz` (~1.7 GB) in tree
- No `.gitignore`, LICENSE, README, requirements
- Course artifacts: Plan, Rubrics, CS5 report

## Commands run (audit)

| Command | Result |
|---------|--------|
| File inventory | 27 files, ~6.56 GB with data |
| `git status` | Not a git repository |

---

## Post-refactor scorecard (`particle-detection-mlp-pytorch/`)

**Ready for GitHub?** Yes (after initial commit; raw data excluded).

| Dimension | Pass | Partial | Fail | Notes |
|-----------|:----:|:-------:|:----:|-------|
| Target directory layout | X | | | `particle/` + entry script + docs/figures/data |
| Thin entry script + `__all__` | X | | | `particle_detector.py` |
| Package `__init__` mirrors API | X | | | |
| Notebook imports entry script only | X | | | `particle_detector.ipynb` |
| README all 9 sections | X | | | |
| `data/README.md` complete | X | | | |
| `.gitignore` excludes raw data | X | | | |
| MIT LICENSE, Robert Hines | X | | | |
| `requirements.txt` with pins | X | | | |
| Figures committed (PNG) | X | | | 6 PNGs in `figures/` |
| `docs/report.tex` + PDF | | X | | TeX scrubbed; PDF requires local `pdflatex` |
| Metrics: README = pipeline | X | | | From committed JSON |
| No course/rubric language | X | | | |
| Human authorship | X | | | Robert Hines |
| Git initialized + remote | X | | | See Phase 5 |

## Commands run (verification)

| Command | Result |
|---------|--------|
| `python particle_detector.py --figures-only` | OK — 6 PNGs |
| `python particle_detector.py --quick` | OK — ~3 min smoke; writes `*_quick.json` only |
| `git check-ignore -v data/all_train.csv` | Expected ignored when present |
