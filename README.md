# SECOM Yield Intelligence

A DMAIC-structured quality analytics project on the SECOM semiconductor manufacturing dataset — applying Statistical Process Control, process capability analysis, and root-cause-informed feature engineering before training a failure-prediction model, rather than treating this as a plain classification exercise.

**Status: Phase 4 complete, Phase 5 next.**

## Why this project

Most public SECOM notebooks jump straight to "load data → train XGBoost → report accuracy." This project is structured the way a real quality investigation would run: monitor for instability (SPC), quantify whether the process meets requirements (Cp/Cpk), narrow down likely causes before modeling (root cause analysis), then predict and explain (XGBoost + SHAP) — closing the loop back to the causes.

## Dataset

[SECOM](https://archive.ics.uci.edu/dataset/179/secom) — 590 anonymized sensor/process features across 1,567 production entities, ~6.6% failure rate, timestamped per run.

**Note:** SECOM ships without official engineering spec limits. Where spec-limit-dependent analysis (Cp/Cpk) is needed, this project derives proxy limits from historical in-control distributions — a documented, stated assumption, not a claim of real fab specs.

**Getting the data:** raw files are gitignored (not included in this repo). Download `secom.data` and `secom_labels.data` from the link above and place both in `data/raw/`.

## Project structure
```
data/raw/        # raw SECOM files (gitignored, see above)
data/processed/  # cleaned data output (empty for now)
docs/            # problem statement and learning log
notebooks/       # numbered phases, run in order
src/secom/       # reusable package: loading, time split, leakage-safe cleaning, SPC charts, process capability
tests/           # pytest tests for src/secom
reports/figures/ # exported charts (empty for now)
```

## Progress

- [x] **Phase 0 - Define:** problem statement (docs/problem_statement.md); cost assumption deferred to Phase 6
- [x] **Phase 1 - Load and split:** chronological train/test split. A baseline load-and-clean notebook exists (`notebooks/01_data_loading_and_cleaning.ipynb`).
- [x] **Phase 2 - Leakage-safe cleaning:** drop rules and medians learned from the training period only
- [x] **Phase 3 - SPC control charts:** I-MR charts, outside-3-sigma rule and run rule (9 in a row), training period only
- [x] **Phase 4 - Process capability:** Cp, Cpk, Pp, Ppk with proxy limits fitted on an early reference period and applied to later rows; scan of all 416 sensors
- [ ] **Phase 5 - Root cause / feature hypotheses**
- [ ] **Phase 6 - Modelling:** XGBoost, time-ordered validation, cost-aware threshold
- [ ] **Phase 7 - Test reduction:** how few sensors still catch most failures
- [ ] **Phase 8 - SHAP explainability,** reconciled against the root-cause hypotheses
- [ ] **Phase 9 - Automation and DMAIC case-study writeup**

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## How I used AI

This is a ground-up rebuild and I used Claude as a tutor: it explained concepts, set exercises and reviewed my work, and I wrote the cleaning, SPC and capability code and most of the tests myself, test-first, and can explain every step.

Claude also wrote some parts directly: the final `src/secom/data.py`, parts of the tests,
the short problem statement, most of the notebook 02 and 03 text (reworded from my notes),
parts of the notebook 04 text and chart fixes, and parts of the learning log.

**Done so far:**
- Loading the raw SECOM files, joining sensors to labels and sorting by time
- Chronological train/test split, with the test period kept locked
- Leakage-safe cleaning: drop rules and medians learned from the training period only
- SPC control charts on the training period, with one refit where outliers distorted a baseline
- Process capability on the training period: proxy limits from a reference period, two worked examples and a scan of all sensors

**Not yet done:** root-cause analysis, modelling. Notebook 01
is an early baseline whose cleaning rules use all rows, so they leak; notebook 02 replaces it.
