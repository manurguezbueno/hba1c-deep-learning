# HbA1c Deep Learning Forecasting

Master's Thesis (TFM) — comparison of Deep Learning architectures for multi-step forecasting of glycated hemoglobin (HbA1c) on a longitudinal cohort of type-2 diabetic patients.

**Status:** in progress (TFM defense scheduled for July/August 2026).

## Overview

This repository contains the full pipeline and modelling code for forecasting HbA1c trajectories at a 12-month horizon from 24 months of monthly clinical history, on a cohort of ~349,000 patients with type-2 diabetes.

The project compares four families of architectures applied to the same data and training regime:

| Family | Model | Inductive bias |
|---|---|---|
| Recurrence | LSTM (2 layers, custom) | Baseline — sequential local processing |
| Variable attention | iTransformer (custom) | Attention across variables, not timesteps |
| Hybrid (simplified) | TFT custom | VSN + GRN + LSTM + temporal attention |
| Hybrid (full) | TFT (`pytorch-forecasting`) | All paper components: static encoders, decoder LSTM, multi-head interpretable attention |

## Data

The cohort is built from the **SIDIAP** dataset (Sistema d'Informació pel Desenvolupament de la Investigació en Atenció Primària), a primary-care clinical research database of Catalonia. **The raw data is private and remains exclusively on the secure compute server**; only code, aggregate statistics, and trained-model artifacts are shared in this repository.

### Cohort

- Inclusion criterion: patients with at least one ICD-10 `E11*` diagnosis (type-2 diabetes mellitus) and no `E13*` (other specified diabetes types).
- Final size: **348,873 patients**, ~46.4M monthly observations after the temporal cutoff.

### Pipeline (R, in `pipeline/`)

1. `01_build_base_table.Rmd` — fuse the four raw RDS tables (population, diagnostics, lab measurements, clinical measurements) into a single event-level table.
2. `02_clean_and_validate.Rmd` — clinical validation rules and outlier handling for sentinel codes and physically impossible values.
3. `03_identify_diabetics.Rmd` — apply the cohort criterion (`E11 ∧ ¬E13`).
4. `04_filter_diabetic_cohort.Rmd` — restrict the event table to the cohort.
5. `05_monthly_grid.Rmd` — monthly resampling with **forward-fill only** (no backward-fill: avoids temporal leakage), per-variable `_was_observed` flags for masking.
6. `06_export_to_parquet.Rmd` — temporal cutoff (`dat_mes >= 2000-01-01`) and export to compact Parquet (`int8`/`float32`/`bool`) for Python consumption.

### Modelling (Python, in `models/` and `utils/`)

Each model lives in its own notebook with the same data splits, scaler, batch size, seed and masking strategy:

- `01_baseline_lstm.ipynb` — LSTM baseline.
- `02_itransformer.ipynb` — iTransformer (custom autocontained implementation).
- `03_tft.ipynb` — TFT simplified.
- `04_tft_full.ipynb` — TFT full (via `pytorch-forecasting`).


Shared utilities in `utils/`:

- `data_loading.py` — load Parquet, split by patient, fit numeric scaler.
- `sequence_dataset.py` — PyTorch `Dataset` with lazy sequence generation and per-position target masking.
- `training.py` — uniform training loop with masked MSE loss, early stopping, scheduler.
- `metrics.py` — RMSE/MAE in standardized and clinical scale, aggregate and per-horizon, evaluated only on real measurements.

### Methodological choices

- **Multi-step forecasting** (input 24 months → horizon 12 months) instead of 1-step ahead. The latter is degenerate when only ~7.5 % of months contain a real HbA1c measurement.
- **Forward-fill only** in monthly resampling (not backward-fill). Backward-fill would propagate future measurements into past timesteps, creating temporal leakage.
- **Masked MSE loss**: only timesteps with a real (non-imputed) HbA1c measurement contribute to the gradient.
- **Per-horizon evaluation**: error reported at every horizon position (1 → 12 months) using only real measurements at that position.

## Configuration

The code uses environment variables for paths so it remains portable:

| Variable | Default | Description |
|---|---|---|
| `SIDIAP_DATA_PATH` | `/path/to/sidiap/raw` | Directory containing the four raw SIDIAP RDS files. |
| `TFM_PROJECT_ROOT` | `~/TFM/modelos` | Project root, where `data/`, `checkpoints/` and outputs are written. |

Set them in `~/.Renviron` for R and in the shell environment / Jupyter kernel for Python before running anything.

## Repository structure

```
.
├── pipeline/             # R pipeline (six steps)
├── models/               # Model notebooks (LSTM, iTransformer, two TFTs)
├── utils/                # Shared Python utilities for data, training, metrics
├── README.md
├── LICENSE
└── .gitignore
```

## Dependencies

### R (≥ 4.2)

```
data.table
arrow
```

### Python (≥ 3.10)

```
numpy
pandas
torch
matplotlib
pyarrow
lightning
pytorch-forecasting
```

## Notes

- **No data files are tracked in this repository.** All `*.parquet`, `*.rds`, `*.npy`, `*.csv`, model checkpoints, and generated outputs are excluded via `.gitignore`. The repository contains only source code and aggregate documentation.
- The TFM is in active development; results, conclusions, and a written analysis will be added after defense.

## Author

Manuel Rodríguez Bueno — Biomedical and Industrial Engineer
[LinkedIn](https://linkedin.com/in/manurguezbueno) · [GitHub](https://github.com/manurguezbueno)
