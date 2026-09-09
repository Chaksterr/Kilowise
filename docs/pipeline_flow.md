# How the Automated Pipeline Works

This document explains the full flow of the RTE Load Forecasting project from fetching data to serving predictions.

---

## The Big Picture

There are three independent parts that work together:

| Part | What it does | Runs |
|---|---|---|
| **Prefect** | Orchestrates the retraining pipeline | Every night at 3:00 AM |
| **Evidently** | Monitors if data has changed significantly | Every night (manually triggered or scheduled) |
| **BentoML** | Serves predictions via HTTP API | Always (never stops) |

---

## The Nightly Pipeline (Step by Step)

```
Evidently checks for drift:
    No drift  → stop, model is still good
    Drift detected → trigger retrain_flow

Prefect runs the full pipeline:

  Step 1: fetch_data.py
          Calls the RTE API to download latest electricity readings.
          Appends new rows to eco2mix-national-tr.csv.
          Versions the updated file with DVC (explained below).

  Step 2: prepare.py
          Cleans the CSV (fixes types, removes bad rows).
          Saves load_clean.parquet.

  Step 3: validate.py
          Runs Great Expectations checks on the clean data.
          If data is broken, the pipeline stops here.

  Step 4: compute_features.py
          Adds lag features (load 1h ago, 24h ago, 168h ago).
          Adds rolling statistics (24h mean, 24h std).
          Saves features.parquet.

  Step 5: train.py
          Trains Holt-Winters, Prophet, and XGBoost.
          Registers the best model as "rte_load_champion" in MLflow.

BentoML (always running):
          Reads "rte_load_champion/latest" from MLflow.
          Serves fresh predictions via the /predict endpoint.
```

---

## How DVC and GitHub Work Together

Think of DVC like a coat check at a restaurant.

- You hand your coat (the CSV file) to the coat check (MinIO storage).
- They give you a small ticket (the `.dvc` file) with a unique number on it.
- You keep the ticket in your wallet (GitHub).

When someone else wants that exact coat, they show the ticket and get it back.

**In practice, after fetch_data.py runs:**

```
eco2mix-national-tr.csv      → uploaded to MinIO   (the actual data, ~10MB)
eco2mix-national-tr.csv.dvc  → committed to GitHub  (just a hash, 5 lines)
```

The `.dvc` file on GitHub looks like this:
```yaml
outs:
- md5: 3a4f8c2b1d...    # fingerprint of this exact version of the data
  path: data/raw/eco2mix-national-tr.csv
```

Anyone who clones the repo can run `dvc pull` to download the exact same CSV.

---

## What Lives Where

| Tool | Stores |
|---|---|
| **GitHub** | Source code + `.dvc` pointer files (no actual data) |
| **MinIO** | Every version of the raw CSV data |
| **MLflow** | Every trained model, its metrics, and parameters |
| **Prefect Cloud** | Flow run history and logs |

---

## Why This Matters

If the model starts performing badly next month, you can roll back:

```bash
git checkout <old-commit>              # go back to a past code state
dvc pull                               # download the data from that time
uv run python src/flows/retrain_flow.py   # retrain on that exact data
```

Every data fetch, every model, every run is fully reproducible.

---

## Files Reference

| File | Purpose |
|---|---|
| `src/data/fetch_data.py` | Download from RTE API and version with DVC |
| `src/data/prepare.py` | Clean the raw CSV |
| `src/validation/validate.py` | Check data quality |
| `src/features/compute_features.py` | Build model features |
| `src/models/train.py` | Train and register the champion model |
| `src/flows/tasks.py` | Wrap each script as a Prefect task |
| `src/flows/retrain_flow.py` | Assemble tasks into the full pipeline |
| `src/monitoring/drift_report.py` | Detect data drift and trigger retrain |
