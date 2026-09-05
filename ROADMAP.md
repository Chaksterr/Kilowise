# 🗺️ RTE Load Forecasting — Project Roadmap

> **Team**: 2 people · **Goal**: End-to-end MLOps pipeline forecasting French national electricity demand  
> **Stack**: DVC + MinIO → MLflow + Postgres → Prefect Cloud → BentoML → Evidently  
> **Status**: Setup complete ✅ — infrastructure boots, data tracked, dependencies installed

---

## Architecture Overview

```
┌──────────────┐     ┌────────────────────────────────────────────────────┐
│  GitHub Repo │     │          Local Docker Compose                      │
│  + DVC ptrs  │────▶│  ┌──────────┐ ┌──────────┐ ┌───────────────────┐  │
│              │     │  │ Postgres │ │  MinIO   │ │  MLflow Server    │  │
└──────────────┘     │  │ (MLflow  │ │ (DVC +   │ │  (tracking UI +   │  │
                     │  │  backend)│ │  MLflow  │ │   model registry) │  │
                     │  └──────────┘ │  remote) │ └───────────────────┘  │
                     │               └──────────┘                        │
                     └──────────────────────┬───────────────────────────┘
                                            │
                     ┌──────────────────────▼───────────────────────────┐
                     │              Prefect Cloud                       │
                     │  Scheduled flows → retrain / predict / monitor   │
                     └──────────────────────┬───────────────────────────┘
                                            │
                     ┌──────────────────────▼───────────────────────────┐
                     │              BentoML                             │
                     │  Model served as REST API (public URL)           │
                     └──────────────────────┬───────────────────────────┘
                                            │
                     ┌──────────────────────▼───────────────────────────┐
                     │              Evidently                           │
                     │  Drift detection + forecast accuracy monitoring  │
                     │  ──── retrain signal loops back to Prefect ────▶ │
                     └──────────────────────────────────────────────────┘
```

---

## What's Done (Setup)

- [x] Git repo initialized, `.gitignore` configured
- [x] `pyproject.toml` with all deps, `uv sync` works, `uv.lock` committed
- [x] DVC initialized, remote configured → MinIO (`s3://dvc-data`)
- [x] Raw RTE éCO2mix dataset downloaded (`data/raw/eco2mix-national-tr.csv`, ~1.4 MB)
- [x] `.dvc` pointer file created and data pushed
- [x] Docker Compose: Postgres 16 + MinIO (working)
- [x] MLflow start script (`scripts/run_mlflow.sh`)
- [x] `.env` / `.env.example` configured

---

## 🏃‍♂️ Relay Leg 1 (Person A): The Data Foundation

**Goal**: Understand the data deeply, validate it systematically, make it reproducible.  
**Tech stack learned:** DVC, Great Expectations

### What you should do:
1. **EDA (`notebooks/01_eda.ipynb`)**: Investigate missing timestamps, null values, seasonality, holiday effects, and the distribution of the RTE load. 
2. **Data Validation (`src/validation/`)**: Encode rules from EDA into automated Great Expectations checks (e.g., no nulls, values between 20k-100k MW, unique timestamps).
3. **Data Prep (`src/data/prepare.py`)**: Write a script to clean the raw CSV into Parquet. Track this pipeline using DVC (`dvc stage add`).

### What to search & research:
- **Read**: Great Expectations docs (Expectations, Data Context).
- **Read**: DVC pipelines (`dvc.yaml`).
- **Google**: "electricity load forecasting EDA best practices".
- **Google**: "France DST daylight saving time pandas timezone".
- **Ask AI**: "What are common data quality issues in electricity grid data?"

### Deliverables before handoff:
- [x] EDA notebook with key findings documented.
- [x] `src/validation/validate.py` script that passes.
- [x] `data/processed/load_clean.parquet` produced consistently by `dvc repro`.
- [x] **Push all code to `main` and hand off to Person B.**

---

## 🏃‍♀️ Relay Leg 2 (Person B): Features & Baseline

**Goal**: Build time-series features and establish a performance baseline.  
**Tech stack learned:** Pandas, MLflow

### What you should do:
1. **Feature Engineering (`src/features/compute_features.py`)**: Use Pandas to create lag features (1h, 24h, 7d), rolling statistics (24h mean/std), and calendar features (hour, day, month, is_holiday).
2. **Baseline Models (`src/models/train.py`)**: Train Holt-Winters and Prophet models using walk-forward cross-validation.
3. **Experiment Tracking**: Log all hyperparameters and metrics (MAE, RMSE, MAPE) to the local MLflow server.

### What to search & research:
- **Read**: MLflow tracking quickstart (experiments, runs, metrics).
- **Google**: "lag features rolling statistics pandas time series".
- **Google**: "holt winters exponential smoothing statsmodels example".
- **Ask AI**: "How do I implement walk-forward cross-validation for time series in Python?"

### Deliverables before handoff:
- [x] `data/processed/features.parquet` generated and tracked via DVC.
- [x] `train.py` successfully trains and logs to MLflow.
- [x] Baseline runs are visible in your local MLflow UI (`http://localhost:5000`).
- [x] **Push all code to `main` and hand off to Person A.**

---

## 🏃‍♂️ Relay Leg 3 (Person A): Advanced Model & Serving

**Goal**: Train the best forecasting model, explain it, and serve it as an API.  
**Tech stack learned:** XGBoost, SHAP, BentoML

### What you should do:
1. **Advanced Model (`src/models/train.py`)**: Add XGBoost to the training script, tuning `max_depth` and `learning_rate`. Log to MLflow.
2. **Model Explainability (`notebooks/02_shap.ipynb`)**: Use SHAP to generate summary and dependence plots for the XGBoost model.
3. **Model Serving (`src/serving/service.py`)**: Load the best model from the MLflow registry into a BentoML service with a `/predict` endpoint.

### What to search & research:
- **Read**: BentoML quickstart & deployment concepts.
- **Google**: "xgboost feature importance vs shap values".
- **Google**: "bentoml serve xgboost model rest api".
- **Ask AI**: "How do I load an MLflow model into BentoML and serve it as an API?"

### Deliverables before handoff:
- [ ] Best XGBoost model registered in the MLflow Model Registry.
- [ ] SHAP plots saved to `reports/figures/`.
- [ ] BentoML service runs locally and returns predictions via HTTP requests.
- [ ] **Push all code to `main` and hand off to Person B.**

---

## 🏃‍♀️ Relay Leg 4 (Person B): Orchestration & Monitoring

**Goal**: Automate the daily retraining pipeline and monitor for drift.  
**Tech stack learned:** Prefect, Evidently

### What you should do:
1. **Orchestration (`src/flows/retrain_flow.py`)**: Create a Prefect scheduled flow that pulls data, validates it, featurizes it, and trains the model.
2. **Monitoring (`src/monitoring/drift_report.py`)**: Set up Evidently to detect data drift on input features and track forecast accuracy (MAE degradation).
3. **Retrain Trigger**: Connect Evidently drift alerts so that if drift > threshold, it triggers the Prefect retrain flow.

### What to search & research:
- **Read**: Prefect 2 concepts (flows, tasks, schedules).
- **Read**: Evidently concepts (Reports, Data Drift presets).
- **Google**: "prefect cloud local worker setup".
- **Ask AI**: "How do I connect Evidently drift alerts to trigger a Prefect retraining flow?"

### Deliverables before handoff:
- [ ] Prefect flow successfully orchestrates tasks on a schedule.
- [ ] Evidently HTML reports saving to `reports/monitoring/`.
- [ ] **Push all code to `main` and hand off to Both.**

---

## 🏁 Final Polish (Both Together)

**Goal**: Polish the portfolio presentation and make it visual.  
**Tech stack learned:** Streamlit

### What you should do:
1. **Documentation**: Replace `README.md` with a full project overview, architecture diagram, and reproduction instructions. Write `docs/architecture.md`.
2. **Dashboard (`src/dashboard/app.py`)**: Build a Streamlit app with Plotly charts comparing Actual vs Forecast, Model Comparison metrics queried from MLflow, and Drift status.

### What to search & research:
- **Read**: Streamlit multi-page apps docs.
- **Google**: "streamlit plotly interactive time series dashboard".
- **Ask AI**: "How do I query MLflow runs from a Streamlit app to display a model comparison table?"

### Deliverables before project completion:
- [ ] Streamlit dashboard running locally.
- [ ] Final architecture docs and README committed.

---

## Total Estimated Time

| Leg | Owner | Hours (estimated) |
|---|---|---|
| **Leg 1** (Data/DVC) | Person A | 6–8 hrs |
| **Leg 2** (MLflow) | Person B | 6–8 hrs |
| **Leg 3** (BentoML) | Person A | 6–8 hrs |
| **Leg 4** (Prefect/Evidently) | Person B | 8–10 hrs |
| **Final Polish** | Both | 6–8 hrs |
| **Total** | | **32–42 hrs** |

---

## Project Directory Structure (Target)

```
rte-load-forecasting/
├── .dvc/                          # DVC internals
│   └── config                     # remote = minio → s3://dvc-data
├── .env                           # secrets (gitignored)
├── .env.example                   # template for collaborators
├── .gitignore
├── .dvcignore
│
├── pyproject.toml                 # ALL dependencies, one file
├── uv.lock                        # reproducible lockfile
├── docker-compose.yml             # postgres + minio (+ mlflow optional)
│
├── data/
│   ├── raw/
│   │   ├── eco2mix-national-tr.csv      # actual file (gitignored, DVC-tracked)
│   │   └── eco2mix-national-tr.csv.dvc  # DVC pointer (git-tracked)
│   └── processed/
│       └── load_clean.parquet           # output of prepare stage
│
├── notebooks/
│   ├── 01_eda.ipynb                     # exploratory data analysis
│   └── 02_shap.ipynb                    # model explainability
│
├── src/
│   ├── data/
│   │   └── prepare.py                   # raw → clean parquet
│   ├── validation/
│   │   ├── expectations.py              # Great Expectations suite
│   │   └── validate.py                  # run validation checks
│   ├── features/
│   │   └── compute_features.py          # lag, rolling, calendar features
│   ├── models/
│   │   ├── train.py                     # train 3 models, log to MLflow
│   │   ├── evaluate.py                  # walk-forward validation
│   │   └── utils.py                     # data loading, split helpers
│   ├── flows/
│   │   ├── retrain_flow.py              # Prefect scheduled flow
│   │   └── tasks.py                     # Prefect task definitions
│   ├── serving/
│   │   └── service.py                   # BentoML service
│   ├── monitoring/
│   │   ├── drift_report.py              # Evidently drift detection
│   │   └── accuracy_monitor.py          # forecast accuracy tracking
│   └── dashboard/                       # (optional) Streamlit app
│       ├── app.py                       # main entry point
│       └── pages/                       # multi-page layout
│
├── reports/
│   ├── figures/                         # SHAP plots, EDA charts
│   └── monitoring/                      # Evidently HTML reports
│
├── docs/
│   ├── architecture.md                  # full architecture explanation
│   └── rollback_plan.md                 # model rollback procedure
│
├── scripts/
│   └── run_mlflow.sh                    # start MLflow tracking server
│
├── bentofile.yaml                       # BentoML build config
├── dvc.yaml                             # DVC pipeline definition
├── dvc.lock                             # DVC pipeline lockfile
├── ROADMAP.md                           # ← this file
└── README.md                            # project overview for recruiters
```

---

## Git Branching Strategy

```
main ──────────────────────────────────────────────▶
  │
  ├── feature/eda ──────────────── PR → main
  ├── feature/data-validation ──── PR → main
  ├── feature/feature-engineering ── PR → main
  ├── feature/training-pipeline ── PR → main
  ├── feature/shap ─────────────── PR → main
  ├── feature/prefect-flow ──────── PR → main
  ├── feature/bentoml-serving ──── PR → main
  ├── feature/evidently-monitor ── PR → main
  ├── feature/streamlit-dashboard ─ PR → main  (optional)
  └── feature/final-docs ────────── PR → main
```

Each task = one feature branch → one pull request → code review by the other teammate → merge to main.

---

> **Next step right now**: ✅ Leg 1 complete. Leg 2 Feature Engineering done. Next: build `src/models/train.py` to train Holt-Winters and Prophet baseline models and log results to MLflow.
