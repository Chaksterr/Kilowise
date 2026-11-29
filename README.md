<div align="center">
  <h1>⚡ Kilowise</h1>
  <p><strong>End-to-End MLOps Pipeline for French Electricity Demand Forecasting</strong></p>
  <p><em>Kilowise pulls real electricity consumption data from RTE, France's national grid operator, compares three forecasting models, serves the best one through a REST API and watches it for drift, all on a local machine.</em></p>

  ![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
  ![Prefect](https://img.shields.io/badge/Prefect-3.x-1D5FFF?style=flat-square&logo=prefect&logoColor=white)
  ![MLflow](https://img.shields.io/badge/MLflow-2.16-0194E2?style=flat-square&logo=mlflow&logoColor=white)
  ![DVC](https://img.shields.io/badge/DVC-S3%2FMinIO-945DD6?style=flat-square&logo=dvc&logoColor=white)
  ![BentoML](https://img.shields.io/badge/BentoML-Serving-FF6B6B?style=flat-square)
  ![Evidently](https://img.shields.io/badge/Evidently-Drift-6E56CF?style=flat-square)
  ![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
  ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
</div>

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Technology Stack](#3-technology-stack)
4. [Project Structure](#4-project-structure)
5. [Infrastructure Services](#5-infrastructure-services)
6. [Installation and Setup](#6-installation-and-setup)
7. [Pipeline Orchestration with Prefect](#7-pipeline-orchestration-with-prefect)
8. [Running the Pipeline](#8-running-the-pipeline)
9. [Model Serving with BentoML](#9-model-serving-with-bentoml)
10. [Monitoring Dashboard](#10-monitoring-dashboard)
11. [Data Versioning](#11-data-versioning)
12. [Data Quality Checks](#12-data-quality-checks)
13. [Drift Detection with Evidently](#13-drift-detection-with-evidently)
14. [Models](#14-models)
15. [Quick Reference](#15-quick-reference)
16. [Conclusion](#16-conclusion)
17. [Authors](#17-authors)

---

## 1. Project Overview

**Kilowise** forecasts France's national electricity consumption. It ingests 15-minute data from the **RTE Open Data API**, validates it, builds features, trains three competing models, promotes the best one and serves it as a REST API. Prefect orchestrates every step and MLflow tracks every run.

The project covers the full machine learning lifecycle:

| Phase | What happens |
|---|---|
| **Ingestion** | Pulls fresh 15-minute electricity load data from the RTE API |
| **Versioning** | Hashes and stores every dataset version in MinIO with DVC |
| **Validation** | Enforces 4 data quality rules before any model sees the data |
| **Feature engineering** | Computes lag features, rolling statistics and calendar signals |
| **Training** | Trains XGBoost, Prophet and Holt-Winters |
| **Evaluation and promotion** | Picks the model with the lowest MAPE and registers it as champion in MLflow |
| **Serving** | BentoML wraps the champion into a REST API at `localhost:3000` |
| **Monitoring** | Evidently detects data drift; a Streamlit dashboard shows all metrics live |

---

## 2. Architecture

```mermaid
graph TB
    API[RTE Open Data API]

    subgraph PREFECT[Prefect Pipeline]
        fetch[fetch_data] --> prepare[prepare]
        prepare --> validate[validate]
        validate --> features[features]
        features --> train[train]
    end

    API --> fetch

    fetch --> MinIO[(MinIO<br/>Data Store)]
    train --> MLflow[(MLflow<br/>Tracking)]

    MLflow --> BentoML[BentoML API<br/>:3000]
    BentoML --> Dashboard[Streamlit<br/>:8501]

    features --> Evidently[Evidently<br/>Drift Detection]
    Evidently --> Decision{Drift > 30%?}
    Decision -->|Yes| fetch
    Decision -->|No| Continue[Continue Serving]
```

---

## 3. Technology Stack

| Tool | Role |
|---|---|
| **RTE Open Data API** | Source of real 15-minute electricity load readings for France |
| **DVC + MinIO** | Versions every dataset the way Git versions code, stored locally in MinIO (S3-compatible) |
| **Great Expectations** | Validates data quality before any model sees new data |
| **MLflow** | Tracks every training run, compares models and registers the champion |
| **XGBoost** | Gradient-boosted trees, champion in most runs |
| **Prophet** | Additive time series model that handles seasonality and holidays |
| **Holt-Winters** | Classical exponential smoothing baseline |
| **BentoML** | Packages the champion model as a typed REST API |
| **Prefect** | Chains all pipeline steps into one flow with retries, logging and failure alerts |
| **Evidently** | Detects drift between the training data and live data, and triggers retraining |
| **Streamlit + Plotly** | Monitoring dashboard with live charts |
| **uv** | Fast Python package manager (replaces pip + venv) |
| **Docker Compose** | Runs PostgreSQL and MinIO locally with one command |

---

## 4. Project Structure

```text
Kilowise/
│
├── src/
│   ├── data/
│   │   ├── fetch_data.py          # Pull the latest records from the RTE API, then DVC push
│   │   └── prepare.py             # Clean the raw CSV into load_clean.parquet
│   │
│   ├── validation/
│   │   ├── expectations.py        # Define the 4 data quality rules
│   │   └── validate.py            # Run the rules and fail the pipeline if one breaks
│   │
│   ├── features/
│   │   └── compute_features.py    # Add lag features and rolling statistics
│   │
│   ├── models/
│   │   └── train.py               # Train the 3 models, log to MLflow, promote the champion
│   │
│   ├── monitoring/
│   │   └── drift_report.py        # Evidently drift detection and JSON summary
│   │
│   ├── serving/
│   │   └── service.py             # BentoML service definition
│   │
│   └── flows/
│       ├── tasks.py               # Wrap each script as a Prefect task
│       └── retrain_flow.py        # Assemble the tasks into the full pipeline
│
├── data/
│   ├── raw/                       # eco2mix-national-tr.csv (tracked by DVC, stored in MinIO)
│   └── processed/                 # load_clean.parquet, features.parquet
│
├── reports/
│   └── monitoring/
│       ├── drift_report.html      # Evidently HTML report (embedded in the dashboard)
│       └── drift_summary.json     # Drift numbers read by the dashboard
│
├── app.py                         # Streamlit dashboard entry point
├── bentofile.yaml                 # BentoML packaging config
├── dvc.yaml                       # DVC pipeline stages
├── docker-compose.yml             # PostgreSQL + MinIO local services
├── pyproject.toml                 # Project dependencies
└── .dvc/config                    # DVC remote: MinIO (s3://dvc-data)
```

---

## 5. Infrastructure Services

`docker-compose up -d` starts two containers, PostgreSQL and MinIO. The MLflow server then runs on top of them, started with `scripts/run_mlflow.sh`.

```mermaid
graph LR
    Docker[docker-compose up -d]

    Docker --> Postgres[(PostgreSQL<br/>:5432)]
    Docker --> MinIO[(MinIO<br/>:9000)]

    Postgres --> MLflow[MLflow Server<br/>:5000]
    MinIO --> MLflow

    Postgres -.-> Meta[Experiment Metadata]
    MinIO -.-> Artifacts[Model Artifacts<br/>and Data]
```

| Service | URL | Purpose |
|---|---|---|
| `grid_postgres` | `localhost:5432` | MLflow backend database: stores every run, metric and parameter |
| `grid_minio` | `http://localhost:9000` | S3-compatible object store: holds DVC data versions and MLflow model artifacts |
| `grid_minio` console | `http://localhost:9001` | MinIO web UI to browse the data buckets |
| MLflow server | `http://localhost:5000` | Experiment tracking UI, started with `scripts/run_mlflow.sh` |

> **Why PostgreSQL?** MLflow uses a local SQLite file by default. PostgreSQL lets several runs write at the same time, keeps data across restarts and supports richer queries for comparing models.

> **Why MinIO?** MLflow model artifacts and DVC data files both live in MinIO, so one store is the single source of truth for data and model versions.

---

## 6. Installation and Setup

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Required |
| [`uv`](https://docs.astral.sh/uv/) | Fast package manager, see the [installation guide](https://docs.astral.sh/uv/getting-started/installation/) |
| Docker and Docker Compose | Required to run PostgreSQL and MinIO |
| [Prefect Cloud account](https://app.prefect.cloud) | The free tier is enough |

**Step 1: clone the repository**
```bash
git clone https://github.com/Chaksterr/Kilowise.git
cd Kilowise
```

**Step 2: install the dependencies**
```bash
uv sync
```

**Step 3: configure the environment**
```bash
cp .env.example .env
# then fill in your values
```

**Step 4: start the local services**
```bash
# Start PostgreSQL and MinIO
docker-compose up -d

# Start the MLflow tracking server (uses PostgreSQL + MinIO)
bash scripts/run_mlflow.sh
```

**Step 5: connect to Prefect Cloud**
```bash
uv run prefect cloud login
```

**Step 6: pull the existing data from MinIO**
```bash
uv run dvc pull
```

This downloads the raw CSV so you start from the existing dataset. On a fresh MinIO, skip this step and run the pipeline to create it.

---

## 7. Pipeline Orchestration with Prefect

Prefect wraps every pipeline step into an observable task and chains the tasks into a reproducible flow.

| Concept | How it is used here |
|---|---|
| **Task** | Each script (`fetch_data`, `prepare`, `validate`, `features`, `train`) is a `@task` in `src/flows/tasks.py`, with automatic logging and retries. |
| **Flow** | `retrain_flow.py` assembles the tasks into a `@flow`; Prefect runs them in order and tracks the run as one unit. |
| **Run tracking** | Every run is logged to Prefect Cloud with its status, duration and the logs of each task. |
| **Retry on failure** | Tasks use `retries=2`: if the RTE API times out, Prefect retries before marking the run as failed. |
| **State propagation** | If `validate` fails, the whole flow stops, so `train.py` never runs on bad data. |

To see the runs, open [app.prefect.cloud](https://app.prefect.cloud) and go to **Flow Runs**. Each row is one pipeline run; click it to see each task's log, duration and status.

| File | Purpose |
|---|---|
| `src/flows/tasks.py` | Defines each step as a `@task` with its retry settings |
| `src/flows/retrain_flow.py` | The `@flow` entry point: calls the tasks in order and handles drift-triggered retraining |

**Why no cron schedule?** The pipeline is run by hand whenever fresh data and updated models are needed. To automate it later, deploy the flow to Prefect Cloud and trigger it with a schedule or a webhook, without changing the code.

---

## 8. Running the Pipeline

```bash
uv run python src/flows/retrain_flow.py
```

This runs the 5 steps in order:

| Step | Script | What it does |
|---|---|---|
| 1 | `fetch_data.py` | Calls the RTE API, appends new rows to the CSV and pushes it to MinIO with DVC |
| 2 | `prepare.py` | Cleans the raw CSV into a Parquet file |
| 3 | `validate.py` | Runs the 4 Great Expectations checks and stops the pipeline if one fails |
| 4 | `compute_features.py` | Computes lag features, rolling statistics and calendar signals |
| 5 | `train.py` | Trains the 3 models, logs metrics to MLflow and registers the champion |

---

## 9. Model Serving with BentoML

### Start the prediction API

```bash
uv run bentoml serve src.serving.service:RTELoadService --reload
```

The API runs at `http://localhost:3000`.

### Example request

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{"input_data": {"hour": 14, "dayofweek": 1, "month": 9, "is_holiday": 0,
       "load_mw_lag_1h": 52000, "load_mw_lag_24h": 51000,
       "load_mw_lag_168h": 49000, "load_mw_rolling_24h_mean": 51500,
       "load_mw_rolling_24h_std": 800}}'
```

**Response:**
```json
{
  "predicted_load_mw": 51888.91,
  "model_name": "rte_load_champion",
  "status": "success"
}
```

### Input features

| Feature | Type | Description |
|---|---|---|
| `hour` | int (0–23) | Hour of the day |
| `dayofweek` | int (0–6) | Day of the week (0 = Monday) |
| `month` | int (1–12) | Month of the year |
| `is_holiday` | int (0 or 1) | French public holiday flag |
| `load_mw_lag_1h` | float | Load 1 hour ago (MW) |
| `load_mw_lag_24h` | float | Load 24 hours ago (MW) |
| `load_mw_lag_168h` | float | Load 7 days ago (MW) |
| `load_mw_rolling_24h_mean` | float | 24-hour rolling mean (MW) |
| `load_mw_rolling_24h_std` | float | 24-hour rolling standard deviation (MW) |

### Build and containerize

```bash
uv run bentoml build
uv run bentoml containerize rte_forecast_service:latest

# Optional: push to Docker Hub (replace <dockerhub-user>)
docker tag rte_forecast_service:latest <dockerhub-user>/kilowise:latest
docker push <dockerhub-user>/kilowise:latest
```

---

## 10. Monitoring Dashboard

```bash
uv run streamlit run app.py
```

Open `http://localhost:8501` in your browser.

| Tab | Content |
|---|---|
| **Overview** | Load chart for the last 7 days, KPI cards (current load, 7-day average, peak), hourly and daily patterns |
| **Model Performance** | Champion model, all MLflow runs ranked by MAPE, full metrics table |
| **Drift Report** | Drift status, share of drifted features, embedded Evidently report |
| **Predictions** | BentoML API status, input form filled from the latest data, prediction result |

> **Data freshness:** the dashboard reloads its data every 5 minutes. Click **↻ Refresh** to update it immediately.

---

## 11. Data Versioning

Each run of `fetch_data.py`:

1. appends new rows to `eco2mix-national-tr.csv`;
2. runs `dvc add` to hash the new file;
3. runs `dvc push` to upload it to MinIO;
4. commits the updated `.dvc` pointer file to Git.

Git only stores the small pointer file; MinIO stores the data itself.

**To restore any past version of the data:**
```bash
git checkout <commit-hash>
uv run dvc pull
```

---

## 12. Data Quality Checks

Four rules run before every training. If one fails, the pipeline stops and Prefect marks the run as failed.

| # | Check | Rule |
|---|---|---|
| 1 | No null timestamps | `date_heure` is never null |
| 2 | No null load values | `consommation` is never null |
| 3 | Load in a valid physical range | Between 10,000 MW and 120,000 MW |
| 4 | No duplicate timestamps | Each timestamp appears exactly once |

---

## 13. Drift Detection with Evidently

Evidently is a Python library, not a service. It compares recent data with the data the model was trained on and writes the result to files; no server is needed.

```mermaid
graph TB
    Reference[Reference Data<br/>Training baseline]
    Current[Current Data<br/>Last 7 days]

    Reference --> Test[KS test<br/>per feature]
    Current --> Test

    Test --> Count[Count drifted<br/>features]
    Count --> Decision{More than 30%<br/>of features drifted?}

    Decision -->|Yes| Retrain[Trigger Retraining]
    Decision -->|No| Healthy[Model Healthy]
```

| Parameter | Value |
|---|---|
| Statistical test | Kolmogorov-Smirnov (KS) test per feature |
| Reference window | The full dataset used at the last training |
| Current window | The last 7 days of new data |
| Drift threshold | Retraining starts when more than 30% of features drift |
| Output | HTML report + JSON summary |

| File | Purpose |
|---|---|
| `reports/monitoring/drift_report.html` | Full visual report, embedded in the dashboard |
| `reports/monitoring/drift_summary.json` | Drift share and list of drifted features, read by the dashboard |

**Run drift detection by hand:**
```bash
uv run python src/monitoring/drift_report.py
```

The **Drift Report** tab of the dashboard shows the result right away, without a restart.

---

## 14. Models

The three models are trained on every run with **walk-forward cross-validation (3 folds)**. The model with the lowest validation MAPE becomes the champion.

| Model | Type | Strengths |
|---|---|---|
| **XGBoost** | Gradient-boosted trees | Captures non-linear interactions between lag and calendar features; usually the champion |
| **Prophet** | Additive time series | Handles daily, weekly and yearly seasonality and French public holidays |
| **Holt-Winters** | Exponential smoothing | Fast, interpretable baseline that needs no feature engineering |

Every model is:
- logged to MLflow with its parameters, metrics (MAE, RMSE, MAPE per fold) and model file;
- registered in the MLflow Model Registry;
- compared in the **Model Performance** tab of the dashboard.

---

## 15. Quick Reference

### Services

| Service | URL | How to start |
|---|---|---|
| **Streamlit dashboard** | `http://localhost:8501` | `uv run streamlit run app.py` |
| **BentoML prediction API** | `http://localhost:3000` | `uv run bentoml serve src.serving.service:RTELoadService --reload` |
| **MLflow tracking UI** | `http://localhost:5000` | `bash scripts/run_mlflow.sh` |
| **MinIO console** | `http://localhost:9001` | Started by `docker-compose up -d` |
| **PostgreSQL** | `localhost:5432` | Started by `docker-compose up -d` |
| **Prefect Cloud** | `https://app.prefect.cloud` | In the browser: history of all flow runs |

### Infrastructure

```bash
docker-compose up -d        # start PostgreSQL + MinIO
docker-compose down         # stop the containers (data is kept)
docker-compose down -v      # stop and delete all container data
docker-compose ps           # check container status
bash scripts/run_mlflow.sh  # start the MLflow server
```

### Pipeline

```bash
# Full pipeline: fetch, clean, validate, features, train
uv run python src/flows/retrain_flow.py

# Drift detection only (retrains only above the threshold)
uv run python src/monitoring/drift_report.py
```

### Pipeline steps one by one

```bash
uv run python src/data/fetch_data.py          # 1. fetch RTE data and push to MinIO
uv run python src/data/prepare.py             # 2. clean the raw CSV
uv run python src/validation/validate.py      # 3. validate data quality
uv run python src/features/compute_features.py  # 4. compute features
uv run python src/models/train.py             # 5. train, log and promote the champion
```

### MLflow

```bash
# List the registered models
uv run python -c "
import mlflow
client = mlflow.tracking.MlflowClient('http://localhost:5000')
for m in client.search_registered_models():
    print(m.name)
"
```

### DVC

```bash
uv run dvc pull     # download the current data version from MinIO
uv run dvc push     # upload local data changes to MinIO
uv run dvc dag      # show the DVC pipeline graph
uv run dvc repro    # rerun the stages whose inputs changed
uv run dvc status   # show what DVC tracks and what changed
```

---

## 16. Conclusion

Kilowise runs a complete, reproducible MLOps lifecycle on a real forecasting problem, from raw API data to a monitored prediction endpoint, using only open-source tools on a local machine.

Every component was built from scratch: ingestion, versioning, validation, feature engineering, training, serving, monitoring and the dashboard.

The design is ready for the cloud: moving MinIO to AWS S3, MLflow to a managed instance, and BentoML to a containerized deployment on Azure or AWS only requires changing environment variables, not code.

### Future work

- Host a remote **Prefect worker** on an **Azure virtual machine** to run the pipeline on a cron schedule (`0 * * * *`) without manual runs.

---

## 17. Authors

- **Ons Mhiri**: [@OnsMhiri](https://github.com/OnsMhiri)
- **Ahmed Chakcha**: [@Chaksterr](https://github.com/Chaksterr)
