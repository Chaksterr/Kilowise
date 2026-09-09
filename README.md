<div align="center">
  <h1>⚡ RTE Load Forecasting</h1>
  <p><strong>End-to-End MLOps Pipeline for French Electricity Demand Forecasting</strong></p>
  <p><em>A complete, production-grade local MLOps system that pulls real electricity consumption data from France's national grid operator (RTE), trains and evaluates competing forecasting models, and serves live predictions through a REST API with an interactive monitoring dashboard.</em></p>

  ![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
  ![Prefect](https://img.shields.io/badge/Prefect-3.x-1D5FFF?style=flat-square&logo=prefect&logoColor=white)
  ![MLflow](https://img.shields.io/badge/MLflow-2.16-0194E2?style=flat-square&logo=mlflow&logoColor=white)
  ![DVC](https://img.shields.io/badge/DVC-S3%2FMinIO-945DD6?style=flat-square&logo=dvc&logoColor=white)
  ![BentoML](https://img.shields.io/badge/BentoML-Serving-FF6B6B?style=flat-square)
  ![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
  ![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
</div>

---

## Table of Contents

1. [1. 📖 Project Overview](#1--project-overview)
2. [2. 🏗️ Architecture](#2-️-architecture)
3. [3. 🛠️ Technology Stack](#3-️-technology-stack)
4. [4. 📁 Project Structure](#4--project-structure)
5. [5. ⚙️ Infrastructure Services](#5-️-infrastructure-services)
6. [6. 🚀 Installation & Setup](#6--installation--setup)
7. [7. 🌊 Prefect — Pipeline Orchestration](#7--prefect--pipeline-orchestration)
8. [8. 🏃 Running the Pipeline](#8--running-the-pipeline)
9. [9. 🍱 Model Serving (BentoML)](#9--model-serving-bentoml)
10. [10. 📊 Monitoring Dashboard](#10--monitoring-dashboard)
11. [11. 💾 Data Versioning](#11--data-versioning)
12. [12. ✅ Data Quality Checks](#12--data-quality-checks)
13. [13. 📈 Evidently AI — Drift Detection](#13--evidently-ai--drift-detection)
14. [14. 🤖 Models](#14--models)
15. [15. 📌 Quick Reference](#15--quick-reference)
16. [16. 🏁 Conclusion](#16--conclusion)

---

## 1. 📖 Project Overview

**RTE Load Forecasting** is a complete, end-to-end local MLOps pipeline built to forecast France's national electricity consumption in real-time. It ingests 15-minute interval data from the **RTE Open Data API**, validates it, engineers features, trains three competing forecasting models, promotes the best one, and serves it as a live REST API — all orchestrated by Prefect and tracked by MLflow.

The project demonstrates a full machine learning lifecycle:

| Phase | What happens |
|---|---|
| **Ingestion** | Pulls fresh 15-minute electricity load data from the RTE API |
| **Versioning** | Hashes and stores every dataset version in MinIO via DVC |
| **Validation** | Enforces 4 data quality rules before any model sees the data |
| **Feature Engineering** | Computes lag features, rolling statistics, and calendar signals |
| **Training** | Trains XGBoost, Prophet, and Holt-Winters in parallel |
| **Evaluation & Promotion** | Picks the model with lowest MAPE; registers it as champion in MLflow |
| **Serving** | BentoML wraps the champion into a REST API at `localhost:3000` |
| **Monitoring** | Evidently AI detects data drift; Streamlit dashboard shows all metrics live |

---

## 2. 🏗️ Architecture

```mermaid
graph TB
    API[RTE Open Data API<br/>15-minute electricity readings]
    
    subgraph PREFECT["PREFECT PIPELINE (Orchestration)"]
        T1[fetch_data]
        T2[prepare]
        T3[validate]
        T4[features]
        T5[train]
        
        T1 --> T2
        T2 --> T3
        T3 --> T4
        T4 --> T5
    end
    
    API --> T1
    
    T1 --> MINIO[MinIO<br/>Data Store via DVC<br/>S3-compatible]
    T3 --> MLFLOW[MLflow<br/>Experiment Tracking<br/>Model Registry]
    T5 --> MLFLOW
    
    MLFLOW --> BENTO[BentoML<br/>REST API<br/>localhost:3000]
    BENTO --> DASH[Streamlit Dashboard<br/>localhost:8501]
    
    subgraph MONITOR["DRIFT MONITORING (Separate Process)"]
        EV[Evidently AI]
        COMP{Drift > 30%<br/>of features?}
        
        EV --> COMP
    end
    
    T4 --> EV
    COMP -->|YES| T1
    COMP -->|NO| HEALTHY[Model is healthy<br/>Continue serving]
    
    style API fill:#e1f5ff
    style PREFECT fill:#f0f0f0
    style MINIO fill:#c8e6c9
    style MLFLOW fill:#fff9c4
    style BENTO fill:#ffccbc
    style DASH fill:#f8bbd0
    style MONITOR fill:#e1bee7
    style COMP fill:#ffeb3b
```

---

## 3. 🛠️ Technology Stack

| Tool | Role |
|---|---|
| **RTE Open Data API** | Source of real 15-minute electricity load readings for France |
| **DVC + MinIO** | Version every dataset the same way Git versions code — stored locally in MinIO (S3-compatible) |
| **Great Expectations** | Validate data quality before any model sees new data |
| **MLflow** | Track every training run, compare models, register the champion in the model registry |
| **XGBoost** | Primary gradient-boosted tree model — champion in most runs |
| **Prophet** | Facebook's additive time series model — handles seasonality and holidays |
| **Holt-Winters** | Classical exponential smoothing baseline |
| **BentoML** | Package the champion model and expose it as a typed REST API |
| **Prefect** | Chain all pipeline steps into a single orchestrated flow with automatic retry, logging, and failure alerts |
| **Evidently AI** | Detect data drift between the training baseline and live data — triggers automatic retraining |
| **Streamlit + Plotly** | Premium dark-mode monitoring dashboard with live charts |
| **uv** | Ultra-fast Python package manager (replaces pip + venv) |
| **Docker Compose** | Runs MinIO, PostgreSQL, and MLflow locally — three containers, one command |

---

## 4. 📁 Project Structure

```text
RTE-load-forecasting/
│
├── src/
│   ├── data/
│   │   ├── fetch_data.py          # Pull latest records from RTE API + DVC push
│   │   └── prepare.py             # Clean raw CSV → load_clean.parquet
│   │
│   ├── validation/
│   │   ├── expectations.py        # Define the 4 data quality rules
│   │   └── validate.py            # Run rules — fail the pipeline if broken
│   │
│   ├── features/
│   │   └── compute_features.py    # Add lag features and rolling statistics
│   │
│   ├── models/
│   │   └── train.py               # Train all 3 models, log to MLflow, promote champion
│   │
│   ├── monitoring/
│   │   └── drift_report.py        # Evidently drift detection + JSON summary output
│   │
│   ├── serving/
│   │   └── service.py             # BentoML service definition
│   │
│   └── flows/
│       ├── tasks.py               # Wrap each script as a Prefect task
│       └── retrain_flow.py        # Assemble tasks into the full pipeline
│
├── data/
│   ├── raw/                       # eco2mix-national-tr.csv  (DVC-tracked → MinIO)
│   └── processed/                 # load_clean.parquet, features.parquet
│
├── reports/
│   └── monitoring/
│       ├── drift_report.html      # Evidently HTML report (embedded in dashboard)
│       └── drift_summary.json     # Drift numbers consumed by the dashboard
│
├── app.py                         # Streamlit dashboard entry point
├── bentofile.yaml                 # BentoML packaging config
├── dvc.yaml                       # DVC pipeline stage definitions
├── docker-compose.yml             # MinIO + MLflow local services
├── pyproject.toml                 # All project dependencies
└── .dvc/config                    # DVC remote → MinIO (s3://dvc-data)
```

---

## 5. ⚙️ Infrastructure Services

All local infrastructure runs through a single `docker-compose up -d` command.
Three containers start together and support each other:

```mermaid
graph LR
    CMD[docker-compose up -d]
    
    CMD --> PG[grid_postgres<br/>PostgreSQL 16<br/>Port: 5432]
    CMD --> MINIO[grid_minio<br/>MinIO<br/>Port: 9000/9001]
    
    PG --> |Metadata Store| MLF[MLflow Tracking Server<br/>localhost:5000<br/>started via scripts/run_mlflow.sh]
    MINIO --> |Artifact Store| MLF
    
    PG -.->|Stores| META[MLflow metadata<br/>runs, params, metrics, tags]
    MINIO -.->|Stores| DATA[DVC data versions<br/>Model artifacts]
    
    style CMD fill:#4CAF50,color:#fff
    style PG fill:#336791,color:#fff
    style MINIO fill:#C72E49,color:#fff
    style MLF fill:#0194E2,color:#fff
    style META fill:#e3f2fd
    style DATA fill:#fff3e0
```

| Container | URL | Purpose |
|---|---|---|
| `grid_postgres` | `localhost:5432` | MLflow backend database — stores every run, metric, and parameter |
| `grid_minio` | `http://localhost:9000` | S3-compatible object store — holds DVC data versions and MLflow model artifacts |
| `grid_minio` console | `http://localhost:9001` | MinIO web UI — browse your data buckets |
| MLflow server | `http://localhost:5000` | Experiment tracking UI — launched separately via `scripts/run_mlflow.sh` |

> **Why PostgreSQL?** MLflow defaults to a local SQLite file, but PostgreSQL makes the experiment store production-grade: multiple runs can write concurrently, the database persists through restarts, and it supports advanced queries for model comparison.

> **Why MinIO?** MLflow model artifacts (serialized `.pkl` files) and DVC data files are both stored in MinIO. This means one MinIO bucket serves as the single source of truth for both data and model versioning.

---

## 6. 🚀 Installation & Setup

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | Required |
| [`uv`](https://docs.astral.sh/uv/) | Fast package manager — install with `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Docker & Docker Compose | Required to run MinIO and MLflow |
| [Prefect Cloud account](https://app.prefect.cloud) | Free tier is sufficient |

**Step 1 — Clone the repository**
```bash
git clone https://github.com/your-username/RTE-load-forecasting.git
cd RTE-load-forecasting
```

**Step 2 — Install all dependencies**
```bash
uv sync
```

**Step 3 — Start local services**

Start PostgreSQL (MLflow backend), MinIO (data store), and then MLflow:
```bash
# Start PostgreSQL and MinIO
docker-compose up -d

# Start the MLflow tracking server (reads from PostgreSQL + MinIO)
bash scripts/run_mlflow.sh
```

| Container | URL | Role |
|---|---|---|
| `grid_postgres` | `localhost:5432` | MLflow backend — persists all run metadata |
| `grid_minio` | `http://localhost:9001` | Artifact store — data files and model binaries |
| MLflow server | `http://localhost:5000` | Experiment UI |

**Step 4 — Connect to Prefect Cloud**
```bash
uv run prefect cloud login
```

**Step 5 — Pull the existing data from MinIO**
```bash
uv run dvc pull
```

This downloads the raw CSV so you have the starting dataset. If MinIO is freshly set up, you can skip this step and run the pipeline to generate it.

---

## 7. 🌊 Prefect — Pipeline Orchestration

Prefect is the **orchestration engine** that wraps every pipeline step into a managed, observable task and chains them into a reproducible flow.

### What Prefect does in this project

| Concept | How it is used here |
|---|---|
| **Task** | Each script (`fetch_data`, `prepare`, `validate`, `features`, `train`) is wrapped as a `@task` in `src/flows/tasks.py`. A task is a single unit of work with automatic logging and retry logic. |
| **Flow** | `retrain_flow.py` assembles all tasks into a `@flow`. When you run the flow, Prefect executes them in order and tracks the entire run as one unit. |
| **Run tracking** | Every flow execution is logged to Prefect Cloud with status (running / completed / failed), duration, and links to each task's logs. |
| **Retry on failure** | Tasks are configured with `retries=2` — if the RTE API times out or a transient error occurs, Prefect retries automatically before marking a run as failed. |
| **State propagation** | If the `validate` task fails (data quality check broken), Prefect marks the whole flow as failed and stops — `train.py` never runs on bad data. |

### Viewing runs in Prefect Cloud

1. Go to [app.prefect.cloud](https://app.prefect.cloud)
2. Open **Flow Runs** in the left sidebar
3. Each row is one pipeline execution — click it to see every task's log, duration, and status

### Key files

| File | Purpose |
|---|---|
| `src/flows/tasks.py` | Defines each step as a `@task` with retry config and descriptions |
| `src/flows/retrain_flow.py` | The `@flow` entry point — calls tasks in sequence, handles drift-triggered retraining |

### Why not a cron schedule?

The pipeline is intentionally **manual** — run it whenever you want fresh data and updated models:

```bash
uv run python src/flows/retrain_flow.py
```

This is the correct pattern for a local MLOps project. To add automation in the future, the flow can be deployed to Prefect Cloud and triggered by a schedule or a webhook — no code changes needed.

---

## 8. 🏃 Running the Pipeline

### Run the full pipeline (one command)

```bash
uv run python src/flows/retrain_flow.py
```

This executes all 5 steps in order:

| Step | Script | What it does |
|---|---|---|
| 1 | `fetch_data.py` | Calls the RTE API, appends new rows to the CSV, pushes to MinIO via DVC |
| 2 | `prepare.py` | Cleans the raw CSV into a validated Parquet file |
| 3 | `validate.py` | Runs 4 Great Expectations checks — fails the pipeline if any rule is broken |
| 4 | `compute_features.py` | Computes lag features, rolling statistics, and calendar signals |
| 5 | `train.py` | Trains all 3 models, logs metrics to MLflow, registers the champion |

---

## 9. 🍱 Model Serving (BentoML)

### Start the prediction API

```bash
uv run bentoml serve src.serving.service:RTELoadService --reload
```

The API is available at `http://localhost:3000`.

### Example prediction request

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
| `hour` | int (0–23) | Hour of day |
| `dayofweek` | int (0–6) | Day of week (0 = Monday) |
| `month` | int (1–12) | Month of year |
| `is_holiday` | int (0 or 1) | French public holiday flag |
| `load_mw_lag_1h` | float | Electricity load 1 hour ago (MW) |
| `load_mw_lag_24h` | float | Electricity load 24 hours ago (MW) |
| `load_mw_lag_168h` | float | Electricity load 7 days ago (MW) |
| `load_mw_rolling_24h_mean` | float | 24-hour rolling average (MW) |
| `load_mw_rolling_24h_std` | float | 24-hour rolling standard deviation (MW) |

### Build and containerize for deployment

```bash
uv run bentoml build
uv run bentoml containerize rte_forecast_service:latest

# Push to Docker Hub
docker tag rte_forecast_service:latest your-dockerhub/rte-load-forecasting:latest
docker push your-dockerhub/rte-load-forecasting:latest
```

---

## 10. 📊 Monitoring Dashboard

### Start the Streamlit dashboard

```bash
uv run streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Dashboard tabs

| Tab | Content |
|---|---|
| **Overview** | Live load chart (last 7 days), KPI cards (current load, 7-day average, peak), hourly and daily patterns |
| **Model Performance** | Champion model banner, all MLflow runs ranked by MAPE, full metrics table |
| **Drift Report** | Drift status card, feature drift percentage, embedded Evidently HTML report |
| **Predictions** | Live BentoML API status, input form pre-filled from latest data, prediction result card |

> **Data freshness:** The dashboard re-reads all data every 5 minutes automatically. Click **↻ Refresh** for an immediate update.

---

## 11. 💾 Data Versioning

Every time `fetch_data.py` runs, it:

1. Appends new rows to `eco2mix-national-tr.csv`
2. Runs `dvc add` to compute a hash of the new file
3. Runs `dvc push` to upload the file to MinIO
4. Commits the updated `.dvc` pointer to Git and pushes to GitHub

GitHub stores only the tiny 5-line pointer file. MinIO stores the actual data.

**To reproduce any past data state:**
```bash
git checkout <commit-hash>
uv run dvc pull
```

---

## 12. ✅ Data Quality Checks

Four rules are enforced on every pipeline run before training begins. If any rule fails, the pipeline stops immediately and Prefect marks the run as failed.

| # | Check | Rule |
|---|---|---|
| 1 | No null timestamps | `date_heure` must never be null |
| 2 | No null load values | `consommation` must never be null |
| 3 | Load in valid physical range | Must be between 10,000 MW and 120,000 MW |
| 4 | No duplicate timestamps | Each timestamp must appear exactly once |

---

## 13. 📈 Evidently AI — Drift Detection

Evidently AI is a **Python library** (not a Docker service) that compares your live production data against the data your model was originally trained on. It does not need a running server — it runs as a script and writes its output to a file.

### What it does in this project

```mermaid
graph TB
    subgraph TRAIN["Training Data (Baseline/Reference)"]
        F1T[Feature 1 distribution]
        F2T[Feature 2 distribution]
        F3T[Feature 3 distribution]
        FTMORE[...]
    end
    
    subgraph LIVE["Last 7 Days of Live Data (Current)"]
        F1L[Feature 1 distribution]
        F2L[Feature 2 distribution]
        F3L[Feature 3 distribution]
        FLMORE[...]
    end
    
    TEST[Kolmogorov-Smirnov Test<br/>for each feature]
    
    F1T --> TEST
    F2T --> TEST
    F3T --> TEST
    FTMORE --> TEST
    
    F1L --> TEST
    F2L --> TEST
    F3L --> TEST
    FLMORE --> TEST
    
    TEST --> R1{Feature 1<br/>drifted?}
    TEST --> R2{Feature 2<br/>drifted?}
    TEST --> R3{Feature 3<br/>drifted?}
    
    R1 -->|SAME| NODRIFT1[No drift]
    R1 -->|SHIFTED| DRIFT1[Drift detected]
    R2 -->|SAME| NODRIFT2[No drift]
    R2 -->|SHIFTED| DRIFT2[Drift detected]
    R3 -->|SAME| NODRIFT3[No drift]
    R3 -->|SHIFTED| DRIFT3[Drift detected]
    
    DRIFT1 --> DEC{30%+ features<br/>drifted?}
    DRIFT2 --> DEC
    DRIFT3 --> DEC
    NODRIFT1 --> DEC
    NODRIFT2 --> DEC
    NODRIFT3 --> DEC
    
    DEC -->|YES| RETRAIN[Re-run full pipeline]
    DEC -->|NO| HEALTHY[Model is healthy]
    
    style TRAIN fill:#e3f2fd
    style LIVE fill:#fff3e0
    style TEST fill:#f3e5f5
    style DEC fill:#ffeb3b
    style RETRAIN fill:#ef5350,color:#fff
    style HEALTHY fill:#66bb6a,color:#fff
```

### How it is configured

| Parameter | Value |
|---|---|
| Statistical test | Kolmogorov-Smirnov (KS test) per feature |
| Reference window | The full dataset used at last training time |
| Current window | The last 7 days of new data |
| Drift threshold | 30% of features must drift to trigger retraining |
| Output format | HTML report + JSON summary |

### Output files

| File | Purpose |
|---|---|
| `reports/monitoring/drift_report.html` | Full visual Evidently report — embedded directly in the Streamlit dashboard |
| `reports/monitoring/drift_summary.json` | Structured numbers (drift percentage, which features drifted) consumed by the dashboard's KPI cards |

### Run drift detection manually

```bash
uv run python src/monitoring/drift_report.py
```

Open the Streamlit dashboard **Drift Report** tab to see the results immediately — no restart needed.

### Why Evidently instead of a manual check?

You could compute feature statistics manually with Pandas. But Evidently gives you:
- A **visual HTML report** with colour-coded feature distributions (instantly readable)
- **Automatic statistical test selection** based on feature type (numerical vs. categorical)
- A **JSON summary** that the dashboard can consume programmatically
- **Future extensibility** — Evidently supports data quality, model performance, and target drift checks with the same API

---

## 14. 🤖 Models

Three models are trained on every run using **walk-forward cross-validation (3 folds)**. The model with the lowest MAPE on the validation set is registered as champion.

| Model | Type | Key strengths |
|---|---|---|
| **XGBoost** | Gradient Boosted Trees | Captures non-linear feature interactions; uses all lag and calendar features; typically the champion |
| **Prophet** | Additive Time Series | Handles multiple seasonalities (daily, weekly, annual) and French public holidays automatically |
| **Holt-Winters** | Exponential Smoothing | Fast, interpretable statistical baseline; no feature engineering required |

All models are:
- Logged to MLflow with parameters, metrics (MAE, RMSE, MAPE per fold), and serialized model artifact
- Registered in the MLflow Model Registry
- Available for comparison in the **Model Performance** tab of the dashboard

---

## 15. 📌 Quick Reference

### Running Services

| Service | URL | How to start |
|---|---|---|
| **Streamlit Dashboard** | `http://localhost:8501` | `uv run streamlit run app.py` |
| **BentoML Prediction API** | `http://localhost:3000` | `uv run bentoml serve src.serving.service:RTELoadService --reload` |
| **MLflow Tracking UI** | `http://localhost:5000` | `bash scripts/run_mlflow.sh` |
| **MinIO Console** | `http://localhost:9001` | Started automatically by `docker-compose up -d` |
| **PostgreSQL** | `localhost:5432` | Started automatically by `docker-compose up -d` |
| **Prefect Cloud** | `https://app.prefect.cloud` | Browser — view all flow run history |

---

### Environment Setup (first time only)

```bash
# 1. Install all dependencies
uv sync

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Copy environment variables template and fill in your values
cp .env.example .env

# 4. Start PostgreSQL and MinIO containers
docker-compose up -d

# 5. Start the MLflow tracking server
bash scripts/run_mlflow.sh

# 6. Connect to Prefect Cloud
uv run prefect cloud login

# 7. Pull the versioned data from MinIO
uv run dvc pull
```

---

### Infrastructure

```bash
# Start all containers (PostgreSQL + MinIO)
docker-compose up -d

# Stop all containers (data is preserved)
docker-compose down

# Stop and wipe all container data
docker-compose down -v

# Check container status
docker-compose ps

# Start MLflow tracking server
bash scripts/run_mlflow.sh
```

---

### Running the Pipeline

```bash
# Run the complete pipeline (fetch → clean → validate → features → train)
uv run python src/flows/retrain_flow.py

# Run drift detection only (does NOT retrain unless drift > threshold)
uv run python src/monitoring/drift_report.py
```

---

### Running Pipeline Steps Individually

```bash
# Step 1 — Fetch new data from the RTE API and push to MinIO
uv run python src/data/fetch_data.py

# Step 2 — Clean raw CSV → load_clean.parquet
uv run python src/data/prepare.py

# Step 3 — Validate data quality (Great Expectations)
uv run python src/validation/validate.py

# Step 4 — Compute lag features and rolling statistics
uv run python src/features/compute_features.py

# Step 5 — Train all 3 models, log to MLflow, promote champion
uv run python src/models/train.py
```

---

### Model Serving (BentoML)

```bash
# Start the prediction API (development mode with auto-reload)
uv run bentoml serve src.serving.service:RTELoadService --reload

# Test the API with a sample prediction
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{"input_data": {"hour": 14, "dayofweek": 1, "month": 9, "is_holiday": 0,
       "load_mw_lag_1h": 52000, "load_mw_lag_24h": 51000,
       "load_mw_lag_168h": 49000, "load_mw_rolling_24h_mean": 51500,
       "load_mw_rolling_24h_std": 800}}'

# Build a BentoML package (for containerization)
uv run bentoml build

# Containerize the service as a Docker image
uv run bentoml containerize rte_forecast_service:latest
```

---

### Dashboard

```bash
# Start the Streamlit monitoring dashboard
uv run streamlit run app.py

# Open in browser
# http://localhost:8501
```

---

### MLflow

```bash
# Open the MLflow UI
# http://localhost:5000

# List all registered model versions from the command line
uv run python -c "
import mlflow
client = mlflow.tracking.MlflowClient('http://localhost:5000')
for m in client.search_registered_models():
    print(m.name)
"
```

---

### DVC Data Versioning

```bash
# Download the current data version from MinIO
uv run dvc pull

# Upload local data changes to MinIO
uv run dvc push

# Show DVC pipeline DAG
uv run dvc dag

# Reproduce the DVC pipeline (runs all stages if inputs changed)
uv run dvc repro

# Check what files DVC is tracking
uv run dvc status
```

---

## 16. 🏁 Conclusion

This project delivers a complete, reproducible MLOps lifecycle for a real-world forecasting problem — from raw API data to a live serving endpoint — using exclusively open-source tools running locally.

By building every component from scratch (data ingestion, versioning, validation, feature engineering, training, serving, monitoring, and dashboarding), the project demonstrates that production-grade MLOps patterns are fully achievable on a local machine without any cloud dependency.

The architecture is designed to be cloud-ready: replacing MinIO with AWS S3, the local MLflow server with a managed instance, and the local BentoML server with a containerized deployment on Azure or AWS would require only environment variable changes — no code modifications.

### 🔮 Future Perspectives

As a next step for expanding this architecture, we plan to provision an **Azure Virtual Machine (VM)** to host a remote **Prefect Worker**. This will allow us to test actual cron-based scheduling (`cron: 0 * * * *`) in a real cloud environment, enabling the pipeline to run completely autonomously on a fixed schedule while still orchestrating our data pipelines.

---

*Developed by Ons Mhiri and Ahmad Chakcha*
