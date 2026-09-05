# RTE Load Forecasting — Setup Instructions

Complete sequence from zero to a running local stack (Postgres + MinIO + MLflow + DVC).

## 1. Project & Git

```bash
mkdir rte-load-forecasting && cd rte-load-forecasting
git init
git remote add origin <your-repo-url>
```

## 2. `.gitignore`

Create `.gitignore` in the repo root:

```
data/
.env
__pycache__/
*.pyc
.venv/
mlruns/
.ipynb_checkpoints/
```

## 3. Install uv (one-time)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 4. Dependencies

Add `pyproject.toml` with all project dependencies (dvc[s3], mlflow, scikit-learn,
prophet, xgboost, shap, prefect, bentoml, evidently, feast, great_expectations).

Install everything — this is the ONLY install step in the whole project:

```bash
uv sync
```

Verify installation is complete:

```bash
uv run dvc --version
uv run mlflow --version
uv run python -c "import xgboost, prophet, sklearn; print('ok')"
```

If `prophet` or `xgboost` fail to build: install system build tools
(`build-essential` on Linux, Xcode CLI tools on Mac) and rerun `uv sync`.

## 5. Initialize DVC

```bash
uv run dvc init
```

This creates `.dvc/config`, `.dvc/.gitignore`, `.dvcignore` automatically.

## 6. Download the raw dataset

```bash
mkdir -p data/raw
curl -o data/raw/eco2mix-national-tr.csv <RTE-dataset-URL>
```

## 7. Environment variables

Create `.env` in the repo root (real values, gitignored):

```
POSTGRES_USER=mlflow
POSTGRES_PASSWORD=mlflow
POSTGRES_DB=mlflow
POSTGRES_PORT=5432

MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=minioadmin
MINIO_PORT=9000
MINIO_CONSOLE_PORT=9001

AWS_ACCESS_KEY_ID=minioadmin
AWS_SECRET_ACCESS_KEY=minioadmin
MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
MLFLOW_PORT=5000
MLFLOW_ARTIFACT_BUCKET=mlflow-artifacts
```

Create `.env.example` with the same keys, empty values, and commit it to git.

## 8. Docker Compose

Create `docker-compose.yml` in the repo root:

```yaml
services:
  postgres:
    image: postgres:16
    container_name: grid_postgres
    restart: unless-stopped
    environment:
      POSTGRES_USER: ${POSTGRES_USER}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: ${POSTGRES_DB}
    ports:
      - "${POSTGRES_PORT}:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  minio:
    image: minio/minio:latest
    container_name: grid_minio
    restart: unless-stopped
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: ${MINIO_ROOT_USER}
      MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD}
    ports:
      - "${MINIO_PORT}:9000"
      - "${MINIO_CONSOLE_PORT}:9001"
    volumes:
      - minio_data:/data

volumes:
  postgres_data:
  minio_data:
```

## 9. MLflow start script

```bash
mkdir -p scripts
```

Create `scripts/run_mlflow.sh`:

```bash
#!/usr/bin/env bash
set -a
source .env
set +a

uv run mlflow server \
  --backend-store-uri postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@localhost:${POSTGRES_PORT}/${POSTGRES_DB} \
  --default-artifact-root s3://${MLFLOW_ARTIFACT_BUCKET}/ \
  --host 0.0.0.0 \
  --port ${MLFLOW_PORT}
```

Make it executable:

```bash
chmod +x scripts/run_mlflow.sh
```

## 10. Start Postgres and MinIO

```bash
docker compose up -d postgres minio
docker compose ps
```

Both `grid_postgres` and `grid_minio` should show `Up`.

## 11. Create MinIO buckets

Open `http://localhost:9001`, log in with `minioadmin` / `minioadmin`, and
create two buckets:

- `mlflow-artifacts`
- `dvc-data`

## 12. Start MLflow tracking server

Run in a separate terminal, keep it running:

```bash
./scripts/run_mlflow.sh
```

Verify at `http://localhost:5000`.

## 13. Configure DVC's remote (MinIO)

```bash
uv run dvc remote add -d minio s3://dvc-data
uv run dvc remote modify minio endpointurl http://localhost:9000
uv run dvc remote modify --local minio access_key_id minioadmin
uv run dvc remote modify --local minio secret_access_key minioadmin
uv run dvc remote list
```

Expected output:

```
minio    s3://dvc-data
```

## 14. Track the raw dataset with DVC

```bash
uv run dvc add data/raw/eco2mix-national-tr.csv
uv run dvc push
```

## 15. Commit everything to git

```bash
git add data/raw/eco2mix-national-tr.csv.dvc data/.gitignore .dvc .dvcignore \
  .gitignore pyproject.toml uv.lock docker-compose.yml scripts/ .env.example
git commit -m "Project setup: DVC, MLflow, MinIO, raw RTE dataset tracked"
git push -u origin main
```

## 16. Data Preparation (Cleaning)

The raw dataset contains missing real-time readings that must be dropped. We also need to format the timestamps and convert the CSV to an optimized Parquet file. 

To clean the data, run:
```bash
uv run python src/data/prepare.py
```

## 17. Data Validation

To validate the **cleaned** dataset against our defined Great Expectations rules (e.g., checking for nulls and realistic MW bounds), run:

```bash
uv run python src/validation/validate.py
```

## 18. DVC Tracking (Prepare)

To formally add this data preparation step to your DVC pipeline, run:

```bash
uv run dvc stage add -n prepare \
  -d data/raw/eco2mix-national-tr.csv \
  -d src/data/prepare.py \
  -o data/processed/load_clean.parquet \
  uv run python src/data/prepare.py
```

## 19. DVC Tracking (Featurize)

To add the feature engineering step to your DVC pipeline, run:

```bash
uv run dvc stage add -n featurize \
  -d data/processed/load_clean.parquet \
  -d src/features/compute_features.py \
  -o data/processed/features.parquet \
  uv run python src/features/compute_features.py
```

## 20. Teammate Workflow (How to collaborate)

Because we are using isolated local Docker environments, DVC acts as a pipeline orchestrator. When your teammate pulls your code, they do **not** run `dvc pull` (since their local MinIO is empty). Instead, they run the pipeline locally:

1. **Get the latest code and packages:**
   ```bash
   git pull origin main
   uv sync
   ```
2. **Reproduce the pipeline using DVC:**
   ```bash
   uv run dvc repro
   ```
   *DVC will read the `dvc.yaml` file, automatically run `prepare.py` and `compute_features.py` in the correct order, and generate the exact same features on their machine!*

---

## Quick reference — daily startup (after initial setup)

```bash
docker compose up -d postgres minio
./scripts/run_mlflow.sh   # separate terminal, keep running
```

## Quick reference — shutdown

```bash
docker compose down
```

(add `-v` to also wipe volumes — deletes all MLflow runs and MinIO data)
