#!/usr/bin/env bash
set -a
source .env
set +a

uv run mlflow server \
  --backend-store-uri postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@localhost:${POSTGRES_PORT}/${POSTGRES_DB} \
  --default-artifact-root s3://${MLFLOW_ARTIFACT_BUCKET}/ \
  --host 0.0.0.0 \
  --port ${MLFLOW_PORT}
