# tasks.py
# Prefect task definitions for the RTE retraining pipeline.
# Each task wraps one existing script as a pipeline step.
# Order: fetch_data -> prepare_data -> validate_data -> compute_features -> train_models

import sys
import pathlib
import subprocess
from prefect import task, get_run_logger

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def run_script(script_path: str):
    """Run a Python script as a subprocess and forward its output to the Prefect logger."""
    logger = get_run_logger()
    full_path = PROJECT_ROOT / script_path

    logger.info(f"Running {script_path}...")
    result = subprocess.run(
        [sys.executable, str(full_path)],
        capture_output=True,
        text=True,
    )

    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)

    result.check_returncode()


@task(name="Fetch Data from API", retries=3, retry_delay_seconds=60)
def fetch_data():
    """Pull the latest records from the RTE Open Data API."""
    run_script("src/data/fetch_data.py")


@task(name="Prepare Data", retries=2, retry_delay_seconds=30)
def prepare_data():
    """Clean the raw CSV and save it as load_clean.parquet."""
    run_script("src/data/prepare.py")


@task(name="Validate Data", retries=1, retry_delay_seconds=10)
def validate_data():
    """Run Great Expectations checks on the clean data."""
    run_script("src/validation/validate.py")


@task(name="Compute Features", retries=1, retry_delay_seconds=10)
def compute_features():
    """Add lag and rolling statistics features."""
    run_script("src/features/compute_features.py")


@task(name="Train Models", retries=1, retry_delay_seconds=60)
def train_models():
    """Train all models and register the best one in MLflow."""
    run_script("src/models/train.py")
