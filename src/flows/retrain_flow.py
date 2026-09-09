# retrain_flow.py
# Prefect flow that runs the full RTE retraining pipeline.
#
# Run manually: uv run python src/flows/retrain_flow.py
# Triggered by drift: uv run python src/flows/retrain_flow.py --drift

import sys
import pathlib
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from prefect import flow, get_run_logger
from src.flows.tasks import fetch_data, prepare_data, validate_data, compute_features, train_models


@flow(name="RTE Daily Retrain")
def retrain_flow(triggered_by_drift: bool = False):
    """Run the 5-step retraining pipeline."""
    logger = get_run_logger()

    if triggered_by_drift:
        logger.warning("Flow triggered by drift alert.")
    else:
        logger.info("Starting retrain...")

    fetch_data()        # Step 1: Pull latest data from RTE API
    prepare_data()      # Step 2: Clean raw data
    validate_data()     # Step 3: Check data quality
    compute_features()  # Step 4: Add lag and rolling features
    train_models()      # Step 5: Train models and register champion

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift", action="store_true", help="Mark as triggered by drift")
    args = parser.parse_args()
    retrain_flow(triggered_by_drift=args.drift)
