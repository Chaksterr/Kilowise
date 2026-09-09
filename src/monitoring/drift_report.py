# drift_report.py
# Compares the training data (reference) against the last 7 days (current).
# If more than 30% of features have drifted, the retrain flow is triggered.
#
# Run manually: uv run python src/monitoring/drift_report.py

import sys
import pathlib
import pandas as pd
from datetime import timedelta
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    features_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
    report_path   = PROJECT_ROOT / "reports" / "monitoring" / "drift_report.html"

    if not features_path.exists():
        print("features.parquet not found. Run the pipeline first.")
        return

    # Load data and split into reference (old) vs current (last 7 days)
    df = pd.read_parquet(features_path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("datetime").reset_index(drop=True)

    cutoff  = df["datetime"].max() - timedelta(days=7)
    ref_df  = df[df["datetime"] <= cutoff].copy()
    curr_df = df[df["datetime"] >  cutoff].copy()

    print(f"Reference: {len(ref_df):,} rows  |  Current (last 7 days): {len(curr_df):,} rows")

    if len(curr_df) < 24:
        print(f"Not enough current data ({len(curr_df)} rows). Need at least 24.")
        return

    # Keep only feature columns for comparison
    feature_cols = [
        "hour", "dayofweek", "month", "is_holiday",
        "load_mw_lag_1h", "load_mw_lag_24h", "load_mw_lag_168h",
        "load_mw_rolling_24h_mean", "load_mw_rolling_24h_std", "load_mw",
    ]
    available = [c for c in feature_cols if c in df.columns]
    ref_df    = ref_df[available]
    curr_df   = curr_df[available]

    # Run Evidently drift report
    from evidently import Report
    from evidently.presets import DataDriftPreset

    print("Running drift report...")
    report  = Report(metrics=[DataDriftPreset()])
    results = report.run(reference_data=ref_df, current_data=curr_df)

    # Save HTML report to disk
    report_path.parent.mkdir(parents=True, exist_ok=True)
    results.save_html(str(report_path))
    print(f"Report saved: {report_path}")

    # Parse drift results
    result_dict   = results.dict()
    drift_metric  = result_dict.get("metrics", [{}])[0].get("value", {})
    share_drifted = drift_metric.get("share_of_drifted_columns", 0)
    is_drifted    = share_drifted > 0.3

    # Save a JSON summary so the dashboard can read real numbers
    import json
    from datetime import datetime as dt
    summary = {
        "share_drifted": share_drifted,
        "threshold": 0.3,
        "drift_detected": is_drifted,
        "checked_at": dt.utcnow().isoformat(),
    }
    summary_path = report_path.parent / "drift_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Parse drift results
    result_dict   = results.dict()
    drift_metric  = result_dict.get("metrics", [{}])[0].get("value", {})
    share_drifted = drift_metric.get("share_of_drifted_columns", 0)
    is_drifted    = share_drifted > 0.3

    print()
    print("=" * 45)
    print("DRIFT REPORT SUMMARY")
    print("=" * 45)
    print(f"  Share of drifted features : {share_drifted:.1%}")
    print(f"  Threshold                 : 30%")
    print(f"  Drift detected            : {'YES' if is_drifted else 'NO'}")
    print("=" * 45)

    # Trigger retrain if drift exceeds the threshold
    if is_drifted:
        print("Drift detected. Triggering retrain flow...")
        from src.flows.retrain_flow import retrain_flow
        retrain_flow(triggered_by_drift=True)
    else:
        print("No significant drift. Model is healthy.")


if __name__ == "__main__":
    main()
