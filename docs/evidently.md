# Evidently: Core Concepts & Cheat Sheet

Your XGBoost model was trained on data from June–September 2026 and achieves 0.68% MAPE. But what happens in December 2026? Electricity demand patterns shift drastically in winter — different temperatures, shorter days, more heating. The model will start making worse predictions, but nobody will know unless someone is watching.

**Evidently** is a **monitoring library** that automatically compares today's data against the training data and raises an alarm if they diverge too much. It answers the question: *"Is the data the model is seeing today still similar to what it was trained on?"*

Think of Evidently as a **quality control inspector on a factory line**.

---

## 1. The Core Analogy

Imagine a factory that makes coffee mugs:

1. **Reference batch** (training data): The first 1,000 mugs produced were perfect — right weight, right diameter, right colour. This is the **baseline**.

2. **Current batch** (live data): Today's 500 mugs come off the line. The inspector compares them to the reference batch.

3. **Drift detection**: If today's mugs are 20% heavier on average, the inspector flags it: "Something changed in the clay mixture — investigate!" This is **data drift**.

4. **Report**: The inspector writes a full quality report listing every measurement that deviated. This is the **Evidently HTML Report**.

In ML terms: if the electricity demand patterns (your features) shift significantly compared to training, Evidently flags it and triggers a retraining.

---

## 2. Key Concept: Reference vs Current Data

This is the most important concept in Evidently.

```
Reference data = the data the model was TRAINED on
                 → this is "normal" and what the model expects
                 → usually: first 80% of your dataset

Current data   = the data coming IN TODAY
                 → this is what we're checking
                 → usually: last N days of live data
```

Evidently compares the **statistical distribution** of every feature between reference and current. If they differ beyond a threshold → **drift detected**.

### Concrete example for this project

```
Feature: load_mw_lag_1h

Reference (summer training data):
  min = 28,000 MW
  mean = 48,000 MW
  max = 72,000 MW

Current (winter production data):
  min = 38,000 MW      ← shifted up
  mean = 61,000 MW     ← shifted up by 13,000 MW
  max = 87,000 MW      ← shifted up

Result: ⚠️ DRIFT DETECTED — the lag feature distribution has moved significantly
```

The model was calibrated for 48,000 MW as "normal". Seeing 61,000 MW as normal means its predictions will be systematically off.

---

## 3. Key Concept: What is Data Drift?

**Drift** = the statistical properties of your input features changed over time.

### Example 1 — Seasonal drift

In summer (training), the `hour` feature drives this pattern:
```
9am  → load ≈ 55,000 MW (office start)
7pm  → load ≈ 52,000 MW (evening cooking)
3am  → load ≈ 35,000 MW (night low)
```

In winter (production), cold weather shifts everything up:
```
8am  → load ≈ 68,000 MW (heating + office)
6pm  → load ≈ 65,000 MW (heating + evening)
4am  → load ≈ 42,000 MW (night heating)
```

The model never saw these magnitudes during training → its predictions will be too low.

### Example 2 — Holiday calendar drift

If you trained with summer holidays (July/August) but now it's Christmas:
```
Reference: is_holiday = 1  for 8% of timestamps
Current:   is_holiday = 1  for 22% of timestamps  ← very different
```

Evidently detects this and flags the `is_holiday` feature as drifted.

---

## 4. Key Concept: The Statistical Tests

Evidently automatically picks the right statistical test per column type:

### For numerical features (load values, lag features, rolling means)
**KS Test** (Kolmogorov-Smirnov):
- Compares the full shape of two distributions, not just their mean
- Returns a **p-value**: if p < 0.05 → drift is statistically significant (not just random noise)

### For categorical features (hour, dayofweek, is_holiday)
**Chi-squared test** or **Jensen-Shannon divergence**:
- Compares how often each category appears
- e.g., "In training, Monday was 14% of data. Now it's 9%." → drift

You do not need to choose the test — Evidently selects it automatically based on data type.

---

## 5. Generating a Drift Report

```python
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Load data
df = pd.read_parquet("data/processed/features.parquet")

feature_cols = [
    'hour', 'dayofweek', 'month', 'is_holiday',
    'load_mw_lag_1h', 'load_mw_lag_24h', 'load_mw_lag_168h',
    'load_mw_rolling_24h_mean', 'load_mw_rolling_24h_std'
]

# Split: first 70% = reference, last 30% = current
split = int(len(df) * 0.7)
reference = df.iloc[:split][feature_cols]
current   = df.iloc[split:][feature_cols]

# Build and run the report
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=reference, current_data=current)

# Save as interactive HTML
report.save_html("reports/monitoring/drift_report.html")
print("Report saved → open reports/monitoring/drift_report.html in your browser")
```

Open `drift_report.html` and you see:

```
📊 Data Drift Report — Generated 2026-09-08

Dataset Drift: ✅ NOT DETECTED  (3 / 9 features drifted, threshold = 50%)

Feature-level results:
┌──────────────────────────┬──────────┬───────────┬─────────┐
│ Feature                  │ Drift?   │ Test      │ p-value │
├──────────────────────────┼──────────┼───────────┼─────────┤
│ load_mw_lag_1h           │ ✅ No    │ KS Test   │ 0.23    │
│ load_mw_lag_24h          │ ✅ No    │ KS Test   │ 0.11    │
│ load_mw_lag_168h         │ ✅ No    │ KS Test   │ 0.34    │
│ hour                     │ ✅ No    │ Chi-sq    │ 0.45    │
│ dayofweek                │ ✅ No    │ Chi-sq    │ 0.67    │
│ month                    │ ⚠️ YES  │ Chi-sq    │ 0.001   │
│ is_holiday               │ ⚠️ YES  │ Chi-sq    │ 0.003   │
│ load_mw_rolling_24h_mean │ ⚠️ YES  │ KS Test   │ 0.002   │
│ load_mw_rolling_24h_std  │ ✅ No    │ KS Test   │ 0.18    │
└──────────────────────────┴──────────┴───────────┴─────────┘
```

Plus interactive distribution charts comparing reference vs current for every feature.

---

## 6. Monitoring Model Performance (not just data)

You can also track whether prediction **accuracy** is degrading over time — not just the input features.

```python
from evidently.metric_preset import RegressionPreset

# Add actual predictions to your dataframe
reference['prediction'] = model.predict(reference[feature_cols])
current['prediction']   = model.predict(current[feature_cols])

report = Report(metrics=[RegressionPreset()])
report.run(
    reference_data=reference.rename(columns={'load_mw': 'target'}),
    current_data=current.rename(columns={'load_mw': 'target'})
)
report.save_html("reports/monitoring/accuracy_report.html")
```

This tracks:
- **MAE over time** → is the average error rising?
- **Prediction bias** → is the model consistently over- or under-predicting?
- **Error by segment** → is accuracy worse on weekends? On peak hours?

---

## 7. Connecting to Prefect: The Retrain Trigger

The real power is using Evidently's result programmatically to decide whether to retrain.

```python
from prefect import task

@task
def check_drift_and_retrain():
    df = pd.read_parquet("data/processed/features.parquet")
    reference = df.head(3000)[feature_cols]
    current   = df.tail(500)[feature_cols]

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    # Save the HTML for the team to review
    report.save_html("reports/monitoring/drift_report.html")

    # Read the result programmatically
    result = report.as_dict()
    drift_detected = result["metrics"][0]["result"]["dataset_drift"]

    if drift_detected:
        print("⚠️ Drift detected — triggering model retraining")
        # This will call your training script automatically
        import subprocess
        subprocess.run(["uv", "run", "python", "src/models/train.py"], check=True)
    else:
        print("✅ No drift — model is still healthy, skipping retraining")
```

---

## 8. The Full Self-Healing Loop

```
Prefect Schedule (every day at 2am)
         │
         ▼
  validate_data()        ← Great Expectations
         │
         ▼
  prepare_data()         ← clean CSV → parquet
         │
         ▼
  compute_features()     ← lag, rolling, calendar
         │
         ▼
  check_drift()          ← Evidently compares reference vs current
         │
   ┌─────┴──────┐
   │            │
drift?        no drift?
   │            │
   ▼            ▼
train_model()  done ✅   ← model is healthy, no action needed
   │
   ▼
new XGBoost version
registered in MLflow
```

---

## 9. Core Commands

```bash
# Install evidently (already in pyproject.toml)
uv sync

# Run the drift report script manually
uv run python src/monitoring/drift_report.py

# Open the generated HTML report in your browser
xdg-open reports/monitoring/drift_report.html
```

---

## Summary

| Concept | What it is | Example |
|---------|-----------|---------|
| **Reference data** | Training data = the "normal" baseline | First 70% of features.parquet |
| **Current data** | Live data = what we're checking today | Last 500 rows |
| **Drift** | Statistical distributions have shifted | `rolling_mean` went from 48k → 61k MW |
| **KS Test** | Detects drift in numerical features | p-value < 0.05 = drift |
| **Chi-squared** | Detects drift in categorical features | `is_holiday` frequency changed |
| **HTML Report** | Visual output comparing all features | `reports/monitoring/drift_report.html` |
| **Retrain trigger** | Programmatic drift check → call train.py | `report.as_dict()["dataset_drift"]` |
