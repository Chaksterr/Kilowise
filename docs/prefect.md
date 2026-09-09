# Prefect: Core Concepts & Cheat Sheet

Right now, to retrain your model you have to manually open a terminal and run three scripts one by one. If you forget, the model gets stale. If one step crashes, the next one runs on bad data and nobody is watching.

**Prefect** is an **orchestration tool** — it runs your entire pipeline automatically on a schedule, monitors every step, retries failures, and alerts you when something goes wrong.

Think of Prefect as a **professional kitchen manager**.

---

## 1. The Core Analogy

To understand Prefect, think of running a restaurant kitchen:

1. **Individual cooking steps (`@task`)**: Chopping onions, grilling meat, plating the dish — each is a separate, independent step. In Prefect, each step in your ML pipeline is a **Task**: cleaning data, computing features, training the model.

2. **The full recipe (`@flow`)**: The head chef writes the full recipe: "First chop onions, then grill the meat, then plate." This is a **Flow** — it chains tasks together in the right order. If the grill fails, you stop right there and don't try to plate an empty dish.

3. **The schedule (`cron`)**: "Run this recipe every morning at 6am" — this is a **Schedule**. You set it once and Prefect runs the flow forever without you doing anything.

4. **The kitchen log**: Every run is recorded — what succeeded, what failed, how long each step took, and why it crashed if it did. You see this in the **Prefect UI**.

---

## 2. Key Concept: Tasks

A **task** is a single step in your pipeline. You create one by adding `@task` above any normal Python function.

```python
from prefect import task

@task
def prepare_data():
    """Step 1: Clean raw CSV → clean parquet"""
    import subprocess
    subprocess.run(["uv", "run", "python", "src/data/prepare.py"], check=True)
    print("✅ Data prepared")

@task
def compute_features():
    """Step 2: Build lag & rolling features"""
    import subprocess
    subprocess.run(["uv", "run", "python", "src/features/compute_features.py"], check=True)
    print("✅ Features computed")

@task
def train_model():
    """Step 3: Train XGBoost and log to MLflow"""
    import subprocess
    subprocess.run(["uv", "run", "python", "src/models/train.py"], check=True)
    print("✅ Model trained and registered")
```

### Task with automatic retry

If `prepare_data()` fails because the network is briefly down, configure it to retry:

```python
@task(retries=3, retry_delay_seconds=60)
def prepare_data():
    # Prefect will retry this up to 3 times, waiting 60 seconds between each attempt
    ...
```

---

## 3. Key Concept: Flows

A **flow** connects tasks together and defines the order of execution.

```python
from prefect import flow

@flow(name="RTE Daily Retraining")
def retrain_flow():
    prepare_data()       # runs first
    compute_features()   # runs only after prepare_data() completes
    train_model()        # runs only after compute_features() completes
    print("🏁 Pipeline complete!")
```

If `prepare_data()` raises an exception, `compute_features()` and `train_model()` are automatically skipped — you never get a model trained on stale data.

### Run manually for testing

```python
if __name__ == "__main__":
    retrain_flow()
```

---

## 4. Key Concept: Schedules (cron)

```python
from prefect.schedules import CronSchedule

@flow(
    name="RTE Daily Retraining",
    schedules=[CronSchedule(cron="0 2 * * *")]
)
def retrain_flow():
    ...
```

### How to read cron syntax

```
"0 2 * * *"
 │ │ │ │ └─ day of week  (* = every day)
 │ │ │ └─── month        (* = every month)
 │ │ └───── day of month (* = every day)
 │ └─────── hour         (2 = 2am)
 └───────── minute       (0 = at minute 0)
```

Common examples:

```
"0 2 * * *"     → every day at 2am        (daily retraining)
"0 * * * *"     → every hour              (frequent monitoring)
"0 9 * * 1"     → every Monday at 9am     (weekly report)
"*/15 * * * *"  → every 15 minutes        (real-time monitoring)
```

---

## 5. Key Concept: Workers

A **worker** is the process on your machine that picks up scheduled flows and executes them.

```bash
# Start a local worker — keep this terminal open
prefect worker start --pool "local-pool"
```

- Prefect Cloud = the **calendar** (knows "run the pipeline at 2am")
- Worker = the **chef** (is physically running and executes the code)

Without a running worker, the schedule triggers but nothing executes.

---

## 6. What you will build for Leg 4

File: `src/flows/retrain_flow.py`

```python
from prefect import flow, task
from prefect.schedules import CronSchedule

@task
def validate_data():
    import subprocess
    subprocess.run(["uv", "run", "python", "src/validation/validate.py"], check=True)

@task
def prepare_data():
    import subprocess
    subprocess.run(["uv", "run", "python", "src/data/prepare.py"], check=True)

@task
def compute_features():
    import subprocess
    subprocess.run(["uv", "run", "python", "src/features/compute_features.py"], check=True)

@task
def train_model():
    import subprocess
    subprocess.run(["uv", "run", "python", "src/models/train.py"], check=True)

@task
def check_drift():
    import subprocess
    subprocess.run(["uv", "run", "python", "src/monitoring/drift_report.py"], check=True)

@flow(
    name="RTE Daily Retraining",
    schedules=[CronSchedule(cron="0 2 * * *")]
)
def retrain_flow():
    validate_data()
    prepare_data()
    compute_features()
    train_model()
    check_drift()

if __name__ == "__main__":
    retrain_flow()
```

---

## 7. Core Commands

```bash
# Run a flow manually (for testing)
uv run python src/flows/retrain_flow.py

# Start a local worker to execute scheduled flows
prefect worker start --pool "local-pool"

# Open the local Prefect UI
prefect server start   # then visit http://localhost:4200
```

---

## Summary

| Concept | What it is | Example |
|---------|-----------|---------|
| **Task** | One step with `@task` | `prepare_data()`, `train_model()` |
| **Flow** | Full pipeline with `@flow` | chains all tasks in order |
| **Schedule** | When to run automatically | `cron="0 2 * * *"` = every day at 2am |
| **Worker** | Process that executes flows | `prefect worker start` |
| **UI** | Dashboard to see run history | http://localhost:4200 |
