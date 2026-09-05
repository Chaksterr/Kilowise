# DVC (Data Version Control): Core Concepts & Cheat Sheet

Git is amazing for tracking code, but it completely breaks if you try to commit a 500MB CSV file or a 2GB machine learning model.

**DVC (Data Version Control)** solves this. It acts exactly like Git, but it is built to handle massive data files and orchestrate machine learning pipelines.

Think of DVC as a **Recipe Book for your data**.

---

## 1. The Core Analogy

To understand DVC, think of cooking a meal in a restaurant:

1. **The Ingredient Tracker (`dvc add`)**: You receive a giant delivery of raw meat (raw data). You don't want to store this in your tiny office filing cabinet (Git). So, you put the meat in a massive freezer (MinIO/S3), and put a tiny post-it note in your filing cabinet that says "Meat is in Freezer #4". Git tracks the post-it note.
2. **The Recipe (`dvc stage add`)**: You write down the instructions: "Take the meat, run it through the grinder (`prepare.py`), and the output is burgers (`load_clean.parquet`)." This recipe is saved as `dvc.yaml`.
3. **The Chef (`dvc repro`)**: When a new employee joins, they don't have to guess what to do. They shout "Chef, cook!" (`dvc repro`). DVC reads the `dvc.yaml` recipe book, fetches the meat from the freezer, and automatically runs the grinder for them.

---

## 2. Core Commands to Remember

### Tracking Raw Data (One-Time Setup)
```bash
dvc add data/raw/eco2mix-national-tr.csv
```
* **What it does:** Calculates a unique hash for the large file. Creates a tiny text file (`.dvc`) holding that hash.
* **Next Step:** You `git add` the `.dvc` file, and `dvc push` the actual data to the cloud (MinIO).

### Writing a Pipeline Stage (Building the Recipe)
```bash
uv run dvc stage add -n prepare \
  -d data/raw/eco2mix-national-tr.csv \
  -d src/data/prepare.py \
  -o data/processed/load_clean.parquet \
  uv run python src/data/prepare.py
```
* **What it does:** Creates or updates the `dvc.yaml` file. 
* **Flags:** 
  * `-n`: Name of the stage (e.g., "prepare")
  * `-d`: Dependencies (inputs that trigger the script to run)
  * `-o`: Outputs (the result we want to track)
  * The final line is the exact terminal command to execute.

### Running the Pipeline (The Chef)
```bash
uv run dvc repro
```
* **What it does:** Scans the `dvc.yaml` file. If any dependencies (code or data) have changed since the last run, it automatically executes the script. If nothing changed, it does nothing and says "Everything is up to date".
* **Why it's magic:** If you have a 10-step pipeline, `dvc repro` figures out exactly which steps need to run and in what order.

### Syncing with the Cloud (The Delivery Truck)
* **`dvc push`**: Uploads your tracked datasets and pipeline outputs to your remote storage (MinIO / S3).
* **`dvc pull`**: Downloads the correct datasets from remote storage based on the `.dvc` files in your Git history.

---

## 3. Team Collaboration Workflow

When two people are working on the same DVC project, here is exactly how Person B joins in:

**Scenario A: You share a cloud storage bucket (AWS S3)**
1. `git pull` (Gets the latest code and `dvc.yaml`)
2. `uv sync` (Installs python packages)
3. `uv run dvc pull` (Downloads the massive datasets from the cloud)
4. `uv run dvc repro` (Runs the pipeline to guarantee everything is built)

**Scenario B: Isolated Local Docker Environments (Our Project)**
Because your MinIO is strictly on your laptop (`localhost:9000`), Person B cannot `dvc pull` your data.
1. `git pull` (Gets the latest code and `dvc.yaml`)
2. `uv sync` (Installs python packages)
3. *Manually download the raw data* (e.g., `curl -o data/raw/eco2mix-national-tr.csv <URL>`)
4. `uv run dvc repro` (DVC acts as a local orchestrator and automatically builds the clean Parquet file on their laptop).
