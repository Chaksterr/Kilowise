# fetch_data.py
# Pulls real-time electricity load from the RTE API and saves to CSV.
# Columns kept: date_heure (timestamp), consommation (load in MW).
# All other API fields are discarded.

import pathlib
import subprocess
import requests
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RAW_CSV      = PROJECT_ROOT / "data" / "raw" / "eco2mix-national-tr.csv"

API_URL   = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-tr/records"
PAGE_SIZE = 100


def fetch_all_records() -> pd.DataFrame:
    """Download all real-time records from the API, page by page."""
    records, offset = [], 0
    print("Fetching data from RTE API...")

    while True:
        params = {
            "refine":   'nature:"Donnees temps reel"',
            "limit":    PAGE_SIZE,
            "offset":   offset,
            "order_by": "date_heure ASC",
        }
        response = requests.get(API_URL, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()

        batch = payload.get("results", [])
        if not batch:
            break

        records.extend(batch)
        total  = payload.get("total_count", 0)
        offset += PAGE_SIZE
        print(f"  {min(offset, total)}/{total} records fetched...")

        if offset >= total:
            break

    df = pd.DataFrame(records)[["date_heure", "consommation"]]
    df = df.rename(columns={"date_heure": "Date - Heure", "consommation": "Consommation (MW)"})
    df = df.dropna(subset=["Consommation (MW)"])
    df["Date - Heure"] = pd.to_datetime(df["Date - Heure"], utc=True)
    return df.sort_values("Date - Heure").reset_index(drop=True)


def append_new_records(new_df: pd.DataFrame) -> int:
    """Merge new records with the existing CSV. Returns the count of new rows."""
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)

    if RAW_CSV.exists():
        existing = pd.read_csv(RAW_CSV, sep=";")
        existing["Date - Heure"] = pd.to_datetime(existing["Date - Heure"], utc=True)
        n_before = len(existing)
    else:
        existing = pd.DataFrame(columns=["Date - Heure", "Consommation (MW)"])
        existing["Date - Heure"] = pd.to_datetime(existing["Date - Heure"], utc=True)
        n_before = 0

    combined = (
        pd.concat([existing, new_df], ignore_index=True)
        .drop_duplicates(subset=["Date - Heure"], keep="last")
        .sort_values("Date - Heure")
        .reset_index(drop=True)
    )
    combined["Date - Heure"] = combined["Date - Heure"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    combined.to_csv(RAW_CSV, sep=";", index=False)
    return len(combined) - n_before


def version_with_dvc() -> None:
    """Register the new CSV in DVC, upload to MinIO, and commit the pointer to GitHub."""
    dvc_pointer = str(RAW_CSV) + ".dvc"

    subprocess.run(["dvc", "add", str(RAW_CSV)], check=True)   # hash the file
    subprocess.run(["dvc", "push"], check=True)                 # upload data to MinIO
    subprocess.run(["git", "add", dvc_pointer], check=True)     # stage the pointer
    subprocess.run(["git", "commit", "-m", "data: update raw CSV with latest RTE API records"], check=True)
    subprocess.run(["git", "push"], check=True)                 # push pointer to GitHub

    print("Done. MinIO holds the CSV, GitHub holds the pointer.")


def main():
    new_df   = fetch_all_records()
    new_rows = append_new_records(new_df)
    print(f"{new_rows} new records added.")
    version_with_dvc()


if __name__ == "__main__":
    main()
