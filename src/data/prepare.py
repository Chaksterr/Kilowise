import sys
from pathlib import Path
import pandas as pd

# Set up project paths
project_root = Path(__file__).resolve().parent.parent.parent

def main():
    input_path = project_root / "data" / "raw" / "eco2mix-national-tr.csv"
    output_path = project_root / "data" / "processed" / "load_clean.parquet"
    
    # 1. Load data
    df = pd.read_csv(input_path, sep=";")
    
    # 2. Select and rename columns
    cols = {"Date - Heure": "datetime", "Consommation (MW)": "load_mw"}
    df = df[list(cols.keys())].rename(columns=cols)
    
    # 3. Clean nulls
    df = df.dropna(subset=["load_mw"])
    
    # 4. Format datetime
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("datetime").reset_index(drop=True)
    
    # 5. Save to Parquet
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    print(f"Data prepared successfully! Saved to {output_path}")

if __name__ == "__main__":
    main()
