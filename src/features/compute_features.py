import sys
from pathlib import Path
import pandas as pd
import holidays

project_root = Path(__file__).resolve().parent.parent.parent

def main():
    input_path = project_root / "data" / "processed" / "load_clean.parquet"
    output_path = project_root / "data" / "processed" / "features.parquet"
    
    if not input_path.exists():
        print(f"Error: {input_path} not found. Run prepare pipeline first.")
        sys.exit(1)
        
    print("Loading clean dataset...")
    df = pd.read_parquet(input_path)
    
    # Ensure sorted by datetime
    df = df.sort_values("datetime").reset_index(drop=True)
    
    print("Extracting calendar features...")
    # Extract calendar features
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    
    # Add French holidays
    fr_holidays = holidays.country_holidays('FR')
    df["is_holiday"] = df["datetime"].dt.date.apply(lambda x: x in fr_holidays).astype(int)
    
    print("Calculating historical lag features...")
    # Create historical lags (1h, 24h, 1 week)
    df["load_mw_lag_1h"] = df["load_mw"].shift(1)
    df["load_mw_lag_24h"] = df["load_mw"].shift(24)
    df["load_mw_lag_168h"] = df["load_mw"].shift(168)
    
    print("Calculating rolling statistics...")
    # Create 24h rolling stats (shifted to prevent data leakage)
    df["load_mw_rolling_24h_mean"] = df["load_mw"].shift(1).rolling(window=24).mean()
    df["load_mw_rolling_24h_std"] = df["load_mw"].shift(1).rolling(window=24).std()
    
    print("Dropping NaN rows caused by historical lags...")
    # Drop empty rows created by the 7-day lag
    initial_len = len(df)
    df = df.dropna()
    final_len = len(df)
    print(f"Dropped {initial_len - final_len} rows.")
    
    print(f"Saving feature dataset to {output_path}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    
    print("Feature Engineering Complete! 🚀")

if __name__ == "__main__":
    main()
