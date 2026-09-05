import os
import sys
import pathlib
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
try:
    import mlflow.statsmodels
except ImportError:
    pass
try:
    import mlflow.prophet
except ImportError:
    pass
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from prophet import Prophet

warnings.filterwarnings('ignore')

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, and MAPE metrics."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-5, y_true))) * 100
    return mae, rmse, mape

def setup_mlflow():
    """Configure MLflow tracking URI with local server or sqlite fallback."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    try:
        experiment = mlflow.set_experiment("RTE-Load-Forecasting")
        print(f"Connected to MLflow Tracking Server: {tracking_uri} (Experiment: RTE-Load-Forecasting)")
        return experiment
    except Exception as e:
        print(f"Warning: Could not connect to MLflow server at {tracking_uri}: {e}")
        fallback_uri = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
        print(f"Falling back to local SQLite store: {fallback_uri}")
        mlflow.set_tracking_uri(fallback_uri)
        return mlflow.set_experiment("RTE-Load-Forecasting")

def get_walk_forward_splits(df, n_splits=3, test_size_ratio=0.15):
    """Generate expanding window time-series train/test splits for walk-forward validation."""
    n_samples = len(df)
    test_size = int(n_samples * test_size_ratio)
    train_min = n_samples - (n_splits * test_size)
    
    splits = []
    for i in range(n_splits):
        train_end = train_min + (i * test_size)
        val_end = train_end + test_size
        splits.append((df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy()))
    return splits

def train_holt_winters(df_resampled, splits):
    """Train Holt-Winters Exponential Smoothing model using walk-forward cross-validation."""
    print("\n--------------------------------------------------")
    print("🚀 Training Model 1: Holt-Winters Exponential Smoothing")
    print("--------------------------------------------------")
    
    maes, rmses, mapes = [], [], []
    seasonal_periods = 24
    trend_setting = 'add'
    seasonal_setting = 'add'
    
    for fold, (train_df, val_df) in enumerate(splits, start=1):
        print(f"  Fold {fold}/{len(splits)}: Train shape {train_df.shape}, Val shape {val_df.shape}")
        
        train_series = train_df.set_index('datetime')['load_mw'].asfreq('h').ffill().bfill()
        val_series = val_df.set_index('datetime')['load_mw'].asfreq('h').ffill().bfill()
        
        model = ExponentialSmoothing(
            train_series,
            trend=trend_setting,
            seasonal=seasonal_setting,
            seasonal_periods=seasonal_periods,
            initialization_method='estimated'
        )
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=len(val_series))
        
        mae, rmse, mape = calculate_metrics(val_series.values, forecast.values)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        print(f"    Fold {fold} Results -> MAE: {mae:.2f} MW | RMSE: {rmse:.2f} MW | MAPE: {mape:.2f}%")
        
    avg_mae = np.mean(maes)
    avg_rmse = np.mean(rmses)
    avg_mape = np.mean(mapes)
    
    print(f"\n📊 Holt-Winters Walk-Forward CV Averages:")
    print(f"   MAE  : {avg_mae:.2f} MW")
    print(f"   RMSE : {avg_rmse:.2f} MW")
    print(f"   MAPE : {avg_mape:.2f} %")
    
    with mlflow.start_run(run_name="holt_winters_baseline"):
        mlflow.log_param("model_type", "Holt-Winters Exponential Smoothing")
        mlflow.log_param("trend", trend_setting)
        mlflow.log_param("seasonal", seasonal_setting)
        mlflow.log_param("seasonal_periods", seasonal_periods)
        mlflow.log_param("n_cv_folds", len(splits))
        
        mlflow.log_metric("val_mae", avg_mae)
        mlflow.log_metric("val_rmse", avg_rmse)
        mlflow.log_metric("val_mape", avg_mape)
        
        for fold, (m_val, r_val, p_val_m) in enumerate(zip(maes, rmses, mapes), start=1):
            mlflow.log_metric(f"fold_{fold}_mae", m_val)
            mlflow.log_metric(f"fold_{fold}_rmse", r_val)
            mlflow.log_metric(f"fold_{fold}_mape", p_val_m)
            
        # Log trained model artifact to MLflow
        try:
            if hasattr(mlflow, 'statsmodels'):
                mlflow.statsmodels.log_model(fitted_model, artifact_path="model")
                print("  Logged Holt-Winters model artifact to MLflow.")
        except Exception as e:
            print(f"  Note: Could not log statsmodels artifact: {e}")
            
    return avg_mae, avg_rmse, avg_mape

def train_prophet(df_resampled, splits):
    """Train Facebook Prophet model using walk-forward cross-validation."""
    print("\n--------------------------------------------------")
    print("🚀 Training Model 2: Facebook Prophet Baseline")
    print("--------------------------------------------------")
    
    maes, rmses, mapes = [], [], []
    changepoint_prior_scale = 0.05
    seasonality_mode = 'additive'
    
    for fold, (train_df, val_df) in enumerate(splits, start=1):
        print(f"  Fold {fold}/{len(splits)}: Train shape {train_df.shape}, Val shape {val_df.shape}")
        
        p_train = train_df.rename(columns={'datetime': 'ds', 'load_mw': 'y'})[['ds', 'y']].copy()
        p_val = val_df.rename(columns={'datetime': 'ds', 'load_mw': 'y'})[['ds', 'y']].copy()
        
        p_train['ds'] = p_train['ds'].dt.tz_localize(None)
        p_val['ds'] = p_val['ds'].dt.tz_localize(None)
        
        m = Prophet(
            yearly_seasonality=False,  # Short dataset window (< 1 year)
            weekly_seasonality=True,
            daily_seasonality=True,
            seasonality_mode=seasonality_mode,
            changepoint_prior_scale=changepoint_prior_scale
        )
        m.add_country_holidays(country_name='FR')
        m.fit(p_train)
        
        future = p_val[['ds']].copy()
        forecast = m.predict(future)
        
        mae, rmse, mape = calculate_metrics(p_val['y'].values, forecast['yhat'].values)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        print(f"    Fold {fold} Results -> MAE: {mae:.2f} MW | RMSE: {rmse:.2f} MW | MAPE: {mape:.2f}%")
        
    avg_mae = np.mean(maes)
    avg_rmse = np.mean(rmses)
    avg_mape = np.mean(mapes)
    
    print(f"\n📊 Prophet Walk-Forward CV Averages:")
    print(f"   MAE  : {avg_mae:.2f} MW")
    print(f"   RMSE : {avg_rmse:.2f} MW")
    print(f"   MAPE : {avg_mape:.2f} %")
    
    with mlflow.start_run(run_name="prophet_baseline"):
        mlflow.log_param("model_type", "Facebook Prophet")
        mlflow.log_param("yearly_seasonality", False)
        mlflow.log_param("weekly_seasonality", True)
        mlflow.log_param("daily_seasonality", True)
        mlflow.log_param("seasonality_mode", seasonality_mode)
        mlflow.log_param("changepoint_prior_scale", changepoint_prior_scale)
        mlflow.log_param("country_holidays", "FR")
        mlflow.log_param("n_cv_folds", len(splits))
        
        mlflow.log_metric("val_mae", avg_mae)
        mlflow.log_metric("val_rmse", avg_rmse)
        mlflow.log_metric("val_mape", avg_mape)
        
        for fold, (m_val, r_val, p_val_m) in enumerate(zip(maes, rmses, mapes), start=1):
            mlflow.log_metric(f"fold_{fold}_mae", m_val)
            mlflow.log_metric(f"fold_{fold}_rmse", r_val)
            mlflow.log_metric(f"fold_{fold}_mape", p_val_m)
            
        # Log trained model artifact to MLflow
        try:
            if hasattr(mlflow, 'prophet'):
                mlflow.prophet.log_model(m, artifact_path="model")
                print("  Logged Prophet model artifact to MLflow.")
        except Exception as e:
            print(f"  Note: Could not log prophet artifact: {e}")
            
    return avg_mae, avg_rmse, avg_mape

def main():
    setup_mlflow()
    
    input_path = PROJECT_ROOT / "data" / "processed" / "load_clean.parquet"
    if not input_path.exists():
        input_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
        
    if not input_path.exists():
        print(f"Error: Processed data not found at {input_path}")
        sys.exit(1)
        
    print(f"Loading data from {input_path}...")
    df = pd.read_parquet(input_path)
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Resample to hourly data for robust Holt-Winters and Prophet training
    print("Resampling 15-min load data to hourly frequency...")
    df_hourly = df.set_index('datetime').resample('h')['load_mw'].mean().reset_index()
    df_hourly['load_mw'] = df_hourly['load_mw'].ffill().bfill()
    
    print(f"Hourly Dataset Shape: {df_hourly.shape[0]} rows (Time Range: {df_hourly['datetime'].min()} to {df_hourly['datetime'].max()})")
    
    splits = get_walk_forward_splits(df_hourly, n_splits=3, test_size_ratio=0.15)
    
    hw_mae, hw_rmse, hw_mape = train_holt_winters(df_hourly, splits)
    p_mae, p_rmse, p_mape = train_prophet(df_hourly, splits)
    
    print("\n==================================================")
    print("🏆 SUMMARY: Baseline Models Comparison (Walk-Forward CV)")
    print("==================================================")
    print(f"{'Model':<30} | {'MAE (MW)':<10} | {'RMSE (MW)':<10} | {'MAPE (%)':<10}")
    print("-" * 68)
    print(f"{'Holt-Winters Exponential Smoothing':<30} | {hw_mae:<10.2f} | {hw_rmse:<10.2f} | {hw_mape:<10.2f}")
    print(f"{'Facebook Prophet':<30} | {p_mae:<10.2f} | {p_rmse:<10.2f} | {p_mape:<10.2f}")
    print("==================================================")

if __name__ == "__main__":
    main()
