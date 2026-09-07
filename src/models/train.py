import os
import sys
import pathlib
import warnings
from dotenv import load_dotenv

load_dotenv()

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import xgboost as xgb
try:
    import mlflow.statsmodels
except ImportError:
    pass
try:
    import mlflow.prophet
except ImportError:
    pass
try:
    import mlflow.xgboost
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
    
    with mlflow.start_run(run_name="holt_winters_baseline") as active_run:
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
            
    return avg_mae, avg_rmse, avg_mape, active_run.info.run_id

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
    
    with mlflow.start_run(run_name="prophet_baseline") as active_run:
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
            
    return avg_mae, avg_rmse, avg_mape, active_run.info.run_id

def train_xgboost(df_features, splits):
    """Train XGBoost Regressor model using walk-forward cross-validation."""
    print("\n--------------------------------------------------")
    print("🚀 Training Model 3: XGBoost Regressor (Advanced)")
    print("--------------------------------------------------")
    
    feature_cols = [
        'hour', 'dayofweek', 'month', 'is_holiday',
        'load_mw_lag_1h', 'load_mw_lag_24h', 'load_mw_lag_168h',
        'load_mw_rolling_24h_mean', 'load_mw_rolling_24h_std'
    ]
    available_features = [c for c in feature_cols if c in df_features.columns]
    print(f"Using Features ({len(available_features)}): {available_features}")
    
    n_estimators = 200
    max_depth = 6
    learning_rate = 0.05
    
    maes, rmses, mapes = [], [], []
    last_model = None
    
    for fold, (train_df, val_df) in enumerate(splits, start=1):
        print(f"  Fold {fold}/{len(splits)}: Train shape {train_df.shape}, Val shape {val_df.shape}")
        
        X_train, y_train = train_df[available_features], train_df['load_mw']
        X_val, y_val = val_df[available_features], val_df['load_mw']
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        
        mae, rmse, mape = calculate_metrics(y_val.values, preds)
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape)
        print(f"    Fold {fold} Results -> MAE: {mae:.2f} MW | RMSE: {rmse:.2f} MW | MAPE: {mape:.2f}%")
        last_model = model
        
    avg_mae = np.mean(maes)
    avg_rmse = np.mean(rmses)
    avg_mape = np.mean(mapes)
    
    print(f"\n📊 XGBoost Walk-Forward CV Averages:")
    print(f"   MAE  : {avg_mae:.2f} MW")
    print(f"   RMSE : {avg_rmse:.2f} MW")
    print(f"   MAPE : {avg_mape:.2f} %")
    
    with mlflow.start_run(run_name="xgboost_advanced") as active_run:
        mlflow.log_param("model_type", "XGBoost Regressor")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("features", available_features)
        mlflow.log_param("n_cv_folds", len(splits))
        
        mlflow.log_metric("val_mae", avg_mae)
        mlflow.log_metric("val_rmse", avg_rmse)
        mlflow.log_metric("val_mape", avg_mape)
        
        for fold, (m_val, r_val, p_val_m) in enumerate(zip(maes, rmses, mapes), start=1):
            mlflow.log_metric(f"fold_{fold}_mae", m_val)
            mlflow.log_metric(f"fold_{fold}_rmse", r_val)
            mlflow.log_metric(f"fold_{fold}_mape", p_val_m)
            
        # Log & Register XGBoost model in MLflow Model Registry
        try:
            if hasattr(mlflow, 'xgboost'):
                model_info = mlflow.xgboost.log_model(
                    last_model,
                    artifact_path="model"
                )
                print("  Logged XGBoost model artifact to MLflow.")
        except Exception as e:
            print(f"  Note: Could not log xgboost model artifact: {e}")
            
    return avg_mae, avg_rmse, avg_mape, active_run.info.run_id

def main():
    setup_mlflow()
    
    clean_path = PROJECT_ROOT / "data" / "processed" / "load_clean.parquet"
    features_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
    
    if not clean_path.exists() and not features_path.exists():
        print("Error: No processed data found in data/processed/")
        sys.exit(1)
        
    print(f"Loading data...")
    df_clean = pd.read_parquet(clean_path if clean_path.exists() else features_path)
    df_clean['datetime'] = pd.to_datetime(df_clean['datetime'], utc=True)
    df_clean = df_clean.sort_values('datetime').reset_index(drop=True)
    
    # Resample to hourly data for Holt-Winters and Prophet
    df_hourly = df_clean.set_index('datetime').resample('h')['load_mw'].mean().reset_index()
    df_hourly['load_mw'] = df_hourly['load_mw'].ffill().bfill()
    splits_hourly = get_walk_forward_splits(df_hourly, n_splits=3, test_size_ratio=0.15)
    
    hw_mae, hw_rmse, hw_mape, hw_run_id = train_holt_winters(df_hourly, splits_hourly)
    p_mae, p_rmse, p_mape, p_run_id = train_prophet(df_hourly, splits_hourly)
    
    # XGBoost on engineered feature dataset
    xgb_mae, xgb_rmse, xgb_mape, xgb_run_id = 0, 0, 0, None
    if features_path.exists():
        df_feat = pd.read_parquet(features_path)
        df_feat['datetime'] = pd.to_datetime(df_feat['datetime'], utc=True)
        df_feat = df_feat.sort_values('datetime').reset_index(drop=True)
        splits_feat = get_walk_forward_splits(df_feat, n_splits=3, test_size_ratio=0.15)
        xgb_mae, xgb_rmse, xgb_mape, xgb_run_id = train_xgboost(df_feat, splits_feat)
        
    print("\n==================================================")
    print("🏆 SUMMARY: Models Comparison (Walk-Forward CV)")
    print("==================================================")
    print(f"{'Model':<35} | {'MAE (MW)':<10} | {'RMSE (MW)':<10} | {'MAPE (%)':<10}")
    print("-" * 75)
    print(f"{'Holt-Winters Exponential Smoothing':<35} | {hw_mae:<10.2f} | {hw_rmse:<10.2f} | {hw_mape:<10.2f}")
    print(f"{'Facebook Prophet Baseline':<35} | {p_mae:<10.2f} | {p_rmse:<10.2f} | {p_mape:<10.2f}")
    if features_path.exists():
        print(f"{'XGBoost Regressor (Advanced)':<35} | {xgb_mae:<10.2f} | {xgb_rmse:<10.2f} | {xgb_mape:<10.2f}")
    print("==================================================")

    # Dynamic Champion Selection (lowest MAE)
    candidates = {}
    if hw_run_id:
        candidates["Holt-Winters Exponential Smoothing"] = (hw_mae, hw_run_id, "rte_load_hw")
    if p_run_id:
        candidates["Facebook Prophet Baseline"] = (p_mae, p_run_id, "rte_load_prophet")
    if xgb_run_id:
        candidates["XGBoost Regressor (Advanced)"] = (xgb_mae, xgb_run_id, "rte_load_xgboost")

    if candidates:
        champion_name, (champion_mae, champion_run_id, specific_model_name) = min(
            candidates.items(), key=lambda item: item[1][0]
        )
        print(f"\n==================================================")
        print(f"🥇 CHAMPION SELECTION & REGISTRATION")
        print(f"==================================================")
        print(f"   Winner Model   : {champion_name}")
        print(f"   Validation MAE : {champion_mae:.2f} MW")
        print(f"   MLflow Run ID  : {champion_run_id}")
        
        try:
            model_uri = f"runs:/{champion_run_id}/model"
            # Register under specific model name AND unified champion alias 'rte_load_champion'
            mlflow.register_model(model_uri, specific_model_name)
            mlflow.register_model(model_uri, "rte_load_champion")
            print(f"  Successfully promoted and registered champion model as 'rte_load_champion' & '{specific_model_name}' in MLflow Registry.")
        except Exception as e:
            print(f"  Note: Could not register champion model: {e}")
        print("==================================================")

if __name__ == "__main__":
    main()
