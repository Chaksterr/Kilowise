import os
import pathlib
import pandas as pd
import numpy as np
import mlflow.pyfunc
import mlflow.xgboost
import bentoml
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

class LoadForecastInput(BaseModel):
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    dayofweek: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    month: int = Field(..., ge=1, le=12, description="Month of year (1-12)")
    is_holiday: int = Field(..., ge=0, le=1, description="Holiday flag (0 or 1)")
    load_mw_lag_1h: float = Field(..., description="Electricity load 1 hour ago (MW)")
    load_mw_lag_24h: float = Field(..., description="Electricity load 24 hours ago (MW)")
    load_mw_lag_168h: float = Field(..., description="Electricity load 168 hours ago / 7 days (MW)")
    load_mw_rolling_24h_mean: float = Field(..., description="Rolling 24h average load (MW)")
    load_mw_rolling_24h_std: float = Field(..., description="Rolling 24h load standard deviation (MW)")

class LoadForecastOutput(BaseModel):
    predicted_load_mw: float
    model_name: str = "rte_load_champion"
    status: str = "success"

@bentoml.service(
    name="rte_load_forecaster",
    resources={"cpu": "1"},
)
class RTELoadService:
    def __init__(self):
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(tracking_uri)
        model_uri = os.getenv("MODEL_URI", "models:/rte_load_champion/latest")
        
        try:
            self.model = mlflow.pyfunc.load_model(model_uri)
            print(f"Successfully loaded champion model via MLflow PyFunc Registry: {model_uri}")
        except Exception as e:
            print(f"Notice: Could not load 'rte_load_champion' from MLflow ({e}). Trying 'rte_load_xgboost' or local fallback...")
            try:
                self.model = mlflow.xgboost.load_model("models:/rte_load_xgboost/latest")
                print("Successfully loaded fallback 'rte_load_xgboost' model from MLflow.")
            except Exception as inner_e:
                features_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"
                if features_path.exists():
                    import xgboost as xgb
                    df = pd.read_parquet(features_path)
                    feature_cols = [
                        'hour', 'dayofweek', 'month', 'is_holiday',
                        'load_mw_lag_1h', 'load_mw_lag_24h', 'load_mw_lag_168h',
                        'load_mw_rolling_24h_mean', 'load_mw_rolling_24h_std'
                    ]
                    X = df[feature_cols]
                    y = df['load_mw']
                    self.model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
                    self.model.fit(X, y)
                    print("Fallback local XGBoost model loaded and ready.")

    @bentoml.api
    def predict(self, input_data: LoadForecastInput) -> LoadForecastOutput:
        """Predict French national electricity demand in MW based on input features."""
        data_dict = input_data.model_dump() if hasattr(input_data, 'model_dump') else input_data.dict()
        features_df = pd.DataFrame([data_dict])
        
        feature_cols = [
            'hour', 'dayofweek', 'month', 'is_holiday',
            'load_mw_lag_1h', 'load_mw_lag_24h', 'load_mw_lag_168h',
            'load_mw_rolling_24h_mean', 'load_mw_rolling_24h_std'
        ]
        features_df = features_df[feature_cols]
        raw_pred = self.model.predict(features_df)
        pred_mw = float(np.array(raw_pred).ravel()[0])
        return LoadForecastOutput(predicted_load_mw=round(pred_mw, 2))

