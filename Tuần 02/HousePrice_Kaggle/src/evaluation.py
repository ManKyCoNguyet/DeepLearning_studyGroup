"""
Evaluation interface.
Public:
- rmsle(y_true, y_pred) -> float
- regression_metrics(...) -> dict with RMSLE, RMSE, MAE, R2
- save_model_results(rows, path="results/model_results.csv")
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def rmsle(y_true, y_pred):
    y_true = np.maximum(np.asarray(y_true), 0)
    y_pred = np.maximum(np.asarray(y_pred), 0)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

def regression_metrics(y_true, y_pred):
    return {
        "RMSLE": rmsle(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }

def save_model_results(rows, path="results/model_results.csv"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    columns = ["model", "RMSLE", "RMSE", "MAE", "R2",
               "training_time_seconds", "kaggle_score", "notes"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
