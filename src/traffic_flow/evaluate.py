"""Error metrics, all in vehicles per 5 minutes."""
import numpy as np
import pandas as pd

PEAK_HOURS = [7, 8, 9, 16, 17, 18]


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    error = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": float(1 - np.sum(error ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
        # Total error over total traffic. Unlike MAPE it is safe when flow is 0.
        "WAPE_%": float(100 * np.abs(error).sum() / y_true.sum()),
    }


def peak_split(times, y_true, y_pred) -> dict:
    peak = np.isin(pd.DatetimeIndex(times).hour, PEAK_HOURS)
    return {"peak_MAE": metrics(y_true[peak], y_pred[peak])["MAE"],
            "offpeak_MAE": metrics(y_true[~peak], y_pred[~peak])["MAE"]}
