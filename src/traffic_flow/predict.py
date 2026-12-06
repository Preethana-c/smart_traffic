"""Forecast the next hour from the latest readings, using the saved models.

    python -m traffic_flow.predict data/raw/test.csv --at "2016-03-07 08:00"
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .data import STEP, load_raw
from .features import Samples, calendar_features
from .models import LSTMForecaster


def latest_window(df: pd.DataFrame, window: int, at=None) -> pd.DataFrame:
    """The `window` consecutive readings ending at `at` (default: last row)."""
    if at is not None:
        df = df[df["timestamp"] <= pd.Timestamp(at)]
    recent = df.tail(window)
    if len(recent) < window or not (recent["timestamp"].diff().iloc[1:] == STEP).all():
        raise ValueError(f"need {window} consecutive 5-minute readings")
    return recent


def forecast(recent: pd.DataFrame, horizons: list) -> pd.DataFrame:
    import keras

    now = recent["timestamp"].iloc[-1]
    rows = []
    for horizon in horizons:
        minutes = 5 * horizon
        target = now + horizon * STEP
        sample = Samples(recent["flow"].to_numpy()[None, :],
                         calendar_features(pd.Series([target])),
                         np.array([np.nan]), np.array([target]))

        lstm = LSTMForecaster(load_config()["lstm"])
        scale = json.loads((ROOT / f"models/lstm_{minutes}min_scale.json").read_text())
        lstm.low, lstm.high = scale["low"], scale["high"]
        lstm.model = keras.models.load_model(ROOT / f"models/lstm_{minutes}min.keras")

        row = {"time": target, "LSTM": lstm.predict(sample)[0]}
        for label, name in [("Random Forest", "random_forest"), ("Linear Regression", "linear")]:
            model = joblib.load(ROOT / f"models/{name}_{minutes}min.joblib")
            row[label] = max(0.0, model.predict(sample.tabular())[0])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="file in the PeMS 5-minute format")
    parser.add_argument("--at", help="forecast from this time, e.g. '2016-03-07 08:00'")
    args = parser.parse_args()

    cfg = load_config()
    recent = latest_window(load_raw(args.csv), cfg["features"]["window"], args.at)
    print(f"Latest reading {recent['timestamp'].iloc[-1]}: "
          f"{recent['flow'].iloc[-1]:.0f} vehicles / 5 min\n")
    print(forecast(recent, cfg["horizons"]).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
