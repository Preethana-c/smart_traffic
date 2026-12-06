"""Baselines, scikit-learn models and the two-layer LSTM."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid

from .features import Samples


def persistence(samples: Samples) -> np.ndarray:
    """Next value equals the latest reading."""
    return samples.lags[:, -1]


class HistoricalAverage:
    """Mean training flow for the same weekday and time of day."""

    @staticmethod
    def _keys(times):
        t = pd.DatetimeIndex(times)
        return t.dayofweek, t.hour * 60 + t.minute

    def fit(self, df: pd.DataFrame):
        day, minute = self._keys(df["timestamp"])
        flow = pd.Series(df["flow"].to_numpy())
        self.by_slot = flow.groupby([day, minute]).mean()
        self.by_minute = flow.groupby(minute).mean()
        return self

    def predict(self, times) -> np.ndarray:
        day, minute = self._keys(times)
        pred = self.by_slot.reindex(pd.MultiIndex.from_arrays([day, minute])).to_numpy()
        # Fall back to time of day for a weekday never seen in training.
        fallback = self.by_minute.reindex(minute).to_numpy()
        return np.where(np.isnan(pred), fallback, pred)


def fit_linear(train: Samples, **feature_flags) -> LinearRegression:
    return LinearRegression().fit(train.tabular(**feature_flags), train.y)


def tune_random_forest(train: Samples, val: Samples, cfg: dict, seed: int):
    """Grid search scored on the chronological validation set."""
    best = None
    for params in ParameterGrid(cfg["grid"]):
        model = RandomForestRegressor(n_estimators=cfg["n_estimators"], n_jobs=-1,
                                      random_state=seed, **params)
        model.fit(train.tabular(), train.y)
        score = mean_absolute_error(val.y, model.predict(val.tabular()))
        if best is None or score < best[0]:
            best = (score, model, params)
    return best[1], best[2]


class LSTMForecaster:
    """Two stacked LSTM layers. Each time step sees the flow value plus the
    calendar features of the time being predicted."""

    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg, self.seed = cfg, seed

    def _scale(self, flow):
        return (flow - self.low) / (self.high - self.low)

    def _inputs(self, samples: Samples) -> np.ndarray:
        flow = self._scale(samples.lags)
        calendar = np.repeat(samples.calendar[:, None, :], flow.shape[1], axis=1)
        return np.concatenate([flow[:, :, None], calendar], axis=2).astype("float32")

    def fit(self, train: Samples, val: Samples):
        import keras  # imported here so the rest of the package loads quickly

        keras.utils.set_random_seed(self.seed)
        # Scaling limits come from training data only.
        self.low = float(min(train.lags.min(), train.y.min()))
        self.high = float(max(train.lags.max(), train.y.max()))

        x = self._inputs(train)
        first, second = self.cfg["units"]
        self.model = keras.Sequential([
            keras.Input(shape=x.shape[1:]),
            keras.layers.LSTM(first, return_sequences=True),
            keras.layers.LSTM(second),
            keras.layers.Dense(1),
        ])
        self.model.compile(keras.optimizers.Adam(self.cfg["learning_rate"]), loss="mse")
        stop = keras.callbacks.EarlyStopping(patience=self.cfg["patience"],
                                             restore_best_weights=True)
        self.history = self.model.fit(
            x, self._scale(train.y),
            validation_data=(self._inputs(val), self._scale(val.y)),
            epochs=self.cfg["epochs"], batch_size=self.cfg["batch_size"],
            callbacks=[stop], verbose=0,
        ).history
        return self

    def predict(self, samples: Samples) -> np.ndarray:
        """Predictions in vehicles per 5 minutes."""
        scaled = self.model.predict(self._inputs(samples), verbose=0).ravel()
        return np.clip(scaled * (self.high - self.low) + self.low, 0, None)
