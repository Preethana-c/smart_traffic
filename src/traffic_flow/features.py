"""Turn a flow series into supervised samples.

A sample made at time t uses readings up to and including t and predicts the
flow `horizon` steps later. History and target always sit in the same unbroken
segment, so nothing is stitched across missing days.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import segment_ids


@dataclass
class Samples:
    lags: np.ndarray       # (n, window), oldest first
    calendar: np.ndarray   # (n, 4), time features of the target time
    y: np.ndarray          # (n,), flow at the target time
    time: np.ndarray       # (n,), target timestamps

    def tabular(self, use_lags: bool = True, use_calendar: bool = True) -> np.ndarray:
        """Flat feature matrix for scikit-learn models."""
        parts = []
        if use_lags:
            recent = self.lags[:, -6:]
            parts += [self.lags,
                      recent.mean(axis=1, keepdims=True),
                      recent.std(axis=1, keepdims=True)]
        if use_calendar:
            parts.append(self.calendar)
        return np.hstack(parts)


def calendar_features(timestamps: pd.Series) -> np.ndarray:
    """Hour of day and day of week, encoded as points on a circle."""
    hour = (timestamps.dt.hour + timestamps.dt.minute / 60).to_numpy()
    day = timestamps.dt.dayofweek.to_numpy()
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day / 7), np.cos(2 * np.pi * day / 7),
    ])


def make_samples(df: pd.DataFrame, window: int, horizon: int) -> Samples:
    calendar = calendar_features(df["timestamp"])
    flow = df["flow"].to_numpy()
    lags, targets = [], []
    for _, segment in df.groupby(segment_ids(df)):
        start, end = segment.index[0], segment.index[-1]
        for t in range(start + window - 1, end - horizon + 1):
            lags.append(flow[t - window + 1:t + 1])
            targets.append(t + horizon)
    if not targets:
        raise ValueError("no segment is long enough for this window and horizon")
    targets = np.array(targets)
    return Samples(np.array(lags), calendar[targets], flow[targets],
                   df["timestamp"].to_numpy()[targets])
