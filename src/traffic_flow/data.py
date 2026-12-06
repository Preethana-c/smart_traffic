"""Loading, validation and chronological splitting of PeMS 5-minute data."""
import pandas as pd

STEP = pd.Timedelta(minutes=5)
RAW_TIME = "5 Minutes"
RAW_FLOW = "Lane 1 Flow (Veh/5 Minutes)"
RAW_OBSERVED = "% Observed"


def load_raw(path) -> pd.DataFrame:
    """Read a CSV into columns [timestamp, flow, observed], sorted by time."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    missing = {RAW_TIME, RAW_FLOW, RAW_OBSERVED} - set(raw.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    df = pd.DataFrame({
        # Dates are day-first. An explicit format fails loudly instead of guessing.
        "timestamp": pd.to_datetime(raw[RAW_TIME], format="%d/%m/%Y %H:%M"),
        "flow": raw[RAW_FLOW].astype(float),
        "observed": raw[RAW_OBSERVED].astype(float),
    }).sort_values("timestamp", ignore_index=True)

    if df["timestamp"].duplicated().any():
        raise ValueError(f"{path}: duplicate timestamps")
    if df.isna().any().any() or (df["flow"] < 0).any():
        raise ValueError(f"{path}: missing or negative values")
    return df


def segment_ids(df: pd.DataFrame) -> pd.Series:
    """Label runs of unbroken 5-minute readings. A gap starts a new segment."""
    return (df["timestamp"].diff() != STEP).cumsum()


def split_train_val(df: pd.DataFrame, val_days: int):
    """Hold out the last `val_days` calendar days. No shuffling."""
    days = df["timestamp"].dt.normalize()
    cutoff = sorted(days.unique())[-val_days]
    return (df[days < cutoff].reset_index(drop=True),
            df[days >= cutoff].reset_index(drop=True))
