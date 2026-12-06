import numpy as np
import pandas as pd
import pytest

from traffic_flow.data import load_raw, segment_ids, split_train_val
from traffic_flow.evaluate import metrics
from traffic_flow.features import make_samples

HEADER = "5 Minutes,Lane 1 Flow (Veh/5 Minutes),# Lane Points,% Observed\n"


def series(*starts, length=20):
    """Blocks of readings whose values are 0, 1, 2, ... so leakage is visible."""
    times = [t for s in starts for t in pd.date_range(s, periods=length, freq="5min")]
    return pd.DataFrame({"timestamp": times, "flow": np.arange(len(times), dtype=float),
                         "observed": 100.0})


def test_dates_are_parsed_day_first(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(HEADER + "04/01/2016 0:00,12,1,100\n13/01/2016 0:00,9,1,100\n")
    times = load_raw(path)["timestamp"]
    assert list(times) == [pd.Timestamp("2016-01-04"), pd.Timestamp("2016-01-13")]


def test_negative_flow_is_rejected(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text(HEADER + "04/01/2016 0:00,-1,1,100\n")
    with pytest.raises(ValueError):
        load_raw(path)


def test_gap_starts_a_new_segment():
    assert segment_ids(series("2016-01-04", "2016-01-11")).nunique() == 2


@pytest.mark.parametrize("horizon", [1, 3])
def test_samples_use_only_the_past_and_never_cross_gaps(horizon):
    samples = make_samples(series("2016-01-04", "2016-01-11"), window=4, horizon=horizon)
    # Target is exactly `horizon` steps after the newest input.
    assert np.all(samples.y - samples.lags[:, -1] == horizon)
    assert np.all(np.diff(samples.lags, axis=1) == 1)
    assert len(samples.y) == 2 * (20 - 4 - horizon + 1)
    # No sample straddles the boundary between value 19 and value 20.
    assert not np.any((samples.lags[:, 0] < 20) & (samples.y >= 20))


def test_validation_days_come_after_training_days():
    df = series("2016-01-04", "2016-01-05", "2016-01-06")
    train, val = split_train_val(df, val_days=1)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert len(train) == 40 and len(val) == 20


def test_metrics_on_known_values():
    m = metrics([10, 20], [12, 16])
    assert m["MAE"] == 3
    assert m["RMSE"] == pytest.approx(np.sqrt(10))
    assert m["WAPE_%"] == pytest.approx(20)
