"""Train every model at every horizon and write models, metrics and figures.

    python -m traffic_flow.train
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd

from . import plots
from .config import ROOT, load_config
from .data import load_raw, split_train_val
from .evaluate import metrics, peak_split
from .features import make_samples
from .models import (HistoricalAverage, LSTMForecaster, fit_linear,
                     persistence, tune_random_forest)

ABLATION = {"calendar only": dict(use_lags=False),
            "lags only": dict(use_calendar=False),
            "lags + calendar": {}}


def main():
    cfg = load_config()
    window = cfg["features"]["window"]
    full_train = load_raw(ROOT / cfg["data"]["train_path"])
    test_df = load_raw(ROOT / cfg["data"]["test_path"])
    train_df, val_df = split_train_val(full_train, cfg["data"]["val_days"])
    if full_train["timestamp"].max() >= test_df["timestamp"].min():
        raise ValueError("test data must come after training data")

    models_dir, reports = ROOT / "models", ROOT / "reports"
    models_dir.mkdir(exist_ok=True)
    (reports / "figures").mkdir(parents=True, exist_ok=True)

    results, seed_rows, ablation, predictions, chosen = [], [], [], [], {}

    for horizon in cfg["horizons"]:
        minutes = 5 * horizon
        train, val, test = (make_samples(d, window, horizon)
                            for d in (train_df, val_df, test_df))
        print(f"\n== {minutes} min ahead: train {len(train.y)}, "
              f"val {len(val.y)}, test {len(test.y)} samples", flush=True)

        history_model = HistoricalAverage().fit(train_df)
        linear = fit_linear(train)
        forest, params = tune_random_forest(train, val, cfg["random_forest"], cfg["seed"])
        chosen[minutes] = params

        # name -> (validation predictions, test predictions)
        preds = {
            "Persistence": (persistence(val), persistence(test)),
            "Historical average": (history_model.predict(val.time),
                                   history_model.predict(test.time)),
            "Linear Regression": (np.clip(linear.predict(val.tabular()), 0, None),
                                  np.clip(linear.predict(test.tabular()), 0, None)),
            "Random Forest": (forest.predict(val.tabular()),
                              forest.predict(test.tabular())),
        }

        runs = []
        for seed in cfg["lstm"]["seeds"]:
            lstm = LSTMForecaster(cfg["lstm"], seed).fit(train, val)
            run = (lstm.predict(val), lstm.predict(test), lstm)
            runs.append(run)
            seed_rows.append({"horizon_min": minutes, "seed": seed,
                              "epochs": len(lstm.history["loss"]),
                              **metrics(test.y, run[1])})
        # Keep the seed that validates best; the spread is reported separately.
        best_val, best_test, best_lstm = min(runs, key=lambda r: metrics(val.y, r[0])["MAE"])
        preds["LSTM"] = (best_val, best_test)

        baseline_mae = metrics(test.y, preds["Persistence"][1])["MAE"]
        for name, (val_pred, test_pred) in preds.items():
            row = metrics(test.y, test_pred)
            results.append({
                "horizon_min": minutes, "model": name,
                "val_MAE": metrics(val.y, val_pred)["MAE"], **row,
                **peak_split(test.time, test.y, test_pred),
                "MAE_gain_vs_persistence_%": 100 * (1 - row["MAE"] / baseline_mae),
            })

        # Feature ablation: how much do lags and calendar features each add?
        for label, flags in ABLATION.items():
            rf = type(forest)(**forest.get_params()).fit(train.tabular(**flags), train.y)
            for name, model in [("Linear Regression", fit_linear(train, **flags)),
                                ("Random Forest", rf)]:
                pred = np.clip(model.predict(test.tabular(**flags)), 0, None)
                ablation.append({"horizon_min": minutes, "model": name,
                                 "features": label, **metrics(test.y, pred)})

        predictions.append(pd.DataFrame({
            "horizon_min": minutes, "timestamp": test.time, "Actual": test.y,
            **{name: p[1] for name, p in preds.items()},
        }))

        joblib.dump(linear, models_dir / f"linear_{minutes}min.joblib")
        joblib.dump(forest, models_dir / f"random_forest_{minutes}min.joblib", compress=3)
        best_lstm.model.save(models_dir / f"lstm_{minutes}min.keras")
        (models_dir / f"lstm_{minutes}min_scale.json").write_text(
            json.dumps({"low": best_lstm.low, "high": best_lstm.high}))
        if horizon == cfg["horizons"][0]:
            plots.loss_curve(best_lstm.history, reports / "figures/lstm_loss.png")

        print(pd.DataFrame([r for r in results if r["horizon_min"] == minutes])
              [["model", "val_MAE", "MAE", "RMSE", "R2"]].round(3).to_string(index=False),
              flush=True)

    results, predictions = pd.DataFrame(results), pd.concat(predictions)
    results.round(3).to_csv(reports / "metrics.csv", index=False)
    pd.DataFrame(seed_rows).round(3).to_csv(reports / "lstm_seeds.csv", index=False)
    pd.DataFrame(ablation).round(3).to_csv(reports / "ablation.csv", index=False)
    predictions.round(2).to_csv(reports / "test_predictions.csv", index=False)
    (reports / "chosen_params.json").write_text(json.dumps(chosen, indent=2))

    plots.error_by_horizon(results, reports / "figures/mae_by_horizon.png")
    plots.sample_day(predictions, reports / "figures/sample_day.png")
    plots.daily_profile(full_train, reports / "figures/daily_profile.png")


if __name__ == "__main__":
    main()
