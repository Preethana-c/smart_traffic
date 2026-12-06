"""Static figures for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def error_by_horizon(results: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, group in results.groupby("model", sort=False):
        ax.plot(group["horizon_min"], group["MAE"], marker="o", label=name)
    ax.set(xlabel="Forecast horizon (minutes)", ylabel="Test MAE (vehicles / 5 min)",
           title="Error by forecast horizon")
    ax.legend()
    _save(fig, path)


def sample_day(predictions: pd.DataFrame, path):
    first = predictions[predictions["horizon_min"] == predictions["horizon_min"].min()]
    dates = first["timestamp"].dt.normalize()
    day = first[dates == dates.iloc[0]]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(day["timestamp"], day["Actual"], color="black", linewidth=1.5, label="Actual")
    for name in ["Linear Regression", "Random Forest", "LSTM"]:
        ax.plot(day["timestamp"], day[name], linewidth=1, label=name)
    ax.set(ylabel="Vehicles / 5 min",
           title=f"5-minute-ahead forecasts, {day['timestamp'].iloc[0]:%d %b %Y}")
    ax.legend()
    _save(fig, path)


def daily_profile(df: pd.DataFrame, path):
    hours = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    stats = df["flow"].groupby(hours).quantile([0.1, 0.5, 0.9]).unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(stats.index, stats[0.1], stats[0.9], alpha=0.25,
                    label="10th to 90th percentile")
    ax.plot(stats.index, stats[0.5], label="Median")
    ax.set(xlabel="Hour of day", ylabel="Vehicles / 5 min",
           title="Daily traffic profile (training data)")
    ax.legend()
    _save(fig, path)


def loss_curve(history: dict, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["loss"], label="Training")
    ax.plot(history["val_loss"], label="Validation")
    ax.set(xlabel="Epoch", ylabel="MSE (scaled)",
           title="LSTM training, 5-minute horizon", yscale="log")
    ax.legend()
    _save(fig, path)
