"""Explore test-set forecasts.  Run:  streamlit run app/dashboard.py"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from traffic_flow.evaluate import metrics  # noqa: E402

st.set_page_config(page_title="Traffic Flow Forecasting", layout="wide")
st.title("Short-term traffic flow forecasting")
st.caption("PeMS 5-minute lane data. All results are on the held-out test period.")


@st.cache_data
def load():
    reports = ROOT / "reports"
    return (pd.read_csv(reports / "test_predictions.csv", parse_dates=["timestamp"]),
            pd.read_csv(reports / "metrics.csv"),
            pd.read_csv(reports / "ablation.csv"))


if not (ROOT / "reports" / "test_predictions.csv").exists():
    st.error("No results yet. Run `python -m traffic_flow.train` first.")
    st.stop()

predictions, results, ablation = load()
models = list(results["model"].unique())

horizon = st.sidebar.selectbox("Forecast horizon (minutes)",
                               sorted(predictions["horizon_min"].unique()))
subset = predictions[predictions["horizon_min"] == horizon]
day = st.sidebar.selectbox("Test day", sorted(subset["timestamp"].dt.date.unique()),
                           format_func=lambda d: d.strftime("%a %d %b %Y"))
chosen = st.sidebar.multiselect("Models", models,
                                default=["Linear Regression", "Random Forest", "LSTM"])

forecasts, comparison, features = st.tabs(["Forecasts", "Model comparison", "Feature ablation"])

with forecasts:
    data = subset[subset["timestamp"].dt.date == day]
    figure = px.line(data, x="timestamp", y=["Actual", *chosen],
                     labels={"value": "Vehicles / 5 min", "timestamp": "", "variable": ""})
    st.plotly_chart(figure, use_container_width=True)
    if chosen:
        st.subheader("Error on this day")
        table = pd.DataFrame({m: metrics(data["Actual"], data[m]) for m in chosen}).T
        st.dataframe(table.round(2), use_container_width=True)

with comparison:
    st.subheader(f"Whole test period, {horizon} minutes ahead")
    table = results[results["horizon_min"] == horizon].drop(columns="horizon_min")
    st.dataframe(table.sort_values("MAE"), hide_index=True, use_container_width=True)
    st.plotly_chart(px.line(results, x="horizon_min", y="MAE", color="model", markers=True,
                            labels={"horizon_min": "Horizon (minutes)"}),
                    use_container_width=True)

with features:
    st.write("Test MAE when the model sees only some of the inputs.")
    data = ablation[ablation["horizon_min"] == horizon]
    st.plotly_chart(px.bar(data, x="features", y="MAE", color="model", barmode="group"),
                    use_container_width=True)
