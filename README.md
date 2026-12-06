# Smart Traffic Flow Prediction

Short-term forecasting of vehicle flow on a freeway lane from 5-minute sensor readings, comparing **Linear Regression**, **Random Forest** and a **2-layer LSTM** against two simple baselines, 5 to 60 minutes ahead.

## Results

Test period: 15 weekdays in March 2016, never used for training or model selection. Errors are in vehicles per 5 minutes.

**5 minutes ahead**

| Model | MAE | RMSE | R² | WAPE |
|---|---|---|---|---|
| Persistence (last value) | 8.40 | 11.38 | 0.919 | 12.2% |
| Historical average | 7.91 | 10.86 | 0.926 | 11.4% |
| Linear Regression | 7.46 | 10.16 | 0.936 | 10.8% |
| **Random Forest** | **6.59** | **9.00** | **0.950** | **9.5%** |
| LSTM (2 layers) | 6.84 | 9.40 | 0.945 | 9.9% |

**Test MAE by horizon**

| Model | 5 min | 15 min | 30 min | 60 min |
|---|---|---|---|---|
| Persistence | 8.40 | 10.34 | 13.12 | 18.45 |
| Historical average | 7.91 | 7.92 | 7.94 | 7.99 |
| Linear Regression | 7.46 | 9.24 | 11.35 | 14.70 |
| **Random Forest** | **6.59** | **6.88** | **7.09** | **7.30** |
| LSTM | 6.84 | 7.21 | 7.54 | 7.58 |

![MAE by horizon](reports/figures/mae_by_horizon.png)

## Findings

- **Random Forest has the lowest test error at every horizon.** The LSTM is close but does not beat it on this small, single-sensor dataset.
- **The baselines matter.** From 15 minutes ahead, a plain historical average beats Linear Regression.
- **Time features carry much of the signal.** Random Forest with only hour and day of week scores about 7.6 to 7.7 MAE. Adding recent readings lowers this to 6.6 at 5 minutes, but only to 7.3 at 60 minutes.
- **Commuter hours are harder.** Random Forest 5-minute MAE is 7.92 within 07:00 to 10:00 and 16:00 to 19:00, and 6.14 outside them. These are conventional windows, not fitted to this sensor, whose busiest hour is 06:00 to 07:00.
- **LSTM results vary by seed.** At 15 minutes, test MAE ranges from 7.21 to 7.86 across three seeds.

Full tables: [metrics](reports/metrics.csv), [feature ablation](reports/ablation.csv), [LSTM seeds](reports/lstm_seeds.csv).

![Sample day](reports/figures/sample_day.png)

## Data

Caltrans PeMS 5-minute flow for one lane, as distributed in [xiaochus/TrafficFlowPrediction](https://github.com/xiaochus/TrafficFlowPrediction) (`data/` folder).

| Split | Dates (2016) | Used for |
|---|---|---|
| Train | 4 Jan to 19 Feb | fitting |
| Validation | 22 to 29 Feb (last 5 days of `train.csv`) | tuning, early stopping |
| Test | 4 to 31 Mar | final reporting |

The data holds weekdays only and skips some days.

## Method

- **Inputs:** the previous 12 readings (1 hour), plus hour of day and day of week encoded as sine and cosine. The scikit-learn models also get the rolling mean and standard deviation of the last 30 minutes.
- **One model per horizon** (direct forecasting), so errors are not fed back into later steps.
- **No leakage:** splits are chronological, input windows never cross a missing day, and the LSTM's scaling limits come from training data.
- **Random Forest:** grid over depth and leaf size, chosen by validation MAE.
- **LSTM:** 64 and 32 units, early stopping, three seeds. The best seed on validation is reported. Its architecture was not tuned.

## Run it

```bash
pip install -r requirements.txt
pip install -e . --no-deps

pytest                                   # data and feature checks
python -m traffic_flow.train             # trains everything, writes reports/ (slow on a laptop)
python -m traffic_flow.predict data/raw/test.csv --at "2016-03-07 08:00"
streamlit run app/dashboard.py           # interactive results
```

`predict` needs the models in `models/`, which `train` creates. Settings are in [config.yaml](config.yaml).

## Layout

```
├── config.yaml          settings
├── data/raw/            train.csv, test.csv
├── src/traffic_flow/    data, features, models, evaluate, train, predict, plots
├── app/dashboard.py     Streamlit dashboard
├── tests/               pytest checks
├── reports/             metrics, predictions, figures
├── models/              saved models (not versioned)
└── notebooks/           original course notebook
```

## Improvements over the course notebook

The first version is kept in [notebooks/](notebooks/) for reference. Its numbers are not comparable with those above:

- day-first dates were read as month-first, which dropped about half the rows from the regression models;
- time-series data was split at random;
- LSTM error was reported on a 0 to 1 scale, next to errors in vehicles;
- the test set was also the LSTM's validation set.

## Limitations

- One lane at one sensor, about three months, weekdays only. Nothing here shows the models transfer to other roads or to weekends.
- No weather, incident or holiday inputs.
- Five validation days is a small basis for tuning; walk-forward validation would be more reliable.

## Credits

Began as a machine learning course project by Preethana Mariya and Manas.
