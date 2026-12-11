"""Feature engineering for the experiment 6 `dedup` arm.

The model predicts next-day PM2.5 (t+1). The input is a 15-day daily history
that ends on the origin day t, so every feature only uses data up to t, while
the calendar features describe the target date t+1.

Column names and order must match experiments/experiment6/experiment6.ipynb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "pm2_5_mean"
HISTORY_DAYS = 15

LAGS = (1, 2, 3, 7, 14)
WINDOWS = (3, 7, 14)
CO_POLLUTANTS = (
    "pm10_mean",
    "carbon_monoxide_mean",
    "nitrogen_dioxide_mean",
    "sulphur_dioxide_mean",
    "ozone_mean",
    "dust_mean",
)
NIGHT_FEATURES = ("pm2_5_night_mean", "pm2_5_night_max", "pm2_5_h23")

FEATURES = (
    "rel_pm2_5_max",
    "rel_pm2_5_lag1",
    "rel_pm2_5_lag2",
    "rel_pm2_5_lag3",
    "rel_pm2_5_lag7",
    "rel_pm2_5_lag14",
    "rel_pm2_5_roll3_mean",
    "rel_pm2_5_roll7_mean",
    "rel_pm2_5_roll14_mean",
    "rel_pm2_5_night_mean",
    "rel_pm2_5_night_max",
    "rel_pm2_5_h23",
    "rel_pm10_mean",
    "rel_carbon_monoxide_mean",
    "rel_nitrogen_dioxide_mean",
    "rel_sulphur_dioxide_mean",
    "rel_ozone_mean",
    "rel_dust_mean",
    "pm2_5_roll3_std",
    "pm2_5_roll7_std",
    "pm2_5_roll14_std",
    "uv_index_mean",
    "latitude",
    "longitude",
    "cal_day_of_week",
    "cal_month",
    "cal_day_of_year",
    "cal_dow_sin",
    "cal_dow_cos",
    "cal_month_sin",
    "cal_month_cos",
    "city_scale",
)


def build_features(history, latitude, longitude, city_scale):
    """Return a one-row DataFrame with the 32 `dedup` features.

    `history` must contain HISTORY_DAYS daily rows sorted by date and end on
    the origin day t. `city_scale` is the train-fit per-city scale from
    data/e6_dedup_meta.json.
    """
    if len(history) != HISTORY_DAYS:
        raise ValueError(f"history needs {HISTORY_DAYS} rows, got {len(history)}")

    history = history.sort_values("date").reset_index(drop=True)
    pm25 = history[TARGET_COL]
    anchor = float(pm25.iloc[-1])
    target_date = pd.Timestamp(history["date"].iloc[-1]) + pd.Timedelta(days=1)

    values = {"rel_pm2_5_max": float(history["pm2_5_max"].iloc[-1]) - anchor}

    for lag in LAGS:
        values[f"rel_pm2_5_lag{lag}"] = float(pm25.iloc[-1 - lag]) - anchor

    for window in WINDOWS:
        values[f"rel_pm2_5_roll{window}_mean"] = float(pm25.tail(window).mean()) - anchor
        values[f"pm2_5_roll{window}_std"] = float(pm25.tail(window).std())

    for column in NIGHT_FEATURES:
        values[f"rel_{column}"] = float(history[column].iloc[-1]) - anchor

    for column in CO_POLLUTANTS:
        baseline = float(history[column].rolling(14, min_periods=1).median().iloc[-1])
        values[f"rel_{column}"] = float(history[column].iloc[-1]) - baseline

    day_of_week = target_date.dayofweek
    month = target_date.month

    values.update(
        {
            "uv_index_mean": float(history["uv_index_mean"].iloc[-1]),
            "latitude": float(latitude),
            "longitude": float(longitude),
            "cal_day_of_week": day_of_week,
            "cal_month": month,
            "cal_day_of_year": target_date.dayofyear,
            "cal_dow_sin": float(np.sin(2 * np.pi * day_of_week / 7)),
            "cal_dow_cos": float(np.cos(2 * np.pi * day_of_week / 7)),
            "cal_month_sin": float(np.sin(2 * np.pi * month / 12)),
            "cal_month_cos": float(np.cos(2 * np.pi * month / 12)),
            "city_scale": float(city_scale),
        }
    )

    return pd.DataFrame([values], columns=list(FEATURES))
