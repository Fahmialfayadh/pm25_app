"""Data loading, prediction storage, and cached national aggregates."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

import predictor
from dashboard.constants import MAX_PAST_DAYS, MODEL_ORDER
from database.database import (
    load_all_data,
    load_all_predictions,
    load_data,
    save_data,
    save_predictions,
)
from services.openmeteo import HISTORY_DAYS, fetch_air_quality


def refresh_history(location, latitude, longitude, timezone, last_stored):
    """Fetch only the days missing since the last stored date."""
    yesterday = pd.Timestamp(datetime.now(ZoneInfo(timezone)).date() - timedelta(days=1))

    if last_stored is None:
        # Full allowed window: a 15-day fetch yields only one predictable
        # target, which cannot be drawn as a line or scored.
        missing = MAX_PAST_DAYS
    else:
        missing = (yesterday - last_stored).days
        if missing <= 0:
            missing = MAX_PAST_DAYS  # manual refresh: refetch the full window
        missing = min(missing, MAX_PAST_DAYS)

    fetched = fetch_air_quality(location, latitude, longitude, timezone, days=missing)
    save_data(fetched)

    return load_data(latitude, longitude)


def window_targets(history):
    """Target dates that can be predicted from the stored history."""
    return [
        (history["date"].iloc[start + HISTORY_DAYS - 1] + pd.Timedelta(days=1)).date()
        for start in range(len(history) - HISTORY_DAYS + 1)
    ]


def predict_missing(history, pending, location, latitude, longitude, matched_city, city_scale):
    """Predict and store every pending target date."""
    pending = set(pending)

    for start in range(len(history) - HISTORY_DAYS + 1):
        window = history.iloc[start : start + HISTORY_DAYS]
        origin = window["date"].iloc[-1]
        target = (origin + pd.Timedelta(days=1)).date()

        if target not in pending:
            continue

        try:
            result = predictor.predict_all(window, latitude, longitude, city_scale)
        except ValueError:
            continue

        save_predictions(
            location,
            latitude,
            longitude,
            matched_city,
            origin.date().isoformat(),
            target.isoformat(),
            result["predictions"],
            result["persistence"],
        )


def latest_prediction(stored):
    latest = stored[stored["target_date"] == stored["target_date"].max()]
    values = dict(zip(latest["model"], latest["prediction"]))

    return {
        "predictions": {name: values[name] for name in MODEL_ORDER if name in values},
        "persistence": float(latest["persistence"].iloc[0]),
    }


@st.cache_data(show_spinner=False, ttl=300)
def canonical_daily(_meta):
    """Daily rows of the 31 training cities, excluding manual coordinates."""
    frame = load_all_data()

    centers = {
        (round(point["latitude"], 4), round(point["longitude"], 4)): city
        for city, point in _meta["city_centers"].items()
    }
    keys = list(zip(frame["latitude"].round(4), frame["longitude"].round(4)))
    frame["city"] = [centers.get(key) for key in keys]

    return frame.dropna(subset=["city"]).copy()


def latest_common_date(daily, cities):
    """Latest date on which every training city has a daily row."""
    counts = daily[daily["city"].isin(cities)].groupby("date")["city"].nunique()
    full = counts[counts == len(cities)]

    return full.index.max() if not full.empty else daily["date"].max()


@st.cache_data(show_spinner=False, ttl=3600)
def national_ranking(as_of_iso):
    """Today's value and tomorrow's prediction for every training city."""
    meta = predictor.load_meta()
    daily = canonical_daily(meta)
    stored = load_all_predictions()

    as_of = pd.Timestamp(as_of_iso)
    target = as_of + pd.Timedelta(days=1)
    rows = []

    for city, point in meta["city_centers"].items():
        history = daily[
            (daily["city"] == city) & (daily["date"] <= as_of)
        ].sort_values("date")

        if history.empty or history["date"].iloc[-1] != as_of:
            continue

        history = history.tail(HISTORY_DAYS)
        if len(history) < HISTORY_DAYS:
            continue

        today = history["pm2_5_mean"].iloc[-1]
        if pd.isna(today):
            continue

        values = {}
        match = stored[
            (stored["location"] == city) & (stored["target_date"] == target)
        ]
        if not match.empty:
            values = dict(zip(match["model"], match["prediction"]))

        if "avg" not in values:
            try:
                result = predictor.predict_all(
                    history,
                    point["latitude"],
                    point["longitude"],
                    meta["city_scale"][city],
                )
            except ValueError:
                continue
            values = result["predictions"]

        if "avg" not in values:
            continue

        rows.append(
            {
                "city": city,
                "today": float(today),
                "tomorrow": float(values["avg"]),
                **{name: values.get(name) for name in MODEL_ORDER},
            }
        )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["delta"] = frame["tomorrow"] - frame["today"]
        frame = frame.sort_values("today", ascending=False).reset_index(drop=True)

    return frame


@st.cache_data(show_spinner=False, ttl=3600)
def national_metrics(as_of_iso, days):
    """Long-format predictions for every training city, ready to score."""
    meta = predictor.load_meta()
    daily = canonical_daily(meta)
    as_of = pd.Timestamp(as_of_iso)
    frames = []

    for city, point in meta["city_centers"].items():
        history = daily[
            (daily["city"] == city) & (daily["date"] <= as_of)
        ].sort_values("date")

        if len(history) < HISTORY_DAYS:
            continue

        try:
            predictions = predictor.predict_windows(
                history,
                point["latitude"],
                point["longitude"],
                meta["city_scale"][city],
            )
        except ValueError:
            continue

        if predictions.empty:
            continue

        actual = history.set_index("date")["pm2_5_mean"]
        predictions["aktual"] = predictions["target_date"].map(actual)
        predictions = predictions.dropna(subset=["aktual"])
        predictions["city"] = city
        frames.append(predictions)

    if not frames:
        return pd.DataFrame(), pd.DataFrame(), 0, 0

    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame["target_date"] <= as_of]

    if days:
        cutoff = as_of - pd.Timedelta(days=days - 1)
        frame = frame[frame["target_date"] >= cutoff]

    if frame.empty:
        return pd.DataFrame(), pd.DataFrame(), 0, 0

    models = [name for name in MODEL_ORDER if name in frame.columns]
    evaluated = frame.melt(
        id_vars=["city", "target_date", "aktual", "persistence"],
        value_vars=models,
        var_name="model",
        value_name="prediction",
    ).dropna(subset=["prediction"])

    persistence = frame.drop_duplicates(["city", "target_date"])[
        ["city", "target_date", "persistence", "aktual"]
    ].copy()

    return (
        evaluated,
        persistence,
        int(frame["city"].nunique()),
        int(frame["target_date"].nunique()),
    )
