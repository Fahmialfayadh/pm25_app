"""Streamlit dashboard: daily PM2.5 monitoring and next-day prediction.

Predictions come from the experiment 6 `dedup` arm (32 features). Daily data and
predictions are stored in data/air_quality.sqlite, so every stored prediction
can be scored against the value that was actually observed the next day.
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

import predictor
from database.database import (
    init_db,
    init_prediction_table,
    load_data,
    load_predictions,
    save_data,
    save_predictions,
)
from services.openmeteo import HISTORY_DAYS, fetch_air_quality

MODEL_ORDER = ["ridge", "rf", "xgb", "xrfm", "avg"]
MODEL_LABELS = {
    "ridge": "Ridge",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "xrfm": "xRFM",
    "avg": "Rata-rata",
}
MODEL_COLORS = {
    "ridge": "#6E9BC5",
    "rf": "#E0A030",
    "xgb": "#3FBF9A",
    "xrfm": "#A97BD6",
    "avg": "#4C9BD1",
}

ACTUAL_COLOR = "#FF5C5C"  # readable on light and dark backgrounds
MUTED_COLOR = "#8A8A8A"

# PM2.5 breakpoints from Permen LHK 14/2020 (ISPU).
CATEGORIES = [
    (15.5, "Baik", "#3FBF9A"),
    (55.4, "Sedang", "#E0A030"),
    (150.4, "Tidak sehat", "#E4572E"),
    (250.4, "Sangat tidak sehat", "#B23A48"),
    (float("inf"), "Berbahaya", "#7A2E3A"),
]

TIMEZONES = ["Asia/Jakarta", "Asia/Makassar", "Asia/Jayapura"]
MANUAL = "Koordinat manual"
MAX_PAST_DAYS = 92  # Open-Meteo limit for past_days
RANGES = {"7 hari": 7, "14 hari": 14, "30 hari": 30, "Semua": None}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

CSS = """
<style>
html, body, [class*="css"] {
    font-family: "SF Pro Display", "Helvetica Neue", system-ui, sans-serif;
}
h1, h2, h3 { letter-spacing: -0.02em; }
.stat-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    opacity: 0.6;
}
.stat-value {
    font-size: clamp(2.4rem, 5vw, 3.4rem);
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1;
    font-variant-numeric: tabular-nums;
    margin: 0.45rem 0 0.6rem 0;
}
.stat-unit {
    font-size: 0.95rem;
    font-weight: 400;
    letter-spacing: 0;
    opacity: 0.55;
    margin-left: 0.4rem;
}
.stat-meta {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.9rem;
    opacity: 0.85;
}
.dot {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 50%;
    flex: none;
    display: inline-block;
}
.range-badge {
    color: #4C9BD1;
    font-weight: 400;
}
</style>
"""


def date_text(value, with_year=True):
    text = f"{value.day} {MONTHS[value.month - 1]}"
    return f"{text} {value.year}" if with_year else text


def label(model):
    return MODEL_LABELS.get(model, model)


def key_for(label_text):
    return next(name for name, text in MODEL_LABELS.items() if text == label_text)


def category_of(value):
    for limit, name, color in CATEGORIES:
        if value <= limit:
            return name, color
    return "Berbahaya", "#7A2E3A"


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


def score_table(frame, persistence_mae):
    """MAE, RMSE, and skill per model over the rows that have an actual value."""
    rows = []

    for name in MODEL_ORDER:
        group = frame[frame["model"] == name]
        if group.empty:
            continue

        error = group["prediction"] - group["aktual"]
        mae = float(error.abs().mean())

        rows.append(
            {
                "Model": label(name),
                "MAE (µg/m³)": mae,
                "RMSE (µg/m³)": float((error**2).mean() ** 0.5),
                "Skill vs persistence (%)": (1 - mae / persistence_mae) * 100
                if persistence_mae
                else float("nan"),
                "Hari": len(group),
            }
        )

    return pd.DataFrame(rows)


st.set_page_config(page_title="Prediksi PM2.5 Harian", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

init_db()
init_prediction_table()

meta = predictor.load_meta()
models = predictor.load_models()

st.title("Prediksi PM2.5 Harian")
st.caption("Satu hari ke depan · 31 kota Indonesia · µg/m³")


# =========================
# LOCATION
# =========================

with st.sidebar:
    st.subheader("Lokasi")

    cities = sorted(meta["city_centers"])
    choice = st.selectbox("Kota", [*cities, MANUAL])

    if choice == MANUAL:
        latitude = st.number_input("Latitude", value=-7.2575, format="%.4f")
        longitude = st.number_input("Longitude", value=112.7521, format="%.4f")
        location = st.text_input("Nama lokasi", value="Lokasi")
        matched_city = predictor.nearest_city(latitude, longitude, meta)
        st.caption(f"Kota acuan fitur: {matched_city}")
    else:
        point = meta["city_centers"][choice]
        latitude = point["latitude"]
        longitude = point["longitude"]
        location = choice
        matched_city = choice

    default_zone = meta["city_centers"][matched_city]["timezone"]
    timezone = st.selectbox(
        "Zona waktu",
        TIMEZONES,
        index=TIMEZONES.index(default_zone),
        key=f"zone_{choice}",
    )

    if st.button("Perbarui sekarang", width="stretch"):
        st.session_state["force_refresh"] = True

    st.caption("Data harian diperbarui otomatis sampai kemarin.")

    st.divider()

    st.caption("Model termuat")
    st.write(", ".join(label(name) for name in models) if models else "belum ada")


# =========================
# STORED DATA
# =========================

yesterday = pd.Timestamp(datetime.now(ZoneInfo(timezone)).date() - timedelta(days=1))
stored = load_data(latitude, longitude)
last_stored = pd.to_datetime(stored["date"]).max() if not stored.empty else None
force_refresh = st.session_state.pop("force_refresh", False)

# The length check backfills locations stored with only a 15-day window.
if (
    force_refresh
    or last_stored is None
    or last_stored < yesterday
    or len(stored) < MAX_PAST_DAYS
):
    try:
        with st.spinner("Memperbarui data harian dari Open-Meteo..."):
            stored = refresh_history(location, latitude, longitude, timezone, last_stored)
    except Exception as error:
        st.warning(f"Gagal memperbarui data: {error}")

if stored.empty:
    st.info("Belum ada data untuk lokasi ini. Klik **Perbarui sekarang** di sidebar.")
    st.stop()

history = stored.copy()
history["date"] = pd.to_datetime(history["date"])
history = history.sort_values("date").reset_index(drop=True)


# =========================
# PREDICTION
# =========================

stored_predictions = load_predictions(latitude, longitude)
known_dates = (
    set(stored_predictions["target_date"].dt.date)
    if not stored_predictions.empty
    else set()
)
pending = [date for date in window_targets(history) if date not in known_dates]

if not models:
    st.warning("Model belum tersedia di folder models/ (dedup_<nama>.pkl).")
elif pending:
    with st.spinner(f"Menghitung prediksi untuk {len(pending)} hari..."):
        predict_missing(
            history,
            pending,
            location,
            latitude,
            longitude,
            matched_city,
            meta["city_scale"][matched_city],
        )
    stored_predictions = load_predictions(latitude, longitude)

prediction = latest_prediction(stored_predictions) if not stored_predictions.empty else None

origin_date = history["date"].iloc[-1]
target_date = origin_date + pd.Timedelta(days=1)
last_value = float(history["pm2_5_mean"].iloc[-1])


# =========================
# HERO: NOW AND NEXT
# =========================

now_column, next_column = st.columns(2, gap="large")

with now_column:
    category_name, category_color = category_of(last_value)
    st.markdown(
        f"""
        <div>
          <div class="stat-label">Sekarang · {date_text(origin_date)}</div>
          <div class="stat-value">{last_value:.1f}<span class="stat-unit">µg/m³</span></div>
          <div class="stat-meta">
            <span class="dot" style="background:{category_color}"></span>{category_name}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with next_column:
    average = prediction["predictions"].get("avg") if prediction else None

    if average is None:
        st.markdown(
            f"""
            <div>
              <div class="stat-label">Besok · {date_text(target_date)}</div>
              <div class="stat-value">—</div>
              <div class="stat-meta">belum tersedia</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        category_name, category_color = category_of(average)
        st.markdown(
            f"""
            <div>
              <div class="stat-label">Besok · {date_text(target_date)}</div>
              <div class="stat-value">{average:.1f}<span class="stat-unit">µg/m³</span></div>
              <div class="stat-meta">
                <span class="dot" style="background:{category_color}"></span>{category_name}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================
# HISTORY AND PREDICTION
# =========================

st.subheader("Riwayat & prediksi")

actual = history.set_index("date")["pm2_5_mean"]
scored = stored_predictions.assign(
    aktual=stored_predictions["target_date"].map(actual)
).dropna(subset=["aktual"])

all_labels = [label(name) for name in MODEL_ORDER]
model_column, range_column = st.columns([3, 1])
with model_column:
    chosen_labels = st.multiselect("Model", all_labels, default=all_labels)
with range_column:
    chosen_range = st.selectbox("Rentang", list(RANGES), index=2)

window = RANGES[chosen_range]
series = stored_predictions
cutoff = stored_predictions["target_date"].min()
if window:
    cutoff = stored_predictions["target_date"].max() - pd.Timedelta(days=window - 1)
    series = stored_predictions[stored_predictions["target_date"] >= cutoff]

wide = series.pivot(index="target_date", columns="model", values="prediction")
wide["aktual"] = wide.index.map(actual)

long = (
    wide.reset_index()
    .melt(id_vars=["target_date"], var_name="model", value_name="nilai")
    .dropna(subset=["nilai"])
)
long["Seri"] = long["model"].map(
    lambda name: "Aktual" if name == "aktual" else label(name)
)
long = long[(long["model"] == "aktual") | long["Seri"].isin(chosen_labels)]

first_day = wide.index.min()
last_day = wide.index.max()
if first_day == last_day:
    # Single target date: a zero-width domain renders an empty chart.
    first_day -= pd.Timedelta(days=1)
    last_day += pd.Timedelta(days=1)
first_day = first_day.strftime("%Y-%m-%d")
last_day = last_day.strftime("%Y-%m-%d")

chart = (
    alt.Chart(long)
    .mark_line(point=len(wide) < 2)
    .encode(
        x=alt.X(
            "target_date:T",
            title=None,
            scale=alt.Scale(domain=[first_day, last_day]),
            axis=alt.Axis(format="%d/%m", tickCount=8),
        ),
        y=alt.Y("nilai:Q", title="µg/m³"),
        color=alt.Color(
            "Seri:N",
            scale=alt.Scale(
                domain=["Aktual", *chosen_labels],
                range=[
                    ACTUAL_COLOR,
                    *[MODEL_COLORS[key_for(text)] for text in chosen_labels],
                ],
            ),
            title=None,
        ),
        strokeWidth=alt.condition(
            alt.datum.Seri == "Aktual", alt.value(2.4), alt.value(1.4)
        ),
        tooltip=[
            alt.Tooltip("target_date:T", title="Tanggal target", format="%d/%m/%Y"),
            alt.Tooltip("Seri:N", title="Seri"),
            alt.Tooltip("nilai:Q", title="µg/m³", format=".2f"),
        ],
    )
)

last_actual = wide["aktual"].last_valid_index()
if last_actual is not None:
    boundary = (
        alt.Chart(pd.DataFrame({"target_date": [last_actual]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED_COLOR)
        .encode(x="target_date:T")
    )
    boundary_label = (
        alt.Chart(pd.DataFrame({"target_date": [last_actual], "text": ["prediksi"]}))
        .mark_text(align="left", dx=6, color=MUTED_COLOR, fontSize=10)
        .encode(x="target_date:T", y=alt.value(8), text="text:N")
    )
    chart = chart + boundary + boundary_label

st.altair_chart(chart.properties(height=340), width="stretch")


# =========================
# MODEL PERFORMANCE
# =========================

if scored.empty:
    st.subheader("Performa model")
    st.info("Skor muncul setelah data hari target tersedia.")
else:
    evaluated = scored[scored["target_date"] >= cutoff]
    unique_dates = evaluated.drop_duplicates("target_date")

    st.markdown(
        f'### Performa model <span class="range-badge">{chosen_range}</span>',
        unsafe_allow_html=True,
    )
    persistence_mae = float(
        (unique_dates["persistence"] - unique_dates["aktual"]).abs().mean()
    )

    scores = pd.concat(
        [
            score_table(evaluated, persistence_mae),
            pd.DataFrame(
                [
                    {
                        "Model": "Persistence",
                        "MAE (µg/m³)": persistence_mae,
                        "RMSE (µg/m³)": float(
                            (
                                (unique_dates["persistence"] - unique_dates["aktual"])
                                ** 2
                            ).mean()
                            ** 0.5
                        ),
                        "Skill vs persistence (%)": 0.0,
                        "Hari": len(unique_dates),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    if prediction is not None:
        forecast = {
            label(name): value for name, value in prediction["predictions"].items()
        }
        forecast["Persistence"] = prediction["persistence"]
        scores.insert(
            1,
            f"Prediksi {date_text(target_date, False)}",
            scores["Model"].map(forecast),
        )

    order = [
        label("avg"),
        *[label(name) for name in MODEL_ORDER if name != "avg"],
        "Persistence",
    ]
    scores["_order"] = scores["Model"].map(
        {name: index for index, name in enumerate(order)}
    )
    scores = scores.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    st.dataframe(scores.round(2), width="stretch", hide_index=True)

    st.download_button(
        "Unduh riwayat prediksi (CSV)",
        data=stored_predictions.to_csv(index=False),
        file_name=f"riwayat_prediksi_{location.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        key="download_predictions",
    )


# =========================
# DAILY DATA
# =========================

st.subheader("Data harian")

daily = history.set_index("date")[["pm2_5_mean", "pm2_5_max"]].rename(
    columns={"pm2_5_mean": "Rata-rata", "pm2_5_max": "Maksimum"}
)
daily_long = daily.reset_index().melt(id_vars="date", var_name="Seri", value_name="nilai")

daily_chart = (
    alt.Chart(daily_long)
    .mark_line()
    .encode(
        x=alt.X(
            "date:T",
            title=None,
            scale=alt.Scale(
                domain=[
                    history["date"].min().strftime("%Y-%m-%d"),
                    history["date"].max().strftime("%Y-%m-%d"),
                ]
            ),
            axis=alt.Axis(format="%d/%m", tickCount=8),
        ),
        y=alt.Y("nilai:Q", title="µg/m³"),
        color=alt.Color(
            "Seri:N",
            scale=alt.Scale(
                domain=["Rata-rata", "Maksimum"], range=["#4C9BD1", MUTED_COLOR]
            ),
            title=None,
        ),
        tooltip=[
            alt.Tooltip("date:T", title="Tanggal", format="%d/%m/%Y"),
            alt.Tooltip("Seri:N", title="Seri"),
            alt.Tooltip("nilai:Q", title="µg/m³", format=".2f"),
        ],
    )
)

st.altair_chart(daily_chart.properties(height=240), width="stretch")

daily_table = history[["date", "pm2_5_mean", "pm2_5_max", "pm2_5_night_mean"]].rename(
    columns={
        "date": "Tanggal",
        "pm2_5_mean": "Rata-rata",
        "pm2_5_max": "Maksimum",
        "pm2_5_night_mean": "Malam (21–23)",
    }
)
daily_table["Tanggal"] = daily_table["Tanggal"].dt.strftime("%d/%m/%Y")

st.dataframe(daily_table.round(2), width="stretch", hide_index=True)

st.download_button(
    "Unduh data harian (CSV)",
    data=history.to_csv(index=False),
    file_name=f"air_quality_{location.lower().replace(' ', '_')}.csv",
    mime="text/csv",
    key="download_daily",
)

st.divider()
st.caption("Sumber data: Open-Meteo Air Quality API · model: experiment 6, arm dedup.")
