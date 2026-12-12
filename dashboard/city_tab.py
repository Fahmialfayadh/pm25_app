"""Kota tab: measured values, predictions, and scores for one location."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard.charts import build_daily_chart, build_history_chart
from dashboard.components import model_range_controls, render_performance, render_stat
from dashboard.constants import MAX_PAST_DAYS, RANGES, date_text, model_label
from dashboard.data import (
    latest_prediction,
    predict_missing,
    refresh_history,
    window_targets,
)
from database.database import load_data, load_predictions


def render_city_tab(meta, models, location, latitude, longitude, timezone, matched_city):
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
        return

    history = stored.copy()
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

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

    now_column, next_column = st.columns(2, gap="large")
    with now_column:
        render_stat(f"Sekarang · {date_text(origin_date)}", last_value)
    with next_column:
        average = prediction["predictions"].get("avg") if prediction else None
        render_stat(f"Besok · {date_text(target_date)}", average)

    st.subheader("Riwayat & prediksi")

    actual = history.set_index("date")["pm2_5_mean"]
    scored = stored_predictions.assign(
        aktual=stored_predictions["target_date"].map(actual)
    ).dropna(subset=["aktual"])

    chosen_labels, chosen_range = model_range_controls()

    window = RANGES[chosen_range]
    series = stored_predictions
    cutoff = stored_predictions["target_date"].min()
    if window:
        cutoff = stored_predictions["target_date"].max() - pd.Timedelta(days=window - 1)
        series = stored_predictions[stored_predictions["target_date"] >= cutoff]

    wide = series.pivot(index="target_date", columns="model", values="prediction")
    wide["aktual"] = wide.index.map(actual)

    chart, first_day, last_day = build_history_chart(wide, chosen_labels)
    st.altair_chart(chart.properties(height=340), width="stretch")

    if scored.empty:
        st.subheader("Performa model")
        st.info("Skor muncul setelah data hari target tersedia.")
    else:
        evaluated = scored[scored["target_date"] >= cutoff]
        unique_dates = evaluated.drop_duplicates("target_date")

        forecast = None
        if prediction is not None:
            forecast = {
                model_label(name): value for name, value in prediction["predictions"].items()
            }
            forecast["Persistence"] = prediction["persistence"]

        render_performance(
            evaluated=evaluated,
            persistence=unique_dates,
            chosen_labels=chosen_labels,
            chosen_range=chosen_range,
            domain_first=first_day,
            domain_last=last_day,
            heading="Performa model",
            error_caption="Error = prediksi − aktual. Garis putus-putus: persistence.",
            forecast=forecast,
            forecast_target=target_date if forecast is not None else None,
        )

        st.download_button(
            "Unduh riwayat prediksi (CSV)",
            data=stored_predictions.to_csv(index=False),
            file_name=f"riwayat_prediksi_{location.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            key="download_predictions",
        )

    st.subheader("Data harian")

    daily = history.set_index("date")[["pm2_5_mean", "pm2_5_max"]].rename(
        columns={"pm2_5_mean": "Rata-rata", "pm2_5_max": "Maksimum"}
    )
    st.altair_chart(build_daily_chart(daily.reset_index()), width="stretch")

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
