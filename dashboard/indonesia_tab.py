"""Indonesia tab: 31-city average, national scores, and city ranking."""

import pandas as pd
import streamlit as st

from dashboard.charts import (
    build_daily_chart,
    build_history_chart,
    build_ranking_chart,
    date_domain,
)
from dashboard.components import model_range_controls, render_performance, render_stat
from dashboard.constants import MODEL_ORDER, RANGES, date_text
from dashboard.data import (
    canonical_daily,
    latest_common_date,
    national_metrics,
    national_ranking,
)


def render_indonesia_tab(meta):
    daily = canonical_daily(meta)
    cities = list(meta["city_centers"])

    if daily.empty:
        st.info("Belum ada data harian untuk kota-kota latih.")
        return

    as_of = latest_common_date(daily, cities)
    with st.spinner("Menyiapkan ringkasan 31 kota..."):
        ranking = national_ranking(as_of.date().isoformat())

    if ranking.empty:
        st.info("Prediksi 31 kota belum tersedia.")
        return

    today_mean = float(ranking["today"].mean())
    tomorrow_mean = float(ranking["tomorrow"].mean())
    delta = tomorrow_mean - today_mean

    st.subheader("Indonesia")
    st.caption(f"Rata-rata {len(ranking)} kota · µg/m³")

    now_column, next_column = st.columns(2, gap="large")
    with now_column:
        render_stat(f"Sekarang · {date_text(as_of)}", today_mean)
    with next_column:
        render_stat(
            f"Prediksi · {date_text(as_of + pd.Timedelta(days=1))}",
            tomorrow_mean,
        )

    direction = "naik" if delta > 0 else "turun" if delta < 0 else "tetap"
    st.caption(
        f"Prediksi {direction} {abs(delta):.1f} µg/m³ dari nilai terakhir · "
        f"{len(ranking)}/{len(cities)} kota · data sampai {date_text(as_of)}"
    )

    st.subheader("Riwayat & prediksi")
    chosen_labels, chosen_range = model_range_controls(
        model_key="national_models", range_key="national_range"
    )

    with st.spinner("Menghitung prediksi 31 kota..."):
        evaluated, persistence, metric_cities, metric_days = national_metrics(
            as_of.date().isoformat(),
            RANGES[chosen_range],
        )

    if evaluated.empty:
        st.info("Riwayat prediksi 31 kota belum tersedia.")
    else:
        history_actual = (
            evaluated.drop_duplicates(["city", "target_date"])[
                ["target_date", "aktual"]
            ]
            .groupby("target_date", as_index=False)["aktual"]
            .mean()
        )
        history_prediction = evaluated.groupby(
            ["target_date", "model"], as_index=False
        )["prediction"].mean()

        tomorrow = as_of + pd.Timedelta(days=1)
        forecast_rows = [
            {
                "target_date": tomorrow,
                "model": name,
                "prediction": float(ranking[name].mean()),
            }
            for name in MODEL_ORDER
            if name in ranking.columns
        ]
        if forecast_rows:
            history_prediction = pd.concat(
                [history_prediction, pd.DataFrame(forecast_rows)],
                ignore_index=True,
            )

        wide = history_prediction.pivot(
            index="target_date", columns="model", values="prediction"
        )
        wide["aktual"] = wide.index.map(
            history_actual.set_index("target_date")["aktual"]
        )

        chart, _, _ = build_history_chart(wide, chosen_labels)
        st.altair_chart(chart.properties(height=340), width="stretch")

    if evaluated.empty:
        st.info("Metrik 31 kota belum tersedia.")
    else:
        first_day, last_day = date_domain(
            evaluated["target_date"].min(), evaluated["target_date"].max()
        )
        render_performance(
            evaluated=evaluated,
            persistence=persistence,
            chosen_labels=chosen_labels,
            chosen_range=chosen_range,
            domain_first=first_day,
            domain_last=last_day,
            heading="Performa model 31 kota",
            error_caption=(
                "Error = prediksi − aktual, rata-rata lintas kota. "
                "Garis putus-putus: persistence."
            ),
            footer_caption=(
                f"{metric_cities}/{len(cities)} kota · {metric_days} hari target · "
                "MAE/RMSE dari semua kota-hari."
            ),
        )

    st.subheader("Data harian")
    national_daily = (
        daily.groupby("date", as_index=False)[["pm2_5_mean", "pm2_5_max"]]
        .mean()
        .rename(columns={"pm2_5_mean": "Rata-rata", "pm2_5_max": "Maksimum"})
    )
    st.altair_chart(build_daily_chart(national_daily), width="stretch")

    daily_table = national_daily.rename(columns={"date": "Tanggal"})
    daily_table["Tanggal"] = daily_table["Tanggal"].dt.strftime("%d/%m/%Y")
    st.dataframe(daily_table.round(2), width="stretch", hide_index=True)

    st.subheader("Peringkat kota")
    query = st.text_input(
        "Cari kota",
        placeholder="Cari kota di peringkat",
        label_visibility="collapsed",
    )

    view = ranking
    if query.strip():
        view = ranking[
            ranking["city"].str.contains(query.strip(), case=False, regex=False)
        ]

    if view.empty:
        st.info("Kota tidak ditemukan.")
        return

    st.altair_chart(build_ranking_chart(view), width="stretch")
    st.caption("Batang: terukur terakhir · Titik: prediksi t+1.")
