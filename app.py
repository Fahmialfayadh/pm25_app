"""Streamlit dashboard: daily PM2.5 monitoring and next-day prediction.

Predictions come from the experiment 6 `dedup` arm (32 features). Daily data and
predictions are stored in data/air_quality.sqlite, so every stored prediction
can be scored against the value that was actually observed the next day.

Implementation lives in the `dashboard` package; this file is the entrypoint.
"""

import streamlit as st

import predictor
from dashboard.city_tab import render_city_tab
from dashboard.constants import CSS
from dashboard.indonesia_tab import render_indonesia_tab
from dashboard.sidebar import render_sidebar
from database.database import init_db, init_prediction_table


def main():
    st.set_page_config(page_title="Prediksi PM2.5 Harian", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    init_db()
    init_prediction_table()

    meta = predictor.load_meta()
    models = predictor.load_models()

    st.title("Prediksi PM2.5 Harian")
    st.caption("Satu hari ke depan · 31 kota Indonesia · µg/m³")

    location, latitude, longitude, timezone, matched_city = render_sidebar(meta, models)

    kota_tab, indonesia_tab = st.tabs(["Kota", "Indonesia"])

    with kota_tab:
        render_city_tab(
            meta,
            models,
            location,
            latitude,
            longitude,
            timezone,
            matched_city,
        )

    with indonesia_tab:
        render_indonesia_tab(meta)

    st.divider()
    st.caption("Sumber data: Open-Meteo Air Quality API · model: experiment 6, arm dedup.")


if __name__ == "__main__":
    main()
