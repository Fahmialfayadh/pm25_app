"""Sidebar location picker; applies to the Kota tab."""

import streamlit as st

import predictor
from dashboard.constants import MANUAL, TIMEZONES, model_label


def render_sidebar(meta, models):
    """Render the location controls and return the chosen location."""
    with st.sidebar:
        st.subheader("Lokasi")
        st.caption("Berlaku untuk tab **Kota**.")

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
        st.write(", ".join(model_label(name) for name in models) if models else "belum ada")

    return location, latitude, longitude, timezone, matched_city
