
# -------------------------
# STREAMLIT UI
# -------------------------

from turtle import st

from services.openmeteo import TIMEZONES, fetch_weather, init_db, load_data, save_data
import requests


st.set_page_config(
    page_title="Weather Data Collector",
    layout="wide",
)

st.title("Weather Data Collector")
st.caption("Open-Meteo · Indonesia · Historical 14 Days")

init_db()

with st.form("fetch_form"):

    location = st.text_input(
        "Location",
        value="Surabaya",
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        lat = st.number_input(
            "Latitude",
            value=-7.2575,
            format="%.4f",
        )

    with col2:
        lon = st.number_input(
            "Longitude",
            value=112.7521,
            format="%.4f",
        )

    with col3:
        timezone_label = st.selectbox(
            "Timezone",
            list(TIMEZONES),
            index=0,
        )

    fetch_button = st.form_submit_button(
        "Fetch 14 Days",
        type="primary",
    )


if fetch_button:

    try:
        with st.spinner("Fetching weather data..."):

            df = fetch_weather(
                location,
                lat,
                lon,
                TIMEZONES[timezone_label],
            )

            if df.empty:
                st.warning("No data returned.")
            else:
                save_data(df)

                st.success(
                    f"{len(df)} records saved successfully."
                )

    except requests.RequestException as error:
        st.error(f"API error: {error}")

    except Exception as error:
        st.error(f"Error: {error}")


# -------------------------
# STORED DATA
# -------------------------

st.divider()
st.subheader("Stored Weather Data")

history = load_data(lat, lon)

if not history.empty:

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Records", len(history))

    with col2:
        st.metric(
            "Latest Date",
            history["date"].max(),
        )

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True,
    )

else:
    st.info("No data stored for this location yet.")
