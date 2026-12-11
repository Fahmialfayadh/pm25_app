import pandas as pd
import requests

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

HOURLY_VARIABLES = [
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
    "dust",
    "uv_index",
]
DAILY_VARIABLES = [
    "pm2_5_mean",
    "pm2_5_max",
    "pm2_5_night_mean",
    "pm2_5_night_max",
    "pm2_5_h23",
]
HISTORY_DAYS = 15          # lag14 + rolling14
NIGHT_HOURS = (21, 22, 23)  # e3 night signal


def fetch_air_quality(location, lat, lon, timezone, days=HISTORY_DAYS):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARIABLES),
        "past_days": days,
        "forecast_days": 0,
        "timezone": timezone,
    }

    response = requests.get(API_URL, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()

    if "hourly" not in payload:
        raise ValueError("Open-Meteo returned no hourly data.")

    hourly = pd.DataFrame(payload["hourly"])
    hourly = hourly.rename(columns={"time": "time_local"})
    hourly["time_local"] = pd.to_datetime(hourly["time_local"])
    hourly = hourly.sort_values("time_local")
    hourly["date"] = hourly["time_local"].dt.normalize()
    hourly["hour"] = hourly["time_local"].dt.hour

    # Daily means, same aggregation as air_quality_eda.ipynb.
    daily = hourly.groupby("date", as_index=False).agg(
        **{f"{column}_mean": (column, "mean") for column in HOURLY_VARIABLES},
        pm2_5_max=("pm2_5", "max"),
        hours=("pm2_5", "size"),
    )

    # 21:00-23:00 PM2.5 summaries.
    night = hourly[hourly["hour"].isin(NIGHT_HOURS)]
    night = night.groupby("date", as_index=False)["pm2_5"].agg(
        pm2_5_night_mean="mean",
        pm2_5_night_max="max",
        pm2_5_h23="last",
    )

    daily = daily.merge(night, on="date", how="left", validate="one_to_one")

    # Keep exactly the requested days ending yesterday (origin t).
    today = datetime.now(ZoneInfo(timezone)).date()
    origin_date = pd.Timestamp(today - timedelta(days=1))
    start_date = origin_date - pd.Timedelta(days=days - 1)
    daily = daily[daily["date"].between(start_date, origin_date)].copy()

    daily["location"] = location
    daily["latitude"] = lat
    daily["longitude"] = lon

    assert len(daily) == days, len(daily)
    assert daily["hours"].eq(24).all(), "incomplete day in the fetched window"

    return daily.reset_index(drop=True)
