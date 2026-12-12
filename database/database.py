
import sqlite3
import pandas as pd

from datetime import datetime
from pathlib import Path

from services.openmeteo import HOURLY_VARIABLES


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "air_quality.sqlite"

# All columns produced by fetch_air_quality().
DATA_COLUMNS = [
    *(f"{column}_mean" for column in HOURLY_VARIABLES),
    "pm2_5_max",
    "hours",
    "pm2_5_night_mean",
    "pm2_5_night_max",
    "pm2_5_h23",
]


def init_db():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    column_definitions = ",\n".join(
        f'"{column}" {"INTEGER" if column == "hours" else "REAL"}'
        for column in DATA_COLUMNS
    )

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS air_quality (
                location TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                date TEXT NOT NULL,
                {column_definitions},
                PRIMARY KEY (latitude, longitude, date)
            )
        """)


def save_data(df):

    columns = [
        "location",
        "latitude",
        "longitude",
        "date",
        *DATA_COLUMNS,
    ]

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = df[columns].copy()

    # Normalize dates for consistent SQLite storage.
    data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")

    rows = [
        tuple(
            None if pd.isna(value)
            else value.item() if hasattr(value, "item")
            else value
            for value in row
        )
        for row in data.itertuples(index=False, name=None)
    ]

    placeholders = ", ".join("?" for _ in columns)

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            f"""
            INSERT OR REPLACE INTO air_quality (
                {", ".join(columns)}
            )
            VALUES ({placeholders})
            """,
            rows,
        )


def load_data(lat, lon):

    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            """
            SELECT *
            FROM air_quality
            WHERE latitude = ? AND longitude = ?
            ORDER BY date
            """,
            conn,
            params=(lat, lon),
        )


def load_all_data():
    """Return the daily rows of every stored location."""

    with sqlite3.connect(DB_PATH) as conn:
        frame = pd.read_sql_query(
            """
            SELECT *
            FROM air_quality
            ORDER BY date
            """,
            conn,
        )

    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def init_prediction_table():
    """Create the prediction store: one row per model and target date."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                location TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                matched_city TEXT NOT NULL,
                origin_date TEXT NOT NULL,
                target_date TEXT NOT NULL,
                model TEXT NOT NULL,
                prediction REAL NOT NULL,
                persistence REAL NOT NULL,
                computed_at TEXT NOT NULL,
                PRIMARY KEY (latitude, longitude, target_date, model)
            )
        """)


def save_predictions(
    location,
    latitude,
    longitude,
    matched_city,
    origin_date,
    target_date,
    predictions,
    persistence,
):
    """Store every model prediction for one target date, replacing old rows."""

    computed_at = datetime.now().isoformat(timespec="seconds")

    rows = [
        (
            location,
            latitude,
            longitude,
            matched_city,
            origin_date,
            target_date,
            model,
            float(value),
            float(persistence),
            computed_at,
        )
        for model, value in predictions.items()
    ]

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO predictions (
                location, latitude, longitude, matched_city,
                origin_date, target_date, model,
                prediction, persistence, computed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def load_predictions(lat, lon):

    with sqlite3.connect(DB_PATH) as conn:
        frame = pd.read_sql_query(
            """
            SELECT *
            FROM predictions
            WHERE latitude = ? AND longitude = ?
            ORDER BY target_date, model
            """,
            conn,
            params=(lat, lon),
        )

    frame["target_date"] = pd.to_datetime(frame["target_date"])
    frame["origin_date"] = pd.to_datetime(frame["origin_date"])

    return frame


def load_all_predictions():
    """Return every stored prediction row."""

    with sqlite3.connect(DB_PATH) as conn:
        frame = pd.read_sql_query(
            """
            SELECT *
            FROM predictions
            ORDER BY target_date, model
            """,
            conn,
        )

    frame["target_date"] = pd.to_datetime(frame["target_date"])
    frame["origin_date"] = pd.to_datetime(frame["origin_date"])

    return frame
