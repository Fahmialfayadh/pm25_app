"""Shared constants and small pure helpers for the Streamlit dashboard."""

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
PREDICTION_COLOR = MODEL_COLORS["avg"]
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


def model_label(model):
    return MODEL_LABELS.get(model, model)


def model_for_label(label_text):
    return next(name for name, text in MODEL_LABELS.items() if text == label_text)


def category_of(value):
    for limit, name, color in CATEGORIES:
        if value <= limit:
            return name, color
    return "Berbahaya", "#7A2E3A"
