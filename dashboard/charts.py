"""Altair chart builders shared by the Kota and Indonesia tabs."""

import altair as alt
import pandas as pd

from dashboard.constants import (
    ACTUAL_COLOR,
    MODEL_COLORS,
    MUTED_COLOR,
    PREDICTION_COLOR,
    model_for_label,
    model_label,
)


def date_domain(first_day, last_day):
    """Explicit x domain as `YYYY-MM-DD` strings for a history/error chart.

    A single date is widened by one day on each side: a zero-width domain
    renders an empty chart.
    """
    if first_day == last_day:
        first_day -= pd.Timedelta(days=1)
        last_day += pd.Timedelta(days=1)
    return first_day.strftime("%Y-%m-%d"), last_day.strftime("%Y-%m-%d")


def build_score_bar_chart(scores, order):
    """Grouped MAE/RMSE bars for a score table that has a `Model` column."""
    score_long = scores.melt(
        id_vars=["Model"],
        value_vars=["MAE (µg/m³)", "RMSE (µg/m³)"],
        var_name="Metrik",
        value_name="Nilai",
    )

    return (
        alt.Chart(score_long)
        .mark_bar()
        .encode(
            x=alt.X(
                "Model:N",
                sort=order,
                title=None,
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset("Metrik:N", sort=["MAE (µg/m³)", "RMSE (µg/m³)"]),
            y=alt.Y("Nilai:Q", title="µg/m³"),
            color=alt.Color(
                "Metrik:N",
                scale=alt.Scale(
                    domain=["MAE (µg/m³)", "RMSE (µg/m³)"],
                    range=[PREDICTION_COLOR, MUTED_COLOR],
                ),
                title=None,
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Metrik:N", title="Metrik"),
                alt.Tooltip("Nilai:Q", title="µg/m³", format=".2f"),
            ],
        )
        .properties(height=260)
    )


def build_history_chart(wide, chosen_labels):
    """Actuals plus selected model predictions from a wide per-date frame.

    `wide` is indexed by `target_date` with one column per model and an
    `aktual` column. Returns `(chart, first_day, last_day)`; the domain
    strings let callers reuse the same x extent for the error chart.
    """
    long = (
        wide.reset_index()
        .melt(id_vars=["target_date"], var_name="model", value_name="nilai")
        .dropna(subset=["nilai"])
    )
    long["Seri"] = long["model"].map(
        lambda name: "Aktual" if name == "aktual" else model_label(name)
    )
    long = long[(long["model"] == "aktual") | long["Seri"].isin(chosen_labels)]

    first_day, last_day = date_domain(wide.index.min(), wide.index.max())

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
                        *[MODEL_COLORS[model_for_label(text)] for text in chosen_labels],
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

    return chart, first_day, last_day


def build_error_chart(error, first_day, last_day, chosen_labels):
    """Daily error (`prediction - actual`) lines plus a dashed zero line.

    `error` has columns `target_date`, `Seri`, and `error` (including the
    `Persistence` series).
    """
    chart = (
        alt.Chart(error)
        .mark_line()
        .encode(
            x=alt.X(
                "target_date:T",
                title=None,
                scale=alt.Scale(domain=[first_day, last_day]),
                axis=alt.Axis(format="%d/%m", tickCount=8),
            ),
            y=alt.Y("error:Q", title="Error (µg/m³)"),
            color=alt.Color(
                "Seri:N",
                scale=alt.Scale(
                    domain=["Persistence", *chosen_labels],
                    range=[
                        MUTED_COLOR,
                        *[MODEL_COLORS[model_for_label(text)] for text in chosen_labels],
                    ],
                ),
                title=None,
            ),
            strokeDash=alt.condition(
                alt.datum.Seri == "Persistence",
                alt.value([4, 4]),
                alt.value([1, 0]),
            ),
            tooltip=[
                alt.Tooltip("target_date:T", title="Tanggal", format="%d/%m/%Y"),
                alt.Tooltip("Seri:N", title="Seri"),
                alt.Tooltip("error:Q", title="Error", format="+.2f"),
            ],
        )
        .properties(height=240)
    )
    zero = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(color=MUTED_COLOR, strokeDash=[2, 4])
        .encode(y="y:Q")
    )
    return chart + zero


def build_daily_chart(daily):
    """Mean/max daily PM2.5 lines. `daily` needs `date` and the two series."""
    daily_long = daily.melt(id_vars="date", var_name="Seri", value_name="nilai")

    chart = (
        alt.Chart(daily_long)
        .mark_line()
        .encode(
            x=alt.X(
                "date:T",
                title=None,
                scale=alt.Scale(
                    domain=[
                        daily["date"].min().strftime("%Y-%m-%d"),
                        daily["date"].max().strftime("%Y-%m-%d"),
                    ]
                ),
                axis=alt.Axis(format="%d/%m", tickCount=8),
            ),
            y=alt.Y("nilai:Q", title="µg/m³"),
            color=alt.Color(
                "Seri:N",
                scale=alt.Scale(
                    domain=["Rata-rata", "Maksimum"],
                    range=["#4C9BD1", MUTED_COLOR],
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
    return chart.properties(height=240)


def build_ranking_chart(view):
    """Horizontal bars (measured) with points (next-day prediction) per city."""
    order = view["city"].tolist()
    base = alt.Chart(view)

    bars = base.mark_bar(opacity=0.5, color=ACTUAL_COLOR).encode(
        y=alt.Y("city:N", sort=order, title=None, axis=alt.Axis(labelLimit=160)),
        x=alt.X("today:Q", title="µg/m³"),
        tooltip=[
            alt.Tooltip("city:N", title="Kota"),
            alt.Tooltip("today:Q", title="Terakhir", format=".1f"),
            alt.Tooltip("tomorrow:Q", title="Prediksi", format=".1f"),
            alt.Tooltip("delta:Q", title="Perubahan", format="+.1f"),
        ],
    )

    points = base.mark_point(size=64, filled=True, color=PREDICTION_COLOR).encode(
        y=alt.Y("city:N", sort=order, title=None, axis=None),
        x=alt.X("tomorrow:Q", title=None, axis=None),
        tooltip=[
            alt.Tooltip("city:N", title="Kota"),
            alt.Tooltip("today:Q", title="Terakhir", format=".1f"),
            alt.Tooltip("tomorrow:Q", title="Prediksi", format=".1f"),
            alt.Tooltip("delta:Q", title="Perubahan", format="+.1f"),
        ],
    )

    return (bars + points).properties(height=max(240, 22 * len(view)))
