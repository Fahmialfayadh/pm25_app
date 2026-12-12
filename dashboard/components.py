"""Shared Streamlit components used by both dashboard tabs."""

import pandas as pd
import streamlit as st

from dashboard.charts import build_error_chart, build_score_bar_chart
from dashboard.constants import MODEL_ORDER, RANGES, category_of, date_text, model_label
from dashboard.scoring import scores_with_persistence


def render_stat(title, value):
    """Render one large number block; `value` is PM2.5 in µg/m³ or None."""
    if value is None:
        st.markdown(
            f"""
            <div>
              <div class="stat-label">{title}</div>
              <div class="stat-value">—</div>
              <div class="stat-meta">belum tersedia</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    category_name, category_color = category_of(value)
    st.markdown(
        f"""
        <div>
          <div class="stat-label">{title}</div>
          <div class="stat-value">{value:.1f}<span class="stat-unit">µg/m³</span></div>
          <div class="stat-meta">
            <span class="dot" style="background:{category_color}"></span>{category_name}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def model_range_controls(model_key=None, range_key=None):
    """Model multiselect and range selectbox, side by side.

    Returns `(chosen_labels, chosen_range)`. Widget keys are passed through
    so the two tabs keep distinct widget identities.
    """
    all_labels = [model_label(name) for name in MODEL_ORDER]
    model_column, range_column = st.columns([3, 1])
    with model_column:
        chosen_labels = st.multiselect(
            "Model", all_labels, default=all_labels, key=model_key
        )
    with range_column:
        chosen_range = st.selectbox(
            "Rentang", list(RANGES), index=2, key=range_key
        )
    return chosen_labels, chosen_range


def render_performance(
    *,
    evaluated,
    persistence,
    chosen_labels,
    chosen_range,
    domain_first,
    domain_last,
    heading,
    error_caption,
    forecast=None,
    forecast_target=None,
    footer_caption=None,
):
    """Score bar chart, daily error chart, and score table for one tab.

    `evaluated` is long-format scored predictions (`target_date`, `model`,
    `prediction`, `aktual`); `persistence` holds the baseline rows. Errors
    are averaged per target date, which is a no-op for a single city (one
    row per date/model) and averages across cities in the Indonesia tab.
    `forecast` optionally inserts a next-target prediction column into the
    score table.
    """
    st.markdown(
        f'### {heading} <span class="range-badge">{chosen_range}</span>',
        unsafe_allow_html=True,
    )

    scores, order = scores_with_persistence(evaluated, persistence)

    if forecast is not None:
        scores.insert(
            1,
            f"Prediksi {date_text(forecast_target, False)}",
            scores["Model"].map(forecast),
        )

    st.altair_chart(build_score_bar_chart(scores, order), width="stretch")

    if footer_caption:
        st.caption(footer_caption)

    error = (
        evaluated.assign(error=lambda frame: frame["prediction"] - frame["aktual"])
        .groupby(["target_date", "model"], as_index=False)["error"]
        .mean()
    )
    error["Seri"] = error["model"].map(model_label)
    error = error[error["Seri"].isin(chosen_labels)]

    persistence_error = (
        persistence.assign(error=lambda frame: frame["persistence"] - frame["aktual"])
        .groupby("target_date", as_index=False)["error"]
        .mean()
        .assign(Seri="Persistence")
    )
    error = pd.concat(
        [
            error[["target_date", "Seri", "error"]],
            persistence_error[["target_date", "Seri", "error"]],
        ],
        ignore_index=True,
    )

    st.altair_chart(
        build_error_chart(error, domain_first, domain_last, chosen_labels),
        width="stretch",
    )
    st.caption(error_caption)

    st.dataframe(scores.round(2), width="stretch", hide_index=True)
