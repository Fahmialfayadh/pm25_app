"""Model scoring: MAE/RMSE and skill against the persistence baseline."""

import pandas as pd

from dashboard.constants import MODEL_ORDER, model_label


def score_table(frame, persistence_mae):
    """MAE, RMSE, and skill per model over the rows that have an actual value."""
    rows = []

    for name in MODEL_ORDER:
        group = frame[frame["model"] == name]
        if group.empty:
            continue

        error = group["prediction"] - group["aktual"]
        mae = float(error.abs().mean())

        rows.append(
            {
                "Model": model_label(name),
                "MAE (µg/m³)": mae,
                "RMSE (µg/m³)": float((error**2).mean() ** 0.5),
                "Skill vs persistence (%)": (1 - mae / persistence_mae) * 100
                if persistence_mae
                else float("nan"),
                "Hari": group["target_date"].nunique(),
            }
        )

    return pd.DataFrame(rows)


def display_order():
    """Score-table row order: avg first, then the other models, persistence last."""
    return [
        model_label("avg"),
        *[model_label(name) for name in MODEL_ORDER if name != "avg"],
        "Persistence",
    ]


def scores_with_persistence(evaluated, persistence):
    """Score table plus the persistence baseline row, in display order.

    `persistence` holds one row per scored target (per city for the national
    view, per date for a single city). Returns `(scores, order)`.
    """
    residual = persistence["persistence"] - persistence["aktual"]
    persistence_mae = float(residual.abs().mean())

    scores = pd.concat(
        [
            score_table(evaluated, persistence_mae),
            pd.DataFrame(
                [
                    {
                        "Model": "Persistence",
                        "MAE (µg/m³)": persistence_mae,
                        "RMSE (µg/m³)": float((residual**2).mean() ** 0.5),
                        "Skill vs persistence (%)": 0.0,
                        "Hari": int(persistence["target_date"].nunique()),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    order = display_order()
    scores["_order"] = scores["Model"].map(
        {name: index for index, name in enumerate(order)}
    )
    scores = scores.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    return scores, order
