"""Load and run the experiment 6 (`dedup` arm) models.

Model files are expected in models/ as dedup_<name>.pkl, saved by the
experiment 6 notebook with script/model_utils.save_model. Any subset works;
`avg` is the mean of the models that are present.
"""

from __future__ import annotations

import io
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import features

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
META_PATH = BASE_DIR / "data" / "e6_dedup_meta.json"

MODEL_NAMES = ("ridge", "rf", "xgb", "xrfm")


class XRFMWrapperFM:
    """Inference-only copy of the wrapper class used in experiment 6.

    The notebooks define this class in `__main__`, so unpickling needs a local
    stand-in with the same attribute names.
    """

    def predict(self, X):
        import torch

        values = np.asarray(X, dtype=np.float64)
        if getattr(self, "scaler_", None) is not None:
            values = self.scaler_.transform(values)

        tensor = torch.as_tensor(values.astype(np.float32, copy=False), dtype=torch.float32)
        predictions = self.model_.predict(tensor)

        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        return np.ravel(predictions) if self._y_ndim == 1 else np.asarray(predictions)


# The notebooks define XRFMWrapperFM in __main__, so their pickles point there.
setattr(sys.modules["__main__"], "XRFMWrapperFM", XRFMWrapperFM)


@lru_cache(maxsize=1)
def load_meta():
    return json.loads(META_PATH.read_text())


@lru_cache(maxsize=1)
def load_models():
    models = {}

    for name in MODEL_NAMES:
        path = MODELS_DIR / f"dedup_{name}.pkl"
        if path.exists():
            models[name] = _load_model(name, path)

    return models


def _load_model(name, path):
    """Load one artifact, mapping xRFM tensors from the training GPU to CPU."""
    if name != "xrfm":
        return joblib.load(path)

    import torch

    # Torch restores pickled storages through this helper, which never passes
    # map_location, so a GPU-trained artifact fails on a CPU-only machine.
    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda data: torch.load(
        io.BytesIO(data), map_location="cpu", weights_only=False
    )
    try:
        model = joblib.load(path)
    finally:
        torch.storage._load_from_bytes = original

    # Move the internal tensors and switch xRFM.device to CPU as well.
    model.model_.to("cpu")
    return model


def nearest_city(latitude, longitude, meta):
    """Return the training city whose center is closest to the given point."""
    distances = {
        city: (point["latitude"] - latitude) ** 2 + (point["longitude"] - longitude) ** 2
        for city, point in meta["city_centers"].items()
    }
    return min(distances, key=distances.get)


def predict_all(history, latitude, longitude, city_scale):
    """Return next-day PM2.5 predictions (µg/m³) for every loaded model."""
    meta = load_meta()
    models = load_models()

    history = history.sort_values("date").reset_index(drop=True)
    row = features.build_features(history, latitude, longitude, city_scale)
    values = row[meta["features"]].to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError("Feature row contains NaN/inf; check the 15-day history.")

    anchor = float(history[features.TARGET_COL].iloc[-1])

    predictions = {}
    for name, model in models.items():
        scaled = float(np.ravel(model.predict(values))[0])
        predictions[name] = scaled * meta["target_std"] + meta["target_mean"] + anchor

    if predictions:
        predictions["avg"] = float(np.mean(list(predictions.values())))

    return {"predictions": predictions, "persistence": anchor}


def predict_windows(history, latitude, longitude, city_scale):
    """Return next-day predictions for every 15-day window in `history`.

    One row per window, with `origin_date`, `target_date`, `persistence`, and
    one column per loaded model plus `avg`. Models are called once on the whole
    feature matrix, so scoring 31 cities does not pay per-window overhead.
    """
    meta = load_meta()
    models = load_models()

    history = history.sort_values("date").reset_index(drop=True)
    if len(history) < features.HISTORY_DAYS or not models:
        return pd.DataFrame()

    windows = [
        history.iloc[start : start + features.HISTORY_DAYS]
        for start in range(len(history) - features.HISTORY_DAYS + 1)
    ]
    rows = [
        features.build_features(window, latitude, longitude, city_scale)
        for window in windows
    ]
    matrix = pd.concat(rows, ignore_index=True)[meta["features"]].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix contains NaN/inf; check the history.")

    anchors = np.array(
        [float(window[features.TARGET_COL].iloc[-1]) for window in windows]
    )
    origins = [window["date"].iloc[-1] for window in windows]

    frame = pd.DataFrame(
        {
            "origin_date": origins,
            "target_date": [
                pd.Timestamp(origin) + pd.Timedelta(days=1) for origin in origins
            ],
            "persistence": anchors,
        }
    )

    for name, model in models.items():
        scaled = np.ravel(model.predict(matrix))
        frame[name] = scaled * meta["target_std"] + meta["target_mean"] + anchors

    model_names = [name for name in MODEL_NAMES if name in models]
    frame["avg"] = frame[model_names].mean(axis=1)

    return frame
