"""FastAPI service for next-day PM2.5 prediction (experiment 6, dedup arm).

Run with:
    uvicorn api:app --reload --port 8000

Then:
    GET  /health
    POST /predict   {"location": "Surabaya", "latitude": -7.2575, "longitude": 112.7521}
"""

from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import predictor
from database import init_prediction_table, save_predictions
from openmeteo import fetch_air_quality

app = FastAPI(title="PM2.5 Next-Day Prediction", version="1.0.0")

init_prediction_table()


class PredictRequest(BaseModel):
    location: str = "Unknown"
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    timezone: str = "Asia/Jakarta"


@app.get("/health")
def health():
    meta = predictor.load_meta()
    return {
        "status": "ok",
        "experiment": meta["experiment"],
        "arm": meta["arm"],
        "features": len(meta["features"]),
        "models": sorted(predictor.load_models()),
    }


@app.post("/predict")
def predict(request: PredictRequest):
    models = predictor.load_models()
    if not models:
        raise HTTPException(
            status_code=503,
            detail=f"No model files found in {predictor.MODELS_DIR} (expected dedup_<name>.pkl).",
        )

    try:
        history = fetch_air_quality(
            request.location,
            request.latitude,
            request.longitude,
            request.timezone,
        )
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Open-Meteo fetch failed: {error}") from error

    meta = predictor.load_meta()
    city = predictor.nearest_city(request.latitude, request.longitude, meta)

    try:
        result = predictor.predict_all(
            history,
            request.latitude,
            request.longitude,
            meta["city_scale"][city],
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    origin_date = pd.Timestamp(history["date"].iloc[-1])
    target_date = origin_date + pd.Timedelta(days=1)
    persistence = result["persistence"]

    save_predictions(
        request.location,
        request.latitude,
        request.longitude,
        city,
        origin_date.date().isoformat(),
        target_date.date().isoformat(),
        result["predictions"],
        persistence,
    )

    return {
        "location": request.location,
        "matched_city": city,
        "origin_date": origin_date.strftime("%Y-%m-%d"),
        "target_date": target_date.strftime("%Y-%m-%d"),
        "unit": "µg/m³",
        "persistence": persistence,
        "predictions": result["predictions"],
        "delta_vs_persistence": {
            name: value - persistence for name, value in result["predictions"].items()
        },
    }
