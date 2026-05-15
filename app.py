"""
NYC Taxi Fare Prediction — FastAPI Inference Server
====================================================
MLOps Maturity Level 2: Versioned model serving with health checks,
input validation, prediction logging, and drift trigger endpoint.
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, validator

log = logging.getLogger("uvicorn.error")

# ─────────────────────────────────────────────
# App Init
# ─────────────────────────────────────────────
app = FastAPI(
    title="NYC Taxi Fare Predictor",
    description="MLOps Level 2 — Real-time inference with drift monitoring",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files & frontend
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ─────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────
MODEL_PATH    = "model.pkl"
METADATA_PATH = "model_metadata.json"
LOG_PATH      = "data/prediction_log.jsonl"

pipeline = None
metadata = {}

def load_model():
    global pipeline, metadata
    if not os.path.exists(MODEL_PATH):
        log.warning("Model not found — run train_pipeline.py first")
        return False
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    if os.path.exists(METADATA_PATH):
        with open(METADATA_PATH) as f:
            metadata = json.load(f)
    log.info(f"✅ Model loaded | metrics: {metadata.get('metrics', {})}")
    return True

@app.on_event("startup")
async def startup():
    load_model()

# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────
class TripInput(BaseModel):
    pickup_hour:       int   = Field(..., ge=0, le=23,   description="Hour of pickup (0-23)")
    pickup_dow:        int   = Field(..., ge=0, le=6,    description="Day of week (0=Mon, 6=Sun)")
    trip_distance:     float = Field(..., gt=0, le=50,   description="Trip distance in miles")
    passenger_count:   int   = Field(..., ge=1, le=6,    description="Number of passengers")
    pickup_latitude:   float = Field(..., description="Pickup latitude")
    pickup_longitude:  float = Field(..., description="Pickup longitude")
    dropoff_latitude:  float = Field(..., description="Dropoff latitude")
    dropoff_longitude: float = Field(..., description="Dropoff longitude")

    class Config:
        schema_extra = {
            "example": {
                "pickup_hour": 8,
                "pickup_dow": 1,
                "trip_distance": 3.5,
                "passenger_count": 2,
                "pickup_latitude": 40.7580,
                "pickup_longitude": -73.9855,
                "dropoff_latitude": 40.6892,
                "dropoff_longitude": -74.0445,
            }
        }


class PredictionResponse(BaseModel):
    predicted_fare:  float
    confidence_low:  float
    confidence_high: float
    features_used:   dict
    model_version:   str
    predicted_at:    str


# ─────────────────────────────────────────────
# Feature Engineering (mirrors train_pipeline.py)
# ─────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def build_features(inp: TripInput) -> pd.DataFrame:
    hav = haversine(inp.pickup_latitude,  inp.pickup_longitude,
                    inp.dropoff_latitude, inp.dropoff_longitude)
    features = {
        "trip_distance":    inp.trip_distance,
        "haversine_dist":   hav,
        "passenger_count":  inp.passenger_count,
        "pickup_hour":      inp.pickup_hour,
        "pickup_dow":       inp.pickup_dow,
        "is_rush_hour":     int((7 <= inp.pickup_hour <= 9) or (17 <= inp.pickup_hour <= 20)),
        "is_weekend":       int(inp.pickup_dow >= 5),
        "is_night":         int(inp.pickup_hour >= 22 or inp.pickup_hour <= 5),
        "hour_sin":         np.sin(2 * np.pi * inp.pickup_hour / 24),
        "hour_cos":         np.cos(2 * np.pi * inp.pickup_hour / 24),
    }
    return pd.DataFrame([features])

# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse("templates/index.html") if os.path.exists("templates/index.html") else {"status": "running"}

@app.get("/health")
async def health():
    return {
        "status":       "healthy" if pipeline else "model_not_loaded",
        "model_loaded": pipeline is not None,
        "model_metrics": metadata.get("metrics", {}),
        "trained_at":    metadata.get("trained_at", "unknown"),
        "timestamp":     datetime.now().isoformat(),
    }

@app.get("/model/info")
async def model_info():
    if not metadata:
        raise HTTPException(status_code=503, detail="Model metadata unavailable")
    return metadata

@app.post("/predict", response_model=PredictionResponse)
async def predict(trip: TripInput):
    if pipeline is None:
        if not load_model():
            raise HTTPException(status_code=503, detail="Model not loaded. Run train_pipeline.py first.")

    X = build_features(trip)
    pred = float(pipeline.predict(X)[0])

    # Simple prediction interval (±15% or ±$2 min)
    margin = max(pred * 0.15, 2.0)

    response = PredictionResponse(
        predicted_fare=round(pred, 2),
        confidence_low=round(pred - margin, 2),
        confidence_high=round(pred + margin, 2),
        features_used=X.iloc[0].to_dict(),
        model_version=metadata.get("run_id", "unknown")[:8],
        predicted_at=datetime.now().isoformat(),
    )

    # Log prediction for drift detection
    log_entry = {**trip.dict(), **response.dict(), "logged_at": datetime.now().isoformat()}
    os.makedirs("data", exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return response

@app.get("/predictions/recent")
async def recent_predictions(limit: int = 20):
    if not os.path.exists(LOG_PATH):
        return {"predictions": [], "count": 0}
    with open(LOG_PATH) as f:
        lines = f.readlines()
    recent = [json.loads(l) for l in lines[-limit:]]
    return {"predictions": recent[::-1], "count": len(lines)}

@app.post("/drift/check")
async def run_drift_check():
    """Trigger drift detection — returns report summary."""
    try:
        import subprocess
        result = subprocess.run(
            ["python", "drift_detection.py"],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode == 0:
            report_path = "reports/drift_report.json"
            if os.path.exists(report_path):
                with open(report_path) as f:
                    return json.load(f)
        return {"status": "error", "detail": result.stderr[:500]}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

@app.get("/drift/report")
async def get_drift_report():
    path = "reports/drift_report.json"
    if not os.path.exists(path):
        return {"status": "no_report", "message": "Run /drift/check first"}
    with open(path) as f:
        return json.load(f)

# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
