"""
Stage 5 — Model Serving API

FastAPI application that loads the Production model from the MLflow
Model Registry and exposes REST endpoints for inference.

Endpoints:
  GET  /health          — liveness check
  GET  /model/info      — current production model metadata
  POST /predict         — single cut prediction from sensor features
  POST /predict/batch   — batch prediction from list of feature rows

Run:  uvicorn pipeline.serve:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LABEL_MAP    = {0: "Fresh", 1: "Moderate Wear", 2: "Worn"}
ACTION_MAP   = {
    "Fresh":         "No action required. Tool within acceptable wear limits.",
    "Moderate Wear": "Schedule inspection within next 50 operations.",
    "Worn":          "Replace tool immediately. Risk of out-of-tolerance parts.",
}

app = FastAPI(
    title="CNC Tool Wear Prediction API",
    description=(
        "MLOps-grade REST API for real-time CNC tool wear classification. "
        "Loads champion model from MLflow Model Registry."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model state ───────────────────────────────────────────────────────────────

_model      = None
_model_info = None
_feature_cols = None


def load_model_on_startup():
    global _model, _model_info, _feature_cols
    try:
        from pipeline.evaluate import load_production_model
        _model, _model_info = load_production_model()

        # Load feature column order from latest feature manifest
        feature_store = os.path.join(PROJECT_ROOT, "data", "feature_store")
        manifests = sorted([f for f in os.listdir(feature_store) if f.startswith("manifest_")])
        if manifests:
            with open(os.path.join(feature_store, manifests[-1])) as f:
                manifest = json.load(f)
            _feature_cols = manifest["feature_cols"]

        log.info(f"Loaded Production model v{_model_info.get('version')} "
                 f"({_model_info.get('model_name')}) "
                 f"CV F1: {_model_info.get('cv_f1', 0):.4f}")
    except Exception as e:
        log.warning(f"Could not load production model at startup: {e}")
        log.warning("Start the full pipeline first: python run_pipeline.py")


@app.on_event("startup")
async def startup_event():
    load_model_on_startup()


# ── Request / Response schemas ────────────────────────────────────────────────

class SensorFeatures(BaseModel):
    """
    Pre-extracted feature vector for a single milling cut.
    All features are expected in the same order as the training feature matrix.
    See /model/features for the full ordered list.
    """
    features: List[float] = Field(
        ...,
        description="Ordered feature vector. Use /model/features to get the expected order.",
        min_length=1,
    )
    cut_id: Optional[str] = Field(None, description="Optional cut identifier for traceability")


class BatchFeatures(BaseModel):
    cuts: List[SensorFeatures] = Field(..., description="List of cuts to predict in batch")


class PredictionResponse(BaseModel):
    cut_id:          Optional[str]
    prediction:      str
    prediction_idx:  int
    confidence:      float
    probabilities:   dict
    recommended_action: str
    model_version:   str
    timestamp:       str


class BatchPredictionResponse(BaseModel):
    predictions:     List[PredictionResponse]
    n_cuts:          int
    summary:         dict
    model_version:   str
    timestamp:       str


# ── Prediction logic ──────────────────────────────────────────────────────────

def _predict_single(features: List[float], cut_id: str = None) -> PredictionResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run pipeline first.")

    X = np.array(features).reshape(1, -1)
    try:
        proba    = _model.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        label    = LABEL_MAP[pred_idx]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    return PredictionResponse(
        cut_id           = cut_id,
        prediction       = label,
        prediction_idx   = pred_idx,
        confidence       = round(float(np.max(proba)), 4),
        probabilities    = {LABEL_MAP[i]: round(float(p), 4) for i, p in enumerate(proba)},
        recommended_action = ACTION_MAP[label],
        model_version    = str(_model_info.get("version", "unknown")) if _model_info else "unknown",
        timestamp        = datetime.utcnow().isoformat() + "Z",
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {
        "status":       "healthy",
        "model_loaded": _model is not None,
        "timestamp":    datetime.utcnow().isoformat() + "Z",
    }


@app.get("/model/info", tags=["Model"])
def model_info():
    if _model_info is None:
        raise HTTPException(status_code=503, detail="No model loaded.")
    return _model_info


@app.get("/model/features", tags=["Model"])
def model_features():
    """Returns ordered list of expected feature names for the prediction endpoint."""
    if _feature_cols is None:
        raise HTTPException(status_code=503, detail="Feature manifest not available.")
    return {"feature_cols": _feature_cols, "n_features": len(_feature_cols)}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: SensorFeatures):
    """
    Predict tool wear class for a single milling cut.

    Accepts a pre-extracted feature vector in the order returned by /model/features.
    Returns wear class, confidence, probabilities, and recommended maintenance action.
    """
    return _predict_single(request.features, request.cut_id)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(request: BatchFeatures):
    """
    Predict tool wear class for multiple milling cuts in one request.
    Returns per-cut predictions plus a summary of wear distribution.
    """
    predictions = [
        _predict_single(cut.features, cut.cut_id)
        for cut in request.cuts
    ]
    summary = {}
    for label in LABEL_MAP.values():
        count = sum(1 for p in predictions if p.prediction == label)
        summary[label] = {"count": count, "pct": round(count / len(predictions), 3)}

    return BatchPredictionResponse(
        predictions  = predictions,
        n_cuts       = len(predictions),
        summary      = summary,
        model_version = str(_model_info.get("version", "unknown")) if _model_info else "unknown",
        timestamp    = datetime.utcnow().isoformat() + "Z",
    )


@app.get("/", tags=["System"])
def root():
    return {
        "service":     "CNC Tool Wear Prediction API",
        "version":     "1.0.0",
        "docs":        "/docs",
        "health":      "/health",
        "model_info":  "/model/info",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("pipeline.serve:app", host="0.0.0.0", port=8000, reload=False)
