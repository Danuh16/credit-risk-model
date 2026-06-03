"""
main.py
-------
FastAPI application exposing a credit risk scoring endpoint.

Model loading strategy (in priority order):
  1. MLflow model registry  (when MLFLOW_TRACKING_URI + REGISTERED_MODEL_NAME are set)
  2. Local .pkl file        (MODEL_PATH env var, falls back to models/credit_risk_model.pkl)
"""

import os
import logging
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.api.pydantic_models import CustomerFeatures, PredictResponse
from src.predict import load_model, predict_risk, probability_to_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Assigns a default probability and credit score to a customer based on transaction features.",
    version="1.0.0",
)

# ── Environment configuration ─────────────────────────────────────────────────
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "credit_risk_best_model")
MODEL_STAGE = os.getenv("MODEL_STAGE", "latest")
MODEL_PATH = os.getenv("MODEL_PATH", "models/credit_risk_model.pkl")

model = None


def _load_from_registry() -> object:
    """Load the latest registered model from MLflow model registry."""
    import mlflow.pyfunc  # imported lazily to keep startup fast when not using MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{MODEL_STAGE}"
    logger.info("Loading model from MLflow registry: %s", model_uri)
    return mlflow.pyfunc.load_model(model_uri)


@app.on_event("startup")
def startup_event():
    global model
    if MLFLOW_TRACKING_URI:
        try:
            model = _load_from_registry()
            logger.info("Model loaded from MLflow registry (%s/%s)", REGISTERED_MODEL_NAME, MODEL_STAGE)
            return
        except Exception as exc:
            logger.warning("MLflow registry load failed (%s). Falling back to local file.", exc)

    try:
        model = load_model(MODEL_PATH)
        logger.info("Model loaded from local file: %s", MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Model file not found at %s. /predict endpoint will return 503.", MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(customer_id: str, features: CustomerFeatures):
    """Return the default probability and credit score for a single customer."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    feature_df = pd.DataFrame([features.model_dump()])

    # Support both sklearn Pipeline objects and MLflow pyfunc wrappers
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(feature_df)[:, 1][0])
    else:
        # MLflow pyfunc — expect the underlying model to have been logged with predict_proba
        result = predict_risk(model, feature_df)
        prob = float(result["risk_probability"].iloc[0])

    credit_score = probability_to_score(prob)

    return PredictResponse(
        customer_id=customer_id,
        risk_probability=round(prob, 4),
        credit_score=credit_score,
        risk_label="high_risk" if prob >= 0.5 else "low_risk",
    )


# Keep the old /score endpoint as a deprecated alias so existing clients don't break
@app.post("/score", response_model=PredictResponse, deprecated=True)
def score(customer_id: str, features: CustomerFeatures):
    """Deprecated — use /predict instead."""
    return predict(customer_id, features)
