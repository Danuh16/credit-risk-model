"""
main.py
-------
FastAPI application exposing a credit risk scoring endpoint.
"""

import os
import logging
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.api.pydantic_models import CustomerFeatures, ScoreResponse
from src.predict import load_model, predict_risk, probability_to_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Assigns a default probability and credit score to a customer based on transaction features.",
    version="0.1.0",
)

MODEL_PATH = os.getenv("MODEL_PATH", "models/credit_risk_model.pkl")
model = None


@app.on_event("startup")
def startup_event():
    global model
    try:
        model = load_model(MODEL_PATH)
        logger.info("Model loaded from %s", MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Model file not found at %s. /score endpoint will be unavailable.", MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score(customer_id: str, features: CustomerFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    feature_df = pd.DataFrame([features.model_dump()])
    result = predict_risk(model, feature_df)

    prob = float(result["risk_probability"].iloc[0])
    label = result["risk_label"].iloc[0]
    credit_score = probability_to_score(prob)

    return ScoreResponse(
        customer_id=customer_id,
        risk_probability=round(prob, 4),
        credit_score=credit_score,
        risk_label="high_risk" if label == 1 else "low_risk",
    )
