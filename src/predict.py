"""
predict.py
----------
Inference utilities: load a trained model and score new customer records.
"""

import joblib
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def load_model(model_path: str):
    """Load a serialized sklearn pipeline from disk."""
    return joblib.load(model_path)


def predict_risk(model, features: pd.DataFrame) -> pd.DataFrame:
    """
    Generate risk probability scores for a batch of customer feature records.

    Parameters
    ----------
    model : fitted sklearn pipeline
    features : pd.DataFrame
        Customer-level features (same schema used during training).

    Returns
    -------
    pd.DataFrame with columns: risk_probability, risk_label
    """
    proba = model.predict_proba(features)[:, 1]
    labels = (proba >= 0.5).astype(int)

    return pd.DataFrame({
        "risk_probability": proba,
        "risk_label": labels,
    }, index=features.index)


def probability_to_score(probability: float, pdo: int = 20, base_score: int = 600, base_odds: float = 50.0) -> int:
    """
    Convert a default probability to a credit scorecard score using the
    standard PDO (Points to Double the Odds) scaling.

    Score = base_score - pdo * log2(odds / base_odds)

    Parameters
    ----------
    probability : float
        Predicted default probability (0 < p < 1).
    pdo : int
        Points to double the odds. Typically 20.
    base_score : int
        Score assigned at base_odds. Typically 600.
    base_odds : float
        Base odds (good:bad) at base_score. Typically 50.

    Returns
    -------
    int credit score
    """
    probability = max(1e-6, min(1 - 1e-6, probability))
    odds = (1 - probability) / probability
    score = base_score - pdo * (np.log2(odds) - np.log2(base_odds))
    return int(round(score))
