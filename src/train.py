"""
train.py
--------
Model training, hyperparameter tuning, and MLflow experiment tracking.
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


def train_model(X: pd.DataFrame, y: pd.Series, model_type: str = "logistic", random_state: int = 42):
    """
    Train a credit risk classification model with MLflow tracking.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target (1 = high risk, 0 = low risk).
    model_type : str
        'logistic' for Logistic Regression or 'gbm' for Gradient Boosting.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    fitted pipeline
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    if model_type == "logistic":
        estimator = LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")
    elif model_type == "gbm":
        estimator = GradientBoostingClassifier(n_estimators=200, random_state=random_state)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])

    with mlflow.start_run(run_name=model_type):
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_size", len(X_train))

        pipeline.fit(X_train, y_train)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")

        mlflow.log_metric("test_roc_auc", auc)
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())

        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        logger.info("Model: %s | Test AUC: %.4f | CV AUC: %.4f ± %.4f",
                    model_type, auc, cv_scores.mean(), cv_scores.std())

    return pipeline
