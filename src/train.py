"""
train.py
--------
Model training, hyperparameter tuning, and MLflow experiment tracking
for the credit risk model.

Public API
----------
- prepare_data(processed_df)          – split features / target, train/test split
- evaluate_model(pipeline, X, y)      – compute all five evaluation metrics
- train_and_log(X_train, X_test, ...)  – train one model, tune, log to MLflow
- run_experiment(processed_df, ...)    – full experiment: all models + registry
"""

import logging
import os
import tempfile

# Allow legacy file-store tracking (MLflow 3.x deprecated it but it still works)
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

# Each entry: (estimator, param_grid_for_RandomizedSearchCV, n_iter)
MODEL_CATALOGUE = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__solver": ["lbfgs", "liblinear"],
        },
        8,
    ),
    "decision_tree": (
        DecisionTreeClassifier(class_weight="balanced"),
        {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        12,
    ),
    "random_forest": (
        RandomForestClassifier(class_weight="balanced", n_jobs=-1),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, 20, None],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        },
        12,
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(),
        {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__max_depth": [3, 5, 7],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        12,
    ),
}

# Try to add XGBoost / LightGBM if installed
try:
    from xgboost import XGBClassifier

    MODEL_CATALOGUE["xgboost"] = (
        XGBClassifier(
            eval_metric="logloss",
            scale_pos_weight=1,
            n_jobs=-1,
        ),
        {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [3, 5, 7],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
        },
        12,
    )
except ImportError:
    pass

try:
    from lightgbm import LGBMClassifier

    MODEL_CATALOGUE["lightgbm"] = (
        LGBMClassifier(class_weight="balanced", n_jobs=-1, verbose=-1),
        {
            "model__n_estimators": [100, 200, 300],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [-1, 5, 10],
            "model__num_leaves": [31, 63, 127],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        12,
    )
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_data(
    processed_df: pd.DataFrame,
    target_col: str = "is_high_risk",
    drop_cols: list = None,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Split a processed customer-level DataFrame into train / test feature matrices.

    Parameters
    ----------
    processed_df : pd.DataFrame
        Output of :func:`src.data_processing.make_processed_dataset`.
    target_col : str
        Binary target column name.
    drop_cols : list[str], optional
        Extra columns to exclude from features (in addition to ``target_col``
        and ``CustomerId``).
    test_size : float
        Fraction of data held out for testing.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test : DataFrames / Series
    """
    exclude = {target_col, "CustomerId", "RFM_Cluster"}
    if drop_cols:
        exclude.update(drop_cols)

    feature_cols = [c for c in processed_df.columns if c not in exclude]
    X = processed_df[feature_cols].copy()
    y = processed_df[target_col].copy()

    # Impute any residual NaNs with column median
    X = X.fillna(X.median(numeric_only=True))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Compute the five standard classification metrics.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, roc_auc
    """
    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]
    return {
        "accuracy":  accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall":    recall_score(y, y_pred, zero_division=0),
        "f1":        f1_score(y, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y, y_prob),
    }


# ---------------------------------------------------------------------------
# Single-model training + MLflow logging
# ---------------------------------------------------------------------------

def train_and_log(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_name: str,
    experiment_name: str = "credit_risk",
    random_state: int = 42,
    tune: bool = True,
) -> tuple:
    """
    Train one model with optional hyperparameter tuning and log everything
    to a nested MLflow run.

    Parameters
    ----------
    X_train, X_test, y_train, y_test
        Train / test splits from :func:`prepare_data`.
    model_name : str
        Key from :data:`MODEL_CATALOGUE`.
    experiment_name : str
        MLflow experiment name.
    random_state : int
        Reproducibility seed passed to the estimator and search.
    tune : bool
        If True, run :class:`~sklearn.model_selection.RandomizedSearchCV`.

    Returns
    -------
    (fitted_pipeline, metrics_dict, mlflow_run_id)
    """
    if model_name not in MODEL_CATALOGUE:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(MODEL_CATALOGUE)}"
        )

    estimator, param_grid, n_iter = MODEL_CATALOGUE[model_name]

    # Inject random_state where the estimator accepts it
    try:
        estimator.set_params(random_state=random_state)
    except ValueError:
        pass

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id

        # ── Hyperparameter tuning ─────────────────────────────────────────
        if tune and param_grid:
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=5,
                scoring="roc_auc",
                random_state=random_state,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            pipeline = search.best_estimator_
            best_params = search.best_params_
            mlflow.log_param("tuning", "RandomizedSearchCV")
            mlflow.log_param("cv_folds", 5)
            mlflow.log_metric("cv_best_roc_auc", search.best_score_)
        else:
            pipeline.fit(X_train, y_train)
            best_params = {}

        # Log all (best) model hyper-params
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        for k, v in best_params.items():
            mlflow.log_param(k.replace("model__", ""), v)

        # ── Evaluation ────────────────────────────────────────────────────
        train_metrics = evaluate_model(pipeline, X_train, y_train)
        test_metrics = evaluate_model(pipeline, X_test, y_test)

        for metric, value in train_metrics.items():
            mlflow.log_metric(f"train_{metric}", value)
        for metric, value in test_metrics.items():
            mlflow.log_metric(f"test_{metric}", value)

        # ── Artifact: feature importance (tree models) ────────────────────
        _log_feature_importance(pipeline, X_train.columns.tolist())

        # ── Log the fitted pipeline ───────────────────────────────────────
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            registered_model_name=None,   # registration handled by run_experiment
        )

        logger.info(
            "[%s] test_roc_auc=%.4f  test_f1=%.4f  test_accuracy=%.4f",
            model_name,
            test_metrics["roc_auc"],
            test_metrics["f1"],
            test_metrics["accuracy"],
        )

    return pipeline, test_metrics, run_id


def _log_feature_importance(pipeline: Pipeline, feature_names: list):
    """Save a feature-importance CSV as an MLflow artifact (tree models only)."""
    model_step = pipeline.named_steps.get("model")
    importance_attr = None
    if hasattr(model_step, "feature_importances_"):
        importance_attr = model_step.feature_importances_
    elif hasattr(model_step, "coef_"):
        importance_attr = np.abs(model_step.coef_[0])

    if importance_attr is not None:
        fi_df = pd.DataFrame(
            {"feature": feature_names, "importance": importance_attr}
        ).sort_values("importance", ascending=False)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as tmp:
            fi_df.to_csv(tmp.name, index=False)
            mlflow.log_artifact(tmp.name, artifact_path="feature_importance")
        os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# Full experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    processed_df: pd.DataFrame,
    experiment_name: str = "credit_risk",
    models: list = None,
    test_size: float = 0.2,
    random_state: int = 42,
    tune: bool = True,
    register_best: bool = True,
    registered_model_name: str = "credit_risk_best_model",
) -> dict:
    """
    Run the full training experiment across all selected models, log every run
    to MLflow, then register the best model in the Model Registry.

    Parameters
    ----------
    processed_df : pd.DataFrame
        Customer-level processed dataset (output of
        :func:`src.data_processing.make_processed_dataset`).
    experiment_name : str
        MLflow experiment name.
    models : list[str], optional
        Subset of :data:`MODEL_CATALOGUE` keys to train. Defaults to all.
    test_size : float
        Held-out fraction.
    random_state : int
        Global reproducibility seed.
    tune : bool
        Whether to run ``RandomizedSearchCV`` for every model.
    register_best : bool
        If True, register the best model by ``test_roc_auc`` in the Registry.
    registered_model_name : str
        Name under which the best model is registered.

    Returns
    -------
    dict mapping model_name → {pipeline, metrics, run_id}
    """
    if models is None:
        models = list(MODEL_CATALOGUE.keys())

    X_train, X_test, y_train, y_test = prepare_data(
        processed_df, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Data split — train: %d  test: %d  positive rate: %.2f%%",
        len(X_train), len(X_test),
        100 * y_train.mean(),
    )

    results = {}
    for model_name in models:
        logger.info("Training %s ...", model_name)
        try:
            pipeline, metrics, run_id = train_and_log(
                X_train, X_test, y_train, y_test,
                model_name=model_name,
                experiment_name=experiment_name,
                random_state=random_state,
                tune=tune,
            )
            results[model_name] = {
                "pipeline": pipeline,
                "metrics": metrics,
                "run_id": run_id,
            }
        except Exception as exc:
            logger.error("Failed to train %s: %s", model_name, exc)

    if not results:
        raise RuntimeError("All model trainings failed.")

    # ── Register best model by test ROC-AUC ──────────────────────────────
    best_name = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    best = results[best_name]
    logger.info(
        "Best model: %s (test_roc_auc=%.4f)", best_name, best["metrics"]["roc_auc"]
    )

    if register_best:
        model_uri = f"runs:/{best['run_id']}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
        logger.info(
            "Registered '%s' version %s in the MLflow Model Registry.",
            registered_model_name, mv.version,
        )

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    # Make sure src/ is importable when run from the repo root
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_processing import load_data, make_processed_dataset  # noqa: E402

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Train credit-risk models and track with MLflow."
    )
    parser.add_argument(
        "--input", default="data/raw/data.csv",
        help="Raw transaction CSV (default: data/raw/data.csv)",
    )
    parser.add_argument(
        "--processed", default=None,
        help="Pre-built processed CSV; skips feature engineering if provided",
    )
    parser.add_argument(
        "--experiment", default="credit_risk",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help=f"Models to train (default: all). Choices: {list(MODEL_CATALOGUE)}",
    )
    parser.add_argument(
        "--no-tune", action="store_true",
        help="Skip hyperparameter tuning (faster, for quick checks)",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2,
        help="Fraction held out for testing (default: 0.2)",
    )
    parser.add_argument(
        "--random-state", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--tracking-uri", default=None,
        help="MLflow tracking URI (default: local ./mlruns)",
    )
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)

    if args.processed and os.path.exists(args.processed):
        print(f"Loading pre-built processed dataset from {args.processed}")
        df = pd.read_csv(args.processed)
    else:
        print(f"Building processed dataset from {args.input} ...")
        raw = load_data(args.input)
        df = make_processed_dataset(raw, random_state=args.random_state)

    print(f"Dataset: {len(df)} customers, {df['is_high_risk'].mean()*100:.1f}% high-risk")

    results = run_experiment(
        df,
        experiment_name=args.experiment,
        models=args.models,
        test_size=args.test_size,
        random_state=args.random_state,
        tune=not args.no_tune,
    )

    print("\n── Results ──────────────────────────────────────────")
    for name, r in results.items():
        m = r["metrics"]
        print(
            f"  {name:<22}  AUC={m['roc_auc']:.4f}  "
            f"F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}"
        )
    best = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    print(f"\nBest model: {best}")
