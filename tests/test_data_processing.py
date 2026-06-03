"""
test_data_processing.py
-----------------------
Unit tests for the feature engineering and RFM pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_processing import (
    compute_rfm,
    assign_rfm_labels,
    build_features,
    make_processed_dataset,
    TimeFeatureExtractor,
    CustomerAggregator,
    WoEEncoder,
    NumericalImputer,
    NumericalScaler,
    build_pipeline,
)


@pytest.fixture
def sample_transactions():
    """Minimal transaction DataFrame for testing."""
    return pd.DataFrame({
        "TransactionId": [f"T{i}" for i in range(10)],
        "CustomerId": ["C1", "C1", "C1", "C2", "C2", "C3", "C3", "C3", "C3", "C4"],
        "TransactionStartTime": pd.to_datetime([
            "2018-11-01", "2018-11-05", "2018-12-01",
            "2018-11-20", "2018-11-21",
            "2018-11-01", "2018-11-02", "2018-11-03", "2018-11-04",
            "2018-09-01",
        ]),
        "Amount": [1000, 2000, 500, 300, 150, 200, 200, 200, 200, 50],
        "Value": [1000, 2000, 500, 300, 150, 200, 200, 200, 200, 50],
        "ProductId": ["P1", "P2", "P1", "P3", "P3", "P1", "P1", "P1", "P1", "P4"],
        "ProductCategory": ["airtime"] * 10,
        "ChannelId": ["ChannelId_3"] * 10,
        "FraudResult": [0] * 10,
    })


def test_compute_rfm_shape(sample_transactions):
    rfm = compute_rfm(sample_transactions)
    assert rfm.shape[0] == 4, "Should have one row per unique customer"
    assert set(rfm.columns) >= {"CustomerId", "Recency", "Frequency", "Monetary"}


def test_compute_rfm_frequency(sample_transactions):
    rfm = compute_rfm(sample_transactions)
    c1_freq = rfm.loc[rfm["CustomerId"] == "C1", "Frequency"].values[0]
    assert c1_freq == 3


def test_compute_rfm_recency_ordering(sample_transactions):
    """C4 (oldest transaction) should have the highest recency (most days ago)."""
    rfm = compute_rfm(sample_transactions)
    c4_recency = rfm.loc[rfm["CustomerId"] == "C4", "Recency"].values[0]
    c1_recency = rfm.loc[rfm["CustomerId"] == "C1", "Recency"].values[0]
    assert c4_recency > c1_recency


def test_assign_rfm_labels_columns(sample_transactions):
    rfm = compute_rfm(sample_transactions)
    rfm_labeled = assign_rfm_labels(rfm, n_clusters=2)
    assert "is_high_risk" in rfm_labeled.columns
    assert rfm_labeled["is_high_risk"].isin([0, 1]).all()


def test_build_features_shape(sample_transactions):
    features = build_features(sample_transactions)
    assert features.shape[0] == 4
    assert "total_transactions" in features.columns
    assert "tenure_days" in features.columns


def test_build_features_no_nulls_except_std(sample_transactions):
    """std_amount can be NaN for single-transaction customers."""
    features = build_features(sample_transactions)
    cols_no_null = [c for c in features.columns if c != "std_amount"]
    assert features[cols_no_null].isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# TimeFeatureExtractor
# ---------------------------------------------------------------------------

def test_time_feature_extractor_adds_columns(sample_transactions):
    extractor = TimeFeatureExtractor()
    out = extractor.fit_transform(sample_transactions)
    for col in ("txn_hour", "txn_day", "txn_month", "txn_year"):
        assert col in out.columns, f"Missing column: {col}"


def test_time_feature_extractor_values(sample_transactions):
    extractor = TimeFeatureExtractor()
    out = extractor.fit_transform(sample_transactions)
    # All timestamps in sample_transactions are midnight → hour should be 0
    assert (out["txn_hour"] == 0).all()
    assert out["txn_year"].iloc[0] == 2018


# ---------------------------------------------------------------------------
# CustomerAggregator
# ---------------------------------------------------------------------------

def test_customer_aggregator_one_row_per_customer(sample_transactions):
    agg = CustomerAggregator(n_clusters=2).fit_transform(sample_transactions)
    assert agg.shape[0] == 4  # 4 unique customers in the fixture
    assert "CustomerId" in agg.columns


def test_customer_aggregator_expected_columns(sample_transactions):
    agg = CustomerAggregator(n_clusters=2).fit_transform(sample_transactions)
    expected = {
        "transaction_count", "total_amount", "avg_amount", "std_amount",
        "avg_txn_hour", "avg_txn_day", "avg_txn_month", "avg_txn_year",
        "main_category", "main_channel",
        "Recency", "Frequency", "Monetary", "is_high_risk",
    }
    assert expected.issubset(set(agg.columns))


def test_customer_aggregator_is_high_risk_binary(sample_transactions):
    agg = CustomerAggregator(n_clusters=2).fit_transform(sample_transactions)
    assert agg["is_high_risk"].isin([0, 1]).all()


# ---------------------------------------------------------------------------
# WoEEncoder
# ---------------------------------------------------------------------------

@pytest.fixture
def customer_df():
    """Customer-level DataFrame with a categorical column and a binary target."""
    return pd.DataFrame({
        "CustomerId": [f"C{i}" for i in range(20)],
        "main_category": ["airtime"] * 10 + ["data_bundles"] * 10,
        "is_high_risk": [1] * 5 + [0] * 5 + [0] * 8 + [1] * 2,
    })


def test_woe_encoder_adds_woe_column(customer_df):
    enc = WoEEncoder(cols=["main_category"]).fit(customer_df)
    out = enc.transform(customer_df)
    assert "main_category_woe" in out.columns
    assert "main_category" not in out.columns


def test_woe_encoder_iv_scores_populated(customer_df):
    enc = WoEEncoder(cols=["main_category"]).fit(customer_df)
    assert "main_category" in enc.iv_scores_
    assert isinstance(enc.iv_scores_["main_category"], float)


def test_woe_encoder_unknown_category_maps_to_zero(customer_df):
    enc = WoEEncoder(cols=["main_category"]).fit(customer_df)
    unseen = customer_df.copy()
    unseen.loc[0, "main_category"] = "movies"  # category not seen during fit
    out = enc.transform(unseen)
    assert out.loc[0, "main_category_woe"] == 0.0


# ---------------------------------------------------------------------------
# NumericalImputer
# ---------------------------------------------------------------------------

def test_numerical_imputer_fills_nulls():
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0],
        "b": [np.nan, 2.0, 4.0],
    })
    imputer = NumericalImputer().fit(df)
    out = imputer.transform(df)
    assert out.isnull().sum().sum() == 0


def test_numerical_imputer_uses_median():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    imputer = NumericalImputer().fit(df)
    out = imputer.transform(df)
    # median of [1, 2, 3] = 2.0
    assert out["x"].iloc[-1] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# NumericalScaler
# ---------------------------------------------------------------------------

def test_numerical_scaler_standard_mean_zero():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    scaler = NumericalScaler(method="standard").fit(df)
    out = scaler.transform(df)
    assert abs(out["x"].mean()) < 1e-10


def test_numerical_scaler_minmax_range():
    df = pd.DataFrame({"x": [0.0, 5.0, 10.0]})
    scaler = NumericalScaler(method="minmax").fit(df)
    out = scaler.transform(df)
    assert out["x"].min() == pytest.approx(0.0)
    assert out["x"].max() == pytest.approx(1.0)


def test_numerical_scaler_exclude_cols():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "fraud_count": [0.0, 1.0, 0.0]})
    scaler = NumericalScaler(exclude_cols=["fraud_count"]).fit(df)
    out = scaler.transform(df)
    # fraud_count should remain unchanged
    pd.testing.assert_series_equal(out["fraud_count"], df["fraud_count"])


# ---------------------------------------------------------------------------
# Full build_pipeline integration
# ---------------------------------------------------------------------------

def test_build_pipeline_returns_all_numeric(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0)
    out = pipeline.fit_transform(sample_transactions)
    assert all(np.issubdtype(dt, np.number) for dt in out.dtypes)


def test_build_pipeline_no_nulls(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0)
    out = pipeline.fit_transform(sample_transactions)
    assert out.isnull().sum().sum() == 0


def test_build_pipeline_drops_target_and_id(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0)
    out = pipeline.fit_transform(sample_transactions)
    assert "is_high_risk" not in out.columns
    assert "CustomerId" not in out.columns


def test_build_pipeline_one_row_per_customer(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0)
    out = pipeline.fit_transform(sample_transactions)
    n_customers = sample_transactions["CustomerId"].nunique()
    assert out.shape[0] == n_customers


def test_build_pipeline_woe_columns_present(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0)
    out = pipeline.fit_transform(sample_transactions)
    assert "main_category_woe" in out.columns
    assert "main_channel_woe" in out.columns


def test_build_pipeline_minmax_scale(sample_transactions):
    pipeline = build_pipeline(n_clusters=2, random_state=0, scale_method="minmax")
    out = pipeline.fit_transform(sample_transactions)
    # After min-max scaling all values should be in [0, 1] except WoE cols
    numeric_non_woe = [c for c in out.columns if not c.endswith("_woe")]
    assert out[numeric_non_woe].min().min() >= -1e-9
    assert out[numeric_non_woe].max().max() <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# make_processed_dataset  (Task 4)
# ---------------------------------------------------------------------------

def test_make_processed_dataset_one_row_per_customer(sample_transactions):
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    n_customers = sample_transactions["CustomerId"].nunique()
    assert processed.shape[0] == n_customers


def test_make_processed_dataset_has_is_high_risk(sample_transactions):
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    assert "is_high_risk" in processed.columns
    assert processed["is_high_risk"].isin([0, 1]).all()


def test_make_processed_dataset_has_rfm_columns(sample_transactions):
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    for col in ("Recency", "Frequency", "Monetary", "RFM_Cluster"):
        assert col in processed.columns, f"Missing column: {col}"


def test_make_processed_dataset_has_behavioural_features(sample_transactions):
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    for col in ("total_transactions", "total_amount", "avg_amount",
                "std_amount", "tenure_days"):
        assert col in processed.columns, f"Missing column: {col}"


def test_make_processed_dataset_no_missing_in_key_cols(sample_transactions):
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    key_cols = ["is_high_risk", "Recency", "Frequency", "Monetary",
                "total_transactions", "total_amount"]
    assert processed[key_cols].isnull().sum().sum() == 0


def test_make_processed_dataset_reproducible(sample_transactions):
    """Same random_state must produce identical is_high_risk assignments."""
    p1 = make_processed_dataset(sample_transactions, n_clusters=2, random_state=7)
    p2 = make_processed_dataset(sample_transactions, n_clusters=2, random_state=7)
    pd.testing.assert_series_equal(
        p1.set_index("CustomerId")["is_high_risk"],
        p2.set_index("CustomerId")["is_high_risk"],
    )


def test_make_processed_dataset_saves_csv(sample_transactions, tmp_path):
    output = str(tmp_path / "processed" / "out.csv")
    processed = make_processed_dataset(
        sample_transactions, n_clusters=2, output_path=output
    )
    import os
    assert os.path.exists(output)
    loaded = pd.read_csv(output)
    assert loaded.shape == processed.shape
    assert "is_high_risk" in loaded.columns


def test_make_processed_dataset_high_risk_not_all_same(sample_transactions):
    """Both classes should be present when there are enough distinct customers."""
    processed = make_processed_dataset(sample_transactions, n_clusters=2)
    assert processed["is_high_risk"].nunique() == 2, (
        "Expected both 0 and 1 labels to be assigned"
    )


# ---------------------------------------------------------------------------
# train.py helpers  (Task 5)
# ---------------------------------------------------------------------------

import mlflow  # noqa: E402
from src.train import (  # noqa: E402
    prepare_data,
    evaluate_model,
    train_and_log,
    run_experiment,
    MODEL_CATALOGUE,
)


@pytest.fixture
def large_transactions():
    """Synthetic transaction dataset large enough for stratified train/test splits."""
    rng = np.random.default_rng(0)
    N, n_cust = 600, 60
    return pd.DataFrame({
        "TransactionId":        [f"T{i}" for i in range(N)],
        "CustomerId":           [f"C{rng.integers(1, n_cust)}" for _ in range(N)],
        "TransactionStartTime": pd.date_range("2018-11-01", periods=N, freq="2h"),
        "Amount":               rng.lognormal(5.5, 1.5, N).round(2),
        "Value":                rng.lognormal(5.5, 1.5, N).round(2),
        "ProductId":            [f"P{rng.integers(1, 10)}" for _ in range(N)],
        "ProductCategory":      rng.choice(["airtime", "data_bundles", "utility_bill", "movies"], N),
        "ChannelId":            rng.choice(["ChannelId_1", "ChannelId_2", "ChannelId_3"], N),
        "FraudResult":          (rng.random(N) < 0.015).astype(int),
    })


@pytest.fixture
def processed_df(large_transactions):
    """Customer-level processed DataFrame with is_high_risk target."""
    return make_processed_dataset(large_transactions, n_clusters=3)


# ── prepare_data ─────────────────────────────────────────────────────────────

def test_prepare_data_shapes(processed_df):
    X_train, X_test, y_train, y_test = prepare_data(processed_df, test_size=0.25)
    total = len(processed_df)
    assert len(X_train) + len(X_test) == total
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_prepare_data_no_target_in_features(processed_df):
    X_train, X_test, y_train, y_test = prepare_data(processed_df)
    assert "is_high_risk" not in X_train.columns
    assert "is_high_risk" not in X_test.columns


def test_prepare_data_no_customer_id_in_features(processed_df):
    X_train, X_test, _, _ = prepare_data(processed_df)
    assert "CustomerId" not in X_train.columns


def test_prepare_data_target_is_binary(processed_df):
    _, _, y_train, y_test = prepare_data(processed_df)
    assert set(y_train.unique()).issubset({0, 1})
    assert set(y_test.unique()).issubset({0, 1})


def test_prepare_data_no_nulls_in_features(processed_df):
    X_train, X_test, _, _ = prepare_data(processed_df)
    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0


def test_prepare_data_reproducible(processed_df):
    X1, _, y1, _ = prepare_data(processed_df, random_state=0)
    X2, _, y2, _ = prepare_data(processed_df, random_state=0)
    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)


# ── evaluate_model ────────────────────────────────────────────────────────────

def test_evaluate_model_returns_five_metrics(processed_df):
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = prepare_data(processed_df)
    dummy = Pipeline([
        ("scaler", StandardScaler()),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    dummy.fit(X_train, y_train)
    metrics = evaluate_model(dummy, X_test, y_test)
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_evaluate_model_values_in_range(processed_df):
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = prepare_data(processed_df)
    dummy = Pipeline([
        ("scaler", StandardScaler()),
        ("model", DummyClassifier(strategy="stratified", random_state=0)),
    ])
    dummy.fit(X_train, y_train)
    metrics = evaluate_model(dummy, X_test, y_test)
    for name, val in metrics.items():
        assert 0.0 <= val <= 1.0, f"{name}={val} is outside [0, 1]"


# ── train_and_log ─────────────────────────────────────────────────────────────

@pytest.fixture
def train_test_split_fixture(processed_df):
    return prepare_data(processed_df, test_size=0.25, random_state=0)


def _mlflow_uri(tmp_path) -> str:
    """Return a file:// MLflow tracking URI (works on all platforms with MLFLOW_ALLOW_FILE_STORE=true)."""
    from pathlib import Path
    return Path(tmp_path).joinpath("mlruns").as_uri()


def test_train_and_log_returns_three_items(tmp_path, train_test_split_fixture):
    mlflow.set_tracking_uri(_mlflow_uri(tmp_path))
    X_train, X_test, y_train, y_test = train_test_split_fixture
    result = train_and_log(
        X_train, X_test, y_train, y_test,
        model_name="logistic_regression",
        experiment_name="test_exp",
        tune=False,
    )
    pipeline, metrics, run_id = result
    assert pipeline is not None
    assert isinstance(metrics, dict)
    assert isinstance(run_id, str)


def test_train_and_log_metrics_keys(tmp_path, train_test_split_fixture):
    mlflow.set_tracking_uri(_mlflow_uri(tmp_path))
    X_train, X_test, y_train, y_test = train_test_split_fixture
    _, metrics, _ = train_and_log(
        X_train, X_test, y_train, y_test,
        model_name="decision_tree",
        experiment_name="test_exp",
        tune=False,
    )
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}


def test_train_and_log_mlflow_run_logged(tmp_path, train_test_split_fixture):
    tracking_uri = _mlflow_uri(tmp_path)
    mlflow.set_tracking_uri(tracking_uri)
    X_train, X_test, y_train, y_test = train_test_split_fixture
    _, _, run_id = train_and_log(
        X_train, X_test, y_train, y_test,
        model_name="logistic_regression",
        experiment_name="test_exp_check",
        tune=False,
    )
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert "test_roc_auc" in run.data.metrics
    assert "train_roc_auc" in run.data.metrics


def test_train_and_log_invalid_model_raises(tmp_path, train_test_split_fixture):
    mlflow.set_tracking_uri(_mlflow_uri(tmp_path))
    X_train, X_test, y_train, y_test = train_test_split_fixture
    with pytest.raises(ValueError, match="Unknown model"):
        train_and_log(X_train, X_test, y_train, y_test, model_name="does_not_exist")


# ── run_experiment ────────────────────────────────────────────────────────────

def test_run_experiment_returns_results_for_all_models(tmp_path, processed_df):
    mlflow.set_tracking_uri(_mlflow_uri(tmp_path))
    selected = ["logistic_regression", "decision_tree"]
    results = run_experiment(
        processed_df,
        experiment_name="test_full_exp",
        models=selected,
        tune=False,
        register_best=False,
    )
    assert set(results.keys()) == set(selected)
    for name, r in results.items():
        assert "pipeline" in r
        assert "metrics" in r
        assert "run_id" in r


def test_run_experiment_model_catalogue_not_empty():
    assert len(MODEL_CATALOGUE) >= 4, "Expected at least 4 models in the catalogue"
