"""
test_data_processing.py
-----------------------
Unit tests for the feature engineering and RFM pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_processing import compute_rfm, assign_rfm_labels, build_features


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
