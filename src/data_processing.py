"""
data_processing.py
------------------
Feature engineering pipeline: RFM computation, WoE encoding,
and scikit-learn transformers for the credit risk model.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw transaction CSV into a DataFrame."""
    df = pd.read_csv(filepath, parse_dates=["TransactionStartTime"])
    return df


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp = None) -> pd.DataFrame:
    """
    Compute Recency, Frequency, and Monetary features per customer.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transaction data with columns: CustomerId, TransactionStartTime, Amount.
    snapshot_date : pd.Timestamp, optional
        Reference date for recency calculation. Defaults to max transaction date + 1 day.

    Returns
    -------
    pd.DataFrame
        One row per customer with columns: CustomerId, Recency, Frequency, Monetary.
    """
    if snapshot_date is None:
        snapshot_date = df["TransactionStartTime"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerId")
        .agg(
            Recency=("TransactionStartTime", lambda x: (snapshot_date - x.max()).days),
            Frequency=("TransactionId", "count"),
            Monetary=("Amount", "sum"),
        )
        .reset_index()
    )
    return rfm


def assign_rfm_labels(rfm: pd.DataFrame, n_clusters: int = 3, random_state: int = 42) -> pd.DataFrame:
    """
    Cluster customers on RFM scores and assign a binary risk label.
    The cluster with the highest Recency (least recent) and lowest Frequency/Monetary
    is labelled 1 (high risk / bad), all others 0 (low risk / good).

    Returns rfm DataFrame with additional columns: RFM_Cluster, is_high_risk.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans

    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    rfm = rfm.copy()
    rfm["RFM_Cluster"] = kmeans.fit_predict(scaled)

    # Identify the highest-risk cluster: highest recency, lowest frequency & monetary
    cluster_summary = rfm.groupby("RFM_Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    risk_cluster = (
        cluster_summary["Recency"] - cluster_summary["Frequency"] - cluster_summary["Monetary"]
    ).idxmax()

    rfm["is_high_risk"] = (rfm["RFM_Cluster"] == risk_cluster).astype(int)
    return rfm


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level data into customer-level features
    suitable for model training.
    """
    agg = df.groupby("CustomerId").agg(
        total_transactions=("TransactionId", "count"),
        total_amount=("Amount", "sum"),
        avg_amount=("Amount", "mean"),
        std_amount=("Amount", "std"),
        total_value=("Value", "sum"),
        unique_products=("ProductId", "nunique"),
        unique_categories=("ProductCategory", "nunique"),
        unique_channels=("ChannelId", "nunique"),
        fraud_count=("FraudResult", "sum"),
    ).reset_index()

    # Time-based features
    time_agg = df.groupby("CustomerId")["TransactionStartTime"].agg(["min", "max"])
    time_agg["tenure_days"] = (time_agg["max"] - time_agg["min"]).dt.days
    agg = agg.merge(time_agg[["tenure_days"]].reset_index(), on="CustomerId", how="left")

    return agg
