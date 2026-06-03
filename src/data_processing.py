"""
data_processing.py
------------------
Feature engineering pipeline: aggregate features, time features, WoE encoding,
and scikit-learn transformers for the credit risk model.

Public API
----------
- load_data(filepath)          – load raw CSV
- compute_rfm(df)              – RFM aggregation
- assign_rfm_labels(rfm)       – proxy risk label via K-Means clustering
- build_features(df)           – legacy customer-level feature builder
- build_pipeline(...)          – returns a fitted-ready sklearn Pipeline that
                                 transforms raw transaction data into a
                                 model-ready customer-level DataFrame
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """Load raw transaction CSV into a DataFrame."""
    df = pd.read_csv(filepath, parse_dates=["TransactionStartTime"])
    return df


# ---------------------------------------------------------------------------
# RFM helpers (used internally by CustomerAggregator and as a public API)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Proxy target variable engineering  (Task 4)
# ---------------------------------------------------------------------------

def make_processed_dataset(
    df: pd.DataFrame,
    snapshot_date: pd.Timestamp = None,
    n_clusters: int = 3,
    random_state: int = 42,
    output_path: str = None,
) -> pd.DataFrame:
    """
    Build the processed, customer-level dataset that is ready for model training.

    This function:
    1. Computes RFM metrics for every ``CustomerId``.
    2. Scales the RFM features and clusters customers with K-Means (3 clusters).
    3. Identifies the highest-risk cluster (low frequency, low monetary, high
       recency) and assigns ``is_high_risk = 1``; all others receive 0.
    4. Merges the ``is_high_risk`` proxy target back into the customer-level
       feature table produced by :func:`build_features`.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transaction data (output of :func:`load_data`).
    snapshot_date : pd.Timestamp, optional
        Reference date for Recency. Defaults to ``max(TransactionStartTime) + 1 day``.
    n_clusters : int
        Number of K-Means clusters. Default 3.
    random_state : int
        Seed for K-Means reproducibility.
    output_path : str, optional
        If provided, the processed DataFrame is saved as a CSV at this path.

    Returns
    -------
    pd.DataFrame
        One row per customer, containing all engineered features and the
        ``is_high_risk`` binary target column.
    """
    # ── Step 1 & 2: RFM + clustering + proxy label ────────────────────────
    rfm = compute_rfm(df, snapshot_date=snapshot_date)
    rfm_labeled = assign_rfm_labels(rfm, n_clusters=n_clusters, random_state=random_state)

    # ── Step 3: Customer-level behavioural features ───────────────────────
    features = build_features(df)

    # ── Step 4: Merge is_high_risk into the feature table ─────────────────
    processed = features.merge(
        rfm_labeled[["CustomerId", "Recency", "Frequency", "Monetary",
                      "RFM_Cluster", "is_high_risk"]],
        on="CustomerId",
        how="left",
    )

    if output_path is not None:
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        processed.to_csv(output_path, index=False)

    return processed


# ---------------------------------------------------------------------------
# Legacy feature builder (kept for backward compatibility)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Custom sklearn Transformers
# ---------------------------------------------------------------------------

class TimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract temporal features from the TransactionStartTime column.

    Adds four new columns to the transaction-level DataFrame:
    - txn_hour  : hour of the day when the transaction occurred (0-23)
    - txn_day   : day of the month when the transaction occurred (1-31)
    - txn_month : month when the transaction occurred (1-12)
    - txn_year  : year when the transaction occurred
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        dt = pd.to_datetime(X["TransactionStartTime"])
        X["txn_hour"] = dt.dt.hour
        X["txn_day"] = dt.dt.day
        X["txn_month"] = dt.dt.month
        X["txn_year"] = dt.dt.year
        return X


class CustomerAggregator(BaseEstimator, TransformerMixin):
    """
    Aggregate transaction-level data to one row per customer.

    Computes:
    - Aggregate transaction stats:
        transaction_count, total_amount, avg_amount, std_amount,
        total_value, avg_value
    - Customer diversity:
        unique_products, unique_categories, unique_channels
    - Fraud history:
        fraud_count
    - Time-based averages:
        avg_txn_hour, avg_txn_day, avg_txn_month, avg_txn_year
    - Tenure in days
    - Mode of ProductCategory  → main_category  (categorical)
    - Mode of ChannelId        → main_channel    (categorical)
    - Mean of PricingStrategy  → avg_pricing_strategy  (if column exists)
    - RFM features: Recency, Frequency, Monetary
    - Proxy binary label: is_high_risk  (via K-Means on RFM)
    """

    def __init__(
        self,
        snapshot_date: pd.Timestamp = None,
        n_clusters: int = 3,
        random_state: int = 42,
    ):
        self.snapshot_date = snapshot_date
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Ensure time features are present (tolerate running standalone)
        if "txn_hour" not in X.columns:
            dt = pd.to_datetime(X["TransactionStartTime"])
            X["txn_hour"] = dt.dt.hour
            X["txn_day"] = dt.dt.day
            X["txn_month"] = dt.dt.month
            X["txn_year"] = dt.dt.year

        # ── Aggregate features ────────────────────────────────────────────
        agg = (
            X.groupby("CustomerId")
            .agg(
                transaction_count=("TransactionId", "count"),
                total_amount=("Amount", "sum"),
                avg_amount=("Amount", "mean"),
                std_amount=("Amount", "std"),
                total_value=("Value", "sum"),
                avg_value=("Value", "mean"),
                unique_products=("ProductId", "nunique"),
                unique_categories=("ProductCategory", "nunique"),
                unique_channels=("ChannelId", "nunique"),
                fraud_count=("FraudResult", "sum"),
                avg_txn_hour=("txn_hour", "mean"),
                avg_txn_day=("txn_day", "mean"),
                avg_txn_month=("txn_month", "mean"),
                avg_txn_year=("txn_year", "mean"),
                main_category=("ProductCategory", lambda x: x.mode().iat[0]),
                main_channel=("ChannelId", lambda x: x.mode().iat[0]),
            )
            .reset_index()
        )

        # Optional PricingStrategy column
        if "PricingStrategy" in X.columns:
            pricing = (
                X.groupby("CustomerId")["PricingStrategy"]
                .mean()
                .reset_index()
                .rename(columns={"PricingStrategy": "avg_pricing_strategy"})
            )
            agg = agg.merge(pricing, on="CustomerId", how="left")

        # ── Tenure ────────────────────────────────────────────────────────
        tenure = (
            X.groupby("CustomerId")["TransactionStartTime"]
            .agg(["min", "max"])
            .reset_index()
        )
        tenure["tenure_days"] = (tenure["max"] - tenure["min"]).dt.days
        agg = agg.merge(tenure[["CustomerId", "tenure_days"]], on="CustomerId", how="left")

        # ── RFM + proxy label ─────────────────────────────────────────────
        rfm = compute_rfm(X, snapshot_date=self.snapshot_date)
        rfm_labeled = assign_rfm_labels(
            rfm, n_clusters=self.n_clusters, random_state=self.random_state
        )
        agg = agg.merge(
            rfm_labeled[["CustomerId", "Recency", "Frequency", "Monetary", "is_high_risk"]],
            on="CustomerId",
            how="left",
        )

        return agg


class WoEEncoder(BaseEstimator, TransformerMixin):
    """
    Weight of Evidence (WoE) encoder for categorical features.

    For each category value *c* in column *col*:

        WoE(c) = ln( P(c | event) / P(c | non-event) )

    Information Value per column:

        IV = Σ [ (Events% - NonEvents%) × WoE ]

    The original column is dropped and replaced by ``<col>_woe``.

    Parameters
    ----------
    cols : list[str]
        Categorical columns to encode.
    target_col : str
        Binary target column already present in the DataFrame (1 = event / bad).
    """

    def __init__(self, cols: list, target_col: str = "is_high_risk"):
        self.cols = cols
        self.target_col = target_col
        self.woe_maps_: dict = {}
        self.iv_scores_: dict = {}

    def fit(self, X: pd.DataFrame, y=None):
        # Support both in-DataFrame target and external y
        if y is not None:
            target = pd.Series(y, index=X.index, name=self.target_col)
        else:
            target = X[self.target_col]

        n_events = float(target.sum())
        n_non_events = float(len(target) - n_events)

        for col in self.cols:
            if col not in X.columns:
                continue

            stats = (
                pd.DataFrame({"value": X[col].values, "target": target.values})
                .groupby("value")["target"]
                .agg(
                    events=lambda s: float(s.sum()),
                    non_events=lambda s: float((1 - s).sum()),
                )
                .reset_index()
            )

            # Distributions (clipped to avoid log(0))
            stats["dist_events"] = (stats["events"] / max(n_events, 1.0)).clip(lower=1e-6)
            stats["dist_non_events"] = (stats["non_events"] / max(n_non_events, 1.0)).clip(lower=1e-6)

            stats["woe"] = np.log(stats["dist_events"] / stats["dist_non_events"])
            stats["iv"] = (stats["dist_events"] - stats["dist_non_events"]) * stats["woe"]

            self.woe_maps_[col] = dict(zip(stats["value"], stats["woe"]))
            self.iv_scores_[col] = float(stats["iv"].sum())

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.cols:
            if col not in X.columns or col not in self.woe_maps_:
                continue
            X[f"{col}_woe"] = X[col].map(self.woe_maps_[col]).fillna(0.0)
            X.drop(columns=[col], inplace=True)
        return X


class NumericalImputer(BaseEstimator, TransformerMixin):
    """
    Impute missing values in all numerical columns with the column median.
    Categorical (object/category) columns are imputed with the mode.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self.num_cols_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols_ = X.select_dtypes(include=["str", "object", "category"]).columns.tolist()
        self.medians_ = X[self.num_cols_].median()
        self.modes_ = {
            c: X[c].mode().iat[0] for c in self.cat_cols_ if not X[c].mode().empty
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.num_cols_:
            if col in X.columns:
                X[col] = X[col].fillna(self.medians_[col])
        for col in self.cat_cols_:
            if col in X.columns:
                X[col] = X[col].fillna(self.modes_.get(col, "unknown"))
        return X


class NumericalScaler(BaseEstimator, TransformerMixin):
    """
    Scale all numerical columns.

    Parameters
    ----------
    method : {"standard", "minmax"}
        - "standard" : zero mean, unit variance  (StandardScaler)
        - "minmax"   : scale to [0, 1]            (MinMaxScaler)
    exclude_cols : list[str]
        Numerical columns to leave unscaled (e.g. binary flags).
    """

    def __init__(self, method: str = "standard", exclude_cols: list = None):
        self.method = method
        self.exclude_cols = exclude_cols or []

    def fit(self, X: pd.DataFrame, y=None):
        all_num = X.select_dtypes(include=[np.number]).columns.tolist()
        self.num_cols_ = [c for c in all_num if c not in self.exclude_cols]
        self.scaler_ = StandardScaler() if self.method == "standard" else MinMaxScaler()
        self.scaler_.fit(X[self.num_cols_])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.num_cols_] = self.scaler_.transform(X[self.num_cols_])
        return X


class TargetDropper(BaseEstimator, TransformerMixin):
    """
    Drop helper columns that must not appear in the final feature matrix
    (e.g. proxy target, customer ID).
    """

    def __init__(self, drop_cols: list = None):
        self.drop_cols = drop_cols or ["is_high_risk", "CustomerId"]

    def fit(self, X: pd.DataFrame, y=None):
        self.cols_to_drop_ = [c for c in self.drop_cols if c in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.drop(columns=self.cols_to_drop_, errors="ignore")


# ---------------------------------------------------------------------------
# Pipeline factory
# ---------------------------------------------------------------------------

def build_pipeline(
    snapshot_date: pd.Timestamp = None,
    n_clusters: int = 3,
    random_state: int = 42,
    woe_cols: list = None,
    scale_method: str = "standard",
) -> Pipeline:
    """
    Build the full feature engineering pipeline.

    The returned pipeline transforms **raw transaction-level** data into a
    **model-ready customer-level** DataFrame in a single ``fit`` / ``transform``
    call.

    Steps
    -----
    1. TimeFeatureExtractor  – adds txn_hour / txn_day / txn_month / txn_year
    2. CustomerAggregator    – aggregates to customer grain; computes RFM and
                               proxy ``is_high_risk`` label
    3. NumericalImputer      – median imputation for numerics,
                               mode imputation for categoricals
    4. WoEEncoder            – WoE encoding for ``main_category`` and
                               ``main_channel`` (configurable via ``woe_cols``)
    5. NumericalScaler       – standardise (or normalise) all numeric columns
    6. TargetDropper         – remove ``is_high_risk`` and ``CustomerId``
                               from the feature matrix

    Parameters
    ----------
    snapshot_date : pd.Timestamp, optional
        Reference date for RFM recency. Defaults to max(TransactionStartTime) + 1 day.
    n_clusters : int
        Number of K-Means clusters for proxy risk labelling.
    random_state : int
        Reproducibility seed.
    woe_cols : list[str], optional
        Columns to WoE-encode. Defaults to ["main_category", "main_channel"].
    scale_method : {"standard", "minmax"}
        Scaling strategy for numerical features.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Unfitted pipeline ready for ``.fit(X)`` / ``.fit_transform(X)``.
    """
    if woe_cols is None:
        woe_cols = ["main_category", "main_channel"]

    pipeline = Pipeline(
        steps=[
            ("time_features", TimeFeatureExtractor()),
            (
                "aggregator",
                CustomerAggregator(
                    snapshot_date=snapshot_date,
                    n_clusters=n_clusters,
                    random_state=random_state,
                ),
            ),
            ("imputer", NumericalImputer()),
            ("woe_encoder", WoEEncoder(cols=woe_cols, target_col="is_high_risk")),
            (
                "scaler",
                NumericalScaler(
                    method=scale_method,
                    exclude_cols=["fraud_count"],
                ),
            ),
            ("drop_target", TargetDropper(drop_cols=["is_high_risk", "CustomerId"])),
        ]
    )
    return pipeline


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Build the processed customer-level dataset with the is_high_risk proxy target."
    )
    parser.add_argument(
        "--input", default="data/raw/data.csv",
        help="Path to the raw transaction CSV (default: data/raw/data.csv)",
    )
    parser.add_argument(
        "--output", default="data/processed/processed.csv",
        help="Destination path for the processed CSV (default: data/processed/processed.csv)",
    )
    parser.add_argument(
        "--n-clusters", type=int, default=3,
        help="Number of K-Means clusters for RFM segmentation (default: 3)",
    )
    parser.add_argument(
        "--random-state", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    print(f"Loading data from: {args.input}")
    raw = load_data(args.input)
    print(f"  {len(raw):,} transactions, {raw['CustomerId'].nunique():,} unique customers")

    processed = make_processed_dataset(
        raw,
        n_clusters=args.n_clusters,
        random_state=args.random_state,
        output_path=args.output,
    )

    n_high_risk = processed["is_high_risk"].sum()
    pct = 100 * n_high_risk / len(processed)
    print(f"Processed dataset saved to: {args.output}")
    print(f"  {len(processed):,} customers  |  {n_high_risk:,} high-risk ({pct:.1f}%)")
    print(f"  Columns: {processed.columns.tolist()}")
