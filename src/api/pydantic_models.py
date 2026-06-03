"""
pydantic_models.py
------------------
Request and response schemas for the credit risk scoring API.
"""

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Feature vector matching the 13 columns produced by prepare_data()."""

    # --- transactional aggregates ---
    total_transactions: int = Field(..., ge=0, description="Total number of transactions")
    total_amount: float = Field(..., description="Sum of all transaction amounts")
    avg_amount: float = Field(..., description="Average transaction amount")
    std_amount: float = Field(0.0, description="Standard deviation of transaction amounts")
    total_value: float = Field(..., ge=0, description="Sum of absolute transaction values")
    unique_products: int = Field(..., ge=0, description="Number of distinct products purchased")
    unique_categories: int = Field(..., ge=0, description="Number of distinct product categories")
    unique_channels: int = Field(..., ge=0, description="Number of distinct channels used")
    fraud_count: int = Field(0, ge=0, description="Number of flagged fraudulent transactions")
    tenure_days: int = Field(0, ge=0, description="Days between first and last transaction")

    # --- RFM features ---
    Recency: float = Field(..., ge=0, description="Days since most recent transaction")
    Frequency: int = Field(..., ge=0, description="Number of transactions in observation window")
    Monetary: float = Field(..., description="Total transaction value in observation window")


class PredictResponse(BaseModel):
    customer_id: str
    risk_probability: float = Field(..., ge=0.0, le=1.0, description="Predicted default probability")
    credit_score: int = Field(..., description="PDO-scaled credit score (300-850)")
    risk_label: str = Field(..., description="'high_risk' or 'low_risk'")


# Backward-compatible alias
ScoreResponse = PredictResponse
