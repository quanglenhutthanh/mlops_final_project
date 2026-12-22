"""Request/response contracts of the REST API (rendered in Swagger at /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud.constants import CATEGORICAL_FEATURES, HISTORY_FEATURES, NUMERIC_FEATURES

_EXAMPLE = {
    "TransactionID": "tx-000123",
    "TransactionDT": 86400,
    "TransactionAmt": 117.5,
    "ProductCD": "W",
    "card1": 1234, "card4": "visa", "card6": "debit",
    "addr1": 315, "P_emaildomain": "gmail.com",
    "C1": 2, "D1": 14, "DeviceType": "mobile",
}

_optional_numeric = {name: (float | None, None) for name in NUMERIC_FEATURES if name != "TransactionAmt"}
_optional_history = {
    name: (float | None, Field(default=None, description="Card history up to, but excluding, this transaction"))
    for name in HISTORY_FEATURES
}
_optional_categorical = {name: (str | None, Field(default=None, max_length=64)) for name in CATEGORICAL_FEATURES}

# Fields are generated from the feature lists so the API can never drift from the model inputs.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE}),
    TransactionID=(str | int | None, Field(default=None, description="Caller's id, echoed back; needed for /feedback")),
    TransactionDT=(float, Field(ge=0, description="Seconds since the reference datetime (IEEE-CIS convention)")),
    TransactionAmt=(float, Field(gt=0, le=1_000_000, description="Amount in USD")),
    **_optional_numeric,
    **_optional_categorical,
    **_optional_history,
)


class Contribution(BaseModel):
    feature: str
    value: float | None
    contribution: float = Field(description="TreeSHAP contribution in log-odds; positive pushes towards fraud")


class Prediction(BaseModel):
    transaction_id: str | None
    fraud_probability: float = Field(ge=0, le=1)
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    model_version: str
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)  # type: ignore[valid-type]


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class Explanation(Prediction):
    top_contributions: list[Contribution]
    note: str = "Contributions come from the gradient-boosting component of the model."


class Feedback(BaseModel):
    transaction_id: str
    is_fraud: bool = Field(description="Confirmed label (chargeback / investigation outcome)")


class ModelInfo(BaseModel):
    version: str
    champion: str
    trained_at: str | None
    review_threshold: float
    block_threshold: float
    metrics: dict[str, float]
    features: list[str]
