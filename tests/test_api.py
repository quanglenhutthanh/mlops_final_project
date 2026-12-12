"""API. Giai đoạn 0 kiểm tra schema Pydantic; endpoint chờ giai đoạn 4."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.schemas import FeedbackRequest, PredictRequest

PENDING = pytest.mark.skip(reason="Chờ giai đoạn 4: app / service chưa có logic")


def _row(raw_transaction) -> dict:
    row = raw_transaction.drop(columns=["isFraud"]).iloc[0]
    return {k: (None if v != v else v) for k, v in row.to_dict().items()}  # NaN -> None


def test_predict_request_accepts_fixture_row(raw_transaction):
    req = PredictRequest(**_row(raw_transaction))
    assert req.TransactionAmt > 0
    assert "V1" in req.model_extra  # cột thô khác đi qua extra


@pytest.mark.parametrize(
    "change",
    [{"TransactionAmt": -1.0}, {"TransactionAmt": "abc"}, {"card1": None}],
    ids=["amount_negative", "amount_not_number", "card1_missing"],
)
def test_predict_request_rejects_bad_input(raw_transaction, change):
    with pytest.raises(ValidationError):
        PredictRequest(**{**_row(raw_transaction), **change})


def test_feedback_request():
    assert FeedbackRequest(transaction_id=1, is_fraud=True).is_fraud
    with pytest.raises(ValidationError):
        FeedbackRequest(transaction_id=-1, is_fraud=True)


@PENDING
def test_predict_endpoint_returns_422_on_bad_input():
    """TestClient: POST /predict với TransactionAmt âm -> 422."""


@PENDING
def test_health_endpoint():
    """GET /health trả status và model_version."""


@PENDING
def test_api_score_matches_offline(raw_transaction):
    """Gửi lần lượt các giao dịch qua API (InMemoryStore) cho cùng điểm với chấm offline."""
