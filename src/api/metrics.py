"""Số đo Prometheus của API, theo ba tầng giám sát.

- Hệ thống: số request theo endpoint và mã trạng thái, độ trễ, lỗi.
- Dữ liệu: tỉ lệ ô thiếu của request, phân phối điểm dự đoán (cảnh báo sớm drift).
- Mô hình: số feedback và số dự đoán đúng/sai khi nhãn về.

Tên số đo là hằng số ở đây để `monitoring/alert_rules.yml` và dashboard Grafana dùng đúng tên.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REQUESTS_TOTAL = "fraud_api_requests_total"
REQUEST_LATENCY = "fraud_api_request_latency_seconds"
PREDICTION_SCORE = "fraud_prediction_score"
PREDICTIONS_FLAGGED = "fraud_predictions_flagged_total"
INPUT_MISSING_RATIO = "fraud_input_missing_ratio"
FEEDBACK_TOTAL = "fraud_feedback_total"
MODEL_INFO = "fraud_model_info"


@dataclass
class ApiMetrics:
    requests: Counter
    latency: Histogram
    score: Histogram
    flagged: Counter
    missing_ratio: Histogram
    feedback: Counter
    model_info: Gauge


def create_metrics(registry: CollectorRegistry | None = None) -> ApiMetrics:
    """Tạo và đăng ký các số đo (registry riêng để test không đụng registry toàn cục)."""
    raise NotImplementedError("Giai đoạn 4")


def observe_prediction(metrics: ApiMetrics, score: float, flagged: bool, missing_ratio: float) -> None:
    raise NotImplementedError("Giai đoạn 4")


def observe_feedback(metrics: ApiMetrics, is_fraud: bool, predicted_fraud: bool) -> None:
    raise NotImplementedError("Giai đoạn 4")
