"""Số đo Prometheus của API, theo ba tầng giám sát.

- Hệ thống: số request theo endpoint và mã trạng thái, độ trễ, lỗi theo loại.
- Dữ liệu: tỉ lệ ô thiếu của request, phân phối điểm dự đoán (cảnh báo sớm drift).
- Mô hình: số dự đoán bị gắn cờ, số feedback theo kết quả (tp / fp / fn / tn) khi nhãn về.

Tên số đo là hằng số ở đây để `monitoring/alert_rules.yml` và dashboard Grafana (giai đoạn 5) dùng đúng tên.
Truy vấn gợi ý cho giai đoạn 5:
- tỉ lệ gắn cờ: `rate(fraud_predictions_flagged_total[5m]) / rate(fraud_prediction_score_count[5m])`
- độ trễ p95: `histogram_quantile(0.95, sum by (le) (rate(fraud_api_request_latency_seconds_bucket[5m])))`
- tỉ lệ lỗi: `sum(rate(fraud_api_requests_total{status=~"5.."}[5m]))`
  `/ sum(rate(fraud_api_requests_total[5m]))`
- precision theo feedback: `fraud_feedback_total{outcome="tp"} / (tp + fp)`
"""
from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REQUESTS_TOTAL = "fraud_api_requests_total"
REQUEST_LATENCY = "fraud_api_request_latency_seconds"
ERRORS_TOTAL = "fraud_api_errors_total"
PREDICTION_SCORE = "fraud_prediction_score"
PREDICTIONS_FLAGGED = "fraud_predictions_flagged_total"
INPUT_MISSING_RATIO = "fraud_input_missing_ratio"
FEEDBACK_TOTAL = "fraud_feedback_total"
MODEL_INFO = "fraud_model_info"

# Counter khai báo tên không có hậu tố _total (prometheus_client tự thêm khi xuất)
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
SCORE_BUCKETS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
RATIO_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


@dataclass
class ApiMetrics:
    registry: CollectorRegistry
    requests: Counter
    latency: Histogram
    errors: Counter
    score: Histogram
    flagged: Counter
    missing_ratio: Histogram
    feedback: Counter
    model_info: Gauge


def create_metrics(registry: CollectorRegistry | None = None) -> ApiMetrics:
    """Tạo và đăng ký các số đo (mặc định registry riêng, để nhiều app trong test không đụng nhau)."""
    reg = CollectorRegistry() if registry is None else registry
    return ApiMetrics(
        registry=reg,
        requests=Counter(REQUESTS_TOTAL.removesuffix("_total"), "Số request theo endpoint và mã trạng thái",
                         ["endpoint", "method", "status"], registry=reg),
        latency=Histogram(REQUEST_LATENCY, "Độ trễ xử lý request (giây)", ["endpoint"],
                          buckets=LATENCY_BUCKETS, registry=reg),
        errors=Counter(ERRORS_TOTAL.removesuffix("_total"), "Lỗi theo endpoint và loại",
                       ["endpoint", "kind"], registry=reg),
        score=Histogram(PREDICTION_SCORE, "Điểm dự đoán (xác suất gian lận)", buckets=SCORE_BUCKETS,
                        registry=reg),
        flagged=Counter(PREDICTIONS_FLAGGED.removesuffix("_total"), "Số dự đoán có score >= ngưỡng",
                        registry=reg),
        missing_ratio=Histogram(INPUT_MISSING_RATIO, "Tỉ lệ cột thô bị thiếu trong một request",
                                buckets=RATIO_BUCKETS, registry=reg),
        feedback=Counter(FEEDBACK_TOTAL.removesuffix("_total"),
                         "Feedback theo kết quả so với dự đoán (tp, fp, fn, tn)", ["outcome"], registry=reg),
        model_info=Gauge(MODEL_INFO, "Mô hình đang phục vụ (giá trị luôn 1)",
                         ["model_version", "feature_set", "threshold"], registry=reg),
    )


def observe_prediction(metrics: ApiMetrics, score: float, flagged: bool, missing_ratio: float) -> None:
    metrics.score.observe(score)
    if flagged:
        metrics.flagged.inc()
    metrics.missing_ratio.observe(missing_ratio)


def feedback_outcome(is_fraud: bool, predicted_fraud: bool) -> str:
    if predicted_fraud:
        return "tp" if is_fraud else "fp"
    return "fn" if is_fraud else "tn"


def observe_feedback(metrics: ApiMetrics, is_fraud: bool, predicted_fraud: bool) -> None:
    metrics.feedback.labels(outcome=feedback_outcome(is_fraud, predicted_fraud)).inc()


def set_model_info(metrics: ApiMetrics, model_version: str, feature_set: str, threshold: float) -> None:
    metrics.model_info.clear()
    metrics.model_info.labels(model_version=model_version, feature_set=feature_set,
                              threshold=f"{threshold:.6g}").set(1)
