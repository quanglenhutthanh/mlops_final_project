"""Prometheus metrics exposed by the API at /metrics.

System level : request rate, errors, latency
Model level  : score distribution, decisions, drift (PSI), delayed-label quality
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1, 2.5)
# Fine buckets at the low end: with LightGBM the REVIEW threshold is around 0.001 and most scores sit below 0.01.
SCORE_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter("fraud_http_requests_total", "HTTP requests", ["endpoint", "status"], registry=r)
        self.request_latency = Histogram("fraud_http_request_duration_seconds", "End-to-end request latency",
                                         ["endpoint"], buckets=LATENCY_BUCKETS, registry=r)
        self.inference_latency = Histogram("fraud_inference_duration_seconds", "Model inference latency",
                                           buckets=LATENCY_BUCKETS, registry=r)
        self.predictions = Counter("fraud_predictions_total", "Scored transactions by decision", ["decision"],
                                   registry=r)
        self.score = Histogram("fraud_score", "Distribution of fraud probabilities",
                               buckets=SCORE_BUCKETS, registry=r)
        self.amount = Histogram("fraud_transaction_amount", "Distribution of transaction amounts (USD)",
                                buckets=(10, 25, 50, 100, 250, 500, 1000, 5000), registry=r)
        self.drift_psi = Gauge("fraud_drift_psi", "PSI of live window vs training reference", ["feature"],
                               registry=r)
        self.feedback = Counter("fraud_feedback_total", "Confirmed labels joined with the decision that was made",
                                ["flagged", "actual"], registry=r)
        self.feedback_unmatched = Counter("fraud_feedback_unmatched_total",
                                          "Feedback for unknown/expired transaction ids", registry=r)
        self.model_loaded = Gauge("fraud_model_loaded", "1 when a model is loaded", registry=r)
        self.model_info = Gauge("fraud_model_info", "Loaded model version", ["version", "champion"], registry=r)
