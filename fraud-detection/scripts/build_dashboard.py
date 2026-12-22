"""Generate monitoring/grafana/dashboards/fraud_detection.json.

Keeping the dashboard as code makes panel changes reviewable. Run after editing:
    python scripts/build_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/fraud_detection.json"

_next_id = 0


def _panel(kind: str, title: str, exprs: list[tuple[str, str]], x: int, y: int, w: int, h: int, unit: str = "short",
           thresholds: list[tuple[float | None, str]] | None = None, description: str = "", **options) -> dict:
    global _next_id
    _next_id += 1
    steps = [{"color": c, "value": v} for v, c in (thresholds or [(None, "green")])]
    return {
        "id": _next_id, "type": kind, "title": title, "description": description, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"datasource": DS, "expr": e, "legendFormat": legend, "refId": chr(65 + i)}
                    for i, (e, legend) in enumerate(exprs)],
        "fieldConfig": {"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps},
                                     **options.pop("defaults", {})}, "overrides": []},
        "options": options,
    }


def stat(title, expr, x, y, w=4, h=4, **kw):
    return _panel("stat", title, [(expr, "")], x, y, w, h,
                  reduceOptions={"calcs": ["lastNotNull"], "fields": "", "values": False},
                  colorMode="background", graphMode="none", **kw)


def series(title, exprs, x, y, w=12, h=8, **kw):
    return _panel("timeseries", title, exprs, x, y, w, h,
                  legend={"displayMode": "list", "placement": "bottom"}, tooltip={"mode": "multi"}, **kw)


def row(title: str, y: int) -> dict:
    global _next_id
    _next_id += 1
    return {"id": _next_id, "type": "row", "title": title, "collapsed": False,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


FLAGGED = 'sum(rate(fraud_predictions_total{decision=~"REVIEW|BLOCK"}[5m])) / sum(rate(fraud_predictions_total[5m]))'
P = "fraud_http_request_duration_seconds_bucket"
LIVE_RECALL = ('sum(increase(fraud_feedback_total{actual="true",flagged="true"}[1h])) '
               '/ sum(increase(fraud_feedback_total{actual="true"}[1h]))')
LIVE_PRECISION = ('sum(increase(fraud_feedback_total{actual="true",flagged="true"}[1h])) '
                  '/ sum(increase(fraud_feedback_total{flagged="true"}[1h]))')

panels = [
    row("System health", 0),
    stat("API up", 'up{job="fraud-api"}', 0, 1, thresholds=[(None, "red"), (1, "green")],
         defaults={"mappings": [{"type": "value", "options": {"0": {"text": "DOWN"}, "1": {"text": "UP"}}}]}),
    stat("Model loaded", "fraud_model_loaded", 4, 1, thresholds=[(None, "red"), (1, "green")],
         defaults={"mappings": [{"type": "value", "options": {"0": {"text": "NO"}, "1": {"text": "YES"}}}]}),
    stat("Requests / s", "sum(rate(fraud_http_requests_total[1m]))", 8, 1, unit="reqps"),
    stat("p95 latency /predict", f'histogram_quantile(0.95, sum by (le) (rate({P}{{endpoint="/predict"}}[5m])))',
         12, 1, unit="s", thresholds=[(None, "green"), (0.075, "yellow"), (0.1, "red")],
         description="SLO: p95 < 100 ms"),
    stat("5xx error rate", '(sum(rate(fraud_http_requests_total{status=~"5.."}[5m])) or vector(0)) '
         "/ sum(rate(fraud_http_requests_total[5m]))", 16, 1, unit="percentunit",
         thresholds=[(None, "green"), (0.01, "yellow"), (0.05, "red")]),
    stat("Flag rate (5m)", FLAGGED, 20, 1, unit="percentunit",
         thresholds=[(None, "green"), (0.12, "yellow"), (0.2, "red")],
         description="Share of transactions sent to REVIEW or BLOCK"),
    series("Request rate by endpoint and status",
           [("sum by (endpoint, status) (rate(fraud_http_requests_total[1m]))", "{{endpoint}} {{status}}")],
           0, 5, unit="reqps"),
    series("Latency percentiles (/predict)",
           [(f'histogram_quantile({q}, sum by (le) (rate({P}{{endpoint="/predict"}}[5m])))', f"p{int(q * 100)}")
            for q in (0.5, 0.95, 0.99)]
           + [("histogram_quantile(0.95, sum by (le) (rate(fraud_inference_duration_seconds_bucket[5m])))",
               "p95 model only")], 12, 5, unit="s"),

    row("Model behaviour", 13),
    series("Decisions per second", [("sum by (decision) (rate(fraud_predictions_total[1m]))", "{{decision}}")],
           0, 14, w=8, unit="ops"),
    _panel("bargauge", "Score distribution (last 15 min)",
           [("sum by (le) (increase(fraud_score_bucket[15m]))", "{{le}}")], 8, 14, 8, 8,
           description="Cumulative histogram buckets of the fraud probability",
           reduceOptions={"calcs": ["lastNotNull"], "fields": "", "values": False},
           orientation="horizontal", displayMode="gradient"),
    series("Median / p95 transaction amount",
           [(f"histogram_quantile({q}, sum by (le) (rate(fraud_transaction_amount_bucket[5m])))", f"p{int(q * 100)}")
            for q in (0.5, 0.95)], 16, 14, w=8, unit="currencyUSD"),

    row("Drift and live quality", 22),
    series("Drift: PSI vs training reference", [("fraud_drift_psi", "{{feature}}")], 0, 23,
           thresholds=[(None, "green"), (0.1, "yellow"), (0.2, "red")],
           description="PSI < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant. Alert fires above 0.2 for 5 min.",
           defaults={"custom": {"thresholdsStyle": {"mode": "line+area"}}}),
    series("Live precision / recall from /feedback (1h window)",
           [(LIVE_RECALL, "recall"), (LIVE_PRECISION, "precision")], 12, 23, unit="percentunit",
           description="Computed from confirmed labels; in production labels arrive days later (chargebacks).",
           defaults={"min": 0, "max": 1}),
    series("Feedback volume", [("sum by (flagged, actual) (rate(fraud_feedback_total[5m]))",
                                "flagged={{flagged}} actual={{actual}}"),
                               ("rate(fraud_feedback_unmatched_total[5m])", "unmatched")], 0, 31, unit="ops"),
    _panel("table", "Loaded model", [("fraud_model_info", "")], 12, 31, 12, 8,
           showHeader=True, defaults={"custom": {"align": "auto"}}),
]
panels[-1]["targets"][0].update({"format": "table", "instant": True})
panels[-1]["transformations"] = [{"id": "organize", "options": {
    "excludeByName": {"Time": True, "__name__": True, "instance": True, "job": True, "Value": True}}}]

dashboard = {
    "uid": "fraud-detection", "title": "Fraud Detection - System and Model Monitoring",
    "tags": ["fraud", "mlops"], "timezone": "browser", "schemaVersion": 39, "version": 1,
    "refresh": "10s", "time": {"from": "now-30m", "to": "now"}, "editable": True, "panels": panels,
    "annotations": {"list": []}, "templating": {"list": []},
}

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dashboard, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(panels)} panels)")
