"""Integration tests: real FastAPI app + real (small) trained model, no mocks."""

import json

import pytest

from fraud.constants import HISTORY_FEATURES, INPUT_FEATURES
from fraud.models.train import train

pytestmark = pytest.mark.integration


def test_health_and_ready(client, model):
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["model_version"] == model.version


def test_predict_returns_contract(client, valid_tx, model):
    r = client.post("/predict", json=valid_tx)
    assert r.status_code == 200
    body = r.json()
    assert body["transaction_id"] == "tx-1"
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert body["model_version"] == model.version


def test_predict_with_minimal_payload(client):
    r = client.post("/predict", json={"TransactionDT": 1000, "TransactionAmt": 10})
    assert r.status_code == 200 and r.json()["transaction_id"] is None


def test_risky_transaction_scores_higher(client, valid_tx):
    risky = {**valid_tx, "TransactionID": "tx-2", "C1": 20, "D1": 0, "ProductCD": "C", "card6": "credit"}
    low = client.post("/predict", json=valid_tx).json()["fraud_probability"]
    high = client.post("/predict", json=risky).json()["fraud_probability"]
    assert high > low


@pytest.mark.parametrize("patch", [
    {"TransactionAmt": -1}, {"TransactionAmt": 0}, {"TransactionAmt": "abc"}, {"TransactionDT": -5},
    {"unknown_field": 1}, {"ProductCD": "x" * 100},
])
def test_invalid_payload_is_rejected(client, valid_tx, patch):
    assert client.post("/predict", json={**valid_tx, **patch}).status_code == 422


def test_missing_required_field_is_rejected(client):
    assert client.post("/predict", json={"TransactionDT": 1}).status_code == 422


def test_batch_matches_single(client, valid_tx):
    other = {**valid_tx, "TransactionID": "tx-9", "TransactionAmt": 999.0}
    batch = client.post("/predict/batch", json={"transactions": [valid_tx, other]}).json()["predictions"]
    single = client.post("/predict", json=other).json()
    assert len(batch) == 2
    assert batch[1]["fraud_probability"] == pytest.approx(single["fraud_probability"], rel=1e-6)


def test_batch_limits(client, valid_tx):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    assert client.post("/predict/batch", json={"transactions": [valid_tx] * 1001}).status_code == 422


def test_explain_returns_top_contributions(client, valid_tx):
    r = client.post("/explain?top_k=3", json=valid_tx)
    assert r.status_code == 200
    contributions = r.json()["top_contributions"]
    assert len(contributions) == 3
    magnitudes = [abs(c["contribution"]) for c in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_explain_is_refused_when_the_winner_is_not_lightgbm(client, valid_tx, config):
    from fraud.serving import app as app_module
    cfg = {**config, "model": {**config["model"], "candidates": ["lr"]}}
    app_module.state.set_model(train(cfg)[0])
    r = client.post("/explain", json=valid_tx)
    assert r.status_code == 501
    assert "LightGBM" in r.json()["detail"] and "lr" in r.json()["detail"]
    assert client.post("/predict", json=valid_tx).status_code == 200  # scoring still works


def test_full_payload_scores_like_the_offline_pipeline(client, model, frame):
    """Train/serve skew guard: every input, card history included, survives the JSON round trip."""
    rows = frame[frame["fe_uid_cnt_prev"] > 0].tail(20)
    offline = model.predict_proba(rows)
    records = json.loads(rows[INPUT_FEATURES].to_json(orient="records", double_precision=15))
    predictions = client.post("/predict/batch", json={"transactions": records}).json()["predictions"]
    assert [p["fraud_probability"] for p in predictions] == pytest.approx(offline.tolist(), rel=1e-6)


def test_history_inputs_are_optional_and_typed(client, valid_tx):
    history = dict.fromkeys(HISTORY_FEATURES, 1.0)
    assert client.post("/predict", json={**valid_tx, **history}).status_code == 200
    assert client.post("/predict", json={**valid_tx, "fe_uid_cnt_prev": "many"}).status_code == 422


def test_model_info(client, model):
    info = client.get("/model/info").json()
    assert info["version"] == model.version
    assert info["review_threshold"] <= info["block_threshold"]
    assert "test_champion_pr_auc" in info["metrics"]
    assert "fe_amt_log" in info["features"]


def test_feedback_roundtrip_and_metrics(client, valid_tx):
    client.post("/predict", json=valid_tx)
    assert client.post("/feedback", json={"transaction_id": "tx-1", "is_fraud": False}).status_code == 200
    # the same id cannot be labelled twice; unknown ids are counted
    assert client.post("/feedback", json={"transaction_id": "tx-1", "is_fraud": False}).status_code == 404
    text = client.get("/metrics").text
    assert 'fraud_feedback_total{actual="false"' in text
    assert "fraud_feedback_unmatched_total 1.0" in text


def test_metrics_exposes_system_and_model_metrics(client, valid_tx):
    client.post("/predict", json=valid_tx)
    client.post("/predict", json={"TransactionDT": 1})          # 422
    text = client.get("/metrics").text
    assert 'fraud_http_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert 'fraud_http_requests_total{endpoint="/predict",status="422"} 1.0' in text
    for name in ("fraud_predictions_total", "fraud_score_bucket", "fraud_inference_duration_seconds_bucket",
                 "fraud_model_loaded 1.0", "fraud_model_info"):
        assert name in text


def test_drift_gauges_appear_and_react_to_shift(client, valid_tx):
    shifted = [{**valid_tx, "TransactionID": f"d-{i}", "TransactionAmt": 90000.0, "ProductCD": "S"} for i in range(60)]
    assert client.post("/predict/batch", json={"transactions": shifted}).status_code == 200
    text = client.get("/metrics").text
    line = next(ln for ln in text.splitlines() if ln.startswith('fraud_drift_psi{feature="TransactionAmt"}'))
    assert float(line.split()[-1]) > 0.2


def test_api_key_enforced_when_configured(client, valid_tx, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/predict", json=valid_tx).status_code == 401
    assert client.post("/predict", json=valid_tx, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=valid_tx, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200           # probes stay open


def test_not_ready_without_model(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from fraud.serving import app as app_module
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    app_module.state = app_module.State()
    with TestClient(app_module.app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503
        assert c.post("/predict", json={"TransactionDT": 1, "TransactionAmt": 5}).status_code == 503
        assert c.post("/model/reload").status_code == 503


def test_openapi_documents_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/predict", "/predict/batch", "/explain", "/feedback", "/health", "/ready", "/metrics",
            "/model/info", "/model/reload"} <= set(paths)


def test_model_info_metric_shows_only_the_served_model(client, model):
    """After a reload to another version the old version must not stay at 1 (Grafana 'Loaded model' table)."""
    import dataclasses

    from fraud.serving import app as app_module
    app_module.state.set_model(dataclasses.replace(model, version="newer-version"))
    lines = [line for line in client.get("/metrics").text.splitlines() if line.startswith("fraud_model_info{")]
    assert len(lines) == 1
    assert 'version="newer-version"' in lines[0]


def test_score_histogram_resolves_scores_near_the_review_threshold(client, valid_tx):
    """LightGBM review thresholds are around 0.001, so the score histogram needs buckets below 0.01."""
    client.post("/predict", json=valid_tx)
    text = client.get("/metrics").text
    for le in ("0.0005", "0.001", "0.002", "0.005"):
        assert f'fraud_score_bucket{{le="{le}"}}' in text
