"""API (giai đoạn 4): schema Pydantic, endpoint, RedisStore, và khớp online / offline.

Test quan trọng nhất: phát lại các giao dịch giả lập qua `/predict` theo thứ tự thời gian cho feature và
điểm bằng đường batch (`stateless_features` -> `FEPipeline.transform` -> `score`) trên cùng dữ liệu.
Redis được thay bằng fakeredis, không cần Redis thật.
"""
from __future__ import annotations

import threading
from pathlib import Path

import fakeredis
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api import metrics as m
from src.api.app import create_app
from src.api.schemas import FeedbackRequest, PredictRequest
from src.api.service import FraudService, InMemoryPredictionLog, RedisPredictionLog, raw_frame
from src.data import ingest
from src.data.schema import ID_COL, TARGET_COL, TIME_COL
from src.features import build, state
from src.features.state import InMemoryStore, KeyHistory, RedisStore
from src.model.train import LightGBMModel, TrainResult, save_artifacts, score

# Như tests/test_features.py: tổng số tiền cộng khác thứ tự -> lệch <= 1 ulp float32
ULP_COLS = ("amt_mean_prev", "amt_ratio_prev")


def _row(raw_transaction) -> dict:
    row = raw_transaction.drop(columns=["isFraud"]).iloc[0]
    return {k: (None if v != v else v) for k, v in row.to_dict().items()}  # NaN -> None


def _records(df: pd.DataFrame) -> list[dict]:
    """Dòng của df thành dict JSON được: NaN -> None, số numpy -> số Python (float giữ đủ chữ số)."""
    recs = df.drop(columns=[TARGET_COL], errors="ignore").astype(object).where(df.notna(), None)
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
            for r in recs.to_dict("records")]


# ---- Schema --------------------------------------------------------------------------------------

def test_predict_request_accepts_fixture_row(raw_transaction):
    req = PredictRequest(**_row(raw_transaction))
    assert req.TransactionAmt > 0
    assert "V1" in req.model_extra  # cột thô khác đi qua extra


@pytest.mark.parametrize(
    "change",
    [{"TransactionAmt": -1.0}, {"TransactionAmt": "abc"}, {"card1": None}, {"card1": -5},
     {"not_a_column": 1}, {"isFraud": 1}, {"V1": "abc"}, {"V1": True}, {"M1": 1}, {"ProductCD": 3}],
    ids=["amount_negative", "amount_not_number", "card1_missing", "card1_negative", "unknown_column",
         "label_column", "numeric_extra_is_str", "numeric_extra_is_bool", "str_extra_is_number",
         "productcd_not_str"],
)
def test_predict_request_rejects_bad_input(raw_transaction, change):
    with pytest.raises(ValidationError):
        PredictRequest(**{**_row(raw_transaction), **change})


def test_predict_request_requires_key_columns(raw_transaction):
    row = _row(raw_transaction)
    for col in (ID_COL, TIME_COL, "TransactionAmt", "ProductCD", "card1"):
        with pytest.raises(ValidationError):
            PredictRequest(**{k: v for k, v in row.items() if k != col})


def test_feedback_request():
    assert FeedbackRequest(transaction_id=1, is_fraud=True).is_fraud
    with pytest.raises(ValidationError):
        FeedbackRequest(transaction_id=-1, is_fraud=True)


def test_raw_frame_casts_like_ingest(joined, raw_dir):
    """Một giao dịch thô ép kiểu ở API ra cùng giá trị và kiểu với `ingest.normalize` theo batch."""
    raw = ingest.read_raw(raw_dir)
    for i in (0, 1, len(raw) - 1):
        one, missing = raw_frame(_records(raw.iloc[[i]])[0])
        want = joined.drop(columns=[TARGET_COL]).iloc[[i]].reset_index(drop=True)
        pd.testing.assert_frame_equal(one[want.columns], want, check_exact=True)
        assert 0 < missing < 1


# ---- Mô hình nhỏ train trên dữ liệu giả lập -------------------------------------------------------

@pytest.fixture(scope="module")
def served(tmp_path_factory, cfg, joined):
    """Train một mô hình nhỏ như bước train (pipeline fit trên 70% đầu), lưu artifact.

    Trả về (thư mục artifact, bảng feature batch, điểm offline của mọi dòng).
    """
    feats = build.stateless_features(joined, cfg.features)
    n_train = int(len(feats) * 0.7)
    train = feats.iloc[:n_train]
    pipe = build.FEPipeline.from_config(cfg).fit(train)
    params = {**cfg.model.params, "n_estimators": 40, "num_leaves": 15, "min_child_samples": 10, "n_jobs": 1}
    model = LightGBMModel(params).fit(pipe.transform(train), train[TARGET_COL].to_numpy())
    result = TrainResult(model=model, pipeline=pipe, best_iteration=40, n_estimators=40,
                         valid_metrics={"best_f1_threshold": 0.3}, run_id="testrun0123456789",
                         info={"algorithm": "lightgbm", "config_name": "test", "params": params})
    out = save_artifacts(result, tmp_path_factory.mktemp("model"))
    X = pipe.transform(feats)
    return out, X, score(model, X)


def _client(model_dir: Path, store=None, predictions=None) -> TestClient:
    svc = FraudService.from_artifacts(model_dir, store or InMemoryStore(), predictions)
    return TestClient(create_app(svc))


def _replay_through_api(client: TestClient, records: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """Gửi lần lượt qua /predict; ghi lại ma trận đầu vào mô hình mà service đã dựng cho từng giao dịch."""
    svc: FraudService = client.app.state.svc["service"]
    seen: list[pd.DataFrame] = []
    original = svc.pipeline.transform

    def spy(df):
        X = original(df)
        seen.append(X)
        return X

    svc.pipeline.transform = spy
    try:
        scores = []
        for r in records:
            res = client.post("/predict", json=r)
            assert res.status_code == 200, res.text
            scores.append(res.json()["score"])
    finally:
        svc.pipeline.transform = original
    return pd.concat(seen, ignore_index=True), np.array(scores)


def _assert_features_equal(online: pd.DataFrame, offline: pd.DataFrame) -> None:
    assert list(online.columns) == list(offline.columns)
    exact = [c for c in offline.columns if not c.endswith(ULP_COLS)]
    pd.testing.assert_frame_equal(online[exact], offline[exact].reset_index(drop=True), check_exact=True)
    for c in offline.columns:
        if c.endswith(ULP_COLS):
            np.testing.assert_allclose(online[c], offline[c], rtol=1e-6, equal_nan=True, err_msg=c)


def test_api_score_matches_offline(served, raw_dir):
    """Gửi lần lượt các giao dịch thô qua API (InMemoryStore) cho cùng feature và điểm với chấm offline."""
    model_dir, X_off, s_off = served
    raw = ingest.read_raw(raw_dir)  # thô, chưa ép kiểu, đã sắp theo thời gian (như client gửi)
    assert raw[TIME_COL].is_monotonic_increasing
    with _client(model_dir) as client:
        X_on, s_on = _replay_through_api(client, _records(raw))
    _assert_features_equal(X_on, X_off)
    np.testing.assert_allclose(s_on, s_off, rtol=1e-9, atol=1e-12)
    # có giao dịch có lịch sử thật (không chỉ toàn dòng đầu tiên của key)
    assert (X_off["fe_card1_cnt_prev"] > 0).mean() > 0.5


def test_api_with_redis_matches_offline(served, raw_dir):
    """Như trên nhưng lịch sử và sổ dự đoán nằm trên Redis (fakeredis)."""
    model_dir, X_off, s_off = served
    n = 400
    raw = ingest.read_raw(raw_dir).iloc[:n]
    r = fakeredis.FakeRedis()
    with _client(model_dir, RedisStore(r, prefix="t"), RedisPredictionLog(r, prefix="t")) as client:
        X_on, s_on = _replay_through_api(client, _records(raw))
        assert client.get("/health").json()["store"] == "redis"
    _assert_features_equal(X_on, X_off.iloc[:n])
    np.testing.assert_allclose(s_on, s_off[:n], rtol=1e-9, atol=1e-12)
    assert r.keys("t:hist:*") and len(r.keys("t:pred:*")) == n


# ---- Endpoint ------------------------------------------------------------------------------------

@pytest.fixture
def client(served):
    with _client(served[0]) as c:
        yield c


@pytest.fixture
def records(raw_dir):
    return _records(ingest.read_raw(raw_dir))


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok" and body["model_loaded"]
    assert body["model_version"] == "testrun01234"
    assert body["threshold"] == 0.3 and body["store"] == "memory"


def test_predict_endpoint_returns_422_on_bad_input(client, records):
    for change in ({"TransactionAmt": -1.0}, {"card1": None}, {"foo": 1}, {"V1": "x"}):
        res = client.post("/predict", json={**records[0], **change})
        assert res.status_code == 422, change
        assert res.json()["error"] == "invalid_input"
    assert client.post("/predict", content=b"not json", headers={"content-type": "application/json"}
                       ).status_code == 422
    assert client.post("/predict", json=[]).status_code == 422
    # đầu vào sai không ghi gì vào lịch sử
    assert len(client.app.state.svc["service"].store) == 0


def test_predict_response_and_threshold(client, records):
    body = client.post("/predict", json=records[0]).json()
    assert body["transaction_id"] == records[0][ID_COL]
    assert 0.0 <= body["score"] <= 1.0
    assert body["is_fraud"] == (body["score"] >= body["threshold"])
    assert body["model_version"] == "testrun01234"


def test_predict_same_transaction_is_idempotent(client, records):
    svc: FraudService = client.app.state.svc["service"]
    first = client.post("/predict", json=records[0]).json()
    hist = svc.store.get("card1", str(int(records[0]["card1"])))
    assert hist is not None and hist.blk_count == 1
    again = client.post("/predict", json=records[0]).json()
    assert again == first
    assert svc.store.get("card1", str(int(records[0]["card1"]))).blk_count == 1  # không ghi lần hai


def test_predict_out_of_order_returns_409(client, records):
    tx = records[0]
    assert client.post("/predict", json=tx).status_code == 200
    late = {**tx, ID_COL: tx[ID_COL] + 10_000_000, TIME_COL: tx[TIME_COL] - 1}
    res = client.post("/predict", json=late)
    assert res.status_code == 409 and res.json()["error"] == "out_of_order"


def test_feedback_endpoint(client, records):
    tid = records[0][ID_COL]
    assert client.post("/feedback", json={"transaction_id": tid, "is_fraud": True}).status_code == 404
    pred = client.post("/predict", json=records[0]).json()
    res = client.post("/feedback", json={"transaction_id": tid, "is_fraud": True})
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "predicted_fraud": pred["is_fraud"]}
    again = client.post("/feedback", json={"transaction_id": tid, "is_fraud": True})
    assert again.json()["status"] == "duplicate"
    assert client.post("/feedback", json={"transaction_id": tid}).status_code == 422


def _metric(client: TestClient, name: str, **labels) -> float:
    reg = client.app.state.metrics.registry
    return reg.get_sample_value(name, labels) or 0.0


def test_metrics_endpoint(client, records):
    for r in records[:5]:
        client.post("/predict", json=r)
    client.post("/predict", json={**records[0], "TransactionAmt": -1})
    client.post("/feedback", json={"transaction_id": records[0][ID_COL], "is_fraud": True})
    res = client.get("/metrics")
    assert res.status_code == 200 and res.headers["content-type"].startswith("text/plain")
    text = res.text
    for name in (m.REQUESTS_TOTAL, m.REQUEST_LATENCY, m.ERRORS_TOTAL, m.PREDICTION_SCORE,
                 m.PREDICTIONS_FLAGGED, m.INPUT_MISSING_RATIO, m.FEEDBACK_TOTAL, m.MODEL_INFO):
        assert name in text, name
    assert _metric(client, m.REQUESTS_TOTAL, endpoint="/predict", method="POST", status="200") == 5
    assert _metric(client, m.REQUESTS_TOTAL, endpoint="/predict", method="POST", status="422") == 1
    assert _metric(client, m.ERRORS_TOTAL, endpoint="/predict", kind="invalid_input") == 1
    assert _metric(client, m.PREDICTION_SCORE + "_count") == 5
    assert _metric(client, m.REQUEST_LATENCY + "_count", endpoint="/predict") == 6
    assert sum(_metric(client, m.FEEDBACK_TOTAL, outcome=o) for o in ("tp", "fp", "fn", "tn")) == 1
    assert _metric(client, m.MODEL_INFO, model_version="testrun01234", feature_set="combo_4_all_v_reduce",
                   threshold="0.3") == 1


def test_model_not_loaded_returns_503(records):
    def broken():
        raise FileNotFoundError("không có mô hình")

    with TestClient(create_app(loader=broken)) as c:
        res = c.get("/health")
        assert res.status_code == 503 and res.json()["status"] == "degraded"
        assert "không có mô hình" in res.json()["detail"]
        assert c.post("/predict", json=records[0]).status_code == 503
        assert c.post("/feedback", json={"transaction_id": 1, "is_fraud": False}).status_code == 503
        assert c.post("/predict", json={"bad": 1}).status_code == 422  # kiểm đầu vào trước


def test_service_from_env(served, monkeypatch, tmp_path):
    env = {"FRAUD_MODEL_DIR": str(served[0]), "FRAUD_THRESHOLD": "0.5", "FRAUD_MODEL_VERSION": "v-test"}
    svc = FraudService.from_env(env)
    assert isinstance(svc.store, InMemoryStore) and isinstance(svc.predictions, InMemoryPredictionLog)
    assert svc.threshold == 0.5 and svc.model_version == "v-test"

    import redis

    fake = fakeredis.FakeRedis()
    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, url, **kw: fake))
    svc = FraudService.from_env({**env, "REDIS_URL": "redis://example:6379/0", "FRAUD_HISTORY_TTL_DAYS": "7"})
    assert isinstance(svc.store, RedisStore) and svc.store.ttl_days == 7
    assert svc.health()["redis"] is True

    with pytest.raises(FileNotFoundError):
        FraudService.from_env({"FRAUD_MODEL_DIR": str(tmp_path)})


def _model_copy(served, tmp_path) -> Path:
    """Bản sao thư mục mô hình, để ghi mốc drift mà không đụng mô hình dùng chung của module."""
    import shutil

    out = tmp_path / "model"
    shutil.copytree(served[0], out)
    return out


def test_metrics_exports_psi_when_reference_present(served, records, tmp_path):
    from src.monitoring import drift

    s_off = served[2]
    out = _model_copy(served, tmp_path)
    frame = pd.DataFrame(records[:600])
    frame[drift.MISSING_RATIO] = drift.missing_ratio(frame)
    ref = drift.fit_reference(frame, ["TransactionAmt", "C1", drift.MISSING_RATIO])
    ref.update(drift.fit_reference(pd.DataFrame({drift.SCORE: s_off[:600]}), [drift.SCORE]))
    drift.save_reference(ref, out / drift.REFERENCE_FILE, {"model_run_id": "testrun0123456789"})

    svc = FraudService.from_artifacts(out, InMemoryStore(), drift_window=300, drift_min_samples=50)
    with TestClient(create_app(svc)) as c:
        assert c.get("/health").json()["drift"] is True
        for r in records[:40]:
            c.post("/predict", json=r)
        c.get("/metrics")
        assert c.app.state.metrics.registry.get_sample_value(m.DRIFT_PSI, {"feature": "score"}) is None
        assert _metric(c, m.DRIFT_WINDOW) == 40  # chưa đủ 50 mẫu: chưa xuất PSI
        for r in records[40:300]:
            c.post("/predict", json=r)
        c.get("/metrics")
        assert _metric(c, m.DRIFT_WINDOW) == 300
        normal = {f: _metric(c, m.DRIFT_PSI, feature=f) for f in ref}
        assert 0 < normal["TransactionAmt"] < 0.2, normal
        # làm lệch số tiền: PSI của TransactionAmt vượt ngưỡng cảnh báo
        for r in records[300:600]:
            c.post("/predict", json={**r, "TransactionAmt": r["TransactionAmt"] * 20})
        c.get("/metrics")
        assert _metric(c, m.DRIFT_PSI, feature="TransactionAmt") > 1.0


def test_drift_reference_of_other_model_drops_score(served, tmp_path):
    from src.monitoring import drift

    out = _model_copy(served, tmp_path)
    ref = drift.fit_reference(pd.DataFrame({"TransactionAmt": [1.0, 2.0, 3.0], drift.SCORE: [0.1, 0.2, 0.3]}),
                              ["TransactionAmt", drift.SCORE])
    drift.save_reference(ref, out / drift.REFERENCE_FILE, {"model_run_id": "mô-hình-khác"})
    svc = FraudService.from_artifacts(out, InMemoryStore())
    assert svc.drift is not None and svc.drift.features == ["TransactionAmt"]
    (out / drift.REFERENCE_FILE).write_text("{hỏng")
    assert FraudService.from_artifacts(out, InMemoryStore()).drift is None


def test_service_without_reference_has_no_drift(served):
    svc = FraudService.from_artifacts(served[0], InMemoryStore())
    assert svc.drift is None and svc.health()["drift"] is False


def test_health_degraded_when_redis_down(served):
    class DeadRedis(fakeredis.FakeRedis):
        def ping(self, **kwargs):
            raise ConnectionError("down")

    with _client(served[0], RedisStore(DeadRedis())) as c:
        res = c.get("/health")
    assert res.status_code == 503 and res.json()["redis"] is False


def test_service_rejects_unsupported_feature_set(served):
    from src.model.train import load_artifacts

    model, pipe, _ = load_artifacts(served[0])
    pipe.extra_cols = [*pipe.extra_cols, "kg_magic"]
    with pytest.raises(ValueError, match="kg_magic"):
        FraudService(model, pipe, InMemoryStore(), 0.5, "v")


# ---- RedisStore ----------------------------------------------------------------------------------

def test_key_history_json_roundtrip(joined):
    store = InMemoryStore()
    state.replay(joined, store)
    for h in list(store._data.values())[:50]:
        assert KeyHistory.from_json(h.to_json()) == h


def test_redis_store_replay_matches_memory(joined):
    """Phát lại cả bảng qua RedisStore cho đúng feature như InMemoryStore (và như batch)."""
    r = fakeredis.FakeRedis()
    mem, red = InMemoryStore(), RedisStore(r, prefix="x", ttl_days=3)
    pd.testing.assert_frame_equal(state.replay(joined, red), state.replay(joined, mem), check_exact=True)
    for (key_type, key), h in mem._data.items():
        assert red.get(key_type, key) == h
    some = r.keys("x:hist:*")[0]
    assert 0 < r.ttl(some) <= 3 * 86_400
    assert red.get("uid", "khong-co") is None


def test_redis_store_update_is_atomic():
    """Nhiều luồng cùng ghi một key (cùng thời điểm): không mất lần ghi nào."""
    server = fakeredis.FakeServer()
    tx = state.normalize_tx({TIME_COL: 100, "TransactionAmt": 1.0, "card1": 7, "addr1": 1.0, "D1": 0.0})
    n_threads, n_each = 8, 25

    def work():
        store = RedisStore(fakeredis.FakeRedis(server=server))
        for _ in range(n_each):
            store.update("card1", "7", tx)

    threads = [threading.Thread(target=work) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    h = RedisStore(fakeredis.FakeRedis(server=server)).get("card1", "7")
    assert h.blk_count == n_threads * n_each
    assert h.blk_amt_sum == pytest.approx(n_threads * n_each)


def test_redis_prediction_log():
    log = RedisPredictionLog(fakeredis.FakeRedis(), ttl_days=1)
    assert log.get(1) is None
    log.put(1, {"score": 0.25, "is_fraud": False, "threshold": 0.3, "model_version": "v"})
    assert log.get(1)["score"] == 0.25
    assert log.set_label(1, True) and not log.set_label(1, False)
    assert log.get(1)["label"] is True
