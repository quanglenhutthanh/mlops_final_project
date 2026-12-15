"""Script phát lại (`scripts/replay.py`): đọc dữ liệu, làm lệch, nhịp gửi, nhãn, và chạy qua API thật.

API chạy trong tiến trình bằng `TestClient` (mô hình nhỏ của `tests/test_api.py`), không cần Docker.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts import replay as rp
from src.api import metrics as m
from src.api.app import create_app
from src.api.service import FraudService
from src.data import ingest
from src.data.schema import TARGET_COL, TIME_COL
from src.features.state import InMemoryStore
from src.pipeline import DATA_STEPS, run
from tests.test_api import served  # noqa: F401  (fixture mô hình nhỏ dùng chung)


class _Adapter:
    """Bọc TestClient theo giao diện `replay.Client`."""

    def __init__(self, client: TestClient) -> None:
        self.c = client

    def post(self, path, body):
        res = self.c.post(path, json=body)
        return res.status_code, res.json()

    def get(self, path):
        res = self.c.get(path)
        return res.status_code, res.json()


@pytest.fixture
def api(served):  # noqa: F811
    svc = FraudService.from_artifacts(served[0], InMemoryStore())
    with TestClient(create_app(svc)) as c:
        yield c


def _metric(client: TestClient, name: str, **labels) -> float:
    return client.app.state.metrics.registry.get_sample_value(name, labels) or 0.0


def test_to_records_is_json_ready(raw_dir):
    df = rp.load_transactions(raw_dir)
    assert df[TIME_COL].is_monotonic_increasing and TARGET_COL in df.columns
    records, labels = rp.to_records(df.head(50))
    assert len(records) == len(labels) == 50 and TARGET_COL not in records[0]
    assert set(labels) <= {True, False}
    for rec in records:
        for v in rec.values():
            assert v is None or type(v) in (int, float, str)
            assert not (isinstance(v, float) and math.isnan(v))


def test_apply_drift_modes():
    rec = {"TransactionAmt": 10.0, "V1": 1.0, "V339": 2.0, "C1": 3.0}
    out = rp.apply_drift(rec, 1, ("amount", "missing"), 4.0)
    assert out == {"TransactionAmt": 40.0, "V1": None, "V339": None, "C1": 3.0}
    assert rec["TransactionAmt"] == 10.0  # không sửa bản gốc
    assert rp.apply_drift(rec, 0, ("invalid",), 1.0)["TransactionAmt"] == -1.0
    assert rp.apply_drift(rec, 1, ("invalid",), 1.0)["TransactionAmt"] == 10.0


def test_replay_through_api_sends_predictions_and_feedback(api, raw_dir):
    records, labels = rp.to_records(rp.load_transactions(raw_dir).head(300))
    stats = rp.replay_records(_Adapter(api), records, labels, progress_every=0, log=lambda _: None)
    s = stats.summary()
    assert s["sent"] == 300 and s["predict_status"] == {200: 300}
    assert s["feedback_status"] == {200: 300}
    # số đo của API khớp với những gì script đã gửi
    assert _metric(api, m.PREDICTION_SCORE + "_count") == 300
    assert _metric(api, m.PREDICTIONS_FLAGGED) == stats.flagged
    for outcome in ("tp", "fp", "fn", "tn"):
        assert _metric(api, m.FEEDBACK_TOTAL, outcome=outcome) == stats.outcomes[outcome]
    assert sum(stats.outcomes.values()) == 300


def test_replay_drift_invalid_and_warmup(api, raw_dir):
    records, labels = rp.to_records(rp.load_transactions(raw_dir).head(120))
    stats = rp.replay_records(_Adapter(api), records[20:], labels[20:], drift=("invalid",), drift_after=50,
                              feedback=False, warmup=records[:20], progress_every=0, log=lambda _: None)
    assert stats.warmup == 20 and stats.predict_status["warmup_200"] == 20
    n_invalid = len([i for i in range(50, 100) if i % rp.INVALID_EVERY == 0])
    assert stats.predict_status[422] == n_invalid and stats.predict_status[200] == 100 - n_invalid
    assert not stats.feedback_status
    assert _metric(api, m.ERRORS_TOTAL, endpoint="/predict", kind="invalid_input") == n_invalid


def test_replay_paces_requests_and_delays_feedback():
    """Đồng hồ giả: 4 giao dịch ở nhịp 2 gd/s; nhãn gửi sau 1 giây."""
    now = [0.0]
    calls: list[tuple[float, str]] = []

    class Fake:
        def post(self, path, body):
            calls.append((now[0], path))
            if path == "/predict":
                return 200, {"transaction_id": body["TransactionID"], "is_fraud": False}
            return 200, {"status": "ok"}

        def get(self, path):
            return 200, {}

    def sleep(dt):
        now[0] += dt

    records = [{"TransactionID": i} for i in range(4)]
    stats = rp.replay_records(Fake(), records, [False, True, None, False], rate=2.0, feedback_delay=1.0,
                              clock=lambda: now[0], sleep=sleep, progress_every=0, log=lambda _: None)
    predict_times = [t for t, p in calls if p == "/predict"]
    assert predict_times == pytest.approx([0.0, 0.5, 1.0, 1.5])
    feedback_times = [t for t, p in calls if p == "/feedback"]
    assert len(feedback_times) == 3  # giao dịch không có nhãn thì không gửi
    assert feedback_times[0] == pytest.approx(1.0) and feedback_times[-1] == pytest.approx(2.5)
    assert stats.outcomes == {"tn": 2, "fn": 1}


def test_load_transactions_from_snapshot_parts(data_cfg):
    assert run(data_cfg, DATA_STEPS) == 0
    snap = ingest.snapshot_dir(data_cfg)
    full = rp.load_transactions(snap, "all")
    parts = {p: rp.load_transactions(snap, p) for p in ("train", "validation", "test")}
    assert sum(len(p) for p in parts.values()) == len(full)
    assert parts["train"][TIME_COL].max() < parts["validation"][TIME_COL].min()
    assert parts["validation"][TIME_COL].max() < parts["test"][TIME_COL].min()
    np.testing.assert_array_equal(
        pd.concat(parts.values())[TIME_COL].to_numpy(), full[TIME_COL].to_numpy())


def test_parse_args_and_main_errors(tmp_path):
    with pytest.raises(SystemExit):
        rp.parse_args(["--drift", "amount,nope"])
    with pytest.raises(SystemExit):
        rp.parse_args(["--rate", "-1"])
    args = rp.parse_args(["--drift", "amount,missing", "--rate", "0"])
    assert args.drift == "amount,missing" and args.rate == 0 and args.feedback
    # không có dữ liệu -> mã 2; API không chạy -> mã 2
    assert rp.main(["--data", str(tmp_path / "không-có"), "--url", "http://127.0.0.1:9"]) == 2


def test_main_returns_2_when_api_unreachable(raw_dir):
    assert rp.main(["--data", str(raw_dir), "--url", "http://127.0.0.1:9", "--limit", "5"]) == 2
