"""PSI và mốc drift (giai đoạn 5): công thức, chia bin, lưu / đọc mốc, cửa sổ trượt ở API."""
from __future__ import annotations

import math
import threading

import numpy as np
import pandas as pd
import pytest

from src.api.service import raw_frame
from src.data.schema import TARGET_COL
from src.monitoring import drift
from src.monitoring.drift import DriftMonitor, FeatureReference


def test_psi_is_zero_for_identical_distributions():
    p = np.array([0.2, 0.3, 0.5])
    assert drift.psi(p, p) == 0.0


def test_psi_hand_computed():
    e = np.array([0.5, 0.5])
    a = np.array([0.8, 0.2])
    want = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    assert drift.psi(e, a) == pytest.approx(want)
    assert drift.psi(e, a) == pytest.approx(drift.psi(a, e))  # PSI đối xứng


def test_psi_clips_empty_bins_and_checks_shape():
    v = drift.psi(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    assert math.isfinite(v) and v > 1  # bin rỗng ở mốc -> chặn bằng eps, PSI lớn nhưng hữu hạn
    with pytest.raises(ValueError):
        drift.psi(np.array([0.5, 0.5]), np.array([1.0]))


def test_fit_reference_quantile_bins():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=10_000)})
    df.loc[:499, "x"] = np.nan
    ref = drift.fit_reference(df, ["x"], bins=10)["x"]
    assert ref.edges[0] == -math.inf and ref.edges[-1] == math.inf
    assert ref.n_bins == 10 and len(ref.expected) == 11
    assert sum(ref.expected) == pytest.approx(1.0)
    assert ref.expected[-1] == pytest.approx(0.05)  # bin NaN
    np.testing.assert_allclose(ref.expected[:-1], 0.095, atol=0.002)  # phân vị -> bin gần đều


def test_fit_reference_merges_tied_edges():
    df = pd.DataFrame({"c": [1.0] * 80 + [2.0] * 10 + [3.0] * 10})
    ref = drift.fit_reference(df, ["c"], bins=10)["c"]
    assert ref.edges == [-math.inf, 1.0, 2.0, math.inf]  # biên là giá trị thật, trùng thì gộp
    assert ref.expected == pytest.approx([0.0, 0.8, 0.2, 0.0])


def test_fit_reference_rejects_bad_input():
    with pytest.raises(ValueError):
        drift.fit_reference(pd.DataFrame({"s": ["a", "b"]}), ["s"])
    with pytest.raises(ValueError):
        drift.fit_reference(pd.DataFrame({"x": [1.0]}), ["y"])
    with pytest.raises(ValueError):
        drift.fit_reference(pd.DataFrame({"x": []}), ["x"])


def test_bin_proportions_edges_are_left_closed():
    ref = FeatureReference("x", [-math.inf, 0.0, 1.0, math.inf], [0.25, 0.25, 0.25, 0.25])
    p = drift.bin_proportions(pd.Series([-1.0, 0.0, 0.5, 1.0, np.nan]), ref)
    np.testing.assert_allclose(p, [0.2, 0.4, 0.2, 0.2])
    assert drift.bin_proportions(pd.Series([], dtype="float64"), ref).sum() == 0


def test_drift_report_levels():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.exponential(size=5000)})
    ref = drift.fit_reference(train, ["a", "b"])
    same = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.exponential(size=2000)})
    shifted = pd.DataFrame({"a": rng.normal(loc=1.0, size=2000), "b": rng.exponential(size=2000) * 1.05})
    rep = drift.drift_report(ref, same)
    assert set(rep["level"]) == {"ok"} and list(rep.columns) == ["feature", "psi", "level", "n"]
    rep = drift.drift_report(ref, shifted).set_index("feature")
    assert rep.loc["a", "level"] == "alert" and rep.loc["a", "psi"] > 0.2
    assert rep.loc["b", "level"] == "ok"
    assert rep.index[0] == "a"  # sắp theo PSI giảm dần
    assert drift.level(0.15) == "warn" and drift.level(0.05) == "ok" and drift.level(0.2) == "alert"


def test_save_and_read_reference(tmp_path):
    ref = drift.fit_reference(pd.DataFrame({"x": np.arange(100.0)}), ["x"], bins=4)
    path = drift.save_reference(ref, tmp_path / "sub" / drift.REFERENCE_FILE, {"model_run_id": "r1"})
    text = path.read_text()
    assert "Infinity" not in text and '"inf"' in text  # JSON chuẩn, không có giá trị vô cực
    back, meta = drift.read_reference(path)
    assert back["x"].edges == ref["x"].edges and back["x"].expected == ref["x"].expected
    assert meta == {"model_run_id": "r1"}
    assert drift.load_reference(path)["x"].n_bins == 4


def test_read_reference_rejects_broken_file(tmp_path):
    path = tmp_path / "ref.json"
    path.write_text('{"format_version": 99, "features": {}}')
    with pytest.raises(ValueError):
        drift.read_reference(path)
    path.write_text('{"format_version": 1, "features": {"x": {"name": "x", "edges": ["-inf", "inf"], '
                    '"expected": [1.0]}}}')
    with pytest.raises(ValueError):
        drift.read_reference(path)


def test_missing_ratio_matches_api(raw_transaction):
    """Tỉ lệ thiếu tính theo batch bằng tỉ lệ API tính cho từng giao dịch."""
    raw = raw_transaction.drop(columns=[TARGET_COL]).head(20)
    batch = drift.missing_ratio(raw)
    for i, row in enumerate(raw.to_dict("records")):
        _, online = raw_frame({k: (None if v != v else v) for k, v in row.items()})
        assert batch.iloc[i] == pytest.approx(online)


# ---- DriftMonitor ---------------------------------------------------------------------------------

@pytest.fixture
def monitor_ref():
    rng = np.random.default_rng(2)
    train = pd.DataFrame({"TransactionAmt": rng.lognormal(4, 1, 5000), drift.SCORE: rng.beta(1, 20, 5000)})
    return drift.fit_reference(train, ["TransactionAmt", drift.SCORE])


def test_monitor_needs_min_samples_and_slides(monitor_ref):
    rng = np.random.default_rng(3)
    mon = DriftMonitor(monitor_ref, window=500, min_samples=100)
    for v in rng.lognormal(4, 1, 99):
        mon.observe({"TransactionAmt": v, drift.SCORE: 0.01})
    assert mon.psi() == {} and mon.n_samples() == 99
    for v in rng.lognormal(4, 1, 401):
        mon.observe({"TransactionAmt": v, drift.SCORE: float(rng.beta(1, 20))})
    before = mon.psi()
    assert set(before) == {"TransactionAmt", drift.SCORE} and before["TransactionAmt"] < 0.1
    for v in rng.lognormal(4, 1, 500) * 5:  # số tiền tăng 5 lần, đẩy hết dữ liệu cũ ra khỏi cửa sổ
        mon.observe({"TransactionAmt": v, drift.SCORE: float(rng.beta(1, 20))})
    after = mon.psi()
    assert mon.n_samples() == 500
    assert after["TransactionAmt"] > 1.0 and after[drift.SCORE] < 0.2


def test_monitor_treats_absent_or_bad_values_as_nan(monitor_ref):
    mon = DriftMonitor(monitor_ref, window=10, min_samples=5)
    for _ in range(10):
        mon.observe({"TransactionAmt": "abc"})
    # toàn NaN, trong khi mốc không có NaN -> PSI rất lớn
    assert mon.psi()["TransactionAmt"] > 5 and mon.psi()[drift.SCORE] > 5


def test_monitor_concurrent_observe(monitor_ref):
    mon = DriftMonitor(monitor_ref, window=10_000, min_samples=1)

    def work():
        for _ in range(1000):
            mon.observe({"TransactionAmt": 50.0, drift.SCORE: 0.01})
            mon.psi() if _ % 200 == 0 else None

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert mon.n_samples() == 4000


def test_monitor_rejects_bad_window(monitor_ref):
    with pytest.raises(ValueError):
        DriftMonitor(monitor_ref, window=0)
    assert DriftMonitor(monitor_ref, window=50, min_samples=100).min_samples == 50
