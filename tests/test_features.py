"""Chặng feature (giai đoạn 2): tiền xử lý, feature theo batch, feature từng giao dịch.

Ba nhóm kiểm tra chính:
- Tương đương với `pilot/features.py` và `common/preprocess.py` (chuyển code không làm sai gì).
- Bản từng giao dịch (`state.replay`) ra cùng kết quả với bản batch (`build.past_features`).
- Không dùng dữ liệu tương lai; bước cần fit chỉ học từ train.

Test `realdata` so với pilot trên `cache/train.pkl` (chỉ chạy với `pytest -m realdata`).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config
from src.features import build, state
from src.features.preprocess import BasePreprocessor
from src.pipeline import DATA_STEPS, run

EXACT_TOL_COLS = ("amt_mean_prev", "amt_ratio_prev")  # tổng số tiền cộng khác thứ tự -> lệch <= 1 ulp float32


# ---- Dữ liệu ---------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def fe_full(joined, cfg) -> pd.DataFrame:
    """Bảng giả lập đã nối, ép kiểu và thêm feature không cần fit."""
    return build.stateless_features(joined, cfg.features)


def _tiny() -> pd.DataFrame:
    """Bảng dựng tay: trùng giây cùng key, giá trị mới xuất hiện trong khối, addr1 thiếu, D1 thiếu."""
    d = 86_400
    rows = [
        # dt,          amt,  card1, addr1,  D1,    P_email
        (d,            10.0, 1,     100.0,  0.0,   "a"),
        (d + 3600,     20.0, 1,     100.0,  0.0,   "b"),
        (d + 3600,     30.0, 1,     100.0,  0.0,   "c"),     # trùng giây với dòng trên
        (d + 7200,     40.0, 1,     np.nan, 0.0,   "c"),     # addr1 thiếu -> uid khác ("1_nan_1.0")
        (2 * d,        50.0, 1,     100.0,  1.0,   np.nan),  # cùng uid với dòng 0 (ngày 2 - D1 1 = 1)
        (2 * d,        60.0, 2,     100.0,  np.nan, "a"),    # D1 thiếu -> không có uid
    ]
    cols = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1", "P_emaildomain"]
    df = pd.DataFrame(rows, columns=cols)
    df["TransactionID"] = np.arange(len(df))
    df["R_emaildomain"] = np.nan
    df["DeviceInfo"] = np.nan
    df["dist1"] = np.nan
    for c in ("TransactionAmt", "addr1", "D1", "dist1"):
        df[c] = df[c].astype("float32")
    for c in ("P_emaildomain", "R_emaildomain", "DeviceInfo"):
        df[c] = df[c].astype(object)
    return df


def _assert_past_equal(batch: pd.DataFrame, online: pd.DataFrame) -> None:
    assert list(batch.columns) == list(online.columns)
    assert (batch.dtypes == "float32").all() and (online.dtypes == "float32").all()
    for c in batch.columns:
        a, b = batch[c].to_numpy(), online[c].to_numpy()
        if c.endswith(EXACT_TOL_COLS):
            np.testing.assert_allclose(b, a, rtol=1e-6, equal_nan=True, err_msg=c)
        else:
            np.testing.assert_array_equal(b, a, err_msg=c)


# ---- Cấu hình và fixture -----------------------------------------------------------------------

def test_feature_config_matches_combo_4(cfg):
    f = cfg.features
    assert f.set_name == "combo_4_all_v_reduce"
    assert f.past_keys == ("uid", "card1")
    assert f.freq_cols == build.FREQ_COLS
    assert f.vreduce.enabled and f.vreduce.threshold == 0.9
    assert len(build.fe_columns(f)) == 24  # 5 theo dòng + 9 theo uid + 10 theo card1


def test_fixture_supports_past_features(raw_transaction):
    """Có card1 lặp lại và D1 đủ để uid có lịch sử; có cột mà FreqEncoder cần."""
    tx = raw_transaction
    assert tx["card1"].duplicated().sum() > len(tx) // 2
    assert tx["D1"].notna().mean() > 0.9
    present = set(tx.columns) | {"DeviceInfo", "id_30", "id_31", "id_33"}  # 4 cột này ở identity
    assert set(build.FREQ_COLS) <= present


# ---- Tương đương với pilot / common ---------------------------------------------------------------

@pytest.mark.parametrize("name", ["time_features", "amount_features", "past_features"])
def test_stateless_features_match_pilot(joined, name):
    pilot = pytest.importorskip("pilot.features")
    ours, theirs = getattr(build, name)(joined), getattr(pilot, name)(joined)
    pd.testing.assert_frame_equal(ours, theirs, check_exact=True)


def test_make_uid_matches_pilot_and_online(joined):
    pilot = pytest.importorskip("pilot.features")
    uid = build.make_uid(joined)
    pd.testing.assert_series_equal(uid, pilot.make_uid(joined))
    online = [build.uid_from_values(r.card1, r.addr1, r.D1, r.TransactionDT) for r in joined.itertuples()]
    assert [None if pd.isna(u) else u for u in uid] == online
    assert uid.isna().sum() == joined["D1"].isna().sum() > 0
    assert uid.str.contains("_nan_").any()  # addr1 thiếu vẫn có uid


def test_base_preprocessor_matches_common(joined):
    common = pytest.importorskip("common.preprocess")
    train, valid = joined.iloc[:700], joined.iloc[700:]
    ours, theirs = BasePreprocessor().fit(train), common.BasePreprocessor().fit(train)
    assert ours.feature_cols == theirs.feature_cols and ours.cat_cols == theirs.cat_cols
    pd.testing.assert_frame_equal(ours.transform(valid), theirs.transform(valid), check_exact=True)


def test_fe_pipeline_matches_pilot(fe_full, cfg):
    pilot = pytest.importorskip("pilot.features")
    train, valid = fe_full.iloc[:800], fe_full.iloc[800:]
    ours = build.FEPipeline.from_config(cfg).fit(train)
    theirs = pilot.FEPipeline(build.fe_columns(cfg.features), freq=True, vreduce=True).fit(train)
    assert ours.vred.keep == theirs.vred.keep
    for part in (train, valid):
        pd.testing.assert_frame_equal(ours.transform(part), theirs.transform(part), check_exact=True)


# ---- Feature theo dòng ---------------------------------------------------------------------------

def test_amount_features_known_values():
    df = pd.DataFrame({"TransactionAmt": np.array([49.95, 12.345, 100.0, 0.251], dtype="float32")})
    out = build.amount_features(df)
    assert out["fe_amt_decimals"].tolist() == [2, 3, 0, 3]
    np.testing.assert_allclose(out["fe_amt_cents"], [0.95, 0.345, 0.0, 0.251], atol=1e-6)
    np.testing.assert_allclose(out["fe_amt_log"], np.log1p([49.95, 12.345, 100.0, 0.251]), rtol=1e-6)


def test_time_features_known_values():
    df = pd.DataFrame({"TransactionDT": [86_400, 86_400 + 5 * 3600 + 59, 8 * 86_400 - 1]})
    out = build.time_features(df)
    assert out["fe_hour"].tolist() == [0, 5, 23]
    assert out["fe_dow"].tolist() == [1, 1, 0]


# ---- Feature chỉ-quá-khứ: giá trị tính tay ------------------------------------------------------

def test_past_features_hand_computed():
    out = build.past_features(_tiny())
    c, u = "fe_card1_", "fe_uid_"
    nan = np.nan
    expected = {
        f"{c}cnt_prev": [0, 1, 1, 3, 4, 0],
        f"{c}dt_since_prev": [nan, 1, 1, 1, 22, nan],
        f"{c}amt_mean_prev": [nan, 10, 10, 20, 25, nan],
        f"{c}amt_ratio_prev": [nan, 2, 3, 2, 2, nan],
        f"{c}days_since_first": [nan, 1 / 24, 1 / 24, 2 / 24, 1, nan],
        f"{c}nuniq_prev_P_emaildomain": [0, 1, 1, 3, 3, 0],
        f"{c}nuniq_prev_addr1": [0, 1, 1, 1, 1, 0],
        f"{c}nuniq_prev_R_emaildomain": [0, 0, 0, 0, 0, 0],
        f"{u}cnt_prev": [0, 1, 1, 0, 3, nan],
        f"{u}dt_since_prev": [nan, 1, 1, nan, 23, nan],
        f"{u}amt_mean_prev": [nan, 10, 10, nan, 20, nan],
        f"{u}amt_ratio_prev": [nan, 2, 3, nan, 2.5, nan],
        f"{u}days_since_first": [nan, 1 / 24, 1 / 24, nan, 1, nan],
        f"{u}nuniq_prev_P_emaildomain": [0, 1, 1, 0, 3, nan],
    }
    for col, values in expected.items():
        np.testing.assert_allclose(out[col], values, rtol=1e-6, equal_nan=True, err_msg=col)


def test_tiny_frame_online_equals_batch():
    df = _tiny()
    _assert_past_equal(build.past_features(df), state.replay(df))
    # đảo thứ tự hai dòng trùng giây cùng key: kết quả từng dòng không đổi
    swapped = df.iloc[[0, 2, 1, 3, 5, 4]]
    pd.testing.assert_frame_equal(state.replay(swapped).loc[df.index], state.replay(df))


# ---- Batch == từng giao dịch ---------------------------------------------------------------------

def test_batch_features_equal_online_replay(joined):
    """build.past_features (batch) == state.replay (từng dòng) trên mọi dòng, kể cả trùng giây."""
    assert joined["TransactionDT"].duplicated().any()
    _assert_past_equal(build.past_features(joined), state.replay(joined))


def test_online_independent_of_order_within_same_second(joined):
    rng = np.random.default_rng(0)
    shuffled = (joined.assign(_r=rng.random(len(joined)))
                .sort_values(["TransactionDT", "_r"]).drop(columns="_r"))
    assert not shuffled.index.equals(joined.index)
    pd.testing.assert_frame_equal(state.replay(shuffled).loc[joined.index], state.replay(joined))


def test_replay_keeps_history_in_store(joined):
    store = state.InMemoryStore()
    state.replay(joined, store)
    tx = joined.iloc[-1].to_dict()
    tx["TransactionDT"] += 3600
    feats = state.compute_past_features(tx, store)
    k = state.tx_keys(tx)["card1"]
    assert feats["fe_card1_cnt_prev"] == (joined["card1"].astype(str) == k).sum()
    assert feats["fe_card1_dt_since_prev"] == pytest.approx(1.0)


def test_online_accepts_json_float64(joined):
    """Số float64 (như JSON của API) cho cùng feature với hàng float32 của dữ liệu train."""
    store_a, store_b = state.InMemoryStore(), state.InMemoryStore()
    for rec in joined[list(state.REPLAY_COLS)].head(300).to_dict("records"):
        as_json = json.loads(json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else
                                             float(np.float64(np.float32(v)).round(6)) if isinstance(v, float)
                                             else v) for k, v in rec.items()}))
        fa, fb = state.compute_past_features(rec, store_a), state.compute_past_features(as_json, store_b)
        assert fa == pytest.approx(fb, nan_ok=True)
        state.update_history(rec, store_a)
        state.update_history(as_json, store_b)


def test_key_history_blocks_and_out_of_order():
    h = state.KeyHistory()
    assert h.past_view(10) == (0, 0.0, None, {})
    h.add(10, 1.0, {"P_emaildomain": "a"})
    h.add(10, 2.0, {"P_emaildomain": "b"})
    assert h.past_view(10) == (0, 0.0, None, {})                      # cùng giây: chưa có quá khứ
    assert h.past_view(11) == (2, 3.0, 10, {"P_emaildomain": 2})
    h.add(20, 4.0, {"P_emaildomain": "a"})
    assert h.past_view(20) == (2, 3.0, 10, {"P_emaildomain": 2})
    assert h.past_view(21) == (3, 7.0, 20, {"P_emaildomain": 2})      # "a" đã thấy, không đếm lại
    with pytest.raises(state.OutOfOrderError):
        h.past_view(15)
    with pytest.raises(state.OutOfOrderError):
        h.add(15, 1.0, {})


def test_missing_uid_not_recorded():
    df = _tiny()
    store = state.InMemoryStore()
    state.replay(df, store)
    assert {k for k, _ in store._data} == {"uid", "card1"}
    assert len(store) == 2 + 2  # uid: "1_100.0_1.0", "1_nan_1.0"; card1: "1", "2"
    assert state.tx_keys(df.iloc[5].to_dict()) == {"uid": None, "card1": "2"}


# ---- Không dùng dữ liệu tương lai ---------------------------------------------------------------

def test_past_features_ignore_future_rows(joined):
    """Đổi giá trị các dòng sau dòng i không làm đổi feature của dòng i."""
    dt = joined["TransactionDT"].to_numpy()
    cuts = [k for k in (100, 400, 700, 950) if dt[k - 1] < dt[k]]
    assert cuts
    base = build.past_features(joined)
    for k in cuts:
        future = joined.copy()
        future.loc[future.index[k:], "TransactionAmt"] *= 7
        future.loc[future.index[k:], "P_emaildomain"] = "future.com"
        future.loc[future.index[k:], "D1"] = 0.0
        pd.testing.assert_frame_equal(build.past_features(future).iloc[:k], base.iloc[:k])
        pd.testing.assert_frame_equal(build.past_features(joined.iloc[:k]), base.iloc[:k])


def test_past_features_require_sorted(joined):
    with pytest.raises(ValueError):
        build.past_features(joined.iloc[::-1])
    with pytest.raises(ValueError):
        state.replay(joined.iloc[::-1])


# ---- Bước cần fit: chỉ học từ train --------------------------------------------------------------

def test_pipeline_fits_only_on_train(fe_full, cfg):
    """FEPipeline fit trên train; giá trị chỉ có ở validation thành NaN / tần suất 0."""
    train, valid = fe_full.iloc[:700], fe_full.iloc[700:].copy()
    pipe = build.FEPipeline.from_config(cfg).fit(train)
    valid.loc[valid.index[:5], "ProductCD"] = "Z"
    valid.loc[valid.index[:5], "card1"] = 99_999
    X = pipe.transform(valid)
    assert X["ProductCD"].iloc[:5].isna().all()
    assert (X["fe_freq_card1"].iloc[:5] == 0).all()
    no_device = valid["DeviceInfo"].isna().to_numpy()
    assert X["fe_freq_DeviceInfo"].isna().to_numpy().tolist() == no_device.tolist()
    expected = train["card1"].value_counts() / len(train)
    pd.testing.assert_series_equal(pipe.freq.maps["card1"], expected)
    # đổi toàn bộ validation không làm đổi bộ đã fit
    noisy = fe_full.copy()
    noisy.loc[noisy.index[700:], [c for c in noisy.columns if c.startswith("V")]] = 0.0
    again = build.FEPipeline.from_config(cfg).fit(noisy.iloc[:700])
    assert again.to_dict() == pipe.to_dict()


def test_vreducer_drops_correlated_v_columns(fe_full):
    vr = build.VReducer().fit(fe_full)
    assert len(vr.v_cols) == 339
    assert 0 < len(vr.keep) < 339
    assert vr.keep[0] == "V1"
    assert vr.keep == [c for c in vr.v_cols if c in set(vr.keep)]  # giữ thứ tự V1..V339
    assert set(vr.keep) | set(vr.drop) == set(vr.v_cols)


def test_feature_names_order(fe_full, cfg):
    pipe = build.FEPipeline.from_config(cfg).fit(fe_full.iloc[:800])
    names = pipe.feature_names
    fe = build.fe_columns(cfg.features)
    freq = [f"fe_freq_{c}" for c in cfg.features.freq_cols]
    base = [c for c in fe_full.columns
            if not c.startswith("fe_") and c not in ("TransactionID", "isFraud", "TransactionDT")
            and c not in set(pipe.vred.drop)]
    assert names == base + fe + freq
    assert len(names) == 431 - len(pipe.vred.drop) + 24 + 13
    assert list(pipe.transform(fe_full.iloc[800:]).columns) == names


def test_fe_pipeline_save_load_roundtrip(fe_full, cfg, tmp_path):
    pipe = build.FEPipeline.from_config(cfg).fit(fe_full.iloc[:800])
    p1, p2 = pipe.save(tmp_path / "a.json"), pipe.save(tmp_path / "b.json")
    assert p1.read_bytes() == p2.read_bytes()
    loaded = build.FEPipeline.load(p1)
    assert loaded.feature_names == pipe.feature_names
    for part in (fe_full.iloc[:800], fe_full.iloc[800:]):
        pd.testing.assert_frame_equal(loaded.transform(part), pipe.transform(part), check_exact=True)
    d = json.loads(p1.read_text(encoding="utf-8"))
    d["format_version"] = 999
    with pytest.raises(ValueError):
        build.FEPipeline.from_dict(d)


def test_fe_pipeline_requires_extra_cols(joined, cfg):
    with pytest.raises(ValueError, match="stateless_features"):
        build.FEPipeline.from_config(cfg).fit(joined)


# ---- Bước features của pipeline ------------------------------------------------------------------

def test_feature_step_writes_and_is_idempotent(data_cfg):
    assert run(data_cfg, (*DATA_STEPS, "features")) == 0
    out = next(p for p in data_cfg.paths.features_dir.iterdir() if p.is_dir())
    m = json.loads((out / build.FEATURES_MANIFEST).read_text(encoding="utf-8"))
    assert m["columns"] == build.fe_columns(data_cfg.features) and m["n_rows"] == 1000
    state_before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    assert run(data_cfg, ("features",)) == 0
    assert {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()} == state_before
    frame = build.load_feature_frame(data_cfg)
    assert frame.shape == (1000, 434 + 24)
    assert frame["fe_card1_cnt_prev"].notna().all()


def test_feature_step_refuses_unvalidated_snapshot(data_cfg):
    assert run(data_cfg, ("ingest",)) == 0
    assert run(data_cfg, ("features",)) == 2
    assert not data_cfg.paths.features_dir.exists() or not any(data_cfg.paths.features_dir.iterdir())


# ---- Dữ liệu thật (pytest -m realdata) -----------------------------------------------------------

@pytest.mark.realdata
def test_real_data_matches_pilot_combo_4():
    """Trên cache/train.pkl của pilot: 24 cột fe_* và ma trận 330 cột (chia 0,8 / 0,2) bằng hệt pilot."""
    pkl = ROOT / "cache" / "train.pkl"
    if not pkl.exists():
        pytest.skip("Không có cache/train.pkl")
    pilot = pytest.importorskip("pilot.features")
    from src.data.split import time_split

    cfg = load_config(overrides={"split": {"train": 0.8, "validation": 0.2, "test": 0.0}})
    df = pd.read_pickle(pkl)
    cols = build.fe_columns(cfg.features)
    ours = build.stateless_features(df, cfg.features)
    theirs = pd.concat([pilot.time_features(df), pilot.amount_features(df), pilot.past_features(df)], axis=1)
    pd.testing.assert_frame_equal(ours[cols], theirs[cols], check_exact=True)
    _assert_past_equal(ours[build.past_columns()], state.replay(df))

    train, valid, _ = time_split(ours, cfg.split)
    assert len(train) == int(len(df) * 0.8)
    pipe = build.FEPipeline.from_config(cfg).fit(train)
    ref = pilot.FEPipeline(cols, freq=True, vreduce=True).fit(train)
    assert len(pipe.feature_names) == 330 and len(pipe.vred.drop) == 138
    for part in (train, valid):
        pd.testing.assert_frame_equal(pipe.transform(part), ref.transform(part), check_exact=True)
