"""Bộ feature `kaggle_263_magic`: bản batch (`kaggle`) và sổ cập nhật theo từng giao dịch (`kaggle_state`).

Ba nhóm kiểm tra chính:
- Bản batch làm đúng công thức của notebook (so với cách tính độc lập bằng pandas trên dữ liệu giả lập).
- Sổ từng giao dịch dùng cùng công thức: ghi hết bảng thì bằng batch; `replay` bằng batch của các dòng đã đến.
- Bản batch CÓ nhìn tương lai (đúng như notebook), `replay` thì không; không bản nào dùng nhãn.

Khớp từng số với `pilot/08_kaggle_pipeline.py` trên dữ liệu thật được ghi ở `pilot/08_report.md`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.features import build
from src.features import kaggle as K
from src.features import kaggle_state as S
from src.model import evaluate as ev
from src.model import train as tr
from src.pipeline import DATA_STEPS, run
from tests.conftest import make_data_cfg

SMALL_MODEL = {"params": {"n_estimators": 60, "min_child_samples": 10}, "early_stopping": {"rounds": 10}}
OPEN_GATE = {"min_pr_auc": 0.0, "min_roc_auc": 0.0, "min_recall_at_precision": 0.0}

TOL = dict(rtol=1e-5, atol=1e-3)   # mean / std: sổ cộng bằng float64, pandas cộng bằng float32


@pytest.fixture(scope="module")
def fitted(joined) -> tuple[K.KaggleEncoder, pd.DataFrame, pd.DataFrame]:
    """(encoder, bảng base, feature nhóm theo batch) của dữ liệu giả lập."""
    enc = K.KaggleEncoder().fit([joined])
    base = enc.encode(joined)
    return enc, base, K.group_features(base)


def _assert_close(a: pd.DataFrame, b: pd.DataFrame) -> None:
    assert list(a.columns) == list(b.columns)
    for c in a.columns:
        np.testing.assert_allclose(a[c].to_numpy(), b[c].to_numpy(), err_msg=c, **TOL)


# ---- Tên cột ---------------------------------------------------------------------------------

def test_feature_names_match_notebook_counts():
    names, basic = K.feature_names(magic=True), K.feature_names(magic=False)
    assert len(K.RAW_COLS) == 213
    assert (len(names), len(basic)) == (263, 216)
    assert len(set(names)) == 263 and names[:216] == basic
    assert names[:3] == ["TransactionAmt", "ProductCD", "card1"] and names[-1] == "outsider15"
    assert not K.DROP_COLS & set(names)
    assert not [c for c in names if c.startswith("_k_") or c in ("uid", "day", "DT_M", "isFraud")]


def test_matrix_shape_and_dtype(joined):
    (X,), _ = K.kaggle_features([joined])
    assert list(X.columns) == K.feature_names() and len(X) == len(joined)
    assert (X.dtypes == "float32").all() and not X.isna().any().any()
    (X216,), _ = K.kaggle_features([joined], magic=False)
    pd.testing.assert_frame_equal(X216, X[K.feature_names(magic=False)])


# ---- Bản batch đúng công thức notebook ---------------------------------------------------------

def test_base_follows_notebook_cells(joined, fitted):
    _, base, _ = fitted
    day = joined["TransactionDT"].to_numpy().astype("float32") / np.float32(86_400)
    d15 = joined["D15"].to_numpy() - day                         # cell 7
    expect = np.where(np.isnan(d15), -1, d15 - np.nanmin(d15))    # cell 9: trừ min, thiếu -> -1
    np.testing.assert_allclose(base["D15"].to_numpy(), expect, rtol=1e-6)
    d1 = joined["D1"].to_numpy()                                  # D1 không đổi thành mốc ngày
    np.testing.assert_array_equal(base["D1"].to_numpy(), np.where(np.isnan(d1), -1, d1 - np.nanmin(d1)))
    # cột chuỗi: mã theo thứ tự đã sắp, thiếu -> -1
    labels = sorted(joined["ProductCD"].dropna().unique())
    assert [labels[i] for i in base["ProductCD"]] == joined["ProductCD"].tolist()
    assert (base.loc[joined["P_emaildomain"].isna().to_numpy(), "P_emaildomain"] == -1).all()
    amt = joined["TransactionAmt"].to_numpy()
    np.testing.assert_array_equal(base["cents"].to_numpy(), amt - np.floor(amt))


def test_group_features_match_independent_pandas(joined, fitted):
    _, base, G = fitted
    n = len(base)
    start = np.floor(base["TransactionDT"] / 86_400 - base["D1"])
    uid = base["card1_addr1"].astype(str) + "_" + start.astype(str)
    # uid của notebook (theo mã card1_addr1) chia nhóm giống cột key
    assert (uid.groupby(base["_k_uid"]).nunique() == 1).all() and uid.nunique() == base["_k_uid"].nunique()

    amt = base["TransactionAmt"]
    np.testing.assert_allclose(G["TransactionAmt_uid_mean"], amt.groupby(uid).transform("mean"), rtol=1e-6)
    np.testing.assert_allclose(G["TransactionAmt_uid_std"], amt.groupby(uid).transform("std").fillna(-1),
                               rtol=1e-5)
    np.testing.assert_array_equal(G["uid_FE"], (uid.map(uid.value_counts()) / n).astype("float32"))
    np.testing.assert_array_equal(G["uid_P_emaildomain_ct"],
                                  base["P_emaildomain"].groupby(uid).transform("nunique"))
    np.testing.assert_array_equal(G["card1_FE"], (base["card1"].map(base["card1"].value_counts()) / n)
                                  .astype("float32"))
    # ô thiếu (-1) không tham gia mean; nhóm toàn thiếu -> -1; tần suất của ô thiếu -> -1
    d4 = base["D4"].where(base["D4"] != -1)
    np.testing.assert_allclose(G["D4_uid_mean"], d4.groupby(uid).transform("mean").fillna(-1), rtol=1e-5)
    assert (G.loc[base["addr1"] == -1, "addr1_FE"] == -1).all() and (base["addr1"] == -1).any()


def test_batch_looks_at_later_rows(joined):
    """Đúng như notebook: thêm các giao dịch xảy ra SAU làm đổi feature của các giao dịch trước."""
    half = len(joined) // 2
    first = joined.iloc[:half]
    enc = K.KaggleEncoder().fit([joined])
    (alone,), _ = K.kaggle_features([first], encoder=enc)
    (with_later, _), _ = K.kaggle_features([first, joined.iloc[half:]], encoder=enc)
    assert (alone["TransactionAmt_uid_mean"] != with_later["TransactionAmt_uid_mean"]).mean() > 0.1
    # nhiều bảng = một bảng gộp
    (whole,), _ = K.kaggle_features([joined], encoder=enc)
    pd.testing.assert_frame_equal(with_later, whole.iloc[:half])


def test_features_do_not_use_label(joined):
    (a,), _ = K.kaggle_features([joined])
    flipped = joined.assign(isFraud=1 - joined["isFraud"])
    (b,), _ = K.kaggle_features([flipped.drop(columns=["isFraud"])])
    pd.testing.assert_frame_equal(a, b)


# ---- Encoder -----------------------------------------------------------------------------------

def test_encoder_roundtrip_and_unseen_values(joined, fitted, tmp_path):
    enc, base, _ = fitted
    loaded = K.KaggleEncoder.load(enc.save(tmp_path / "enc.json"))
    pd.testing.assert_frame_equal(loaded.encode(joined), base)

    new = joined.head(3).copy()
    new["P_emaildomain"] = "moi-hoan-toan.vn"       # tên miền chưa có trong bảng mã
    new["card1"] = 99_999                            # thẻ chưa có
    b = enc.encode(new)
    assert (b["P_emaildomain"] == -1).all() and (b["card1_addr1"] == -1).all()
    # key gom nhóm vẫn tách riêng tên miền mới, không dồn chung với ô thiếu
    assert b["_k_card1_addr1_P_emaildomain"].str.endswith("moi-hoan-toan.vn").all()

    with pytest.raises(RuntimeError):
        K.KaggleEncoder().encode(joined)
    with pytest.raises(KeyError):
        enc.encode(joined.drop(columns=["V314"]))


# ---- Sổ cập nhật theo từng giao dịch ------------------------------------------------------------

def test_ledger_after_full_history_equals_batch(fitted):
    _, base, G = fitted
    ledger = S.load_history(base)
    assert len(ledger) == len(base)
    _assert_close(S.lookup(base, ledger), G)


def test_replay_equals_batch_of_rows_so_far(fitted):
    """Feature lúc phục vụ của dòng i = công thức notebook trên i + 1 dòng đã đến."""
    _, base, _ = fitted
    R = S.replay(base)
    assert list(R.columns) == [K.spec_name(s) for s in K.group_specs()] and (R.dtypes == "float32").all()
    for i in (0, 1, 2, 50, 333, len(base) - 1):
        prefix = K.group_features(base.iloc[: i + 1])
        np.testing.assert_allclose(R.iloc[i].to_numpy(), prefix.iloc[i].to_numpy(), err_msg=str(i), **TOL)


def test_replay_differs_from_lifetime_except_last_row(fitted):
    """Lệch giữa train (cả vòng đời) và phục vụ (đến hiện tại): chỉ dòng cuối của bảng là chắc chắn trùng."""
    _, base, G = fitted
    R = S.replay(base)
    np.testing.assert_allclose(R.iloc[-1].to_numpy(), G.iloc[-1].to_numpy(), **TOL)
    assert (R["uid_FE"] != G["uid_FE"]).mean() > 0.9


def test_replay_continues_from_loaded_history(fitted):
    _, base, _ = fitted
    cut = 700
    ledger = S.load_history(base.iloc[:cut])
    tail = S.replay(base.iloc[cut:], ledger)
    pd.testing.assert_frame_equal(tail, S.replay(base).iloc[cut:])
    assert len(ledger) == len(base)


def test_first_transaction_of_new_uid_gets_features(fitted):
    _, base, _ = fitted
    ledger = S.Ledger()
    row = base.iloc[0].to_dict()
    assert ledger.features(row)["uid_P_emaildomain_ct"] == 0      # chưa ghi gì
    ledger.update(row)
    f = ledger.features(row)
    assert f["uid_FE"] == 1.0 and f["uid_P_emaildomain_ct"] == 1
    assert f["TransactionAmt_uid_mean"] == pytest.approx(row["TransactionAmt"])
    assert f["TransactionAmt_uid_std"] == -1                      # một giao dịch: chưa có độ lệch chuẩn


def test_basic_ledger_and_sort_check(fitted):
    _, base, _ = fitted
    R = S.replay(base, magic=False)
    assert list(R.columns) == [K.spec_name(s) for s in K.BASIC_SPECS]
    with pytest.raises(ValueError):
        S.replay(base.iloc[::-1])


# ---- Nối vào pipeline: config -> bước features -> train -> evaluate -------------------------------

def _kaggle_cfg(root, raw_dir, set_name="kaggle_263_magic", **features):
    return make_data_cfg(root, raw_dir, model=SMALL_MODEL, quality_gate=OPEN_GATE,
                         features={"set_name": set_name, **features})


@pytest.fixture(scope="module")
def kaggle_run(tmp_path_factory, raw_dir):
    """Chạy dữ liệu + features + train + evaluate với bộ `kaggle_263_magic` trên dữ liệu giả lập."""
    root = tmp_path_factory.mktemp("kaggle")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("FRAUD_RAW_DIR", raising=False)
        # mlflow.set_tracking_uri ghi biến này vào os.environ; setenv trước để monkeypatch trả lại như cũ
        # khi xong (nếu chỉ delenv một biến chưa có thì không có gì để hoàn lại, biến rò sang test khác)
        mp.setenv("MLFLOW_TRACKING_URI", "")
        mp.delenv("MLFLOW_TRACKING_URI")
        cfg = _kaggle_cfg(root, raw_dir)
        assert run(cfg, (*DATA_STEPS, "features")) == 0
        result = tr.run_train_step(cfg)
        gate = ev.run_evaluate_step(cfg)
    return cfg, result, gate


def test_default_set_is_unchanged(cfg):
    assert cfg.features.set_name == "combo_4_all_v_reduce" and cfg.features.kaggle_unlabeled_dir is None
    assert not build.is_kaggle_set(cfg.features)
    assert all(c.startswith("fe_") for c in build.fe_columns(cfg.features))


def test_feature_step_writes_notebook_matrix(kaggle_run, joined):
    cfg, _, _ = kaggle_run
    out = next(p for p in cfg.paths.features_dir.iterdir() if p.is_dir())
    manifest = json.loads((out / build.FEATURES_MANIFEST).read_text(encoding="utf-8"))
    cols = ["kg_" + c for c in K.feature_names()]
    assert manifest["columns"] == cols == build.fe_columns(cfg.features)
    assert manifest["looks_ahead"] is True and manifest["kaggle_unlabeled_rows"] == 0
    assert (out / build.KAGGLE_ENCODER_FILE).exists()

    frame = build.load_feature_frame(cfg)
    (expect,), _ = K.kaggle_features([joined])
    np.testing.assert_array_equal(frame[cols].to_numpy(), expect.to_numpy())


def test_model_uses_exactly_notebook_columns(kaggle_run):
    cfg, result, gate = kaggle_run
    assert result.pipeline.feature_names == ["kg_" + c for c in K.feature_names()]
    assert result.model.feature_names == result.pipeline.feature_names
    assert result.pipeline.set_name == "kaggle_263_magic" and result.pipeline.only_extra
    assert 0 <= result.valid_metrics["pr_auc"] <= 1 and gate.passed
    _, pipe, meta = tr.load_artifacts(tr.model_dir(cfg))     # pipeline lưu / nạp lại giữ nguyên cột
    assert pipe.only_extra and pipe.feature_names == result.pipeline.feature_names
    assert meta["feature_set"] == "kaggle_263_magic" and meta["n_features"] == 263


def test_asof_frame_matches_replay(kaggle_run):
    """Feature kiểu lúc phục vụ: cùng cột, cột không gom nhóm trùng batch, dòng cuối trùng hoàn toàn."""
    cfg, result, _ = kaggle_run
    life, asof = build.load_feature_frame(cfg), build.kaggle_asof_frame(cfg)
    cols = result.pipeline.feature_names
    assert list(asof.columns) == list(life.columns)
    plain = [c for c in cols if c[3:] in K.RAW_COLS]
    pd.testing.assert_frame_equal(asof[plain], life[plain])
    np.testing.assert_allclose(asof[cols].iloc[-1].to_numpy(), life[cols].iloc[-1].to_numpy(), **TOL)
    assert (asof["kg_uid_FE"] != life["kg_uid_FE"]).mean() > 0.9
    assert result.pipeline.transform(asof).shape == (len(asof), 263)


def test_basic_set_and_unlabeled_dir(tmp_path, raw_dir, joined, monkeypatch):
    """Bộ 216 cột + dữ liệu không nhãn: thống kê nhóm tính trên cả hai bảng như notebook."""
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    extra = tmp_path / "unlabeled"
    extra.mkdir()
    # chỉ lấy 300 dòng: nếu nhân đôi cả bảng thì số lần và tổng số dòng cùng gấp đôi, tần suất không đổi
    tx = pd.read_csv(raw_dir / "train_transaction.csv").drop(columns=["isFraud"]).head(300)
    tx["TransactionDT"] += int(tx["TransactionDT"].max())          # xảy ra sau snapshot
    tx["TransactionID"] += 10_000_000
    idn = pd.read_csv(raw_dir / "train_identity.csv")
    idn["TransactionID"] += 10_000_000
    tx.to_csv(extra / "test_transaction.csv", index=False)
    idn.rename(columns=lambda c: c.replace("id_", "id-")).to_csv(extra / "test_identity.csv", index=False)

    cfg = _kaggle_cfg(tmp_path, raw_dir, "kaggle_216_no_magic", kaggle_unlabeled_dir=str(extra))
    assert build.features_config_hash(cfg.features) != build.features_config_hash(
        _kaggle_cfg(tmp_path, raw_dir, "kaggle_216_no_magic").features)
    assert run(cfg, (*DATA_STEPS, "features")) == 0
    frame = build.load_feature_frame(cfg)
    cols = build.fe_columns(cfg.features)
    assert len(cols) == 216 and "kg_uid_FE" not in frame.columns
    (alone,), _ = K.kaggle_features([joined], magic=False)
    assert (frame["kg_card1_FE"].to_numpy() != alone["card1_FE"].to_numpy()).any()


def test_asof_frame_rejects_other_sets(data_cfg):
    with pytest.raises(ValueError, match="kaggle"):
        build.kaggle_asof_frame(data_cfg)
