"""Chặng dữ liệu: ingest, schema, validate, split và ba bước dữ liệu của pipeline.

Mọi test chạy trên dữ liệu giả lập (`scripts/make_fixture.py`). Test đánh dấu `realdata` đọc dữ liệu thật
và chỉ chạy khi gọi `pytest -m realdata` (cần `ieee-fraud-detection.zip` hoặc thư mục giải nén).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import make_fixture
from src.config import ROOT, SplitConfig, load_config
from src.data import ingest, schema, split, validate
from src.pipeline import DATA_STEPS, run
from tests.conftest import make_data_cfg

# ---- Dữ liệu giả lập -----------------------------------------------------------------------


def test_fixture_has_all_transaction_columns(raw_transaction):
    assert list(raw_transaction.columns) == schema.TRANSACTION_COLS


def test_fixture_has_all_identity_columns(raw_identity):
    assert list(raw_identity.columns) == schema.IDENTITY_COLS


def test_fixture_column_lists_match_schema():
    assert make_fixture.V_COLS == schema.V_COLS
    assert make_fixture.ID_COLS == schema.ID_COLS
    assert set(schema.ID_STR_COLS) == make_fixture.ID_STR_COLS


def test_fixture_basic_properties(raw_transaction, raw_identity):
    tx = raw_transaction
    assert tx["TransactionDT"].is_monotonic_increasing
    assert tx["TransactionID"].is_unique
    assert set(tx["isFraud"].unique()) == {0, 1}
    assert (tx["TransactionAmt"] > 0).all()
    assert (tx["D1"].dropna() >= 0).all()
    assert set(raw_identity["TransactionID"]) <= set(tx["TransactionID"])
    assert set(schema.KEY_COLUMNS) <= set(tx.columns)


def test_fixture_is_deterministic():
    a, _ = make_fixture.make_fixture(n_rows=50, seed=1)
    b, _ = make_fixture.make_fixture(n_rows=50, seed=1)
    assert a.equals(b)


# ---- Tiện ích ------------------------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _zip_dir(src: Path, dest: Path) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.glob("*.csv")):
            zf.write(p, arcname=p.name)
    return dest


def _copy_raw(raw_dir: Path, dest: Path) -> Path:
    dest.mkdir(parents=True)
    for p in raw_dir.glob("*.csv"):
        shutil.copy(p, dest / p.name)
    return dest


def _files_state(root: Path) -> dict[str, tuple[str, int]]:
    """Hash và mtime của mọi file dưới `root` (để kiểm tra chạy lại không đổi gì)."""
    return {str(p.relative_to(root)): (_sha(p), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


# ---- Ingest --------------------------------------------------------------------------------


def test_file_hash_matches_hashlib(raw_dir):
    path = raw_dir / "train_identity.csv"
    sha, n = ingest.file_hash(path, chunk_size=1000)
    assert sha == _sha(path)
    assert n == path.stat().st_size


def test_read_raw_joins_and_sorts(raw_dir, raw_transaction, raw_identity):
    df = ingest.read_raw(raw_dir)
    assert len(df) == len(raw_transaction)
    assert list(df.columns) == schema.TRANSACTION_COLS + schema.IDENTITY_FEATURE_COLS
    assert df["TransactionDT"].is_monotonic_increasing
    has_id = df["TransactionID"].isin(raw_identity["TransactionID"])
    assert df.loc[~has_id, schema.IDENTITY_FEATURE_COLS].isna().all().all()
    assert df.attrs["n_rows_identity"] == len(raw_identity)
    assert df.attrs["n_identity_unmatched"] == 0


def test_normalize_dtypes(joined):
    assert list(joined.columns) == schema.ALL_COLS
    for col, dtype in schema.DTYPES.items():
        assert str(joined[col].dtype) == dtype, col


def test_read_raw_renames_hyphen_identity_columns(raw_dir, tmp_path):
    src = _copy_raw(raw_dir, tmp_path / "raw")
    idn = pd.read_csv(src / "train_identity.csv")
    idn.columns = [c.replace("id_", "id-") for c in idn.columns]
    idn.to_csv(src / "train_identity.csv", index=False)
    df = ingest.read_raw(src)
    assert "id_01" in df.columns and "id-01" not in df.columns
    pd.testing.assert_frame_equal(df, ingest.read_raw(raw_dir))


def test_zip_source_equals_dir_source(raw_dir, tmp_path):
    z = _zip_dir(raw_dir, tmp_path / "raw.zip")
    pd.testing.assert_frame_equal(ingest.read_raw(z), ingest.read_raw(raw_dir))
    assert ingest.source_info(z)["files"] == ingest.source_info(raw_dir)["files"]
    assert ingest.source_info(z)["kind"] == "zip"


def test_resolve_source_order(raw_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    zipped = _zip_dir(raw_dir, tmp_path / "ieee.zip")
    cfg = make_data_cfg(tmp_path, tmp_path / "ieee")  # thư mục chưa có -> dùng file zip cùng tên
    assert ingest.resolve_source(cfg) == zipped
    _copy_raw(raw_dir, tmp_path / "ieee")  # có thư mục -> ưu tiên thư mục
    assert ingest.resolve_source(cfg) == tmp_path / "ieee"
    monkeypatch.setenv("FRAUD_RAW_DIR", str(raw_dir))  # biến môi trường ưu tiên nhất
    assert ingest.resolve_source(cfg) == raw_dir


def test_missing_source_lists_where_it_looked(tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    cfg = make_data_cfg(tmp_path, tmp_path / "khong_co")
    with pytest.raises(FileNotFoundError, match="khong_co.zip"):
        ingest.ingest(cfg)


def test_duplicate_identity_rejected(raw_dir, tmp_path):
    src = _copy_raw(raw_dir, tmp_path / "raw")
    idn = pd.read_csv(src / "train_identity.csv")
    pd.concat([idn, idn.head(1)]).to_csv(src / "train_identity.csv", index=False)
    with pytest.raises(ValueError, match="trùng"):
        ingest.read_raw(src)


def test_ingest_writes_parquet_and_manifest(data_cfg, raw_dir, joined):
    m = ingest.ingest(data_cfg)
    snap = data_cfg.paths.validated_dir / m.snapshot_id
    assert (snap / "data.parquet").exists() and (snap / "manifest.json").exists()
    assert json.loads((data_cfg.paths.validated_dir / "latest.json").read_text()) == {
        "snapshot_id": m.snapshot_id}
    assert m.n_rows == len(joined) and m.n_cols == 434
    assert m.schema_version == schema.SCHEMA_VERSION and m.split == "train"
    assert m.source["kind"] == "dir"
    assert m.source_hashes == {n: _sha(raw_dir / n) for n in ("train_transaction.csv", "train_identity.csv")}
    assert m.time_range == [int(joined["TransactionDT"].min()), int(joined["TransactionDT"].max())]
    assert m.fraud_rate == pytest.approx(joined["isFraud"].mean(), abs=1e-6)
    assert m.data["sha256"] == _sha(snap / "data.parquet")
    df, m2 = ingest.read_snapshot(snap)
    pd.testing.assert_frame_equal(df, joined)  # cùng giá trị và cùng kiểu
    assert m2 == m


def test_ingest_twice_is_noop(data_cfg):
    m1 = ingest.ingest(data_cfg)
    before = _files_state(data_cfg.paths.validated_dir)
    m2 = ingest.ingest(data_cfg)
    assert m2 == m1  # created_at giữ nguyên
    assert _files_state(data_cfg.paths.validated_dir) == before
    assert [p.name for p in data_cfg.paths.validated_dir.iterdir() if p.is_dir()] == [m1.snapshot_id]


def test_ingest_rewrites_corrupt_snapshot(data_cfg):
    m = ingest.ingest(data_cfg)
    data = data_cfg.paths.validated_dir / m.snapshot_id / "data.parquet"
    data.write_bytes(b"hong")
    ingest.ingest(data_cfg)
    assert _sha(data) == m.data["sha256"]


def test_same_input_same_parquet_bytes(raw_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    a = ingest.ingest(make_data_cfg(tmp_path / "a", raw_dir))
    b = ingest.ingest(make_data_cfg(tmp_path / "b", raw_dir))
    assert a.snapshot_id == b.snapshot_id
    assert a.data["sha256"] == b.data["sha256"]


def test_changed_source_gives_new_snapshot(raw_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    src = _copy_raw(raw_dir, tmp_path / "raw")
    cfg = make_data_cfg(tmp_path, src)
    old = ingest.ingest(cfg)
    old_state = _files_state(cfg.paths.validated_dir / old.snapshot_id)
    tx = pd.read_csv(src / "train_transaction.csv")
    tx.loc[0, "TransactionAmt"] += 1
    tx.to_csv(src / "train_transaction.csv", index=False)
    new = ingest.ingest(cfg)
    assert new.snapshot_id != old.snapshot_id
    assert _files_state(cfg.paths.validated_dir / old.snapshot_id) == old_state


def test_extra_column_dropped_and_recorded(raw_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    src = _copy_raw(raw_dir, tmp_path / "raw")
    tx = pd.read_csv(src / "train_transaction.csv")
    tx["cot_moi"] = 1
    tx.to_csv(src / "train_transaction.csv", index=False)
    m = ingest.ingest(make_data_cfg(tmp_path, src))
    assert m.extra_columns == ["cot_moi"] and m.n_cols == 434


# ---- Schema và validate --------------------------------------------------------------------


def _first_id(df: pd.DataFrame) -> pd.DataFrame:
    return df.iloc[1:].copy()


BROKEN = {
    # tên: (hàm làm hỏng bảng, mã lỗi cứng phải có)
    "drop_card1": (lambda d: d.drop(columns=["card1"]), "missing_column"),
    "drop_V5": (lambda d: d.drop(columns=["V5"]), "missing_column"),
    "target_2": (lambda d: d.assign(isFraud=d["isFraud"].astype("int64").where(d.index != 3, 2)),
                 "bad_target"),
    "target_null": (lambda d: d.assign(isFraud=d["isFraud"].astype("float64").where(d.index != 3)),
                    "null_in_key"),
    "duplicate_id": (lambda d: d.assign(TransactionID=d["TransactionID"].where(
        d.index != 5, d["TransactionID"].iloc[4])), "duplicate_id"),
    "negative_time": (lambda d: d.assign(TransactionDT=d["TransactionDT"].where(d.index != 0, -1)),
                      "bad_time"),
    "zero_amount": (lambda d: d.assign(TransactionAmt=d["TransactionAmt"].where(d.index != 7, 0.0)),
                    "bad_amount"),
    "text_amount": (lambda d: d.assign(TransactionAmt=d["TransactionAmt"].astype(object).where(
        d.index != 7, "abc")), "wrong_dtype"),
    "card1_null": (lambda d: d.assign(card1=d["card1"].astype("float64").where(d.index != 9)), "null_in_key"),
    "empty": (lambda d: d.iloc[0:0], "empty"),
    "unsorted": (lambda d: d.iloc[::-1].reset_index(drop=True), "not_sorted"),
}


@pytest.mark.parametrize("kind", sorted(BROKEN))
def test_broken_data_is_rejected(joined, kind):
    breaker, rule = BROKEN[kind]
    report = validate.validate(breaker(joined.copy()), require_sorted=True)
    assert not report.passed
    assert rule in report.rules("errors"), report.errors


def test_errors_carry_examples(joined):
    df = joined.copy()
    df.loc[3, "isFraud"] = 2
    (issue,) = [e for e in validate.validate(df).errors if e.rule == "bad_target"]
    assert issue.column == "isFraud" and issue.n_failed == 1
    assert issue.examples == [{"TransactionID": int(df.at[3, "TransactionID"]), "value": 2}]


def test_all_errors_reported_at_once(joined):
    df = joined.drop(columns=["V5"])
    df.loc[3, "isFraud"] = 2
    assert {"missing_column", "bad_target"} <= validate.validate(df).rules("errors")


def test_serving_schema_does_not_need_target(joined):
    df = joined.drop(columns=["isFraud"])
    assert validate.validate(df, require_target=False).passed
    schema.check_schema(df, require_target=False)
    schema.check_schema(df[schema.KEY_COLUMNS], require_target=False, full=False)


def test_clean_fixture_has_no_errors_or_warnings(joined):
    report = validate.validate(joined, require_sorted=True)
    assert report.passed and report.errors == [] and report.warnings == []


def test_non_strict_columns_only_warns(joined):
    rules = validate.DEFAULT_RULES.__class__(**{**validate.DEFAULT_RULES.__dict__, "strict_columns": False})
    report = validate.validate(joined.drop(columns=["V5", "id_30"]), rules=rules)
    assert report.passed
    assert {(w.rule, w.column) for w in report.warnings} >= {("missing_column", "V5"),
                                                             ("missing_column", "id_30")}
    # cột khoá vẫn là lỗi cứng
    assert "missing_column" in validate.validate(joined.drop(columns=["card1"]), rules=rules).rules("errors")


def _gap_10_days(d: pd.DataFrame) -> pd.DataFrame:
    half = len(d) // 2
    return d.assign(TransactionDT=d["TransactionDT"] + np.where(np.arange(len(d)) >= half, 10 * 86_400, 0))


WARNINGS = {
    "extra_column": lambda d: d.assign(cot_moi=1),
    "fraud_rate": lambda d: d.assign(isFraud=(np.arange(len(d)) % 2).astype("int8")),
    "unseen_category": lambda d: d.assign(ProductCD=d["ProductCD"].where(d.index != 0, "Z")),
    "time_gap": _gap_10_days,
    "negative_value": lambda d: d.assign(D1=d["D1"].where(d.index != 0, -5.0)),
    "identity_coverage": lambda d: d.assign(
        **{c: d[c].mask(np.ones(len(d), bool)) for c in schema.IDENTITY_FEATURE_COLS}),
}


@pytest.mark.parametrize("rule", sorted(WARNINGS))
def test_warnings_do_not_block(joined, rule):
    report = validate.validate(WARNINGS[rule](joined.copy()), require_sorted=True)
    assert report.passed, report.errors
    assert rule in report.rules("warnings")


def test_missing_rate_increase_vs_reference(joined):
    reference = validate.profile(joined)
    df = joined.copy()
    df.loc[: len(df) // 2, "addr1"] = np.nan
    report = validate.validate(df, reference=reference)
    assert report.passed
    assert ("missing_rate_up", "addr1") in {(w.rule, w.column) for w in report.warnings}


def test_report_is_byte_identical_on_rerun(joined, tmp_path):
    p1 = validate.write_report(validate.validate(joined), tmp_path / "a.json")
    p2 = validate.write_report(validate.validate(joined), tmp_path / "b.json")
    assert p1.read_bytes() == p2.read_bytes()
    data = json.loads(p1.read_text())
    assert data["passed"] is True and data["schema_version"] == schema.SCHEMA_VERSION
    assert set(data["profile"]) >= {"fraud_rate", "time_range", "identity_coverage", "missing_rate"}


# ---- Split ---------------------------------------------------------------------------------


def test_time_split_has_no_overlap(joined, cfg):
    spec = split.compute_split(joined, cfg.split)
    tr, va, te = split.time_split(joined, spec)
    assert tr["TransactionDT"].max() < va["TransactionDT"].min()
    assert va["TransactionDT"].max() < te["TransactionDT"].min()
    assert len(tr) + len(va) + len(te) == len(joined)
    ids = pd.concat([tr, va, te])["TransactionID"]
    assert ids.is_unique and set(ids) == set(joined["TransactionID"])
    n = len(joined)
    assert abs(len(tr) - n * cfg.split.train) <= 5
    assert abs(len(te) - n * cfg.split.test) <= 5
    assert spec.sets["train"]["n_rows"] == len(tr)


def test_ties_at_cut_go_to_later_set():
    df = pd.DataFrame({"TransactionDT": [1, 2, 3, 4, 5, 5, 5, 6, 7, 8], "isFraud": [0] * 10})
    spec = split.compute_split(df, SplitConfig(0.5, 0.3, 0.2))
    tr, va, te = split.time_split(df, spec)
    assert spec.validation_start == 5
    assert list(tr["TransactionDT"]) == [1, 2, 3, 4]
    assert spec.test_start == 7
    assert list(va["TransactionDT"]) == [5, 5, 5, 6]
    assert list(te["TransactionDT"]) == [7, 8]


def test_pilot_split_reproduced(joined):
    """Cùng dòng trong mỗi tập như pilot (pilot sắp lại bằng quicksort nên thứ tự trong khối trùng giây
    có thể khác; so sau khi xếp theo TransactionID)."""
    from common.data import time_split as pilot_time_split

    tr, va, te = split.time_split(joined, SplitConfig(0.8, 0.2, 0.0))
    p_tr, p_va = pilot_time_split(joined, valid_frac=0.2)
    assert te.empty

    def by_id(d):
        return d.sort_values("TransactionID").reset_index(drop=True)

    pd.testing.assert_frame_equal(by_id(tr), by_id(p_tr))
    pd.testing.assert_frame_equal(by_id(va), by_id(p_va))


def test_time_folds_match_pilot(joined):
    from common.data import time_folds as pilot_time_folds

    pairs = zip(split.time_folds(joined, 3), pilot_time_folds(joined, 3), strict=True)
    for (a_tr, a_va), (b_tr, b_va) in pairs:
        np.testing.assert_array_equal(a_tr, b_tr)
        np.testing.assert_array_equal(a_va, b_va)


def test_split_spec_independent_of_row_order_and_roundtrips(joined, cfg, tmp_path):
    spec = split.compute_split(joined, cfg.split)
    shuffled = joined.sample(frac=1.0, random_state=0)
    assert split.compute_split(shuffled, cfg.split) == spec
    split.write_split(spec, tmp_path / "split.json")
    assert split.read_split(tmp_path / "split.json") == spec


# ---- Pipeline (ba bước dữ liệu) ------------------------------------------------------------


def _snapshot(cfg) -> Path:
    return ingest.snapshot_dir(cfg)


def test_pipeline_data_steps_end_to_end(data_cfg):
    assert run(data_cfg, DATA_STEPS) == 0
    snap = _snapshot(data_cfg)
    for name in ("data.parquet", "manifest.json", "validation.json", "split.json"):
        assert (snap / name).exists(), name
    assert (data_cfg.paths.reports_dir / f"data_validation_{snap.name}.json").exists()
    (tr, va, te), spec = split.load_splits(data_cfg)
    assert len(tr) + len(va) + len(te) == ingest.read_manifest(snap).n_rows


def test_pipeline_rerun_changes_nothing(data_cfg):
    assert run(data_cfg, DATA_STEPS) == 0
    root = data_cfg.paths.validated_dir.parent.parent
    before = _files_state(root)
    assert run(data_cfg, DATA_STEPS) == 0
    assert _files_state(root) == before


def test_pipeline_quarantines_broken_source(raw_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    src = _copy_raw(raw_dir, tmp_path / "raw")
    tx = pd.read_csv(src / "train_transaction.csv")
    tx.loc[3, "isFraud"] = 2
    tx.to_csv(src / "train_transaction.csv", index=False)
    cfg = make_data_cfg(tmp_path, src)
    assert run(cfg, DATA_STEPS) == 1
    (q,) = [p for p in cfg.paths.quarantine_dir.iterdir() if p.is_dir()]
    report = validate.read_report(q / "validation.json")
    assert not report.passed and "bad_target" in report.rules()
    assert not (cfg.paths.validated_dir / q.name).exists()
    assert not (cfg.paths.validated_dir / "latest.json").exists()
    assert not (q / "split.json").exists()
    assert run(cfg, ("split",)) == 2  # split từ chối khi không có snapshot đạt


def test_reference_is_earlier_passing_snapshot(raw_dir, tmp_path, monkeypatch):
    """Snapshot thứ hai lấy snapshot thứ nhất làm mốc; chạy lại snapshot thứ nhất không bị ảnh hưởng."""
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    src = _copy_raw(raw_dir, tmp_path / "raw")
    cfg = make_data_cfg(tmp_path, src)
    assert run(cfg, DATA_STEPS) == 0
    first = _snapshot(cfg)
    first_report = (first / "validation.json").read_bytes()
    tx = pd.read_csv(src / "train_transaction.csv")
    tx.loc[: len(tx) // 2, "addr1"] = np.nan
    tx.to_csv(src / "train_transaction.csv", index=False)
    import time
    time.sleep(1.1)  # created_at tính theo giây
    assert run(cfg, DATA_STEPS) == 0
    second = validate.read_report(_snapshot(cfg) / "validation.json")
    assert ("missing_rate_up", "addr1") in {(w.rule, w.column) for w in second.warnings}
    assert "time_overlap" in second.rules("warnings")
    assert validate.run_validation(cfg, first.name).passed
    assert (first / "validation.json").read_bytes() == first_report


def test_split_refuses_unvalidated_snapshot(data_cfg):
    assert run(data_cfg, ("ingest",)) == 0
    assert run(data_cfg, ("split",)) == 2


def test_unimplemented_step_returns_2(data_cfg):
    assert run(data_cfg, ("features",)) == 2


# ---- Dữ liệu thật (pytest -m realdata) -----------------------------------------------------


@pytest.mark.realdata
def test_real_data_snapshot(tmp_path, monkeypatch):
    cfg = load_config()
    try:
        ingest.resolve_source(cfg)
    except FileNotFoundError:
        pytest.skip("Không có dữ liệu thật (ieee-fraud-detection.zip hoặc thư mục giải nén)")
    cfg = make_data_cfg(tmp_path, cfg.paths.raw_dir)
    assert run(cfg, DATA_STEPS) == 0
    snap = _snapshot(cfg)
    m = ingest.read_manifest(snap)
    assert (m.n_rows, m.n_cols) == (590_540, 434)
    assert m.fraud_rate == pytest.approx(0.03499, abs=1e-5)
    assert m.time_range == [86_400, 15_811_131]
    spec = split.read_split(snap / "split.json")
    assert (spec.validation_start, spec.test_start, spec.end) == (10_438_003, 13_151_880, 15_811_131)
    assert [spec.sets[k]["n_rows"] for k in ("train", "validation", "test")] == [413_378, 88_581, 88_581]
    df, _ = ingest.read_snapshot(snap)
    # sắp ổn định: thứ tự (TransactionDT, TransactionID)
    order = df.sort_values(["TransactionDT", "TransactionID"])["TransactionID"].to_numpy()
    np.testing.assert_array_equal(df["TransactionID"].to_numpy(), order)
    pkl = ROOT / "cache" / "train.pkl"
    if pkl.exists():
        old = pd.read_pickle(pkl)
        assert list(old.columns) == list(df.columns)
        # pilot sắp bằng quicksort: thứ tự trong khối trùng giây khác, giá trị phải giống hệt
        old = old.set_index("TransactionID").loc[df["TransactionID"].to_numpy()].reset_index()
        for c in df.columns:
            a, b = old[c], df[c]
            if a.dtype.kind in "iu":
                a, b = a.astype("int64"), b.astype("int64")
            pd.testing.assert_series_equal(a, b, check_names=True, obj=c)
