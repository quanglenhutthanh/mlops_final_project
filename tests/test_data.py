"""Chặng dữ liệu. Giai đoạn 0 chỉ kiểm tra dữ liệu giả lập; phần còn lại chờ giai đoạn 1."""
from __future__ import annotations

import pytest

from scripts import make_fixture
from src.data import schema

PENDING = pytest.mark.skip(reason="Chờ giai đoạn 1: ingest / schema / validate / split chưa có logic")


def test_fixture_has_all_transaction_columns(raw_transaction):
    assert list(raw_transaction.columns) == schema.TRANSACTION_COLS


def test_fixture_has_all_identity_columns(raw_identity):
    assert list(raw_identity.columns) == schema.IDENTITY_COLS


def test_fixture_column_lists_match_schema():
    assert make_fixture.V_COLS == schema.V_COLS
    assert make_fixture.ID_COLS == schema.ID_COLS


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


@PENDING
def test_ingest_writes_parquet_and_manifest(raw_dir, tmp_path):
    """read_raw + write_snapshot ra data.parquet và manifest.json; chạy lại cùng hash không ghi mới."""


@PENDING
def test_schema_rejects_broken_data(raw_transaction):
    """Thiếu cột, sai kiểu, nhãn ngoài {0, 1}, TransactionID trùng -> lỗi cứng."""


@PENDING
def test_validate_warns_on_extra_column(raw_transaction):
    """Cột lạ chỉ là cảnh báo, không chặn pipeline."""


@PENDING
def test_time_split_has_no_overlap(raw_transaction, cfg):
    """max(TransactionDT) của train <= min của validation <= min của test; đủ số dòng."""
