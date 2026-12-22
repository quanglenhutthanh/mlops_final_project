"""Data quality tests: the validator must accept good data and name each defect in bad data."""

import numpy as np
import pytest

from fraud.constants import CATEGORICAL_FEATURES, INPUT_FEATURES, MODEL_COLUMNS
from fraud.data.ingest import load_raw
from fraud.data.validate import validate_transactions

pytestmark = pytest.mark.data_quality


def test_clean_data_passes(frame):
    report = validate_transactions(frame)
    assert report.ok, report.errors
    assert 0.001 < report.stats["fraud_rate"] < 0.25
    assert report.to_dict()["ok"] is True


def test_dataset_has_all_model_inputs(frame):
    assert not [c for c in INPUT_FEATURES if c not in frame.columns]
    assert len(MODEL_COLUMNS) == len(set(MODEL_COLUMNS)) == 431
    assert not frame[MODEL_COLUMNS].isna().all().any()  # the synthetic data fills every column
    assert not [c for c in MODEL_COLUMNS if (frame[c].dtype == "float32") == (c in CATEGORICAL_FEATURES)]


def test_missing_files_and_columns_are_handled(raw_data):
    with pytest.raises(FileNotFoundError):
        load_raw(raw_data, "nope.csv")
    df = load_raw(raw_data, "train_transaction.csv", None, sample_rows=300)  # no identity file
    assert len(df) == 300 and df["TransactionDT"].is_monotonic_increasing
    assert df[["id_01", "id_31", "DeviceInfo"]].isna().all(axis=None)


def test_empty_dataset_fails(frame):
    assert not validate_transactions(frame.head(0)).ok


@pytest.mark.parametrize("column", ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD"])
def test_missing_required_column_fails(frame, column):
    report = validate_transactions(frame.drop(columns=[column]))
    assert not report.ok and column in report.errors[0]


def test_duplicate_ids_fail(frame):
    bad = frame.copy()
    bad.loc[bad.index[1], "TransactionID"] = bad["TransactionID"].iloc[0]
    assert any("duplicated" in e for e in validate_transactions(bad).errors)


@pytest.mark.parametrize("value", [0, -10.0, np.nan])
def test_invalid_amount_fails(frame, value):
    bad = frame.copy()
    bad.loc[bad.index[0], "TransactionAmt"] = value
    assert any("TransactionAmt" in e for e in validate_transactions(bad).errors)


def test_negative_time_fails(frame):
    bad = frame.copy()
    bad.loc[bad.index[0], "TransactionDT"] = -1
    assert any("TransactionDT" in e for e in validate_transactions(bad).errors)


def test_non_binary_or_single_class_target_fails(frame):
    bad = frame.copy()
    bad.loc[bad.index[0], "isFraud"] = 2
    assert not validate_transactions(bad).ok
    assert not validate_transactions(frame.assign(isFraud=0)).ok


def test_non_numeric_amount_fails(frame):
    assert not validate_transactions(frame.assign(TransactionAmt="abc")).ok


def test_warnings_do_not_block(frame):
    odd = frame.copy()
    odd.loc[odd.index[:5], "ProductCD"] = "X"
    odd["dist1"] = np.nan
    report = validate_transactions(odd)
    assert report.ok
    assert any("ProductCD" in w for w in report.warnings)
    assert any("dist1" in w for w in report.warnings)


def test_inference_batches_do_not_need_target(frame):
    assert validate_transactions(frame.drop(columns=["isFraud"]), require_target=False).ok
