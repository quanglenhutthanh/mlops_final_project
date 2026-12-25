"""Card history must only look at the past: it is the feature group with the highest leakage risk."""

import numpy as np
import pandas as pd
import pytest

from fraud.constants import HISTORY_FEATURES, TARGET
from fraud.features.history import make_uid, past_features

HOUR, DAY = 3600, 86_400


def _table(**columns) -> pd.DataFrame:
    n = len(columns["TransactionDT"])
    base = {"TransactionAmt": [10.0] * n, "card1": [1] * n, "addr1": [100.0] * n, "D1": [0.0] * n,
            "P_emaildomain": [None] * n, "R_emaildomain": [None] * n, "DeviceInfo": [None] * n,
            "dist1": [np.nan] * n}
    return pd.DataFrame({**base, **columns})


def test_values_on_a_small_example():
    df = _table(TransactionDT=[0, 2 * HOUR, DAY], TransactionAmt=[10.0, 30.0, 40.0], D1=[0.0, 0.0, 1.0],
                P_emaildomain=["a.com", "b.com", "a.com"])
    out = past_features(df)
    assert list(out.columns) == HISTORY_FEATURES and len(HISTORY_FEATURES) == 19
    for key in ("uid", "card1"):  # one customer, one card: both groupings agree
        assert out[f"fe_{key}_cnt_prev"].tolist() == [0, 1, 2]
        np.testing.assert_allclose(out[f"fe_{key}_dt_since_prev"], [np.nan, 2, 22])
        np.testing.assert_allclose(out[f"fe_{key}_amt_mean_prev"], [np.nan, 10, 20])
        np.testing.assert_allclose(out[f"fe_{key}_amt_ratio_prev"], [np.nan, 3, 2])
        np.testing.assert_allclose(out[f"fe_{key}_days_since_first"], [np.nan, 2 / 24, 1], rtol=1e-6)
        assert out[f"fe_{key}_nuniq_prev_P_emaildomain"].tolist() == [0, 1, 2]
        assert out[f"fe_{key}_nuniq_prev_dist1"].tolist() == [0, 0, 0]  # nulls are not a value


def test_transactions_at_the_same_instant_do_not_see_each_other():
    df = _table(TransactionDT=[0, HOUR, HOUR, HOUR, 2 * HOUR], TransactionAmt=[10.0, 20.0, 30.0, 40.0, 5.0],
                DeviceInfo=["x", "y", "y", "z", "x"])
    out = past_features(df)
    assert out["fe_card1_cnt_prev"].tolist() == [0, 1, 1, 1, 4]
    np.testing.assert_allclose(out["fe_card1_amt_mean_prev"], [np.nan, 10, 10, 10, 25])
    np.testing.assert_allclose(out["fe_card1_dt_since_prev"], [np.nan, 1, 1, 1, 1])
    assert out["fe_card1_nuniq_prev_DeviceInfo"].tolist() == [0, 1, 1, 1, 3]
    # so their order inside the table is irrelevant
    swapped = past_features(df.iloc[[0, 3, 1, 2, 4]].reset_index(drop=True))
    pd.testing.assert_frame_equal(swapped, out.iloc[[0, 3, 1, 2, 4]].reset_index(drop=True))


def test_future_rows_never_change_past_values(frame):
    raw = frame.drop(columns=HISTORY_FEATURES)
    full = past_features(raw)
    cut = 5000
    pd.testing.assert_frame_equal(past_features(raw.iloc[:cut]), full.iloc[:cut])
    # rewriting everything after a point in time leaves earlier rows untouched
    tampered = raw.copy()
    later = tampered["TransactionDT"] > tampered["TransactionDT"].iloc[cut]
    tampered.loc[later, "TransactionAmt"] = 9999.0
    tampered.loc[later, "card1"] = tampered["card1"].iloc[0]
    pd.testing.assert_frame_equal(past_features(tampered)[~later], full[~later])


def test_label_is_not_used(frame):
    raw = frame.drop(columns=HISTORY_FEATURES)
    expected = past_features(raw)
    pd.testing.assert_frame_equal(past_features(raw.drop(columns=TARGET)), expected)
    pd.testing.assert_frame_equal(past_features(raw.assign(isFraud=1 - raw[TARGET])), expected)


def test_matches_brute_force(frame):
    df = frame.head(1500)
    uid = make_uid(df)
    for i in range(0, len(df), 37):
        row = df.iloc[i]
        for key, same in (("uid", uid == uid.iloc[i]), ("card1", df["card1"] == row["card1"])):
            if key == "uid" and pd.isna(uid.iloc[i]):
                # no customer key (D1 missing): no history, see test_missing_key_means_no_history
                assert pd.isna(row["fe_uid_cnt_prev"])
                continue
            past = df[same & (df["TransactionDT"] < row["TransactionDT"])]
            assert row[f"fe_{key}_cnt_prev"] == len(past)
            assert row[f"fe_{key}_nuniq_prev_P_emaildomain"] == past["P_emaildomain"].nunique()
            if len(past):
                mean = past["TransactionAmt"].astype("float64").mean()
                assert row[f"fe_{key}_amt_mean_prev"] == pytest.approx(mean, rel=1e-5)
    assert (frame["fe_uid_cnt_prev"] > 0).mean() > 0.2  # the synthetic data does contain repeat customers


def test_missing_key_means_no_history():
    df = _table(TransactionDT=[0, HOUR, 2 * HOUR], D1=[np.nan, np.nan, 0.0])
    out = past_features(df)
    assert out.filter(like="fe_uid_").iloc[:2].isna().all(axis=None)
    assert out["fe_uid_cnt_prev"].iloc[2] == 0             # rows without D1 are not merged into a customer
    assert out["fe_card1_cnt_prev"].tolist() == [0, 1, 2]  # card1 is still known


def test_uid_is_stable_over_time_and_unsorted_input_is_rejected():
    df = _table(TransactionDT=[0, 5 * DAY, 9 * DAY], D1=[3.0, 8.0, 0.0])
    uid = make_uid(df)
    assert uid[0] == uid[1] != uid[2]
    with pytest.raises(ValueError, match="sorted"):
        past_features(df.iloc[::-1])
