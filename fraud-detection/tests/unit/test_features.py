import numpy as np
import pandas as pd

from fraud.constants import TARGET
from fraud.features.builder import FeatureBuilder, email_group


def test_transform_is_deterministic_and_ordered(frame):
    builder = FeatureBuilder().fit(frame)
    a, b = builder.transform(frame.head(100)), builder.transform(frame.head(100))
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == builder.feature_names_
    assert TARGET not in a.columns
    assert all(dtype == np.float32 for dtype in a.dtypes)


def test_single_row_matches_batch(frame):
    """Train/serve skew guard: scoring one row must equal scoring it inside a batch."""
    builder = FeatureBuilder().fit(frame)
    batch = builder.transform(frame.head(50))
    single = builder.transform(frame.iloc[[17]])
    np.testing.assert_allclose(single.to_numpy(), batch.iloc[[17]].to_numpy(), equal_nan=True)


def test_unseen_category_and_missing_columns_do_not_crash(frame):
    builder = FeatureBuilder().fit(frame)
    row = pd.DataFrame([{"TransactionDT": 100, "TransactionAmt": 10.0, "ProductCD": "ZZZ"}])
    out = builder.transform(row)
    assert out.shape == (1, len(builder.feature_names_))
    assert np.isnan(out["ProductCD"].iloc[0])      # unseen category -> missing
    assert np.isnan(out["fe_freq_card1"].iloc[0])  # missing card -> missing frequency
    assert builder.transform(row.assign(card1=1))["fe_freq_card1"].iloc[0] == 0  # unknown card -> 0


def test_engineered_values():
    df = pd.DataFrame({"TransactionDT": [3600 * 25, 3600 * 5, 0], "TransactionAmt": [100.25, 9.0, 49.95],
                       "card1": [1, 1, 2], "P_emaildomain": ["b.com", "a.com", None]})
    out = FeatureBuilder().fit_transform(df)
    assert out["fe_hour"].tolist() == [1, 5, 0]
    assert out["fe_dow"].tolist() == [1, 0, 0]
    np.testing.assert_allclose(out["fe_amt_log"], np.log1p([100.25, 9.0, 49.95]), rtol=1e-6)
    np.testing.assert_allclose(out["fe_amt_cents"], [0.25, 0.0, 0.95], rtol=1e-6)
    assert out["fe_amt_decimals"].tolist() == [2, 0, 2]
    np.testing.assert_allclose(out["fe_freq_card1"], [2 / 3, 2 / 3, 1 / 3], rtol=1e-6)
    # codes follow the order of appearance; missing stays missing, frequencies divide by all rows
    np.testing.assert_array_equal(out["P_emaildomain"], [0, 1, np.nan])
    np.testing.assert_allclose(out["fe_freq_P_emaildomain"], [1 / 3, 1 / 3, np.nan], rtol=1e-6)


def test_redundant_v_columns_are_dropped():
    rng = np.random.default_rng(0)
    v1, v2 = rng.normal(size=500), rng.normal(size=500)
    df = pd.DataFrame({"TransactionDT": range(500), "TransactionAmt": 1.0, "V1": v1, "V2": v2,
                       "V3": -v1 + 0.01 * v2, "V4": v1 + v2})
    kept = FeatureBuilder().fit(df).kept_v_
    assert "V3" not in kept                        # |r| with V1 above 0.9
    assert {"V1", "V2", "V4"} <= set(kept)


def test_email_group():
    s = pd.Series(["gmail.com", "hotmail.co.uk", "weird.org", None])
    assert email_group(s).tolist() == ["google", "microsoft", "other", "missing"]
