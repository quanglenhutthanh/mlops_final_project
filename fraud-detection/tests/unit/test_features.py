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
    assert out["ProductCD"].iloc[0] == -1          # unseen -> -1
    assert out["freq_card1"].iloc[0] == 0          # unknown card -> frequency 0


def test_engineered_values():
    df = pd.DataFrame({"TransactionDT": [3600 * 25, 3600 * 5], "TransactionAmt": [100.25, 9.0],
                       "card1": [1, 1], "P_emaildomain": ["a.com", "b.com"], "R_emaildomain": ["a.com", None]})
    out = FeatureBuilder(min_card_count=1).fit_transform(df)
    assert out["hour"].tolist() == [1, 5]
    assert out["dow"].tolist() == [1, 0]
    assert np.isclose(out["amt_cents"].iloc[0], 0.25)
    assert out["email_match"].tolist() == [1, -1]
    assert np.isclose(out["amt_to_card_mean"].iloc[0], 100.25 / np.mean([100.25, 9.0]))


def test_email_group():
    s = pd.Series(["gmail.com", "hotmail.co.uk", "weird.org", None])
    assert email_group(s).tolist() == ["google", "microsoft", "other", "missing"]
