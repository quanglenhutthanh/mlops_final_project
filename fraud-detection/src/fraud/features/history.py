"""Past-only card history: what was known about a card just before each transaction.

Computed once at ingestion on the whole time-sorted table. A row only sees rows with a strictly
smaller TransactionDT, so transactions at the same instant do not see each other, no future
information leaks in, and the label is never used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.constants import AMOUNT_COL, HISTORY_DISTINCT_COLUMNS, HISTORY_FEATURES, TIME_COL

DAY = 86_400


def make_uid(df: pd.DataFrame) -> pd.Series:
    """Approximate customer id: card1 + addr1 + (transaction day - D1); null when card1 or D1 is null.

    D1 counts days since the card was first used, so (day - D1) is constant for one customer.
    Used only as a grouping key, never as a model input.
    """
    day = df[TIME_COL].astype("int64") // DAY
    start = np.floor(day - df["D1"].astype("float64"))
    uid = _card_key(df) + "_" + df["addr1"].astype("float64").astype(str) + "_" + start.astype(str)
    return uid.where(df["D1"].notna() & df["card1"].notna())


def _card_key(df: pd.DataFrame) -> pd.Series:
    return df["card1"].fillna(-1).astype("int64").astype(str)


def _past_sum(key: np.ndarray, dt: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """For each row: sum of weight over rows with the same key and a strictly smaller dt."""
    block = pd.DataFrame({"k": key, "t": dt, "w": weight}).groupby(["k", "t"], sort=True)["w"].sum()
    past = block.groupby(level="k").cumsum() - block
    return past.reindex(pd.MultiIndex.from_arrays([key, dt])).to_numpy()


def _previous_time(key: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Latest strictly earlier dt of the same key (NaN when there is none)."""
    b = pd.DataFrame({"k": key, "t": dt}).drop_duplicates().sort_values(["k", "t"])
    b["prev"] = b.groupby("k")["t"].shift(1)
    return b.set_index(["k", "t"])["prev"].reindex(pd.MultiIndex.from_arrays([key, dt])).to_numpy()


def _first_seen(key: np.ndarray, values: pd.Series) -> np.ndarray:
    """1.0 on the first row where a (key, value) pair appears; null values never count."""
    d = pd.DataFrame({"k": key, "v": values.astype("object").to_numpy()})
    return (~d.duplicated(["k", "v"], keep="first") & d["v"].notna()).to_numpy().astype("float64")


def past_features(df: pd.DataFrame) -> pd.DataFrame:
    """The HISTORY_FEATURES columns for a table already sorted by TransactionDT."""
    if not df[TIME_COL].is_monotonic_increasing:
        raise ValueError(f"rows must be sorted by {TIME_COL} and {TIME_COL} must not contain nulls")
    dt = df[TIME_COL].to_numpy().astype("int64")
    amount = df[AMOUNT_COL].to_numpy().astype("float64")
    keys = {"uid": make_uid(df), "card1": _card_key(df).where(df["card1"].notna())}

    out: dict[str, np.ndarray] = {}
    for name, raw_key in keys.items():
        valid = raw_key.notna().to_numpy()
        # Rows without a key get a unique negative code, i.e. they have no history.
        code = np.where(valid, pd.factorize(raw_key)[0], -1 - np.arange(len(df)))
        count = _past_sum(code, dt, np.ones(len(df)))
        mean = np.where(count > 0, _past_sum(code, dt, amount) / np.maximum(count, 1), np.nan)
        first = pd.Series(dt).groupby(code).transform("min").to_numpy()
        stats = {
            "cnt_prev": count,
            "dt_since_prev": (dt - _previous_time(code, dt)) / 3600.0,  # hours
            "amt_mean_prev": mean,
            "amt_ratio_prev": amount / mean,
            "days_since_first": np.where(count > 0, (dt - first) / DAY, np.nan),
        }
        for col in HISTORY_DISTINCT_COLUMNS[name]:
            stats[f"nuniq_prev_{col}"] = _past_sum(code, dt, _first_seen(code, df[col]))
        for stat, values in stats.items():
            out[f"fe_{name}_{stat}"] = np.where(valid, values, np.nan).astype("float32")
    return pd.DataFrame(out, index=df.index)[HISTORY_FEATURES]
