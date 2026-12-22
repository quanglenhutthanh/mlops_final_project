"""Feature engineering shared by training and serving (prevents train/serve skew)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.constants import (
    AMOUNT_COL,
    CATEGORICAL_FEATURES,
    HISTORY_FEATURES,
    MODEL_COLUMNS,
    TIME_COL,
    V_FEATURES,
)

FREQ_COLUMNS = ["card1", "card2", "card3", "card5", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
                "DeviceInfo", "id_30", "id_31", "id_33", "dist1"]
ROW_FEATURES = ["fe_hour", "fe_dow", "fe_amt_log", "fe_amt_cents", "fe_amt_decimals"]
EMAIL_GROUPS = {
    "gmail": "google", "googlemail": "google", "yahoo": "yahoo", "ymail": "yahoo", "rocketmail": "yahoo",
    "hotmail": "microsoft", "outlook": "microsoft", "live": "microsoft", "msn": "microsoft",
    "icloud": "apple", "me": "apple", "mac": "apple", "aol": "aol",
    "anonymous": "privacy", "protonmail": "privacy",
}


def email_group(domain: pd.Series) -> pd.Series:
    """Collapse e-mail domains into provider groups ('gmail.com' -> 'google')."""
    stem = domain.astype("string").str.split(".").str[0]
    out = stem.map(EMAIL_GROUPS).astype("object")
    out[stem.notna() & out.isna()] = "other"
    out[stem.isna()] = "missing"
    return out


def _numeric_block(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Columns as one float32 matrix; absent columns, nulls and unparsable values become NaN."""
    block = df.reindex(columns=columns)
    try:
        return block.to_numpy(dtype="float32")
    except (TypeError, ValueError):
        return block.apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float32", na_value=np.nan)


def _row_features(dt: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """ROW_FEATURES from TransactionDT and the float32 TransactionAmt."""
    amount = amount.astype("float64")
    positive = np.where(amount < 0, 0.0, amount)
    # Number of decimals (0-3): amounts converted from a foreign currency often have three.
    milli = np.rint(np.where(np.isfinite(amount), amount, 0.0) * 1000)
    decimals = np.select([milli % 1000 == 0, milli % 100 == 0, milli % 10 == 0], [0, 1, 2], default=3)
    return np.column_stack([
        (dt // 3600) % 24,
        (dt // 86400) % 7,
        np.log1p(positive),
        np.round(amount - np.floor(amount), 3),
        decimals,
    ])


def select_v_columns(v: pd.DataFrame, threshold: float, sample: int, seed: int) -> list[str]:
    """Greedy redundancy filter: keep V columns in order, skip those with |r| > threshold to a kept one."""
    if len(v) > sample:
        v = v.sample(sample, random_state=seed)
    corr = np.nan_to_num(v.astype("float32").corr().abs().to_numpy(), nan=0.0)  # constant column -> r undefined
    kept: list[int] = []
    for i in range(v.shape[1]):
        if not kept or corr[i, kept].max() <= threshold:
            kept.append(i)
    return [v.columns[i] for i in kept]


class FeatureBuilder:
    """Stateful transformer: fit on the training window, reuse everywhere else.

    Output columns: raw inputs (without redundant V columns), ROW_FEATURES, HISTORY_FEATURES, fe_freq_*.
    Learned state:
      * V columns kept by `select_v_columns`
      * ordinal code per category value, in order of appearance (unseen/missing -> NaN)
      * share of training rows per value of FREQ_COLUMNS (unseen -> 0, missing -> NaN)
    History features are read from the input like any other number (see fraud.features.history).
    """

    def __init__(self, v_threshold: float = 0.9, v_sample: int = 100_000, seed: int = 42):
        self.v_threshold = v_threshold
        self.v_sample = v_sample
        self.seed = seed
        self.categories_: dict[str, pd.Index] = {}
        self.category_freq_: dict[str, np.ndarray] = {}                   # aligned with categories_
        self.numeric_freq_: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # sorted values, share
        self.kept_v_: list[str] = []
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        n = max(len(df), 1)
        df = df.reindex(columns=[*MODEL_COLUMNS, TIME_COL, *HISTORY_FEATURES])
        self.kept_v_ = select_v_columns(df[V_FEATURES], self.v_threshold, self.v_sample, self.seed)
        dropped = set(V_FEATURES) - set(self.kept_v_)

        for col in CATEGORICAL_FEATURES:
            self.categories_[col] = pd.Index(df[col].dropna().unique(), dtype="object")
        for col in FREQ_COLUMNS:
            if col in self.categories_:
                codes = self._codes(df, col)
                counts = np.bincount(codes[codes >= 0], minlength=len(self.categories_[col]))
                self.category_freq_[col] = counts / n
            else:
                values = _numeric_block(df, [col])[:, 0]
                keys, counts = np.unique(values[~np.isnan(values)], return_counts=True)
                self.numeric_freq_[col] = (keys, counts / n)

        self.feature_names_ = [
            *[c for c in MODEL_COLUMNS if c not in dropped],
            *ROW_FEATURES, *HISTORY_FEATURES, *[f"fe_freq_{c}" for c in FREQ_COLUMNS],
        ]
        return self

    def _codes(self, df: pd.DataFrame, col: str) -> np.ndarray:
        """Position of each value among the training categories; -1 when unseen or missing."""
        if col not in df.columns:
            return np.full(len(df), -1)
        return self.categories_[col].get_indexer(df[col].to_numpy(dtype="object"))

    def _numeric_freq(self, col: str, values: np.ndarray) -> np.ndarray:
        keys, share = self.numeric_freq_[col]
        freq = np.zeros(len(values))
        if len(keys):
            pos = np.minimum(np.searchsorted(keys, values), len(keys) - 1)
            freq = np.where(keys[pos] == values, share[pos], 0.0)
        return np.where(np.isnan(values), np.nan, freq)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill one float32 matrix block by block (no per-column DataFrame inserts: one row must be fast)."""
        position = {name: i for i, name in enumerate(self.feature_names_)}
        out = np.empty((len(df), len(position)), dtype="float32", order="F")

        numeric = [c for c in self.feature_names_
                   if c in HISTORY_FEATURES or not (c in self.categories_ or c.startswith("fe_"))]
        out[:, [position[c] for c in numeric]] = _numeric_block(df, numeric)

        dt = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        out[:, [position[c] for c in ROW_FEATURES]] = _row_features(dt, out[:, position[AMOUNT_COL]])

        for col in self.categories_:
            codes = self._codes(df, col)
            out[:, position[col]] = np.where(codes < 0, np.nan, codes)
            if col in self.category_freq_:
                missing = df[col].isna().to_numpy() if col in df.columns else True
                share = np.append(self.category_freq_[col], 0.0)[codes]  # code -1 (unseen) -> 0
                out[:, position[f"fe_freq_{col}"]] = np.where(missing, np.nan, share)
        for col in self.numeric_freq_:
            out[:, position[f"fe_freq_{col}"]] = self._numeric_freq(col, out[:, position[col]])
        return pd.DataFrame(out, index=df.index, columns=self.feature_names_, copy=False)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
