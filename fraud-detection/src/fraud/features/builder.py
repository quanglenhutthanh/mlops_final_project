"""Feature engineering shared by training and serving (prevents train/serve skew)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.constants import AMOUNT_COL, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TIME_COL

FREQ_COLUMNS = ["card1", "addr1", "P_emaildomain"]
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


class FeatureBuilder:
    """Stateful transformer: fit on the training window, reuse everywhere else.

    Learned state (kept small and serialisable):
      * ordinal code per category value (unseen/missing -> -1)
      * relative frequency of card1 / addr1 / P_emaildomain values
      * mean transaction amount per card1 (a tiny stand-in for a feature store)
    """

    def __init__(self, min_card_count: int = 5):
        self.min_card_count = min_card_count
        self.category_maps_: dict[str, dict] = {}
        self.freq_maps_: dict[str, dict] = {}
        self.card_amount_mean_: dict = {}
        self.global_amount_mean_: float = 0.0
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in [TIME_COL, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]:
            if col not in df.columns:
                df[col] = np.nan
        return df

    def fit(self, df: pd.DataFrame) -> FeatureBuilder:
        df = self._ensure_columns(df)
        for col in CATEGORICAL_FEATURES:
            values = sorted(df[col].dropna().astype(str).unique())
            self.category_maps_[col] = {v: i for i, v in enumerate(values)}
        for col in FREQ_COLUMNS:
            self.freq_maps_[col] = df[col].value_counts(normalize=True).to_dict()
        grp = df.groupby("card1")[AMOUNT_COL].agg(["mean", "count"])
        self.card_amount_mean_ = grp.loc[grp["count"] >= self.min_card_count, "mean"].to_dict()
        self.global_amount_mean_ = float(df[AMOUNT_COL].mean())
        self.feature_names_ = list(self.transform(df.head(5)).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_columns(df)
        out = pd.DataFrame(index=df.index)
        for col in NUMERIC_FEATURES:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        for col in CATEGORICAL_FEATURES:
            mapped = df[col].where(df[col].isna(), df[col].astype(str)).map(self.category_maps_[col])
            out[col] = mapped.fillna(-1).astype("float32")

        amount = out[AMOUNT_COL]
        dt = pd.to_numeric(df[TIME_COL], errors="coerce")
        out["amt_log"] = np.log1p(amount.clip(lower=0))
        out["amt_cents"] = (amount - np.floor(amount)).round(2)
        out["hour"] = (dt // 3600) % 24
        out["dow"] = (dt // 86400) % 7
        for col in FREQ_COLUMNS:
            out[f"freq_{col}"] = df[col].map(self.freq_maps_[col]).astype("float64").fillna(0.0)
        card_mean = df["card1"].map(self.card_amount_mean_).astype("float64").fillna(self.global_amount_mean_)
        out["amt_to_card_mean"] = amount / card_mean
        raw_cols = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
        out["n_missing"] = df[raw_cols].isna().sum(axis=1)
        p, r = df["P_emaildomain"], df["R_emaildomain"]
        out["email_match"] = np.where(p.isna() | r.isna(), -1, (p.astype(str) == r.astype(str)).astype(int))
        out = out.astype("float32")
        if self.feature_names_:
            out = out[self.feature_names_]
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
