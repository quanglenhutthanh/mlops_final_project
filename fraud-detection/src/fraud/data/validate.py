"""Data quality checks run before training (and reusable on any batch)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from fraud.constants import (
    AMOUNT_COL,
    ID_COL,
    KNOWN_PRODUCT_CODES,
    RAW_FEATURES,
    REQUIRED_TRAIN_COLUMNS,
    TARGET,
    TIME_COL,
)


@dataclass
class ValidationReport:
    n_rows: int = 0
    errors: list[str] = field(default_factory=list)      # block the pipeline
    warnings: list[str] = field(default_factory=list)    # logged, do not block
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}


def validate_transactions(df: pd.DataFrame, require_target: bool = True, max_missing_ratio: float = 0.95,
                          fraud_rate_bounds: tuple[float, float] = (0.001, 0.25)) -> ValidationReport:
    rep = ValidationReport(n_rows=len(df))
    if df.empty:
        rep.errors.append("dataset is empty")
        return rep

    required = REQUIRED_TRAIN_COLUMNS if require_target else [c for c in REQUIRED_TRAIN_COLUMNS if c != TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        rep.errors.append(f"missing required columns: {missing_cols}")
        return rep
    absent = [c for c in RAW_FEATURES if c not in df.columns]
    if absent:
        rep.warnings.append(f"{len(absent)} optional feature columns absent: {absent[:10]}")

    # Schema / uniqueness
    if df[ID_COL].duplicated().any():
        rep.errors.append(f"{int(df[ID_COL].duplicated().sum())} duplicated {ID_COL}")
    for col in (AMOUNT_COL, TIME_COL):
        if not pd.api.types.is_numeric_dtype(df[col]):
            rep.errors.append(f"{col} must be numeric, got {df[col].dtype}")
            return rep

    # Range checks
    if df[AMOUNT_COL].isna().any():
        rep.errors.append(f"{int(df[AMOUNT_COL].isna().sum())} null {AMOUNT_COL}")
    if (df[AMOUNT_COL] <= 0).any():
        rep.errors.append(f"{int((df[AMOUNT_COL] <= 0).sum())} non-positive {AMOUNT_COL}")
    if df[TIME_COL].isna().any() or (df[TIME_COL] < 0).any():
        rep.errors.append(f"{TIME_COL} has null or negative values")

    # Target checks
    if require_target:
        labels = set(df[TARGET].dropna().unique())
        if df[TARGET].isna().any() or not labels <= {0, 1}:
            rep.errors.append(f"{TARGET} must be 0/1 without nulls, found {sorted(labels)[:5]}")
        else:
            rate = float(df[TARGET].mean())
            rep.stats["fraud_rate"] = rate
            if len(labels) < 2:
                rep.errors.append("only one class present in target")
            elif not fraud_rate_bounds[0] <= rate <= fraud_rate_bounds[1]:
                rep.warnings.append(f"fraud rate {rate:.4f} outside expected {fraud_rate_bounds}")

    # Categorical domain + completeness
    unknown = set(df["ProductCD"].dropna().unique()) - KNOWN_PRODUCT_CODES
    if unknown:
        rep.warnings.append(f"unknown ProductCD values: {sorted(unknown)}")
    miss = df[[c for c in RAW_FEATURES if c in df.columns]].isna().mean()
    rep.stats["missing_ratio"] = {k: round(float(v), 4) for k, v in miss.items() if v > 0}
    too_sparse = miss[miss > max_missing_ratio].index.tolist()
    if too_sparse:
        rep.warnings.append(f"columns with > {max_missing_ratio:.0%} missing: {too_sparse}")
    rep.stats["time_span_days"] = round(float(df[TIME_COL].max() - df[TIME_COL].min()) / 86400, 1)
    rep.stats["amount_p50"] = float(df[AMOUNT_COL].median())
    rep.stats["amount_p99"] = float(df[AMOUNT_COL].quantile(0.99))
    return rep
