"""Data ingestion: read the IEEE-CIS CSV files, join identity, add card history, split by time."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from fraud.constants import (
    CATEGORICAL_FEATURES,
    ID_COL,
    IDENTITY_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
    TIME_COL,
)
from fraud.features.history import past_features

log = logging.getLogger(__name__)


def load_raw(raw_dir: str | Path, transaction_file: str, identity_file: str | None = None,
             sample_rows: int | None = None) -> pd.DataFrame:
    """Read all raw model inputs, sorted by time, plus the past-only history features.

    Numeric columns are read as float32 (the precision every feature is computed in). Columns absent
    from the files become all-null, so downstream code always sees the same schema.
    """
    raw_dir = Path(raw_dir)
    tx_path = raw_dir / transaction_file
    if not tx_path.exists():
        raise FileNotFoundError(
            f"{tx_path} not found. Run scripts/download_data.sh (Kaggle) or "
            "`python -m fraud.data.synthetic` for demo data."
        )
    dtypes = dict.fromkeys(NUMERIC_FEATURES, "float32")
    df = pd.read_csv(tx_path, usecols=lambda c: c in {ID_COL, TARGET, *RAW_FEATURES}, dtype=dtypes, nrows=sample_rows)

    ident_path = raw_dir / identity_file if identity_file else None
    if ident_path and ident_path.exists():
        ident = pd.read_csv(ident_path, usecols=lambda c: c in {ID_COL, *IDENTITY_FEATURES}, dtype=dtypes)
        df = df.merge(ident.drop_duplicates(ID_COL), on=ID_COL, how="left", validate="many_to_one")
    else:
        log.warning("Identity file missing: id_* and Device* columns will be all-null")

    absent = [c for c in RAW_FEATURES if c not in df.columns]
    if TIME_COL in absent:
        raise ValueError(f"{tx_path} has no {TIME_COL} column")
    if absent:
        log.warning("%d input columns absent, filled with nulls: %s", len(absent), absent[:10])
        empty = {c: pd.Series(None if c in CATEGORICAL_FEATURES else float("nan"), index=df.index,
                              dtype="object" if c in CATEGORICAL_FEATURES else "float32") for c in absent}
        df = pd.concat([df, pd.DataFrame(empty)], axis=1)
    keys = [c for c in (ID_COL, TARGET) if c in df.columns]
    # Default (unstable) sort on purpose: it reproduces the row order of the reference experiment, where
    # transactions of the same second are permuted. History features do not depend on that order.
    df = df[[*keys, *RAW_FEATURES]].sort_values(TIME_COL).reset_index(drop=True)
    df = pd.concat([df, past_features(df)], axis=1)
    log.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], tx_path)
    return df


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> dict[str, pd.DataFrame]:
    """Chronological split: train | val (early stopping, model selection, thresholds) | test."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be in (0,1) and sum to < 1")
    if not df[TIME_COL].is_monotonic_increasing:  # already sorted by load_raw: skip a full copy
        df = df.sort_values(TIME_COL, kind="stable")
    df = df.reset_index(drop=True)
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return {
        "train": df.iloc[:i_train],
        "val": df.iloc[i_train:i_val],
        "test": df.iloc[i_val:],
    }


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Cheap, deterministic data version id logged with every experiment."""
    h = hashlib.sha256()
    h.update(str(df.shape).encode())
    h.update(pd.util.hash_pandas_object(df[[ID_COL, TARGET]], index=False).values.tobytes())
    return h.hexdigest()[:16]
