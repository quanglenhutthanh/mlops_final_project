"""Data ingestion: read the IEEE-CIS CSV files, join identity, split by time."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

from fraud.constants import ID_COL, RAW_FEATURES, TARGET, TIME_COL

log = logging.getLogger(__name__)


def load_raw(raw_dir: str | Path, transaction_file: str, identity_file: str | None = None,
             sample_rows: int | None = None) -> pd.DataFrame:
    """Load only the columns the pipeline needs (the full file has 394 columns)."""
    raw_dir = Path(raw_dir)
    tx_path = raw_dir / transaction_file
    if not tx_path.exists():
        raise FileNotFoundError(
            f"{tx_path} not found. Run scripts/download_data.sh (Kaggle) or "
            "`python -m fraud.data.synthetic` for demo data."
        )
    header = pd.read_csv(tx_path, nrows=0).columns
    wanted = [c for c in [ID_COL, TARGET, *RAW_FEATURES] if c in header]
    df = pd.read_csv(tx_path, usecols=wanted, nrows=sample_rows)

    ident_path = raw_dir / identity_file if identity_file else None
    if ident_path and ident_path.exists():
        ident = pd.read_csv(ident_path, usecols=lambda c: c in {ID_COL, "DeviceType"})
        df = df.merge(ident.drop_duplicates(ID_COL), on=ID_COL, how="left", validate="many_to_one")
    elif "DeviceType" not in df.columns:
        log.warning("Identity file missing: DeviceType will be all-null")
        df["DeviceType"] = None
    log.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], tx_path)
    return df


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> dict[str, pd.DataFrame]:
    """Chronological split: train | val_a (meta fit) | val_b (selection, thresholds) | test."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be in (0,1) and sum to < 1")
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * train_frac)
    i_val_a = int(n * (train_frac + val_frac / 2))
    i_val_b = int(n * (train_frac + val_frac))
    return {
        "train": df.iloc[:i_train],
        "val_a": df.iloc[i_train:i_val_a],
        "val_b": df.iloc[i_val_a:i_val_b],
        "test": df.iloc[i_val_b:],
    }


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Cheap, deterministic data version id logged with every experiment."""
    h = hashlib.sha256()
    h.update(str(df.shape).encode())
    h.update(pd.util.hash_pandas_object(df[[ID_COL, TARGET]], index=False).values.tobytes())
    return h.hexdigest()[:16]
