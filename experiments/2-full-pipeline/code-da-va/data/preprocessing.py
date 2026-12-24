"""
data/preprocessing.py
---------------------
Preprocessing pipeline for the IEEE-CIS Fraud Detection dataset.

Steps (following Section 5.1.1 of the paper):
1.  Load transaction + identity tables and merge on TransactionID.
2.  Drop identifier / label columns from the feature matrix.
3.  Impute missing values (mean for numeric, mode for categorical).
4.  Encode categorical columns with integer codes.
5.  Build card-level group keys from card1–card6.
6.  Chronological train / val / test split (70 / 10 / 20 %).
7.  Save processed artefacts to disk.
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Column groups (paper, Section 5.1.1)
# ------------------------------------------------------------------
CARD_COLS = ["card1", "card2", "card3", "card4", "card5", "card6"]
TARGET_COL = "isFraud"
TIME_COL = "TransactionDT"
ID_COL = "TransactionID"

# Columns to drop before building the feature matrix
DROP_COLS = [ID_COL, TARGET_COL, TIME_COL] + CARD_COLS


def _load_raw(raw_dir: str) -> pd.DataFrame:
    """Load and merge the two raw CSV tables."""
    raw_dir = Path(raw_dir)
    logger.info("Loading transaction table …")
    trn = pd.read_csv(raw_dir / "train_transaction.csv")
    logger.info(f"  transaction shape: {trn.shape}")

    id_path = raw_dir / "train_identity.csv"
    if id_path.exists():
        logger.info("Loading identity table …")
        idf = pd.read_csv(id_path)
        logger.info(f"  identity shape:    {idf.shape}")
        df = trn.merge(idf, on=ID_COL, how="left")
    else:
        logger.warning("Identity table not found — continuing without it.")
        df = trn

    logger.info(f"Merged shape: {df.shape}")
    return df


def _build_card_key(df: pd.DataFrame) -> pd.Series:
    """Concatenate card1–card6 into a single string card identifier."""
    key = df[CARD_COLS].fillna("NA").astype(str).agg("_".join, axis=1)
    return key


def _impute_and_encode(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Impute missing values and label-encode categorical columns.
    Returns the transformed feature DataFrame and a dict of fitted encoders.
    """
    encoders: Dict[str, LabelEncoder] = {}

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Remove special columns from imputation targets
    for col in DROP_COLS + [TARGET_COL]:
        if col in cat_cols:
            cat_cols.remove(col)
        if col in num_cols:
            num_cols.remove(col)

    logger.info(f"Numeric columns  : {len(num_cols)}")
    logger.info(f"Categorical cols : {len(cat_cols)}")

    # Numeric — fill with column mean
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

    # Categorical — fill with mode then integer-encode
    for col in cat_cols:
        mode_val = df[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if len(mode_val) > 0 else "UNKNOWN"
        df[col] = df[col].fillna(fill_val)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def _temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological split (paper Section 5.1.1).
    Sorted by TransactionDT; first 70 % → train, next 10 % → val, last 20 % → test.
    """
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * (train_ratio + val_ratio))

    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train:n_val].copy()
    test = df.iloc[n_val:].copy()

    logger.info(
        f"Split sizes — train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )
    logger.info(
        f"Fraud ratio — train: {train[TARGET_COL].mean():.4f}, "
        f"val: {val[TARGET_COL].mean():.4f}, "
        f"test: {test[TARGET_COL].mean():.4f}"
    )
    return train, val, test


def _get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return feature columns (everything except drop list)."""
    return [c for c in df.columns if c not in DROP_COLS and c not in [TARGET_COL, TIME_COL]]


def preprocess(
    raw_dir: str = "data/raw",
    out_dir: str = "data/processed",
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
) -> Dict:
    """
    Full preprocessing pipeline.

    Returns a dict with keys:
        train_df, val_df, test_df   — full DataFrames (features + meta)
        feature_cols                — list of feature column names
        encoders                    — dict of fitted LabelEncoders
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load & merge
    df = _load_raw(raw_dir)

    # 2. Build card group key before encoding card columns
    df["card_key"] = _build_card_key(df)

    # 3. Impute + encode (modifies df in-place, returns encoders)
    df, encoders = _impute_and_encode(df)

    # 4. Temporal split
    train_df, val_df, test_df = _temporal_split(df, train_ratio, val_ratio)

    # 5. Feature columns
    feature_cols = _get_feature_columns(df)

    # 6. Save to disk
    logger.info(f"Saving processed data to {out_dir} …")
    train_df.to_parquet(f"{out_dir}/train.parquet", index=False)
    val_df.to_parquet(f"{out_dir}/val.parquet", index=False)
    test_df.to_parquet(f"{out_dir}/test.parquet", index=False)

    with open(f"{out_dir}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)

    with open(f"{out_dir}/feature_cols.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    logger.info("Preprocessing complete.")
    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "encoders": encoders,
    }


def load_processed(out_dir: str = "data/processed") -> Dict:
    """Load already-preprocessed data from disk."""
    train_df = pd.read_parquet(f"{out_dir}/train.parquet")
    val_df = pd.read_parquet(f"{out_dir}/val.parquet")
    test_df = pd.read_parquet(f"{out_dir}/test.parquet")

    with open(f"{out_dir}/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    with open(f"{out_dir}/feature_cols.pkl", "rb") as f:
        feature_cols = pickle.load(f)

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "encoders": encoders,
    }


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Preprocess IEEE-CIS dataset")
    parser.add_argument("--config", default=None,
                        help="YAML config; reads paths.raw_dir, paths.processed_dir, "
                             "data.train_ratio, data.val_ratio")
    parser.add_argument("--raw_dir", default="data/raw")
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    args = parser.parse_args()

    if args.config is not None:
        import yaml

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        args.raw_dir = cfg["paths"]["raw_dir"]
        args.out_dir = cfg["paths"]["processed_dir"]
        args.train_ratio = float(cfg["data"]["train_ratio"])
        args.val_ratio = float(cfg["data"]["val_ratio"])

    preprocess(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
