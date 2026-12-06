"""Đọc dữ liệu và chia train/validation theo thời gian.

Mọi notebook PHẢI lấy dữ liệu qua các hàm ở đây để cả nhóm dùng cùng một cách chia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CACHE_DIR, DATA_DIR, ID_COL, N_TIME_FOLDS, TARGET, TIME_COL, VALID_FRAC


def _reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Hạ kiểu số (float64 -> float32, int64 -> int nhỏ nhất vừa) để tiết kiệm RAM."""
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == "float64":
            df[col] = df[col].astype("float32")
        elif dtype == "int64":
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def _read_raw(split: str) -> pd.DataFrame:
    tx = pd.read_csv(DATA_DIR / f"{split}_transaction.csv")
    idn = pd.read_csv(DATA_DIR / f"{split}_identity.csv")
    # File test dùng tên cột "id-01", file train dùng "id_01" -> thống nhất về "id_01"
    idn.columns = [c.replace("-", "_") for c in idn.columns]
    df = tx.merge(idn, on=ID_COL, how="left")
    return _reduce_memory(df)


def load_data(split: str = "train", use_cache: bool = True) -> pd.DataFrame:
    """Đọc transaction + identity đã nối qua TransactionID.

    Lần đầu đọc CSV mất khoảng 1-2 phút; sau đó đọc từ cache/ chỉ vài giây.
    split: "train" hoặc "test" (test của Kaggle, không có nhãn).
    """
    if split not in ("train", "test"):
        raise ValueError("split phải là 'train' hoặc 'test'")
    cache_file = CACHE_DIR / f"{split}.pkl"
    if use_cache and cache_file.exists():
        return pd.read_pickle(cache_file)
    df = _read_raw(split)
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    if use_cache:
        CACHE_DIR.mkdir(exist_ok=True)
        df.to_pickle(cache_file)
    return df


def time_split(df: pd.DataFrame, valid_frac: float = VALID_FRAC):
    """Chia theo thời gian: (1 - valid_frac) đầu làm train, phần sau làm validation.

    Đây là cách chia CHÍNH để điền bảng kết quả chung.
    """
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    cut = int(len(df) * (1 - valid_frac))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def time_folds(df: pd.DataFrame, n_folds: int = N_TIME_FOLDS):
    """Sinh các fold thời gian kiểu expanding window, dùng để đo độ ổn định.

    Dữ liệu được cắt thành n_folds + 1 đoạn liên tiếp theo thời gian.
    Fold k: train = đoạn 0..k, validation = đoạn k+1.
    Trả về list các cặp (train_index, valid_index) theo vị trí trong df đã sắp xếp.
    """
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    bounds = np.linspace(0, len(df), n_folds + 2).astype(int)
    folds = []
    for k in range(n_folds):
        train_idx = np.arange(0, bounds[k + 1])
        valid_idx = np.arange(bounds[k + 1], bounds[k + 2])
        folds.append((train_idx, valid_idx))
    return folds


def split_xy(df: pd.DataFrame):
    """Tách nhãn ra khỏi bảng. Trả về (X, y)."""
    y = df[TARGET].astype(int).to_numpy()
    X = df.drop(columns=[TARGET])
    return X, y
