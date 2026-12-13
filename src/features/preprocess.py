"""Tiền xử lý cơ bản: chọn cột feature, mã hoá cột phân loại thành số nguyên.

Chuyển từ `BasePreprocessor` trong `common/preprocess.py`, cùng kết quả:
- `fit` chỉ trên train: học danh sách cột feature (theo thứ tự cột của df), cột phân loại và tập giá trị
  của từng cột (theo thứ tự xuất hiện trong train).
- `transform`: giá trị chưa thấy hoặc thiếu thành NaN, trả về float32 (LightGBM tự xử lý NaN).

Cột phân loại nhận ra bằng dtype `object` (pandas 2) hoặc dtype chuỗi (pandas 3). Trên pandas 2.2.3 hai cách
cho cùng tập cột với `common/`. Vẫn ghim pandas < 3 vì phần còn lại của dự án chưa thử trên pandas 3.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

DEFAULT_DROP_COLS: tuple[str, ...] = ("TransactionID", "isFraud", "TransactionDT")


def is_categorical(s: pd.Series) -> bool:
    """Cột chuỗi cần mã hoá: dtype `object` (pandas 2) hoặc dtype chuỗi (pandas 3)."""
    return is_object_dtype(s.dtype) or is_string_dtype(s.dtype)


class BasePreprocessor:
    """Chọn feature và mã hoá cột phân loại; chỉ fit trên train."""

    def __init__(self, drop_cols: list[str] | None = None) -> None:
        self.drop_cols: list[str] = list(DEFAULT_DROP_COLS) if drop_cols is None else list(drop_cols)
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.categories: dict[str, pd.Index] = {}

    def fit(self, df: pd.DataFrame) -> BasePreprocessor:
        drop = set(self.drop_cols)
        self.feature_cols = [c for c in df.columns if c not in drop]
        self.cat_cols = [c for c in self.feature_cols if is_categorical(df[c])]
        self.categories = {c: pd.Index(df[c].dropna().unique()) for c in self.cat_cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Thiếu {len(missing)} cột feature: {missing[:10]}")
        X = df[self.feature_cols].copy()
        for c in self.cat_cols:
            codes = self.categories[c].get_indexer(X[c])  # -1 nếu NaN hoặc chưa thấy
            X[c] = np.where(codes == -1, np.nan, codes).astype("float32")
        return X.astype("float32")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def to_dict(self) -> dict[str, Any]:
        return {
            "drop_cols": list(self.drop_cols),
            "feature_cols": list(self.feature_cols),
            "cat_cols": list(self.cat_cols),
            "categories": {c: self.categories[c].tolist() for c in self.cat_cols},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BasePreprocessor:
        prep = cls(drop_cols=d["drop_cols"])
        prep.feature_cols = list(d["feature_cols"])
        prep.cat_cols = list(d["cat_cols"])
        prep.categories = {c: pd.Index(d["categories"][c], dtype=object) for c in prep.cat_cols}
        return prep
