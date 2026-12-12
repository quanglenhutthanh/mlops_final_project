"""Tiền xử lý cơ bản: chọn cột feature, mã hoá cột phân loại thành số nguyên.

Trách nhiệm (giống `BasePreprocessor` trong `common/preprocess.py`):
- `fit` chỉ trên train: học danh sách cột feature, cột phân loại và tập giá trị của từng cột.
- `transform`: giá trị chưa thấy hoặc thiếu thành NaN, trả về float32 (LightGBM tự xử lý NaN).

Lưu ý: cột phân loại nhận ra bằng dtype `object`, vì vậy phải dùng pandas < 3
(pandas 3 đổi cột chuỗi sang dtype `str`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

DEFAULT_DROP_COLS: tuple[str, ...] = ("TransactionID", "isFraud", "TransactionDT")


class BasePreprocessor:
    """Chọn feature và mã hoá cột phân loại; chỉ fit trên train."""

    def __init__(self, drop_cols: list[str] | None = None) -> None:
        self.drop_cols: list[str] = list(DEFAULT_DROP_COLS) if drop_cols is None else drop_cols
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.categories: dict[str, pd.Index] = {}

    def fit(self, df: pd.DataFrame) -> BasePreprocessor:
        raise NotImplementedError("Giai đoạn 2")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Giai đoạn 2")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError("Giai đoạn 2")
