"""Tiền xử lý cơ bản dùng chung.

Quy tắc: mọi bộ tiền xử lý chỉ được `fit` trên TRAIN, sau đó `transform` cả train lẫn validation.

- BasePreprocessor: bước chung cho mọi hướng. Chọn feature, mã hoá cột phân loại
  thành số nguyên. NaN vẫn giữ nguyên (LightGBM tự xử lý được).
- DenseTransformer: bước thêm cho các hướng KHÔNG chịu được NaN hoặc cần scale
  (Autoencoder, One-class, SMOTE). Điền median + chuẩn hoá.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import ID_COL, TARGET, TIME_COL

# Các cột không dùng làm feature
DROP_COLS = [ID_COL, TARGET, TIME_COL]


class BasePreprocessor:
    """Chọn feature và mã hoá cột phân loại (kiểu chuỗi) thành mã số nguyên.

    - Danh mục được học từ train; giá trị chưa thấy ở validation/test thành NaN.
    - Cột phân loại được trả về dạng số (float32) để mọi mô hình đều đọc được.
      Danh sách cột phân loại nằm ở `self.cat_cols` (truyền cho LightGBM qua
      `categorical_feature` nếu muốn).
    """

    def __init__(self, drop_cols: list[str] | None = None):
        self.drop_cols = DROP_COLS if drop_cols is None else drop_cols
        self.feature_cols: list[str] = []
        self.cat_cols: list[str] = []
        self.categories: dict[str, pd.Index] = {}

    def fit(self, df: pd.DataFrame) -> "BasePreprocessor":
        self.feature_cols = [c for c in df.columns if c not in self.drop_cols]
        self.cat_cols = [c for c in self.feature_cols if df[c].dtype == "object"]
        for c in self.cat_cols:
            self.categories[c] = pd.Index(df[c].dropna().unique())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].copy()
        for c in self.cat_cols:
            codes = self.categories[c].get_indexer(X[c])  # -1 nếu NaN hoặc chưa thấy
            X[c] = np.where(codes == -1, np.nan, codes).astype("float32")
        return X.astype("float32")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class DenseTransformer:
    """Điền NaN bằng median và (tuỳ chọn) chuẩn hoá về mean 0, std 1.

    Dùng SAU BasePreprocessor, cho các phương pháp cần ma trận không có NaN.
    Cột toàn NaN trong train sẽ bị bỏ.
    """

    def __init__(self, scale: bool = True):
        self.scale = scale
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=False)
        self.scaler = StandardScaler() if scale else None

    def fit(self, X: pd.DataFrame) -> "DenseTransformer":
        Z = self.imputer.fit_transform(X)
        if self.scaler is not None:
            self.scaler.fit(Z)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.imputer.transform(X)
        if self.scaler is not None:
            Z = self.scaler.transform(Z)
        return Z.astype("float32")

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)
