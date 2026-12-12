"""Đo drift bằng PSI (Population Stability Index) so với mốc lấy từ tập train.

Trách nhiệm:
- `fit_reference`: chia bin theo phân vị của train cho từng cột số (và cho điểm dự đoán),
  lưu biên bin và tỉ lệ kỳ vọng; lưu kèm mô hình.
- `psi`: PSI giữa hai phân phối theo bin; 0,1 là ngưỡng chú ý, 0,2 là ngưỡng cảnh báo
  (`config.monitoring`).
- `drift_report`: bảng PSI cho một lô dữ liệu mới (dữ liệu phát lại hoặc request đã ghi).

Đổi mô hình thì phải đặt lại mốc của điểm dự đoán.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd


@dataclass
class FeatureReference:
    name: str
    edges: list[float]      # biên bin, gồm cả -inf và +inf
    expected: list[float]   # tỉ lệ mỗi bin trên train (bin cuối cho NaN)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    """PSI = sum((a - e) * ln(a / e)) trên các bin, chặn dưới bằng `eps`."""
    raise NotImplementedError("Giai đoạn 5")


def fit_reference(df: pd.DataFrame, columns: list[str], bins: int = 10) -> dict[str, FeatureReference]:
    raise NotImplementedError("Giai đoạn 5")


def bin_proportions(values: pd.Series, ref: FeatureReference) -> np.ndarray:
    raise NotImplementedError("Giai đoạn 5")


def drift_report(
    reference: dict[str, FeatureReference], current: pd.DataFrame, warn: float = 0.1, alert: float = 0.2
) -> pd.DataFrame:
    """Một dòng mỗi cột: psi, mức (ok / warn / alert)."""
    raise NotImplementedError("Giai đoạn 5")


def save_reference(reference: dict[str, FeatureReference], path: Path) -> Path:
    raise NotImplementedError("Giai đoạn 5")


def load_reference(path: Path) -> dict[str, FeatureReference]:
    raise NotImplementedError("Giai đoạn 5")
