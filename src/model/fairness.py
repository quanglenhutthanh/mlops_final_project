"""So sánh chất lượng mô hình theo nhóm cho phần Responsible AI.

Trách nhiệm:
- Tính metric theo từng nhóm (ProductCD, DeviceType, card4, card6, có/không có identity) tại
  ngưỡng quyết định đã chọn: tỉ lệ cảnh báo, precision, recall, FPR, PR-AUC.
- Đo chênh lệch lớn nhất giữa các nhóm và ghi bảng vào `paths.reports_dir`.

Dataset không có thuộc tính nhạy cảm trực tiếp; các nhóm trên là đại diện gián tiếp.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

DEFAULT_GROUP_COLS: tuple[str, ...] = ("ProductCD", "DeviceType", "card4", "card6")


def group_metrics(
    y_true: np.ndarray, y_score: np.ndarray, groups: pd.Series, threshold: float
) -> pd.DataFrame:
    """Một dòng cho mỗi nhóm: n, tỉ lệ fraud, tỉ lệ cảnh báo, precision, recall, FPR, PR-AUC."""
    raise NotImplementedError("Giai đoạn 7")


def disparity(table: pd.DataFrame, metric: str) -> float:
    """Chênh lệch lớn nhất của `metric` giữa các nhóm (bỏ nhóm quá nhỏ)."""
    raise NotImplementedError("Giai đoạn 7")


def fairness_report(
    df: pd.DataFrame, y_score: np.ndarray, threshold: float,
    group_cols: tuple[str, ...] = DEFAULT_GROUP_COLS,
) -> pd.DataFrame:
    """Bảng metric theo nhóm cho mọi cột trong `group_cols`."""
    raise NotImplementedError("Giai đoạn 7")
