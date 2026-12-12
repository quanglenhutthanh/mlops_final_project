"""Chia train / validation / test theo thời gian.

Trách nhiệm:
- Sắp theo `TransactionDT`, cắt theo tỉ lệ trong `config.split`: train là đoạn đầu,
  test là đoạn cuối. Không xáo trộn, không để dòng tương lai lọt vào tập trước.
- Sinh fold thời gian kiểu expanding window để đo độ ổn định (như `common/data.time_folds`).

Bộ tiền xử lý và feature chỉ được fit trên phần train trả về từ đây.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from src.config import Config, SplitConfig


class Splits(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame  # rỗng nếu split.test = 0


def time_split(df: pd.DataFrame, split: SplitConfig, time_col: str = "TransactionDT") -> Splits:
    """Chia `df` theo thời gian theo tỉ lệ của `split`."""
    raise NotImplementedError("Giai đoạn 1")


def time_folds(
    df: pd.DataFrame, n_folds: int = 3, time_col: str = "TransactionDT"
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Các cặp (chỉ số train, chỉ số validation) kiểu expanding window."""
    raise NotImplementedError("Giai đoạn 1")


def split_from_config(df: pd.DataFrame, cfg: Config) -> Splits:
    """Chia theo `cfg.split` và `cfg.columns.time`."""
    raise NotImplementedError("Giai đoạn 1")
