"""Metric đánh giá và cổng chất lượng.

Trách nhiệm:
- Metric giống `common/evaluate.py`: PR-AUC (chính), ROC-AUC, recall @ precision, best F1.
  Quy ước `y_score` càng cao càng nghi là gian lận.
- Cổng chất lượng: so metric trên tập test với ngưỡng trong `config.quality_gate` và với mô hình
  đang chạy (nếu có). Chạy dạng lệnh `python -m src.model.evaluate` thì thoát mã 1 khi không đạt,
  để workflow train dừng lại.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from src.config import QualityGateConfig


@dataclass
class GateResult:
    passed: bool
    metrics: dict[str, float]
    reasons: list[str] = field(default_factory=list)  # lý do không đạt


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, target_precision: float) -> float:
    """Recall cao nhất khi precision >= target_precision."""
    raise NotImplementedError("Giai đoạn 3")


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Ngưỡng cho F1 cao nhất, kèm precision và recall tại đó."""
    raise NotImplementedError("Giai đoạn 3")


def evaluate(y_true: np.ndarray, y_score: np.ndarray, target_precision: float = 0.5) -> dict[str, float]:
    """Toàn bộ metric: pr_auc, roc_auc, recall_at_precision, best_f1, ..."""
    raise NotImplementedError("Giai đoạn 3")


def check_gate(
    metrics: dict[str, float],
    gate: QualityGateConfig,
    production_metrics: dict[str, float] | None = None,
) -> GateResult:
    """So metric với ngưỡng và với mô hình đang chạy."""
    raise NotImplementedError("Giai đoạn 3")


def main(argv: list[str] | None = None) -> int:
    """Đọc metric đã lưu, chạy cổng chất lượng; trả về 0 nếu đạt, 1 nếu không."""
    raise NotImplementedError("Giai đoạn 3")


if __name__ == "__main__":
    sys.exit(main())
