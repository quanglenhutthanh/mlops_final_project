"""Giải thích mô hình bằng SHAP (TreeExplainer) cho phần Responsible AI.

Trách nhiệm:
- Tính SHAP value trên một mẫu của tập test (cố định seed).
- Bảng độ quan trọng toàn cục, hình summary, và giải thích một giao dịch (top feature).
- Ghi hình và bảng vào `paths.reports_dir`, log lên MLflow.

TreeExplainer chỉ dùng cho mô hình cây; đổi thuật toán thì phải đổi cách giải thích.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from src.model.train import FraudModel


def shap_values(model: FraudModel, X: pd.DataFrame, sample: int = 2000, seed: int = 42) -> pd.DataFrame:
    """SHAP value (dòng x feature) trên một mẫu của X."""
    raise NotImplementedError("Giai đoạn 7")


def global_importance(values: pd.DataFrame) -> pd.DataFrame:
    """Trung bình |SHAP| theo feature, sắp giảm dần."""
    raise NotImplementedError("Giai đoạn 7")


def explain_one(model: FraudModel, x: pd.DataFrame, top_k: int = 5) -> list[tuple[str, float]]:
    """Top feature đóng góp vào điểm của một giao dịch."""
    raise NotImplementedError("Giai đoạn 7")


def plot_summary(values: pd.DataFrame, X: pd.DataFrame, path: Path) -> Path:
    """Vẽ SHAP summary plot ra file."""
    raise NotImplementedError("Giai đoạn 7")

