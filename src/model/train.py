"""Huấn luyện mô hình, dừng sớm, log MLflow, lưu artifact.

Trách nhiệm:
- Tạo mô hình qua `make_model(algorithm, params)` để đổi thuật toán chỉ là đổi config;
  mọi mô hình theo giao diện `FraudModel` (fit, predict_proba).
- Như pilot: dừng sớm trên `holdout_frac` cuối của train để chọn số cây, rồi train lại
  trên toàn bộ train với số cây = best_iteration / (1 - holdout_frac).
- Fit `FEPipeline` chỉ trên train; lưu mô hình + pipeline đã fit + danh sách cột vào
  `paths.artifacts_dir`.
- Log lên MLflow: tham số, metric validation, hash dữ liệu (manifest), commit, schema version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from src.config import Config, EarlyStoppingConfig
    from src.data.ingest import Manifest
    from src.data.split import Splits
    from src.features.build import FEPipeline


class FraudModel(Protocol):
    """Giao diện tối thiểu của một mô hình phân loại nhị phân."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> FraudModel: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class TrainResult:
    model: FraudModel
    pipeline: FEPipeline
    best_iteration: int
    n_estimators: int
    valid_metrics: dict[str, float] = field(default_factory=dict)
    run_id: str | None = None


def make_model(algorithm: str, params: dict[str, Any]) -> FraudModel:
    """Tạo mô hình theo tên thuật toán trong config (hiện có "lightgbm")."""
    raise NotImplementedError("Giai đoạn 3")


def find_best_iteration(
    X: pd.DataFrame, y: np.ndarray, algorithm: str, params: dict[str, Any], es: EarlyStoppingConfig
) -> int:
    """Dừng sớm trên phần cuối theo thời gian của train; trả về số cây tốt nhất."""
    raise NotImplementedError("Giai đoạn 3")


def train(splits: Splits, cfg: Config) -> TrainResult:
    """Fit feature + mô hình trên train, đo trên validation."""
    raise NotImplementedError("Giai đoạn 3")


def save_artifacts(result: TrainResult, out_dir: Path) -> Path:
    """Lưu mô hình, pipeline đã fit, danh sách cột và metadata; trả về thư mục đã ghi."""
    raise NotImplementedError("Giai đoạn 3")


def load_artifacts(model_dir: Path) -> tuple[FraudModel, FEPipeline, dict[str, Any]]:
    """Nạp lại (mô hình, pipeline, metadata) đã lưu bằng `save_artifacts`."""
    raise NotImplementedError("Giai đoạn 3")


def log_to_mlflow(result: TrainResult, cfg: Config, manifest: Manifest) -> str:
    """Log tham số, metric, artifact và hash dữ liệu lên MLflow; trả về run_id."""
    raise NotImplementedError("Giai đoạn 3")
