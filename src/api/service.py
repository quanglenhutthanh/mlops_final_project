"""Lớp nghiệp vụ của API: nạp mô hình, tính feature online, dự đoán, nhận feedback.

Trách nhiệm:
- Nạp mô hình + `FEPipeline` đã fit từ thư mục artifact (đóng gói trong image).
- Với mỗi giao dịch: đọc lịch sử uid/card1 từ `HistoryStore` (Redis), tính feature chỉ-quá-khứ
  như lúc train (`src.features.state`), chạy pipeline, dự đoán, rồi mới ghi giao dịch vào lịch sử.
- Ghi điểm dự đoán để ghép với nhãn khi `/feedback` về (cho số đo tầng mô hình).

Không phụ thuộc FastAPI để test được trực tiếp.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.features.build import FEPipeline
    from src.features.state import HistoryStore
    from src.model.train import FraudModel


@dataclass
class Prediction:
    transaction_id: int
    score: float
    is_fraud: bool
    threshold: float
    model_version: str


class FraudService:
    def __init__(
        self,
        model: FraudModel,
        pipeline: FEPipeline,
        store: HistoryStore,
        threshold: float,
        model_version: str,
    ) -> None:
        self.model = model
        self.pipeline = pipeline
        self.store = store
        self.threshold = threshold
        self.model_version = model_version

    @classmethod
    def from_artifacts(cls, model_dir: Path, store: HistoryStore) -> FraudService:
        """Nạp mô hình, pipeline và ngưỡng từ thư mục do `src.model.train.save_artifacts` ghi."""
        raise NotImplementedError("Giai đoạn 4")

    def predict(self, tx: Mapping[str, Any]) -> Prediction:
        """Chấm điểm một giao dịch rồi cập nhật lịch sử."""
        raise NotImplementedError("Giai đoạn 4")

    def feedback(self, transaction_id: int, is_fraud: bool) -> None:
        """Ghi nhãn thật cho giao dịch đã chấm điểm."""
        raise NotImplementedError("Giai đoạn 4")

    def health(self) -> dict[str, Any]:
        """Trạng thái mô hình và kết nối Redis."""
        raise NotImplementedError("Giai đoạn 4")
