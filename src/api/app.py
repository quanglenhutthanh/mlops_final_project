"""Ứng dụng FastAPI.

Endpoint (giai đoạn 4):
- `POST /predict`: nhận `PredictRequest`, trả `PredictResponse`; đầu vào sai trả 422.
- `POST /feedback`: nhận nhãn thật về sau.
- `GET /health`: trạng thái mô hình và Redis, dùng cho smoke test và health check của Compose.
- `GET /metrics`: số đo Prometheus (`src.api.metrics`).

Dùng app factory để import module không có tác dụng phụ (không nạp mô hình, không nối Redis):
`uvicorn --factory src.api.app:create_app`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

    from src.api.service import FraudService


def create_app(service: FraudService | None = None) -> FastAPI:
    """Tạo app; `service=None` thì nạp từ artifact và Redis theo biến môi trường."""
    raise NotImplementedError("Giai đoạn 4")
