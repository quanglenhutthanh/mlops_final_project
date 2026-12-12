"""Pydantic request / response của API.

`PredictRequest` khai báo các cột bắt buộc (khớp `src.data.schema.KEY_COLUMNS`) và vài cột tuỳ
chọn mà feature dùng tới; các cột thô khác của IEEE-CIS (C*, D*, M*, V*, id_*) được nhận qua
`extra="allow"`. Giai đoạn 4 sẽ siết lại: chỉ nhận cột có trong schema, sai kiểu trả 422.

Trường mới thêm sau này phải là tuỳ chọn có giá trị mặc định để client cũ không vỡ.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Một giao dịch cần chấm điểm (chưa có nhãn)."""

    model_config = ConfigDict(extra="allow")

    TransactionID: int = Field(ge=0)
    TransactionDT: int = Field(ge=0, description="Số giây tính từ mốc của dataset")
    TransactionAmt: float = Field(gt=0)
    ProductCD: str
    card1: int
    addr1: float | None = None
    D1: float | None = None
    dist1: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    transaction_id: int
    score: float = Field(ge=0.0, le=1.0, description="Xác suất gian lận")
    is_fraud: bool = Field(description="score >= threshold")
    threshold: float
    model_version: str


class FeedbackRequest(BaseModel):
    """Nhãn thật về sau cho một giao dịch đã chấm điểm."""

    transaction_id: int = Field(ge=0)
    is_fraud: bool


class FeedbackResponse(BaseModel):
    status: Literal["ok"] = "ok"


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_version: str | None = None
    redis: bool = False
