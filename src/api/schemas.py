"""Pydantic request / response của API.

`PredictRequest` là một giao dịch thô theo hợp đồng dữ liệu (`src.data.schema`), chưa có nhãn:
- các cột khoá (`schema.KEY_COLUMNS`) và vài cột feature hay dùng được khai báo tường minh;
- các cột thô khác của IEEE-CIS (C*, D*, M*, V*, id_*, ...) đi qua `extra`, nhưng chỉ nhận cột có trong
  schema, đúng kiểu (cột chuỗi nhận chuỗi, cột số nhận số hữu hạn), `null` là ô thiếu;
- cột lạ, cột nhãn `isFraud`, sai kiểu -> FastAPI trả 422.

Trường mới thêm sau này phải là tuỳ chọn có giá trị mặc định để client cũ không vỡ.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.data.schema import ALL_COLS, DTYPES, STR_COLS, TARGET_COL

# Cột thô mà API nhận: mọi cột của schema trừ nhãn
INPUT_COLUMNS: frozenset[str] = frozenset(c for c in ALL_COLS if c != TARGET_COL)
_STR = frozenset(STR_COLS)


def _check_extra(name: str, value: Any) -> None:
    """Kiểu của một cột đi qua `extra` (cột đã khai báo tường minh thì pydantic tự kiểm)."""
    if value is None:
        return
    if name in _STR:
        if not isinstance(value, str):
            raise ValueError(f"{name}: cần chuỗi hoặc null, nhận {type(value).__name__}")
        return
    # cột số (float32 hoặc int64 theo schema): bool là int trong Python nhưng không phải số ở đây
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name}: cần số hoặc null, nhận {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name}: giá trị không hữu hạn")
    if DTYPES[name].startswith("int") and float(value) != math.floor(value):
        raise ValueError(f"{name}: cần số nguyên")


class PredictRequest(BaseModel):
    """Một giao dịch cần chấm điểm (chưa có nhãn)."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False, strict=False)

    TransactionID: int = Field(ge=0)
    TransactionDT: int = Field(ge=0, description="Số giây tính từ mốc của dataset")
    TransactionAmt: float = Field(gt=0)
    ProductCD: str
    card1: int = Field(ge=0)
    addr1: float | None = None
    D1: float | None = None
    dist1: float | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None

    @model_validator(mode="after")
    def _check_extra_columns(self) -> PredictRequest:
        extra = self.model_extra or {}
        unknown = sorted(c for c in extra if c not in INPUT_COLUMNS)
        if unknown:
            raise ValueError(f"Cột không có trong schema dữ liệu (hoặc là nhãn): {unknown[:10]}")
        for name, value in extra.items():
            _check_extra(name, value)
        return self

    def to_record(self) -> dict[str, Any]:
        """Giao dịch dạng dict (cột khai báo + cột extra) để đưa vào `FraudService.predict`."""
        return self.model_dump()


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
    status: Literal["ok", "duplicate"] = "ok"
    predicted_fraud: bool | None = Field(None, description="Nhãn mô hình đã trả cho giao dịch này")


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool = False
    model_version: str | None = None
    feature_set: str | None = None
    threshold: float | None = None
    store: str | None = Field(None, description="memory | redis")
    redis: bool = Field(False, description="Redis trả lời ping (False khi dùng bộ nhớ trong)")
    drift: bool = Field(False, description="Có mốc drift, /metrics xuất PSI")
    detail: str | None = None
