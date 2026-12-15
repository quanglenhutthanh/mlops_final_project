"""Ứng dụng FastAPI.

Endpoint:
- `POST /predict`: nhận `PredictRequest`, trả `PredictResponse`. Đầu vào sai -> 422; mô hình chưa nạp -> 503;
  giao dịch đến trễ hơn lịch sử của key (TransactionDT lùi) -> 409.
- `POST /feedback`: nhận nhãn thật về sau. TransactionID chưa chấm -> 404; mô hình chưa nạp -> 503.
- `GET /health`: trạng thái mô hình và Redis; 200 khi sẵn sàng, 503 khi chưa (health check của Compose).
- `GET /metrics`: số đo Prometheus (`src.api.metrics`); PSI drift tính lại mỗi lần scrape.

Dùng app factory để import module không có tác dụng phụ (không nạp mô hình, không nối Redis):
`uvicorn --factory src.api.app:create_app`. Mô hình nạp lúc khởi động (`FraudService.from_env`); nạp lỗi thì
app vẫn chạy, `/health` báo lỗi và `/predict` trả 503 để orchestrator thấy và khởi động lại.
"""
from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api import metrics as m
from src.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from src.api.service import FraudService, OutOfOrderError, UnknownTransactionError

log = logging.getLogger(__name__)

API_VERSION = "1.0.0"


class ServiceUnavailable(Exception):
    """Mô hình chưa nạp."""


def create_app(
    service: FraudService | None = None,
    loader: Callable[[], FraudService] | None = None,
) -> FastAPI:
    """Tạo app.

    - `service` có sẵn (test): dùng luôn.
    - không có: gọi `loader` (mặc định `FraudService.from_env`) lúc khởi động; lỗi thì ghi log, app chạy ở
      trạng thái chưa sẵn sàng.
    """
    metrics = m.create_metrics()
    state: dict[str, Any] = {"service": service, "error": None}

    def _set_service(svc: FraudService) -> None:
        state["service"] = svc
        m.set_model_info(metrics, svc.model_version, svc.feature_set, svc.threshold)

    if service is not None:
        _set_service(service)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if state["service"] is None:
            try:
                _set_service((loader or FraudService.from_env)())
            except Exception as exc:  # app vẫn lên để /health báo lỗi
                state["error"] = f"{type(exc).__name__}: {exc}"
                log.exception("Không nạp được mô hình")
        yield

    app = FastAPI(title="IEEE-CIS fraud API", version=API_VERSION, lifespan=lifespan)
    app.state.metrics = metrics
    app.state.svc = state

    def get_service() -> FraudService:
        svc = state["service"]
        if svc is None:
            raise ServiceUnavailable(state["error"] or "Mô hình chưa nạp")
        return svc

    # ---- đo mọi request ----

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[[Request], Any]) -> Response:
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", None) or "unmatched"
            if endpoint != "/metrics":
                metrics.latency.labels(endpoint=endpoint).observe(time.perf_counter() - start)
            metrics.requests.labels(endpoint=endpoint, method=request.method, status=str(status)).inc()

    def _error(request: Request, status: int, kind: str, detail: Any) -> JSONResponse:
        metrics.errors.labels(endpoint=request.url.path, kind=kind).inc()
        return JSONResponse(status_code=status, content={"detail": detail, "error": kind})

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        from fastapi.encoders import jsonable_encoder

        return _error(request, 422, "invalid_input", jsonable_encoder(exc.errors()))

    @app.exception_handler(ServiceUnavailable)
    async def _unavailable(request: Request, exc: ServiceUnavailable) -> JSONResponse:
        return _error(request, 503, "model_not_loaded", str(exc))

    @app.exception_handler(OutOfOrderError)
    async def _out_of_order(request: Request, exc: OutOfOrderError) -> JSONResponse:
        return _error(request, 409, "out_of_order", str(exc))

    @app.exception_handler(UnknownTransactionError)
    async def _unknown(request: Request, exc: UnknownTransactionError) -> JSONResponse:
        return _error(request, 404, "unknown_transaction", f"Chưa chấm điểm TransactionID {exc.args[0]}")

    @app.exception_handler(Exception)
    async def _internal(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Lỗi khi xử lý %s", request.url.path)
        return _error(request, 500, "internal", "Lỗi nội bộ")

    # ---- endpoint ----
    # Hàm đồng bộ: FastAPI chạy trong threadpool, không chặn event loop khi chấm điểm.

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        svc = get_service()
        pred = svc.predict(req.to_record())
        if not pred.cached:
            m.observe_prediction(metrics, pred.score, pred.is_fraud, pred.missing_ratio)
        return PredictResponse(transaction_id=pred.transaction_id, score=pred.score, is_fraud=pred.is_fraud,
                               threshold=pred.threshold, model_version=pred.model_version)

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(req: FeedbackRequest) -> FeedbackResponse:
        svc = get_service()
        predicted, is_new = svc.feedback(req.transaction_id, req.is_fraud)
        if is_new:
            m.observe_feedback(metrics, req.is_fraud, predicted)
        return FeedbackResponse(status="ok" if is_new else "duplicate", predicted_fraud=predicted)

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        svc = state["service"]
        if svc is None:
            response.status_code = 503
            return HealthResponse(status="degraded", detail=state["error"] or "Mô hình chưa nạp")
        h = HealthResponse(**svc.health())
        if h.status != "ok":
            response.status_code = 503
        return h

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        svc = state["service"]
        if svc is not None and svc.drift is not None:
            m.set_drift(metrics, svc.drift.psi(), svc.drift.n_samples())
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
