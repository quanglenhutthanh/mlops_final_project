"""FastAPI model server.

    uvicorn fraud.serving.app:app --host 0.0.0.0 --port 8000

Environment:
    MODEL_PATH   path to model.joblib (default artifacts/model/model.joblib)
    API_KEY      when set, scoring endpoints require the X-API-Key header
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fraud import __version__
from fraud.config import load_config
from fraud.models.ensemble import FraudModel
from fraud.monitoring.drift import DriftMonitor
from fraud.monitoring.metrics import Metrics
from fraud.serving.schemas import (
    BatchRequest,
    BatchResponse,
    Explanation,
    Feedback,
    ModelInfo,
    Prediction,
    Transaction,
)

log = logging.getLogger("fraud.api")
MAX_PENDING_FEEDBACK = 50_000


class State:
    """Everything the handlers need; rebuilt on startup so tests can inject a model."""

    def __init__(self) -> None:
        self.model: FraudModel | None = None
        self.metrics = Metrics()
        self.drift: DriftMonitor | None = None
        self.pending: OrderedDict[str, bool] = OrderedDict()  # transaction id -> was flagged

    def set_model(self, model: FraudModel, monitoring_cfg: dict | None = None) -> None:
        self.model = model
        mc = monitoring_cfg or {}
        reference = model.metadata.get("drift_reference")
        self.drift = DriftMonitor(reference, mc.get("drift_window", 1000), mc.get("drift_min_samples", 200),
                                  mc.get("drift_update_every", 100)) if reference else None
        self.metrics.model_loaded.set(1)
        self.metrics.model_info.clear()  # one series: the model being served now, not every model ever loaded
        self.metrics.model_info.labels(version=model.version, champion=model.mode).set(1)


state = State()


def load_model_from_disk() -> bool:
    path = Path(os.getenv("MODEL_PATH", "artifacts/model/model.joblib"))
    if not path.exists():
        log.warning("no model at %s - API starts in not-ready state", path)
        state.metrics.model_loaded.set(0)
        return False
    try:
        monitoring_cfg = load_config().get("monitoring", {})
    except FileNotFoundError:
        monitoring_cfg = {}
    state.set_model(joblib.load(path), monitoring_cfg)
    log.info("loaded model %s (%s)", state.model.version, state.model.mode)
    return True


@asynccontextmanager
async def lifespan(_: FastAPI):
    if state.model is None:
        load_model_from_disk()
    yield


app = FastAPI(
    title="Fraud Detection API",
    version=__version__,
    description="Real-time transaction fraud scoring. Decisions: APPROVE / REVIEW (manual check) / BLOCK.",
    lifespan=lifespan,
)


@app.middleware("http")
async def record_request(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        endpoint = route.path if route else "unmatched"  # never use raw paths as label values
        if endpoint != "/metrics":
            state.metrics.requests.labels(endpoint=endpoint, status=str(status)).inc()
            state.metrics.request_latency.labels(endpoint=endpoint).observe(time.perf_counter() - start)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def get_model() -> FraudModel:
    if state.model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return state.model


def _score(model: FraudModel, records: list[dict]) -> list[Prediction]:
    start = time.perf_counter()
    frame = pd.DataFrame.from_records(records)
    proba = model.predict_proba(frame.drop(columns=["TransactionID"], errors="ignore"))
    decisions = model.decide(proba)
    elapsed = time.perf_counter() - start
    m = state.metrics
    m.inference_latency.observe(elapsed)
    out = []
    for record, p, decision in zip(records, proba, decisions, strict=True):
        p = float(p)
        tx_id = None if record.get("TransactionID") is None else str(record["TransactionID"])
        m.predictions.labels(decision=str(decision)).inc()
        m.score.observe(p)
        m.amount.observe(record["TransactionAmt"])
        if state.drift is not None:
            fresh = state.drift.observe(record, p)
            if fresh:
                for feature, value in fresh.items():
                    m.drift_psi.labels(feature=feature).set(value)
        if tx_id is not None:
            state.pending[tx_id] = decision != "APPROVE"
            if len(state.pending) > MAX_PENDING_FEEDBACK:
                state.pending.popitem(last=False)
        out.append(Prediction(transaction_id=tx_id, fraud_probability=p, decision=str(decision),
                              model_version=model.version, latency_ms=round(elapsed * 1000 / len(records), 3)))
        # Privacy: log a hashed id and the outcome only - never the payload.
        log.debug("scored tx=%s decision=%s", hashlib.sha256(str(tx_id).encode()).hexdigest()[:12], decision)
    return out


@app.get("/health", tags=["ops"], summary="Liveness probe")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/ready", tags=["ops"], summary="Readiness probe (503 until a model is loaded)")
def ready(model: FraudModel = Depends(get_model)) -> dict:
    return {"status": "ready", "model_version": model.version}


@app.get("/metrics", tags=["ops"], summary="Prometheus metrics")
def metrics() -> Response:
    return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["model"])
def model_info(model: FraudModel = Depends(get_model)) -> ModelInfo:
    md = model.metadata
    keep = {k: v for k, v in md.get("metrics", {}).items() if k.startswith(("test_champion", "test_review", "latency"))}
    return ModelInfo(version=model.version, champion=model.mode, trained_at=md.get("trained_at"),
                     review_threshold=model.review_threshold, block_threshold=model.block_threshold,
                     metrics=keep, features=md.get("features", []))


@app.post("/model/reload", tags=["model"], dependencies=[Depends(require_api_key)],
          summary="Reload model.joblib from disk after retraining")
def reload_model() -> dict:
    if not load_model_from_disk():
        raise HTTPException(status_code=503, detail="no model file found")
    return {"status": "reloaded", "model_version": state.model.version}


@app.post("/predict", response_model=Prediction, tags=["scoring"], dependencies=[Depends(require_api_key)],
          summary="Score one transaction")
def predict(tx: Transaction, model: FraudModel = Depends(get_model)) -> Prediction:  # type: ignore[valid-type]
    return _score(model, [tx.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"],
          dependencies=[Depends(require_api_key)], summary="Score up to 1000 transactions")
def predict_batch(req: BatchRequest, model: FraudModel = Depends(get_model)) -> BatchResponse:
    return BatchResponse(predictions=_score(model, [t.model_dump() for t in req.transactions]))


@app.post("/explain", response_model=Explanation, tags=["scoring"], dependencies=[Depends(require_api_key)],
          summary="Score one transaction and return the top feature contributions (TreeSHAP)")
def explain(tx: Transaction, top_k: int = 5, model: FraudModel = Depends(get_model)) -> Explanation:  # type: ignore[valid-type]
    if not model.explainable:
        raise HTTPException(status_code=501, detail=f"explanations need a LightGBM model; serving {model.mode!r}")
    record = tx.model_dump()
    prediction = _score(model, [record])[0]
    frame = pd.DataFrame.from_records([record]).drop(columns=["TransactionID"], errors="ignore")
    contributions = model.explain(frame, top_k=max(1, min(top_k, 20)))[0]
    return Explanation(**prediction.model_dump(), top_contributions=contributions)


@app.post("/feedback", tags=["monitoring"], dependencies=[Depends(require_api_key)],
          summary="Report the confirmed label of a previously scored transaction")
def feedback(fb: Feedback) -> dict:
    flagged = state.pending.pop(fb.transaction_id, None)
    if flagged is None:
        state.metrics.feedback_unmatched.inc()
        raise HTTPException(status_code=404, detail="unknown or expired transaction_id")
    state.metrics.feedback.labels(flagged=str(flagged).lower(), actual=str(fb.is_fraud).lower()).inc()
    return {"status": "recorded"}
