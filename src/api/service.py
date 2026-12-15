"""Lớp nghiệp vụ của API: nạp mô hình, tính feature online, dự đoán, nhận feedback.

Trách nhiệm:
- Nạp mô hình + `FEPipeline` đã fit + metadata từ thư mục artifact (`src.model.train.load_artifacts`).
- Với mỗi giao dịch, đi đúng đường của batch:
  1. ép kiểu từng cột theo hợp đồng dữ liệu (`schema.DTYPES`; số thực float64 -> float32 như
     `ingest.normalize`);
  2. feature không trạng thái theo dòng (`build.time_features`, `build.amount_features`);
  3. feature chỉ-quá-khứ từ lịch sử (`state.compute_past_features`) TRƯỚC khi ghi giao dịch hiện tại;
  4. `FEPipeline.transform` (mã hoá phân loại, tần suất, đúng thứ tự `feature_names`), chấm điểm;
  5. ghi giao dịch vào lịch sử (`state.update_history`) và vào sổ dự đoán (cho `/feedback`).
- Gửi lại cùng `TransactionID` trả lại kết quả cũ, không ghi lịch sử lần hai.

Đồng bộ: một khoá trong tiến trình bao cả năm bước, nên trong MỘT tiến trình lịch sử luôn được đọc và ghi
theo đúng thứ tự request. `RedisStore.update` nguyên tử theo từng key, nhưng hai tiến trình (nhiều worker
uvicorn) vẫn có thể cùng đọc lịch sử trước khi tiến trình kia ghi; vì vậy image chạy một worker.

Giao dịch có TransactionDT nhỏ hơn giao dịch cuối đã ghi của cùng key (đến trễ) không tính được feature
như batch: `predict` ném `OutOfOrderError`, API trả 409.

Không phụ thuộc FastAPI để test được trực tiếp. Biến môi trường dùng ở `from_env`:
`FRAUD_MODEL_DIR` (mặc định `<paths.artifacts_dir>/model`), `REDIS_URL` (không đặt -> lưu trong bộ nhớ),
`FRAUD_REDIS_PREFIX`, `FRAUD_HISTORY_TTL_DAYS`, `FRAUD_THRESHOLD` (mặc định ngưỡng best-F1 trên validation),
`FRAUD_MODEL_VERSION` (mặc định 12 ký tự đầu của MLflow run id), `FRAUD_DRIFT_WINDOW` và
`FRAUD_DRIFT_MIN_SAMPLES` (cửa sổ PSI, mặc định theo `config.monitoring`).

Theo dõi drift: nếu thư mục mô hình có `drift_reference.json` (bước `drift` của pipeline) thì mỗi giao dịch
mới được ghi vào `DriftMonitor` (cột thô của mốc, điểm, tỉ lệ thiếu). Mốc dựng cho mô hình khác (run id
không khớp) thì bỏ phần điểm dự đoán, chỉ giữ cột đầu vào.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from src.data.schema import ALL_COLS, DTYPES, ID_COL, TARGET_COL
from src.features import build
from src.features.state import (
    REPLAY_COLS,
    HistoryStore,
    InMemoryStore,
    OutOfOrderError,
    RedisStore,
    compute_past_features,
    update_history,
)
from src.monitoring import drift as drift_lib

if TYPE_CHECKING:
    import redis

    from src.features.build import FEPipeline
    from src.model.train import FraudModel

log = logging.getLogger(__name__)

__all__ = ["FraudService", "OutOfOrderError", "Prediction", "UnknownTransactionError", "raw_frame"]

ENV_MODEL_DIR = "FRAUD_MODEL_DIR"
ENV_REDIS_URL = "REDIS_URL"
ENV_REDIS_PREFIX = "FRAUD_REDIS_PREFIX"
ENV_TTL_DAYS = "FRAUD_HISTORY_TTL_DAYS"
ENV_THRESHOLD = "FRAUD_THRESHOLD"
ENV_MODEL_VERSION = "FRAUD_MODEL_VERSION"
ENV_DRIFT_WINDOW = "FRAUD_DRIFT_WINDOW"
ENV_DRIFT_MIN_SAMPLES = "FRAUD_DRIFT_MIN_SAMPLES"

# Cột thô của một giao dịch lúc phục vụ, theo thứ tự snapshot (không có nhãn)
INPUT_COLS: tuple[str, ...] = tuple(c for c in ALL_COLS if c != TARGET_COL)
_STR_COLS = tuple(c for c in INPUT_COLS if DTYPES[c] == "object")
_INT_COLS = tuple(c for c in INPUT_COLS if DTYPES[c].startswith("int"))
_FLOAT_COLS = tuple(c for c in INPUT_COLS if c not in _STR_COLS and c not in _INT_COLS)
assert all(DTYPES[c] == "float32" for c in _FLOAT_COLS)


class UnknownTransactionError(KeyError):
    """Feedback cho TransactionID chưa từng được chấm điểm (hoặc đã hết hạn trong sổ dự đoán)."""


@dataclass
class Prediction:
    transaction_id: int
    score: float
    is_fraud: bool
    threshold: float
    model_version: str
    missing_ratio: float = 0.0
    cached: bool = False  # True: TransactionID đã chấm trước đó, trả lại kết quả cũ


# ---- Ép kiểu một giao dịch --------------------------------------------------------------------

def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def raw_frame(tx: Mapping[str, Any]) -> tuple[pd.DataFrame, float]:
    """Bảng một dòng có đủ cột thô của schema, đúng kiểu như snapshot; kèm tỉ lệ cột thô bị thiếu.

    Cột chuỗi: object (thiếu -> None); cột số nguyên: int64; cột số thực: float64 rồi float32.
    Dựng theo khối kiểu (nhanh hơn ~10 lần so với từng cột); thứ tự cột không theo schema, vì
    `FEPipeline` chọn cột theo tên.
    """
    floats = np.array([[np.nan if _is_missing(v := tx.get(c)) else float(v) for c in _FLOAT_COLS]],
                      dtype="float64").astype("float32")
    strs = [None if _is_missing(v := tx.get(c)) else v for c in _STR_COLS]
    ints = []
    for c in _INT_COLS:
        v = tx.get(c)
        if _is_missing(v):
            raise ValueError(f"Cột {c} không được thiếu")
        ints.append(int(v))
    n_missing = int(np.isnan(floats).sum()) + sum(v is None for v in strs)
    df = pd.concat([
        pd.DataFrame(np.array([ints], dtype="int64"), columns=list(_INT_COLS)),
        pd.DataFrame(floats, columns=list(_FLOAT_COLS)),
        pd.DataFrame(np.array([strs], dtype=object), columns=list(_STR_COLS)),
    ], axis=1)
    return df, n_missing / len(INPUT_COLS)


# ---- Sổ dự đoán (ghép với nhãn khi /feedback về) ---------------------------------------------

class PredictionLog(Protocol):
    def get(self, transaction_id: int) -> dict[str, Any] | None: ...

    def put(self, transaction_id: int, record: dict[str, Any]) -> None: ...

    def set_label(self, transaction_id: int, is_fraud: bool) -> bool:
        """Ghi nhãn; False nếu giao dịch đã có nhãn từ trước (không đếm lại)."""
        ...


class InMemoryPredictionLog:
    """Sổ dự đoán trong bộ nhớ, giữ `max_items` giao dịch gần nhất."""

    def __init__(self, max_items: int = 500_000) -> None:
        self.max_items = max_items
        self._data: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def get(self, transaction_id: int) -> dict[str, Any] | None:
        return self._data.get(transaction_id)

    def put(self, transaction_id: int, record: dict[str, Any]) -> None:
        self._data[transaction_id] = dict(record)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)

    def set_label(self, transaction_id: int, is_fraud: bool) -> bool:
        rec = self._data[transaction_id]
        if "label" in rec:
            return False
        rec["label"] = bool(is_fraud)
        return True


class RedisPredictionLog:
    """Sổ dự đoán trên Redis: hash `<prefix>:pred:<TransactionID>`, hết hạn sau `ttl_days`."""

    def __init__(self, client: redis.Redis, prefix: str = "fraud", ttl_days: int | None = 30) -> None:
        self.client = client
        self.prefix = prefix
        self.ttl = int(ttl_days * build.DAY) if ttl_days else None

    def _key(self, transaction_id: int) -> str:
        return f"{self.prefix}:pred:{transaction_id}"

    def get(self, transaction_id: int) -> dict[str, Any] | None:
        raw = self.client.hgetall(self._key(transaction_id))
        if not raw:
            return None
        d = {(k.decode() if isinstance(k, bytes) else k): json.loads(v) for k, v in raw.items()}
        return d

    def put(self, transaction_id: int, record: dict[str, Any]) -> None:
        key = self._key(transaction_id)
        with self.client.pipeline() as p:
            p.hset(key, mapping={k: json.dumps(v) for k, v in record.items()})
            if self.ttl:
                p.expire(key, self.ttl)
            p.execute()

    def set_label(self, transaction_id: int, is_fraud: bool) -> bool:
        return bool(self.client.hsetnx(self._key(transaction_id), "label", json.dumps(bool(is_fraud))))


# ---- Dịch vụ ----------------------------------------------------------------------------------

class FraudService:
    def __init__(
        self,
        model: FraudModel,
        pipeline: FEPipeline,
        store: HistoryStore,
        threshold: float,
        model_version: str,
        predictions: PredictionLog | None = None,
        metadata: Mapping[str, Any] | None = None,
        drift: drift_lib.DriftMonitor | None = None,
    ) -> None:
        self.model = model
        self.drift = drift
        self.pipeline = pipeline
        self.store = store
        self.threshold = float(threshold)
        self.model_version = model_version
        self.predictions: PredictionLog = InMemoryPredictionLog() if predictions is None else predictions
        self.metadata = dict(metadata or {})
        self.feature_set = pipeline.set_name or self.metadata.get("feature_set") or "unknown"
        self._lock = threading.Lock()

        # Feature tính sẵn mà pipeline cần: chỉ hỗ trợ các nhóm của bộ combo_* (build.fe_columns)
        extra = list(pipeline.extra_cols)
        if getattr(pipeline, "only_extra", False):
            raise ValueError(f"Bộ feature {self.feature_set!r} chưa phục vụ online được (chỉ hỗ trợ combo_*)")
        self.use_time = any(c in extra for c in build.TIME_FE_COLS)
        self.use_amount = any(c in extra for c in build.AMOUNT_FE_COLS)
        self.past_keys = tuple(k for k in build.PAST_KEYS if f"fe_{k}_cnt_prev" in extra)
        known = set(build.TIME_FE_COLS if self.use_time else ()) | set(
            build.AMOUNT_FE_COLS if self.use_amount else ()) | set(build.past_columns(self.past_keys))
        unknown = [c for c in extra if c not in known]
        if unknown:
            raise ValueError(f"Pipeline cần feature mà API không tính được: {unknown[:10]}")

    # ---- Nạp ----

    @classmethod
    def from_artifacts(
        cls,
        model_dir: Path,
        store: HistoryStore,
        predictions: PredictionLog | None = None,
        threshold: float | None = None,
        model_version: str | None = None,
        drift_window: int | None = None,
        drift_min_samples: int | None = None,
    ) -> FraudService:
        """Nạp mô hình, pipeline và ngưỡng từ thư mục do `src.model.train.save_artifacts` ghi.

        Ngưỡng mặc định: ngưỡng best-F1 trên validation (`metadata.valid_metrics.best_f1_threshold`).
        Mốc drift: `<model_dir>/drift_reference.json` nếu có.
        """
        from src.model.train import load_artifacts

        model, pipe, meta = load_artifacts(Path(model_dir))
        if threshold is None:
            threshold = meta.get("valid_metrics", {}).get("best_f1_threshold")
            if threshold is None:
                raise ValueError("metadata.json không có valid_metrics.best_f1_threshold; truyền threshold")
        if model_version is None:
            run_id = meta.get("run_id")
            model_version = run_id[:12] if run_id else f"local-{meta.get('created_at', 'unknown')}"
        log.info("Đã nạp mô hình %s (%s, %d cột) từ %s, ngưỡng %.4f", model_version, pipe.set_name,
                 len(pipe.feature_names), model_dir, threshold)
        monitor = _load_drift(Path(model_dir), meta, drift_window, drift_min_samples)
        return cls(model, pipe, store, float(threshold), model_version, predictions, meta, monitor)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> FraudService:
        """Nạp theo biến môi trường (xem docstring module); Redis nếu có `REDIS_URL`, không thì bộ nhớ."""
        env = os.environ if env is None else env
        model_dir = env.get(ENV_MODEL_DIR)
        if not model_dir:
            from src.config import load_config
            from src.model.train import model_dir as default_model_dir

            model_dir = str(default_model_dir(load_config()))
        ttl = int(env[ENV_TTL_DAYS]) if env.get(ENV_TTL_DAYS) else None
        url = env.get(ENV_REDIS_URL)
        store: HistoryStore
        predictions: PredictionLog
        if url:
            import redis as redis_lib

            client = redis_lib.Redis.from_url(url)
            prefix = env.get(ENV_REDIS_PREFIX, "fraud")
            store = RedisStore(client, prefix=prefix, ttl_days=ttl)
            predictions = RedisPredictionLog(client, prefix=prefix, ttl_days=ttl or 30)
        else:
            store, predictions = InMemoryStore(), InMemoryPredictionLog()
        threshold = float(env[ENV_THRESHOLD]) if env.get(ENV_THRESHOLD) else None
        window = int(env[ENV_DRIFT_WINDOW]) if env.get(ENV_DRIFT_WINDOW) else None
        min_samples = int(env[ENV_DRIFT_MIN_SAMPLES]) if env.get(ENV_DRIFT_MIN_SAMPLES) else None
        return cls.from_artifacts(Path(model_dir), store, predictions, threshold, env.get(ENV_MODEL_VERSION),
                                  window, min_samples)

    # ---- Feature ----

    def _features(self, tx: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], float]:
        """(bảng thô + feature `fe_*` một dòng, bản ghi dùng cho lịch sử, tỉ lệ thiếu). Chưa ghi lịch sử."""
        df, missing = raw_frame(tx)
        parts = [df]
        if self.use_time:
            parts.append(build.time_features(df))
        if self.use_amount:
            parts.append(build.amount_features(df))
        record = df[list(REPLAY_COLS)].to_dict("records")[0]
        if self.past_keys:
            past = compute_past_features(record, self.store, self.past_keys)
            parts.append(pd.DataFrame({c: np.array([past[c]], dtype="float32")
                                       for c in build.past_columns(self.past_keys)}))
        return pd.concat(parts, axis=1), record, missing

    def transform(self, tx: Mapping[str, Any]) -> pd.DataFrame:
        """Ma trận đầu vào mô hình (một dòng, đúng `feature_names`) của giao dịch; KHÔNG ghi lịch sử."""
        frame, _, _ = self._features(tx)
        return self.pipeline.transform(frame)

    # ---- Nghiệp vụ ----

    def predict(self, tx: Mapping[str, Any]) -> Prediction:
        """Chấm điểm một giao dịch rồi cập nhật lịch sử."""
        from src.model.train import score

        tid = int(tx[ID_COL])
        with self._lock:
            prev = self.predictions.get(tid)
            if prev is not None:
                return Prediction(tid, float(prev["score"]), bool(prev["is_fraud"]),
                                  float(prev["threshold"]), str(prev["model_version"]),
                                  float(prev.get("missing_ratio", 0.0)), cached=True)
            frame, record, missing = self._features(tx)  # OutOfOrderError -> chưa ghi gì
            X = self.pipeline.transform(frame)
            p = float(score(self.model, X)[0])
            flagged = p >= self.threshold
            if self.past_keys:
                update_history(record, self.store, self.past_keys)
            self.predictions.put(tid, {"score": p, "is_fraud": flagged, "threshold": self.threshold,
                                       "model_version": self.model_version, "missing_ratio": missing})
        if self.drift is not None:
            self.drift.observe({**tx, drift_lib.SCORE: p, drift_lib.MISSING_RATIO: missing})
        return Prediction(tid, p, flagged, self.threshold, self.model_version, missing)

    def feedback(self, transaction_id: int, is_fraud: bool) -> tuple[bool, bool]:
        """Ghi nhãn thật cho giao dịch đã chấm điểm.

        Trả về (nhãn mô hình đã dự đoán, True nếu là nhãn mới — False khi giao dịch đã có nhãn từ trước).
        Ném `UnknownTransactionError` nếu chưa chấm giao dịch này.
        """
        rec = self.predictions.get(int(transaction_id))
        if rec is None:
            raise UnknownTransactionError(transaction_id)
        is_new = self.predictions.set_label(int(transaction_id), bool(is_fraud))
        return bool(rec["is_fraud"]), is_new

    def health(self) -> dict[str, Any]:
        """Trạng thái mô hình và nơi lưu lịch sử."""
        is_redis = isinstance(self.store, RedisStore)
        redis_ok = self.store.ping() if isinstance(self.store, RedisStore) else False
        ok = redis_ok or not is_redis
        return {
            "status": "ok" if ok else "degraded",
            "model_loaded": True,
            "model_version": self.model_version,
            "feature_set": self.feature_set,
            "threshold": self.threshold,
            "store": "redis" if is_redis else "memory",
            "redis": redis_ok,
            "drift": self.drift is not None,
            "detail": None if ok else "Không kết nối được Redis",
        }


def _load_drift(model_dir: Path, meta: Mapping[str, Any], window: int | None,
                min_samples: int | None) -> drift_lib.DriftMonitor | None:
    """`DriftMonitor` từ `<model_dir>/drift_reference.json`; không có hoặc hỏng -> None (ghi log)."""
    from src.config import MonitoringConfig

    path = model_dir / drift_lib.REFERENCE_FILE
    if not path.exists():
        log.warning("Không có %s: /metrics sẽ không có PSI (chạy bước drift của pipeline)", path)
        return None
    try:
        reference, info = drift_lib.read_reference(path)
    except (ValueError, KeyError, OSError) as exc:
        log.error("Không đọc được mốc drift %s: %s", path, exc)
        return None
    if info.get("model_run_id") != meta.get("run_id") and drift_lib.SCORE in reference:
        log.warning("Mốc drift dựng cho mô hình %s, mô hình đang nạp là %s: bỏ mốc của điểm dự đoán",
                    info.get("model_run_id"), meta.get("run_id"))
        del reference[drift_lib.SCORE]
    defaults = MonitoringConfig  # giá trị mặc định của dataclass, không cần đọc config.yaml trong image
    return drift_lib.DriftMonitor(
        reference,
        window=window or defaults.psi_window,
        min_samples=min_samples or defaults.psi_min_samples,
        meta=info,
    )
