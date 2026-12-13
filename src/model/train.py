"""Huấn luyện mô hình, dừng sớm, log MLflow, lưu artifact.

Trách nhiệm:
- Tạo mô hình qua `make_model(algorithm, params)` để đổi thuật toán chỉ là đổi config;
  mọi mô hình theo giao diện `FraudModel` (fit, predict_proba).
- Như pilot (`fit_tuned` của notebook 07): dừng sớm trên `holdout_frac` cuối của train để chọn số cây,
  rồi train lại trên toàn bộ train với số cây = best_iteration / (1 - holdout_frac).
- Fit `FEPipeline` chỉ trên train; lưu mô hình + pipeline đã fit + metadata vào
  `paths.artifacts_dir / "model"`.
- Log lên MLflow: tham số, metric validation, hash dữ liệu (manifest), commit, schema version, artifact.

Tập validation chỉ dùng để đo; tập test không được đụng tới ở đây (bước `evaluate` mới dùng).
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from src.config import ROOT

if TYPE_CHECKING:
    from src.config import Config, EarlyStoppingConfig
    from src.data.ingest import Manifest
    from src.data.split import Splits, SplitSpec
    from src.features.build import FEPipeline

log = logging.getLogger(__name__)

MODEL_DIR = "model"                    # thư mục con của paths.artifacts_dir
MODEL_FILE = "model.txt"               # Booster dạng văn bản: không gắn phiên bản Python, nạp không chạy code
PIPELINE_FILE = "fe_pipeline.json"
METADATA_FILE = "metadata.json"
ARTIFACT_FORMAT = 1
EARLY_STOPPING_METRIC = "average_precision"


class FraudModel(Protocol):
    """Giao diện tối thiểu của một mô hình phân loại nhị phân."""

    def fit(self, X: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> FraudModel: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


class LightGBMModel:
    """LightGBM theo giao diện `FraudModel`, lưu / nạp bằng file văn bản của Booster.

    Sau `fit` giữ `LGBMClassifier`; sau `load` chỉ giữ `Booster`. `predict_proba` của hai trường hợp
    đi qua cùng một `Booster.predict` nên cho cùng điểm.
    """

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = dict(params)
        self._clf: Any = None
        self._booster: Any = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, **kwargs: Any) -> LightGBMModel:
        import lightgbm as lgb

        self._clf = lgb.LGBMClassifier(**self.params)
        self._clf.fit(X, y, **kwargs)
        self._booster = self._clf.booster_
        return self

    @property
    def booster(self) -> Any:
        if self._booster is None:
            raise RuntimeError("Mô hình chưa fit")
        return self._booster

    @property
    def best_iteration(self) -> int | None:
        """Số cây tốt nhất khi fit có dừng sớm; None nếu không dừng sớm hoặc mô hình nạp từ file."""
        return getattr(self._clf, "best_iteration_", None) or None

    @property
    def n_trees(self) -> int:
        return int(self.booster.num_trees())

    @property
    def feature_names(self) -> list[str]:
        return list(self.booster.feature_name())

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Mảng (n, 2): cột 1 là xác suất gian lận (quy ước của scikit-learn)."""
        p1 = np.asarray(self.booster.predict(X), dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def save(self, path: Path) -> Path:
        self.booster.save_model(str(path))
        return Path(path)

    @classmethod
    def load(cls, path: Path, params: dict[str, Any] | None = None) -> LightGBMModel:
        import lightgbm as lgb

        model = cls(params or {})
        model._booster = lgb.Booster(model_file=str(path))
        return model


@dataclass
class TrainResult:
    model: FraudModel
    pipeline: FEPipeline
    best_iteration: int
    n_estimators: int
    valid_metrics: dict[str, float] = field(default_factory=dict)
    run_id: str | None = None
    info: dict[str, Any] = field(default_factory=dict)  # số dòng, số cột, thời gian train, tham số đã dùng


def make_model(algorithm: str, params: dict[str, Any]) -> FraudModel:
    """Tạo mô hình theo tên thuật toán trong config (hiện có "lightgbm")."""
    if algorithm == "lightgbm":
        return LightGBMModel(params)
    raise ValueError(f"Thuật toán {algorithm!r} chưa được hỗ trợ (hiện có: lightgbm)")


def score(model: FraudModel, X: pd.DataFrame) -> np.ndarray:
    """Điểm nghi gian lận (xác suất lớp 1), càng cao càng nghi."""
    return np.asarray(model.predict_proba(X))[:, 1]


def find_best_iteration(
    X: pd.DataFrame, y: np.ndarray, algorithm: str, params: dict[str, Any], es: EarlyStoppingConfig
) -> int:
    """Dừng sớm trên phần cuối theo thời gian của train; trả về số cây tốt nhất.

    `X` phải theo thứ tự thời gian. Cắt theo vị trí dòng `int(n * (1 - holdout_frac))` như pilot;
    `params["n_estimators"]` là trần số cây; đo bằng PR-AUC (`average_precision`).
    """
    if algorithm != "lightgbm":
        raise ValueError(f"Dừng sớm chưa hỗ trợ thuật toán {algorithm!r}")
    import lightgbm as lgb

    cut = int(len(X) * (1 - es.holdout_frac))
    if cut <= 0 or cut >= len(X):
        raise ValueError(f"Không cắt được phần dừng sớm: {len(X)} dòng, holdout_frac={es.holdout_frac}")
    y = np.asarray(y)
    if y[:cut].min() == y[:cut].max() or y[cut:].min() == y[cut:].max():
        raise ValueError("Phần train hoặc phần dừng sớm chỉ có một lớp")
    inner = make_model(algorithm, {**params, "metric": EARLY_STOPPING_METRIC})
    inner.fit(X.iloc[:cut], y[:cut], eval_X=X.iloc[cut:], eval_y=y[cut:],
              callbacks=[lgb.early_stopping(es.rounds, verbose=False)])
    best = inner.best_iteration or inner.n_trees  # None khi chạm trần mà chưa dừng
    log.info("Dừng sớm: %d cây (trần %s, patience %d)", best, params.get("n_estimators"), es.rounds)
    return int(best)


def train(splits: Splits, cfg: Config) -> TrainResult:
    """Fit feature + mô hình trên train, đo trên validation.

    `splits` là các phần của bảng đã có cột `fe_*` (`build.load_feature_frame` hoặc `stateless_features`),
    theo thứ tự thời gian. Tập test không được dùng.
    """
    from src.features.build import FEPipeline
    from src.model.evaluate import evaluate

    target = cfg.columns.target
    pipe = FEPipeline.from_config(cfg).fit(splits.train)  # chỉ fit trên train
    X_tr, X_va = pipe.transform(splits.train), pipe.transform(splits.validation)
    y_tr, y_va = splits.train[target].to_numpy(), splits.validation[target].to_numpy()
    assert target not in X_tr.columns and cfg.columns.time not in X_tr.columns
    log.info("Train %d dòng x %d cột; validation %d dòng", *X_tr.shape, len(X_va))

    m = cfg.model
    start = time.perf_counter()
    best = find_best_iteration(X_tr, y_tr, m.algorithm, m.params, m.early_stopping)
    n_trees = int(round(best / (1 - m.early_stopping.holdout_frac)))
    final_params = {**m.params, "n_estimators": n_trees}
    model = make_model(m.algorithm, final_params).fit(X_tr, y_tr)
    seconds = round(time.perf_counter() - start, 1)
    log.info("Train lại trên toàn bộ train với %d cây (%.0f s cả hai lần fit)", n_trees, seconds)

    valid_metrics = evaluate(y_va, score(model, X_va), cfg.evaluation.target_precision)
    log.info("Validation: PR-AUC = %.4f, ROC-AUC = %.4f", valid_metrics["pr_auc"], valid_metrics["roc_auc"])
    return TrainResult(
        model=model, pipeline=pipe, best_iteration=best, n_estimators=n_trees, valid_metrics=valid_metrics,
        info={
            "algorithm": m.algorithm,
            "config_name": m.config_name,
            "params": final_params,
            "early_stopping": {"rounds": m.early_stopping.rounds,
                               "holdout_frac": m.early_stopping.holdout_frac,
                               "max_trees": m.params.get("n_estimators"), "metric": EARLY_STOPPING_METRIC},
            "target_precision": cfg.evaluation.target_precision,
            "n_features": X_tr.shape[1],
            "n_train": len(X_tr),
            "n_validation": len(X_va),
            "train_fraud_rate": round(float(y_tr.mean()), 6),
            "train_seconds": seconds,
        },
    )


# ---- Artifact ------------------------------------------------------------------------------

def model_dir(cfg: Config) -> Path:
    return cfg.paths.artifacts_dir / MODEL_DIR


def _versions() -> dict[str, str]:
    import lightgbm
    import sklearn

    return {"lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__}


def _write_metadata(meta: dict[str, Any], out_dir: Path) -> None:
    text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    (out_dir / METADATA_FILE).write_text(text, encoding="utf-8")


def save_artifacts(result: TrainResult, out_dir: Path, extra: dict[str, Any] | None = None) -> Path:
    """Lưu mô hình, pipeline đã fit, danh sách cột và metadata; trả về thư mục đã ghi.

    `extra` (snapshot, mốc chia, commit...) được gộp vào `metadata.json`.
    """
    from src.data.schema import SCHEMA_VERSION

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(result.model, LightGBMModel):
        raise ValueError(f"Chưa biết cách lưu mô hình kiểu {type(result.model).__name__}")
    result.model.save(out_dir / MODEL_FILE)
    result.pipeline.save(out_dir / PIPELINE_FILE)
    meta = {
        "format_version": ARTIFACT_FORMAT,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "schema_version": SCHEMA_VERSION,
        "feature_set": result.pipeline.set_name,
        "feature_names": result.pipeline.feature_names,
        "best_iteration": result.best_iteration,
        "n_estimators": result.n_estimators,
        "valid_metrics": result.valid_metrics,
        "run_id": result.run_id,
        "files": {"model": MODEL_FILE, "pipeline": PIPELINE_FILE},
        "versions": _versions(),
        **result.info,
        **(extra or {}),
    }
    _write_metadata(meta, out_dir)
    return out_dir


def load_artifacts(model_dir: Path) -> tuple[FraudModel, FEPipeline, dict[str, Any]]:
    """Nạp lại (mô hình, pipeline, metadata) đã lưu bằng `save_artifacts`."""
    from src.features.build import FEPipeline

    model_dir = Path(model_dir)
    meta_path = model_dir / METADATA_FILE
    if not meta_path.exists():
        raise FileNotFoundError(f"Chưa có mô hình ở {model_dir}; chạy bước train trước")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format_version") != ARTIFACT_FORMAT:
        raise ValueError(f"Artifact định dạng {meta.get('format_version')}, chỉ đọc được {ARTIFACT_FORMAT}")
    if meta.get("algorithm") != "lightgbm":
        raise ValueError(f"Chưa biết cách nạp mô hình {meta.get('algorithm')!r}")
    pipe = FEPipeline.load(model_dir / meta["files"]["pipeline"])
    model = LightGBMModel.load(model_dir / meta["files"]["model"], meta.get("params"))
    if model.feature_names != pipe.feature_names or pipe.feature_names != meta["feature_names"]:
        raise ValueError("Danh sách cột của mô hình, pipeline và metadata không khớp nhau")
    return model, pipe, meta


# ---- MLflow --------------------------------------------------------------------------------

def resolve_tracking_uri(uri: str) -> str:
    """Đường dẫn tương đối (vd `mlruns`) tính từ gốc repo; URI có scheme, đường dẫn tuyệt đối giữ nguyên."""
    if "://" in uri or uri.startswith(("file:", "sqlite:", "databricks")) or Path(uri).is_absolute():
        return uri
    return str(ROOT / uri)


def setup_mlflow(cfg: Config) -> Any:
    """Đặt tracking URI và experiment theo config (`MLFLOW_TRACKING_URI` đã được ưu tiên ở `load_config`).

    MLflow 3.18 từ chối backend thư mục (`mlruns`) nếu không đặt `MLFLOW_ALLOW_FILE_STORE=true`; khi URI là
    thư mục cục bộ thì đặt sẵn biến này (backend sqlite cần alembic, không có trong mlflow-skinny).
    """
    uri = resolve_tracking_uri(cfg.mlflow.tracking_uri)
    if "://" not in uri or uri.startswith("file:"):
        if "artifacts" in Path(uri).parts:
            # FileStore tách đường dẫn run theo thư mục "artifacts": đặt store dưới artifacts/ thì
            # tạo run báo "Run ... not found"
            raise ValueError(f"Thư mục tracking MLflow không được nằm dưới thư mục tên 'artifacts': {uri}")
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg.mlflow.experiment)
    return mlflow


def log_to_mlflow(
    result: TrainResult,
    cfg: Config,
    manifest: Manifest,
    artifacts: Path | None = None,
    split: SplitSpec | None = None,
) -> str:
    """Log tham số, metric, artifact và hash dữ liệu lên MLflow; trả về run_id.

    `artifacts` là thư mục `save_artifacts` đã ghi (log vào `model/`). Metric validation có tiền tố `valid_`;
    bước evaluate ghi thêm metric `test_` vào cùng run.
    """
    from src.data.ingest import _code_commit
    from src.data.schema import SCHEMA_VERSION
    from src.features.build import features_config_hash

    mlflow = setup_mlflow(cfg)
    f, m = cfg.features, cfg.model
    params: dict[str, Any] = {f"model.{k}": v for k, v in result.info.get("params", m.params).items()}
    params |= {
        "algorithm": m.algorithm,
        "config_name": m.config_name,
        "seed": cfg.seed,
        "early_stopping.rounds": m.early_stopping.rounds,
        "early_stopping.holdout_frac": m.early_stopping.holdout_frac,
        "early_stopping.max_trees": m.params.get("n_estimators"),
        "best_iteration": result.best_iteration,
        "n_estimators": result.n_estimators,
        "split.train": cfg.split.train,
        "split.validation": cfg.split.validation,
        "split.test": cfg.split.test,
        "features.set_name": f.set_name,
        "features.past_keys": ",".join(f.past_keys),
        "features.vreduce": f.vreduce.enabled,
        "features.config_hash": features_config_hash(f),
        "n_features": len(result.pipeline.feature_names),
        "target_precision": cfg.evaluation.target_precision,
    }
    tags = {
        "data.snapshot_id": manifest.snapshot_id,
        "data.sha256": manifest.data.get("sha256", ""),
        "data.n_rows": str(manifest.n_rows),
        "data.source": manifest.source.get("name", ""),
        "schema_version": SCHEMA_VERSION,
        "code_commit": _code_commit() or "unknown",
        "config_file": str(cfg.source) if cfg.source else "",
    }
    tags |= {f"data.source_sha256.{name}": sha for name, sha in manifest.source_hashes.items()}
    if split is not None:
        tags |= {"split.validation_start": str(split.validation_start),
                 "split.test_start": str(split.test_start)}

    with mlflow.start_run(run_name=f"{m.config_name}-{f.set_name}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics({f"valid_{k}": float(v) for k, v in result.valid_metrics.items()})
        for key in ("n_train", "n_validation", "train_seconds"):
            if key in result.info:
                mlflow.log_metric(key, float(result.info[key]))
        mlflow.log_dict(manifest.to_dict(), "data/manifest.json")
        if split is not None:
            mlflow.log_dict(split.to_dict(), "data/split.json")
        if artifacts is not None:
            mlflow.log_artifacts(str(artifacts), artifact_path=MODEL_DIR)
        result.run_id = run.info.run_id
    log.info("MLflow run %s (%s)", result.run_id, mlflow.get_tracking_uri())
    return result.run_id


# ---- Bước train của pipeline ---------------------------------------------------------------

def run_train_step(cfg: Config, snapshot_id: str | None = None) -> TrainResult:
    """Bước train: đọc snapshot + feature đã tính, cắt theo `split.json`, train, lưu artifact, log MLflow."""
    from src.data import ingest
    from src.data.ingest import _code_commit
    from src.data.split import SPLIT_FILE, read_split, time_split
    from src.features.build import features_config_hash, load_feature_frame

    snap = ingest.snapshot_dir(cfg, snapshot_id)
    manifest = ingest.read_manifest(snap)
    if not (snap / SPLIT_FILE).exists():
        raise FileNotFoundError(f"Snapshot {snap.name} chưa có {SPLIT_FILE}; chạy bước split trước")
    spec = read_split(snap / SPLIT_FILE)
    want = {"train": cfg.split.train, "validation": cfg.split.validation, "test": cfg.split.test}
    if any(abs(spec.fractions.get(k, -1.0) - v) > 1e-9 for k, v in want.items()):
        raise RuntimeError(f"{SPLIT_FILE} đang chia {spec.fractions}, config yêu cầu {want}; "
                           "chạy lại bước split")

    df = load_feature_frame(cfg, manifest.snapshot_id)
    splits = time_split(df, spec, cfg.columns.time)
    del df
    result = train(splits, cfg)

    extra = {
        "snapshot_id": manifest.snapshot_id,
        "data_sha256": manifest.data.get("sha256"),
        "features_config_hash": features_config_hash(cfg.features),
        "split": spec.to_dict(),
        "code_commit": _code_commit(),
        "seed": cfg.seed,
    }
    out = save_artifacts(result, model_dir(cfg), extra)
    log_to_mlflow(result, cfg, manifest, artifacts=out, split=spec)
    meta = json.loads((out / METADATA_FILE).read_text(encoding="utf-8"))
    meta["run_id"] = result.run_id
    meta["mlflow_tracking_uri"] = resolve_tracking_uri(cfg.mlflow.tracking_uri)
    _write_metadata(meta, out)
    log.info("Đã lưu mô hình vào %s", out)
    return result
