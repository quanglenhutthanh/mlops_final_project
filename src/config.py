"""Đọc `config.yaml` thành các dataclass có kiểu.

Thứ tự chọn file cấu hình: tham số `path` > biến môi trường `FRAUD_CONFIG` > `config.yaml` ở gốc repo.
`overrides` (dict lồng nhau) ghi đè từng khoá sau khi đọc file, dùng cho notebook Kaggle hoặc
khi tái lập cách chia của pilot. Đường dẫn tương đối trong mục `paths` tính từ gốc repo.

Mỗi mục là một dataclass bất biến; khoá lạ trong YAML gây lỗi ngay khi đọc để tránh gõ sai tên.
"""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"
CONFIG_ENV_VAR = "FRAUD_CONFIG"
MLFLOW_ENV_VAR = "MLFLOW_TRACKING_URI"
RAW_DIR_ENV_VAR = "FRAUD_RAW_DIR"  # ghi đè paths.raw_dir (Kaggle, CI); đọc ở src.data.ingest


@dataclass(frozen=True)
class ColumnsConfig:
    target: str
    id: str
    time: str


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    validated_dir: Path
    quarantine_dir: Path
    features_dir: Path
    artifacts_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class SplitConfig:
    """Tỉ lệ chia theo thời gian; tổng phải bằng 1, train và validation phải dương."""

    train: float
    validation: float
    test: float

    def __post_init__(self) -> None:
        for name in ("train", "validation", "test"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"split.{name} phải nằm trong [0, 1], đang là {value}")
        if self.train <= 0 or self.validation <= 0:
            raise ValueError("split.train và split.validation phải lớn hơn 0")
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Tổng tỉ lệ chia phải bằng 1, đang là {total}")


@dataclass(frozen=True)
class ValidationConfig:
    """Cách kiểm tra dữ liệu (`src.data.validate`).

    `strict_columns`: True thì thiếu bất kỳ cột nào của schema là lỗi cứng; False (giai đoạn thử nghiệm)
    thì chỉ cột khoá là bắt buộc, thiếu cột khác chỉ cảnh báo. Các trường còn lại là ngưỡng cảnh báo.
    """

    strict_columns: bool
    max_missing_increase: float
    fraud_rate_min: float
    fraud_rate_max: float
    min_identity_coverage: float
    max_time_gap_days: float


@dataclass(frozen=True)
class VReduceConfig:
    enabled: bool
    threshold: float
    sample: int


@dataclass(frozen=True)
class FeaturesConfig:
    set_name: str
    time: bool
    amount: bool
    past_keys: tuple[str, ...]
    freq_cols: tuple[str, ...]
    vreduce: VReduceConfig
    # Chỉ dùng cho bộ `kaggle_*` (src.features.kaggle): thư mục có test_transaction.csv + test_identity.csv
    # không nhãn, gộp vào khi tính thống kê nhóm như notebook gốc. None: chỉ tính trên snapshot.
    kaggle_unlabeled_dir: str | None = None


@dataclass(frozen=True)
class EarlyStoppingConfig:
    rounds: int
    holdout_frac: float


@dataclass(frozen=True)
class ModelConfig:
    algorithm: str
    config_name: str
    params: dict[str, Any]
    early_stopping: EarlyStoppingConfig


@dataclass(frozen=True)
class EvaluationConfig:
    target_precision: float


@dataclass(frozen=True)
class QualityGateConfig:
    min_pr_auc: float
    min_roc_auc: float
    min_recall_at_precision: float
    max_drop_vs_production: float


@dataclass(frozen=True)
class MlflowConfig:
    tracking_uri: str
    experiment: str
    registered_model: str


@dataclass(frozen=True)
class MonitoringConfig:
    psi_bins: int
    psi_warn: float
    psi_alert: float
    # Cột thô theo dõi PSI ở API (ngoài điểm dự đoán và tỉ lệ ô thiếu, luôn được theo dõi)
    psi_features: tuple[str, ...] = ("TransactionAmt", "C1", "C13", "dist1")
    psi_window: int = 2000        # số giao dịch gần nhất API dùng để tính PSI
    psi_min_samples: int = 200    # chưa đủ số giao dịch này thì API chưa xuất PSI

    def __post_init__(self) -> None:
        object.__setattr__(self, "psi_features", tuple(self.psi_features))


@dataclass(frozen=True)
class Config:
    seed: int
    columns: ColumnsConfig
    paths: PathsConfig
    split: SplitConfig
    validation: ValidationConfig
    features: FeaturesConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    quality_gate: QualityGateConfig
    mlflow: MlflowConfig
    monitoring: MonitoringConfig
    source: Path | None = None  # file cấu hình đã đọc, để log lên MLflow


def _deep_merge(base: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def config_from_dict(raw: Mapping[str, Any], source: Path | None = None) -> Config:
    """Dựng `Config` từ dict (nội dung YAML). Thiếu khoá hoặc thừa khoá đều báo lỗi."""
    try:
        feats = dict(raw["features"])
        model = dict(raw["model"])
        validation = dict(raw["validation"])
        mlflow = dict(raw["mlflow"])
        mlflow["tracking_uri"] = os.environ.get(MLFLOW_ENV_VAR, mlflow["tracking_uri"])
        return Config(
            seed=int(raw["seed"]),
            columns=ColumnsConfig(**raw["columns"]),
            paths=PathsConfig(**{k: _resolve(v) for k, v in raw["paths"].items()}),
            split=SplitConfig(**{k: float(v) for k, v in raw["split"].items()}),
            validation=ValidationConfig(
                strict_columns=bool(validation.pop("strict_columns")),
                **{k: float(v) for k, v in validation.items()},
            ),
            features=FeaturesConfig(
                set_name=feats.pop("set_name"),
                time=bool(feats.pop("time")),
                amount=bool(feats.pop("amount")),
                past_keys=tuple(feats.pop("past_keys")),
                freq_cols=tuple(feats.pop("freq_cols")),
                vreduce=VReduceConfig(**feats.pop("vreduce")),
                **feats,  # khoá lạ còn sót lại -> TypeError
            ),
            model=ModelConfig(
                algorithm=model.pop("algorithm"),
                config_name=model.pop("config_name"),
                params=dict(model.pop("params")),
                early_stopping=EarlyStoppingConfig(**model.pop("early_stopping")),
                **model,
            ),
            evaluation=EvaluationConfig(**raw["evaluation"]),
            quality_gate=QualityGateConfig(**raw["quality_gate"]),
            mlflow=MlflowConfig(**mlflow),
            monitoring=MonitoringConfig(**raw["monitoring"]),
            source=source,
        )
    except KeyError as exc:
        raise ValueError(f"config thiếu khoá {exc}") from exc
    except TypeError as exc:
        raise ValueError(f"config sai cấu trúc: {exc}") from exc


def parse_overrides(items: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Đổi các chuỗi `a.b.c=giá_trị` (tham số `--set` của dòng lệnh) thành dict lồng nhau cho `overrides`.

    Giá trị đọc theo cú pháp YAML: `0.8` là số, `true` là bool, `[uid, card1]` là danh sách.
    """
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        parts = [p.strip() for p in key.split(".")]
        if not sep or not all(parts):
            raise ValueError(f"Ghi đè config phải có dạng khoá.con=giá_trị, đang là {item!r}")
        node = out
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Ghi đè config mâu thuẫn ở khoá {key!r}")
        node[parts[-1]] = yaml.safe_load(value)
    return out


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Đọc file cấu hình YAML, áp `overrides` rồi trả về `Config`."""
    if path is None:
        path = os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH)
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} không phải một mapping YAML")
    if overrides:
        raw = _deep_merge(raw, overrides)
    return config_from_dict(raw, source=path.resolve())
