"""Metric đánh giá và cổng chất lượng.

Trách nhiệm:
- Metric giống `common/evaluate.py`: PR-AUC (chính), ROC-AUC, recall @ precision, best F1.
  Quy ước `y_score` càng cao càng nghi là gian lận.
- Bước `evaluate` của pipeline (`run_evaluate_step`): nạp mô hình đã lưu, chấm validation và test,
  ghi `reports_dir/evaluation.json`, ghi metric test vào run MLflow của lần train.
- Cổng chất lượng: so metric trên tập test với ngưỡng trong `config.quality_gate` và với mô hình
  đang chạy (nếu có). Chạy dạng lệnh `python -m src.model.evaluate` thì thoát mã 1 khi không đạt,
  để workflow train dừng lại.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

if TYPE_CHECKING:
    from src.config import Config, QualityGateConfig

log = logging.getLogger(__name__)

EVALUATION_FILE = "evaluation.json"
# (khoá metric, trường ngưỡng trong QualityGateConfig)
GATE_RULES = (("pr_auc", "min_pr_auc"), ("roc_auc", "min_roc_auc"),
              ("recall_at_precision", "min_recall_at_precision"))


@dataclass
class GateResult:
    passed: bool
    metrics: dict[str, float]
    reasons: list[str] = field(default_factory=list)  # lý do không đạt


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, target_precision: float) -> float:
    """Recall cao nhất khi precision >= target_precision."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ok = precision >= target_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def best_f1(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Ngưỡng cho F1 cao nhất, kèm precision và recall tại đó."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]  # bỏ điểm cuối không có ngưỡng
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.argmax(f1))
    return {
        "threshold": float(thresholds[i]),
        "precision": float(precision[i]),
        "recall": float(recall[i]),
        "f1": float(f1[i]),
    }


def evaluate(y_true: np.ndarray, y_score: np.ndarray, target_precision: float = 0.5) -> dict[str, float]:
    """Toàn bộ metric: pr_auc, roc_auc, recall_at_precision, best_f1 (kèm precision, recall, ngưỡng).

    Cùng công thức với `common.evaluate.evaluate`; khác tên một khoá: `recall_at_precision`
    (mức precision nằm ở khoá `target_precision`) thay cho `recall_at_p0.5`.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    if len(y_true) == 0 or y_true.min() == y_true.max():
        raise ValueError("Cần cả hai lớp trong y_true để tính metric")
    f1 = best_f1(y_true, y_score)
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "recall_at_precision": recall_at_precision(y_true, y_score, target_precision),
        "target_precision": float(target_precision),
        "best_f1": f1["f1"],
        "precision_at_best_f1": f1["precision"],
        "recall_at_best_f1": f1["recall"],
        "best_f1_threshold": f1["threshold"],
    }


def check_gate(
    metrics: dict[str, float],
    gate: QualityGateConfig,
    production_metrics: dict[str, float] | None = None,
) -> GateResult:
    """So metric với ngưỡng và với mô hình đang chạy.

    Không đạt khi một metric dưới ngưỡng (hoặc thiếu), hoặc PR-AUC thấp hơn mô hình đang chạy
    quá `max_drop_vs_production`.
    """
    reasons: list[str] = []
    for key, attr in GATE_RULES:
        threshold = getattr(gate, attr)
        value = metrics.get(key)
        if value is None or not np.isfinite(value):
            reasons.append(f"thiếu metric {key}")
        elif value < threshold:
            reasons.append(f"{key} = {value:.4f} < {attr} = {threshold}")
    if production_metrics is not None and "pr_auc" in production_metrics and "pr_auc" in metrics:
        drop = production_metrics["pr_auc"] - metrics["pr_auc"]
        if drop > gate.max_drop_vs_production:
            reasons.append(f"pr_auc = {metrics['pr_auc']:.4f} kém mô hình đang chạy "
                           f"({production_metrics['pr_auc']:.4f}) quá {gate.max_drop_vs_production}")
    return GateResult(passed=not reasons, metrics=dict(metrics), reasons=reasons)


# ---- Bước evaluate của pipeline ------------------------------------------------------------

def evaluation_path(cfg: Config) -> Path:
    return cfg.paths.reports_dir / EVALUATION_FILE


def _log_to_run(cfg: Config, run_id: str | None, report: dict[str, Any], path: Path) -> None:
    """Ghi metric test và kết quả cổng vào run MLflow của lần train; không có run thì chỉ cảnh báo."""
    if not run_id:
        return
    from src.model.train import setup_mlflow

    try:
        mlflow = setup_mlflow(cfg)
        with mlflow.start_run(run_id=run_id):
            for name, metrics in report["sets"].items():
                prefix = "valid_eval" if name == "validation" else name
                mlflow.log_metrics({f"{prefix}_{k}": float(v) for k, v in metrics.items()})
            mlflow.set_tags({"gate.passed": str(report["gate"]["passed"]).lower(),
                             "gate.set": report["gate"]["set"]})
            mlflow.log_artifact(str(path), artifact_path="reports")
    except Exception as exc:  # noqa: BLE001 - tracking hỏng không được làm sai kết quả cổng chất lượng
        log.warning("Không ghi được kết quả đánh giá vào MLflow run %s: %s", run_id, exc)


def run_evaluate_step(cfg: Config, production_metrics: dict[str, float] | None = None) -> GateResult:
    """Bước evaluate: chấm validation và test bằng mô hình đã lưu, ghi báo cáo, chạy cổng chất lượng.

    Dùng snapshot và mốc chia ghi trong `metadata.json` của mô hình (không phụ thuộc `latest.json`).
    Cổng đo trên test; nếu cách chia không có test (vd 0,8 / 0,2 khi tái lập pilot) thì đo trên validation
    và ghi rõ trong báo cáo.
    """
    from src.data.split import SplitSpec, time_split
    from src.features.build import load_feature_frame
    from src.model.train import load_artifacts, model_dir, score

    model, pipe, meta = load_artifacts(model_dir(cfg))
    spec = SplitSpec.from_dict(meta["split"])
    df = load_feature_frame(cfg, meta["snapshot_id"])
    parts = time_split(df, spec, cfg.columns.time)
    del df

    target, tp = cfg.columns.target, cfg.evaluation.target_precision
    sets: dict[str, dict[str, float]] = {}
    for name in ("validation", "test"):
        part = getattr(parts, name)
        if len(part) == 0:
            continue
        sets[name] = evaluate(part[target].to_numpy(), score(model, pipe.transform(part)), tp)
        sets[name]["n_rows"] = float(len(part))
        sets[name]["fraud_rate"] = float(part[target].mean())
        log.info("%s: PR-AUC = %.4f, ROC-AUC = %.4f, recall @ precision %.2f = %.4f, best F1 = %.4f",
                 name, sets[name]["pr_auc"], sets[name]["roc_auc"], tp,
                 sets[name]["recall_at_precision"], sets[name]["best_f1"])

    gate_set = "test" if "test" in sets else "validation"
    if gate_set != "test":
        log.warning("Cách chia không có tập test: cổng chất lượng đo trên validation")
    result = check_gate(sets[gate_set], cfg.quality_gate, production_metrics)
    report = {
        "snapshot_id": meta["snapshot_id"],
        "run_id": meta.get("run_id"),
        "code_commit": meta.get("code_commit"),
        "n_estimators": meta.get("n_estimators"),
        "n_features": meta.get("n_features"),
        "sets": sets,
        "gate": {"set": gate_set, "passed": result.passed, "reasons": result.reasons,
                 "thresholds": asdict(cfg.quality_gate),
                 "production_metrics": production_metrics},
    }
    path = evaluation_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _log_to_run(cfg, meta.get("run_id"), report, path)
    _report_gate(result, gate_set)
    return result


def _report_gate(result: GateResult, gate_set: str) -> None:
    if result.passed:
        log.info("Cổng chất lượng (%s): ĐẠT", gate_set)
    else:
        log.error("Cổng chất lượng (%s): KHÔNG ĐẠT - %s", gate_set, "; ".join(result.reasons))


def main(argv: list[str] | None = None) -> int:
    """Đọc metric đã lưu, chạy cổng chất lượng; trả về 0 nếu đạt, 1 nếu không.

    Không chấm lại mô hình: chỉ đọc `evaluation.json` do bước evaluate ghi và so với ngưỡng trong config
    (đổi ngưỡng thử bằng `--set quality_gate.min_pr_auc=0.99`). Chưa có báo cáo thì trả về 2.
    """
    from src.config import load_config, parse_overrides

    parser = argparse.ArgumentParser(prog="python -m src.model.evaluate",
                                     description="Cổng chất lượng mô hình")
    parser.add_argument("--config", type=Path, default=None, help="file cấu hình (mặc định config.yaml)")
    parser.add_argument("--metrics", type=Path, default=None,
                        help=f"báo cáo đánh giá (mặc định <reports_dir>/{EVALUATION_FILE})")
    parser.add_argument("--production-metrics", type=Path, default=None,
                        help="file JSON metric của mô hình đang chạy (cùng tập đo), có khoá pr_auc")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KHOÁ=GIÁ_TRỊ",
                        help="ghi đè một khoá config, vd quality_gate.min_pr_auc=0.99")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, parse_overrides(args.overrides))
    path = args.metrics or evaluation_path(cfg)
    if not path.exists():
        log.error("Chưa có báo cáo đánh giá %s; chạy bước evaluate trước", path)
        return 2
    report = json.loads(path.read_text(encoding="utf-8"))
    gate_set = report["gate"]["set"]
    production = (json.loads(args.production_metrics.read_text(encoding="utf-8"))
                  if args.production_metrics else None)
    result = check_gate(report["sets"][gate_set], cfg.quality_gate, production)
    _report_gate(result, gate_set)
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
