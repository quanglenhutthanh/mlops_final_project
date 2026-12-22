"""Training pipeline: ingest -> validate -> features -> train -> evaluate -> gate -> register.

Usage:
    python -m fraud.models.train                       # full run with configs/config.yaml
    python -m fraud.models.train --set data.sample_rows=100000
    python -m fraud.models.train --no-mlflow           # offline run (CI smoke test)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation

from fraud import __version__
from fraud.config import load_config
from fraud.constants import AMOUNT_COL, DRIFT_CATEGORICAL, DRIFT_NUMERIC, TARGET
from fraud.data.ingest import dataset_fingerprint, load_raw, time_split
from fraud.data.validate import validate_transactions
from fraud.features.builder import FeatureBuilder
from fraud.models.anomaly import AnomalyScorer
from fraud.models.ensemble import FraudModel
from fraud.models.evaluate import choose_thresholds, ranking_metrics, threshold_metrics
from fraud.monitoring.drift import build_reference

log = logging.getLogger("fraud.train")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _positive_weight(y: pd.Series, strategy: str) -> float:
    ratio = float((y == 0).sum() / max((y == 1).sum(), 1))
    return {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "balanced": ratio}[strategy]


def measure_latency(model: FraudModel, raw: pd.DataFrame, n: int = 200) -> dict[str, float]:
    """Single-transaction inference latency (the real-time path), in milliseconds."""
    rows = raw.drop(columns=[TARGET], errors="ignore").head(n)
    times = []
    for i in range(len(rows)):
        t0 = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        times.append((time.perf_counter() - t0) * 1000)
    return {"latency_p50_ms": float(np.percentile(times, 50)), "latency_p95_ms": float(np.percentile(times, 95))}


def train(cfg: dict) -> tuple[FraudModel, dict]:
    seed = cfg["model"]["seed"]
    d = cfg["data"]
    df = load_raw(d["raw_dir"], d["transaction_file"], d.get("identity_file"), d.get("sample_rows"))

    report = validate_transactions(df)
    for w in report.warnings:
        log.warning("data quality: %s", w)
    if not report.ok:
        raise ValueError(f"Data validation failed: {report.errors}")

    parts = time_split(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    train_df, val_a, val_b, test = (parts[k] for k in ("train", "val_a", "val_b", "test"))
    for name, part in parts.items():
        if part[TARGET].nunique() < 2:
            raise ValueError(f"split '{name}' has a single class; need more data")
    log.info("split sizes: %s", {k: len(v) for k, v in parts.items()})

    # ---- features (fit on the training window only)
    builder = FeatureBuilder().fit(train_df)
    X_train, X_val_a = builder.transform(train_df), builder.transform(val_a)

    # ---- supervised ensemble: gradient boosted trees with class weighting
    g = dict(cfg["model"]["gbm"])
    stop_rounds = g.pop("early_stopping_rounds")
    imbalance = g.pop("imbalance", "sqrt")
    gbm = LGBMClassifier(**g, scale_pos_weight=_positive_weight(train_df[TARGET], imbalance),
                         random_state=seed, n_jobs=-1, verbose=-1)
    gbm.fit(X_train, train_df[TARGET], eval_set=[(X_val_a, val_a[TARGET])], eval_metric="average_precision",
            callbacks=[early_stopping(stop_rounds, verbose=False), log_evaluation(0)])

    # ---- unsupervised detectors on legitimate traffic only
    a = cfg["model"]
    anomaly = AnomalyScorer(iforest_params=a["isolation_forest"], hidden_layers=a["autoencoder"]["hidden_layers"],
                            ae_max_iter=a["autoencoder"]["max_iter"], max_rows=a["anomaly_max_rows"], seed=seed)
    anomaly.fit(X_train[train_df[TARGET].to_numpy() == 0])

    # ---- stacking meta-learner on val_a, model selection + thresholds on val_b
    model = FraudModel(builder=builder, gbm=gbm, anomaly=anomaly).fit_meta(val_a, val_a[TARGET].to_numpy())
    val_scores = model.candidate_scores(val_b)
    test_scores = model.candidate_scores(test)
    metrics: dict[str, float] = {}
    for name in val_scores:
        for split, scores, part in (("val", val_scores, val_b), ("test", test_scores, test)):
            for k, v in ranking_metrics(part[TARGET].to_numpy(), scores[name]).items():
                metrics[f"{split}_{name}_{k}"] = v
    # Keep the simpler model unless stacking is clearly better on unseen validation data.
    gain = metrics["val_ensemble_pr_auc"] - metrics["val_gbm_pr_auc"]
    model.mode = "ensemble" if gain > 0.002 else "gbm"
    log.info("champion: %s (ensemble PR-AUC gain on val_b = %+.4f)", model.mode, gain)

    dec = cfg["decision"]
    thresholds = choose_thresholds(val_b[TARGET].to_numpy(), val_scores[model.mode], val_b[AMOUNT_COL].to_numpy(),
                                   dec["review_cost"], dec["fn_cost_multiplier"], dec["block_min_precision"],
                                   dec.get("max_flag_rate", 0.5))
    model.review_threshold = thresholds["review_threshold"]
    model.block_threshold = thresholds["block_threshold"]

    y_test, s_test = test[TARGET].to_numpy(), test_scores[model.mode]
    for k, v in threshold_metrics(y_test, s_test, model.review_threshold).items():
        metrics[f"test_review_{k}"] = float(v)
    for k, v in threshold_metrics(y_test, s_test, model.block_threshold).items():
        metrics[f"test_block_{k}"] = float(v)
    for k in ("pr_auc", "roc_auc", "recall_at_1pct_fpr"):
        metrics[f"test_champion_{k}"] = metrics[f"test_{model.mode}_{k}"]
    metrics.update(measure_latency(model, test))

    fingerprint = dataset_fingerprint(df)
    model.version = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{fingerprint[:6]}"
    model.metadata = {
        "version": model.version,
        "package_version": __version__,
        "trained_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "dataset_fingerprint": fingerprint,
        "rows": {k: len(v) for k, v in parts.items()},
        "fraud_rate": float(df[TARGET].mean()),
        "champion": model.mode,
        "best_iteration": int(gbm.best_iteration_ or g["n_estimators"]),
        "thresholds": thresholds,
        "metrics": metrics,
        "features": builder.feature_names_,
        "data_quality": report.to_dict(),
    }
    # Reference for drift monitoring = most recent labelled window the model did not train on.
    model.metadata["drift_reference"] = build_reference(val_b, val_scores[model.mode], DRIFT_NUMERIC,
                                                        DRIFT_CATEGORICAL)
    return model, cfg


def check_gates(metrics: dict, gates: dict) -> list[str]:
    failures = []
    if metrics["test_champion_pr_auc"] < gates["min_pr_auc"]:
        failures.append(f"PR-AUC {metrics['test_champion_pr_auc']:.3f} < {gates['min_pr_auc']}")
    if metrics["test_champion_roc_auc"] < gates["min_roc_auc"]:
        failures.append(f"ROC-AUC {metrics['test_champion_roc_auc']:.3f} < {gates['min_roc_auc']}")
    if metrics["latency_p95_ms"] > gates["max_p95_latency_ms"]:
        failures.append(f"p95 latency {metrics['latency_p95_ms']:.1f}ms > {gates['max_p95_latency_ms']}ms")
    return failures


def save_artifacts(model: FraudModel, model_dir: str | Path) -> Path:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib", compress=3)
    (model_dir / "metadata.json").write_text(json.dumps(model.metadata, indent=2, default=str), encoding="utf-8")
    return model_dir


def log_to_mlflow(model: FraudModel, cfg: dict, model_dir: Path, gate_failures: list[str]) -> None:
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name=model.version):
        flat = pd.json_normalize({k: cfg[k] for k in ("split", "model", "decision", "data")}, sep=".").iloc[0]
        mlflow.log_params({k: str(v) for k, v in flat.items()})
        mlflow.log_metrics(model.metadata["metrics"])
        mlflow.log_metrics({"review_threshold": model.review_threshold, "block_threshold": model.block_threshold})
        mlflow.set_tags({
            "champion": model.mode, "git_sha": model.metadata["git_sha"],
            "dataset_fingerprint": model.metadata["dataset_fingerprint"],
            "quality_gates": "failed" if gate_failures else "passed",
        })
        mlflow.log_artifacts(str(model_dir), artifact_path="model")
        if not gate_failures:
            try:  # the registry needs a database-backed tracking server
                from mlflow import MlflowClient
                client = MlflowClient()
                name = cfg["mlflow"]["registered_model"]
                try:
                    client.create_registered_model(name)
                except Exception:
                    pass
                run_id = mlflow.active_run().info.run_id
                mv = client.create_model_version(name, f"runs:/{run_id}/model", run_id,
                                                 tags={"version": model.version})
                client.set_registered_model_alias(name, "champion", mv.version)
                log.info("registered %s v%s with alias 'champion'", name, mv.version)
            except Exception as exc:
                log.warning("model registry step skipped: %s", exc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the fraud detection model")
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="key.sub=value")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-gate", action="store_true", help="save the model even if quality gates fail")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, args.set)
    model, cfg = train(cfg)
    m = model.metadata["metrics"]
    failures = check_gates(m, cfg["quality_gates"])
    model.metadata["quality_gates"] = {"passed": not failures, "failures": failures}

    summary = {k: round(m[k], 4) for k in sorted(m) if k.startswith("test_") and k.endswith(("pr_auc", "roc_auc"))}
    log.info("test metrics: %s", json.dumps(summary))
    log.info("review@%.4f: precision=%.3f recall=%.3f | p95 latency=%.1fms", model.review_threshold,
             m["test_review_precision"], m["test_review_recall"], m["latency_p95_ms"])

    blocked = bool(failures) and not args.no_gate
    out_dir = Path(cfg["artifacts"]["model_dir"])
    if blocked:
        out_dir = out_dir.parent / "rejected"  # never overwrite the serving model with a failing one
    save_artifacts(model, out_dir)
    if not args.no_mlflow:
        log_to_mlflow(model, cfg, out_dir, failures)
    if failures:
        log.error("quality gates failed: %s", failures)
    else:
        log.info("model %s saved to %s", model.version, out_dir)
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
