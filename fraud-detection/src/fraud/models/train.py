"""Training pipeline: ingest -> validate -> features -> train -> evaluate -> gate -> register.

Usage:
    python -m fraud.models.train                       # full run with configs/config.yaml
    python -m fraud.models.train --set data.sample_rows=100000
    python -m fraud.models.train --no-mlflow           # offline run (CI smoke test)
"""

from __future__ import annotations

import argparse
import gc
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

from fraud import __version__
from fraud.config import load_config
from fraud.constants import AMOUNT_COL, DRIFT_CATEGORICAL, DRIFT_NUMERIC, TARGET, TIME_COL
from fraud.data.ingest import dataset_fingerprint, load_raw, time_split
from fraud.data.validate import validate_transactions
from fraud.features.builder import FeatureBuilder
from fraud.features.history import make_uid
from fraud.models.classical import LightGBMModel, LogisticModel, ModelTable, RandomForestModel
from fraud.models.ensemble import SERVABLE, SUPERVISED, FraudModel
from fraud.models.evaluate import (
    choose_thresholds,
    comparison_metrics,
    max_f1_threshold,
    ranking_metrics,
    threshold_metrics,
)
from fraud.monitoring.drift import build_reference

log = logging.getLogger("fraud.train")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def measure_latency(model: FraudModel, raw: pd.DataFrame, n: int = 200) -> dict[str, float]:
    """Single-transaction inference latency (the real-time path), in milliseconds."""
    rows = raw.drop(columns=[TARGET], errors="ignore").head(n)
    times = []
    for i in range(len(rows)):
        t0 = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        times.append((time.perf_counter() - t0) * 1000)
    return {"latency_p50_ms": float(np.percentile(times, 50)), "latency_p95_ms": float(np.percentile(times, 95))}


def build_candidate(name: str, model_cfg: dict):
    """Untrained supervised model. PyTorch is imported only when a neural model is requested."""
    seed = model_cfg["seed"]
    if name in ("mlp", "gru"):
        from fraud.models.deep import GRUModel, MLPModel
        return {"mlp": MLPModel, "gru": GRUModel}[name](model_cfg[name], model_cfg["deep_training"], seed)
    return {"lr": LogisticModel, "random_forest": RandomForestModel,
            "lightgbm": LightGBMModel}[name](model_cfg[name], seed)


def train(cfg: dict) -> tuple[FraudModel, dict[str, np.ndarray]]:
    """Train every candidate; return the winner and the validation/test scores of all of them."""
    mc, d, dec = cfg["model"], cfg["data"], cfg["decision"]
    unknown = set(mc["candidates"]) - set(SUPERVISED)
    if unknown or not mc["candidates"]:
        raise ValueError(f"model.candidates must be a non-empty subset of {SUPERVISED}, got {mc['candidates']}")
    df = load_raw(d["raw_dir"], d["transaction_file"], d.get("identity_file"), d.get("sample_rows"))

    report = validate_transactions(df)
    for w in report.warnings:
        log.warning("data quality: %s", w)
    if not report.ok:
        raise ValueError(f"Data validation failed: {report.errors}")

    parts = time_split(df, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    for name, part in parts.items():
        if part[TARGET].nunique() < 2:
            raise ValueError(f"split '{name}' has a single class; need more data")
    rows = {k: len(v) for k, v in parts.items()}
    log.info("split sizes: %s", rows)
    fingerprint, fraud_rate = dataset_fingerprint(df), float(df[TARGET].mean())

    # ---- features (fit on the training window only)
    builder = FeatureBuilder(seed=mc["seed"]).fit(parts["train"])
    bounds = np.cumsum([0, *rows.values()])
    table = ModelTable(X=builder.transform(df), y=df[TARGET].to_numpy().astype("int64"), dt=df[TIME_COL].to_numpy(),
                       uid=make_uid(df).to_numpy(dtype="object"),
                       splits={k: slice(int(a), int(b)) for k, a, b in zip(rows, bounds, bounds[1:], strict=False)})
    val, latency_rows = parts["val"].copy(), parts["test"].head(200).copy()
    del df, parts  # over 1 GB of raw columns that training no longer needs
    gc.collect()

    # ---- supervised candidates, one at a time; only the best so far (validation PR-AUC) stays in memory
    scores: dict[str, dict[str, np.ndarray]] = {}
    training_info: dict[str, dict] = {}
    best_pr_auc, winner, champion = -1.0, None, ""
    for name in mc["candidates"]:
        start = time.perf_counter()
        candidate = build_candidate(name, mc)
        scores[name] = candidate.fit_score(table)
        training_info[name] = {**candidate.info, "seconds": round(time.perf_counter() - start, 1)}
        pr_auc = ranking_metrics(table.target("val"), scores[name]["val"])["pr_auc"]
        log.info("%s: val PR-AUC %.4f %s", name, pr_auc, training_info[name])
        if pr_auc > best_pr_auc:
            best_pr_auc, winner, champion = pr_auc, candidate, name
        del candidate
        gc.collect()

    # ---- evaluation: six metrics per model, F1 threshold from validation
    y = {split: table.target(split) for split in ("val", "test")}
    comparison, metrics = {}, {}
    for name, s in scores.items():
        threshold = max_f1_threshold(y["val"], s["val"])
        comparison[name] = {"f1_threshold": threshold,
                            **{split: comparison_metrics(y[split], s[split], threshold) for split in y}}
        for split in y:
            metrics |= {f"{split}_{name}_{k}": v for k, v in comparison[name][split].items()}
    for split in y:
        metrics[f"{split}_baseline_pr_auc"] = float(y[split].mean())  # PR-AUC of a random scorer
    metrics |= {f"test_champion_{k}": v for k, v in comparison[champion]["test"].items()}

    # ---- decision thresholds of the winner, chosen by cost on validation
    model = FraudModel(builder=builder, estimator=winner, mode=champion)
    thresholds = choose_thresholds(y["val"], scores[champion]["val"], val[AMOUNT_COL].to_numpy(),
                                   dec["review_cost"], dec["fn_cost_multiplier"], dec["block_min_precision"],
                                   dec.get("max_flag_rate", 0.5))
    model.review_threshold = thresholds["review_threshold"]
    model.block_threshold = thresholds["block_threshold"]
    for name, threshold in (("review", model.review_threshold), ("block", model.block_threshold)):
        at = threshold_metrics(y["test"], scores[champion]["test"], threshold)
        metrics |= {f"test_{name}_{k}": float(v) for k, v in at.items()}
    metrics |= measure_latency(model, latency_rows)

    model.version = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{fingerprint[:6]}"
    model.metadata = {
        "version": model.version,
        "package_version": __version__,
        "trained_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "dataset_fingerprint": fingerprint,
        "rows": rows,
        "fraud_rate": fraud_rate,
        "champion": champion,
        "model_comparison": comparison,
        "training_info": training_info,
        "thresholds": thresholds,
        "metrics": metrics,
        "features": builder.feature_names_,
        "data_quality": report.to_dict(),
        # Reference for drift monitoring = most recent labelled window the model did not train on.
        "drift_reference": build_reference(val, scores[champion]["val"], DRIFT_NUMERIC, DRIFT_CATEGORICAL),
    }
    flat = {f"{split}_{name}": s[split].astype("float32") for name, s in scores.items() for split in s}
    return model, {"y_val": y["val"], "y_test": y["test"], **flat}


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
    model, scores = train(cfg)
    m = model.metadata["metrics"]
    failures = check_gates(m, cfg["quality_gates"])
    if model.mode not in SERVABLE:
        failures.append(f"the winner {model.mode!r} cannot be served by the API (servable: {SERVABLE})")
    model.metadata["quality_gates"] = {"passed": not failures, "failures": failures}

    summary = {k: round(m[k], 4) for k in sorted(m) if k.startswith("test_") and k.endswith(("pr_auc", "roc_auc"))}
    log.info("champion: %s | test metrics: %s", model.mode, json.dumps(summary))
    log.info("review@%.4f: precision=%.3f recall=%.3f | p95 latency=%.1fms", model.review_threshold,
             m["test_review_precision"], m["test_review_recall"], m["latency_p95_ms"])

    blocked = bool(failures) and not args.no_gate
    out_dir = Path(cfg["artifacts"]["model_dir"])
    if blocked:
        out_dir = out_dir.parent / "rejected"  # never overwrite the serving model with a failing one
    save_artifacts(model, out_dir)
    np.savez_compressed(out_dir / "candidate_scores.npz", **scores)  # curves and error analysis without retraining
    if not args.no_mlflow:
        log_to_mlflow(model, cfg, out_dir, failures)
    if failures:
        log.error("quality gates failed: %s", failures)
    else:
        log.info("model %s saved to %s", model.version, out_dir)
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
