"""Chặng huấn luyện: tham số config, train trên dữ liệu giả lập, artifact, MLflow, metric, cổng chất lượng."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from src.config import ROOT, load_config
from src.data import ingest
from src.data.split import Splits, read_split, time_split
from src.features import build
from src.model import evaluate as ev
from src.model import train as tr
from src.pipeline import DATA_STEPS, run
from tests.conftest import make_data_cfg

# Tham số tune_big_reg theo pilot/07_report.md
TUNE_BIG_REG = {
    "learning_rate": 0.03,
    "num_leaves": 255,
    "min_child_samples": 100,
    "colsample_bytree": 0.4,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
}
# Dữ liệu giả lập chỉ có 1000 dòng: ít cây, lá nhỏ để train xong trong vài giây
SMALL_MODEL = {"params": {"n_estimators": 60, "min_child_samples": 10}, "early_stopping": {"rounds": 10}}
OPEN_GATE = {"min_pr_auc": 0.0, "min_roc_auc": 0.0, "min_recall_at_precision": 0.0}


def test_model_params_are_tune_big_reg(cfg):
    assert cfg.model.algorithm == "lightgbm"
    assert cfg.model.config_name == "tune_big_reg"
    for key, value in TUNE_BIG_REG.items():
        assert cfg.model.params[key] == value, key
    assert cfg.model.params["n_estimators"] == 3000
    assert cfg.model.early_stopping.rounds == 100
    assert cfg.model.early_stopping.holdout_frac == 0.2


def test_lightgbm_accepts_params(cfg):
    lightgbm = pytest.importorskip("lightgbm")
    model = lightgbm.LGBMClassifier(**cfg.model.params)
    assert model.get_params()["num_leaves"] == 255


def test_quality_gate_thresholds_are_valid(cfg):
    g = cfg.quality_gate
    for value in (g.min_pr_auc, g.min_roc_auc, g.min_recall_at_precision):
        assert 0.0 < value < 1.0
    assert 0.0 <= g.max_drop_vs_production < 0.05


def test_make_model_rejects_unknown_algorithm():
    with pytest.raises(ValueError, match="chưa được hỗ trợ"):
        tr.make_model("xgboost", {})


def test_resolve_tracking_uri():
    assert tr.resolve_tracking_uri("mlruns") == str(ROOT / "mlruns")
    assert tr.resolve_tracking_uri("/tmp/mlruns") == "/tmp/mlruns"
    for uri in ("http://mlflow:5000", "sqlite:///mlflow.db", "file:///tmp/mlruns"):
        assert tr.resolve_tracking_uri(uri) == uri


def test_mlflow_store_under_artifacts_is_rejected(tmp_path):
    cfg = load_config(overrides={"mlflow": {"tracking_uri": str(tmp_path / "artifacts" / "mlruns")}})
    with pytest.raises(ValueError, match="artifacts"):
        tr.setup_mlflow(cfg)


# ---- Train trên dữ liệu giả lập ----------------------------------------------------------------

@pytest.fixture(scope="module")
def trained(tmp_path_factory, raw_dir):
    """Chạy bốn bước dữ liệu + feature rồi bước train một lần cho cả module; trả về (cfg, TrainResult)."""
    root = tmp_path_factory.mktemp("train")
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("FRAUD_RAW_DIR", raising=False)
        mp.delenv("MLFLOW_TRACKING_URI", raising=False)
        cfg = make_data_cfg(root, raw_dir, model=SMALL_MODEL, quality_gate=OPEN_GATE)
        assert run(cfg, (*DATA_STEPS, "features")) == 0
        result = tr.run_train_step(cfg)
    return cfg, result


def _splits(cfg) -> Splits:
    snap = ingest.snapshot_dir(cfg)
    return time_split(build.load_feature_frame(cfg), read_split(snap / "split.json"), cfg.columns.time)


def test_train_runs_on_fixture(trained):
    """Train trên dữ liệu giả lập với ít cây; lưu và nạp lại artifact cho cùng điểm."""
    cfg, result = trained
    out = tr.model_dir(cfg)
    assert {p.name for p in out.iterdir()} == {tr.MODEL_FILE, tr.PIPELINE_FILE, tr.METADATA_FILE}

    es = cfg.model.early_stopping
    assert 1 <= result.best_iteration <= cfg.model.params["n_estimators"]
    assert result.n_estimators == round(result.best_iteration / (1 - es.holdout_frac))
    assert result.model.n_trees == result.n_estimators

    model, pipe, meta = tr.load_artifacts(out)
    assert pipe.feature_names == result.pipeline.feature_names == meta["feature_names"]
    assert not {cfg.columns.target, cfg.columns.time, cfg.columns.id} & set(pipe.feature_names)
    assert meta["n_estimators"] == result.n_estimators and meta["best_iteration"] == result.best_iteration
    assert meta["run_id"] == result.run_id
    assert meta["snapshot_id"] == ingest.read_manifest(ingest.snapshot_dir(cfg)).snapshot_id
    assert meta["split"]["fractions"] == {"train": 0.7, "validation": 0.15, "test": 0.15}
    assert meta["params"]["learning_rate"] == 0.03 and meta["config_name"] == "tune_big_reg"

    parts = _splits(cfg)
    for part in (parts.validation, parts.test):
        before = tr.score(result.model, result.pipeline.transform(part))
        after = tr.score(model, pipe.transform(part))
        np.testing.assert_array_equal(before, after)
        assert before.shape == (len(part),) and ((before >= 0) & (before <= 1)).all()

    y_va = parts.validation[cfg.columns.target].to_numpy()
    scores = tr.score(model, pipe.transform(parts.validation))
    again = ev.evaluate(y_va, scores, cfg.evaluation.target_precision)
    assert again == pytest.approx(result.valid_metrics)
    assert meta["valid_metrics"] == pytest.approx(result.valid_metrics)


def test_train_fits_on_train_only_and_ignores_test(trained):
    """Pipeline feature chỉ học từ train; `train()` không đọc tập test (truyền None vẫn ra cùng kết quả)."""
    cfg, result = trained
    parts = _splits(cfg)
    again = tr.train(Splits(parts.train, parts.validation, None), cfg)
    assert again.best_iteration == result.best_iteration
    assert again.valid_metrics == pytest.approx(result.valid_metrics)

    card1 = result.pipeline.freq.maps["card1"]
    expected = parts.train["card1"].value_counts(normalize=True)
    assert card1.to_dict() == pytest.approx(expected.to_dict())


def test_find_best_iteration_respects_cap(trained):
    cfg, result = trained
    parts = _splits(cfg)
    X = result.pipeline.transform(parts.train)
    y = parts.train[cfg.columns.target].to_numpy()
    params = {**cfg.model.params, "n_estimators": 3}
    assert 1 <= tr.find_best_iteration(X, y, "lightgbm", params, cfg.model.early_stopping) <= 3
    with pytest.raises(ValueError, match="một lớp"):
        tr.find_best_iteration(X, np.zeros(len(X), dtype=int), "lightgbm", params, cfg.model.early_stopping)


def test_mlflow_run_has_params_metrics_artifacts(trained):
    from mlflow.tracking import MlflowClient

    cfg, result = trained
    manifest = ingest.read_manifest(ingest.snapshot_dir(cfg))
    client = MlflowClient(tracking_uri=tr.resolve_tracking_uri(cfg.mlflow.tracking_uri))
    run_ = client.get_run(result.run_id)
    assert client.get_experiment(run_.info.experiment_id).name == cfg.mlflow.experiment

    params, tags, metrics = run_.data.params, run_.data.tags, run_.data.metrics
    for key, value in {**TUNE_BIG_REG, **SMALL_MODEL["params"]}.items():
        if key != "n_estimators":  # model.n_estimators là số cây thật sau dừng sớm
            assert float(params[f"model.{key}"]) == value, key
    assert int(params["model.n_estimators"]) == result.n_estimators
    assert int(params["early_stopping.max_trees"]) == SMALL_MODEL["params"]["n_estimators"]
    assert int(params["n_estimators"]) == result.n_estimators
    assert int(params["best_iteration"]) == result.best_iteration
    assert int(params["n_features"]) == len(result.pipeline.feature_names)
    assert params["features.set_name"] == "combo_4_all_v_reduce"
    assert (float(params["split.train"]), float(params["split.test"])) == (0.7, 0.15)

    assert tags["data.snapshot_id"] == manifest.snapshot_id
    assert tags["data.sha256"] == manifest.data["sha256"]
    assert tags["data.source_sha256.train_transaction.csv"] == manifest.source_hashes["train_transaction.csv"]
    assert tags["schema_version"] == manifest.schema_version
    assert tags["code_commit"]

    for key in ("pr_auc", "roc_auc", "recall_at_precision", "best_f1"):
        assert metrics[f"valid_{key}"] == pytest.approx(result.valid_metrics[key])

    def listing(path):
        return {f.path for f in client.list_artifacts(result.run_id, path)}

    assert listing("model") == {f"model/{n}" for n in (tr.MODEL_FILE, tr.PIPELINE_FILE, tr.METADATA_FILE)}
    assert listing("data") == {"data/manifest.json", "data/split.json"}


def test_train_step_rejects_stale_split(trained):
    """split.json chia 0,7/0,15/0,15 mà config đòi 0,8/0,2/0 -> bước train dừng với mã 2."""
    cfg, _ = trained
    pilot_split = load_config(overrides={"split": {"train": 0.8, "validation": 0.2, "test": 0.0}}).split
    other = replace(cfg, split=pilot_split)
    with pytest.raises(RuntimeError, match="chạy lại bước split"):
        tr.run_train_step(other)
    assert run(other, ("train",)) == 2


def test_load_artifacts_without_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="chạy bước train"):
        tr.load_artifacts(tmp_path)


# ---- Metric -------------------------------------------------------------------------------------

def test_metrics_on_hand_computed_case():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    # ngưỡng 0,35: precision 2/3, recall 1; ngưỡng 0,8: precision 1, recall 0,5
    assert ev.recall_at_precision(y, s, 0.6) == 1.0
    assert ev.recall_at_precision(y, s, 0.9) == 0.5
    f1 = ev.best_f1(y, s)
    assert f1["threshold"] == 0.35
    assert (f1["precision"], f1["recall"], f1["f1"]) == pytest.approx((2 / 3, 1.0, 0.8))
    m = ev.evaluate(y, s, target_precision=0.6)
    assert m["pr_auc"] == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["recall_at_precision"] == 1.0 and m["target_precision"] == 0.6


def test_evaluate_needs_both_classes():
    with pytest.raises(ValueError, match="cả hai lớp"):
        ev.evaluate(np.zeros(5), np.linspace(0, 1, 5))


def test_evaluate_matches_common_metrics():
    """evaluate() cho cùng số với common.evaluate.evaluate trên cùng y_true, y_score."""
    common_eval = pytest.importorskip("common.evaluate")
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = np.clip(0.3 * y + rng.normal(0.2, 0.15, 2000), 0, 1)
    ours = ev.evaluate(y, s, target_precision=0.5)
    theirs = dict(common_eval.evaluate(y, s))
    assert ours.pop("target_precision") == 0.5
    theirs["recall_at_precision"] = theirs.pop("recall_at_p0.5")
    assert ours == theirs
    assert ev.best_f1(y, s) == common_eval.best_f1(y, s)


# ---- Cổng chất lượng -----------------------------------------------------------------------------

GOOD = {"pr_auc": 0.60, "roc_auc": 0.92, "recall_at_precision": 0.60}


def test_check_gate_passes_and_reports_each_failure(cfg):
    gate = cfg.quality_gate
    ok = ev.check_gate(GOOD, gate)
    assert ok.passed and ok.reasons == [] and ok.metrics == GOOD

    bad = ev.check_gate({**GOOD, "pr_auc": gate.min_pr_auc - 0.01, "roc_auc": 0.5}, gate)
    assert not bad.passed and len(bad.reasons) == 2
    assert "min_pr_auc" in bad.reasons[0] and "min_roc_auc" in bad.reasons[1]

    at_threshold = {"pr_auc": gate.min_pr_auc, "roc_auc": gate.min_roc_auc,
                    "recall_at_precision": gate.min_recall_at_precision}
    assert ev.check_gate(at_threshold, gate).passed  # bằng ngưỡng là đạt

    missing = ev.check_gate({"pr_auc": 0.6, "roc_auc": float("nan")}, gate)
    assert not missing.passed and len(missing.reasons) == 2


def test_check_gate_compares_with_production(cfg):
    gate = cfg.quality_gate
    assert ev.check_gate(GOOD, gate, {"pr_auc": GOOD["pr_auc"] + gate.max_drop_vs_production / 2}).passed
    assert ev.check_gate(GOOD, gate, {"pr_auc": GOOD["pr_auc"] - 0.05}).passed  # mô hình mới tốt hơn
    worse = ev.check_gate(GOOD, gate, {"pr_auc": GOOD["pr_auc"] + 0.02})
    assert not worse.passed and "mô hình đang chạy" in worse.reasons[0]


def test_gate_fails_with_raised_threshold(trained, monkeypatch):
    """Đặt min_pr_auc = 0.99 thì check_gate không đạt, pipeline và main() trả về 1."""
    cfg, result = trained
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert run(cfg, ("evaluate",)) == 0  # ngưỡng 0: đạt

    path = ev.evaluation_path(cfg)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["gate"] == {**report["gate"], "set": "test", "passed": True, "reasons": []}
    assert set(report["sets"]) == {"validation", "test"}
    assert report["sets"]["validation"]["pr_auc"] == pytest.approx(result.valid_metrics["pr_auc"])
    assert report["sets"]["test"]["n_rows"] == 150
    assert report["run_id"] == result.run_id

    strict = replace(cfg, quality_gate=replace(cfg.quality_gate, min_pr_auc=0.99))
    failed = ev.check_gate(report["sets"]["test"], strict.quality_gate)
    assert not failed.passed and "min_pr_auc = 0.99" in failed.reasons[0]
    assert run(strict, ("evaluate",)) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["gate"]["passed"] is False

    open_gate = [f"--set=quality_gate.{k}=0" for k in OPEN_GATE]
    assert ev.main(["--metrics", str(path), *open_gate]) == 0
    assert ev.main(["--metrics", str(path), *open_gate, "--set", "quality_gate.min_pr_auc=0.99"]) == 1
    assert ev.main(["--metrics", str(path)]) == 1  # ngưỡng thật của config.yaml: dữ liệu giả lập không đạt

    prod = path.with_name("production.json")
    prod.write_text(json.dumps({"pr_auc": 0.99}), encoding="utf-8")
    assert ev.main(["--metrics", str(path), *open_gate, "--production-metrics", str(prod)]) == 1


def test_evaluate_logs_test_metrics_to_train_run(trained, monkeypatch):
    from mlflow.tracking import MlflowClient

    cfg, result = trained
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    gate = ev.run_evaluate_step(cfg)
    run_ = MlflowClient(tracking_uri=tr.resolve_tracking_uri(cfg.mlflow.tracking_uri)).get_run(result.run_id)
    assert run_.data.metrics["test_pr_auc"] == pytest.approx(gate.metrics["pr_auc"])
    assert run_.data.tags["gate.passed"] == "true" and run_.data.tags["gate.set"] == "test"


def test_drift_step_writes_reference_next_to_model(trained):
    """Bước `drift` của pipeline: mốc PSI cạnh mô hình, điểm lấy trên validation, API nạp được."""
    from src.api.service import FraudService
    from src.features.state import InMemoryStore
    from src.monitoring import drift

    cfg, result = trained
    assert run(cfg, ("drift",)) == 0
    path = tr.model_dir(cfg) / drift.REFERENCE_FILE
    reference, meta = drift.read_reference(path)
    assert set(reference) == {*cfg.monitoring.psi_features, drift.MISSING_RATIO, drift.SCORE}
    assert meta["model_run_id"] == result.run_id
    assert meta["feature_sets"] == {"features": "train", drift.SCORE: "validation"}
    for ref in reference.values():
        assert sum(ref.expected) == pytest.approx(1.0)
    svc = FraudService.from_artifacts(tr.model_dir(cfg), InMemoryStore(), drift_min_samples=1)
    assert svc.drift is not None and set(svc.drift.features) == set(reference)
    assert svc.health()["drift"] is True


def test_gate_main_without_report_returns_2(tmp_path):
    assert ev.main(["--metrics", str(tmp_path / "evaluation.json")]) == 2


def test_evaluate_without_test_set_gates_on_validation(tmp_path, raw_dir, monkeypatch):
    """Chia 0,8 / 0,2 / 0 (tái lập pilot): không có test, cổng đo trên validation và ghi rõ."""
    monkeypatch.delenv("FRAUD_RAW_DIR", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = make_data_cfg(tmp_path, raw_dir, model=SMALL_MODEL, quality_gate=OPEN_GATE,
                        split={"train": 0.8, "validation": 0.2, "test": 0.0})
    assert run(cfg) == 0
    report = json.loads(ev.evaluation_path(cfg).read_text(encoding="utf-8"))
    assert set(report["sets"]) == {"validation"} and report["gate"]["set"] == "validation"
    assert report["sets"]["validation"]["n_rows"] == 200
