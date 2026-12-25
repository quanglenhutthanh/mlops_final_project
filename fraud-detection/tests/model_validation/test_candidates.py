"""The five supervised candidates, how the winner is chosen, and what may be served."""

import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pytest
import yaml

from fraud.data.ingest import time_split
from fraud.models import train as train_module
from fraud.models.deep import recent_transactions
from fraud.models.ensemble import SUPERVISED

pytestmark = pytest.mark.model_validation
SIX_METRICS = {"pr_auc", "roc_auc", "precision", "recall", "f1", "recall_at_1pct_fpr"}


@pytest.fixture(scope="module")
def small_config(config, tmp_path_factory):
    """All candidates in a configuration that trains in seconds on a CPU."""
    cfg = json.loads(json.dumps(config))
    out = tmp_path_factory.mktemp("candidates")
    cfg["artifacts"] = {"model_dir": str(out / "model"), "report_dir": str(out / "reports")}
    cfg["model"]["candidates"] = list(SUPERVISED)
    cfg["model"]["random_forest"]["n_estimators"] = 30
    cfg["model"]["mlp"]["hidden_layers"] = [32, 16]
    cfg["model"]["gru"] = {"sequence_length": 4, "hidden": 16}
    cfg["model"]["deep_training"] |= {"device": "cpu", "max_epochs": 3, "batch_size": 256, "learning_rate": 0.005}
    return cfg


@pytest.fixture(scope="module")
def trained(small_config):
    return train_module.train(small_config)


def _run_cli(cfg, tmp_path, *overrides):
    cfg = {**cfg, "artifacts": {"model_dir": str(tmp_path / "model"), "report_dir": str(tmp_path / "reports")}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return train_module.main(["--config", str(path), "--no-mlflow", *[a for o in overrides for a in ("--set", o)]])


def test_every_candidate_reports_six_metrics_and_beats_random(trained):
    model, scores = trained
    comparison = model.metadata["model_comparison"]
    assert set(comparison) == set(model.metadata["training_info"]) == set(SUPERVISED)
    baseline = model.metadata["metrics"]["test_baseline_pr_auc"]
    for name, entry in comparison.items():
        assert set(entry["val"]) == set(entry["test"]) == SIX_METRICS
        assert all(0 <= v <= 1 for split in ("val", "test") for v in entry[split].values())
        assert entry["test"]["pr_auc"] > 2 * baseline, name
        for split in ("val", "test"):
            s = scores[f"{split}_{name}"]
            assert len(s) == len(scores[f"y_{split}"]) and np.isfinite(s).all() and (0 <= s).all() and (s <= 1).all()


def test_winner_has_the_best_validation_pr_auc(trained):
    model, _ = trained
    comparison = model.metadata["model_comparison"]
    assert model.mode == model.metadata["champion"] == max(SUPERVISED, key=lambda n: comparison[n]["val"]["pr_auc"])
    for metric, value in comparison[model.mode]["test"].items():
        assert model.metadata["metrics"][f"test_champion_{metric}"] == value


def test_served_model_reproduces_the_evaluated_scores(trained, frame, small_config):
    model, scores = trained
    test = time_split(frame, small_config["split"]["train_frac"], small_config["split"]["val_frac"])["test"]
    np.testing.assert_allclose(model.predict_proba(test), scores[f"test_{model.mode}"], rtol=1e-4, atol=1e-6)


def test_f1_threshold_comes_from_validation(trained):
    model, scores = trained
    for name, entry in model.metadata["model_comparison"].items():
        flagged = scores[f"val_{name}"].astype("float64") >= entry["f1_threshold"] - 1e-6
        recall = (flagged & (scores["y_val"] == 1)).sum() / (scores["y_val"] == 1).sum()
        assert recall == pytest.approx(entry["val"]["recall"], abs=0.05), name


@pytest.mark.parametrize("name", ["mlp", "gru"])
def test_neural_winner_is_rejected_and_never_replaces_the_serving_model(small_config, tmp_path, name):
    (tmp_path / "model").mkdir()
    serving = tmp_path / "model" / "model.joblib"
    serving.write_bytes(b"model in production")
    gates = ("quality_gates.min_pr_auc=0", "quality_gates.min_roc_auc=0", "quality_gates.max_p95_latency_ms=100000")
    assert _run_cli(small_config, tmp_path, f"model.candidates=[{name}]", *gates) == 1
    assert serving.read_bytes() == b"model in production"
    metadata = json.loads((tmp_path / "rejected" / "metadata.json").read_text())
    assert metadata["champion"] == name and metadata["quality_gates"]["passed"] is False
    assert len(metadata["quality_gates"]["failures"]) == 1 and name in metadata["quality_gates"]["failures"][0]
    # the rejected artefact is still usable for offline analysis
    rejected = joblib.load(tmp_path / "rejected" / "model.joblib")
    assert rejected.estimator.info["device"] == "cpu"


def test_servable_winner_is_saved_with_all_scores(small_config, tmp_path):
    assert _run_cli(small_config, tmp_path, "model.candidates=[lr, lightgbm]") == 0
    saved = np.load(tmp_path / "model" / "candidate_scores.npz")
    assert set(saved) == {"y_val", "y_test", "val_lr", "test_lr", "val_lightgbm", "test_lightgbm"}


def test_unknown_or_empty_candidate_list_is_rejected(small_config):
    for candidates in ([], ["lightgbm", "xgboost"]):
        cfg = {**small_config, "model": {**small_config["model"], "candidates": candidates}}
        with pytest.raises(ValueError, match="candidates"):
            train_module.train(cfg)


def test_serving_does_not_need_pytorch(model, tmp_path):
    """The API image has no PyTorch: loading and scoring the winner must not import it."""
    train_module.save_artifacts(model, tmp_path)
    # Block torch with an import hook rather than sys.modules['torch'] = None: scipy's array-API helpers
    # read sys.modules['torch'] directly and crash on a None entry, which is not what the API image does.
    code = (
        "import sys\n"
        "class BlockTorch:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ImportError('torch is not installed in the API image')\n"
        "sys.meta_path.insert(0, BlockTorch())\n"
        "import joblib, pandas as pd, fraud.serving.app\n"
        f"m = joblib.load({str(tmp_path / 'model.joblib')!r})\n"
        "p = m.predict_proba(pd.DataFrame([{'TransactionDT': 1000, 'TransactionAmt': 10.0}]))\n"
        "assert 0 <= p[0] <= 1\n"
        "assert 'torch' not in sys.modules"
    )
    env = {**os.environ, "PYTHONPATH": "src"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_gru_sequences_contain_only_earlier_transactions_of_the_customer():
    uid = np.array(["a", "b", "a", None, "a", None, "a"], dtype=object)
    dt = np.array([0, 3600, 7200, 7200, 10800, 10800, 14400])
    context, gap = recent_transactions(uid, dt, length=3)
    assert context.tolist() == [[-1, -1, 0], [-1, -1, 1], [-1, 0, 2], [-1, -1, 3], [0, 2, 4], [-1, -1, 5], [2, 4, 6]]
    np.testing.assert_allclose(gap, [np.nan, np.nan, 2, np.nan, 1, np.nan, 1])
