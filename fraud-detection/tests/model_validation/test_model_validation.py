"""Model validation tests: behaviour every candidate must show before it may be deployed.

They run on a small synthetic dataset, so absolute thresholds are loose; the
production gates live in configs/config.yaml (quality_gates) and are enforced by train.py.
"""

import joblib
import numpy as np
import pytest

from fraud.constants import TARGET
from fraud.data.ingest import time_split
from fraud.models.train import check_gates, measure_latency, save_artifacts

pytestmark = pytest.mark.model_validation


@pytest.fixture(scope="module")
def test_part(frame, config):
    return time_split(frame, config["split"]["train_frac"], config["split"]["val_frac"])["test"]


def test_beats_random_baseline_by_wide_margin(model):
    m = model.metadata["metrics"]
    assert m["test_champion_pr_auc"] > 5 * m["test_gbm_baseline_pr_auc"]
    assert m["test_champion_roc_auc"] > 0.80


def test_supervised_model_beats_unsupervised_baselines(model):
    m = model.metadata["metrics"]
    assert m["test_gbm_pr_auc"] > m["test_iforest_pr_auc"]
    assert m["test_gbm_pr_auc"] > m["test_autoencoder_pr_auc"]


def test_probabilities_are_valid(model, test_part):
    p = model.predict_proba(test_part)
    assert p.shape == (len(test_part),)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def test_all_candidates_return_finite_scores(model, test_part):
    scores = model.candidate_scores(test_part.head(200))
    assert set(scores) == {"gbm", "iforest", "autoencoder", "ensemble"}
    assert all(np.isfinite(v).all() for v in scores.values())


def test_thresholds_are_ordered_and_decisions_consistent(model):
    assert 0 < model.review_threshold <= model.block_threshold
    grid = np.array([0.0, model.review_threshold, 0.999999])
    decisions = model.decide(grid)
    assert decisions[0] == "APPROVE" and decisions[1] in ("REVIEW", "BLOCK")


def test_model_reduces_cost_versus_no_model(model):
    t = model.metadata["thresholds"]
    assert t["cost_at_review_threshold"] < t["cost_no_model"]


def test_invariance_to_transaction_id_and_row_order(model, test_part):
    part = test_part.head(300)
    base = model.predict_proba(part)
    shuffled = part.sample(frac=1, random_state=0)
    expected = base[part.index.get_indexer(shuffled.index)]
    np.testing.assert_allclose(model.predict_proba(shuffled), expected, rtol=1e-6)
    changed_id = part.assign(TransactionID=part["TransactionID"] + 10_000_000)
    np.testing.assert_allclose(model.predict_proba(changed_id), base, rtol=1e-6)


def test_directional_expectation_on_planted_signal(model, test_part):
    """Synthetic fraud has high C1 and low D1; pushing a legit row that way must raise its score."""
    legit = test_part[test_part[TARGET] == 0].head(200)
    risky = legit.assign(C1=legit["C1"] + 15, D1=0)
    assert (model.predict_proba(risky) > model.predict_proba(legit)).mean() > 0.9


def test_robust_to_missing_inputs(model, test_part):
    sparse = test_part.head(50)[["TransactionDT", "TransactionAmt", "ProductCD"]]
    assert np.isfinite(model.predict_proba(sparse)).all()


def test_latency_budget(model, test_part, config):
    latency = measure_latency(model, test_part, n=50)
    assert latency["latency_p95_ms"] < config["quality_gates"]["max_p95_latency_ms"] * 3  # CI runners are slow


def test_serialisation_roundtrip(model, test_part, tmp_path):
    save_artifacts(model, tmp_path)
    restored = joblib.load(tmp_path / "model.joblib")
    part = test_part.head(100)
    np.testing.assert_allclose(restored.predict_proba(part), model.predict_proba(part))
    assert (tmp_path / "metadata.json").exists()


def test_metadata_is_complete(model):
    for key in ("version", "trained_at", "dataset_fingerprint", "thresholds", "metrics", "features",
                "drift_reference", "data_quality"):
        assert key in model.metadata, key
    assert "score" in model.metadata["drift_reference"]


def test_quality_gates_fail_for_bad_metrics():
    gates = {"min_pr_auc": 0.4, "min_roc_auc": 0.85, "max_p95_latency_ms": 100}
    good = {"test_champion_pr_auc": 0.6, "test_champion_roc_auc": 0.92, "latency_p95_ms": 20}
    assert check_gates(good, gates) == []
    bad = {"test_champion_pr_auc": 0.1, "test_champion_roc_auc": 0.6, "latency_p95_ms": 500}
    assert len(check_gates(bad, gates)) == 3
