import numpy as np
import pandas as pd
import pytest

from fraud.config import load_config
from fraud.data.ingest import dataset_fingerprint, time_split
from fraud.models.evaluate import choose_thresholds, expected_cost, ranking_metrics, threshold_metrics
from fraud.monitoring.drift import DriftMonitor, build_reference, categorical_profile, numeric_profile, profile_psi, psi
from fraud.responsible.fairness import add_group_columns, disparity_summary, group_metrics


# ---------------------------------------------------------------- config / ingest
def test_config_overrides():
    cfg = load_config("configs/config.yaml", ["model.seed=7", "data.sample_rows=10"])
    assert cfg["model"]["seed"] == 7 and cfg["data"]["sample_rows"] == 10
    with pytest.raises(ValueError):
        load_config("configs/config.yaml", ["broken"])


def test_time_split_is_chronological_and_disjoint(frame):
    parts = time_split(frame, 0.6, 0.2)
    assert sum(len(p) for p in parts.values()) == len(frame)
    order = ["train", "val_a", "val_b", "test"]
    for earlier, later in zip(order, order[1:], strict=False):
        assert parts[earlier]["TransactionDT"].max() <= parts[later]["TransactionDT"].min()
    ids = pd.concat([p["TransactionID"] for p in parts.values()])
    assert ids.is_unique


def test_time_split_rejects_bad_fractions(frame):
    with pytest.raises(ValueError):
        time_split(frame, 0.9, 0.2)


def test_fingerprint_changes_with_data(frame):
    assert dataset_fingerprint(frame) == dataset_fingerprint(frame.copy())
    assert dataset_fingerprint(frame) != dataset_fingerprint(frame.head(100))


# ---------------------------------------------------------------- metrics / thresholds
def test_threshold_metrics_counts():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1])
    m = threshold_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_ranking_metrics_perfect_and_baseline():
    y = np.array([0] * 95 + [1] * 5)
    perfect = ranking_metrics(y, y.astype(float))
    assert perfect["pr_auc"] == 1.0 and perfect["roc_auc"] == 1.0
    assert perfect["baseline_pr_auc"] == 0.05


def test_expected_cost():
    y, s, amt = np.array([1, 0, 1]), np.array([0.9, 0.8, 0.1]), np.array([100.0, 50.0, 300.0])
    # flagged: rows 0,1 -> 2 reviews * 5 ; missed fraud: row 2 -> 300
    assert expected_cost(y, s, amt, 0.5, review_cost=5, fn_cost_multiplier=1) == 310


def test_choose_thresholds_ordering_and_cost_benefit():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    s = np.clip(0.6 * y + rng.normal(0.2, 0.1, 5000), 0, 1)
    t = choose_thresholds(y, s, np.full(5000, 100.0), review_cost=5, fn_cost_multiplier=1, block_min_precision=0.9)
    assert t["review_threshold"] <= t["block_threshold"]
    assert t["cost_at_review_threshold"] < t["cost_no_model"]


def test_review_threshold_respects_flag_rate_cap():
    rng = np.random.default_rng(2)
    y = (rng.random(5000) < 0.05).astype(int)
    s = np.clip(0.3 * y + rng.normal(0.3, 0.15, 5000), 0, 1)
    amount = np.full(5000, 1000.0)                      # expensive fraud -> unconstrained optimum flags a lot
    free = choose_thresholds(y, s, amount, 5, 1, 0.9, max_flag_rate=0.5)
    capped = choose_thresholds(y, s, amount, 5, 1, 0.9, max_flag_rate=0.05)
    assert (s >= capped["review_threshold"]).mean() <= 0.051
    assert capped["review_threshold"] > free["review_threshold"]
    assert capped["cost_at_review_threshold"] >= free["cost_at_review_threshold"]
    with pytest.raises(ValueError):
        choose_thresholds(y, s, amount, 5, 1, 0.9, max_flag_rate=0.9)


def test_block_threshold_unreachable_when_precision_floor_impossible():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    t = choose_thresholds(y, rng.random(2000), np.ones(2000), 5, 1, block_min_precision=0.99)
    assert t["block_threshold"] > 1.0   # never auto-block with a useless model


# ---------------------------------------------------------------- drift
def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    profile = numeric_profile(ref)
    assert profile_psi(profile, rng.normal(0, 1, 5000)) < 0.05
    assert profile_psi(profile, rng.normal(2, 1, 5000)) > 0.5
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def test_psi_detects_missingness_and_new_categories():
    num = numeric_profile(pd.Series(np.arange(1000.0)))
    assert profile_psi(num, [None] * 500 + list(range(500))) > 0.2
    cat = categorical_profile(pd.Series(["a"] * 500 + ["b"] * 500))
    assert profile_psi(cat, ["a"] * 250 + ["b"] * 250) < 0.01
    assert profile_psi(cat, ["new"] * 400 + ["a"] * 100) > 0.5


def test_drift_monitor_updates_on_schedule():
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"TransactionAmt": rng.exponential(100, 2000), "ProductCD": rng.choice(["W", "C"], 2000)})
    ref = build_reference(raw, rng.random(2000), ["TransactionAmt"], ["ProductCD"])
    mon = DriftMonitor(ref, window=200, min_samples=50, update_every=50)
    results = [mon.observe({"TransactionAmt": 5000.0, "ProductCD": "W"}, 0.99) for _ in range(100)]
    fresh = [r for r in results if r]
    assert len(fresh) == 2
    assert fresh[-1]["TransactionAmt"] > 0.2 and fresh[-1]["score"] > 0.2


# ---------------------------------------------------------------- fairness
def test_group_metrics_and_disparity():
    n = 2000
    df = pd.DataFrame({"card6": ["debit"] * (n // 2) + ["credit"] * (n // 2)})
    y = np.tile([1] + [0] * 19, n // 20)
    flagged = y.astype(bool).copy()
    flagged[: n // 2] |= np.arange(n // 2) % 4 == 0      # extra false positives for debit only
    flagged[n // 2:] |= np.arange(n // 2) % 40 == 1
    table = group_metrics(df, "card6", y, flagged)
    debit = table.set_index("group").loc["debit"]
    assert debit["tpr"] == 1.0 and debit["fpr"] > 0.2
    summary = disparity_summary(table)
    assert summary["flagged"] and summary["fpr_worst_group"] == "debit"


def test_add_group_columns(frame):
    out = add_group_columns(frame.head(200))
    assert {"email_group", "amount_bucket"} <= set(out.columns)
    assert out["amount_bucket"].isin(["<=50", "50-150", "150-500", ">500"]).all()
