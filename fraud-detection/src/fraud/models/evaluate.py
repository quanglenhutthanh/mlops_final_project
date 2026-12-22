"""Metrics and decision thresholds for an extremely imbalanced problem.

Accuracy is useless here (always predicting "legit" gives ~96.5%), so the
headline metric is PR-AUC, complemented by recall at a fixed false-positive
budget and by a money-based cost.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def ranking_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    fpr, tpr, _ = roc_curve(y_true, score)
    return {
        "pr_auc": float(average_precision_score(y_true, score)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "recall_at_1pct_fpr": float(np.interp(0.01, fpr, tpr)),
        "baseline_pr_auc": float(y_true.mean()),  # PR-AUC of a random scorer
    }


def threshold_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(score) >= threshold
    tp = int((flagged & y_true).sum())
    fp = int((flagged & ~y_true).sum())
    fn = int((~flagged & y_true).sum())
    tn = int((~flagged & ~y_true).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "flag_rate": float(flagged.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def expected_cost(y_true: np.ndarray, score: np.ndarray, amount: np.ndarray, threshold: float,
                  review_cost: float, fn_cost_multiplier: float) -> float:
    """Missed fraud costs its amount; every flagged transaction costs one manual review."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = np.asarray(score) >= threshold
    missed = float(np.asarray(amount)[~flagged & y_true].sum()) * fn_cost_multiplier
    return missed + review_cost * int(flagged.sum())


def choose_thresholds(y_true: np.ndarray, score: np.ndarray, amount: np.ndarray, review_cost: float,
                      fn_cost_multiplier: float, block_min_precision: float,
                      max_flag_rate: float = 0.5) -> dict[str, float]:
    """review_threshold minimises expected cost subject to a review-capacity cap (max_flag_rate);
    block_threshold guarantees a precision floor."""
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    if not 0 < max_flag_rate <= 0.5:
        raise ValueError("max_flag_rate must be in (0, 0.5]")
    candidates = np.unique(np.quantile(score, np.linspace(1 - max_flag_rate, 0.9995, 400)))
    costs = [expected_cost(y_true, score, amount, t, review_cost, fn_cost_multiplier) for t in candidates]
    review = float(candidates[int(np.argmin(costs))])

    precision, _, thr = precision_recall_curve(y_true, score)
    ok = np.where((precision[:-1] >= block_min_precision) & (thr >= review))[0]
    # No threshold reaches the precision floor -> never auto-block (1.01 is unreachable).
    block = float(thr[ok[0]]) if len(ok) else 1.01
    return {
        "review_threshold": review,
        "block_threshold": max(block, review),
        "cost_at_review_threshold": float(min(costs)),
        "cost_no_model": float(np.asarray(amount)[y_true.astype(bool)].sum()) * fn_cost_multiplier,
    }
