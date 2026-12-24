"""
utils/metrics.py
----------------
Evaluation metrics used in the paper (Section 5.1.3):

  - AUC-ROC
  - AUC-PR (Average Precision)
  - Precision, Recall, F1 (threshold selected on val to maximise F1)
  - FPR @ fixed recall level (paper: 90 % recall)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_auc_roc(labels: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, probs))


def compute_auc_pr(labels: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    return float(average_precision_score(labels, probs))


def find_best_threshold_for_f1(
    labels: np.ndarray,
    probs: np.ndarray,
) -> float:
    """Return the threshold on *probs* that maximises F1 on the provided set."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    # F1 at each threshold
    f1_scores = np.where(
        (precision + recall) > 0,
        2 * precision * recall / (precision + recall),
        0.0,
    )
    best_idx = np.argmax(f1_scores[:-1])  # thresholds has len-1 entries
    return float(thresholds[best_idx])


def compute_fpr_at_recall(
    labels: np.ndarray,
    probs: np.ndarray,
    target_recall: float = 0.90,
) -> float:
    """
    Compute FPR at a given recall level (paper reports FPR@90% recall).
    Finds the operating point on the ROC curve where recall >= target_recall.
    """
    fpr, tpr, _ = roc_curve(labels, probs)
    # tpr == recall; find smallest fpr where tpr >= target_recall
    idx = np.searchsorted(tpr, target_recall)
    if idx >= len(fpr):
        return float(fpr[-1])
    return float(fpr[idx])


def compute_all_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: Optional[float] = None,
    val_labels: Optional[np.ndarray] = None,
    val_probs: Optional[np.ndarray] = None,
    target_recall: float = 0.90,
) -> Dict[str, float]:
    """
    Compute the full metric suite reported in Table 1 of the paper.

    If threshold is None and val_labels/val_probs are provided, the threshold
    is selected to maximise F1 on the validation set (paper Section 5.1.3).
    If neither is provided, the threshold is selected on the test set itself.

    Returns dict with keys:
        auc_roc, auc_pr, precision, recall, f1, fpr_at_recall
    """
    auc_roc = compute_auc_roc(labels, probs)
    auc_pr = compute_auc_pr(labels, probs)

    # Select threshold
    if threshold is None:
        if val_labels is not None and val_probs is not None:
            threshold = find_best_threshold_for_f1(val_labels, val_probs)
        else:
            threshold = find_best_threshold_for_f1(labels, probs)

    preds = (probs >= threshold).astype(int)
    precision = float(precision_score(labels, preds, zero_division=0))
    recall = float(recall_score(labels, preds, zero_division=0))
    f1 = float(f1_score(labels, preds, zero_division=0))
    fpr_at_recall = compute_fpr_at_recall(labels, probs, target_recall)

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        f"fpr_at_{int(target_recall*100)}pct_recall": fpr_at_recall,
        "threshold": threshold,
    }


def summarise_runs(results: list) -> Dict[str, Tuple[float, float]]:
    """
    Given a list of metric dicts (one per random seed), return
    {metric: (mean, std)} — matching the paper's Table 1 format.
    """
    keys = results[0].keys()
    summary = {}
    for k in keys:
        vals = [r[k] for r in results if k in r]
        summary[k] = (float(np.mean(vals)), float(np.std(vals)))
    return summary
