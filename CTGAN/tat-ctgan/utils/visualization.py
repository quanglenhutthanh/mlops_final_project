"""
utils/visualization.py
----------------------
Reproduces the key figures from the paper:

  Figure 2 — Synthetic ratio vs performance curves
  Figure 3 — Sequence length vs performance curves
  Figure 4 — Attention weight heatmaps (fraud case studies)
  Figure 5 — t-SNE of real/synthetic/legitimate transactions
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent style
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------
# Figure 4 — Attention heatmaps
# ---------------------------------------------------------------

def plot_attention_heatmap(
    attn_weights: np.ndarray,
    fraud_positions: List[int],
    title: str = "Attention Weights",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualise a single-head attention matrix (L×L).

    Parameters
    ----------
    attn_weights   : (L, L) float — averaged over heads
    fraud_positions: list of transaction indices that are fraudulent
    """
    L = attn_weights.shape[0]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        attn_weights,
        ax=ax,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=attn_weights.max(),
        xticklabels=range(1, L + 1),
        yticklabels=range(1, L + 1),
        cbar_kws={"label": "Attention Weight"},
    )

    # Highlight fraud positions with red boxes
    for pos in fraud_positions:
        ax.add_patch(
            plt.Rectangle((pos, pos), 1, 1, fill=False, edgecolor="red", lw=2)
        )

    ax.set_xlabel("Key Position (Transaction Index)")
    ax.set_ylabel("Query Position (Transaction Index)")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        logger.info(f"Saved attention heatmap to {save_path}")
    return fig


# ---------------------------------------------------------------
# Figure 5 — t-SNE
# ---------------------------------------------------------------

def plot_tsne(
    real_fraud: np.ndarray,
    ctgan_synth: np.ndarray,
    smote_synth: np.ndarray,
    legitimate: np.ndarray,
    save_path: Optional[str] = None,
    max_points: int = 2000,
) -> plt.Figure:
    """
    t-SNE projection of transaction feature distributions (Figure 5).
    """
    from sklearn.manifold import TSNE

    def _subsample(X, n):
        if len(X) > n:
            idx = np.random.choice(len(X), n, replace=False)
            return X[idx]
        return X

    real_fraud = _subsample(real_fraud, max_points // 4)
    ctgan_synth = _subsample(ctgan_synth, max_points // 4)
    smote_synth = _subsample(smote_synth, max_points // 4)
    legitimate = _subsample(legitimate, max_points // 4)

    data = np.concatenate([legitimate, real_fraud, ctgan_synth, smote_synth])
    n_l = len(legitimate)
    n_r = len(real_fraud)
    n_c = len(ctgan_synth)

    logger.info(f"Running t-SNE on {len(data)} samples …")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    embedding = tsne.fit_transform(data)

    fig, ax = plt.subplots(figsize=(9, 7))
    labels_map = [
        (embedding[:n_l], "Legitimate", "steelblue", "o"),
        (embedding[n_l: n_l + n_r], "Real Fraud", "crimson", "x"),
        (embedding[n_l + n_r: n_l + n_r + n_c], "CTGAN Synthetic", "darkorange", "s"),
        (embedding[n_l + n_r + n_c:], "SMOTE Synthetic", "mediumpurple", "^"),
    ]
    for pts, label, color, marker in labels_map:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, label=label, alpha=0.5,
                   s=15, marker=marker)

    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title("t-SNE Visualization of Transaction Feature Distributions")
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
        logger.info(f"Saved t-SNE plot to {save_path}")
    return fig


# ---------------------------------------------------------------
# Figure 2 — Synthetic sample ratio curves
# ---------------------------------------------------------------

def plot_synthetic_ratio_curves(
    ratios: List[float],
    auc_roc: List[float],
    f1: List[float],
    precision: List[float],
    recall: List[float],
    auc_roc_std: Optional[List[float]] = None,
    f1_std: Optional[List[float]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Reproduces Figure 2 of the paper."""
    ratios_pct = [r * 100 for r in ratios]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): AUC-ROC and F1
    ax1.plot(ratios_pct, auc_roc, "b-o", label="AUC-ROC")
    ax1.plot(ratios_pct, f1, "r--s", label="F1-Score")
    if auc_roc_std:
        ax1.fill_between(
            ratios_pct,
            np.array(auc_roc) - np.array(auc_roc_std),
            np.array(auc_roc) + np.array(auc_roc_std),
            alpha=0.2, color="blue",
        )
    if f1_std:
        ax1.fill_between(
            ratios_pct,
            np.array(f1) - np.array(f1_std),
            np.array(f1) + np.array(f1_std),
            alpha=0.2, color="red",
        )
    ax1.axvline(x=40, color="gray", linestyle=":", label="Optimal Ratio")
    ax1.set_xlabel("Fraud Ratio in Balanced Dataset (%)")
    ax1.set_ylabel("Performance Score")
    ax1.set_title("(a) AUC-ROC and F1-Score vs. Synthetic Ratio")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel (b): Precision and Recall
    ax2.plot(ratios_pct, precision, "g-o", label="Precision")
    ax2.plot(ratios_pct, recall, "m--s", label="Recall")
    ax2.axvline(x=40, color="gray", linestyle=":", label="Optimal Ratio")
    ax2.set_xlabel("Fraud Ratio in Balanced Dataset (%)")
    ax2.set_ylabel("Performance Score")
    ax2.set_title("(b) Precision and Recall vs. Synthetic Ratio")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------
# Figure 3 — Sequence length curves
# ---------------------------------------------------------------

def plot_sequence_length_curves(
    length_labels: List[str],
    tat_auc: List[float],
    lstm_auc: List[float],
    tat_f1: List[float],
    lstm_f1: List[float],
    tat_auc_se: Optional[List[float]] = None,
    lstm_auc_se: Optional[List[float]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Reproduces Figure 3 of the paper."""
    x = np.arange(len(length_labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # AUC-ROC
    ax1.plot(x, tat_auc, "b-o", label="TAT-CTGAN (Ours)")
    ax1.plot(x, lstm_auc, "r--s", label="LSTM", linestyle="--")
    if tat_auc_se:
        ax1.errorbar(x, tat_auc, yerr=tat_auc_se, fmt="none", color="blue", capsize=4)
    if lstm_auc_se:
        ax1.errorbar(x, lstm_auc, yerr=lstm_auc_se, fmt="none", color="red", capsize=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(length_labels)
    ax1.set_xlabel("Sequence Length (transactions)")
    ax1.set_ylabel("AUC-ROC")
    ax1.set_title("(a) AUC-ROC vs. Sequence Length")
    ax1.axvline(x=x[-3], color="gray", linestyle=":", label="Performance Plateau")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # F1
    ax2.plot(x, tat_f1, "b-o", label="TAT-CTGAN (Ours)")
    ax2.plot(x, lstm_f1, "r--s", label="LSTM", linestyle="--")
    ax2.set_xticks(x)
    ax2.set_xticklabels(length_labels)
    ax2.set_xlabel("Sequence Length (transactions)")
    ax2.set_ylabel("F1-Score")
    ax2.set_title("(b) F1-Score vs. Sequence Length")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------
# Training history
# ---------------------------------------------------------------

def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training loss and validation AUC over epochs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], "b-")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_auc"], "r-")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation AUC-ROC")
    ax2.set_title("Validation AUC-ROC")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
