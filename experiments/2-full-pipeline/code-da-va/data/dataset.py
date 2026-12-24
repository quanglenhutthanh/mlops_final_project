"""
data/dataset.py
---------------
Builds temporal transaction sequences and wraps them in a PyTorch Dataset.

Key design decisions from the paper (Sections 4.1, 4.2, 5.1.1):
- Transactions are grouped by card_key (derived from card1–card6) and sorted
  chronologically by TransactionDT.
- Cards with fewer than min_seq_len transactions are excluded.
- Sequences are padded / truncated to max_seq_len.
- Each sequence that contains ≥1 fraudulent transaction gets label 1.
- Time-interval features Δt_i = t_i − t_{i-1} are computed per card.
- After CTGAN oversampling, synthetic fraud rows are merged into the training
  set and sequences are reconstructed (called from train_transformer.py).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

TARGET_COL = "isFraud"
TIME_COL = "TransactionDT"
CARD_KEY_COL = "card_key"


# ------------------------------------------------------------------
# Sequence construction
# ------------------------------------------------------------------

def build_sequence_dataset(
    df: pd.DataFrame,
    feature_cols: List[str],
    min_seq_len: int = 3,
    max_seq_len: int = 50,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """
    Group transactions by card_key, sort chronologically, build sequences.

    Returns
    -------
    features_list : list of (seq_len, n_features) float32 arrays
    deltas_list   : list of (seq_len,) float32 arrays — time intervals in seconds
    labels        : list of int — 1 if sequence contains fraud, else 0
    """
    features_list: List[np.ndarray] = []
    deltas_list: List[np.ndarray] = []
    labels: List[int] = []

    df = df.sort_values([CARD_KEY_COL, TIME_COL])
    grouped = df.groupby(CARD_KEY_COL)

    skipped = 0
    for card_key, group in grouped:
        if len(group) < min_seq_len:
            skipped += 1
            continue

        # Feature matrix (float32)
        feat = group[feature_cols].values.astype(np.float32)  # (T, F)

        # Time deltas: Δt_i = t_i - t_{i-1}; Δt_0 = 0
        times = group[TIME_COL].values.astype(np.float64)
        deltas = np.zeros(len(times), dtype=np.float32)
        deltas[1:] = np.diff(times)
        deltas = np.clip(deltas, 0, None)  # guard against negative (rare)

        # Sequence label
        label = int((group[TARGET_COL].values == 1).any())

        # Truncate to max_seq_len (keep most recent)
        if len(feat) > max_seq_len:
            feat = feat[-max_seq_len:]
            deltas = deltas[-max_seq_len:]

        features_list.append(feat)
        deltas_list.append(deltas)
        labels.append(label)

    logger.info(
        f"Built {len(features_list)} sequences "
        f"({skipped} skipped, min_seq_len={min_seq_len}). "
        f"Fraud rate: {np.mean(labels):.4f}"
    )
    return features_list, deltas_list, labels


# ------------------------------------------------------------------
# PyTorch Dataset
# ------------------------------------------------------------------

class FraudSequenceDataset(Dataset):
    """
    Dataset of variable-length transaction sequences.

    Parameters
    ----------
    features_list : list of (T_i, F) float32 arrays
    deltas_list   : list of (T_i,)   float32 arrays (time intervals, seconds)
    labels        : list of int
    max_seq_len   : int — sequences are padded to this length
    """

    def __init__(
        self,
        features_list: List[np.ndarray],
        deltas_list: List[np.ndarray],
        labels: List[int],
        max_seq_len: int = 50,
    ) -> None:
        assert len(features_list) == len(deltas_list) == len(labels)
        self.features_list = features_list
        self.deltas_list = deltas_list
        self.labels = labels
        self.max_seq_len = max_seq_len
        self.n_features = features_list[0].shape[1] if features_list else 0

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        feat = self.features_list[idx]   # (T, F)
        delta = self.deltas_list[idx]    # (T,)
        label = self.labels[idx]

        T = len(feat)
        pad_len = self.max_seq_len - T

        # Pad with zeros on the left (pre-padding) so the real sequence is right-aligned
        if pad_len > 0:
            feat_pad = np.zeros((pad_len, self.n_features), dtype=np.float32)
            feat = np.concatenate([feat_pad, feat], axis=0)  # (max_seq_len, F)
            delta_pad = np.zeros(pad_len, dtype=np.float32)
            delta = np.concatenate([delta_pad, delta], axis=0)  # (max_seq_len,)

        # attention mask: 1 = real token, 0 = padding
        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        mask[pad_len:] = 1.0

        return {
            "features": torch.tensor(feat, dtype=torch.float32),   # (L, F)
            "deltas": torch.tensor(delta, dtype=torch.float32),     # (L,)
            "mask": torch.tensor(mask, dtype=torch.float32),        # (L,)
            "label": torch.tensor(label, dtype=torch.long),
        }

    @property
    def class_weights(self) -> Tuple[float, float]:
        """Returns (w_legit, w_fraud) inversely proportional to class frequencies."""
        labels = np.array(self.labels)
        n_fraud = labels.sum()
        n_legit = len(labels) - n_fraud
        total = len(labels)
        w_legit = total / (2.0 * n_legit) if n_legit > 0 else 1.0
        w_fraud = total / (2.0 * n_fraud) if n_fraud > 0 else 1.0
        return float(w_legit), float(w_fraud)


# ------------------------------------------------------------------
# Collate function (handles variable lengths — though Dataset pads)
# ------------------------------------------------------------------

def collate_fn(batch):
    """Default collate — all items are already padded to max_seq_len."""
    features = torch.stack([item["features"] for item in batch])
    deltas = torch.stack([item["deltas"] for item in batch])
    masks = torch.stack([item["mask"] for item in batch])
    labels = torch.stack([item["label"] for item in batch])
    return {
        "features": features,
        "deltas": deltas,
        "mask": masks,
        "label": labels,
    }


# ------------------------------------------------------------------
# Helper: merge synthetic fraud rows and rebuild sequences
# ------------------------------------------------------------------

def merge_synthetic_and_rebuild(
    real_train_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    feature_cols: List[str],
    min_seq_len: int = 3,
    max_seq_len: int = 50,
) -> FraudSequenceDataset:
    """
    Merge real training data with CTGAN-generated synthetic fraud rows,
    then rebuild sequences (paper Section 4.3.2).

    synthetic_df must contain the same columns as real_train_df plus
    card_key, TransactionDT, and isFraud == 1.
    """
    merged = pd.concat([real_train_df, synthetic_df], ignore_index=True)
    merged = merged.sort_values([CARD_KEY_COL, TIME_COL])

    # Recompute time deltas after insertion of synthetic rows
    features_list, deltas_list, labels = build_sequence_dataset(
        merged, feature_cols, min_seq_len=min_seq_len, max_seq_len=max_seq_len
    )
    return FraudSequenceDataset(features_list, deltas_list, labels, max_seq_len=max_seq_len)
