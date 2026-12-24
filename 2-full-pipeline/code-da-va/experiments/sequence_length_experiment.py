"""
experiments/sequence_length_experiment.py
-----------------------------------------
Reproduces Figure 3: model performance vs sequence length buckets.

Stratifies test sequences into length buckets and evaluates TAT-CTGAN
vs LSTM separately for each bucket.

Usage
-----
python -m experiments.sequence_length_experiment --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import (
    FraudSequenceDataset,
    build_sequence_dataset,
    collate_fn,
    merge_synthetic_and_rebuild,
)
from data.preprocessing import load_processed
from models.ctgan import CTGANFraud
from models.tat_ctgan import TATCTGANFramework
from utils.metrics import compute_all_metrics
from utils.visualization import plot_sequence_length_curves

logger = logging.getLogger(__name__)

# Length buckets as (min_inclusive, max_inclusive, label)
LENGTH_BUCKETS: List[Tuple[int, int, str]] = [
    (3, 5, "3-5"),
    (6, 10, "6-10"),
    (11, 20, "11-20"),
    (21, 30, "21-30"),
    (31, 50, "31-50"),
    (51, 999, "50+"),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def bucket_indices(
    features_list: List[np.ndarray],
    lo: int,
    hi: int,
) -> List[int]:
    """Return indices of sequences whose original length falls in [lo, hi]."""
    return [i for i, f in enumerate(features_list) if lo <= len(f) <= hi]


def main(config_path: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    results_dir = cfg["paths"]["results_dir"]
    figures_dir = cfg["paths"]["figures_dir"]
    os.makedirs(figures_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    processed = load_processed(cfg["paths"]["processed_dir"])
    train_df = processed["train_df"]
    val_df = processed["val_df"]
    test_df = processed["test_df"]
    feature_cols = processed["feature_cols"]
    n_features = len(feature_cols)

    data_cfg = cfg.get("data", {})
    min_seq_len = data_cfg.get("min_seq_len", 3)
    max_seq_len = data_cfg.get("max_seq_len", 50)
    n_seeds = cfg.get("eval", {}).get("n_seeds", 5)

    ctgan = CTGANFraud.load(f"{ckpt_dir}/ctgan.pkl")

    # Build test sequences (preserving original lengths before padding)
    test_feat_raw, test_delta_raw, test_labels_raw = build_sequence_dataset(
        test_df, feature_cols, min_seq_len=min_seq_len, max_seq_len=max_seq_len
    )
    test_full = FraudSequenceDataset(
        test_feat_raw, test_delta_raw, test_labels_raw, max_seq_len
    )

    val_feat, val_delta, val_labels = build_sequence_dataset(
        val_df, feature_cols, min_seq_len, max_seq_len
    )
    val_seq = FraudSequenceDataset(val_feat, val_delta, val_labels, max_seq_len)
    va_loader = DataLoader(val_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)

    # Pre-compute bucket membership using raw (unpadded) lengths
    bucket_idx_map = {}
    for lo, hi, label in LENGTH_BUCKETS:
        idxs = bucket_indices(test_feat_raw, lo, hi)
        if len(idxs) > 0:
            bucket_idx_map[label] = idxs
            logger.info(f"Bucket {label}: {len(idxs)} sequences")

    # ---------------------------------------------------------------
    # Train once per seed, then evaluate per bucket
    # ---------------------------------------------------------------
    tat_auc_per_bucket = {lbl: [] for _, _, lbl in LENGTH_BUCKETS}
    tat_f1_per_bucket  = {lbl: [] for _, _, lbl in LENGTH_BUCKETS}
    lstm_auc_per_bucket= {lbl: [] for _, _, lbl in LENGTH_BUCKETS}
    lstm_f1_per_bucket = {lbl: [] for _, _, lbl in LENGTH_BUCKETS}

    from experiments.evaluate import run_rnn_baseline  # re-use RNN helper

    for s in range(n_seeds):
        seed = 42 + s
        set_seed(seed)
        logger.info(f"\nSeed {s+1}/{n_seeds}")

        # Build balanced train dataset
        n_fr = int(train_df["isFraud"].sum())
        n_le = len(train_df) - n_fr
        target = cfg.get("ctgan", {}).get("target_fraud_ratio", 0.40)
        n_syn = max(0, int((target * n_le - (1 - target) * n_fr) / (1 - target)))
        if n_syn > 0:
            synth = ctgan.sample(n_syn, train_df)
            for c in feature_cols:
                if c not in synth.columns:
                    synth[c] = 0.0
            train_ds = merge_synthetic_and_rebuild(
                train_df, synth, feature_cols, min_seq_len, max_seq_len
            )
        else:
            fl, dl, ll = build_sequence_dataset(
                train_df, feature_cols, min_seq_len, max_seq_len
            )
            train_ds = FraudSequenceDataset(fl, dl, ll, max_seq_len)

        tr_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)

        # Train TAT
        framework = TATCTGANFramework(cfg, n_features)
        framework.build_transformer()
        w_legit, w_fraud = train_ds.class_weights
        framework.fit_transformer(tr_loader, va_loader, w_fraud, w_legit, ckpt_dir)

        # Train LSTM baseline on same training split (no oversampling)
        train_feat_raw, train_delta_raw, train_labels_raw = build_sequence_dataset(
            train_df, feature_cols, min_seq_len, max_seq_len
        )
        train_raw_ds = FraudSequenceDataset(
            train_feat_raw, train_delta_raw, train_labels_raw, max_seq_len
        )
        lstm_results_all = run_rnn_baseline(
            train_raw_ds, val_seq, test_full, n_features, "lstm", cfg, device
        )

        # Evaluate per bucket
        for lo, hi, label in LENGTH_BUCKETS:
            if label not in bucket_idx_map or len(bucket_idx_map[label]) == 0:
                continue
            idxs = bucket_idx_map[label]
            bucket_ds = Subset(test_full, idxs)
            bucket_loader = DataLoader(
                bucket_ds, batch_size=128, shuffle=False, collate_fn=collate_fn
            )

            tat_probs, tat_lbls = framework.predict(bucket_loader)
            val_probs, val_lbls = framework.predict(va_loader)
            tat_m = compute_all_metrics(tat_lbls, tat_probs, val_labels=val_lbls, val_probs=val_probs)
            tat_auc_per_bucket[label].append(tat_m["auc_roc"])
            tat_f1_per_bucket[label].append(tat_m["f1"])

            # LSTM: run inference on bucket
            from experiments.evaluate import _RNNBaseline, _train_seq_model
            lstm_cfg = cfg.get("baselines", {}).get("lstm", {})
            lstm_model = _RNNBaseline(n_features, lstm_cfg.get("hidden_size", 256),
                                      lstm_cfg.get("num_layers", 2),
                                      lstm_cfg.get("dropout", 0.1), "lstm").to(device)
            lstm_tr = DataLoader(train_raw_ds, batch_size=32, shuffle=True, collate_fn=collate_fn)
            lstm_va = DataLoader(val_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)
            _train_seq_model(lstm_model, lstm_tr, lstm_va, device)

            lstm_model.eval()
            lp, ll_b = [], []
            with torch.no_grad():
                for batch in bucket_loader:
                    lp.append(torch.sigmoid(lstm_model(batch["features"].to(device))).cpu().numpy())
                    ll_b.append(batch["label"].numpy())
            lp = np.concatenate(lp); ll_b = np.concatenate(ll_b)
            if ll_b.sum() > 0:
                from sklearn.metrics import roc_auc_score, f1_score
                lstm_auc = roc_auc_score(ll_b, lp)
                preds = (lp >= 0.5).astype(int)
                lstm_f1  = f1_score(ll_b, preds, zero_division=0)
            else:
                lstm_auc, lstm_f1 = 0.5, 0.0
            lstm_auc_per_bucket[label].append(lstm_auc)
            lstm_f1_per_bucket[label].append(lstm_f1)

    # ---------------------------------------------------------------
    # Plot
    # ---------------------------------------------------------------
    valid_labels = [lbl for _, _, lbl in LENGTH_BUCKETS if lbl in bucket_idx_map and len(bucket_idx_map[lbl]) > 0]
    tat_auc_m = [np.mean(tat_auc_per_bucket[l]) for l in valid_labels]
    tat_f1_m  = [np.mean(tat_f1_per_bucket[l])  for l in valid_labels]
    lstm_auc_m= [np.mean(lstm_auc_per_bucket[l]) for l in valid_labels]
    lstm_f1_m = [np.mean(lstm_f1_per_bucket[l])  for l in valid_labels]
    tat_auc_se= [np.std(tat_auc_per_bucket[l]) / max(1, len(tat_auc_per_bucket[l])**0.5) for l in valid_labels]
    lstm_auc_se=[np.std(lstm_auc_per_bucket[l])/ max(1, len(lstm_auc_per_bucket[l])**0.5) for l in valid_labels]

    fig = plot_sequence_length_curves(
        length_labels=valid_labels,
        tat_auc=tat_auc_m,
        lstm_auc=lstm_auc_m,
        tat_f1=tat_f1_m,
        lstm_f1=lstm_f1_m,
        tat_auc_se=tat_auc_se,
        lstm_auc_se=lstm_auc_se,
        save_path=f"{figures_dir}/figure3_sequence_length.png",
    )
    plt.close(fig)
    logger.info(f"Figure 3 saved to {figures_dir}/figure3_sequence_length.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
