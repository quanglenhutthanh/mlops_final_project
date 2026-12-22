"""
experiments/synthetic_ratio_experiment.py
-----------------------------------------
Reproduces Figure 2: model performance vs synthetic fraud sample ratio.

Trains TAT with fraud ratios from 10% to 70% and plots AUC-ROC,
F1, Precision, Recall curves.

Usage
-----
python -m experiments.synthetic_ratio_experiment --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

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
from utils.visualization import plot_synthetic_ratio_curves

logger = logging.getLogger(__name__)

RATIOS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    val_feat, val_delta, val_labels = build_sequence_dataset(
        val_df, feature_cols, min_seq_len, max_seq_len
    )
    val_seq = FraudSequenceDataset(val_feat, val_delta, val_labels, max_seq_len)
    va_loader = DataLoader(val_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)

    test_feat, test_delta, test_labels = build_sequence_dataset(
        test_df, feature_cols, min_seq_len, max_seq_len
    )
    test_seq = FraudSequenceDataset(test_feat, test_delta, test_labels, max_seq_len)
    te_loader = DataLoader(test_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)

    ratio_results = {r: [] for r in RATIOS}

    for s in range(n_seeds):
        seed = 42 + s
        set_seed(seed)
        logger.info(f"Seed {s+1}/{n_seeds}")

        for ratio in RATIOS:
            logger.info(f"  Fraud ratio = {ratio:.0%}")

            # Generate synthetic samples for this ratio
            n_fr = int(train_df["isFraud"].sum())
            n_le = len(train_df) - n_fr
            n_syn = max(0, int((ratio * n_le - (1 - ratio) * n_fr) / (1 - ratio)))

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

            tr_loader = DataLoader(
                train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn
            )

            # Build and train TAT
            framework = TATCTGANFramework(cfg, n_features)
            framework.build_transformer()
            w_legit, w_fraud = train_ds.class_weights
            history = framework.fit_transformer(
                tr_loader, va_loader, w_fraud, w_legit,
                checkpoint_dir=ckpt_dir,
            )

            test_probs, test_lbls = framework.predict(te_loader)
            val_probs, val_lbls = framework.predict(va_loader)
            metrics = compute_all_metrics(
                test_lbls, test_probs, val_labels=val_lbls, val_probs=val_probs
            )
            ratio_results[ratio].append(metrics)
            logger.info(
                f"    AUC-ROC={metrics['auc_roc']:.4f}  F1={metrics['f1']:.4f}"
            )

    # Aggregate
    auc_roc_mean, auc_roc_std = [], []
    f1_mean, f1_std = [], []
    prec_mean, rec_mean = [], []

    for r in RATIOS:
        results = ratio_results[r]
        auc_roc_mean.append(np.mean([x["auc_roc"] for x in results]))
        auc_roc_std.append(np.std([x["auc_roc"] for x in results]))
        f1_mean.append(np.mean([x["f1"] for x in results]))
        f1_std.append(np.std([x["f1"] for x in results]))
        prec_mean.append(np.mean([x["precision"] for x in results]))
        rec_mean.append(np.mean([x["recall"] for x in results]))

    fig = plot_synthetic_ratio_curves(
        ratios=RATIOS,
        auc_roc=auc_roc_mean,
        f1=f1_mean,
        precision=prec_mean,
        recall=rec_mean,
        auc_roc_std=auc_roc_std,
        f1_std=f1_std,
        save_path=f"{figures_dir}/figure2_synthetic_ratio.png",
    )
    plt.close(fig)
    logger.info(f"Figure 2 saved to {figures_dir}/figure2_synthetic_ratio.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
