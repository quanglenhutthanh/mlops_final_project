"""
experiments/train_transformer.py
---------------------------------
Stage 2: Load CTGAN, generate synthetic fraud samples, build balanced
sequence datasets, and train the Time-Aware Transformer.

Usage
-----
python -m experiments.train_transformer --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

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
from utils.visualization import plot_training_history

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(config_path: str, seed: int = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if seed is None:
        seed = cfg.get("seed", 42)
    set_seed(seed)

    data_cfg = cfg.get("data", {})
    min_seq_len = data_cfg.get("min_seq_len", 3)
    max_seq_len = data_cfg.get("max_seq_len", 50)
    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    results_dir = cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # ----------------------------------------------------------------
    # 1. Load preprocessed data
    # ----------------------------------------------------------------
    processed = load_processed(cfg["paths"]["processed_dir"])
    train_df = processed["train_df"]
    val_df = processed["val_df"]
    feature_cols = processed["feature_cols"]

    # ----------------------------------------------------------------
    # 2. Load CTGAN and generate synthetic fraud rows
    # ----------------------------------------------------------------
    ctgan_path = f"{ckpt_dir}/ctgan.pkl"
    if not os.path.exists(ctgan_path):
        raise FileNotFoundError(
            f"CTGAN checkpoint not found at {ctgan_path}. "
            "Run `python -m experiments.train_ctgan` first."
        )

    ctgan = CTGANFraud.load(ctgan_path)
    logger.info("CTGAN loaded.")

    # Compute how many synthetic samples are needed
    target_ratio = cfg.get("ctgan", {}).get("target_fraud_ratio", 0.40)
    n_real = len(train_df)
    n_real_fraud = int(train_df["isFraud"].sum())
    n_real_legit = n_real - n_real_fraud
    n_syn = max(
        0,
        int((target_ratio * n_real_legit - (1 - target_ratio) * n_real_fraud)
            / (1 - target_ratio)),
    )
    logger.info(f"Generating {n_syn} synthetic fraud samples …")

    if n_syn > 0:
        synth_df = ctgan.sample(n_syn, train_df)
        # Ensure synthetic rows have the same feature columns
        for col in feature_cols:
            if col not in synth_df.columns:
                synth_df[col] = 0.0

        # Build balanced sequence dataset
        balanced_dataset = merge_synthetic_and_rebuild(
            real_train_df=train_df,
            synthetic_df=synth_df,
            feature_cols=feature_cols,
            min_seq_len=min_seq_len,
            max_seq_len=max_seq_len,
        )
    else:
        # Already balanced
        feat_list, delta_list, labels = build_sequence_dataset(
            train_df, feature_cols, min_seq_len=min_seq_len, max_seq_len=max_seq_len
        )
        balanced_dataset = FraudSequenceDataset(feat_list, delta_list, labels, max_seq_len)

    # ----------------------------------------------------------------
    # 3. Validation dataset (no synthetic samples)
    # ----------------------------------------------------------------
    val_feat, val_delta, val_labels = build_sequence_dataset(
        val_df, feature_cols, min_seq_len=min_seq_len, max_seq_len=max_seq_len
    )
    val_dataset = FraudSequenceDataset(val_feat, val_delta, val_labels, max_seq_len)

    logger.info(
        f"Train sequences: {len(balanced_dataset)}  |  "
        f"Val sequences: {len(val_dataset)}"
    )

    # ----------------------------------------------------------------
    # 4. DataLoaders
    # ----------------------------------------------------------------
    train_cfg = cfg.get("train", {})
    batch_size = train_cfg.get("batch_size", 32)

    train_loader = DataLoader(
        balanced_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 4,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
    )

    # ----------------------------------------------------------------
    # 5. Build & train TAT
    # ----------------------------------------------------------------
    n_features = len(feature_cols)
    framework = TATCTGANFramework(cfg, n_features=n_features)
    framework.build_transformer()

    w_legit, w_fraud = balanced_dataset.class_weights
    logger.info(f"Class weights — legit: {w_legit:.3f}, fraud: {w_fraud:.3f}")

    history = framework.fit_transformer(
        train_loader=train_loader,
        val_loader=val_loader,
        w_fraud=w_fraud,
        w_legit=w_legit,
        checkpoint_dir=ckpt_dir,
    )

    # ----------------------------------------------------------------
    # 6. Save history plot
    # ----------------------------------------------------------------
    fig = plot_training_history(history, save_path=f"{results_dir}/training_history.png")
    fig.close() if hasattr(fig, "close") else plt.close(fig)

    # Save framework (transformer only; CTGAN is separate)
    framework.save(ckpt_dir)
    logger.info("Done.")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    main(args.config, seed=args.seed)
