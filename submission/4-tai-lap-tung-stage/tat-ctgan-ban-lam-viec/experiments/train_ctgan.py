"""
experiments/train_ctgan.py
--------------------------
Stage 1: Train CTGAN on the fraudulent transactions from the training set.
Saves the fitted CTGAN to checkpoints/ctgan.pkl.

Usage
-----
python -m experiments.train_ctgan --config configs/default.yaml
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

# Make project root importable when called as a module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.preprocessing import load_processed
from models.ctgan import CTGANFraud

logger = logging.getLogger(__name__)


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

    set_seed(cfg.get("seed", 42))

    # 1. Load processed data
    processed = load_processed(cfg["paths"]["processed_dir"])
    train_df = processed["train_df"]
    feature_cols = processed["feature_cols"]

    # 2. Identify categorical columns (after label-encoding, all are int-typed)
    cat_cols = [
        c for c in feature_cols
        if train_df[c].dtype in ["int64", "int32", "uint8", "object"]
        and train_df[c].nunique() < 200
    ]
    logger.info(f"Feature dimensions: {len(feature_cols)}")
    logger.info(f"Categorical features: {len(cat_cols)}")

    # 3. Isolate fraudulent transactions
    fraud_train = train_df[train_df["isFraud"] == 1].reset_index(drop=True)
    logger.info(f"Fraud training samples: {len(fraud_train)}")

    # 4. Train CTGAN
    ctgan_cfg = cfg.get("ctgan", {})
    ctgan = CTGANFraud(ctgan_cfg)
    ctgan.fit(fraud_train, feature_cols, cat_cols)

    # 5. Quick sanity check — generate a few samples
    synth = ctgan.sample(10, fraud_train)
    logger.info(f"Sample synthetic rows:\n{synth[feature_cols[:5]].head()}")

    # 6. Save
    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    ctgan.save(f"{ckpt_dir}/ctgan.pkl")
    logger.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
