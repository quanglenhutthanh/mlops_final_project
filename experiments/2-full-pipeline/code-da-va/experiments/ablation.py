"""
experiments/ablation.py
-----------------------
Ablation study reproducing Table 2 of the paper.

Configurations tested:
  1. Full Model (TAT-CTGAN)              — baseline
  2. w/o CTGAN (use SMOTE)              — replace CTGAN with SMOTE
  3. w/o Oversampling                   — no minority oversampling
  4. w/o Temporal Encoding              — zero out e_{Δt}
  5. w/o Temporal Bias in Attention     — zero out B_{ij} bias matrix
  6. w/o Positional Encoding            — zero out p_i sinusoidal PE
  7. Use Standard Attention             — all temporal components removed
  8. Reduce to 2 Layers                 — n_layers = 2
  9. Increase to 6 Layers               — n_layers = 6

Usage
-----
python -m experiments.ablation --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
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
from models.transformer import TimeAwareTransformer
from models.tat_ctgan import TATCTGANFramework
from utils.metrics import compute_all_metrics, summarise_runs

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------
# Model variant builders
# ---------------------------------------------------------------

def _build_tat(cfg: dict, n_features: int, n_layers: int = None) -> TimeAwareTransformer:
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    return TimeAwareTransformer(
        n_features=n_features,
        d_model=model_cfg.get("d_model", 256),
        n_heads=model_cfg.get("n_heads", 8),
        n_layers=n_layers if n_layers is not None else model_cfg.get("n_layers", 4),
        d_ff=model_cfg.get("d_ff", 1024),
        dropout=model_cfg.get("dropout", 0.1),
        max_seq_len=data_cfg.get("max_seq_len", 50),
        bins=data_cfg.get("time_bins", None),
    )


def _disable_temporal_encoding(model: TimeAwareTransformer) -> TimeAwareTransformer:
    """Zero-out temporal embedding weights and freeze them."""
    for name, param in model.named_parameters():
        if "temporal_emb" in name:
            param.data.zero_()
            param.requires_grad = False
    return model


def _disable_temporal_bias(model: TimeAwareTransformer) -> TimeAwareTransformer:
    """Zero-out temporal bias parameters."""
    for name, param in model.named_parameters():
        if "temporal_bias" in name:
            param.data.zero_()
            param.requires_grad = False
    return model


def _disable_positional_encoding(model: TimeAwareTransformer) -> TimeAwareTransformer:
    """Zero-out sinusoidal PE buffer."""
    if hasattr(model.pos_enc, "pe"):
        model.pos_enc.pe.zero_()
    return model


def _disable_all_temporal(model: TimeAwareTransformer) -> TimeAwareTransformer:
    """Standard attention — disable all temporal components."""
    _disable_temporal_encoding(model)
    _disable_temporal_bias(model)
    _disable_positional_encoding(model)
    return model


# ---------------------------------------------------------------
# Training helper
# ---------------------------------------------------------------

def _train_and_eval(
    model: TimeAwareTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: dict,
    ckpt_path: str,
    device: torch.device,
) -> dict:
    """Train a TAT variant and return test metrics."""
    from utils.metrics import compute_all_metrics
    from sklearn.metrics import roc_auc_score

    train_cfg = cfg.get("train", {})
    lr = train_cfg.get("lr", 1e-4)
    max_epochs = train_cfg.get("max_epochs", 200)
    patience = train_cfg.get("patience", 10)

    opt = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=train_cfg.get("weight_decay", 1e-5),
    )
    # Fixed pos_weight ~= 10 for ablation (approximate class weight)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([10.0], device=device)
    )

    best_auc, no_imp = -1.0, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            feat = batch["features"].to(device)
            delta = batch["deltas"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["label"].float().to(device)
            logits = model(feat, delta, mask)
            loss = criterion(logits, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Validation AUC
        model.eval()
        vp, vl = [], []
        with torch.no_grad():
            for batch in val_loader:
                feat = batch["features"].to(device)
                delta = batch["deltas"].to(device)
                mask = batch["mask"].to(device)
                p = torch.sigmoid(model(feat, delta, mask)).cpu().numpy()
                vp.append(p)
                vl.append(batch["label"].numpy())
        vp = np.concatenate(vp)
        vl = np.concatenate(vl)
        auc = roc_auc_score(vl, vp) if vl.sum() > 0 else 0.5

        if auc > best_auc:
            best_auc = auc
            no_imp = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(torch.load(ckpt_path))
    model.eval()

    tp, tl = [], []
    with torch.no_grad():
        for batch in test_loader:
            feat = batch["features"].to(device)
            delta = batch["deltas"].to(device)
            mask = batch["mask"].to(device)
            tp.append(torch.sigmoid(model(feat, delta, mask)).cpu().numpy())
            tl.append(batch["label"].numpy())
    tp = np.concatenate(tp)
    tl = np.concatenate(tl)

    return compute_all_metrics(tl, tp, val_labels=vl, val_probs=vp)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main(config_path: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    results_dir = cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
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

    # Fixed val and test sequence datasets
    val_feat, val_delta, val_labels = build_sequence_dataset(
        val_df, feature_cols, min_seq_len, max_seq_len
    )
    val_seq = FraudSequenceDataset(val_feat, val_delta, val_labels, max_seq_len)

    test_feat, test_delta, test_labels = build_sequence_dataset(
        test_df, feature_cols, min_seq_len, max_seq_len
    )
    test_seq = FraudSequenceDataset(test_feat, test_delta, test_labels, max_seq_len)

    va_loader = DataLoader(val_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)
    te_loader = DataLoader(test_seq, batch_size=128, shuffle=False, collate_fn=collate_fn)

    # ---------------------------------------------------------------
    # Define ablation configurations
    # ---------------------------------------------------------------
    def make_ctgan_balanced_train():
        target = cfg.get("ctgan", {}).get("target_fraud_ratio", 0.40)
        n_fr = int(train_df["isFraud"].sum())
        n_le = len(train_df) - n_fr
        n_syn = max(0, int((target * n_le - (1 - target) * n_fr) / (1 - target)))
        if n_syn > 0:
            synth = ctgan.sample(n_syn, train_df)
            for c in feature_cols:
                if c not in synth.columns:
                    synth[c] = 0.0
            return merge_synthetic_and_rebuild(train_df, synth, feature_cols, min_seq_len, max_seq_len)
        else:
            fl, dl, ll = build_sequence_dataset(train_df, feature_cols, min_seq_len, max_seq_len)
            return FraudSequenceDataset(fl, dl, ll, max_seq_len)

    def make_smote_balanced_train():
        from imblearn.over_sampling import SMOTE
        import pandas as pd

        fl, dl, ll = build_sequence_dataset(train_df, feature_cols, min_seq_len, max_seq_len)
        X = np.array([f.mean(axis=0) for f in fl])  # aggregate → point-wise
        y = np.array(ll)
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        # Reconstruct minimal FraudSequenceDataset from oversampled aggregates
        feat_list = [x.reshape(1, -1).astype(np.float32) for x in X_res]
        delta_list = [np.zeros(1, dtype=np.float32) for _ in X_res]
        return FraudSequenceDataset(feat_list, delta_list, y_res.tolist(), max_seq_len=1)

    def make_no_oversample_train():
        fl, dl, ll = build_sequence_dataset(train_df, feature_cols, min_seq_len, max_seq_len)
        return FraudSequenceDataset(fl, dl, ll, max_seq_len)

    # Map: name → (train_dataset_factory, model_modifier)
    configs: Dict[str, tuple] = {
        "Full Model (TAT-CTGAN)":       (make_ctgan_balanced_train, None, None),
        "w/o CTGAN (use SMOTE)":         (make_smote_balanced_train, None, None),
        "w/o Oversampling":              (make_no_oversample_train, None, None),
        "w/o Temporal Encoding":         (make_ctgan_balanced_train, _disable_temporal_encoding, None),
        "w/o Temporal Bias in Attention":(make_ctgan_balanced_train, _disable_temporal_bias, None),
        "w/o Positional Encoding":       (make_ctgan_balanced_train, _disable_positional_encoding, None),
        "Use Standard Attention":        (make_ctgan_balanced_train, _disable_all_temporal, None),
        "Reduce to 2 Layers":            (make_ctgan_balanced_train, None, 2),
        "Increase to 6 Layers":          (make_ctgan_balanced_train, None, 6),
    }

    all_results: Dict[str, List[dict]] = {k: [] for k in configs}

    for s in range(n_seeds):
        seed = 42 + s
        logger.info(f"\n{'='*60}\nSeed {s+1}/{n_seeds}  (seed={seed})\n{'='*60}")
        set_seed(seed)

        for name, (train_factory, modifier, n_layers) in configs.items():
            logger.info(f"  Running: {name}")

            train_ds = train_factory()
            tr_loader = DataLoader(
                train_ds, batch_size=32, shuffle=True, collate_fn=collate_fn
            )

            model = _build_tat(cfg, n_features, n_layers=n_layers).to(device)
            if modifier is not None:
                model = modifier(model)

            ckpt_path = f"{ckpt_dir}/ablation_tmp.pt"
            result = _train_and_eval(model, tr_loader, va_loader, te_loader, cfg, ckpt_path, device)
            all_results[name].append(result)
            logger.info(f"    AUC-ROC={result['auc_roc']:.4f}  F1={result['f1']:.4f}")

    # ---------------------------------------------------------------
    # Print and save Table 2
    # ---------------------------------------------------------------
    rows = []
    for config_name, results in all_results.items():
        summary = summarise_runs(results)
        row = {"Configuration": config_name}
        for metric in ["auc_roc", "auc_pr", "f1", "fpr_at_90pct_recall"]:
            if metric in summary:
                mean, std = summary[metric]
                row[metric] = f"{mean:.3f} ± {std:.3f}"
        rows.append(row)

    table = pd.DataFrame(rows)
    print("\n=== Ablation Study (Table 2) ===")
    print(table.to_string(index=False))
    table.to_csv(f"{results_dir}/table2_ablation.csv", index=False)
    logger.info(f"Ablation results saved to {results_dir}/table2_ablation.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
