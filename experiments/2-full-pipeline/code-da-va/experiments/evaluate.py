"""
experiments/evaluate.py
-----------------------
Full evaluation matching Table 1 of the paper.

Evaluates TAT-CTGAN and all baselines:
  Traditional ML : LR + SMOTE, RF + SMOTE, XGB + SMOTE
  Deep Learning  : MLP + SMOTE, CTGAN + MLP
  Sequential     : LSTM, GRU, TCN, Vanilla Transformer
  Ours           : TAT-CTGAN

Results are printed to stdout and saved to results/table1.csv.

Usage
-----
python -m experiments.evaluate --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader
from xgboost import XGBClassifier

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
from utils.metrics import compute_all_metrics, summarise_runs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------
# Baseline implementations
# ---------------------------------------------------------------

def _aggregate_features(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """Aggregate sequence features into a single feature vector per card."""
    X = df[feature_cols].values.astype(np.float32)
    return X  # point-wise baselines use individual rows


def run_lr_smote(train_df, val_df, test_df, feature_cols, cfg):
    from imblearn.over_sampling import SMOTE

    X_tr = train_df[feature_cols].values.astype(np.float32)
    y_tr = train_df["isFraud"].values
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["isFraud"].values
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_te = test_df["isFraud"].values

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    model = LogisticRegression(max_iter=500, C=1.0)
    model.fit(X_res, y_res)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_te)[:, 1]
    return compute_all_metrics(y_te, test_probs, val_labels=y_val, val_probs=val_probs)


def run_rf_smote(train_df, val_df, test_df, feature_cols, cfg):
    from imblearn.over_sampling import SMOTE

    X_tr = train_df[feature_cols].values.astype(np.float32)
    y_tr = train_df["isFraud"].values
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["isFraud"].values
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_te = test_df["isFraud"].values

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    rf_cfg = cfg.get("baselines", {}).get("rf", {})
    model = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 200),
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_res, y_res)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_te)[:, 1]
    return compute_all_metrics(y_te, test_probs, val_labels=y_val, val_probs=val_probs)


def run_xgb_smote(train_df, val_df, test_df, feature_cols, cfg):
    from imblearn.over_sampling import SMOTE

    X_tr = train_df[feature_cols].values.astype(np.float32)
    y_tr = train_df["isFraud"].values
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["isFraud"].values
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_te = test_df["isFraud"].values

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    xgb_cfg = cfg.get("baselines", {}).get("xgb", {})
    model = XGBClassifier(
        n_estimators=xgb_cfg.get("n_estimators", 500),
        max_depth=xgb_cfg.get("max_depth", 6),
        learning_rate=xgb_cfg.get("learning_rate", 0.05),
        use_label_encoder=False,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_res, y_res)

    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_te)[:, 1]
    return compute_all_metrics(y_te, test_probs, val_labels=y_val, val_probs=val_probs)


class _MLPBaseline(torch.nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_features, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _train_mlp(X_tr, y_tr, X_val, y_val, n_features, device, epochs=50):
    ds_tr = torch.utils.data.TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = DataLoader(ds_tr, batch_size=256, shuffle=True)
    model = _MLPBaseline(n_features).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_val_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            logits = model(xb.to(device))
            loss = criterion(logits, yb.to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(device))).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_val, vp) if y_val.sum() > 0 else 0.5
        if auc > best_val_auc:
            best_val_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def run_mlp_smote(train_df, val_df, test_df, feature_cols, cfg):
    from imblearn.over_sampling import SMOTE

    X_tr = train_df[feature_cols].values.astype(np.float32)
    y_tr = train_df["isFraud"].values
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)

    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["isFraud"].values
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_te = test_df["isFraud"].values

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _train_mlp(X_res, y_res.astype(np.float32), X_val, y_val, len(feature_cols), device)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(device))).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32).to(device))).cpu().numpy()

    return compute_all_metrics(y_te, test_probs, val_labels=y_val, val_probs=val_probs)


def run_ctgan_mlp(train_df, val_df, test_df, feature_cols, ctgan, cfg):
    """CTGAN oversampling + MLP (point-wise) — isolates CTGAN contribution."""
    synth = ctgan.sample(
        n_samples=int(train_df["isFraud"].sum() * 3),  # rough 1:1 ratio
        reference_df=train_df,
    )
    for col in feature_cols:
        if col not in synth.columns:
            synth[col] = 0.0

    import pandas as pd
    merged = pd.concat([train_df, synth], ignore_index=True)
    X_tr = merged[feature_cols].values.astype(np.float32)
    y_tr = merged["isFraud"].values.astype(np.float32)

    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["isFraud"].values
    X_te = test_df[feature_cols].values.astype(np.float32)
    y_te = test_df["isFraud"].values

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _train_mlp(X_tr, y_tr, X_val, y_val, len(feature_cols), device)

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(device))).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.tensor(X_te, dtype=torch.float32).to(device))).cpu().numpy()

    return compute_all_metrics(y_te, test_probs, val_labels=y_val, val_probs=val_probs)


# ---------------------------------------------------------------
# RNN baselines (LSTM / GRU)
# ---------------------------------------------------------------

class _RNNBaseline(torch.nn.Module):
    def __init__(self, n_features, hidden_size=256, num_layers=2, dropout=0.1, cell="lstm"):
        super().__init__()
        cls = torch.nn.LSTM if cell == "lstm" else torch.nn.GRU
        self.rnn = cls(n_features, hidden_size, num_layers, batch_first=True,
                       dropout=dropout if num_layers > 1 else 0.0)
        self.head = torch.nn.Linear(hidden_size, 1)

    def forward(self, x, mask=None):
        out, _ = self.rnn(x)
        # Use last real token
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def _build_seq_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
    kw = dict(collate_fn=collate_fn, num_workers=0)
    tr = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **kw)
    va = DataLoader(val_dataset, batch_size=batch_size * 4, shuffle=False, **kw)
    te = DataLoader(test_dataset, batch_size=batch_size * 4, shuffle=False, **kw)
    return tr, va, te


def _fwd(model, batch, device):
    # [VA REPLICATION] Ban goc goi model(feat) cho moi mo hinh chuoi; TimeAwareTransformer.forward
    # bat buoc co deltas nen baseline "Vanilla Transformer" hong (TypeError). Goi giong _infer ben duoi.
    feat = batch["features"].to(device)
    if model.__class__.__name__ == "TimeAwareTransformer":
        return model(feat, batch["deltas"].to(device), batch["mask"].to(device))
    return model(feat)


def _train_seq_model(model, train_loader, val_loader, device, lr=1e-4, epochs=50, patience=5):
    from sklearn.metrics import roc_auc_score

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = torch.nn.BCEWithLogitsLoss()
    best_auc, best_state, no_imp = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            logits = _fwd(model, batch, device)
            loss = crit(logits, batch["label"].float().to(device))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        vp, vl = [], []
        with torch.no_grad():
            for batch in val_loader:
                vp.append(torch.sigmoid(_fwd(model, batch, device)).cpu().numpy())
                vl.append(batch["label"].numpy())
        vp = np.concatenate(vp); vl = np.concatenate(vl)
        auc = roc_auc_score(vl, vp) if vl.sum() > 0 else 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    model.load_state_dict(best_state)
    return model


def run_rnn_baseline(
    train_seq, val_seq, test_seq, n_features, cell, cfg, device
):
    rnn_cfg = cfg.get("baselines", {}).get(cell, {})
    model = _RNNBaseline(
        n_features,
        hidden_size=rnn_cfg.get("hidden_size", 256),
        num_layers=rnn_cfg.get("num_layers", 2),
        dropout=rnn_cfg.get("dropout", 0.1),
        cell=cell,
    ).to(device)
    tr, va, te = _build_seq_loaders(train_seq, val_seq, test_seq)
    _train_seq_model(model, tr, va, device)

    model.eval()
    tp, tl = [], []
    with torch.no_grad():
        for batch in te:
            tp.append(torch.sigmoid(model(batch["features"].to(device))).cpu().numpy())
            tl.append(batch["label"].numpy())
    tp = np.concatenate(tp); tl = np.concatenate(tl)

    # val probs for threshold selection
    vp, vl = [], []
    with torch.no_grad():
        for batch in va:
            vp.append(torch.sigmoid(model(batch["features"].to(device))).cpu().numpy())
            vl.append(batch["label"].numpy())
    vp = np.concatenate(vp); vl = np.concatenate(vl)
    return compute_all_metrics(tl, tp, val_labels=vl, val_probs=vp)


# ---------------------------------------------------------------
# Vanilla Transformer baseline
# ---------------------------------------------------------------

def run_vanilla_transformer(train_seq, val_seq, test_seq, n_features, cfg, device):
    """Standard Transformer without temporal awareness — ablation baseline."""
    from models.transformer import TimeAwareTransformer

    model_cfg = cfg.get("model", {})
    # Disable temporal components by zeroing out temporal embeddings
    model = TimeAwareTransformer(
        n_features=n_features,
        d_model=model_cfg.get("d_model", 256),
        n_heads=model_cfg.get("n_heads", 8),
        n_layers=model_cfg.get("n_layers", 4),
        d_ff=model_cfg.get("d_ff", 1024),
        dropout=model_cfg.get("dropout", 0.1),
        max_seq_len=cfg.get("data", {}).get("max_seq_len", 50),
    ).to(device)

    # Zero-out temporal bias parameters so it behaves as vanilla Transformer
    for name, param in model.named_parameters():
        if "temporal_bias" in name:
            param.data.zero_()
            param.requires_grad = False

    tr, va, te = _build_seq_loaders(train_seq, val_seq, test_seq)
    _train_seq_model(model, tr, va, device, lr=1e-4, epochs=100)

    def _infer(loader):
        model.eval()
        ps, ls = [], []
        with torch.no_grad():
            for batch in loader:
                feat = batch["features"].to(device)
                delta = batch["deltas"].to(device)
                mask = batch["mask"].to(device)
                ps.append(torch.sigmoid(model(feat, delta, mask)).cpu().numpy())
                ls.append(batch["label"].numpy())
        return np.concatenate(ps), np.concatenate(ls)

    tp, tl = _infer(te)
    vp, vl = _infer(va)
    return compute_all_metrics(tl, tp, val_labels=vl, val_probs=vp)


# ---------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(config_path: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ckpt_dir = cfg["paths"]["checkpoint_dir"]
    results_dir = cfg["paths"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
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

    # Load CTGAN once
    ctgan = CTGANFraud.load(f"{ckpt_dir}/ctgan.pkl")

    # Build sequence datasets (val + test are fixed, train varies per seed)
    val_feat, val_delta, val_labels = build_sequence_dataset(
        val_df, feature_cols, min_seq_len, max_seq_len
    )
    val_seq = FraudSequenceDataset(val_feat, val_delta, val_labels, max_seq_len)

    test_feat, test_delta, test_labels = build_sequence_dataset(
        test_df, feature_cols, min_seq_len, max_seq_len
    )
    test_seq = FraudSequenceDataset(test_feat, test_delta, test_labels, max_seq_len)

    seeds = list(range(42, 42 + n_seeds))

    all_results: Dict[str, List[dict]] = {
        "LR+SMOTE": [], "RF+SMOTE": [], "XGB+SMOTE": [],
        "MLP+SMOTE": [], "CTGAN+MLP": [],
        "LSTM": [], "GRU": [],
        "Transformer": [],
        "TAT-CTGAN": [],
    }

    for s, seed in enumerate(seeds):
        logger.info(f"\n{'='*60}\nSeed {s+1}/{n_seeds}  (seed={seed})\n{'='*60}")
        set_seed(seed)

        # --- Traditional baselines ---
        logger.info("LR + SMOTE …")
        all_results["LR+SMOTE"].append(run_lr_smote(train_df, val_df, test_df, feature_cols, cfg))

        logger.info("RF + SMOTE …")
        all_results["RF+SMOTE"].append(run_rf_smote(train_df, val_df, test_df, feature_cols, cfg))

        logger.info("XGB + SMOTE …")
        all_results["XGB+SMOTE"].append(run_xgb_smote(train_df, val_df, test_df, feature_cols, cfg))

        logger.info("MLP + SMOTE …")
        all_results["MLP+SMOTE"].append(run_mlp_smote(train_df, val_df, test_df, feature_cols, cfg))

        logger.info("CTGAN + MLP …")
        all_results["CTGAN+MLP"].append(run_ctgan_mlp(train_df, val_df, test_df, feature_cols, ctgan, cfg))

        # Build balanced train sequence dataset
        synth = ctgan.sample(
            n_samples=int(
                max(0,
                    (0.40 * (len(train_df) - train_df["isFraud"].sum())
                     - 0.60 * train_df["isFraud"].sum()) / 0.60
                   )
            ),
            reference_df=train_df,
        )
        for col in feature_cols:
            if col not in synth.columns:
                synth[col] = 0.0
        train_seq_balanced = merge_synthetic_and_rebuild(
            train_df, synth, feature_cols, min_seq_len, max_seq_len
        )
        train_seq_raw_feat, train_seq_raw_delta, train_seq_raw_labels = build_sequence_dataset(
            train_df, feature_cols, min_seq_len, max_seq_len
        )
        train_seq_raw = FraudSequenceDataset(
            train_seq_raw_feat, train_seq_raw_delta, train_seq_raw_labels, max_seq_len
        )

        logger.info("LSTM …")
        all_results["LSTM"].append(
            run_rnn_baseline(train_seq_raw, val_seq, test_seq, n_features, "lstm", cfg, device)
        )

        logger.info("GRU …")
        all_results["GRU"].append(
            run_rnn_baseline(train_seq_raw, val_seq, test_seq, n_features, "gru", cfg, device)
        )

        logger.info("Vanilla Transformer …")
        all_results["Transformer"].append(
            run_vanilla_transformer(train_seq_balanced, val_seq, test_seq, n_features, cfg, device)
        )

        logger.info("TAT-CTGAN …")
        framework = TATCTGANFramework(cfg, n_features)
        framework.build_transformer()
        w_legit, w_fraud = train_seq_balanced.class_weights
        tr_loader = DataLoader(train_seq_balanced, batch_size=32, shuffle=True,
                               collate_fn=collate_fn, num_workers=0)
        va_loader = DataLoader(val_seq, batch_size=128, shuffle=False,
                               collate_fn=collate_fn, num_workers=0)
        te_loader = DataLoader(test_seq, batch_size=128, shuffle=False,
                               collate_fn=collate_fn, num_workers=0)
        framework.fit_transformer(tr_loader, va_loader, w_fraud, w_legit, ckpt_dir)
        test_probs, test_lbls = framework.predict(te_loader)
        val_probs_tat, val_lbls = framework.predict(va_loader)
        all_results["TAT-CTGAN"].append(
            compute_all_metrics(test_lbls, test_probs,
                                val_labels=val_lbls, val_probs=val_probs_tat)
        )

        # [VA REPLICATION] chi ghi lai ket qua tung seed, khong doi tinh toan
        import json
        with open(f"{results_dir}/per_seed_results.json", "w") as _f:
            json.dump(all_results, _f, indent=1, default=float)
        logger.info("Seed %s done: %s", seed, {m: round(float(r[-1].get("auc_roc", float("nan"))), 4) for m, r in all_results.items() if r})

    # ----------------------------------------------------------------
    # Print and save table
    # ----------------------------------------------------------------
    rows = []
    for method, results in all_results.items():
        summary = summarise_runs(results)
        row = {"Method": method}
        for k, (mean, std) in summary.items():
            if k == "threshold":
                continue
            row[k] = f"{mean:.3f} ± {std:.3f}"
        rows.append(row)

    table = pd.DataFrame(rows)
    print("\n" + table.to_string(index=False))
    table.to_csv(f"{results_dir}/table1.csv", index=False)
    logger.info(f"Results saved to {results_dir}/table1.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
