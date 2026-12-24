"""
models/tat_ctgan.py
--------------------
Unified TAT-CTGAN framework (Section 4.4 / Algorithm 1).

Orchestrates the two-stage training pipeline:
  Stage 1 — CTGAN trains on fraud transactions, generates synthetic samples.
  Stage 2 — Time-Aware Transformer trains on balanced sequences.

This class provides a clean high-level API used by the experiment scripts.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .ctgan import CTGANFraud
from .transformer import TimeAwareTransformer

logger = logging.getLogger(__name__)


class TATCTGANFramework:
    """
    High-level wrapper for the full TAT-CTGAN pipeline.

    Parameters
    ----------
    config : dict  — merged config dict (see configs/default.yaml)
    n_features : int — number of transaction feature dimensions
    """

    def __init__(self, config: dict, n_features: int) -> None:
        self.cfg = config
        self.n_features = n_features
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

        # Sub-models (instantiated lazily or via fit())
        self.ctgan: Optional[CTGANFraud] = None
        self.transformer: Optional[TimeAwareTransformer] = None

    # -----------------------------------------------------------------
    # Stage 1 — CTGAN
    # -----------------------------------------------------------------

    def fit_ctgan(
        self,
        fraud_df: "pd.DataFrame",  # noqa: F821
        feature_cols: List[str],
        cat_cols: List[str],
    ) -> None:
        """Train CTGAN on fraudulent transactions (Stage 1)."""
        logger.info("=== Stage 1: Training CTGAN ===")
        self.ctgan = CTGANFraud(self.cfg.get("ctgan", {}))
        self.ctgan.fit(fraud_df, feature_cols, cat_cols)

    def generate_synthetic(
        self,
        train_df: "pd.DataFrame",  # noqa: F821
        target_ratio: Optional[float] = None,
    ) -> "pd.DataFrame":  # noqa: F821
        """
        Generate synthetic fraud rows to achieve the target fraud ratio.

        target_ratio : fraction of fraud in the combined dataset after oversampling.
                       Default taken from config (ctgan.target_fraud_ratio = 0.40).
        """
        assert self.ctgan is not None, "Call fit_ctgan() first."
        target_ratio = target_ratio or self.cfg.get("ctgan", {}).get("target_fraud_ratio", 0.40)

        n_real = len(train_df)
        n_real_fraud = train_df["isFraud"].sum()
        n_real_legit = n_real - n_real_fraud

        # target_ratio = (n_real_fraud + n_syn) / (n_real + n_syn)
        # Solving for n_syn:
        n_syn = max(
            0,
            int((target_ratio * n_real_legit - (1 - target_ratio) * n_real_fraud)
                / (1 - target_ratio)),
        )
        logger.info(
            f"Generating {n_syn} synthetic fraud samples "
            f"(target fraud ratio: {target_ratio:.0%})"
        )
        if n_syn == 0:
            logger.warning("No synthetic samples needed — dataset already balanced.")
            import pandas as pd
            return pd.DataFrame(columns=train_df.columns)

        return self.ctgan.sample(n_syn, train_df)

    # -----------------------------------------------------------------
    # Stage 2 — Time-Aware Transformer
    # -----------------------------------------------------------------

    def build_transformer(self) -> TimeAwareTransformer:
        """Instantiate the Time-Aware Transformer with config params."""
        model_cfg = self.cfg.get("model", {})
        bins = self.cfg.get("data", {}).get("time_bins", None)
        model = TimeAwareTransformer(
            n_features=self.n_features,
            d_model=model_cfg.get("d_model", 256),
            n_heads=model_cfg.get("n_heads", 8),
            n_layers=model_cfg.get("n_layers", 4),
            d_ff=model_cfg.get("d_ff", 1024),
            dropout=model_cfg.get("dropout", 0.1),
            max_seq_len=self.cfg.get("data", {}).get("max_seq_len", 50),
            bins=bins,
        ).to(self.device)
        self.transformer = model
        return model

    def fit_transformer(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        w_fraud: float,
        w_legit: float,
        checkpoint_dir: str = "checkpoints",
    ) -> Dict[str, List[float]]:
        """
        Train the Time-Aware Transformer (Stage 2).

        Returns history dict with keys 'train_loss', 'val_auc'.
        """
        from utils.metrics import compute_auc_roc

        assert self.transformer is not None, "Call build_transformer() first."
        model = self.transformer

        train_cfg = self.cfg.get("train", {})
        lr = train_cfg.get("lr", 1e-4)
        max_epochs = train_cfg.get("max_epochs", 200)
        patience = train_cfg.get("patience", 10)
        weight_decay = train_cfg.get("weight_decay", 1e-5)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=5, verbose=True
        )

        # Weighted BCE (Eq. 32)
        pos_weight = torch.tensor([w_fraud / w_legit], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        os.makedirs(checkpoint_dir, exist_ok=True)
        best_val_auc = -1.0
        epochs_no_improve = 0
        history: Dict[str, List[float]] = {"train_loss": [], "val_auc": []}

        logger.info("=== Stage 2: Training Time-Aware Transformer ===")
        for epoch in range(1, max_epochs + 1):
            # ---- Training ----
            model.train()
            epoch_loss = 0.0
            for batch in train_loader:
                features = batch["features"].to(self.device)
                deltas = batch["deltas"].to(self.device)
                mask = batch["mask"].to(self.device)
                labels = batch["label"].float().to(self.device)

                logits = model(features, deltas, mask)
                loss = criterion(logits, labels)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / max(1, len(train_loader))

            # ---- Validation ----
            val_auc = self._evaluate_auc(model, val_loader)
            scheduler.step(val_auc)
            history["train_loss"].append(avg_loss)
            history["val_auc"].append(val_auc)

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch:3d}/{max_epochs}  "
                    f"loss={avg_loss:.4f}  val_auc={val_auc:.4f}"
                )

            # Early stopping + checkpoint
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                epochs_no_improve = 0
                torch.save(model.state_dict(), f"{checkpoint_dir}/best_transformer.pt")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info(f"Early stopping at epoch {epoch}.")
                    break

        # Reload best
        model.load_state_dict(torch.load(f"{checkpoint_dir}/best_transformer.pt"))
        logger.info(f"Training complete. Best val AUC-ROC: {best_val_auc:.4f}")
        return history

    # -----------------------------------------------------------------
    # Inference
    # -----------------------------------------------------------------

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a DataLoader.

        Returns
        -------
        probs  : (N,) float — fraud probabilities
        labels : (N,) int   — ground truth
        """
        assert self.transformer is not None
        self.transformer.eval()
        all_probs, all_labels = [], []
        for batch in loader:
            features = batch["features"].to(self.device)
            deltas = batch["deltas"].to(self.device)
            mask = batch["mask"].to(self.device)
            labels = batch["label"].numpy()

            probs = self.transformer.predict_proba(features, deltas, mask).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels)

        return np.concatenate(all_probs), np.concatenate(all_labels)

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        if self.ctgan is not None:
            self.ctgan.save(f"{out_dir}/ctgan.pkl")
        if self.transformer is not None:
            torch.save(self.transformer.state_dict(), f"{out_dir}/transformer.pt")
        logger.info(f"Framework saved to {out_dir}")

    def load(self, out_dir: str) -> None:
        ctgan_path = f"{out_dir}/ctgan.pkl"
        if os.path.exists(ctgan_path):
            self.ctgan = CTGANFraud.load(ctgan_path)
        transformer_path = f"{out_dir}/transformer.pt"
        if os.path.exists(transformer_path):
            self.build_transformer()
            self.transformer.load_state_dict(
                torch.load(transformer_path, map_location=self.device)
            )
            self.transformer.eval()

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @torch.no_grad()
    def _evaluate_auc(self, model: TimeAwareTransformer, loader: DataLoader) -> float:
        from sklearn.metrics import roc_auc_score

        model.eval()
        all_probs, all_labels = [], []
        for batch in loader:
            features = batch["features"].to(self.device)
            deltas = batch["deltas"].to(self.device)
            mask = batch["mask"].to(self.device)
            probs = torch.sigmoid(model(features, deltas, mask)).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch["label"].numpy())

        model.train()
        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels)
        if labels.sum() == 0 or labels.sum() == len(labels):
            return 0.5
        return float(roc_auc_score(labels, probs))
