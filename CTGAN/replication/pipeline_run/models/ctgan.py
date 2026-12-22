"""
models/ctgan.py
---------------
Conditional Tabular GAN (CTGAN) adapted for minority-class oversampling
in credit card fraud detection.

Architecture follows Section 4.3 of the paper and the original CTGAN paper
(Xu et al., NeurIPS 2019).  We implement it from scratch in PyTorch so the
codebase has no dependency on the `ctgan` library (though you may also use
that library as a drop-in replacement via `CTGANFraud.from_library()`).

Key components:
  - Mode-Specific Normalization (GMM per continuous feature, Section 4.3.1)
  - Conditional Vector Sampling with log-frequency weighting (Section 4.3.2)
  - Generator with residual blocks
  - Discriminator (critic) with WGAN-GP training objective (Eq. 8 / 31)
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------
# Mode-Specific Normalization (Section 4.3.1)
# ---------------------------------------------------------------

class ModeNormalizer:
    """
    Fits a GMM to each continuous column.
    Transforms values to (one_hot_mode, normalized_scalar) tuples.

    Parameters
    ----------
    n_components : int — max number of GMM components (K in the paper)
    """

    def __init__(self, n_components: int = 10) -> None:
        self.n_components = n_components
        self.gmms: Dict[int, BayesianGaussianMixture] = {}
        self.col_indices: List[int] = []
        self.output_dims: List[int] = []  # 1 + n_components per cont. col
        self.fitted = False

    def fit(self, X: np.ndarray, continuous_cols: List[int]) -> "ModeNormalizer":
        self.col_indices = continuous_cols
        for col_idx in continuous_cols:
            vals = X[:, col_idx].reshape(-1, 1)
            gmm = BayesianGaussianMixture(
                n_components=self.n_components,
                n_init=1,
                max_iter=100,
                random_state=0,
            )
            gmm.fit(vals)
            self.gmms[col_idx] = gmm
            self.output_dims.append(1 + self.n_components)  # normalized val + one-hot mode
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Returns transformed array (replaces each continuous col with 1+K values)
        and a list of (start, end) slices for each transformed block.
        """
        parts = []
        slices: List[Tuple[int, int]] = []
        cursor = 0

        all_cols = list(range(X.shape[1]))
        for col_idx in all_cols:
            if col_idx not in self.col_indices:
                parts.append(X[:, col_idx : col_idx + 1])
                slices.append((cursor, cursor + 1))
                cursor += 1
            else:
                gmm = self.gmms[col_idx]
                vals = X[:, col_idx].reshape(-1, 1)
                # Posterior mode probabilities
                probs = gmm.predict_proba(vals)          # (N, K)
                mode = np.argmax(probs, axis=1)           # (N,)
                one_hot = np.eye(self.n_components, dtype=np.float32)[mode]  # (N, K)
                # Normalize within the chosen mode
                mu = gmm.means_[mode, 0]
                sigma = np.sqrt(gmm.covariances_[mode, 0, 0])
                v = ((X[:, col_idx] - mu) / (4.0 * sigma + 1e-8)).clip(-1, 1)  # (N,)
                block = np.concatenate([v.reshape(-1, 1), one_hot], axis=1)     # (N, K+1)
                parts.append(block)
                slices.append((cursor, cursor + 1 + self.n_components))
                cursor += 1 + self.n_components

        return np.concatenate(parts, axis=1).astype(np.float32), slices

    def inverse_transform(self, X_trans: np.ndarray, slices: List[Tuple[int, int]]) -> np.ndarray:
        """Invert mode-specific normalisation for continuous columns."""
        out_cols = []
        cont_ptr = 0
        for i, (start, end) in enumerate(slices):
            block = X_trans[:, start:end]
            if (end - start) == 1:
                # categorical / non-normalised column
                out_cols.append(block)
            else:
                # continuous: block = [v, one_hot_mode]
                v = block[:, 0]
                mode_oh = block[:, 1:]
                mode = np.argmax(mode_oh, axis=1)
                col_idx = self.col_indices[cont_ptr]
                gmm = self.gmms[col_idx]
                mu = gmm.means_[mode, 0]
                sigma = np.sqrt(gmm.covariances_[mode, 0, 0])
                original = v * 4.0 * sigma + mu
                out_cols.append(original.reshape(-1, 1))
                cont_ptr += 1
        return np.concatenate(out_cols, axis=1).astype(np.float32)


# ---------------------------------------------------------------
# Neural network building blocks
# ---------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        return F.relu(out + residual)


class Generator(nn.Module):
    """
    Generator G(z, cond) → x̃

    Takes noise z and conditional vector cond, outputs a synthetic transaction
    in the transformed space (mode-specific normalised).
    """

    def __init__(
        self,
        noise_dim: int,
        cond_dim: int,
        output_dim: int,
        hidden_dims: List[int],
    ) -> None:
        super().__init__()
        in_dim = noise_dim + cond_dim if cond_dim > 0 else noise_dim
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dims[0]), nn.ReLU()]
        for h in hidden_dims[1:]:
            layers += [ResidualBlock(hidden_dims[0])]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.shape[1] == 0:
            x = z
        else:
            x = torch.cat([z, cond], dim=1)
        return self.head(self.body(x))


class Discriminator(nn.Module):
    """
    Discriminator (critic) D(x, cond) → scalar score.
    Uses layer normalisation instead of batch normalisation (WGAN-GP requirement).
    """

    def __init__(
        self,
        input_dim: int,
        cond_dim: int,
        hidden_dims: List[int],
    ) -> None:
        super().__init__()
        in_dim = input_dim + cond_dim if cond_dim > 0 else input_dim
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if cond.shape[1] == 0:
            inp = x
        else:
            inp = torch.cat([x, cond], dim=1)
        return self.head(self.body(inp))


# ---------------------------------------------------------------
# CTGAN Fraud wrapper
# ---------------------------------------------------------------

class CTGANFraud:
    """
    CTGAN wrapper specialised for minority-class (fraud) oversampling.

    Usage
    -----
    ctgan = CTGANFraud(config)
    ctgan.fit(fraud_df, feature_cols, cat_cols)
    synthetic_df = ctgan.sample(n_samples, fraud_df)
    """

    def __init__(self, config: dict) -> None:
        self.cfg = config
        self.noise_dim: int = config.get("embedding_dim", 128)
        self.generator_dim: List[int] = config.get("generator_dim", [256, 256])
        self.discriminator_dim: List[int] = config.get("discriminator_dim", [256, 256])
        self.lr: float = config.get("lr", 2e-4)
        self.beta1: float = config.get("beta1", 0.5)
        self.beta2: float = config.get("beta2", 0.9)
        self.gp_lambda: float = config.get("gradient_penalty", 10.0)
        self.epochs: int = config.get("epochs", 300)
        self.batch_size: int = config.get("batch_size", 500)
        self.n_gmm_components: int = config.get("n_gmm_components", 10)

        # Filled after fit()
        self.normalizer: Optional[ModeNormalizer] = None
        self.cat_encoders: Dict[str, LabelEncoder] = {}
        self.feature_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.cond_dim: int = 0
        self.output_dim: int = 0
        self.slices: List[Tuple[int, int]] = []
        self.G: Optional[Generator] = None
        self.D: Optional[Discriminator] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    # -----------------------------------------------------------------
    # Fitting
    # -----------------------------------------------------------------

    def fit(
        self,
        fraud_df: "pd.DataFrame",  # noqa: F821
        feature_cols: List[str],
        cat_cols: List[str],
    ) -> "CTGANFraud":
        import pandas as pd

        self.feature_cols = feature_cols
        self.cat_cols = [c for c in cat_cols if c in feature_cols]
        self.num_cols = [c for c in feature_cols if c not in self.cat_cols]

        X = fraud_df[feature_cols].values.astype(np.float32)

        # Index positions of continuous columns in feature_cols
        num_col_indices = [i for i, c in enumerate(feature_cols) if c in self.num_cols]
        cat_col_indices = [i for i, c in enumerate(feature_cols) if c in self.cat_cols]

        # Mode-specific normalisation
        logger.info("Fitting mode-specific normalizer …")
        self.normalizer = ModeNormalizer(n_components=self.n_gmm_components)
        self.normalizer.fit(X, num_col_indices)
        X_trans, self.slices = self.normalizer.transform(X)
        self.output_dim = X_trans.shape[1]

        # Conditional dimension = sum of category cardinalities (for log-freq sampling)
        self.cat_col_indices = cat_col_indices
        self._cat_categories: List[np.ndarray] = []
        self._cat_log_probs: List[np.ndarray] = []
        self.cond_dim = 0
        for i in cat_col_indices:
            vals = X[:, i].astype(int)
            cats = np.unique(vals)
            freq = np.bincount(vals, minlength=int(cats.max()) + 1)[cats]
            log_prob = np.log(freq + 1).astype(np.float32)
            log_prob /= log_prob.sum()
            self._cat_categories.append(cats)
            self._cat_log_probs.append(log_prob)
            self.cond_dim += len(cats)

        # Build networks
        self.G = Generator(
            noise_dim=self.noise_dim,
            cond_dim=self.cond_dim,
            output_dim=self.output_dim,
            hidden_dims=self.generator_dim,
        ).to(self.device)
        self.D = Discriminator(
            input_dim=self.output_dim,
            cond_dim=self.cond_dim,
            hidden_dims=self.discriminator_dim,
        ).to(self.device)

        opt_G = torch.optim.Adam(self.G.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))
        opt_D = torch.optim.Adam(self.D.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))

        X_tensor = torch.tensor(X_trans, dtype=torch.float32).to(self.device)
        n = len(X_tensor)

        logger.info(f"Training CTGAN for {self.epochs} epochs on {n} fraud samples …")
        for epoch in range(1, self.epochs + 1):
            # Shuffle
            perm = torch.randperm(n)
            X_tensor = X_tensor[perm]

            d_losses, g_losses = [], []
            for start in range(0, n, self.batch_size):
                real = X_tensor[start : start + self.batch_size]
                bs = len(real)
                if bs < 2:
                    continue

                cond = self._sample_cond(bs).to(self.device)

                # ---- Discriminator step ----
                z = torch.randn(bs, self.noise_dim, device=self.device)
                fake = self.G(z, cond).detach()
                gp = self._gradient_penalty(real, fake, cond)
                d_loss = -self.D(real, cond).mean() + self.D(fake, cond).mean() + self.gp_lambda * gp
                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()
                d_losses.append(d_loss.item())

                # ---- Generator step ----
                z = torch.randn(bs, self.noise_dim, device=self.device)
                cond2 = self._sample_cond(bs).to(self.device)
                fake2 = self.G(z, cond2)
                g_loss = -self.D(fake2, cond2).mean()
                opt_G.zero_grad()
                g_loss.backward()
                opt_G.step()
                g_losses.append(g_loss.item())

            if epoch % 50 == 0 or epoch == 1:
                logger.info(
                    f"  Epoch {epoch:3d}/{self.epochs} "
                    f"D_loss={np.mean(d_losses):.4f}  G_loss={np.mean(g_losses):.4f}"
                )

        return self

    # -----------------------------------------------------------------
    # Sampling
    # -----------------------------------------------------------------

    def sample(self, n_samples: int, reference_df: "pd.DataFrame") -> "pd.DataFrame":  # noqa: F821
        """
        Generate n_samples synthetic fraud transactions as a DataFrame.
        Non-feature meta columns (card_key, TransactionDT, isFraud) are
        synthesised heuristically so that sequences can be reconstructed.
        """
        import pandas as pd

        assert self.G is not None, "Must call fit() first."
        self.G.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.noise_dim, device=self.device)
            cond = self._sample_cond(n_samples).to(self.device)
            fake_trans = self.G(z, cond).cpu().numpy()

        # Inverse transform
        fake_orig = self.normalizer.inverse_transform(fake_trans, self.slices)

        # Build DataFrame
        synth_df = pd.DataFrame(fake_orig, columns=self.feature_cols)

        # Round / clip categorical columns
        for i in self.cat_col_indices:
            col = self.feature_cols[i]
            synth_df[col] = synth_df[col].round().clip(0).astype(int)

        # Assign meta columns: sample card_keys & timestamps from real fraud
        fraud_ref = reference_df[reference_df["isFraud"] == 1].reset_index(drop=True)
        sample_rows = fraud_ref.sample(n=n_samples, replace=True).reset_index(drop=True)

        synth_df["card_key"] = sample_rows["card_key"].values
        # Perturb timestamps slightly so ordering is preserved
        synth_df["TransactionDT"] = (
            sample_rows["TransactionDT"].values
            + np.random.randint(-86400, 86400, size=n_samples)
        )
        synth_df["isFraud"] = 1

        self.G.train()
        return synth_df

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _sample_cond(self, batch_size: int) -> torch.Tensor:
        """Sample conditional vectors using log-frequency weighting (Eq. 26)."""
        if self.cond_dim == 0:
            return torch.zeros(batch_size, 0)  # truly empty — no categorical columns

        cond = np.zeros((batch_size, self.cond_dim), dtype=np.float32)
        cursor = 0
        for cats, log_p in zip(self._cat_categories, self._cat_log_probs):
            chosen = np.random.choice(len(cats), size=batch_size, p=log_p)
            for b, c in enumerate(chosen):
                cond[b, cursor + c] = 1.0
            cursor += len(cats)
        return torch.tensor(cond)

    def _gradient_penalty(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """WGAN-GP gradient penalty (Eq. 31)."""
        bs = real.size(0)
        eps = torch.rand(bs, 1, device=self.device)
        x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
        d_hat = self.D(x_hat, cond)
        grads = torch.autograd.grad(
            outputs=d_hat,
            inputs=x_hat,
            grad_outputs=torch.ones_like(d_hat),
            create_graph=True,
            retain_graph=True,
        )[0]
        gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
        return gp

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    def save(self, path: str) -> None:
        import pickle
        state = {
            "cfg": self.cfg,
            "normalizer": self.normalizer,
            "feature_cols": self.feature_cols,
            "cat_cols": self.cat_cols,
            "slices": self.slices,
            "cond_dim": self.cond_dim,
            "output_dim": self.output_dim,
            "cat_col_indices": self.cat_col_indices,
            "_cat_categories": self._cat_categories,
            "_cat_log_probs": self._cat_log_probs,
            "G_state": self.G.state_dict() if self.G else None,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"CTGAN saved to {path}")

    @classmethod
    def load(cls, path: str) -> "CTGANFraud":
        import pickle
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls(state["cfg"])
        obj.normalizer = state["normalizer"]
        obj.feature_cols = state["feature_cols"]
        obj.cat_cols = state["cat_cols"]
        obj.slices = state["slices"]
        obj.cond_dim = state["cond_dim"]
        obj.output_dim = state["output_dim"]
        obj.cat_col_indices = state["cat_col_indices"]
        obj._cat_categories = state["_cat_categories"]
        obj._cat_log_probs = state["_cat_log_probs"]
        if state["G_state"] is not None:
            obj.G = Generator(
                noise_dim=obj.noise_dim,
                cond_dim=obj.cond_dim,
                output_dim=obj.output_dim,
                hidden_dims=obj.generator_dim,
            ).to(obj.device)
            obj.G.load_state_dict(state["G_state"])
            obj.G.eval()
        return obj
