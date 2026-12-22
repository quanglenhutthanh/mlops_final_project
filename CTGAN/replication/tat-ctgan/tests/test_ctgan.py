"""
tests/test_ctgan.py
-------------------
Unit tests for the CTGANFraud model.
"""

import numpy as np
import pandas as pd
import pytest
import torch


def _make_fraud_df(n=200, n_features=20):
    """Synthetic fraud DataFrame for testing."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((n, n_features)).astype(np.float32)
    cols = [f"feat_{i}" for i in range(n_features)]
    df = pd.DataFrame(data, columns=cols)
    # Add a few categorical columns
    df["cat_a"] = rng.integers(0, 5, size=n)
    df["cat_b"] = rng.integers(0, 3, size=n)
    df["isFraud"] = 1
    df["card_key"] = [f"card_{i % 10}" for i in range(n)]
    df["TransactionDT"] = np.arange(n) * 3600  # hourly
    return df


class TestCTGANFraud:
    def test_fit_and_sample(self):
        from models.ctgan import CTGANFraud

        df = _make_fraud_df(n=150)
        feature_cols = [c for c in df.columns if c.startswith("feat_") or c.startswith("cat_")]
        cat_cols = ["cat_a", "cat_b"]

        cfg = {
            "embedding_dim": 32,
            "generator_dim": [64, 64],
            "discriminator_dim": [64, 64],
            "lr": 2e-4,
            "beta1": 0.5,
            "beta2": 0.9,
            "gradient_penalty": 10,
            "epochs": 5,          # fast test
            "batch_size": 64,
            "n_gmm_components": 3,
        }
        ctgan = CTGANFraud(cfg)
        ctgan.fit(df, feature_cols, cat_cols)

        synth = ctgan.sample(50, df)
        assert len(synth) == 50
        assert "isFraud" in synth.columns
        assert (synth["isFraud"] == 1).all()
        for col in feature_cols:
            assert col in synth.columns

    def test_conditional_sampling_shape(self):
        from models.ctgan import CTGANFraud

        df = _make_fraud_df(n=100)
        feature_cols = [f"feat_{i}" for i in range(10)]
        cat_cols = []

        cfg = {
            "embedding_dim": 16,
            "generator_dim": [32],
            "discriminator_dim": [32],
            "lr": 2e-4,
            "beta1": 0.5,
            "beta2": 0.9,
            "gradient_penalty": 10,
            "epochs": 3,
            "batch_size": 32,
            "n_gmm_components": 2,
        }
        ctgan = CTGANFraud(cfg)
        ctgan.fit(df, feature_cols, cat_cols)

        synth = ctgan.sample(20, df)
        assert synth.shape[0] == 20

    def test_mode_normalizer_invertible(self):
        from models.ctgan import ModeNormalizer

        rng = np.random.default_rng(42)
        X = rng.standard_normal((500, 5)).astype(np.float32)
        # bimodal column
        X[:, 0] = np.concatenate([
            rng.normal(-3, 0.5, 250),
            rng.normal(3, 0.5, 250),
        ]).astype(np.float32)

        norm = ModeNormalizer(n_components=5)
        norm.fit(X, continuous_cols=[0, 1, 2])
        X_trans, slices = norm.transform(X)
        X_rec = norm.inverse_transform(X_trans, slices)

        # Reconstruction should be close for non-categorical cols
        np.testing.assert_allclose(X[:, 3], X_rec[:, 3], atol=1e-4)
        np.testing.assert_allclose(X[:, 4], X_rec[:, 4], atol=1e-4)

    def test_gradient_penalty_runs(self):
        from models.ctgan import CTGANFraud, Generator, Discriminator
        import torch

        device = torch.device("cpu")
        g = Generator(noise_dim=16, cond_dim=0, output_dim=10, hidden_dims=[32])
        d = Discriminator(input_dim=10, cond_dim=0, hidden_dims=[32])
        real = torch.randn(8, 10)
        z = torch.randn(8, 16)
        cond = torch.zeros(8, 1)  # dummy cond

        cfg = {
            "embedding_dim": 16,
            "generator_dim": [32],
            "discriminator_dim": [32],
            "lr": 2e-4, "beta1": 0.5, "beta2": 0.9,
            "gradient_penalty": 10,
            "epochs": 1, "batch_size": 8, "n_gmm_components": 2,
        }
        ctgan = CTGANFraud(cfg)
        ctgan.G = g; ctgan.D = d; ctgan.device = device
        fake = g(z, cond)
        gp = ctgan._gradient_penalty(real, fake.detach(), cond)
        assert gp.item() >= 0.0
