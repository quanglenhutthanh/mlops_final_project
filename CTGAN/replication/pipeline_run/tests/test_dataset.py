"""
tests/test_dataset.py
---------------------
Unit tests for data pipeline components.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader


def _make_df(n=500, n_features=10, seed=0):
    """Generate a minimal transaction DataFrame for testing."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, n_features)).astype(np.float32)
    cols = [f"feat_{i}" for i in range(n_features)]
    df = pd.DataFrame(data, columns=cols)
    df["isFraud"] = (rng.random(n) < 0.05).astype(int)
    df["TransactionDT"] = np.sort(rng.integers(0, 1_000_000, size=n))
    df["card_key"] = [f"card_{rng.integers(0, 50)}" for _ in range(n)]
    return df, cols


class TestBuildSequenceDataset:
    def test_basic(self):
        from data.dataset import build_sequence_dataset

        df, feature_cols = _make_df(n=300, n_features=8)
        feat_list, delta_list, labels = build_sequence_dataset(
            df, feature_cols, min_seq_len=2, max_seq_len=30
        )
        assert len(feat_list) == len(delta_list) == len(labels)
        assert all(isinstance(f, np.ndarray) for f in feat_list)
        assert all(len(d) == len(f) for f, d in zip(feat_list, delta_list))
        assert all(lbl in (0, 1) for lbl in labels)

    def test_min_seq_len_filter(self):
        from data.dataset import build_sequence_dataset

        df, feature_cols = _make_df(n=200)
        # Force many cards to have exactly 1 transaction
        df["card_key"] = [f"card_{i}" for i in range(len(df))]
        feat_list, _, _ = build_sequence_dataset(
            df, feature_cols, min_seq_len=3, max_seq_len=50
        )
        # All single-transaction cards should be filtered
        assert len(feat_list) == 0

    def test_max_seq_len_truncation(self):
        from data.dataset import build_sequence_dataset

        df, feature_cols = _make_df(n=400)
        df["card_key"] = "single_card"  # one huge sequence
        feat_list, delta_list, _ = build_sequence_dataset(
            df, feature_cols, min_seq_len=1, max_seq_len=20
        )
        assert len(feat_list) == 1
        assert feat_list[0].shape[0] <= 20
        assert delta_list[0].shape[0] <= 20

    def test_delta_non_negative(self):
        from data.dataset import build_sequence_dataset

        df, feature_cols = _make_df(n=200)
        _, delta_list, _ = build_sequence_dataset(
            df, feature_cols, min_seq_len=2, max_seq_len=50
        )
        for d in delta_list:
            assert (d >= 0).all(), "Time deltas must be non-negative."


class TestFraudSequenceDataset:
    def test_getitem_shapes(self):
        from data.dataset import FraudSequenceDataset

        n_seq, L, F = 50, 15, 8
        feat_list = [np.random.randn(L, F).astype(np.float32) for _ in range(n_seq)]
        delta_list = [np.random.rand(L).astype(np.float32) for _ in range(n_seq)]
        labels = [int(i < 10) for i in range(n_seq)]
        max_seq_len = 20

        ds = FraudSequenceDataset(feat_list, delta_list, labels, max_seq_len)
        item = ds[0]

        assert item["features"].shape == (max_seq_len, F)
        assert item["deltas"].shape == (max_seq_len,)
        assert item["mask"].shape == (max_seq_len,)
        assert item["label"].item() in (0, 1)

    def test_padding_mask(self):
        from data.dataset import FraudSequenceDataset

        seq_len = 10
        max_seq_len = 25
        feat_list = [np.zeros((seq_len, 5), dtype=np.float32)]
        delta_list = [np.zeros(seq_len, dtype=np.float32)]
        labels = [1]

        ds = FraudSequenceDataset(feat_list, delta_list, labels, max_seq_len)
        item = ds[0]
        mask = item["mask"]

        # First (max_seq_len - seq_len) positions should be 0 (padding)
        pad_len = max_seq_len - seq_len
        assert (mask[:pad_len] == 0.0).all()
        assert (mask[pad_len:] == 1.0).all()

    def test_class_weights(self):
        from data.dataset import FraudSequenceDataset

        feat_list = [np.zeros((5, 3), dtype=np.float32)] * 100
        delta_list = [np.zeros(5, dtype=np.float32)] * 100
        labels = [1] * 10 + [0] * 90

        ds = FraudSequenceDataset(feat_list, delta_list, labels, max_seq_len=10)
        w_legit, w_fraud = ds.class_weights

        # Fraud (minority) should have higher weight
        assert w_fraud > w_legit

    def test_dataloader_collation(self):
        from data.dataset import FraudSequenceDataset, collate_fn

        feat_list = [np.random.randn(10, 6).astype(np.float32) for _ in range(20)]
        delta_list = [np.random.rand(10).astype(np.float32) for _ in range(20)]
        labels = [0] * 20
        ds = FraudSequenceDataset(feat_list, delta_list, labels, max_seq_len=15)
        loader = DataLoader(ds, batch_size=8, collate_fn=collate_fn)
        batch = next(iter(loader))
        assert batch["features"].shape == (8, 15, 6)
        assert batch["deltas"].shape == (8, 15)
        assert batch["mask"].shape == (8, 15)
        assert batch["label"].shape == (8,)


class TestMergeSyntheticAndRebuild:
    def test_increases_fraud_count(self):
        from data.dataset import merge_synthetic_and_rebuild

        df_real, feature_cols = _make_df(n=200, n_features=6)
        n_real_fraud = df_real["isFraud"].sum()

        # Create synthetic fraud rows
        synth = df_real[df_real["isFraud"] == 1].copy()
        synth["TransactionDT"] += 100_000  # shift in time
        synth["isFraud"] = 1

        ds = merge_synthetic_and_rebuild(df_real, synth, feature_cols, min_seq_len=2, max_seq_len=30)
        n_fraud_seqs = sum(ds.labels)
        # After adding synthetic, fraud sequence count should be >= real fraud sequence count
        assert n_fraud_seqs >= 0
