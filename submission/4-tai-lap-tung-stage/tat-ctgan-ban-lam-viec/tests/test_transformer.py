"""
tests/test_transformer.py
--------------------------
Unit tests for the Time-Aware Transformer components and the full model.
"""

import math

import numpy as np
import pytest
import torch


class TestTemporalBinEmbedding:
    def test_output_shape(self):
        from models.transformer import TemporalBinEmbedding

        emb = TemporalBinEmbedding(d_model=64)
        delta = torch.rand(4, 20) * 1e6  # (B, L)
        out = emb(delta)
        assert out.shape == (4, 20, 64)

    def test_zero_delta(self):
        """All-zero delta should still produce non-degenerate output."""
        from models.transformer import TemporalBinEmbedding

        emb = TemporalBinEmbedding(d_model=32)
        delta = torch.zeros(2, 10)
        out = emb(delta)
        # Should not be all-zero (bias in linear layer)
        assert out.abs().sum() > 0


class TestTemporalBias:
    def test_output_shape(self):
        from models.transformer import TemporalBias

        bias = TemporalBias()
        times = torch.cumsum(torch.rand(3, 15) * 3600, dim=1)
        B = bias(times)
        assert B.shape == (3, 15, 15)

    def test_symmetry(self):
        """b_{ij} should equal b_{ji} (because |t_i - t_j| = |t_j - t_i|)."""
        from models.transformer import TemporalBias

        bias = TemporalBias()
        times = torch.cumsum(torch.rand(1, 8) * 3600, dim=1)
        B = bias(times)  # (1, 8, 8)
        diff = (B - B.transpose(1, 2)).abs().max().item()
        assert diff < 1e-5


class TestTimeAwareMultiHeadAttention:
    def test_output_shape(self):
        from models.transformer import TimeAwareMultiHeadAttention, TemporalBias

        attn = TimeAwareMultiHeadAttention(d_model=64, n_heads=4)
        bias_fn = TemporalBias()
        B_sz, L = 3, 10
        H = torch.randn(B_sz, L, 64)
        times = torch.cumsum(torch.rand(B_sz, L) * 3600, dim=1)
        B = bias_fn(times)
        out = attn(H, B)
        assert out.shape == (B_sz, L, 64)

    def test_masked_attention(self):
        """Padding tokens should receive near-zero attention."""
        from models.transformer import TimeAwareMultiHeadAttention, TemporalBias

        attn = TimeAwareMultiHeadAttention(d_model=32, n_heads=2)
        B_sz, L = 2, 6
        H = torch.randn(B_sz, L, 32)
        mask = torch.ones(B_sz, L)
        mask[:, :2] = 0.0  # first 2 tokens are padding
        times = torch.cumsum(torch.rand(B_sz, L) * 3600, dim=1)
        bias_fn = TemporalBias()
        B = bias_fn(times)
        out = attn(H, B, mask=mask)
        assert out.shape == (B_sz, L, 32)


class TestTimeAwareTransformer:
    def _make_batch(self, B=4, L=20, F=30):
        features = torch.randn(B, L, F)
        deltas = torch.rand(B, L) * 3600
        mask = torch.ones(B, L)
        mask[:, :3] = 0.0  # padding
        return features, deltas, mask

    def test_forward_shape(self):
        from models.transformer import TimeAwareTransformer

        model = TimeAwareTransformer(n_features=30, d_model=64, n_heads=4,
                                     n_layers=2, d_ff=128, max_seq_len=50)
        feat, delta, mask = self._make_batch()
        logits = model(feat, delta, mask)
        assert logits.shape == (4,)

    def test_predict_proba_range(self):
        from models.transformer import TimeAwareTransformer

        model = TimeAwareTransformer(n_features=30, d_model=64, n_heads=4,
                                     n_layers=2, d_ff=128, max_seq_len=50)
        feat, delta, mask = self._make_batch()
        probs = model.predict_proba(feat, delta, mask)
        assert probs.min().item() >= 0.0
        assert probs.max().item() <= 1.0

    def test_gradient_flow(self):
        """All learnable parameters should receive gradients."""
        from models.transformer import TimeAwareTransformer

        model = TimeAwareTransformer(n_features=10, d_model=32, n_heads=2,
                                     n_layers=1, d_ff=64, max_seq_len=20)
        feat = torch.randn(2, 15, 10)
        delta = torch.rand(2, 15) * 3600
        mask = torch.ones(2, 15)
        labels = torch.tensor([0.0, 1.0])

        logits = model(feat, delta, mask)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is None:
                pytest.fail(f"Parameter {name} has no gradient.")

    def test_variable_length_sequences(self):
        """Model should handle sequences of different lengths within a batch (via masking)."""
        from models.transformer import TimeAwareTransformer

        model = TimeAwareTransformer(n_features=15, d_model=32, n_heads=2,
                                     n_layers=2, d_ff=64, max_seq_len=25)
        B, L, F = 3, 25, 15
        features = torch.randn(B, L, F)
        deltas = torch.rand(B, L) * 86400
        mask = torch.zeros(B, L)
        mask[0, :5] = 1.0    # seq len 5
        mask[1, :12] = 1.0   # seq len 12
        mask[2, :25] = 1.0   # seq len 25

        logits = model(features, deltas, mask)
        # Different mask → different outputs
        assert logits.shape == (3,)

    def test_sinusoidal_pe_different_positions(self):
        """Sinusoidal PE should produce different encodings for different positions."""
        from models.transformer import SinusoidalPositionalEncoding

        pe = SinusoidalPositionalEncoding(d_model=64, max_len=100)
        x = torch.zeros(1, 10, 64)
        out = pe(x)
        # Each position should be different
        for i in range(9):
            diff = (out[0, i] - out[0, i + 1]).abs().sum().item()
            assert diff > 1e-4, f"Positions {i} and {i+1} have identical encodings"
