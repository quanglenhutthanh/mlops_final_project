"""
models/transformer.py
---------------------
Time-Aware Transformer (TAT) encoder for credit card fraud detection.

Implements exactly the architecture described in Section 4.2:

  - Temporal Feature Embedding (Eq. 9–14):
      h_i^(0) = f_i + e_{Δt_i} + p_i
      where f_i = linear projection of feature vector,
            e_{Δt_i} = temporal embedding via log-bins (Eq. 10–11),
            p_i = sinusoidal positional encoding (Eq. 12–13).

  - Time-Aware Multi-Head Self-Attention (Eq. 15–18):
      Adds a temporal bias matrix B with b_{ij} = w_b^T tanh(W_b φ(|t_i - t_j|))
      to the scaled dot-product attention logits.

  - Pre-LN Transformer encoder stack (Eq. 19).

  - Weighted sequence-level pooling (Eq. 20–21) with recency emphasis.

  - MLP classification head (Eq. 22).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------
# Temporal feature encoding  (Section 4.2.1)
# ---------------------------------------------------------------

class TemporalBinEmbedding(nn.Module):
    """
    Encodes a time-interval Δt (seconds) using log-frequency bins + log(1+Δt).

    φ(Δt) = [𝟙_{b1}(Δt), …, 𝟙_{bm}(Δt), log(1 + Δt)]   (Eq. 11)
    e_{Δt} = W_t φ(Δt) + b_t                                (Eq. 10)

    Default bins (paper, Section 5.1.4):
      1h, 6h, 1d, 3d, 1w, 2w, 1mo, 3mo, 6mo, 1yr
    """

    DEFAULT_BINS = [
        3_600,       # 1 hour
        21_600,      # 6 hours
        86_400,      # 1 day
        259_200,     # 3 days
        604_800,     # 1 week
        1_209_600,   # 2 weeks
        2_592_000,   # 1 month
        7_776_000,   # 3 months
        15_552_000,  # 6 months
        31_536_000,  # 1 year
    ]

    def __init__(self, d_model: int, bins: Optional[list] = None) -> None:
        super().__init__()
        self.bins = torch.tensor(
            bins if bins is not None else self.DEFAULT_BINS,
            dtype=torch.float32,
        )
        n_bins = len(self.bins)
        # φ dimension = n_bins (indicator) + 1 (log term)
        self.phi_dim = n_bins + 1
        self.proj = nn.Linear(self.phi_dim, d_model)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        delta : (B, L) — time intervals in seconds (float)

        Returns
        -------
        (B, L, d_model)
        """
        bins = self.bins.to(delta.device)            # (m,)
        # Indicator functions: delta > bin_boundary → 1.0
        indicators = (delta.unsqueeze(-1) > bins).float()  # (B, L, m)
        log_term = torch.log1p(delta).unsqueeze(-1)          # (B, L, 1)
        phi = torch.cat([indicators, log_term], dim=-1)      # (B, L, m+1)
        return self.proj(phi)                                 # (B, L, d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal PE from Vaswani et al. (Eq. 12–13)."""

    def __init__(self, d_model: int, max_len: int = 1000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model) — returns x + positional encoding."""
        return x + self.pe[:, : x.size(1)]


# ---------------------------------------------------------------
# Temporal bias for attention  (Section 4.2.2, Eq. 16)
# ---------------------------------------------------------------

class TemporalBias(nn.Module):
    """
    Computes b_{ij} = w_b^T tanh(W_b φ(|t_i - t_j|))

    where φ is the same log-bin encoding used for Δt embeddings.
    """

    def __init__(self, bins: Optional[list] = None) -> None:
        super().__init__()
        _bins = bins if bins is not None else TemporalBinEmbedding.DEFAULT_BINS
        self.phi_dim = len(_bins) + 1
        self.register_buffer(
            "bins", torch.tensor(_bins, dtype=torch.float32)
        )
        self.W_b = nn.Linear(self.phi_dim, 64)
        self.w_b = nn.Linear(64, 1, bias=False)

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        times : (B, L) — absolute timestamps in seconds

        Returns
        -------
        B : (B, L, L) — temporal bias matrix
        """
        # |t_i - t_j|  for all pairs
        t_i = times.unsqueeze(2)   # (B, L, 1)
        t_j = times.unsqueeze(1)   # (B, 1, L)
        diff = torch.abs(t_i - t_j)  # (B, L, L)

        bins = self.bins.to(times.device)
        indicators = (diff.unsqueeze(-1) > bins).float()      # (B, L, L, m)
        log_term = torch.log1p(diff).unsqueeze(-1)             # (B, L, L, 1)
        phi = torch.cat([indicators, log_term], dim=-1)        # (B, L, L, phi_dim)

        bias = self.w_b(torch.tanh(self.W_b(phi))).squeeze(-1)  # (B, L, L)
        return bias


# ---------------------------------------------------------------
# Time-Aware Multi-Head Self-Attention  (Section 4.2.2, Eq. 15–18)
# ---------------------------------------------------------------

class TimeAwareMultiHeadAttention(nn.Module):
    """
    Standard MHA augmented with an additive temporal bias B (Eq. 17).

    Attention_h(Q, K, V, B) = softmax( Q_h K_h^T / √d_k + B ) V_h
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_model = d_model

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        H: torch.Tensor,
        B: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        H    : (B_sz, L, d_model) — input representations
        B    : (B_sz, L, L)       — temporal bias matrix
        mask : (B_sz, L)          — 1 = real token, 0 = padding

        Returns
        -------
        (B_sz, L, d_model)
        """
        B_sz, L, _ = H.shape

        # Project to Q, K, V
        Q = self.W_q(H).view(B_sz, L, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, L, d_k)
        K = self.W_k(H).view(B_sz, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(H).view(B_sz, L, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product + temporal bias
        scale = math.sqrt(self.d_k)
        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (B, h, L, L)
        attn_logits = attn_logits + B.unsqueeze(1)                   # broadcast over heads

        # Padding mask: set logits to -inf for padding positions
        if mask is not None:
            key_mask = (mask == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            attn_logits = attn_logits.masked_fill(key_mask, float("-inf"))

        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        out = torch.matmul(attn_weights, V)  # (B, h, L, d_k)
        out = out.transpose(1, 2).contiguous().view(B_sz, L, self.d_model)
        return self.W_o(out)


# ---------------------------------------------------------------
# Transformer Encoder Layer  (Eq. 19)
# ---------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):
    """Pre-LN Transformer layer with time-aware attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = TimeAwareMultiHeadAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        H: torch.Tensor,
        B: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Pre-LN: norm before sublayer
        H = H + self.attn(self.ln1(H), B, mask)
        H = H + self.ffn(self.ln2(H))
        return H


# ---------------------------------------------------------------
# Sequence-Level Pooling  (Eq. 20–21)
# ---------------------------------------------------------------

class WeightedSequencePooling(nn.Module):
    """
    Computes α_i = softmax(w_a^T tanh(W_a h_i^(L)))
    then s = Σ_i α_i h_i^(L)
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.W_a = nn.Linear(d_model, 64)
        self.w_a = nn.Linear(64, 1, bias=False)

    def forward(
        self,
        H: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        H    : (B, L, d_model)
        mask : (B, L) — 1 = real
        Returns s : (B, d_model)
        """
        scores = self.w_a(torch.tanh(self.W_a(H))).squeeze(-1)  # (B, L)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)  # (B, L)
        # Handle all-padding rows (should not happen in practice)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        s = (alpha.unsqueeze(-1) * H).sum(dim=1)  # (B, d_model)
        return s


# ---------------------------------------------------------------
# Full Time-Aware Transformer  (Section 4.2)
# ---------------------------------------------------------------

class TimeAwareTransformer(nn.Module):
    """
    Time-Aware Transformer encoder for fraud detection.

    Parameters
    ----------
    n_features : int — dimensionality of raw transaction feature vectors
    d_model    : int — model dimension (paper: 256)
    n_heads    : int — attention heads (paper: 8)
    n_layers   : int — encoder layers (paper: 4)
    d_ff       : int — FFN inner dimension (paper: 1024)
    dropout    : float (paper: 0.1)
    max_seq_len: int — maximum sequence length (paper: 50)
    bins       : list[int] — temporal bin boundaries in seconds
    """

    def __init__(
        self,
        n_features: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 50,
        bins: Optional[list] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # --- Embedding components (Eq. 9–14) ---
        self.feature_proj = nn.Linear(n_features, d_model)   # f_i  (Eq. 9)
        self.temporal_emb = TemporalBinEmbedding(d_model, bins)  # e_{Δt}  (Eq. 10)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_seq_len + 10)
        self.input_dropout = nn.Dropout(dropout)

        # --- Temporal bias (Eq. 16) ---
        self.temporal_bias = TemporalBias(bins)

        # --- Encoder stack ---
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

        # --- Pooling + classifier (Eq. 20–22) ---
        self.pooling = WeightedSequencePooling(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        features: torch.Tensor,
        deltas: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        features : (B, L, F) — transaction feature vectors
        deltas   : (B, L)    — time intervals Δt_i (seconds)
        mask     : (B, L)    — 1 = real token, 0 = padding

        Returns
        -------
        logits : (B,) — raw scores (sigmoid → fraud probability)
        """
        # Reconstruct absolute timestamps from cumulative deltas for bias
        # (needed for b_{ij} = φ(|t_i - t_j|))
        times = torch.cumsum(deltas, dim=1)  # (B, L)

        # --- Input embedding (Eq. 14) ---
        f = self.feature_proj(features)          # (B, L, d_model)
        e_delta = self.temporal_emb(deltas)      # (B, L, d_model)
        H = self.input_dropout(self.pos_enc(f + e_delta))  # (B, L, d_model)

        # --- Temporal bias matrix (Eq. 16) ---
        B_bias = self.temporal_bias(times)       # (B, L, L)

        # --- Encoder layers (Eq. 19) ---
        for layer in self.layers:
            H = layer(H, B_bias, mask)
        H = self.norm(H)

        # --- Pooling (Eq. 20–21) ---
        s = self.pooling(H, mask)               # (B, d_model)

        # --- Classification (Eq. 22) ---
        logits = self.classifier(s).squeeze(-1)  # (B,)
        return logits

    def predict_proba(
        self,
        features: torch.Tensor,
        deltas: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Returns fraud probabilities in [0, 1]."""
        return torch.sigmoid(self.forward(features, deltas, mask))
