"""
utils/losses.py
---------------
Loss functions used in the paper.

  - Weighted BCE (Eq. 32): class weights inversely proportional to frequencies.
  - WGAN-GP discriminator / generator losses (Eq. 29–31).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    w_fraud: float,
    w_legit: float,
) -> torch.Tensor:
    """
    Binary cross-entropy with per-class weights (Eq. 32):

        L_cls = -1/N Σ [w_fraud · y log ŷ + w_legit · (1-y) log(1-ŷ)]

    Parameters
    ----------
    logits : (N,) — raw model outputs (before sigmoid)
    labels : (N,) — 0 / 1
    w_fraud, w_legit : class weights (inverse frequency)
    """
    probs = torch.sigmoid(logits)
    loss = -(
        w_fraud * labels * torch.log(probs + 1e-8)
        + w_legit * (1 - labels) * torch.log(1 - probs + 1e-8)
    )
    return loss.mean()


def wgan_discriminator_loss(
    d_real: torch.Tensor,
    d_fake: torch.Tensor,
    gradient_penalty: torch.Tensor,
    gp_lambda: float = 10.0,
) -> torch.Tensor:
    """WGAN-GP discriminator loss (Eq. 8 + 31)."""
    return -d_real.mean() + d_fake.mean() + gp_lambda * gradient_penalty


def wgan_generator_loss(d_fake: torch.Tensor) -> torch.Tensor:
    """WGAN-GP generator loss (Eq. 30)."""
    return -d_fake.mean()
