"""Unsupervised detectors trained on legitimate transactions only.

* IsolationForest  -> anomaly score (higher = more unusual)
* Autoencoder      -> reconstruction error (higher = more unusual)

The autoencoder is a bottleneck MLP (scikit-learn MLPRegressor trained to reproduce
its own input). It is deliberately not a PyTorch model: the serving image stays
small and CPU inference stays in the low-millisecond range.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


class AnomalyScorer:
    def __init__(self, iforest_params: dict | None = None, hidden_layers: tuple[int, ...] = (32, 8, 32),
                 ae_max_iter: int = 30, max_rows: int = 100_000, seed: int = 42):
        self.iforest_params = iforest_params or {}
        self.hidden_layers = tuple(hidden_layers)
        self.ae_max_iter = ae_max_iter
        self.max_rows = max_rows
        self.seed = seed
        self.prep_: Pipeline | None = None
        self.iforest_: IsolationForest | None = None
        self.autoencoder_: MLPRegressor | None = None

    def _prepare(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.prep_.transform(X.replace([np.inf, -np.inf], np.nan))
        return np.clip(Z, -10, 10)  # heavy tails would dominate the reconstruction loss

    def fit(self, X_legit: pd.DataFrame) -> AnomalyScorer:
        if len(X_legit) > self.max_rows:
            X_legit = X_legit.sample(self.max_rows, random_state=self.seed)
        X_legit = X_legit.replace([np.inf, -np.inf], np.nan)
        self.prep_ = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        self.prep_.fit(X_legit)
        Z = self._prepare(X_legit)
        self.iforest_ = IsolationForest(random_state=self.seed, n_jobs=-1, **self.iforest_params).fit(Z)
        self.iforest_.n_jobs = 1  # per-request scoring: process spawning would dominate latency
        self.autoencoder_ = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers, activation="relu", max_iter=self.ae_max_iter,
            early_stopping=True, n_iter_no_change=5, random_state=self.seed,
        ).fit(Z, Z)
        return self

    def score(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        Z = self._prepare(X)
        recon = self.autoencoder_.predict(Z)
        return {
            "iforest_score": -self.iforest_.score_samples(Z),
            "ae_error": np.mean((Z - recon) ** 2, axis=1),
        }
