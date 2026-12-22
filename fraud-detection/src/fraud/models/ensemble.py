"""FraudModel: one serialisable object from raw transaction to decision.

Pipeline:  raw columns -> FeatureBuilder -> winning supervised model -> probability -> decision
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud.features.builder import FeatureBuilder

SUPERVISED = ("lr", "random_forest", "lightgbm", "mlp", "gru")  # candidates
# The API image has no PyTorch, and the GRU would also need a store of past transactions.
SERVABLE = ("lr", "random_forest", "lightgbm")


@dataclass
class FraudModel:
    builder: FeatureBuilder
    estimator: object                     # the winner: predict_proba(X), explainable, info
    mode: str                             # its name, one of SUPERVISED
    review_threshold: float = 0.5
    block_threshold: float = 0.9
    version: str = "dev"
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(self.builder.transform(raw))

    def decide(self, proba: np.ndarray) -> np.ndarray:
        return np.where(proba >= self.block_threshold, "BLOCK",
                        np.where(proba >= self.review_threshold, "REVIEW", "APPROVE"))

    # ------------------------------------------------------------ explainability
    @property
    def explainable(self) -> bool:
        return self.estimator.explainable

    def shap_values(self, raw: pd.DataFrame) -> pd.DataFrame:
        """TreeSHAP contributions in log-odds units; only available when LightGBM won."""
        return self._contributions(self.builder.transform(raw))

    def _contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.explainable:
            raise NotImplementedError(f"explanations need a LightGBM model, the served model is {self.mode!r}")
        return pd.DataFrame(self.estimator.contributions(X), columns=X.columns, index=X.index)

    def explain(self, raw: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
        """The top_k contributions of each row, largest magnitude first."""
        X = self.builder.transform(raw)
        contrib = self._contributions(X)
        result = []
        for row, values in zip(contrib.to_numpy(), X.to_numpy(), strict=True):
            order = np.argsort(-np.abs(row))[:top_k]
            result.append([
                {"feature": X.columns[i], "value": None if np.isnan(values[i]) else float(values[i]),
                 "contribution": float(row[i])}
                for i in order
            ])
        return result
