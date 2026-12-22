"""FraudModel: one serialisable object from raw transaction to decision.

Pipeline:  raw columns -> FeatureBuilder -> LightGBM -> probability -> decision
IsolationForest and Autoencoder are kept as unsupervised baselines for comparison only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from fraud.features.builder import FeatureBuilder
from fraud.models.anomaly import AnomalyScorer

MODES = ("gbm", "iforest", "autoencoder")


@dataclass
class FraudModel:
    builder: FeatureBuilder
    gbm: LGBMClassifier
    anomaly: AnomalyScorer
    mode: str = "gbm"                     # which candidate is served
    review_threshold: float = 0.5
    block_threshold: float = 0.9
    version: str = "dev"
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------ scoring
    def candidate_scores(self, raw: pd.DataFrame) -> dict[str, np.ndarray]:
        """Scores of every candidate model, keyed by MODES."""
        X = self.builder.transform(raw)
        anomaly = self.anomaly.score(X)
        return {"gbm": self.gbm.predict_proba(X)[:, 1], "iforest": anomaly["iforest_score"],
                "autoencoder": anomaly["ae_error"]}

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        if self.mode != "gbm":
            raise ValueError(f"mode {self.mode!r} does not produce probabilities")
        return self.gbm.predict_proba(self.builder.transform(raw))[:, 1]

    def decide(self, proba: np.ndarray) -> np.ndarray:
        return np.where(proba >= self.block_threshold, "BLOCK",
                        np.where(proba >= self.review_threshold, "REVIEW", "APPROVE"))

    # ------------------------------------------------------------ explainability
    def explain(self, raw: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
        """Per-row TreeSHAP contributions of the LightGBM component (log-odds units)."""
        X = self.builder.transform(raw)
        contrib = self.gbm.booster_.predict(X, pred_contrib=True)[:, :-1]
        names = self.builder.feature_names_
        result = []
        for row, values in zip(contrib, X.to_numpy(), strict=True):
            order = np.argsort(-np.abs(row))[:top_k]
            result.append([
                {"feature": names[i], "value": None if np.isnan(values[i]) else float(values[i]),
                 "contribution": float(row[i])}
                for i in order
            ])
        return result

    def shap_values(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = self.builder.transform(raw)
        contrib = self.gbm.booster_.predict(X, pred_contrib=True)[:, :-1]
        return pd.DataFrame(contrib, columns=self.builder.feature_names_, index=raw.index)
