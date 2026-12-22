"""FraudModel: one serialisable object from raw transaction to decision.

Pipeline:  raw columns -> FeatureBuilder -> [LightGBM, IsolationForest, Autoencoder]
           -> logistic-regression meta-learner (stacking) -> probability -> decision
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.features.builder import FeatureBuilder
from fraud.models.anomaly import AnomalyScorer

MODES = ("ensemble", "gbm", "iforest", "autoencoder")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class FraudModel:
    builder: FeatureBuilder
    gbm: LGBMClassifier
    anomaly: AnomalyScorer
    meta: object | None = None            # stacking meta-learner
    mode: str = "gbm"                     # which candidate is served
    review_threshold: float = 0.5
    block_threshold: float = 0.9
    version: str = "dev"
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------ scoring
    def component_scores(self, raw: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self.builder.transform(raw)
        scores = {"gbm": self.gbm.predict_proba(X)[:, 1], **self.anomaly.score(X)}
        if self.meta is not None:
            scores["ensemble"] = self.meta.predict_proba(self._meta_matrix(scores))[:, 1]
        return scores

    @staticmethod
    def _meta_matrix(scores: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([_logit(scores["gbm"]), scores["iforest_score"], np.log1p(scores["ae_error"])])

    def fit_meta(self, raw: pd.DataFrame, y: np.ndarray) -> FraudModel:
        scores = self.component_scores(raw)
        self.meta = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        self.meta.fit(self._meta_matrix(scores), y)
        return self

    def candidate_scores(self, raw: pd.DataFrame) -> dict[str, np.ndarray]:
        """Scores of every candidate model, keyed by MODES."""
        s = self.component_scores(raw)
        out = {"gbm": s["gbm"], "iforest": s["iforest_score"], "autoencoder": s["ae_error"]}
        if "ensemble" in s:
            out["ensemble"] = s["ensemble"]
        return out

    def predict_proba(self, raw: pd.DataFrame) -> np.ndarray:
        if self.mode == "gbm":  # fast path: skip the unsupervised detectors
            return self.gbm.predict_proba(self.builder.transform(raw))[:, 1]
        if self.mode != "ensemble":
            raise ValueError(f"mode {self.mode!r} does not produce probabilities")
        return self.component_scores(raw)["ensemble"]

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
