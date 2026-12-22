"""Supervised candidates that need no deep-learning library: logistic regression, random forest, LightGBM.

Every candidate implements `fit_score(table) -> {"val": ..., "test": ...}` (train, then score both held-out
windows) and `predict_proba(X)` (fraud probability for rows of the feature matrix).
No class weighting and no resampling anywhere: decisions come from thresholds, not from distorted scores.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from fraud.constants import CATEGORICAL_FEATURES, NUMERIC_CODE_FEATURES
from fraud.models.preprocess import NumericBlock

MAX_ONEHOT_VALUES = 30


@dataclass
class ModelTable:
    """Feature matrix of the whole period, sorted by time, with the position of each split."""

    X: pd.DataFrame
    y: np.ndarray
    dt: np.ndarray
    uid: np.ndarray
    splits: dict[str, slice] = field(default_factory=dict)

    def features(self, split: str) -> pd.DataFrame:
        return self.X.iloc[self.splits[split]]

    def target(self, split: str) -> np.ndarray:
        return self.y[self.splits[split]]


class _Candidate:
    explainable = False

    def __init__(self, params: dict, seed: int):
        self.params = dict(params)
        self.seed = seed
        self.info: dict = {"device": "cpu"}

    def fit_score(self, table: ModelTable) -> dict[str, np.ndarray]:
        self._fit(table)
        return {split: self.predict_proba(table.features(split)) for split in ("val", "test")}


class LinearInputs:
    """Inputs of the logistic regression: one-hot for categories with few values, the number of training
    occurrences for the others, NumericBlock for the numbers."""

    def fit(self, X: pd.DataFrame) -> LinearInputs:
        categorical = [c for c in [*CATEGORICAL_FEATURES, *NUMERIC_CODE_FEATURES] if c in X.columns]
        self.numeric_ = [c for c in X.columns if c not in set(categorical)]
        self.onehot_, self.counts_ = {}, {}
        for c in categorical:
            values = np.sort(X[c].fillna(-1).unique())  # -1 = missing; all codes are >= 0
            if len(values) <= MAX_ONEHOT_VALUES:
                self.onehot_[c] = values
            else:
                self.counts_[c] = X[c].dropna().value_counts()
        self.block_ = NumericBlock().fit(self._dense(X))
        return self

    def _dense(self, X: pd.DataFrame) -> pd.DataFrame:
        counts = {f"{c}_count": X[c].map(n).fillna(0).where(X[c].notna()).astype("float32")
                  for c, n in self.counts_.items()}
        return pd.concat([X[self.numeric_], pd.DataFrame(counts, index=X.index)], axis=1)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        onehot = [X[c].fillna(-1).to_numpy()[:, None] == v[None, :] for c, v in self.onehot_.items()]
        return np.hstack([self.block_.transform(self._dense(X)), *onehot]).astype("float32")


class LogisticModel(_Candidate):
    def _fit(self, table: ModelTable) -> None:
        self.inputs_ = LinearInputs().fit(table.features("train"))
        Z = self.inputs_.transform(table.features("train"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.model_ = LogisticRegression(**self.params).fit(Z, table.target("train"))
        self.info |= {"inputs": Z.shape[1], "iterations": int(np.max(self.model_.n_iter_)),
                      "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught)}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.inputs_.transform(X))[:, 1]


class RandomForestModel(_Candidate):
    """Fixed configuration, not tuned. Missing values are replaced by the training median."""

    def _fit(self, table: ModelTable) -> None:
        Z = table.features("train").to_numpy(dtype="float32", copy=True)
        self.median_ = np.zeros(Z.shape[1], dtype="float32")
        for j in range(Z.shape[1]):
            if not np.isnan(Z[:, j]).all():
                self.median_[j] = np.nanmedian(Z[:, j])
        self._impute(Z)
        self.model_ = RandomForestClassifier(**self.params, n_jobs=-1, random_state=self.seed)
        self.model_.fit(Z, table.target("train"))
        self.info |= {"trees": len(self.model_.estimators_)}

    def _impute(self, Z: np.ndarray) -> np.ndarray:
        rows, cols = np.nonzero(np.isnan(Z))
        Z[rows, cols] = self.median_[cols]
        return Z

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.model_.n_jobs = -1 if len(X) > 10_000 else 1  # thread start-up would dominate single requests
        return self.model_.predict_proba(self._impute(X.to_numpy(dtype="float32", copy=True)))[:, 1]


class LightGBMModel(_Candidate):
    explainable = True

    def _fit(self, table: ModelTable) -> None:
        params = dict(self.params)
        stop_rounds = params.pop("early_stopping_rounds")
        # metric in the constructor (not eval_metric): the default logloss would also trigger early stopping.
        self.model_ = LGBMClassifier(**params, metric="average_precision", random_state=self.seed, verbose=-1)
        self.model_.fit(table.features("train"), table.target("train"),
                        eval_X=table.features("val"), eval_y=table.target("val"),
                        callbacks=[early_stopping(stop_rounds, verbose=False), log_evaluation(0)])
        self.info |= {"trees": int(self.model_.best_iteration_ or params["n_estimators"])}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)[:, 1]

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """TreeSHAP values in log-odds, one column per feature (the expected value is dropped)."""
        return self.model_.booster_.predict(X, pred_contrib=True)[:, :-1]
