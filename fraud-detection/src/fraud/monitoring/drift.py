"""Concept/data drift detection with the Population Stability Index (PSI).

Rule of thumb: PSI < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift.
A reference profile is stored at training time; the API compares a rolling
window of live traffic against it.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_profile(values: pd.Series, bins: int = 10) -> dict:
    v = pd.to_numeric(values, errors="coerce")
    edges = np.unique(np.quantile(v.dropna(), np.linspace(0, 1, bins + 1))[1:-1])
    return {"type": "numeric", "edges": edges.tolist(), "expected": _numeric_props(v, edges).tolist()}


def _numeric_props(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    """Share per bin; the last slot counts missing values (missingness drift matters too)."""
    v = pd.to_numeric(pd.Series(values), errors="coerce")
    counts = np.bincount(np.searchsorted(edges, v.dropna().to_numpy(), side="right"), minlength=len(edges) + 1)
    counts = np.append(counts, v.isna().sum())
    return counts / max(len(v), 1)


def categorical_profile(values: pd.Series) -> dict:
    props = values.astype("object").where(values.notna(), "__missing__").astype(str).value_counts(normalize=True)
    return {"type": "categorical", "categories": props.index.tolist(), "expected": props.to_numpy().tolist()}


def _categorical_props(values, categories: list[str]) -> np.ndarray:
    s = pd.Series(values, dtype="object")
    s = s.where(s.notna(), "__missing__").astype(str)
    counts = s.value_counts()
    known = np.array([counts.get(c, 0) for c in categories], dtype=float)
    other = len(s) - known.sum()  # unseen categories
    return np.append(known, other) / max(len(s), 1)


def profile_psi(profile: dict, values) -> float:
    if profile["type"] == "numeric":
        return psi(profile["expected"], _numeric_props(values, np.asarray(profile["edges"])))
    expected = np.append(profile["expected"], 0.0)
    return psi(expected, _categorical_props(values, profile["categories"]))


def build_reference(raw: pd.DataFrame, scores: np.ndarray, numeric: list[str], categorical: list[str]) -> dict:
    ref = {"score": numeric_profile(pd.Series(scores))}
    for col in numeric:
        if col in raw.columns and raw[col].notna().any():
            ref[col] = numeric_profile(raw[col])
    for col in categorical:
        if col in raw.columns:
            ref[col] = categorical_profile(raw[col])
    return ref


class DriftMonitor:
    """Rolling window of live observations compared with the training reference."""

    def __init__(self, reference: dict, window: int = 1000, min_samples: int = 200, update_every: int = 100):
        self.reference = reference
        self.min_samples = min_samples
        self.update_every = update_every
        self._buffers: dict[str, deque] = {name: deque(maxlen=window) for name in reference}
        self._since_update = 0
        self.latest: dict[str, float] = {}

    def observe(self, record: dict, score: float) -> dict[str, float] | None:
        """Add one observation; returns fresh PSI values when a recomputation happened."""
        for name, buf in self._buffers.items():
            buf.append(score if name == "score" else record.get(name))
        self._since_update += 1
        if self._since_update >= self.update_every and len(self._buffers["score"]) >= self.min_samples:
            self._since_update = 0
            self.latest = {name: profile_psi(self.reference[name], list(buf)) for name, buf in self._buffers.items()}
            return self.latest
        return None
