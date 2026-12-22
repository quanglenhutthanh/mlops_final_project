"""Dense numeric inputs for the models that cannot handle missing values or raw scales."""

from __future__ import annotations

import numpy as np
import pandas as pd

LOG_SKEWNESS = 3.0


class NumericBlock:
    """Clip to the 0.1-99.9% quantiles, log1p skewed non-negative columns, impute the median, standardise,
    and append missing-value flags (one per distinct missingness pattern). Fit on the training window."""

    def fit(self, X: pd.DataFrame) -> NumericBlock:
        self.columns_ = list(X.columns)
        A = X.to_numpy(dtype="float32", copy=True)
        missing = np.isnan(A)
        k = A.shape[1]
        self.low_, self.high_ = np.full(k, np.nan, "float32"), np.full(k, np.nan, "float32")
        self.median_, self.mean_, self.std_ = np.zeros(k), np.zeros(k), np.ones(k)
        for j in np.flatnonzero(~missing.all(axis=0)):
            self.low_[j], self.high_[j] = np.quantile(A[~missing[:, j], j].astype("float64"), [0.001, 0.999])
        np.clip(A, self.low_, self.high_, out=A)
        skew = np.nan_to_num(pd.DataFrame(A[:: max(1, len(A) // 100_000)]).skew().to_numpy())
        amounts = np.array([c.startswith("TransactionAmt") or c.endswith("_count") for c in self.columns_], bool)
        self.log_ = (self.low_ >= 0) & ((skew > LOG_SKEWNESS) | amounts)
        for j in range(k):
            col = A[:, j]
            if self.log_[j]:
                np.log1p(col, out=col)
            if not missing[:, j].all():
                self.median_[j] = np.nanmedian(col)
            col[missing[:, j]] = self.median_[j]
            self.mean_[j] = col.mean(dtype="float64")
            self.std_[j] = col.std(dtype="float64") or 1.0
        patterns: dict[bytes, int] = {}
        for j in np.flatnonzero(missing.any(axis=0)):
            patterns.setdefault(np.packbits(missing[:, j]).tobytes(), int(j))
        self.flags_ = list(patterns.values())
        return self

    @property
    def n_outputs(self) -> int:
        return len(self.columns_) + len(self.flags_)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        k = len(self.columns_)
        out = np.empty((len(X), self.n_outputs), dtype="float32")
        A = out[:, :k]
        A[:] = X[self.columns_].to_numpy(dtype="float32")
        missing = np.isnan(A)
        out[:, k:] = missing[:, self.flags_]
        np.clip(A, self.low_, self.high_, out=A)
        for j in range(k):
            col = A[:, j]
            if self.log_[j]:
                np.log1p(col, out=col)
            col[missing[:, j]] = self.median_[j]
            col -= self.mean_[j]
            col /= self.std_[j]
        return out
