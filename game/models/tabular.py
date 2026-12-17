"""Tabular imputation baselines used in the BirdSet experiment (Section 4.3)."""

from __future__ import annotations

import numpy as np

from .base import MatrixCompleter

__all__ = ["ColumnMean", "MissForest", "TabImpute"]


class ColumnMean(MatrixCompleter):
    """Fill every missing entry with the mean of its column's observed entries."""

    def fit(self, X, groups=None):
        X, mask, _ = self._check(X)
        self.W_ = self._initial_fill(X, mask, "colmean")
        self.n_iter_ = 0
        return self


class MissForest(MatrixCompleter):
    """MissForest (Stekhoven & Buhlmann, 2012): iterative imputation with random forests.

    Implemented with scikit-learn's ``IterativeImputer`` driving a
    ``RandomForestRegressor``: columns are visited from the least to the most
    missing and each is regressed on all the others until the imputations
    stabilise.

    Parameters
    ----------
    n_estimators : int
        Trees per forest.
    max_iter : int
        Maximum number of imputation rounds.
    max_features : int, float or str
        Features considered at each split.
    """

    def __init__(self, n_estimators=100, max_iter=10, max_features="sqrt", n_jobs=-1, random_state=0):
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.max_features = max_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, groups=None):
        import warnings

        from sklearn.ensemble import RandomForestRegressor
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer

        X, mask, _ = self._check(X)
        forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        imputer = IterativeImputer(
            estimator=forest,
            max_iter=self.max_iter,
            initial_strategy="mean",
            imputation_order="ascending",
            random_state=self.random_state,
        )
        # columns without any observation cannot be regressed; they are filled with zero
        seen = mask.any(axis=0)
        W = np.zeros_like(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # stopping at max_iter is expected
            W[:, seen] = imputer.fit_transform(X[:, seen])
        self.W_ = W
        self.n_iter_ = int(imputer.n_iter_)
        return self


class TabImpute(MatrixCompleter):
    """TabImpute (Feitelberg et al., 2026): a pre-trained transformer for zero-shot imputation.

    Requires the optional ``tabimpute`` package (``pip install tabimpute``).

    Parameters
    ----------
    device : str
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(self, device="cpu"):
        self.device = device

    def fit(self, X, groups=None):
        try:
            from tabimpute.interface import ImputePFN
        except ImportError as err:  # pragma: no cover - optional dependency
            raise ImportError(
                "TabImpute requires the optional `tabimpute` package: pip install tabimpute"
            ) from err

        X, mask, _ = self._check(X)
        out = np.asarray(ImputePFN(device=self.device).impute(X.copy()), dtype=float)
        # observed entries are kept exactly
        self.W_ = np.where(mask, X, out)
        self.n_iter_ = 0
        return self
