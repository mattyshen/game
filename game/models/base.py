"""Common interface for every matrix-completion method in the repository."""

from __future__ import annotations

import inspect

import numpy as np

from ..groups import as_group_frame, row_features
from ..linalg import check_matrix, column_mean_fill

__all__ = ["MatrixCompleter"]


class MatrixCompleter:
    """Base class: ``fit(X, groups)`` on a matrix with NaNs, ``predict()`` the completion.

    Parameters of a model are exactly the keyword arguments of its ``__init__``,
    which is what the YAML configs under ``configs/`` set.

    Attributes
    ----------
    uses_groups : bool
        Whether the method consumes meta-category labels.
    W_ : ndarray, shape (n, m)
        Completed matrix, available after :meth:`fit`.
    n_iter_ : int
        Number of iterations run.
    """

    uses_groups = False

    def fit(self, X, groups=None):
        raise NotImplementedError

    def predict(self) -> np.ndarray:
        if getattr(self, "W_", None) is None:
            raise RuntimeError("Call fit() before predict().")
        return self.W_

    def fit_predict(self, X, groups=None) -> np.ndarray:
        return self.fit(X, groups).predict()

    def get_params(self) -> dict:
        names = [p for p in inspect.signature(type(self).__init__).parameters if p != "self"]
        return {name: getattr(self, name) for name in names}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check(X):
        """Return ``(X, mask, X_obs)``: float copy, observed mask, zero-filled copy."""
        X, mask = check_matrix(X)
        return X, mask, np.where(mask, X, 0.0)

    @staticmethod
    def _initial_fill(X, mask, init, random_state=0):
        """Dense starting point that agrees with ``X`` on the observed entries."""
        if isinstance(init, str):
            if init == "colmean":
                return column_mean_fill(X, mask)
            if init == "zeros":
                return np.where(mask, X, 0.0)
            if init == "random":
                rng = np.random.default_rng(random_state)
                return np.where(mask, X, rng.normal(scale=0.01, size=X.shape))
            raise ValueError(f"Unknown init {init!r}; use 'colmean', 'zeros' or 'random'.")
        W0 = np.array(init, dtype=np.float64, copy=True)
        if W0.shape != X.shape:
            raise ValueError(f"init has shape {W0.shape}, expected {X.shape}.")
        return W0

    @staticmethod
    def _row_features(X, groups, n_pcs):
        """Row side information ``A`` built from the meta-categories (see ``groups.row_features``)."""
        frame = as_group_frame(groups, X.shape[0])
        return row_features(frame, X, n_pcs)
