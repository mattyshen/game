"""Nuclear-norm matrix completion by singular value thresholding."""

from __future__ import annotations

import numpy as np

from ..linalg import singular_value_threshold
from .base import MatrixCompleter

__all__ = ["SVT"]


class SVT(MatrixCompleter):
    """Global nuclear-norm completion (Cai, Candes & Shen, 2010), solved by proximal gradient:

        min_W  1/2 || P_Omega(X - W) ||_F^2 + reg * ||W||_*

    Parameters
    ----------
    reg : float
        Nuclear-norm weight.
    step_size : float
        Gradient step in ``(0, 1]``.
    max_iter, tol : int, float
        Iteration cap and relative-change stopping tolerance.
    rank_cap : int or None
        Keep at most this many singular values in every thresholding step
        (truncated SVD).
    init : {"colmean", "zeros", "random"} or ndarray
    """

    def __init__(self, reg=1.0, step_size=1.0, max_iter=200, tol=1e-9, rank_cap=None,
                 init="colmean", verbose=False):
        if not 0 < step_size <= 1:
            raise ValueError("step_size must lie in (0, 1].")
        self.reg = reg
        self.step_size = step_size
        self.max_iter = max_iter
        self.tol = tol
        self.rank_cap = rank_cap
        self.init = init
        self.verbose = verbose

    def fit(self, X, groups=None):
        X, mask, X_obs = self._check(X)
        W = self._initial_fill(X, mask, self.init)
        gamma = float(self.step_size)
        self.n_iter_ = 0
        for it in range(int(self.max_iter)):
            W_old = W
            Z = W - gamma * (mask * (W - X_obs))
            W, _ = singular_value_threshold(Z, gamma * self.reg, self.rank_cap)
            rel = np.linalg.norm(W - W_old) / (np.linalg.norm(W_old) + 1e-12)
            self.n_iter_ = it + 1
            if self.verbose and (it % 10 == 0 or it == self.max_iter - 1):
                print(f"[SVT] iter {it:4d}  rel_step {rel:.3e}")
            if rel < self.tol:
                break
        self.W_ = W
        return self
