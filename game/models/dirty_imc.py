"""DirtyIMC: matrix completion with noisy side information (Chiang, Hsieh & Dhillon, NeurIPS 2015)."""

from __future__ import annotations

import numpy as np

from ..linalg import singular_value_threshold
from .base import MatrixCompleter

__all__ = ["DirtyIMC"]


class DirtyIMC(MatrixCompleter):
    """Feature-driven plus residual low-rank completion with row side information ``A``:

        min_{M, N}  1/2 || P_Omega(A M + N - X) ||_F^2 + reg_M ||M||_* + reg_N ||N||_*,
        W = A M + N.

    ``A M`` captures the part of the matrix explained by the side information
    and ``N`` the residual structure that the features miss.  The two blocks are
    updated alternately, each by a few proximal-gradient steps.

    Parameters
    ----------
    reg_M, reg_N : float
        Nuclear-norm weights of the feature and residual components.
    max_iter : int
        Number of outer alternating iterations.
    inner_iter : int
        Proximal-gradient steps per block and outer iteration.
    tol : float
        Relative change of the training RMSE below which the solver stops.
    rank_cap : int or None
        Truncate every SVD to this many singular values.
    n_pcs : int
        See :class:`game.models.MAXIDE`.
    """

    uses_groups = True

    def __init__(self, reg_M=1.0, reg_N=1.0, max_iter=50, inner_iter=10, tol=1e-4,
                 rank_cap=None, n_pcs=0, verbose=False):
        self.reg_M = reg_M
        self.reg_N = reg_N
        self.max_iter = max_iter
        self.inner_iter = inner_iter
        self.tol = tol
        self.rank_cap = rank_cap
        self.n_pcs = n_pcs
        self.verbose = verbose

    def fit(self, X, groups=None, A=None):
        X, mask, X_obs = self._check(X)
        A = self._row_features(X, groups, self.n_pcs) if A is None else np.asarray(A, dtype=float)
        n, m = X.shape

        M = np.zeros((A.shape[1], m))
        N = np.zeros((n, m))
        step_M = 1.0 / max(float(np.linalg.norm(A, ord=2)) ** 2, 1e-12)
        step_N = 1.0
        n_obs = int(mask.sum())

        prev_rmse = np.inf
        self.rmse_history_ = []
        self.n_iter_ = 0
        for outer in range(int(self.max_iter)):
            # M-step: nuclear-norm regularised regression of X - N on the features
            target = X_obs - N
            for _ in range(int(self.inner_iter)):
                grad = A.T @ ((A @ M - target) * mask)
                M_new, _ = singular_value_threshold(M - step_M * grad, step_M * self.reg_M, self.rank_cap)
                rel = np.linalg.norm(M_new - M) / (np.linalg.norm(M) + 1e-12)
                M = M_new
                if rel < 1e-3:
                    break

            # N-step: nuclear-norm completion of the residual X - A M
            AM = A @ M
            target = X_obs - AM
            for _ in range(int(self.inner_iter)):
                grad = (N - target) * mask
                N_new, _ = singular_value_threshold(N - step_N * grad, step_N * self.reg_N, self.rank_cap)
                rel = np.linalg.norm(N_new - N) / (np.linalg.norm(N) + 1e-12)
                N = N_new
                if rel < 1e-3:
                    break

            rmse = float(np.sqrt(np.sum(((AM + N - X_obs) * mask) ** 2) / max(n_obs, 1)))
            self.rmse_history_.append(rmse)
            self.n_iter_ = outer + 1
            if self.verbose:
                print(f"[DirtyIMC] iter {outer + 1:4d}  train RMSE {rmse:.6f}")
            if abs(prev_rmse - rmse) / (prev_rmse + 1e-12) < self.tol:
                break
            prev_rmse = rmse

        self.M_, self.N_, self.A_ = M, N, A
        self.W_ = A @ M + N
        return self
