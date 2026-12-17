"""Alternating least squares matrix factorisation."""

from __future__ import annotations

import numpy as np

from ..linalg import column_mean_fill
from .base import MatrixCompleter

__all__ = ["ALS"]


class ALS(MatrixCompleter):
    """Rank-``rank`` factorisation ``W = U V^T`` fitted by alternating ridge regressions.

    Parameters
    ----------
    rank : int
        Rank of the factorisation.
    ridge : float
        Ridge penalty on both factors.
    max_iter, tol : int, float
        Iteration cap and relative loss-change stopping tolerance.
    masked : bool
        ``False`` (default, the variant used for the paper's figures) regresses
        on the zero-filled matrix ``P_Omega(X)``: each update is a single
        ``rank x rank`` solve shared by all rows / columns.  ``True`` restricts
        every row and column regression to its observed entries, i.e. it
        minimises ``||P_Omega(X - U V^T)||_F^2 + ridge (||U||_F^2 + ||V||_F^2)``.

    The factors are initialised from the truncated SVD of the column-mean
    completed matrix.
    """

    def __init__(self, rank=10, ridge=1e-2, max_iter=50, tol=1e-4, masked=False, verbose=False):
        self.rank = rank
        self.ridge = ridge
        self.max_iter = max_iter
        self.tol = tol
        self.masked = masked
        self.verbose = verbose

    def fit(self, X, groups=None):
        X, mask, X_obs = self._check(X)
        r = int(min(self.rank, *X.shape))
        U0, s0, Vt0 = np.linalg.svd(column_mean_fill(X, mask), full_matrices=False)
        U = U0[:, :r] * np.sqrt(s0[:r])
        V = (np.sqrt(s0[:r])[:, None] * Vt0[:r]).T
        ridge_eye = self.ridge * np.eye(r)

        def loss(U, V):
            R = (U @ V.T - X_obs) * mask
            return 0.5 * float(np.sum(R * R))

        last = loss(U, V)
        self.loss_history_ = [last]
        self.n_iter_ = 0
        for it in range(1, int(self.max_iter) + 1):
            if self.masked:
                V = self._masked_solve(U, X_obs.T, mask.T, ridge_eye)
                U = self._masked_solve(V, X_obs, mask, ridge_eye)
            else:
                V = np.linalg.solve(U.T @ U + ridge_eye, U.T @ X_obs).T
                U = np.linalg.solve(V.T @ V + ridge_eye, (X_obs @ V).T).T
            cur = loss(U, V)
            self.loss_history_.append(cur)
            self.n_iter_ = it
            if self.verbose:
                print(f"[ALS] iter {it:4d}  loss {cur:.6f}")
            if abs(last - cur) < self.tol * last:
                break
            last = cur

        self.U_, self.V_ = U, V
        self.W_ = U @ V.T
        return self

    @staticmethod
    def _masked_solve(F, targets, mask, ridge_eye):
        """Ridge-regress every row of ``targets`` on ``F`` using only its observed entries."""
        out = np.zeros((targets.shape[0], F.shape[1]))
        for i in range(targets.shape[0]):
            obs = mask[i]
            if not obs.any():
                continue
            Fi = F[obs]
            out[i] = np.linalg.solve(Fi.T @ Fi + ridge_eye, Fi.T @ targets[i, obs])
        return out
