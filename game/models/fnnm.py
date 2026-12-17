"""FNNM: feature and nuclear norm minimisation (Yang et al., 2022)."""

from __future__ import annotations

import numpy as np

from ..linalg import singular_value_threshold
from .base import MatrixCompleter

__all__ = ["FNNM"]


class FNNM(MatrixCompleter):
    """Global low-rank component plus a sparse feature-linked component:

        min_{M, N}  1/2 || P_Omega(X - M - A N) ||_F^2 + reg_nuc ||M||_* + reg_l1 ||N||_1,
        W = M + A N,

    with row side information ``A`` and no column side information.  ``M`` is
    updated by singular value thresholding and ``N`` by entrywise soft
    thresholding, alternately (a port of the authors' MATLAB solver).

    Parameters
    ----------
    reg_nuc, reg_l1 : float
        Weights of the nuclear-norm and l1 penalties (``lambda_1``, ``lambda_2``).
    step_M, step_N : float
        Step sizes of the two proximal-gradient updates (``mu_1``, ``mu_2``).
    clip_steps : bool
        Clip ``step_M`` to 1 and ``step_N`` to ``1 / ||A||_2^2`` so that both
        updates are stable for any feature scaling.
    max_iter, tol : int, float
        Iteration cap and relative-change stopping tolerance.
    rank_cap : int or None
        Truncate the SVD of the ``M`` update.
    n_pcs : int
        See :class:`game.models.MAXIDE`.
    init : {"colmean", "zeros"}
        Starting point of ``M``.
    """

    uses_groups = True

    def __init__(self, reg_nuc=1.0, reg_l1=1.0, step_M=0.1, step_N=0.1, clip_steps=True,
                 max_iter=1000, tol=1e-4, rank_cap=None, n_pcs=0, init="colmean", verbose=False):
        if step_M <= 0 or step_N <= 0:
            raise ValueError("step sizes must be positive.")
        self.reg_nuc = reg_nuc
        self.reg_l1 = reg_l1
        self.step_M = step_M
        self.step_N = step_N
        self.clip_steps = clip_steps
        self.max_iter = max_iter
        self.tol = tol
        self.rank_cap = rank_cap
        self.n_pcs = n_pcs
        self.init = init
        self.verbose = verbose

    def fit(self, X, groups=None, A=None):
        X, mask, X_obs = self._check(X)
        A = self._row_features(X, groups, self.n_pcs) if A is None else np.asarray(A, dtype=float)

        mu1, mu2 = float(self.step_M), float(self.step_N)
        if self.clip_steps:
            mu1 = min(mu1, 1.0)
            mu2 = min(mu2, 1.0 / max(np.linalg.norm(A, ord=2) ** 2, 1e-12))

        if self.init == "zeros":
            M = np.zeros_like(X_obs)
        else:
            M = self._initial_fill(X, mask, self.init)
        N = np.zeros((A.shape[1], X.shape[1]))

        W_prev = M + A @ N
        self.n_iter_ = 0
        for it in range(int(self.max_iter)):
            AN = A @ N
            M_new, _ = singular_value_threshold(
                M - mu1 * (mask * (M + AN - X_obs)), self.reg_nuc * mu1, self.rank_cap
            )
            V = N - mu2 * (A.T @ (mask * (M_new + AN - X_obs)))
            N_new = np.sign(V) * np.maximum(np.abs(V) - self.reg_l1 * mu2, 0.0)

            W = M_new + A @ N_new
            rel = np.linalg.norm(W - W_prev) / (np.linalg.norm(W_prev) + 1e-12)
            M, N, W_prev = M_new, N_new, W
            self.n_iter_ = it + 1
            if self.verbose and (it % 10 == 0 or it == self.max_iter - 1):
                print(f"[FNNM] iter {it:4d}  rel_step {rel:.3e}")
            if rel < self.tol:
                break

        self.M_, self.N_, self.A_ = M, N, A
        self.W_ = W_prev
        return self
