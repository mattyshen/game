"""OCMC: completion with incomplete side information via orthogonal complement projection
(Chang, Zhang & Zhang, ICML 2025)."""

from __future__ import annotations

import numpy as np

from ..linalg import singular_value_threshold
from .base import MatrixCompleter

__all__ = ["OCMC"]


class OCMC(MatrixCompleter):
    """Nuclear-norm completion that additionally penalises the part of the matrix
    outside the span of the row side information ``A``:

        min_{W, Y}  ||W||_* + lam ||Y||_*
        s.t.        P_Omega(W) = P_Omega(X),   Y = (I - P_A) W,

    where ``P_A`` projects onto the column space of ``A``.  Solved with
    linearised ADMM and a geometrically increasing penalty parameter.

    Parameters
    ----------
    lam : float
        Weight of the orthogonal-complement nuclear norm.
    beta, beta_max, rho : float
        Initial ADMM penalty, its cap, and its per-iteration growth factor.
    tau : float
        Linearisation step of the ``W`` update.
    max_iter, tol : int, float
        Iteration cap and stopping tolerance (relative step and primal residual).
    rank_cap : int or None
        Truncate every SVD to this many singular values.
    n_pcs : int
        See :class:`game.models.MAXIDE`.
    """

    uses_groups = True

    def __init__(self, lam=1.0, beta=1.0, beta_max=1e4, rho=1.05, tau=1.0, max_iter=300,
                 tol=1e-5, rank_cap=None, n_pcs=0, init="colmean", verbose=False):
        if lam < 0 or beta <= 0 or beta_max <= 0 or rho < 1 or tau <= 0:
            raise ValueError("Require lam >= 0, beta > 0, beta_max > 0, rho >= 1 and tau > 0.")
        self.lam = lam
        self.beta = beta
        self.beta_max = beta_max
        self.rho = rho
        self.tau = tau
        self.max_iter = max_iter
        self.tol = tol
        self.rank_cap = rank_cap
        self.n_pcs = n_pcs
        self.init = init
        self.verbose = verbose

    @staticmethod
    def _orthonormal_basis(F, rtol=1e-8):
        U, s, _ = np.linalg.svd(F, full_matrices=False)
        if s.size == 0 or s[0] <= 0:
            return np.zeros((F.shape[0], 0))
        return U[:, : int(np.sum(s > rtol * s[0]))]

    def fit(self, X, groups=None, A=None):
        X, mask, X_obs = self._check(X)
        A = self._row_features(X, groups, self.n_pcs) if A is None else np.asarray(A, dtype=float)
        Q = self._orthonormal_basis(A)

        def complement(B):
            return B - Q @ (Q.T @ B)

        W = self._initial_fill(X, mask, self.init)
        Y = complement(W)
        D1 = np.zeros_like(W)  # dual of the data constraint
        D2 = np.zeros_like(W)  # dual of Y = (I - P_A) W
        beta = float(self.beta)
        scale = np.sqrt(mask.sum() + W.size) + 1e-12

        self.n_iter_ = 0
        for it in range(int(self.max_iter)):
            term1 = mask * (W - X_obs + D1 / beta)
            term2 = complement(W - Y + D2 / beta)
            W_new, _ = singular_value_threshold(
                W - 0.5 * self.tau * (term1 + term2), self.tau / (2.0 * beta), self.rank_cap
            )
            cW = complement(W_new)
            Y_new, _ = singular_value_threshold(cW + D2 / beta, self.lam / beta, self.rank_cap)

            r1 = mask * (W_new - X_obs)
            r2 = cW - Y_new
            primal = float(np.sqrt(np.sum(r1 * r1) + np.sum(r2 * r2)) / scale)
            rel = float(np.linalg.norm(W_new - W) / (np.linalg.norm(W) + 1e-12))

            D1 += beta * r1
            D2 += beta * r2
            beta = min(self.beta_max, self.rho * beta)
            W, Y = W_new, Y_new
            self.n_iter_ = it + 1
            if self.verbose and (it % 10 == 0 or it == self.max_iter - 1):
                print(f"[OCMC] iter {it:4d}  rel_step {rel:.3e}  primal {primal:.3e}  beta {beta:.3e}")
            if rel < self.tol and primal < max(np.sqrt(self.tol), 1e-8):
                break

        self.Y_, self.A_ = Y, A
        self.W_ = W
        return self
