"""MAXIDE: matrix completion with side information (Xu, Jin & Zhou, NeurIPS 2013)."""

from __future__ import annotations

import math

import numpy as np

from .base import MatrixCompleter

__all__ = ["MAXIDE"]


class MAXIDE(MatrixCompleter):
    """Completion restricted to the span of row side information ``A``:

        min_Z  1/2 || P_Omega(A Z - X) ||_F^2 + reg * ||Z||_*,      W = A Z.

    Only row-side information is used (the column feature matrix is the
    identity, the "multi-label" branch of the authors' MATLAB code).  The solver
    is a port of the reference ``Maxide.m``: accelerated proximal gradient with
    backtracking on the Lipschitz estimate.

    Parameters
    ----------
    reg : float
        Nuclear-norm weight on ``Z``.
    max_iter, tol : int, float
        Iteration cap and relative objective-change stopping tolerance.
    n_pcs : int
        Side information is the one-hot encoding of the meta-categories,
        augmented with ``n_pcs`` category-wise principal-component scores per
        meta-category when ``n_pcs > 0`` (see ``game.groups.row_features``).
    init : {"colmean", "zeros"}
        ``"colmean"`` starts from the least-squares fit of ``A Z`` to the
        column-mean matrix; ``"zeros"`` is the original MAXIDE start.
    lipschitz : {"unit", "spectral"}
        Starting value of the Lipschitz estimate.  ``"unit"`` starts at 1, as in
        ``Maxide.m``.  ``"spectral"`` starts at the upper bound
        ``max(||A||_2^2, 1)``, which avoids the backtracking SVDs but takes
        smaller steps and so needs more iterations.
    """

    uses_groups = True

    def __init__(self, reg=0.1, max_iter=200, tol=1e-5, n_pcs=0, init="colmean", lipschitz="unit",
                 verbose=False):
        if init not in ("colmean", "zeros"):
            raise ValueError("init must be 'colmean' or 'zeros'.")
        if lipschitz not in ("unit", "spectral"):
            raise ValueError("lipschitz must be 'unit' or 'spectral'.")
        self.reg = reg
        self.max_iter = max_iter
        self.tol = tol
        self.n_pcs = n_pcs
        self.init = init
        self.lipschitz = lipschitz
        self.verbose = verbose

    def fit(self, X, groups=None, A=None):
        X, mask, X_obs = self._check(X)
        A = self._row_features(X, groups, self.n_pcs) if A is None else np.asarray(A, dtype=float)
        rows, cols = np.nonzero(mask)
        x_obs = X_obs[rows, cols]
        n, m = X.shape

        Z0 = np.zeros((A.shape[1], m))
        if self.init == "colmean":
            counts = mask.sum(axis=0)
            col_means = np.divide(X_obs.sum(axis=0), counts, out=np.zeros(m), where=counts > 0)
            Z0, *_ = np.linalg.lstsq(A, np.broadcast_to(col_means, (n, m)), rcond=None)

        Z = Z0.copy()
        L, growth = 1.0, 2.0
        if self.lipschitz == "spectral":
            L = max(float(np.linalg.norm(A, ord=2)) ** 2, 1.0)
        alpha_prev = alpha = 1.0
        AtX = A.T @ X_obs
        pred_prev = (A @ Z0)[rows, cols]
        pred = pred_prev.copy()

        objective_prev = None
        self.objective_history_ = []
        self.n_iter_ = 0
        for it in range(1, int(self.max_iter) + 1):
            # Nesterov extrapolation
            factor = alpha * (1.0 / alpha_prev - 1.0)
            Y = Z + factor * (Z - Z0)
            Z0 = Z.copy()
            pred_Y = (1.0 + factor) * pred - factor * pred_prev

            R = np.zeros_like(X_obs)
            R[rows, cols] = pred_Y
            grad = A.T @ R - AtX  # gradient of the data-fit term at Y

            Z = self._threshold(Y - grad / L, self.reg / L)
            pred_prev = pred
            pred = (A @ Z)[rows, cols]

            # backtracking on the quadratic upper bound
            fit_Y = 0.5 * float(np.sum((pred_Y - x_obs) ** 2))
            fit_Z = 0.5 * float(np.sum((pred - x_obs) ** 2))
            while fit_Z > self._quadratic_bound(Z, Y, L, fit_Y, grad):
                L *= growth
                Z = self._threshold(Y - grad / L, self.reg / L)
                pred = (A @ Z)[rows, cols]
                fit_Z = 0.5 * float(np.sum((pred - x_obs) ** 2))

            alpha_prev = alpha
            alpha = (math.sqrt(alpha**4 + 4.0 * alpha**2) - alpha**2) / 2.0

            objective = self.reg * float(np.linalg.svd(Z, compute_uv=False).sum()) + fit_Z
            self.objective_history_.append(objective)
            self.n_iter_ = it
            if self.verbose:
                print(f"[MAXIDE] iter {it:4d}  objective {objective:.6e}  L {L:.3e}")
            if objective_prev is not None:
                if abs(objective - objective_prev) / (abs(objective) + 1e-12) < self.tol:
                    break
            objective_prev = objective

        self.Z_ = Z
        self.A_ = A
        self.W_ = A @ Z
        return self

    @staticmethod
    def _threshold(B, tau):
        U, s, Vt = np.linalg.svd(B, full_matrices=False)
        return (U * np.maximum(s - tau, 0.0)) @ Vt

    @staticmethod
    def _quadratic_bound(Z, Y, L, fit_Y, grad):
        D = Z - Y
        return fit_Y + 0.5 * L * float(np.sum(D * D)) + float(np.sum(D * grad))
