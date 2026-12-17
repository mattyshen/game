"""Group-Aware Matrix Estimation (GAME).

GAME solves the convex problem (Eq. 1 of the paper)

    min_W  1/2 || P_Omega(X - W) ||_F^2  +  lambda * sum_c alpha_c || W_c ||_*

where ``W_c`` is the submatrix of rows in meta-category ``c`` and the weights
``alpha_c`` sum to one.  Meta-categories may overlap, so the penalty is not
separable; the solver is the accelerated proximal-average method PA-APG
(Algorithm 1), which needs one reduced SVD per meta-category and iteration and
no auxiliary or dual variables.
"""

from __future__ import annotations

import math

import numpy as np

from ..groups import as_group_frame, category_index_sets
from ..linalg import thin_svd
from .base import MatrixCompleter

__all__ = ["GAME", "WEIGHT_RULES", "theory_weights", "uniform_rate_weights", "block_size_weights", "block_sum_weights"]

#: Key of the all-rows category added by ``GAME(global_category=True)``.
GLOBAL_CATEGORY = ("global", "all rows")


def theory_weights(mask: np.ndarray, index_sets: dict) -> dict:
    """Theory-guided category scales ``s_c = sqrt(d_c)``.

    ``d_c`` is the largest number of observed entries in any row or column of
    the block of category ``c``.  This is the data-driven form of the rule of
    Theorem 3.5 (Remark C.7): under uniform sampling ``d_c`` is close to
    ``N (n_c v m) / (n m)``, and it stays valid when sampling is nonuniform or
    blockwise.  The noise level and the logarithmic factor are left to the
    single hyperparameter ``reg``.
    """
    scales = {}
    for key, idx in index_sets.items():
        block = np.asarray(mask[idx], dtype=bool)
        degree = max(block.sum(axis=1).max(), block.sum(axis=0).max())
        scales[key] = math.sqrt(max(float(degree), 1e-12))
    return scales


def block_size_weights(mask: np.ndarray, index_sets: dict) -> dict:
    """Category scales ``s_c = (sqrt(n_c) + sqrt(m)) * sqrt(p_c)``.

    ``n_c`` is the number of rows in category ``c``, ``m`` the number of columns
    and ``p_c`` the observed fraction of the block.  It replaces the largest
    observed degree of :func:`theory_weights` by average sampling rates, and
    agrees with it up to a factor in ``[1, 2]`` under uniform sampling.  ``reg``
    values are not interchangeable between the rules.
    """
    m = mask.shape[1]
    scales = {}
    for key, idx in index_sets.items():
        n_c = len(idx)
        p_c = max(float(mask[idx].sum()) / (n_c * m), 1e-12)
        scales[key] = (math.sqrt(n_c) + math.sqrt(m)) * math.sqrt(p_c)
    return scales


def block_sum_weights(mask: np.ndarray, index_sets: dict) -> dict:
    """Category scales ``s_c = sqrt(p_c * (n_c + m))``, notation as in :func:`block_size_weights`."""
    m = mask.shape[1]
    return {key: math.sqrt(max(float(np.mean(mask[idx])), 1e-12) * (len(idx) + m)) for key, idx in index_sets.items()}


def uniform_rate_weights(mask: np.ndarray, index_sets: dict) -> dict:
    """Category scales ``s_c = sqrt(N * max(n_c, m) / (n * m))`` with ``N`` observed entries in total.

    This is the simplified rule (3) of Theorem 3.5, which assumes one sampling
    rate for the whole matrix.
    """
    n, m = mask.shape
    rate = max(float(np.mean(mask)), 1e-12)
    return {key: math.sqrt(rate * max(len(idx), m)) for key, idx in index_sets.items()}


#: Rules accepted by name in ``GAME(weights=...)``.
WEIGHT_RULES = {
    "theory": theory_weights,
    "uniform_rate": uniform_rate_weights,
    "block_size": block_size_weights,
    "block_sum": block_sum_weights,
    "uniform": lambda mask, index_sets: {key: 1.0 for key in index_sets},
}


class _Backend:
    """Thin NumPy / PyTorch shim covering the handful of array ops PA-APG needs."""

    def __init__(self, backend="numpy", device=None):
        if backend not in ("numpy", "torch"):
            raise ValueError("backend must be 'numpy' or 'torch'.")
        self.name = backend
        if backend == "torch":
            import torch

            self.torch = torch
            if device is None:
                if torch.cuda.is_available():
                    device = "cuda"
                elif torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            self.device = torch.device(device)
            # MPS has no float64 support.
            self.dtype = torch.float32 if self.device.type == "mps" else torch.float64

    def array(self, a):
        if self.name == "numpy":
            return np.asarray(a, dtype=np.float64)
        return self.torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)

    def index(self, idx):
        if self.name == "numpy":
            return idx
        return self.torch.as_tensor(idx, dtype=self.torch.long, device=self.device)

    def copy(self, a):
        return a.copy() if self.name == "numpy" else a.clone()

    def numpy(self, a):
        if self.name == "numpy":
            return a
        return a.detach().cpu().numpy().astype(np.float64)

    def clip_min0(self, a):
        return np.maximum(a, 0.0) if self.name == "numpy" else self.torch.clamp(a, min=0.0)

    def fro(self, a) -> float:
        if self.name == "numpy":
            return float(np.linalg.norm(a))
        return float(self.torch.linalg.norm(a))


class GAME(MatrixCompleter):
    """Group-Aware Matrix Estimation solved with PA-APG (Algorithm 1).

    Parameters
    ----------
    reg : float
        Global regularisation level.  The penalty on category ``c`` is
        ``reg * s_c * ||W_c||_*`` with ``s_c`` the category scale chosen by
        ``weights``; equivalently ``lambda = reg * sum_c s_c`` and
        ``alpha_c = s_c / sum_c s_c`` in Eq. (1).
    step_size : float
        Step size ``gamma`` of the gradient step, in ``(0, 1]`` (the data-fit
        term has Lipschitz constant 1).  The proximal average optimises a
        smoothed surrogate of the penalty whose bias vanishes with ``gamma``.
    max_iter : int
        Number of PA-APG iterations.
    tol : float
        Stop early when the relative change of the iterate falls below ``tol``.
        ``0`` (default) always runs ``max_iter`` iterations.
    weights : {"theory", "uniform_rate", "block_size", "block_sum", "uniform"} or dict
        Category scales ``s_c``: a rule of ``WEIGHT_RULES`` (``"theory"`` is the
        largest observed degree, ``"uniform"`` sets every scale to one), or a
        dict that maps ``(type, label)`` to a positive scale.
    global_category : bool
        Add one category containing every row, so that the penalty also includes
        the nuclear norm of the full matrix.  Its key is ``("global", "all rows")``.
    init : {"colmean", "zeros", "random"} or ndarray
        Starting point.  Observed entries are always initialised at their value.
    momentum : {"fista", "relaxed"}
        ``"fista"`` is Algorithm 1: ``Y_{k+1} = W_k + (eta_k - 1) / eta_{k+1} (W_k - W_{k-1})``
        and the proximal iterate ``W_K`` is returned.  ``"relaxed"`` extrapolates
        from the previous extrapolated point, ``Y_{k+1} = W_k + (eta_k - 1) / eta_{k+1} (W_k - Y_k)``,
        and returns ``Y_{K+1}``; it is the update used by the pre-release code.
    svd_rank : int or None
        ``None`` uses exact reduced SVDs, i.e. the exact proximal update.  An
        integer truncates every SVD to that many leading singular values, which
        is what makes very large problems tractable.
    backend : {"numpy", "torch"}
        ``"torch"`` runs on ``device`` (``"cuda"``, ``"mps"`` or ``"cpu"``;
        autodetected when ``None``).
    track_objective : bool
        Record the objective of Eq. (1) after every iteration in
        ``objective_history_`` (costs one extra SVD per category and iteration).

    Attributes
    ----------
    W_ : ndarray
        Completed matrix.
    weights_ : dict
        Normalised weights ``alpha_c`` keyed by ``(type, label)``.
    lam_ : float
        Effective ``lambda`` of Eq. (1).
    """

    uses_groups = True

    def __init__(
        self,
        reg=0.1,
        step_size=0.1,
        max_iter=200,
        tol=0.0,
        weights="theory",
        global_category=False,
        init="colmean",
        momentum="fista",
        svd_rank=None,
        backend="numpy",
        device=None,
        track_objective=False,
        verbose=False,
    ):
        if reg < 0:
            raise ValueError("reg must be non-negative.")
        if not 0 < step_size <= 1:
            raise ValueError("step_size must lie in (0, 1].")
        if momentum not in ("fista", "relaxed"):
            raise ValueError("momentum must be 'fista' or 'relaxed'.")
        self.reg = reg
        self.step_size = step_size
        self.max_iter = max_iter
        self.tol = tol
        self.weights = weights
        self.global_category = global_category
        self.init = init
        self.momentum = momentum
        self.svd_rank = svd_rank
        self.backend = backend
        self.device = device
        self.track_objective = track_objective
        self.verbose = verbose

    # ------------------------------------------------------------------ weights
    def _resolve_weights(self, mask, index_sets):
        if isinstance(self.weights, dict):
            missing = [k for k in index_sets if k not in self.weights]
            if missing:
                raise ValueError(f"weights is missing categories: {missing[:5]}")
            scales = {k: float(self.weights[k]) for k in index_sets}
        elif self.weights in WEIGHT_RULES:
            scales = WEIGHT_RULES[self.weights](mask, index_sets)
        else:
            raise ValueError(f"weights must be one of {sorted(WEIGHT_RULES)} or a dict.")
        if min(scales.values()) <= 0:
            raise ValueError("category weights must be positive.")
        return scales

    # ---------------------------------------------------------------------- fit
    def fit(self, X, groups=None):
        X, mask, X_obs = self._check(X)
        frame = as_group_frame(groups, X.shape[0])
        index_sets = category_index_sets(frame)
        if self.global_category:
            index_sets[GLOBAL_CATEGORY] = np.arange(X.shape[0])

        scales = self._resolve_weights(mask, index_sets)
        total = sum(scales.values())
        self.weights_ = {k: v / total for k, v in scales.items()}
        self.lam_ = float(self.reg) * total

        be = _Backend(self.backend, self.device)
        gamma = float(self.step_size)
        tau = gamma * self.lam_
        M = be.array(mask)
        Xo = be.array(X_obs)
        blocks = [(be.index(idx), self.weights_[key]) for key, idx in index_sets.items()]

        Y = be.array(self._initial_fill(X, mask, self.init))
        W_prev = be.copy(Y)
        W = W_prev
        eta = 1.0
        self.objective_history_ = []
        self.n_iter_ = 0

        for it in range(int(self.max_iter)):
            # gradient step on the data-fit term
            Z = Y - gamma * (M * (Y - Xo))

            # proximal average: sum_c alpha_c prox_{gamma * lam * ||D_c . ||_*}(Z).
            # Since the alpha_c sum to one this equals Z plus the weighted
            # row-block corrections, which avoids materialising |C| copies of Z.
            W = be.copy(Z)
            for idx, alpha in blocks:
                Z_c = Z[idx]
                U, s, Vt = thin_svd(Z_c, self.svd_rank)
                W[idx] += alpha * ((U * be.clip_min0(s - tau)) @ Vt - Z_c)

            # Nesterov extrapolation
            eta_next = (1.0 + math.sqrt(1.0 + 4.0 * eta * eta)) / 2.0
            beta = (eta - 1.0) / eta_next
            anchor = W_prev if self.momentum == "fista" else Y
            Y_next = W + beta * (W - anchor)

            self.n_iter_ = it + 1
            if self.track_objective:
                self.objective_history_.append(self._objective(W, Xo, M, blocks, be))
            if self.verbose and (it % 10 == 0 or it == self.max_iter - 1):
                msg = f"[GAME] iter {it:4d}"
                if self.objective_history_:
                    msg += f"  objective {self.objective_history_[-1]:.6g}"
                print(msg)

            converged = False
            if self.tol > 0:
                converged = be.fro(W - W_prev) <= self.tol * (be.fro(W_prev) + 1e-12)
            W_prev, Y, eta = W, Y_next, eta_next
            if converged:
                break

        out = W if self.momentum == "fista" else Y
        self.W_ = be.numpy(out)
        return self

    def _objective(self, W, Xo, M, blocks, be) -> float:
        loss = 0.5 * be.fro(M * (W - Xo)) ** 2
        penalty = 0.0
        for idx, alpha in blocks:
            _, s, _ = thin_svd(W[idx], self.svd_rank)
            penalty += alpha * float(s.sum())
        return loss + self.lam_ * penalty
