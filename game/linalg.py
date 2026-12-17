"""Linear-algebra helpers shared by GAME and the baselines.

Everything here works on NumPy arrays; the SVD helpers additionally accept
PyTorch tensors so that GAME can run on a GPU.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import svds

__all__ = [
    "check_matrix",
    "column_mean_fill",
    "thin_svd",
    "singular_value_threshold",
]


def _is_torch(a) -> bool:
    return type(a).__module__.split(".")[0] == "torch"


def check_matrix(X):
    """Return ``(X, mask)`` with ``X`` a float64 array and ``mask`` True where observed.

    Missing entries are encoded as NaN in ``X``.
    """
    X = np.array(X, dtype=np.float64, copy=True)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X.shape}")
    mask = ~np.isnan(X)
    if not mask.any():
        raise ValueError("X has no observed entries.")
    return X, mask


def column_mean_fill(X, mask=None):
    """Fill missing entries with the mean of the observed entries of their column.

    Columns with no observed entry are filled with zero.
    """
    X = np.asarray(X, dtype=np.float64)
    if mask is None:
        mask = ~np.isnan(X)
    X0 = np.where(mask, X, 0.0)
    counts = mask.sum(axis=0)
    means = np.divide(X0.sum(axis=0), counts, out=np.zeros(X.shape[1]), where=counts > 0)
    return np.where(mask, X0, means[None, :])


def thin_svd(X, rank=None):
    """Reduced SVD ``X = U diag(s) Vt`` with singular values in descending order.

    Parameters
    ----------
    X : ndarray or torch.Tensor, shape (n, m)
    rank : int or None
        ``None`` (or ``rank >= min(n, m)``) computes the exact reduced SVD.
        Otherwise only the leading ``rank`` singular triplets are returned,
        using ARPACK (NumPy input) or a randomized range finder (torch input).
    """
    k_max = min(X.shape)
    truncated = rank is not None and 0 < int(rank) < k_max

    if _is_torch(X):
        import torch

        # torch.linalg.svd / svd_lowrank are not implemented on MPS.
        work = X.cpu() if X.device.type == "mps" else X
        if truncated:
            q = min(int(rank) + 10, k_max)
            U, s, V = torch.svd_lowrank(work, q=q, niter=2)
            U, s, Vt = U[:, :rank], s[:rank], V[:, :rank].T
        else:
            U, s, Vt = torch.linalg.svd(work, full_matrices=False)
        if work is not X:
            U, s, Vt = U.to(X.device), s.to(X.device), Vt.to(X.device)
        return U, s, Vt

    X = np.asarray(X)
    if truncated:
        U, s, Vt = svds(X, k=int(rank))
        order = np.argsort(s)[::-1]
        return U[:, order], s[order], Vt[order, :]
    return np.linalg.svd(X, full_matrices=False)


def singular_value_threshold(X, tau, rank=None):
    """Proximal operator of ``tau * ||.||_*`` (soft-threshold the singular values).

    Returns ``(prox, nuclear_norm_of_prox)``.  With ``rank`` set, the SVD is
    truncated to the leading ``rank`` singular values before thresholding.
    """
    U, s, Vt = thin_svd(X, rank)
    if _is_torch(X):
        import torch

        s_shr = torch.clamp(s - tau, min=0.0)
        return (U * s_shr) @ Vt, float(s_shr.sum())
    s_shr = np.maximum(s - tau, 0.0)
    r = int(np.count_nonzero(s_shr))
    if r == 0:
        return np.zeros_like(X), 0.0
    return (U[:, :r] * s_shr[:r]) @ Vt[:r, :], float(s_shr[:r].sum())
