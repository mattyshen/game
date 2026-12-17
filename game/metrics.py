"""Evaluation metrics for the four experiments of the paper."""

from __future__ import annotations

import numpy as np

__all__ = [
    "rmse",
    "clustering_scores",
    "right_subspace",
    "principal_angles",
    "grassmann_distance",
    "multilabel_scores",
]


def rmse(W, X_true, eval_mask) -> float:
    """Root mean squared error of ``W`` on the entries selected by ``eval_mask`` (Section 4.2)."""
    diff = np.asarray(W)[eval_mask] - np.asarray(X_true)[eval_mask]
    return float(np.sqrt(np.mean(diff**2)))


def clustering_scores(W, labels_true, n_clusters, n_init=20, random_state=0) -> dict:
    """K-means on the rows of ``W`` scored against ``labels_true`` by ARI and NMI (Section 4.1)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    pred = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state).fit_predict(W)
    return {
        "ari": float(adjusted_rand_score(labels_true, pred)),
        "nmi": float(normalized_mutual_info_score(labels_true, pred)),
    }


def right_subspace(W, k) -> np.ndarray:
    """Orthonormal basis ``(m, k)`` of the top-``k`` right singular subspace of ``W``."""
    _, s, Vt = np.linalg.svd(np.asarray(W, dtype=float), full_matrices=False)
    k_eff = max(1, min(int(k), int(np.sum(s > 1e-12))))
    return Vt[:k_eff].T


def principal_angles(U, V) -> np.ndarray:
    """Principal angles (radians) between the column spaces of ``U`` and ``V``."""
    Qu, _ = np.linalg.qr(U)
    Qv, _ = np.linalg.qr(V)
    cosines = np.clip(np.linalg.svd(Qu.T @ Qv, compute_uv=False), -1.0, 1.0)
    return np.arccos(cosines)


def grassmann_distance(W_hat, W_ref, k) -> float:
    """Grassmann distance ``(sum_i theta_i^2)^{1/2}`` between the top-``k`` right singular
    subspaces of ``W_hat`` and ``W_ref`` (Section 4.4)."""
    angles = principal_angles(right_subspace(W_ref, k), right_subspace(W_hat, k))
    return float(np.linalg.norm(angles))


def multilabel_scores(proba, Y_true) -> dict:
    """AUROC, class-mean average precision (cmAP) and top-1 accuracy (Section 4.3).

    Parameters
    ----------
    proba : ndarray, shape (n, n_classes)
        Predicted class scores.
    Y_true : ndarray of {0, 1}, shape (n, n_classes)
        Multi-hot ground truth.

    AUROC and cmAP are macro-averaged over the classes that have both positive
    and negative test examples.  Top-1 accuracy counts a prediction as correct
    when the highest-scoring class is one of the true labels.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    proba = np.asarray(proba, dtype=float)
    Y_true = np.asarray(Y_true).astype(int)
    valid = (Y_true.sum(axis=0) > 0) & (Y_true.sum(axis=0) < len(Y_true))
    aurocs = [roc_auc_score(Y_true[:, j], proba[:, j]) for j in np.flatnonzero(valid)]
    aps = [average_precision_score(Y_true[:, j], proba[:, j]) for j in np.flatnonzero(valid)]
    top1 = Y_true[np.arange(len(Y_true)), proba.argmax(axis=1)]
    return {
        "auroc": float(np.mean(aurocs)),
        "cmap": float(np.mean(aps)),
        "top1_acc": float(np.mean(top1)),
    }
