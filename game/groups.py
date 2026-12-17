"""Meta-category bookkeeping.

A *meta-category type* is a column of row labels (e.g. ``age`` or ``session``);
a *meta-category* ``c`` is one label of one type (e.g. ``age == "25"``) and
corresponds to the row set ``I_c`` of the paper.  Rows may belong to several
meta-categories -- one per type -- which is what makes the GAME penalty overlap.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

from .linalg import column_mean_fill

__all__ = [
    "as_group_frame",
    "category_index_sets",
    "estimate_groups",
    "one_hot",
    "block_pca_features",
    "row_features",
]


def as_group_frame(groups, n_rows: int) -> pd.DataFrame:
    """Normalise ``groups`` to a DataFrame with one column per meta-category type.

    Accepts a DataFrame, a dict of arrays, a 1-D label array (single type) or a
    2-D label array (one column per type).  ``None`` yields a single category
    containing every row, for which GAME reduces to nuclear-norm completion.
    """
    if groups is None:
        return pd.DataFrame({"all": np.zeros(n_rows, dtype=int)})
    if isinstance(groups, pd.DataFrame):
        frame = groups.reset_index(drop=True)
    elif isinstance(groups, pd.Series):
        frame = groups.reset_index(drop=True).to_frame(groups.name or "group")
    elif isinstance(groups, dict):
        frame = pd.DataFrame({k: np.asarray(v) for k, v in groups.items()})
    else:
        arr = np.asarray(groups)
        if arr.ndim == 1:
            frame = pd.DataFrame({"group": arr})
        elif arr.ndim == 2:
            frame = pd.DataFrame({f"group{j}": arr[:, j] for j in range(arr.shape[1])})
        else:
            raise ValueError("groups must be 1- or 2-dimensional.")
    if len(frame) != n_rows:
        raise ValueError(f"groups has {len(frame)} rows but X has {n_rows}.")
    if frame.isna().any().any():
        raise ValueError("groups contains missing labels.")
    frame.columns = [str(c) for c in frame.columns]
    return frame


def category_index_sets(groups: pd.DataFrame) -> "OrderedDict[tuple, np.ndarray]":
    """Map each meta-category ``(type, label)`` to the sorted array of its row indices."""
    sets: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
    for col in groups.columns:
        labels = groups[col].to_numpy()
        for label in pd.unique(labels):
            sets[(col, label)] = np.flatnonzero(labels == label)
    return sets


def estimate_groups(X, n_groups: int, n_init=10, random_state=0) -> np.ndarray:
    """Estimate one meta-category type when no metadata are available (Appendix D.1).

    Runs K-means with ``n_groups`` clusters on the column-mean completion of the
    masked matrix ``X``.  The completion is used for the labels only; methods are
    then fitted to ``X`` itself.
    """
    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=n_groups, n_init=n_init, random_state=random_state)
    return kmeans.fit_predict(column_mean_fill(X))


def one_hot(groups: pd.DataFrame) -> np.ndarray:
    """Concatenated one-hot encoding of every meta-category type, shape ``(n, |C|)``."""
    blocks = [
        pd.get_dummies(groups[col].astype("category"), drop_first=False).to_numpy(dtype=float)
        for col in groups.columns
    ]
    return np.hstack(blocks)


def block_pca_features(groups: pd.DataFrame, X_filled: np.ndarray, n_pcs: int) -> np.ndarray:
    """Category-wise principal-component scores.

    For every meta-category ``c`` the rows of ``X_filled`` in ``c`` are projected
    onto the top ``n_pcs`` right singular vectors of that block; the scores are
    written into a block of ``n_pcs`` columns reserved for ``c`` and are zero for
    rows outside ``c``.  Output shape is ``(n, |C| * n_pcs)``.
    """
    n, m = X_filled.shape
    sets = category_index_sets(groups)
    feats = np.zeros((n, len(sets) * n_pcs))
    for j, idx in enumerate(sets.values()):
        block = X_filled[idx]
        k = min(n_pcs, len(idx), m)
        if k == 0:
            continue
        _, _, Vt = np.linalg.svd(block, full_matrices=False)
        feats[idx, j * n_pcs : j * n_pcs + k] = block @ Vt[:k].T
    return feats


def row_features(groups: pd.DataFrame, X=None, n_pcs: int = 0) -> np.ndarray:
    """Row side-information matrix ``A`` handed to the side-information baselines.

    ``n_pcs = 0`` gives the plain one-hot encoding of the meta-categories.  With
    ``n_pcs > 0`` the one-hot columns are augmented with
    :func:`block_pca_features` computed from the column-mean completion of the
    *masked* matrix ``X`` (no held-out entry is used).
    """
    A = one_hot(groups)
    if n_pcs and n_pcs > 0:
        if X is None:
            raise ValueError("X is required to build PCA side-information features.")
        A = np.hstack([A, block_pca_features(groups, column_mean_fill(X), int(n_pcs))])
    return A
