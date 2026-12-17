"""Section 4.1 and Appendix D.1 -- recovery of hidden subclusters after completion (Figures 3 and 8)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import load_dataset
from ..groups import estimate_groups
from ..metrics import clustering_scores
from .base import Problem

__all__ = ["synthetic_clustering"]


def synthetic_clustering(level, seed, level_index=0, dataset=None, mask_frac=0.7, n_init=20,
                         estimate_metadata=False, seed_offset=0):
    """Hidden-subcluster recovery at subcluster signal strength ``beta = level``.

    A fresh matrix is drawn for every ``(level, seed)`` pair, every entry is
    hidden with probability ``mask_frac``, and K-means on the completed matrix
    is scored against the crossed (group, subcluster) labels.

    Parameters
    ----------
    estimate_metadata : bool
        ``False`` hands the observed groups to the methods (Figure 3).  ``True``
        replaces them by labels estimated from the masked matrix with
        :func:`game.groups.estimate_groups`, using the true number of groups
        (Figure 8), and reports their agreement with the observed groups as
        ``metadata_ari``.
    seed_offset : int
        Added to the data seed, so that two experiments use different matrices.
    """
    params = dict((dataset or {}).get("params", {}))
    data_seed = int(seed_offset) + 1000 * int(seed) + int(level_index)
    ds = load_dataset("synthetic_clustering", beta=float(level), seed=data_seed, **params)
    hidden = ds.extras["rng"].random(ds.shape) >= 1.0 - mask_frac
    X_train = np.where(hidden, np.nan, ds.X)

    labels = ds.extras["cluster_labels"]
    n_clusters = ds.extras["n_clusters"]
    groups, extra, references = ds.groups, {}, {"Oracle": ds.X}

    if estimate_metadata:
        from sklearn.metrics import adjusted_rand_score

        observed = ds.groups["group"]
        estimated = estimate_groups(X_train, observed.nunique(), random_state=data_seed + 100_000)
        groups = pd.DataFrame({"group": estimated})
        extra = {"metadata_ari": float(adjusted_rand_score(observed, estimated))}
        references = {}

    def evaluate(W):
        return {**clustering_scores(W, labels, n_clusters, n_init=n_init, random_state=data_seed), **extra}

    return Problem(X=X_train, groups=groups, evaluate=evaluate, references=references)
