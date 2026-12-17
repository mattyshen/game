"""Synthetic crossed group / subcluster model of Section 4.1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Dataset

__all__ = ["make_synthetic_clustering"]


def _orth(A):
    Q, _ = np.linalg.qr(A)
    return Q


def make_synthetic_clustering(
    beta=0.0,
    n_groups=10,
    n_subclusters=5,
    rows_per_cluster=20,
    n_cols=100,
    rank_group=5,
    rank_subcluster=1,
    noise_std=0.1,
    group_mean_scale=1.0,
    subcluster_mean_scale=1.0,
    seed=0,
) -> Dataset:
    """Fully observed matrix with observed groups and hidden subclusters.

    A row in observed group ``g`` and hidden subcluster ``s`` is generated as

        x_i = mu_g + nu_{g,s} + u_i V_g^T + (1 - beta) z_i W_s^T + noise,

    where the group bases ``V_g`` (rank ``rank_group``) are mutually orthogonal,
    the subcluster bases ``W_s`` (rank ``rank_subcluster``) are shared across
    groups, ``u_i`` and ``z_i`` are standard Gaussian scores, and the subcluster
    mean ``nu_{g,s}`` is scaled by ``(1 - beta)``.  ``beta = 0`` gives the
    strongest subcluster signal; at ``beta = 1`` it vanishes.

    The observed groups are the meta-categories.  ``extras["cluster_labels"]``
    holds the ``n_groups * n_subclusters`` crossed cluster labels to recover and
    ``extras["subcluster"]`` the subcluster index ``s`` of each row.
    ``extras["rng"]`` is the generator after the matrix has been drawn; the
    experiments draw the mask from it.
    """
    if n_groups * rank_group > n_cols:
        raise ValueError("Need n_cols >= n_groups * rank_group for orthogonal group bases.")
    rng = np.random.default_rng(seed)

    Q = _orth(rng.normal(size=(n_cols, n_groups * rank_group)))
    V = [Q[:, g * rank_group : (g + 1) * rank_group] for g in range(n_groups)]
    Wsub = [_orth(rng.normal(size=(n_cols, rank_subcluster))) for _ in range(n_subclusters)]

    blocks, group, subcluster, cluster = [], [], [], []
    cluster_id = 0
    for g in range(n_groups):
        mu_g = group_mean_scale * rng.normal(size=n_cols)
        for s in range(n_subclusters):
            nu_gs = subcluster_mean_scale * (1.0 - beta) * rng.normal(size=n_cols)
            U = rng.normal(size=(rows_per_cluster, rank_group))
            Z = rng.normal(size=(rows_per_cluster, rank_subcluster))
            blocks.append(
                mu_g[None, :]
                + nu_gs[None, :]
                + U @ V[g].T
                + (1.0 - beta) * (Z @ Wsub[s].T)
                + noise_std * rng.normal(size=(rows_per_cluster, n_cols))
            )
            group += [g] * rows_per_cluster
            subcluster += [s] * rows_per_cluster
            cluster += [cluster_id] * rows_per_cluster
            cluster_id += 1

    return Dataset(
        X=np.vstack(blocks),
        groups=pd.DataFrame({"group": np.asarray(group)}),
        name="synthetic_clustering",
        extras={
            "cluster_labels": np.asarray(cluster),
            "subcluster": np.asarray(subcluster),
            "n_clusters": n_groups * n_subclusters,
            "rng": rng,
        },
    )
