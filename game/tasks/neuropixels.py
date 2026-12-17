"""Section 4.4 -- latent subspace recovery on Neuropixels recordings (Figure 5)."""

from __future__ import annotations

import numpy as np

from ..masking import mask_rows
from ..metrics import grassmann_distance
from .base import Problem
from .cache import cached_dataset

__all__ = ["neuropixels"]


def neuropixels(level, seed, level_index=0, dataset=None, target_region=248, p_other=0.2, k=5):
    """Mask one brain region heavily and measure how well its temporal subspace is recovered.

    Parameters
    ----------
    level : float
        Probability with which each entry of the ``target_region`` rows is hidden.
    target_region : int
        Region whose block is masked (248 = striatum).
    p_other : float
        Masking probability for all other rows.
    k : int
        Dimension of the compared subspaces.

    Metrics: ``grassmann`` is the Grassmann distance between the top-``k`` right
    singular subspaces of the target-region block in the completed and in the
    fully observed matrix; ``grassmann_all_regions`` averages the same distance
    over every region.
    """
    ds = cached_dataset(dataset or {"name": "neuropixels"})
    rng = np.random.default_rng([int(seed), int(level_index)])
    region = ds.groups["region"].to_numpy()
    if target_region not in set(region.tolist()):
        raise ValueError(f"target_region {target_region} is not among the loaded regions.")
    X_train, _ = mask_rows(ds.X, region == target_region, level, p_other, rng)

    blocks = {r: np.flatnonzero(region == r) for r in np.unique(region)}

    def evaluate(W):
        dist = {r: grassmann_distance(W[idx], ds.X[idx], k) for r, idx in blocks.items()}
        return {
            "grassmann": dist[target_region],
            "grassmann_all_regions": float(np.mean(list(dist.values()))),
        }

    return Problem(X=X_train, groups=ds.groups, evaluate=evaluate)
