"""Section 4.2 -- MovieLens-100k under three regimes (Figure 2)."""

from __future__ import annotations

import numpy as np

from ..masking import flip_labels, mask_uniform
from ..metrics import rmse
from .base import Problem
from .cache import cached_dataset

__all__ = ["movielens"]


def movielens(level, seed, level_index=0, dataset=None, regime="global",
              global_frac=0.1, block_min_age=35, mislabel_mask_frac=0.5,
              keep_one=False, clip=None):
    """Held-out rating prediction; test RMSE on all hidden observed ratings.

    Parameters
    ----------
    regime : {"global", "block", "mislabel"}
        * ``"global"`` -- hide a fraction ``level`` of the observed ratings
          uniformly at random (Figure 2a).
        * ``"block"`` -- hide ``global_frac`` of the ratings uniformly, then a
          further fraction ``level`` of the remaining ratings of users aged
          ``block_min_age`` or older (Figure 2b).  ``global_frac = 0`` hides
          ratings of the older users only.
        * ``"mislabel"`` -- hide ``mislabel_mask_frac`` of the ratings uniformly
          and corrupt the training metadata: for each user either gender or age
          is selected with equal probability and flipped with probability
          ``level`` (Figure 2c).
    keep_one : bool
        Never hide the last remaining rating of a user or movie.
    clip : (low, high) or None
        Clip predictions to this range before computing the RMSE, for every
        method alike.
    """
    ds = cached_dataset(dataset or {"name": "movielens100k"})
    rng = np.random.default_rng([int(seed), int(level_index)])
    X, groups = ds.X, ds.groups

    if regime == "global":
        X_train, held_out = mask_uniform(X, level, rng, keep_one=keep_one)
    elif regime == "block":
        older = ds.extras["age"] >= block_min_age
        X_train, held_global = mask_uniform(X, global_frac, rng, keep_one=keep_one)
        X_train, held_block = mask_uniform(X_train, level, rng, rows=older, keep_one=keep_one)
        held_out = held_global | held_block
    elif regime == "mislabel":
        X_train, held_out = mask_uniform(X, mislabel_mask_frac, rng, keep_one=keep_one)
        groups = flip_labels(groups, level, rng)
    else:
        raise ValueError("regime must be 'global', 'block' or 'mislabel'.")

    def evaluate(W):
        if clip is not None:
            W = np.clip(W, *clip)
        return {"rmse": rmse(W, X, held_out)}

    return Problem(X=X_train, groups=groups, evaluate=evaluate)
