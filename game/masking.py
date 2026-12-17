"""Missingness and metadata-corruption mechanisms used in the experiments.

Every function takes a matrix whose missing entries are NaN and returns a copy
with additional entries removed, together with the boolean mask of the entries
it held out (``True`` = observed in the input, hidden in the output).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["mask_uniform", "mask_bernoulli", "mask_rows", "flip_labels"]


def _hold_out(X, rows, cols):
    held_out = np.zeros(X.shape, dtype=bool)
    held_out[rows, cols] = True
    X_masked = np.array(X, dtype=float, copy=True)
    X_masked[held_out] = np.nan
    return X_masked, held_out


def mask_uniform(X, frac, rng, rows=None, keep_one=False):
    """Hold out exactly ``round(frac * N)`` of the ``N`` observed entries, uniformly at random.

    ``rows`` (boolean or index array) restricts the candidates to those rows,
    e.g. the users of one demographic group.  With ``keep_one`` an entry is
    skipped when it is the last observed one of its row or column, so that no
    row or column is emptied (fewer entries are held out if candidates run out).
    """
    X = np.asarray(X, dtype=float)
    observed = ~np.isnan(X)
    if rows is not None:
        keep = np.zeros(X.shape[0], dtype=bool)
        keep[rows] = True
        observed &= keep[:, None]
    obs_rows, obs_cols = np.nonzero(observed)
    n_drop = int(round(frac * len(obs_rows)))
    if keep_one:
        pick = _draw_keeping_one(~np.isnan(X), obs_rows, obs_cols, n_drop, rng)
    else:
        pick = rng.choice(len(obs_rows), size=n_drop, replace=False)
    return _hold_out(X, obs_rows[pick], obs_cols[pick])


def _draw_keeping_one(observed, obs_rows, obs_cols, n_drop, rng):
    """Indices of up to ``n_drop`` candidates whose removal leaves no row or column empty."""
    row_left, col_left = observed.sum(axis=1), observed.sum(axis=0)
    pick = []
    for k in rng.permutation(len(obs_rows)):
        if len(pick) == n_drop:
            break
        i, j = obs_rows[k], obs_cols[k]
        if row_left[i] > 1 and col_left[j] > 1:
            row_left[i] -= 1
            col_left[j] -= 1
            pick.append(k)
    return np.asarray(pick, dtype=int)


def mask_bernoulli(X, prob, rng):
    """Hide every observed entry independently.

    ``prob`` is a scalar or a length-``n`` vector of row-wise masking
    probabilities (block-structured missingness).
    """
    X = np.asarray(X, dtype=float)
    prob = np.broadcast_to(np.asarray(prob, dtype=float).reshape(-1, 1), (X.shape[0], 1))
    drop = (rng.random(X.shape) < prob) & ~np.isnan(X)
    X_masked = X.copy()
    X_masked[drop] = np.nan
    return X_masked, drop


def mask_rows(X, row_selector, prob_selected, prob_other, rng):
    """Bernoulli masking with probability ``prob_selected`` on the selected rows and
    ``prob_other`` on the remaining ones."""
    selected = np.zeros(np.shape(X)[0], dtype=bool)
    selected[row_selector] = True
    return mask_bernoulli(X, np.where(selected, prob_selected, prob_other), rng)


def flip_labels(groups: pd.DataFrame, prob, rng) -> pd.DataFrame:
    """Corrupt meta-category labels (Section 4.2, mislabelled meta-categories).

    For every row one meta-category type is chosen uniformly at random and,
    with probability ``prob``, its label is replaced by a different label of the
    same type drawn uniformly at random.
    """
    out = groups.copy()
    n = len(out)
    cols = list(out.columns)
    chosen = rng.integers(len(cols), size=n)
    flip = rng.random(n) < prob
    for j, col in enumerate(cols):
        values = out[col].to_numpy().copy()
        levels = pd.unique(values)
        if len(levels) < 2:
            continue
        for i in np.flatnonzero(flip & (chosen == j)):
            others = levels[levels != values[i]]
            values[i] = others[rng.integers(len(others))]
        out[col] = values
    return out
