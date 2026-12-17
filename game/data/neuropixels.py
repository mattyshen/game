"""Multi-session Neuropixels recordings of Chen et al. (2024) (Section 4.4).

The loader reads a pre-binned spike table: a CSV with one row per neuron and
trial, binary spike indicators in columns ``t0 ... t{T-1}`` (10 ms bins, trials
aligned so that the stimulus is at ``t50``) and integer brain-region and
recording-session identifiers.  The README describes how this table is derived
from the public recordings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Dataset

__all__ = ["load_neuropixels"]


def load_neuropixels(
    path="data/neuropixels/combined_sessions_filtered_regions.csv",
    regions=(124, 248, 258),
    sessions=(123, 146, 134),
    trial_id=0,
    region_col="region_id",
    session_col="session_id",
    trial_col="trial_id",
    time_prefix="t",
    max_rows=None,
    seed=0,
) -> Dataset:
    """Neuron x time spike matrix with region and session meta-categories.

    Parameters
    ----------
    path : str
        CSV file with time-bin columns and the identifier columns below.
    regions, sessions : sequence of int or None
        Brain regions and recording sessions to keep (``None`` keeps all).  The
        defaults are the midbrain reticular nucleus (124), striatum (248) and
        superior colliculus (258) in sessions 123, 146 and 134.
    trial_id : int or None
        Keep only rows of this trial type when the table has a ``trial_col``
        column; ``None`` keeps all trial types.
    max_rows : int or None
        Optionally subsample this many rows uniformly at random (``seed``).
    """
    header = pd.read_csv(path, nrows=0).columns
    time_cols = [c for c in header if c.startswith(time_prefix) and c[len(time_prefix):].isdigit()]
    id_cols = [c for c in (region_col, session_col, trial_col) if c in header]
    for required in (region_col, session_col):
        if required not in header:
            raise KeyError(f"Column {required!r} not found in {path}.")
    dtypes = {c: np.float32 for c in time_cols}
    df = pd.read_csv(path, usecols=time_cols + id_cols, dtype=dtypes)

    keep = np.ones(len(df), dtype=bool)
    if regions is not None:
        keep &= df[region_col].isin(list(regions)).to_numpy()
    if sessions is not None:
        keep &= df[session_col].isin(list(sessions)).to_numpy()
    if trial_id is not None and trial_col in df.columns:
        keep &= (df[trial_col] == trial_id).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No rows left after filtering regions / sessions / trial type.")
    if max_rows is not None and len(df) > max_rows:
        pick = np.sort(np.random.default_rng(seed).choice(len(df), size=int(max_rows), replace=False))
        df = df.iloc[pick].reset_index(drop=True)

    groups = pd.DataFrame(
        {"region": df[region_col].to_numpy(), "session": df[session_col].to_numpy()}
    )
    return Dataset(
        X=df[time_cols].to_numpy(dtype=float),
        groups=groups,
        name="neuropixels",
        extras={"time_cols": time_cols},
    )
