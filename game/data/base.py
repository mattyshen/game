"""Container shared by all dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["Dataset"]


@dataclass
class Dataset:
    """A matrix to complete together with its row meta-categories.

    Attributes
    ----------
    X : ndarray, shape (n, m)
        Data matrix; entries that are missing in the source data are NaN.
    groups : DataFrame, shape (n, n_types)
        One column per meta-category type (e.g. ``gender`` and ``age``).
    name : str
    extras : dict
        Dataset-specific arrays (ground-truth cluster labels, test features, ...).
    """

    X: np.ndarray
    groups: pd.DataFrame
    name: str = ""
    extras: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.X.shape

    def __repr__(self) -> str:
        n, m = self.X.shape
        observed = float(np.mean(~np.isnan(self.X)))
        types = {c: int(self.groups[c].nunique()) for c in self.groups.columns}
        return f"Dataset({self.name!r}, n={n}, m={m}, observed={observed:.1%}, meta-categories={types})"
