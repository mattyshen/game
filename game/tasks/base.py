"""A *task* turns (dataset, masking level, seed) into one completion problem with a metric."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

__all__ = ["Problem"]


@dataclass
class Problem:
    """One completion problem.

    Attributes
    ----------
    X : ndarray
        Training matrix; NaN marks entries hidden from the methods.
    groups : DataFrame
        Meta-categories handed to the group-aware methods.
    evaluate : callable
        Maps a completed matrix to a dict of metric values.
    references : dict
        Named matrices that are scored directly without running a method
        (e.g. the fully observed "Oracle" matrix).
    """

    X: np.ndarray
    groups: pd.DataFrame
    evaluate: Callable[[np.ndarray], dict]
    references: dict = field(default_factory=dict)
