"""Experimental tasks of the paper and the registry used by the configs.

A task is a function ``task(level, seed, level_index, dataset=..., **params)``
returning a :class:`Problem`.  ``level`` is the swept quantity (signal strength,
masking probability, mislabelling probability).  To add an experiment, write
such a function and register it:

    from game.tasks import TASKS
    TASKS["my_task"] = my_task
"""

from .base import Problem
from .birdset import birdset
from .movielens import movielens
from .neuropixels import neuropixels
from .synthetic import synthetic_clustering

TASKS = {
    "synthetic_clustering": synthetic_clustering,
    "movielens": movielens,
    "birdset": birdset,
    "neuropixels": neuropixels,
}

__all__ = ["TASKS", "Problem", "synthetic_clustering", "movielens", "birdset", "neuropixels"]
