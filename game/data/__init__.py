"""Dataset loaders and the registry used by the experiment configs.

Every loader returns a :class:`Dataset` (matrix with NaNs for missing entries
plus a DataFrame of row meta-categories).  To add a dataset, write a loader
returning a ``Dataset`` and register it:

    from game.data import DATASETS
    DATASETS["my_data"] = load_my_data
"""

from .base import Dataset
from .birdset import load_birdset_hsn
from .movielens import load_movielens100k
from .neuropixels import load_neuropixels
from .synthetic import make_synthetic_clustering

DATASETS = {
    "synthetic_clustering": make_synthetic_clustering,
    "movielens100k": load_movielens100k,
    "birdset_hsn": load_birdset_hsn,
    "neuropixels": load_neuropixels,
}


def load_dataset(name: str, **params) -> Dataset:
    """Load the dataset registered under ``name``."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(DATASETS)}")
    return DATASETS[name](**params)


__all__ = [
    "DATASETS",
    "Dataset",
    "load_dataset",
    "load_birdset_hsn",
    "load_movielens100k",
    "load_neuropixels",
    "make_synthetic_clustering",
]
