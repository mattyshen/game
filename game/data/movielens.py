"""MovieLens-100k (Harper & Konstan, 2015) with age and gender meta-categories (Section 4.2)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .base import Dataset

__all__ = ["load_movielens100k", "AGE_BRACKETS"]

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

#: Lower bounds of the seven age brackets used by the MovieLens-1M release:
#: under 18, 18-24, 25-34, 35-44, 45-49, 50-55, 56+.
AGE_BRACKETS = (18, 25, 35, 45, 50, 56)


def _download(root: Path) -> Path:
    folder = root / "ml-100k"
    if not (folder / "u.data").exists():
        root.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MovieLens-100k to {folder} ...")
        with urllib.request.urlopen(URL) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(root)
    return folder


def bin_ages(age, cuts):
    """Label each age by the lower bound of its bracket; ``cuts`` are the bracket boundaries."""
    cuts = np.asarray(sorted(cuts))
    lower = np.concatenate([[0], cuts])
    return lower[np.searchsorted(cuts, np.asarray(age), side="right")].astype(str)


def load_movielens100k(data_dir="data", meta_categories=("gender", "age"), age_cuts=(35,), download=True) -> Dataset:
    """User x movie rating matrix (943 x 1682, 100,000 observed ratings).

    Parameters
    ----------
    data_dir : str
        Directory containing (or receiving) the ``ml-100k`` folder.
    meta_categories : sequence of {"gender", "age", "occupation"}
        User attributes used as meta-category types.
    age_cuts : sequence of int
        Boundaries of the age brackets; a user of age ``a`` belongs to the
        bracket ``[c_k, c_{k+1})`` containing ``a`` and is labelled by its lower
        bound.  The default ``(35,)`` gives the two groups "under 35" and
        "35 and older"; :data:`AGE_BRACKETS` gives the seven standard brackets.
    download : bool
        Fetch the archive from GroupLens when it is not found locally.

    ``extras["age"]`` holds the raw user ages (used to target users aged 35+).
    """
    root = Path(data_dir)
    folder = _download(root) if download else root / "ml-100k"

    users = pd.read_csv(
        folder / "u.user", sep="|", header=None, encoding="latin-1",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    ratings = pd.read_csv(
        folder / "u.data", sep="\t", header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    R = ratings.pivot(index="user_id", columns="movie_id", values="rating")
    R = R.reindex(users["user_id"])

    attributes = pd.DataFrame(
        {
            "gender": users["gender"].to_numpy(),
            "age": bin_ages(users["age"].to_numpy(), age_cuts),
            "occupation": users["occupation"].to_numpy(),
        }
    )
    return Dataset(
        X=R.to_numpy(dtype=float),
        groups=attributes[list(meta_categories)].copy(),
        name="movielens100k",
        extras={"age": users["age"].to_numpy(), "movie_ids": R.columns.to_numpy()},
    )
