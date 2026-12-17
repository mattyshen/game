"""BirdSet HSN (Rauch et al., 2025; Clapp et al., 2023) as an MFCC feature matrix (Section 4.3).

The training matrix has one row per focal recording and 40 MFCC columns; its
meta-categories are the species label and the recording location.  The test set
consists of the 5-second soundscape segments with multi-label annotations.

Extracting the features requires the optional ``datasets``, ``librosa`` and
``soundfile`` packages and downloads the HSN subset from the Hugging Face Hub.
The extracted features are cached, so this happens once.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import Dataset

__all__ = ["load_birdset_hsn", "extract_hsn_features"]

HF_REPO = "DBD-research-group/BirdSet"
HF_CONFIG = "HSN"


def _mfcc_vector(path, start, duration, sample_rate, n_mfcc):
    import librosa

    y, sr = librosa.load(path, sr=sample_rate, mono=True, offset=float(start), duration=float(duration))
    if y.size == 0:
        return np.full(n_mfcc, np.nan)
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc).mean(axis=1)


def _audio_path(row):
    audio = row.get("audio") or {}
    return audio.get("path") or row["filepath"]


def extract_hsn_features(cache_path, n_mfcc=40, sample_rate=32000, clip_seconds=5.0, hf_cache_dir=None):
    """Download BirdSet HSN, compute time-averaged MFCC vectors and write them to ``cache_path``.

    * Train (focal recordings): one clip of ``clip_seconds`` per recording,
      starting at the first detected vocalisation event when available.
    * Test (``test_5s`` soundscape segments): the annotated 5-second window.
    """
    from datasets import Audio, load_dataset
    from tqdm import tqdm

    ds = load_dataset(HF_REPO, HF_CONFIG, cache_dir=hf_cache_dir, trust_remote_code=True)
    train = ds["train"].cast_column("audio", Audio(decode=False))
    test = ds["test_5s"].cast_column("audio", Audio(decode=False))
    class_names = train.features["ebird_code"].names
    n_classes = len(class_names)

    X_train, y_train, lat, lon, quality = [], [], [], [], []
    for row in tqdm(train, desc="HSN train MFCCs"):
        events = row.get("detected_events") or []
        start = float(events[0][0]) if len(events) and len(events[0]) else 0.0
        X_train.append(_mfcc_vector(_audio_path(row), start, clip_seconds, sample_rate, n_mfcc))
        y_train.append(int(row["ebird_code"]))
        lat.append(np.nan if row.get("lat") is None else float(row["lat"]))
        lon.append(np.nan if row.get("long") is None else float(row["long"]))
        quality.append(str(row.get("quality") or ""))

    X_test, Y_test = [], []
    for row in tqdm(test, desc="HSN test MFCCs"):
        start = float(row.get("start_time") or 0.0)
        end = row.get("end_time")
        duration = clip_seconds if end is None else float(end) - start
        X_test.append(_mfcc_vector(_audio_path(row), start, duration, sample_rate, n_mfcc))
        multi_hot = np.zeros(n_classes, dtype=np.int8)
        multi_hot[list(row.get("ebird_code_multilabel") or [])] = 1
        Y_test.append(multi_hot)

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=np.asarray(X_train, dtype=float),
        y_train=np.asarray(y_train, dtype=int),
        lat=np.asarray(lat, dtype=float),
        long=np.asarray(lon, dtype=float),
        quality=np.asarray(quality, dtype=str),
        X_test=np.asarray(X_test, dtype=float),
        Y_test=np.asarray(Y_test, dtype=np.int8),
        class_names=np.asarray(class_names, dtype=str),
    )
    return cache_path


def load_birdset_hsn(
    data_dir="data/birdset",
    n_mfcc=40,
    min_recordings_per_species=50,
    qualities=("A", "B"),
    location_resolution=1.0,
    standardize=True,
    hf_cache_dir=None,
) -> Dataset:
    """MFCC feature matrix of the HSN focal recordings with species / location meta-categories.

    Parameters
    ----------
    data_dir : str
        Folder holding the feature cache ``hsn_mfcc{n_mfcc}.npz`` (created on first use).
    min_recordings_per_species : int
        Species with fewer training recordings are excluded from train and test
        ("rare species").
    qualities : sequence of str or None
        Recording-quality ratings kept in the training set; ``None`` keeps all.
    location_resolution : float
        Recording locations are binned on a latitude / longitude grid of this
        many degrees; recordings without coordinates form their own bin.
    standardize : bool
        Z-score each MFCC column with the training statistics (applied to the
        test features too).

    Test segments without any remaining label are dropped ("unlabelled samples").
    ``extras`` holds ``y`` (species index per training row), ``X_test``,
    ``Y_test`` (multi-hot) and ``class_names``.
    """
    cache = Path(data_dir) / f"hsn_mfcc{n_mfcc}.npz"
    if not cache.exists():
        extract_hsn_features(cache, n_mfcc=n_mfcc, hf_cache_dir=hf_cache_dir)
    z = np.load(cache, allow_pickle=False)
    X_train, y_train = z["X_train"], z["y_train"]
    X_test, Y_test = z["X_test"], z["Y_test"].astype(int)
    class_names = z["class_names"]

    keep = np.isfinite(X_train).all(axis=1)
    if qualities is not None:
        keep &= np.isin(z["quality"], list(qualities))
    counts = np.bincount(y_train[keep], minlength=len(class_names))
    classes = np.flatnonzero(counts >= min_recordings_per_species)
    keep &= np.isin(y_train, classes)

    relabel = -np.ones(len(class_names), dtype=int)
    relabel[classes] = np.arange(len(classes))
    X_train, y = X_train[keep], relabel[y_train[keep]]
    lat, lon = z["lat"][keep], z["long"][keep]

    Y_test = Y_test[:, classes]
    keep_test = (Y_test.sum(axis=1) > 0) & np.isfinite(X_test).all(axis=1)
    X_test, Y_test = X_test[keep_test], Y_test[keep_test]

    if standardize:
        mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-12
        X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    has_location = np.isfinite(lat) & np.isfinite(lon)
    cell = np.where(
        has_location,
        np.char.add(
            np.char.add(np.floor(np.nan_to_num(lat) / location_resolution).astype(int).astype(str), "_"),
            np.floor(np.nan_to_num(lon) / location_resolution).astype(int).astype(str),
        ),
        "unknown",
    )
    groups = pd.DataFrame({"species": class_names[classes][y], "location": cell})
    return Dataset(
        X=X_train,
        groups=groups,
        name="birdset_hsn",
        extras={"y": y, "X_test": X_test, "Y_test": Y_test, "class_names": class_names[classes]},
    )
