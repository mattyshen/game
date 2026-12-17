"""Section 4.3 -- downstream species classification on BirdSet HSN (Figure 4)."""

from __future__ import annotations

import numpy as np

from ..masking import mask_rows
from ..metrics import multilabel_scores
from .base import Problem
from .cache import cached_dataset

__all__ = ["birdset"]


def birdset(level, seed, level_index=0, dataset=None, masked_species=0.5, p_other=0.0,
            n_estimators=100, n_jobs=-1):
    """Impute label-structured missing MFCCs, then classify the soundscape test set.

    Parameters
    ----------
    level : float
        Probability with which each MFCC entry of the selected species is hidden.
    masked_species : float or list of str
        Species whose recordings are masked: a fraction of the species drawn at
        random for each seed, or an explicit list of eBird codes.
    p_other : float
        Masking probability for the recordings of all other species.
    n_estimators : int
        Trees of the random forest trained on the completed features.

    The species labels define the meta-categories used for completion but are
    never imputed; the test features are fully observed.
    """
    ds = cached_dataset(dataset or {"name": "birdset_hsn"})
    rng = np.random.default_rng([int(seed), int(level_index)])
    y = ds.extras["y"]
    class_names = list(ds.extras["class_names"])
    n_classes = len(class_names)

    if isinstance(masked_species, (int, float)):
        n_pick = max(1, int(round(float(masked_species) * n_classes)))
        selected = np.random.default_rng(int(seed)).choice(n_classes, size=n_pick, replace=False)
    else:
        selected = np.asarray([class_names.index(code) for code in masked_species])
    X_train, _ = mask_rows(ds.X, np.isin(y, selected), level, p_other, rng)

    X_test, Y_test = ds.extras["X_test"], ds.extras["Y_test"]

    def evaluate(W):
        from sklearn.ensemble import RandomForestClassifier

        clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=int(seed))
        clf.fit(W, y)
        proba = np.zeros((len(X_test), n_classes))
        proba[:, clf.classes_] = clf.predict_proba(X_test)
        return multilabel_scores(proba, Y_test)

    return Problem(X=X_train, groups=ds.groups, evaluate=evaluate)
