"""Matrix-completion methods and the registry used by the experiment configs.

Every method subclasses :class:`MatrixCompleter` and is constructed from plain
keyword arguments, so adding a method is one class plus one registry entry:

    from game.models import MODELS, MatrixCompleter

    class MyMethod(MatrixCompleter):
        def __init__(self, reg=1.0): ...
        def fit(self, X, groups=None): ...; self.W_ = ...; return self

    MODELS["my_method"] = MyMethod
"""

from .als import ALS
from .base import MatrixCompleter
from .dirty_imc import DirtyIMC
from .fnnm import FNNM
from .game import GAME, WEIGHT_RULES, block_size_weights, block_sum_weights, theory_weights, uniform_rate_weights
from .maxide import MAXIDE
from .ocmc import OCMC
from .svt import SVT
from .tabular import ColumnMean, MissForest, TabImpute

MODELS = {
    "game": GAME,
    "svt": SVT,
    "als": ALS,
    "maxide": MAXIDE,
    "dirty_imc": DirtyIMC,
    "fnnm": FNNM,
    "ocmc": OCMC,
    "missforest": MissForest,
    "tabimpute": TabImpute,
    "colmean": ColumnMean,
}


def build_model(name: str, **params) -> MatrixCompleter:
    """Instantiate the method registered under ``name`` with hyperparameters ``params``."""
    key = name.lower()
    if key not in MODELS:
        raise KeyError(f"Unknown model {name!r}. Available: {sorted(MODELS)}")
    return MODELS[key](**params)


__all__ = [
    "MODELS",
    "build_model",
    "MatrixCompleter",
    "GAME",
    "WEIGHT_RULES",
    "theory_weights",
    "uniform_rate_weights",
    "block_size_weights",
    "block_sum_weights",
    "SVT",
    "ALS",
    "MAXIDE",
    "DirtyIMC",
    "FNNM",
    "OCMC",
    "MissForest",
    "TabImpute",
    "ColumnMean",
]
