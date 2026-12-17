"""Group-Aware Matrix Estimation (GAME) and the baselines it is compared against."""

from .models import GAME, MODELS, MatrixCompleter, build_model

__version__ = "1.0.0"

__all__ = ["GAME", "MODELS", "MatrixCompleter", "build_model", "__version__"]
