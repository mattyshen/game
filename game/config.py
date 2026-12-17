"""YAML experiment configs.

A config has the following blocks (see ``configs/`` for the paper's settings):

    name: movielens_global          # used for the default output folder
    task: {name: movielens, params: {regime: global}}
    dataset: {name: movielens100k, params: {...}}
    sweep: {name: mask_prob, values: [0.1, ..., 0.8], label: "Masking Probability"}
    seeds: [0, 1, 2]
    metrics: {rmse: "RMSE"}         # metric key -> axis label
    models:
      GAME: {name: game, params: {reg: 0.1}, grid: {reg: [0.03, 0.1, 0.3]}}
      ...

``models`` maps a display label to a registered method (``name``), its
hyperparameters (``params``) and, optionally, the ``grid`` searched by
``python -m game.tune``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .models import build_model

__all__ = ["load_config", "apply_overrides", "model_factories"]


def apply_overrides(cfg: dict, overrides) -> dict:
    """Apply ``a.b.c=value`` overrides; values are parsed as YAML."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} is not of the form key=value.")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        node = cfg
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path, overrides=None) -> dict:
    with open(path) as handle:
        cfg = yaml.safe_load(handle)
    cfg.setdefault("name", Path(path).stem)
    cfg = apply_overrides(cfg, overrides)
    for block in ("task", "sweep", "models"):
        if block not in cfg:
            raise KeyError(f"Config {path} is missing the '{block}' block.")
    cfg.setdefault("seeds", [0, 1, 2])
    cfg.setdefault("dataset", None)
    return cfg


def model_factories(cfg: dict, only=None) -> dict:
    """Map each selected model label to a zero-argument constructor."""
    labels = list(cfg["models"])
    if only:
        lookup = {label.lower(): label for label in labels}
        missing = [m for m in only if m.lower() not in lookup]
        if missing:
            raise KeyError(f"Models {missing} are not in the config. Available: {labels}")
        labels = [lookup[m.lower()] for m in only]

    def factory(spec):
        return lambda: build_model(spec["name"], **(spec.get("params") or {}))

    return {label: factory(cfg["models"][label]) for label in labels}
