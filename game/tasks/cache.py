"""Load each real dataset once per process."""

from __future__ import annotations

import json

from ..data import load_dataset

_CACHE: dict = {}


def cached_dataset(spec: dict):
    """``spec`` is the ``dataset`` block of a config: ``{"name": ..., "params": {...}}``."""
    key = json.dumps(spec, sort_keys=True, default=str)
    if key not in _CACHE:
        _CACHE[key] = load_dataset(spec["name"], **spec.get("params", {}))
    return _CACHE[key]
