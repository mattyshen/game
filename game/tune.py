"""Hyperparameter selection on one problem, after which the values are frozen for the sweep.

    python -m game.tune --config configs/movielens_global.yaml
    python -m game.tune --config configs/movielens_global.yaml --models GAME --level 0.5 \
        --grid reg=0.03,0.1,0.3 step_size=0.1,0.5

Two criteria are available, chosen by the optional ``tuning`` block of a config:

``holdout`` (default)
    A fraction of the *training* entries of the problem is hidden, the method is
    fitted on the rest and scored by RMSE on the hidden entries, so the test
    entries of the experiment are never used.
``task``
    The method is fitted to the training matrix and scored by the mean of the
    task's own ``metrics``.  This uses the ground truth of the calibration
    problem, so its ``seed`` must not be one of the evaluation seeds:

        tuning: {criterion: task, level: 0.5, seed: 90, metrics: [ari, nmi], maximize: true}

The search space of a method is the ``grid`` block of its config entry (or
``--grid``); the selected values are printed and written to ``<out>/tuned.yaml``
in the format accepted by ``python -m game.run --set``.
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import load_config
from .masking import mask_uniform
from .metrics import rmse
from .models import build_model
from .tasks import TASKS

__all__ = ["holdout_score", "task_score", "grid_search", "main"]


def holdout_score(make_model, X, groups, val_frac=0.1, n_splits=1, seed=0) -> float:
    """Mean validation RMSE of a method over ``n_splits`` random hold-outs of the observed entries."""
    scores = []
    for split in range(n_splits):
        rng = np.random.default_rng([int(seed), split])
        X_fit, held_out = mask_uniform(X, val_frac, rng)
        model = make_model()
        W = model.fit_predict(X_fit, groups if model.uses_groups else None)
        scores.append(rmse(W, X, held_out))
    return float(np.mean(scores))


def task_score(make_model, problem, metrics) -> float:
    """Mean of the task's own ``metrics`` for a method fitted to the problem's training matrix."""
    model = make_model()
    W = model.fit_predict(problem.X, problem.groups if model.uses_groups else None)
    scores = problem.evaluate(W)
    return float(np.mean([scores[m] for m in metrics]))


def grid_search(name, base_params, grid, X, groups, val_frac=0.1, n_splits=1, seed=0, verbose=True,
                score=None, maximize=False):
    """Evaluate every combination in ``grid``; return ``(best_params, table)``.

    ``score`` maps a model constructor to a number, which is minimised unless
    ``maximize`` is set; by default it is :func:`holdout_score` on ``(X, groups)``.
    """
    column = "val_rmse" if score is None else "val_score"
    if score is None:
        def score(make_model):
            return holdout_score(make_model, X, groups, val_frac, n_splits, seed)
    keys = list(grid)
    records = []
    for values in itertools.product(*(grid[k] for k in keys)):
        candidate = dict(zip(keys, values))
        params = {**base_params, **candidate}
        start = time.perf_counter()
        value = score(lambda: build_model(name, **params))
        records.append({**candidate, column: value, "seconds": time.perf_counter() - start})
        if verbose:
            print(f"  {candidate}  {column}={value:.5f}", flush=True)
    table = pd.DataFrame(records).sort_values(column, ascending=not maximize).reset_index(drop=True)
    return {k: table.loc[0, k] for k in keys}, table


def _parse_grid(items):
    grid = {}
    for item in items or []:
        key, raw = item.split("=", 1)
        grid[key] = [yaml.safe_load(v) for v in raw.split(",")]
    return grid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--models", nargs="+", default=None, help="model labels to tune (default: all with a grid)")
    parser.add_argument("--level", type=float, default=None, help="sweep value to tune at (default: tuning.level, else the middle of the sweep)")
    parser.add_argument("--grid", nargs="+", default=None, metavar="PARAM=V1,V2", help="override the config grid")
    parser.add_argument("--val-frac", type=float, default=0.1, help="fraction of training entries held out")
    parser.add_argument("--splits", type=int, default=1, help="number of random hold-outs to average")
    parser.add_argument("--seed", type=int, default=None, help="problem seed (default: tuning.seed, else 0)")
    parser.add_argument("--out", default=None, help="output folder (default: results/<config name>)")
    parser.add_argument("--set", dest="overrides", nargs="+", default=None, metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = load_config(args.config, args.overrides)
    values = cfg["sweep"]["values"]
    tuning = cfg.get("tuning") or {}
    criterion = tuning.get("criterion", "holdout")
    if criterion not in ("holdout", "task"):
        raise ValueError("tuning.criterion must be 'holdout' or 'task'.")
    level = tuning.get("level", values[len(values) // 2]) if args.level is None else args.level
    level_index = values.index(level) if level in values else 0
    seed = tuning.get("seed", 0) if args.seed is None else args.seed
    if criterion == "task" and seed in cfg["seeds"]:
        raise ValueError(f"tuning.criterion 'task' needs a seed outside the evaluation seeds {cfg['seeds']}.")
    task = TASKS[cfg["task"]["name"]]
    problem = task(level, seed, level_index, dataset=cfg.get("dataset"), **(cfg["task"].get("params") or {}))

    search = {}
    if criterion == "task":
        metrics = tuning.get("metrics") or list(cfg["metrics"])
        search = {"score": lambda make: task_score(make, problem, metrics), "maximize": tuning.get("maximize", False)}

    cli_grid = _parse_grid(args.grid)
    labels = args.models or [m for m, spec in cfg["models"].items() if spec.get("grid") or cli_grid]
    out_dir = Path(args.out or Path("results") / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tuned, tables = {}, []
    for label in labels:
        spec = cfg["models"][label]
        grid = cli_grid or spec.get("grid")
        if not grid:
            print(f"{label}: no grid, skipping.")
            continue
        print(f"Tuning {label} at {cfg['sweep']['name']}={level}")
        best, table = grid_search(spec["name"], spec.get("params") or {}, grid, problem.X, problem.groups,
                                  args.val_frac, args.splits, seed, **search)
        best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
        tuned[label] = best
        tables.append(table.assign(method=label))
        print(f"  -> best {best}")

    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out_dir / "tuning.csv", index=False)
        with open(out_dir / "tuned.yaml", "w") as handle:
            yaml.safe_dump(tuned, handle, sort_keys=False)
        flat = [f"models.{label}.params.{k}={v}" for label, best in tuned.items() for k, v in best.items()]
        print("\nTo run with the selected values:\n  python -m game.run --config "
              f"{args.config} --set " + " ".join(flat))


if __name__ == "__main__":
    main()
