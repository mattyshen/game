"""Run an experiment sweep defined by a YAML config.

    python -m game.run --config configs/movielens_global.yaml
    python -m game.run --config configs/synthetic_clustering.yaml --models GAME SVT --seeds 0
    python -m game.run --config configs/movielens_global.yaml --set models.GAME.params.reg=0.3

Results are written to ``<out>/results.csv`` with one row per
(sweep value, seed, method); ``python -m game.plot`` turns them into figures.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import pandas as pd
import yaml

from .config import load_config, model_factories
from .tasks import TASKS

__all__ = ["run_cell", "run_experiment", "main"]


def run_cell(cfg: dict, level, level_index: int, seed: int, factories: dict, verbose=True) -> list:
    """Run every method on the problem defined by one (sweep value, seed) pair."""
    task = TASKS[cfg["task"]["name"]]
    problem = task(level, seed, level_index, dataset=cfg.get("dataset"), **(cfg["task"].get("params") or {}))
    base = {cfg["sweep"]["name"]: level, "seed": seed}
    rows = []

    for label, W in problem.references.items():
        rows.append({**base, "method": label, **problem.evaluate(W), "seconds": 0.0})

    for label, make in factories.items():
        model = make()
        start = time.perf_counter()
        W = model.fit_predict(problem.X, problem.groups if model.uses_groups else None)
        seconds = time.perf_counter() - start
        metrics = problem.evaluate(W)
        rows.append({**base, "method": label, **metrics, "seconds": seconds})
        if verbose:
            shown = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"[{cfg['sweep']['name']}={level} seed={seed}] {label:<11s} {shown}  ({seconds:.1f}s)", flush=True)
    return rows


def run_experiment(cfg: dict, out_dir, models=None, seeds=None, jobs=1, resume=False) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.csv"
    with open(out_dir / "config.yaml", "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    factories = model_factories(cfg, models)
    seeds = list(cfg["seeds"] if seeds is None else seeds)
    sweep_name = cfg["sweep"]["name"]
    cells = [(level, i, seed) for seed in seeds for i, level in enumerate(cfg["sweep"]["values"])]

    done = pd.DataFrame()
    if resume and results_path.exists():
        done = pd.read_csv(results_path)
        finished = set(zip(done[sweep_name].round(10), done["seed"]))
        cells = [c for c in cells if (round(float(c[0]), 10), c[2]) not in finished]
        print(f"Resuming: {len(finished)} cells already in {results_path}, {len(cells)} to run.")

    rows = []

    def flush():
        frame = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        frame.to_csv(results_path, index=False)
        return frame

    if jobs == 1:
        for level, i, seed in cells:
            rows.extend(run_cell(cfg, level, i, seed, factories))
            flush()
    else:
        from joblib import Parallel, delayed

        outputs = Parallel(n_jobs=jobs, verbose=5)(
            delayed(run_cell)(cfg, level, i, seed, factories) for level, i, seed in cells
        )
        for output in outputs:
            rows.extend(output)
    frame = flush()
    print(f"Wrote {results_path}")
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config, e.g. configs/movielens_global.yaml")
    parser.add_argument("--out", default=None, help="output folder (default: results/<config name>)")
    parser.add_argument("--models", nargs="+", default=None, help="subset of the model labels in the config")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="override the config's seeds")
    parser.add_argument("--jobs", type=int, default=1, help="parallel (sweep value, seed) cells")
    parser.add_argument("--resume", action="store_true", help="skip cells already present in results.csv")
    parser.add_argument("--set", dest="overrides", nargs="+", default=None, metavar="KEY=VALUE",
                        help="override config entries, e.g. models.GAME.params.reg=0.3")
    parser.add_argument("--no-plot", action="store_true", help="do not draw the figure after the run")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = load_config(args.config, args.overrides)
    out_dir = args.out or Path("results") / cfg["name"]
    run_experiment(cfg, out_dir, models=args.models, seeds=args.seeds, jobs=args.jobs, resume=args.resume)
    if not args.no_plot:
        from .plot import plot_results

        plot_results(out_dir)


if __name__ == "__main__":
    main()
