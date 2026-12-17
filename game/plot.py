"""Draw the sweep figures (mean +/- one standard error across seeds) from a results folder.

    python -m game.plot results/movielens_global
    python -m game.plot results/synthetic_clustering --metrics ari nmi --format png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

__all__ = ["METHOD_STYLES", "summarize", "plot_metric", "plot_results", "main"]

#: Colours follow the figures of the paper.
METHOD_STYLES = {
    "GAME": dict(color="#1f77b4"),
    "SVT": dict(color="#ff7f0e"),
    "ALS": dict(color="#2ca02c"),
    "MAXIDE": dict(color="#d62728"),
    "DirtyIMC": dict(color="#9467bd"),
    "OCMC": dict(color="#8c564b"),
    "FNNM": dict(color="#e377c2"),
    "TabImpute": dict(color="#17becf"),
    "MissForest": dict(color="#bcbd22"),
    "ColMean": dict(color="#7f7f7f"),
    "Oracle": dict(color="#7f7f7f", linestyle="--"),
}


def summarize(results: pd.DataFrame, sweep: str, metric: str) -> pd.DataFrame:
    """Mean and standard error of ``metric`` across seeds for each (method, sweep value)."""
    grouped = results.groupby(["method", sweep])[metric]
    out = grouped.agg(mean="mean", std="std", n="count").reset_index()
    out["sem"] = (out["std"] / np.sqrt(out["n"])).fillna(0.0)
    return out


def plot_metric(results, sweep, metric, ax, xlabel=None, ylabel=None, methods=None):
    """Draw one line per method; ``methods`` fixes the legend order of the methods it names."""
    summary = summarize(results, sweep, metric)
    present = list(pd.unique(results["method"]))
    order = [m for m in (methods or METHOD_STYLES) if m in present]
    order += [m for m in present if m not in order]
    for method in order:
        rows = summary[summary["method"] == method].sort_values(sweep)
        x, mean, sem = rows[sweep].to_numpy(), rows["mean"].to_numpy(), rows["sem"].to_numpy()
        style = METHOD_STYLES.get(method, {})
        (line,) = ax.plot(x, mean, marker="o", markersize=3, linewidth=1.5, label=method, **style)
        ax.fill_between(x, mean - sem, mean + sem, color=line.get_color(), alpha=0.15, linewidth=0)
    ax.set_xlabel(xlabel or sweep)
    ax.set_ylabel(ylabel or metric)
    ax.grid(True, alpha=0.3)
    return ax


def plot_results(results_dir, metrics=None, fmt="pdf", methods=None):
    """Write one ``<metric>.<fmt>`` figure per metric into ``results_dir``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    results = pd.read_csv(results_dir / "results.csv")
    with open(results_dir / "config.yaml") as handle:
        cfg = yaml.safe_load(handle)
    sweep = cfg["sweep"]["name"]
    labels = cfg.get("metrics") or {}
    if metrics is None:
        metrics = list(labels) or [c for c in results.columns if c not in (sweep, "seed", "method", "seconds")]

    if methods is None:  # legend order follows the config
        methods = list(cfg.get("models") or {})
    else:
        results = results[results["method"].isin(methods)]

    paths = []
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        plot_metric(results, sweep, metric, ax, xlabel=cfg["sweep"].get("label"),
                    ylabel=labels.get(metric), methods=methods)
        ax.legend(fontsize=7, frameon=True)
        fig.tight_layout()
        path = results_dir / f"{metric}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        paths.append(path)
        print(f"Wrote {path}")
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", help="folder containing results.csv and config.yaml")
    parser.add_argument("--metrics", nargs="+", default=None, help="metric columns to plot (default: all)")
    parser.add_argument("--methods", nargs="+", default=None, help="draw only these methods, in this order")
    parser.add_argument("--format", default="pdf", help="figure format (pdf, png, ...)")
    args = parser.parse_args(argv)
    plot_results(args.results_dir, args.metrics, args.format, args.methods)


if __name__ == "__main__":
    main()
