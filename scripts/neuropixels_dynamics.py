"""Figure 6 -- latent neural dynamics recovered by GAME on the Neuropixels recordings.

    python scripts/neuropixels_dynamics.py --config configs/neuropixels.yaml

Fits GAME (with the hyperparameters of the config) to one masked realisation of
the data and draws, from the completed matrix:

  (a) the time bins embedded by the top two right singular vectors of the
      target-region (striatum) block, coloured by time;
  (b) the top three right singular vectors of that block over time;
  (c) the leading right singular vector of every recording-session block, i.e.
      the session-specific temporal component.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from game.config import load_config, model_factories
from game.metrics import right_subspace
from game.tasks import TASKS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/neuropixels.yaml")
    parser.add_argument("--mask-prob", type=float, default=0.5, help="masking probability of the target region")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stimulus-bin", type=int, default=50, help="time bin of the stimulus onset")
    parser.add_argument("--out", default=None, help="output figure (default: results/<name>/dynamics.pdf)")
    parser.add_argument("--set", dest="overrides", nargs="+", default=None, metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config(args.config, args.overrides)
    params = cfg["task"].get("params") or {}
    target = params.get("target_region", 248)
    problem = TASKS[cfg["task"]["name"]](args.mask_prob, args.seed, 0, dataset=cfg.get("dataset"), **params)

    model = model_factories(cfg, ["GAME"])["GAME"]()
    W = model.fit_predict(problem.X, problem.groups)

    region = problem.groups["region"].to_numpy()
    session = problem.groups["session"].to_numpy()
    T = W.shape[1]
    time = np.arange(T)

    V = right_subspace(W[region == target], 3)
    fig = plt.figure(figsize=(11, 7))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])

    ax = fig.add_subplot(grid[0, 0])
    points = ax.scatter(V[:, 0], V[:, 1], c=time, cmap="viridis", s=12)
    ax.annotate("stimulus onset", (V[args.stimulus_bin, 0], V[args.stimulus_bin, 1]), color="tab:red", fontsize=8)
    fig.colorbar(points, ax=ax, label="Time bin")
    ax.set_xlabel("Right singular vector 1")
    ax.set_ylabel("Right singular vector 2")
    ax.set_title("(a)", loc="left")

    ax = fig.add_subplot(grid[0, 1])
    for j, shade in enumerate(["#08306b", "#4292c6", "#9ecae1"][: V.shape[1]]):
        ax.plot(time, V[:, j], color=shade, label=f"SV{j + 1}")
    ax.axvline(args.stimulus_bin, color="tab:red", linestyle="--", linewidth=1)
    ax.set_xlabel("Time")
    ax.set_ylabel("Right Singular Vector Loading")
    ax.legend(fontsize=8)
    ax.set_title("(b)", loc="left")

    ax = fig.add_subplot(grid[1, :])
    reference = None
    for s in np.unique(session):
        v = right_subspace(W[session == s], 1)[:, 0]
        if reference is None:
            reference = v
        elif float(v @ reference) < 0:  # singular vectors are defined up to sign
            v = -v
        ax.plot(time, v, label=f"Session {s}")
    ax.axvline(args.stimulus_bin, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("Time")
    ax.set_ylabel("Right Singular Vector Loading")
    ax.legend(fontsize=8)
    ax.set_title("(c)", loc="left")

    out = Path(args.out or Path("results") / cfg["name"] / "dynamics.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
