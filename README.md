# Group-Aware Matrix Estimation and Latent Subspace Recovery

Code for the NeurIPS 2026 paper *Group-Aware Matrix Estimation and Latent Subspace
Recovery* by Hamza Golubovic\*, Matthew Shen\*, Genevera I. Allen and Tarek M. Zikry.

**GAME** completes a partially observed matrix whose rows belong to several
overlapping *meta-categories* (age group and gender of a user; brain region and
recording session of a neuron). It solves the convex problem

$$\widehat{W} \in \arg\min_{W}\; \tfrac12 \lVert P_\Omega(X - W)\rVert_F^2 + \lambda \sum_{c \in \mathcal{C}} \alpha_c \lVert W_c \rVert_*$$

where $W_c$ is the submatrix of rows in meta-category $c$. Each group gets its
own low-rank structure while overlap lets groups borrow information. The solver
is the accelerated proximal average method (PA-APG, Algorithm 1 of the paper):
one reduced SVD per meta-category and iteration, no auxiliary or dual variables.

## Installation

```bash
git clone https://github.com/mattyshen/game.git
cd game
pip install -e .                 # core: numpy, scipy, pandas, scikit-learn, pyyaml, matplotlib
pip install -e ".[gpu]"          # optional: PyTorch backend for GAME
pip install -e ".[birdset]"      # optional: BirdSet feature extraction (datasets, librosa)
pip install -e ".[tabimpute]"    # optional: TabImpute baseline
pip install -e ".[dev]"          # optional: pytest
```

Python 3.9 or newer.

## Quick start

```python
import numpy as np
from game import GAME

# X: (n, m) array with np.nan at the missing entries
# groups: one column of labels per meta-category type (DataFrame, dict or array)
groups = {"gender": gender, "age": age_bracket}

model = GAME(reg=0.1, max_iter=200)
W = model.fit_predict(X, groups)          # completed (n, m) matrix
```

Every method in the repository has the same interface and is available through a
registry:

```python
from game import build_model
W = build_model("svt", reg=1.0).fit_predict(X)
W = build_model("fnnm", reg_nuc=0.5, reg_l1=0.05).fit_predict(X, groups)
```

## Repository layout

```
game/
  models/        GAME and the baselines, one file per method, plus the MODELS registry
  data/          dataset loaders and the DATASETS registry
  tasks/         one experiment definition per paper section and the TASKS registry
  groups.py      meta-category index sets and side-information features
  masking.py     missingness mechanisms and metadata corruption
  metrics.py     RMSE, ARI/NMI, Grassmann distance, AUROC/cmAP/top-1
  config.py      YAML config loading and overrides
  run.py         python -m game.run   run a sweep from a config
  tune.py        python -m game.tune  hold-out hyperparameter selection
  plot.py        python -m game.plot  figures (mean +/- 1 s.e. across seeds)
configs/         one YAML file per experiment: dataset, masking, models, hyperparameters
scripts/         reproduce_all.sh, neuropixels_dynamics.py (Figure 6)
tests/           unit and end-to-end tests
```

| Registry name | Method | Uses meta-categories |
|---|---|---|
| `game` | GAME (this paper) | yes |
| `svt` | nuclear-norm completion by singular value thresholding (Cai et al., 2010) | no |
| `als` | alternating least squares factorisation | no |
| `maxide` | MAXIDE (Xu et al., 2013) | yes, as row side information |
| `dirty_imc` | DirtyIMC (Chiang et al., 2015) | yes, as row side information |
| `fnnm` | FNNM (Yang et al., 2022) | yes, as row side information |
| `ocmc` | OCMC (Chang et al., 2025) | yes, as row side information |
| `missforest` | MissForest (Stekhoven & Bühlmann, 2012) | no |
| `tabimpute` | TabImpute (Feitelberg et al., 2026) | no |

The side-information baselines receive the row feature matrix $A$ built from the
meta-categories: their one-hot encoding, optionally augmented (`n_pcs > 0`) with
category-wise principal-component scores of the column-mean-imputed training
matrix.

## Experiments

Each experiment is one config. `python -m game.run` writes
`results/<name>/results.csv` (one row per sweep value, seed and method) and the
figures; nothing else is needed to redraw a figure.

| Paper | Experiment | Command |
|---|---|---|
| Fig. 3 | Synthetic clustering under subgroup overlap | `python -m game.run --config configs/synthetic_clustering.yaml` |
| Fig. 2(a) | MovieLens-100k, global missingness | `python -m game.run --config configs/movielens_global.yaml` |
| Fig. 2(b) | MovieLens-100k, block-wise missingness (users aged 35+) | `python -m game.run --config configs/movielens_block.yaml` |
| Fig. 2(c) | MovieLens-100k, mislabelled meta-categories | `python -m game.run --config configs/movielens_mislabel.yaml` |
| Fig. 4 | BirdSet HSN, downstream species classification | `python -m game.run --config configs/birdset.yaml` |
| Fig. 5 | Neuropixels, latent subspace recovery | `python -m game.run --config configs/neuropixels.yaml` |
| Fig. 6 | Neuropixels, latent dynamics recovered by GAME | `python scripts/neuropixels_dynamics.py --config configs/neuropixels.yaml` |
| Fig. 8 | Synthetic clustering with estimated meta-categories | `python -m game.run --config configs/missing_metadata.yaml` |

`bash scripts/reproduce_all.sh` runs all of them (`JOBS=8 bash scripts/reproduce_all.sh`
to run eight sweep cells in parallel).

Useful options of `game.run`:

```bash
--models GAME SVT                          # only these methods (labels from the config)
--seeds 0                                  # override the seeds
--jobs 8                                   # parallel (sweep value, seed) cells
--resume                                   # skip cells already in results.csv
--set models.GAME.params.reg=0.3           # override any config entry
--set sweep.values='[0.2, 0.5]'
--out results/my_run
```

When using `--jobs`, set `OPENBLAS_NUM_THREADS=1` (or `MKL_NUM_THREADS=1`): the
SVDs are small and oversubscribed BLAS threads are far slower than one thread
per worker.

### Data

* **Synthetic** data are generated on the fly.
* **MovieLens-100k** is downloaded from GroupLens to `data/ml-100k` on first use.
  The meta-categories are gender and age group (under 35 / 35 and older;
  `age_cuts` in the config sets the age brackets).
* **BirdSet HSN** is downloaded from the Hugging Face Hub
  (`DBD-research-group/BirdSet`, config `HSN`) on first use. Each clip is reduced
  to the time average of 40 MFCCs and the resulting feature matrices are cached
  in `data/birdset/hsn_mfcc40.npz`.
* **Neuropixels** (Chen et al., 2024). The loader expects a CSV at
  `data/neuropixels/combined_sessions_filtered_regions.csv` with one row per
  recorded spike train (neuron and trial), binary spike indicators in columns `t0 ... t399`, and the
  integer columns `region_id`, `session_id` and `trial_id`. It is derived from
  the public recordings as described in Appendix D of the paper: spikes are
  binned in 10 ms windows over 4-second trials aligned to the stimulus (bin
  `t50`), trials are restricted to "hit left" / "hit right", and neurons with
  at most 10 spikes over the 400 bins are dropped. The config selects regions
  124 (midbrain reticular nucleus), 248 (striatum) and 258 (superior
  colliculus) in sessions 123, 146 and 134, and trial type 0. Column names,
  regions and sessions are config entries.

### Hyperparameters

Every entry under `models:` in a config has `params` (the values used by
`game.run`) and `grid` (the search space). `python -m game.tune` selects from the
grid on one problem; the values are then used for every sweep value and seed.
The default criterion is hold-out validation: it hides 10% of the *training*
entries of the problem, fits each candidate on the rest, and scores it on the
hidden entries, so the test entries of an experiment never influence the choice.
The synthetic experiment instead scores each candidate by ARI and NMI on a
separately generated calibration matrix (`tuning: {criterion: task, ...}` in its
config).

```bash
python -m game.tune --config configs/movielens_global.yaml                 # all methods
python -m game.tune --config configs/movielens_global.yaml --models GAME \
    --level 0.5 --grid reg=0.05,0.1,0.2
```

It prints the selected values together with the `--set` arguments that pass them
to `game.run`, and writes `results/<name>/tuning.csv` and `tuned.yaml`.

For GAME, the category weights are $\alpha_c \propto s_c$ and the single scale
`reg` is tuned; the penalty on category $c$ is `reg` $\cdot\, s_c \lVert W_c\rVert_*$.
The scales $s_c$ follow the rule of Theorem 3.5. With $n_c$ rows and observed
fraction $p_c$ in category $c$ and $N$ observed entries in total, the available
forms are

| `weights` | $s_c$ | Used in |
|---|---|---|
| `theory` (default) | $\sqrt{d_c}$, $d_c$ the largest number of observed entries in a row or column of the category (Remark C.7) | |
| `uniform_rate` | $\sqrt{N \max(n_c, m) / (nm)}$ | `missing_metadata.yaml` |
| `block_sum` | $\sqrt{p_c (n_c + m)}$ | `synthetic_clustering.yaml` |
| `block_size` | $(\sqrt{n_c} + \sqrt{m})\sqrt{p_c}$ | MovieLens, BirdSet, Neuropixels |

They differ by small constant factors under uniform sampling, so `reg` has to be
retuned when switching.

## Extending

* **A method**: subclass `game.models.MatrixCompleter` (implement
  `fit(X, groups=None)` and set `self.W_`), then `MODELS["name"] = MyMethod`.
  It can be used from any config as `{name: name, params: {...}}`.
* **A dataset**: write a loader returning a `game.data.Dataset` (matrix with NaNs
  plus a DataFrame of meta-categories) and add it to `DATASETS`.
* **An experiment**: write a function `task(level, seed, level_index, dataset, **params)`
  returning a `game.tasks.Problem` (training matrix, meta-categories and an
  `evaluate` function) and add it to `TASKS`.

## Notes on the GAME solver

* `step_size` is the step $\gamma$ of Algorithm 1. The proximal average replaces
  the overlapping penalty by a smoothed surrogate whose bias vanishes as
  $\gamma \to 0$, so smaller steps follow objective (1) more closely at the cost
  of more iterations.
* `svd_rank=None` uses exact reduced SVDs, i.e. the exact proximal update.
  `svd_rank=k` truncates every SVD to its leading `k` singular values, which is
  what the Neuropixels experiment uses; the SVD-based baselines have the
  matching `rank_cap` option.
* `momentum="fista"` (default) is Algorithm 1. `momentum="relaxed"` extrapolates
  from the previous extrapolated point and returns the extrapolated iterate. Both
  have the same minimiser, but `relaxed` approaches it more slowly, so the two
  differ at a fixed iteration budget. The two synthetic configs use `relaxed`,
  the update behind Figures 3 and 8.
* `global_category=True` adds a category containing every row, i.e. the nuclear
  norm of the full matrix, to the penalty.
* `backend="torch"` runs GAME on a GPU (`device="cuda"` or `"mps"`; detected
  automatically).
* `track_objective=True` records the value of objective (1) per iteration.

## Tests

```bash
pytest
```

## Citation

```bibtex
@inproceedings{golubovic2026game,
  title     = {Group-Aware Matrix Estimation and Latent Subspace Recovery},
  author    = {Golubovic, Hamza and Shen, Matthew and Allen, Genevera I. and Zikry, Tarek M.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
