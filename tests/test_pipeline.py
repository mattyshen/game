import numpy as np
import pandas as pd
import pytest

from game.config import apply_overrides
from game.data import Dataset, make_synthetic_clustering
from game.groups import as_group_frame, category_index_sets, estimate_groups, row_features
from game.masking import flip_labels, mask_bernoulli, mask_rows, mask_uniform
from game.metrics import clustering_scores, grassmann_distance, multilabel_scores, rmse
from game.models import MODELS, build_model
from game.run import run_experiment
from game.tasks import TASKS
from game.tune import grid_search, task_score

FAST = {
    "game": dict(max_iter=30),
    "svt": dict(max_iter=30),
    "als": dict(rank=3, max_iter=20),
    "maxide": dict(max_iter=30, n_pcs=2),
    "dirty_imc": dict(max_iter=5, n_pcs=2),
    "fnnm": dict(max_iter=30, n_pcs=2),
    "ocmc": dict(max_iter=30, n_pcs=2),
    "missforest": dict(n_estimators=5, max_iter=2, n_jobs=1),
    "colmean": dict(),
}


@pytest.fixture(scope="module")
def problem():
    ds = make_synthetic_clustering(beta=0.0, n_groups=3, n_subclusters=2, rows_per_cluster=8,
                                   n_cols=30, rank_group=2, seed=0)
    X_obs, hidden = mask_bernoulli(ds.X, 0.3, np.random.default_rng(0))
    return ds, X_obs, hidden


@pytest.mark.parametrize("name", sorted(FAST))
def test_every_method_completes_the_matrix(problem, name):
    ds, X_obs, hidden = problem
    model = build_model(name, **FAST[name])
    W = model.fit_predict(X_obs, ds.groups)
    assert W.shape == ds.X.shape and np.isfinite(W).all()
    # every method should beat predicting zero on the hidden entries
    assert rmse(W, ds.X, hidden) < np.sqrt(np.mean(ds.X[hidden] ** 2))


def test_registry_is_complete():
    assert set(FAST) | {"tabimpute"} == set(MODELS)
    with pytest.raises(KeyError):
        build_model("does_not_exist")


def test_masked_als_fits_observed_entries_better(problem):
    ds, X_obs, hidden = problem
    plain = build_model("als", rank=3, max_iter=50).fit_predict(X_obs)
    masked = build_model("als", rank=3, max_iter=50, masked=True).fit_predict(X_obs)
    assert rmse(masked, ds.X, ~hidden) < rmse(plain, ds.X, ~hidden)


def test_maxide_lipschitz_start_does_not_change_the_solution(problem):
    ds, X_obs, _ = problem
    unit, spectral = (build_model("maxide", reg=1.0, max_iter=3000, tol=1e-12, lipschitz=start)
                      .fit_predict(X_obs, ds.groups) for start in ("unit", "spectral"))
    assert np.allclose(unit, spectral, atol=1e-3)


def test_missforest_improves_on_column_means(problem):
    ds, X_obs, hidden = problem
    forest = build_model("missforest", n_estimators=20, max_iter=3, n_jobs=1).fit(X_obs)
    baseline = build_model("colmean").fit_predict(X_obs)
    assert forest.n_iter_ > 0
    assert rmse(forest.W_, ds.X, hidden) < rmse(baseline, ds.X, hidden)


def test_groups_and_side_information():
    frame = as_group_frame({"a": [0, 0, 1, 1], "b": ["x", "y", "x", "y"]}, 4)
    sets = category_index_sets(frame)
    assert list(sets) == [("a", 0), ("a", 1), ("b", "x"), ("b", "y")]
    assert np.array_equal(sets[("b", "y")], [1, 3])
    X = np.arange(12.0).reshape(4, 3)
    assert row_features(frame).shape == (4, 4)
    assert row_features(frame, X, n_pcs=2).shape == (4, 4 + 4 * 2)
    with pytest.raises(ValueError):
        as_group_frame([0, 1], 4)


def test_masking():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 20))
    X[rng.random(X.shape) < 0.5] = np.nan
    n_obs = int((~np.isnan(X)).sum())

    X1, held = mask_uniform(X, 0.25, rng)
    assert held.sum() == round(0.25 * n_obs)
    assert np.isnan(X1[held]).all() and not np.isnan(X[held]).any()

    rows = np.arange(50) < 10
    _, held_rows = mask_uniform(X, 0.5, rng, rows=rows)
    assert not held_rows[10:].any()

    _, dropped = mask_rows(X, rows, 1.0, 0.0, rng)
    assert np.array_equal(dropped, (~np.isnan(X)) & rows[:, None])


def test_mask_uniform_keep_one_never_empties_a_row_or_column():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 30))
    X[rng.random(X.shape) < 0.8] = np.nan
    X[:, 0], X[3, 0] = np.nan, 1.0  # a column with a single observed entry
    observed = ~np.isnan(X)
    X1, held = mask_uniform(X, 0.5, np.random.default_rng(1), keep_one=True)
    left = ~np.isnan(X1)
    assert held.sum() == round(0.5 * observed.sum()) and np.array_equal(left, observed & ~held)
    assert np.array_equal(left.any(axis=0), observed.any(axis=0))
    assert np.array_equal(left.any(axis=1), observed.any(axis=1))
    emptied, _ = mask_uniform(X, 1.0, np.random.default_rng(1), keep_one=True)
    assert (~np.isnan(emptied)).any(axis=1)[observed.any(axis=1)].all()


def test_estimated_metadata():
    ds = make_synthetic_clustering(beta=0.0, n_groups=4, n_subclusters=2, rows_per_cluster=15, n_cols=60,
                                   rank_group=2, seed=0)
    X_obs, _ = mask_bernoulli(ds.X, 0.5, np.random.default_rng(0))
    labels = estimate_groups(X_obs, 4)
    assert labels.shape == (120,) and len(np.unique(labels)) == 4

    spec = {"params": dict(n_groups=4, n_subclusters=2, rows_per_cluster=15, n_cols=60, rank_group=2)}
    task = TASKS["synthetic_clustering"]
    oracle, estimated = task(0.0, 0, dataset=spec), task(0.0, 0, dataset=spec, estimate_metadata=True)
    assert np.array_equal(oracle.X, estimated.X, equal_nan=True)  # only the labels differ
    assert list(oracle.references) == ["Oracle"] and not estimated.references
    scores = estimated.evaluate(np.nan_to_num(estimated.X))
    assert set(scores) == {"ari", "nmi", "metadata_ari"} and scores["metadata_ari"] > 0.5


@pytest.fixture
def ratings(monkeypatch):
    """A small stand-in for MovieLens with 60 users."""
    rng = np.random.default_rng(0)
    X = rng.integers(1, 6, size=(60, 40)).astype(float)
    X[rng.random(X.shape) < 0.6] = np.nan
    age = np.tile([20, 40, 60], 20)
    groups = pd.DataFrame({"gender": np.repeat(["M", "F"], 30), "age": age.astype(str)})
    dataset = Dataset(X, groups, extras={"age": age})
    monkeypatch.setitem(TASKS["movielens"].__globals__, "cached_dataset", lambda spec: dataset)
    return X, age


def test_movielens_regimes(ratings):
    X, age = ratings
    task = TASKS["movielens"]

    X1 = task(0.8, 0, keep_one=True).X
    assert (~np.isnan(X1)).any(axis=0)[(~np.isnan(X)).any(axis=0)].all()

    hidden = np.isnan(task(0.5, 0, regime="block", global_frac=0.0).X) & ~np.isnan(X)
    assert not hidden[age < 35].any()
    assert hidden[age >= 35].sum() == pytest.approx(0.5 * (~np.isnan(X[age >= 35])).sum(), abs=4)
    hidden = np.isnan(task(0.5, 0, regime="block", global_frac=0.1).X) & ~np.isnan(X)
    assert hidden[age < 35].any()

    too_large = np.full(X.shape, 50.0)
    assert task(0.5, 0, clip=[1, 5]).evaluate(too_large)["rmse"] < 5 < task(0.5, 0).evaluate(too_large)["rmse"]


def test_flip_labels():
    rng = np.random.default_rng(0)
    groups = pd.DataFrame({"gender": rng.choice(["M", "F"], 2000), "age": rng.choice(list("abcd"), 2000)})
    assert flip_labels(groups, 0.0, rng).equals(groups)
    flipped = flip_labels(groups, 1.0, rng)
    changed = (flipped != groups).to_numpy()
    assert (changed.sum(axis=1) == 1).all()  # exactly one label per row
    assert abs(changed[:, 0].mean() - 0.5) < 0.05  # either type with equal probability


def test_metrics():
    rng = np.random.default_rng(0)
    V = np.linalg.qr(rng.normal(size=(20, 3)))[0]
    W = rng.normal(size=(40, 3)) @ V.T
    assert grassmann_distance(W, 2.0 * W, 3) < 1e-6
    assert grassmann_distance(W, rng.normal(size=(40, 20)), 3) > 0.5

    centers = 10 * rng.normal(size=(3, 5))
    labels = np.repeat([0, 1, 2], 10)
    scores = clustering_scores(centers[labels] + 0.01 * rng.normal(size=(30, 5)), labels, 3, n_init=2)
    assert scores["ari"] == pytest.approx(1.0) and scores["nmi"] == pytest.approx(1.0)

    Y = np.eye(3, dtype=int)[rng.integers(3, size=60)]
    perfect = multilabel_scores(Y.astype(float), Y)
    assert perfect == {"auroc": 1.0, "cmap": 1.0, "top1_acc": 1.0}


def test_overrides():
    cfg = apply_overrides({"models": {"GAME": {"params": {"reg": 0.1}}}},
                          ["models.GAME.params.reg=0.5", "seeds=[0, 1]"])
    assert cfg["models"]["GAME"]["params"]["reg"] == 0.5 and cfg["seeds"] == [0, 1]


def test_run_and_tune_end_to_end(tmp_path):
    cfg = {
        "name": "tiny",
        "task": {"name": "synthetic_clustering", "params": {"mask_frac": 0.3, "n_init": 2}},
        "dataset": {"name": "synthetic_clustering",
                    "params": dict(n_groups=3, n_subclusters=2, rows_per_cluster=8, n_cols=30, rank_group=2)},
        "sweep": {"name": "beta", "values": [0.0, 1.0]},
        "seeds": [0, 1],
        "metrics": {"ari": "ARI"},
        "models": {"GAME": {"name": "game", "params": {"max_iter": 20}},
                   "SVT": {"name": "svt", "params": {"max_iter": 20}}},
    }
    results = run_experiment(cfg, tmp_path)
    assert len(results) == 2 * 2 * 3  # sweep values x seeds x (2 methods + Oracle)
    assert set(results["method"]) == {"GAME", "SVT", "Oracle"}
    oracle = results[results["method"] == "Oracle"].groupby("beta")["ari"].mean()
    assert oracle[0.0] > oracle[1.0]

    resumed = run_experiment(cfg, tmp_path, resume=True)
    assert len(resumed) == len(results)

    from game.plot import plot_results

    assert plot_results(tmp_path, fmt="png")[0].exists()

    ds = make_synthetic_clustering(beta=0.0, n_groups=3, n_subclusters=2, rows_per_cluster=8, n_cols=30,
                                   rank_group=2)
    best, table = grid_search("game", {"max_iter": 20}, {"reg": [0.01, 100.0]}, ds.X, ds.groups, verbose=False)
    assert best["reg"] == 0.01 and len(table) == 2

    problem = TASKS["synthetic_clustering"](0.0, 7, dataset=cfg["dataset"], mask_frac=0.3, n_init=2)
    best, table = grid_search("game", {"max_iter": 20}, {"reg": [0.1, 100.0]}, problem.X, problem.groups,
                              verbose=False, score=lambda make: task_score(make, problem, ["ari", "nmi"]), maximize=True)
    assert best["reg"] == 0.1 and table["val_score"].is_monotonic_decreasing
