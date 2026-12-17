import numpy as np
import pytest

from game.linalg import singular_value_threshold
from game.models import GAME, SVT
from game.models.game import GLOBAL_CATEGORY


def _low_rank(n=60, m=40, rank=3, noise=0.05, missing=0.4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, rank)) @ rng.normal(size=(rank, m)) + noise * rng.normal(size=(n, m))
    X_obs = X.copy()
    X_obs[rng.random(X.shape) < missing] = np.nan
    return X, X_obs


def _objective(W, X_obs, penalties):
    mask = ~np.isnan(X_obs)
    loss = 0.5 * np.sum((W - np.nan_to_num(X_obs))[mask] ** 2)
    return loss + sum(lam * np.linalg.svd(W[idx], compute_uv=False).sum() for idx, lam in penalties)


def test_single_category_is_nuclear_norm_completion():
    """With one category GAME's objective is the SVT objective, so the minimisers agree."""
    _, X_obs = _low_rank()
    W_game = GAME(reg=0.5, weights="uniform", step_size=1.0, max_iter=2000).fit_predict(X_obs)
    W_svt = SVT(reg=0.5, max_iter=5000, tol=1e-12).fit_predict(X_obs)
    assert np.linalg.norm(W_game - W_svt) / np.linalg.norm(W_svt) < 1e-4


def test_disjoint_categories_decouple():
    """Disjoint categories make the problem separable: for a small step size (where the
    proximal-average surrogate is tight) GAME equals blockwise SVT."""
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1, 2], 20)
    game = GAME(reg=0.4, weights="uniform", step_size=0.02, max_iter=6000).fit(X_obs, groups)
    lam = game.lam_ / 3  # lam * alpha_c
    for g in range(3):
        W_block = SVT(reg=lam, max_iter=5000, tol=1e-12).fit_predict(X_obs[groups == g])
        assert np.linalg.norm(game.W_[groups == g] - W_block) / np.linalg.norm(W_block) < 2e-2


def test_small_step_approaches_minimiser_of_overlapping_objective():
    """The proximal-average surrogate tightens as the step size shrinks."""
    _, X_obs = _low_rank(n=40, m=30)
    groups = {"a": np.repeat([0, 1], 20), "b": np.tile([0, 1], 20)}
    values = []
    for step in (1.0, 0.1):
        game = GAME(reg=0.3, weights="uniform", step_size=step, max_iter=4000).fit(X_obs, groups)
        penalties = [(np.flatnonzero(np.asarray(groups[t]) == v), game.lam_ * 0.25) for t in groups for v in (0, 1)]
        values.append(_objective(game.W_, X_obs, penalties))
    assert values[1] <= values[0] + 1e-8


def test_objective_decreases_and_recovers_signal():
    X, X_obs = _low_rank()
    groups = np.repeat([0, 1, 2], 20)
    game = GAME(reg=0.05, max_iter=300, track_objective=True).fit(X_obs, groups)
    assert game.objective_history_[-1] < game.objective_history_[0]
    hidden = np.isnan(X_obs)
    assert np.sqrt(np.mean((game.W_ - X)[hidden] ** 2)) < 0.5 * np.std(X)


def test_weights_sum_to_one_and_follow_theory_rule():
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1], [45, 15])
    game = GAME(max_iter=1).fit(X_obs, groups)
    assert sum(game.weights_.values()) == pytest.approx(1.0)
    mask = ~np.isnan(X_obs)
    degree = {g: max(mask[groups == g].sum(axis=0).max(), mask[groups == g].sum(axis=1).max()) for g in (0, 1)}
    assert game.weights_[("group", 0)] / game.weights_[("group", 1)] == pytest.approx(np.sqrt(degree[0] / degree[1]))
    assert game.lam_ == pytest.approx(0.1 * (np.sqrt(degree[0]) + np.sqrt(degree[1])))


def test_average_rate_weight_rules():
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1], [45, 15])
    mask = ~np.isnan(X_obs)
    n, m = mask.shape
    sizes = {0: 45, 1: 15}
    p = {g: mask[groups == g].mean() for g in sizes}
    expected = {
        "block_size": {g: (np.sqrt(n_c) + np.sqrt(m)) * np.sqrt(p[g]) for g, n_c in sizes.items()},
        "block_sum": {g: np.sqrt(p[g] * (n_c + m)) for g, n_c in sizes.items()},
        "uniform_rate": {g: np.sqrt(mask.sum() * max(n_c, m) / (n * m)) for g, n_c in sizes.items()},
    }
    for rule, scales in expected.items():
        game = GAME(max_iter=1, weights=rule).fit(X_obs, groups)
        assert game.lam_ == pytest.approx(0.1 * sum(scales.values())), rule
        assert game.weights_[("group", 0)] == pytest.approx(scales[0] / sum(scales.values())), rule


def test_global_category_adds_the_full_matrix():
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1, 2], 20)
    game = GAME(reg=0.2, max_iter=50, global_category=True).fit(X_obs, groups)
    assert len(game.weights_) == 4 and GLOBAL_CATEGORY in game.weights_
    explicit = {"group": groups, "everyone": np.zeros(60, dtype=int)}
    assert np.allclose(game.W_, GAME(reg=0.2, max_iter=50).fit_predict(X_obs, explicit))


def test_relaxed_momentum_reaches_same_solution():
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1, 2], 20)
    W_fista = GAME(reg=0.2, max_iter=1500).fit_predict(X_obs, groups)
    W_relaxed = GAME(reg=0.2, max_iter=6000, momentum="relaxed").fit_predict(X_obs, groups)
    assert np.linalg.norm(W_fista - W_relaxed) / np.linalg.norm(W_fista) < 1e-3


def test_truncated_svd_matches_exact_when_rank_suffices():
    _, X_obs = _low_rank(noise=0.0)
    groups = np.repeat([0, 1, 2], 20)
    exact = GAME(reg=0.5, max_iter=100).fit_predict(X_obs, groups)
    truncated = GAME(reg=0.5, max_iter=100, svd_rank=15).fit_predict(X_obs, groups)
    assert np.linalg.norm(exact - truncated) / np.linalg.norm(exact) < 1e-2


def test_torch_backend_matches_numpy():
    pytest.importorskip("torch")
    _, X_obs = _low_rank()
    groups = np.repeat([0, 1, 2], 20)
    W_np = GAME(reg=0.2, max_iter=50).fit_predict(X_obs, groups)
    W_torch = GAME(reg=0.2, max_iter=50, backend="torch", device="cpu").fit_predict(X_obs, groups)
    assert np.allclose(W_np, W_torch, atol=1e-8)


def test_singular_value_threshold():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(8, 5))
    P, nuc = singular_value_threshold(Z, 0.7)
    s = np.linalg.svd(Z, compute_uv=False)
    assert np.allclose(np.linalg.svd(P, compute_uv=False), np.maximum(s - 0.7, 0), atol=1e-10)
    assert nuc == pytest.approx(np.maximum(s - 0.7, 0).sum())
