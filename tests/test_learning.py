"""What the fits promise: the best cuts, the budget, the signal and the weights."""

import numba
import numpy as np
import pandas as pd
import pytest
from support import SUMS, best_gain, credit, cuts_of, log_loss, partition_gain, score, sigmoid

from bettertrees import (
    AdditiveTreeBooster,
    BudgetClassifier,
    CategoricalInterleavedTreeClassifier,
    CompactTreeBooster,
    InterleavedTreeClassifier,
    SumOfOptimalTrees,
)
from bettertrees.sums import screen_features


def _coarse(seed, n=160):
    """Few distinct values, so that brute force can try every tree."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.integers(0, 4, (n, 3)).astype(float), columns=list("abc"))
    X.loc[rng.random(n) < 0.1, "b"] = np.nan
    eta = 1.5 * np.sign((X["a"] - 1.5) * (X["b"].fillna(0) - 1.5)) + (X["c"] > 2)
    return X, (rng.random(n) < sigmoid(eta)).astype(int)


def _gradients(y, margin):
    p = sigmoid(margin)
    return p - y, p * (1 - p)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_optimal_trees_are_optimal(depth):
    for seed in range(3):
        X, y = _coarse(seed)
        model = SumOfOptimalTrees(n_trees=1, depth=depth, lam=1.0, min_weight=8).fit(X, y)
        g, h = _gradients(y, np.full(len(y), model.base_margin_))
        found = partition_gain(model.decision_function(X), g, h, 1.0)
        assert found == pytest.approx(best_gain(X, g, h, 1.0, 8, depth))


def test_each_step_of_the_itm_takes_the_best_cut_of_any_tree():
    X, y = _coarse(4, n=400)
    lam, min_weight = 2.0, 10
    make = lambda b: InterleavedTreeClassifier(max_splits=b, lam=lam, min_weight=min_weight)
    before = make(0).fit(X, y)
    for budget in range(1, 7):
        after = make(budget).fit(X, y)
        old, new = before.predict_contributions(X), after.predict_contributions(X)
        margin = before.decision_function(X)
        gains, opened = [], new.shape[1] > old.shape[1]
        g, h = _gradients(y, margin)
        gains.append(best_gain(X, g, h, lam, min_weight))
        taken = partition_gain(new[:, -1], g, h, lam) if opened else None
        for k in range(old.shape[1]):
            g, h = _gradients(y, margin - old[:, k])
            for leaf in np.unique(old[:, k]):
                gains.append(best_gain(X, g, h, lam, min_weight, rows=old[:, k] == leaf))
            if not opened and len(np.unique(new[:, k])) > len(np.unique(old[:, k])):
                taken = partition_gain(new[:, k], g, h, lam) - partition_gain(old[:, k], g, h, lam)
        assert taken == pytest.approx(max(gains)), budget
        before = after


def test_a_categorical_cut_is_the_best_split_of_the_categories():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"city": rng.choice(list("abcdefg"), 700)})
    risk = dict(zip("abcdefg", rng.normal(size=7)))
    y = (rng.random(700) < sigmoid(X["city"].map(risk))).astype(int)
    model = CategoricalInterleavedTreeClassifier(
        max_splits=1, lam=1.0, min_weight=5, cat_smooth=0.0).fit(X, y)
    g, h = _gradients(y, np.full(len(y), model.base_margin_))
    assert partition_gain(model.decision_function(X), g, h, 1.0) == pytest.approx(
        best_gain(X, g, h, 1.0, 5, categorical=["city"]))


def test_a_leaf_is_the_shrunken_newton_step():
    X, y = _coarse(1)
    for rate, cap in ((1.0, None), (0.3, None), (1.0, 0.2)):
        model = InterleavedTreeClassifier(max_splits=1, lam=3.0, min_weight=8, backfit_sweeps=0,
                                          learning_rate=rate, max_delta_step=cap).fit(X, y)
        g, h = _gradients(y, np.full(len(y), model.base_margin_))
        value = model.predict_contributions(X)[:, 0]
        for v in np.unique(value):
            step = -g[value == v].sum() / (h[value == v].sum() + 3.0)
            step = np.clip(step, -cap, cap) if cap else step
            assert v == pytest.approx(rate * step)


@pytest.mark.parametrize("name", SUMS)
def test_sums_learn_the_signal_within_the_budget(name):
    X, y = credit(6000)
    train, test = slice(0, 4000), slice(4000, None)
    model = SUMS[name]().fit(X[train], y[train])
    null = log_loss(y[test], np.full(2000, np.log(y[train].mean() / (1 - y[train].mean()))))
    assert log_loss(y[test], model.decision_function(X[test])) < 0.92 * null
    limit = model.get_params().get("max_splits")
    assert limit is None or 0 < model.n_splits_ <= limit


def test_what_each_model_is_for():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(6000, 6))
    train, test = slice(0, 4500), slice(4500, None)

    def loss(model, y):
        return log_loss(y[test], model.fit(X[train], y[train]).decision_function(X[test]))

    # an interaction without main effects: only an optimal search finds it
    xor = (rng.random(6000) < sigmoid(3 * np.sign(X[:, 0] * X[:, 1]))).astype(int)
    assert loss(SumOfOptimalTrees(n_trees=1, depth=2), xor) < loss(
        SumOfOptimalTrees(n_trees=1, depth=2, search="greedy"), xor) - 0.1
    assert loss(AdditiveTreeBooster(depth=2), xor) < loss(AdditiveTreeBooster(depth=1), xor) - 0.1
    for search in ("optimal", "greedy"):
        assert SumOfOptimalTrees(n_trees=1, depth=2, search=search).fit(X, xor).n_splits_ == 3
    # many additive effects: a sum spends its cuts better than one tree
    wide = (rng.random(6000) < sigmoid(1.5 * np.sign(X[:, :5]).sum(axis=1))).astype(int)
    itm = InterleavedTreeClassifier(max_splits=5)
    assert loss(itm, wide) < loss(InterleavedTreeClassifier(max_splits=5, max_trees=1), wide) - 0.05
    assert {f"x{j}" for j in range(5)} == {f for r in itm.rules() for c in r[1] for f in [c.split()[0]]}


def test_compact_counts_a_repeated_tree_once():
    X, y = credit(3000)
    make = lambda penalty: CompactTreeBooster(max_splits=12, new_cut_penalty=penalty,
                                              validation_fraction=0).fit(X, y)
    plain, reuse = make(0.0), make(2.0)
    assert max(plain.n_splits_, reuse.n_splits_) <= 12
    assert reuse.n_rounds_ > plain.n_rounds_ > 0  # boosting an existing tree again is free
    mixed = CompactTreeBooster(max_splits=20, depth="auto").fit(X, y)
    grown = CompactTreeBooster(max_splits=20, depth=1, grow_top=3, max_depth=3).fit(X, y)
    assert max(len(conditions) for _, conditions, _ in grown.rules()) > 1  # stumps that grew
    for model in (reuse, mixed, grown):
        trees = [[(f, c) for f, c in zip(t["feature_name"], t["threshold"]) if f]
                 for t in model.get_trees()]
        assert len(trees) == len({str(t) for t in trees})
        # a single cut that is also the root of a larger tree is paid only there
        roots = [t[0] for t in trees if len(t) > 1]
        assert not [t for t in trees if len(t) == 1 and t[0] in roots]


def test_compact_without_a_budget_is_boosting():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(1500, 8))
    y = (rng.random(1500) < sigmoid(np.sin(2 * X).sum(axis=1))).astype(int)
    model = CompactTreeBooster(max_splits=None, depth=1, new_cut_penalty=0.0, max_rounds=120,
                               learning_rate=0.5, validation_fraction=0).fit(X, y)
    assert model.n_rounds_ == 120 and model.n_splits_ > 64  # more structures than it has room for
    rate, value = 0.5, np.full(1500, np.log(y.mean() / (1 - y.mean())))
    for _ in range(120):  # the same boosting written with scikit-learn's cuts
        p = sigmoid(value)
        g, h = p - y, p * (1 - p)
        best = max((score(g[left], h[left], 1.0) + score(g[~left], h[~left], 1.0), j, t)
                    for j in range(8) for t in model.bin_edges_[j]
                    for left in [X[:, j] <= t] if 20 <= left.sum() <= 1480)
        left = X[:, best[1]] <= best[2]
        for side in (left, ~left):
            value[side] -= rate * g[side].sum() / (h[side].sum() + 1.0)
    np.testing.assert_allclose(model.decision_function(X), value, atol=1e-6)


def test_the_screening_ranks_the_signal_first():
    X, y = credit(3000)
    X["noise"] = np.random.default_rng(3).normal(size=len(X))
    found = screen_features(X, y, n_boot=20, top_k=1)
    assert found["gain"].argmax() == found["rank_mean"].argmin() == 0 != 3
    assert found["top_k_freq"][0] > 0.8 and found["rank_mean"][3] > 3


def test_the_signal_is_found_among_many_features():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(3000, 140))
    y = (rng.random(3000) < sigmoid(3 * np.sign(X[:, 90] * X[:, 7]) + X[:, 30])).astype(int)
    pytest.importorskip("lightgbm")  # screens the pairs by its importances
    for model in (AdditiveTreeBooster(max_rounds=30), SumOfOptimalTrees(n_trees=3),
                  SumOfOptimalTrees(n_trees=1, depth=3), CompactTreeBooster(max_splits=9)):
        model.fit(X[:2000], y[:2000])
        assert log_loss(y[2000:], model.decision_function(X[2000:])) < 0.45, model


def test_a_rare_class_does_not_blow_up_the_leaves():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30000, 4))
    y = (rng.random(30000) < sigmoid(-7 + 4 * (X[:, 0] > 1.5) + 3 * (X[:, 1] > 1))).astype(int)
    for model in (BudgetClassifier(4),
                  SumOfOptimalTrees(n_trees=1, depth=2, extra_stumps=1, max_delta_step=4.0)):
        margin = model.fit(X, y).decision_function(X)
        assert np.abs(margin).max() < 25
        assert np.median(margin[y == 1]) > np.quantile(margin[y == 0], 0.9)


@pytest.mark.parametrize("name", SUMS)
def test_a_row_without_weight_does_not_exist(name):
    X, y = credit(1500)
    junk = pd.DataFrame(-1000.0, index=range(4000), columns=X.columns)
    w = np.r_[np.random.default_rng(1).uniform(0.5, 2, 1500), np.zeros(4000)]
    alone = SUMS[name]().fit(X, y, sample_weight=w[:1500])
    joined = SUMS[name]().fit(pd.concat([X, junk]), np.r_[y, np.ones(4000, int)], sample_weight=w)
    np.testing.assert_array_equal(joined.decision_function(X), alone.decision_function(X))


@pytest.mark.parametrize("kind", ["text", "category", "dates"])
def test_a_category_without_weight_does_not_exist(kind):
    X, y = credit(1500, kind=kind)
    junk = pd.DataFrame({c: [-1000.0, np.nan] * 2000 for c in X.columns[:3]})
    for c in X.columns[3:]:
        junk[c] = [f"junk {k % 300}" for k in range(4000)]
    every = pd.concat([X.astype({"city": object}), junk], ignore_index=True)
    if kind == "category":
        every["city"] = every["city"].astype("category")
    w = np.r_[np.random.default_rng(1).uniform(0.5, 2, 1500), np.zeros(4000)]
    alone = BudgetClassifier(12).fit(X, y, sample_weight=w[:1500])
    for table in (every, every.to_numpy(dtype=object)):
        joined = BudgetClassifier(12).fit(table, np.r_[y, np.ones(4000, int)], sample_weight=w)
        same = X if table is every else X.to_numpy(dtype=object)
        np.testing.assert_array_equal(joined.decision_function(same), alone.decision_function(X))
        names = list(X.columns)
        assert joined.to_dict(feature_names=names) == alone.to_dict(feature_names=names)


def test_weights_and_soft_targets_mean_what_they_say():
    X, y = _coarse(2, n=300)
    model = lambda: InterleavedTreeClassifier(max_splits=5, lam=1.0, min_weight=5)
    times = np.random.default_rng(0).integers(1, 4, 300)
    repeated = model().fit(X.loc[X.index.repeat(times)], y.repeat(times))
    np.testing.assert_allclose(model().fit(X, y, sample_weight=times).decision_function(X),
                               repeated.decision_function(X), atol=1e-9)
    np.testing.assert_allclose(model().fit(X, y, y_soft=y.astype(float)).decision_function(X),
                               model().fit(X, y).decision_function(X))


@pytest.mark.parametrize("kind", ["numeric", "text"])
def test_the_model_does_not_depend_on_the_number_of_threads(kind):
    X, y = credit(60_000, kind=kind)  # enough rows for every parallel path
    w = np.random.default_rng(2).uniform(0.2, 3, len(X))
    fits, threads = [], numba.get_num_threads()
    for n in (1, max(1, threads // 2), threads):
        numba.set_num_threads(n)
        try:
            model = BudgetClassifier(12).fit(X, y, w)
            fits.append((model.explain(precision=17), model.refit_leaves(X, y).explain(precision=17)))
        finally:
            numba.set_num_threads(threads)
    assert fits[0] == fits[1] == fits[2]


@pytest.mark.parametrize("kind", ["numeric", "text", "dates"])
@pytest.mark.parametrize("limits", [{}, dict(min_weight=0.0),
                                    dict(min_weight=0.0, cat_smooth=0.0, min_cat_weight=0.0)])
def test_a_model_without_penalty_can_be_fitted_and_refitted(kind, limits):
    X, y = credit(kind=kind)
    model = InterleavedTreeClassifier(max_splits=6, lam=0.0, categorical_features="auto",
                                      **limits).fit(X, y)
    assert np.isfinite(model.decision_function(X)).all()
    model.cut_alternatives(X, y, 0, 0)
    before = log_loss(y, model.decision_function(X))
    assert model.n_splits_ == 6
    assert log_loss(y, model.refit_leaves(X, y, lam=0.0).decision_function(X)) <= before


def test_noise_and_constant_columns_are_not_used():
    X, y = credit(4000)
    X["constant"], X["empty"] = 7.0, np.nan
    rng = np.random.default_rng(5)
    X["id"] = [f"id_{k}" for k in rng.integers(0, 150, len(X))]
    used = set(cuts_of(BudgetClassifier(8).fit(X, y)))
    assert used <= {"age", "debt ratio", 'in"come'}
