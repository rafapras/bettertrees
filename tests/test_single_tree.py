"""The single tree, judged by scikit-learn's and by its own second engine."""

import re
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from bettertrees import FastDecisionTreeClassifier, FastDecisionTreeClassifierCV
from bettertrees.experimental import PrecisionTreeClassifier


def _data(seed=0, n=500, classes=2, missing=True, coarse=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    if coarse:
        X = np.round(2 * X)
    signal = X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=n)
    y = np.digitize(signal, np.quantile(signal, np.arange(1, classes) / classes))
    if missing:
        X[rng.random(X.shape) < 0.08] = np.nan
    return X, y, rng.uniform(0.2, 2.0, n)


GROWTH = [dict(max_depth=5), dict(max_leaf_nodes=12), dict(max_depth=6, min_samples_leaf=9),
          dict(max_depth=5, min_impurity_decrease=0.01)]


@pytest.mark.parametrize("params", GROWTH, ids=str)
def test_the_exact_engine_is_the_tree_scikit_learn_grows(params):
    for seed in range(6):
        X, y, w = _data(seed, classes=2 + seed % 2, missing=seed % 3 > 0)
        ours = FastDecisionTreeClassifier(
            splitter="exact", **{"min_samples_leaf": 1, **params}).fit(X, y, w)
        # scikit-learn breaks ties between cuts at random: ours is one of its trees
        theirs = (DecisionTreeClassifier(random_state=r, **params).fit(X, y, w) for r in range(12))
        theirs = next((t for t in theirs if np.allclose(
            ours.predict_proba(X), t.predict_proba(X), rtol=0, atol=1e-9)), None)
        assert theirs is not None
        # two features can tie deep in the tree: compare the rest where they do not
        ours.set_params(max_depth=2).fit(X, y, w)
        theirs.set_params(max_depth=2).fit(X, y, w)
        assert ours.get_n_leaves() == theirs.get_n_leaves()
        np.testing.assert_allclose(ours.feature_importances_, theirs.feature_importances_)


@pytest.mark.parametrize("params", [*GROWTH, dict(max_depth=6, max_feature_repeats=1)], ids=str)
def test_the_histogram_engine_finds_the_same_tree_when_bins_hold_every_value(params):
    for seed in range(4):
        X, y, w = _data(seed, classes=2 + seed % 2, coarse=True, n=1500)
        params = {"min_samples_leaf": 3, "random_state": 0, **params}
        exact = FastDecisionTreeClassifier(splitter="exact", **params).fit(X, y, w)
        for options in (dict(search_stopping="off"), dict(search_stopping="bound", n_jobs=2)):
            hist = FastDecisionTreeClassifier(max_bins=255, **options, **params).fit(X, y, w)
            np.testing.assert_allclose(hist.predict_proba(X), exact.predict_proba(X), atol=1e-12)


def test_speed_options_do_not_change_the_tree():
    # few values and no depth limit: children of equal size, where reuse once went wrong
    for seed in range(4):
        X, y, _ = _data(seed, n=3000, coarse=seed % 2 == 0)
        base = dict(min_samples_leaf=3, random_state=0)
        plain = FastDecisionTreeClassifier(**base, search_stopping="off").fit(X, y)
        for options in (dict(reuse_parent_histograms=True), dict(n_jobs=64),
                        dict(reuse_parent_histograms=True, n_jobs=2, search_stopping="bound")):
            if options.get("reuse_parent_histograms"):
                with pytest.warns(FutureWarning, match="reuse_parent_histograms"):
                    got = FastDecisionTreeClassifier(**base, **options).fit(X, y).predict_proba(X)
            else:
                got = FastDecisionTreeClassifier(**base, **options).fit(X, y).predict_proba(X)
            np.testing.assert_array_equal(got, plain.predict_proba(X))


@pytest.mark.parametrize("splitter", ["hist", "exact"])
def test_leaf_estimates_on_an_example_done_by_hand(splitter):
    X, y, w = np.array([[0.0], [0], [1], [1]]), [0, 0, 1, 1], [2.0, 1, 1, 1]
    tree = lambda **kw: FastDecisionTreeClassifier(
        splitter=splitter, max_depth=1, min_samples_leaf=1, **kw).fit(X, y, w).predict_proba(X)[:, 1]
    np.testing.assert_allclose(tree(), [0, 0, 1, 1])
    # prior 2/5 worth 2 rows: (0 + .8) / (3 + 2) and (2 + .8) / (2 + 2)
    np.testing.assert_allclose(tree(leaf_smoothing=2.0), [0.16, 0.16, 0.7, 0.7])
    # a constraint that already holds changes nothing
    np.testing.assert_allclose(tree(leaf_smoothing=2.0, monotonic_cst=[1]), [0.16, 0.16, 0.7, 0.7])
    # one step from the root (mass 5): 2/5 + (p - 2/5) / (1 + 5/5)
    np.testing.assert_allclose(tree(leaf_shrinkage=5.0), [0.2, 0.2, 0.7, 0.7])
    # the cut lowers the Gini impurity by .48
    np.testing.assert_allclose(tree(ccp_alpha=0.47), [0, 0, 1, 1])
    np.testing.assert_allclose(tree(ccp_alpha=0.49), [0.4] * 4)


@pytest.mark.parametrize("splitter", ["hist", "exact"])
def test_monotone_trees_are_monotone_everywhere(splitter):
    axis = np.linspace(-3, 3, 25)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        X, y = rng.normal(size=(150, 2)), rng.integers(0, 2, 150)
        tree = FastDecisionTreeClassifier(splitter=splitter, max_depth=4, min_samples_leaf=3,
                                          monotonic_cst=[1, -1], leaf_smoothing=1.0,
                                          ccp_alpha=0.001 * (seed % 2)).fit(X, y)
        p = tree.predict_proba([[a, b] for a in axis for b in axis])[:, 1].reshape(25, 25)
        assert (np.diff(p, axis=0) >= -1e-12).all() and (np.diff(p, axis=1) <= 1e-12).all()
        # weighted L2 isotonic projection preserves the training mean probability (no upward bias)
        unsmoothed = FastDecisionTreeClassifier(splitter=splitter, max_depth=4, min_samples_leaf=3,
                                                monotonic_cst=[1, 0]).fit(X, y)
        assert unsmoothed.predict_proba(X)[:, 1].mean() == pytest.approx(y.mean(), abs=1e-9)


@pytest.mark.parametrize("splitter", ["hist", "exact"])
def test_the_unit_of_the_weights_does_not_matter(splitter):
    X, y, w = _data(0)
    tree = lambda w: FastDecisionTreeClassifier(
        splitter=splitter, min_samples_leaf=5, random_state=0).fit(X, y, w).predict_proba(X)
    for unit in (2.0**-540, 2.0**540):  # their squares are 0 and infinity
        np.testing.assert_array_equal(tree(w * unit), tree(w))
    # the smallest floats keep few digits, but equal weights are still equal
    np.testing.assert_array_equal(tree(np.full(len(X), 1e-320)), tree(np.ones(len(X))))


def test_a_repeat_limit_holds_on_every_path():
    X = np.arange(16.0).reshape(-1, 1)
    y = ((X[:, 0] >= 4) & (X[:, 0] < 12)).astype(int)
    leaves = [FastDecisionTreeClassifier(max_depth=3, min_samples_leaf=1, max_feature_repeats=r)
              .fit(X, y).get_n_leaves() for r in (1, 2)]
    assert leaves == [2, 3]  # one feature: an interval needs it twice


@pytest.mark.parametrize("make", [
    FastDecisionTreeClassifier, partial(FastDecisionTreeClassifier, splitter="exact"),
    partial(FastDecisionTreeClassifier, max_feature_repeats=1),  # each engine scans on its own
    partial(PrecisionTreeClassifier, positive_class=1),
    partial(PrecisionTreeClassifier, positive_class=1, splitter="exact"),
], ids=["hist", "exact", "repeats", "precision", "precision_exact"])
def test_no_leaf_is_smaller_than_the_minimum(make):
    for seed in range(4):
        X, y, _ = _data(seed)
        X[4:, 3], y[:4] = np.nan, 1 - y[4:].min()  # four present values, too few for a leaf
        tree = make(min_samples_leaf=5).fit(X, y)
        assert np.unique(tree.apply(X), return_counts=True)[1].min() >= 5
    X = np.r_[np.full(20, np.nan), np.zeros(3)].reshape(-1, 1)
    y = np.isfinite(X[:, 0]).astype(int)
    assert make(min_samples_leaf=5).fit(X, y).get_n_leaves() == 1
    assert make(min_samples_leaf=3).fit(X, y).get_n_leaves() == 2


def test_a_value_that_repeats_a_lot_gets_a_bin_of_its_own():
    X = np.r_[np.arange(100.0), np.full(300, 50.0)].reshape(-1, 1)
    y = (X[:, 0] == 50).astype(int)
    tree = FastDecisionTreeClassifier(max_bins=6, max_leaf_nodes=3).fit(X, y)
    assert (tree.predict(X) == y).all()


def test_the_cv_scores_are_those_of_the_trees_it_compares():
    X, y, _ = _data(3, n=900, classes=3)
    search = FastDecisionTreeClassifierCV(leaves_grid=(2, 5, 9), shrinkage_grid=(1.0, 50.0),
                                          cv=3, random_state=4).fit(X, y)
    expected = np.zeros((3, 2))
    for fit, val in StratifiedKFold(3, shuffle=True, random_state=4).split(X, y):
        for i, leaves in enumerate((2, 5, 9)):
            for j, shrinkage in enumerate((1.0, 50.0)):
                tree = FastDecisionTreeClassifier(max_leaf_nodes=leaves, leaf_shrinkage=shrinkage,
                                                  min_samples_leaf=5).fit(X[fit], y[fit])
                expected[i, j] += log_loss(y[val], tree.predict_proba(X[val])) / 3
    np.testing.assert_allclose(search.cv_scores_, expected)


def test_the_cv_needs_as_many_rows_per_class_as_folds():
    X = np.arange(24.0).reshape(-1, 1)
    for rare, fits in ((3, True), (2, False)):
        y = (np.arange(24) < rare).astype(int)
        search = FastDecisionTreeClassifierCV(leaves_grid=(2,), min_samples_leaf=1, cv=3)
        if fits:
            assert (search.fit(X, y).predict(X) == y).all()
        else:
            with pytest.raises(ValueError, match="at least cv rows"):
                search.fit(X, y)


def test_the_cv_spends_leaves_on_signal_and_not_on_noise():
    X, y, _ = _data(5, n=1500)
    noise = np.random.default_rng(0).permutation(y)
    fit = lambda t: FastDecisionTreeClassifierCV(random_state=0).fit(X, t)
    signal, nothing = fit(y), fit(noise)
    assert nothing.best_params_["max_leaf_nodes"] < signal.best_params_["max_leaf_nodes"]
    assert signal.get_n_leaves() <= signal.best_params_["max_leaf_nodes"]


def test_the_cv_ignores_rows_without_weight_and_keeps_their_class():
    X, y, _ = _data(1, n=600)
    y = np.array(["bad", "good"])[y]
    fit = lambda *a, **k: FastDecisionTreeClassifierCV(leaves_grid=(2, 8), cv=3).fit(*a, **k)
    alone = fit(X, y)
    joined = fit(np.vstack([X, X]), np.r_[y, ["other"] * 600],
                 sample_weight=np.r_[np.ones(600), np.zeros(600)])
    np.testing.assert_array_equal(joined.classes_, ["bad", "good", "other"])
    np.testing.assert_allclose(joined.predict_proba(X)[:, :2], alone.predict_proba(X))


def test_the_text_shows_the_probabilities_the_tree_predicts():
    X, y, _ = _data()
    frame = pd.DataFrame(X, columns=["age", "debt", "income", "late"])
    for model in (FastDecisionTreeClassifier(max_leaf_nodes=9, leaf_shrinkage=10.0),
                  FastDecisionTreeClassifierCV(leaves_grid=(2, 8), cv=3)):
        text = model.fit(frame, y).export_text(precision=8)
        shown = {float(v) for v in re.findall(r"P\(\S+\) = ([0-9.]+)", text)}
        assert {round(p, 8) for p in model.predict_proba(frame)[:, 1]} == shown
        assert "age" in text
