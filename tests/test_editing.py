"""Edits do what they say, and the leaves that follow are the right ones."""

import copy

import numpy as np
import pytest
from support import SUMS, assert_outputs_agree, credit, fit_categorical, log_loss, score, sigmoid

from bettertrees import BudgetClassifier, InterleavedTreeClassifier


@pytest.fixture
def fitted():
    X, y = credit()
    return BudgetClassifier(8).fit(X, y), X, y


@pytest.fixture(params=["numeric", "text", "integer"])
def any_model(request):
    if request.param == "numeric":
        X, y = credit()
        return BudgetClassifier(8).fit(X, y), X, y
    return fit_categorical(request.param)


def test_adding_moving_and_removing_cuts(fitted):
    model, X, _ = fitted
    base, cuts = model.decision_function(X), model.n_splits_
    tree, used = model.add_stump("age", 0.5, -1.0, 2.0)
    assert abs(used - 0.5) < 0.3  # cuts snap to a bin edge
    np.testing.assert_allclose(model.decision_function(X) - base, np.where(X["age"] <= used, -1, 2))
    left, right, _ = model.split_leaf(tree, 2, 'in"come', 0.0)
    np.testing.assert_allclose(model.decision_function(X) - base, np.where(X["age"] <= used, -1, 2))
    model.set_leaf_value(tree, right, 5.0)
    rich = (X["age"] > used) & (X['in"come'] > 0.3)
    np.testing.assert_allclose((model.decision_function(X) - base)[rich], 5.0)
    moved = model.set_cut(tree, 0, "age", -1.0)
    np.testing.assert_allclose((model.decision_function(X) - base)[X["age"] <= moved], -1.0)
    assert model.n_splits_ == cuts + 2
    model.drop_tree(tree)
    np.testing.assert_allclose(model.decision_function(X), base)


def test_pruning_with_data_keeps_the_average_score(any_model):
    model, X, _ = any_model
    tree, node = _nested_cut(model)
    for at in (node, 0):  # a cut inside the tree, then the whole tree
        before, cuts = model.predict_contributions(X)[:, tree], model.n_splits_
        model.prune(tree, at, X)
        after = model.predict_contributions(X)[:, tree]
        changed = after != before if at else np.ones(len(X), dtype=bool)
        assert changed.sum() > 0 and model.n_splits_ < cuts
        np.testing.assert_allclose(after[changed], before[changed].mean())


def test_merging_equal_trees_keeps_the_scores(any_model):
    model, X, _ = any_model
    name = X.columns[-1]
    cut = ["a", "b"] if name == "city" and isinstance(X[name].iloc[0], str) else X[name].iloc[3]
    for order in ((1, 2), (2, 1)):  # the same tree, grown in two orders
        tree, _ = model.add_stump(name, cut, 0.1, 0.2)
        for leaf in order:
            model.split_leaf(tree, leaf, "age", 0.0)
        for leaf in (3, 4, 5, 6):
            model.set_leaf_value(tree, leaf, 0.1 * leaf)
    before, trees = model.decision_function(X), len(model.get_trees())
    assert model.merge_duplicates() == 1
    assert len(model.get_trees()) == trees - 1
    np.testing.assert_allclose(model.decision_function(X), before)


def test_refitted_leaves_are_the_observed_rates(any_model):
    # one tree without penalty: the best leaf is the rate of its own rows
    model, X, y = any_model
    while len(model.get_trees()) > 1:
        model.drop_tree(len(model.get_trees()) - 1)
    leaf = model.decision_function(X)
    model.refit_leaves(X, y, lam=1e-9, sweeps=60)
    p = model.predict_proba(X)[:, 1]
    for v in np.unique(leaf):
        assert p[leaf == v] == pytest.approx(np.clip(y[leaf == v].mean(), 1e-6, 1), abs=1e-4)


def test_a_refit_keeps_the_penalty_of_the_fit_even_when_it_is_zero():
    X, y = credit(200)
    fit = lambda: InterleavedTreeClassifier(max_splits=4, lam=0.0).fit(X, y)
    score_with = lambda **lam: fit().refit_leaves(X, y, sweeps=2, **lam).decision_function(X)
    np.testing.assert_array_equal(score_with(), score_with(lam=0.0))
    assert np.abs(score_with() - score_with(lam=1.0)).max() > 1e-4
    model = fit()
    assert (model.cut_alternatives(X, y, 0, 0, sweeps=1)
            == model.cut_alternatives(X, y, 0, 0, sweeps=1, lam=0.0))


@pytest.mark.parametrize("kind, column, cut", [
    ("numeric", "age", 0.0), ("numeric", "age", -np.inf), ("text", "age", 0.0),
    ("dates", "when", "2024-0600000"), ("dates", "when", -np.inf)])
def test_a_branch_no_row_reaches_can_be_read_and_exported(kind, column, cut):
    X, y = credit(kind=kind)
    model = BudgetClassifier(4).fit(X, y)
    tree, _ = model.add_stump(column, cut, 0.1, 0.2)
    model.split_leaf(tree, 2, column, -np.inf)  # "is missing", where missing never arrives
    assert any(f"{column} is missing" in c for k, conds, _ in model.rules() if k == tree
               for c in conds)
    assert "inf" not in model.explain() + model.to_sql()
    assert_outputs_agree(model, X)


@pytest.mark.parametrize("name", SUMS)
def test_refitting_does_not_hurt_the_training_loss(name):
    X, y = credit()
    model = SUMS[name]().fit(X, y)
    before = log_loss(y, model.decision_function(X))
    model.refit_leaves(X, y, lam=1e-6, sweeps=10)
    assert log_loss(y, model.decision_function(X)) <= before + 1e-9


def test_a_partial_refit_leaves_the_other_trees_alone(fitted):
    model, X, y = fitted
    before, base = model.predict_contributions(X), model.base_margin_
    model.refit_leaves(X, y, trees=[0], refit_base=False, lam=1e-6)
    after = model.predict_contributions(X)
    np.testing.assert_array_equal(after[:, 1:], before[:, 1:])
    assert model.base_margin_ == base and not np.allclose(after[:, 0], before[:, 0])


@pytest.mark.parametrize("how", ["refit", "enforce"])
def test_monotone_sums_are_monotone_and_violations_are_found(any_model, how):
    model, X, y = any_model
    model.add_stump("age", 0.0, 0.8, -0.8)  # a clear violation
    assert model.monotone_violations("age")
    if how == "refit":
        model.refit_leaves(X, y, monotone={"age": 1, 'in"come': -1})
    else:
        model.enforce_monotone({"age": 1, 'in"come': -1})
    assert not model.monotone_violations("age")
    assert not model.monotone_violations('in"come', increasing=False)
    for name, sign in (("age", 1), ('in"come', -1)):
        rows = X.iloc[:100].copy()
        grid = []
        for v in np.linspace(-3, 3, 30):
            rows[name] = v
            grid.append(model.decision_function(rows))
        assert (sign * np.diff(grid, axis=0) >= -1e-9).all()


def test_a_constraint_moves_only_what_violates_it():
    X, y = credit(500)
    model = InterleavedTreeClassifier(max_splits=0).fit(X, y)
    tree, _ = model.add_stump("age", 0.0)
    for side, values in ((1, (2.0, 1.0)), (2, (3.0, 1.5))):  # up in age, down in income
        left, right, _ = model.split_leaf(tree, side, 'in"come', 0.0)
        model.set_leaf_value(tree, left, values[0]).set_leaf_value(tree, right, values[1])
    before = model.decision_function(X)
    model.enforce_monotone({"age": 1, 'in"come': -1})
    np.testing.assert_array_equal(model.decision_function(X), before)
    model.enforce_monotone({"age": -1})
    assert len(np.unique(model.decision_function(X))) == 2  # each pair met at its mean
    np.testing.assert_allclose(np.unique(model.decision_function(X)) - model.base_margin_,
                               [1.25, 2.5])
    # a 4-leaf reversed chain must collapse to its exact unweighted mean, not a distorted step
    chain = InterleavedTreeClassifier(max_splits=0).fit(X, y)
    t, _ = chain.add_stump("age", 0.0)
    l1, l2, _ = chain.split_leaf(t, 1, "age", -1.0)
    r1, r2, _ = chain.split_leaf(t, 2, "age", 1.0)
    for leaf, val in zip((l1, l2, r1, r2), (10.0, 5.0, 2.0, 1.0)):
        chain.set_leaf_value(t, leaf, val)
    chain.enforce_monotone({"age": 1})
    assert not chain.monotone_violations("age")
    np.testing.assert_allclose(chain.decision_function(X) - chain.base_margin_, 4.5, atol=1e-9)


def test_alternatives_of_a_cut_can_be_applied_by_hand(any_model):
    model, X, y = any_model
    tree, node = _nested_cut(model)
    before = model.decision_function(X)
    found = model.cut_alternatives(X, y, tree, node, epsilon=1.0)
    np.testing.assert_array_equal(model.decision_function(X), before)  # only a question
    assert sum(r["current"] for r in found) == 1 and len(found) > 1
    assert [r["loss"] for r in found] == sorted(r["loss"] for r in found)
    for r in found:
        other = copy.deepcopy(model)
        other.set_cut(tree, node, r["feature_name"], r["threshold"])
        other.refit_leaves(X, y, sweeps=3)
        assert log_loss(y, other.decision_function(X)) == pytest.approx(r["loss"], abs=1e-9)
    # held-out scoring refits on (X_tr, y_tr) and measures loss on (X_val, y_val)
    mid = len(X) // 2
    held = model.cut_alternatives(X.iloc[:mid], y[:mid], tree, node,
                                  X_val=X.iloc[mid:], y_val=y[mid:], epsilon=1.0)
    for r in held:
        other = copy.deepcopy(model)
        other.set_cut(tree, node, r["feature_name"], r["threshold"])
        other.refit_leaves(X.iloc[:mid], y[:mid], sweeps=3)
        assert log_loss(y[mid:], other.decision_function(X.iloc[mid:])) == pytest.approx(
            r["loss"], abs=1e-9)


def test_an_alternative_is_the_best_cut_for_the_rows_of_the_node():
    X, y = credit(1500)
    X = X.round(0).fillna(-9.0)  # few values: every cut can be tried
    model = InterleavedTreeClassifier(max_splits=0).fit(X, y)
    tree, used = model.add_stump("age", 0.0)
    model.split_leaf(tree, 2, "debt ratio", 0.0)
    model.refit_leaves(X, y)
    lam, inside = 1.0, (X["age"] > used).to_numpy()
    p = sigmoid(np.full(len(X), model.base_margin_))  # what the other trees say: nothing
    g, h = (p - y)[inside], (p * (1 - p))[inside]
    for r in model.cut_alternatives(X, y, tree, 2, epsilon=9.0, lam=lam, min_weight=0.0):
        if not r["current"]:
            column = X.loc[inside, r["feature_name"]].to_numpy()
            gain = {t: score(g[column <= t], h[column <= t], lam)
                    + score(g[column > t], h[column > t], lam) for t in np.unique(column)[:-1]}
            chosen = max(t for t in gain if t <= r["threshold"])
            assert gain[chosen] == pytest.approx(max(gain.values()))


def test_impossible_edits_are_refused(fitted):
    model, _, _ = fitted
    for error, call in ((ValueError, lambda: model.set_leaf_value(0, 0, 1.0)),
                        (ValueError, lambda: model.prune(0, _leaf(model))),
                        (ValueError, lambda: model.split_leaf(0, 0, "age", 0.0)),
                        (IndexError, lambda: model.drop_tree(99)),
                        (KeyError, lambda: model.set_cut(0, 0, "salary", 1.0))):
        with pytest.raises(error):
            call()


def _nested_cut(model):
    """(tree, node) of a cut that is not a root."""
    return next((k, i) for k, t in enumerate(model.get_trees())
                for i, c in enumerate(t["children_left"]) if i and c != -1)


def _leaf(model):
    return int(np.flatnonzero(model.get_trees()[0]["children_left"] == -1)[0])


def test_a_model_can_be_grown_by_hand_from_nothing():
    X, y = credit(500)
    model = InterleavedTreeClassifier(max_splits=0).fit(X, y)
    model.add_stump("age", 0.0)
    model.refit_leaves(X, y)
    assert log_loss(y, model.decision_function(X)) < log_loss(y, np.full(500, model.base_margin_))
    # refit_leaves respects max_delta_step on a pure leaf
    X_pure = np.linspace(-3, 3, 400).reshape(-1, 1)
    y_pure = (X_pure[:, 0] > 2.5).astype(int)
    capped = BudgetClassifier(4).fit(X_pure, y_pure)
    before = np.array([np.max(np.abs(t.value)) for t in capped.trees_])
    capped.refit_leaves(X_pure, y_pure, lam=0.0, sweeps=1)
    after = np.array([np.max(np.abs(t.value)) for t in capped.trees_])
    assert np.all(after - before <= capped.max_delta_step + 1e-9)
