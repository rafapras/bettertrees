"""``rashomon_set``: what is promised of every model, whatever the search finds."""

import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from support import assert_outputs_agree, credit, cuts_of, log_loss, unusual_rows

from bettertrees import (
    BudgetClassifier,
    InterleavedTreeClassifier,
    SumOfOptimalTrees,
    rashomon_set,
)


@pytest.fixture(scope="module", params=["numeric", "text"])
def case(request):
    X, y = credit(4000, kind=request.param)
    X["twin"] = X["age"] + 0.3 * np.random.default_rng(1).normal(size=len(X))
    model = BudgetClassifier(8).fit(X[:2000], y[:2000])
    return model, (X[:2000], y[:2000], X[2000:3000], y[2000:3000]), X[3000:], y[3000:]


@pytest.fixture(scope="module")
def found(case):
    return rashomon_set(case[0], *case[1], epsilon=0.02, n_moves=120)


def test_members_are_different_models_as_good_and_as_small(case, found):
    model, (_, _, X_val, y_val), X, _ = case
    reference = log_loss(y_val, model.decision_function(X_val))
    table = found.summary()
    assert len(found) > 5
    for m, delta in zip(found, table["delta"]):
        assert log_loss(y_val, m.decision_function(X_val)) / reference - 1 == pytest.approx(delta)
        assert m.n_splits_ <= model.n_splits_
    assert table["delta"].max() <= 0.02 and table["delta"].is_monotonic_increasing
    assert (table["origin"] == "original").sum() == 1
    assert len({tuple(sorted(str(r[:2]) for r in m.rules())) for m in found}) == len(found)
    assert_outputs_agree(found[0], unusual_rows(X))


def test_the_search_is_repeatable_and_leaves_the_model_alone(case, found):
    model, args, X, _ = case
    before = model.decision_function(X)
    again = rashomon_set(model, *args, epsilon=0.02, n_moves=120)
    np.testing.assert_array_equal(again.scores(X), found.scores(X))
    np.testing.assert_array_equal(model.decision_function(X), before)


def test_restrictions_hold_in_every_member(case):
    model, args, X, _ = case
    assert "age" in cuts_of(model)
    without = rashomon_set(model, *args, epsilon=0.2, exclude=["age"], n_moves=40)
    assert len(without) and all("age" not in cuts_of(m) for m in without)
    assert len(rashomon_set(model, *args, epsilon=0.0, exclude=["age", "twin"], n_moves=5)) == 0
    ordered = rashomon_set(model, *args, epsilon=0.1, monotone={"age": 1, "twin": 1}, n_moves=40)
    assert len(ordered) and not any(
        m.monotone_violations(f) for m in ordered for f in ("age", "twin"))
    # opposing monotonicity must not crash removals and every accepted member stays monotone
    flipped = rashomon_set(model, *args, epsilon=0.5, monotone={"age": -1, "twin": -1}, n_moves=20)
    assert not any(m.monotone_violations(f, increasing=False)
                   for m in flipped for f in ("age", "twin"))


def test_members_are_not_larger_than_an_edited_model(case):
    model, args, _, _ = case
    small = copy.deepcopy(model).drop_tree(0)
    assert small.n_splits_ < model.n_splits_
    found = rashomon_set(small, *args, epsilon=0.5, n_moves=20)
    assert len(found) > 1 and all(m.n_splits_ <= small.n_splits_ for m in found)


def test_moves_respect_the_limits_of_the_model():
    X, y = credit(3000, kind="text")
    args = X[:2000], y[:2000], X[2000:], y[2000:]
    model = InterleavedTreeClassifier(max_splits=6, categorical_features="auto",
                                      max_subset_size=1).fit(*args[:2])
    found = rashomon_set(model, *args, epsilon=0.2, n_moves=150, max_shift=1, n_alternatives=1,
                         sweeps=1)
    sets = [c["categories"] for m in found for t in m.get_trees() for c in t["left_categories"] if c]
    assert len(found) > 5 and all(min(len(s), 6 - len(s)) <= 1 for s in sets)
    assert len({tuple(s) for s in sets}) > 2


def test_the_auc_can_be_the_criterion(case):
    model, args, _, _ = case
    found = rashomon_set(model, *args, metric="auc", epsilon=0.005, n_moves=40)
    reference = roc_auc_score(args[3], model.decision_function(args[2]))
    for m in found:
        assert roc_auc_score(args[3], m.decision_function(args[2])) >= reference - 0.005 - 1e-12


def test_decisions_count_the_models_that_select_each_row(case, found):
    X = case[2]
    p = np.array([m.predict_proba(X)[:, 1] for m in found])
    np.testing.assert_allclose(found.decisions(X, threshold=0.4)["selected"], (p >= 0.4).mean(axis=0))
    k = len(X) // 5
    table = found.decisions(X, capacity=0.2)
    assert table["selected"].sum() == pytest.approx(k)
    surely = np.array([[(row >= v).sum() <= k for v in row] for row in p])
    surely_not = np.array([[(row > v).sum() >= k for v in row] for row in p])
    status = np.select([surely.all(axis=0), surely_not.all(axis=0),
                        surely.any(axis=0) & surely_not.any(axis=0)],
                       ["always", "never", "depends"], "tied")
    np.testing.assert_array_equal(table["status"], status)
    pd.testing.assert_index_equal(table.index, X.index)
    rows = np.random.default_rng(0).normal(size=(400, 3))
    y = (rows[:, 0] + rows[:, 1] > 0).astype(int)
    model = InterleavedTreeClassifier(max_splits=3).fit(rows, y)
    plain = rashomon_set(model, rows, y, rows, y, n_moves=5)
    pd.testing.assert_frame_equal(plain.decisions(rows.tolist(), capacity=0.2),
                                  plain.decisions(rows, capacity=0.2))


def test_the_tables_describe_the_members(case, found):
    X, y = case[2], case[3]
    table = found.importance(X)
    used = pd.Series({f: np.mean([f in cuts_of(m) for m in found]) for f in table.index})
    np.testing.assert_allclose(table["used"], used)
    assert (table["min"] <= table["mean"]).all() and (table["mean"] <= table["max"]).all()
    assert table["mean"].sum() == pytest.approx(1)
    kept = found.without("twin")
    assert len(kept) == sum("twin" not in cuts_of(m) for m in found)
    np.testing.assert_allclose(found.evaluate(X, y)["log_loss"],
                               [log_loss(y, m.decision_function(X)) for m in found])
    i = int(found.summary()["new_cuts"].idxmax())
    assert len(found.diff(i)["only_this"]) == found.summary()["new_cuts"][i] > 0
    removed = {f for names in found.removals()["without"] for f in names}
    assert removed == set(cuts_of(case[0]))


def test_wrong_questions_are_refused(case, found):
    model, args, X, _ = case
    for bad in (dict(metric="brier"), dict(epsilon=-1), dict(n_moves=-1), dict(sweeps=0),
                dict(exclude="age")):
        with pytest.raises(ValueError):
            rashomon_set(model, *args, **bad)
    with pytest.raises(KeyError):
        rashomon_set(model, *args, exclude=["nope"])
    for bad in ({}, dict(capacity=0.1, threshold=0.5), dict(capacity=1.0), dict(threshold=1.5)):
        with pytest.raises(ValueError):
            found.decisions(X, **bad)
    numbers = args[0][["age", "twin"]]
    with pytest.raises(TypeError):
        rashomon_set(SumOfOptimalTrees().fit(numbers, args[1]), numbers, args[1], numbers, args[1])


def test_a_cut_on_a_column_that_was_always_missing_does_not_stop_the_search():
    X, y = credit(1200)
    X = X.assign(city=pd.Series([None] * len(X), dtype=object))
    model = BudgetClassifier(3).fit(X[:800], y[:800])
    model.add_stump("city", [None], 0.1, 0.0)
    found = rashomon_set(model, X[:800], y[:800], X[800:], y[800:], epsilon=0.05, n_moves=60)
    assert len(found) > 1


@pytest.mark.parametrize("metric", ["auc", "log_loss"])
def test_the_unit_of_the_validation_weights_does_not_matter(case, metric):
    model, (X, y, X_val, y_val), X_new, y_new = case
    w = np.random.default_rng(3).uniform(0.5, 2, len(y_val))
    search = lambda unit: rashomon_set(model, X, y, X_val, y_val, metric=metric, n_moves=10,
                                       sample_weight_val=w * unit)
    plain = search(1.0)
    for unit in (2.0**-1000, 2.0**660, 2.0**1010):
        other = search(unit)
        pd.testing.assert_frame_equal(other.summary(), plain.summary())
        pd.testing.assert_frame_equal(other.evaluate(X_new, y_new, w * unit),
                                      plain.evaluate(X_new, y_new, w))
