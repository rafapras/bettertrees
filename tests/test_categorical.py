"""What is particular to columns of categories and of text."""

import numpy as np
import pandas as pd
import pytest
from support import assert_outputs_agree, credit, fit_categorical, log_loss, sigmoid

from bettertrees import (
    BudgetClassifier,
    CategoricalInterleavedTreeClassifier,
    InterleavedTreeClassifier,
)


def test_missing_is_information_and_a_new_category_is_not():
    rng = np.random.default_rng(77)
    city = pd.Series(rng.choice(list("ABCD"), 2000), dtype=object)
    missing = rng.random(2000) < 0.1
    city[missing] = None
    X = pd.DataFrame({"city": city, "z": rng.normal(size=2000)})
    y = (rng.random(2000) < sigmoid(np.where(missing, 3.0, -2.0))).astype(int)
    probe = pd.DataFrame({"city": [None, "A", "never seen"], "z": 0.0})
    gone, known, new = BudgetClassifier(4).fit(X, y).predict_proba(probe)[:, 1]
    assert gone > 0.7 and new < 0.3 and abs(new - known) < 0.1


def test_near_unique_text_is_read_in_order():
    model, X, y = fit_categorical("dates", n=3000)
    assert "when" in model.explain()
    late = X.iloc[:200].assign(when="2024-0900000")
    early = X.iloc[:200].assign(when="2024-0100000")
    assert (model.decision_function(late) - model.decision_function(early)).mean() > 1.0
    unordered = CategoricalInterleavedTreeClassifier(max_splits=10, min_cat_coverage=0.0).fit(X, y)
    assert log_loss(y, model.decision_function(X)) < log_loss(y, unordered.decision_function(X))


def test_the_type_of_a_column_does_not_change_the_score():
    model, X, _ = fit_categorical("category")
    np.testing.assert_array_equal(model.decision_function(X.assign(city=X["city"].astype(object))),
                                  model.decision_function(X))
    fewer = X[X["city"].isin(["b", "e"])]  # the same names under other codes
    recoded = fewer.assign(city=fewer["city"].cat.remove_unused_categories())
    np.testing.assert_array_equal(model.decision_function(recoded), model.decision_function(fewer))


@pytest.mark.parametrize("kind", ["numeric", "text", "integer", "dates"])
def test_no_leaf_is_smaller_than_the_minimum(kind):
    X, y = credit(1500, kind=kind)
    spec = ["city"] if kind == "integer" else "auto"
    model = InterleavedTreeClassifier(max_splits=20, lam=0.1, min_weight=60,
                                      categorical_features=spec).fit(X, y)
    leaves = model.predict_contributions(X).T
    assert max(len(np.unique(k)) for k in leaves) > 2
    assert min(np.unique(k, return_counts=True)[1].min() for k in leaves) >= 60


def test_the_size_of_a_category_list_can_be_capped():
    _, X, y = fit_categorical("text")
    model = CategoricalInterleavedTreeClassifier(max_splits=10, max_subset_size=1).fit(X, y)
    sets = [c["categories"] for t in model.get_trees() for c in t["left_categories"] if c]
    assert sets and all(min(len(s), 6 - len(s)) <= 1 for s in sets)


def test_a_cut_can_be_written_as_a_set_of_categories():
    model, X, y = fit_categorical("text")
    base = model.decision_function(X)
    tree, _ = model.add_stump("city", ["b", "a"], 1.0, 0.0)
    effect = lambda: model.decision_function(X) - base
    np.testing.assert_allclose(effect(), X["city"].isin(["a", "b"]), atol=1e-12)
    assert model.set_cut(tree, 0, "city", {None, "c"}) == ["c", None]
    np.testing.assert_allclose(effect(), (X["city"] == "c") | X["city"].isna(), atol=1e-12)
    for wrong in (["a", "zzz"], []):
        with pytest.raises(ValueError):
            model.set_cut(tree, 0, "city", wrong)
    with pytest.raises(ValueError, match="categorical"):
        model.refit_leaves(X, y, monotone={"city": 1})


def test_a_cut_on_ordered_text_is_written_as_text():
    model, X, _ = fit_categorical("dates")
    base = model.decision_function(X)
    tree, used = model.add_stump("when", "2024-0600000", 1.0, 0.0)
    np.testing.assert_allclose(model.decision_function(X) - base, X["when"] <= used, atol=1e-12)
    assert any(used in c for k, conds, _ in model.rules() if k == tree for c in conds)
    X = X.assign(when=X["when"].where(np.arange(len(X)) % 7 > 0, None))
    base = model.decision_function(X)
    tree, used = model.add_stump("when", -np.inf, 1.0, 0.0)  # -inf: the cut "is missing"
    assert used == -np.inf
    np.testing.assert_allclose(model.decision_function(X) - base, X["when"].isna(), atol=1e-12)
    assert_outputs_agree(model, X)


def test_the_model_has_one_behaviour_under_its_three_names():
    X, y = credit(kind="text")
    by_name = CategoricalInterleavedTreeClassifier(max_splits=8, max_delta_step=4.0).fit(X, y)
    for model in (BudgetClassifier(8), InterleavedTreeClassifier(
            max_splits=8, max_delta_step=4.0, categorical_features="auto")):
        assert model.fit(X, y).explain() == by_name.explain()
        np.testing.assert_array_equal(model.decision_function(X), by_name.decision_function(X))
    # codes are numbers unless the user says otherwise
    codes = X.assign(city=X["city"].fillna("z").map(ord).astype("category"))
    plain = InterleavedTreeClassifier(max_splits=8).fit(codes, y)
    np.testing.assert_array_equal(
        plain.decision_function(codes),
        InterleavedTreeClassifier(max_splits=8).fit(codes.astype(float), y).decision_function(codes))


def test_numeric_data_gives_the_plain_model():
    X = np.random.default_rng(0).normal(size=(800, 3))
    y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int)
    np.testing.assert_array_equal(
        CategoricalInterleavedTreeClassifier(max_splits=8).fit(X, y).decision_function(X),
        InterleavedTreeClassifier(max_splits=8).fit(X, y).decision_function(X))
