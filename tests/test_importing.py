"""Models of other libraries become a sum with the same score, or are refused."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from support import assert_outputs_agree, credit, unusual_rows

from bettertrees import BudgetClassifier, LightGBMRefitClassifier, as_tree_sum, from_lightgbm


def _lightgbm(**kw):
    return pytest.importorskip("lightgbm").LGBMClassifier(n_estimators=8, num_leaves=4,
                                                          verbose=-1, **kw)


def _xgboost():
    return pytest.importorskip("xgboost").XGBClassifier(n_estimators=6, max_depth=2)


def _catboost():
    return pytest.importorskip("catboost").CatBoostClassifier(
        iterations=8, depth=3, verbose=False, allow_writing_files=False)


@pytest.mark.parametrize("make, missing, atol", [
    (_lightgbm, False, 1e-9),
    (lambda: _lightgbm(min_child_samples=10**6), False, 1e-9),  # no cut at all
    (_xgboost, False, 1e-5),  # its own output is float32
    (_catboost, True, 1e-9),
    (lambda: HistGradientBoostingClassifier(max_iter=6, max_leaf_nodes=4), False, 1e-9),
    (lambda: GradientBoostingClassifier(n_estimators=6, max_depth=2), False, 1e-9),
    (lambda: DecisionTreeClassifier(max_leaf_nodes=8, min_samples_leaf=50), False, 1e-6),
], ids=["lightgbm", "constant", "xgboost", "catboost", "hist_gb", "gb", "tree"])
def test_the_score_is_the_same(make, missing, atol):
    X, y = credit()
    X.columns = ["age", "debt", "income"]
    X = X if missing else X.fillna(-9.0)
    source = make().fit(X, y)
    model = as_tree_sum(source, X)
    p = source.predict_proba(X)[:, 1]
    np.testing.assert_allclose(model.decision_function(X), np.log(p / (1 - p)), atol=atol)
    assert_outputs_agree(model, X.iloc[:100])


def test_our_own_models_pass_through():
    X, y = credit(500)
    model = BudgetClassifier(4).fit(X, y)
    np.testing.assert_array_equal(as_tree_sum(model, X).decision_function(X),
                                  model.decision_function(X))


def test_what_cannot_be_represented_is_refused():
    X, y = credit(700)
    X.columns = ["age", "debt", "income"]
    with pytest.raises(TypeError, match="not supported"):
        as_tree_sum(LogisticRegression().fit(X.fillna(0), y), X)
    # here missing always goes left
    right = np.where(X["debt"].isna(), 1, X["debt"] > 0.5).astype(int)
    with pytest.raises(ValueError, match="NaN"):
        from_lightgbm(_lightgbm().fit(X, right), X, right)
    zero = X.fillna(0).round()
    with pytest.raises(ValueError, match="zero_as_missing"):
        from_lightgbm(_lightgbm(zero_as_missing=True).fit(zero, y), zero, y)


@pytest.mark.parametrize("cuts", [254, 255])
def test_the_number_of_cuts_per_feature_has_a_limit(cuts):
    stump = lambda t: dict(tree_structure=dict(
        split_index=0, split_feature=0, threshold=float(t), decision_type="<=",
        missing_type="None", default_left=True,
        left_child=dict(leaf_value=-1.0), right_child=dict(leaf_value=1.0)))
    booster = SimpleNamespace(dump_model=lambda: dict(
        num_class=1, max_feature_idx=0, tree_info=[stump(t) for t in range(cuts)]))
    X = np.array([[-1.0], [253.0], [254.0], [256.0]])
    if cuts > 254:
        with pytest.raises(ValueError, match="at most 254"):
            from_lightgbm(booster, X, [0, 0, 1, 1])
    else:
        expected = np.where(np.arange(cuts) >= X, -1, 1).sum(axis=1)
        np.testing.assert_array_equal(
            from_lightgbm(booster, X, [0, 0, 1, 1]).decision_function(X), expected)


def test_the_refit_classifier_keeps_the_budget_and_improves_on_lightgbm():
    pytest.importorskip("lightgbm")
    X, y = credit()
    for budget in (1, 3, 20):
        fit = lambda b=budget, **kw: LightGBMRefitClassifier(max_splits=b, **kw).fit(X, y)
        raw, refit = fit(refit_lam=None), fit()
        assert 0 < raw.n_splits_ <= budget
        loss = lambda m: np.logaddexp(0, (1 - 2 * y) * m.decision_function(X)).mean()
        assert loss(refit) < loss(raw)
        assert_outputs_agree(refit, unusual_rows(X))
    stumps = LightGBMRefitClassifier(num_leaves=2, n_estimators=5).fit(X, y)
    assert all(len(conditions) == 1 for _, conditions, _ in stumps.rules())
