"""Every way of reading a model gives the same model, before and after it is edited."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from support import (
    SUMS,
    assert_outputs_agree,
    credit,
    fit_categorical,
    rows_as_json,
    run_json,
    run_sql,
    unusual_rows,
)

from bettertrees import BudgetClassifier, InterleavedTreeClassifier, from_lightgbm

KINDS = ["text", "category", "integer", "dates"]


@pytest.fixture(scope="module", params=[*SUMS, *KINDS])
def fitted(request):
    if request.param in KINDS:
        return fit_categorical(request.param)
    X, y = credit()
    return SUMS[request.param]().fit(X, y), X, y


def test_outputs_agree(fitted):
    model, X, _ = fitted
    assert_outputs_agree(model, unusual_rows(X))


def test_outputs_agree_after_edits(fitted):
    model, X, y = fitted
    model, probe = copy.deepcopy(model), unusual_rows(X)
    name = X.columns[-1]
    cut = {"a", None} if name == "city" and isinstance(X[name].iloc[0], str) else X[name].iloc[7]
    tree, _ = model.add_stump(name, cut, -0.4, 0.7)
    assert_outputs_agree(model, probe)
    leaf = max(i for i, c in enumerate(model.get_trees()[tree]["children_left"]) if c == -1)
    model.split_leaf(tree, leaf, "age", 0.5)
    model.set_cut(0, 0, "age", -0.2)
    assert_outputs_agree(model, probe)
    model.refit_leaves(X, y)
    model.prune(tree, 0)
    model.drop_tree(1)
    assert_outputs_agree(model, probe)


def test_shap_values_add_up_to_the_score(fitted):
    shap = pytest.importorskip("shap")
    model, X, _ = fitted
    X = X.iloc[:60]
    Z = model.to_shap_input(X)
    explainer = shap.TreeExplainer(model.to_shap_model(), data=Z,
                                   feature_perturbation="interventional")
    total = explainer.expected_value + explainer.shap_values(Z).sum(axis=1)
    np.testing.assert_allclose(total, model.decision_function(X), atol=1e-4)


def test_a_model_without_cuts_is_exported_too():
    X, y = credit(300)
    model = InterleavedTreeClassifier(max_splits=0).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], y.mean())
    assert_outputs_agree(model, X)


def test_exports_agree_on_the_cut_and_right_next_to_it():
    # sums compare in float32, also where a midpoint would round up to the next value
    low = np.float32(1) + np.finfo(np.float32).eps
    high = np.nextafter(low, np.float32(2))
    X = pd.DataFrame({"x": np.repeat([float(low), float(high)], 30)})
    model = InterleavedTreeClassifier(max_splits=1, min_weight=1).fit(X, np.repeat([0, 1], 30))
    assert len(np.unique(model.decision_function(X))) == 2
    assert_outputs_agree(model, X)

    X, y = credit(500)
    model = BudgetClassifier(6).fit(X, y)
    cuts = [(f, v) for t in model.get_trees() for f, v in zip(t["feature"], t["threshold"])
            if f >= 0 and np.isfinite(v)]
    near = pd.DataFrame(np.zeros((3 * len(cuts), 3)), columns=X.columns)
    for i, (f, v) in enumerate(cuts):
        near.iloc[3 * i:3 * i + 3, f] = [v, v - 1e-9, v + 1e-9]
    exported = json.loads(json.dumps(model.to_dict(precision=1)))  # rounds the text, not the model
    np.testing.assert_allclose(run_json(exported, rows_as_json(near)),
                               model.decision_function(near), atol=1e-12)


def test_an_imported_float64_model_keeps_float64_cuts():
    lgb = pytest.importorskip("lightgbm")
    X = np.linspace(1.0, 1.00000005, 1000).reshape(-1, 1)  # one value in float32
    y = (X[:, 0] > 1.000000025).astype(int)
    source = lgb.LGBMClassifier(n_estimators=1, num_leaves=2, min_child_samples=1,
                                verbose=-1).fit(X, y)
    model = from_lightgbm(source, X, y)
    np.testing.assert_allclose(model.decision_function(X),
                               source.predict_proba(X, raw_score=True), atol=1e-12)
    np.testing.assert_allclose(run_json(model.to_dict(), rows_as_json(pd.DataFrame(X))),
                               model.decision_function(X), atol=1e-12)
    np.testing.assert_allclose(run_sql(model, pd.DataFrame(X, columns=["x0"]))["score"],
                               model.decision_function(X), atol=1e-12)
    model.refit_leaves(X, y, lam=1e-9, sweeps=50)
    assert ((model.predict_proba(X)[:, 1] > 0.5) == y).all()


def test_sql_can_name_its_columns():
    X, y = credit(500)
    X = X.rename(columns={"age": "score"})  # the default output name is taken
    model = BudgetClassifier(6).fit(X, y)
    out = run_sql(model, X, score_col="points", proba_col="risk")
    assert list(out.columns[:3]) == list(X.columns) and list(out.columns[-2:]) == ["points", "risk"]
    np.testing.assert_allclose(out["risk"], model.predict_proba(X)[:, 1], atol=1e-9)
    assert list(run_sql(model, X, keep_columns=False).columns) == ["score", "p"]
