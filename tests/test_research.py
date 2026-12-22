"""``experimental`` and ``lab`` make no promise of stability, so they get no detailed tests:
one check of the idea behind each experimental model, and that the lab still runs."""

import numpy as np
import pytest
from support import credit, log_loss, sigmoid

from bettertrees import BudgetClassifier, InterleavedTreeClassifier, experimental, lab


@pytest.fixture(scope="module")
def normal():
    return np.random.default_rng(0).normal(size=(4000, 5))


def _agree(model, X):
    np.testing.assert_allclose(model.base_margin_ + model.predict_contributions(X).sum(axis=1),
                               model.decision_function(X), atol=1e-9)


def test_one_oblique_cut_beats_eight_straight_ones_on_a_diagonal(normal):
    X, y = normal, (normal[:, 0] + normal[:, 1] > 0).astype(int)
    one = experimental.ObliqueFIGSClassifier(max_splits=1).fit(X, y)
    eight = InterleavedTreeClassifier(max_splits=8).fit(X, y)
    assert np.mean(one.predict(X) == y) > np.mean(eight.predict(X) == y)
    _agree(one, X)


def test_hinges_follow_a_slope_and_stay_flat_outside_the_data(normal):
    y = (np.random.default_rng(1).random(4000) < sigmoid(2 * normal[:, 0])).astype(int)
    hinge = experimental.HingeFIGSClassifier(max_splits=2).fit(normal, y)
    steps = InterleavedTreeClassifier(max_splits=2).fit(normal, y)
    assert log_loss(y, hinge.decision_function(normal)) < log_loss(y, steps.decision_function(normal))
    far = np.zeros((2, 5))
    far[:, 0] = [10, 1e6]
    assert np.ptp(hinge.decision_function(far)) == 0
    _agree(hinge, normal)


@pytest.mark.parametrize("loss", ["squared_error", "poisson"])
def test_regression_sums_find_the_mean(normal, loss):
    mean = np.exp(0.5 + 0.8 * (normal[:, 0] > 0) - 0.6 * (normal[:, 1] > 0.5))
    y = np.random.default_rng(2).poisson(mean).astype(float)
    for model in (experimental.BudgetRegressor(max_splits=6, loss=loss),
                  experimental.SumOfOptimalTreesRegressor(loss=loss)):
        assert np.corrcoef(model.fit(normal, y).predict(normal), mean)[0, 1] > 0.95
    with pytest.raises(ValueError):
        experimental.BudgetRegressor(loss="poisson").fit(normal, -y - 1)


def test_the_causal_sum_recovers_the_effect_under_confounding(normal):
    rng = np.random.default_rng(3)
    effect = 1.2 * (normal[:, 0] > 0) - 1.0 * (normal[:, 1] > 0)
    treated = rng.binomial(1, sigmoid(0.8 * normal[:, 0])).astype(float)
    y = 2 * normal[:, 0] + treated * effect + 0.2 * rng.normal(size=4000)
    model = experimental.CausalFIGS(max_splits=4).fit(normal, y, treated)
    assert np.corrcoef(model.predict(normal), effect)[0, 1] > 0.85


def test_the_precision_tree_isolates_a_pure_group():
    X = np.arange(40.0).reshape(-1, 1)
    y = ((X[:, 0] >= 30) | (X[:, 0] % 3 == 0)).astype(int)
    tree = experimental.PrecisionTreeClassifier(positive_class=1, min_precision=0.9, min_support=8,
                                                max_depth=1, search_stopping="off").fit(X, y)
    chosen = tree.predict_proba(X)[:, 1] >= 0.9
    assert chosen.sum() >= 8 and y[chosen].mean() >= 0.9


@pytest.mark.parametrize("kind", ["numeric", "text"])
def test_reliance_tells_a_replaceable_feature_from_a_necessary_one(kind):
    X, y = credit(3000, kind=kind)
    X["twin"] = X["age"] + 0.01 * np.random.default_rng(1).normal(size=3000)
    only = "city" if kind == "text" else 'in"come'
    X = X[["age", "twin", only]]
    model = BudgetClassifier(4).fit(X[:2000], y[:2000])
    out = experimental.rashomon_mcr(model, X[:2000], y[:2000], X[2000:], y[2000:], epsilon=0.03)
    used = "age" if out["features"]["age"]["active"] else "twin"
    assert out["features"][used]["mcr_min"] == 0
    assert used not in out["alternatives"][used].explain().replace("average", "")


LAB = {
    "BaggedFIGSClassifier": dict(n_bags=3), "RashomonFIGSClassifier": dict(n_mutations=5),
    "LookaheadFIGSClassifier": {}, "L2FIGSClassifier": {}, "InteractingTreeClassifier": {},
    "CompactTreeBoosterV2": {},
}


@pytest.mark.parametrize("name", LAB)
def test_lab_models_still_run(name):
    X, y = credit(1500)
    model = getattr(lab, name)(max_splits=8, **LAB[name]).fit(X, y)
    assert 0 < model.n_splits_ <= 8
    assert log_loss(y, model.decision_function(X)) < 0.69
    _agree(model, X)


def test_the_rest_of_the_lab_still_runs():
    pytest.importorskip("lightgbm")
    X, y = credit(1500)
    Z = np.exp(X.fillna(0).to_numpy())
    assert lab.fit_multilevel_tree(Z, y, max_depth=2).get_depth() == 2
    assert lab.RatioVocabulary(max_terms=2).fit(Z, y).transform(Z).shape[0] == 1500
    lab.RuleFitLasso(budgets=(4,), n_rounds=20).fit(Z, y).predict_proba(Z, budget=4)
    lab.SparseTreeSumClassifier(budgets=(4,), n_candidates=10).fit(Z, y).model_for_budget(4)
    lab.ResidualRatioFIGSClassifier(max_splits=4).fit(Z, y).predict_proba(Z)
    p = lab.crossfit_teacher(Z, y, n_splits=3, params=dict(n_estimators=10))["p"]
    lab.fit_tree_on_target(Z, y, p, "p", max_depth=3).predict_proba(Z)
    lab.MixedDepthTree(depth=3, top_depth=1).fit(Z, y, p).predict_proba(Z)
    assert len(lab.fast_pair_scores(Z, y, margin=np.zeros(1500))["pairs"])
