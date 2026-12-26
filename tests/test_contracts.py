"""scikit-learn's contract, inputs that must fail clearly, and names others import."""

import importlib
import warnings

import numpy as np
import pytest
from sklearn.utils.estimator_checks import check_estimator
from support import SUMS, credit

import bettertrees
from bettertrees import (
    BudgetClassifier,
    FastDecisionTreeClassifier,
    FastDecisionTreeClassifierCV,
    InterleavedTreeClassifier,
)

ESTIMATORS = {
    **SUMS,
    "lightgbm_refit": lambda: bettertrees.LightGBMRefitClassifier(max_splits=12,
                                                                  min_child_samples=1),
    "tree": FastDecisionTreeClassifier,
    "tree_cv": lambda: FastDecisionTreeClassifierCV(leaves_grid=(2, 8), cv=2),
}
# sums on LightGBM work in float64, the others in float32
FLOAT64 = {"lightgbm_refit"}
# the single trees refuse the input too, but in their own words
OWN_WORDS = dict.fromkeys(["check_n_features_in_after_fitting", "check_all_zero_sample_weights_error", "check_complex_data", "check_dtype_object", "check_estimators_empty_data_messages", "check_estimator_sparse_tag", "check_estimator_sparse_array", "check_estimator_sparse_matrix", "check_supervised_y_2d", "check_fit2d_1sample", "check_fit2d_predict1d", "check_requires_y_none"], "refused with another message")
# these draw rows (validation, folds) or count them (LightGBM), so a row of weight 2 is not
# two rows
BY_ROW = {"compact", "additive", "lightgbm_refit", "tree_cv"}


@pytest.mark.parametrize("name", ESTIMATORS)
def test_scikit_learn_accepts_the_estimator(name):
    expected = {"check_sample_weight_equivalence_on_dense_data": "works by row"} if (
        name in BY_ROW) else {}
    if name in ("tree", "tree_cv"):
        expected |= OWN_WORDS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_estimator(ESTIMATORS[name](), expected_failed_checks=expected)


def _hard_cases():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=600) > 0).astype(int)
    hollow = X.copy()
    hollow[:, 3], hollow[:, 4] = 7.0, np.nan
    return {"constant and empty columns": (hollow, y),
            "rare class": (X, (X[:, 0] > np.sort(X[:, 0])[-6]).astype(int)),
            "few rows": (X[:30], y[:30]),
            "separable": (X, (X[:, 0] > 0).astype(int)),
            "text labels": (X, np.where(y == 1, "bad", "good"))}


@pytest.mark.parametrize("name", ESTIMATORS)
def test_hard_data_still_gives_probabilities(name):
    for case, (X, y) in _hard_cases().items():
        if case == "few rows" and name == "tree_cv":
            continue
        model = ESTIMATORS[name]().fit(X, y)
        p = model.predict_proba(X)
        assert np.isfinite(p).all() and (p >= 0).all(), case
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert set(model.predict(X)) <= set(y)


@pytest.mark.parametrize("name", ESTIMATORS)
def test_bad_data_is_refused(name):
    X, y = credit(200)
    w = np.ones(200)
    make = ESTIMATORS[name]
    for weights in (w[:-1], 0 * w, np.r_[-1, w[1:]], np.r_[np.nan, w[1:]]):
        with pytest.raises(ValueError):
            make().fit(X, y, sample_weight=weights)
    too_big = np.inf if name in FLOAT64 else 1e100
    for data in (X.assign(age=np.inf), X.assign(age=too_big)):
        with pytest.raises(ValueError):
            make().fit(data, y)
    model = make().fit(X, y)
    for data in (X.iloc[:, :2], X[X.columns[::-1]], X.assign(age=too_big)):
        with pytest.raises(ValueError):
            model.predict_proba(data)
    if name not in ("tree", "tree_cv"):
        with pytest.raises(ValueError, match="class"):
            make().fit(X, np.zeros(200, dtype=int))


@pytest.mark.parametrize("kind", ["text", "category", "dates"])
def test_bad_numbers_are_refused_next_to_categories(kind):
    X, y = credit(400, kind=kind)
    with pytest.raises(ValueError, match="sample_weight"):
        BudgetClassifier(4).fit(X, y, sample_weight=np.full(400, 1e308))
    model = BudgetClassifier(4).fit(X, y)
    for value in (np.inf, -np.inf, 1e100):
        bad = X.assign(age=np.r_[value, X["age"][1:]])
        with pytest.raises(ValueError, match="infinity"):
            BudgetClassifier(4).fit(bad, y)
        with pytest.raises(ValueError, match="infinity"):
            model.predict_proba(bad)
        with pytest.raises(ValueError, match="infinity"):  # also in a row without weight
            BudgetClassifier(4).fit(bad, y, sample_weight=np.r_[0, np.ones(399)])
        with warnings.catch_warnings(), pytest.raises(ValueError, match="infinity"):
            warnings.simplefilter("error")
            BudgetClassifier(4).fit(bad.to_numpy(dtype=object), y)


@pytest.mark.parametrize("make, bad", [
    (FastDecisionTreeClassifier, [
        dict(max_bins=256), dict(max_depth=0), dict(min_samples_leaf=0), dict(max_leaf_nodes=1),
        dict(splitter="best"), dict(min_impurity_decrease=-1), dict(n_jobs=0),
        dict(max_feature_repeats=0), dict(leaf_smoothing=-1), dict(ccp_alpha=np.nan),
        dict(monotonic_cst=[2, 0, 0]), dict(leaf_shrinkage=1.0, leaf_smoothing=1.0),
        dict(leaf_shrinkage=1.0, monotonic_cst=[1, 0, 0])]),
    (FastDecisionTreeClassifierCV, [
        dict(leaves_grid=()), dict(leaves_grid=(2.5,)), dict(shrinkage_grid=(0.0,)),
        dict(shrinkage_grid=(np.nan,)), dict(cv=1), dict(cv=2.5)]),
    (InterleavedTreeClassifier, [dict(max_splits=-1), dict(max_splits=2.5), dict(lam=np.nan),
                                 dict(learning_rate=0), dict(max_delta_step=-1),
                                 dict(min_weight=-1), dict(max_bins=256)]),
    (BudgetClassifier, [dict(max_splits=0), dict(categorical_features="invalid")]),
    (bettertrees.CategoricalInterleavedTreeClassifier, [
        dict(min_cat_weight=-1.0), dict(cat_dof_penalty="bad")]),
    (bettertrees.LightGBMRefitClassifier, [dict(max_splits=0), dict(max_splits=1.5)]),
], ids=["tree", "tree_cv", "itm", "budget", "categorical", "lightgbm_refit"])
def test_bad_parameters_are_refused(make, bad):
    X, y = credit(200)
    for params in bad:
        with pytest.raises(ValueError):
            make(**params).fit(X, y)


def test_data_frames_raise_no_warnings_about_names():
    X, y = credit(500)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*feature names.*")
        for make in ESTIMATORS.values():
            model = make().fit(X, y)
            model.predict_proba(X)
            assert list(model.feature_names_in_) == list(X.columns)


# what bench/ of the research repository imports; names that moved keep their old path
IMPORTED_ELSEWHERE = {
    "bettertrees": "AdditiveTreeBooster BaggedFIGSClassifier CompactTreeBooster FIGSClassifier "
                   "FastDecisionTreeClassifier FastDecisionTreeClassifierCV "
                   "LightGBMRefitClassifier RashomonFIGSClassifier SumOfOptimalTrees "
                   "fit_multilevel_tree",
    "bettertrees.experimental": "InteractingFIGSClassifier ObliqueFIGSClassifier",
    "bettertrees.experimental._itm_kernels": "best_cut_tree cut_tree_hist",
    "bettertrees.experimental.distill": "crossfit_teacher fit_tree_on_target",
    "bettertrees.experimental.interactions": "all_pairs",
    "bettertrees.experimental.itm": "CUT NODE TREE",
    "bettertrees.experimental.ratios": "RatioVocabulary",
    "bettertrees.experimental.rulefit": "RuleFitLasso",
    "bettertrees.multilevel": "fit_multilevel_tree",
    "bettertrees.sums": "BoostedOptimalTrees smalltrees",
    "bettertrees.sums._common": "base_margin bin_threshold grad_hess predict_input rebin "
                                "teacher_top_features",
    "bettertrees.sums._kernels": "best_cut_1d best_depth2 hist_1d node_hist_margin",
    "bettertrees.sums.prune": "prune_to_budget",
    "bettertrees.sums.robust": "RashomonFIGSClassifier",
    "bettertrees.sums.smalltrees": "SmallTree _side greedy_tree grow_figs",
}


def test_names_used_by_the_research_repository_still_import():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for module, names in IMPORTED_ELSEWHERE.items():
            for name in names.split():
                assert hasattr(importlib.import_module(module), name), f"{module}.{name}"
    assert bettertrees.FIGSClassifier is InterleavedTreeClassifier
    with pytest.warns(FutureWarning, match="removed"):
        assert issubclass(bettertrees.CategoricalFIGSClassifier, InterleavedTreeClassifier)
