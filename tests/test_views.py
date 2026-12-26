"""The scorecard views and plots say what the model computes."""

import matplotlib
import matplotlib.pyplot
import numpy as np
import pandas as pd
import pytest
from support import credit, cuts_of, fit_categorical

from bettertrees import BudgetClassifier

matplotlib.use("Agg")


@pytest.fixture(scope="module", params=["numeric", "text", "dates"])
def fitted(request):
    if request.param == "numeric":
        X, y = credit()
        return BudgetClassifier(6).fit(X, y), X
    model, X, _ = fit_categorical(request.param, budget=6)
    return model, X


@pytest.fixture(autouse=True)
def close_figures():
    yield
    matplotlib.pyplot.close("all")


def test_points_double_the_odds_as_documented(fitted):
    model, X = fitted
    seg = model.segments(X)
    np.testing.assert_allclose(seg["score"], 600 - 20 / np.log(2) * model.decision_function(X))
    np.testing.assert_allclose(seg["base"] + seg.filter(like="_points").sum(axis=1), seg["score"])
    np.testing.assert_allclose(seg["p"], model.predict_proba(X)[:, 1])
    other = model.segments(X, bad=model.classes_[0])  # the other class as the bad one
    np.testing.assert_allclose(other["score"] - 600, 600 - seg["score"])
    with pytest.raises(ValueError, match="bad"):
        model.segments(X, bad="nope")


def test_observed_profiles_are_rows_of_the_data(fitted):
    model, X = fitted
    score = model.segments(X)["score"]
    row = X.index[5]
    prof = model.profiles(X, which=("best", "median", "worst", "modal"), rows=[row])
    assert prof.loc["best", "score"] == pytest.approx(score.max())
    assert prof.loc["worst", "score"] == pytest.approx(score.min())
    assert prof.loc["median", "score"] == pytest.approx(np.sort(score)[(len(X) - 1) // 2])
    assert prof.loc[f"client {row}", "score"] == pytest.approx(score[row])
    trees = [f"tree_{k + 1}" for k in range(len(model.get_trees()))]
    sizes = model.segments(X).groupby(trees).size()
    assert prof.loc["modal", "share"] == pytest.approx(sizes.max() / len(X))
    with pytest.raises(ValueError, match="unknown"):
        model.profiles(X, which=("typical",))


def test_feasible_profiles_are_the_extremes_of_all_possible_rows(fitted):
    model, X = fitted
    grid = {}
    for name in X.columns:
        if name == "city":
            grid[name] = [None, *"abcdef"]
        elif name == "when":
            grid[name] = [None, *sorted(X[name])[::25], "3000"]
        else:
            cuts = {v for t in model.get_trees() for f, v in zip(t["feature_name"], t["threshold"])
                    if f == name and np.isfinite(v)}
            missing = [np.nan] if X[name].isna().any() else []
            grid[name] = [*missing, *(v - 1e-5 for v in cuts), 1e6]
        if name not in cuts_of(model):
            grid[name] = grid[name][-1:]
    rows = pd.MultiIndex.from_product(grid.values(), names=list(grid)).to_frame(index=False)
    score = model.segments(rows)["score"]
    prof = model.profiles(X, kind="feasible", which=("best", "worst"))
    assert prof.loc["best", "score"] == pytest.approx(score.max())
    assert prof.loc["worst", "score"] == pytest.approx(score.min())


def test_shapes_are_the_effect_of_moving_one_feature(fitted):
    model, X = fitted
    model.add_stump("age", 0.0, -0.5, 0.5)
    shapes = model.shape_functions()
    values, _ = shapes[0]
    rows = X.iloc[[0] * 2].assign(age=[-1e6, 1e6])
    low, high = model.predict_contributions(rows)[:, _only_uses(model, "age")].sum(axis=1)
    assert values[1] - values[-1] == pytest.approx(low - high)
    assert len(model.interaction_trees()) + sum(n for _, n in shapes.values()) == len(
        model.get_trees())
    assert len([ax for ax in model.plot_shapes().axes if ax.has_data()]) == len(shapes)


def _only_uses(model, name):
    return [k for k, t in enumerate(model.get_trees())
            if {f for f in t["feature_name"] if f is not None} == {name}]


def test_the_waterfall_names_the_leaf_of_each_bar(fitted):
    # bars were once labelled with the conditions of another leaf
    model, X = fitted
    rules = {(" and ".join(c) or "always", round(v, 9)) for _, c, v in model.rules(precision=4)}
    for i in range(12):
        parts = model.predict_contributions(X.iloc[[i]])[0]
        ax = model.plot_contributions(X.iloc[i], max_terms=len(parts))
        labels = [t.get_text() for t in ax.get_yticklabels()][1:]  # the first is the base
        for label, value in zip(labels, sorted(parts, key=abs, reverse=True), strict=True):
            assert (label, round(value, 9)) in rules
        ends = [b.get_x() + b.get_width() for b in ax.patches]
        assert min(abs(e - model.decision_function(X.iloc[[i]])[0]) for e in ends) < 1e-9


def test_the_drawing_of_a_client_adds_up(fitted):
    model, X = fitted
    row = X.iloc[[3]]
    texts = [t.get_text() for t in model.plot_trees(row, X=X, bad_label="default").texts]
    footer = next(t for t in texts if t.startswith("this client:"))
    terms, total = footer.removeprefix("this client:").split(" points")[0].split(" = ")
    assert sum(int(v) for v in terms.split()) == int(total)
    assert abs(int(total) - model.segments(X)["score"].iloc[3]) < len(model.get_trees()) / 2 + 1
    assert "P(default)" in " ".join(
        t.get_text() for t in model.plot_profiles(X, bad_label="default").texts)
    model.plot_growth()
