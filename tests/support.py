"""Data, judges and the one contract every tree sum must honour.

The suite talks to the package through its public API and decides who is right with something
that shares no code with it: SQLite, ``tools/predict_export.py`` (standard library only), SHAP,
scikit-learn's own trees, or a brute-force search written here.
"""

import json
import math
import runpy
import sqlite3
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from bettertrees import (
    AdditiveTreeBooster,
    BudgetClassifier,
    CompactTreeBooster,
    InterleavedTreeClassifier,
    LightGBMRefitClassifier,
    SumOfOptimalTrees,
)

run_json = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "tools/predict_export.py"))["decision_function"]

# every public way to build a sum, by name; a new estimator only has to be added here
SUMS = {
    "budget_small": lambda: BudgetClassifier(6),
    "budget_large": lambda: BudgetClassifier(24),
    "itm": lambda: InterleavedTreeClassifier(max_splits=8, categorical_features="auto"),
    "optimal": lambda: SumOfOptimalTrees(n_trees=3, depth=2, extra_stumps=2),
    "compact": lambda: CompactTreeBooster(max_splits=16),
    "additive": lambda: AdditiveTreeBooster(max_rounds=12),
    "lightgbm_refit": lambda: LightGBMRefitClassifier(max_splits=16),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(y, margin):
    return float(np.mean(np.logaddexp(0, margin) - y * margin))


def credit(n=2000, seed=0, kind="numeric"):
    """(X, y) with missing values, an interaction and column names SQL has to quote.

    kind: "numeric"; "text", "category" or "integer" (a ``city`` column, risky in b and d,
    riskier when missing); "dates" (``city`` plus near-unique text whose order matters)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.normal(size=n), "debt ratio": rng.normal(size=n),
                      'in"come': rng.normal(size=n)})
    eta = X["age"] + 1.2 * (X["debt ratio"] > 0.3) * np.sign(X['in"come']) - 0.3
    gone = rng.random(n) < 0.08
    X.loc[gone, "debt ratio"] = np.nan
    eta = eta + 0.8 * gone
    if kind != "numeric":
        code = rng.integers(0, 6, n)
        eta = eta + np.where(np.isin(code, [1, 3]), 1.5, -1.0)
        city = pd.Series(np.array(list("abcdef"), dtype=object)[code])
        if kind == "integer":
            city = pd.Series(code)
        else:
            none = rng.random(n) < 0.06
            city[none] = None
            eta = eta + 2.0 * none
        X["city"] = city.astype("category") if kind == "category" else city
    if kind == "dates":
        when = rng.integers(0, 10**6, n)
        X["when"] = [f"2024-{v:07d}" for v in when]
        eta = eta + np.where(when > 6 * 10**5, 1.5, -1.0)
    return X, (rng.random(n) < sigmoid(eta.to_numpy())).astype(int)


def fit_categorical(kind, budget=10, n=2500):
    X, y = credit(n, kind=kind)
    spec = ["city"] if kind == "integer" else "auto"
    return BudgetClassifier(budget, categorical_features=spec).fit(X, y), X, y


def unusual_rows(X, n=150):
    """Rows of ``X`` with missing and never-seen values written over some of them."""
    probe = X.iloc[:n].copy().reset_index(drop=True)
    for j in range(probe.shape[1]):
        if not pd.api.types.is_float_dtype(probe.dtypes.iloc[j]):
            integer = pd.api.types.is_integer_dtype(probe.dtypes.iloc[j])
            probe.isetitem(j, probe.iloc[:, j].astype(object))
            probe.iloc[1, j] = 99 if integer else "0'never seen"
            probe.iloc[2, j] = 98 if integer else "zzz"
        else:
            probe.iloc[1, j], probe.iloc[2, j] = -1e6, 1e6
        probe.iloc[3 + j, j] = None
    probe.iloc[0] = None
    return probe


def run_sql(model, X, **kwargs):
    with sqlite3.connect(":memory:") as con:
        con.create_function("EXP", 1, math.exp)
        X.to_sql("rows", con, index=False)
        return pd.read_sql(model.to_sql("rows", precision=17, **kwargs), con)


def rows_as_json(X):
    return [[None if pd.isna(v) else v.item() if hasattr(v, "item") else v for v in row]
            for row in X.itertuples(index=False)]


def cuts_of(model):
    return [f for t in model.get_trees() for f in t["feature_name"] if f is not None]


def assert_outputs_agree(model, X):
    """Whatever way a model is read, it is the same model: this is the package's promise."""
    margin = model.decision_function(X)
    p = model.predict_proba(X)
    assert np.isfinite(margin).all()
    np.testing.assert_allclose(p, np.column_stack([sigmoid(-margin), sigmoid(margin)]), atol=1e-12)
    np.testing.assert_array_equal(model.predict(X), model.classes_[p.argmax(axis=1)])

    parts = model.predict_contributions(X)
    np.testing.assert_allclose(model.base_margin_ + parts.sum(axis=1), margin, atol=1e-9)

    sql = run_sql(model, X)
    np.testing.assert_allclose(sql["score"], margin, atol=1e-9)
    np.testing.assert_allclose(sql["p"], p[:, 1], atol=1e-9)

    exported = json.loads(json.dumps(model.to_dict(), allow_nan=False))
    np.testing.assert_allclose(run_json(exported, rows_as_json(X)), margin, atol=1e-9)

    # the text of the rules: the leaf a row is told it is in has the value it gets
    # (LightGBM writes a cut at zero as 1e-35, which the segments round to 0)
    rules = {(k, " and ".join(conds).replace("1e-35", "0") or "always"): value
             for k, conds, value in model.rules(precision=4)}
    segments = model.segments(X, scale="logit")
    np.testing.assert_allclose(segments["score"], margin, atol=1e-9)
    for k in range(parts.shape[1]):
        for text, value in zip(segments[f"tree_{k + 1}"], parts[:, k]):
            assert abs(rules[k, text] - value) < 1e-9
    assert len(cuts_of(model)) == model.n_splits_


# ------------------------------------------------------------------ brute force

def _halves(column, exhaustive):
    """Every admissible left side of a cut: thresholds (missing goes left) or category sets."""
    missing = pd.isna(column).to_numpy()
    values = sorted(set(column[~missing]))
    if exhaustive:
        for bits in product((False, True), repeat=len(values) - 1):
            yield column.isin([v for v, b in zip(values[1:], bits) if b]).to_numpy()
    else:
        for v in values[:-1]:
            yield missing | (column <= v).to_numpy()
        yield missing


def score(g, h, lam):
    return g.sum() ** 2 / (h.sum() + lam)


def best_gain(X, g, h, lam, min_weight, depth=1, categorical=(), rows=None):
    """Newton gain of the best tree of this depth, by trying all of them."""
    rows = np.ones(len(X), dtype=bool) if rows is None else rows
    best = 0.0
    if depth == 0:
        return best
    for name in X.columns:
        for half in _halves(X[name], name in categorical):
            left, right = rows & half, rows & ~half
            if min(left.sum(), right.sum()) < min_weight:
                continue
            gain = (score(g[left], h[left], lam) + score(g[right], h[right], lam)
                    - score(g[rows], h[rows], lam))
            if depth > 1:
                gain += sum(best_gain(X, g, h, lam, min_weight, depth - 1, categorical, side)
                            for side in (left, right))
            best = max(best, gain)
    return best


def partition_gain(leaf, g, h, lam):
    """Newton gain of the partition given by a label per row."""
    return sum(score(g[leaf == v], h[leaf == v], lam) for v in np.unique(leaf)) - score(g, h, lam)
