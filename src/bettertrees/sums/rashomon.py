"""Many small models that predict about as well as yours, and what depends on the choice.

With a few cuts there is rarely one best model. ``rashomon_set`` starts from a fitted
Interleaved Tree Model and collects others, of at most the same size, whose loss on
held-out data is within ``epsilon`` of it:

- removals: the model is grown again without one of its features (and always without the
  ones in ``exclude``), on the same bins;
- moves: one cut of a model already in the set is replaced by a good alternative for the
  rows that reach it, or shifted, and all leaves are refitted.

The result is a sample of the Rashomon set (Breiman, 2001; Fisher, Rudin, Dominici, 2019),
not an enumeration: a model it does not show may still exist.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Iterator, Sequence
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._typing import ArrayLike, FloatArray, MonotoneConstraints
from ._common import as_weights, base_margin, grad_hess, log_loss_margin
from .budget import BudgetClassifier
from .categorical import CategoricalInterleavedTreeClassifier
from .smalltrees import InterleavedTreeClassifier, SmallTree, grow_figs

_ITM = (InterleavedTreeClassifier, CategoricalInterleavedTreeClassifier, BudgetClassifier)


def _inner(model):
    """``model`` if it is an Interleaved Tree Model that is fitted."""
    if type(model) not in _ITM:
        raise TypeError("rashomon_set needs a fitted BudgetClassifier, InterleavedTreeClassifier "
                        f"or CategoricalInterleavedTreeClassifier, not {type(model).__name__}.")
    check_is_fitted(model, "trees_")
    return model


def _copy_model(model):
    """A copy with its own trees; the bins and categories are shared."""
    new = copy.copy(model)
    new.trees_ = [SmallTree(list(t.feature), list(t.threshold), list(t.left), list(t.right),
                            t.value.copy()) for t in model.trees_]
    new.__dict__.pop("growth_", None)  # the order of the cuts is no longer known
    return new


def _features(model):
    return {int(f) for t in model.trees_ for f, lft in zip(t.feature, t.left) if lft != -1}


def _structure(model):
    """The cuts of a model, whatever the order of its trees."""
    return tuple(sorted(repr(model._tree_key(t)) for t in model.trees_))


def _margin(model, Xb, node_ids=None):
    node_ids = node_ids or model._node_ids
    m = np.full(len(Xb), float(model.base_margin_))
    for t in model.trees_:
        m += t.value[node_ids(t, Xb)]
    return m


class _Rows:
    """Binned rows that remember where the trees already seen send them: a move changes one
    tree, and the others need not be walked again."""

    def __init__(self, Xb, memory=2**27):
        self.Xb, self.known = Xb, {}
        self.room = max(8, memory // (2 * max(1, len(Xb))))

    def ids(self, model):
        """``model._node_ids`` with this memory."""
        def find(tree, _=None):
            cuts = tuple((int(f), model._cut_spec(f, t)) if lft != -1 else None
                         for f, t, lft in zip(tree.feature, tree.threshold, tree.left))
            key = cuts, tuple(tree.left), tuple(tree.right)
            if key not in self.known:
                if len(self.known) >= self.room:  # forget the oldest
                    self.known.pop(next(iter(self.known)))
                self.known[key] = model._node_ids(tree, self.Xb).astype(np.uint16)
            return self.known[key]
        return find


def regrow_without(model, features, Xb, target, w):
    """The recipe of ``model`` grown again on its own bins with ``features`` forbidden, to at
    most the cuts it has now (fewer than ``max_splits`` after a prune)."""
    new = copy.copy(model)
    banned = sorted(features)
    if banned:
        Xb = Xb.copy()
        Xb[:, banned] = 0  # a constant column has no cut
    Xb, nb = np.ascontiguousarray(Xb), model._n_bins()
    new.base_margin_ = base_margin(target, w)
    new.cat_splits_ = []
    new.trees_ = grow_figs(new, Xb, nb, target, w, model.n_splits_, new.max_trees)
    return new


def feature_importance_shares(model, X):
    """Normalized importance (p,) of a fitted sum on X: each tree's mean |contribution|
    split equally among the distinct features cut in that tree (sums to 1 if any cut)."""
    check_is_fitted(model)
    scores = np.zeros(int(model.n_features_in_), dtype=np.float64)
    trees = model._explain_trees() if hasattr(model, "_explain_trees") else model.trees_
    if not trees:
        return scores
    contribs = model.predict_contributions(X)
    for k, tree in enumerate(trees):
        feats = {int(f) for f, lft in zip(tree.feature, tree.left) if lft != -1}
        for f in feats:
            scores[f] += float(np.mean(np.abs(contribs[:, k]))) / len(feats)
    total = float(scores.sum())
    return scores / total if total > 1e-12 else scores


class _Search:
    """Binned data, the reference and the acceptance rule of one ``rashomon_set`` call."""

    def __init__(self, model, X, y, X_val, y_val, w, w_val, epsilon, metric, monotone, sweeps):
        self.Xb, self.target, self.w = model._binned_data(X, y, w)
        keep = self.w > 0
        if not keep.all():
            self.Xb, self.target, self.w = self.Xb[keep], self.target[keep], self.w[keep]
        self.Xv, self.yv, wv = model._binned_data(X_val, y_val, w_val)
        self.wv = _unit(wv)
        self.rows, self.rows_val = _Rows(self.Xb), _Rows(self.Xv)
        self.epsilon, self.metric, self.sweeps = float(epsilon), metric, int(sweeps)
        self.monotone = model._constraints(monotone)
        self.lam = float(model.lam_)
        self.reference = _scores(self.yv, _margin(model, self.Xv), self.wv)

    def refit(self, model):
        model._refit_binned(self.Xb, self.target, self.w, self.lam, self.sweeps,
                            monotone=self.monotone,
                            ids=[self.rows.ids(model)(t) for t in model.trees_])
        return model

    def is_monotone(self, model):
        return not any(model.monotone_violations(f, increasing=s > 0)
                       for f, s in (self.monotone or {}).items())

    def judge(self, model, origin):
        """The model's record: scores on the validation data and distance to the reference."""
        s = _scores(self.yv, _margin(model, self.Xv, self.rows_val.ids(model)), self.wv)
        return dict(model=model, origin=origin, **s,
                    delta=_delta(s, self.reference, self.metric))

    def accepts(self, record):
        return np.isfinite(record["delta"]) and record["delta"] <= self.epsilon


def _unit(w):
    """``w`` times the power of two that brings its largest value near 1: the same scores, but
    products of sums of weights stay within float64."""
    return np.ldexp(w, -int(np.frexp(w.max())[1]))


def _auc(y, score, w):
    """Area under the ROC curve, ties counted by half: ``roc_auc_score`` without its input
    checks, which take longer than everything else done to a candidate model."""
    order = np.argsort(score)
    score, up, down = score[order], (w * y)[order], (w * (1 - y))[order]
    last = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    up, down = np.cumsum(up)[last], np.cumsum(down)[last]
    below = np.r_[0.0, down[:-1]]
    return float(np.sum(np.diff(up, prepend=0.0) * (below + down) / 2) / (up[-1] * down[-1]))


def _scores(y, margin, w):
    if not np.isfinite(margin).all():
        return dict(log_loss=np.inf, auc=np.nan)
    auc = _auc(y, margin, w) if 0 < np.average(y, weights=w) < 1 else np.nan
    return dict(log_loss=log_loss_margin(y, margin, w), auc=auc)


def _delta(scores, reference, metric):
    """How much worse than the reference: relative for the log-loss, points of AUC for it."""
    if metric == "auc":
        return reference["auc"] - scores["auc"]
    if reference["log_loss"] <= 0.0:
        return 0.0 if scores["log_loss"] <= 0.0 else np.inf
    return scores["log_loss"] / reference["log_loss"] - 1


def _pandas():
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("RashomonSet tables require pandas: pip install pandas") from exc
    return pd


def _move(model, search, banned, max_shift, n_alternatives, rng):
    """A copy of ``model`` with one cut changed, or None when the draw gives nothing new."""
    cuts = [(i, k) for i, t in enumerate(model.trees_) for k, lc in enumerate(t.left) if lc != -1]
    if not cuts:
        return None
    i, k = cuts[rng.integers(len(cuts))]
    tree, Xb, w = model.trees_[i], search.Xb, search.w
    f, spec = int(tree.feature[k]), model._cut_spec(tree.feature[k], tree.threshold[k])
    ids = search.rows.ids(model)(tree)
    before = np.bincount(ids, weights=w, minlength=len(tree.feature))
    if rng.random() < 0.5:  # shift: a few bins, or one category to the other side
        n_bins = int(model._n_bins()[f])
        if model._is_categorical(f):
            if n_bins <= 2:  # always missing in training: no category to move
                return None
            new_f, new = f, tuple(sorted(set(spec) ^ {int(rng.integers(2, n_bins))}))
            cap, size = model.max_subset_size, sum(c >= 2 for c in new)
            if not new or (cap is not None and min(size, n_bins - 2 - size) > cap):
                return None
        else:
            step = int(rng.integers(1, max_shift + 1)) * (1 if rng.random() < 0.5 else -1)
            new_f, new = f, int(np.clip(spec + step, 0, n_bins - 2))
    else:  # one of the best cuts for the rows that reach the node
        rows = model._rows_at(tree, k, Xb)
        others = (_margin(model, Xb, search.rows.ids(model)) - tree.value[ids])[rows]
        g, h = grad_hess(search.target[rows], others, w[rows])
        gains, best = model._best_cuts(Xb[rows], g, h, w[rows], search.lam,
                                       float(model.min_weight))
        order = [int(j) for j in np.argsort(-gains, kind="stable")
                 if gains[j] > 0 and j not in banned and (int(j), best[j]) != (f, spec)]
        if not order:
            return None
        new_f = order[rng.integers(min(len(order), n_alternatives))]
        new = best[new_f]
    if (new_f, new) == (f, spec):
        return None
    out = _copy_model(model)
    out._set_node_cut(i, k, new_f, new)
    # no leaf below min_weight (or below what the model already had)
    after = np.bincount(search.rows.ids(out)(out.trees_[i]), weights=w, minlength=len(tree.feature))
    leaves = tree.leaves
    return out if after[leaves].min() >= min(model.min_weight, before[leaves].min()) else None


def rashomon_set(
    model: Any,
    X: ArrayLike,
    y: ArrayLike,
    X_val: ArrayLike,
    y_val: ArrayLike,
    *,
    epsilon: float = 0.01,
    metric: Literal["log_loss", "auc"] = "log_loss",
    exclude: Sequence[int | str] = (),
    monotone: MonotoneConstraints | None = None,
    n_moves: int = 200,
    sample_weight: ArrayLike | None = None,
    sample_weight_val: ArrayLike | None = None,
    max_shift: int = 3,
    n_alternatives: int = 4,
    sweeps: int = 3,
    random_state: int = 0,
) -> RashomonSet:
    """Models of at most the size of ``model`` that predict about as well as it does.

    Parameters
    ----------
    model : fitted BudgetClassifier, InterleavedTreeClassifier or \
CategoricalInterleavedTreeClassifier
        The reference. It is not changed.
    X, y : training data
        Leaves and cuts of the other models are estimated here; pass what ``model`` was
        fitted on.
    X_val, y_val : held-out data
        Decide which models are close enough. Many models are tried on them, so judge the
        chosen one on a third sample (``RashomonSet.evaluate``).
    epsilon : float, default=0.01
        Tolerance: a model enters when it is at most this much worse than ``model``. Relative
        for ``metric="log_loss"`` (0.01 = 1%), absolute for ``"auc"`` (0.005 = half a point).
    metric : {"log_loss", "auc"}, default="log_loss"
    exclude : sequence of int/str
        Features that no model of the set may use. The reference stays ``model``, so
        ``delta`` is the price of leaving them out.
    monotone : {feature: +1/-1}, optional
        Every model of the set is monotone in these features.
    n_moves : int, default=200
        Single-cut changes to try. Each costs a refit of the leaves.
    max_shift, n_alternatives : int
        How far a cut may shift, in bins, and how many features compete to replace it.
    sweeps : int, default=3
        Passes of leaf re-estimation per model.
    random_state : int, default=0

    Returns
    -------
    RashomonSet
        ``model`` itself is in it when it respects ``exclude`` and ``monotone``. It is empty
        when nothing within ``epsilon`` was found.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from sklearn.model_selection import train_test_split
    >>> from bettertrees import BudgetClassifier, rashomon_set
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> X, X_val, y, y_val = train_test_split(X, y, random_state=0)
    >>> model = BudgetClassifier(max_splits=4).fit(X, y)
    >>> found = rashomon_set(model, X, y, X_val, y_val, epsilon=0.05, n_moves=20)
    >>> all(m.n_splits_ <= 4 for m in found)
    True
    """
    if metric not in ("log_loss", "auc"):
        raise ValueError("metric must be 'log_loss' or 'auc'.")
    if isinstance(epsilon, bool) or not isinstance(epsilon, Real) or not 0 <= epsilon < np.inf:
        raise ValueError("epsilon must be finite and >= 0.")
    for name, value, low in (("n_moves", n_moves, 0), ("max_shift", max_shift, 1),
                             ("n_alternatives", n_alternatives, 1), ("sweeps", sweeps, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < low:
            raise ValueError(f"{name} must be an integer >= {low}.")
    if isinstance(exclude, (str, bytes)):
        raise ValueError("exclude must be a sequence of features, not a string.")
    inner = _inner(model)
    names = inner._names(None) or [f"x{j}" for j in range(inner.n_features_in_)]
    banned = {inner._feature_index(f) for f in exclude}
    if not all(0 <= f < len(names) for f in banned):
        raise IndexError("exclude has a feature index out of range.")
    search = _Search(inner, X, y, X_val, y_val, sample_weight, sample_weight_val, epsilon,
                     metric, monotone, sweeps)
    if not np.isfinite(search.reference[metric]):
        raise ValueError(f"the {metric} of the model on (X_val, y_val) is not finite; the "
                         "validation data needs both classes.")
    members, seen, removals = [], set(), []
    nearest = []  # the closest model outside epsilon: where to search from without members

    def consider(record):
        """Add the record unless its structure is known; returns whether it is close enough."""
        key = _structure(record["model"])
        ok = search.accepts(record)
        if key not in seen:
            seen.add(key)
            if ok:
                members.append(record)
            elif np.isfinite(record["delta"]) and (
                    not nearest or record["delta"] < nearest[0]["delta"]):
                nearest[:] = [record]
        return ok

    if not _features(inner) & banned:
        start, origin = inner, "original"
        if not search.is_monotone(inner):
            start, origin = search.refit(_copy_model(inner)), "original, monotone"
        if search.is_monotone(start):
            consider(search.judge(start, origin))
    out_sets = [banned] if _features(inner) & banned else []
    out_sets += [banned | {f} for f in sorted(_features(inner) - banned)]
    for out in out_sets:
        grown = regrow_without(inner, out, search.Xb, search.target, search.w)
        label = [str(names[f]) for f in sorted(out)]
        # the leaves as grown (shrunken, like the reference) or refitted, like every move
        records = [search.judge(m, "without " + ", ".join(label))
                   for m in (grown, search.refit(_copy_model(grown))) if search.is_monotone(m)]
        if records:
            record = min(records, key=lambda r: r["delta"])
            removals.append(dict(without=label, log_loss=record["log_loss"], auc=record["auc"],
                                 delta=record["delta"], within=consider(record)))
        else:
            removals.append(dict(without=label, log_loss=np.nan, auc=np.nan,
                                 delta=np.inf, within=False))
    rng = np.random.default_rng(random_state)
    for _ in range(int(n_moves)):
        pool = members or nearest
        if not pool:
            break
        parent = pool[rng.integers(len(pool))]["model"]
        candidate = _move(parent, search, banned, int(max_shift), int(n_alternatives), rng)
        if candidate is None or _structure(candidate) in seen:
            continue
        refitted = search.refit(candidate)
        if search.monotone and not search.is_monotone(refitted):
            continue
        consider(search.judge(refitted, "move"))
    members.sort(key=lambda r: r["delta"])
    return RashomonSet(members, inner, search.reference, removals, float(epsilon), metric)


class RashomonSet:
    """The models found by ``rashomon_set``, best first on the validation data.

    A sequence of fitted estimators: ``len(s)``, ``s[0]``, ``for model in s``. Each one has
    the whole reading, editing and export API. The tables are pandas DataFrames, with one
    row per model numbered as in the sequence, per feature or per client.
    """

    def __init__(self, records, reference, reference_scores, removals, epsilon, metric):
        self._records = list(records)
        self.reference_ = reference
        self.reference_scores_ = dict(reference_scores)
        self._removals = list(removals)
        self.epsilon, self.metric = epsilon, metric

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, i: int) -> InterleavedTreeClassifier:
        return self._records[i]["model"]

    def __iter__(self) -> Iterator[InterleavedTreeClassifier]:
        return (r["model"] for r in self._records)

    def __repr__(self) -> str:
        unit = f"{self.epsilon:.2%} of log-loss" if self.metric == "log_loss" else (
            f"{self.epsilon:g} of AUC")
        return f"RashomonSet({len(self)} models within {unit})"

    def _names(self):
        return self.reference_._names(None) or [
            f"x{j}" for j in range(self.reference_.n_features_in_)]

    def _nonempty(self):
        if not self._records:
            raise ValueError("the set is empty: no model was found within epsilon.")

    # ---------------------------------------------------------------- the models

    def summary(self) -> Any:
        """One row per model: where it came from, its validation scores, ``delta`` (how much
        worse than the reference; negative = better), its size, and how many of its cuts are
        not in the reference."""
        pd = _pandas()
        base = _cuts(self.reference_)
        rows = [dict(origin=r["origin"], delta=r["delta"], log_loss=r["log_loss"], auc=r["auc"],
                     cuts=r["model"].n_splits_, trees=len(r["model"].trees_),
                     features=len(_features(r["model"])),
                     new_cuts=(_cuts(r["model"]) - base).total())
                for r in self._records]
        return pd.DataFrame(rows, columns=["origin", "delta", "log_loss", "auc", "cuts", "trees",
                                           "features", "new_cuts"]).rename_axis("model")

    def removals(self) -> Any:
        """What it cost to grow the model again without each of its features (with
        ``exclude``, on top of those), with the leaves as grown or refitted, whichever is
        better on the validation data. ``within=False`` is evidence, not proof, that the
        feature is needed: other models without it were not searched exhaustively."""
        pd = _pandas()
        return pd.DataFrame(self._removals,
                            columns=["without", "log_loss", "auc", "delta", "within"])

    def without(self, *features: int | str) -> RashomonSet:
        """The models of the set that use none of ``features``."""
        out = {self.reference_._feature_index(f) for f in features}
        return RashomonSet([r for r in self._records if not _features(r["model"]) & out],
                           self.reference_, self.reference_scores_, self._removals, self.epsilon,
                           self.metric)

    def diff(self, i: int, j: int | None = None) -> dict[str, list[str]]:
        """Cuts that only model ``i`` or only the other has (``j``, or the reference)."""
        a, b = _cuts(self[i]), _cuts(self.reference_ if j is None else self[j])
        return {"only_this": sorted((a - b).elements()), "only_other": sorted((b - a).elements())}

    def evaluate(self, X: ArrayLike, y: ArrayLike,
                 sample_weight: ArrayLike | None = None) -> Any:
        """The scores of every model on new data, against the reference on the same data.
        ``within`` tells which ones are still inside ``epsilon`` there."""
        pd = _pandas()
        Xb, target, w = self.reference_._binned_data(X, y, sample_weight)
        w = _unit(as_weights(w, len(Xb)))
        ref = _scores(target, _margin(self.reference_, Xb), w)
        rows = []
        for model in self:
            s = _scores(target, _margin(model, Xb), w)
            d = _delta(s, ref, self.metric)
            rows.append(dict(delta=d, **s, within=bool(d <= self.epsilon)))
        return pd.DataFrame(rows, columns=["delta", "log_loss", "auc", "within"]
                            ).rename_axis("model")

    # ---------------------------------------------------------------- features and clients

    def importance(self, X: ArrayLike) -> Any:
        """Range of each feature's importance over the models, on ``X``.

        The importance in one model is the mean |contribution| of the trees that use the
        feature (shared equally when a tree uses several), normalized to sum 1. ``used`` is
        the share of the models that cut the feature. Features no model uses are left out."""
        pd = _pandas()
        self._nonempty()
        shares = np.array([feature_importance_shares(m, X) for m in self])
        used = np.array([[f in _features(m) for f in range(shares.shape[1])] for m in self])
        table = pd.DataFrame(dict(used=used.mean(axis=0), min=shares.min(axis=0),
                                  mean=shares.mean(axis=0), max=shares.max(axis=0)),
                             index=pd.Index(self._names(), name="feature"))
        return table[used.any(axis=0)].sort_values("mean", ascending=False, kind="stable")

    def scores(self, X: ArrayLike) -> FloatArray:
        """Logit of ``classes_[1]`` per model (rows) and row of ``X`` (columns)."""
        self._nonempty()
        Xb = self.reference_._binned_input(X)
        return np.array([_margin(m, Xb) for m in self])

    def decisions(self, X: ArrayLike, *, capacity: float | None = None,
                  threshold: float | None = None) -> Any:
        """Which rows of ``X`` are selected whatever the model, and which depend on it.

        A model selects the ``capacity`` rows with the highest ``P(classes_[1])`` (a fraction
        below 1, or a number of rows), or every row with that probability at or above
        ``threshold``. Give one of the two.

        Returns a DataFrame with one row per row of ``X``: ``selected`` (share of the models
        that select it), ``rank_min``, ``rank_median``, ``rank_max`` (1 = highest
        probability; ties get their mean rank) and ``status``:

        - ``"always"`` / ``"never"``: every model agrees;
        - ``"depends"``: some model selects it and another does not;
        - ``"tied"``: models do not contradict each other, but in some the row is tied with
          others at the last places of the capacity, so the tie-break decides. A tied row
          counts in ``selected`` as the places left divided by the rows tied.

        One dissenting model is enough for ``"depends"``, so that group grows with the number
        of models; ``selected`` tells how divided they are.
        """
        pd = _pandas()
        from scipy.stats import rankdata
        if (capacity is None) == (threshold is None):
            raise ValueError("give either capacity or threshold.")
        s = self.scores(X)
        n = s.shape[1]
        if threshold is not None:
            if not 0 < threshold < 1:
                raise ValueError("threshold must be a probability between 0 and 1.")
            chosen = (s >= np.log(threshold / (1 - threshold))).astype(float)
        else:
            k = int(capacity) if isinstance(capacity, Integral) else int(round(capacity * n))
            if isinstance(capacity, bool) or capacity <= 0 or not 1 <= k < n:
                raise ValueError("capacity must select at least one row and not all of them.")
            last = np.partition(s, n - k, axis=1)[:, n - k][:, None]
            above, tied = s > last, s == last
            places = (k - above.sum(axis=1)) / tied.sum(axis=1)
            chosen = above + tied * places[:, None]
        ranks = rankdata(-s, axis=1)
        yes, no = chosen >= 1, chosen <= 0
        status = np.select([yes.all(axis=0), no.all(axis=0), yes.any(axis=0) & no.any(axis=0)],
                           ["always", "never", "depends"], "tied")
        return pd.DataFrame(dict(selected=chosen.mean(axis=0), rank_min=ranks.min(axis=0),
                                 rank_median=np.median(ranks, axis=0),
                                 rank_max=ranks.max(axis=0), status=status),
                            index=X.index if hasattr(X, "iloc") else None)


def _cuts(model):
    """The cuts of a model as text, with repetitions."""
    names = model._names(None) or [f"x{j}" for j in range(model.n_features_in_)]
    return Counter(model._cut_text(int(f), int(t), str(names[int(f)]), 6, le="<=")
                   for tree in model.trees_
                   for f, t, lft in zip(tree.feature, tree.threshold, tree.left) if lft != -1)
