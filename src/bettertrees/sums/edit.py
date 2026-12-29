"""Mechanical editing of a fitted sum of trees, and its local Rashomon view.

Every sum whose prediction is ``base_margin_ + Σ_k tree_k`` (FIGS, the sums of
optimal trees, the bagged/Rashomon FIGS, ``CompactTreeBooster``,
``AdditiveTreeBooster``) gets these methods. Cuts live on the bins learned at fit
time: a new threshold snaps to the nearest bin edge (the method returns the value
actually used). After a
structural edit the leaves keep their old values until ``refit_leaves`` is
called with data, so an edit is never silently re-estimated.

Editing          ``prune``, ``set_cut``, ``split_leaf``, ``add_stump``, ``drop_tree``,
                 ``merge_duplicates``, ``set_leaf_value``, ``refit_leaves`` (all or some
                 trees, optionally under monotone constraints)
Constraints      ``monotone_violations``, ``enforce_monotone``
Rashomon view    ``cut_alternatives``: other cuts for one node whose refitted
                 model is within ``epsilon`` of the current loss.

Every edit keeps ``predict``, ``rules``, ``to_dict``, ``get_trees``,
``predict_contributions`` and ``to_shap_model`` consistent, because they all
read the same ``trees_``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import numpy as np
from sklearn.utils.validation import check_is_fitted

from .._typing import ArrayLike, MonotoneConstraints, SelfT
from ._common import (
    BinnedSumMixin,
    as_weights,
    grad_hess,
    log_loss_margin,
    subtree_leaves,
)
from ._figs_kernels import sweep_leaves
from ._kernels import best_cut_1d, hist_1d, newton_leaf_values


def _reachable(tree):
    """Rebuild ``tree`` with only the nodes reachable from the root (preorder)."""
    from .smalltrees import SmallTree
    new = SmallTree()
    new.value = np.array([tree.value[0]], dtype=np.float64)

    def copy(old, node):
        if tree.left[old] == -1:
            new.value[node] = tree.value[old]
            return
        left, right = new.split(node, tree.feature[old], tree.threshold[old])
        copy(tree.left[old], left)
        copy(tree.right[old], right)

    copy(0, 0)
    return new


def _key(tree, cut=lambda f, t: int(t)):
    """Structure of a tree (cuts only), for merging identical trees. ``cut(f, t)`` is what
    identifies a cut on ``f`` (the bin; the set of categories in a categorical cut)."""
    def walk(node):
        if tree.left[node] == -1:
            return None
        f, t = int(tree.feature[node]), int(tree.threshold[node])
        return (f, cut(f, t), walk(tree.left[node]), walk(tree.right[node]))
    return walk(0)


def _interval_bits(f, t):
    """Bins 0..t, as a bitmask: what an ordered cut sends left."""
    return (1 << (int(t) + 1)) - 1


def _leaf_boxes(tree, left_bits=_interval_bits, start=lambda f: -1):
    """{leaf: {feature: bitmask}}: the bins of each feature that can reach the leaf.

    ``left_bits(f, t)`` gives the bins a cut sends left and ``start(f)`` the bins allowed
    at the root (-1 = all)."""
    out = {}

    def walk(node, box):
        if tree.left[node] == -1:
            out[node] = box
            return
        f, t = int(tree.feature[node]), int(tree.threshold[node])
        allowed, left = box.get(f, start(f)), left_bits(f, t)
        walk(tree.left[node], {**box, f: allowed & left})
        walk(tree.right[node], {**box, f: allowed & ~left})

    walk(0, {})
    return out


def _compatible(a, b, skip):
    """Boxes ``a`` and ``b`` overlap on every feature except ``skip``."""
    return all(a.get(f, -1) & b.get(f, -1) for f in set(a) | set(b) if f != skip)


def _monotone_pairs(tree, feature, left_bits=_interval_bits):
    """(low leaf, high leaf) pairs that must be ordered for monotonicity in
    ``feature``: for every cut on ``feature``, a leaf of its left subtree and a
    leaf of its right subtree reachable from each other by changing ``feature`` only."""
    boxes = _leaf_boxes(tree, left_bits)
    pairs = []
    for k in range(len(tree.feature)):
        if tree.left[k] != -1 and int(tree.feature[k]) == feature:
            for a in subtree_leaves(tree, tree.left[k]):
                for b in subtree_leaves(tree, tree.right[k]):
                    if _compatible(boxes[a], boxes[b], feature):
                        pairs.append((a, b))
    return pairs


def _project_monotone(tree, constraints, weights=None, max_passes=2000,
                      left_bits=_interval_bits):
    """Weighted L2 isotonic projection onto the monotone cone (Dykstra's algorithm).

    Minimizes ``sum_i w_i (x_i - v_i)^2`` subject to ``sign * (x_a - x_b) <= 0`` for every
    constrained leaf pair ``(a, b)``, preserving the weighted mean exactly."""
    wts = np.ones(len(tree.feature)) if weights is None else np.maximum(weights, 1e-12)
    wts = np.asarray(wts, dtype=np.float64)
    # Orient every constraint as x[u] <= x[w]
    edges = [(a, b) if sign > 0 else (b, a)
             for f, sign in constraints.items()
             for a, b in _monotone_pairs(tree, f, left_bits)]
    if not edges:
        return tree
    x = np.asarray(tree.value, dtype=np.float64).copy()
    q = np.zeros(len(edges), dtype=np.float64)
    for _ in range(max_passes):
        max_change = 0.0
        for e, (u, w) in enumerate(edges):
            old_u, old_w = x[u], x[w]
            xu = old_u + q[e] / wts[u]
            xw = old_w - q[e] / wts[w]
            if xu > xw:
                qn = (wts[u] * wts[w] / (wts[u] + wts[w])) * (xu - xw)
                x[u] = xu - qn / wts[u]
                x[w] = xw + qn / wts[w]
                q[e] = qn
            else:
                x[u] = xu
                x[w] = xw
                q[e] = 0.0
            change = max(abs(x[u] - old_u), abs(x[w] - old_w))
            if change > max_change:
                max_change = change
        if max_change <= 1e-12 and all(x[u] - x[w] <= 1e-12 for u, w in edges):
            break
    tree.value = x
    return tree


class TreeEditMixin(BinnedSumMixin):
    """Editing and local Rashomon methods for sums stored in ``trees_``."""

    # ---------------------------------------------------------------- helpers

    def _check_node(self, tree, node, internal=None):
        check_is_fitted(self, "trees_")
        if not 0 <= tree < len(self.trees_):
            raise IndexError(f"tree {tree} out of range (0..{len(self.trees_) - 1}).")
        t = self.trees_[tree]
        if not 0 <= node < len(t.feature):
            raise IndexError(f"node {node} out of range for tree {tree}.")
        if internal is True and t.left[node] == -1:
            raise ValueError(f"node {node} of tree {tree} is a leaf, not a cut.")
        if internal is False and t.left[node] != -1:
            raise ValueError(f"node {node} of tree {tree} is a cut, not a leaf.")
        return t

    def _tree_key(self, tree):
        return _key(tree)

    def _rows_at(self, tree, node, Xb):
        """Boolean mask of the binned rows that reach ``node`` of ``tree``."""
        parent = {c: (k, s) for k, (lc, rc) in enumerate(zip(tree.left, tree.right)) if lc != -1
                  for c, s in ((lc, 0), (rc, 1))}
        rows = np.ones(len(Xb), dtype=bool)
        while node in parent:
            node, side = parent[node]
            go = self._goes_left(tree.feature[node], tree.threshold[node], Xb)
            rows &= go if side == 0 else ~go
        return rows

    # A cut outside a tree is (feature, spec): the spec is the bin of an ordered cut and the
    # tuple of codes going left of a categorical one, so it means the same in any copy.

    def _best_cuts(self, Xb, g, h, w, lam, min_weight):
        """(gain per feature, best cut spec per feature) for the given rows."""
        nb = self._n_bins()
        gains, cuts = best_cut_1d(hist_1d(np.ascontiguousarray(Xb), g, h, w, int(nb.max())),
                                  nb, lam, min_weight)
        return gains, [int(c) for c in cuts]

    def _cut_spec(self, f, t):
        return int(t)

    def _store_cut(self, f, spec):
        """The ``threshold`` entry that represents ``spec`` in this model's trees."""
        return int(spec)

    def _set_node_cut(self, tree, node, f, spec):
        t = self.trees_[tree]
        t.feature[node], t.threshold[node] = int(f), self._store_cut(f, spec)

    def _snap(self, feature, threshold):
        """(bin, real threshold) of the bin edge closest to ``threshold``."""
        if not 0 <= feature < len(self.bin_edges_):
            raise IndexError(f"feature {feature} out of range.")
        if float(threshold) == -np.inf:  # how get_trees and cut_alternatives write "is missing"
            return 0, -np.inf
        edges = np.asarray(self.bin_edges_[feature], dtype=np.float64)
        if len(edges) == 0:
            raise ValueError(f"feature {feature} is constant in the training data: no cut.")
        k = int(np.argmin(np.abs(edges - float(threshold))))
        return k + 1, float(edges[k])

    def _cut_display(self, f, t):
        """The threshold of a stored cut as the editing methods take it."""
        return self._threshold_value(f, t)

    def _feature_index(self, feature):
        if isinstance(feature, str):
            names = getattr(self, "feature_names_in_", None)
            if names is None or feature not in list(names):
                raise KeyError(f"unknown feature {feature!r}.")
            return int(list(names).index(feature))
        return int(feature)

    def _binned_data(self, X, y, sample_weight):
        check_is_fitted(self, "trees_")
        Xb = self._binned_input(X)
        yv = np.asarray(y)
        if yv.shape != (len(Xb),):
            raise ValueError("y must be a vector aligned with X.")
        target = (yv == self.classes_[1]).astype(np.float64)
        if not np.isin(yv, self.classes_).all():
            raise ValueError("y has labels not seen at fit time.")
        return Xb, target, as_weights(sample_weight, len(Xb))

    def _refit_lam(self, lam):
        """The penalty of a refit: ``lam``, else the fitted one (0 included), else 1."""
        lam = getattr(self, "lam_", None) if lam is None else lam
        return 1.0 if lam is None else lam

    def _refit_binned(self, Xb, target, w, lam, sweeps, trees=None, refit_base=True,
                      monotone=None, ids=None):
        """Newton backfitting of the leaves of ``trees`` (indices; None = all) and,
        with ``refit_base``, of the base; the other trees stay frozen. With
        ``monotone`` ({feature index: +1/-1}) every step is projected back onto
        the monotone set (pooling of violating leaves, weighted by hessian mass).
        ``ids``: the node of each row in each tree, when the caller knows it."""
        lam_old, lr_old = getattr(self, "lam_", None), getattr(self, "learning_rate_", None)
        self.lam_, self.learning_rate_ = float(lam), 1.0
        cap = getattr(self, "max_delta_step", None)
        cap_val = np.inf if cap is None else float(cap)
        active = range(len(self.trees_)) if trees is None else sorted(set(trees))
        if ids is None:
            ids = [self._node_ids(t, Xb) for t in self.trees_]
        margin = np.full(len(Xb), float(self.base_margin_))
        for t, i in zip(self.trees_, ids):
            margin = margin + t.value[i]
        if not monotone and self.trees_:
            margin = self._sweep(target, w, margin, ids, active, sweeps, refit_base, cap_val)
            sweeps = 0
        for _ in range(int(sweeps)):
            for k in active:
                tree = self.trees_[k]
                g, h = grad_hess(target, margin, w)
                old = tree.value[ids[k]]
                step = newton_leaf_values(ids[k], g, h, len(tree.feature), self.lam_)
                if np.isfinite(cap_val):
                    step = np.clip(step, -cap_val, cap_val)
                tree.value = tree.value + step
                if monotone:
                    mass = np.bincount(ids[k], weights=h, minlength=len(tree.feature))
                    _project_monotone(tree, monotone, mass, left_bits=self._left_bits)
                margin = margin + tree.value[ids[k]] - old
            if refit_base:
                g, h = grad_hess(target, margin, w)
                delta = -float(np.sum(g)) / max(float(np.sum(h)), 1e-12)
                self.base_margin_ += delta
                margin = margin + delta
        self.lam_, self.learning_rate_ = lam_old, lr_old
        return margin

    def _sweep(self, target, w, margin, ids, active, sweeps, refit_base, cap=np.inf):
        """The passes of ``_refit_binned`` without constraints, compiled."""
        size = max(len(t.feature) for t in self.trees_)
        value = np.zeros((len(self.trees_), size))
        for row, t in zip(value, self.trees_):
            row[:len(t.feature)] = t.value
        ids, active = np.asarray(ids, dtype=np.uint16), np.asarray(list(active), dtype=np.int64)
        scratch = np.empty((len(margin), 2))
        target = np.ascontiguousarray(target, dtype=np.float64)
        w = np.ascontiguousarray(w, dtype=np.float64)
        for _ in range(int(sweeps)):
            sweep_leaves(target, w, margin, scratch, ids, value, active, self.lam_, cap)
            if refit_base:
                g, h = np.sum(scratch[:, 0]), np.sum(scratch[:, 1])
                delta = -float(g) / max(float(h), 1e-12)
                self.base_margin_ += delta
                margin += delta
        for k in active:
            self.trees_[k].value = value[k, :len(self.trees_[k].feature)].copy()
        return margin

    # ---------------------------------------------------------------- editing

    def prune(self: SelfT, tree: int, node: int, X: ArrayLike | None = None,
              sample_weight: ArrayLike | None = None) -> SelfT:
        """Turn the cut ``node`` of ``tree`` into a leaf (its subtree is removed).

        The new leaf takes the mean of the removed leaves, weighted by the rows of
        ``X`` that reach each one (pass the training data). Without ``X`` the mean
        is unweighted, because leaf sizes are not stored: a tiny leaf then counts as
        much as a large one. ``refit_leaves`` re-estimates properly. Returns self."""
        t = self._check_node(tree, node, internal=True)
        stack, leaves = [node], []
        while stack:
            k = stack.pop()
            if t.left[k] == -1:
                leaves.append(k)
            else:
                stack += [t.left[k], t.right[k]]
        vals = np.array([t.value[k] for k in leaves], dtype=np.float64)
        value = float(vals.mean())
        if X is not None:
            Xb = self._binned_input(X)
            w = as_weights(sample_weight, len(Xb))
            ids = self._node_ids(t, Xb)
            mass = np.array([w[ids == k].sum() for k in leaves])
            if mass.sum() > 0:
                value = float(vals @ mass / mass.sum())
        t.left[node] = t.right[node] = -1
        t.feature[node] = t.threshold[node] = -1
        t.value[node] = value
        self.trees_[tree] = _reachable(t)
        return self

    def set_cut(self, tree: int, node: int, feature: int | str,
                threshold: float | str | Collection[Any]) -> Any:
        """Change the cut of ``node`` to ``feature <= threshold`` (children kept).

        ``feature`` is an index or a column name; the threshold snaps to the
        nearest bin edge. Returns the real threshold used. On a categorical feature
        ``threshold`` is the set of categories that go left (include ``None`` to send
        missing values left; unseen categories go right)."""
        t = self._check_node(tree, node, internal=True)
        f = self._feature_index(feature)
        b, real = self._snap(f, threshold)
        t.feature[node], t.threshold[node] = f, b
        return real

    def split_leaf(self, tree: int, leaf: int, feature: int | str,
                   threshold: float | str | Collection[Any]) -> tuple[int, int, Any]:
        """Add the cut ``feature <= threshold`` at ``leaf`` (both children inherit its
        value; call ``refit_leaves`` to re-estimate). Returns (left, right, real threshold)."""
        t = self._check_node(tree, leaf, internal=False)
        f = self._feature_index(feature)
        b, real = self._snap(f, threshold)
        left, right = t.split(leaf, f, b)
        return left, right, real

    def add_stump(self, feature: int | str, threshold: float | str | Collection[Any],
                  left_value: float = 0.0, right_value: float = 0.0) -> tuple[int, Any]:
        """Append a one-cut tree (a new rule) to the sum. Returns (tree index, real threshold)."""
        from .smalltrees import SmallTree
        check_is_fitted(self, "trees_")
        f = self._feature_index(feature)
        b, real = self._snap(f, threshold)
        t = SmallTree()
        t.split(0, f, b)
        t.value = np.array([0.0, float(left_value), float(right_value)])
        self.trees_.append(t)
        return len(self.trees_) - 1, real

    def drop_tree(self: SelfT, tree: int) -> SelfT:
        """Remove a whole tree from the sum. Returns self."""
        self._check_node(tree, 0)
        del self.trees_[tree]
        return self

    def merge_duplicates(self) -> int:
        """Merge trees with identical cuts into one (values add up; predictions
        unchanged). Returns the number of trees removed."""
        check_is_fitted(self, "trees_")
        kept, index = [], {}
        for tree in self.trees_:
            k = self._tree_key(tree)
            if k is None:  # a constant tree: fold it into the base
                self.base_margin_ += float(tree.value[0])
                continue
            if k in index:
                # Node IDs depend on the order cuts were added. Match both
                # trees in preorder before adding corresponding leaf values.
                kept[index[k]].value = kept[index[k]].value + _reachable(tree).value
            else:
                index[k] = len(kept)
                kept.append(_reachable(tree))
        removed = len(self.trees_) - len(kept)
        self.trees_ = kept
        return removed

    def set_leaf_value(self: SelfT, tree: int, node: int, value: float) -> SelfT:
        """Overwrite the logit value of a leaf (e.g. a business override). Returns self."""
        t = self._check_node(tree, node, internal=False)
        t.value[node] = float(value)
        return self

    def refit_leaves(self: SelfT, X: ArrayLike, y: ArrayLike,
                     sample_weight: ArrayLike | None = None, lam: float | None = None,
                     sweeps: int = 5, trees: Sequence[int] | None = None,
                     refit_base: bool = True,
                     monotone: MonotoneConstraints | None = None) -> SelfT:
        """Re-estimate the leaves for the current structure (cuts are not changed).

        Full Newton backfitting on (X, y) with L2 penalty ``lam`` (default: the
        fitted ``lam_``, or 1). ``trees``: indices of the trees to refit (the
        others stay frozen; None = all). ``refit_base``: also re-estimate the base.
        ``monotone``: {feature (index or name): +1 increasing / -1 decreasing};
        every Newton step is projected, so the result is monotone. Returns self."""
        Xb, target, w = self._binned_data(X, y, sample_weight)
        lam = self._refit_lam(lam)
        if trees is not None:
            for k in trees:
                self._check_node(k, 0)
        cons = self._constraints(monotone)
        self._refit_binned(Xb, target, w, lam, sweeps, trees, refit_base, cons)
        return self

    # ---------------------------------------------------------------- constraints

    def _constraints(self, monotone):
        if not monotone:
            return None
        out = {}
        for f, sign in monotone.items():
            if sign not in (1, -1):
                raise ValueError("monotone directions must be +1 or -1.")
            j = self._feature_index(f)
            self._check_ordered(j)
            out[j] = int(sign)
        return out

    def _check_ordered(self, f):
        if self._is_categorical(f):
            raise ValueError(f"feature {f} is categorical: its categories have no order, so "
                             "monotonicity is not defined.")

    def monotone_violations(self, feature: int | str, increasing: bool = True,
                            tol: float = 1e-12) -> list[tuple[int, int, int, float]]:
        """Leaf pairs that break monotonicity in ``feature``, as a list of
        ``(tree, lower_leaf, upper_leaf, gap)`` (empty = monotone). Exact per
        tree: for every cut on ``feature``, each leaf of its left subtree is
        compared with each leaf of its right subtree reachable by changing
        ``feature`` only; a sum of monotone trees is monotone."""
        check_is_fitted(self, "trees_")
        f = self._feature_index(feature)
        self._check_ordered(f)
        sign = 1 if increasing else -1
        out = []
        for i, t in enumerate(self.trees_):
            for a, b in _monotone_pairs(t, f, self._left_bits):
                gap = sign * (t.value[a] - t.value[b])
                if gap > tol:
                    out.append((i, a, b, float(gap)))
        return out

    def enforce_monotone(self: SelfT, monotone: MonotoneConstraints) -> SelfT:
        """Make the sum monotone ({feature: +1/-1}) by pooling violating leaves
        (equal weights; ``refit_leaves(..., monotone=...)`` weighs by data). Returns self."""
        check_is_fitted(self, "trees_")
        cons = self._constraints(monotone)
        for t in self.trees_:
            _project_monotone(t, cons, left_bits=self._left_bits)
        return self

    # ---------------------------------------------------------------- Rashomon

    def cut_alternatives(self, X: ArrayLike, y: ArrayLike, tree: int, node: int, *,
                         X_val: ArrayLike | None = None, y_val: ArrayLike | None = None,
                         sample_weight: ArrayLike | None = None,
                         sample_weight_val: ArrayLike | None = None,
                         top: int = 5, epsilon: float = 0.01, lam: float | None = None,
                         min_weight: float | None = None,
                         sweeps: int = 3) -> list[dict[str, Any]]:
        """Other cuts for ``node`` that fit about as well (local Rashomon set).

        For each feature, the best cut for the rows of ``(X, y)`` reaching ``node``
        (Newton gain against the rest of the sum) is tried in place of the current one;
        every candidate model is refitted on ``(X, y)`` and scored by log-loss on
        ``(X_val, y_val)`` when provided, or on ``(X, y)`` otherwise. Pass held-out data
        as ``X_val, y_val`` (with the training data in ``X, y``) to judge alternatives
        out of sample. Returns a list of dicts
        ``{feature, feature_name, threshold, loss, delta, current}`` sorted by loss
        (in a categorical cut ``threshold`` is the list of categories going left),
        keeping the current cut and the candidates within ``epsilon`` (relative) of the
        best, at most ``top`` + 1 rows. The model is not changed.
        """
        import copy
        if (X_val is None) != (y_val is None):
            raise ValueError("give both X_val and y_val, or neither.")
        t = self._check_node(tree, node, internal=True)
        Xb, target, w = self._binned_data(X, y, sample_weight)
        if X_val is not None:
            Xv, yv, wv = self._binned_data(X_val, y_val, sample_weight_val)
        lam = self._refit_lam(lam)
        min_w = float(getattr(self, "min_weight", 0.0)) if min_weight is None else float(min_weight)
        rows = self._rows_at(t, node, Xb)
        others = self.base_margin_ + sum(
            (u.value[self._node_ids(u, Xb)] for j, u in enumerate(self.trees_) if j != tree),
            np.zeros(len(Xb)))
        g, h = grad_hess(target[rows], others[rows], w[rows])
        gains, cuts = self._best_cuts(Xb[rows], g, h, w[rows], lam, min_w)
        f0 = int(t.feature[node])
        current = (f0, self._cut_spec(f0, t.threshold[node]))
        cands = {current}
        for f in np.argsort(-gains):
            if gains[f] > 0 and len(cands) <= 3 * top:
                cands.add((int(f), cuts[f]))
        names = getattr(self, "feature_names_in_", None)
        out = []
        for f, b in cands:
            m = copy.deepcopy(self)
            m._set_node_cut(tree, node, f, b)
            margin = m._refit_binned(Xb, target, w, lam, sweeps)
            if X_val is not None:
                m_val = np.full(len(Xv), float(m.base_margin_))
                for u in m.trees_:
                    m_val = m_val + u.value[m._node_ids(u, Xv)]
                loss = log_loss_margin(yv, m_val, wv)
            else:
                loss = log_loss_margin(target, margin, w)
            real = m._cut_display(f, m.trees_[tree].threshold[node])
            out.append(dict(feature=f, feature_name=None if names is None else str(names[f]),
                            threshold=real, loss=loss, current=(f, b) == current))
        best = min(r["loss"] for r in out)
        for r in out:
            r["delta"] = 0.0 if best <= 0.0 and r["loss"] <= 0.0 else (
                np.inf if best <= 0.0 else r["loss"] / best - 1)
        out.sort(key=lambda r: r["loss"])
        near = [r for r in out if r["delta"] <= epsilon and not r["current"]][:top]
        return sorted(near + [r for r in out if r["current"]], key=lambda r: r["loss"])
