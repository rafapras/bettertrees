"""Columns that are not numbers in the Interleaved Tree Model: categories and ordered text.

``MixedColumns`` turns them into bins, searches their cuts and says how each cut reads; the
model itself, its editing and its exports are the ones of every sum.

Categorical cuts follow the Newton-ratio order of Fisher (Spec R5).


For binary classification under second-order Newton loss, each category ``c``
inside a leaf carries sufficient statistics ``(G_c, H_c, W_c)``. Ordering active
categories (``W_c > 0``) by the smoothed Newton ratio

    r_c = G_c / (H_c + cat_smooth)

and scanning the ``C - 1`` prefixes finds a binary subset partition
``x_j in S_L`` vs ``x_j not in S_L`` in ``O(C log C)`` time. Because
``G^2 / (H + lam)`` is jointly convex in ``(G, H)``, when ``cat_smooth = 0``
the scan recovers the exact globally optimal subset partition among all
``2^{C-1} - 1`` bipartitions (matching exhaustive search).
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np
from numba import njit

from .._typing import ArrayLike, FeatureNames, FloatArray
from ..bins import fit_bin_edges, transform_bins_row_major
from ._common import _cast_input, _weight_total, as_target, bin_threshold, threads_for
from ._kernels import hist_1d
from .edit import _key
from .profiles import _num

MAX_CAT_CODES = 253


@njit(cache=True)
def _cat_score(G, H, lam):
    return G * G / (H + lam) if H + lam > 0.0 else 0.0  # lam = 0 and a side without rows


@njit(cache=True)
def _best_num_hist(hist, nb, lam, min_weight):
    G, H, W = 0.0, 0.0, 0.0
    for b in range(nb):
        G += hist[b, 0]
        H += hist[b, 1]
        W += hist[b, 2]
    parent = _cat_score(G, H, lam)
    best_gain = 0.0
    best_t = -1
    GL, HL, WL = 0.0, 0.0, 0.0
    for t in range(nb - 1):
        GL += hist[t, 0]
        HL += hist[t, 1]
        WL += hist[t, 2]
        if min_weight > WL or min_weight > W - WL:
            continue
        gain = _cat_score(GL, HL, lam) + _cat_score(G - GL, H - HL, lam) - parent
        if gain > best_gain:
            best_gain = gain
            best_t = t
    return best_gain, best_t


@njit(cache=True)
def _best_cat_hist(
    hist,
    nc,
    lam,
    cat_smooth,
    min_weight,
    min_cat_weight=0.0,
    cat_dof_penalty=0.0,
    max_subset_size=0,
):
    """Fisher-ordered scan over active categories (0..nc-1); returns (gain, left_mask)."""
    G, H, W = 0.0, 0.0, 0.0
    n_kept = 0
    n_rare = 0
    G_rare, H_rare, W_rare = 0.0, 0.0, 0.0
    cat_to_grp = np.full(nc, -1, dtype=np.int64)
    for c in range(nc):
        wc = hist[c, 2]
        G += hist[c, 0]
        H += hist[c, 1]
        W += wc
        if wc > 0.0:
            if wc < min_cat_weight:
                G_rare += hist[c, 0]
                H_rare += hist[c, 1]
                W_rare += wc
                n_rare += 1
            else:
                cat_to_grp[c] = n_kept
                n_kept += 1
    has_rare = 1 if n_rare > 0 else 0
    n_groups = n_kept + has_rare
    mask = np.ones(nc, dtype=np.bool_)
    if n_groups < 2:
        return 0.0, mask
    if has_rare:
        for c in range(nc):
            if hist[c, 2] > 0.0 and hist[c, 2] < min_cat_weight:
                cat_to_grp[c] = n_kept

    grp_G = np.empty(n_groups, dtype=np.float64)
    grp_H = np.empty(n_groups, dtype=np.float64)
    grp_W = np.empty(n_groups, dtype=np.float64)
    grp_id = np.empty(n_groups, dtype=np.int64)
    pos = 0
    for c in range(nc):
        wc = hist[c, 2]
        if wc > 0.0 and wc >= min_cat_weight:
            grp_G[pos] = hist[c, 0]
            grp_H[pos] = hist[c, 1]
            grp_W[pos] = wc
            grp_id[pos] = c
            pos += 1
    if has_rare:
        grp_G[pos] = G_rare
        grp_H[pos] = H_rare
        grp_W[pos] = W_rare
        grp_id[pos] = nc

    order = np.empty(n_groups, dtype=np.int64)
    ratios = np.empty(n_groups, dtype=np.float64)
    for u in range(n_groups):
        order[u] = u
        denom = grp_H[u] + cat_smooth
        if denom > 0.0:
            ratios[u] = grp_G[u] / denom
        elif grp_G[u] == 0.0:
            ratios[u] = 0.0
        elif grp_G[u] > 0.0:
            ratios[u] = 1e30
        else:
            ratios[u] = -1e30
    # Stable insertion sort (n_groups <= 255) by ratio ascending, tie-break by group id.
    for i in range(1, n_groups):
        key_r = ratios[i]
        key_u = order[i]
        key_id = grp_id[key_u]
        j = i - 1
        while j >= 0 and (
            ratios[j] > key_r or (ratios[j] == key_r and grp_id[order[j]] > key_id)
        ):
            ratios[j + 1] = ratios[j]
            order[j + 1] = order[j]
            j -= 1
        ratios[j + 1] = key_r
        order[j + 1] = key_u

    lam_eff = lam + cat_smooth
    parent = _cat_score(G, H, lam_eff)
    penalty = cat_dof_penalty * (n_groups - 2) if n_groups > 2 else 0.0
    best_gain = 0.0
    best_k = -1
    GL, HL, WL = 0.0, 0.0, 0.0
    best_WL = 0.0
    for k in range(n_groups - 1):
        u = order[k]
        GL += grp_G[u]
        HL += grp_H[u]
        WL += grp_W[u]
        if min_weight > WL or min_weight > W - WL:
            continue
        if max_subset_size > 0:
            left_cnt = k + 1
            right_cnt = n_groups - 1 - k
            m_sub = left_cnt if left_cnt <= right_cnt else right_cnt
            if m_sub > max_subset_size:
                continue
        raw_gain = (
            _cat_score(GL, HL, lam_eff)
            + _cat_score(G - GL, H - HL, lam_eff)
            - parent
        )
        gain = raw_gain - penalty
        if gain > best_gain:
            best_gain = gain
            best_k = k
            best_WL = WL
    if best_k < 0:
        return 0.0, mask
    grp_right = np.zeros(n_groups, dtype=np.bool_)
    for k in range(best_k + 1, n_groups):
        grp_right[order[k]] = True
    default_left = best_WL >= (W - best_WL)
    for c in range(nc):
        g_idx = cat_to_grp[c]
        if g_idx >= 0:
            if grp_right[g_idx]:
                mask[c] = False
        else:
            mask[c] = default_left
    return best_gain, mask


@njit(cache=True)
def best_mixed_cut_1d(
    hist,
    nb,
    is_cat,
    lam,
    cat_smooth,
    min_weight,
    min_cat_weight=0.0,
    cat_dof_penalty=0.0,
    max_subset_size=0,
):
    """Best cut across numeric and categorical features in one leaf histogram."""
    p = hist.shape[0]
    B = hist.shape[1]
    gains = np.zeros(p)
    num_cuts = np.full(p, -1, dtype=np.int64)
    cat_masks = np.ones((p, B), dtype=np.bool_)
    for j in range(p):
        if is_cat[j]:
            gain, m = _best_cat_hist(
                hist[j],
                nb[j],
                lam,
                cat_smooth,
                min_weight,
                min_cat_weight,
                cat_dof_penalty,
                max_subset_size,
            )
            gains[j] = gain
            for c in range(nb[j]):
                cat_masks[j, c] = m[c]
        else:
            gains[j], num_cuts[j] = _best_num_hist(hist[j], nb[j], lam, min_weight)
    return gains, num_cuts, cat_masks


@njit(cache=True)
def cat_tree_leaf_ids(Xb, feature, threshold, left, right, is_cat, cat_masks):
    """Leaf node of each row for a tree mixing numeric and categorical cuts."""
    n = Xb.shape[0]
    ids = np.empty(n, dtype=np.int64)
    for i in range(n):
        node = 0
        while left[node] != -1:
            f = feature[node]
            t = threshold[node]
            if is_cat[f]:
                go_left = cat_masks[t, Xb[i, f]]
            else:
                go_left = Xb[i, f] <= t
            node = left[node] if go_left else right[node]
        ids[i] = node
    return ids


def _is_missing_scalar(v):
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v))
    try:
        import pandas as pd

        return bool(pd.isna(v))
    except Exception:
        return False


def _is_cat_dtype(dtype):
    try:
        import pandas as pd

        if isinstance(dtype, pd.CategoricalDtype):
            return True
        return bool(pd.api.types.is_string_dtype(dtype) or getattr(dtype, "kind", "") == "O")
    except Exception:
        return getattr(dtype, "kind", "") == "O"


def _to_float32_col(col, n):
    """Fast C-level numeric column conversion preserving NaN; what does not fit becomes inf."""
    dtype = getattr(col, "dtype", None)
    if dtype is not None and getattr(dtype, "kind", "") in ("f", "i", "u", "b"):
        with np.errstate(over="ignore"):
            arr = np.asarray(col, dtype=np.float32)
        if arr.shape == (n,):
            return arr
    try:
        import pandas as pd

        if isinstance(col, pd.Series):
            with np.errstate(over="ignore"):
                return pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float32)
    except Exception:
        pass
    values = (np.nan if _is_missing_scalar(v) else float(v) for v in col)
    with np.errstate(over="ignore"):
        return np.fromiter(values, count=n, dtype=np.float32)


def _refuse_inf(col, n):
    """The check of ``_cast_input`` for a column that is otherwise not read."""
    try:
        values = _to_float32_col(col, n)
    except (TypeError, ValueError):  # text in a row without weight
        return
    _cast_input(values, np.float32)


def _fit_cat_col(col, n, max_categories):
    """Vectorized fit-time category mapping: 0=missing, 1=other/unseen, 2..C+1=kept."""
    try:
        import pandas as pd

        if isinstance(col, pd.Series) and isinstance(col.dtype, pd.CategoricalDtype):
            codes = col.cat.codes.to_numpy(dtype=np.int64, copy=False)
            uniques = col.cat.categories.to_list()
        else:
            codes, uniques_idx = pd.factorize(col, sort=False)
            codes = np.asarray(codes, dtype=np.int64)
            uniques = uniques_idx.tolist()
        if len(uniques) == 0:
            return [], {}, np.zeros(n, dtype=np.uint8)
        counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
        active = [(uniques[i], int(counts[i])) for i in range(len(uniques)) if counts[i] > 0]
        ranked = sorted(active, key=lambda kv: (-kv[1], str(kv[0]), repr(kv[0])))
        kept = sorted((kv[0] for kv in ranked[:max_categories]), key=lambda v: (str(v), repr(v)))
        cmap = {val: code for code, val in enumerate(kept, 2)}
        lut = np.ones(len(uniques) + 1, dtype=np.uint8)
        lut[0] = 0  # codes == -1 -> missing (0); non-missing unkept -> other (1)
        for idx_u, val in enumerate(uniques):
            c = cmap.get(val, 1)
            lut[idx_u + 1] = c
        return kept, cmap, lut[codes + 1]
    except Exception:
        counts = {}
        for v in col:
            if _is_missing_scalar(v):
                continue
            counts[v] = counts.get(v, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]), repr(kv[0])))
        kept = sorted((kv[0] for kv in ranked[:max_categories]), key=lambda v: (str(v), repr(v)))
        cmap = {val: code for code, val in enumerate(kept, 2)}
        col_codes = np.fromiter(
            (0 if _is_missing_scalar(v) else cmap.get(v, 1) for v in col),
            count=n,
            dtype=np.uint8,
        )
        return kept, cmap, col_codes


def _transform_cat_col(col, n, kept, cmap):
    """Vectorized predict-time lookup: 0=missing, 1=other/unseen, 2..C+1=kept."""
    if not kept:
        try:
            import pandas as pd

            miss = pd.isna(col)
            return np.where(miss, 0, 1).astype(np.uint8)
        except Exception:
            return np.fromiter(
                (0 if _is_missing_scalar(v) else 1 for v in col),
                count=n,
                dtype=np.uint8,
            )
    try:
        import pandas as pd

        if isinstance(col, pd.Series) and isinstance(col.dtype, pd.CategoricalDtype):
            codes = col.cat.codes.to_numpy(dtype=np.int64, copy=False)
            cats = col.cat.categories.to_list()
            lut = np.ones(len(cats) + 1, dtype=np.uint8)
            lut[0] = 0
            for idx_u, val in enumerate(cats):
                lut[idx_u + 1] = cmap.get(val, 1)
            return lut[codes + 1]
        idx = pd.Index(kept).get_indexer(col)
        miss = np.asarray(pd.isna(col), dtype=bool)
        out = np.ones(n, dtype=np.uint8)
        ok = idx >= 0
        out[ok] = (idx[ok] + 2).astype(np.uint8)
        out[miss] = 0
        return out
    except Exception:
        return np.fromiter(
            (0 if _is_missing_scalar(v) else cmap.get(v, 1) for v in col),
            count=n,
            dtype=np.uint8,
        )


def _fit_lex_ord_col(col, n):
    """Map non-missing values to sorted string ranks (float32, NaN preserved)."""
    vals = []
    miss = np.zeros(n, dtype=bool)
    for i, v in enumerate(col):
        if _is_missing_scalar(v):
            miss[i] = True
            vals.append("")
        else:
            vals.append(str(v))
    arr = np.asarray(vals, dtype=object)
    non_miss = arr[~miss]
    if len(non_miss) == 0:
        return np.empty(0, dtype=object), np.full(n, np.nan, dtype=np.float32)
    vocab = np.unique(non_miss)
    ranks = np.full(n, np.nan, dtype=np.float32)
    ranks[~miss] = np.searchsorted(vocab, non_miss).astype(np.float32)
    return vocab, ranks


def _transform_lex_ord_col(col, n, vocab):
    """Map test strings to lexicographical position via searchsorted (leak-free)."""
    ranks = np.full(n, np.nan, dtype=np.float32)
    if len(vocab) == 0:
        return ranks
    vals = []
    miss = np.zeros(n, dtype=bool)
    for i, v in enumerate(col):
        if _is_missing_scalar(v):
            miss[i] = True
            vals.append("")
        else:
            vals.append(str(v))
    arr = np.asarray(vals, dtype=object)
    non_miss = arr[~miss]
    if len(non_miss):
        ranks[~miss] = np.searchsorted(vocab, non_miss, side="left").astype(np.float32)
    return ranks


def _json_value(v):
    """A category as JSON: numbers, text and booleans as they are, the rest as text."""
    v = v.item() if isinstance(v, np.generic) else v
    return v if isinstance(v, (str, int, float, bool)) else str(v)


def _top_k_coverage(col, max_categories):
    """Return (n_unique_non_null, top_k_coverage_fraction) for near-unique detection."""
    try:
        import pandas as pd

        if isinstance(col, pd.Series) and isinstance(col.dtype, pd.CategoricalDtype):
            codes = col.cat.codes.to_numpy(dtype=np.int64, copy=False)
            valid = codes[codes >= 0]
            if len(valid) == 0:
                return 0, 1.0
            counts = np.bincount(valid)
            counts = counts[counts > 0]
        else:
            codes, _ = pd.factorize(col, sort=False)
            codes = np.asarray(codes, dtype=np.int64)
            valid = codes[codes >= 0]
            if len(valid) == 0:
                return 0, 1.0
            counts = np.bincount(valid)
            counts = counts[counts > 0]
        n_uniq = int(len(counts))
        if n_uniq <= max_categories:
            return n_uniq, 1.0
        k_cut = n_uniq - max_categories
        top_sum = int(np.partition(counts, k_cut)[k_cut:].sum())
        return n_uniq, float(top_sum) / float(len(valid))
    except Exception:
        counts_d = {}
        total = 0
        for v in col:
            if _is_missing_scalar(v):
                continue
            counts_d[v] = counts_d.get(v, 0) + 1
            total += 1
        if total == 0 or len(counts_d) <= max_categories:
            return len(counts_d), 1.0
        top_sum = sum(sorted(counts_d.values(), reverse=True)[:max_categories])
        return len(counts_d), float(top_sum) / float(total)


class MixedColumns:
    """Categorical and ordered-text columns for ``InterleavedTreeClassifier``.

    With numeric columns only, every method hands over to the plain sum."""

    # defaults of the parameters, also for models saved before they existed
    categorical_features = None
    cat_smooth = 10.0
    max_categories = 253
    min_cat_weight = 10.0
    cat_dof_penalty = "auto"
    max_subset_size = None
    min_cat_coverage = 0.5
    # fitted state of a model without such columns
    _ord_vocabs: dict[int, Any] = {}  # noqa: RUF012 - fit assigns a new one
    cat_splits_: Sequence[Any] = ()

    def _validate_cat(self):
        if (
            not isinstance(self.cat_smooth, Real)
            or isinstance(self.cat_smooth, bool)
            or not np.isfinite(self.cat_smooth)
            or float(self.cat_smooth) < 0.0
        ):
            raise ValueError("cat_smooth must be finite and >= 0.")
        if (
            isinstance(self.max_categories, bool)
            or not isinstance(self.max_categories, Integral)
            or not 1 <= self.max_categories <= MAX_CAT_CODES
        ):
            raise ValueError(f"max_categories must be in [1, {MAX_CAT_CODES}].")
        if (
            not isinstance(self.min_cat_weight, Real)
            or isinstance(self.min_cat_weight, bool)
            or not np.isfinite(self.min_cat_weight)
            or float(self.min_cat_weight) < 0.0
        ):
            raise ValueError("min_cat_weight must be finite and >= 0.")
        if self.max_subset_size is not None and (
            isinstance(self.max_subset_size, bool)
            or not isinstance(self.max_subset_size, Integral)
            or int(self.max_subset_size) < 1
        ):
            raise ValueError("max_subset_size must be None or an integer >= 1.")
        if (
            not isinstance(self.min_cat_coverage, Real)
            or isinstance(self.min_cat_coverage, bool)
            or not np.isfinite(self.min_cat_coverage)
            or not 0.0 <= float(self.min_cat_coverage) <= 1.0
        ):
            raise ValueError("min_cat_coverage must be finite and in [0, 1].")
        if self.cat_dof_penalty == "auto":
            self.cat_dof_penalty_ = (
                0.0 if float(self.cat_smooth) == 0.0 else float(2.0 * np.log(2.0))
            )
        elif (
            isinstance(self.cat_dof_penalty, Real)
            and not isinstance(self.cat_dof_penalty, bool)
            and np.isfinite(self.cat_dof_penalty)
            and float(self.cat_dof_penalty) >= 0.0
        ):
            self.cat_dof_penalty_ = float(self.cat_dof_penalty)
        else:
            raise ValueError("cat_dof_penalty must be 'auto' or finite and >= 0.")
        if (
            float(self.cat_smooth) == 0.0
            and self.cat_dof_penalty == "auto"
            and float(self.min_cat_weight) == 10.0
        ):
            self.min_cat_weight_ = 0.0
        else:
            self.min_cat_weight_ = float(self.min_cat_weight)

    def _resolve_cat_indices(self, X):
        """Positions of the columns to treat as categories (or as ordered text)."""
        if self.categorical_features is None:
            return []
        cols = getattr(X, "columns", None)
        if cols is not None:
            p = len(cols)
            col_list = list(cols)
        else:
            arr = np.asarray(X)
            if arr.ndim != 2:  # the validation of every sum says what is wrong
                return []
            p = arr.shape[1]
            col_list = None

        spec = self.categorical_features
        if spec == "auto":
            if cols is not None:
                return [j for j in range(p) if _is_cat_dtype(X.iloc[:, j].dtype)]
            arr = np.asarray(X)
            if arr.dtype == object or arr.dtype.kind in ("U", "S"):
                # Detect per column in object arrays: non-numeric string/mixed cols
                out = []
                for j in range(p):
                    col = arr[:, j]
                    if arr.dtype.kind in ("U", "S") or any(isinstance(v, str) for v in col):
                        out.append(j)
                return out
            return []
        if isinstance(spec, (str, bytes)) or not hasattr(spec, "__iter__"):
            raise ValueError(
                "categorical_features must be 'auto', None, or a sequence of ints/names."
            )
        indices = []
        seen = set()
        for item in spec:
            if isinstance(item, str):
                if col_list is None or item not in col_list:
                    raise ValueError(f"Unknown categorical column {item!r}.")
                idx = int(col_list.index(item))
            elif isinstance(item, Integral) and not isinstance(item, bool):
                idx = int(item)
                if not 0 <= idx < p:
                    raise ValueError(f"Categorical index {idx} out of range [0, {p}).")
            else:
                raise ValueError(f"Invalid categorical feature specifier {item!r}.")
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        return indices

    def _extract_columns(self, X, reset):
        cols = getattr(X, "columns", None)
        if cols is not None:
            p = len(cols)
            n = len(X)
            names = np.asarray(cols, dtype=object)
            has_names = all(isinstance(c, str) for c in names)
            if reset:
                self.n_features_in_ = p
                if has_names:
                    self.feature_names_in_ = names
                else:
                    self.__dict__.pop("feature_names_in_", None)
            else:
                if p != self.n_features_in_:
                    raise ValueError(
                        f"X has {p} features, but {type(self).__name__} is expecting "
                        f"{self.n_features_in_} features as input."
                    )
                expected = getattr(self, "feature_names_in_", None)
                if expected is not None and has_names and list(names) != list(expected):
                    raise ValueError("Feature names passed at predict do not match fit.")
            col_arrays = [X.iloc[:, j] for j in range(p)]
            return n, p, col_arrays

        dtype = object if (not reset and self.is_categorical_.any()) else None
        arr = np.asarray(X, dtype=dtype)
        if arr.ndim != 2:
            raise ValueError("X must be a 2D array or DataFrame.")
        n, p = arr.shape
        if reset:
            self.n_features_in_ = p
            self.__dict__.pop("feature_names_in_", None)
        elif p != self.n_features_in_:
            raise ValueError(
                f"X has {p} features, but {type(self).__name__} is expecting "
                f"{self.n_features_in_} features as input."
            )
        return n, p, [arr[:, j] for j in range(p)]

    def _fit_prepare_mixed(self, X, y, sample_weight, y_soft):
        from sklearn.utils.multiclass import check_classification_targets, type_of_target
        from sklearn.utils.validation import _check_sample_weight

        n, p, col_arrays = self._extract_columns(X, reset=True)
        y_arr = np.asarray(y)
        if len(y_arr) != n:
            raise ValueError(
                f"Found input variables with inconsistent numbers of samples: {[n, len(y_arr)]}."
            )
        check_classification_targets(y_arr)
        y_type = type_of_target(y_arr, input_name="y", raise_unknown=True)
        if y_type != "binary":
            raise ValueError(
                f"Only binary classification is supported. The type of the target is {y_type}."
            )
        classes, encoded = np.unique(y_arr, return_inverse=True)
        if len(classes) != 2:
            raise ValueError("Binary classification needs two classes; y has only one class.")
        target = encoded.astype(np.float64) if y_soft is None else as_target(y_soft, n)
        w = _check_sample_weight(sample_weight, np.empty((n, 1)), dtype=np.float64,
                                 ensure_non_negative=True)
        _weight_total(w)
        active, all_rows = w > 0, (col_arrays, n)
        if not active.all():  # rows without weight must not reach the bins or the categories
            X = X[active] if hasattr(X, "columns") else np.asarray(X)[active]
            _, _, col_arrays = self._extract_columns(X, reset=True)
            target, w, n = target[active], w[active], int(active.sum())
        cat_idx = set(self._resolve_cat_indices(X))

        self._ord_vocabs = {}
        if self.categorical_features == "auto" and float(self.min_cat_coverage) > 0.0:
            guarded = set()
            for j in sorted(cat_idx):
                n_uniq, cov = _top_k_coverage(col_arrays[j], int(self.max_categories))
                if n_uniq > int(self.max_categories) and cov < float(self.min_cat_coverage):
                    guarded.add(j)
            cat_idx = cat_idx - guarded
        else:
            guarded = set()

        is_cat = np.array([j in cat_idx for j in range(p)], dtype=bool)
        self.is_categorical_ = is_cat
        self.classes_ = classes
        self.categories_ = {}
        self._cat_maps = {}
        self.nan_features_ = np.zeros(p, dtype=bool)
        self.other_features_ = np.zeros(p, dtype=bool)
        edges = [np.empty(0, dtype=np.float64) for _ in range(p)]
        Xb = np.empty((n, p), dtype=np.uint8)
        nb = np.empty(p, dtype=np.int64)

        num_cols = [j for j in range(p) if not is_cat[j]]
        if num_cols:
            if not active.all():
                for j in set(num_cols) - guarded:
                    _refuse_inf(all_rows[0][j], all_rows[1])
            X_num = np.empty((n, len(num_cols)), dtype=np.float32)
            for idx_num, j in enumerate(num_cols):
                if j in guarded:
                    vocab, ranks = _fit_lex_ord_col(col_arrays[j], n)
                    self._ord_vocabs[j] = vocab
                    X_num[:, idx_num] = ranks
                else:
                    X_num[:, idx_num] = _to_float32_col(col_arrays[j], n)
            X_num32 = _cast_input(X_num, np.float32)
            num_edges = fit_bin_edges(X_num32, self.max_bins, threads_for(X_num32, 2_000_000))
            Xb_num = transform_bins_row_major(X_num32, num_edges, threads_for(X_num32, 500_000))
            for idx_num, j in enumerate(num_cols):
                edges[j] = num_edges[idx_num]
                Xb[:, j] = Xb_num[:, idx_num]
                nb[j] = len(num_edges[idx_num]) + 2
                self.nan_features_[j] = bool(np.isnan(X_num32[:, idx_num]).any())

        for j in range(p):
            if not is_cat[j]:
                continue
            kept, cmap, col_codes = _fit_cat_col(col_arrays[j], n, int(self.max_categories))
            self.categories_[j] = kept
            self._cat_maps[j] = cmap
            Xb[:, j] = col_codes
            nb[j] = len(kept) + 2
            self.nan_features_[j] = bool((col_codes == 0).any())
            self.other_features_[j] = bool((col_codes == 1).any())

        self.bin_edges_ = tuple(edges)
        return np.ascontiguousarray(Xb), nb, target, np.ascontiguousarray(w)

    def _transform_mixed(self, X):
        ord_vocabs = self._ord_vocabs
        n, p, col_arrays = self._extract_columns(X, reset=False)
        Xb = np.empty((n, p), dtype=np.uint8)
        num_cols = [j for j in range(p) if not self.is_categorical_[j]]
        if num_cols:
            X_num = np.empty((n, len(num_cols)), dtype=np.float32)
            for idx_num, j in enumerate(num_cols):
                if j in ord_vocabs:
                    X_num[:, idx_num] = _transform_lex_ord_col(col_arrays[j], n, ord_vocabs[j])
                else:
                    X_num[:, idx_num] = _to_float32_col(col_arrays[j], n)
            num_edges = tuple(self.bin_edges_[j] for j in num_cols)
            X_num32 = _cast_input(X_num, np.float32)
            Xb_num = transform_bins_row_major(X_num32, num_edges, threads_for(X_num32, 500_000))
            for idx_num, j in enumerate(num_cols):
                Xb[:, j] = Xb_num[:, idx_num]
        for j in range(p):
            if not self.is_categorical_[j]:
                continue
            Xb[:, j] = _transform_cat_col(
                col_arrays[j], n, self.categories_[j], self._cat_maps[j]
            )
        return np.ascontiguousarray(Xb)

    def _cat_masks_matrix(self):
        max_nc = int(max((len(v) + 2 for v in self.categories_.values()), default=2))
        if not self.cat_splits_:
            return np.ones((1, max_nc), dtype=np.bool_)
        arr = np.ones((len(self.cat_splits_), max_nc), dtype=np.bool_)
        for idx, mask in enumerate(self.cat_splits_):
            arr[idx, : len(mask)] = mask
        return arr

    def _tree_leaf_ids(self, tree, Xb, masks_arr=None):
        if not self._has_categories:
            return tree.leaf_ids(Xb)
        if masks_arr is None:
            masks_arr = self._cat_masks_matrix()
        return cat_tree_leaf_ids(Xb, *tree.arrays(), self.is_categorical_, masks_arr)

    def _clear_columns(self):
        """The fitted state of a model with numeric columns only."""
        self.is_categorical_ = np.zeros(self.n_features_in_, dtype=bool)
        self.other_features_ = np.zeros(self.n_features_in_, dtype=bool)
        self.categories_, self._cat_maps, self._ord_vocabs, self.cat_splits_ = {}, {}, {}, []

    def _cuts_of_leaves(self, hist, nb):
        """(gain, feature, cut spec) of the best cut of each leaf histogram."""
        is_cat = np.ascontiguousarray(self.is_categorical_, dtype=np.bool_)
        for leaf_hist in hist:
            gains, cuts, masks = self._search_mixed(leaf_hist, nb, is_cat, self.lam_,
                                                    self.min_weight)
            f = int(np.argmax(gains))
            yield float(gains[f]), f, self._spec_of(f, cuts, masks, nb)

    def _search_mixed(self, hist, nb, is_cat, lam, min_weight):
        return best_mixed_cut_1d(
            hist, nb, is_cat, float(lam), float(self.cat_smooth), float(min_weight),
            float(self.min_cat_weight_), float(self.cat_dof_penalty_),
            int(self.max_subset_size or 0))

    def _spec_of(self, f, cuts, masks, nb):
        if self._is_categorical(f):
            return tuple(np.flatnonzero(masks[f, : nb[f]]).tolist())
        return int(cuts[f])

    def decision_function(self, X: ArrayLike) -> FloatArray:
        if not self._mixed:
            return super().decision_function(X)
        Xb = self._transform_mixed(X)
        masks_arr = self._cat_masks_matrix()
        m = np.full(len(Xb), self.base_margin_, dtype=np.float64)
        for tree in self.trees_:
            m += tree.value[self._tree_leaf_ids(tree, Xb, masks_arr)]
        return m

    # ------------------------------------------------------------ how the cuts are read

    @property
    def _mixed(self):
        """Some column is categorical or ordered text, so the bins need this class."""
        return self._has_categories or bool(self._ord_vocabs)

    @property
    def _has_categories(self):
        # absent before fit, in subclasses with a numeric fit of their own and in old pickles
        flags = getattr(self, "is_categorical_", None)
        return flags is not None and bool(flags.any())

    def _binned_input(self, X):
        return self._transform_mixed(X) if self._mixed else super()._binned_input(X)

    def _n_bins(self):
        if not self._has_categories:
            return super()._n_bins()
        return np.array([len(self.categories_[j]) + 2 if self._is_categorical(j)
                         else len(e) + 2 for j, e in enumerate(self.bin_edges_)], dtype=np.int64)

    def _node_ids(self, tree, Xb):
        return self._tree_leaf_ids(tree, Xb)

    def _is_categorical(self, f):
        return self._has_categories and bool(self.is_categorical_[f])

    def _goes_left(self, f, t, Xb):
        if self._is_categorical(f):
            return self.cat_splits_[t][Xb[:, f]]
        return super()._goes_left(f, t, Xb)

    def _left_bits(self, f, t):
        if self._is_categorical(f):
            return sum(1 << int(c) for c in np.flatnonzero(self.cat_splits_[t]))
        return super()._left_bits(f, t)

    def _feasible_bits(self, f):
        bits = super()._feasible_bits(f)
        # code 1 is a category outside the kept ones: possible only if training had one
        if self._is_categorical(f) and not self._other_seen(f):
            bits &= ~2
        return bits

    def _other_seen(self, f):
        seen = getattr(self, "other_features_", None)  # absent in models pickled by 0.3.0
        return seen is None or bool(seen[f])

    def _threshold_value(self, f, t):
        return np.nan if self._is_categorical(f) else super()._threshold_value(f, t)

    def _ord_text(self, f, t):
        """The text ``v`` such that ``column <= v`` is the cut at bin ``t`` >= 1."""
        vocab = self._ord_vocabs[f]
        k = int(np.floor(bin_threshold(self.bin_edges_[f], t)))
        return vocab[min(max(k, 0), len(vocab) - 1)]

    def _left_categories(self, f, t):
        """Categories a cut sends left; ``None`` stands for missing."""
        mask = self.cat_splits_[t]
        left = [v for v, go in zip(self.categories_[f], mask[2:]) if go]
        return [*left, None] if mask[0] else left

    def _cut_display(self, f, t):
        if self._is_categorical(f):
            return self._left_categories(f, t)
        if f in self._ord_vocabs and t >= 1:
            return str(self._ord_text(f, t))
        return super()._cut_display(f, t)

    # ------------------------------------------------------------ editing

    def _tree_key(self, tree):
        return _key(tree, self._cut_spec)

    def _cut_spec(self, f, t):
        if self._is_categorical(f):
            return tuple(np.flatnonzero(self.cat_splits_[t]).tolist())
        return int(t)

    def _store_cut(self, f, spec):
        if not self._is_categorical(f):
            return int(spec)
        mask = np.zeros(len(self.categories_[f]) + 2, dtype=bool)
        mask[list(spec)] = True
        self.cat_splits_ = [*self.cat_splits_, mask]  # a new list: copies may share the old one
        return len(self.cat_splits_) - 1

    def _best_cuts(self, Xb, g, h, w, lam, min_weight):
        if not self._has_categories:
            return super()._best_cuts(Xb, g, h, w, lam, min_weight)
        nb = self._n_bins()
        hist = hist_1d(np.ascontiguousarray(Xb), g, h, w, int(nb.max()))
        gains, cuts, masks = self._search_mixed(
            hist, nb, np.ascontiguousarray(self.is_categorical_, dtype=np.bool_), lam, min_weight)
        return gains, [self._spec_of(f, cuts, masks, nb) for f in range(len(nb))]

    def _snap(self, feature, threshold):
        if not 0 <= feature < len(self.bin_edges_):
            raise IndexError(f"feature {feature} out of range.")
        if feature in self._ord_vocabs:
            if isinstance(threshold, Real) and threshold == -np.inf:  # the cut "is missing"
                return super()._snap(feature, threshold)
            rank = float(np.searchsorted(self._ord_vocabs[feature], str(threshold)))
            b, _ = super()._snap(feature, rank)
            return b, str(self._ord_text(feature, b))
        if not self._is_categorical(feature):
            return super()._snap(feature, threshold)
        if isinstance(threshold, (str, bytes)) or not hasattr(threshold, "__iter__"):
            threshold = [threshold]
        spec, unknown = set(), []
        for v in threshold:
            code = 0 if _is_missing_scalar(v) else self._cat_maps[feature].get(v)
            if code is None:
                unknown.append(v)
            else:
                spec.add(code)
        if unknown:
            raise ValueError(f"categories {unknown!r} are not among the ones kept for feature "
                             f"{feature} at fit time ({self.categories_[feature]!r}).")
        if not spec:
            raise ValueError("a categorical cut needs at least one category on the left.")
        t = self._store_cut(feature, tuple(sorted(spec)))
        return t, self._left_categories(feature, t)

    # ------------------------------------------------------------ export

    def get_trees(self, feature_names: FeatureNames | None = None) -> list[dict[str, Any]]:
        """As in every sum, plus ``left_categories`` when a column is categorical: per node,
        ``None`` or ``{"categories", "missing", "other"}``, what the cut sends left. The
        ``threshold`` of those nodes is NaN. In a column of ordered text the threshold is a
        position in the sorted training values, as in ``to_shap_input``."""
        out = super().get_trees(feature_names)
        if self._has_categories:
            for tree, d in zip(self.trees_, out):
                d["left_categories"] = self._left_sets(tree)
        return out

    def _left_sets(self, tree, convert=lambda v: v):
        out = []
        for f, t, lft in zip(tree.feature, tree.threshold, tree.left):
            if lft == -1 or not self._is_categorical(f):
                out.append(None)
                continue
            mask = self.cat_splits_[t]
            out.append(dict(categories=[convert(v) for v, go in
                                        zip(self.categories_[f], mask[2:]) if go],
                            missing=bool(mask[0]), other=bool(mask[1])))
        return out

    def to_dict(self, feature_names: FeatureNames | None = None,
                precision: int = 6) -> dict[str, Any]:
        """JSON-ready model. Schema 1 for numeric data; schema 2 when a column is
        categorical or ordered text (see ``docs/export.md``)."""
        d = super().to_dict(feature_names, precision)
        if not self._mixed:
            return d
        d["schema_version"] = 2
        p = self.n_features_in_
        d["feature_kinds"] = ["categorical" if self._is_categorical(j) else
                              "text" if j in self._ord_vocabs else "numeric" for j in range(p)]
        d["categories"] = [[_json_value(v) for v in self.categories_[j]]
                           if self._is_categorical(j) else None for j in range(p)]
        for j in self._ord_vocabs:  # value <= edge, comparing text
            d["bin_edges"][j] = [str(self._ord_text(j, t))
                                 for t in range(1, len(self.bin_edges_[j]) + 1)]
        for tree, out in zip(self.trees_, d["trees"]):
            out["left_categories"] = self._left_sets(tree, _json_value)
            out["threshold_bin"] = [t if s is None else None for t, s in
                                    zip(out["threshold_bin"], out["left_categories"])]
        return d

    def to_shap_input(self, X: ArrayLike) -> FloatArray:
        """``X`` as the numeric matrix that ``to_shap_model`` cuts: categorical columns become
        codes (0 = missing, 1 = other or unseen, then ``categories_`` in order) and ordered
        text its position among the training values; numeric columns stay as they are."""
        if not self._mixed:
            return super().to_shap_input(X)
        n, p, cols = self._extract_columns(X, reset=False)
        out = np.empty((n, p), dtype=np.float64)
        for j, col in enumerate(cols):
            if self._is_categorical(j):
                out[:, j] = _transform_cat_col(col, n, self.categories_[j], self._cat_maps[j])
            elif j in self._ord_vocabs:
                out[:, j] = _transform_lex_ord_col(col, n, self._ord_vocabs[j])
            else:
                out[:, j] = _to_float32_col(col, n)
        return out

    def to_shap_model(self) -> dict[str, Any]:
        """As in every sum. SHAP trees only have numeric thresholds, so a categorical cut
        becomes a chain of cuts on the category codes: the same function of
        ``to_shap_input(X)``, hence the same exact SHAP values. Pass
        ``to_shap_input(background)`` and ``to_shap_input(X)`` to the explainer."""
        if not self._has_categories:
            return super().to_shap_model()
        trees = []
        for tree in self.trees_:
            left, right, feature, threshold, value = [], [], [], [], []

            def add(node, tree=tree, left=left, right=right, feature=feature,
                    threshold=threshold, value=value):
                """Append the subtree of ``node``; returns its index."""
                if tree.left[node] == -1:
                    return new(-2, 0.0, float(tree.value[node]))
                f, t = int(tree.feature[node]), int(tree.threshold[node])
                if not self._is_categorical(f):
                    k = new(f, self._threshold_value(f, t), 0.0)
                    left[k], right[k] = add(tree.left[node]), add(tree.right[node])
                    return k
                mask = self.cat_splits_[t]
                ends = [c for c in range(len(mask) - 1) if mask[c] != mask[c + 1]]
                first = parent = None
                for c in ends:  # one numeric cut at the end of each run of codes
                    k = new(f, c + 0.5, 0.0)
                    if parent is None:
                        first = k
                    else:
                        right[parent] = k
                    left[k] = add(tree.left[node] if mask[c] else tree.right[node])
                    parent = k
                last = add(tree.left[node] if mask[-1] else tree.right[node])
                if parent is None:  # the cut sends every code to one side
                    return last
                right[parent] = last
                return first

            def new(f, thr, v, left=left, right=right, feature=feature, threshold=threshold,
                    value=value):
                left.append(-1)
                right.append(-1)
                feature.append(f)
                threshold.append(thr)
                value.append(v)
                return len(left) - 1

            add(0)
            trees.append(dict(
                children_left=np.array(left, dtype=np.int64),
                children_right=np.array(right, dtype=np.int64),
                children_default=np.array(left, dtype=np.int64),
                features=np.array(feature, dtype=np.int64),
                thresholds=np.array(threshold, dtype=np.float64),
                values=np.array(value, dtype=np.float64).reshape(-1, 1),
                node_sample_weight=np.ones(len(left))))
        return dict(trees=trees, base_offset=float(self.base_margin_), input_dtype=np.float32)

    # ------------------------------------------------------------ plots

    def _one_row(self, x):
        if not self._mixed:
            return super()._one_row(x)
        if hasattr(x, "to_frame"):
            return x.to_frame().T
        return x.iloc[:1] if hasattr(x, "columns") else np.asarray(x, dtype=object).reshape(1, -1)

    def _raw_row(self, x):
        if not self._mixed:
            return super()._raw_row(x)
        _, _, cols = self._extract_columns(x, reset=False)
        return [c.iloc[0] if hasattr(c, "iloc") else c[0] for c in cols]

    def _value_text(self, f, v, precision):
        if _is_missing_scalar(v):
            return "missing"
        if self._is_categorical(f) or f in self._ord_vocabs:
            return f"= {v}"
        return super()._value_text(f, float(v), precision)

    def _cut_text(self, f, t, name, precision, le="≤"):
        if self._is_categorical(f):
            return self._format_cat_condition(f, self.cat_splits_[t], {f: name})
        if f in self._ord_vocabs and t >= 1:
            return f"{name} {le} {self._ord_text(f, t)}"
        return super()._cut_text(f, t, name, precision, le)

    def _draw_shape(self, ax, f, vals):
        if not self._is_categorical(f):
            super()._draw_shape(ax, f, vals)
            if f in self._ord_vocabs and len(self.bin_edges_[f]):
                last = len(self.bin_edges_[f])
                ticks = sorted({1, (last + 1) // 2, last})
                ax.set_xticks([bin_threshold(self.bin_edges_[f], t) for t in ticks],
                              [str(self._ord_text(f, t)) for t in ticks], fontsize=7)
            return
        shown = [("missing", 0)] if self.nan_features_[f] else []
        shown += [("other", 1)] if self._other_seen(f) else []
        shown += [(str(v), c) for c, v in enumerate(self.categories_[f], 2)]
        ax.bar(range(len(shown)), [vals[c] for _, c in shown])
        ax.set_xticks(range(len(shown)), [label for label, _ in shown], rotation=45,
                      ha="right", fontsize=7)

    # ------------------------------------------------------------ conditions

    def _format_cat_condition(self, f, allowed, names):
        nm = str(names[f]) if names is not None else f"x{f}"
        known = self.categories_[f]
        in_cats = [known[c - 2] for c in range(2, len(known) + 2) if allowed[c]]
        out_cats = [known[c - 2] for c in range(2, len(known) + 2) if not allowed[c]]
        inc_null = bool(allowed[0])
        inc_other = bool(allowed[1])
        if inc_other:
            if not out_cats:
                return f"{nm} is any" if inc_null else f"{nm} is present"
            vals = ", ".join(repr(v) for v in out_cats)
            if inc_null:
                return f"({nm} not in {{{vals}}} or missing)"
            return f"({nm} is present and {nm} not in {{{vals}}})"
        if not in_cats:
            return f"{nm} is missing" if inc_null else f"{nm} in {{}}"
        vals = ", ".join(repr(v) for v in in_cats)
        if inc_null:
            return f"({nm} in {{{vals}}} or missing)"
        return f"{nm} in {{{vals}}}"

    def _ordered_text(self, f, t, num):
        """The threshold of an ordered cut: a number, or the text it stands for."""
        if f in self._ord_vocabs:
            return repr(str(self._ord_text(f, t)))
        return num(bin_threshold(self.bin_edges_[f], t))

    def _leaf_conditions(self, tree, names, nan, num):
        """[(leaf, conditions, value)] of ``tree``, depth first; ``num`` formats thresholds."""
        name = (lambda j: str(names[j])) if names is not None else (lambda j: f"x{j}")
        out = []

        def condition(f, bounds, codes):
            if self._is_categorical(f):
                return self._format_cat_condition(f, codes[f], names)
            (lo, hi), nm = bounds[f], name(f)
            text = lambda t: self._ordered_text(f, t, num)
            if lo is None:
                if hi == 0:
                    return f"{nm} is missing"
                nan_ok = nan is not None and bool(nan[f])
                return f"({nm} <= {text(hi)} or missing)" if nan_ok else f"{nm} <= {text(hi)}"
            if hi is None or hi == 0:
                low = f"{nm} is present" if lo == 0 else f"{nm} > {text(lo)}"
                # hi == 0: an edited branch that no row reaches
                return low if hi is None else f"{low} and {nm} is missing"
            low = "" if lo == 0 else f"{text(lo)} < "
            return f"{low}{nm} <= {text(hi)}"

        def walk(node, bounds, codes, order):
            if tree.left[node] == -1:
                conds = [condition(f, bounds, codes) for f in order]
                out.append((node, conds, float(tree.value[node])))
                return
            f, t = int(tree.feature[node]), int(tree.threshold[node])
            order = order if f in order else [*order, f]
            if self._is_categorical(f):
                mask = self.cat_splits_[t]
                allowed = codes.get(f, np.ones(len(mask), dtype=bool))
                walk(tree.left[node], bounds, {**codes, f: allowed & mask}, order)
                walk(tree.right[node], bounds, {**codes, f: allowed & ~mask}, order)
                return
            lo, hi = bounds.get(f, (None, None))
            walk(tree.left[node], {**bounds, f: (lo, t if hi is None else min(hi, t))}, codes,
                 order)
            walk(tree.right[node], {**bounds, f: (t if lo is None else max(lo, t), hi)}, codes,
                 order)

        walk(0, {}, {}, [])
        return out

    def _tree_rules(self, tree, names, nan, precision):
        if not self._mixed:
            return super()._tree_rules(tree, names, nan, precision)
        num = lambda v: f"{v:.{precision}g}"
        return [(conds, v) for _, conds, v in self._leaf_conditions(tree, names, nan, num)]

    def _leaf_text(self, feature_names, precision):
        if not self._mixed:
            return super()._leaf_text(feature_names, precision)
        names, num = self._names(feature_names), lambda v: _num(v, precision)
        return [{leaf: " and ".join(conds) or "always" for leaf, conds, _ in
                 self._leaf_conditions(tree, names, self.nan_features_, num)}
                for tree in self.trees_]

    def _side_texts(self, f, t, name, precision):
        if self._is_categorical(f):
            mask = self.cat_splits_[t]
            return (self._format_cat_condition(f, mask, {f: name}),
                    self._format_cat_condition(f, ~mask, {f: name}))
        if f in self._ord_vocabs and t >= 1:
            v = repr(str(self._ord_text(f, t)))
            return f"{name} <= {v}", f"{name} >  {v}"
        return super()._side_texts(f, t, name, precision)

    def _sql_threshold(self, f, t):
        if f in self._ord_vocabs:
            return _sql_literal(self._ord_text(f, t))
        if self._mixed:
            return _sql_literal(float(bin_threshold(self.bin_edges_[f], t)))
        return super()._sql_threshold(f, t)

    def _sql_conditions(self, path, name, null_safe):
        """As in every sum; the conditions on categories come last."""
        conds = super()._sql_conditions([c for c in path if not self._is_categorical(c[0])],
                                        name, null_safe)
        allowed = {}  # feature -> the codes that reach the leaf
        for f, t, went_left in path:
            if self._is_categorical(f):
                mask = self.cat_splits_[t]
                allowed[f] = (allowed.get(f, np.ones(len(mask), dtype=bool))
                              & (mask if went_left else ~mask))
        return conds + [c for f, codes in allowed.items()
                        if (c := self._sql_categories(f, codes, name(f)))]

    def _sql_categories(self, f, codes, nm):
        """The set of codes as SQL (None when it is every value)."""
        lits = lambda keep: ", ".join(_sql_literal(v) for v, c in
                                      zip(self.categories_[f], codes[2:]) if bool(c) == keep)
        missing, other, inside, outside = bool(codes[0]), bool(codes[1]), lits(True), lits(False)
        if other:
            if not outside:
                return None if missing else f"{nm} IS NOT NULL"
            return (f"({nm} IS NULL OR {nm} NOT IN ({outside}))" if missing
                    else f"({nm} IS NOT NULL AND {nm} NOT IN ({outside}))")
        if not inside:
            return f"{nm} IS NULL" if missing else "1 = 0"
        return f"({nm} IS NULL OR {nm} IN ({inside}))" if missing else f"{nm} IN ({inside})"


def _sql_literal(v):
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return np.format_float_positional(np.float64(v), unique=True, trim="-")
    return "'" + str(v).replace("'", "''") + "'"
