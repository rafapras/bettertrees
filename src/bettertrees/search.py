"""Best cut of ONE node from Python, for ``lab.multilevel``.

The estimators do not come through here: ``kernels.grow_tree_kernel`` calls the
same search kernels node after node. Each function receives the node as a slice
[start, end) of ``sample_indices`` and returns a ``Split``.
"""

import numpy as np

from ._data import Split
from .kernels import (
    _BLOCK,
    _fill_histograms,
    _scan_scratch,
    _search_histograms,
    _search_sorted,
    sort_columns,
)


def hist_edge_layout(edges):
    """Return (max_bins, finite lengths int64) to reuse during the fit.

    Avoids recomputing in Python, at every node, values that depend only on the bins.
    """
    lengths = np.ascontiguousarray(
        np.asarray([len(edge) for edge in edges], dtype=np.int64))
    max_bins = max((len(edge) + 2 for edge in edges), default=1)
    return max_bins, lengths


def _parent_mass_or_sum(parent_mass, y, weights, rows, n_classes):
    """Use the node mass already summed by the caller; sum only if it is missing."""
    if parent_mass is not None:
        return np.ascontiguousarray(parent_mass, dtype=np.float64)
    total = np.zeros(n_classes, dtype=np.float64)
    for row in rows:
        total[y[row]] += weights[row]
    return total


def find_best_split_exact(X, y, weights, sample_indices, start, end,
                          n_classes, min_samples_leaf, feature_order,
                          search_stopping="off", gain_tolerance=0.0,
                          stats=None, parent_mass=None):
    """Find the best exact Gini cut of the node in a single Numba kernel.

    ``parent_mass`` must be the node mass summed in the order of
    ``sample_indices[start:end]``; when absent it is summed here.
    """
    if search_stopping not in ("off", "bound"):
        raise ValueError("search_stopping must be 'off' or 'bound'.")
    rows = np.asarray(sample_indices[start:end], dtype=np.int64)
    parent_mass = _parent_mass_or_sum(parent_mass, y, weights, rows, n_classes)
    if parent_mass.sum() <= 0.0:
        return Split(-1, np.nan, False, -np.inf, 0, -1)
    (feature, threshold, missing_left, gain, n_left, evaluated,
     missing_seen) = _search_sorted(
        X, y, weights, sort_columns(X, rows), 0, len(rows),
        np.asarray(feature_order, dtype=np.int64), parent_mass,
        int(min_samples_leaf), _scan_scratch(n_classes, _BLOCK))
    best = (Split(-1, np.nan, False, -np.inf, 0, -1) if feature < 0 else
            Split(int(feature), float(threshold), bool(missing_left),
                  float(gain), int(n_left), -1))

    if stats is not None:
        stats["exact_candidates_evaluated"] = (
            stats.get("exact_candidates_evaluated", 0) + evaluated)
        stats["missing_rows_scanned"] = (
            stats.get("missing_rows_scanned", 0) + missing_seen)
    return best


def _build_histograms_for_node(X_binned, y, weights, sample_indices, start, end,
                               edges, n_classes):
    """Histograms (p, bins, K + 1) of a node: the class masses, then the row count."""
    hist = np.empty((X_binned.shape[1], hist_edge_layout(edges)[0], n_classes + 1))
    _fill_histograms(X_binned, y, weights, np.asarray(sample_indices[start:end]), hist)
    return hist


def find_best_split_hist(X_binned, y, weights, sample_indices, start, end,
                         edges, n_classes, min_samples_leaf, feature_order,
                         search_stopping="bound", gain_tolerance=0.0,
                         stats=None, parent_mass=None, prebuilt_histograms=None):
    """Find the best Gini cut with histograms accumulated in row order.

    Prefixes over the bins score the cuts between finite bins and both NaN
    directions (bin 0). Support, mass,
    tie-breaking and the missing-only cut are applied as in the exact engine.
    bin_threshold=b maps to edges[feature][b-1] on the original scale; the
    missing-only cut uses threshold=+inf and bin_threshold=n_finite_bins.

    ``feature_order`` may be a subset of the features: the histograms are still
    accumulated for every column and only the subset is scanned.
    """
    if search_stopping not in ("off", "bound"):
        raise ValueError("search_stopping must be 'off' or 'bound'.")
    max_bins, lengths = hist_edge_layout(edges)
    hist = (prebuilt_histograms if prebuilt_histograms is not None else
            _build_histograms_for_node(X_binned, y, weights, sample_indices,
                                       start, end, edges, n_classes))
    parent_mass = _parent_mass_or_sum(parent_mass, y, weights,
                                      sample_indices[start:end], n_classes)
    (feature, bin_threshold, missing_left, gain, n_left, evaluated,
     skipped) = _search_histograms(
        hist, lengths, np.ascontiguousarray(feature_order, dtype=np.int64),
        parent_mass, int(min_samples_leaf),
        float(gain_tolerance) if search_stopping == "bound" else 0.0,
        _scan_scratch(n_classes, max_bins))
    if feature < 0 or not np.isfinite(gain):
        best = Split(-1, np.nan, False, -np.inf, 0, -1)
    else:
        threshold = (np.inf if bin_threshold == len(edges[feature]) + 1
                     else float(edges[feature][bin_threshold - 1]))
        best = Split(int(feature), threshold, bool(missing_left),
                     float(gain), int(n_left), int(bin_threshold))
    if stats is not None:
        if prebuilt_histograms is None:
            stats["histograms"] = stats.get("histograms", 0) + X_binned.shape[1]
        stats["hist_candidates_evaluated"] = stats.get("hist_candidates_evaluated", 0) + evaluated
        stats["hist_candidates_skipped"] = stats.get("hist_candidates_skipped", 0) + skipped
    return best
