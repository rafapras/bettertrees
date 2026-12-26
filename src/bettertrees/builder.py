"""Tree growth: the Python side of ``kernels.grow_tree_kernel``.

This module checks the request, allocates the node arrays and turns the
counters of the compiled growth into ``fit_stats_``. Everything that happens
per node (search, partition, expansion order) is in the kernel.
"""

from math import frexp, ldexp

import numpy as np

from ._data import NodeArrays, allocate_nodes
from .kernels import (
    N_BUILT,
    N_EVALUATED,
    N_LARGE,
    N_MEDIUM,
    N_MISSING_ROWS,
    N_PARALLEL,
    N_PATH_SKIPPED,
    N_REUSED,
    N_SEARCHES,
    N_SKIPPED,
    N_SMALL,
    N_SPLIT,
    grow_tree_kernel,
    sort_columns,
)
from .search import hist_edge_layout
from .splitters import resolve_splitter_spec


def grow_tree(X, y, weights, *, n_classes, max_depth, min_samples_leaf,
              max_leaf_nodes, min_impurity_decrease, feature_order,
              X_binned=None, edges=None, stopping="bound", gain_tolerance=0.0,
              stats=None, objective="gini", parallel=False,
              reuse_parent_histograms=False, positive_class=0, min_precision=0.0,
              min_support=0.0, max_feature_repeats=None):
    """Grow a tree and return the node arrays trimmed to the nodes used.

    ``X_binned`` and ``edges`` select the histogram engine; X and the bins must
    hold the SAME rows in the SAME order. X is used to partition indices and to
    store cuts on the original scale. Without them the exact engine sorts every
    column once and keeps the children sorted; it always scans every candidate:
    stopping='bound' is accepted for compatibility with the default parameter but
    applies neither the bound nor gain_tolerance. The API records the effective
    mode in fit_stats_.

    Without ``max_leaf_nodes`` growth is depth-first; with a leaf limit it is
    best-first by the GLOBAL weighted decrease. The root has depth 0; a pure
    leaf or a node without a split stops. For Gini, min_impurity_decrease is
    compared with W_node / W_root * gain; for precision, with the increase of
    the best child precision over the parent's. Accepting a zero Gini gain
    allows structures such as XOR; precision only accepts positive gains.
    Never divides by zero weight or exceeds the leaf/depth budget.

    A large node keeps its histograms, so that its larger child gets them by
    subtraction, whenever the masses are integers and the difference is exact.
    ``reuse_parent_histograms`` is still checked but no longer changes anything.
    """
    splitter = "exact" if X_binned is None else "hist"
    if stopping not in ("off", "bound"):
        raise ValueError("stopping must be 'off' or 'bound'.")
    if reuse_parent_histograms and splitter != "hist":
        raise ValueError("Parent-child histogram reuse requires splitter='hist'.")
    if reuse_parent_histograms and max_leaf_nodes is not None:
        raise ValueError("Parent-child histogram reuse requires max_leaf_nodes=None.")
    if reuse_parent_histograms and objective != "gini":
        raise ValueError("Parent-child histogram reuse requires objective='gini'.")
    if max_feature_repeats is not None and max_feature_repeats < 1:
        raise ValueError("max_feature_repeats must be a positive integer or None.")
    resolve_splitter_spec(splitter, objective, stopping)
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.int32)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    if len(X) != len(y) or len(y) != len(weights) or len(X) == 0:
        raise ValueError("Training data is empty or misaligned.")
    if X.ndim != 2 or y.ndim != 1 or n_classes < 1:
        raise ValueError("Invalid shape for the tree builder.")
    feature_order = np.ascontiguousarray(feature_order, dtype=np.int64)

    root_mass = float(weights.sum())
    if root_mass <= 0:
        raise ValueError("The total training weight must be positive.")
    if reuse_parent_histograms and not np.all(weights == 1.0):
        raise ValueError("Parent-child histogram reuse requires unit sample weights.")
    # Masses are squared: far from 1, a power of two brings them back exactly.
    scale = 1.0 if 1e-60 < root_mass < 1e60 else ldexp(1.0, min(1023, -frexp(root_mass)[1]))
    exact_masses = root_mass < 2.0**53 and bool(np.all(weights == np.rint(weights)))
    if scale != 1.0:
        weights = weights * scale

    bins = columns = None
    if splitter == "exact":
        columns = sort_columns(X, np.arange(len(X)))
    else:
        X_binned = np.ascontiguousarray(X_binned)
        if X_binned.shape != X.shape or X_binned.dtype != np.uint8:
            raise ValueError("X_binned must have the same shape as X and dtype uint8.")
        if len(edges) != X.shape[1]:
            raise ValueError("edges must have one entry per feature.")
        max_bins, lengths = hist_edge_layout(edges)
        padded = np.zeros((len(edges), max_bins - 1), dtype=np.float64)
        for j, cuts in enumerate(edges):
            padded[j, :len(cuts)] = cuts
        # From this size on, building costs more than subtracting, and all the
        # histograms kept take at most the memory of X.
        keep_from = 2 * max_bins * (n_classes + 1) if exact_masses else len(X) + 1
        bins = (X_binned, padded, lengths, max_bins, keep_from)

    capacity = 2 * max(1, len(X) // min_samples_leaf) - 1
    if max_depth is not None and max_depth + 1 < capacity.bit_length():
        capacity = min(capacity, (1 << (max_depth + 1)) - 1)
    if max_leaf_nodes is not None:
        capacity = min(capacity, 2 * max_leaf_nodes - 1)
    nodes = allocate_nodes(capacity, n_classes)

    # The kernel counts in int64: a limit above the row count never binds, so any
    # Python integer is accepted. None, not False, for the options a fit does not
    # use: the kernel is compiled without them.
    beyond = len(X) + 1
    used, counters = grow_tree_kernel(
        X, y, weights, *nodes, feature_order,
        -1 if max_depth is None else int(min(max_depth, beyond)),
        int(min(min_samples_leaf, beyond)),
        0 if max_leaf_nodes is None else int(min(max_leaf_nodes, beyond)),
        float(min_impurity_decrease),
        float(gain_tolerance) if stopping == "bound" else 0.0,
        0 if max_feature_repeats is None else int(min(max_feature_repeats, beyond)),
        columns, bins,
        None if objective == "gini" else
        (int(positive_class), float(min_precision), float(min_support) * scale),
        True if parallel and bins is not None else None)

    if stats is not None:
        _record(stats, used, counters.tolist(), splitter, objective, X.shape[1],
                max_feature_repeats)
    nodes = NodeArrays(*(array[:used].copy() for array in nodes))
    if scale != 1.0:
        nodes.class_weight[:] /= scale
    return nodes


def _record(stats, used, counters, splitter, objective, n_features, max_feature_repeats):
    """The search counters of one fit, as ``fit_stats_`` reports them."""
    searches, evaluated = counters[N_SEARCHES], counters[N_EVALUATED]
    stats.update(
        nodes_visited=used, nodes_split=counters[N_SPLIT],
        candidate_evaluated=evaluated, candidate_skipped=counters[N_SKIPPED],
        node_size_counts={name: counters[i] for name, i in
                          (("large", N_LARGE), ("medium", N_MEDIUM), ("small", N_SMALL))
                          if counters[i]},
        feature_repetition_limit=max_feature_repeats,
        features_skipped_by_path=counters[N_PATH_SKIPPED])
    if searches and splitter == "hist":
        stats["histograms"] = counters[N_BUILT] * n_features
        stats["hist_candidates_evaluated"] = evaluated
        if objective == "gini":
            stats["hist_candidates_skipped"] = counters[N_SKIPPED]
    elif searches:
        stats["exact_candidates_evaluated"] = evaluated
        if objective == "gini":
            stats["missing_rows_scanned"] = counters[N_MISSING_ROWS]
    for name, i in (("parallel_nodes", N_PARALLEL), ("histogram_reuse_nodes", N_REUSED)):
        if counters[i]:
            stats[name] = counters[i]
