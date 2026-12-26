"""Learning and applying bin edges (NaN -> bin 0).

Quantile histograms follow the approach popularized by LightGBM (Ke et al.,
NeurIPS 2017) and scikit-learn's HistGradientBoosting: at most 255 bins per
feature, missing values in a dedicated bin.

Numba kernels in this module do not call kernels from other modules: Numba's
cache is invalidated per file and does not track cross-module dependencies.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, prange


@njit(cache=True, nogil=True)
def _count_balanced_cut_positions(counts, max_bins):
    """Positions i (a cut between the i-th and the (i+1)-th distinct value).

    Pure quantiles waste the budget when a few values hold most of the mass:
    several quantiles fall on the same value, ``unique`` merges them, and the
    tail of distinct values gets few bins. Here, values whose count is at least
    the average mass per free bin get their own bins (iterating, since each
    one frees budget), and the rest is split by count among the runs of light
    values between them. Without ties (all counts 1) this reproduces
    equal-count bins, like quantiles.
    """
    cumulative = np.zeros(len(counts) + 1, dtype=counts.dtype)
    cumulative[1:] = np.cumsum(counts)
    return _balanced_positions(cumulative, max_bins)


@njit(cache=True, nogil=True)
def _balanced_positions(cumulative, max_bins):
    """``_count_balanced_cut_positions`` from the cumulative counts, which start at 0."""
    n_values = len(cumulative) - 1
    heavy = np.zeros(n_values, dtype=np.bool_)
    free_bins, rest = max_bins, cumulative[n_values]
    while free_bins > 0 and rest > 0:
        least, found = rest / free_bins, False
        for i in range(n_values):
            count = cumulative[i + 1] - cumulative[i]
            if count >= least and not heavy[i]:
                heavy[i] = found = True
                free_bins -= 1
                rest -= count
        if not found:
            break
    target = max(rest / max(1, free_bins), 1.0)
    chosen = np.zeros(n_values, dtype=np.bool_)
    # Runs of light values between heavy values (or at the ends).
    limits = np.append(np.flatnonzero(heavy), n_values)
    start = 0
    for stop in limits:
        if stop > start:
            before = cumulative[start]
            total = cumulative[stop] - before
            run_bins = int(np.rint(total / target))
            if run_bins > 1 and stop - start > 1:
                at = start
                for q in range(1, run_bins):
                    goal = total * q / run_bins
                    while cumulative[at + 1] - before < goal:
                        at += 1
                    if at < stop - 1:
                        chosen[at] = True
        if stop < n_values:  # a heavy value: cut on both sides
            if stop > 0:
                chosen[stop - 1] = True
            if stop < n_values - 1:
                chosen[stop] = True
        start = stop + 1
    positions = np.flatnonzero(chosen)
    # Rounding may exceed the budget: merge the pair of neighbouring bins
    # with the smallest count until it fits.
    while len(positions) > max_bins - 1:
        least, drop = -1, 0
        for q in range(len(positions)):
            before = cumulative[positions[q - 1] + 1] if q > 0 else 0
            after = (cumulative[positions[q + 1] + 1] if q + 1 < len(positions)
                     else cumulative[n_values])
            if least < 0 or after - before < least:
                least, drop = after - before, q
        positions = np.concatenate((positions[:drop], positions[drop + 1:]))
    return positions


@njit(cache=True, nogil=True)
def _edges_of_sorted(ordered, max_bins):
    """Cuts of a column in increasing order, with its NaN at the end."""
    n = len(ordered)
    while n > 0 and np.isnan(ordered[n - 1]):
        n -= 1
    # where each distinct value starts: also the cumulative count before it
    starts = np.empty(n + 1, dtype=np.int64)
    starts[0] = 0
    distinct = min(n, 1)
    for i in range(1, n):
        starts[distinct] = i
        distinct += ordered[i] != ordered[i - 1]
    starts[distinct] = n
    # Bin 0 is reserved for NaN and uint8 holds at most ids 1..255.
    # So keep every interval only when they fit in the budget; high
    # cardinality goes through the split by count.
    if distinct <= max_bins:
        positions = np.arange(max(0, distinct - 1))
    else:
        positions = _balanced_positions(starts[:distinct + 1], max_bins)
    cuts = np.empty(len(positions), dtype=np.float64)
    for q in range(len(positions)):
        cuts[q] = (np.float64(ordered[starts[positions[q]]]) / 2
                   + np.float64(ordered[starts[positions[q] + 1]]) / 2)
    return cuts


def _fit_bin_edges_column(col, max_bins):
    """Learn the cuts of one column; a standalone function for parallelism."""
    return _edges_of_sorted(np.sort(col), max_bins)


def fit_bin_edges(X, max_bins=255, n_jobs=1):
    """Learn the edges ONLY on the validated training data, ignoring NaN.

    Returns a tuple of increasing float64 vectors with at most max_bins-1 cuts.
    Uses midpoints when there are few unique values, which preserves indicator
    columns; otherwise unweighted quantiles without sampling. Constant and
    all-NaN columns get an empty vector. max_bins in [2, 255] fits uint8 with
    bin 0 reserved for NaN. Weights affect impurity, not the location of these
    quantiles.
    """
    if (isinstance(max_bins, (bool, np.bool_))
            or not isinstance(max_bins, (int, np.integer))
            or not 2 <= max_bins <= 255):
        raise ValueError("max_bins must be an integer between 2 and 255.")
    if (isinstance(n_jobs, (bool, np.bool_))
            or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1):
        raise ValueError("n_jobs must be a positive integer.")
    columns = tuple(X[:, j] for j in range(X.shape[1]))
    if n_jobs == 1:
        return tuple(_fit_bin_edges_column(col, int(max_bins)) for col in columns)
    with ThreadPoolExecutor(max_workers=int(n_jobs)) as pool:
        return tuple(pool.map(lambda col: _fit_bin_edges_column(col, int(max_bins)), columns))


@njit(cache=True)
def _count_binary_values(values):
    """Count zeros in a 0/1 column; return -1 on any other value."""
    zeros = 0
    for value in values:
        if value == 0:
            zeros += 1
        elif value != 1:
            return -1
    return zeros


def _fit_bin_edges_binary(X, max_bins=255):
    """Learn edges with quantiles identical to the reference on 0/1 columns.

    The shortcut avoids partitioning large indicator columns. Other columns
    keep the original path; `fit_bin_edges` remains the production baseline.
    """
    if (isinstance(max_bins, (bool, np.bool_))
            or not isinstance(max_bins, (int, np.integer))
            or not 2 <= max_bins <= 255):
        raise ValueError("max_bins must be an integer between 2 and 255.")
    edges = []
    quantiles = np.arange(1, max_bins) / max_bins
    for col in X.T:
        finite = col[~np.isnan(col)]
        unique = np.unique(finite).astype(np.float64)
        if len(unique) <= max_bins:
            cuts = unique[:-1] / 2 + unique[1:] / 2
        else:
            zeros = _count_binary_values(finite)
            if zeros >= 0:
                if zeros == 0 or zeros == len(finite):
                    cuts = np.empty(0, dtype=np.float64)
                else:
                    positions = (len(finite) - 1) * quantiles
                    lower = np.floor(positions).astype(np.int64)
                    upper = np.ceil(positions).astype(np.int64)
                    cuts = np.unique(np.where(upper < zeros, 0.0,
                                              np.where(lower >= zeros, 1.0,
                                                       positions - lower)))
                    cuts = cuts[cuts < 1.0]
            else:
                finite_min = float(finite.min())
                finite_max = float(finite.max())
                cuts = np.unique(np.quantile(finite, quantiles))
                cuts = cuts[(cuts >= finite_min) & (cuts < finite_max)]
        edges.append(np.ascontiguousarray(cuts, dtype=np.float64))
    return tuple(edges)


def transform_bins(X, edges):
    """Apply frozen edges and return C-contiguous uint8 with the shape of X.

    NaN -> 0; finite values -> 1..B. A value equal to an edge goes to the lower
    bin (searchsorted side='left'), exactly like X <= threshold at prediction.
    New extremes fall into the outer bins; quantiles are never recomputed.
    Internal contract: X already validated and edges produced by fit_bin_edges.
    """
    if len(edges) != X.shape[1]:
        raise ValueError("One list of edges is required per column.")
    result = np.empty(X.shape, dtype=np.uint8)
    for j, cuts in enumerate(edges):
        result[:, j] = np.searchsorted(cuts, X[:, j], side="left") + 1
        result[np.isnan(X[:, j]), j] = 0
    return result


_ROWS = 1024  # rows per block of the transform


@njit(cache=True, nogil=True)
def _transform_rows(X, padded_edges, lengths, lo, hi, result):
    """Bins of rows lo..hi, a small block: 1 + the number of edges below each value.

    A binary search without branches, one step at a time against the whole block, compiles
    to vector instructions. ``padded_edges`` has a power of two of columns and is infinite
    past the edges of each feature."""
    n = hi - lo
    value, below = np.empty(n, dtype=X.dtype), np.empty(n, dtype=np.int32)
    for j in range(X.shape[1]):
        edges = padded_edges[j]
        steps = 0
        while 1 << steps <= lengths[j]:
            steps += 1
        for i in range(n):
            value[i], below[i] = X[lo + i, j], 0
        for bit in range(steps - 1, -1, -1):  # a ``while step > 1`` does not vectorize
            step = 1 << bit
            for i in range(n):
                below[i] += step * (edges[below[i] + step - 1] < value[i])
        for i in range(n):
            result[lo + i, j] = 0 if np.isnan(value[i]) else below[i] + 1


@njit(cache=True)
def _transform_bins_row_major_kernel(X, padded_edges, lengths):
    """Apply side='left' to the blocks of rows, in the C layout of X and of the output."""
    result = np.empty(X.shape, dtype=np.uint8)
    for lo in range(0, len(X), _ROWS):
        _transform_rows(X, padded_edges, lengths, lo, min(len(X), lo + _ROWS), result)
    return result


@njit(cache=True, parallel=True)
def _transform_bins_row_major_parallel_kernel(X, padded_edges, lengths):
    """The same, with the blocks in parallel."""
    n = len(X)
    result = np.empty(X.shape, dtype=np.uint8)
    for b in prange((n + _ROWS - 1) // _ROWS):
        _transform_rows(X, padded_edges, lengths, b * _ROWS, min(n, (b + 1) * _ROWS), result)
    return result


def transform_bins_row_major(X, edges, n_jobs=1):
    """Row-major variant; reproduces the NumPy reference bins exactly.

    Preparing the edges is part of the measured time. `transform_bins` stays
    available as a comparable baseline; both require an already validated X.
    """
    if len(edges) != X.shape[1]:
        raise ValueError("One list of edges is required per column.")
    if (isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, (int, np.integer))
            or n_jobs < 1):
        raise ValueError("n_jobs must be a positive integer.")
    lengths = np.fromiter((len(cuts) for cuts in edges), count=len(edges), dtype=np.int64)
    width = 1 << int(lengths.max(initial=0)).bit_length()
    padded = np.full((len(edges), width), np.inf, dtype=np.float64)
    for j, cuts in enumerate(edges):
        padded[j, :len(cuts)] = cuts
    if X.dtype == np.float32:
        # A float32 is above an edge if and only if it is above the edge rounded down.
        rounded = padded.astype(np.float32)
        padded = np.where(rounded > padded, np.nextafter(rounded, np.float32(-np.inf)), rounded)
    if n_jobs == 1:
        return _transform_bins_row_major_kernel(X, padded, lengths)
    return _transform_bins_row_major_parallel_kernel(X, padded, lengths)
