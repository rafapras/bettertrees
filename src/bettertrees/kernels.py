"""All Numba kernels of the single tree: impurity, histograms, scans, growth, traversal.

They live in a single module on purpose: ``cache=True`` is invalidated by the
file that defines each function and does not track a kernel called from
another module. Keeping every kernel that calls another kernel here avoids
stale caches. No fastmath: reorderings break tie-breaking and NaN handling.

Expected types at the boundary: int64 indices/orders, int32 y, float64
weights and masses, uint8 bins, float32 X.

Growth is depth-first as in CART (Breiman, Friedman, Olshen, Stone, 1984) or,
with a leaf budget, best-first as in Shi (2007) / LightGBM's leaf-wise growth.
The histogram subtraction trick (sibling = parent - child) follows LightGBM
(Ke et al., 2017); sorting each column once and partitioning the order follows
SLIQ (Mehta, Agrawal, Rissanen, 1996).

``grow_tree_kernel`` takes None for what a fit does not use. Numba prunes the
``is not None`` branch of a None argument when it compiles, so the other engine,
the precision objective and the threads are only compiled by the fits that use
them.
"""

import heapq

import numpy as np
from numba import njit, prange


@njit(cache=True)
def gini(class_weight):
    """Compute 1 - sum(p_k**2) over non-negative masses; zero mass -> 0.

    Internal float64[K] input, already validated. No fastmath: aggressive
    reorderings harm gain comparisons and NaN handling.
    """
    # Explicit loops: the vectorized form allocates two temporaries per call,
    # and the exact scan calls this twice per candidate.
    total = 0.0
    for k in range(class_weight.shape[0]):
        total += class_weight[k]
    if total <= 0:
        return 0.0
    squares = 0.0
    for k in range(class_weight.shape[0]):
        share = class_weight[k] / total
        squares += share * share
    return max(0.0, 1.0 - squares)


@njit(cache=True)
def precision_leaf_score(class_weight, positive_class, min_support):
    """Return the leaf precision when the leaf has enough support."""
    total = class_weight.sum()
    if total < min_support or total <= 0.0:
        return -np.inf
    return class_weight[positive_class] / total


@njit(cache=True)
def precision_split_gain(parent_mass, left_mass, right_mass, positive_class,
                         min_support):
    """Ganho da melhor precision filha sobre a precision do pai."""
    parent_score = precision_leaf_score(parent_mass, positive_class, min_support)
    left_score = precision_leaf_score(left_mass, positive_class, min_support)
    right_score = precision_leaf_score(right_mass, positive_class, min_support)
    best_child = max(left_score, right_score)
    if not np.isfinite(parent_score) or not np.isfinite(best_child):
        return -np.inf
    return best_child - parent_score


@njit(cache=True, error_model="numpy")
def _split_rows(X, y, weights, rows, spare, feature, threshold, missing_left, masses):
    """Partition the rows of a node IN PLACE and stably; describe both sides in one pass.

    Returns (rows on the left, cut). Uses <= and the same NaN direction as
    prediction. ``masses`` (2, K), zeroed here, receives the class masses of
    left and right. The cut returned is the midpoint between the largest value
    on the left and the smallest on the right IN THE NODE: every threshold
    between them gives the same training partition, and the midpoint is the
    convention of CART and sklearn. Without a finite value on one side it is
    the threshold given. ``spare`` is scratch for the right side.
    """
    masses[:] = 0.0
    n_left = 0
    n_right = 0
    left_max = -np.inf
    right_min = np.inf
    for i in range(rows.shape[0]):
        row = rows[i]
        value = np.float64(X[row, feature])
        goes_left = missing_left if np.isnan(value) else value <= threshold
        rows[n_left] = row
        spare[n_right] = row
        n_left += goes_left
        n_right += not goes_left
        masses[0 if goes_left else 1, y[row]] += weights[row]
        # a NaN fails both comparisons
        low = value if goes_left else -np.inf
        high = np.inf if goes_left else value
        left_max = low if low > left_max else left_max
        right_min = high if high < right_min else right_min
    rows[n_left:] = spare[:n_right]
    if np.isfinite(left_max) and np.isfinite(right_min):
        threshold = (left_max + right_min) / 2.0
    return n_left, threshold


@njit(cache=True)
def _fill_histograms(X_binned, y, weights, rows, hist):
    """Histograms (p, bins, K + 1) of the rows: K class masses, then the row count."""
    n_classes = hist.shape[2] - 1
    hist[:] = 0.0
    for i in range(rows.shape[0]):
        row = rows[i]
        class_id = y[row]
        weight = weights[row]
        for feature in range(X_binned.shape[1]):
            bin_id = X_binned[row, feature]
            hist[feature, bin_id, class_id] += weight
            hist[feature, bin_id, n_classes] += 1.0


@njit(cache=True, parallel=True)
def _fill_histograms_parallel(X_binned, y, weights, rows, hist):
    """The same histograms, to the last bit, with the features shared among the threads."""
    n_classes = hist.shape[2] - 1
    for feature in prange(X_binned.shape[1]):
        hist[feature] = 0.0
        for i in range(rows.shape[0]):
            row = rows[i]
            bin_id = X_binned[row, feature]
            hist[feature, bin_id, y[row]] += weights[row]
            hist[feature, bin_id, n_classes] += 1.0


@njit(cache=True)
def _reference_gain(prefix, i, missing, parent_mass, parent_total, parent_impurity):
    """Gini decrease of candidate ``i``: the number that decides and that is published."""
    left_total = left_sq = right_total = right_sq = 0.0
    for k in range(parent_mass.shape[0]):
        left = prefix[k, i] + missing[k]
        right = parent_mass[k] - left
        left_total += left
        left_sq += left * left
        right_total += right
        right_sq += right * right
    # A side whose squared mass underflows weighs nothing next to the node.
    left_square = left_total * left_total
    right_square = right_total * right_total
    left_gini = max(0.0, 1.0 - left_sq / left_square) if left_square > 0.0 else 0.0
    right_gini = max(0.0, 1.0 - right_sq / right_square) if right_square > 0.0 else 0.0
    return parent_impurity - (left_total * left_gini
                              + (parent_total - left_total) * right_gini) / parent_total


@njit(cache=True)
def _scan_scratch(n_classes, block):
    """Buffers to score blocks of up to ``block`` candidates."""
    return (np.empty((n_classes + 1, block), dtype=np.float64),  # finite mass on the left
            np.empty(block, dtype=np.int64),  # finite rows on the left
            np.empty(block, dtype=np.int64),  # what identifies the candidate
            np.empty((2, block), dtype=np.float64),  # score per NaN direction
            np.empty((3, block), dtype=np.float64),  # sums of the scores
            np.zeros((2, n_classes), dtype=np.float64))  # NaN mass sent left, per direction


@njit(cache=True, error_model="numpy")
def _score_candidates(scratch, m, missing_count, n_rows, min_samples_leaf,
                      parent_mass, parent_total, parent_impurity, best):
    """Best of ``m`` candidates in increasing order, if it beats ``best`` (gain, score).

    Returns (gain, score, position or -1, NaN goes left, candidates scored). A
    candidate sends its finite prefix left and NaN right, then NaN left. Both
    engines meet here: a candidate is a bin or a distinct value.

    ``sum(l_k^2)/L + sum(r_k^2)/R`` ranks the cuts as the Gini gain does and
    compiles to vector instructions. The few within 1e-10 of the best score are
    decided by ``_reference_gain``, first come first served on equal gains, so
    a tie does not depend on how the scores round.
    """
    prefix, left_rows, _, scores, sums, missing = scratch
    gain, score = best
    slack = 1e-10 * parent_total
    bar = score - slack
    promising = 0
    scored = 0
    n_directions = 2 if missing_count > 0 else 1
    for direction in range(n_directions):
        # the counts increase: the cuts with enough rows on both sides are a range
        added = missing_count if direction == 1 else 0
        first, stop = 0, m
        while first < m and left_rows[first] + added < min_samples_leaf:
            first += 1
        while stop > first and n_rows - added - left_rows[stop - 1] < min_samples_leaf:
            stop -= 1
        width = stop - first
        scored += width
        scores[direction, :m] = -np.inf
        # Slices, not offsets: loops from zero are the ones that vectorize.
        out = scores[direction, first:stop]
        left_total = sums[0, first:stop]
        left_sq = sums[1, first:stop]
        right_sq = sums[2, first:stop]
        for i in range(width):
            left_total[i] = 0.0
            left_sq[i] = 0.0
            right_sq[i] = 0.0
        for k in range(parent_mass.shape[0]):
            row = prefix[k, first:stop]
            extra = missing[direction, k]
            whole = parent_mass[k]
            for i in range(width):
                left = row[i] + extra
                right = whole - left
                left_total[i] += left
                left_sq[i] += left * left
                right_sq[i] += right * right
        for i in range(width):
            total = left_total[i]
            other = parent_total - total
            value = left_sq[i] / total + right_sq[i] / other
            out[i] = value if (total > 0.0) & (other > 0.0) else -np.inf
        for i in range(width):
            promising += out[i] >= bar
    chosen = -1
    chosen_left = False
    if promising == 0:  # the usual case: cheaper to find than the maximum
        return gain, score, chosen, chosen_left, scored
    for direction in range(n_directions):
        for i in range(m):
            score = max(score, scores[direction, i])
    bar = max(score - slack, -1e300)
    for i in range(m):
        for direction in range(n_directions):
            if scores[direction, i] >= bar:
                exact = _reference_gain(prefix, i, missing[direction], parent_mass,
                                        parent_total, parent_impurity)
                if exact > gain:
                    gain = exact
                    chosen = i
                    chosen_left = direction == 1
    if missing_count == 0 and chosen >= 0:
        chosen_left = left_rows[chosen] > n_rows - left_rows[chosen]
    return gain, score, chosen, chosen_left, scored


@njit(cache=True)
def _bounded_length(scratch, m, first_is_empty, last_mass, missing_count, n_rows,
                    min_samples_leaf, parent_mass, parent_total, parent_impurity,
                    best_gain, tolerance):
    """How many of the ``m`` candidates to score when stopping within ``tolerance``.

    The bound of what is left to scan: the impurity already fixed on the left
    plus that of ``last_mass``, the rows every later cut sends right. The cut
    that separates the NaN, the last candidate, counts as already scored. If
    the first bin is empty the scan may stop before the first candidate.
    """
    prefix, left_rows, _, _, _, missing = scratch
    n_classes = parent_mass.shape[0]
    guard = 64.0 * n_classes * np.finfo(np.float64).eps
    n_directions = 2 if missing_count > 0 else 1
    if m > 0 and min(missing_count, n_rows - missing_count) >= min_samples_leaf:
        best_gain = max(best_gain, _reference_gain(
            prefix, m - 1, missing[0], parent_mass, parent_total, parent_impurity))
    for i in range(-1 if first_is_empty else 0, m - 1):
        open_direction = False
        for direction in range(n_directions if i >= 0 else 0):
            left_count = left_rows[i] + (missing_count if direction == 1 else 0)
            if min(left_count, n_rows - left_count) >= min_samples_leaf:
                best_gain = max(best_gain, _reference_gain(
                    prefix, i, missing[direction], parent_mass, parent_total,
                    parent_impurity))
        for direction in range(n_directions):
            total = squares = fixed = fixed_squares = 0.0
            for k in range(n_classes):
                left = (prefix[k, i] if i >= 0 else 0.0) + missing[direction, k]
                right = last_mass[k] + (missing[1, k] - missing[direction, k])
                total += left
                squares += left * left
                fixed += right
                fixed_squares += right * right
            loss = ((total - squares / total if total > 0.0 else 0.0)
                    + (fixed - fixed_squares / fixed if fixed > 0.0 else 0.0))
            if parent_impurity - loss / parent_total + guard >= best_gain + tolerance:
                open_direction = True
        if not open_direction:
            return i + 1
    return m


@njit(cache=True)
def _search_histograms(hist, edge_counts, feature_order, parent_mass, min_samples_leaf,
                       tolerance, scratch):
    """Best Gini cut of a node: (feature, bin, missing_left, gain, n_left, evaluated, skipped).

    Bin 0 holds the NaN; only the finite bins with rows in the node are
    candidates. The last one takes every finite row left and is the cut that
    separates the NaN, returned as bin ``edge_counts[feature] + 1``. A positive
    ``tolerance`` stops the scan of a feature once no later cut can improve the
    best by more than that. Ties go to the first feature in ``feature_order``,
    then to the lowest bin, then to NaN on the right.
    """
    prefix, left_rows, bins, _, _, missing = scratch
    n_classes = parent_mass.shape[0]
    parent_total = parent_mass.sum()
    parent_impurity = gini(parent_mass)
    best = (-np.inf, -np.inf)
    best_feature, best_bin, best_missing_left, best_n_left = -1, -1, False, 0
    evaluated = 0
    skipped = 0
    if parent_total <= 0.0:
        return best_feature, best_bin, best_missing_left, best[0], best_n_left, 0, 0
    for position in range(feature_order.shape[0]):
        feature = feature_order[position]
        cells = hist[feature]
        last_bin = edge_counts[feature] + 1
        m = 0
        for b in range(1, last_bin + 1):
            bins[m] = b
            m += cells[b, n_classes] > 0.0
        # Two columns at a time: the additions of one wait for each other, those of
        # two do not. With an odd K the last one is paired with the row counts.
        for k in range(0, n_classes, 2):
            first = second = 0.0
            first_row, second_row = prefix[k], prefix[k + 1]
            for i in range(m):
                first += cells[bins[i], k]
                second += cells[bins[i], k + 1]
                first_row[i] = first
                second_row[i] = second
        for k in range(n_classes):
            missing[1, k] = cells[0, k]
        n_rows = 0
        for i in range(m):
            n_rows += np.int64(cells[bins[i], n_classes])
            left_rows[i] = n_rows
        missing_count = np.int64(cells[0, n_classes])
        n_rows += missing_count
        if tolerance > 0.0:
            kept = _bounded_length(
                scratch, m, cells[1, n_classes] == 0.0, cells[last_bin], missing_count,
                n_rows, min_samples_leaf, parent_mass, parent_total, parent_impurity,
                best[0], tolerance)
            if kept < m:  # the last candidate, which separates the NaN, stays
                skipped += (m - 1 - kept) * (2 if missing_count > 0 else 1)
                prefix[:, kept] = prefix[:, m - 1]
                left_rows[kept] = left_rows[m - 1]
                bins[kept] = bins[m - 1]
                m = kept + 1
        gain, score, chosen, chosen_left, scored = _score_candidates(
            scratch, m, missing_count, n_rows, min_samples_leaf, parent_mass,
            parent_total, parent_impurity, best)
        evaluated += scored
        best = (gain, score)
        if chosen >= 0:
            best_feature = feature
            best_bin = bins[chosen]
            best_missing_left = chosen_left
            best_n_left = left_rows[chosen]
            if best_n_left == n_rows - missing_count:
                best_bin = last_bin
            if chosen_left and missing_count > 0:
                best_n_left += missing_count
    return (best_feature, best_bin, best_missing_left, best[0], best_n_left, evaluated,
            skipped)


# An entry of the sorted columns: the value as an ordered integer, then the row.
_ROW = np.uint64(0xFFFFFFFF)
_KEY_SHIFT = np.uint64(32)
_NAN_KEY = np.uint64(0xFFFFFFFF)


@njit(cache=True)
def _sortable_columns(X, rows):
    """(p, n) uint64 that sort as the values do: -0.0 equal to 0.0, NaN last, ties by row."""
    n, n_features = rows.shape[0], X.shape[1]
    sign = np.uint32(0x80000000)
    bits = X.view(np.uint32)
    out = np.empty((n_features, n), dtype=np.uint64)
    for start in range(0, n, 1024):  # blocks: X is read by row and written by column
        for feature in range(n_features):
            for i in range(start, min(n, start + 1024)):
                row = rows[i]
                value, key = X[row, feature], bits[row, feature]
                if np.isnan(value):
                    key = np.uint32(0xFFFFFFFF)
                elif value == 0:
                    key = sign
                elif key & sign:
                    key = ~key
                else:
                    key = key | sign
                out[feature, i] = (np.uint64(key) << _KEY_SHIFT) | np.uint64(row)
    return out


def sort_columns(X, rows):
    """Rows of every column of a C-ordered float32 X in increasing order of value."""
    columns = _sortable_columns(X, rows)
    columns.sort(axis=1)
    return columns


@njit(cache=True)
def _finite_prefix(column, y, weights, missing_mass):
    """Number of finite entries of a sorted column; the mass of the rest, per class."""
    missing_mass[:] = 0.0
    finite = column.shape[0]
    while finite > 0 and column[finite - 1] >> _KEY_SHIFT == _NAN_KEY:
        finite -= 1
        row = column[finite] & _ROW
        missing_mass[y[row]] += weights[row]
    return finite


_BLOCK = 256  # candidates scored at a time by the exact engine


@njit(cache=True)
def _search_sorted(X, y, weights, columns, start, end, feature_order, parent_mass,
                   min_samples_leaf, scratch):
    """Best Gini cut of a node over the distinct values of its sorted columns.

    ``columns[f, start:end]`` holds the rows of the node in the order of feature
    f. Returns (feature, threshold, missing_left, gain, n_left, evaluated, NaN
    rows); same candidates, order and ties as ``_search_histograms``.
    """
    prefix, left_rows, _, _, _, missing = scratch
    n_classes = parent_mass.shape[0]
    n_rows = end - start
    parent_total = parent_mass.sum()
    parent_impurity = gini(parent_mass)
    best = (-np.inf, -np.inf)
    best_feature, best_finite, best_missing_left, best_n_left = -1, 0, False, 0
    evaluated = 0
    missing_seen = 0
    running = np.empty(n_classes, dtype=np.float64)
    for position in range(feature_order.shape[0]):
        feature = feature_order[position]
        column = columns[feature, start:end]
        finite = _finite_prefix(column, y, weights, missing[1])
        missing_count = n_rows - finite
        missing_seen += missing_count
        running[:] = 0.0
        m = 0
        for i in range(finite):
            entry = column[i]
            row = entry & _ROW
            running[y[row]] += weights[row]
            last = i + 1 == finite
            if not last and entry >> _KEY_SHIFT == column[i + 1] >> _KEY_SHIFT:
                continue
            for k in range(n_classes):
                prefix[k, m] = running[k]
            left_rows[m] = i + 1
            m += 1
            if m == _BLOCK or last:
                gain, score, chosen, chosen_left, scored = _score_candidates(
                    scratch, m, missing_count, n_rows, min_samples_leaf, parent_mass,
                    parent_total, parent_impurity, best)
                evaluated += scored
                best = (gain, score)
                if chosen >= 0:
                    best_feature = feature
                    best_finite = left_rows[chosen]
                    best_missing_left = chosen_left
                    best_n_left = best_finite + (missing_count if chosen_left
                                                 and missing_count > 0 else 0)
                m = 0
    threshold = np.nan
    if best_feature >= 0:
        threshold = np.inf
        column = columns[best_feature, start:end]
        if best_finite < n_rows and column[best_finite] >> _KEY_SHIFT != _NAN_KEY:
            threshold = (np.float64(X[column[best_finite - 1] & _ROW, best_feature])
                         + np.float64(X[column[best_finite] & _ROW, best_feature])) / 2.0
    return (best_feature, threshold, best_missing_left, best[0], best_n_left, evaluated,
            missing_seen)


@njit(cache=True)
def _split_columns(columns, start, end, goes_left, spare):
    """Partition the slice of every sorted column stably, so both children stay sorted."""
    for feature in range(columns.shape[0]):
        column = columns[feature]
        n_left = start
        n_right = 0
        for i in range(start, end):
            entry = column[i]
            left = goes_left[entry & _ROW]
            column[n_left] = entry
            spare[n_right] = entry
            n_left += left
            n_right += 1 - left
        column[n_left:end] = spare[:n_right]


@njit(cache=True)
def _scan_histogram_feature_precision_numba(
        mass, count, parent_mass, min_samples_leaf, positive_class,
        min_precision, min_support):
    """Scan cuts by the best child precision minus the parent's, without a bound."""
    n_finite_bins = mass.shape[0] - 1
    n_classes = mass.shape[1]
    total_rows = 0
    for value in count:
        total_rows += value
    missing_count = count[0]
    best_bin = -1
    best_missing_left = False
    best_gain = -np.inf
    best_n_left = 0
    evaluated = 0
    missing = mass[0]
    prefix = np.zeros(n_classes, dtype=np.float64)
    left = np.zeros(n_classes, dtype=np.float64)
    right = np.zeros(n_classes, dtype=np.float64)

    if missing_count > 0 and n_finite_bins > 0:
        for class_id in range(n_classes):
            left[class_id] = parent_mass[class_id] - missing[class_id]
            right[class_id] = missing[class_id]
        left_count = total_rows - missing_count
        right_count = missing_count
        if left_count >= min_samples_leaf and right_count >= min_samples_leaf:
            gain = precision_split_gain(
                parent_mass, left, right, positive_class, min_support)
            evaluated += 1
            if gain > 0.0:
                best_bin = n_finite_bins
                best_missing_left = False
                best_gain = gain
                best_n_left = left_count

    prefix_count = 0
    for b in range(1, n_finite_bins):
        for class_id in range(n_classes):
            prefix[class_id] += mass[b, class_id]
        prefix_count += count[b]
        for direction in range(2):
            if missing_count == 0 and direction == 1:
                continue
            if prefix_count == 0 or prefix_count == total_rows - missing_count:
                # Empty or complete finite prefix IN THE NODE: the partition repeats the
                # NaN-only cut (or leaves a side empty). Skipping keeps the canonical
                # cut, as in the exact engine.
                continue
            missing_left = direction == 1
            left_count = prefix_count + (missing_count if missing_left else 0)
            right_count = total_rows - left_count
            for class_id in range(n_classes):
                left[class_id] = prefix[class_id] + (
                    missing[class_id] if missing_left else 0.0)
                right[class_id] = parent_mass[class_id] - left[class_id]
            if missing_count == 0:
                missing_left = left_count > right_count
            if left_count < min_samples_leaf or right_count < min_samples_leaf:
                continue
            gain = precision_split_gain(
                parent_mass, left, right, positive_class, min_support)
            evaluated += 1
            tie_break = (gain == best_gain and (
                best_bin < 0 or b < best_bin
                or (b == best_bin and best_missing_left and not missing_left)))
            if gain > 0.0 and (gain > best_gain or tie_break):
                best_bin = b
                best_missing_left = missing_left
                best_gain = gain
                best_n_left = left_count

    return (best_bin, best_missing_left, best_gain, best_n_left,
            evaluated, 0)


@njit(cache=True)
def _scan_exact_feature_precision_numba(
        ordered_values, ordered_y, ordered_weights, parent_mass,
        missing_mass, total_rows, min_samples_leaf, positive_class,
        min_support):
    """Scan cuts for precision without dispatching one kernel per candidate."""
    n_classes = len(parent_mass)
    finite_count = len(ordered_values)
    missing_count = total_rows - finite_count
    prefix_mass = np.zeros(n_classes, dtype=np.float64)
    left_mass = np.zeros(n_classes, dtype=np.float64)
    right_mass = np.zeros(n_classes, dtype=np.float64)
    best_threshold = np.nan
    best_missing_left = False
    best_gain = -np.inf
    best_n_left = 0
    evaluated = 0

    for pos in range(finite_count - 1):
        prefix_mass[ordered_y[pos]] += ordered_weights[pos]
        if ordered_values[pos] == ordered_values[pos + 1]:
            continue
        threshold = (np.float64(ordered_values[pos])
                     + np.float64(ordered_values[pos + 1])) / 2.0
        for direction in range(2 if missing_count > 0 else 1):
            missing_left = direction == 1
            left_count = pos + 1 + (missing_count if missing_left else 0)
            right_count = total_rows - left_count
            if left_count < min_samples_leaf or right_count < min_samples_leaf:
                continue
            for class_id in range(n_classes):
                left_mass[class_id] = (prefix_mass[class_id]
                                       + (missing_mass[class_id] if missing_left else 0.0))
                right_mass[class_id] = parent_mass[class_id] - left_mass[class_id]
            if left_mass.sum() <= 0.0 or right_mass.sum() <= 0.0:
                continue
            if missing_count == 0:
                missing_left = left_count > right_count
            gain = precision_split_gain(parent_mass, left_mass, right_mass,
                                        positive_class, min_support)
            evaluated += 1
            if gain > best_gain and gain > 0.0:
                best_threshold = threshold
                best_missing_left = missing_left
                best_gain = gain
                best_n_left = left_count

    if missing_count > 0 and finite_count > 0:
        for class_id in range(n_classes):
            left_mass[class_id] = parent_mass[class_id] - missing_mass[class_id]
            right_mass[class_id] = missing_mass[class_id]
        if (finite_count >= min_samples_leaf
                and missing_count >= min_samples_leaf
                and left_mass.sum() > 0.0 and right_mass.sum() > 0.0):
            gain = precision_split_gain(parent_mass, left_mass, right_mass,
                                        positive_class, min_support)
            evaluated += 1
            if gain > best_gain and gain > 0.0:
                best_threshold = np.inf
                best_missing_left = False
                best_gain = gain
                best_n_left = finite_count
    return (best_threshold, best_missing_left, best_gain, best_n_left,
            evaluated)


@njit(cache=True)
def _search_sorted_precision(X, y, weights, columns, start, end, feature_order,
                             parent_mass, min_samples_leaf, positive_class, min_support):
    """Precision cut of a node over its sorted columns: (feature, threshold, missing_left,
    gain, evaluated)."""
    n = end - start
    missing_mass = np.empty(parent_mass.shape[0], dtype=np.float64)
    values = np.empty(n, dtype=np.float32)
    values_y = np.empty(n, dtype=np.int32)
    values_w = np.empty(n, dtype=np.float64)
    best = (-1, np.nan, False, -np.inf)
    evaluated = 0
    for position in range(feature_order.shape[0]):
        feature = feature_order[position]
        column = columns[feature, start:end]
        finite = _finite_prefix(column, y, weights, missing_mass)
        for i in range(finite):
            row = column[i] & _ROW
            values[i] = X[row, feature]
            values_y[i] = y[row]
            values_w[i] = weights[row]
        threshold, missing_left, gain, _, seen = _scan_exact_feature_precision_numba(
            values[:finite], values_y[:finite], values_w[:finite], parent_mass,
            missing_mass, n, min_samples_leaf, positive_class, min_support)
        evaluated += seen
        if gain > best[3] and gain > 0.0:
            best = (feature, threshold, missing_left, gain)
    return (*best, evaluated)


@njit(cache=True)
def _search_histograms_precision(hist, edge_counts, feature_order, parent_mass,
                                 min_samples_leaf, precision):
    """Precision cut of a node on bins: (feature, bin, missing_left, gain, evaluated)."""
    positive_class, min_precision, min_support = precision
    n_classes = parent_mass.shape[0]
    best = (-1, -1, False, -np.inf)
    evaluated = 0
    for position in range(feature_order.shape[0]):
        feature = feature_order[position]
        cells = hist[feature, :edge_counts[feature] + 2]
        (bin_id, missing_left, gain, _, seen,
         _) = _scan_histogram_feature_precision_numba(
            cells[:, :n_classes], cells[:, n_classes], parent_mass, min_samples_leaf,
            positive_class, min_precision, min_support)
        evaluated += seen
        if bin_id >= 0 and np.isfinite(gain) and gain > best[3]:
            best = (feature, bin_id, missing_left, gain)
    return (*best, evaluated)


# counters of a fit, read by the builder into ``fit_stats_``
(N_SPLIT, N_SMALL, N_MEDIUM, N_LARGE, N_PATH_SKIPPED, N_SEARCHES, N_EVALUATED,
 N_SKIPPED, N_BUILT, N_PARALLEL, N_REUSED, N_MISSING_ROWS) = range(12)
N_COUNTERS = 12


@njit(cache=True)
def grow_tree_kernel(X, y, weights, left, right, feature, threshold, missing_left,
                     class_weight, n_samples, feature_order, max_depth, min_samples_leaf,
                     max_leaf_nodes, min_impurity_decrease, tolerance,
                     max_feature_repeats, columns, bins, precision, threads):
    """Grow one tree into the preallocated node arrays; return (nodes used, counters).

    One permutation of the rows represents every node as a slice. A heap holds
    the nodes that have a cut: with a leaf budget the largest weighted gain
    leaves first, ties by the smallest id; without one (``max_leaf_nodes`` 0)
    the newest node does, which is depth-first. ``max_depth`` -1 and
    ``max_feature_repeats`` 0 mean no limit.

    Either ``columns`` (see ``sort_columns``) or ``bins`` is not None and selects
    the engine. ``bins`` is (X_binned, padded edges, edge counts, bins per
    feature, keep_from): a node with a cut and at least ``keep_from`` rows keeps
    its histograms, so that its larger child gets them by subtraction. The
    caller only allows it when the masses are exact. ``precision`` is
    (positive_class, min_precision, min_support), None for Gini. ``threads`` not
    None builds the histograms of large nodes in parallel.
    """
    n, n_features = X.shape
    n_classes = class_weight.shape[1]
    capacity = left.shape[0]
    leaf_limit = max_leaf_nodes if max_leaf_nodes > 0 else n
    counters = np.zeros(N_COUNTERS, dtype=np.int64)
    all_rows = np.arange(n)
    spare = np.empty(n, dtype=np.int64)
    child_mass = np.empty((2, n_classes), dtype=np.float64)
    repeats = np.zeros(n_features, dtype=np.int64)
    # per node: its rows, its depth, its parent and the cut found for it
    starts = np.empty(capacity, dtype=np.int64)
    ends = np.empty(capacity, dtype=np.int64)
    depths = np.empty(capacity, dtype=np.int64)
    parents = np.empty(capacity, dtype=np.int64)
    cut_feature = np.empty(capacity, dtype=np.int64)
    cut_threshold = np.empty(capacity, dtype=np.float64)
    cut_missing_left = np.empty(capacity, dtype=np.bool_)
    if columns is not None:
        scratch = _scan_scratch(n_classes, _BLOCK)
        goes_left = np.empty(n, dtype=np.uint8)
        spare_entries = np.empty(n, dtype=np.uint64)
    if bins is not None:
        X_binned, edges, edge_counts, n_bins, keep_from = bins
        scratch = _scan_scratch(n_classes, n_bins)
        # The nodes that keep histograms are disjoint; two more are being built.
        n_slots = min(n // keep_from, leaf_limit) + 2
        histograms = np.empty((n_slots, n_features, n_bins, n_classes + 1),
                              dtype=np.float64)
        free = np.arange(n_slots)
        n_free = n_slots
        slots = np.full(capacity, -1, dtype=np.int64)

    heap = [(0.0, 0)]
    heap.pop()
    starts[0], ends[0], depths[0], parents[0] = 0, n, 0, -1
    for i in range(n):
        class_weight[0, y[i]] += weights[i]
    root_mass = class_weight[0].sum()
    used = 1
    leaf_count = 1
    first_new = 0
    while True:
        # Find the cut of the new nodes: the root, then both children of each split.
        searchable = np.zeros(2, dtype=np.bool_)
        for node in range(first_new, used):
            size = ends[node] - starts[node]
            mass = class_weight[node]
            n_samples[node] = size
            counters[N_SMALL if size < 256 else N_MEDIUM if size < 4096 else N_LARGE] += 1
            if (size < 2 * min_samples_leaf or leaf_count >= leaf_limit
                    or (max_depth >= 0 and depths[node] >= max_depth)):
                continue
            if precision is None:
                searchable[node - first_new] = gini(mass) > 0.0
            else:
                positive_class, min_precision, min_support = precision
                searchable[node - first_new] = (
                    mass.sum() >= min_support and mass[positive_class] > 0.0
                    and precision_leaf_score(mass, positive_class,
                                             min_support) < min_precision)

        if first_new > 0:
            parent = parents[first_new]
            begin, middle, stop = starts[first_new], ends[first_new], ends[first_new + 1]
            if columns is not None and (searchable[0] or searchable[1]):
                for i in range(begin, stop):
                    goes_left[all_rows[i]] = i < middle
                _split_columns(columns, begin, stop, goes_left, spare_entries)
            if bins is not None and slots[parent] >= 0:
                small = first_new if middle - begin <= stop - middle else first_new + 1
                large = 2 * first_new + 1 - small
                slot = slots[parent]
                if searchable[large - first_new]:
                    n_free -= 1
                    slots[small] = free[n_free]
                    slots[large] = slot
                    counters[N_BUILT] += 1
                    counters[N_REUSED] += 1
                    rows = all_rows[starts[small]:ends[small]]
                    if threads is not None and rows.shape[0] >= 256:
                        counters[N_PARALLEL] += 1
                        _fill_histograms_parallel(X_binned, y, weights, rows,
                                                  histograms[slots[small]])
                    else:
                        _fill_histograms(X_binned, y, weights, rows,
                                         histograms[slots[small]])
                    histograms[slot] -= histograms[slots[small]]
                else:
                    free[n_free] = slot
                    n_free += 1

        for node in range(first_new, used):
            start, end = starts[node], ends[node]
            mass = class_weight[node]
            features = feature_order
            search = searchable[node - first_new]
            if search and max_feature_repeats > 0:
                repeats[:] = 0
                above = parents[node]
                while above >= 0:
                    repeats[feature[above]] += 1
                    above = parents[above]
                features = feature_order[repeats[feature_order] < max_feature_repeats]
                counters[N_PATH_SKIPPED] += n_features - features.shape[0]
                search = features.shape[0] > 0
            gain = -np.inf
            if search:
                counters[N_SEARCHES] += 1
                if columns is not None:
                    if precision is None:
                        (cut, value, nan_left, gain, _, evaluated,
                         missing_seen) = _search_sorted(
                            X, y, weights, columns, start, end, features, mass,
                            min_samples_leaf, scratch)
                        counters[N_MISSING_ROWS] += missing_seen
                    else:
                        cut, value, nan_left, gain, evaluated = _search_sorted_precision(
                            X, y, weights, columns, start, end, features, mass,
                            min_samples_leaf, precision[0], precision[2])
                    counters[N_EVALUATED] += evaluated
                if bins is not None:
                    if slots[node] < 0:
                        n_free -= 1
                        slots[node] = free[n_free]
                        counters[N_BUILT] += 1
                        rows = all_rows[start:end]
                        if threads is not None and rows.shape[0] >= 256:
                            counters[N_PARALLEL] += 1
                            _fill_histograms_parallel(X_binned, y, weights, rows,
                                                      histograms[slots[node]])
                        else:
                            _fill_histograms(X_binned, y, weights, rows,
                                             histograms[slots[node]])
                    hist = histograms[slots[node]]
                    if precision is None:
                        (cut, cut_bin, nan_left, gain, _, evaluated,
                         skipped) = _search_histograms(
                            hist, edge_counts, features, mass, min_samples_leaf,
                            tolerance, scratch)
                        counters[N_SKIPPED] += skipped
                    else:
                        (cut, cut_bin, nan_left, gain,
                         evaluated) = _search_histograms_precision(
                            hist, edge_counts, features, mass, min_samples_leaf, precision)
                    counters[N_EVALUATED] += evaluated
                    value = np.inf
                    if cut >= 0 and cut_bin <= edge_counts[cut]:
                        value = edges[cut, cut_bin - 1]
            keep = np.isfinite(gain)
            if keep:
                if precision is None:
                    # impurity decrease weighted by the mass relative to the root
                    gain *= mass.sum() / root_mass
                keep = gain >= min_impurity_decrease
            if keep:
                cut_feature[node] = cut
                cut_threshold[node] = value
                cut_missing_left[node] = nan_left
                heapq.heappush(heap, (-gain if max_leaf_nodes > 0 else -1.0 * node, node))
            if bins is not None and slots[node] >= 0 and not (
                    keep and end - start >= keep_from):
                free[n_free] = slots[node]
                n_free += 1
                slots[node] = -1

        if len(heap) == 0 or leaf_count >= leaf_limit:
            return used, counters

        # Split the next node and describe its children.
        node = heapq.heappop(heap)[1]
        start, end = starts[node], ends[node]
        n_left, value = _split_rows(
            X, y, weights, all_rows[start:end], spare, cut_feature[node],
            cut_threshold[node], cut_missing_left[node], child_mass)
        if n_left == 0 or n_left == end - start:
            raise ValueError("The splitter produced an empty partition.")
        left[node], right[node] = used, used + 1
        feature[node] = cut_feature[node]
        threshold[node] = value
        missing_left[node] = cut_missing_left[node]
        first_new = used
        starts[used], ends[used] = start, start + n_left
        starts[used + 1], ends[used + 1] = start + n_left, end
        for side in range(2):
            class_weight[used + side] = child_mass[side]
            depths[used + side] = depths[node] + 1
            parents[used + side] = node
        used += 2
        leaf_count += 1
        counters[N_SPLIT] += 1


@njit(cache=True)
def apply_nodes(X, left, right, feature, threshold, missing_left):
    """Walk a valid tree and return the leaf id of each row (int32).

    Internal contract: validated float32 X; the arrays describe an acyclic,
    connected tree with root 0 and valid children. Equality goes left; NaN
    follows the direction stored at training. Shared by both engines.
    """
    result = np.empty(len(X), dtype=np.int32)
    for i in range(len(X)):
        node = 0
        while left[node] != -1:
            value = X[i, feature[node]]
            goes_left = missing_left[node] if np.isnan(value) else value <= threshold[node]
            node = left[node] if goes_left else right[node]
        result[i] = node
    return result


@njit(cache=True)
def _prefix_apply(X, left, right, feature, threshold, missing_left, steps, budget):
    """Node where each row stops when only the first ``budget`` expansions exist."""
    result = np.empty(len(X), dtype=np.int64)
    for i in range(len(X)):
        node = 0
        while left[node] != -1 and steps[node] < budget:
            value = X[i, feature[node]]
            goes_left = missing_left[node] if np.isnan(value) else value <= threshold[node]
            node = left[node] if goes_left else right[node]
        result[i] = node
    return result


@njit(cache=True)
def _shrink_nodes(left, right, freq, totals, shrinkage):
    """Hierarchical shrinkage of the node frequencies, from the root down."""
    out = np.empty_like(freq)
    out[0] = freq[0]
    stack = [0]
    while len(stack) > 0:
        node = stack.pop()
        if left[node] == -1:
            continue
        weight = 1.0 / (1.0 + shrinkage / totals[node])
        for child in (left[node], right[node]):
            for k in range(freq.shape[1]):
                out[child, k] = out[node, k] + (freq[child, k] - freq[node, k]) * weight
            stack.append(child)
    return out


@njit(cache=True)
def _solve_depth2_block_hist_numba(X_binned, y, weights, rows,
                                   finite_edge_lengths, feature_order,
                                   n_classes, max_bins, min_samples_leaf,
                                   candidate_limit):
    """Whole depth-2 block (hist root + hist children) in one Numba call.

    For each root feature f, a joint histogram pair[bin_f, g, bin_g, class]
    (one pass over the node's rows) gives the left child's histogram for any
    threshold of f as a prefix sum; the right child comes from subtracting it
    from the node histogram. The children are scanned by
    ``_search_histograms``, the same kernel as the greedy search.
    Candidate order and tie-breaking match ``multilevel._candidate_roots`` +
    ``_solve_block``. Requires unit weights: masses are exact integers, so
    subtractions and sums in a different order change no gain.

    Returns (candidates, root[7], left[5], right[5]) with root = (feature, bin,
    nan_only, missing_left, gain, n_left, found) and children = (feature, bin,
    missing_left, gain, n_left); feature=-1 means no cut. candidates = -1 if
    ``candidate_limit`` was exceeded.
    """
    n = rows.shape[0]
    n_features = X_binned.shape[1]
    cells = n_classes + 1  # the class masses and the row count
    node_hist = np.empty((n_features, max_bins, cells), dtype=np.float64)
    _fill_histograms(X_binned, y, weights, rows, node_hist)
    parent = np.zeros(n_classes, dtype=np.float64)
    for pos in range(n):
        parent[y[rows[pos]]] += weights[rows[pos]]
    total = parent.sum()
    parent_gini = gini(parent)

    pair = np.zeros((max_bins, n_features, max_bins, cells), dtype=np.float64)
    prefix = np.empty_like(node_hist)
    left_hist = np.empty_like(node_hist)
    right_hist = np.empty_like(node_hist)
    scratch = _scan_scratch(n_classes, max_bins)
    lm = np.empty(n_classes, dtype=np.float64)
    rm = np.empty(n_classes, dtype=np.float64)

    best_improvement = 0.0
    best_splits = 0
    found = False
    root = (-1, -1, False, False, -np.inf, 0)
    best_left = (-1, -1, False, -np.inf, 0)
    best_right = (-1, -1, False, -np.inf, 0)
    candidates = 0

    for order_pos in range(feature_order.shape[0]):
        f = feature_order[order_pos]
        n_edges = finite_edge_lengths[f]
        n_bins_f = n_edges + 2
        pair[:n_bins_f] = 0.0
        for pos in range(n):
            row = rows[pos]
            fb = X_binned[row, f]
            c = y[row]
            w = weights[row]
            for g in range(n_features):
                gb = X_binned[row, g]
                pair[fb, g, gb, c] += w
                pair[fb, g, gb, n_classes] += 1.0
        missing_rows = np.int64(node_hist[f, 0, n_classes])
        has_missing = missing_rows > 0
        finite_rows = n - missing_rows
        prefix[:] = 0.0
        # A repeated partition (threshold on a bin empty in the node, or NaN-only
        # equal to the last threshold) is discarded as in ``_candidate_roots``: the
        # finite left part grows with the threshold, so comparing with the previous
        # candidate of the same direction is enough.
        previous_finite_left = np.full(2, -1, dtype=np.int64)
        n_thresholds = n_edges + (1 if has_missing and finite_rows > 0 else 0)
        for t in range(n_thresholds):
            only_missing = t == n_edges
            if not only_missing:
                prefix += pair[t + 1]
            finite_left = finite_rows
            if not only_missing:
                finite_left = np.int64(prefix[0, :, n_classes].sum())
            n_directions = 2 if (has_missing and not only_missing) else 1
            for direction in range(n_directions):
                initial_missing_left = direction == 1
                if previous_finite_left[direction] == finite_left:
                    continue
                previous_finite_left[direction] = finite_left
                if only_missing:
                    # finite values left, NaN right
                    left_hist[:] = node_hist - pair[0]
                left_rows = finite_left + (missing_rows if initial_missing_left else 0)
                right_rows = n - left_rows
                if left_rows < min_samples_leaf or right_rows < min_samples_leaf:
                    continue
                if not only_missing:
                    if initial_missing_left:
                        left_hist[:] = prefix + pair[0]
                    else:
                        left_hist[:] = prefix
                for c in range(n_classes):
                    lm[c] = 0.0
                for b in range(max_bins):
                    for c in range(n_classes):
                        lm[c] += left_hist[0, b, c]
                for c in range(n_classes):
                    rm[c] = parent[c] - lm[c]
                left_total = lm.sum()
                right_total = rm.sum()
                if left_total <= 0.0 or right_total <= 0.0:
                    continue
                candidates += 1
                if candidates > candidate_limit:
                    return (-1, root, best_left, best_right)
                missing_left = (initial_missing_left if has_missing
                                else left_rows > right_rows)
                root_gain = parent_gini - (left_total * gini(lm)
                                           + right_total * gini(rm)) / total
                right_hist[:] = node_hist - left_hist
                left_split = (-1, -1, False, -np.inf, 0)
                right_split = (-1, -1, False, -np.inf, 0)
                if left_rows >= 2 * min_samples_leaf:
                    res = _search_histograms(
                        left_hist, finite_edge_lengths, feature_order, lm,
                        min_samples_leaf, 0.0, scratch)
                    if res[0] >= 0 and np.isfinite(res[3]) and res[3] > 0.0:
                        left_split = (res[0], res[1], res[2], res[3], res[4])
                if right_rows >= 2 * min_samples_leaf:
                    res = _search_histograms(
                        right_hist, finite_edge_lengths, feature_order, rm,
                        min_samples_leaf, 0.0, scratch)
                    if res[0] >= 0 and np.isfinite(res[3]) and res[3] > 0.0:
                        right_split = (res[0], res[1], res[2], res[3], res[4])
                improvement = total * root_gain
                n_splits = 1
                if left_split[0] >= 0:
                    improvement += left_total * left_split[3]
                    n_splits += 1
                if right_split[0] >= 0:
                    improvement += right_total * right_split[3]
                    n_splits += 1
                if (improvement > best_improvement + 1e-12
                        or (found and abs(improvement - best_improvement) <= 1e-12
                            and n_splits < best_splits)):
                    found = True
                    best_improvement = improvement
                    best_splits = n_splits
                    root = (f, t + 1, only_missing, missing_left, root_gain, left_rows)
                    best_left = left_split
                    best_right = right_split
    if not found:
        return (candidates, (-1, -1, False, False, -np.inf, 0), best_left, best_right)
    return (candidates, root, best_left, best_right)
