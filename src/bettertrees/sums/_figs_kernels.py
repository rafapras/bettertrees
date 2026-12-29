"""Compiled kernels of the growth of the Interleaved Tree Model (``grow_figs``).

Every split searches a cut in each leaf of each tree, against the residual of the other
trees, and then re-estimates all the leaves, so the same passes over the rows run hundreds of
times per fit. What makes them cheap:

- a tree is, for each row, the position of its leaf (``pos``, 2 bytes) and a small table with
  the value of each position; nothing else is kept per row and tree;
- the rows are read in blocks that stay in the L2 cache while several columns use them;
- the weight of each (leaf, bin) does not depend on the scores: it is kept per tree, and a cut
  counts again only the leaf it splits;
- small data runs serial versions, because starting the threads costs more than the work.

Every sum adds the rows in increasing order, so the fitted model has the same bits whatever
the version, the size of the block or the number of threads.

Positions: a cut gives its left child the position of the leaf it splits and its right child
the next free one. ``order`` lists the positions by increasing node, which decides ties.

Kernels here do not call kernels of other modules (Numba's cache would not notice a change).
"""

import numpy as np
from numba import get_num_threads, njit, prange

ROWS = 2048  # rows per block: 16 bytes of (g, h) each, within L2 with the bins
COLUMNS = 8  # columns that share a block
SEARCH_PARALLEL_FROM = 150_000  # cells (rows x columns) below which the serial search is faster
REFIT_PARALLEL_FROM = 10_000  # rows, the same for the passes over the rows alone



@njit(cache=True, error_model="numpy", nogil=True)
def _logistic(m, y, w):
    """(g, h) of one row: the bits of ``logistic_grad_hess``, without its branch."""
    e = np.exp(-abs(m))
    p = (1.0 if m >= 0 else e) / (1.0 + e)
    return w * (p - y), w * max(p * (1.0 - p), 1e-16)


@njit(cache=True, error_model="numpy", nogil=True)
def _residual(margin, pos, value, y, w, gh, lo, hi):
    """(g, h) of rows lo..hi against the other trees: at the margin without this one."""
    for i in range(lo, hi):
        gh[i, 0], gh[i, 1] = _logistic(margin[i] - value[pos[i]], y[i], w[i])


@njit(cache=True, nogil=True)
def _accumulate(XT, gh, pos, B, j0, j1, hist):
    """hist[j - j0, pos * B + bin] += (g, h), reading the rows in blocks."""
    n, width = XT.shape[1], np.uint64(B)
    for lo in range(0, n, ROWS):
        hi = min(n, lo + ROWS)
        for j in range(j0, j1):
            col, out = XT[j], hist[j - j0]
            for i in range(lo, hi):
                c = np.uint64(pos[i]) * width + np.uint64(col[i])
                out[c, 0] += gh[i, 0]
                out[c, 1] += gh[i, 1]


@njit(cache=True, error_model="numpy", nogil=True)
def _scan(hist, weights, nb, lam, min_weight):
    """Best cut of one feature in one leaf: (gain, bin), or (0, -1)."""
    G = H = W = 0.0
    for b in range(nb):
        G += hist[b, 0]
        H += hist[b, 1]
        W += weights[b]
    parent = G * G / (H + lam)
    best, cut = 0.0, -1
    GL = HL = WL = 0.0
    for t in range(nb - 1):
        GL += hist[t, 0]
        HL += hist[t, 1]
        WL += weights[t]
        if min_weight > WL or min_weight > W - WL:
            continue
        GR, HR = G - GL, H - HL
        gain = GL * GL / (HL + lam) + GR * GR / (HR + lam) - parent
        if gain > best:
            best, cut = gain, t
    return best, cut


@njit(cache=True, nogil=True)
def _search_columns(XT, gh, pos, weights, nb, B, lam, min_weight, j0, j1, gains, cuts):
    leaves = len(gains)
    hist = np.zeros((j1 - j0, leaves * B, 2))
    _accumulate(XT, gh, pos, B, j0, j1, hist)
    for j in range(j0, j1):
        for k in range(leaves):
            gains[k, j], cuts[k, j] = _scan(hist[j - j0, k * B:(k + 1) * B], weights[k, j],
                                            nb[j], lam, min_weight)


@njit(cache=True, nogil=True)
def _pick(gains, cuts, order):
    """The best cut of the tree: ties go to the first leaf in ``order``, then feature."""
    best, at, feature = 0.0, -1, -1
    for q in range(len(order)):
        for j in range(gains.shape[1]):
            if gains[order[q], j] > best:
                best, at, feature = gains[order[q], j], q, j
    return best, at, feature, (cuts[order[at], feature] if at >= 0 else -1)


@njit(cache=True, nogil=True)
def _best_cut_serial(XT, nb, y, w, margin, gh, pos, value, weights, order, B, lam, min_weight):
    p, n = XT.shape
    _residual(margin, pos, value, y, w, gh, 0, n)
    gains = np.zeros((len(order), p))
    cuts = np.full((len(order), p), -1, dtype=np.int64)
    for j0 in range(0, p, COLUMNS):
        _search_columns(XT, gh, pos, weights, nb, B, lam, min_weight, j0, min(p, j0 + COLUMNS),
                        gains, cuts)
    return _pick(gains, cuts, order)


@njit(cache=True, parallel=True)
def _best_cut_parallel(XT, nb, y, w, margin, gh, pos, value, weights, order, B, lam, min_weight,
                       step):
    p, n = XT.shape
    for b in prange((n + ROWS - 1) // ROWS):
        _residual(margin, pos, value, y, w, gh, b * ROWS, min(n, (b + 1) * ROWS))
    gains = np.zeros((len(order), p))
    cuts = np.full((len(order), p), -1, dtype=np.int64)
    for q in prange((p + step - 1) // step):
        _search_columns(XT, gh, pos, weights, nb, B, lam, min_weight, q * step,
                        min(p, (q + 1) * step), gains, cuts)
    return _pick(gains, cuts, order)


def _columns_per_task(p):
    return min(COLUMNS, max(1, p // (2 * get_num_threads())))


def best_cut_of_tree(XT, nb, y, w, margin, gh, pos, value, weights, order, B, lam, min_weight):
    """(gain, index in ``order``, feature, bin) of the best cut of one tree; index -1 = none.

    ``gh`` (n, 2) is scratch space, reused so that no pass allocates memory per row."""
    args = (XT, nb, y, w, margin, gh, pos, value, weights, order, B, float(lam),
            float(min_weight))
    if XT.size < SEARCH_PARALLEL_FROM:
        return _best_cut_serial(*args)
    return _best_cut_parallel(*args, _columns_per_task(len(XT)))


@njit(cache=True, nogil=True)
def _fill_columns(XT, gh, pos, weights, order, B, j0, j1, out):
    hist = np.zeros((j1 - j0, len(order) * B, 2))
    _accumulate(XT, gh, pos, B, j0, j1, hist)
    for q in range(len(order)):
        first = order[q] * B
        for j in range(j0, j1):
            for b in range(B):
                out[q, j, b, 0] = hist[j - j0, first + b, 0]
                out[q, j, b, 1] = hist[j - j0, first + b, 1]
                out[q, j, b, 2] = weights[order[q], j, b]


@njit(cache=True, nogil=True)
def _histograms_serial(XT, y, w, margin, gh, pos, value, weights, order, B):
    p, n = XT.shape
    out = np.empty((len(order), p, B, 3))
    _residual(margin, pos, value, y, w, gh, 0, n)
    for j0 in range(0, p, COLUMNS):
        _fill_columns(XT, gh, pos, weights, order, B, j0, min(p, j0 + COLUMNS), out)
    return out


@njit(cache=True, parallel=True)
def _histograms_parallel(XT, y, w, margin, gh, pos, value, weights, order, B, step):
    p, n = XT.shape
    out = np.empty((len(order), p, B, 3))
    for b in prange((n + ROWS - 1) // ROWS):
        _residual(margin, pos, value, y, w, gh, b * ROWS, min(n, (b + 1) * ROWS))
    for q in prange((p + step - 1) // step):
        _fill_columns(XT, gh, pos, weights, order, B, q * step, min(p, (q + 1) * step), out)
    return out


def tree_histograms(XT, y, w, margin, gh, pos, value, weights, order, B):
    """(leaf in ``order``, feature, bin, 3) sums of (g, h, w), for the scan of categories."""
    args = (XT, y, w, margin, gh, pos, value, weights, order, B)
    if XT.size < SEARCH_PARALLEL_FROM:
        return _histograms_serial(*args)
    return _histograms_parallel(*args, _columns_per_task(len(XT)))


# ------------------------------------------------------------------ after a cut

@njit(cache=True, nogil=True)
def _count_columns(XT, w, rows, j0, j1, out):
    out[j0:j1] = 0.0
    for lo in range(0, len(rows), ROWS):
        hi = min(len(rows), lo + ROWS)
        for j in range(j0, j1):
            col, hist = XT[j], out[j]
            for q in range(lo, hi):
                hist[col[rows[q]]] += w[rows[q]]


@njit(cache=True, parallel=True)
def _count_parallel(XT, w, rows, step, out):
    p = len(XT)
    for q in prange((p + step - 1) // step):
        _count_columns(XT, w, rows, q * step, min(p, (q + 1) * step), out)


def count_weights(XT, w, rows, out):
    """out[j, bin] = weight of ``rows`` (in increasing order) per bin of each feature."""
    if len(rows) * len(XT) < SEARCH_PARALLEL_FROM:
        _count_columns(XT, w, rows, 0, len(XT), out)
    else:
        _count_parallel(XT, w, rows, _columns_per_task(len(XT)), out)


@njit(cache=True, nogil=True)
def split_rows(col, goes_left, pos, at, new):
    """Give position ``new`` to the rows at ``at`` that go right; the rows of each side."""
    n = 0
    for i in range(len(pos)):
        n += pos[i] == at
    rows_l, rows_r = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
    a = b = 0
    for i in range(len(pos)):
        if pos[i] == at:
            if goes_left[col[i]]:
                rows_l[a] = i
                a += 1
            else:
                pos[i] = new
                rows_r[b] = i
                b += 1
    return rows_l[:a], rows_r[:b]


@njit(cache=True, nogil=True)
def _gradients(margin, y, w, gh, lo, hi):
    for i in range(lo, hi):
        gh[i, 0], gh[i, 1] = _logistic(margin[i], y[i], w[i])


@njit(cache=True, nogil=True)
def _add_trees(margin, base, pos, value, lo, hi):
    """margin = base + (tree 0 + tree 1 + ...), in this order."""
    for i in range(lo, hi):
        margin[i] = value[0, pos[0, i]]
    for k in range(1, len(pos)):
        for i in range(lo, hi):
            margin[i] += value[k, pos[k, i]]
    for i in range(lo, hi):
        margin[i] += base


@njit(cache=True, nogil=True)
def _move(margin, pos, old, new, lo, hi):
    for i in range(lo, hi):
        margin[i] = margin[i] - old[pos[i]] + new[pos[i]]


@njit(cache=True, error_model="numpy", nogil=True)
def _step(gh, pos, value, lam, lr, cap):
    """One Newton step on the leaves of a tree; returns their previous values."""
    old = value.copy()
    G, H = np.zeros(len(value)), np.zeros(len(value))
    for i in range(len(pos)):
        G[pos[i]] += gh[i, 0]
        H[pos[i]] += gh[i, 1]
    for k in range(len(value)):
        if H[k] + lam > 0:  # with lam = 0, a leaf that no row reaches stays as it is
            value[k] += lr * min(max(-G[k] / (H[k] + lam), -cap), cap)
    return old


@njit(cache=True, nogil=True)
def _refit_serial(y, w, margin, gh, pos, value, first, base, lam, lr, cap, sweeps):
    n, trees = len(y), len(pos)
    _gradients(margin, y, w, gh, 0, n)
    old = _step(gh, pos[first], value[first], lam, lr, cap)
    if sweeps == 0:
        _move(margin, pos[first], old, value[first], 0, n)
        return
    _add_trees(margin, base, pos, value, 0, n)
    for _ in range(sweeps):
        for k in range(trees):
            _gradients(margin, y, w, gh, 0, n)
            old = _step(gh, pos[k], value[k], lam, lr, cap)
            _move(margin, pos[k], old, value[k], 0, n)


@njit(cache=True, parallel=True)
def _refit_parallel(y, w, margin, gh, pos, value, first, base, lam, lr, cap, sweeps):
    n, trees = len(y), len(pos)
    blocks = (n + ROWS - 1) // ROWS
    for b in prange(blocks):
        _gradients(margin, y, w, gh, b * ROWS, min(n, (b + 1) * ROWS))
    old = _step(gh, pos[first], value[first], lam, lr, cap)
    for b in prange(blocks):
        lo, hi = b * ROWS, min(n, (b + 1) * ROWS)
        if sweeps == 0:
            _move(margin, pos[first], old, value[first], lo, hi)
        else:
            _add_trees(margin, base, pos, value, lo, hi)
            _gradients(margin, y, w, gh, lo, hi)
    for s in range(sweeps * trees):
        k = s % trees
        last = s == sweeps * trees - 1
        old = _step(gh, pos[k], value[k], lam, lr, cap)
        for b in prange(blocks):
            lo, hi = b * ROWS, min(n, (b + 1) * ROWS)
            _move(margin, pos[k], old, value[k], lo, hi)
            if not last:
                _gradients(margin, y, w, gh, lo, hi)


def refit_after_cut(y, w, margin, gh, pos, value, first, base, lam, lr, cap, sweeps):
    """A Newton step on tree ``first``, then ``sweeps`` passes over all the trees, in place.

    ``pos`` (trees, n) and ``value`` (trees, positions) describe the sum. Every step starts
    from the current values, which keeps nearly collinear trees stable: G, H per leaf in
    increasing row; value += lr * clip(-G / (H + lam), -cap, cap)."""
    run = _refit_serial if len(y) < REFIT_PARALLEL_FROM else _refit_parallel
    run(y, w, margin, gh, pos, value, first, float(base), float(lam), float(lr), float(cap),
        int(sweeps))


@njit(cache=True, nogil=True)
def _shift(margin, pos, old, new, lo, hi):
    for i in range(lo, hi):  # not the order of ``_move``: the results are kept to the bit
        margin[i] = margin[i] + new[pos[i]] - old[pos[i]]


@njit(cache=True, nogil=True)
def _sweep_serial(y, w, margin, gh, pos, value, active, lam, cap):
    n = len(y)
    for k in active:
        _gradients(margin, y, w, gh, 0, n)
        old = _step(gh, pos[k], value[k], lam, 1.0, cap)
        _shift(margin, pos[k], old, value[k], 0, n)
    _gradients(margin, y, w, gh, 0, n)


@njit(cache=True, parallel=True)
def _sweep_parallel(y, w, margin, gh, pos, value, active, lam, cap):
    n = len(y)
    blocks = (n + ROWS - 1) // ROWS
    for b in prange(blocks):
        _gradients(margin, y, w, gh, b * ROWS, min(n, (b + 1) * ROWS))
    for k in active:
        old = _step(gh, pos[k], value[k], lam, 1.0, cap)
        for b in prange(blocks):
            lo, hi = b * ROWS, min(n, (b + 1) * ROWS)
            _shift(margin, pos[k], old, value[k], lo, hi)
            _gradients(margin, y, w, gh, lo, hi)


def sweep_leaves(y, w, margin, gh, pos, value, active, lam, cap=np.inf):
    """One Newton step (capped at ``cap``) on each tree of ``active``, in place; ``gh`` ends
    with the (g, h) of the final margin. ``pos`` and ``value`` may be numbered by node."""
    run = _sweep_serial if len(y) < REFIT_PARALLEL_FROM else _sweep_parallel
    run(y, w, margin, gh, pos, value, active, float(lam), float(cap))
