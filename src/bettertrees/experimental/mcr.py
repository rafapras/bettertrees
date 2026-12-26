"""RashomonMCR: constructive Model Class Reliance via Node-Swap & Drop-and-Regrow."""

import copy

import numpy as np
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from ..sums._common import as_weights, grad_hess, log_loss_margin
from ..sums.rashomon import _ITM, feature_importance_shares, regrow_without


def _trees_of(model):
    if hasattr(model, "_explain_trees"):
        return model._explain_trees()
    return getattr(model, "trees_", [])


def _active_features(model):
    out = set()
    for tree in _trees_of(model):
        for f, lft in zip(tree.feature, tree.left):
            if lft != -1:
                out.add(int(f))
    return out


def _mask_feature(X, j):
    """``X`` with column ``j`` constant, so that no cut on it is possible."""
    if hasattr(X, "copy") and hasattr(X, "iloc"):
        Xm = X.copy()
        Xm.isetitem(j, 0.0)
        return Xm
    Xm = np.array(X, copy=True)
    Xm[:, j] = 0.0
    return Xm


def _node_swap_without_feature(model, j, X_tr, y_tr, w_tr):
    """Copy ``model``, replace every split on feature ``j`` with the best substitute
    cut among ``f != j`` on the rows reaching that node, and refit all leaves."""
    base_est = model.model_ if hasattr(model, "model_") else model
    if not hasattr(base_est, "bin_edges_") or not hasattr(base_est, "_refit_binned"):
        return None
    from ..sums.edit import _reachable

    cand = copy.deepcopy(model)
    inner = cand.model_ if hasattr(cand, "model_") else cand
    Xb = inner._binned_input(X_tr)
    target = (np.asarray(y_tr) == inner.classes_[1]).astype(np.float64)
    lam = float(getattr(inner, "lam_", None) or 1.0)
    min_w = float(getattr(inner, "min_weight", 1.0))

    kept_trees = []
    for t_idx, tree in enumerate(inner.trees_):
        others = inner.base_margin_ + sum(
            (
                u.value[inner._node_ids(u, Xb)]
                for m_idx, u in enumerate(inner.trees_)
                if m_idx != t_idx
            ),
            np.zeros(len(Xb), dtype=np.float64),
        )
        drop_whole_tree = False
        for node in range(len(tree.feature)):
            if tree.left[node] == -1 or int(tree.feature[node]) != j:
                continue
            rows = inner._rows_at(tree, node, Xb)
            f_best = None
            if rows.sum() >= 2:
                g, h = grad_hess(target[rows], others[rows], w_tr[rows])
                gains, cuts = inner._best_cuts(Xb[rows], g, h, w_tr[rows], lam, min_w)
                gains[j] = -1.0
                f_best = int(np.argmax(gains))
                if not gains[f_best] > 0:
                    f_best = None
            if f_best is not None:
                inner._set_node_cut(t_idx, node, f_best, cuts[f_best])
            elif node == 0:
                drop_whole_tree = True
                break
            else:
                tree.left[node] = tree.right[node] = -1
                tree.feature[node] = tree.threshold[node] = -1
        if not drop_whole_tree:
            clean = _reachable(tree)
            if clean.n_splits > 0:
                kept_trees.append(clean)

    inner.trees_ = kept_trees
    inner._refit_binned(Xb, target, w_tr, lam, sweeps=4)
    if j in _active_features(cand):
        return None
    return cand


def _regrow_without_feature(model, j, X_tr, y_tr, w_tr):
    """``model`` fitted again with column ``j`` out of reach."""
    inner = model.model_ if hasattr(model, "model_") else model
    if type(inner) not in _ITM:
        return clone(model).fit(_mask_feature(X_tr, j), y_tr, sample_weight=w_tr)
    # on the bins of the model: the result still reads the original columns
    Xb, target, w = inner._binned_data(X_tr, y_tr, w_tr)
    keep = w > 0
    new = regrow_without(inner, {j}, Xb[keep], target[keep], w[keep])
    if inner is model:
        return new
    out = copy.copy(model)
    out.model_ = new
    return out


def rashomon_mcr(
    model,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    *,
    epsilon=0.01,
    sample_weight_train=None,
    sample_weight_val=None,
):
    """Constructive Model Class Reliance for a fitted bettertrees sum."""
    check_is_fitted(model)
    n_tr = len(X_train)
    w_tr = as_weights(sample_weight_train, n_tr)
    if X_val is None:
        X_va, y_va, w_va = X_train, y_train, w_tr
    else:
        X_va = X_val
        y_va = y_val
        w_va = as_weights(sample_weight_val, len(X_va))

    target_va = (np.asarray(y_va) == model.classes_[1]).astype(np.float64)
    base_loss = float(log_loss_margin(target_va, model.decision_function(X_va), w_va))
    threshold_loss = base_loss * (1.0 + float(epsilon))

    p = int(model.n_features_in_)
    names = (
        list(model.feature_names_in_)
        if hasattr(model, "feature_names_in_") and model.feature_names_in_ is not None
        else [f"x{j}" for j in range(p)]
    )
    active_set = _active_features(model)
    base_shares = feature_importance_shares(model, X_va)

    alt_losses = {}
    best_alts = {}
    rashomon_models = [model]

    for j in sorted(active_set):
        cands = []
        # 1. Node-swap candidate
        swap_m = _node_swap_without_feature(model, j, X_train, y_train, w_tr)
        if swap_m is not None:
            loss_swap = float(log_loss_margin(target_va, swap_m.decision_function(X_va), w_va))
            cands.append((loss_swap, swap_m))

        # 2. Drop-and-regrow candidate (column j out of reach)
        regrow_m = _regrow_without_feature(model, j, X_train, y_train, w_tr)
        if j not in _active_features(regrow_m):
            loss_regrow = float(log_loss_margin(target_va, regrow_m.decision_function(X_va), w_va))
            cands.append((loss_regrow, regrow_m))

        best_loss, best_m = min(cands, key=lambda pair: pair[0])
        alt_losses[j] = best_loss
        if best_loss <= threshold_loss:
            best_alts[j] = best_m
            rashomon_models.append(best_m)

    share_matrix = np.vstack([feature_importance_shares(m, X_va) for m in rashomon_models])
    mcr_min_vec = share_matrix.min(axis=0)
    mcr_max_vec = share_matrix.max(axis=0)

    features_info = {}
    alternatives = {}
    for j, fname in enumerate(names):
        is_active = j in active_set
        base_imp = float(base_shares[j])
        if not is_active:
            features_info[fname] = dict(
                index=j,
                active=False,
                base_importance=0.0,
                mcr_min=0.0,
                mcr_max=float(mcr_max_vec[j]),
                alt_loss=base_loss,
                relative_loss_gap=0.0,
                indispensable=False,
            )
            continue
        a_loss = alt_losses[j]
        in_rashomon = j in best_alts
        if in_rashomon:
            alternatives[fname] = best_alts[j]
        features_info[fname] = dict(
            index=j,
            active=True,
            base_importance=base_imp,
            mcr_min=0.0 if in_rashomon else float(mcr_min_vec[j]),
            mcr_max=float(mcr_max_vec[j]),
            alt_loss=a_loss,
            relative_loss_gap=float((a_loss - base_loss) / max(base_loss, 1e-12)),
            indispensable=not in_rashomon,
        )

    return dict(
        base_loss=base_loss,
        epsilon=float(epsilon),
        features=features_info,
        alternatives=alternatives,
    )
