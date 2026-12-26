"""The Interleaved Tree Model that looks for categorical columns by itself."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Literal

from .smalltrees import InterleavedTreeClassifier


class CategoricalInterleavedTreeClassifier(InterleavedTreeClassifier):
    """``InterleavedTreeClassifier`` with ``categorical_features="auto"`` by default.

    The same model, with the same parameters and methods; only that default differs. In new
    code, prefer ``InterleavedTreeClassifier(categorical_features="auto")``.
    """

    def __init__(self, *, max_splits: int = 16, max_trees: int | None = None,
                 lam: float | Literal["auto"] = "auto", min_weight: float = 20.0,
                 max_bins: int = 32, backfit_sweeps: int = 1, learning_rate: float = 1.0,
                 max_delta_step: float | None = None,
                 categorical_features: Literal["auto"] | Sequence[int | str] | None = "auto",
                 cat_smooth: float = 10.0, max_categories: int = 253,
                 min_cat_weight: float = 10.0, cat_dof_penalty: float | Literal["auto"] = "auto",
                 max_subset_size: int | None = None, min_cat_coverage: float = 0.5) -> None:
        super().__init__(
            max_splits=max_splits, max_trees=max_trees, lam=lam, min_weight=min_weight,
            max_bins=max_bins, backfit_sweeps=backfit_sweeps, learning_rate=learning_rate,
            max_delta_step=max_delta_step, categorical_features=categorical_features,
            cat_smooth=cat_smooth, max_categories=max_categories, min_cat_weight=min_cat_weight,
            cat_dof_penalty=cat_dof_penalty, max_subset_size=max_subset_size,
            min_cat_coverage=min_cat_coverage)


def __getattr__(name):
    if name == "CategoricalFIGSClassifier":
        warnings.warn("CategoricalFIGSClassifier will be removed in 0.5; use "
                      'InterleavedTreeClassifier(categorical_features="auto").',
                      FutureWarning, stacklevel=2)
        return CategoricalInterleavedTreeClassifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
