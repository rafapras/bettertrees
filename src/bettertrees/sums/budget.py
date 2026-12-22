"""One estimator per cut budget, no tuning: the fixed rule of the benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any, Literal

from sklearn.utils.validation import check_is_fitted

from .._typing import SelfT
from .smalltrees import InterleavedTreeClassifier

CategoricalSpec = Literal["auto"] | Sequence[int | str] | None


class BudgetClassifier(InterleavedTreeClassifier):
    """The Interleaved Tree Model for a budget of ``max_splits`` cuts, without tuning.

    A fixed rule sets everything but the budget b (binary classification). It is the
    rule of the benchmark (56 datasets of 10 thousand to 2.2 million rows), where it was
    evaluated from 4 to 64 cuts:

    - up to 8 cuts: ``InterleavedTreeClassifier(max_splits=b, max_delta_step=4.0)``, full
      Newton steps capped at 4 logits (without the cap, a nearly pure leaf of
      rare-class data can diverge);
    - above 8 cuts: ``InterleavedTreeClassifier(max_splits=b, learning_rate=0.3)``.

    Both use ``lam = 2b`` (the ``InterleavedTreeClassifier`` default). It is an
    ``InterleavedTreeClassifier`` whose other settings follow from the budget, so it has all
    its interpretation and editing methods (``explain``, ``rules``, ``to_sql``, ``prune``, ...).

    Parameters
    ----------
    max_splits : int >= 1, default=16
        The cut budget: the model has at most ``max_splits`` cuts (internal nodes, one per
        split operation). A (feature, threshold) pair may repeat, so the number of distinct
        pairs is at most the budget.
    categorical_features : "auto", sequence of int/str, or None, default="auto"
        As in ``InterleavedTreeClassifier``; ``"auto"`` finds the text and ``category``
        columns, ``None`` treats every column as a number.

    Attributes
    ----------
    max_delta_step, learning_rate
        What the rule chose for this budget.
    model_ : BudgetClassifier
        The fitted estimator itself (it was a separate object up to 0.3.0).

    The others are those of ``InterleavedTreeClassifier``.

    See Also
    --------
    InterleavedTreeClassifier : the model, with every setting exposed.

    Examples
    --------
    >>> from sklearn.datasets import load_breast_cancer
    >>> from bettertrees import BudgetClassifier
    >>> X, y = load_breast_cancer(return_X_y=True)
    >>> model = BudgetClassifier(max_splits=8).fit(X, y)
    >>> model.max_delta_step, model.learning_rate
    (4.0, 1.0)
    >>> BudgetClassifier(max_splits=16).learning_rate
    0.3
    """

    # settings of the model that the rule keeps fixed; the constructor takes only the budget
    max_trees = None
    lam = "auto"
    min_weight = 20.0
    max_bins = 32
    backfit_sweeps = 1

    def __init__(self, max_splits: int = 16, *,
                 categorical_features: CategoricalSpec = "auto") -> None:
        self.max_splits = max_splits
        self.categorical_features = categorical_features

    @property
    def max_delta_step(self) -> float | None:  # type: ignore[override]
        """The cap of the rule: 4 logits up to 8 cuts, none above."""
        return 4.0 if self.max_splits <= 8 else None

    @property
    def learning_rate(self) -> float:  # type: ignore[override]
        """The step of the rule: full up to 8 cuts, 0.3 above."""
        return 1.0 if self.max_splits <= 8 else 0.3

    @property
    def model_(self: SelfT) -> SelfT:
        check_is_fitted(self, "trees_")
        return self

    def _check_params(self):
        b = self.max_splits
        if isinstance(b, bool) or not isinstance(b, Integral) or b < 1:
            raise ValueError("max_splits must be an integer >= 1.")

    def __setstate__(self, state: dict[str, Any]) -> None:
        state = dict(state)
        inner = state.pop("model_", None)  # saved by 0.3.0, when the model was a separate object
        if inner is not None:
            state = {**{k: v for k, v in inner.__dict__.items()
                        if k.endswith("_") or k.startswith("_")}, **state}
        super().__setstate__(state)
