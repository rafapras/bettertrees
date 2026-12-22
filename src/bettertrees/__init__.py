"""Small, readable sums of trees for binary classification, under a budget of cuts.

- ``BudgetClassifier(max_splits=b)``: the recommended start, no tuning: the Interleaved
  Tree Model with the fixed rule of the benchmark for a budget of b cuts. It finds the
  categorical columns of a DataFrame by itself.
- ``InterleavedTreeClassifier`` (the Interleaved Tree Model, ITM): a logit sum of small
  trees; each step adds the best cut of any tree (or a new root) by Newton gain and
  re-fits all leaves. Growth from FIGS (Tan et al., 2022), re-fit from RGF.
  ``FIGSClassifier`` is an alias (the same class under its older name).
  ``categorical_features="auto"`` finds columns of categories and text: subset splits,
  missing kept apart from unseen categories, near-unique text read in order.
  ``CategoricalInterleavedTreeClassifier`` is the same model with that default.
- ``FastDecisionTreeClassifier`` / ``FastDecisionTreeClassifierCV``: a single tree
  (exact and histogram engines), with leaf count and shrinkage chosen by CV.
- ``SumOfOptimalTrees``: a logit sum of a few Newton-optimal trees (depth 1-3).
- ``CompactTreeBooster``: shrunken boosting of optimal trees counted in distinct
  cuts (identical trees merged).
- ``AdditiveTreeBooster``: a long sum of optimal depth-1/2 trees with early stopping.
- ``LightGBMRefitClassifier`` / ``from_lightgbm``: a LightGBM model imported as an
  editable sum, with its leaves refitted jointly.
- ``rashomon_set(model, X, y, X_val, y_val)``: other models of the same size that predict
  about as well, and which features and decisions depend on the choice (``RashomonSet``).
- ``as_tree_sum(model, X)``: LightGBM, XGBoost, CatBoost and scikit-learn tree models
  read as a bettertrees sum (same score), so all the views below apply to them.

The sums (binary classification) expose ``rules()``, ``explain()``, ``to_dict()``,
``to_sql()``, ``predict_contributions()``, ``plot_shapes()``, ``plot_contributions()``,
the scorecard views ``segments()``, ``profiles()``, ``plot_profiles()``,
``plot_trees()``, ``plot_growth()`` and the editing API; the single tree is multiclass
and has ``export_text()``.
``bettertrees.experimental`` has no API stability guarantee; ``bettertrees.lab`` holds
research code with negative or inconclusive results (no API, no stability, not public).
"""

from .autotune import FastDecisionTreeClassifierCV
from .estimator import FastDecisionTreeClassifier
from .sums import (
    AdditiveTreeBooster,
    BudgetClassifier,
    CategoricalInterleavedTreeClassifier,
    CompactTreeBooster,
    FIGSClassifier,
    InterleavedTreeClassifier,
    LightGBMRefitClassifier,
    RashomonSet,
    SumOfOptimalTrees,
    as_tree_sum,
    from_lightgbm,
    rashomon_set,
)

__version__ = "0.3.0"

__all__ = [
    "AdditiveTreeBooster",
    "BudgetClassifier",
    "CategoricalInterleavedTreeClassifier",
    "CompactTreeBooster",
    "FIGSClassifier",
    "FastDecisionTreeClassifier",
    "FastDecisionTreeClassifierCV",
    "InterleavedTreeClassifier",
    "LightGBMRefitClassifier",
    "RashomonSet",
    "SumOfOptimalTrees",
    "__version__",
    "as_tree_sum",
    "from_lightgbm",
    "rashomon_set",
]


# moved to bettertrees.lab; still importable from here, resolved on first use (kept for
# the benchmark)
_MOVED = {"BaggedFIGSClassifier": "robust", "RashomonFIGSClassifier": "robust",
          "fit_multilevel_tree": "multilevel"}


def __getattr__(name):
    if name in _MOVED:
        from importlib import import_module

        return getattr(import_module(f".lab.{_MOVED[name]}", __name__), name)
    if name == "CategoricalFIGSClassifier":  # deprecated: warns
        from .sums import categorical

        return categorical.CategoricalFIGSClassifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
