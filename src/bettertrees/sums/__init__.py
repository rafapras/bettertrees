"""Interpretable sums of small trees fitted in logit space.

- ``SumOfOptimalTrees``: a few Newton-optimal trees (depth 1-3) with backfitting.
- ``InterleavedTreeClassifier`` (Interleaved Tree Model; ``FIGSClassifier`` is the same
  class): growth as in FIGS (Tan et al., 2022), full leaf re-fit as in RGF.
  With ``categorical_features`` it also cuts columns of categories and text.
- ``CategoricalInterleavedTreeClassifier``: the same model, looking for those columns by
  default.
- ``AdditiveTreeBooster``: a long sum of optimal depth-1/2 trees with early stopping.
- ``rashomon_set``: other models of the same size that predict about as well.
- ``BudgetClassifier``: the no-tuning choice for a cut budget (the ITM).
"""

from .additive import AdditiveTreeBooster
from .budget import BudgetClassifier
from .categorical import CategoricalInterleavedTreeClassifier
from .compact import CompactTreeBooster
from .convert import as_tree_sum
from .imported import LightGBMRefitClassifier, TreeSum, from_lightgbm
from .rashomon import RashomonSet, rashomon_set
from .screen import screen_features
from .smalltrees import (
    FIGSClassifier,
    InterleavedTreeClassifier,
    SmallTree,
    SumOfOptimalTrees,
)

__all__ = [
    "AdditiveTreeBooster",
    "BudgetClassifier",
    "CategoricalInterleavedTreeClassifier",
    "CompactTreeBooster",
    "FIGSClassifier",
    "InterleavedTreeClassifier",
    "LightGBMRefitClassifier",
    "RashomonSet",
    "SmallTree",
    "SumOfOptimalTrees",
    "TreeSum",
    "as_tree_sum",
    "from_lightgbm",
    "rashomon_set",
    "screen_features",
]


# kept importable for the benchmark, resolved on first use: BoostedOptimalTrees is internal
# (not public), the other two moved to bettertrees.lab.robust
_MOVED = {"BoostedOptimalTrees": "smalltrees", "CategoricalFIGSClassifier": "categorical",
          "BaggedFIGSClassifier": "..lab.robust",
          "RashomonFIGSClassifier": "..lab.robust"}


def __getattr__(name):
    if name in _MOVED:
        from importlib import import_module

        mod = _MOVED[name]
        return getattr(import_module(mod if mod.startswith(".") else "." + mod, __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
