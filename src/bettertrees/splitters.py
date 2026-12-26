"""The split objectives and which engine and stopping rule each one accepts.

Resolution happens once per ``fit``. What an objective does in a node (when the
node is searched, how a cut is scored and ordered) is compiled, in
``kernels.grow_tree_kernel``: adding an objective takes a scan kernel, a branch
there and an entry here, without silently changing the production Gini.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SplitObjectiveSpec:
    """Metadata of an objective accepted by the builder."""

    name: str
    supports_admissible_bound: bool
    experimental: bool


# Precision is experimental: it maximizes the best child precision minus the
# parent's, with minimum support. It does not maximize true positives or
# coverage and tends toward extreme cuts (like PRIM's peeling).
_OBJECTIVES = {spec.name: spec for spec in (
    SplitObjectiveSpec("gini", supports_admissible_bound=True, experimental=False),
    SplitObjectiveSpec("precision", supports_admissible_bound=False, experimental=True))}


def resolve_splitter_spec(splitter, objective="gini", search_stopping="bound"):
    """Validate the engine + objective + stopping combination once per fit."""
    if splitter not in ("hist", "exact"):
        raise ValueError("splitter must be 'hist' or 'exact'.")
    if not isinstance(objective, str) or objective not in _OBJECTIVES:
        available = ", ".join(sorted(_OBJECTIVES))
        raise ValueError(f"objective must be one of: {available}.")
    spec = _OBJECTIVES[objective]
    if search_stopping not in ("off", "bound"):
        raise ValueError("search_stopping must be 'off' or 'bound'.")
    if search_stopping == "bound" and not spec.supports_admissible_bound:
        raise ValueError(f"objective={objective!r} has no admissible bound.")
    return spec
