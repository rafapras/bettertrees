# Changelog

## 0.4.1 (2026-12-28)

Bug fixes for monotonic projection, `refit_leaves`, `cut_alternatives` and `rashomon_set`; no
change to the ITM's fitted models.

- Fixed monotonic projection in sums (`enforce_monotone` and `refit_leaves(..., monotone=...)`):
  the pairwise pooling used to double-count weights across chains of three or more leaves, giving
  a distorted step instead of the weighted L2 isotonic projection. Replaced with weighted Dykstra
  projection, which preserves the weighted mean exactly on 1D chains and multi-feature trees.
- Fixed monotonic projection in `FastDecisionTreeClassifier(monotonic_cst=...)`: replaced the
  upward-only topological pass (`max`) with mass-weighted L2 isotonic projection so monotone leaf
  probabilities stay calibrated instead of being biased upward.
- Fixed `rashomon_set` with `monotone`: check monotonicity on the refitted original and on every
  move before accepting it into the set, and handle empty `records` in `removals` without raising
  `ValueError`. Also guard `_delta` against a zero reference log-loss, prevent empty categorical
  moves, and raise a clear `ImportError` when `pandas` is missing.
- `refit_leaves` (and `rashomon_set` moves) now respect `max_delta_step` on models that set it
  (such as `BudgetClassifier(max_splits <= 8)` on rare-class data).
- `cut_alternatives` now accepts held-out `X_val, y_val` (and `sample_weight_val`) to score
  alternatives out of sample after refitting on `(X, y)`, and respects the model's `min_weight`
  by default instead of `0.0`.
- `FastDecisionTreeClassifier(reuse_parent_histograms=True)` now emits a `FutureWarning` (it is a
  no-op since 0.4.0).
- Documentation: clarified in `docs/BENCHMARKS.md` that `tools/reproduce_benchmark.py` encodes
  text columns as alphabetic codes and does not include `LGBM_full`; aligned the author name in
  the `README.md` citation block.

## 0.4.0 (2026-12-26)

The ITM predicts exactly as in 0.3.0 and fits 2 to 3 times faster; `rashomon_set` is new; exports of
models with categorical columns were wrong in 0.3.0 and are fixed.

- New `rashomon_set(model, X, y, X_val, y_val)`: other models of at most the same size whose
  held-out log-loss (or AUC) is within `epsilon` of the reference, found by growing it again
  without each feature and by changing one cut at a time. Accepts forbidden features
  (`exclude`) and monotone constraints. The `RashomonSet` it returns is a sequence of fitted
  models with `summary`, `removals`, `importance`, `decisions`, `diff`, `without` and
  `evaluate`.
- Fixed, in models with categorical columns (`CategoricalInterleavedTreeClassifier`, chosen by
  `BudgetClassifier` when a DataFrame has text columns). These methods read the categorical cuts
  as numeric ones: with text columns most of them raised an error, but **with integer category
  codes they returned wrong results without warning**:
  - `refit_leaves`, `prune(..., X)`, `cut_alternatives` and `rashomon_mcr`;
  - `segments`, `profiles`, `plot_profiles`, `plot_trees` and `plot_shapes`;
  - `to_dict`, `get_trees` and `to_shap_model`, which exported a wrong cut. **Export again any
    JSON or SHAP model with categorical columns made by 0.3.0** (`explain`, `rules`, `to_sql` and
    the predictions were right).
- `to_dict` writes schema 2 when a column is categorical or ordered text; numeric models keep
  schema 1. `tools/predict_export.py` runs both. See `docs/export.md`.
- `to_shap_input(X)`: the numeric matrix to give SHAP together with `to_shap_model()`.
- `set_cut`, `split_leaf` and `add_stump` accept a set of categories, or a text threshold in
  columns of ordered text, whose rules now show the text instead of its position.
- `to_sql` quotes column names that are reserved words (`when`, `order`, `group`, ...); the query
  was a syntax error.
- `InterleavedTreeClassifier` and `CategoricalInterleavedTreeClassifier` refuse a negative
  `max_splits` or `max_trees`, a NaN or negative `lam`, and invalid `min_weight`, `learning_rate`,
  `backfit_sweeps` and `max_delta_step`. They used to fit a model without cuts, or a meaningless
  one, in silence.
- `CategoricalInterleavedTreeClassifier` raises `NotFittedError` when used before `fit`.
- `to_sql` of a model imported from LightGBM, CatBoost or scikit-learn writes its cuts in float64,
  the precision of that model; they were rounded to float32.
- `set_cut`, `split_leaf` and `add_stump` read `-inf` as the cut that separates missing values, which
  is how `cut_alternatives` and `get_trees` write it; they used the first numeric cut instead.
  A branch that such an edit leaves without possible rows reads "x > 3 and x is missing".
- One Interleaved Tree Model instead of three classes; predictions and exports did not change:
  - `InterleavedTreeClassifier` takes `categorical_features` (default `None`: every column is a
    number, as before) and the `cat_*` settings. `CategoricalInterleavedTreeClassifier` is the
    same model with `"auto"` as the default.
  - `BudgetClassifier` is an `InterleavedTreeClassifier` instead of a wrapper, so editors and type
    checkers see all its methods. `model_` still works and is now the estimator itself: the type of
    `model_` changed. Models pickled by 0.3.0 load and predict the same.
- Faster, with the same models to the last bit, on an 8-core laptop:
  - `BudgetClassifier` and `InterleavedTreeClassifier` fit 2 to 3 times faster (1M x 31, 16 cuts:
    5.8 s to 1.7 s; 2k x 10, 8 cuts: 4.9 ms to 1.9 ms). The search reads the rows in blocks that
    fit the cache, keeps the leaf weights that a cut does not change, and runs without threads on
    small data;
  - finding the bin edges is compiled, for every estimator that bins (15 to 20 times faster on
    200k x 30), and so is applying them (6 times faster on one thread);
  - `rashomon_set` tries 2.6 times more models per second; `refit_leaves` is compiled.
- `FastDecisionTreeClassifier` and `FastDecisionTreeClassifierCV` fit faster (one thread, on a
  busy laptop): 200k x 30 without a leaf limit, 4.0 s to 0.83 s with the histogram engine and
  7.2 s to 2.2 s with the exact one; with 16 leaves, 0.48 s to 0.31 s and 1.4 s to 0.69 s. The CV
  class on 20k x 20: 1.6 s to 0.28 s. The tree grows in compiled code, a large node gets its
  histograms by subtraction, the exact engine sorts each column once, and applying the bin edges
  (every estimator that bins) is 2.5 times faster with the same bins.
  - **Some trees change, only where cuts tie.** Two cuts whose gains are equal up to rounding may be
    decided the other way, with either engine and any weights, and a cut that gains nothing may
    appear or disappear. Below such a cut the tree, and so its predictions, can differ. This is
    rare in small trees and common in trees grown without a leaf limit, whose small nodes tie
    often. The held-out loss does not move on average.
  - The first fit after installing takes longer, since there is more to compile (about 15 s for
    the histogram engine instead of 8 s). The exact engine uses more memory: 8 bytes per value
    of `X` while it fits.
  - The scan no longer stops early with `gain_tolerance=0`, where that never changed the tree, and
    `reuse_parent_histograms` has no effect any more. With a positive `gain_tolerance` the tree
    no longer depends on `n_jobs`.
  - `fit_stats_` no longer has `search_seconds`, `partition_seconds` and
    `histogram_reuse_terminal_saves`; the candidate counters count only the cuts really scored.
- The single tree accepts weights of any magnitude; it raised `ZeroDivisionError` with the
  histogram engine when their squares were zero (around 1e-162).
- Documentation: the README says how much AUC the budget costs against a LightGBM without a size
  limit; its column of 64 cuts was corrected (one dataset with too few events is out), and so were
  two win counts in `docs/BENCHMARKS.md`. `tools/reproduce_benchmark.py` fits the ITM again on ten
  public datasets and compares with the recorded AUC. New notebook `06_near_equivalent_models`.
- `lam=0` works in `InterleavedTreeClassifier`, `refit_leaves` and `cut_alternatives`, with any
  `min_weight` and with categorical columns; it raised `ZeroDivisionError`. A model fitted with
  `lam=0` is also refitted with 0 by default, not 1.
- With a categorical or ordered-text column, `InterleavedTreeClassifier` now treats the rest of the
  data as it does without one:
  - Rows with zero weight no longer reach the bins, the kept categories or the missing-value flags.
    Models fitted with such rows can change.
  - An infinite value, or one outside the float32 range, in a numeric column is refused in `fit` and
    in prediction, even in a row with zero weight; it was accepted.
  - Weights whose sum exceeds the float64 range are refused; every prediction was NaN.
- Deprecated, to be removed in 0.5: the name `CategoricalFIGSClassifier`, and
  `AdditiveTreeBooster.scorecard()` (use `rules()`).
- The tests were rewritten around what a user can observe; see `tests/README.md`.

## 0.3.0 (2026-11-26)

- Faster `InterleavedTreeClassifier` (`FIGSClassifier`) via a fused L1-resident
  column-major Numba kernel (`best_leaf_cuts_T`) and single-pass logistic gradient
  computation in `node_hist_margin` (bit-for-bit identical predictions; fits 1.00M × 31
  rows in ~5.3 s and 1.66M × 11 rows in ~4.4 s on 4 cores at 16 cuts).
- Native categorical support via `CategoricalInterleavedTreeClassifier` (alias
  `CategoricalFIGSClassifier`), automatically dispatched by
  `BudgetClassifier(max_splits=b, categorical_features="auto")` on DataFrames with
  categorical or string columns (purely numeric inputs remain bit-for-bit identical):
  - Fisher-optimal Newton ratio ordering with rare-in-leaf pooling (`min_cat_weight`)
    and Rissanen MDL subset complexity regularization (`cat_dof_penalty`).
  - Separate `missing (NaN)` vs `other / unseen` category codes so unseen test-time
    categories route to the majority side of each split instead of inheriting missing risk.
  - Automatic `min_cat_coverage` guardrail so near-unique strings or ISO-8601 timestamps
    keep chronological order via leak-free `searchsorted` binning (and exact SQL string
    comparisons) instead of collapsing into `other`.
  - Optional `max_subset_size` cap for strictly bounded, readable categorical rules.
- `to_sql()` improvements: `null_safe=True` by default (unseen test-time NULLs route left
  like Python `NaN`), customizable `score_col` / `proba_col`, zero-tree edge-case support,
  and full categorical `IN (...)` / `NOT IN (...)` + timestamp SQL export.
- `FastDecisionTreeClassifier` and `FastDecisionTreeClassifierCV`: sklearn `allow_nan`
  tag, `predict_log_proba`, `get_depth`, `get_n_leaves`, and `feature_importances_` on the
  CV wrapper, plus English error messages in `_data.py`.
- `RashomonFIGSClassifier` (in `bettertrees.lab`): leaf-order-invariant structural
  deduplication via `_forest_key`.
- New experimental families in `bettertrees.experimental` (`HingeFIGSClassifier`,
  `CausalFIGS`, `BudgetRegressor`, `FIGSRegressor`, `SumOfOptimalTreesRegressor`,
  `rashomon_mcr`) and research prototypes in `bettertrees.lab` (`LookaheadFIGSClassifier`,
  `CompactTreeBoosterV2`, `L2FIGSClassifier`, `SparseTreeSumClassifier`,
  `ResidualRatioFIGSClassifier`).
- New example notebook `05_categorical_and_sql` and stacked 38-dataset benchmark report
  in `docs/BENCHMARKS.md`.

## 0.2.0 (2026-10-15)

- `as_tree_sum(model, X)`: one entry point that reads LightGBM, XGBoost, CatBoost and
  scikit-learn tree models (`HistGradientBoostingClassifier`, `GradientBoostingClassifier`,
  `DecisionTreeClassifier`) as a bettertrees sum with the same raw score (tested for
  equality), so the whole interpretation API applies to them. Cuts that send missing
  values right are refused when the feature has missing values in `X`; categorical
  splits are refused.
- Scorecard views on every sum: `segments(X)` (the data marked tree by tree: the rule of
  each leaf and its points), `profiles(X)` (best, modal, median and worst client, observed
  or the feasible extremes found by branch and bound, plus any clients chosen with
  `rows=`), `plot_profiles(X)`, `plot_trees()` and `plot_growth()` (the order of the cuts:
  the ITM records it while growing as `growth_`; boosters grow one tree after another).
  `plot_trees(x)` writes the client's value next to every cut on its path. Every plot
  starts from the base, adds one leaf per tree in the same units and says in a legend line
  what each mark means. Points in the credit convention (`offset`, `pdo`) or raw logit;
  `bad` chooses the class the score counts against and `bad_label` names it in the plots
  (e.g. "default").
- New example notebook `04_scorecard_views`.

## 0.1.0 (2026-10-08)

First public release. Tested on Python 3.10 and 3.14 (numpy 2.2 to 2.5, scikit-learn 1.7 to 1.9,
numba 0.68); declared for Python 3.10 to 3.14.

- `BudgetClassifier(max_splits=b)`: the Interleaved Tree Model with a fixed rule per cut
  budget, no tuning (evaluated from 4 to 64 cuts; applied unvalidated above).
- `InterleavedTreeClassifier`, the Interleaved Tree Model (ITM): a logit sum of small trees
  grown together under a budget of cuts (internal nodes), with Newton leaves and a refit of every
  leaf after each cut. `FIGSClassifier` is an alias.
- Other sums: `SumOfOptimalTrees` (optimal depth-1 to depth-3 trees), `CompactTreeBooster`,
  `AdditiveTreeBooster`, and `LightGBMRefitClassifier` / `from_lightgbm` (a LightGBM model
  as an editable sum).
- Single trees: `FastDecisionTreeClassifier` and `FastDecisionTreeClassifierCV` (leaf count
  and hierarchical shrinkage chosen by cross-validation).
- Reading a sum: `explain`, `rules`, `to_dict`, `to_sql`, `get_trees`, `export_text`,
  `predict_contributions`, `plot_contributions`, `plot_shapes`, `to_shap_model`.
- Editing a sum: `prune`, `set_cut`, `split_leaf`, `add_stump`, `drop_tree`,
  `merge_duplicates`, `set_leaf_value`, `refit_leaves` (partial refit, monotone
  constraints), `monotone_violations`, `cut_alternatives`.
- `bettertrees.experimental` (no API guarantee): `ObliqueFIGSClassifier`,
  `PrecisionTreeClassifier`.
- `bettertrees.lab`: research code with negative or inconclusive results, kept so the
  benchmark can be reproduced; not part of the public API.
- Duplicate-tree merging preserves leaf paths after manual edits. LightGBM imports
  retain float64 input precision and reject unsupported missing-value semantics
  and models exceeding the internal bin capacity.
- JSON exports include exact numeric bins and trees with a standalone evaluator;
  rounded rules remain available for reading.
- Zero-weight rows are excluded before binning and cross-validation; conversion
  overflow and invalid cut budgets are rejected explicitly.
- Public type hints for the high-level API, the `py.typed` marker, a `budget.pyi` stub for
  the delegating `BudgetClassifier`, and a downstream `mypy` check in CI; no new runtime
  dependencies.
