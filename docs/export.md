# Executing an exported model

`model.to_dict()` produces a JSON-ready model with exact bins and tree arrays: schema 1
for numeric data, schema 2 when a column is categorical or text. Save it with `json.dump(model.to_dict(), stream, allow_nan=False)`.
The `rules` strings are rounded for people to read; never parse them for prediction.

The independent evaluator [`tools/predict_export.py`](../tools/predict_export.py)
uses only the Python standard library, without bettertrees or NumPy:

```bash
python tools/predict_export.py model.json rows.json
```

`rows.json` is a list of numeric rows, in the column order used at training time.
Use JSON `null` for missing values. The result includes probability columns and
their corresponding `classes` labels. You can also import its `decision_function`
and `predict_proba` functions into an application.

The schema records:

- `schema_version: 1`, `link: "logit"`, `base_margin` and the two `classes`;
- `n_features`, optional `feature_names`, and `input_dtype`;
- full-precision `bin_edges` per feature, and optional `nan_fill` preprocessing;
- per-tree `feature`, `threshold_bin`, `children_left`, `children_right`, `value`
  arrays, plus the human-readable `rules`.

Convert inputs to `input_dtype` **before** locating their bins. Native sums use
float32; imported LightGBM models use float64. If `nan_fill` is present, replace
missing values first. Otherwise missing values have bin 0. A finite value has bin
`1 + bisect_left(bin_edges[feature], value)`, so equality goes to the lower bin.
Reject infinities and conversion overflow. At an internal node, choose the left
child when the feature's bin is at most `threshold_bin`; otherwise choose the
right child. A leaf has `children_left == -1`. Add its value to the base, once per
tree, then apply `p = (1 + tanh(margin / 2)) / 2`.

## Schema 2: categorical and text columns

Models with a categorical column, or a column of ordered text (near-unique strings such as
timestamps), use `schema_version: 2`. Numeric columns work as above. It adds:

- `feature_kinds`: `"numeric"`, `"categorical"` or `"text"` per feature;
- `categories`: per categorical feature, the categories known to the model (`null` otherwise);
- `bin_edges` of a text feature: strings. A value has bin `1 + bisect_left(edges, value)`,
  comparing text by code point;
- per tree, `left_categories`: `null`, or for a categorical cut
  `{"categories": [...], "missing": bool, "other": bool}`. A known category goes left when it is
  in the list, a missing value when `missing` is true, and any category outside `categories` when
  `other` is true. `threshold_bin` is `null` at these nodes.

Rows take the raw values of these columns. Categories that are not numbers, text or booleans
(dates, for example) are written as text, so convert them in the rows too.

## Arrays and SHAP

`get_trees()` provides real numeric thresholds and an `input_dtype` entry per tree.
Consumers must cast inputs accordingly. `to_shap_model()` passes this convention
to SHAP; use interventional mode with background data as its docstring describes.
With categorical or text columns, give SHAP `to_shap_input(X)` instead of `X`, for the background
and for the rows to explain.

The schema is versioned separately from the package. An evaluator should reject
unknown schema versions instead of guessing. Treat model exports as trusted
artifacts from your training process.
