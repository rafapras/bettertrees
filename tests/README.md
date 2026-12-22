# How this suite is meant to grow

The tests describe what a user of the package can observe. They are the contract that lets the
inside change: a faster kernel, a merged module or a renamed helper should not touch this folder.

1. **Only public names.** Import from `bettertrees`; no `_private` names, call counts, compiled
   signatures or timings. If something can only be checked from the inside, no user can notice it.
2. **An outside judge.** The expected answer comes from code that shares nothing with ours:
   SQLite, `tools/predict_export.py`, SHAP, scikit-learn's tree, brute force on small data, or
   arithmetic done by hand. Never from a second copy of the implementation.
3. **One contract, every model.** `support.assert_outputs_agree` says that predictions,
   contributions, rules, segments, SQL and JSON are one model. A new estimator is one line in
   `support.SUMS`; a new way of reading a model is one block in that function. Neither needs a
   new file.
4. **A bug becomes a case, not a test.** Add the data that shows it to the test that states the
   broken promise. Write a new test only for a new promise.
5. **Research code is not promised.** `experimental` gets one check of the idea behind each
   model; `lab` only has to run. A model earns the full contract when it becomes public.

| File | The promise |
| --- | --- |
| `test_outputs.py` | every way of reading a model agrees, also after edits |
| `test_learning.py` | best cuts, budget, signal, weights |
| `test_single_tree.py` | the single tree, against scikit-learn |
| `test_categorical.py` | what is particular to categories and text |
| `test_editing.py` | edits, refits and monotone constraints |
| `test_views.py` | points, profiles and plots |
| `test_importing.py` | models of other libraries |
| `test_rashomon.py` | `rashomon_set` |
| `test_contracts.py` | scikit-learn's checks, refused input, imports used elsewhere |
| `test_research.py` | `experimental` and `lab` |
