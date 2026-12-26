"""Fit the ITM again on the ten large public datasets of docs/BENCHMARKS.md and compare its
AUC with the recorded one.

    python tools/reproduce_benchmark.py                      # all ten, about 340 MB from OpenML
    python tools/reproduce_benchmark.py cdc_diabetes         # one or more by name
    python tools/reproduce_benchmark.py --cuts 32            # 4, 8, 16 or 32
    python tools/reproduce_benchmark.py --parquet-dir DIR    # read DIR/<openml id>.pq instead

Needs pandas and pyarrow. The rivals are not fitted: their recorded
scores are printed next to the ITM's. The exit code is 1 when an AUC differs from the record
by more than 1e-6.
"""

import argparse
import io
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from bettertrees import BudgetClassifier

API = "https://www.openml.org/api/v1/json/data/{}"
RECORD = Path(__file__).resolve().parents[1] / "docs" / "benchmark_large.csv"


def load(openml_id, target, ignored, parquet_dir):
    if parquet_dir:
        frame = pd.read_parquet(Path(parquet_dir) / f"{openml_id}.pq")
    else:
        with urlopen(API.format(openml_id), timeout=60) as reply:
            url = json.load(reply)["data_set_description"]["parquet_url"]
        with urlopen(url.replace("http://", "https://"), timeout=600) as reply:
            frame = pd.read_parquet(io.BytesIO(reply.read()))
    y = pd.factorize(frame.pop(target).astype(str), sort=True)[0]
    frame = frame.drop(columns=[c for c in ignored if c in frame])
    columns = []
    for name in frame:
        column = frame[name]
        if not pd.api.types.is_numeric_dtype(column):  # text becomes its alphabetical position
            codes = pd.Categorical(column.astype(object)).codes.astype(float)
            column = pd.Series(np.where(codes < 0, np.nan, codes))
        columns.append(column.astype(float).to_numpy())
    return np.column_stack(columns).astype(np.float32), y


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--cuts", type=int, default=16, choices=(4, 8, 16, 32))
    parser.add_argument("--parquet-dir")
    args = parser.parse_args()
    record = pd.read_csv(RECORD, keep_default_na=False, na_values=[""])
    unknown = set(args.datasets) - set(record.dataset)
    if unknown:
        known = sorted(set(record.dataset))
        parser.error(f"unknown dataset {sorted(unknown)}; choose from {known}")
    if args.datasets:
        record = record[record.dataset.isin(args.datasets)]
    worst = 0.0
    for name, rows in record.groupby("dataset", sort=False):
        first = rows.iloc[0]
        ignored = first.ignored.split("|") if isinstance(first.ignored, str) else []
        X, y = load(int(first.openml_id), first.target, ignored, args.parquet_dir)
        folds = StratifiedKFold(10, shuffle=True, random_state=0).split(np.zeros(len(y)), y)
        train, test = list(folds)[5]
        model = BudgetClassifier(max_splits=args.cuts).fit(X[train], y[train])
        p = model.predict_proba(X[test])[:, 1]
        auc, pr_auc = roc_auc_score(y[test], p), average_precision_score(y[test], p)
        known = rows[rows.cuts == args.cuts].set_index("model")
        gap = abs(auc - known.auc["ITM"])
        worst = max(worst, gap)
        rivals = ", ".join(f"{m} {a:.4f}" for m, a in known.auc.items() if m != "ITM")
        print(f"{name} ({len(y):,} rows), {args.cuts} cuts: AUC {auc:.6f}, recorded "
              f"{known.auc['ITM']:.6f} ({'same' if gap <= 1e-6 else 'DIFFERENT'}); "
              f"PR-AUC {pr_auc:.4f}. Recorded rivals: {rivals}", flush=True)
    return int(worst > 1e-6)


if __name__ == "__main__":
    sys.exit(main())
