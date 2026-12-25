"""Audit the original XGBoost pipeline without writing model files or order records."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import (DATA_DIR, FEATURE_COLUMNS, aggregate_order_items, build_features,
                       create_snapshot, make_model)


def read_inputs(directory):
    orders = pd.read_csv(directory / "olist_orders_dataset.csv", parse_dates=[
        "order_purchase_timestamp", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ])
    customers = pd.read_csv(directory / "olist_customers_dataset.csv")
    items = aggregate_order_items(pd.read_csv(directory / "olist_order_items_dataset.csv"))
    windows = {
        "train": ("2017-01-01", "2017-11-01", "2018-01-01"),
        "validation": ("2018-01-01", "2018-04-01", "2018-07-01"),
        "test": ("2018-07-01", "2018-09-01", "2019-01-01"),
    }
    tables = {}
    seen = set()
    for name, window in windows.items():
        frame = build_features(create_snapshot(orders, *window), customers, items)
        if seen.intersection(frame.order_id) or frame.late_delivery.nunique() != 2:
            raise ValueError(f"Check periods and labels for {name}")
        seen.update(frame.order_id)
        tables[name] = (frame[FEATURE_COLUMNS], frame.late_delivery)
        print(name, "rows", len(frame), "late", int(frame.late_delivery.sum()))
    return tables


def run(tables, threads):
    X, y = tables["train"]
    model = make_model()
    if threads is not None:
        model.set_params(classifier__n_jobs=threads)
    model.fit(X, y)
    predictions = {}
    for name in ("validation", "test"):
        features, labels = tables[name]
        p = model.predict_proba(features)[:, 1]
        predictions[name] = p
        print(name, f"ROC-AUC {roc_auc_score(labels, p):.6f}",
              f"AP {average_precision_score(labels, p):.6f}",
              f"Brier {brier_score_loss(labels, p):.6f}",
              "score digest", hashlib.sha256(p.astype("<f8").tobytes()).hexdigest())
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--compare-threads", action="store_true",
                        help="Also test one XGBoost worker, changing only n_jobs.")
    args = parser.parse_args()
    print(platform.system(), platform.machine(), platform.python_version())
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost"):
        print(package, version(package))
    tables = read_inputs(args.data_dir)
    print("Default pipeline, fit 1")
    reference = run(tables, None)
    print("Default pipeline, fit 2")
    repeat = run(tables, None)
    if not all(np.array_equal(reference[k], repeat[k]) for k in reference):
        raise SystemExit("Different scores across default fits in this environment.")
    print("Both default fits gave identical score vectors.")
    if args.compare_threads:
        print("Sensitivity check, one worker")
        single = run(tables, 1)
        for key in reference:
            print(key, "identical to default", np.array_equal(reference[key], single[key]))


if __name__ == "__main__":
    main()

