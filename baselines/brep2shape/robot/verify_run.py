"""Recompute a run's metrics from predictions.csv and compare with the stored files.

    python -m robot.verify_run runs/full_ft/seed0 [more run dirs ...]

Checks that every evaluation unit occurs exactly once, that the row count
equals the sum of the fold sizes, that folds, labels and probabilities are
consistent, and that fold_metrics.csv, confusion_pooled.csv and
classwise_metrics.csv equal what predictions.csv implies.
"""
import csv
import json
import pathlib
import sys

import numpy as np

from robot.common import CLASSES, EXPECTED_FOLD_SIZES, EXPECTED_UNITS, reference_units
from robot.evaluate import PROB_COLUMNS, classwise, confusion, fold_metrics, read_predictions

TOLERANCE = 1e-9


def verify(run_dir):
    run_dir = pathlib.Path(run_dir)
    problems = []
    rows = read_predictions(run_dir / "predictions.csv")
    reference = {(u["assembly"], u["part_idx"]): u for u in reference_units()}

    keys = [(r["assembly"], r["part_idx"]) for r in rows]
    if len(keys) != len(set(keys)):
        problems.append(f"{len(keys) - len(set(keys))} duplicated units")
    if set(keys) != set(reference):
        problems.append(f"units missing: {len(set(reference) - set(keys))}, "
                        f"unknown: {len(set(keys) - set(reference))}")
    if len(rows) != EXPECTED_UNITS or len(rows) != sum(EXPECTED_FOLD_SIZES.values()):
        problems.append(f"{len(rows)} rows, expected {EXPECTED_UNITS}")
    for fold, expected in EXPECTED_FOLD_SIZES.items():
        n = sum(r["fold"] == fold for r in rows)
        if n != expected:
            problems.append(f"fold {fold}: {n} rows, expected {expected}")

    with open(run_dir / "classes.json") as f:
        if json.load(f) != CLASSES:
            problems.append("classes.json differs from the protocol order")
    for row in rows:
        unit = reference.get((row["assembly"], row["part_idx"]))
        if unit is None:
            continue
        if row["fold"] != unit["fold"]:
            problems.append(f"{row['assembly']}/{row['part_idx']}: wrong fold")
        if CLASSES[row["y_true"]] != unit["label"] or row["true_label"] != unit["label"]:
            problems.append(f"{row['assembly']}/{row['part_idx']}: y_true differs from the labels")
        if row["pred_label"] != CLASSES[row["y_pred"]]:
            problems.append(f"{row['assembly']}/{row['part_idx']}: pred_label != y_pred")
        probs = np.array([row[c] for c in PROB_COLUMNS])
        if abs(probs.sum() - 1) > 1e-4 or probs.min() < 0:
            problems.append(f"{row['assembly']}/{row['part_idx']}: probabilities do not sum to 1")
        elif row["converted"] and probs[row["y_pred"]] < probs.max() - 1e-6:
            problems.append(f"{row['assembly']}/{row['part_idx']}: y_pred is not the argmax")
    problems = problems[:20]

    with open(run_dir / "fold_metrics.csv", newline="") as f:
        stored = {r["fold"]: r for r in csv.DictReader(f)}
    for line in fold_metrics(rows):
        saved = stored.get(str(line["fold"]))
        if saved is None:
            problems.append(f"fold_metrics.csv lacks row {line['fold']}")
            continue
        for key in ("n", "balanced_accuracy", "macro_f1", "accuracy"):
            if abs(float(saved[key]) - line[key]) > TOLERANCE:
                problems.append(f"fold_metrics {line['fold']}/{key}: stored {saved[key]}, "
                                f"recomputed {line[key]}")

    with open(run_dir / "confusion_pooled.csv", newline="") as f:
        table = list(csv.reader(f))
    stored_matrix = np.array([[int(v) for v in line[1:]] for line in table[1:]])
    if table[0][1:] != CLASSES or [line[0] for line in table[1:]] != CLASSES:
        problems.append("confusion_pooled.csv: class names differ")
    if not np.array_equal(stored_matrix, confusion(rows)):
        problems.append("confusion_pooled.csv differs from predictions.csv")

    with open(run_dir / "classwise_metrics.csv", newline="") as f:
        stored_classes = list(csv.DictReader(f))
    for saved, line in zip(stored_classes, classwise(rows)):
        for key in ("support", "n_predicted", "precision", "recall", "f1"):
            if saved["class"] != line["class"] or abs(float(saved[key]) - line[key]) > TOLERANCE:
                problems.append(f"classwise_metrics {line['class']}/{key} differs")

    pooled = next(m for m in fold_metrics(rows) if m["fold"] == "pooled")
    unconverted = sum(not r["converted"] for r in rows)
    print(f"{run_dir}: n={len(rows)} unconverted={unconverted} "
          f"bal_acc={pooled['balanced_accuracy']:.4f} macro_f1={pooled['macro_f1']:.4f} "
          f"acc={pooled['accuracy']:.4f} -> {'OK' if not problems else 'FAILED'}")
    for problem in problems:
        print("   -", problem)
    return not problems


if __name__ == "__main__":
    results = [verify(path) for path in sys.argv[1:]]
    sys.exit(0 if results and all(results) else 1)
