"""Metrics and run artifacts, computed from prediction rows only."""
import csv
import json
import pathlib

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)

from robot.common import CLASSES, FAMILIES, FOLDS, family_of

LABELS = list(range(len(CLASSES)))
PROB_COLUMNS = [f"p_{c}" for c in CLASSES]
PREDICTION_COLUMNS = ["fold", "assembly", "part_idx", "y_true", "y_pred", "true_label",
                      "pred_label", "converted", *PROB_COLUMNS]


def metrics(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=LABELS,
                                   zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def fold_metrics(rows):
    """Per-fold rows, then pooled, then mean and std over folds."""
    out = []
    for fold in sorted({r["fold"] for r in rows}):
        sub = [r for r in rows if r["fold"] == fold]
        out.append({"fold": fold, **metrics([r["y_true"] for r in sub], [r["y_pred"] for r in sub])})
    pooled = {"fold": "pooled", **metrics([r["y_true"] for r in rows], [r["y_pred"] for r in rows])}
    keys = ("balanced_accuracy", "macro_f1", "accuracy")
    mean = {"fold": "mean_over_folds", "n": len(out), **{k: float(np.mean([o[k] for o in out])) for k in keys}}
    std = {"fold": "std_over_folds", "n": len(out), **{k: float(np.std([o[k] for o in out], ddof=1)) for k in keys}}
    return out + [pooled, mean, std]


def confusion(rows):
    return confusion_matrix([r["y_true"] for r in rows], [r["y_pred"] for r in rows], labels=LABELS)


def classwise(rows):
    y_true = [r["y_true"] for r in rows]
    y_pred = [r["y_pred"] for r in rows]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    predicted = np.bincount(y_pred, minlength=len(CLASSES))
    return [{"class": c, "support": int(support[i]), "n_predicted": int(predicted[i]),
             "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, c in enumerate(CLASSES)]


def write_csv(path, rows, columns=None):
    columns = columns or list(rows[0])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_predictions(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("fold", "part_idx", "y_true", "y_pred", "converted"):
            row[key] = int(row[key])
        for key in PROB_COLUMNS:
            row[key] = float(row[key])
    return rows


def split_description(inner=None):
    return {
        "folds_test_assemblies": {str(k): v for k, v in FOLDS.items()},
        "families": FAMILIES,
        "family_of_each_assembly": {a: family_of(a) for names in FOLDS.values() for a in names},
        "inner_validation": inner or "none: fixed epoch budget, model of the last epoch",
    }


def write_artifacts(run_dir, rows, run_config):
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["fold"], r["assembly"], r["part_idx"]))
    write_csv(run_dir / "predictions.csv", rows, PREDICTION_COLUMNS)
    write_csv(run_dir / "fold_metrics.csv", fold_metrics(rows))
    matrix = confusion(rows)
    with open(run_dir / "confusion_pooled.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *CLASSES])
        for name, line in zip(CLASSES, matrix):
            writer.writerow([name, *line.tolist()])
    write_csv(run_dir / "classwise_metrics.csv", classwise(rows))
    for name, content in (("split.json", split_description()), ("classes.json", CLASSES),
                          ("run_config.json", run_config)):
        with open(run_dir / name, "w") as f:
            json.dump(content, f, indent=2)
    return fold_metrics(rows)


def write_curves(run_dir, histories, title="", show_mean=True):
    """cv_training_history.csv and training_curves.png as in Robot_Classifier.

    histories: {fold: [per-epoch rows]}. Thin lines per fold, thick the mean over
    the folds that have a history. 'Held-out' is the test fold, observed only.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    run_dir = pathlib.Path(run_dir)
    frame = pd.DataFrame([{"fold": fold, **row} for fold, rows in sorted(histories.items())
                          for row in rows])
    frame.to_csv(run_dir / "cv_training_history.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if not show_mean:
        # Folds sampled at different epochs: one labelled line pair per fold, no mean.
        for fold, fold_frame in frame.groupby("fold"):
            for axis, key in ((axes[0], "loss"), (axes[1], "bal_acc")):
                line, = axis.plot(fold_frame["epoch"], fold_frame[f"val_{key}"], lw=2, marker=".",
                                  label=f"fold {fold} held-out")
                axis.plot(fold_frame["epoch"], fold_frame[f"train_{key}"], lw=1, ls="--",
                          color=line.get_color(), label=f"fold {fold} train")
        axes[0].set_title("Loss")
        axes[1].set_title("Balanced accuracy")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.legend(fontsize=8)
            axis.grid(alpha=0.3)
        fig.suptitle(f"{title} (held-out = test fold, monitoring only)")
        fig.tight_layout()
        fig.savefig(run_dir / "training_curves.png", dpi=130)
        plt.close(fig)
        return
    for _, fold_frame in frame.groupby("fold"):
        axes[0].plot(fold_frame["epoch"], fold_frame["train_loss"], color="steelblue", alpha=0.25, lw=1)
        axes[0].plot(fold_frame["epoch"], fold_frame["val_loss"], color="tomato", alpha=0.25, lw=1)
        axes[1].plot(fold_frame["epoch"], fold_frame["train_bal_acc"], color="steelblue", alpha=0.25, lw=1)
        axes[1].plot(fold_frame["epoch"], fold_frame["val_bal_acc"], color="tomato", alpha=0.25, lw=1)
    mean = frame.groupby("epoch").mean(numeric_only=True).reset_index()
    axes[0].plot(mean["epoch"], mean["train_loss"], color="steelblue", lw=2.5, label="Train (mean)")
    axes[0].plot(mean["epoch"], mean["val_loss"], color="tomato", lw=2.5, label="Held-out (mean)")
    axes[0].set_title("Loss")
    axes[1].plot(mean["epoch"], mean["train_bal_acc"], color="steelblue", lw=2.5, label="Train (mean)")
    axes[1].plot(mean["epoch"], mean["val_bal_acc"], color="tomato", lw=2.5, label="Held-out (mean)")
    axes[1].set_title("Balanced accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.3)
    fig.suptitle(f"{title}: CV training curves (thin = per fold, thick = mean over "
                 f"{frame['fold'].nunique()} folds; held-out = test fold, monitoring only)")
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=130)
    plt.close(fig)
