"""Summarize runs over seeds and compare two cells fold by fold.

    python -m robot.aggregate runs/full_ft runs/linear_probe

Each argument is a cell directory containing seed*/ run directories. Writes
summary.json / summary.md next to the cells and prints the tables.
"""
import json
import pathlib
import sys

import numpy as np

from robot.evaluate import fold_metrics, read_predictions

KEYS = ("balanced_accuracy", "macro_f1", "accuracy")


def load_cell(cell_dir):
    runs = {}
    for run_dir in sorted(pathlib.Path(cell_dir).glob("seed*")):
        if (run_dir / "predictions.csv").exists():
            lines = fold_metrics(read_predictions(run_dir / "predictions.csv"))
            runs[run_dir.name] = {str(line["fold"]): line for line in lines}
            with (run_dir / "run_config.json").open() as f:
                runs[run_dir.name]["config"] = json.load(f)
    return runs


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def summarize(runs):
    seeds = sorted(runs)
    folds = sorted(k for k in runs[seeds[0]] if k.isdigit())
    summary = {"seeds": seeds, "n_seeds": len(seeds),
               "parameters": runs[seeds[0]]["config"]["parameters"],
               "units_not_fed": len(runs[seeds[0]]["config"]["units_not_fed"])}
    for key in KEYS:
        mean, std = mean_std([runs[s]["pooled"][key] for s in seeds])
        summary[f"pooled_{key}"] = {"mean_over_seeds": mean, "std_over_seeds": std,
                                    "per_seed": [runs[s]["pooled"][key] for s in seeds]}
        fold_means = [np.mean([runs[s][f][key] for f in folds]) for s in seeds]
        fold_stds = [np.std([runs[s][f][key] for f in folds], ddof=1) for s in seeds]
        summary[f"fold_mean_{key}"] = {"mean_over_seeds": float(np.mean(fold_means)),
                                       "std_over_folds_mean_over_seeds": float(np.mean(fold_stds))}
        summary[f"per_fold_{key}"] = {f: mean_std([runs[s][f][key] for s in seeds])[0] for f in folds}
    return summary


def paired(runs_a, runs_b, key="balanced_accuracy"):
    """Difference a - b per fold (seed-averaged), with standard error and fold tally."""
    seeds = sorted(set(runs_a) & set(runs_b))
    folds = sorted(k for k in runs_a[seeds[0]] if k.isdigit())
    diffs = np.array([np.mean([runs_a[s][f][key] - runs_b[s][f][key] for s in seeds]) for f in folds])
    return {"metric": key, "seeds": seeds, "per_fold_difference": dict(zip(folds, diffs.tolist())),
            "mean_difference": float(diffs.mean()),
            "standard_error": float(diffs.std(ddof=1) / np.sqrt(len(diffs))),
            "folds_won_lost_tied": [int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())]}


def main():
    cells = {pathlib.Path(p).name: load_cell(p) for p in sys.argv[1:]}
    cells = {name: runs for name, runs in cells.items() if runs}
    result = {"cells": {name: summarize(runs) for name, runs in cells.items()}, "paired": {}}
    names = list(cells)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            result["paired"][f"{a} - {b}"] = [paired(cells[a], cells[b], key) for key in KEYS[:2]]

    lines = ["| cell | seeds | parameters (trainable) | pooled bal acc | pooled macro-F1 | pooled acc | "
             "fold-mean bal acc (std over folds) |", "|---|---|---|---|---|---|---|"]
    for name, s in result["cells"].items():
        lines.append(
            f"| {name} | {s['n_seeds']} | {s['parameters']['total']:,} ({s['parameters']['trainable']:,}) "
            f"| {s['pooled_balanced_accuracy']['mean_over_seeds']:.3f} ± {s['pooled_balanced_accuracy']['std_over_seeds']:.3f} "
            f"| {s['pooled_macro_f1']['mean_over_seeds']:.3f} ± {s['pooled_macro_f1']['std_over_seeds']:.3f} "
            f"| {s['pooled_accuracy']['mean_over_seeds']:.3f} ± {s['pooled_accuracy']['std_over_seeds']:.3f} "
            f"| {s['fold_mean_balanced_accuracy']['mean_over_seeds']:.3f} "
            f"({s['fold_mean_balanced_accuracy']['std_over_folds_mean_over_seeds']:.3f}) |")
    lines += ["", "| cell | " + " | ".join(f"fold {f}" for f in range(5)) + " |", "|---|" + "---|" * 5]
    for name, s in result["cells"].items():
        lines.append(f"| {name} bal acc | " + " | ".join(
            f"{v:.3f}" for v in s["per_fold_balanced_accuracy"].values()) + " |")
    for name, comparisons in result["paired"].items():
        for c in comparisons:
            won, lost, tied = c["folds_won_lost_tied"]
            lines.append(f"\npaired {name}, {c['metric']}: {c['mean_difference']:+.3f} "
                         f"± {c['standard_error']:.3f} (SE over 5 folds), folds {won}/{lost}/{tied} won/lost/tied")
    text = "\n".join(lines)
    print(text)
    out = pathlib.Path(sys.argv[1]).parent
    (out / "summary.md").write_text(text + "\n")
    with (out / "summary.json").open("w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
