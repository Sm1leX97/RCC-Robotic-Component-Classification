"""Plot learning curves from whatever is available, also for incomplete runs.

    python -m robot.plot_curves RUN_DIR [RUN_DIR ...]          # fold<f>_log.json files
    python -m robot.plot_curves --notebook_text output.txt --out DIR

From run directories, every fold<f>_log.json with per-epoch monitoring is used
(complete folds of a crashed session included). From the Kaggle notebook text,
the 10-minute progress lines are parsed ("[x h] seed s fold f GPU g: epoch ...");
these are samples of every ~4th epoch. Writes cv_training_history.csv and
training_curves.png per seed (same layout as robot/evaluate.write_curves).
"""
import argparse
import json
import pathlib
import re

from robot.evaluate import write_curves

LINE = re.compile(
    r"seed (?P<seed>\d+) fold (?P<fold>\d+) GPU \d+: epoch\s+(?P<epoch>\d+)/\d+ "
    r"loss (?P<train_loss>\S+) train_bal_acc (?P<train_bal_acc>\S+) "
    r"val_loss (?P<val_loss>\S+) val_bal_acc (?P<val_bal_acc>\S+)")


def from_run_dir(run_dir):
    histories = {}
    for path in sorted(pathlib.Path(run_dir).glob("fold*_log.json")):
        epochs = json.loads(path.read_text())["epochs"]
        if epochs and "val_bal_acc" in epochs[0]:
            histories[int(path.stem[4:].split("_")[0])] = epochs
    return histories


def from_notebook_text(text):
    per_seed = {}
    for match in LINE.finditer(text):
        row = {k: float(v) for k, v in match.groupdict().items() if k not in ("seed", "fold")}
        row["epoch"] = int(row["epoch"])
        fold_rows = per_seed.setdefault(int(match["seed"]), {}).setdefault(int(match["fold"]), {})
        fold_rows[row["epoch"]] = row  # the same epoch can be reported twice
    return {seed: {fold: [rows[e] for e in sorted(rows)] for fold, rows in folds.items()}
            for seed, folds in per_seed.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", type=pathlib.Path)
    parser.add_argument("--notebook_text", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, help="output directory for --notebook_text")
    parser.add_argument("--min_points", type=int, default=10,
                        help="skip folds with fewer sampled epochs in --notebook_text")
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        histories = from_run_dir(run_dir)
        if not histories:
            print(f"{run_dir}: no fold log with per-epoch monitoring")
            continue
        write_curves(run_dir, histories, title=f"{run_dir.parent.name} {run_dir.name}")
        print(f"{run_dir}: curves for folds {sorted(histories)}")

    if args.notebook_text:
        for seed, histories in from_notebook_text(args.notebook_text.read_text()).items():
            skipped = {f: len(h) for f, h in histories.items() if len(h) < args.min_points}
            histories = {f: h for f, h in histories.items() if f not in skipped}
            if skipped:
                print(f"seed {seed}: skipping folds with too few samples {skipped}")
            if not histories:
                continue
            out = args.out / f"seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            write_curves(out, histories, title=f"Full FT seed {seed}, every ~4th epoch from notebook output",
                         show_mean=False)
            print(f"seed {seed}: folds {sorted(histories)}, "
                  f"epochs {[len(h) for h in histories.values()]} -> {out}")


if __name__ == "__main__":
    main()
