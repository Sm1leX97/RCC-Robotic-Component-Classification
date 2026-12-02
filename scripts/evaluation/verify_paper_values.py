"""Recompute every value of results/runs.csv (Tables 2 and 3 of the paper) from the stored predictions.

For the graph networks the balanced accuracy and the macro-F1 are computed on the pooled
held out predictions of the five folds per seed, then mean and standard deviation (ddof = 1)
over the seeds 84, 85 and 86. UV-Net uses the predictions after epoch 150 (one seed),
Brep2Shape the predictions of each seed folder. The settings in results/runs.csv are
compared with run_config.json of every seed.
Needs numpy, pandas and scikit-learn only. Usage: python scripts/evaluation/verify_paper_values.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
CFG = ("hidden_dim", "n_layers", "heads", "weight_decay", "learning_rate", "dropout", "label_smoothing",
       "use_class_weights", "use_focal")


def score(d):
    return balanced_accuracy_score(d.y_true, d.y_pred), f1_score(d.y_true, d.y_pred, average="macro")


def fmt(s):
    b, f = zip(*s)
    pm = lambda x: f"{np.mean(x):.3f}" + (f" ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else "")
    return pm(b), pm(f)


def scores(r):
    d = ROOT / r.run_dirs
    if "/paper/" in r.run_dirs:
        return [score(pd.read_csv(ROOT / f"results/paper/{r.run}_s{s}/held_out_predictions.csv")) for s in (84, 85, 86)]
    if "/uvnet/" in r.run_dirs:
        x = pd.read_csv(d / "predictions_aggregated.csv"); return [score(x[x.epoch == 150])]
    return [score(pd.read_csv(p)) for p in sorted(d.glob("Seed*/predictions.csv"))]


def main():
    runs = pd.read_csv(ROOT / "results/runs.csv", dtype=str, keep_default_na=False)
    bad, n_cfg = [], 0
    for r in runs.itertuples():
        new, old = fmt(scores(r)), (r.bal_acc, r.macro_f1)
        if new != old: bad.append(f"Table {r.paper_table} | {r.paper_row}: {old} -> {new}")
        if "/paper/" not in r.run_dirs: continue
        for s in (84, 85, 86):
            p = ROOT / f"results/paper/{r.run}_s{s}"; c = json.loads((p / "run_config.json").read_text()); n_cfg += 1
            h = pd.read_csv(p / "cv_training_history.csv", usecols=["lr"])
            got = {k: str(c[k]) for k in CFG}
            got.update(model="modular" if c.get("split_model") else "flat", sched="constant" if h.lr.nunique() == 1 else "StepLR")
            same = lambda a, b: a == b or (re.fullmatch(r"[\d.e-]+", a) and re.fullmatch(r"[\d.e-]+", b) and float(a) == float(b))
            bad += [f"{r.run}_s{s}: {k}={v}, runs.csv {getattr(r, k)}" for k, v in got.items() if not same(v, getattr(r, k))]
    print(f"{len(runs)} rows of runs.csv, {n_cfg} run settings checked, {len(bad)} differences")
    print("\n".join(bad)); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
