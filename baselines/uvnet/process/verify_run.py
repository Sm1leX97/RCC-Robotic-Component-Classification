"""
Verification for a run directory produced by process.run_artifacts (Teil C of the
spec). Pure standard library. Proves the reported numbers follow from the stored
per-example predictions, and catches silent data-loader bugs (e.g. a dropped last
test batch shows up as a prediction count that does not add up).

Usage:
    python -m process.verify_run results/<tag>              # whole run
    python -m process.verify_run results/<tag> --fold 2     # one fold
"""
import argparse
import csv
import json
import pathlib
import sys

from process.run_artifacts import confusion, summary_metrics

TOL = 1e-9


def _read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _close(a, b):
    if a == "" or a is None:
        return b in ("", None)
    return abs(float(a) - float(b)) <= TOL


def _check(cond, msg, errors):
    if not cond:
        errors.append(msg)
    return cond


def verify_predictions(rows, class_names, errors, scope, check_argmax=True):
    """Structural checks on a predictions table (one variant). check_argmax: the
    stored probs' argmax must equal y_pred — true for the RAW variant (pred =
    argmax softmax), but NOT for AGGREGATED (pred = majority vote, probs = mean
    softmax, so the two can legitimately diverge)."""
    idx = {c: i for i, c in enumerate(class_names)}
    pcols = [f"p_{c}" for c in class_names]
    by_epoch = {}
    for r in rows:
        by_epoch.setdefault(r["epoch"], []).append(r)
    for ep, ers in by_epoch.items():
        ids = [r["unit_id"] for r in ers]
        _check(len(ids) == len(set(ids)),
               f"[{scope} ep{ep}] duplicate unit_id", errors)
        for r in ers:
            ps = [float(r[c]) for c in pcols]
            _check(abs(sum(ps) - 1.0) <= 1e-5,
                   f"[{scope} ep{ep}] prob row sum != 1 for {r['unit_id']}", errors)
            if check_argmax:
                amax = max(range(len(ps)), key=lambda i: ps[i])
                _check(amax == idx[r["pred_label"]],
                       f"[{scope} ep{ep}] argmax(prob) != y_pred for {r['unit_id']}", errors)
            _check(idx[r["true_label"]] == int(r["y_true"]) and idx[r["pred_label"]] == int(r["y_pred"]),
                   f"[{scope} ep{ep}] label/index mismatch for {r['unit_id']}", errors)
    return by_epoch


def verify_run(run_path, only_fold=None):
    run_path = pathlib.Path(run_path)
    errors = []
    classes = json.loads((run_path / "classes.json").read_text())["class_names"]
    idx = {c: i for i, c in enumerate(classes)}
    fold_dirs = sorted((p for p in run_path.glob("fold_*") if p.is_dir()),
                       key=lambda p: int(p.name.split("_")[1]))
    if only_fold is not None:
        fold_dirs = [run_path / f"fold_{only_fold}"]

    # ---- per-fold structural checks ----
    for fd in fold_dirs:
        k = fd.name
        for variant in ("raw", "aggregated"):
            rows = _read(fd / f"predictions_{variant}.csv")
            by_ep = verify_predictions(rows, classes, errors, f"{k}/{variant}", check_argmax=(variant=="raw"))
            # fold_metrics must match recomputed per epoch
            fm = {(r["epoch"], r["variant"]): r for r in _read(fd / "fold_metrics.csv")}
            for ep, ers in by_ep.items():
                cm = confusion([int(r["y_true"]) for r in ers],
                               [int(r["y_pred"]) for r in ers], len(classes))
                sm = summary_metrics(cm, classes)
                row = fm.get((ep, variant))
                if _check(row is not None, f"[{k}/{variant} ep{ep}] no fold_metrics row", errors):
                    for key in ("n_units", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
                        _check(_close(row[key], sm[key]),
                               f"[{k}/{variant} ep{ep}] fold_metrics.{key} "
                               f"stored={row[key]} recomputed={sm[key]}", errors)

    if only_fold is not None:
        return errors

    # ---- run-level pooled checks ----
    split = json.loads((run_path / "split.json").read_text())
    for variant in ("raw", "aggregated"):
        pooled = _read(run_path / f"predictions_{variant}.csv")
        by_ep = verify_predictions(pooled, classes, errors, f"pooled/{variant}", check_argmax=(variant=="raw"))
        fm = _read(run_path / "fold_metrics.csv")
        pooled_rows = {(r["epoch"], r["variant"]): r for r in fm if r["scope"] == "pooled"}
        fold_rows = [r for r in fm if r["scope"] == "fold" and r["variant"] == variant]
        for ep, ers in by_ep.items():
            # (C) pooled row count == sum of fold n_units for that epoch/variant
            fold_n = sum(int(r["n_units"]) for r in fold_rows if r["epoch"] == ep)
            _check(len(ers) == fold_n,
                   f"[pooled/{variant} ep{ep}] #rows {len(ers)} != sum fold n_units {fold_n}", errors)
            # recomputed pooled metrics == stored pooled row
            cm = confusion([int(r["y_true"]) for r in ers],
                           [int(r["y_pred"]) for r in ers], len(classes))
            sm = summary_metrics(cm, classes)
            prow = pooled_rows.get((ep, variant))
            if _check(prow is not None, f"[pooled/{variant} ep{ep}] no pooled fold_metrics row", errors):
                for key in ("n_units", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
                    _check(_close(prow[key], sm[key]),
                           f"[pooled/{variant} ep{ep}] {key} stored={prow[key]} recomputed={sm[key]}", errors)
            # recomputed confusion == stored confusion_pooled file
            cf = run_path / f"confusion_pooled_{variant}_ep{ep}.csv"
            if _check(cf.exists(), f"[pooled/{variant} ep{ep}] missing {cf.name}", errors):
                stored = _read(cf)
                for i, r in enumerate(stored):
                    for j, c in enumerate(classes):
                        _check(int(r[c]) == cm[i][j],
                               f"[pooled/{variant} ep{ep}] confusion[{i}][{j}] "
                               f"stored={r[c]} recomputed={cm[i][j]}", errors)
            # total known? compare against split.json total units for this variant
            total = split.get("total_units", {}).get(variant)
            if total is not None:
                _check(len(ers) == total,
                       f"[pooled/{variant} ep{ep}] #rows {len(ers)} != known total {total}", errors)

    # ---- fold disjointness + union + family-not-split (raw stems) ----
    fam_of = split.get("family_of", {})           # assembly -> family
    fold_units, fold_of_family = {}, {}
    pooled_raw = _read(run_path / "predictions_raw.csv")
    one_epoch = min({r["epoch"] for r in pooled_raw}, default=None)
    for r in pooled_raw:
        if r["epoch"] != one_epoch:
            continue
        f = r["fold"]
        fold_units.setdefault(f, set()).add(r["unit_id"])
        asm = r["unit_id"].rsplit("__part", 1)[0]
        fam = fam_of.get(asm, asm)
        if fam in fold_of_family:
            _check(fold_of_family[fam] == f,
                   f"family '{fam}' split across folds {fold_of_family[fam]} and {f}", errors)
        else:
            fold_of_family[fam] = f
    allu = set()
    for f, s in fold_units.items():
        _check(allu.isdisjoint(s), f"fold {f} test units overlap another fold", errors)
        allu |= s
    total_raw = split.get("total_units", {}).get("raw")
    if total_raw is not None:
        _check(len(allu) == total_raw,
               f"union of fold test units {len(allu)} != total {total_raw}", errors)
    return errors


def main():
    ap = argparse.ArgumentParser("Verify a run artifact directory (Teil C)")
    ap.add_argument("run_dir")
    ap.add_argument("--fold", type=int, default=None)
    args = ap.parse_args()
    errors = verify_run(args.run_dir, args.fold)
    if errors:
        print(f"VERIFY FAILED — {len(errors)} problem(s):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    scope = f"fold {args.fold}" if args.fold is not None else "whole run"
    print(f"VERIFY OK ({scope}): all checks passed for {args.run_dir}")


if __name__ == "__main__":
    main()
