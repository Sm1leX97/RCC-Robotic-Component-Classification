"""
Full per-run artifact store for the robot CV fine-tuning, built for the Kaggle
constraints (see the task spec). PURE standard library only — no numpy/sklearn —
so the writer, the verifier and any later analysis compute identical numbers, and
everything runs both on Kaggle and locally.

Layout (one dir per run, everything under RESULTS_ROOT):

    results/<tag>/
        run.log, provenance.json, run_config.json, classes.json, split.json,
        README.md, fold_metrics.csv, predictions_raw.csv, predictions_aggregated.csv,
        confusion_pooled_<variant>_ep<E>.csv, classwise_metrics.csv
        fold_<k>/
            predictions_raw.csv, predictions_aggregated.csv, fold_metrics.csv,
            confusion_<variant>_ep<E>.csv, classwise_metrics.csv,
            selection.json, _complete.json   (marker written LAST)

All metrics are stored UNROUNDED. Missing values are written as empty fields.

Metric conventions (documented so the verifier matches exactly):
  * balanced_accuracy = mean recall over classes WITH support>0.
  * macro_f1 = mean f1 over ALL classes in classes.json (absent-support class f1=0).
  * weighted_f1 = support-weighted mean f1 over all classes.
  * confusion rows = TRUE class, columns = PRED class.
"""
import csv
import datetime
import hashlib
import json
import os
import pathlib
import sys

RESULTS_ROOT = os.environ.get("UVNET_RESULTS_ROOT", "/kaggle/working/results")

# required files that must exist for a fold to count as complete (besides the
# per-epoch/per-variant confusion files, which are checked dynamically).
FOLD_REQUIRED = [
    "predictions_raw.csv", "predictions_aggregated.csv", "fold_metrics.csv",
    "classwise_metrics.csv", "training_history.csv", "selection.json", "_complete.json",
]

HISTORY_HEADER = [
    "fold", "epoch", "train_loss", "train_balanced_accuracy", "train_macro_f1",
    "val_loss", "val_balanced_accuracy", "val_macro_f1", "learning_rate",
    "seconds", "val_source",
]


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def run_dir(tag):
    d = pathlib.Path(RESULTS_ROOT) / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def fold_dir(tag, k):
    d = run_dir(tag) / f"fold_{k}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# atomic writes (write <name>.part then rename)
# --------------------------------------------------------------------------- #
def _atomic(path, write_fn):
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", newline="") as fh:
        write_fn(fh)
    os.replace(tmp, path)


def write_json(path, obj):
    _atomic(path, lambda fh: json.dump(obj, fh, indent=2))


def write_csv(path, header, rows):
    def _w(fh):
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else v for v in r])
    _atomic(path, _w)


# --------------------------------------------------------------------------- #
# run.log — timestamped tee of stdout/stderr
# --------------------------------------------------------------------------- #
class Tee:
    def __init__(self, path):
        self.file = open(path, "a", buffering=1)
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        ts = datetime.datetime.now().isoformat(timespec="seconds")
        for line in s.splitlines(True):
            if line.strip():
                self.file.write(f"[{ts}] {line if line.endswith(chr(10)) else line + chr(10)}")
    def flush(self):
        self.stdout.flush(); self.file.flush()

    def isatty(self):
        return False


def start_logging(tag):
    t = Tee(run_dir(tag) / "run.log")
    sys.stdout = t
    sys.stderr = t
    return t


# --------------------------------------------------------------------------- #
# pure-python metrics
# --------------------------------------------------------------------------- #
def confusion(y_true, y_pred, n):
    m = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        m[int(t)][int(p)] += 1
    return m


def classwise_rows(cm, class_names):
    rows = []
    for c, name in enumerate(class_names):
        tp = cm[c][c]
        support = sum(cm[c])                              # row = true c
        n_pred = sum(cm[r][c] for r in range(len(cm)))   # col = predicted c
        precision = (tp / n_pred) if n_pred else None
        recall = (tp / support) if support else None
        if precision is None and recall is None:
            f1 = None                                    # class absent from truth AND preds
        elif not precision or not recall:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        rows.append({"class": name, "support": support, "n_predicted": n_pred,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows


def summary_metrics(cm, class_names):
    n = sum(sum(r) for r in cm)
    correct = sum(cm[c][c] for c in range(len(cm)))
    cw = classwise_rows(cm, class_names)
    recalls = [r["recall"] for r in cw if r["support"]]
    f1s = [(r["f1"] if r["f1"] is not None else 0.0) for r in cw]
    tot = sum(r["support"] for r in cw)
    return {
        "n_units": n,
        "accuracy": (correct / n) if n else None,
        "balanced_accuracy": (sum(recalls) / len(recalls)) if recalls else None,
        "macro_f1": (sum(f1s) / len(f1s)) if f1s else None,
        "weighted_f1": (sum((r["f1"] or 0.0) * r["support"] for r in cw) / tot) if tot else None,
    }


# --------------------------------------------------------------------------- #
# resume support
# --------------------------------------------------------------------------- #
def fold_is_complete(tag, k, search_dirs=None):
    """A fold counts as complete only if its _complete.json marker (written LAST)
    and all required files exist — in the working results dir OR in any attached
    previous-session results dir (search_dirs)."""
    candidates = [run_dir(tag) / f"fold_{k}"]
    for base in (search_dirs or []):
        candidates.append(pathlib.Path(base) / tag / f"fold_{k}")
        candidates.append(pathlib.Path(base) / f"fold_{k}")
    for d in candidates:
        if all((d / f).exists() for f in FOLD_REQUIRED):
            return d
    return None


def restore_fold(tag, k, found_dir):
    """Copy a previously-completed fold's artifacts into the working results dir
    so run-level pooling can read them uniformly."""
    import shutil
    dst = fold_dir(tag, k)
    if pathlib.Path(found_dir).resolve() == dst.resolve():
        return
    for p in pathlib.Path(found_dir).iterdir():
        if p.is_file():
            shutil.copy(p, dst / p.name)


# --------------------------------------------------------------------------- #
# per-fold writer
# --------------------------------------------------------------------------- #
def _pred_header(class_names, aggregated):
    base = ["fold", "unit_id", "epoch", "y_true", "y_pred", "true_label", "pred_label"]
    if aggregated:
        base += ["n_raw", "unanimous"]
    return base + [f"p_{c}" for c in class_names]


def _pred_rows(fold, epoch, units, class_names, aggregated):
    """units: list of dicts with unit_id, y_true, y_pred, probs(list), and for
    aggregated also n_raw, unanimous."""
    rows = []
    for u in units:
        r = [fold, u["unit_id"], epoch, u["y_true"], u["y_pred"],
             class_names[u["y_true"]], class_names[u["y_pred"]]]
        if aggregated:
            r += [u["n_raw"], int(u["unanimous"])]
        r += [u["probs"][c] for c in range(len(class_names))]
        rows.append(r)
    return rows


def write_fold(tag, k, class_names, epochs, selection, loss_by_epoch, history_rows=None):
    """epochs: {epoch:int -> {"raw":[units], "aggregated":[units]}}
    units are dicts (see _pred_rows). loss_by_epoch: {epoch -> float|None} (eval
    loss on the test fold at that epoch, for fold_metrics). history_rows: list of
    dicts keyed by HISTORY_HEADER (per training epoch) for training_history.csv."""
    d = fold_dir(tag, k)
    n = len(class_names)
    eps = sorted(epochs)

    # B5 training history (one row per training epoch)
    write_csv(d / "training_history.csv", HISTORY_HEADER,
              [[(hr.get(c, "")) for c in HISTORY_HEADER] for hr in (history_rows or [])])

    # B1 predictions (both ebenes), all epochs in one file with an epoch column
    for variant, agg in (("raw", False), ("aggregated", True)):
        rows = []
        for ep in eps:
            rows += _pred_rows(k, ep, epochs[ep][variant], class_names, agg)
        write_csv(d / f"predictions_{variant}.csv", _pred_header(class_names, agg), rows)

    # B2 fold_metrics + B3 confusion + B4 classwise
    fm_rows = []
    cw_rows = []
    for ep in eps:
        for variant in ("raw", "aggregated"):
            units = epochs[ep][variant]
            yt = [u["y_true"] for u in units]
            yp = [u["y_pred"] for u in units]
            cm = confusion(yt, yp, n)
            sm = summary_metrics(cm, class_names)
            loss = loss_by_epoch.get(ep) if variant == "raw" else None
            fm_rows.append([k, ep, variant, sm["n_units"], sm["accuracy"],
                            sm["balanced_accuracy"], sm["macro_f1"], sm["weighted_f1"], loss])
            # confusion matrix file (rows=true, cols=pred)
            header = ["true\\pred"] + class_names
            crows = [[class_names[i]] + cm[i] for i in range(n)]
            write_csv(d / f"confusion_{variant}_ep{ep}.csv", header, crows)
            for r in classwise_rows(cm, class_names):
                note = "" if r["support"] else "class absent from this fold's test set"
                cw_rows.append([k, ep, variant, r["class"], r["support"], r["n_predicted"],
                                r["precision"], r["recall"], r["f1"], note])
    write_csv(d / "fold_metrics.csv",
              ["fold", "epoch", "variant", "n_units", "accuracy", "balanced_accuracy",
               "macro_f1", "weighted_f1", "loss"], fm_rows)
    write_csv(d / "classwise_metrics.csv",
              ["fold", "epoch", "variant", "class", "support", "n_predicted",
               "precision", "recall", "f1", "note"], cw_rows)

    # B7 selection
    write_json(d / "selection.json", selection)

    # completeness marker LAST
    write_json(d / "_complete.json", {
        "fold": k, "epochs": eps,
        "files": sorted(p.name for p in d.iterdir() if p.is_file()),
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
    })
    return d


# --------------------------------------------------------------------------- #
# run-level writer (pool across folds from the fold CSVs on disk)
# --------------------------------------------------------------------------- #
def _read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def write_run_level(tag, class_names, folds, split_json, run_config, provenance):
    d = run_dir(tag)
    n = len(class_names)
    idx = {c: i for i, c in enumerate(class_names)}

    write_json(d / "classes.json", {"class_names": class_names,
                                    "index": {c: i for i, c in enumerate(class_names)}})
    write_json(d / "split.json", split_json)
    write_json(d / "run_config.json", run_config)
    write_json(d / "provenance.json", provenance)

    # pool predictions across folds (concatenate fold CSVs) + recompute pooled metrics
    epochs = set()
    pooled_pred = {"raw": [], "aggregated": []}
    for k in folds:
        for variant in ("raw", "aggregated"):
            for row in _read_csv(fold_dir(tag, k) / f"predictions_{variant}.csv"):
                pooled_pred[variant].append(row)
                epochs.add(int(row["epoch"]))
    for variant in ("raw", "aggregated"):
        if pooled_pred[variant]:
            header = list(pooled_pred[variant][0].keys())
            write_csv(d / f"predictions_{variant}.csv", header,
                      [[r[h] for h in header] for r in pooled_pred[variant]])

    # run-level fold_metrics: per-fold rows + mean/std + pooled (per epoch, variant)
    fm_header = ["scope", "fold", "epoch", "variant", "n_units", "accuracy",
                 "balanced_accuracy", "macro_f1", "weighted_f1", "loss"]
    fm_rows = []
    per_fold_vals = {}   # (epoch,variant,metric) -> [values]
    for k in folds:
        for row in _read_csv(fold_dir(tag, k) / "fold_metrics.csv"):
            fm_rows.append(["fold", row["fold"], row["epoch"], row["variant"],
                            row["n_units"], row["accuracy"], row["balanced_accuracy"],
                            row["macro_f1"], row["weighted_f1"], row["loss"]])
            for mkey in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
                if row[mkey] != "":
                    per_fold_vals.setdefault((row["epoch"], row["variant"], mkey), []).append(float(row[mkey]))

    def mean(v): return sum(v) / len(v)
    def std(v):
        m = mean(v); return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5

    for (ep, variant) in sorted({(e, v) for (e, v, _) in per_fold_vals}):
        mrow = {"accuracy": "", "balanced_accuracy": "", "macro_f1": "", "weighted_f1": ""}
        srow = dict(mrow)
        for mkey in mrow:
            vals = per_fold_vals.get((ep, variant, mkey))
            if vals:
                mrow[mkey] = mean(vals); srow[mkey] = std(vals)
        fm_rows.append(["fold_mean", "", ep, variant, "", mrow["accuracy"],
                        mrow["balanced_accuracy"], mrow["macro_f1"], mrow["weighted_f1"], ""])
        fm_rows.append(["fold_std", "", ep, variant, "", srow["accuracy"],
                        srow["balanced_accuracy"], srow["macro_f1"], srow["weighted_f1"], ""])

    # pooled over all predictions of all folds, per (epoch, variant)
    cw_rows = []
    for variant in ("raw", "aggregated"):
        for ep in sorted(epochs):
            sub = [r for r in pooled_pred[variant] if int(r["epoch"]) == ep]
            if not sub:
                continue
            yt = [idx[r["true_label"]] for r in sub]
            yp = [idx[r["pred_label"]] for r in sub]
            cm = confusion(yt, yp, n)
            sm = summary_metrics(cm, class_names)
            fm_rows.append(["pooled", "", ep, variant, sm["n_units"], sm["accuracy"],
                            sm["balanced_accuracy"], sm["macro_f1"], sm["weighted_f1"], ""])
            header = ["true\\pred"] + class_names
            write_csv(d / f"confusion_pooled_{variant}_ep{ep}.csv", header,
                      [[class_names[i]] + cm[i] for i in range(n)])
            for r in classwise_rows(cm, class_names):
                note = "" if r["support"] else "class absent from pooled test set"
                cw_rows.append([ep, variant, r["class"], r["support"], r["n_predicted"],
                                r["precision"], r["recall"], r["f1"], note])
    write_csv(d / "fold_metrics.csv", fm_header, fm_rows)
    write_csv(d / "classwise_metrics.csv",
              ["epoch", "variant", "class", "support", "n_predicted",
               "precision", "recall", "f1", "note"], cw_rows)

    # run-level training_history = concatenation of the per-fold files
    hist_rows = []
    for k in folds:
        hp = fold_dir(tag, k) / "training_history.csv"
        if hp.exists():
            for r in _read_csv(hp):
                hist_rows.append([r.get(c, "") for c in HISTORY_HEADER])
    write_csv(d / "training_history.csv", HISTORY_HEADER, hist_rows)

    _write_readme(d, tag, class_names, folds, sorted(epochs))
    return d


def _write_readme(d, tag, class_names, folds, epochs):
    txt = f"""# Run `{tag}` — UV-Net robot CV fine-tuning artifacts

One directory per run. Every reported number is reconstructable from the raw
per-example predictions; run `python -m process.verify_run {d}` to check it.

## Files (run level)
- `predictions_raw.csv` / `predictions_aggregated.csv` — one row per test example
  per evaluated epoch, with per-class softmax probs (`p_<class>`). Aggregated =
  bearing sub-solids merged to one unit (`n_raw`, `unanimous`).
- `fold_metrics.csv` — `scope` column: `fold` (each fold), `fold_mean`/`fold_std`
  (across folds), `pooled` (over all predictions). Per epoch and variant.
- `confusion_pooled_<variant>_ep<E>.csv` — rows=TRUE class, cols=PRED class.
- `classwise_metrics.csv` — precision/recall/f1 + support + n_predicted, pooled.
- `split.json`, `classes.json`, `run_config.json`, `provenance.json`, `run.log`.
- `fold_<k>/` — the same artifacts per fold (+ `selection.json`, `_complete.json`).

## Conventions
- Metrics stored UNROUNDED; empty field = missing/undefined (see `note` columns).
- balanced_accuracy = mean recall over classes with support>0; macro_f1 = mean f1
  over all {len(class_names)} classes; confusion rows=true, cols=pred.
- `unit_id`: raw = bin-stem; aggregated = `<assembly>#<merged_idx>`. Stable across runs.

Folds present: {folds}. Evaluated epochs: {epochs}. Classes (index order): {class_names}.
"""
    _atomic(d / "README.md", lambda fh: fh.write(txt))


# --------------------------------------------------------------------------- #
# provenance helpers
# --------------------------------------------------------------------------- #
def sha256_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def build_provenance(repo_dir, source_files, pretrained_ckpt, input_datasets,
                     env_keys, timings):
    import platform
    prov = {
        "started_at": timings.get("started_at"),
        "fold_seconds": timings.get("fold_seconds"),
        "total_seconds": timings.get("total_seconds"),
        "input_datasets": input_datasets,                 # [{name, path, version?}]
        "source_sha256": {f: sha256_file(os.path.join(repo_dir, f)) for f in source_files},
        "pretrained_ckpt": pretrained_ckpt,
        "pretrained_ckpt_sha256": sha256_file(pretrained_ckpt) if pretrained_ckpt else None,
        "python": platform.python_version(),
        "env": {k: os.environ.get(k) for k in env_keys},
        "libraries": {},
        "gpu": None,
        "cuda": None,
        "cudnn": {},
    }
    for lib in ("torch", "dgl", "pytorch_lightning", "torchmetrics", "sklearn", "numpy"):
        try:
            mod = __import__(lib)
            prov["libraries"][lib] = getattr(mod, "__version__", "?")
        except Exception:
            prov["libraries"][lib] = None
    try:
        import torch
        prov["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            prov["gpu"] = torch.cuda.get_device_name(0)
        prov["cudnn"] = {
            "enabled": bool(torch.backends.cudnn.enabled),
            "benchmark": bool(torch.backends.cudnn.benchmark),
            "deterministic": bool(torch.backends.cudnn.deterministic),
            "version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        }
    except Exception:
        pass
    return prov
