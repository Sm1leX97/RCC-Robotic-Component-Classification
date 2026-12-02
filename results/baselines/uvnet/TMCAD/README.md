# Run `tmcad` — UV-Net robot CV fine-tuning artifacts

One directory per run. Every reported number is reconstructable from the raw
per-example predictions; run `python -m process.verify_run /kaggle/working/results/tmcad` to check it.

## Files (run level)
- `predictions_raw.csv` / `predictions_aggregated.csv` — one row per test example
  per evaluated epoch, with per-class softmax probs (`p_<class>`). Aggregated =
  bearing sub-solids merged to one unit (`n_raw`, `unanimous`).
- `fold_metrics.csv` — `scope` column: `fold` (each fold), `fold_mean`/`fold_std`
  (across folds), `pooled` (over all predictions). Per epoch and variant.
- `confusion_pooled_<variant>_ep<E>.csv` — rows=TRUE class, cols=PRED class.
- `classwise_metrics.csv` — precision/recall/f1 + support + n_predicted, pooled.
- `split.json`, `classes.json`, `run_config.json`, `provenance.json`.
- `fold_<k>/` — the same artifacts per fold (+ `selection.json`, `_complete.json`).

## Conventions
- Metrics stored UNROUNDED; empty field = missing/undefined (see `note` columns).
- balanced_accuracy = mean recall over classes with support>0; macro_f1 = mean f1
  over all 10 classes; confusion rows=true, cols=pred.
- `unit_id`: raw = bin-stem; aggregated = `<assembly>#<merged_idx>`. Stable across runs.

Folds present: [0, 1, 2, 3, 4]. Evaluated epochs: [40, 150]. Classes (index order): ['screw', 'nut', 'gear', 'bearing', 'housing', 'engine', 'link', 'washer', 'shaft', 'undefined'].
