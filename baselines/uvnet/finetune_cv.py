"""
Grouped k-fold cross-validation fine-tuning of UV-Net on the robot dataset,
following the nested-CV protocol produced by ``process.make_cv_splits``:

  * outer fold's test.txt  -> held-out TEST parts (never used for selection)
  * fold's train.txt/val.txt -> inner-train / inner-validation
  * best-inner-val checkpoint (+ early stopping) selects the model per fold
  * predictions on each outer test fold are POOLED across folds; the headline
    metrics are pooled balanced-accuracy and macro-F1 (robust to a fold missing
    a class). Per-fold mean/std is also reported.

Run once per backbone (scratch / TMCAD / SolidLetters); --pretrained switches it:

  python finetune_cv.py --cv_dir robot_graphs/cv5 --dataset_path robot_graphs \
      --tag tmcad --pretrained checkpoints/40epochsTMCAD/best_tmcad.ckpt \
      --max_epochs 40 --patience 8 --accelerator cpu

Normalisation note: UV-grid center-and-scale is PER-PART (each solid normalised
by its own coordinates, see datasets/base.py), so there is no train-fitted global
scaler and thus no cross-split leakage from normalisation.
"""
import argparse
import collections
import datetime
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

# Same fix as classification.py: cuDNN's v8 backend corrupts memory ("misaligned
# address") for UV-Net's tiny 10x10 convs on the Kaggle T4. Disabled by default;
# set UVNET_DISABLE_CUDNN=0 to force it back on.
if os.environ.get("UVNET_DISABLE_CUDNN", "1") != "0":
    torch.backends.cudnn.enabled = False

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import balanced_accuracy_score, f1_score

from datasets.robot import CLASS_NAMES, RobotParts
from uvnet.models import FinetuneClassification
from process import run_artifacts as ra


def eval_loader(ds, batch_size, num_workers):
    """A test/eval DataLoader that keeps EVERY sample. The dataset's own
    get_dataloader uses drop_last=True (fine for training, wrong for evaluation:
    it would silently drop the last partial batch, i.e. up to batch_size-1 test
    parts per fold). Here we build a non-dropping, unshuffled loader."""
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      collate_fn=ds._collate, num_workers=num_workers, drop_last=False)


def predict_fold(model, loader, device):
    """Manual prediction loop over a fold's test set ->
    (filenames, y_true, y_pred, softmax_probs). filenames (bin-stems) let the
    caller aggregate raw-solid predictions to the merged-component level; probs
    are kept for tie-breaking in that aggregation."""
    model.eval().to(device)
    fns, ys, ps, probs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            inputs, labels = model._prep_inputs(batch, device)
            logits = model(inputs)
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            ps.append(logits.argmax(dim=-1).cpu().numpy())
            ys.append(labels.cpu().numpy())
            fns.extend(batch["filename"])
    return fns, np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)


def aggregate_to_parts(fns, y, p, probs, stem_to_group, n_classes):
    """Collapse raw-solid predictions to the merged-component (bearing-aware)
    level. Raw solids sharing a merged-component id become ONE unit: its
    prediction is the MAJORITY vote over the raw predictions; ties are broken by
    the highest SUMMED softmax probability among the tied classes. The unit's
    ground-truth label is the (unique) label of its members. Stems absent from
    the map are their own singleton unit."""
    groups = {}
    for i, fn in enumerate(fns):
        groups.setdefault(stem_to_group.get(fn, fn), []).append(i)
    gy, gp = [], []
    for _, idx in groups.items():
        yt = np.bincount([y[i] for i in idx], minlength=n_classes).argmax()
        votes = np.bincount([p[i] for i in idx], minlength=n_classes)
        tied = np.flatnonzero(votes == votes.max())
        if len(tied) == 1:
            pred = int(tied[0])
        else:
            summed = probs[idx].sum(axis=0)
            pred = int(tied[np.argmax(summed[tied])])
        gy.append(int(yt)); gp.append(pred)
    return np.array(gy), np.array(gp)


def metrics(y, p):
    return {
        "acc": float((y == p).mean()),
        "balanced_acc": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "n": int(len(y)),
    }


from pytorch_lightning.callbacks import Callback


class EpochSnapshotter(Callback):
    """Keeps a CPU copy of the model weights at the end of each requested epoch
    milestone, so one training run can be evaluated at several epoch counts
    (e.g. 40 and 150) without retraining."""

    def __init__(self, milestones):
        self.milestones = {int(m) for m in milestones}
        self.snaps = {}

    def on_train_epoch_end(self, trainer, pl_module):
        done = trainer.current_epoch + 1           # epochs completed so far
        if done in self.milestones:
            self.snaps[done] = {k: v.detach().cpu().clone()
                                for k, v in pl_module.state_dict().items()}


class HistoryRecorder(Callback):
    """Records one training_history row per epoch (loss + balanced-acc + macro-f1
    for train and the monitored val set, lr, seconds). Written to CSV by
    run_artifacts so the curves survive the session. `val_source` documents what
    the val_* columns mean."""

    def __init__(self, fold, val_source, max_epochs=None, print_every=1):
        self.fold = fold
        self.val_source = val_source
        self.max_epochs = max_epochs
        self.print_every = max(1, int(print_every))
        self.rows = []
        self._t0 = None

    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.time()

    def _emit(self, trainer):
        m = trainer.callback_metrics

        def g(key):
            v = m.get(key)
            return float(v) if v is not None else ""

        lr = trainer.optimizers[0].param_groups[0]["lr"] if trainer.optimizers else ""
        ep = trainer.current_epoch + 1
        row = {
            "fold": self.fold, "epoch": ep,
            "train_loss": g("train_loss"),
            "train_balanced_accuracy": g("train_balanced_acc"),
            "train_macro_f1": g("train_macro_f1"),
            "val_loss": g("val_loss"),
            "val_balanced_accuracy": g("val_balanced_acc"),
            "val_macro_f1": g("val_macro_f1"),
            "learning_rate": lr,
            "seconds": round(time.time() - self._t0, 3) if self._t0 else "",
            "val_source": self.val_source,
        }
        self.rows.append(row)
        # one compact line per epoch so the pace/ETA is visible (no progress bar).
        if ep % self.print_every == 0 or ep == self.max_epochs:
            def f(x):
                return f"{x:.4f}" if isinstance(x, float) else "n/a"
            tot = f"/{self.max_epochs}" if self.max_epochs else ""
            print(f"[fold {self.fold} epoch {ep:3d}{tot}] "
                  f"train_loss={f(row['train_loss'])} val_loss={f(row['val_loss'])} "
                  f"val_bal_acc={f(row['val_balanced_accuracy'])} "
                  f"({row['seconds']}s)", flush=True)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._emit(trainer)

    def val_loss_at(self, epoch):
        for r in self.rows:
            if r["epoch"] == epoch and r["val_loss"] != "":
                return r["val_loss"]
        return None


def aggregate_units(fns, y, p, probs, stem_to_group, n_classes):
    """Collapse raw-solid predictions to merged components -> list of unit dicts:
    {unit_id, y_true, y_pred, probs(list, mean softmax), n_raw, unanimous}.
    Majority vote; ties broken by highest summed softmax (same rule as
    aggregate_to_parts). Deterministic order (sorted by unit_id)."""
    groups = {}
    for i, fn in enumerate(fns):
        groups.setdefault(stem_to_group.get(fn, fn), []).append(i)
    units = []
    for gid in sorted(groups):
        idx = groups[gid]
        yt = int(np.bincount([y[i] for i in idx], minlength=n_classes).argmax())
        votes = np.bincount([p[i] for i in idx], minlength=n_classes)
        tied = np.flatnonzero(votes == votes.max())
        summed = probs[idx].sum(axis=0)
        pred = int(tied[0]) if len(tied) == 1 else int(tied[np.argmax(summed[tied])])
        units.append({
            "unit_id": gid, "y_true": yt, "y_pred": pred,
            "probs": (probs[idx].mean(axis=0)).tolist(),
            "n_raw": len(idx),
            "unanimous": bool(len(set(int(p[i]) for i in idx)) == 1),
        })
    return units


def raw_units(fns, y, p, probs):
    # n_raw/unanimous included so these dicts are also valid as the "aggregated"
    # variant when there is no merge map (per-part datasets like robot_graphs_units):
    # each unit is then one part -> n_raw=1, trivially unanimous.
    return [{"unit_id": fns[i], "y_true": int(y[i]), "y_pred": int(p[i]),
             "probs": probs[i].tolist(), "n_raw": 1, "unanimous": True}
            for i in range(len(fns))]


def main():
    ap = argparse.ArgumentParser("UV-Net grouped k-fold CV fine-tuning")
    ap.add_argument("--cv_dir", required=True, help="dir with fold_k/{train,val,test}.txt")
    ap.add_argument("--dataset_path", required=True, help="robot_graphs (.bin + labels.json)")
    ap.add_argument("--tag", required=True, help="run name: scratch | tmcad | letters")
    ap.add_argument("--pretrained", default=None, help="Stage-1 ckpt for transfer; omit for scratch")
    ap.add_argument("--out_dir", default="checkpoints/cv")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--freeze_epochs", type=int, default=5)
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--eval_epochs", default=None,
                    help="comma list of epoch milestones to report, e.g. '40,150'. The run "
                         "trains once to max(eval_epochs); the model state is snapshotted at "
                         "each milestone and evaluated separately (raw + aggregated). Default: "
                         "only the final epoch. Ignored with --inner_val (reports the best "
                         "checkpoint instead).")
    ap.add_argument("--patience", type=int, default=8, help="early-stopping patience on val_loss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--precision", type=str, default="32-true",
                    help="Lightning precision, e.g. '16-mixed' for AMP/fp16 (faster on T4).")
    ap.add_argument("--folds", default=None, help="comma list of folds to run (default all)")
    ap.add_argument("--merge_map", default=None,
                    help="JSON mapping bin-stem -> merged-component id (default: "
                         "<dataset_path>/bearing_merge_map.json). Enables part-level "
                         "(bearing-merged) metrics reported ALONGSIDE the raw-solid ones. "
                         "If absent, only raw-solid metrics are reported.")
    ap.add_argument("--resume_inputs", default=None,
                    help="comma list of dirs (e.g. an attached previous-session results "
                         "dataset) to look in for already-complete folds; such folds are "
                         "skipped and restored. Enables resuming an aborted Kaggle run.")
    ap.add_argument("--print_every", type=int, default=1,
                    help="print one training line every N epochs (shows pace/ETA; default 1).")
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the pipeline")
    ap.add_argument("--inner_val", action="store_true",
                    help="hold out inner-val for early stopping + best-val selection. "
                         "Default OFF: train on the whole pool for fixed max_epochs "
                         "(no early stopping) so the training set is as large as possible.")
    ap.add_argument("--curves", action="store_true",
                    help="log per-epoch curves to CSV: train_loss + the held-out TEST "
                         "fold's loss/metrics. The test fold is logged PURELY for plotting "
                         "— never used for early stopping or epoch/checkpoint selection, so "
                         "it does not leak (reported metric stays the final-epoch test).")
    args = ap.parse_args()

    cv_dir = pathlib.Path(args.cv_dir)
    manifest = json.loads((cv_dir / "manifest.json").read_text())
    k = manifest["k"]
    out_dir = pathlib.Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.accelerator == "gpu" and torch.cuda.is_available()
        else ("mps" if args.accelerator == "mps" else "cpu")
    )

    # Part-level (bearing-merged) aggregation map. Default lives next to the data.
    mm_path = pathlib.Path(args.merge_map) if args.merge_map else \
        pathlib.Path(args.dataset_path) / "bearing_merge_map.json"
    stem_to_group = {}
    if mm_path.exists():
        stem_to_group = json.loads(mm_path.read_text()).get("stem_to_group", {})
        print(f"part-level aggregation: {mm_path} "
              f"({len(stem_to_group)} stems -> {len(set(stem_to_group.values()))} merged units)")
    else:
        print(f"part-level aggregation DISABLED (no {mm_path}); reporting raw-solid metrics only")

    # Class-order bridge: UV-Net's fixed order vs Robot_Classifier's alphabetical
    # one. Written into the results so class-wise numbers can be merged later.
    rc_order = sorted(CLASS_NAMES)
    class_order = {
        "uvnet": CLASS_NAMES,
        "robot_classifier_alphabetical": rc_order,
        "uvnet_idx_to_rc_idx": {i: rc_order.index(c) for i, c in enumerate(CLASS_NAMES)},
    }

    print(f"\n===== CV fine-tuning: tag='{args.tag}'  "
          f"{'TRANSFER '+args.pretrained if args.pretrained else 'FROM SCRATCH'}  =====")
    print(f"{k}-fold, seed {manifest['seed_used']}, {manifest['total_parts']} parts\n")

    fold_ids = [int(x) for x in args.folds.split(",")] if args.folds else list(range(k))
    extra = dict(limit_train_batches=2, limit_val_batches=2) if args.smoke else {}

    # Epoch milestones to report (e.g. 40 and 150). Train ONCE to the largest and
    # snapshot the weights at each milestone; --inner_val falls back to the single
    # best-val checkpoint (milestones do not apply there).
    if args.eval_epochs and not args.inner_val:
        eval_epochs = sorted({int(x) for x in args.eval_epochs.split(",")})
    else:
        eval_epochs = [args.max_epochs]
    args.max_epochs = max(args.max_epochs, max(eval_epochs))
    if args.smoke:
        args.max_epochs = min(args.max_epochs, 2)
        eval_epochs = [args.max_epochs]
    labels_ms = [str(m) for m in eval_epochs]
    n_cls = RobotParts.num_classes()

    # run.log tee + run-level provenance scaffolding
    ra.start_logging(args.tag)
    # classes.json up front so the per-fold verify (which needs it) works before
    # the run-level write happens; write_run_level rewrites it identically later.
    ra.write_json(ra.run_dir(args.tag) / "classes.json",
                  {"class_names": CLASS_NAMES,
                   "index": {c: i for i, c in enumerate(CLASS_NAMES)}})
    t_run = time.time()
    started_at = datetime.datetime.now().isoformat(timespec="seconds")
    resume_inputs = [s for s in (args.resume_inputs.split(",") if args.resume_inputs else []) if s]
    val_source = "held_out_val" if args.inner_val else "test_fold_diagnostic"

    # assembly -> family for ALL assemblies (from the manifest's fold test sets)
    families = manifest.get("families", {})
    all_asm = [a for fo in manifest["folds"] for a in fo["test_assemblies"]]
    family_of = {a: families.get(a, a) for a in all_asm}

    print("mode:", "nested inner-val + early stopping" if args.inner_val
          else "train on FULL pool, fixed max_epochs (no inner-val, no early stopping)")
    print("report at epoch(s):", ", ".join(labels_ms),
          "| results ->", ra.run_dir(args.tag), "\n")

    fold_seconds = {}
    completed = []
    for f in fold_ids:
        prev = ra.fold_is_complete(args.tag, f, resume_inputs)
        if prev is not None:
            ra.restore_fold(args.tag, f, prev)
            print(f"[fold {f}] already complete -> SKIPPED (restored from {prev})")
            completed.append(f)
            continue

        t_fold = time.time()
        seed_everything(args.seed, workers=True)
        fdir = cv_dir / f"fold_{f}"
        train_split = "train" if args.inner_val else "pool"
        train_ds = RobotParts(args.dataset_path, split=train_split, split_dir=fdir)
        test_ds = RobotParts(args.dataset_path, split="test", split_dir=fdir)
        train_loader = train_ds.get_dataloader(batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        test_loader = eval_loader(test_ds, args.batch_size, args.num_workers)
        n_train = len(train_ds.data)

        model = FinetuneClassification(num_classes=n_cls, lr=args.lr,
                                       freeze_epochs=args.freeze_epochs, pretrained_ckpt=args.pretrained)
        hist = HistoryRecorder(f, val_source, max_epochs=args.max_epochs,
                               print_every=args.print_every)

        if args.inner_val:
            val_ds = RobotParts(args.dataset_path, split="val", split_dir=fdir)
            val_loader = val_ds.get_dataloader(batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            best = ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1,
                                   dirpath=str(out_dir / f"fold_{f}"), filename="best")
            early = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience)
            trainer = Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator, devices=args.devices,
                              precision=args.precision, callbacks=[best, early, hist],
                              enable_progress_bar=False, logger=False, enable_model_summary=False,
                              num_sanity_val_steps=0, **extra)
            trainer.fit(model, train_loader, val_loader)
            eval_model = FinetuneClassification.load_from_checkpoint(best.best_model_path, pretrained_ckpt=None)
            snaps_eval = {eval_epochs[0]: eval_model}
            selection = {"criterion": "best_val_loss (inner-val + early stopping)",
                         "stopped_epoch": int(getattr(early, "stopped_epoch", 0)) or args.max_epochs,
                         "checkpoint": best.best_model_path, "evaluated_epochs": [eval_epochs[0]]}
        else:
            snap = EpochSnapshotter(eval_epochs)
            trainer = Trainer(max_epochs=args.max_epochs, accelerator=args.accelerator, devices=args.devices,
                              precision=args.precision, callbacks=[snap, hist],
                              enable_progress_bar=False, logger=False, enable_model_summary=False,
                              num_sanity_val_steps=0, check_val_every_n_epoch=1, **extra)
            # diagnostic val = test fold (logged for curves ONLY; selection stays the
            # fixed epoch, so it does not leak into the model).
            trainer.fit(model, train_loader, test_loader)
            snaps_eval = {}
            for m in eval_epochs:
                sd = snap.snaps.get(m)
                if sd is not None:
                    mm = FinetuneClassification(num_classes=n_cls, lr=args.lr,
                                                freeze_epochs=args.freeze_epochs, pretrained_ckpt=None)
                    mm.load_state_dict(sd)
                    snaps_eval[m] = mm
                else:
                    snaps_eval[m] = model   # fallback: final weights
            selection = {"criterion": "fixed_epoch (no inner-val / early stopping)",
                         "evaluated_epochs": eval_epochs, "checkpoint": None}

        # evaluate each milestone -> per-example units for the artifact store
        epochs_data, loss_by_epoch = {}, {}
        for m, mdl in snaps_eval.items():
            fns, y, p, probs = predict_fold(mdl, test_loader, device)
            ru = raw_units(fns, y, p, probs)
            au = aggregate_units(fns, y, p, probs, stem_to_group, n_cls) if stem_to_group else ru
            epochs_data[m] = {"raw": ru, "aggregated": au}
            loss_by_epoch[m] = hist.val_loss_at(m)
            sm = ra.summary_metrics(ra.confusion([u["y_true"] for u in ru],
                                                 [u["y_pred"] for u in ru], n_cls), CLASS_NAMES)
            sa = ra.summary_metrics(ra.confusion([u["y_true"] for u in au],
                                                 [u["y_pred"] for u in au], n_cls), CLASS_NAMES)
            print(f"[fold {f} @ep{m}] raw n={sm['n_units']} bal_acc={sm['balanced_accuracy']:.3f} "
                  f"macro_f1={sm['macro_f1']:.3f}  |  agg n={sa['n_units']} "
                  f"bal_acc={sa['balanced_accuracy']:.3f} macro_f1={sa['macro_f1']:.3f}")

        ra.write_fold(args.tag, f, CLASS_NAMES, epochs_data, selection, loss_by_epoch,
                      history_rows=hist.rows)
        from process.verify_run import verify_run
        errs = verify_run(ra.run_dir(args.tag), only_fold=f)
        print(f"[fold {f}] per-fold verify:", "OK" if not errs else f"{len(errs)} PROBLEM(S)")
        for e in errs[:20]:
            print("    -", e)
        fold_seconds[str(f)] = round(time.time() - t_fold, 1)
        completed.append(f)

    # ---- run-level artifacts ----
    folds_present = sorted(set(completed))
    split_json = _build_split_json(args, manifest, family_of, folds_present)
    run_config = {**{k2: getattr(args, k2) for k2 in vars(args)},
                  "command_line": " ".join(sys.argv),
                  "class_order_bridge": class_order}
    input_datasets = []
    ip = pathlib.Path("/kaggle/input")
    if ip.exists():
        input_datasets = [{"name": d.name, "path": str(d)} for d in sorted(ip.iterdir()) if d.is_dir()]
    provenance = ra.build_provenance(
        repo_dir=os.getcwd(),
        source_files=["finetune_cv.py", "process/run_artifacts.py", "process/verify_run.py",
                      "process/make_family_cv_splits.py", "uvnet/models.py", "uvnet/encoders.py",
                      "datasets/robot.py", "datasets/base.py"],
        pretrained_ckpt=args.pretrained,
        input_datasets=input_datasets,
        env_keys=["UVNET_DISABLE_CUDNN", "PYTORCH_CUDA_ALLOC_CONF", "DGLBACKEND", "CUDA_VISIBLE_DEVICES"],
        timings={"started_at": started_at, "fold_seconds": fold_seconds,
                 "total_seconds": round(time.time() - t_run, 1)},
    )
    ra.write_run_level(args.tag, CLASS_NAMES, folds_present, split_json, run_config, provenance)

    from process.verify_run import verify_run
    errs = verify_run(ra.run_dir(args.tag))
    print(f"\n########## WHOLE-RUN VERIFY — tag='{args.tag}' ##########")
    print("  ", "OK — all checks passed" if not errs else f"{len(errs)} PROBLEM(S):")
    for e in errs:
        print("    -", e)
    print(f"\nArtifacts in {ra.run_dir(args.tag)}  (folds present: {folds_present})")


def _build_split_json(args, manifest, family_of, folds_present):
    """split.json content: per-fold test units + counts, inner split if any,
    grouping rule + families, and total units per variant (read from the written
    fold prediction files)."""
    folds_info, total_raw, total_agg = [], 0, 0
    for f in folds_present:
        fd = ra.fold_dir(args.tag, f)
        rawrows = ra._read_csv(fd / "predictions_raw.csv")
        aggrows = ra._read_csv(fd / "predictions_aggregated.csv")
        e0 = min({r["epoch"] for r in rawrows})           # count at one epoch
        n_raw = sum(1 for r in rawrows if r["epoch"] == e0)
        n_agg = sum(1 for r in aggrows if r["epoch"] == e0)
        total_raw += n_raw; total_agg += n_agg
        mf = next(fo for fo in manifest["folds"] if fo["fold"] == f)
        folds_info.append({
            "fold": f, "test_assemblies": mf["test_assemblies"],
            "test_families": sorted({family_of.get(a, a) for a in mf["test_assemblies"]}),
            "n_test_units_raw": n_raw, "n_test_units_aggregated": n_agg,
            "inner_val": ({"n_train_parts": mf.get("n_train_parts"),
                           "n_val_parts": mf.get("n_val_parts"),
                           "val_families": mf.get("val_families")} if args.inner_val else None),
        })
    return {
        "grouping": manifest.get("grouping", "assembly"),
        "folds_adopted_from": manifest.get("folds_adopted_from"),
        "families": manifest.get("families", {}),
        "family_of": family_of,
        "n_families": manifest.get("n_families"),
        "folds": folds_info,
        "total_units": {"raw": total_raw, "aggregated": total_agg},
    }


if __name__ == "__main__":
    main()
