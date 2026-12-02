"""
Pretrain the split-architecture PartEncoder on TMCAD (Method A).

- Input : cached single-part graphs from tmcad_preprocess.py
- Split : stratified train/val (default 85/15), NO test split (TMCAD is only a
          pretraining source; real evaluation is the downstream robot task).
- Model : gnn_models.PartEncoder (same class the robot AssemblyGNN uses, so the
          saved state_dict is load-compatible) + a temporary classification head.
- Select: early stopping on the VALIDATION balanced accuracy → save the best-val
          ENCODER weights only (the head is discarded).

The encoder config MUST match the downstream robot model so load_state_dict works
(defaults: hidden_dim=64, heads=2, n_layers=1 — the split_nocontact config).

Usage:
  python scripts/training/pretrain_encoder.py --data TMCAD/tmcad_graphs.pt \
         --out pretrained/tmcad_encoder.pt
Then downstream:
  PRETRAINED_ENCODER=pretrained/tmcad_encoder.pt SPLIT_MODEL=1 ... (train robot)
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (balanced_accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch_geometric.data import Batch, HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gnn_models import PartEncoder
from features import part_features, part_in_dim, edge_features, check_version


def make_hetero(sample, part_scaler, face_scaler, edge_scaler, label_idx, dev,
                use_position=False):
    """Build a single-part HeteroData compatible with PartEncoder. Part, face and
    edge features go through the same transforms as in scripts/training/train_model.py."""
    face_x = sample["face_x"].numpy()
    face_x = torch.tensor(face_scaler.transform(face_x).astype(np.float32))
    part_x = torch.tensor(part_scaler.transform(
        part_features(sample["part_x"].numpy().reshape(1, -1), use_position)).astype(np.float32))
    face_ea = torch.tensor(edge_scaler.transform(
        edge_features(sample["face_ea"].numpy())).astype(np.float32))

    n_f = face_x.shape[0]
    f_idx = torch.arange(n_f, dtype=torch.long)
    zeros = torch.zeros(n_f, dtype=torch.long)

    d = HeteroData()
    d["face"].x = face_x.to(dev)
    d["part"].x = part_x.to(dev)
    d["part"].y = torch.tensor([label_idx], dtype=torch.long).to(dev)
    d[("face", "adj", "face")].edge_index = sample["face_ei"].to(dev)
    d[("face", "adj", "face")].edge_attr  = face_ea.to(dev)
    d[("face", "belongs_to", "part")].edge_index = torch.stack([f_idx, zeros]).to(dev)
    d[("part", "contains",   "face")].edge_index = torch.stack([zeros, f_idx]).to(dev)
    return d


class EncoderClassifier(nn.Module):
    """PartEncoder + a temporary classification head (head discarded after training)."""
    def __init__(self, num_classes, hidden_dim=64, heads=2, n_layers=1, dropout=0.0,
                 use_position=False, readout_min=False):
        super().__init__()
        # readout_min adds min-pooled face embeddings to the readout (out_dim
        # 3*hidden → 4*hidden). The readout itself has no parameters, so the saved
        # encoder state dict is identical in shape either way and loads into a
        # downstream model with or without the flag.
        self.encoder = PartEncoder(face_in_dim=103, part_in_dim=part_in_dim(use_position),
                                   face_edge_dim=12,
                                   hidden_dim=hidden_dim, heads=heads,
                                   n_layers=n_layers, dropout=dropout,
                                   readout_min=readout_min)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, hidden_dim), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, data):
        return self.head(self.encoder(data))


def batches(dataset, batch_size, shuffle):
    """Yield PyG-batched HeteroData. Batching concatenates the graphs and offsets all
    node indices, so the per-part readout (scatter over face→part) stays correct."""
    order = (torch.randperm(len(dataset)).tolist() if shuffle
             else list(range(len(dataset))))
    for i in range(0, len(order), batch_size):
        chunk = [dataset[j] for j in order[i:i + batch_size]]
        yield chunk[0] if len(chunk) == 1 else Batch.from_data_list(chunk)


@torch.no_grad()
def evaluate(model, dataset, batch_size=1):
    model.eval()
    ys, ps = [], []
    tot = 0.0
    for d in batches(dataset, batch_size, shuffle=False):
        logits = model(d)
        tot += F.cross_entropy(logits, d["part"].y).item()
        ys.extend(d["part"].y.tolist())
        ps.extend(logits.argmax(1).tolist())
    bal = balanced_accuracy_score(ys, ps)
    f1 = f1_score(ys, ps, average="macro", zero_division=0)
    acc = float(np.mean(np.array(ys) == np.array(ps)))
    n_batches = max(1, (len(dataset) + batch_size - 1) // batch_size)
    loss = tot / n_batches
    return loss, acc, bal, f1


@torch.no_grad()
def detailed_metrics(model, dataset, classes, batch_size=1):
    """Accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1/support,
    confusion matrix (rows = true, columns = predicted) and per-part predictions."""
    model.eval()
    ys, ps, probs = [], [], []
    for d in batches(dataset, batch_size, shuffle=False):
        logits = model(d)
        ys.extend(d["part"].y.tolist())
        ps.extend(logits.argmax(1).tolist())
        probs.append(F.softmax(logits, dim=1).cpu().numpy())
    ys, ps = np.array(ys), np.array(ps)
    probs = np.concatenate(probs)
    labels = list(range(len(classes)))
    prec, rec, f1s, sup = precision_recall_fscore_support(ys, ps, labels=labels, zero_division=0)
    nll = float(-np.log(np.clip(probs[np.arange(len(ys)), ys], 1e-12, 1.0)).mean())
    return {
        "n": int(len(ys)),
        "accuracy": float((ys == ps).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(ys, ps)),
        "macro_f1": float(f1_score(ys, ps, average="macro", zero_division=0)),
        "nll_per_part": nll,
        "per_class": {c: {"precision": float(prec[k]), "recall": float(rec[k]),
                          "f1": float(f1s[k]), "support": int(sup[k])}
                      for k, c in enumerate(classes)},
        "confusion_matrix": {"rows_true_cols_pred": list(classes),
                             "matrix": confusion_matrix(ys, ps, labels=labels).tolist()},
    }, ys, ps, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="TMCAD/tmcad_graphs.pt")
    ap.add_argument("--out",  default="pretrained/tmcad_encoder.pt")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=84)
    ap.add_argument("--split-dir", default=None,
                    help="directory with the SHARED train/val/test.txt (stems). When given, "
                         "the split is read, not computed, and --val-frac is ignored.")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="parts per optimisation step (the comparison uses 32; 1 was the "
                         "earlier default here and gives ~30x as many updates per epoch)")
    ap.add_argument("--no-scheduler", action="store_true",
                    help="constant learning rate (the comparison protocol has no scheduler)")
    ap.add_argument("--label-scheme", type=int, default=10, choices=[10, 11],
                    help="10 = bolt_screw as ONE class (comparison protocol); "
                         "11 = bolt and screw separate (derived from the stem)")
    ap.add_argument("--select-on", default="val_loss", choices=["val_loss", "val_bal_acc"],
                    help="checkpoint criterion (default val_loss, as in the comparison)")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="train the full --epochs budget (the comparison protocol)")
    ap.add_argument("--readout-min", action="store_true",
                    help="min-pool the face embeddings in addition to mean+max "
                         "(PartEncoder out_dim 3*hidden → 4*hidden); matches "
                         "READOUT_MIN=1 in the downstream fine-tuning")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="label smoothing for the TRAINING cross-entropy; the "
                         "reported validation loss stays unsmoothed so NLL "
                         "remains comparable across runs")
    ap.add_argument("--part-position", action="store_true",
                    help="keep gx/gy/gz in the part input (always 0 for TMCAD); only needed "
                         "when the downstream run uses PART_POSITION=1, so the encoder "
                         "input widths match")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cpu"

    samples = torch.load(args.data, weights_only=False)
    check_version(samples[0].get("feature_version"), args.data)
    # Both label schemes are recoverable from the stem (bolt_screw__bolt__12):
    #   10 classes = top-level folder  (bolt_screw)  — the comparison protocol
    #   11 classes = immediate parent  (bolt)        — the finer scheme of our own runs
    if args.label_scheme == 11 and "stem" in samples[0]:
        for s in samples:
            parts = s["stem"].split("__")
            s["label"] = parts[-2] if len(parts) > 2 else parts[0]
    labels_str = [s["label"] for s in samples]
    le = LabelEncoder().fit(sorted(set(labels_str)))
    y = le.transform(labels_str)
    print(f"[pretrain] {len(samples)} parts, {len(le.classes_)} classes: {list(le.classes_)}")

    idx = np.arange(len(samples))
    te_idx = np.array([], dtype=int)
    if args.split_dir:
        # SHARED, fixed split: the same train/val/test assignment the compared
        # architecture uses, keyed on the part stem. Never recomputed here.
        sd = Path(args.split_dir)
        # If the split ships a manifest, verify the files are bit-identical to the
        # ones it documents. A silently different split invalidates every
        # comparison built on it — this already happened once, when a locally
        # regenerated split (6859/1470/1470) was used instead of the shared one
        # (6745/1446/1444) and only the "not converted here" counts gave it away.
        man = sd / "manifest.json"
        if man.exists():
            import hashlib
            want_sha = json.loads(man.read_text()).get("sha256", {})
            for fname, expect in want_sha.items():
                got = hashlib.sha256((sd / fname).read_bytes()).hexdigest()
                if got != expect:
                    raise SystemExit(
                        f"split mismatch: {sd / fname}\n  manifest {expect}\n  actual   {got}\n"
                        "The split files are NOT the ones the manifest documents — "
                        "obtain the originals instead of regenerating them.")
            print(f"[pretrain] split manifest verified ({', '.join(want_sha)})")

        by_stem = {s["stem"]: i for i, s in enumerate(samples) if "stem" in s}
        if len(by_stem) != len(samples):
            raise SystemExit("samples without a 'stem' — re-run tmcad_preprocess.py")
        sel = {}
        for part in ("train", "val", "test"):
            want = [s.strip() for s in (sd / f"{part}.txt").read_text().splitlines() if s.strip()]
            have = [by_stem[s] for s in want if s in by_stem]
            sel[part] = np.array(have, dtype=int)
            print(f"[pretrain] {part:5s}: {len(have)}/{len(want)} parts available "
                  f"({len(want) - len(have)} not converted here)")
        tr_idx, va_idx, te_idx = sel["train"], sel["val"], sel["test"]
    else:
        # Fallback: stratified split at the part level (not comparable across pipelines).
        tr_idx, va_idx = train_test_split(
            idx, test_size=args.val_frac, random_state=args.seed, stratify=y)
        print(f"[pretrain] train {len(tr_idx)}  val {len(va_idx)} "
              f"(stratified {1-args.val_frac:.0%}/{args.val_frac:.0%})")

    # Fit scalers on TRAIN only (both branches standardised → transferable inputs).
    part_scaler = StandardScaler().fit(np.vstack([
        part_features(samples[i]["part_x"].numpy().reshape(1, -1), args.part_position)
        for i in tr_idx]))
    # Edge features were never standardised before (curvature*lmax up to ~1e5 fed the
    # attention raw): log1p (features.edge_features) + a train-only scaler.
    edge_scaler = StandardScaler().fit(np.concatenate(
        [edge_features(samples[i]["face_ea"].numpy()) for i in tr_idx], axis=0))
    face_scaler = StandardScaler().fit(
        np.concatenate([samples[i]["face_x"].numpy() for i in tr_idx], axis=0))

    def build(indices):
        return [make_hetero(samples[i], part_scaler, face_scaler, edge_scaler, int(y[i]), dev,
                            use_position=args.part_position)
                for i in indices]
    train_set, val_set = build(tr_idx), build(va_idx)
    test_set = build(te_idx) if len(te_idx) else []

    model = EncoderClassifier(num_classes=len(le.classes_), hidden_dim=args.hidden_dim,
                              heads=args.heads, n_layers=args.n_layers,
                              dropout=args.dropout,
                              use_position=args.part_position,
                              readout_min=args.readout_min).to(dev)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (None if args.no_scheduler
             else torch.optim.lr_scheduler.StepLR(optim, step_size=50, gamma=0.7))
    print(f"[pretrain] readout_min={args.readout_min}  "
          f"label_smoothing={args.label_smoothing}", flush=True)
    print(f"[pretrain] Adam lr={args.lr}  weight_decay={args.weight_decay}  "
          f"batch={args.batch_size}  scheduler={'none' if sched is None else 'StepLR(50, 0.7)'}  "
          f"epochs={args.epochs}  early_stop={not args.no_early_stop}", flush=True)

    best_val, best_state, best_full, since, best_epoch = -float("inf"), None, None, 0, 0
    alt = {"loss": (-float("inf"), 0, None), "bal": (-float("inf"), 0, None),
           "final": (0.0, 0, None)}
    final_full = None      # encoder + head after the last epoch (for the val metrics)
    history = []
    stop_epoch = args.epochs
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n_batch = 0.0, 0
        for d in batches(train_set, args.batch_size, shuffle=True):
            optim.zero_grad()
            loss = F.cross_entropy(model(d), d["part"].y,
                                   label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tot += loss.item(); n_batch += 1
        if sched is not None:
            sched.step()
        train_loss = tot / max(n_batch, 1)

        vloss, vacc, vbal, vf1 = evaluate(model, val_set, args.batch_size)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": vloss, "val_bal_acc": vbal, "val_macro_f1": vf1,
                        "val_acc": vacc})
        # Checkpoint criterion: lower val_loss (comparison protocol) or higher
        # balanced accuracy (our earlier runs — more robust under class imbalance).
        score = -vloss if args.select_on == "val_loss" else vbal
        if score > best_val:
            best_val, since, best_epoch = score, 0, epoch
            best_state = copy.deepcopy(model.encoder.state_dict())  # ENCODER only
            best_full  = copy.deepcopy(model.state_dict())          # incl. head, for the test
        else:
            since += 1
        # Keep the alternatives too, so the effect of the checkpoint criterion can be
        # measured downstream without paying for another pretraining run.
        if -vloss > alt["loss"][0]:
            alt["loss"] = (-vloss, epoch, copy.deepcopy(model.encoder.state_dict()))
        if vbal > alt["bal"][0]:
            alt["bal"] = (vbal, epoch, copy.deepcopy(model.encoder.state_dict()))
        alt["final"] = (vbal, epoch, copy.deepcopy(model.encoder.state_dict()))
        final_full = copy.deepcopy(model.state_dict())
        if epoch % 10 == 0 or epoch == 1:
            shown = -best_val if args.select_on == "val_loss" else best_val
            print(f"  epoch {epoch:>3}  train_loss {train_loss:.4f}  val_loss {vloss:.4f}  "
                  f"val_acc {vacc:.3f}  val_bal {vbal:.3f}  val_f1 {vf1:.3f}  "
                  f"(best {args.select_on} {shown:.3f}@{best_epoch})", flush=True)
        if args.no_early_stop:
            continue
        if since >= args.patience:
            stop_epoch = epoch
            print(f"[pretrain] early stopping at epoch {epoch} (no val improvement for {args.patience})", flush=True)
            break

    # ── History CSV + loss curve (visualising early stopping) ──────────────────
    import csv, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Artefact names follow the --out stem, exactly like the checkpoints below.
    # They used to be fixed ("pretrain_history.csv" etc.), so every pretraining run
    # silently overwrote the curves and the test result of the previous one.
    def artefact(suffix: str) -> Path:
        return Path(args.out).with_name(Path(args.out).stem + suffix)

    hist_csv = artefact("_history.csv")
    with open(hist_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        w.writeheader(); w.writerows(history)

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ep, [h["train_loss"] for h in history], label="train loss", color="tab:blue")
    ax.plot(ep, [h["val_loss"]   for h in history], label="val loss", color="tab:orange")
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
    # Second axis: the metric actually of interest. It keeps improving long after
    # the loss has turned — the loss rises from overconfidence, not from worse
    # predictions, so the two criteria pick very different checkpoints.
    ax2 = ax.twinx()
    ax2.plot(ep, [h["val_bal_acc"]  for h in history], label="val balanced acc",
             color="tab:green", ls="-")
    ax2.plot(ep, [h["val_macro_f1"] for h in history], label="val macro-F1",
             color="tab:olive", ls="--", alpha=0.7)
    ax2.plot(ep, [h["val_acc"] for h in history], label="val accuracy",
             color="tab:purple", ls=":", alpha=0.8)
    ax2.set_ylabel("validation metric")
    ax.axvline(alt["loss"][1], color="tab:orange", ls="--", lw=1,
               label=f"best val_loss (epoch {alt['loss'][1]})")
    ax.axvline(alt["bal"][1], color="tab:green", ls="--", lw=1,
               label=f"best val_bal_acc (epoch {alt['bal'][1]})")
    if stop_epoch < args.epochs:
        ax.axvline(stop_epoch, color="red", ls=":", lw=1, label=f"early stop ({stop_epoch})")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
    ax.set_title("TMCAD PartEncoder pretraining — loss and validation metrics")
    ax.grid(alpha=0.3); plt.tight_layout()
    curve_png = artefact("_curves.png")
    plt.savefig(curve_png, dpi=130)
    print(f"[pretrain] history → {hist_csv}", flush=True)
    print(f"[pretrain] curves  → {curve_png}", flush=True)

    # ── Validation metrics of the FINAL checkpoint (the one used downstream) ───
    # The *_final.pt encoder is what the robot runs load; its head is otherwise
    # discarded, so evaluate encoder+head here once and keep the head as well.
    if final_full is not None and val_set:
        model.load_state_dict(final_full)
        classes = list(le.classes_)
        vm, vy, vp, vprob = detailed_metrics(model, val_set, classes, args.batch_size)
        h = {k: max(r[k] for r in history) for k in ("val_acc", "val_bal_acc", "val_macro_f1")}
        val_json = artefact("_val_metrics.json")
        val_json.write_text(json.dumps(
            {"checkpoint": "final", "epoch": alt["final"][1], "epochs": args.epochs,
             "split_dir": args.split_dir, "n_train": len(train_set), "n_val": len(val_set),
             "seed": args.seed, "classes": classes, "val": vm,
             "readout_min": args.readout_min,
             "label_smoothing": args.label_smoothing,
             "max_over_epochs": h,
             "note": "validation split (class-stratified, not grouped by family); "
                     "the final checkpoint is not selected on it"}, indent=2))
        import pandas as pd
        stems = [samples[i].get("stem", str(i)) for i in va_idx]
        pd.DataFrame({"stem": stems, "y_true": vy, "y_pred": vp,
                      "true_label": [classes[k] for k in vy],
                      "pred_label": [classes[k] for k in vp],
                      **{f"p_{c}": vprob[:, k] for k, c in enumerate(classes)}}
                     ).to_csv(artefact("_val_predictions.csv"), index=False)
        torch.save(final_full, artefact("_final_full.pt"))
        print(f"[pretrain] VAL (final checkpoint, epoch {alt['final'][1]}): "
              f"acc {vm['accuracy']:.4f}  bal_acc {vm['balanced_accuracy']:.4f}  "
              f"macro_f1 {vm['macro_f1']:.4f}  nll {vm['nll_per_part']:.4f}", flush=True)
        for c, r in vm["per_class"].items():
            print(f"    {c:12s} recall {r['recall']:.3f}  precision {r['precision']:.3f}  "
                  f"n {r['support']}", flush=True)
        print(f"[pretrain] val metrics → {val_json}", flush=True)

    # ── Final, untouched holdout (only with a shared split) ───────────────────
    if test_set:
        model.load_state_dict(best_full)
        tloss, tacc, tbal, tf1 = evaluate(model, test_set)
        print(f"[pretrain] TEST (best-{args.select_on} checkpoint @epoch {best_epoch}): "
              f"loss {tloss:.4f}  acc {tacc:.4f}  bal_acc {tbal:.4f}  macro_f1 {tf1:.4f}",
              flush=True)
        test_json = artefact("_test.json")
        test_json.write_text(json.dumps(
            {"n_train": len(train_set), "n_val": len(val_set), "n_test": len(test_set),
             "classes": list(le.classes_), "select_on": args.select_on,
             "best_epoch": best_epoch, "epochs": args.epochs,
             "test": {"loss": tloss, "accuracy": tacc,
                      "balanced_accuracy": tbal, "macro_f1": tf1}}, indent=2))
        print(f"[pretrain] test    → {test_json}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.out)
    # Alternative checkpoints alongside the selected one (same training run).
    for key, suffix in (("loss", "_bestloss"), ("bal", "_bestbal"), ("final", "_final")):
        score, ep_i, state = alt[key]
        if state is None:
            continue
        p = Path(args.out).with_name(Path(args.out).stem + suffix + ".pt")
        torch.save(state, p)
        print(f"[pretrain] {key:5s} checkpoint (epoch {ep_i:3d}) → {p}", flush=True)
    shown = -best_val if args.select_on == "val_loss" else best_val
    print(f"\n[pretrain] best {args.select_on} = {shown:.4f} (epoch {best_epoch})")
    print(f"[pretrain] saved best-val ENCODER → {args.out}")
    print(f"[pretrain] downstream: PRETRAINED_ENCODER={args.out} SPLIT_MODEL=1 ...")


if __name__ == "__main__":
    main()
