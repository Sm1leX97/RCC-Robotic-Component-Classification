"""Fine-tune the published Brep2Shape checkpoint on the robot dataset.

Five fixed family folds, no inner validation, model of the last epoch.

    python -m robot.train --mode full_ft --seed 0
    python -m robot.train --mode linear_probe --seed 0

One call trains all five folds for one seed and writes the artifacts to
runs/<mode>/seed<seed>/. Finished folds are kept, so a call can be resumed.

full_ft        all weights trainable (the paper's default).
linear_probe   the three pretrained encoders are frozen and run in eval mode;
               only the classification head is trained. Because the frozen
               encoders are deterministic, their solid embeddings are computed
               once and cached.
"""
import argparse
import collections
import json
import pathlib
import platform
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from robot.dgl_compat import dgl

from robot.common import CLASSES, EXPECTED_UNITS, FOLDS, REPO, family_of
from robot.dataset import RobotDataset, collate, load_records, load_shards
from robot.evaluate import (PREDICTION_COLUMNS, PROB_COLUMNS, read_predictions, write_artifacts,
                            write_csv, write_curves)
from robot.model import (build_classifier, classification_args, count_parameters,
                         enable_layer_checkpointing, enable_length_bucketing, pretrain_meta,
                         set_layer_checkpointing)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full_ft", "linear_probe"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=sorted(FOLDS))
    parser.add_argument("--data", type=pathlib.Path, default=REPO / "data" / "robot")
    parser.add_argument("--shards", type=pathlib.Path, default=None,
                        help="read the export of robot/export_kaggle.py instead of --data")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "runs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Optimization: paper values (Sec. 4 / Table in the task description).
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    # Not stated in the paper; defaults of scripts/finetune_with_pretrain.sh.
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.95))
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attention_dropout", type=float, default=0.1)
    parser.add_argument("--head_dropout", type=float, default=0.1)
    # Memory control for parts with many edges (attention is quadratic in edges).
    parser.add_argument("--edge_budget", type=float, default=4000.0,
                        help="a micro-batch holds at most edge_budget**2 summed squared oriented edges")
    parser.add_argument("--token_budget", type=int, default=150_000,
                        help="a micro-batch holds at most this many padded primitive tokens")
    parser.add_argument("--max_edges", type=int, default=4000,
                        help="units with more oriented edges are reduced to a random subset "
                             "of their faces (attention memory is quadratic in the edges)")
    parser.add_argument("--grad_checkpoint", action="store_true",
                        help="the original whole-encoder checkpointing (saves little memory)")
    parser.add_argument("--layer_checkpointing", action="store_true",
                        help="always recompute each transformer layer in the backward pass; by default "
                             "this happens only for a micro-batch that runs out of GPU memory")
    parser.add_argument("--no_length_bucketing", dest="length_bucketing", action="store_false",
                        help="pad every edge/face to the longest one in the micro-batch (slower, same result)")
    parser.add_argument("--monitor", choices=("full", "test", "none"), default="full",
                        help="per-epoch curves as in Robot_Classifier: 'full' evaluates the training "
                             "set and the held-out test fold after every epoch, 'test' only the test "
                             "fold. Monitoring only, never used for model selection.")
    parser.add_argument("--amp", action="store_true",
                        help="float16 mixed precision on CUDA (faster, changes numerics slightly)")
    return parser


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unit_cost(sample):
    """Memory proxies of one unit: padded primitive tokens and squared edge count."""
    tokens = (len(sample["face_lengths"]) * (int(sample["face_lengths"].max()) + 1)
              + len(sample["edge_lengths"]) * (int(sample["edge_lengths"].max()) + 1))
    return tokens, float(len(sample["edge_lengths"])) ** 2


def split_by_memory(indices, costs, token_budget, edge_budget):
    """Consecutive groups of `indices` within both memory budgets (at least one unit each)."""
    groups, current, tokens, edges = [], [], 0, 0.0
    for index in indices:
        t, e = costs[index]
        if current and (tokens + t > token_budget or edges + e > edge_budget ** 2):
            groups.append(current)
            current, tokens, edges = [], 0, 0.0
        current.append(index)
        tokens += t
        edges += e
    if current:
        groups.append(current)
    return groups


def make_batches(costs, batch_size, args, order):
    """Batches of batch_size units in the given order, each split into memory-sized micro-batches."""
    return [split_by_memory(order[start:start + batch_size], costs, args.token_budget, args.edge_budget)
            for start in range(0, len(order), batch_size)]


def to_device(batch, device):
    return {"graph": batch["graph"].to(device), "line_graph": batch["line_graph"].to(device)}


@torch.no_grad()
def predict(model, dataset, indices, args):
    model.eval()
    costs = [unit_cost(s) for s in dataset.samples]
    probabilities = {}
    for batch_indices in (m for b in make_batches(costs, args.batch_size, args, indices) for m in b):
        batch = collate([dataset[i] for i in batch_indices])
        logits = model(to_device(batch, args.device))
        for key, row in zip(batch["key"], F.softmax(logits.float(), dim=-1).cpu().numpy()):
            probabilities[key] = row
    return probabilities


EMPTY_MONITOR = {"loss": float("nan"), "nll": float("nan"), "bal_acc": float("nan"),
                 "macro_f1": float("nan")}


def monitor_metrics(logits, labels):
    """The per-epoch metrics of Robot_Classifier's evaluate().

    loss and nll are both the unweighted cross entropy here (no loss variants).
    macro_f1 follows Robot_Classifier's curves (classes present in the split);
    the reported results use all ten classes (robot/evaluate.py).
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score

    loss = F.cross_entropy(logits, labels).item()
    y_true, y_pred = labels.numpy(), logits.argmax(-1).numpy()
    return {"loss": loss, "nll": loss, "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


@torch.no_grad()
def evaluate_units(model, dataset, indices, args):
    was_training = model.training
    model.eval()
    costs = [unit_cost(s) for s in dataset.samples]
    logits, labels = [], []
    for batch_indices in (m for b in make_batches(costs, args.batch_size, args, indices) for m in b):
        batch = collate([dataset[i] for i in batch_indices])
        logits.append(model(to_device(batch, args.device)).float().cpu())
        labels.append(batch["label"])
    model.train(was_training)
    return monitor_metrics(torch.cat(logits), torch.cat(labels))


def history_row(epoch, train_loss, lr, seconds, train, held_out):
    """One row with the column names of Robot_Classifier's cv_training_history.csv.

    'val_*' is the held-out test fold, observed only (as in Robot_Classifier
    without nested CV); the reported model is always the one of the last epoch.
    """
    return {"epoch": epoch + 1, "train_loss": train_loss,
            "train_bal_acc": train["bal_acc"], "train_macro_f1": train["macro_f1"],
            "val_loss": held_out["loss"], "train_nll": train["nll"], "val_nll": held_out["nll"],
            "val_bal_acc": held_out["bal_acc"], "val_macro_f1": held_out["macro_f1"],
            "lr": lr, "seconds": seconds}


def train_full(dataset, train_indices, args, log, test_indices=()):
    model_args = classification_args(len(CLASSES), args.dropout, args.attention_dropout,
                                     args.head_dropout, use_checkpoint=args.grad_checkpoint)
    model, _ = build_classifier(model_args)
    if args.length_bucketing:
        enable_length_bucketing(model)
    enable_layer_checkpointing(model, active=args.layer_checkpointing)
    model.to(args.device)
    use_amp = args.amp and args.device.startswith("cuda")
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    parameters = list(model.parameters())
    oom_retries = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=tuple(args.betas), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
    costs = [unit_cost(s) for s in dataset.samples]
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        model.train()
        order = [train_indices[i] for i in torch.randperm(len(train_indices), generator=generator)]
        loss_sum, correct, seen, started = 0.0, 0, 0, time.time()
        for micro_batches in make_batches(costs, args.batch_size, args, order):
            # One optimizer step per batch; micro-batches only bound the memory.
            # Summed losses / batch size = mean cross entropy over the batch.
            batch_units = sum(len(m) for m in micro_batches)
            optimizer.zero_grad(set_to_none=True)
            for batch_indices in micro_batches:
                batch = collate([dataset[i] for i in batch_indices])
                labels = batch["label"].to(args.device)
                inputs = to_device(batch, args.device)

                def forward_backward():
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        logits = model(inputs)
                        loss = F.cross_entropy(logits.float(), labels, reduction="sum") / batch_units
                    scaler.scale(loss).backward()
                    return logits, loss

                saved = ([None if p.grad is None else p.grad.clone() for p in parameters]
                         if args.device.startswith("cuda") and not args.layer_checkpointing else None)
                try:
                    logits, loss = forward_backward()
                except torch.cuda.OutOfMemoryError:
                    if saved is None:
                        raise
                    # Restore the gradients of the earlier micro-batches (the failed
                    # backward may have added part of this one) and redo this
                    # micro-batch with per-layer recomputation.
                    oom_retries += 1
                    for p, g in zip(parameters, saved):
                        p.grad = g
                    torch.cuda.empty_cache()
                    set_layer_checkpointing(model, True)
                    logits, loss = forward_backward()
                    set_layer_checkpointing(model, args.layer_checkpointing)
                loss_sum += loss.item() * batch_units
                correct += (logits.argmax(-1) == labels).sum().item()
                seen += len(labels)
            if args.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        seconds = round(time.time() - started, 1)
        train = (evaluate_units(model, dataset, train_indices, args)
                 if args.monitor == "full" else EMPTY_MONITOR)
        held_out = (evaluate_units(model, dataset, list(test_indices), args)
                    if args.monitor != "none" and len(test_indices) else EMPTY_MONITOR)
        row = history_row(epoch, loss_sum / seen, scheduler.get_last_lr()[0], seconds, train, held_out)
        row.update(train_acc_during_training=correct / seen, oom_retries_so_far=oom_retries,
                   seconds_with_monitoring=round(time.time() - started, 1))
        log.append(row)
        scheduler.step()
        print(f"    epoch {epoch + 1:3d}/{args.epochs} loss {row['train_loss']:.4f} "
              f"train_bal_acc {row['train_bal_acc']:.3f} val_loss {row['val_loss']:.4f} "
              f"val_bal_acc {row['val_bal_acc']:.3f} ({seconds} s training, "
              f"{row['seconds_with_monitoring']} s with monitoring, OOM retries so far {oom_retries})",
              flush=True)
    return model


@torch.no_grad()
def frozen_embeddings(dataset, args):
    """Solid embeddings of the frozen pretrained encoders (input of the head)."""
    cache = (args.out if args.shards is not None else args.data) / f"frozen_embeddings_max{args.max_edges}.pt"
    keys = [s["key"] for s in dataset.samples]
    if cache.exists():
        stored = torch.load(cache, weights_only=False)
        if stored["keys"] == keys:
            return stored["embeddings"]
    model_args = classification_args(len(CLASSES), 0.0, 0.0, 0.0)
    model, _ = build_classifier(model_args)
    if args.length_bucketing:
        enable_length_bucketing(model)
    model.to(args.device).eval()
    captured = []
    hook = model.head.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].cpu()))
    costs = [unit_cost(s) for s in dataset.samples]
    order = sorted(range(len(dataset)), key=lambda i: costs[i])
    batches = [m for b in make_batches(costs, args.batch_size, args, order) for m in b]
    for number, batch_indices in enumerate(batches):
        model(to_device(collate([dataset[i] for i in batch_indices]), args.device))
        if number % 20 == 0:
            print(f"    embeddings: batch {number}/{len(batches)}", flush=True)
    hook.remove()
    embeddings = torch.empty(len(dataset), captured[0].shape[1])
    embeddings[torch.tensor(order)] = torch.cat(captured)
    torch.save({"keys": keys, "embeddings": embeddings}, cache)
    return embeddings


def train_probe(embeddings, labels, train_indices, args, log, test_indices=()):
    model_args = classification_args(len(CLASSES), args.dropout, args.attention_dropout,
                                     args.head_dropout)
    model, _ = build_classifier(model_args, load_pretrained=False)
    head = model.head.to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate,
                                  betas=tuple(args.betas), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0)
    features = embeddings[train_indices].to(args.device)
    targets = labels[train_indices].to(args.device)
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        head.train()
        order = torch.randperm(len(train_indices), generator=generator).to(args.device)
        loss_sum, correct = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            index = order[start:start + args.batch_size]
            logits = head(features[index])
            loss = F.cross_entropy(logits, targets[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
            optimizer.step()
            loss_sum += loss.item() * len(index)
            correct += (logits.argmax(-1) == targets[index]).sum().item()
        head.eval()
        with torch.no_grad():
            train = (monitor_metrics(head(features).float().cpu(), targets.cpu())
                     if args.monitor == "full" else EMPTY_MONITOR)
            held_out = (monitor_metrics(head(embeddings[list(test_indices)].to(args.device)).float().cpu(),
                                        labels[list(test_indices)])
                        if args.monitor != "none" and len(test_indices) else EMPTY_MONITOR)
        row = history_row(epoch, loss_sum / len(order), scheduler.get_last_lr()[0], None, train, held_out)
        row["train_acc_during_training"] = correct / len(order)
        log.append(row)
        scheduler.step()
    return head.eval()


def prediction_row(record, probabilities, converted):
    y_pred = int(np.argmax(probabilities))
    y_true = CLASSES.index(record["label"])
    row = {"fold": record["fold"], "assembly": record["assembly"], "part_idx": record["part_idx"],
           "y_true": y_true, "y_pred": y_pred, "true_label": record["label"],
           "pred_label": CLASSES[y_pred], "converted": int(converted)}
    row.update({column: float(p) for column, p in zip(PROB_COLUMNS, probabilities)})
    return row


def library_versions():
    import sklearn
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "dgl": dgl.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__,
                "platform": platform.platform()}
    if torch.cuda.is_available():
        versions["cuda"] = torch.version.cuda
        versions["gpu"] = torch.cuda.get_device_name(0)
    return versions


def main():
    args = build_parser().parse_args()
    run_dir = args.out / args.mode / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.shards is not None:
        with (args.shards / "export_meta.json").open() as f:
            exported_max_edges = json.load(f)["max_edges"]
        if exported_max_edges != args.max_edges:
            sys.exit(f"the shards were exported with max_edges={exported_max_edges}, "
                     f"but --max_edges is {args.max_edges}")
        records, samples = load_shards(args.shards)
    else:
        records, samples = load_records(args.data), None
    if len(records) != EXPECTED_UNITS:
        sys.exit(f"{len(records)} preprocessing records, expected {EXPECTED_UNITS}")
    usable = [r for r in records if r["status"] == "ok"]
    unusable = [r for r in records if r not in usable]
    print(f"{len(usable)} units fed to the model, {len(unusable)} not "
          f"({dict(collections.Counter(r['label'] for r in unusable))})", flush=True)
    dataset = RobotDataset(args.data, usable, max_edges=args.max_edges, samples=samples)
    subsampled = [s["key"] for s in dataset.samples if s["subsampled"]]
    print(f"{len(subsampled)} units reduced to at most {args.max_edges} oriented edges", flush=True)
    labels = torch.tensor([s["label"] for s in dataset.samples])
    embeddings = frozen_embeddings(dataset, args) if args.mode == "linear_probe" else None

    fold_info, parameters = {}, {}
    for fold in args.folds:
        fold_file = run_dir / f"fold{fold}_predictions.csv"
        if fold_file.exists():
            print(f"fold {fold}: already done", flush=True)
            continue
        seed_everything(args.seed * 1000 + fold)
        train_indices = [i for i, r in enumerate(usable) if r["fold"] != fold]
        test_indices = [i for i, r in enumerate(usable) if r["fold"] == fold]
        print(f"fold {fold}: train {len(train_indices)} test {len(test_indices)}", flush=True)
        log, fold_started = [], time.time()
        if args.mode == "full_ft":
            model = train_full(dataset, train_indices, args, log, test_indices)
            probabilities = predict(model, dataset, test_indices, args)
            parameters = {"total": count_parameters(model), "trainable": count_parameters(model, True)}
        else:
            head = train_probe(embeddings, labels, train_indices, args, log, test_indices)
            with torch.no_grad():
                probs = F.softmax(head(embeddings[test_indices].to(args.device)), dim=-1).cpu().numpy()
            probabilities = {dataset.samples[i]["key"]: p for i, p in zip(test_indices, probs)}

        # Units that could not be fed to the model get the training class prior
        # (i.e. the majority class) and stay in the evaluation.
        prior = np.bincount(labels[train_indices].numpy(), minlength=len(CLASSES)).astype(float)
        prior /= prior.sum()
        rows = []
        for record in (r for r in records if r["fold"] == fold):
            key = (record["assembly"], record["part_idx"])
            rows.append(prediction_row(record, probabilities.get(key, prior), key in probabilities))
        write_csv(fold_file, rows, PREDICTION_COLUMNS)
        with (run_dir / f"fold{fold}_log.json").open("w") as f:
            json.dump({"seconds": round(time.time() - fold_started, 1), "epochs": log,
                       "n_train": len(train_indices), "n_test_fed": len(test_indices),
                       "n_test_total": len(rows),
                       "train_families": len({family_of(usable[i]["assembly"]) for i in train_indices}),
                       "parameters": parameters}, f, indent=1)

    done = [f for f in sorted(FOLDS) if (run_dir / f"fold{f}_predictions.csv").exists()]
    if done != sorted(FOLDS):
        print(f"folds done so far: {done}; artifacts are written once all five exist")
        return
    rows = []
    histories = {}
    for fold in sorted(FOLDS):
        rows += read_predictions(run_dir / f"fold{fold}_predictions.csv")
        with (run_dir / f"fold{fold}_log.json").open() as f:
            info = json.load(f)
        fold_info[fold] = {k: v for k, v in info.items() if k != "epochs"}
        if info["epochs"] and "val_bal_acc" in info["epochs"][0]:
            histories[fold] = info["epochs"]
    if histories:
        write_curves(run_dir, histories, title=f"{args.mode} seed {args.seed}")

    if args.mode == "full_ft":
        parameters = fold_info[0]["parameters"]
    else:
        probe, _ = build_classifier(classification_args(len(CLASSES), 0, 0, 0), load_pretrained=False)
        parameters = {"total": count_parameters(probe), "trainable": count_parameters(probe.head)}
    run_config = {
        "method": "Brep2Shape (Sun et al., ICML 2026), fine-tuned from the published checkpoint",
        "mode": args.mode,
        "seed": args.seed,
        "arguments": {k: (str(v) if isinstance(v, pathlib.Path) else v) for k, v in vars(args).items()},
        "model_arguments": vars(classification_args(len(CLASSES), args.dropout,
                                                    args.attention_dropout, args.head_dropout)),
        "parameters": parameters,
        "pretrained_checkpoint": pretrain_meta(),
        "loss": "cross entropy, unweighted",
        "optimizer": "AdamW, cosine annealing per epoch to 0",
        "model_selection": "none: fixed epoch budget, model of the last epoch",
        "evaluation_unit": "merged part (bearing sub-solids processed as one compound)",
        "units_total": len(records),
        "units_fed_to_model": len(usable),
        "units_not_fed": [{"assembly": r["assembly"], "part_idx": r["part_idx"], "label": r["label"],
                           "reason": r["error"]} for r in unusable],
        "units_face_subsampled": [
            {"assembly": r["assembly"], "part_idx": r["part_idx"], "label": r["label"],
             "n_edges": r["n_edges"], "n_faces": r["n_faces"]}
            for r in usable if (r["assembly"], r["part_idx"]) in set(subsampled)],
        "per_fold": fold_info,
        "seconds_this_call": round(time.time() - started, 1),
        "seconds_training_all_folds": round(sum(v["seconds"] for v in fold_info.values()), 1),
        "device": args.device,
        "dgl": getattr(dgl, "__version__", "?"),
        "versions": library_versions(),
    }
    for line in write_artifacts(run_dir, rows, run_config):
        print(line)


if __name__ == "__main__":
    main()
