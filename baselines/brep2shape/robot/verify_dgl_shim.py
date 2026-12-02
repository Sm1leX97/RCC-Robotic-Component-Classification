"""Check that the Kaggle path (shards + DGL stand-in) gives the model outputs of the local path.

    python -m robot.verify_dgl_shim

Runs itself twice in subprocesses: once with real DGL on data/robot, once with
BREP2SHAPE_FORCE_DGL_SHIM=1 on the Kaggle shards. Both use the pretrained
encoders and a seeded head in eval mode, and the same units (the 40 smallest
per fold plus every unit reduced by max_edges), batched in groups of eight.
Also compares one training step (loss and gradient norm) in train mode with
dropout disabled.
"""
import json
import os
import pathlib
import subprocess
import sys

import torch

from robot.common import REPO

OUT = REPO / "runs" / "dgl_shim_check"


def run(backend):
    from robot.common import CLASSES
    from robot.dataset import RobotDataset, collate, load_records, load_shards
    from robot.model import build_classifier, classification_args

    if backend == "dgl":
        records = [r for r in load_records(REPO / "data" / "robot") if r["status"] == "ok"]
        chosen = select(records)
        dataset = RobotDataset(REPO / "data" / "robot", chosen, max_edges=4000)
    else:
        records, samples = load_shards(REPO / "kaggle" / "brep2shape-robot-data")
        by_key = {s["key"]: s for s in samples}
        chosen = select([r for r in records if r["status"] == "ok"])
        dataset = RobotDataset(None, None, samples=[by_key[(r["assembly"], r["part_idx"])] for r in chosen])

    torch.manual_seed(0)
    model, _ = build_classifier(classification_args(len(CLASSES), 0.0, 0.0, 0.0))
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(dataset), 8):
            batch = collate(dataset.samples[start:start + 8])
            logits.append(model({"graph": batch["graph"], "line_graph": batch["line_graph"]}))
    model.train()
    batch = collate(dataset.samples[:8])
    loss = torch.nn.functional.cross_entropy(
        model({"graph": batch["graph"], "line_graph": batch["line_graph"]}), batch["label"])
    loss.backward()
    grad_norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None))
    torch.save({"keys": [s["key"] for s in dataset.samples], "logits": torch.cat(logits),
                "loss": loss.item(), "grad_norm": grad_norm.item()}, OUT / f"{backend}.pt")


def select(records):
    chosen = []
    for fold in range(5):
        in_fold = sorted((r for r in records if r["fold"] == fold), key=lambda r: r["n_edges"])
        chosen += in_fold[:40]
    chosen += [r for r in records if r["n_edges"] > 4000]
    return chosen


def main():
    if len(sys.argv) > 1:
        run(sys.argv[1])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for backend, env in (("dgl", {}), ("shim", {"BREP2SHAPE_FORCE_DGL_SHIM": "1"})):
        subprocess.run([sys.executable, "-m", "robot.verify_dgl_shim", backend],
                       env={**os.environ, **env}, check=True, cwd=REPO)
    a, b = torch.load(OUT / "dgl.pt"), torch.load(OUT / "shim.pt")
    same_keys = a["keys"] == b["keys"]
    max_diff = (a["logits"] - b["logits"]).abs().max().item()
    same_argmax = (a["logits"].argmax(1) == b["logits"].argmax(1)).float().mean().item()
    result = {"units": len(a["keys"]), "same_units": same_keys, "max_abs_logit_difference": max_diff,
              "argmax_agreement": same_argmax, "loss": [a["loss"], b["loss"]],
              "grad_norm": [a["grad_norm"], b["grad_norm"]]}
    print(json.dumps(result, indent=1))
    with (OUT / "result.json").open("w") as f:
        json.dump(result, f, indent=1)
    ok = same_keys and max_diff < 1e-3 and abs(a["grad_norm"] - b["grad_norm"]) < 1e-3 * a["grad_norm"]
    print("RESULT:", "equivalent" if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
