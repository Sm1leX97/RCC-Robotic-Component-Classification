"""Export everything the training needs into DGL-free files for Kaggle.

    python -m robot.export_kaggle [--max_edges 4000]

Writes kaggle/brep2shape-robot-data/ (upload as one Kaggle dataset):
    shard_XX.pt          preprocessed samples, exactly what robot.train feeds
                         to the model (normalized, capped, large parts reduced)
    records.json         preprocessing record of every evaluation unit
    units.json           reference list of all 2693 units (for verify_run)
    pretrain_state_dict.pt, pretrain_meta.json   the published checkpoint
    export_meta.json     max_edges and file checksums
and kaggle/brep2shape-robot-code/ (upload as a second dataset): the code.
Run in the `brep2shape` environment, which has DGL to read the local graphs.
"""
import argparse
import hashlib
import json
import pathlib
import shutil

import torch

from robot.common import REPO, list_assemblies, merged_units
from robot.dataset import load_records, load_sample, to_portable

SHARD_BYTES = 900e6
CODE_DIRS = ("models", "robot", "utils", "datasets")


def sample_bytes(sample):
    return sum(v.numel() * v.element_size() for v in sample.values() if torch.is_tensor(v))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, default=REPO / "data" / "robot")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "kaggle")
    parser.add_argument("--max_edges", type=int, default=4000)
    args = parser.parse_args()

    data_out = args.out / "brep2shape-robot-data"
    code_out = args.out / "brep2shape-robot-code"
    data_out.mkdir(parents=True, exist_ok=True)

    records = load_records(args.data)
    shard, size, index = [], 0.0, 0
    for number, record in enumerate(records):
        if record["status"] != "ok":
            continue
        sample = to_portable(load_sample(args.data, record, max_edges=args.max_edges))
        shard.append(sample)
        size += sample_bytes(sample)
        if size > SHARD_BYTES:
            torch.save(shard, data_out / f"shard_{index:02d}.pt")
            print(f"shard {index}: {len(shard)} samples, {size / 1e6:.0f} MB "
                  f"({number + 1}/{len(records)})", flush=True)
            shard, size, index = [], 0.0, index + 1
    if shard:
        torch.save(shard, data_out / f"shard_{index:02d}.pt")
        print(f"shard {index}: {len(shard)} samples, {size / 1e6:.0f} MB", flush=True)

    with (data_out / "records.json").open("w") as f:
        json.dump(records, f)
    units = [{k: u[k] for k in ("assembly", "part_idx", "label", "fold", "family", "raw_indices")}
             for a in list_assemblies() for u in merged_units(a)]
    with (data_out / "units.json").open("w") as f:
        json.dump(units, f)
    for name in ("pretrain_state_dict.pt", "pretrain_meta.json"):
        shutil.copy(REPO / "checkpoints" / name, data_out / name)
    files = sorted(p.name for p in data_out.iterdir() if p.name != "export_meta.json")
    with (data_out / "export_meta.json").open("w") as f:
        json.dump({"max_edges": args.max_edges, "n_records": len(records),
                   "sha256": {name: sha256(data_out / name) for name in files}}, f, indent=1)

    if code_out.exists():
        shutil.rmtree(code_out)
    for name in CODE_DIRS:
        shutil.copytree(REPO / name, code_out / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    print(f"wrote {data_out} and {code_out}")


if __name__ == "__main__":
    main()
