"""Export the published Lightning checkpoint to a plain state dict plus metadata.

`last.ckpt` pickles an argparse.Namespace, which torch < 2.4 (the pinned
training environment uses 2.2.1) cannot load with weights_only=True. This
script needs torch >= 2.4, loads the file safely, and writes
    checkpoints/pretrain_state_dict.pt   tensors only
    checkpoints/pretrain_meta.json       provenance and pretraining arguments
"""
import argparse
import hashlib
import json
import pathlib

import torch

from robot.common import REPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=pathlib.Path, default=REPO / "last.ckpt")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "checkpoints")
    args = parser.parse_args()

    torch.serialization.add_safe_globals([argparse.Namespace, pathlib.PosixPath])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = dict(checkpoint["state_dict"])
    hparams = checkpoint["hyper_parameters"]
    hparams = vars(hparams["args"]) if "args" in hparams else dict(hparams)

    modules = {}
    for key, value in state_dict.items():
        name = key.split(".")[1]
        modules[name] = modules.get(name, 0) + value.numel()
    meta = {
        "source": "https://drive.google.com/drive/folders/1ACt3WZESkKM-UnAyFbN9PoOciDaUXuq4 "
                  "(link from the Brep2Shape README, commit ffb578a)",
        "file_name": args.checkpoint.name,
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "size_bytes": args.checkpoint.stat().st_size,
        "epoch": checkpoint["epoch"],
        "global_step": checkpoint["global_step"],
        "pytorch_lightning_version": checkpoint["pytorch-lightning_version"],
        "state_dict_entries_per_module_incl_buffers": modules,
        "pretrain_args": {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v))
                          for k, v in sorted(hparams.items())},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, args.out / "pretrain_state_dict.pt")
    with (args.out / "pretrain_meta.json").open("w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({k: meta[k] for k in ("sha256", "epoch", "global_step")}, indent=2))


if __name__ == "__main__":
    main()
