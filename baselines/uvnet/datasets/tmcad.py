"""
Dataset for the TMCAD mechanical-parts corpus produced by
``process.tmcad_to_graphs`` — used to PRETRAIN the UV-Net classifier on
in-domain mechanical geometry (10 classes) before fine-tuning on the robot parts.

Same on-disk format as SolidLetters / RobotParts (per-solid DGL ``.bin`` graphs,
7-channel face UV-grids, 6-channel edge UV-grids). Labels come from
``labels.json``; splits from ``train.txt`` / ``val.txt`` / ``test.txt``
(stratified by class), read directly (no internal re-splitting).
"""
import json
import pathlib

import torch

from datasets.base import BaseDataset

TMCAD_CLASSES = [
    "bearing",
    "bolt_screw",
    "bracket",
    "coupling",
    "flange",
    "gear",
    "nut",
    "pulley",
    "shaft",
    "spring",
]


class TMCAD(BaseDataset):
    @staticmethod
    def num_classes():
        return len(TMCAD_CLASSES)

    def __init__(
        self,
        root_dir,
        split="train",
        center_and_scale=True,
        random_rotate=False,
        split_dir=None,
    ):
        assert split in ("train", "val", "test")
        path = pathlib.Path(root_dir)
        self.random_rotate = random_rotate

        self.labels_map = json.loads((path / "labels.json").read_text())

        # Split .txt files may live in a separate dataset (e.g. a small
        # `uvnet_splits` Kaggle dataset) while the .bin graphs stay in
        # `root_dir`. If split_dir is given, read {split}.txt from there;
        # otherwise fall back to root_dir (original behaviour).
        splits_path = pathlib.Path(split_dir) if split_dir else path
        with open(splits_path / f"{split}.txt", "r") as f:
            stems = [x.strip() for x in f.readlines() if x.strip()]
        file_paths = [path / f"{stem}.bin" for stem in stems]

        print(f"Loading {split} data ({len(file_paths)} models)...")
        self.load_graphs(file_paths, center_and_scale)
        print("Done loading {} files".format(len(self.data)))

    def load_one_graph(self, file_path):
        sample = super().load_one_graph(file_path)
        sample["label"] = torch.tensor([self.labels_map[file_path.stem]]).long()
        return sample

    def _collate(self, batch):
        collated = super()._collate(batch)
        collated["label"] = torch.cat([x["label"] for x in batch], dim=0)
        return collated
