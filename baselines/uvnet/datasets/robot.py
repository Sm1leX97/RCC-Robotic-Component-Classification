"""
Dataset for the robot CAD parts produced by ``process.assembly_to_graphs`` +
``process.make_grouped_splits``.

Same on-disk format as SolidLetters (per-solid DGL ``.bin`` graphs with 7-channel
face UV-grids and 6-channel edge UV-grids), but:

* 10 fixed classes (screw, nut, gear, bearing, housing, engine, link, washer,
  shaft, undefined), in that exact order (index 0..9).
* Labels come from ``labels.json`` (written by the splitter), not the filename.
* Splits come from ``train.txt`` / ``val.txt`` / ``test.txt`` (grouped by
  assembly), which list bin-stems directly. No internal re-splitting is done, so
  the grouped (no-leakage) split is preserved exactly.
"""
import json
import pathlib

import torch

from datasets.base import BaseDataset

CLASS_NAMES = [
    "screw",
    "nut",
    "gear",
    "bearing",
    "housing",
    "engine",
    "link",
    "washer",
    "shaft",
    "undefined",
]


class RobotParts(BaseDataset):
    @staticmethod
    def num_classes():
        return len(CLASS_NAMES)

    def __init__(
        self,
        root_dir,
        split="train",
        center_and_scale=True,
        random_rotate=False,
        split_dir=None,
    ):
        # split is any name with a matching {split}.txt (train/val/test/pool/...).
        path = pathlib.Path(root_dir)
        self.random_rotate = random_rotate

        self.labels_map = json.loads((path / "labels.json").read_text())

        # split_dir lets a cross-validation fold supply its own {split}.txt while
        # the .bin graphs and labels.json stay in root_dir.
        split_base = pathlib.Path(split_dir) if split_dir else path
        split_file = split_base / f"{split}.txt"
        with open(split_file, "r") as f:
            stems = [x.strip() for x in f.readlines() if x.strip()]
        file_paths = [path / f"{stem}.bin" for stem in stems]

        print(f"Loading {split} data ({len(file_paths)} parts)...")
        self.load_graphs(file_paths, center_and_scale)
        print("Done loading {} files".format(len(self.data)))

    def load_one_graph(self, file_path):
        sample = super().load_one_graph(file_path)
        label_idx = self.labels_map[file_path.stem]
        sample["label"] = torch.tensor([label_idx]).long()
        return sample

    def _collate(self, batch):
        collated = super()._collate(batch)
        collated["label"] = torch.cat([x["label"] for x in batch], dim=0)
        return collated
