"""
Convert the TMCAD dataset (single-part mechanical STEP models, organised in one
folder per class) into UV-Net's DGL graph format — the SAME format used for
SolidLetters and the robot parts — plus labels and stratified train/val/test
splits, so it can be used to PRETRAIN the UV-Net classifier.

Input layout (one folder per class; `bolt_screw` has bolt/ and screw/ subdirs)::

    TMCAD/
        bearing/1.stp 2.stp ...
        bolt_screw/bolt/*.stp   bolt_screw/screw/*.stp
        bracket/  coupling/  flange/  gear/  nut/  pulley/  shaft/  spring/

Each `.stp` is a single solid → one UV-Net graph (reuses the repo's own
``process.solid_to_graph.build_graph``, identical UV-grid + edge-attr format).
The class is the TOP-LEVEL folder name; output .bin files are named
``<class>__<relative_path>.bin`` (path-flattened) to keep names unique
(file numbers repeat across classes).

Outputs (into ``--output``)::

    <class>__....bin        # one graph per usable model
    labels.json             # {bin_stem: class_index}   (0..9)
    class_names.json        # the 10 TMCAD class names, in index order
    train.txt / val.txt / test.txt   # stratified-by-class splits (seed 42)
    conversion_report.json

Usage::

    python -m process.tmcad_to_graphs TMCAD ./tmcad_graphs
    python -m process.tmcad_to_graphs TMCAD ./tmcad_graphs --num_processes 8
"""
import argparse
import json
import pathlib
import random
import signal
import traceback
from collections import Counter, defaultdict
from itertools import repeat
from multiprocessing.pool import Pool

from tqdm import tqdm

# Fixed class order (index == position). Folder names as they appear in TMCAD.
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
CLASS_TO_IDX = {c: i for i, c in enumerate(TMCAD_CLASSES)}


def _stem_for(stp_path: pathlib.Path, cls_dir: pathlib.Path, cls: str) -> str:
    """Unique, path-flattened stem, e.g. bearing__1 or bolt_screw__bolt__12."""
    rel = stp_path.relative_to(cls_dir).with_suffix("")
    return "__".join([cls, *rel.parts])


def process_one(arguments):
    stp_path, cls, bin_stem, output, curv_u, surf_u, surf_v = arguments
    try:
        import dgl
        from occwl.io import load_step
        from process.solid_to_graph import build_graph

        solids = load_step(stp_path)
        if not solids:
            return (bin_stem, cls, "error:no_solid")
        solid = solids[0]
        # Single parts can still carry a transform depending on how they were
        # exported; occwl 3.0 refuses to sample a transformed face.
        try:
            solid.set_transform_to_identity()
        except Exception:
            pass
        graph = build_graph(solid, curv_u, surf_u, surf_v)
        if graph.num_edges() == 0 or graph.edata["x"].size(0) == 0:
            return (bin_stem, cls, "error:no_edges")
        dgl.data.utils.save_graphs(
            str(pathlib.Path(output).joinpath(bin_stem + ".bin")), [graph]
        )
        return (bin_stem, cls, "ok")
    except Exception as exc:  # noqa: BLE001
        return (bin_stem, cls, f"error:{exc}")


def initializer():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def make_splits(labels, class_names, seed, val_frac, test_frac):
    by_cls = defaultdict(list)
    for stem, idx in labels.items():
        by_cls[idx].append(stem)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for idx, stems in by_cls.items():
        stems = sorted(stems)
        rng.shuffle(stems)
        n = len(stems)
        n_test = max(1, round(n * test_frac))
        n_val = max(1, round(n * val_frac))
        n_val = min(n_val, n - n_test - 1)
        split["test"].extend(stems[:n_test])
        split["val"].extend(stems[n_test:n_test + n_val])
        split["train"].extend(stems[n_test + n_val:])
    for k in split:
        split[k].sort()
    return split


def process(args):
    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Collect (stp, class, bin_stem) for every model.
    jobs = []
    for cls in TMCAD_CLASSES:
        cls_dir = input_path / cls
        if not cls_dir.exists():
            print(f"WARNING: class folder missing: {cls_dir}")
            continue
        for stp in sorted(cls_dir.rglob("*.stp")) + sorted(cls_dir.rglob("*.step")):
            jobs.append((stp, cls, _stem_for(stp, cls_dir, cls)))
    print(f"Found {len(jobs)} STEP models across {len(TMCAD_CLASSES)} classes")

    args_iter = [
        (stp, cls, stem, str(output_path), args.curv_u_samples,
         args.surf_u_samples, args.surf_v_samples)
        for (stp, cls, stem) in jobs
    ]

    results = []
    pool = Pool(processes=args.num_processes, initializer=initializer)
    try:
        for r in tqdm(pool.imap_unordered(process_one, args_iter), total=len(args_iter)):
            results.append(r)
    except KeyboardInterrupt:
        pool.terminate()
        pool.join()
    else:
        pool.close()
        pool.join()

    labels = {}
    failures = []
    for bin_stem, cls, status in results:
        if status == "ok":
            labels[bin_stem] = CLASS_TO_IDX[cls]
        else:
            failures.append({"stem": bin_stem, "class": cls, "status": status})

    with open(output_path / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)
    with open(output_path / "class_names.json", "w") as f:
        json.dump(TMCAD_CLASSES, f, indent=2)

    split = make_splits(labels, TMCAD_CLASSES, args.seed, args.val_frac, args.test_frac)
    for name, stems in split.items():
        with open(output_path / f"{name}.txt", "w") as f:
            f.write("\n".join(stems) + ("\n" if stems else ""))

    report = {
        "total_models": len(jobs),
        "written": len(labels),
        "failed": len(failures),
        "per_class_written": {c: 0 for c in TMCAD_CLASSES},
        "parts_per_split": {k: len(v) for k, v in split.items()},
        "failures": failures[:200],
    }
    for idx in labels.values():
        report["per_class_written"][TMCAD_CLASSES[idx]] += 1
    with open(output_path / "conversion_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ TMCAD conversion summary ================")
    print(f"written: {len(labels)}/{len(jobs)}   failed: {len(failures)}")
    print("per-class written:")
    for c in TMCAD_CLASSES:
        print(f"  {c:>11s}: {report['per_class_written'][c]}")
    print("split sizes (stratified by class, seed "
          f"{args.seed}): {report['parts_per_split']}")
    if failures:
        print(f"NOTE: {len(failures)} models failed (see conversion_report.json)")
    print("Outputs written to", output_path)


def main():
    parser = argparse.ArgumentParser(
        "Convert the TMCAD dataset to UV-Net DGL graphs + labels + splits"
    )
    parser.add_argument("input", type=str, help="Root TMCAD folder (one subfolder per class)")
    parser.add_argument("output", type=str, help="Output folder for .bin graphs + splits")
    parser.add_argument("--curv_u_samples", type=int, default=10)
    parser.add_argument("--surf_u_samples", type=int, default=10)
    parser.add_argument("--surf_v_samples", type=int, default=10)
    parser.add_argument("--num_processes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)
    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
