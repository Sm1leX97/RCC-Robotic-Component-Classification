"""
Split multi-part assembly STEP files into individual solids and convert each
solid into UV-Net's DGL graph format (the *same* format behind
``graph_with_eattr``), reusing ``process.solid_to_graph.build_graph`` unchanged
so the resulting ``.bin`` files carry identical node/edge UV-grid features
(7-channel faces, 6-channel edges).

Directory layout expected (one subfolder per assembly)::

    Assemblies/
        <assembly_name>/
            <something>.step        # a single multi-solid assembly STEP
            <something>.csv         # per-part labels (see below)

Labels CSV format (delimiter auto-detected, ``,`` or ``;``)::

    Object,Label,<optional free-text note>
    Part0,link,base
    Part1,housing,
    ...

Row *i* (``Part{i}``) is assumed to correspond to the *i*-th solid returned by
``occwl.io.load_step``.  This ordering assumption is the one unavoidable risk in
the whole pipeline, so it is checked explicitly: if the number of solids in the
STEP does not match the number of label rows, the assembly is **skipped and
reported** rather than silently mislabelled (per the project constraints).

Outputs (into ``--output``)::

    <assembly_slug>__part<idx>.bin   # one DGL graph per usable solid
    labels.json                      # {bin_stem: class_index}   (0..9)
    assembly_map.json                # {bin_stem: assembly_slug} for grouped splits
    conversion_report.json           # per-assembly stats / skips / warnings

Usage::

    python -m process.assembly_to_graphs Assemblies ./robot_graphs
    python -m process.assembly_to_graphs Assemblies ./robot_graphs --num_processes 4
"""
import argparse
import csv
import json
import pathlib
import re
import traceback

# NOTE: occwl / dgl / process.solid_to_graph are imported lazily inside the
# functions that need them, so this module (and its pure label-parsing helpers)
# can be imported and unit-tested in an environment without the heavy CAD stack.

# Fixed class order requested for the robot data: index == position in this list.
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
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

STEP_SUFFIXES = {".step", ".stp"}


def _slugify(name: str) -> str:
    """Make an assembly folder name safe for use in a filename."""
    slug = re.sub(r"[^0-9A-Za-z._-]+", "-", name.strip())
    return slug.strip("-._") or "assembly"


def _find_step_and_csv(assembly_dir: pathlib.Path):
    """Locate the (single) STEP file and the labels CSV inside an assembly dir.

    We match by extension rather than by name because the naming is
    inconsistent across assemblies (``Assembly.step``, ``<name>.STEP``,
    ``<name>_Assembly.step`` ...).
    """
    step_files, csv_files = [], []
    for p in sorted(assembly_dir.iterdir()):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in STEP_SUFFIXES:
            step_files.append(p)
        elif suffix == ".csv":
            csv_files.append(p)
    return step_files, csv_files


def _sniff_delimiter(sample: str) -> str:
    """Pick ',' or ';' based on which appears in the first data-bearing line."""
    for line in sample.splitlines():
        if not line.strip():
            continue
        semi = line.count(";")
        comma = line.count(",")
        # Header or first row is enough to disambiguate the two formats we see.
        return ";" if semi > comma else ","
    return ","


def _load_labels(csv_path: pathlib.Path):
    """Return a list of class indices ordered by Part index (Part0, Part1, ...).

    Returns (labels_by_index, warnings). ``labels_by_index[i]`` is the class
    index for ``Part{i}``. Unknown label strings are reported and mapped to
    ``undefined``.
    """
    warnings = []
    text = csv_path.read_text(encoding="utf-8-sig", errors="replace")
    delimiter = _sniff_delimiter(text)
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter))

    part_to_label = {}
    for row in rows:
        if len(row) < 2:
            continue
        obj = row[0].strip()
        label = row[1].strip().lower()
        m = re.fullmatch(r"[Pp]art\s*(\d+)", obj)
        if m is None:
            # Header row ("Object") or blank/garbage -> skip.
            continue
        idx = int(m.group(1))
        if label not in CLASS_TO_IDX:
            warnings.append(f"unknown label '{label}' for {obj} -> mapped to 'undefined'")
            label = "undefined"
        part_to_label[idx] = CLASS_TO_IDX[label]

    if not part_to_label:
        return None, ["no valid Part rows parsed"]

    max_idx = max(part_to_label)
    labels_by_index = []
    for i in range(max_idx + 1):
        if i not in part_to_label:
            warnings.append(f"missing label row for Part{i} -> mapped to 'undefined'")
            labels_by_index.append(CLASS_TO_IDX["undefined"])
        else:
            labels_by_index.append(part_to_label[i])
    return labels_by_index, warnings


def process_assembly(assembly_dir: pathlib.Path, output_dir: pathlib.Path,
                     curv_u, surf_u, surf_v):
    """Process one assembly folder. Returns a report dict (never raises)."""
    slug = _slugify(assembly_dir.name)
    report = {
        "assembly": assembly_dir.name,
        "slug": slug,
        "status": "ok",
        "num_solids": None,
        "num_label_rows": None,
        "num_written": 0,
        "skipped_solids": [],
        "warnings": [],
        "records": [],  # list of (bin_stem, class_index)
    }
    try:
        import dgl
        from occwl.io import load_step
        from process.solid_to_graph import build_graph

        step_files, csv_files = _find_step_and_csv(assembly_dir)
        if len(step_files) == 0:
            report["status"] = "skipped:no_step"
            return report
        if len(csv_files) == 0:
            report["status"] = "skipped:no_csv"
            return report
        if len(step_files) > 1:
            report["warnings"].append(
                f"multiple STEP files found, using '{step_files[0].name}'"
            )
        if len(csv_files) > 1:
            report["warnings"].append(
                f"multiple CSV files found, using '{csv_files[0].name}'"
            )
        step_path, csv_path = step_files[0], csv_files[0]

        labels_by_index, lwarn = _load_labels(csv_path)
        report["warnings"].extend(lwarn)
        if labels_by_index is None:
            report["status"] = "skipped:unparsable_labels"
            return report
        report["num_label_rows"] = len(labels_by_index)

        solids = load_step(step_path)
        report["num_solids"] = len(solids)

        # The critical ordering/count check: refuse to guess if they disagree.
        if len(solids) != len(labels_by_index):
            report["status"] = "skipped:count_mismatch"
            report["warnings"].append(
                f"{len(solids)} solids != {len(labels_by_index)} label rows; "
                "part->label index alignment cannot be trusted"
            )
            return report

        for idx, (solid, cls_idx) in enumerate(zip(solids, labels_by_index)):
            bin_stem = f"{slug}__part{idx}"
            try:
                # Assembly parts carry a placement transform; occwl refuses to
                # sample a transformed face. Reset each part to its canonical
                # (local) frame — the arbitrary assembly placement is noise for
                # part classification, and center_and_scale normalises anyway.
                solid.set_transform_to_identity()
                graph = build_graph(solid, curv_u, surf_u, surf_v)
            except Exception as exc:  # noqa: BLE001 - keep going on bad solids
                report["skipped_solids"].append(
                    {"part": idx, "reason": f"build_graph error: {exc}"}
                )
                continue
            # Mirror BaseDataset's guard: graphs with no edges are unusable.
            if graph.num_edges() == 0 or graph.edata["x"].size(0) == 0:
                report["skipped_solids"].append(
                    {"part": idx, "reason": "no usable edges"}
                )
                continue
            dgl.data.utils.save_graphs(
                str(output_dir.joinpath(bin_stem + ".bin")), [graph]
            )
            report["records"].append((bin_stem, int(cls_idx)))
            report["num_written"] += 1
    except Exception as exc:  # noqa: BLE001
        report["status"] = f"error:{exc}"
        report["warnings"].append(traceback.format_exc())
    return report


def process(args):
    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    assembly_dirs = sorted(p for p in input_path.iterdir() if p.is_dir())
    print(f"Found {len(assembly_dirs)} assembly folders under {input_path}")

    labels = {}          # bin_stem -> class index
    assembly_map = {}    # bin_stem -> assembly slug
    reports = []
    for adir in assembly_dirs:
        print(f"  processing {adir.name} ...", flush=True)
        rep = process_assembly(
            adir, output_path, args.curv_u_samples, args.surf_u_samples, args.surf_v_samples
        )
        for bin_stem, cls_idx in rep.pop("records"):
            labels[bin_stem] = cls_idx
            assembly_map[bin_stem] = rep["slug"]
        reports.append(rep)
        print(
            f"    -> status={rep['status']} solids={rep['num_solids']} "
            f"labels={rep['num_label_rows']} written={rep['num_written']}"
        )

    with open(output_path / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)
    with open(output_path / "assembly_map.json", "w") as f:
        json.dump(assembly_map, f, indent=2)
    with open(output_path / "class_names.json", "w") as f:
        json.dump(CLASS_NAMES, f, indent=2)
    with open(output_path / "conversion_report.json", "w") as f:
        json.dump(reports, f, indent=2)

    # Summary
    n_ok = sum(1 for r in reports if r["status"] == "ok")
    n_parts = len(labels)
    print("\n================ Conversion summary ================")
    print(f"assemblies ok: {n_ok}/{len(reports)}   parts written: {n_parts}")
    per_class = {name: 0 for name in CLASS_NAMES}
    for cls_idx in labels.values():
        per_class[CLASS_NAMES[cls_idx]] += 1
    print("per-class part counts:")
    for name in CLASS_NAMES:
        print(f"  {name:>10s}: {per_class[name]}")
    skipped = [r for r in reports if r["status"] != "ok"]
    if skipped:
        print("\nSKIPPED / PROBLEM assemblies (need attention):")
        for r in skipped:
            print(f"  {r['assembly']}: {r['status']}")
    print("labels.json / assembly_map.json / conversion_report.json written to",
          output_path)


def main():
    parser = argparse.ArgumentParser(
        "Split assembly STEP files into per-part UV-Net DGL graphs with labels"
    )
    parser.add_argument("input", type=str, help="Root folder containing assembly subfolders")
    parser.add_argument("output", type=str, help="Output folder for per-part .bin graphs")
    parser.add_argument("--curv_u_samples", type=int, default=10)
    parser.add_argument("--surf_u_samples", type=int, default=10)
    parser.add_argument("--surf_v_samples", type=int, default=10)
    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
