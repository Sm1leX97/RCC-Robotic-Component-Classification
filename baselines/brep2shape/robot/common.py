"""Shared, fixed definitions for the robot-dataset comparison.

Everything in here is prescribed by the comparison protocol (classes, design
families, test folds, evaluation unit) and must not be changed per run.
"""
import csv
import json
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
ASSEMBLIES_DIR = REPO / "Assemblies"

# Alphabetical, identical to the index order of the heterogeneous GNN side.
CLASSES = [
    "bearing", "engine", "gear", "housing", "link",
    "nut", "screw", "shaft", "undefined", "washer",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Taxonomy merges of the existing pipeline (scripts/build_param_graph.py).
LABEL_MAP = {
    "engine housing": "engine",
    "enginehousing": "engine",
    "engine_housing": "engine",
    "belt": "undefined",
}

FAMILIES = {
    "Arm_V2": "Arm",
    "Arm_V2.5": "Arm",
    "small-scara_STS3215": "small-scara",
    "small-scara_nema17": "small-scara",
    "small-scara_rds312": "small-scara",
    "small-scara_robot": "small-scara",
    "servo-mg90s": "servo",
    "servo-rcxaz-9g": "servo",
}

# Test assemblies per fold, taken over verbatim; everything else is training.
FOLDS = {
    0: ["BetaBots-Robot-Arm-Project"],
    1: ["4-dof-robot-arm", "controlled-stacking", "servo-mg90s", "servo-rcxaz-9g"],
    2: ["6-axis-robot-V2", "Arm_V2", "Arm_V2.5", "ERA-Robotic",
        "small-scara_STS3215", "small-scara_nema17", "small-scara_rds312",
        "small-scara_robot"],
    3: ["6-DOF-skinny", "6-axis-stepper", "Dummy-Robot", "Thor"],
    4: ["Self-driving_car", "kraken", "reBot-DevArm"],
}
EXPECTED_FOLD_SIZES = {0: 581, 1: 526, 2: 523, 3: 526, 4: 537}
EXPECTED_CLASS_COUNTS = {
    "screw": 1148, "undefined": 261, "nut": 250, "bearing": 190, "gear": 175,
    "washer": 159, "engine": 155, "link": 151, "housing": 110, "shaft": 94,
}
EXPECTED_UNITS = 2693
STEP_SUFFIXES = {".step", ".stp"}


def family_of(assembly: str) -> str:
    return FAMILIES.get(assembly, assembly)


def fold_of(assembly: str) -> int:
    for fold, names in FOLDS.items():
        if assembly in names:
            return fold
    raise KeyError(f"Assembly {assembly!r} is not assigned to a fold")


def list_assemblies() -> list[str]:
    return sorted(p.name for p in ASSEMBLIES_DIR.iterdir() if p.is_dir())


def find_step(assembly: str) -> pathlib.Path:
    hits = [p for p in (ASSEMBLIES_DIR / assembly).iterdir()
            if p.is_file() and p.suffix.lower() in STEP_SUFFIXES]
    if len(hits) != 1:
        raise RuntimeError(f"{assembly}: expected one STEP file, found {hits}")
    return hits[0]


def find_csv(assembly: str) -> pathlib.Path:
    hits = [p for p in (ASSEMBLIES_DIR / assembly).iterdir()
            if p.is_file() and p.suffix.lower() == ".csv"]
    if len(hits) != 1:
        raise RuntimeError(f"{assembly}: expected one label CSV, found {hits}")
    return hits[0]


def canonical_label(raw: str) -> str:
    label = LABEL_MAP.get(raw.strip().lower(), raw.strip().lower())
    return label if label in CLASS_TO_IDX else "undefined"


def read_raw_labels(assembly: str) -> dict[int, dict]:
    """Return {raw_solid_index: {"label", "raw_label"}} from the label CSV.

    The delimiter is detected per file and columns are chosen by name.
    """
    path = find_csv(assembly)
    text = path.read_text(encoding="utf-8-sig")
    header = text.splitlines()[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    rows = list(csv.reader(text.splitlines(), delimiter=delimiter, skipinitialspace=True))
    columns = [c.strip().lower() for c in rows[0]]
    part_col = next(i for i, c in enumerate(columns) if c in ("part_name", "object"))
    label_col = columns.index("label")

    labels = {}
    for row in rows[1:]:
        if len(row) <= part_col:
            continue
        index = row[part_col].strip().replace("Part", "").replace("part", "").strip()
        if not index.isdigit():
            continue
        raw = row[label_col].strip() if len(row) > label_col else ""
        if int(index) in labels:
            raise RuntimeError(f"{assembly}: duplicate CSV row for Part{index}")
        labels[int(index)] = {"label": canonical_label(raw), "raw_label": raw}
    return labels


def read_part_map(assembly: str) -> dict:
    with (ASSEMBLIES_DIR / assembly / "processed" / "part_map.json").open() as f:
        part_map = json.load(f)
    part_map["old_to_new"] = {int(k): int(v) for k, v in part_map["old_to_new"].items()}
    return part_map


def merged_units(assembly: str) -> list[dict]:
    """One record per evaluation unit (merged part) of an assembly."""
    raw_labels = read_raw_labels(assembly)
    part_map = read_part_map(assembly)
    members: dict[int, list[int]] = {}
    for raw, merged in part_map["old_to_new"].items():
        members.setdefault(merged, []).append(raw)

    units = []
    for merged in range(part_map["n_merged"]):
        raws = sorted(members[merged])
        # A raw solid without a CSV row is 'undefined', as in the existing pipeline.
        labels = {raw_labels[r]["label"] if r in raw_labels else "undefined" for r in raws}
        if len(labels) != 1:
            raise RuntimeError(f"{assembly} part {merged}: mixed labels {labels}")
        units.append({
            "assembly": assembly,
            "part_idx": merged,
            "raw_indices": raws,
            "label": labels.pop(),
            "fold": fold_of(assembly),
            "family": family_of(assembly),
        })
    return units


def reference_units() -> list[dict]:
    """All evaluation units: from Assemblies/ if present, else from units.json.

    On Kaggle only the export is available; BREP2SHAPE_UNITS_JSON points to the
    units.json written by robot/export_kaggle.py.
    """
    if ASSEMBLIES_DIR.is_dir():
        return [u for a in list_assemblies() for u in merged_units(a)]
    with open(os.environ["BREP2SHAPE_UNITS_JSON"]) as f:
        return json.load(f)
