#!/usr/bin/env python3
"""
number_bearing_csvs.py

One-off helper: assign a bearing index to every bearing SUB-PART row in the
assembly label CSVs, so that compute_bearing_groups() / merge_bearing_solids()
in step_pipeline.py can collapse the sub-parts into one graph node.

    Part203,bearing,innerRIng      Part203,bearing,innerRIng2
    Part204,bearing,outerRing  →   Part204,bearing,outerRing2
    Part205,bearing,roller         Part205,bearing,roller2

Grouping is purely geometric: the solids of unnumbered bearing sub-parts are
clustered via axis-aligned bounding-box overlap (connected components).  Rows
that already carry a number are left untouched (idempotent); new clusters are
numbered above the highest existing index.  Standalone bearings (empty
description) and non-bearing rows are never modified.

The CSVs are rewritten IN PLACE — review the result with `git diff` before
committing.  Clusters whose composition looks wrong (≠ 1 inner ring or
≠ 1 outer ring) are flagged in the report and must be checked manually.

Usage
-----
    python scripts/preprocessing/number_bearing_csvs.py                  # all of data/RoCAD/
    python scripts/preprocessing/number_bearing_csvs.py data/RoCAD/reBot-DevArm
    python scripts/preprocessing/number_bearing_csvs.py --dry-run        # report only
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from step_pipeline import BEARING_SUBPART_RE, load_step_solids  # noqa: E402

from OCC.Core.Bnd import Bnd_Box                                # noqa: E402
from OCC.Core.BRepBndLib import brepbndlib                      # noqa: E402

BEARING_LABEL = "bearing"
PART_RE = re.compile(r"(\d+)")


# ─────────────────────────────────────────────────────────────────────────────
# CSV handling (csv module, so the file structure survives the rewrite)
# ─────────────────────────────────────────────────────────────────────────────

def read_rows(csv_path: Path) -> tuple[list[list[str]], str]:
    """Returns (rows, delimiter); the delimiter is sniffed (',' or ';')."""
    text = csv_path.read_text()
    delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    return [row for row in csv.reader(text.splitlines(), delimiter=delim)], delim


def write_rows(csv_path: Path, rows: list[list[str]], delim: str):
    with open(csv_path, "w", newline="") as f:
        csv.writer(f, delimiter=delim).writerows(rows)


def detect_columns(header: list[str]) -> tuple[int, int, int]:
    """Return (part_col, label_col, desc_col) indices, -1 if missing."""
    norm = [h.strip().lower() for h in header]
    part_col  = next((i for i, h in enumerate(norm) if h in ("part_name", "object")), 0)
    label_col = next((i for i, h in enumerate(norm) if h == "label"), 1)
    desc_col  = next((i for i in range(len(norm)) if i not in (part_col, label_col)), -1)
    return part_col, label_col, desc_col


def is_subpart_desc(desc: str) -> bool:
    flat = re.sub(r"[\s_\-]+", "", desc).lower()
    return bool(re.search(BEARING_SUBPART_RE, flat))


def component_type(desc: str) -> str:
    """'innerRIng2' → 'innerring' (for the cluster composition report)."""
    return re.sub(r"[\s_\-\d]+", "", desc).lower()


def bearing_family(desc: str) -> str:
    """
    Bearing type left over after removing the component keyword:
        'roller'                → ''
        'roller thrust bearing' → 'thrustbearing'
    Parts are clustered per family, so a thrust bearing sitting directly on a
    radial bearing is not merged with it even when their bboxes overlap.
    """
    return re.sub(BEARING_SUBPART_RE, "", component_type(desc))


# ─────────────────────────────────────────────────────────────────────────────
# Spatial clustering via bbox overlap
# ─────────────────────────────────────────────────────────────────────────────

def solid_bboxes(step_file: Path) -> list[tuple]:
    boxes = []
    for solid in load_step_solids(step_file):
        box = Bnd_Box()
        brepbndlib.Add(solid, box)
        boxes.append(box.Get() if not box.IsVoid() else (0.0,) * 6)
    return boxes


def boxes_overlap(a, b, tol: float) -> bool:
    return (a[0] <= b[3] + tol and b[0] <= a[3] + tol and
            a[1] <= b[4] + tol and b[1] <= a[4] + tol and
            a[2] <= b[5] + tol and b[2] <= a[5] + tol)


def cluster_parts(part_ids: list[int], bboxes: list[tuple], tol: float) -> list[list[int]]:
    """Connected components of the bbox-overlap graph; each sorted by part id."""
    adj = defaultdict(set)
    for ki, i in enumerate(part_ids):
        for j in part_ids[ki + 1:]:
            if boxes_overlap(bboxes[i], bboxes[j], tol):
                adj[i].add(j)
                adj[j].add(i)
    seen, groups = set(), []
    for i in part_ids:
        if i in seen:
            continue
        stack, grp = [i], []
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            grp.append(k)
            stack.extend(adj[k] - seen)
        groups.append(sorted(grp))
    return sorted(groups, key=lambda g: g[0])


# ─────────────────────────────────────────────────────────────────────────────
# Per-assembly processing
# ─────────────────────────────────────────────────────────────────────────────

def process_assembly(folder: Path, tol: float, dry_run: bool) -> bool:
    """Number the bearing sub-parts of one assembly folder. Returns True if OK."""
    csvs  = sorted(folder.glob("*.csv"))
    steps = [p for ext in ("*.step", "*.stp", "*.STEP", "*.STP")
             for p in sorted(folder.glob(ext))]
    if not csvs or not steps:
        print(f"[{folder.name}] skipped (missing CSV or STEP)")
        return True
    csv_path, step_path = csvs[0], steps[0]

    rows, delim = read_rows(csv_path)
    if not rows:
        return True
    header = rows[0]
    part_col, label_col, desc_col = detect_columns(header)

    # Collect bearing sub-part rows: {part_id: row_index}; remember existing numbers
    unnumbered: dict[int, int] = {}
    max_existing = 0
    n_numbered = 0
    for ri, row in enumerate(rows[1:], start=1):
        if len(row) <= label_col:
            continue
        if str(row[label_col]).strip().lower() != BEARING_LABEL:
            continue
        desc = row[desc_col].strip() if desc_col != -1 and len(row) > desc_col else ""
        if not desc or not is_subpart_desc(desc):
            continue  # standalone bearing or non-sub-part description
        m = PART_RE.search(row[part_col])
        if m is None:
            continue
        nums = re.findall(r"\d+", desc)
        if nums:
            max_existing = max(max_existing, int(nums[-1]))
            n_numbered += 1
        else:
            unnumbered[int(m.group(1))] = ri

    if not unnumbered:
        print(f"[{folder.name}] nothing to do "
              f"({n_numbered} sub-parts already numbered)" if n_numbered else
              f"[{folder.name}] no bearing sub-parts found")
        return True

    print(f"[{folder.name}] {len(unnumbered)} unnumbered bearing sub-parts, "
          f"reading {step_path.name} …")
    bboxes = solid_bboxes(step_path)

    valid = [pid for pid in sorted(unnumbered) if pid < len(bboxes)]
    dropped = sorted(set(unnumbered) - set(valid))
    if dropped:
        print(f"  ! part ids without matching solid (CSV/STEP out of sync?): {dropped}")

    # Cluster separately per bearing family (radial vs. thrust etc.), so that
    # different bearing types touching each other are not merged into one.
    families = defaultdict(list)
    for pid in valid:
        families[bearing_family(rows[unnumbered[pid]][desc_col])].append(pid)
    groups = []
    for fam in sorted(families):
        groups.extend(cluster_parts(families[fam], bboxes, tol))
    groups.sort(key=lambda g: g[0])

    ok = True
    next_idx = max_existing + 1
    for grp in groups:
        counts = defaultdict(int)
        for pid in grp:
            counts[component_type(rows[unnumbered[pid]][desc_col])] += 1
        comp = ", ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        inner = sum(v for k, v in counts.items() if "inner" in k)
        outer = sum(v for k, v in counts.items() if "outer" in k or "aussen" in k)
        flag = ""
        if inner != 1 or outer != 1:
            flag = "  <-- CHECK MANUALLY (expected 1 inner + 1 outer ring)"
            ok = False
        print(f"  bearing {next_idx:3d}: parts {grp[0]}–{grp[-1]} "
              f"({len(grp)} parts: {comp}){flag}")
        for pid in grp:
            ri = unnumbered[pid]
            while len(rows[ri]) <= desc_col:      # pad short rows
                rows[ri].append("")
            rows[ri][desc_col] = rows[ri][desc_col].strip() + str(next_idx)
        next_idx += 1

    if dry_run:
        print(f"  (dry run – {csv_path.name} not modified)")
    else:
        write_rows(csv_path, rows, delim)
        print(f"  wrote {csv_path}  → review with `git diff`")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("folders", nargs="*",
                    help="Assembly folders (default: all sub-folders of data/RoCAD/)")
    ap.add_argument("--assemblies_dir", default="data/RoCAD",
                    help="Root folder scanned when no folders are given.")
    ap.add_argument("--tol", type=float, default=0.1,
                    help="Bbox overlap tolerance in mm (default 0.1).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report clusters without modifying any CSV.")
    args = ap.parse_args()

    if args.folders:
        folders = [Path(f) for f in args.folders]
    else:
        folders = sorted(p for p in Path(args.assemblies_dir).iterdir() if p.is_dir())

    all_ok = True
    for folder in folders:
        all_ok = process_assembly(folder, args.tol, args.dry_run) and all_ok

    if not all_ok:
        print("\nSome clusters need manual review (see flags above).")
        sys.exit(1)


if __name__ == "__main__":
    main()
