"""Summarize what the preprocessing did to every evaluation unit, by class.

    python -m robot.preprocess_report [--max_edges 4000]

Writes runs/preprocessing_report.json and prints a table. Every deviation from
"each part enters the model exactly as BRT would tokenize it" is counted here.
"""
import argparse
import collections
import json
import pathlib

import numpy as np

from robot.common import CLASSES, EXPECTED_UNITS, REPO
from robot.dataset import load_records

COUNTERS = {
    "failed": lambda r, a: r["status"] != "ok",
    "face_subsampled": lambda r, a: r["status"] == "ok" and r["n_edges"] > a.max_edges,
    "faces_dropped": lambda r, a: r.get("n_dropped_faces", 0) > 0,
    "degree_reduced": lambda r, a: r.get("n_degree_reduction_calls", 0) > 0,
    "large_face_untrimmed": lambda r, a: r.get("n_large_untrimmed_faces", 0) > 0,
    "rects_skipped": lambda r, a: r.get("n_skipped_rects", 0) > 0,
    "face_at_100_cap": lambda r, a: r.get("faces_over_100_primitives", 0) > 0,
    "edge_at_50_cap": lambda r, a: r.get("edges_over_50_primitives", 0) > 0,
    "multi_solid": lambda r, a: len(r["raw_indices"]) > 1,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, default=REPO / "data" / "robot")
    parser.add_argument("--max_edges", type=int, default=4000)
    args = parser.parse_args()

    records = load_records(args.data)
    ok = [r for r in records if r["status"] == "ok"]
    table = {c: collections.Counter() for c in CLASSES}
    for record in records:
        table[record["label"]]["units"] += 1
        for name, test in COUNTERS.items():
            table[record["label"]][name] += bool(test(record, args))
    columns = ["units", *COUNTERS]
    print(f"{'class':10s}" + "".join(f"{c:>21s}" for c in columns))
    for name in CLASSES:
        print(f"{name:10s}" + "".join(f"{table[name][c]:21d}" for c in columns))
    total = {c: sum(table[n][c] for n in CLASSES) for c in columns}
    print(f"{'total':10s}" + "".join(f"{total[c]:21d}" for c in columns))

    faces = np.array([r["n_faces"] for r in ok])
    edges = np.array([r["n_edges"] for r in ok])
    report = {
        "units_expected": EXPECTED_UNITS,
        "units_records": len(records),
        "units_converted": len(ok),
        "raw_solids": sum(len(r["raw_indices"]) for r in records),
        "by_class": {name: dict(table[name]) for name in CLASSES},
        "total": total,
        "faces": {"total": int(faces.sum()), "median": float(np.median(faces)), "max": int(faces.max())},
        "oriented_edges": {"total": int(edges.sum()), "median": float(np.median(edges)), "max": int(edges.max())},
        "dropped_faces_total": int(sum(r.get("n_dropped_faces", 0) for r in ok)),
        "max_dropped_area_fraction": max(r.get("dropped_area_fraction", 0.0) for r in ok),
        "max_degree_reduction_error": max(r.get("max_degree_reduction_error", 0.0) for r in ok),
        "max_edges": args.max_edges,
        "failed_units": [{k: r[k] for k in ("assembly", "part_idx", "label", "error")}
                         for r in records if r["status"] != "ok"],
    }
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_class", "failed_units")}, indent=1))
    out = REPO / "runs" / "preprocessing_report.json"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
