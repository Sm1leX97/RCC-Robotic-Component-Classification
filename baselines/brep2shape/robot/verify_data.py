"""Verify evaluation units, classes and folds against the protocol.

Independent of the Brep2Shape preprocessing: uses only the label CSVs,
part_map.json and (as a cross-check) labels.pt of the existing pipeline.
"""
import collections
import sys

import torch

from robot.common import (
    ASSEMBLIES_DIR, CLASSES, EXPECTED_CLASS_COUNTS, EXPECTED_FOLD_SIZES,
    EXPECTED_UNITS, FAMILIES, FOLDS, family_of, list_assemblies, merged_units,
    read_part_map, read_raw_labels,
)


def main() -> int:
    problems = []
    assemblies = list_assemblies()
    assigned = sorted(a for names in FOLDS.values() for a in names)
    print(f"assemblies on disk: {len(assemblies)}; assigned to folds: {len(assigned)}")
    if assemblies != assigned:
        problems.append(f"fold assignment != disk: {set(assemblies) ^ set(assigned)}")
    families = {family_of(a) for a in assemblies}
    print(f"design families: {len(families)} "
          f"({len(FAMILIES)} assemblies in {len(set(FAMILIES.values()))} families)")
    for fold, names in FOLDS.items():
        other = {family_of(a) for f, ns in FOLDS.items() if f != fold for a in ns}
        split_families = {family_of(a) for a in names} & other
        if split_families:
            problems.append(f"fold {fold}: families split across folds: {split_families}")

    units, raw_total, raw_bearing = [], 0, 0
    print(f"\n{'assembly':30s} {'csv':>5s} {'n_raw':>5s} {'n_mrg':>5s} {'noCSV':>5s} "
          f"{'extra':>5s} {'labels.pt':>9s}")
    for assembly in assemblies:
        raw = read_raw_labels(assembly)
        part_map = read_part_map(assembly)
        mine = merged_units(assembly)
        units += mine
        raw_total += part_map["n_raw"]
        raw_bearing += sum(v["label"] == "bearing" for v in raw.values())
        missing = sorted(set(range(part_map["n_raw"])) - set(raw))
        extra = sorted(set(raw) - set(range(part_map["n_raw"])))
        # labels.pt uses sklearn LabelEncoder order, i.e. alphabetical = CLASSES.
        reference = torch.load(ASSEMBLIES_DIR / assembly / "processed" / "labels.pt",
                               weights_only=True).tolist()
        ours = [CLASSES.index(u["label"]) for u in mine]
        match = "ok" if ours == reference else "MISMATCH"
        if ours != reference:
            problems.append(f"{assembly}: labels differ from labels.pt")
        if len(part_map["old_to_new"]) != part_map["n_raw"]:
            problems.append(f"{assembly}: part_map size != n_raw")
        empty = [k for k, v in raw.items() if v["raw_label"] == ""]
        print(f"{assembly:30s} {len(raw):5d} {part_map['n_raw']:5d} "
              f"{part_map['n_merged']:5d} {len(missing):5d} {len(extra):5d} {match:>9s}"
              + (f"  empty label cells: Part{empty}" if empty else "")
              + (f"  no CSV row: {missing}" if missing else ""))

    print(f"\nraw solids: {raw_total}; raw solids labelled bearing: {raw_bearing}")
    print(f"evaluation units: {len(units)} (expected {EXPECTED_UNITS})")
    if len(units) != EXPECTED_UNITS:
        problems.append(f"unit count {len(units)} != {EXPECTED_UNITS}")

    counts = collections.Counter(u["label"] for u in units)
    print("\nclass       n  expected")
    for name in sorted(CLASSES, key=lambda c: -counts[c]):
        flag = "" if counts[name] == EXPECTED_CLASS_COUNTS[name] else "  <-- DIFFERS"
        print(f"{name:10s} {counts[name]:5d} {EXPECTED_CLASS_COUNTS[name]:5d}{flag}")
        if flag:
            problems.append(f"class {name}: {counts[name]} != {EXPECTED_CLASS_COUNTS[name]}")
    merged_bearings = [u for u in units if u["label"] == "bearing"]
    print(f"bearing units with >1 raw solid: "
          f"{sum(len(u['raw_indices']) > 1 for u in merged_bearings)} of {len(merged_bearings)}")
    non_bearing_merged = [u for u in units if len(u["raw_indices"]) > 1 and u["label"] != "bearing"]
    if non_bearing_merged:
        problems.append(f"{len(non_bearing_merged)} merged units are not bearings")

    print("\nfold  test  expected  families  classes missing in test / in train")
    for fold in FOLDS:
        test = [u for u in units if u["fold"] == fold]
        train = [u for u in units if u["fold"] != fold]
        missing_test = sorted(set(CLASSES) - {u["label"] for u in test})
        missing_train = sorted(set(CLASSES) - {u["label"] for u in train})
        flag = "" if len(test) == EXPECTED_FOLD_SIZES[fold] else "  <-- DIFFERS"
        print(f"{fold:4d} {len(test):5d} {EXPECTED_FOLD_SIZES[fold]:9d} "
              f"{len({u['family'] for u in test}):9d}  {missing_test} / {missing_train}{flag}")
        if flag:
            problems.append(f"fold {fold}: {len(test)} != {EXPECTED_FOLD_SIZES[fold]}")

    print("\nRESULT:", "all checks passed" if not problems else "PROBLEMS")
    for problem in problems:
        print("  -", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
