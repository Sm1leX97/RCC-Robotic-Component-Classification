"""
Family-aware grouped 5-fold CV splits for the robot dataset — the fold-to-test
assignment is ADOPTED VERBATIM from the comparison method (Robot_Classifier,
``design_families.py`` + its LPT partition), so the two methods evaluate on the
same folds. We deliberately do NOT re-run the LPT heuristic here: the part
counts differ between the repos, so a re-computation would yield different
folds. The partition is seed-invariant on the Robot_Classifier side (seeds 84,
85, 86 all give it), so it holds for every repetition.

Difference to ``make_cv_splits`` (which only groups by assembly): design-family
VARIANTS (e.g. Arm_V2 / Arm_V2.5, the small-scara and servo variants) are kept
on the SAME side of every split, removing the design-variant leakage.

Per fold:
  * test.txt  = all parts of the fold's TEST assemblies (given below)
  * pool.txt  = all parts of the other 4 folds' assemblies (the training pool)
  * val.txt   = inner-validation drawn from the pool, ~15% of the pool's PARTS,
                chosen as WHOLE FAMILIES (never splitting a family), smallest
                families first, never removing the last copy of a class from
                inner-train.
  * train.txt = pool - val  (inner-train; must cover all 10 classes)

Writes robot_graphs/cv5_fam/fold_k/{train,val,test,pool}.txt + manifest.json.
Leaves robot_graphs/cv5/ untouched.

Usage:
    python -m process.make_family_cv_splits robot_graphs --val_frac 0.15
"""
import argparse
import collections
import json
import pathlib

NUM_CLASSES = 10

# --- adopted verbatim from Robot_Classifier/design_families.py ---
FAMILIES = {
    "Arm_V2":              "Arm",
    "Arm_V2.5":            "Arm",
    "small-scara_STS3215": "small-scara",
    "small-scara_nema17":  "small-scara",
    "small-scara_rds312":  "small-scara",
    "small-scara_robot":   "small-scara",
    "servo-mg90s":         "servo",
    "servo-rcxaz-9g":      "servo",
}

# --- fold -> TEST assemblies, adopted verbatim from the Robot_Classifier run ---
FOLD_TEST_ASSEMBLIES = {
    0: ["BetaBots-Robot-Arm-Project"],
    1: ["4-dof-robot-arm", "controlled-stacking", "servo-mg90s", "servo-rcxaz-9g"],
    2: ["6-axis-robot-V2", "Arm_V2", "Arm_V2.5", "ERA-Robotic",
        "small-scara_STS3215", "small-scara_nema17", "small-scara_rds312",
        "small-scara_robot"],
    3: ["6-DOF-skinny", "6-axis-stepper", "Dummy-Robot", "Thor"],
    4: ["Self-driving_car", "kraken", "reBot-DevArm"],
}


def family_of(name):
    return FAMILIES.get(name, name)


def load_parts(root):
    amap = json.loads((root / "assembly_map.json").read_text())   # part -> assembly
    labels = json.loads((root / "labels.json").read_text())        # part -> class idx
    parts = [p for p in labels if (root / f"{p}.bin").exists()]
    assemblies = collections.OrderedDict()
    for p in sorted(parts):                                        # deterministic base order
        assemblies.setdefault(amap[p], []).append(p)
    return assemblies, labels


def inner_val_families(pool_asm, assemblies, labels, val_frac):
    """Pick inner-validation as WHOLE families from the pool: smallest families
    first until ~val_frac of the pool's parts, never removing the last copy of a
    class from inner-train. Returns (val_assemblies, val_parts, pool_parts)."""
    pool_parts = sum(len(assemblies[n]) for n in pool_asm)
    target = val_frac * pool_parts
    pool_classes = {labels[p] for n in pool_asm for p in assemblies[n]}

    fam_members = collections.defaultdict(list)
    for n in pool_asm:
        fam_members[family_of(n)].append(n)
    fam_parts = {f: sum(len(assemblies[n]) for n in members)
                 for f, members in fam_members.items()}
    # smallest family first; tie-break on family name for determinism
    order = sorted(fam_members, key=lambda f: (fam_parts[f], f))

    val_asm, val_parts = [], 0
    for fam in order:
        if val_parts >= target:
            break
        cand = set(val_asm) | set(fam_members[fam])
        remaining = set(pool_asm) - cand
        train_classes = {labels[p] for m in remaining for p in assemblies[m]}
        if train_classes >= pool_classes:               # inner-train keeps all classes
            val_asm.extend(fam_members[fam])
            val_parts += fam_parts[fam]
    return val_asm, val_parts, pool_parts


def main():
    ap = argparse.ArgumentParser("Family-aware CV splits (folds adopted from Robot_Classifier)")
    ap.add_argument("root", type=str, help="robot_graphs dir")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--out", type=str, default=None, help="output dir (default root/cv5_fam)")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    out = pathlib.Path(args.out) if args.out else root / "cv5_fam"
    out.mkdir(parents=True, exist_ok=True)
    class_names = json.loads((root / "class_names.json").read_text())

    assemblies, labels = load_parts(root)
    k = len(FOLD_TEST_ASSEMBLIES)

    # sanity: the given folds must partition exactly the assemblies present
    listed = [a for v in FOLD_TEST_ASSEMBLIES.values() for a in v]
    present = set(assemblies)
    assert len(listed) == len(set(listed)), "an assembly is listed in >1 fold"
    missing = present - set(listed)
    extra = set(listed) - present
    assert not missing and not extra, f"fold/dataset mismatch: missing={missing} extra={extra}"

    fold_of = {a: f for f, lst in FOLD_TEST_ASSEMBLIES.items() for a in lst}

    manifest = {
        "k": k,
        "grouping": "design_family",
        "folds_adopted_from": "Robot_Classifier (design_families.py LPT partition; "
                              "seed-invariant for seeds 84/85/86)",
        "seed_used": 84,
        "val_frac": args.val_frac,
        "total_parts": sum(len(v) for v in assemblies.values()),
        "families": FAMILIES,
        "n_assemblies": len(assemblies),
        "n_families": len({family_of(a) for a in assemblies}),
        "class_order_uvnet": class_names,
        "fold_part_counts": [],
        "folds": [],
    }

    for f in range(k):
        test_asm = FOLD_TEST_ASSEMBLIES[f]
        pool_asm = [n for n in assemblies if fold_of[n] != f]
        val_asm, val_parts, pool_parts = inner_val_families(
            pool_asm, assemblies, labels, args.val_frac)
        train_asm = [n for n in pool_asm if n not in set(val_asm)]

        def stems(asm_list):
            return sorted(p for n in asm_list for p in assemblies[n])

        train_stems, val_stems, test_stems = stems(train_asm), stems(val_asm), stems(test_asm)
        pool_stems = sorted(train_stems + val_stems)
        fdir = out / f"fold_{f}"
        fdir.mkdir(exist_ok=True)
        (fdir / "train.txt").write_text("\n".join(train_stems) + "\n")
        (fdir / "val.txt").write_text("\n".join(val_stems) + "\n")
        (fdir / "test.txt").write_text("\n".join(test_stems) + "\n")
        (fdir / "pool.txt").write_text("\n".join(pool_stems) + "\n")

        train_cls = collections.Counter(labels[p] for p in train_stems)
        test_cls = collections.Counter(labels[p] for p in test_stems)
        manifest["fold_part_counts"].append(len(test_stems))
        manifest["folds"].append({
            "fold": f,
            "test_assemblies": sorted(test_asm),
            "test_families": sorted({family_of(a) for a in test_asm}),
            "n_test_assemblies": len(test_asm),
            "n_train_parts": len(train_stems),
            "n_val_parts": len(val_stems),
            "n_test_parts": len(test_stems),
            "n_pool_parts": len(pool_stems),
            "val_families": sorted({family_of(a) for a in val_asm}),
            "inner_val_frac_actual": round(val_parts / pool_parts, 3),
            "train_missing_classes": [class_names[c] for c in range(NUM_CLASSES) if train_cls[c] == 0],
            "test_missing_classes": [class_names[c] for c in range(NUM_CLASSES) if test_cls[c] == 0],
        })

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ---- report ----
    print(f"Family-aware folds (adopted from Robot_Classifier). "
          f"{len(assemblies)} assemblies -> {manifest['n_families']} families, k={k}")
    print("Fold  test_asm  train  val   test  pool  val%   train_missing")
    for fi in manifest["folds"]:
        print(f" {fi['fold']}      {fi['n_test_assemblies']:>3}     "
              f"{fi['n_train_parts']:>5} {fi['n_val_parts']:>4} {fi['n_test_parts']:>5} "
              f"{fi['n_pool_parts']:>5}  {fi['inner_val_frac_actual']:.2f}   "
              f"{fi['train_missing_classes'] or 'none'}")
    # leakage sanity: every family on exactly one side per fold is guaranteed by
    # construction (families never split); assert every assembly in one test fold.
    seen = collections.Counter(a for lst in FOLD_TEST_ASSEMBLIES.values() for a in lst)
    assert all(v == 1 for v in seen.values()) and len(seen) == len(assemblies)
    print("Leakage check: OK (every assembly in exactly one test fold; families never split)")
    print(f"Wrote splits + manifest to {out}/")


if __name__ == "__main__":
    main()
