"""
Fixed train/val/test split of the TMCAD corpus, shared by both architectures.

Implements the agreed reference exactly: per class, sort the stems, shuffle them with
ONE random.Random(42) carried across classes, take the first 15 % as test, the next
15 % as val, the rest as train. Written once to train/val/test.txt and only read from
then on — the split must never be recomputed at training time.

Class convention: the TOP-LEVEL directory under TMCAD/ (so bolt_screw is ONE class,
10 classes in total). Stem convention: the path below TMCAD/ without the extension,
"/" replaced by "__"  →  bearing__1, bolt_screw__bolt__12.

  python scripts/preprocessing/make_tmcad_splits.py                      # all .stp files found
  python scripts/preprocessing/make_tmcad_splits.py --stems stems.txt    # a given stem list
"""
import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path


def stems_from_tree(root: Path):
    """-> {stem: class_name} for every .stp below root."""
    out = {}
    for f in sorted(p for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in (".stp", ".step")):
        rel = f.relative_to(root).with_suffix("")
        out["__".join(rel.parts)] = rel.parts[0]
    return out


def make_splits(labels, seed=42, val_frac=0.15, test_frac=0.15):
    """The reference implementation — do not change."""
    by_cls = defaultdict(list)
    for stem, idx in labels.items():
        by_cls[idx].append(stem)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for idx in sorted(by_cls):                     # stable class order
        stems = sorted(by_cls[idx])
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


def main():
    ap = argparse.ArgumentParser("TMCAD train/val/test split (fixed, shared)")
    ap.add_argument("--root", default="TMCAD")
    ap.add_argument("--out-dir", default="pretrained/tmcad_split")
    ap.add_argument("--stems", default=None,
                    help="optional file with one stem per line; restricts the split to "
                         "these (use the INTERSECTION of what both pipelines converted)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args()

    labels = stems_from_tree(Path(args.root))
    if args.stems:
        keep = {s.strip() for s in Path(args.stems).read_text().splitlines() if s.strip()}
        missing = keep - set(labels)
        if missing:
            raise SystemExit(f"{len(missing)} stems not found under {args.root}, "
                             f"e.g. {sorted(missing)[:3]}")
        labels = {s: c for s, c in labels.items() if s in keep}

    split = make_splits(labels, args.seed, args.val_frac, args.test_frac)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in split.items():
        (out / f"{k}.txt").write_text("\n".join(v) + "\n")

    # ── verification ────────────────────────────────────────────────────────
    classes = sorted(set(labels.values()))
    total = len(labels)
    print(f"Teile gesamt: {total}   Klassen: {len(classes)}")
    print(f"{'Split':6s} {'Teile':>6s} {'Anteil':>7s}  sha256(sortierte Liste)")
    for k in ("train", "val", "test"):
        h = hashlib.sha256(("\n".join(split[k]) + "\n").encode()).hexdigest()
        print(f"{k:6s} {len(split[k]):6d} {len(split[k])/total:6.1%}  {h}")

    assert sum(len(v) for v in split.values()) == total, "Teile verloren oder doppelt"
    assert len(set(split['train']) | set(split['val']) | set(split['test'])) == total

    print(f"\n{'Klasse':14s} {'gesamt':>7s} {'train':>7s} {'val':>6s} {'test':>6s}")
    for c in classes:
        n = {k: sum(1 for s in split[k] if labels[s] == c) for k in split}
        print(f"{c:14s} {sum(n.values()):7d} {n['train']:7d} {n['val']:6d} {n['test']:6d}")
    print(f"\nGeschrieben nach {out}/")


if __name__ == "__main__":
    main()
