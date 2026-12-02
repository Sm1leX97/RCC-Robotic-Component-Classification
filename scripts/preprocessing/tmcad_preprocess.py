"""
TMCAD preprocessing → cached single-part graphs for PartEncoder pretraining.

Segfault-safe & resumable: OpenCASCADE can hard-crash (SIGSEGV) on some STEP
files, which a Python try/except cannot catch. Therefore:
  * every file path is appended to `attempted.txt` (flushed) BEFORE processing,
    so a crash on that file leaves it marked → it is skipped on the next run;
  * successful samples are flushed to numbered shard files (shard_XXXX.pt);
  * a driver loop re-runs this script until DONE appears, restarting after crashes.

Each TMCAD STEP file is ONE part. The label is the TOP-LEVEL folder under --root
(bolt_screw/bolt/*.stp → "bolt_screw", bearing/*.stp → "bearing"), i.e. the same
10-class scheme the UV-Net comparison uses. Every sample also carries its `stem`
(path below the root, "/" → "__", without extension: bolt_screw__bolt__12), which
is what the shared split files are keyed on. Face graph is 103-dim nodes / 12-dim
edges; part features use the stored layout features.PART_COLS (11-dim, gx/gy/gz=0
for a single part). Samples carry `feature_version`; pretrain_encoder.py rejects
caches built with an older feature definition.

Files that fail to convert are listed in `failed.txt` — needed to determine the
intersection with the other pipeline's successfully converted parts.

Modes:
  (default)  convert with resume:
    python scripts/preprocessing/tmcad_preprocess.py --root TMCAD --out-dir pretrained/tmcad_shards
  --merge    combine all shards into one file:
    python scripts/preprocessing/tmcad_preprocess.py --out-dir <dir> --merge --out pretrained/tmcad_graphs.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from step_pipeline import load_step_solids, build_brep_graph, compute_part_properties
from features import FEATURE_VERSION, PART_COLS

# Save a shard every N successful conversions. A hard SIGSEGV loses whatever is
# still in the buffer, so this is a trade-off between file count and loss per crash:
# at 400 the first run lost 1018 parts to 5 crashes (concentrated in the classes
# being processed at the time). 25 keeps the loss per crash negligible.
SHARD_EVERY = 25


def part_feature_vector(props: dict) -> torch.Tensor:
    """Stored layout features.PART_COLS; gx, gy, gz have no meaning for a single
    part and are 0 (features.part_features() drops them by default)."""
    single = dict(props, gx=0.0, gy=0.0, gz=0.0)
    return torch.tensor([single[c] for c in PART_COLS], dtype=torch.float32)


STEP_SUFFIXES = {".stp", ".step"}


def step_files(root: Path) -> list:
    """All STEP files below root, any case of .stp/.step (TMCAD itself only has
    .stp; other releases may use .step/.STEP). Sorted, so the order is stable."""
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in STEP_SUFFIXES)


def stem_of(step_file: Path, root: Path) -> str:
    """bolt_screw/bolt/12.stp → 'bolt_screw__bolt__12' (key of the shared splits)."""
    return "__".join(step_file.relative_to(root).with_suffix("").parts)


def convert_one(step_file: Path, root: Path):
    solids = load_step_solids(step_file)
    if not solids:
        return None
    g = build_brep_graph(solids[0])
    if g.num_nodes == 0:
        return None
    props = compute_part_properties(solids[0])
    rel = step_file.relative_to(root)
    return {
        "face_x":  g.x.clone(), "face_ei": g.edge_index.clone(),
        "face_ea": g.edge_attr.clone(), "part_x": part_feature_vector(props),
        "label":   rel.parts[0],              # TOP-level folder → 10 classes
        "stem":    stem_of(step_file, root),
        "feature_version": FEATURE_VERSION,
    }


def do_merge(out_dir: Path, out: Path):
    samples, seen = [], set()
    for shard in sorted(out_dir.glob("shard_*.pt")):
        for s in torch.load(shard, weights_only=False):
            key = s.get("stem")
            if key is not None:
                if key in seen:        # a retried file may have been converted twice
                    continue
                seen.add(key)
            samples.append(s)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file and rename: a failed write (e.g. a full disk) must
    # not leave a truncated cache behind that later runs would take as finished.
    tmp = out.with_name(out.name + ".tmp")
    torch.save(samples, tmp)
    tmp.replace(out)
    from collections import Counter
    cnt = Counter(s["label"] for s in samples)
    print(f"[merge] {len(samples)} parts, {len(cnt)} classes → {out}", flush=True)
    for k, v in sorted(cnt.items()):
        print(f"  {k:12s} {v}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TMCAD")
    ap.add_argument("--out-dir", default="pretrained/tmcad_shards")
    ap.add_argument("--out", default="pretrained/tmcad_graphs.pt")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max files PER CLASS (0=all)")
    ap.add_argument("--stems", default=None,
                    help="file with one stem per line; restrict the conversion to these "
                         "(e.g. the parts the other pipeline converted successfully)")
    ap.add_argument("--retry", action="store_true",
                    help="re-attempt the files in --stems even if they are in attempted.txt "
                         "(used to recover parts whose shard buffer was lost in a crash)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        do_merge(out_dir, Path(args.out))
        return

    attempted_path = out_dir / "attempted.txt"
    failed_path    = out_dir / "failed.txt"
    done_path      = out_dir / "DONE"
    root = Path(args.root)

    # All files (recursive → handles flat and nested bolt_screw).
    files_by_class = {}
    for f in step_files(root):
        files_by_class.setdefault(f.parent.name, []).append(f)
    all_files = []
    for cls, fs in sorted(files_by_class.items()):
        all_files.extend(fs[:args.limit] if args.limit else fs)

    if args.stems:
        keep = {s.strip() for s in Path(args.stems).read_text().splitlines() if s.strip()}
        before = len(all_files)
        all_files = [f for f in all_files if stem_of(f, root) in keep]
        missing = keep - {stem_of(f, root) for f in all_files}
        print(f"[preprocess] stem list: {len(keep)} wanted, {len(all_files)} of {before} "
              f"files match, {len(missing)} not found on disk", flush=True)

    attempted = set()
    if attempted_path.exists() and not args.retry:
        attempted = set(attempted_path.read_text().splitlines())
    todo = [f for f in all_files if str(f) not in attempted]
    if args.retry:
        print(f"[preprocess] --retry: ignoring attempted.txt for the {len(todo)} given files",
              flush=True)
    print(f"[preprocess] {len(all_files)} files, {len(attempted)} already attempted, "
          f"{len(todo)} to do", flush=True)

    # Next shard index (resume-safe).
    shard_idx = len(list(out_dir.glob("shard_*.pt")))
    buffer = []
    att_fh = open(attempted_path, "a")

    def flush_shard():
        nonlocal buffer, shard_idx
        if buffer:
            torch.save(buffer, out_dir / f"shard_{shard_idx:04d}.pt")
            print(f"  [shard {shard_idx:04d}] +{len(buffer)} samples saved", flush=True)
            shard_idx += 1
            buffer = []

    fail_fh = open(failed_path, "a")
    ok = 0
    for i, f in enumerate(todo):
        # Mark attempted FIRST (flush → survives a segfault on this file).
        att_fh.write(str(f) + "\n"); att_fh.flush()
        try:
            s = convert_one(f, root)
            why = "" if s is not None else "empty (no solid or no faces)"
        except Exception as e:
            s, why = None, f"{type(e).__name__}: {e}"
        if s is None:
            # Soft failures are logged here; a hard SIGSEGV leaves the file in
            # attempted.txt only — the two files together identify every loss.
            fail_fh.write(f"{stem_of(f, root)}\t{why}\n"); fail_fh.flush()
        if s is not None:
            buffer.append(s); ok += 1
        if len(buffer) >= SHARD_EVERY:
            flush_shard()
        if (i + 1) % 100 == 0:
            print(f"  progress {i+1}/{len(todo)}  ok={ok}", flush=True)

    flush_shard()
    att_fh.close(); fail_fh.close()
    done_path.write_text("done\n")
    print(f"[preprocess] finished this pass: {ok} new samples", flush=True)


if __name__ == "__main__":
    main()
