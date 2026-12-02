"""Recompute the dataset figures of Sections 3.1 and 4.3 and the contact factors of Section 5.

Needs the processed graphs (data/RoCAD/<assembly>/processed/, built by the pipeline, see
README) and the label CSVs. Fold sizes come from the stored predictions, the TMCAD counts from
the stored split. Every figure is printed next to the value in the paper.

Contact factor of a class pair (a, b): number of contact edges between parts of class a and b,
divided by the number expected if the edge ends were paired at random while every part keeps
its number of contacts, pooled over all assemblies:
    expected(a, b) = E * q_a * q_b * (2 if a != b else 1),
with E contact edges and q_c the share of class c among all edge ends.

Usage: python scripts/evaluation/paper_statistics.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from design_families import family_of  # noqa: E402

DATA = ROOT / "data" / "RoCAD"
CLASSES = json.loads((ROOT / "config/hyperparameters.json").read_text())["training"]["labels"]
TABLE1 = dict(screw=1148, nut=250, bearing=190, gear=175, washer=159, engine=155, link=151, housing=110, shaft=94,
              undefined=261)
rows = []


def report(what, value, paper, ok=None):
    ok = (str(value) == str(paper)) if ok is None else ok
    rows.append((what, value, paper, "ok" if ok else "DIFFERS"))


def labels_csv(d):
    c = [p for p in d.glob("*.csv") if p.name != "sources.csv"]
    assert len(c) == 1, d
    t = pd.read_csv(c[0], skipinitialspace=True, sep=None, engine="python")
    return t.iloc[:, 1].astype(str).str.strip()


asm = sorted(d for d in DATA.iterdir() if (d / "processed" / "labels.pt").exists())
if len(asm) < 20:
    sys.exit(f"only {len(asm)} assemblies with processed graphs in {DATA}, build them first (README)")

n_solids = n_bearing_solids = 0
counts = np.zeros(len(CLASSES), int)
distinct = 0
K = len(CLASSES)
obs = np.zeros((K, K)); ends = np.zeros(K); n_edges = 0
for d in asm:
    y = torch.load(d / "processed/labels.pt", weights_only=False).numpy()
    pm = json.loads((d / "processed/part_map.json").read_text())
    lab = labels_csv(d)
    assert pm["n_raw"] == len(lab) and pm["n_merged"] == len(y), d.name
    n_solids += pm["n_raw"]; n_bearing_solids += int((lab == "bearing").sum())
    counts += np.bincount(y, minlength=K)
    # copies: parts of one assembly with the same class and the same log1p of volume, area and
    # principal moments, rounded to 3 decimals (quantities that do not depend on the mounting)
    p = pd.read_csv(d / "processed/properties.csv")
    assert len(p) == len(y), d.name
    key = np.round(np.log1p(np.clip(p[["volume", "area", "m1", "m2", "m3"]].to_numpy(), 0, None)), 3)
    distinct += len({(*k, c) for k, c in zip(map(tuple, key), y)})
    c = pd.read_csv(d / "processed/contacts.csv")
    edges = {tuple(sorted(e)) for e in zip(c.part1, c.part2) if e[0] != e[1]}
    for i, j in edges:
        a, b = sorted((y[i], y[j])); obs[a, b] += 1; ends[y[i]] += 1; ends[y[j]] += 1
    n_edges += len(edges)

report("assemblies", len(asm), 20)
report("design families", len({family_of(d.name) for d in asm}), 15)
report("solids before merging", n_solids, 3118)
report("bearing solids", n_bearing_solids, 615)
report("bearings after merging", counts[CLASSES.index("bearing")], 190)
report("parts after merging", counts.sum(), 2693)
for c, n in sorted(TABLE1.items(), key=lambda x: -x[1]):
    v = counts[CLASSES.index(c)]
    report(f"Table 1: {c}", f"{v} ({100 * v / counts.sum():.1f} %)", f"{n} ({100 * n / 2693:.1f} %)")
report("geometrically distinct parts within their assembly", distinct, 819)

h = pd.read_csv(ROOT / "results/paper/v2t_p2_ls_s84/held_out_predictions.csv")
f = h.groupby("fold").size()
report("parts per test fold (min to max)", f"{f.min()} to {f.max()}", "523 to 581")
tr = len((ROOT / "pretrained/tmcad_split_folded/train.txt").read_text().split())
va = len((ROOT / "pretrained/tmcad_split_folded/val.txt").read_text().split())
report("TMCAD training / validation parts", f"{tr} / {va}", "8189 / 1446")
u = pd.read_csv(ROOT / "results/baselines/uvnet/Scratch/predictions_aggregated.csv")
report("UV-Net parts", len(u[u.epoch == 150]), 2692)

q = ends / ends.sum()


def factor(x, z):
    a, b = sorted((CLASSES.index(x), CLASSES.index(z)))
    return obs[a, b] / (n_edges * q[a] * q[b] * (1 if a == b else 2))


for x, z in (("gear", "gear"), ("gear", "shaft"), ("bearing", "shaft")):
    v = factor(x, z); report(f"contact factor {x}-{z}", f"{v:.2f}", "3 to 5", 2.95 <= v <= 5.05)
for x in ("screw", "nut", "washer"):
    for z in ("housing", "link", "screw"):
        if x == z: continue
        v = factor(x, z); report(f"contact factor {x}-{z}", f"{v:.2f}", "1.6 to 1.9", 1.55 <= v <= 1.95)

w = max(len(r[0]) for r in rows)
print(f"{'figure':{w}s}  {'recomputed':>18s}  {'paper':>18s}")
for what, v, p, s in rows:
    print(f"{what:{w}s}  {str(v):>18s}  {str(p):>18s}  {s}")
bad = [r for r in rows if r[3] != "ok"]
print(f"\n{len(rows)} figures, {len(bad)} differ from the paper")
