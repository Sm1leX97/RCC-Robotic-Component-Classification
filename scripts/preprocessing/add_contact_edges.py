"""
Add the contact edges to the feature-v2 part graphs without recomputing anything
==============================================================================

param_graph.pt is built with use_contacts: false and has no contact edges. The
contact detection (compute_distances, classify_contacts) depends only on the
geometry, not on the feature version, so the existing contacts.csv files are
still valid. This script writes, per assembly,

    processed/param_graph_contact.pt = param_graph.pt + edges from contacts.csv

with the same edge construction as build_param_graph.py (both directions,
attribute [coincidence]). param_graph.pt itself is not touched, so the
no-contact reference runs stay reproducible. Train with
PARAM_GRAPH_FILE=param_graph_contact.pt.

Checks per assembly (abort on failure):
  - every contact index is a valid merged-part index,
  - distances.csv (if present) covers exactly n_parts parts, i.e. the contacts
    were computed on the same bearing merge as the current part graph.

Usage:  python scripts/preprocessing/add_contact_edges.py [--force]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
ASSEMBLIES_DIR = ROOT / "data" / "RoCAD"
OUT_NAME = "param_graph_contact.pt"

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true", help="overwrite existing files")
args = ap.parse_args()

total = 0
for d in sorted(p for p in ASSEMBLIES_DIR.iterdir() if (p / "processed" / "labels.pt").exists()):
    proc = d / "processed"
    out = proc / OUT_NAME
    if out.exists() and not args.force:
        print(f"  {d.name}: {OUT_NAME} exists, skipped")
        continue
    if not (proc / "contacts.csv").exists():
        sys.exit(f"{d.name}: contacts.csv is missing, run compute_distances and classify_contacts")

    param = torch.load(proc / "param_graph.pt", map_location="cpu", weights_only=False)
    n_parts = param.x.shape[0]
    contacts = pd.read_csv(proc / "contacts.csv")

    idx = contacts[["part1", "part2"]].to_numpy(dtype=np.int64)
    if len(idx) and (idx.min() < 0 or idx.max() >= n_parts):
        sys.exit(f"{d.name}: contact index outside 0..{n_parts - 1}")
    if (proc / "distances.csv").exists():
        dist = pd.read_csv(proc / "distances.csv")
        cols = [c for c in dist.columns if c in ("part1", "part2")]
        if len(cols) == 2 and len(dist):
            n_dist = int(dist[cols].to_numpy().max()) + 1
            if n_dist != n_parts:
                sys.exit(f"{d.name}: distances.csv has {n_dist} parts, param_graph.pt {n_parts} "
                         f"(contacts of a different bearing merge)")

    # Same construction as build_param_graph.py: both directions, attr [coincidence].
    edge_list, edge_attrs = [], []
    for (i, j), c in zip(idx, contacts["coincidence"].to_numpy(dtype=np.float32)):
        edge_list += [(i, j), (j, i)]
        edge_attrs += [[c], [c]]
    if edge_list:
        param.edge_index = torch.tensor(np.array(edge_list, dtype=np.int64).T, dtype=torch.long)
        param.edge_attr = torch.tensor(np.array(edge_attrs, dtype=np.float32))
    else:
        param.edge_index = torch.zeros((2, 0), dtype=torch.long)
        param.edge_attr = torch.zeros((0, 1), dtype=torch.float)
    param.has_contacts = True
    torch.save(param, out)
    total += len(idx)
    print(f"  {d.name}: {n_parts} parts, {len(idx)} contact pairs → {out.relative_to(ROOT)}")

print(f"[add_contact_edges] done, {total} new contact pairs")
