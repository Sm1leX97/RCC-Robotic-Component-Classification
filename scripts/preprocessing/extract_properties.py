"""
Rule: extract_properties
STEP → data/RoCAD/{assembly}/processed/properties.csv

Columns: part_id, volume, area, gx, gy, gz,
         ixx, ixy, ixz, iyx, iyy, iyz, izx, izy, izz,
         a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z,
         m1, m2, m3, lx, ly, lz, e1, e2, e3
(lx-lz = axis-aligned box, inspection only; e1-e3 = principal extents)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

import json
import pandas as pd
from step_pipeline import load_step_solids_merged, compute_part_properties

step_file  = snakemake.input.step
labels_csv = snakemake.input.labels
out_props  = snakemake.output.props
out_map    = snakemake.output.part_map

Path(out_props).parent.mkdir(parents=True, exist_ok=True)

# Merge bearing sub-parts deterministically; part_map records raw→merged indexing
solids, old_to_new = load_step_solids_merged(step_file, labels_csv)
print(f"[extract_properties] {snakemake.wildcards.assembly}: {len(solids)} parts "
      f"(after bearing merge; {len(old_to_new)} raw solids)")

with open(out_map, "w") as f:
    json.dump({
        "old_to_new": {str(k): int(v) for k, v in old_to_new.items()},
        "n_raw":      len(old_to_new),
        "n_merged":   len(solids),
    }, f, indent=2)

rows = []
for i, solid in enumerate(solids):
    props = compute_part_properties(solid)
    props["part_id"] = i
    rows.append(props)

df = pd.DataFrame(rows)
# Reorder: part_id first
cols = ["part_id"] + [c for c in df.columns if c != "part_id" and c != "fixed"]
df[cols].to_csv(out_props, index=False)
print(f"[extract_properties] saved → {out_props}")
