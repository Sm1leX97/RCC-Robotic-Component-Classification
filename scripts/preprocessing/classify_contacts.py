"""
Rule: classify_contacts
STEP + distances.csv → data/RoCAD/{assembly}/processed/contacts.csv

Columns: part1, part2, coincidence
Only touching pairs (distance <= threshold) are written.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

import pandas as pd
import numpy as np
from step_pipeline import load_step_solids_merged, classify_contact_type

step_file    = snakemake.input.step
labels_csv   = snakemake.input.labels
dists_file   = snakemake.input.dists
out_contacts = snakemake.output.contacts
threshold    = float(snakemake.params.threshold)

solids, _ = load_step_solids_merged(step_file, labels_csv)
dists_df  = pd.read_csv(dists_file)
touching  = dists_df[dists_df["distance"] <= threshold].reset_index(drop=True)

print(f"[classify_contacts] {snakemake.wildcards.assembly}: "
      f"{len(touching)} touching pairs")

rows = []
for _, row in touching.iterrows():
    i, j = int(row["part1"]), int(row["part2"])
    attr = classify_contact_type(solids[i], solids[j], threshold)
    rows.append({
        "part1":       i,
        "part2":       j,
        "coincidence": float(attr[0]),
    })

pd.DataFrame(rows).to_csv(out_contacts, index=False)
print(f"[classify_contacts] saved → {out_contacts}")
