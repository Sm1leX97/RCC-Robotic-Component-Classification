"""
Rule: compute_distances
STEP → data/RoCAD/{assembly}/processed/distances.csv

Columns: part1, part2, distance
Only pairs with distance <= threshold + 1.0 mm are stored (pre-filtered).
All pairs with distance <= threshold are guaranteed to be present.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

from step_pipeline import load_step_solids_merged, compute_all_distances

step_file  = snakemake.input.step
labels_csv = snakemake.input.labels
out_dists  = snakemake.output.dists
threshold  = float(snakemake.params.threshold)

solids, _ = load_step_solids_merged(step_file, labels_csv)
print(f"[compute_distances] {snakemake.wildcards.assembly}: "
      f"{len(solids)} parts (merged), threshold={threshold} mm")

df = compute_all_distances(solids, threshold=threshold)
df.to_csv(out_dists, index=False)
print(f"[compute_distances] {len(df)} pairs saved → {out_dists}")
