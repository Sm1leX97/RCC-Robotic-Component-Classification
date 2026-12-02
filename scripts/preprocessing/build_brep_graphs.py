"""
Rule: build_brep_graphs
STEP → data/RoCAD/{assembly}/processed/brep_graphs.pt

Saves a dict  {part_id (int): torch_geometric.data.Data}
Node features : (n_faces, 103)   for n_grid=10
Edge features : (n_edges, 12)    for n_grid=10
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

import torch
from step_pipeline import load_step_solids_merged, build_brep_graph

step_file  = snakemake.input.step
labels_csv = snakemake.input.labels
out_brep   = snakemake.output.brep
n_grid     = int(snakemake.params.n_grid)

Path(out_brep).parent.mkdir(parents=True, exist_ok=True)

# Merged parts: a bearing's faces all live in one B-Rep graph (the compound)
solids, _ = load_step_solids_merged(step_file, labels_csv)
n      = len(solids)
print(f"[build_brep_graphs] {snakemake.wildcards.assembly}: "
      f"{n} parts (merged), n_grid={n_grid}")

graphs = {}
for i, solid in enumerate(solids):
    print(f"  part {i + 1}/{n} …", end="\r")
    try:
        graphs[i] = build_brep_graph(solid, n_grid=n_grid)
    except Exception as exc:
        import warnings, numpy as np
        warnings.warn(f"B-Rep failed for part {i}: {exc}")
        node_dim = 3 + n_grid * n_grid
        edge_dim = 2 + n_grid
        from torch_geometric.data import Data
        graphs[i] = Data(
            x          = torch.zeros((1, node_dim), dtype=torch.float),
            edge_index = torch.zeros((2, 0), dtype=torch.long),
            edge_attr  = torch.zeros((0, edge_dim), dtype=torch.float),
            y          = torch.tensor([0], dtype=torch.long),
        )

print()
torch.save(graphs, out_brep)
print(f"[build_brep_graphs] {len(graphs)} graphs saved → {out_brep}")
