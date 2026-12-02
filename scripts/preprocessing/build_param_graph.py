"""
Rule: build_param_graph
properties.csv + distances.csv + contacts.csv + labels.csv
  → processed/param_graph.pt   (PyG Data, unscaled node features)
  → processed/labels.pt        (1-D class-index tensor)

Node features (feature version 2, 11-dim, unscaled — see features.py):
    volume, area, gx, gy, gz, m1, m2, m3, e1, e2, e3
    (e1-e3 = sorted extents along the principal axes; the constant 'fixed' flag
    and the pose-dependent AABB lx/ly/lz are no longer model features)
Edge attributes (1-dim):
    [coincidence]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(snakemake.scriptdir).parents[1] / "src"))

import json
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import LabelEncoder

from step_pipeline import NODE_FEATURE_COLS
from features import FEATURE_VERSION

# ── Inputs ───────────────────────────────────────────────────────────────────
props_file    = snakemake.input.props
# Distances/contacts are only inputs with use_contacts: true (config.yaml).
contacts_file = snakemake.input.contacts if hasattr(snakemake.input, "contacts") else None
labels_csv    = snakemake.input.labels
part_map_file = snakemake.input.part_map
out_param     = snakemake.output.param
out_labels    = snakemake.output.labels

# Raw-solid → merged-part index map (written by extract_properties)
with open(part_map_file) as f:
    _pm = json.load(f)
old_to_new = {int(k): int(v) for k, v in _pm["old_to_new"].items()}

# ── Label classes ─────────────────────────────────────────────────────────────
CLASSES = [
    "screw", "nut", "gear", "bearing", "housing",
    "engine", "link", "washer", "shaft", "undefined",
]
# Taxonomy merges: engine_housing → engine (rare, inconsistent boundary);
# belt → undefined (too rare to learn). Applied as a safety net even if the
# CSVs were already relabelled.
_LABEL_MAP = {
    "engine housing": "engine",
    "enginehousing":  "engine",
    "engine_housing": "engine",
    "belt":           "undefined",
}
le = LabelEncoder()
le.fit(CLASSES)
undef_idx = int(le.transform(["undefined"])[0])

# ── Load CSVs ─────────────────────────────────────────────────────────────────
props_df    = pd.read_csv(props_file)
contacts_df = (pd.read_csv(contacts_file) if contacts_file
               else pd.DataFrame(columns=["part1", "part2", "coincidence"]))
n_parts     = len(props_df)

# ── Node feature matrix (11-dim, NODE_FEATURE_COLS) ──────────────────────────
missing = [c for c in NODE_FEATURE_COLS if c not in props_df.columns]
if missing:
    raise SystemExit(f"{props_file} lacks {missing} — it predates feature version "
                     f"{FEATURE_VERSION}; re-run the extract_properties rule.")

# Per-assembly normalisation of CoG positions (translation + scale invariant).
# Center: subtract mean over all parts; Scale: divide by max distance from center.
gx, gy, gz = props_df["gx"].values, props_df["gy"].values, props_df["gz"].values
cx, cy, cz = gx.mean(), gy.mean(), gz.mean()
gx_c, gy_c, gz_c = gx - cx, gy - cy, gz - cz
scale = float(np.max(np.sqrt(gx_c**2 + gy_c**2 + gz_c**2)))
if scale < 1e-9:
    scale = 1.0
props_df = props_df.copy()
props_df["gx"] = gx_c / scale
props_df["gy"] = gy_c / scale
props_df["gz"] = gz_c / scale

node_matrix = props_df[NODE_FEATURE_COLS].values.astype(np.float32)

# pos kept in original (un-normalised) world coords for visualisation only
node_positions = np.column_stack([gx, gy, gz]).astype(np.float32)

# ── Edges from contacts.csv ───────────────────────────────────────────────────
edge_list, edge_attrs = [], []
for _, row in contacts_df.iterrows():
    i, j = int(row["part1"]), int(row["part2"])
    attr = np.array([row["coincidence"]], dtype=np.float32)
    edge_list += [(i, j), (j, i)]
    edge_attrs += [attr, attr]

if edge_list:
    ei = torch.tensor(np.array(edge_list, dtype=np.int64).T, dtype=torch.long)
    ea = torch.tensor(np.array(edge_attrs), dtype=torch.float)
else:
    ei = torch.zeros((2, 0), dtype=torch.long)
    ea = torch.zeros((0, 1),  dtype=torch.float)

param_graph = Data(
    x          = torch.tensor(node_matrix, dtype=torch.float),
    pos        = torch.tensor(node_positions, dtype=torch.float),
    edge_index = ei,
    edge_attr  = ea,
    feature_version = FEATURE_VERSION,
    has_contacts = contacts_file is not None,   # False → edge_index empty by design
)
torch.save(param_graph, out_param)

# ── Labels ────────────────────────────────────────────────────────────────────
# Delimiter-robust: some label CSVs are comma-, others semicolon-separated
# (e.g. BetaBots "Object;Label;Description"). sep=None sniffs the delimiter; an
# optional 3rd comment/description column is ignored (columns selected by name).
labels_raw = pd.read_csv(
    labels_csv,
    skipinitialspace=True,
    sep=None,
    engine="python",
    on_bad_lines="skip",
)
labels_raw.columns = [str(c).strip().lower() for c in labels_raw.columns]

part_col  = next((c for c in labels_raw.columns if c in ("part_name", "object")), labels_raw.columns[0])
label_col = next((c for c in labels_raw.columns if c == "label"), labels_raw.columns[1])

# Labels are given per RAW solid ("PartN"); remap to merged part indices.
# All sub-parts of a bearing carry label "bearing", so the merged bearing node
# is unambiguously "bearing".
label_indices = [undef_idx] * n_parts
for _, row in labels_raw.iterrows():
    part_str  = str(row[part_col]).strip()
    label_str = str(row[label_col]).strip().lower()
    idx_str   = part_str.replace("Part", "").replace("part", "").strip()
    if not idx_str.isdigit():
        continue
    raw_idx = int(idx_str)
    new_idx = old_to_new.get(raw_idx)
    if new_idx is None or new_idx >= n_parts:
        continue
    canonical = _LABEL_MAP.get(label_str, label_str)
    if canonical not in le.classes_:
        canonical = "undefined"
    label_indices[new_idx] = int(le.transform([canonical])[0])

labels_tensor = torch.tensor(label_indices, dtype=torch.long)
torch.save(labels_tensor, out_labels)

print(f"[build_param_graph] {snakemake.wildcards.assembly}: "
      f"{n_parts} parts, {ei.shape[1]} directed edges")
print(f"  param_graph → {out_param}")
print(f"  labels      → {out_labels}")
