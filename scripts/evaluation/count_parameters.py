"""Count the parameters of the own networks in Table 2 of the paper.

The networks are built with the settings of run_config.json (seed 84) and the input sizes of
config/hyperparameters.json, without data. The flat network always contains the convolution
of the contact relation. Without contacts this relation has no edges, its parameters are
never used and are therefore not counted. The result is compared with the column params of
results/runs.csv. Usage: python scripts/evaluation/count_parameters.py
"""
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import part_in_dim  # noqa: E402
from gnn_models import AssemblyGNN, FlatHeteroGNN  # noqa: E402


def count(c, hp):
    f = hp["flat_hetero"]; n_cls = hp["training"]["num_classes"]
    common = dict(face_in_dim=f["face_in_dim"], part_in_dim=part_in_dim(c["part_position"]), face_edge_dim=f["face_edge_dim"],
                  hidden_dim=c["hidden_dim"], heads=c["heads"], n_layers=c["n_layers"], dropout=c["dropout"],
                  num_classes=n_cls, readout_min=c["readout_min"])
    if c["split_model"]:
        m = AssemblyGNN(**common, part_edge_dim=f["part_edge_dim"], use_contact=not c["no_contact"],
                        contact_mode=c["contact_mode"], contact_dim=c["contact_dim"] or None, head=c["head"],
                        part_skip=c["part_skip"])
        return sum(p.numel() for p in m.parameters())
    m = FlatHeteroGNN(**common, part_edge_dim=f["part_edge_dim"], face_readout=c["face_readout"], readout_mode=c["readout_mode"],
                      readout_bypass_attn=c["readout_bypass"], raw_skip=c["raw_skip"])
    return sum(p.numel() for k, p in m.named_parameters() if not (c["no_contact"] and "contact" in k))


def main():
    hp = json.loads((ROOT / "config/hyperparameters.json").read_text())
    runs = pd.read_csv(ROOT / "results/runs.csv", dtype=str, keep_default_na=False)
    bad = 0
    for r in runs[runs.run_dirs.str.startswith("results/paper/") & (runs.params != "")].itertuples():
        c = json.loads((ROOT / f"results/paper/{r.run}_s84/run_config.json").read_text())
        n = count(c, hp); ok = str(n) == r.params; bad += not ok
        print(f"{r.paper_row:40s} {r.run:20s} {n:7d}  {'ok' if ok else 'runs.csv ' + r.params}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
