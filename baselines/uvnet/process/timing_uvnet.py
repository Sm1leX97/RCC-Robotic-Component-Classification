"""Inference time of UV-Net, STEP file -> class logits, for one assembly.

Stages: STEP loading (occwl), per part the unit shape and UV-grid graph
(10x10 face grids, 10-point edge grids, as in assembly_to_unit_graphs), the
centring/scaling of the dataset loader, and the forward pass of the classifier
on all parts of the assembly as one batch. Random weights, as the time does not
depend on them.

    python -m process.timing_uvnet <assembly_dir> <part_map.json> <out.json>
"""
import json
import pathlib
import statistics
import sys
import time

import dgl
import torch
from occwl.io import load_step

from process.assembly_to_graphs import _find_step_and_csv
from process.assembly_to_unit_graphs import read_units, unit_shape
from process.solid_to_graph import build_graph
from uvnet.models import UVNetClassifier
from datasets import util

N_WARMUP, N_REPEAT = 1, 3
BATCH = 32


def main(assembly_dir, part_map, out):
    assembly_dir = pathlib.Path(assembly_dir)
    step_files, _ = _find_step_and_csv(assembly_dir)
    res = {"assembly": assembly_dir.name, "torch_threads": torch.get_num_threads()}

    t = time.perf_counter()
    solids = load_step(step_files[0])
    res["t_load"] = time.perf_counter() - t
    units = read_units(pathlib.Path(part_map))
    res["n_parts"] = len(units)

    graphs, t_graph, failed = [], [], 0
    for merged, raws in units.items():
        t = time.perf_counter()
        try:
            g = build_graph(unit_shape([solids[r] for r in raws]), 10, 10, 10)
            g.ndata["x"], center, scale = util.center_and_scale_uvgrid(g.ndata["x"], return_center_scale=True)
            g.edata["x"][..., :3] -= center
            g.edata["x"][..., :3] *= scale
            ok = g.num_edges() > 0 and g.edata["x"].size(0) > 0
        except Exception:
            ok = False
        t_graph.append(time.perf_counter() - t)
        if ok:
            graphs.append(g)
        else:
            failed += 1
    res["t_graph"] = t_graph
    res["n_failed"] = failed

    model = UVNetClassifier(num_classes=10).eval()
    # Batches of 32 parts, as in training: one batch over a whole assembly
    # needs several GB on the CPU and makes the system swap.
    batches = []
    for i in range(0, len(graphs), BATCH):
        b = dgl.batch(graphs[i:i + BATCH])
        b.ndata["x"] = b.ndata["x"].float().permute(0, 3, 1, 2).contiguous()
        b.edata["x"] = b.edata["x"].float().permute(0, 2, 1).contiguous()
        batches.append(b)
    times = []
    with torch.no_grad():
        for k in range(N_WARMUP + N_REPEAT):
            t = time.perf_counter()
            n_out = sum(model(b).shape[0] for b in batches)
            if k >= N_WARMUP:
                times.append(time.perf_counter() - t)
    assert n_out == len(graphs)
    res["t_forward"] = statistics.median(times)
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    print(f"{assembly_dir.name}: {len(units)} parts, load {res['t_load']:.1f}s, "
          f"graphs {sum(t_graph):.1f}s, fwd {res['t_forward']*1e3:.1f}ms, failed {failed}",
          flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
