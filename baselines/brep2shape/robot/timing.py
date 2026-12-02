"""Inference time of Brep2Shape, STEP file -> class logits, for one assembly.

Stages: loading the raw solids, per evaluation unit the BRT tokenization and
graph construction exactly as robot.preprocess.process_unit (without writing
files), and the forward pass of the fine-tuning classifier on the stored
samples of the unit (max_edges 4000, one unit per batch). Random head weights;
the encoder is the published checkpoint.

Run in the `brt` environment:
    python -m robot.timing <assembly> <out.json>
"""
import json
import logging
import statistics
import sys
import time
import zlib

import torch

from robot.common import merged_units
from robot.preprocess import build_graphs, compact, load_raw_solids, tokenize, unit_shape
from robot.common import REPO

N_WARMUP, N_REPEAT = 1, 3


def main(assembly, out):
    logging.disable(logging.CRITICAL)
    res = {"assembly": assembly, "torch_threads": torch.get_num_threads()}
    t = time.perf_counter()
    solids = load_raw_solids(assembly)
    res["t_load"] = time.perf_counter() - t
    units = merged_units(assembly)
    res["n_parts"] = len(units)

    t_prep, failed = [], 0
    for unit in units:
        t = time.perf_counter()
        try:
            shape = unit_shape(solids, unit["raw_indices"])
            seed = zlib.crc32(f"{assembly}/{unit['part_idx']}".encode())
            face_data, topo_data, _ = tokenize(shape, seed)
            build_graphs(len(face_data["nodes"]), topo_data["owner_face"],
                         topo_data["neighbour_face"])
            compact(face_data, topo_data)
        except Exception as exc:
            failed += 1
            if failed == 1:
                import traceback; traceback.print_exc()
        t_prep.append(time.perf_counter() - t)
    res["t_prep"] = t_prep
    res["n_failed"] = failed

    # BRT and Brep2Shape both ship a top-level `utils` package: import the model
    # only after tokenization, and drop BRT's `utils` first.
    for name in [m for m in sys.modules if m == "utils" or m.startswith("utils.")]:
        del sys.modules[name]
    sys.path = [p for p in sys.path if not p.endswith("BRT/process")]
    from robot.dataset import collate, load_records, load_sample
    from robot.model import build_classifier, classification_args

    records = [r for r in load_records(REPO / "data" / "robot") if r["assembly"] == assembly]
    model, _ = build_classifier(classification_args(10, 0.1, 0.1, 0.1))
    model.eval()
    t_fwd = []
    with torch.no_grad():
        for record in records:
            t = time.perf_counter()
            batch = collate([load_sample(REPO / "data" / "robot", record, max_edges=4000)])
            t_load_sample = time.perf_counter() - t
            times = []
            for k in range(N_WARMUP + N_REPEAT):
                t = time.perf_counter()
                logits = model({"graph": batch["graph"], "line_graph": batch["line_graph"]})
                if k >= N_WARMUP:
                    times.append(time.perf_counter() - t)
            assert logits.shape == (1, 10)
            t_fwd.append(statistics.median(times))
    res["t_forward"] = t_fwd
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{assembly}: {len(units)} parts, load {res['t_load']:.1f}s, prep {sum(t_prep):.1f}s, "
          f"fwd {sum(t_fwd):.2f}s, failed {failed}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
