"""Forward pass time of Brep2Shape on all stored robot samples (review 21.11.2026).

Same settings as robot/timing.py: fine-tuning classifier with the published encoder
checkpoint and a random head, eval mode, CPU, one unit per batch, max_edges 4000, median
of 3 runs after 1 warm up run per unit. Loading the sample is not timed. The tokenisation
is not repeated, the stored samples of robot.preprocess are used.

Run in the `brt` environment:
    python -m robot.timing_forward <out.json>
"""
import json
import logging
import statistics
import sys
import time

import torch

from robot.common import REPO
from robot.dataset import collate, load_records, load_sample
from robot.model import build_classifier, classification_args

N_WARMUP, N_REPEAT = 1, 3


def main(out):
    logging.disable(logging.CRITICAL)
    records = load_records(REPO / "data" / "robot")
    model, _ = build_classifier(classification_args(10, 0.1, 0.1, 0.1))
    model.eval()
    res = {"torch_threads": torch.get_num_threads(), "n_parts": len(records), "per_assembly": {}}
    t_all = []
    with torch.no_grad():
        for i, record in enumerate(records):
            batch = collate([load_sample(REPO / "data" / "robot", record, max_edges=4000)])
            times = []
            for k in range(N_WARMUP + N_REPEAT):
                t = time.perf_counter()
                logits = model({"graph": batch["graph"], "line_graph": batch["line_graph"]})
                if k >= N_WARMUP:
                    times.append(time.perf_counter() - t)
            assert logits.shape == (1, 10)
            m = statistics.median(times)
            t_all.append(m)
            res["per_assembly"].setdefault(record["assembly"], []).append(m)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(records)} parts, mean {1e3 * sum(t_all) / len(t_all):.1f} ms",
                      flush=True)
    res["t_forward_total_s"] = sum(t_all)
    res["t_forward_per_part_ms"] = 1e3 * sum(t_all) / len(t_all)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"done: {len(t_all)} parts, {res['t_forward_per_part_ms']:.1f} ms per part, "
          f"{res['t_forward_total_s']:.0f} s in total", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
