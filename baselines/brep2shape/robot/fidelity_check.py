"""Does our preprocessing reproduce the input distribution of the checkpoint?

The published checkpoint contains the pretraining reconstruction heads. If the
tokens, graphs and normalization built here match what the model was trained
on, it must predict points on the faces and edges of the robot parts with a
small error (pretraining validation loss in the checkpoint: 0.0009). The UV
positions of the m=3 targets and the graph conventions are not published, so
several candidates are scored; a trivial predictor is the reference.
"""
import argparse
import json
import pathlib

import dgl
import torch

from robot.common import REPO
from robot.dataset import RobotDataset, collate, load_records
from robot.model import build_pretraining_model


def face_candidates(grid):
    """grid: [F, 5, 5, 3] on u, v in {0, .25, .5, .75, 1} of the UV bounds."""
    inner, outer = [1, 2, 3], [0, 2, 4]
    out = {}
    for name, idx in (("interior(.25,.5,.75)", inner), ("corners(0,.5,1)", outer)):
        sub = grid[:, idx][:, :, idx]
        out[name] = sub
        out[name + " transposed"] = sub.transpose(1, 2)
    return out


def edge_candidates(grid, reversed_flag):
    out = {}
    for name, idx in (("interior(.25,.5,.75)", [1, 2, 3]), ("ends(0,.5,1)", [0, 2, 4])):
        sub = grid[:, idx]
        out[name + " curve direction"] = sub
        flipped = sub.clone()
        flipped[reversed_flag] = sub[reversed_flag].flip(1)
        out[name + " oriented"] = flipped
    return out


def variant_graphs(batch, variant):
    graph, line_graph = batch["graph"], batch["line_graph"]
    if variant == "default":
        return graph, line_graph
    src, dst = graph.edges()
    if variant == "no_backtracking":
        return graph, dgl.line_graph(graph, backtracking=False)
    if variant == "owner_as_src":
        flipped = dgl.graph((dst, src), num_nodes=graph.num_nodes())
        flipped.set_batch_num_nodes(graph.batch_num_nodes())
        flipped.set_batch_num_edges(graph.batch_num_edges())
        for key, value in graph.ndata.items():
            flipped.ndata[key] = value
        for key, value in graph.edata.items():
            flipped.edata[key] = value
        return flipped, dgl.line_graph(flipped, backtracking=True)
    if variant == "no_edge_bias":
        return graph, dgl.graph(([], []), num_nodes=line_graph.num_nodes())
    if variant == "same_owner":
        # All ordered pairs of oriented edges that bound the same face.
        same = (dst.unsqueeze(0) == dst.unsqueeze(1)).fill_diagonal_(False).nonzero()
        return graph, dgl.graph((same[:, 0], same[:, 1]), num_nodes=line_graph.num_nodes())
    raise ValueError(variant)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=pathlib.Path, default=REPO / "data" / "robot")
    parser.add_argument("--assemblies", nargs="*", default=None)
    parser.add_argument("--max_edges", type=int, default=3000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--sample", type=int, default=None, help="random subset of the units")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    records = [r for r in load_records(args.data)
               if r["status"] == "ok" and r["n_edges"] <= args.max_edges
               and (args.assemblies is None or r["assembly"] in args.assemblies)]
    if args.sample is not None and args.sample < len(records):
        import random
        records = random.Random(args.seed).sample(records, args.sample)
    dataset = RobotDataset(args.data, records, keep_targets=True)
    model = build_pretraining_model()
    print(f"{len(dataset)} units, {sum(r['n_faces'] for r in records)} faces, "
          f"{sum(r['n_edges'] for r in records)} oriented edges")

    variants = ["default", "no_backtracking", "owner_as_src", "same_owner", "no_edge_bias"]
    sums = {v: {"face": {}, "edge": {}} for v in variants}
    counts = {"face": 0, "edge": 0}
    baseline = {"face": 0.0, "edge": 0.0}
    for sample in dataset:
        batch = collate([sample])
        graph = batch["graph"]
        face_targets = face_candidates(graph.ndata["uv_face_points"])
        edge_targets = edge_candidates(graph.edata["uv_edge_points"], graph.edata["edge_reversed"])
        counts["face"] += graph.num_nodes()
        counts["edge"] += graph.num_edges()
        # Trivial reference: predict the solid centroid (the origin after normalization).
        baseline["face"] += face_targets["interior(.25,.5,.75)"].pow(2).mean((1, 2, 3)).sum().item()
        baseline["edge"] += edge_targets["interior(.25,.5,.75) curve direction"].pow(2).mean((1, 2)).sum().item()
        for variant in variants:
            g, lg = variant_graphs(batch, variant)
            out = model({"graph": g, "line_graph": lg})
            face_pred = out["face_uv_points"].view(-1, 3, 3, 3)
            edge_pred = out["edge_uv_points"].view(-1, 3, 3)
            for name, target in face_targets.items():
                err = (face_pred - target).pow(2).mean((1, 2, 3)).sum().item()
                sums[variant]["face"][name] = sums[variant]["face"].get(name, 0.0) + err
            for name, target in edge_targets.items():
                err = (edge_pred - target).pow(2).mean((1, 2)).sum().item()
                sums[variant]["edge"][name] = sums[variant]["edge"].get(name, 0.0) + err

    result = {"n_units": len(dataset), "n_faces": counts["face"], "n_edges": counts["edge"],
              "baseline_predict_centroid": {k: baseline[k] / counts[k] for k in counts},
              "mse": {v: {kind: {n: s / counts[kind] for n, s in sums[v][kind].items()}
                          for kind in ("face", "edge")} for v in variants}}
    print(f"\nreference (predict solid centroid): face {result['baseline_predict_centroid']['face']:.5f}"
          f"  edge {result['baseline_predict_centroid']['edge']:.5f}")
    for variant in variants:
        print(f"\ngraph variant: {variant}")
        for kind in ("face", "edge"):
            for name, value in sorted(result["mse"][variant][kind].items(), key=lambda kv: kv[1]):
                print(f"  {kind} MSE {value:.5f}  target = {name}")
    if args.out:
        with args.out.open("w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
