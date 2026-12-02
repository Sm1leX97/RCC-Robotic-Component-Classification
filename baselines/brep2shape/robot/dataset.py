"""Dataset and collate for the preprocessed robot parts.

Mirrors datasets/finetuning_dataset.py (solid-level edge normalization, at most
100 Bezier triangles per face and 50 Bezier segments per edge, drawn with the
same generator), with three differences:
  * no limit on the number of faces per solid (the original rejects > 100),
  * primitives are padded per batch instead of always to 100 / 50, which gives
    the same model output because padded tokens are masked,
  * the pretraining targets are optional,
  * parts with more oriented edges than `max_edges` are reduced to a random
    subset of their faces (see subsample_faces).
"""
import json
import pathlib
import zlib

import torch
from torch.utils.data import Dataset

from robot.common import CLASS_TO_IDX
from robot.dgl_compat import dgl

MAX_FACE_PRIMITIVES = 100
MAX_EDGE_PRIMITIVES = 50
NORMALIZATION_EPS = 1e-7


def load_records(data_dir):
    """All preprocessing records, in assembly / part order."""
    records = []
    for path in sorted(pathlib.Path(data_dir).glob("*/records.json")):
        with path.open() as f:
            records += json.load(f)
    return records


def subsample_faces(face, topo, max_edges, seed):
    """Keep a random subset of faces so that at most max_edges oriented edges remain.

    Attention over the edges of a solid needs memory quadratic in their number,
    so the largest parts cannot be processed whole. Faces are kept in a seeded
    random order as long as their edges fit; an edge towards a removed face
    becomes a self-loop.
    """
    owner, neighbour = topo["owner_face"], topo["neighbour_face"]
    num_faces = len(face["nodes"])
    edges_per_face = torch.bincount(owner, minlength=num_faces)
    order = torch.randperm(num_faces, generator=torch.Generator().manual_seed(seed))
    fits = torch.cumsum(edges_per_face[order], 0) <= max_edges
    kept_faces = order[fits].sort().values
    new_index = torch.full((num_faces,), -1, dtype=torch.long)
    new_index[kept_faces] = torch.arange(len(kept_faces))
    kept_edges = (new_index[owner] >= 0).nonzero().squeeze(1)

    face = dict(face)
    for key in ("nodes", "in_mask", "tri_normals"):
        face[key] = [face[key][i] for i in kept_faces.tolist()]
    for key in ("points", "uv_face_points"):
        face[key] = face[key][kept_faces]
    topo = dict(topo)
    topo["edge"] = [topo["edge"][i] for i in kept_edges.tolist()]
    for key in ("edge_reversed", "uv_edge_points"):
        topo[key] = topo[key][kept_edges]
    topo["owner_face"] = new_index[owner[kept_edges]]
    mapped = new_index[neighbour[kept_edges]]
    topo["neighbour_face"] = torch.where(mapped >= 0, mapped, topo["owner_face"])
    graph = dgl.graph((topo["neighbour_face"], topo["owner_face"]), num_nodes=len(kept_faces))
    return face, topo, graph, dgl.line_graph(graph, backtracking=True)


def load_sample(data_dir, record, keep_targets=False, max_edges=None):
    base = pathlib.Path(data_dir) / record["assembly"] / record["stem"]
    face = torch.load(f"{base}_face.pt", map_location="cpu", weights_only=False)
    topo = torch.load(f"{base}_topo.pt", map_location="cpu", weights_only=False)
    subsampled = max_edges is not None and len(topo["edge"]) > max_edges
    if subsampled:
        seed = zlib.crc32(f"{record['assembly']}/{record['part_idx']}".encode())
        face, topo, graph, line_graph = subsample_faces(face, topo, max_edges, seed)
    else:
        from dgl.data.utils import load_graphs
        graph = load_graphs(f"{base}_graph.bin")[0][0]
        line_graph = load_graphs(f"{base}_line_graph.bin")[0][0]

    points = face["points"].to(torch.float32)
    if not torch.isfinite(points).all():
        raise ValueError("points contains NaN or infinite values")
    center = points.mean(dim=(0, 1))
    scale = (points - center).abs().amax().clamp_min(NORMALIZATION_EPS)

    generator = torch.Generator()
    faces, normals, masks = [], [], []
    for nodes, tri_normal, in_mask in zip(face["nodes"], face["tri_normals"], face["in_mask"]):
        if nodes.shape[0] > MAX_FACE_PRIMITIVES:
            keep = torch.randperm(nodes.shape[0], generator=generator)[:MAX_FACE_PRIMITIVES]
            nodes, tri_normal, in_mask = nodes[keep], tri_normal[keep], in_mask[keep]
        faces.append(nodes.to(torch.float32))
        normals.append(tri_normal.to(torch.float32))
        masks.append(in_mask.to(torch.float32))
    edges = []
    for edge in topo["edge"]:
        if edge.shape[0] > MAX_EDGE_PRIMITIVES:
            edge = edge[torch.randperm(edge.shape[0], generator=generator)[:MAX_EDGE_PRIMITIVES]]
        edge = edge.to(torch.float32).clone()
        edge[..., :3] = (edge[..., :3] - center) / scale
        edges.append(edge)

    sample = {
        "key": (record["assembly"], record["part_idx"]),
        "subsampled": subsampled,
        "label": CLASS_TO_IDX[record["label"]],
        "graph": graph,
        "line_graph": line_graph,
        "face": torch.cat(faces),
        "tri_normal": torch.cat(normals),
        "face_vis_mask": torch.cat(masks),
        "face_lengths": torch.tensor([len(f) for f in faces]),
        "edge": torch.cat(edges),
        "edge_lengths": torch.tensor([len(e) for e in edges]),
    }
    if graph.num_nodes() != len(faces) or graph.num_edges() != len(edges):
        raise ValueError("graph does not match the face / edge features")
    if keep_targets:
        sample["uv_face_points"] = (face["uv_face_points"].to(torch.float32) - center) / scale
        sample["uv_edge_points"] = (topo["uv_edge_points"].to(torch.float32) - center) / scale
        sample["edge_reversed"] = topo["edge_reversed"]
    return sample


def _pad(flat, lengths):
    """[sum(lengths), ...] -> ([n, max(lengths), ...], bool mask of valid entries)."""
    n, width = len(lengths), int(lengths.max())
    mask = torch.arange(width).unsqueeze(0) < lengths.unsqueeze(1)
    padded = flat.new_zeros((n, width, *flat.shape[1:]))
    padded[mask] = flat
    return padded, mask


def collate(batch):
    graph = dgl.batch([s["graph"] for s in batch])
    line_graph = dgl.batch([s["line_graph"] for s in batch])
    face_lengths = torch.cat([s["face_lengths"] for s in batch])
    edge_lengths = torch.cat([s["edge_lengths"] for s in batch])
    graph.ndata["face"], face_mask = _pad(torch.cat([s["face"] for s in batch]), face_lengths)
    graph.ndata["tri_normal"], _ = _pad(torch.cat([s["tri_normal"] for s in batch]), face_lengths)
    graph.ndata["face_vis_mask"], _ = _pad(torch.cat([s["face_vis_mask"] for s in batch]), face_lengths)
    graph.ndata["face_padding_mask"] = face_mask
    graph.edata["edge"], edge_mask = _pad(torch.cat([s["edge"] for s in batch]), edge_lengths)
    graph.edata["edge_padding_mask"] = edge_mask
    for key, store in (("uv_face_points", graph.ndata), ("uv_edge_points", graph.edata),
                       ("edge_reversed", graph.edata)):
        if key in batch[0]:
            store[key] = torch.cat([s[key] for s in batch])
    return {
        "graph": graph,
        "line_graph": line_graph,
        "label": torch.tensor([s["label"] for s in batch], dtype=torch.long),
        "key": [s["key"] for s in batch],
    }


SHARD_GRAPH_KEYS = ("graph", "line_graph")


def to_portable(sample):
    """Replace graph objects by plain tensors so that loading needs no DGL."""
    out = dict(sample)
    for key in SHARD_GRAPH_KEYS:
        src, dst = sample[key].edges()
        out[key] = {"src": src.clone(), "dst": dst.clone(), "num_nodes": sample[key].num_nodes()}
    return out


def from_portable(sample):
    out = dict(sample)
    for key in SHARD_GRAPH_KEYS:
        g = sample[key]
        out[key] = dgl.graph((g["src"], g["dst"]), num_nodes=g["num_nodes"])
    return out


def load_shards(shard_dir):
    """Samples and records written by robot/export_kaggle.py, in record order."""
    shard_dir = pathlib.Path(shard_dir)
    with (shard_dir / "records.json").open() as f:
        records = json.load(f)
    samples = {}
    for path in sorted(shard_dir.glob("shard_*.pt")):
        for sample in torch.load(path, map_location="cpu", weights_only=False):
            samples[tuple(sample["key"])] = from_portable(sample)
    ordered = [samples[(r["assembly"], r["part_idx"])] for r in records if r["status"] == "ok"]
    return records, ordered


class RobotDataset(Dataset):
    def __init__(self, data_dir, records, keep_targets=False, max_edges=None, samples=None):
        self.samples = samples if samples is not None else [
            load_sample(data_dir, r, keep_targets, max_edges) for r in records]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
