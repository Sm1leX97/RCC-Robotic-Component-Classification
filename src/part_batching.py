"""
Part-level minibatches for the no-contact models (scripts/training/train_model.py, PART_BATCH).

Without contact edges no part sees another part: the classification of a part
depends only on its own faces, face adjacency and part features. Training on one
whole assembly per optimisation step is then only an implementation detail — it
weights every assembly equally (a part of a 10-part assembly counts 58x as much
as one of the 581-part assembly) and gives ~16 steps per epoch. split_parts()
cuts an assembly graph into one graph per part, which are then batched freely
across assemblies (like the TMCAD pretraining, batch 32).

The per-part graphs reproduce the assembly-level logits exactly (checked in
scripts/test_part_batching.py): face edges never cross part boundaries, and
without contact edges nothing else connects the parts.

Sampling weights (PART_WEIGHT):
  none   every part once per epoch (shuffled, without replacement)
  class  P(part) ∝ 1 / (#parts of its class)    → class-balanced batches
  dedup  P(part) ∝ 1 / (#geometric copies)      → every distinct geometry counts
                                                  once; only 29 % of the robot
                                                  parts are geometrically distinct
For class/dedup an epoch is n_parts draws with replacement.
"""
import numpy as np
import torch
from torch_geometric.data import HeteroData

FACE_ADJ = ("face", "adj", "face")
F2P      = ("face", "belongs_to", "part")
P2F      = ("part", "contains", "face")
CONTACT  = ("part", "contact", "part")

# Size columns of the STORED part features (features.PART_COLS): volume, area,
# m1-m3, e1-e3 — identical values identify geometric copies.
_SIZE_IDX = [0, 1, 5, 6, 7, 8, 9, 10]


def split_parts(data: HeteroData) -> list:
    """One HeteroData per part, in part order. Requires an assembly graph built by
    build_hetero_data(): the faces of part i are a contiguous block (they are
    concatenated part by part), every face belongs to exactly one part, and the
    graph carries no contact edges."""
    if CONTACT in data.edge_types and data[CONTACT].edge_index.numel() > 0:
        raise ValueError("split_parts needs a graph without contact edges (NO_CONTACT=1)")
    f2p = data[F2P].edge_index
    n_faces, n_parts = data["face"].x.size(0), data["part"].x.size(0)
    dev = data["face"].x.device

    part_of_face = torch.full((n_faces,), -1, dtype=torch.long, device=dev)
    part_of_face[f2p[0]] = f2p[1]
    if (part_of_face < 0).any() or (part_of_face[1:] < part_of_face[:-1]).any():
        raise ValueError("faces are not contiguous per part")
    counts = torch.bincount(part_of_face, minlength=n_parts)
    starts = torch.cumsum(counts, 0) - counts

    adj = data[FACE_ADJ]
    e_part = part_of_face[adj.edge_index[0]]
    if (part_of_face[adj.edge_index[1]] != e_part).any():
        raise ValueError("a face edge crosses a part boundary")
    order = torch.argsort(e_part, stable=True)
    ei, ea = adj.edge_index[:, order], adj.edge_attr[order]
    e_counts = torch.bincount(e_part, minlength=n_parts)
    e_starts = torch.cumsum(e_counts, 0) - e_counts

    has_s = "s" in data["part"]
    c_attr = (data[CONTACT].edge_attr if CONTACT in data.edge_types
              and "edge_attr" in data[CONTACT] else None)
    out = []
    for i in range(n_parts):
        s, nf = int(starts[i]), int(counts[i])
        a0, na = int(e_starts[i]), int(e_counts[i])
        d = HeteroData()
        d["face"].x = data["face"].x[s:s + nf]
        d["part"].x = data["part"].x[i:i + 1]
        d["part"].y = data["part"].y[i:i + 1]
        if has_s:
            d["part"].s = data["part"].s[i:i + 1]
        d[FACE_ADJ].edge_index = ei[:, a0:a0 + na] - s
        d[FACE_ADJ].edge_attr  = ea[a0:a0 + na]
        idx  = torch.arange(nf, device=dev)
        zero = torch.zeros(nf, dtype=torch.long, device=dev)
        d[F2P].edge_index = torch.stack([idx, zero])
        d[P2F].edge_index = torch.stack([zero, idx])
        d[CONTACT].edge_index = torch.zeros((2, 0), dtype=torch.long, device=dev)
        if c_attr is not None:
            d[CONTACT].edge_attr = c_attr[:0]
        out.append(d)
    return out


def sampling_weights(labels: np.ndarray, raw_part_x: np.ndarray, scheme: str):
    """Per-part sampling weights (None = uniform, without replacement).
    labels: (n,) class indices; raw_part_x: (n, 11) STORED, unscaled part features."""
    if scheme == "none":
        return None
    if scheme == "class":
        cnt = np.bincount(labels)
        w = 1.0 / cnt[labels]
    elif scheme == "dedup":
        key = np.round(np.log1p(np.clip(raw_part_x[:, _SIZE_IDX], 0.0, None)), 3)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv.ravel()]
    else:
        raise ValueError(f"PART_WEIGHT must be none, class or dedup, not {scheme!r}")
    return torch.tensor(w / w.sum(), dtype=torch.double)
