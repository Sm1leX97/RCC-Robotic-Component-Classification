"""Minimal pure-PyTorch stand-in for the parts of DGL the model uses.

DGL wheels are tied to specific PyTorch / CUDA versions and are not available
on Kaggle. The Brep2Shape model only needs graph structure, batching and a
segment mean, which this module provides with the same interface:

    Graph.edges(), num_nodes(), num_edges(), batch_num_nodes(),
    batch_num_edges(), ndata, edata, to(device), batch(), ops.segment_reduce

`install()` registers the stand-in as `dgl` in sys.modules if the real DGL
cannot be imported (or if BREP2SHAPE_FORCE_DGL_SHIM=1), and must run before
`models` is imported. robot/verify_dgl_shim.py checks that both give the same
model outputs.
"""
import os
import sys
import types

import torch

NID = "_ID"


class Graph:
    def __init__(self, src, dst, num_nodes, batch_num_nodes=None, batch_num_edges=None):
        self._src = torch.as_tensor(src, dtype=torch.long)
        self._dst = torch.as_tensor(dst, dtype=torch.long)
        self._num_nodes = int(num_nodes)
        self._batch_num_nodes = (torch.tensor([self._num_nodes]) if batch_num_nodes is None
                                 else torch.as_tensor(batch_num_nodes, dtype=torch.long))
        self._batch_num_edges = (torch.tensor([len(self._src)]) if batch_num_edges is None
                                 else torch.as_tensor(batch_num_edges, dtype=torch.long))
        self.ndata = {}
        self.edata = {}

    def edges(self):
        return self._src, self._dst

    def num_nodes(self):
        return self._num_nodes

    def number_of_nodes(self):
        return self._num_nodes

    def num_edges(self):
        return len(self._src)

    def number_of_edges(self):
        return len(self._src)

    def batch_num_nodes(self):
        return self._batch_num_nodes

    def batch_num_edges(self):
        return self._batch_num_edges

    @property
    def batch_size(self):
        return len(self._batch_num_nodes)

    @property
    def device(self):
        return self._src.device

    def to(self, device):
        graph = Graph(self._src.to(device), self._dst.to(device), self._num_nodes,
                      self._batch_num_nodes, self._batch_num_edges)
        graph.ndata = {k: v.to(device) for k, v in self.ndata.items()}
        graph.edata = {k: v.to(device) for k, v in self.edata.items()}
        return graph

    def __repr__(self):
        return f"Graph(num_nodes={self._num_nodes}, num_edges={self.num_edges()}, batch_size={self.batch_size})"


def graph(data, num_nodes=None):
    src, dst = (torch.as_tensor(t, dtype=torch.long) for t in data)
    if num_nodes is None:
        num_nodes = int(max(src.max(), dst.max()) + 1) if len(src) else 0
    return Graph(src, dst, num_nodes)


def batch(graphs):
    src, dst, offset = [], [], 0
    for g in graphs:
        s, d = g.edges()
        src.append(s + offset)
        dst.append(d + offset)
        offset += g.num_nodes()
    out = Graph(torch.cat(src), torch.cat(dst), offset,
                torch.cat([g.batch_num_nodes() for g in graphs]),
                torch.cat([g.batch_num_edges() for g in graphs]))
    for key in graphs[0].ndata:
        out.ndata[key] = torch.cat([g.ndata[key] for g in graphs])
    for key in graphs[0].edata:
        out.edata[key] = torch.cat([g.edata[key] for g in graphs])
    return out


def line_graph(g, backtracking=True):
    """Edge e1 -> e2 whenever dst(e1) == src(e2), as dgl.line_graph."""
    src, dst = g.edges()
    order = torch.argsort(src, stable=True)
    counts = torch.bincount(src, minlength=g.num_nodes())
    starts = torch.cumsum(counts, 0) - counts
    per_edge = counts[dst]
    first = torch.repeat_interleave(torch.arange(len(src)), per_edge)
    position = torch.arange(int(per_edge.sum())) - torch.repeat_interleave(
        torch.cumsum(per_edge, 0) - per_edge, per_edge)
    second = order[starts[dst[first]] + position]
    if not backtracking:
        keep = dst[second] != src[first]
        first, second = first[keep], second[keep]
    return Graph(first, second, len(src))


def _segment_reduce(seglen, value, reducer="sum"):
    segment = torch.repeat_interleave(torch.arange(len(seglen), device=value.device),
                                      seglen.to(value.device))
    out = value.new_zeros((len(seglen), *value.shape[1:]))
    out.index_add_(0, segment, value)
    if reducer == "mean":
        out = out / seglen.to(value.device).clamp_min(1).view(-1, *([1] * (value.dim() - 1)))
    elif reducer != "sum":
        raise NotImplementedError(reducer)
    return out


def _module():
    module = types.ModuleType("dgl")
    module.__version__ = "brep2shape-shim"
    module.DGLGraph = Graph
    module.NID = NID
    module.graph = graph
    module.batch = batch
    module.line_graph = line_graph
    module.ops = types.SimpleNamespace(segment_reduce=_segment_reduce)
    return module


def install():
    """Return the `dgl` module to use, registering the stand-in if needed."""
    if os.environ.get("BREP2SHAPE_FORCE_DGL_SHIM") != "1":
        try:
            import dgl  # noqa: F401
            return sys.modules["dgl"]
        except Exception:
            pass
    sys.modules["dgl"] = _module()
    return sys.modules["dgl"]


dgl = install()
