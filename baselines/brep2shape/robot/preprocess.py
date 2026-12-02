"""Convert the robot assemblies into Brep2Shape fine-tuning samples.

One sample per evaluation unit (merged part). Bearing groups are processed as
one compound, i.e. protocol option (a). Tokenization is the unmodified BRT code
(external/BRT/process, method 8 for faces and method 10 for edges); the face
graph and its line graph are not published by either repository and are built
here (see build_graphs).

Run in the `brt` conda environment:
    python -m robot.preprocess --out data/robot [--assemblies A B ...]
"""
import argparse
import json
import logging
import multiprocessing
import pathlib
import signal
import sys
import time
import traceback
import zlib

import numpy as np
import torch

from robot.common import REPO, find_step, list_assemblies, merged_units, read_part_map

sys.path.insert(0, str(REPO / "external" / "BRT" / "process"))

MAX_FACE_PRIMITIVES = 100
MAX_EDGE_PRIMITIVES = 50
MAX_TRIMMED_PATCHES = 150
DEGREE_REDUCTION_TOLERANCE = 1e-3  # model units (mm)
MAX_DEGREE_REDUCTION_ERROR = 0.01
TARGET_GRID = 5  # 5x5 face / 5-point edge grid; the m=3 targets are subsets of it
_STATE = {}


class UnitTimeout(Exception):
    pass


def _raise_timeout(signum, frame):
    raise UnitTimeout()


def load_step_solids(step_file):
    """Identical traversal to step_pipeline.load_step_solids (raw index = order)."""
    from OCC.Core.IFSelect import IFSelect_RetDone
    from OCC.Core.STEPControl import STEPControl_Reader
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_file)) != IFSelect_RetDone:
        raise RuntimeError(f"Cannot read STEP file: {step_file}")
    reader.TransferRoots()
    shape = reader.OneShape()
    solids = []
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        solids.append(topods.Solid(explorer.Current()))
        explorer.Next()
    return solids


def load_raw_solids(assembly):
    """Raw solids of an assembly; exported BREP files take precedence over STEP.

    See robot/export_solids.py for why an export can be necessary.
    """
    exported = REPO / "data" / "raw_solids" / assembly
    if not exported.is_dir():
        return load_step_solids(find_step(assembly))
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepTools import breptools
    from OCC.Core.TopoDS import TopoDS_Shape, topods

    solids = []
    for path in sorted(exported.glob("solid_*.brep")):
        shape = TopoDS_Shape()
        if not breptools.Read(shape, str(path), BRep_Builder()):
            raise RuntimeError(f"Cannot read {path}")
        solids.append(topods.Solid(shape))
    return solids


def unit_shape(solids, raw_indices):
    """occwl shape of one evaluation unit: a solid, or a compound for bearings."""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.TopoDS import TopoDS_Compound
    from occwl.compound import Compound
    from occwl.solid import Solid

    if len(raw_indices) == 1:
        return Solid(solids[raw_indices[0]])
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for index in raw_indices:
        builder.Add(compound, solids[index])
    return Compound(compound)


def face_targets(face, grid=TARGET_GRID):
    """Points on a regular UV grid over the face's UV bounds (corners included)."""
    from OCC.Core.BRepTools import breptools
    from utils.bezier2 import pointOnFace

    umin, umax, vmin, vmax = breptools.UVBounds(face.topods_shape())
    points = np.zeros((grid, grid, 3), dtype=np.float32)
    for i, u in enumerate(np.linspace(umin, umax, grid)):
        for j, v in enumerate(np.linspace(vmin, vmax, grid)):
            points[i, j] = pointOnFace(face, np.array([u, v]))
    return points


def edge_targets(edge, grid=TARGET_GRID):
    """Points at regular parameters along the edge curve, in curve direction."""
    from OCC.Core.BRep import BRep_Tool
    from occwl.geometry import geom_utils

    curve, first, last = BRep_Tool.Curve(edge.topods_shape())
    return np.stack([geom_utils.gp_to_numpy(curve.Value(u))
                     for u in np.linspace(first, last, grid)]).astype(np.float32)


def install_tolerant_make_rect():
    """Let BRT skip a sub-rectangle whose Bezier conversion fails.

    Unmodified BRT returns None there and then aborts the whole solid, which
    drops the model from the dataset. Here the sub-rectangle is skipped and
    counted instead, so the unit is kept.
    """
    import triangles3

    original = triangles3.make_rect
    if getattr(original, "_tolerant", False):
        return

    def make_rect(*args, **kwargs):
        triangles = original(*args, **kwargs)
        if triangles is None:
            _STATE["skipped_rects"] = _STATE.get("skipped_rects", 0) + 1
            return []
        return triangles

    make_rect._tolerant = True
    triangles3.make_rect = make_rect

    # BRT elevates every Bezier patch to bicubic and cannot represent surfaces of
    # higher degree (e.g. gear flanks of degree 5). Such surfaces are replaced by
    # a bicubic approximation on the same parameter domain before tokenization.
    import solid_to_triangles2
    from OCC.Core.GeomAbs import GeomAbs_C0, GeomAbs_C1
    from OCC.Core.GeomConvert import GeomConvert_ApproxSurface

    original_nurbs = solid_to_triangles2.getNURBS

    def getNURBS(face):
        surface, location = original_nurbs(face)
        if surface.UDegree() > 3 or surface.VDegree() > 3:
            # Finer attempts follow if a fit is poor or not bicubic. If all are,
            # the surface stays as it is, BRT fails and the face is dropped.
            for continuity, tolerance, segments in (
                    (GeomAbs_C1, DEGREE_REDUCTION_TOLERANCE, 200),
                    (GeomAbs_C1, 10 * DEGREE_REDUCTION_TOLERANCE, 2000),
                    (GeomAbs_C0, DEGREE_REDUCTION_TOLERANCE, 2000)):
                approximation = GeomConvert_ApproxSurface(
                    surface, tolerance, continuity, continuity, 3, 3, segments, 1)
                if not approximation.HasResult():
                    continue
                result = approximation.Surface()
                if (approximation.MaxError() <= MAX_DEGREE_REDUCTION_ERROR
                        and result.UDegree() <= 3 and result.VDegree() <= 3):
                    _STATE["degree_reduced"] = _STATE.get("degree_reduced", 0) + 1
                    _STATE["degree_reduction_error"] = max(
                        _STATE.get("degree_reduction_error", 0.0), approximation.MaxError())
                    surface = result
                    break
        return surface, location

    solid_to_triangles2.getNURBS = getNURBS


def count_patches(face):
    """Number of rectangular Bezier patches BRT splits the face surface into."""
    from OCC.Core.GeomConvert import GeomConvert_BSplineSurfaceToBezierSurface
    from solid_to_triangles2 import doKnotInsertion, getNURBS

    surface, _ = getNURBS(face)
    doKnotInsertion(surface, num_max_knots=5)
    converter = GeomConvert_BSplineSurfaceToBezierSurface(surface)
    return converter.NbUPatches() * converter.NbVPatches()


def tokenize_face(face):
    """BRT face tokens, or None if BRT cannot tokenize the face at all.

    Returns (tokens, mode). Modes:
      trimmed    BRT's default path.
      large      the surface has more than MAX_TRIMMED_PATCHES Bezier patches
                 (e.g. thread faces with ~800). BRT's trimming then takes hours,
                 and the loader keeps only 100 triangles per face anyway, so
                 BRT's untrimmed path is used.
      untrimmed  the trimmed path raised; BRT's untrimmed path is used.
      dropped    both paths fail, which happens on sliver faces whose parameter
                 range is below BRT's fixed conversion tolerance of 1e-4.
    """
    from solid_to_triangles2 import convertFaceToTriangles

    try:
        large = count_patches(face) > MAX_TRIMMED_PATCHES
    except Exception:
        large = False
    for mode, trim in ((("large", False),) if large else (("trimmed", True), ("untrimmed", False))):
        try:
            return convertFaceToTriangles(face, normalize=False, trim=trim), mode
        except UnitTimeout:
            raise
        except Exception:
            continue
    return None, "dropped"


def tokenize(shape, seed):
    """Run the BRT tokenizer on every face and oriented edge of a shape.

    Faces and edges BRT cannot tokenize are left out of the unit and counted,
    instead of discarding the whole unit as BRT does.
    """
    from occwl.entity_mapper import EntityMapper
    from solid_to_triangles2 import convertEdgeToBeziers2

    install_tolerant_make_rect()
    _STATE.update(skipped_rects=0, degree_reduced=0, degree_reduction_error=0.0)
    np.random.seed(seed)  # BRT draws the 256 normalization points with np.random
    mapper = EntityMapper(shape)
    faces = list(shape.faces())

    face_data = {"nodes": [], "in_mask": [], "tri_normals": [], "points": [], "uv_face_points": []}
    untrimmed, large, new_index, total_area, dropped_area = 0, 0, {}, 0.0, 0.0
    for face in faces:
        tokens, mode = tokenize_face(face)
        area = float(face.area())
        total_area += area
        if tokens is None:
            dropped_area += area
            continue
        nodes, in_mask, tri_normals, points = tokens[:4]
        untrimmed += mode == "untrimmed"
        large += mode == "large"
        new_index[mapper.face_index(face)] = len(face_data["nodes"])
        face_data["nodes"].append(nodes)
        face_data["in_mask"].append(in_mask)
        face_data["tri_normals"].append(tri_normals)
        face_data["points"].append(points)
        face_data["uv_face_points"].append(torch.from_numpy(face_targets(face)))
    if not face_data["nodes"]:
        raise RuntimeError("BRT could not tokenize any face")
    face_data["points"] = torch.stack(face_data["points"])
    face_data["uv_face_points"] = torch.stack(face_data["uv_face_points"])

    # Same traversal order as BRT's build_data_no_label: face -> wire -> ordered edge.
    edges, owner, neighbour, reversed_flag, uv_edge_points = [], [], [], [], []
    non_manifold = dropped_edges = 0
    for face in faces:
        face_index = mapper.face_index(face)
        if face_index not in new_index:
            continue
        for wire in face.wires():
            for edge in wire.ordered_edges():
                if not edge.has_curve():
                    continue
                try:
                    control_points = convertEdgeToBeziers2(edge, max_knots=150, sampling=False)[0]
                    targets = edge_targets(edge)
                except UnitTimeout:
                    raise
                except Exception:
                    dropped_edges += 1
                    continue
                edges.append(control_points)
                uv_edge_points.append(targets)
                others = [mapper.face_index(f) for f in shape.faces_from_edge(edge)]
                others = [f for f in others if f != face_index]
                non_manifold += len(others) > 1
                others = [new_index[f] for f in others if f in new_index]
                owner.append(new_index[face_index])
                # Seam edges, open edges and edges towards a dropped face have
                # no second face and become self-loops.
                neighbour.append(others[0] if others else new_index[face_index])
                reversed_flag.append(bool(edge.reversed()))
    if not edges:
        raise RuntimeError("No edges found in shape")

    topo_data = {
        "edge": [torch.from_numpy(e) for e in edges],
        "owner_face": torch.tensor(owner, dtype=torch.long),
        "neighbour_face": torch.tensor(neighbour, dtype=torch.long),
        "edge_reversed": torch.tensor(reversed_flag, dtype=torch.bool),
        "uv_edge_points": torch.from_numpy(np.stack(uv_edge_points)),
    }
    stats = {
        "n_non_manifold_edges": int(non_manifold),
        "n_untrimmed_fallback_faces": int(untrimmed),
        "n_large_untrimmed_faces": int(large),
        "n_dropped_faces": len(faces) - len(new_index),
        "dropped_area_fraction": dropped_area / total_area if total_area > 0 else 0.0,
        "n_dropped_edges": int(dropped_edges),
        "n_skipped_rects": int(_STATE["skipped_rects"]),
        # Counted per tokenizer call, so a face can count more than once.
        "n_degree_reduction_calls": int(_STATE["degree_reduced"]),
        "max_degree_reduction_error": float(_STATE["degree_reduction_error"]),
    }
    return face_data, topo_data, stats


def compact(face_data, topo_data):
    """Keep what the loader uses: float32 and at most 100 / 50 primitives.

    The subsets are drawn exactly as datasets/finetuning_dataset.py draws them
    at load time (a fresh default torch.Generator per solid, faces first, then
    edges), so storing them changes nothing but the file size.
    """
    generator = torch.Generator()
    for i, nodes in enumerate(face_data["nodes"]):
        if nodes.shape[0] > MAX_FACE_PRIMITIVES:
            keep = torch.randperm(nodes.shape[0], generator=generator)[:MAX_FACE_PRIMITIVES]
            for key in ("nodes", "in_mask", "tri_normals"):
                face_data[key][i] = face_data[key][i][keep]
    for i, edge in enumerate(topo_data["edge"]):
        if edge.shape[0] > MAX_EDGE_PRIMITIVES:
            keep = torch.randperm(edge.shape[0], generator=generator)[:MAX_EDGE_PRIMITIVES]
            topo_data["edge"][i] = edge[keep]
    for key in ("nodes", "tri_normals"):
        face_data[key] = [t.to(torch.float32) for t in face_data[key]]
    for key in ("points", "uv_face_points"):
        face_data[key] = face_data[key].to(torch.float32)
    topo_data["edge"] = [t.to(torch.float32) for t in topo_data["edge"]]
    face_data["compact"] = True


def compact_existing(out):
    """Rewrite samples that were stored before compaction was introduced."""
    for face_path in sorted(out.glob("*/*_face.pt")):
        face_data = torch.load(face_path, weights_only=False)
        if face_data.get("compact"):
            continue
        topo_path = face_path.with_name(face_path.name.replace("_face.pt", "_topo.pt"))
        topo_data = torch.load(topo_path, weights_only=False)
        compact(face_data, topo_data)
        torch.save(face_data, face_path)
        torch.save(topo_data, topo_path)


def build_graphs(num_faces, owner, neighbour):
    """Face graph with one directed edge per oriented B-rep edge, and its line graph.

    The edge runs from the neighbouring face to the face that owns the oriented
    edge, so that `dst` is the owner, as the pretraining head assumes when it
    pools edge embeddings per face. The symmetrized attention biases of the
    model do not depend on this direction.
    """
    import dgl

    graph = dgl.graph((neighbour, owner), num_nodes=num_faces)
    line_graph = dgl.line_graph(graph, backtracking=True)
    return graph, line_graph


def process_unit(unit):
    from dgl.data.utils import save_graphs

    out_dir = _STATE["out"] / unit["assembly"]
    stem = f"part_{unit['part_idx']:04d}"
    record = {k: unit[k] for k in ("assembly", "part_idx", "raw_indices", "label", "fold")}
    record.update(status="ok", error=None, stem=stem)
    started = time.time()
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(_STATE["timeout"])
    try:
        shape = unit_shape(_STATE["solids"], unit["raw_indices"])
        seed = zlib.crc32(f"{unit['assembly']}/{unit['part_idx']}".encode())
        face_data, topo_data, stats = tokenize(shape, seed)
        num_faces = len(face_data["nodes"])
        graph, line_graph = build_graphs(
            num_faces, topo_data["owner_face"], topo_data["neighbour_face"])
        primitives = [len(n) for n in face_data["nodes"]]
        edge_primitives = [len(e) for e in topo_data["edge"]]
        compact(face_data, topo_data)
        torch.save(face_data, out_dir / f"{stem}_face.pt")
        torch.save(topo_data, out_dir / f"{stem}_topo.pt")
        save_graphs(str(out_dir / f"{stem}_graph.bin"), [graph])
        save_graphs(str(out_dir / f"{stem}_line_graph.bin"), [line_graph])
        record.update(
            n_faces=num_faces,
            n_edges=len(topo_data["edge"]),
            n_line_edges=line_graph.num_edges(),
            **stats,
            max_face_primitives=max(primitives),
            faces_over_100_primitives=sum(p > 100 for p in primitives),
            max_edge_primitives=max(edge_primitives),
            edges_over_50_primitives=sum(p > 50 for p in edge_primitives),
        )
    except UnitTimeout:
        record.update(status="failed", error=f"timeout after {_STATE['timeout']} s")
    except Exception as exc:  # every failure is recorded, none is dropped silently
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc()[-1500:])
    finally:
        signal.alarm(0)
    record["seconds"] = round(time.time() - started, 2)
    return record


def scan_unit(unit):
    """Part index if the unit has a face above the patch limit, else None."""
    try:
        shape = unit_shape(_STATE["solids"], unit["raw_indices"])
        for face in shape.faces():
            try:
                if count_patches(face) > MAX_TRIMMED_PATCHES:
                    return unit["part_idx"]
            except Exception:
                continue
    except Exception:
        pass
    return None


def _init_worker(assembly, out, timeout):
    logging.disable(logging.CRITICAL)
    _STATE.update(solids=load_raw_solids(assembly), out=out, timeout=timeout)


def process_assembly(assembly, out, workers, timeout, retry_failed=False, only=None):
    units = merged_units(assembly)
    previous = None
    if only is not None:
        with (out / assembly / "records.json").open() as f:
            previous = json.load(f)
        units = [u for u in units if u["part_idx"] in only]
    elif retry_failed:
        with (out / assembly / "records.json").open() as f:
            previous = json.load(f)
        # Redo failed units and units stored before the current rules existed:
        # those with dropped-face or large-face handling missing from the record.
        redo = {r["part_idx"] for r in previous if r["status"] != "ok"
                or (r.get("n_dropped_faces", 0) > 0 and "n_degree_reduction_calls" not in r)}
        stale = [u for u in units if u["part_idx"] not in redo and "n_large_untrimmed_faces"
                 not in next(r for r in previous if r["part_idx"] == u["part_idx"])]
        if stale:
            with multiprocessing.Pool(workers, _init_worker, (assembly, out, timeout)) as pool:
                hits = {h for h in pool.imap(scan_unit, stale, chunksize=4) if h is not None}
            redo |= hits
            for record in previous:  # units without large faces are unaffected by the rule
                if record["status"] == "ok" and record["part_idx"] not in hits:
                    record.setdefault("n_large_untrimmed_faces", 0)
                    record.setdefault("n_dropped_faces", 0)
                    record.setdefault("dropped_area_fraction", 0.0)
                    record.setdefault("n_dropped_edges", 0)
        units = [u for u in units if u["part_idx"] in redo]
        print(f"{assembly}: redoing {len(units)} units", flush=True)
        if not units:
            with (out / assembly / "records.json").open("w") as f:
                json.dump(previous, f, indent=1)
            return previous
    (out / assembly).mkdir(parents=True, exist_ok=True)
    n_raw = read_part_map(assembly)["n_raw"]
    n_solids = len(load_raw_solids(assembly))
    if n_solids != n_raw:
        raise RuntimeError(f"{assembly}: STEP has {n_solids} solids, part_map says {n_raw}")
    with multiprocessing.Pool(workers, _init_worker, (assembly, out, timeout)) as pool:
        records = list(pool.imap(process_unit, units, chunksize=1))
    if previous is not None:
        redone = {r["part_idx"]: r for r in records}
        records = [redone.get(r["part_idx"], r) for r in previous]
    with (out / assembly / "records.json").open("w") as f:
        json.dump(records, f, indent=1)
    failed = [r for r in records if r["status"] != "ok"]
    print(f"{assembly}: {len(records)} units, {len(failed)} failed, "
          f"{sum(r['seconds'] for r in records):.0f} cpu-s", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "data" / "robot")
    parser.add_argument("--assemblies", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per unit")
    parser.add_argument("--compact_existing", action="store_true")
    parser.add_argument("--redo", nargs="*", default=None, metavar="ASSEMBLY:PART_IDX",
                        help="reprocess the named units of finished assemblies")
    parser.add_argument("--retry_failed", action="store_true",
                        help="reprocess only the failed units of finished assemblies")
    args = parser.parse_args()
    if args.compact_existing:
        compact_existing(args.out)
        return
    if args.redo:
        targets = {}
        for item in args.redo:
            assembly, index = item.rsplit(":", 1)
            targets.setdefault(assembly, set()).add(int(index))
        for assembly, only in targets.items():
            process_assembly(assembly, args.out, args.workers, args.timeout, only=only)
        return
    for assembly in args.assemblies or list_assemblies():
        done = (args.out / assembly / "records.json").exists()
        if args.retry_failed:
            if done:
                process_assembly(assembly, args.out, args.workers, args.timeout, retry_failed=True)
            continue
        if done:
            print(f"{assembly}: already processed, skipping", flush=True)
            continue
        process_assembly(assembly, args.out, args.workers, args.timeout)


if __name__ == "__main__":
    main()
