"""
Convert robot assemblies into one UV-Net graph per PART instead of per solid.

``process.assembly_to_graphs`` writes one graph per raw solid, so a rolling
bearing made of rings and balls becomes several samples, and solids without
usable edges (the balls) are lost. Here all solids of a merged part become ONE
sample, built from an occwl ``Compound``, which matches the evaluation unit of
Robot_Classifier and Brep2Shape (``part_map.json``: raw solid -> merged part).

Placement: ``assembly_to_graphs`` resets each solid to its local frame. Doing
that to every solid of a bearing would stack the rings and balls on top of each
other. A multi-solid part is therefore expressed in the local frame of its first
solid, with the other solids rigidly placed relative to it and the transform
baked into the geometry. A single-solid part takes the same code path as
``assembly_to_graphs``.

Inside a compound no graph edges connect different solids, so a part's graph has
one or more unconnected components. A solid without edges (a ball with a single
spherical face) stays in the graph as an isolated node.

Outputs (into ``output``)::

    <assembly_slug>__unit<merged_idx>.bin
    labels.json, assembly_map.json, class_names.json   # as assembly_to_graphs
    unit_members.json                                  # {stem: [raw solid indices]}
    conversion_report.json

Usage::

    python -m process.assembly_to_unit_graphs Assemblies ./robot_graphs_units \
        --part_maps ../Robot_Classifier/Assemblies
    python -m process.assembly_to_unit_graphs ... --only_multi_solid
"""
import argparse
import json
import pathlib
import traceback

from process.assembly_to_graphs import (
    CLASS_NAMES,
    _find_step_and_csv,
    _load_labels,
    _slugify,
)


def read_units(part_map_path: pathlib.Path):
    """Return {merged_idx: [raw solid indices]} from a ``part_map.json``."""
    part_map = json.loads(part_map_path.read_text())
    units = {}
    for raw, merged in part_map["old_to_new"].items():
        units.setdefault(int(merged), []).append(int(raw))
    if len(units) != part_map["n_merged"]:
        raise ValueError(f"{part_map_path}: {len(units)} units != n_merged")
    return {merged: sorted(raws) for merged, raws in sorted(units.items())}


def relative_placements(solids):
    """Rigid placement of each solid relative to the first one, as gp_Trsf."""
    first_inverse = solids[0].topods_shape().Location().Inverted()
    return [
        first_inverse.Multiplied(solid.topods_shape().Location()).Transformation()
        for solid in solids
    ]


def unit_shape(solids):
    """occwl shape of one part: a solid, or a compound with baked placements."""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import TopoDS_Compound
    from occwl.compound import Compound

    if len(solids) == 1:
        solids[0].set_transform_to_identity()
        return solids[0]

    placements = relative_placements(solids)
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    for solid, placement in zip(solids, placements):
        local = solid.topods_shape().Located(TopLoc_Location())
        builder.Add(compound, BRepBuilderAPI_Transform(local, placement, True).Shape())
    return Compound(compound)


def process_assembly(assembly_dir, part_map_path, output_dir, only_multi_solid,
                     curv_u, surf_u, surf_v):
    """Process one assembly folder. Returns a report dict (never raises)."""
    slug = _slugify(assembly_dir.name)
    report = {
        "assembly": assembly_dir.name,
        "slug": slug,
        "status": "ok",
        "num_solids": None,
        "num_units": None,
        "num_written": 0,
        "skipped_units": [],
        "warnings": [],
        "records": [],  # list of (bin_stem, class_index, raw indices)
    }
    try:
        import dgl
        from occwl.io import load_step
        from process.solid_to_graph import build_graph

        step_files, csv_files = _find_step_and_csv(assembly_dir)
        if not step_files or not csv_files:
            report["status"] = "skipped:missing_step_or_csv"
            return report
        labels_by_index, label_warnings = _load_labels(csv_files[0])
        report["warnings"].extend(label_warnings)
        if labels_by_index is None:
            report["status"] = "skipped:unparsable_labels"
            return report

        units = read_units(part_map_path)
        report["num_units"] = len(units)
        solids = load_step(step_files[0])
        report["num_solids"] = len(solids)
        if len(solids) != len(labels_by_index):
            report["status"] = "skipped:count_mismatch"
            return report

        for merged, raws in units.items():
            if only_multi_solid and len(raws) == 1:
                continue
            bin_stem = f"{slug}__unit{merged}"
            classes = {labels_by_index[raw] for raw in raws}
            if len(classes) != 1:
                report["skipped_units"].append(
                    {"unit": merged, "raw": raws, "reason": f"mixed labels {sorted(classes)}"}
                )
                continue
            try:
                shape = unit_shape([solids[raw] for raw in raws])
                graph = build_graph(shape, curv_u, surf_u, surf_v)
            except Exception as exc:  # noqa: BLE001 - keep going on bad parts
                report["skipped_units"].append(
                    {"unit": merged, "raw": raws, "reason": f"build_graph error: {exc}"}
                )
                continue
            # Mirror BaseDataset's guard: graphs with no edges are unusable.
            if graph.num_edges() == 0 or graph.edata["x"].size(0) == 0:
                report["skipped_units"].append(
                    {"unit": merged, "raw": raws, "reason": "no usable edges"}
                )
                continue
            dgl.data.utils.save_graphs(
                str(output_dir.joinpath(bin_stem + ".bin")), [graph]
            )
            report["records"].append((bin_stem, int(classes.pop()), raws))
            report["num_written"] += 1
    except Exception as exc:  # noqa: BLE001
        report["status"] = f"error:{exc}"
        report["warnings"].append(traceback.format_exc())
    return report


def process(args):
    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    part_maps = pathlib.Path(args.part_maps)
    output_path.mkdir(parents=True, exist_ok=True)

    labels, assembly_map, members, reports = {}, {}, {}, []
    for adir in sorted(p for p in input_path.iterdir() if p.is_dir()):
        print(f"  processing {adir.name} ...", flush=True)
        rep = process_assembly(
            adir, part_maps / adir.name / "processed" / "part_map.json", output_path,
            args.only_multi_solid, args.curv_u_samples, args.surf_u_samples,
            args.surf_v_samples,
        )
        for bin_stem, cls_idx, raws in rep.pop("records"):
            labels[bin_stem] = cls_idx
            assembly_map[bin_stem] = rep["slug"]
            members[bin_stem] = raws
        reports.append(rep)
        print(f"    -> status={rep['status']} units={rep['num_units']} "
              f"written={rep['num_written']} skipped={len(rep['skipped_units'])}", flush=True)

    outputs = {
        "labels.json": labels,
        "assembly_map.json": assembly_map,
        "class_names.json": CLASS_NAMES,
        "unit_members.json": members,
        "conversion_report.json": reports,
    }
    for name, content in outputs.items():
        (output_path / name).write_text(json.dumps(content, indent=2))
    print(f"units written: {len(labels)}, to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        "Convert assembly STEP files into per-part UV-Net DGL graphs"
    )
    parser.add_argument("input", type=str, help="Root folder containing assembly subfolders")
    parser.add_argument("output", type=str, help="Output folder for per-part .bin graphs")
    parser.add_argument("--part_maps", type=str, required=True,
                        help="Root with <assembly>/processed/part_map.json")
    parser.add_argument("--only_multi_solid", action="store_true",
                        help="Convert only parts made of several solids")
    parser.add_argument("--curv_u_samples", type=int, default=10)
    parser.add_argument("--surf_u_samples", type=int, default=10)
    parser.add_argument("--surf_v_samples", type=int, default=10)
    args = parser.parse_args()
    process(args)


if __name__ == "__main__":
    main()
