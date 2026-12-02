"""Check that the solids loaded here are the parts of the existing pipeline.

For every evaluation unit, volume and surface area of the loaded solids are
compared with processed/properties.csv. A mismatch means the raw indices (and
therefore the labels) would be assigned to the wrong geometry.
"""
import csv
import sys

from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps

from robot.common import ASSEMBLIES_DIR, list_assemblies, merged_units, read_part_map
from robot.preprocess import load_raw_solids

RELATIVE_TOLERANCE = 1e-3


def volume_and_area(solid):
    volume, area = GProp_GProps(), GProp_GProps()
    brepgprop.VolumeProperties(solid, volume)
    brepgprop.SurfaceProperties(solid, area)
    return volume.Mass(), area.Mass()


def main():
    problems = 0
    for assembly in sys.argv[1:] or list_assemblies():
        solids = load_raw_solids(assembly)
        n_raw = read_part_map(assembly)["n_raw"]
        if len(solids) != n_raw:
            print(f"{assembly}: {len(solids)} solids loaded, part_map says {n_raw}  <-- MISMATCH")
            problems += 1
            continue
        measured = [volume_and_area(s) for s in solids]
        with (ASSEMBLIES_DIR / assembly / "processed" / "properties.csv").open() as f:
            reference = list(csv.DictReader(f))
        wrong = 0
        for unit in merged_units(assembly):
            row = reference[unit["part_idx"]]
            for column, value in (("volume", sum(measured[i][0] for i in unit["raw_indices"])),
                                  ("area", sum(measured[i][1] for i in unit["raw_indices"]))):
                expected = float(row[column])
                if abs(value - expected) > RELATIVE_TOLERANCE * max(abs(expected), 1e-9):
                    wrong += 1
                    break
        problems += wrong > 0
        print(f"{assembly}: {len(reference)} units, {wrong} with different volume or area", flush=True)
    print("RESULT:", "all solids match" if not problems else f"{problems} assemblies with problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
