"""Export the raw solids of an assembly as BREP files.

The STEP reader of OpenCascade 7.5.1 (the Brep2Shape environment) splits
`controlled-stacking` into 67 solids, while the existing pipeline (and
part_map.json) has 56. Run this in an environment with a newer OpenCascade
(7.9.0 reproduces part_map.json); robot.preprocess then reads the exported
solids instead of the STEP file, so the raw indices match.

    python -m robot.export_solids controlled-stacking
"""
import sys

from OCC.Core.BRepTools import breptools
from OCC.Core.TopTools import TopTools_FormatVersion_VERSION_1

from robot.common import REPO, find_step, read_part_map
from robot.preprocess import load_step_solids

RAW_SOLIDS_DIR = REPO / "data" / "raw_solids"


def main():
    for assembly in sys.argv[1:]:
        solids = load_step_solids(find_step(assembly))
        expected = read_part_map(assembly)["n_raw"]
        if len(solids) != expected:
            sys.exit(f"{assembly}: {len(solids)} solids, part_map says {expected}")
        out = RAW_SOLIDS_DIR / assembly
        out.mkdir(parents=True, exist_ok=True)
        for index, solid in enumerate(solids):
            breptools.Write(solid, str(out / f"solid_{index:04d}.brep"), False, False,
                            TopTools_FormatVersion_VERSION_1)
        print(f"{assembly}: wrote {len(solids)} solids to {out}")


if __name__ == "__main__":
    main()
