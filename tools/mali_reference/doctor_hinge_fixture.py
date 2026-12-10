#!/usr/bin/env python3
"""Author the hinge fixture: a MISMIP+ 8 km case with a planted piece on its floating shelf.

The piece joins the rest of the velocity solve's finite-element graph through one node.

The element graph is Albany's (``mpas_li_mask.F:529-548``): one triangle per vertex with a dynamic
cell, its three cells its nodes. A non-dynamic cell between a piece and the shelf joins them when
it sits in an active triangle on each side, so the separation is two cells deep everywhere but at
one node: a thin non-dynamic collar ring, then a bare ring, with one shelf cell reaching the collar.
Around a centre cell C the script plants:

- The piece: C and its six neighbours (ring 1) at 100 m. Ring 1's neighbours are all ice, so ring 1
  is non-margin and dynamic by thickness.
- The collar (ring 2), 5 m of initial ice: non-dynamic by thickness (below
  ``config_dynamic_thickness``).
- The moat (ring 3) carved bare but for one cell S3, a ring-3 corner kept at 100 m. It is the only
  ring-3 neighbour of a ring-4 corner, which is therefore a non-margin cell, so S3 is dynamic by
  MALI's own test (``mpas_li_mask.F:397-418``).
- The neck X, the ring-2 corner beside S3. Its triangles with the piece are active through ring 1,
  those with S3 through S3, and the two between hold the collar and the bare flanks only, so X is
  the piece's only node in common with the rest: the hinge. It is non-dynamic (5 m) under MALI's
  rule and the fed-tip rule alike.
- Ring 4 and beyond stay the shelf. Carved cells are not ice at the start, so restore bares them
  again after each step. The surface mass balance is zeroed on rings 0 to 3.

The namelist runs 4 years at 1-year steps with yearly records, one I/O task and a startup write.
The planted cells are written to ``doctoring.json`` in the case.

Usage: doctor_hinge_fixture.py <source_run_model_dir> <dest_case_dir>
"""

import json
import sys

import netCDF4
import numpy as np
from fixture_case import (
    Cells,
    doctor_case,
    read_cells,
    set_cell,
    shelf_centre,
)

RHO_I, RHO_W = 918.0, 1028.0
H_PIECE, H_COLLAR, H_S3 = 100.0, 5.0, 100.0
PATCHES = {
    "config_run_duration": "'0004-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
    "config_restore_calving_front": ".true.",
    "config_remove_icebergs": ".false.",
    "config_remove_small_islands": ".false.",
    "config_calving": "'none'",
}
OUTPUT_VARS = (
    "cellMask",
    "restoreThickness",
    "normalVelocity",
    "uReconstructX",
    "uReconstructY",
    "thickness",
    "deltat",
    "xtime",
    "daysSinceStart",
    "lowerSurface",
    "upperSurface",
    "bedTopography",
)
EXPECTED = {
    "mali_rule": (
        "the piece dynamic and floating, joined to the rest of the FE graph through the "
        "neck's node alone (the collar corner beside S3): a hinge; the component census "
        "sees one supported component"
    ),
    "free_component_rule": (
        "the piece hangs on one node with no support: it leaves the solve, its edges "
        "carry zero and its mass stays"
    ),
}


def _neck(cells: Cells, rings: list[list[int]]) -> tuple[int, int]:
    """Choose the neck and the shelf link beyond it.

    Args:
        cells: The grid's cells.
        rings: Rings 1 to 3 around the centre.

    Returns:
        ``(X, S3)``: the ring-2 corner nearest the grounding line, and its one ring-3 neighbour that
        touches no other ring-2 cell.

    Raises:
        SystemExit: When the corner has not exactly one such ring-3 cell.
    """
    r1, r2, r3 = rings
    corners2 = [q for q in r2 if sum(1 for m in cells.neighbours(q) if m in r1) == 1]
    neck = int(min(corners2, key=lambda q: cells.x[q]))
    beyond = [
        q
        for q in cells.neighbours(neck)
        if q in r3 and sum(1 for m in cells.neighbours(q) if m in r2) == 1
    ]
    if len(beyond) != 1:
        raise SystemExit(f"the corner {neck} has {len(beyond)} ring-3 cells beyond it")
    return neck, int(beyond[0])


def _plant(ds: netCDF4.Dataset) -> dict:
    """Plant the piece, its collar, its moat and the shelf link in the grid's initial state.

    Args:
        ds: The case's ``landice_grid.nc``, open for writing.

    Returns:
        The planting's record.

    Raises:
        SystemExit: When the shelf link has no non-margin ring-4 neighbour, so it would be a
            sentinel.
    """
    cells = read_cells(ds)
    h = cells.thickness
    floating = (h > 0) & (cells.bed + h * RHO_I / RHO_W < 0.0)
    c0 = shelf_centre(cells, floating, 5)
    r1, r2, r3, r4 = cells.rings(c0, 4)
    neck, s3 = _neck(cells, [r1, r2, r3])
    moat = sorted(set(r3) - {s3})
    planted = [*((q, H_PIECE) for q in [c0, *r1]), *((q, H_COLLAR) for q in r2)]
    planted += [*((q, 0.0) for q in moat), (s3, H_S3)]
    for q, value in planted:
        ds["thickness"][0, q] = value
    if "sfcMassBal" in ds.variables:
        for q in [c0, *r1, *r2, *r3]:
            set_cell(ds["sfcMassBal"], q, 0.0)
    ice = np.asarray(ds["thickness"][0, :].filled(0.0)) > 0.0
    r4c = [
        q
        for q in cells.neighbours(s3)
        if q in r4 and sum(1 for m in cells.neighbours(q) if m in r3) == 1
    ]
    if not r4c or not all(ice[q] for q in cells.neighbours(r4c[0])):
        raise SystemExit("S3 has no non-margin ring-4 neighbour: it would be a sentinel")
    piece = [c0] + [int(q) for q in r1]
    return {
        "feature": "hinge",
        "piece": piece,
        "neck": neck,
        "shelf_link": s3,
        "collar": [int(q) for q in r2],
        "moat": [int(q) for q in moat],
        "h_m": {"piece": H_PIECE, "collar": H_COLLAR, "shelf_link": H_S3},
        "piece_km2": float(ds["areaCell"][:].filled(0.0)[piece].sum() / 1e6),
        "centre_xy_km": [float(cells.x[c0] / 1e3), float(cells.y[c0] / 1e3)],
        "expected": EXPECTED,
    }


def main() -> None:
    """Copy the source case, patch it and plant the hinge."""
    doc = doctor_case(sys.argv[1], sys.argv[2], PATCHES, OUTPUT_VARS, _plant)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
