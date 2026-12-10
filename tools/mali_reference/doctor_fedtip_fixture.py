#!/usr/bin/env python3
"""Author the fed-tip fixture: a MISMIP+ 8 km case with a planted two-cell tongue at its front.

MALI's mask rule makes the tongue non-dynamic at every solve while the shelf feeds it.

MALI's rule (``mpas_li_mask.F:397-418``): a floating margin cell beside open ocean is non-dynamic
unless it is at least 0.95 of its thinnest iced non-margin neighbour, and with no such neighbour
the reference stays 1e36 (``:401``), so the cell is non-dynamic at any thickness. A cell beyond a
straight front has only margin neighbours, so it is such a sentinel: fed by a dynamic neighbour, it
takes inflow across that edge and never solves a velocity of its own.

The script copies a MISMIP+ 8 km spun-up case (a 100 m shelf, restore on, the fill and islands off,
calving ``none``) and plants the tongue R, T1, T2:

- T2 is a front cell near the channel centre (y = 40 km), T1 its neighbour toward the grounding
  line, R T1's. Every other ice neighbour of T1 and T2 is carved bare (not ice at the start, so
  restore bares it again after each step). T1 and T2 keep their 100 m.
- Under MALI's rule T1 and T2 are sentinels: T1 is fed across its edge with R, and T2 is reached
  only through T1.
- Under the fed-tip variant T1 is promoted in the first pass (at least 0.95 of R) and T2 in the
  second (at least 0.95 of T1), so the variant's fixed point is exercised.

The namelist runs 4 years at 1-year steps with yearly records, one I/O task and a startup write.
The planted cells are written to ``doctoring.json`` in the case.

Usage: doctor_fedtip_fixture.py <source_run_model_dir> <dest_case_dir>
"""

import json
import sys

import netCDF4
import numpy as np
from fixture_case import (
    Cells,
    doctor_case,
    read_cells,
)

RHO_I, RHO_W = 918.0, 1028.0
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


def _tongue(cells: Cells, floating: np.ndarray, front: list[int]) -> tuple[int, int, int]:
    """Choose the tongue: the front cell nearest the channel centre with a floating run behind it.

    Args:
        cells: The grid's cells.
        floating: Whether each cell is floating ice.
        front: The floating cells beside open ocean.

    Returns:
        ``(R, T1, T2)``: T2 the front cell, T1 its neighbour toward the grounding line, R T1's.

    Raises:
        SystemExit: When no interior front cell has a floating interior run behind it.
    """
    interior = cells.interior()
    x = cells.x
    best = None
    for t2 in (t for t in front if interior[t]):
        t1 = min(cells.neighbours(t2), key=lambda q: x[q])
        r = min(cells.neighbours(t1), key=lambda q: x[q])
        behind = floating[t1] and floating[r] and interior[t1] and interior[r]
        if not behind or x[t1] >= x[t2] or x[r] >= x[t1]:
            continue
        score = abs(cells.y[t2] - 40e3)
        if best is None or score < best[0]:
            best = (score, r, t1, t2)
    if best is None:
        raise SystemExit("no front cell with a floating two-cell run behind it")
    return best[1], best[2], best[3]


def _check_tongue(
    cells: Cells, h2: np.ndarray, bed: np.ndarray, tongue: tuple[int, int, int]
) -> None:
    """Check the carved tongue is two sentinels the variant promotes.

    Args:
        cells: The grid's cells.
        h2: The thickness after carving (m).
        bed: Bed elevation (m).
        tongue: ``(R, T1, T2)``.

    Raises:
        SystemExit: When T1 or T2 keeps a non-margin ice neighbour or no open-ocean neighbour, T2
            touches ice other than T1, or the tongue is below 0.95 of its feeder.
    """
    r, t1, t2 = tongue
    ice2 = h2 > 0.0
    ocean2 = ~ice2 & (bed < 0.0)
    margin2 = np.array(
        [ice2[i] and any(not ice2[q] for q in cells.neighbours(i)) for i in range(cells.count)]
    )
    for c in (t1, t2):
        if any(ice2[q] and not margin2[q] for q in cells.neighbours(c)):
            raise SystemExit(f"cell {c} keeps a non-margin ice neighbour: not a sentinel")
        if not any(ocean2[q] for q in cells.neighbours(c)):
            raise SystemExit(f"cell {c} has no open-ocean neighbour")
    if [q for q in cells.neighbours(t2) if ice2[q]] != [t1]:
        raise SystemExit("T2 touches ice other than T1: the fixed point would not be needed")
    if min(float(h2[t1]), float(h2[t2])) < 0.95 * float(h2[r]):
        raise SystemExit("the tongue is below 0.95 x its feeder: the variant would not fire")


def _plant(ds: netCDF4.Dataset) -> dict:
    """Plant the tongue in the grid's initial state.

    Args:
        ds: The case's ``landice_grid.nc``, open for writing.

    Returns:
        The planting's record.

    Raises:
        SystemExit: When a carved cell is grounded, so the moat would not be ocean.
    """
    cells = read_cells(ds)
    h, bed = cells.thickness, cells.bed
    ice = h > 0.0
    floating = ice & (bed + h * RHO_I / RHO_W < 0.0)
    ocean = ~ice & (bed < 0.0)
    front = [
        i for i in range(cells.count) if floating[i] and any(ocean[q] for q in cells.neighbours(i))
    ]
    r, t1, t2 = _tongue(cells, floating, front)
    carved = sorted(
        {q for c in (t1, t2) for q in cells.neighbours(c) if ice[q] and q not in (r, t1, t2)}
    )
    if any(not floating[q] for q in carved):
        raise SystemExit("a carved cell is grounded: the moat would not be ocean")
    for q in carved:
        ds["thickness"][0, q] = 0.0
    h2 = np.asarray(ds["thickness"][0, :].filled(0.0))
    _check_tongue(cells, h2, bed, (r, t1, t2))
    areas = ds["areaCell"][:].filled(0.0)
    return {
        "feature": "fedtip",
        "tongue": [int(t1), int(t2)],
        "feeder": int(r),
        "carved": [int(q) for q in carved],
        "h_m": {"t1": float(h2[t1]), "t2": float(h2[t2]), "feeder": float(h2[r])},
        "tongue_km2": float(areas[[t1, t2]].sum() / 1e6),
        "t2_xy_km": [float(cells.x[t2] / 1e3), float(cells.y[t2] / 1e3)],
        "expected": {
            "mali_rule": (
                "T1 and T2 sentinels (only margin ice neighbours): non-dynamic at every "
                "solve; T1 fed across its edge with R, T2 reached only through T1"
            ),
            "fed_tip_rule": (
                "T1 promoted in pass 1 (>= 0.95 x R), T2 in pass 2 (>= 0.95 x T1): the fixed point"
            ),
        },
    }


def main() -> None:
    """Copy the source case, patch it and plant the tongue."""
    doc = doctor_case(sys.argv[1], sys.argv[2], PATCHES, OUTPUT_VARS, _plant)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
