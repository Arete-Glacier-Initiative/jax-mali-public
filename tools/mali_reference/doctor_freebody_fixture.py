#!/usr/bin/env python3
"""Author the free-body fixture: a MISMIP+ 8 km case with a planted piece on its floating shelf.

With restore and the iceberg fill on, MALI's step order solves on the piece as a free body for one
solve.

The fill (``li_remove_icebergs``) runs before restore, and the dynamic bit's demotion
(``mpas_li_mask.F:394-418``: a floating margin cell beside open ocean thinner than 0.95 of its
thinnest non-margin iced neighbour) reads the open-ocean neighbour that restore recreates after
the fill. So a piece whose only link to the shelf is a demotable cell beside restore-bared cells is
reached by the fill, bared and demoted at the solve, and removed by the fill one step later, when
the link has thinned below the dynamic threshold.

The script copies a MISMIP+ 8 km spun-up case (a uniform 100 m shelf) and plants, around a centre
cell C, a geometry timed by the surface mass balance, since at the start nothing has advected and
MALI's start-time fill (``mpas_li_core.F:838``) would remove a piece whose link is already demoted:

- The piece: C at 20 m and its six neighbours (ring 1) at 25 m, dynamic at every solve.
- The thin collar (ring 2 but the link), 5 m of initial ice: floating, non-dynamic and never bared,
  which keeps ring 1 off the margin.
- The link L1 (the ring-2 cell nearest the grounding line), 24 m with a surface mass balance of
  -13 m/a: kept at the start (24 is at least 0.95 of 25), dynamic at year 1's fill, demoted after
  restore bares ring 3, and at 0 m by year 2's fill, which then removes the piece.
- The second link L2 (L1's ring-3 neighbour nearest the grounding line), 96 m at -2 m/a: demoted
  at year 1's solve, so the non-dynamic moat is two cells wide there and the piece is free in the
  finite-element graph for one solve.
- The bare ring (ring 3 but L2), carved bare: not initial ice, so restore bares it after each step.
- The surface mass balance is zeroed on the piece, the collar and the bare ring.

The namelist runs 4 years at 1-year steps with yearly records, restore, the fill and islands on,
one I/O task, no floating basal melt and calving ``none``. The planted cells are written to
``doctoring.json`` in the case.

Usage: doctor_freebody_fixture.py <source_run_model_dir> <dest_case_dir>
"""

import json
import sys

import netCDF4
from fixture_case import (
    doctor_case,
    read_cells,
    set_cell,
    shelf_centre,
)

RHO_I = 918.0
SPY = 31536000.0
H_C, H_R, H_L1, H_L2, H_COLLAR = 20.0, 25.0, 24.0, 96.0, 5.0
SMB_L1_M_A, SMB_L2_M_A = -13.0, -2.0
PATCHES = {
    "config_run_duration": "'0004-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
    "config_apply_calving_mask": ".false.",
    "config_restore_calving_front": ".true.",
    "config_restore_calving_front_prevent_retreat": ".false.",
    "config_remove_icebergs": ".true.",
    "config_remove_small_islands": ".true.",
    "config_basal_mass_bal_float": "'none'",
    "config_calving": "'none'",
}
OUTPUT_VARS = (
    "cellMask",
    "calvingThickness",
    "calvingThicknessFromThreshold",
    "restoreThickness",
    "normalVelocity",
    "uReconstructX",
    "uReconstructY",
    "thickness",
    "deltat",
    "xtime",
    "lowerSurface",
    "upperSurface",
    "bedTopography",
)
EXPECTED = {
    "init": (
        "the piece connected through L1 (24 >= 0.95 x 25) and L2 (96 >= 0.95 x 100): not removed"
    ),
    "year_1_solve": (
        "L1 at 11 m and L2 at 94 m demoted after restore bares the moat: "
        "the piece FREE in the FE graph"
    ),
    "year_2_fill": (
        "L1 at 0 m: the fill removes the piece (calvingThicknessFromThreshold > 0 on it)"
    ),
}


def _set_balance(ds: netCDF4.Dataset, zeroed: list[int], links: tuple[int, int]) -> None:
    """Zero the surface mass balance on the planted cells and set the links' rates.

    Args:
        ds: The case's ``landice_grid.nc``, open for writing.
        zeroed: The piece's, the collar's and the bare ring's cells.
        links: ``(L1, L2)``.
    """
    if "sfcMassBal" not in ds.variables:
        return
    smb = ds["sfcMassBal"]
    for c in zeroed:
        set_cell(smb, c, 0.0)
    for c, rate in zip(links, (SMB_L1_M_A, SMB_L2_M_A), strict=True):
        set_cell(smb, c, rate * RHO_I / SPY)  # m/a of ice -> kg m-2 s-1


def _plant(ds: netCDF4.Dataset) -> dict:
    """Plant the piece, its collar, its links and the bare ring in the grid's initial state.

    Args:
        ds: The case's ``landice_grid.nc``, open for writing.

    Returns:
        The planting's record.
    """
    cells = read_cells(ds)
    h, x = cells.thickness, cells.x
    floating = (h > 0) & (cells.bed + h * RHO_I / 1028.0 < 0.0)
    c0 = shelf_centre(cells, floating, 4)
    r1, r2, r3 = cells.rings(c0, 3)
    l1 = int(min(r2, key=lambda q: x[q]))
    l2 = int(min([q for q in cells.neighbours(l1) if q in r3], key=lambda q: x[q]))
    collar = sorted(set(r2) - {l1})
    moat = sorted(set(r3) - {l2})
    planted = [(c0, H_C), *((c, H_R) for c in r1), *((c, H_COLLAR) for c in collar)]
    planted += [(l1, H_L1), (l2, H_L2), *((c, 0.0) for c in moat)]
    for c, value in planted:
        ds["thickness"][0, c] = value
    _set_balance(ds, [c0, *r1, *collar, *moat], (l1, l2))
    areas = ds["areaCell"][:].filled(0.0)
    piece = [c0] + [int(c) for c in r1]
    return {
        "feature": "freebody",
        "piece": piece,
        "centre": c0,
        "link_l1": l1,
        "link_l2": l2,
        "collar": [int(c) for c in collar],
        "moat": [int(c) for c in moat],
        "h_m": {"centre": H_C, "ring": H_R, "l1": H_L1, "l2": H_L2, "collar": H_COLLAR},
        "smb_m_a": {"l1": SMB_L1_M_A, "l2": SMB_L2_M_A, "piece_collar_and_moat": 0.0},
        "piece_km2": float(areas[piece].sum() / 1e6),
        "centre_xy_km": [float(x[c0] / 1e3), float(cells.y[c0] / 1e3)],
        "expected": EXPECTED,
    }


def main() -> None:
    """Copy the source case, patch it and plant the piece."""
    doc = doctor_case(sys.argv[1], sys.argv[2], PATCHES, OUTPUT_VARS, _plant)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
