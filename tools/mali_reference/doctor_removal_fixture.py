#!/usr/bin/env python3
"""Author a removal fixture: a MISMIP+ 8 km case with a planted iceberg or grounded islet.

The feature is in the initial state, so MALI's removal steps act at the first step.

The spun-up state is a uniform 100 m sheet with no bare room, so each feature is isolated by a
carved one-cell bare ring, which is what the flood fill and the adjacency tests read:

- ``berg``: a deep interior cell pair (bed below -400 m) at 5 m, floating and non-dynamic (below
  the 10 m threshold), never reached by the fills and never in the velocity solve's active set.
- ``islet``: one deep interior cell at least 40 km from the berg's site, its bed raised to -2 m at
  5 m of ice, grounded, with no grounded or dynamic neighbour, so the island removal takes it.

One feature per case: MALI's island removal runs first in ``li_calve_ice``, and its cleanup after
any island removal flood-fills a coexisting berg as stranded ice before ``li_remove_icebergs`` runs.
The surface mass balance is zeroed on the feature and its ring, since MALI's positive-balance mask
does not zero it on ice, so the planted volume stays exact until removal.

The namelist turns the removal steps on and every other front-maintenance term off (calving
``none``, no calving mask, no restore), and runs 10 years at 1-year steps with yearly records and
one I/O task: with calving ``none``, ``totalCalvingFlux`` is the removal alone. The planted cells
and volume are written to ``doctoring.json`` in the case.

Usage: doctor_removal_fixture.py <source_run_model_dir> <dest_case_dir> <berg|islet>
"""

import sys

import netCDF4
import numpy as np
from fixture_case import (
    Cells,
    copy_case,
    patch_namelist,
    patch_output_stream,
    read_cells,
    set_cell,
    write_doctoring,
)

RHO_I, RHO_O = 918.0, 1028.0  # this case family's namelist values
H_DOCTOR = 5.0
ISLET_BED = -2.0

PATCHES = {
    "config_run_duration": "'0010-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
    "config_apply_calving_mask": ".false.",
    "config_restore_calving_front": ".false.",
    "config_restore_calving_front_prevent_retreat": ".false.",
    "config_remove_icebergs": ".true.",
    "config_remove_small_islands": ".true.",
    "config_basal_mass_bal_float": "'none'",
}


def _features(cells: Cells) -> tuple[list[int], int]:
    """Choose the berg pair and the islet.

    Args:
        cells: The grid's cells.

    Returns:
        ``(berg, islet)``: the deep cell nearest (500 km, 20 km) with its first deep neighbour, and
        the deep cell farthest from the berg's.

    Raises:
        SystemExit: When there are fewer than 20 deep interior cells, the berg's cell has no deep
            neighbour, or the islet is within 40 km of the berg.
    """
    x, y = cells.x, cells.y
    deep = cells.interior() & (cells.bed < -400.0)
    cand = np.flatnonzero(deep)
    if len(cand) < 20:
        raise SystemExit("too few deep interior cells — fixture design fails")
    b0 = int(cand[np.argmin(np.abs(x[cand] - 500e3) + np.abs(y[cand] - 20e3))])
    partners = [k for k in cells.neighbours(b0) if deep[k]]
    if not partners:
        raise SystemExit("berg center has no deep neighbor")
    d_berg = np.hypot(x[cand] - x[b0], y[cand] - y[b0])
    islet = int(cand[np.argmax(d_berg * deep[cand])])
    if np.hypot(x[islet] - x[b0], y[islet] - y[b0]) < 40e3:
        raise SystemExit("islet too close to the berg — selections would interact")
    return [b0, partners[0]], islet


def _plant(ds: netCDF4.Dataset, feature: str) -> tuple[list[int], list[int], float]:
    """Plant the feature and carve its ring in the grid's initial state.

    Args:
        ds: The case's ``landice_grid.nc``, open for writing.
        feature: ``berg`` or ``islet``.

    Returns:
        ``(cells, ring, volume)``: the feature's cells, its carved ring and its ice volume (m3).
    """
    cells = read_cells(ds)
    berg, islet = _features(cells)
    feat_cells = berg if feature == "berg" else [islet]
    ring = sorted({k for c in feat_cells for k in cells.neighbours(c)} - set(feat_cells))
    for c in feat_cells:
        ds["thickness"][0, c] = H_DOCTOR
    for c in ring:
        ds["thickness"][0, c] = 0.0
    if feature == "islet":
        set_cell(ds["bedTopography"], islet, ISLET_BED)
    if "sfcMassBal" in ds.variables:
        for c in feat_cells + ring:
            set_cell(ds["sfcMassBal"], c, 0.0)
    areas = ds["areaCell"][:].filled(0.0)
    return feat_cells, ring, float(H_DOCTOR * areas[feat_cells].sum())


def main() -> None:
    """Copy the source case, patch it and plant the chosen feature.

    Raises:
        SystemExit: When the feature is neither ``berg`` nor ``islet``.
    """
    src, dest, feature = sys.argv[1], sys.argv[2], sys.argv[3]
    if feature not in {"berg", "islet"}:
        raise SystemExit(f"the feature is berg or islet, not {feature}")
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))
    patch_namelist(dest, PATCHES)
    patch_output_stream(dest, "0001-00-00_00:00:00")
    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        feat_cells, ring, volume = _plant(ds, feature)
    write_doctoring(
        dest,
        {
            "feature": feature,
            "cells": [int(c) for c in feat_cells],
            "ring": [int(c) for c in ring],
            "h_doctor_m": H_DOCTOR,
            "islet_bed_m": ISLET_BED if feature == "islet" else None,
            "volume_m3": volume,
            "smb_zeroed": True,
        },
    )
    draft_ok = (RHO_I / RHO_O) * H_DOCTOR
    print(f"DOCTORED {feature} cells {feat_cells} (draft {draft_ok:.2f} m), ring {ring}")
    print(f"COVERAGE volume: {volume:.6e} m^3")


if __name__ == "__main__":
    main()
