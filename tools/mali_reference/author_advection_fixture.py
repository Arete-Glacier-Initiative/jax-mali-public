#!/usr/bin/env python3
"""Author the per-layer advection fixture: EISMINT2 run at a fixed step with velocities written.

EISMINT2 runs ``config_thermal_solver = 'temperature'`` with ``tracer_advection = 'fo'``, so the
temperature advects with the flow. With experiment F's forcing painted and the dome seeded from the
source run's last record, each record follows the last by MALI's composed step: the column thermal
solve first (``fe_rk.F:291``), then per-layer advection, the layered surface mass balance and the
sigma remap, driven by MALI's own velocities. A 1-year step is within the advective CFL bound
(about 14 m/a on 25 km cells).

The namelist runs 200 years at a fixed 1-year step with a startup write; the output stream writes
every step and gains ``normalVelocity``, ``layerThickness``, ``basalWaterThickness``,
``groundedBasalMassBal`` and ``basalFrictionFlux``.

Usage: author_advection_fixture.py <source_1proc_run_dir> <dest_case_dir>
"""

import re
import shutil
import sys

import netCDF4
import numpy as np
from fixture_case import copy_case, patch_namelist, write_doctoring

# EISMINT2 experiment F's forcing (COMPASS's ``run_experiment.py:145-290``): the harvested mesh
# carries none, so it is painted here. The initial state is seeded from the source run's last record
# (a developed dome, 1500 m at most): from rest, 200 years have almost no flow to advect.
SCYR = 3600.0 * 24.0 * 365.0
RHOI = 910.0
SUMMIT = 750000.0
MMAX = 0.5 / SCYR  # m/s
SB = 1.0e-2 / SCYR / 1000.0  # m/s per m
REL = 450000.0  # m
TMIN = 223.15  # K (experiment F)
ST = 1.67e-2 / 1000.0  # K/m
BETA = 1.0e8

DT_PATCHES = {
    "config_dt": "'0001-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_run_duration": "'0200-00-00_00:00:00'",
    "config_write_output_on_startup": ".true.",
}
ADDED_VARS = (
    "normalVelocity",
    "layerThickness",
    "basalWaterThickness",
    "groundedBasalMassBal",
    "basalFrictionFlux",
)


def main() -> None:
    """Copy the source run's case, paint its forcing, seed its state and patch it.

    Raises:
        SystemExit: When the namelist or the streams do not hold what a patch replaces.
    """
    src, dest = sys.argv[1], sys.argv[2]
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))
    # The harvest renames the input to landice_grid.nc, and the case's input stream reads
    # initial_condition.nc, so the painted grid is written to both.
    with netCDF4.Dataset(f"{src}/output.nc") as out:
        h_final = out["thickness"][-1, :].filled(0.0)
        t_final = out["temperature"][-1, :, :].filled(273.15)
        tb_final = out["basalTemperature"][-1, :].filled(273.15)
        ts_final = out["surfaceTemperature"][-1, :].filled(273.15)
    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        x = ds["xCell"][:].filled(0.0)
        y = ds["yCell"][:].filled(0.0)
        r = np.hypot(x - SUMMIT, y - SUMMIT)
        ds["sfcMassBal"][0, :] = np.minimum(MMAX, SB * (REL - r)) * RHOI
        ds["surfaceAirTemperature"][0, :] = TMIN + ST * r
        if "beta" in ds.variables:
            ds["beta"][0, :] = BETA
        ds["thickness"][0, :] = h_final
        ds["temperature"][0, :, :] = t_final
        if "basalTemperature" in ds.variables:
            ds["basalTemperature"][0, :] = tb_final
        if "surfaceTemperature" in ds.variables:
            ds["surfaceTemperature"][0, :] = ts_final
    shutil.copy(f"{dest}/landice_grid.nc", f"{dest}/initial_condition.nc")

    patch_namelist(dest, DT_PATCHES)

    with open(f"{dest}/streams.landice") as f:
        streams = f.read()
    streams, n = re.subn(
        r'(<stream name="output"[^>]*output_interval=")[^"]*(")',
        r"\g<1>0001-00-00_00:00:00\g<2>",
        streams,
        count=1,
        flags=re.DOTALL,
    )
    if n != 1:
        raise SystemExit("streams patch failed: output_interval")
    added = "".join(f'\n    <var name="{v}"/>' for v in ADDED_VARS)
    streams, n = re.subn(r'(\n\s*<var name="temperature"/>)', "\\1" + added, streams, count=1)
    if n != 1:
        raise SystemExit("streams patch failed: no temperature var in output")
    with open(f"{dest}/streams.landice", "w") as f:
        f.write(streams)

    write_doctoring(
        dest,
        {
            "base": "eismint2 decomposition_test 1proc_run",
            "patches": DT_PATCHES,
            "output_interval": "0001-00-00 (EVERY step: velocity is per-step "
            "state; the machinery gate steps one dt per record)",
            "added_output": list(ADDED_VARS),
            "why": "fixed-dt re-run WITH velocity records and EISMINT2-F "
            "forcing painted + dome seeded from the source's final record: "
            "the machinery gate drives our composed step with MALI's own "
            "per-step layerNormalVelocity",
        },
    )
    print(f"AUTHORED advection fixture at {dest}")


if __name__ == "__main__":
    main()
