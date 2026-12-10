#!/usr/bin/env python3
"""Author the thermal-evolution fixture: enthalpy benchmark A's first phase, temperature solver.

The run has no velocity solve, no tracer advection and no surface mass balance, so the column
thermal solve is its only physics, and each record follows the last by
`jaxmali.conservation.energy`'s column solve alone. The namelist sets ``config_thermal_solver =
'temperature'``, as the production configuration does; the output stream gains
``groundedBasalMassBal``; and the surface air temperature is raised to 268.15 K, the experiment's
warm phase, so the 100 kyr run warms the bed to its pressure melting point and the boundary switch,
the internal capping and the basal melt act (the gate asserts all three). At the phase's own
-30 degC the bed only cools.

Usage: author_thermal_fixture.py <source_phase1_dir> <dest_case_dir>
"""

import re
import sys

import netCDF4
from fixture_case import copy_case, patch_namelist, write_doctoring

WARM_SURFACE_K = 268.15


def main() -> None:
    """Copy the source case, set its thermal solver, add the melt output and warm its surface.

    Raises:
        SystemExit: When the namelist or the streams do not hold what a patch replaces.
    """
    src, dest = sys.argv[1], sys.argv[2]
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))

    patch_namelist(dest, {"config_thermal_solver": "'temperature'"})

    with open(f"{dest}/streams.landice") as f:
        streams = f.read()
    streams, n = re.subn(
        r'(\n(\s*)<var name="basalTemperature"/>)',
        '\\1\n\\2<var name="groundedBasalMassBal"/>',
        streams,
        count=1,
    )
    if n != 1:
        raise SystemExit("streams patch failed: no basalTemperature var in output")
    with open(f"{dest}/streams.landice", "w") as f:
        f.write(streams)

    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        ds["surfaceAirTemperature"][:] = WARM_SURFACE_K

    write_doctoring(
        dest,
        {
            "base": "enthalpy_benchmark_A phase1",
            "patch": "config_thermal_solver: enthalpy -> temperature",
            "surface_air_temperature_k": WARM_SURFACE_K,
            "added_output": ["groundedBasalMassBal"],
            "why": "hist_08 runs temperature; column-only physics gates "
            "the vertical solver in isolation; warm surface drives the bed "
            "to PMP so the boundary switch and melt budget are exercised",
        },
    )
    print("AUTHORED thermal fixture (temperature solver) at", dest)


if __name__ == "__main__":
    main()
