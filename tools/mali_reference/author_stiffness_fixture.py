#!/usr/bin/env python3
"""Author the stiffness fixture: a spun-up MISMIP+ 8 km case with a stiffness factor that varies.

The production configuration runs a stiffness factor other than one on almost every cell (0.247
to 4.055), and a field Albany only reads cannot show that its value is right. The deck is left as
COMPASS writes it (a uniform flow factor, no stiffening line, so the interface's default applies
the field), apart from the thermal coupling.

Painted: ``stiffnessFactor = 0.5 + 1.5 * x_norm``, 0.5 to 2.0 across the domain, inside the
production span, a 4x viscosity range the gate asserts. The run takes 2 years at a fixed 1-year
step with yearly records; the gate holds the first record's solve.

Usage: author_stiffness_fixture.py <source_run_model_dir> <dest_dir>
"""

import re
import sys

import netCDF4
from fixture_case import copy_case, patch_namelist, write_doctoring

S_BASE = 0.5
S_SLOPE = 1.5

DT_PATCHES = {
    "config_run_duration": "'0002-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
}


def main() -> None:
    """Copy the source case, patch its namelist and streams, and paint the stiffness.

    Raises:
        SystemExit: When the namelist or the streams do not hold what a patch replaces.
    """
    src, dest = sys.argv[1], sys.argv[2]
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))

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
    added = '\n    <var name="normalVelocity"/>\n    <var name="stiffnessFactor"/>'
    streams, n = re.subn(r'(\n\s*<var name="thickness"/>)', "\\1" + added, streams, count=1)
    if n != 1:
        raise SystemExit("streams patch failed: no thickness var")
    with open(f"{dest}/streams.landice", "w") as f:
        f.write(streams)

    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        x = ds["xCell"][:].filled(0.0)
        x_norm = (x - x.min()) / (x.max() - x.min())
        ds["stiffnessFactor"][0, :] = S_BASE + S_SLOPE * x_norm

    write_doctoring(
        dest,
        {
            "purpose": "painted-stiffness forward fidelity gate",
            "stiffness": f"{S_BASE} + {S_SLOPE}*x_norm (0.5 -> 2.0)",
            "deck": "STOCK Uniform-A; no stiffening line -> interface default TRUE",
        },
    )
    print(f"AUTHORED stiffness fixture at {dest}")


if __name__ == "__main__":
    main()
