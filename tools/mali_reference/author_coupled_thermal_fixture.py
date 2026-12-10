#!/usr/bin/env python3
"""Author the coupled thermal fixture: a MISMIP+ 8 km case whose temperature evolves and is coupled.

The temperature sets the viscosity.

Both couplings are on. ``config_thermal_solver = 'temperature'`` evolves the temperature, and the
deck's ``LandIce Viscosity`` sublist is removed, so Albany's interface takes its default flow rate
type, ``Temperature Based``, as the production configuration does.

Painted: a temperature with a horizontal gradient at the surface (so the velocity can see spatial
thermal structure) warming linearly in sigma toward the bed, a surface air temperature matching
the surface, and a basal heat flux of 4.2e-2 W/m2. The output stream writes every year and gains
the fields the gate drives and compares, ``wachspressWeightVertex`` (MALI's vertex-to-cell map for
the dissipation) among them, with ``normalVelocity`` and the reconstructed velocities.

Usage: author_coupled_thermal_fixture.py <source_run_model_dir> <dest_dir>
"""

import re
import sys

import netCDF4
import numpy as np
from fixture_case import copy_case, patch_namelist, write_doctoring

T_SURFACE_BASE = 243.15  # K at x_min
T_SURFACE_SLOPE = 12.0  # K across the domain (the margin the gate asserts)
T_BED_OFFSET = 15.0  # K warmer at the bed than the surface (linear in sigma)
BASAL_HEAT_FLUX = 4.2e-2  # W/m^2

DT_PATCHES = {
    "config_thermal_solver": "'temperature'",
    "config_run_duration": "'0010-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
}
ADDED_VARS = (
    "temperature",
    "normalVelocity",
    "uReconstructX",
    "uReconstructY",
    "basalTemperature",
    "basalWaterThickness",
    "surfaceTemperature",
    "heatDissipation",
    "basalFrictionFlux",
    "groundedBasalMassBal",
    "wachspressWeightVertex",
)


def main() -> None:
    """Copy the source case, patch its namelist, deck and streams, and paint its thermal state.

    Raises:
        SystemExit: When the namelist, deck or streams do not hold what a patch replaces.
    """
    src, dest = sys.argv[1], sys.argv[2]
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))

    patch_namelist(dest, DT_PATCHES)

    # the viscosity's coupling: without the sublist the interface takes Temperature Based, its
    # default (Interface.cpp:749-821 fills each parameter's default)
    with open(f"{dest}/albany_input.yaml") as f:
        deck = f.read()
    deck, n = re.subn(r"    LandIce Viscosity:\n(      .*\n)+\n?", "", deck)
    if n != 1 or "LandIce Viscosity" in deck:
        raise SystemExit("deck patch failed: Viscosity sublist not removed cleanly")
    with open(f"{dest}/albany_input.yaml", "w") as f:
        f.write(deck)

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
    streams, n = re.subn(r'(\n\s*<var name="thickness"/>)', "\\1" + added, streams, count=1)
    if n != 1:
        raise SystemExit("streams patch failed: no thickness var in output")
    with open(f"{dest}/streams.landice", "w") as f:
        f.write(streams)

    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        x = ds["xCell"][:].filled(0.0)
        x_norm = (x - x.min()) / (x.max() - x.min())
        t_surf = T_SURFACE_BASE + T_SURFACE_SLOPE * x_norm
        frac = ds["layerThicknessFractions"][:].filled(0.0).squeeze()
        sc = np.cumsum(frac) - 0.5 * frac  # layer-center sigma
        t3d = t_surf[:, None] + T_BED_OFFSET * sc[None, :]
        ds["temperature"][0, :, :] = t3d
        ds["surfaceAirTemperature"][0, :] = t_surf
        ds["basalHeatFlux"][0, :] = BASAL_HEAT_FLUX

    write_doctoring(
        dest,
        {
            "purpose": "g4 coupled T-feeds-velocity gate",
            "switches": {
                "thermal_solver": "temperature",
                "deck": "Viscosity sublist DELETED -> Temperature Based default",
            },
            "t_surface_base_k": T_SURFACE_BASE,
            "t_surface_slope_k": T_SURFACE_SLOPE,
            "t_bed_offset_k": T_BED_OFFSET,
            "basal_heat_flux": BASAL_HEAT_FLUX,
            "added_output": list(ADDED_VARS),
        },
    )
    print(f"AUTHORED coupled thermal fixture at {dest}")


if __name__ == "__main__":
    main()
