#!/usr/bin/env python3
"""Author the ISMIP6 melt-law fixture: a spun-up MISMIP+ 2 km case with ISMIP6 ocean forcing.

The case is a 2 km spun-up state (a thick shelf with deep drafts), with ocean-forcing fields named
as MALI's Registry names them (``Registry.xml:1478-1505``) written into its grid:

- two ocean layers at -50 and -700 m, so every shelf draft is between them and the law's linear
  interpolation acts;
- a thermal forcing of ``(1.0, 2.0)[layer] + x / x_max`` degC, with a horizontal gradient, so the
  basin mean differs from the local value by a margin the gate asserts (a constant forcing could
  not fail a law that read the local value for the basin mean);
- one basin, ``deltaT`` 0.2 K, ``gamma0`` 14477 m/a (ISMIP6's median) and no offset.

The gate holds MALI's ``totalFloatingBasalMassBal`` to the law on these fields at the same state,
so a field MALI ignored would fail it. The namelist sets ``config_basal_mass_bal_float =
'ismip6'`` with two ocean layers, and runs 10 years at a fixed 1-year step with one I/O task.

Usage: author_ismip6_fixture.py <source_run_model_dir> <dest_case_dir>
"""

import re
import sys

import netCDF4
import numpy as np
from fixture_case import copy_case, patch_namelist, write_doctoring

N_LAYERS = 2
Z_OCEAN = np.array([-50.0, -700.0])
TF_BASE = np.array([1.0, 2.0])  # per-layer offsets [C]
TF_X_SLOPE = 1.0  # [C] across the domain — the basin-mean margin driver
DELTA_T = 0.2  # K
GAMMA0 = 14477.0  # m/yr, ISMIP6 median
DT_PATCHES = {
    "config_basal_mass_bal_float": "'ismip6'",
    "config_nISMIP6OceanLayers": "2",
    "config_run_duration": "'0010-00-00_00:00:00'",
    "config_adaptive_timestep": ".false.",
    "config_dt": "'0001-00-00_00:00:00'",
    "config_pio_stride": "1",
    "config_write_output_on_startup": ".true.",
}


def main() -> None:
    """Copy the source case, patch its namelist and streams, and write the ocean forcing.

    Raises:
        SystemExit: When the namelist or the streams do not hold what a patch replaces.
    """
    src, dest = sys.argv[1], sys.argv[2]
    copy_case(src, dest, ("log.*", "output*.nc", "*.part.*"))

    patch_namelist(dest, DT_PATCHES)

    # The output stream writes the melt fields: floatingBasalMassBal is the law's own value, the
    # gate's per-cell target; floatingBasalMassBalApplied is what globalStats books after
    # mpas_li_advection.F's ablation from below hands leftover melt back on cells that melt out
    # (the two differ from the first year a cell melts out, year 5 on this fixture).
    with open(f"{dest}/streams.landice") as f:
        streams = f.read()
    streams, n = re.subn(
        r'(\n(\s*)<var name="thickness"/>)',
        '\\1\n\\2<var name="floatingBasalMassBal"/>\n\\2<var name="floatingBasalMassBalApplied"/>',
        streams,
        count=1,
    )
    if n != 1:
        raise SystemExit("streams patch failed: no thickness var in the output stream")
    with open(f"{dest}/streams.landice", "w") as f:
        f.write(streams)

    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        n_cells = ds.dimensions["nCells"].size
        x = ds["xCell"][:].filled(0.0)
        ds.createDimension("nISMIP6OceanLayers", N_LAYERS)

        v = ds.createVariable("ismip6shelfMelt_zOcean", "f8", ("nISMIP6OceanLayers",))
        v[:] = Z_OCEAN
        x_norm = (x - x.min()) / (x.max() - x.min())
        tf = TF_BASE[None, :] + TF_X_SLOPE * x_norm[:, None]  # (nCells, nLayers)
        v = ds.createVariable(
            "ismip6shelfMelt_3dThermalForcing", "f8", ("Time", "nCells", "nISMIP6OceanLayers")
        )
        v[0, :, :] = tf
        v = ds.createVariable("ismip6shelfMelt_basin", "i4", ("nCells",))
        v[:] = np.zeros(n_cells, dtype=np.int32)
        v = ds.createVariable("ismip6shelfMelt_deltaT", "f8", ("nCells",))
        v[:] = np.full(n_cells, DELTA_T)
        v = ds.createVariable("ismip6shelfMelt_gamma0", "f8", ())
        v[...] = GAMMA0
        v = ds.createVariable("ismip6shelfMelt_offset", "f8", ("nCells",))
        v[:] = np.zeros(n_cells)

    write_doctoring(
        dest,
        {
            "law": "ismip6",
            "n_layers": N_LAYERS,
            "z_ocean": Z_OCEAN.tolist(),
            "tf_base": TF_BASE.tolist(),
            "tf_x_slope": TF_X_SLOPE,
            "delta_t": DELTA_T,
            "gamma0": GAMMA0,
            "basin": "single (0)",
            "offset": 0.0,
        },
    )
    print(f"AUTHORED ismip6 fields: {N_LAYERS} layers, TF x-slope {TF_X_SLOPE} C, gamma0 {GAMMA0}")


if __name__ == "__main__":
    main()
