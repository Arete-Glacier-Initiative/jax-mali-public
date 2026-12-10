"""A planar hexagonal land-ice grid of a chosen size, made by MPAS's own mesh tools.

COMPASS's dome case makes its grid this way, in its mesh setup step:
``make_planar_hex_mesh`` with both directions non-periodic, ``cull``, ``convert``, then
``create_landice_grid_from_generic_mpas_grid`` with the chosen number of layers. A fixture that
needs fewer cells than the dome's grid starts here, so its bank stays small. Run in COMPASS's conda
environment (``MALI_REFERENCE_COMPASS_ENV``), which holds ``mpas_tools``.

Usage:
    make_planar_grid.py --nx <cells> --ny <cells> --dc <m> --levels <layers> --out <grid.nc>
"""

import argparse
import subprocess
from pathlib import Path

from mpas_tools.io import write_netcdf
from mpas_tools.mesh.conversion import convert, cull
from mpas_tools.planar_hex import make_planar_hex_mesh


def main() -> None:
    """Write the land-ice grid."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nx", required=True, type=int)
    ap.add_argument("--ny", required=True, type=int)
    ap.add_argument("--dc", required=True, type=float)
    ap.add_argument("--levels", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    mesh = make_planar_hex_mesh(nx=a.nx, ny=a.ny, dc=a.dc, nonperiodic_x=True, nonperiodic_y=True)
    mesh = convert(cull(mesh))
    base = a.out.with_name("mpas_grid.nc")
    write_netcdf(mesh, str(base))
    command = ["create_landice_grid_from_generic_mpas_grid", "-i", str(base), "-o", str(a.out)]
    subprocess.run([*command, "-l", str(a.levels)], check=True)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
