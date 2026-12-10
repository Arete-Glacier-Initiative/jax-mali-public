"""Author the front-ablation fixture: a planar marine margin on which MALI's front ablation acts.

Each run takes one step at the 175ca1c47b build, under the grounded face melt or under rate-based
calving.

MALI's ``li_apply_front_ablation_velocity`` (``mpas_li_calving.F:2552-3287``) removes ice at a
front at a speed normal to it. The grounded face melt calls it at the step's start
(``li_face_melt_grounded_ice``, ``mpas_li_iceshelf_melt.F:81-186``): at the grounded face under a
floating melt, at the grounding line without one, at the ISMIP6 speed from the seafloor thermal
forcing or at a uniform one. Rate-based calving calls it on the grounded face and the floating
front together (``specified_calving_velocity``), once at the start with a zero step and then in the
step. The state painted here makes each part act in MALI's output:

- in the south a grounded marine cliff faces open ocean. In some rows a three-cell strip of thin,
  non-dynamic floating ice lies before it, and an ice-free hole is enclosed by the ice, so it is not
  open ocean;
- in the north a sheet's grounding line feeds a dynamic shelf, of one thickness near its front so
  that MALI's mask keeps its last cells dynamic. In some rows the shelf has a thin fringe one cell
  wide and, beyond a gap, thin stranded floating cells; in others it is one cell long with a thin
  fringe after it;
- the beds run from land through every branch of the seafloor loop, the thermal forcing has warm
  and cold bands, and the runoff is zero in bands;
- the velocity is prescribed (``config_velocity_solver = 'none'`` reads ``uReconstructX/Y`` from
  the input), mostly seaward and turning with latitude, and zero at some front cells. It is
  defined in m/a and written as m/s by one division by the noleap year, the conversion the face
  melt makes of the model's velocity, so both read the same numbers. Thickness advection is off,
  so the calving step starts from the state the run writes at its start;
- the calving is slow, so no front cell runs out or thins enough for the mask to demote it. Then
  ``specified_calving_velocity``'s clean-up after the front ablation, which calves floating cells
  the ablation left without a dynamic neighbour, finds none, and the calving thickness is the front
  ablation's. The face-melt runs carry the cascade, where a cell runs out and its leftover passes
  on;
- MALI stops a run whose leftover exceeds ``config_calving_error_threshold`` of the ice ablated,
  after the step's ablation is computed. Every run raises it, so the runs whose leftover is large
  complete.

Usage:
    author_face_melt_fixture.py --grid <land-ice grid> --namelist <namelist.landice> --out <dir>

``--grid`` is a planar hexagonal land-ice grid of 2 km cells with 34 rows (COMPASS's dome mesh at
2 km), and ``--namelist`` the 175ca1c47b build's own default namelist. Writes ``<out>/<run>/`` with
``landice_grid.nc``, ``namelist.landice`` and ``streams.landice`` for each run, and
``<out>/fixture.json``, the runs' options and the sources' digests.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import cast

import netCDF4
import numpy as np

#: The noleap year [s]: the velocity is defined in m/a and written in m/s.
SECONDS_PER_YEAR = 31536000.0

#: The face-melt runs: the grounded face melt's law, the floating melt, and whether a cell's
#: leftover ablation passes to its neighbours.
FACE_MELT_RUNS = {
    "ismip6_shelf": {"law": "ismip6", "shelf": "mismip", "distribute": True},
    "ismip6_no_shelf": {"law": "ismip6", "shelf": "none", "distribute": True},
    "ismip6_shelf_kept": {"law": "ismip6", "shelf": "mismip", "distribute": False},
    "uniform_shelf": {"law": "uniform", "shelf": "mismip", "distribute": True},
    "uniform_no_shelf": {"law": "uniform", "shelf": "none", "distribute": True},
}
#: The calving runs: the calving speed [m/s], and whether a leftover passes on.
CALVING_RUNS: "dict[str, dict[str, object]]" = {"calving": {"speed": 2.0e-6, "distribute": True}}

#: The ocean forcing's layers, shallowest first, and their bounds.
Z_OCEAN = np.array([-15.0, -60.0, -150.0, -300.0, -450.0, -600.0])
Z_BOUNDS = np.array(
    [
        [0.0, -30.0],
        [-30.0, -90.0],
        [-90.0, -225.0],
        [-225.0, -375.0],
        [-375.0, -525.0],
        [-525.0, -675.0],
    ]
)

#: The options every run sets, beside its own.
COMMON = {
    "config_velocity_solver": "'none'",
    "config_thickness_advection": "'none'",
    "config_run_duration": "'0001-00-00_00:00:00'",
    "config_add_ocean_thermal_forcing": "0.1",
    "config_uniform_face_melt_rate": "1.0e-4",
    "config_calving_error_threshold": "1.0",
}

#: The fields every run writes, at its start and after the step.
OUTPUT = [
    "xtime",
    "daysSinceStart",
    "simulationStartTime",
    "deltat",
    "thickness",
    "bedTopography",
    "lowerSurface",
    "upperSurface",
    "cellMask",
    "edgeMask",
    "uReconstructX",
    "uReconstructY",
    "frontAblationMask",
    "openOceanMask",
    "requiredAblationVolumeDynCell",
    "requiredAblationVolumeNonDynCell",
    "ablatedVolumeDynCell",
    "ablatedVolumeNonDynCell",
    "unablatedVolumeDynCell",
    "unablatedVolumeNonDynCell",
]
#: The face melt's fields.
OUTPUT_FACE_MELT = [
    "faceMeltSpeed",
    "faceMeltingThickness",
    "faceMeltingCFLdt",
    "dtFaceMeltingCFLratio",
]
#: The ISMIP6 forcing's fields, written where the law reads them.
OUTPUT_ISMIP6 = [
    "ismip6_2dThermalForcing",
    "ismip6Runoff",
    "ismip6shelfMelt_3dThermalForcing",
    "ismip6shelfMelt_zOcean",
    "ismip6shelfMelt_deltaT",
]
#: The calving's fields.
OUTPUT_CALVING = ["calvingThickness", "calvingVelocity", "calvingCFLdt", "dtCalvingCFLratio"]

STREAMS = """<streams>
<immutable_stream name="basicmesh" type="none" filename_template="not-to-be-used.nc" />
<immutable_stream name="minmesh" type="none" filename_template="not-to-be-used.nc" />
<immutable_stream name="mosaicmesh" type="none" filename_template="not-to-be-used.nc" />
<immutable_stream name="input" type="input" filename_template="landice_grid.nc"
                  input_interval="initial_only" />
<immutable_stream name="restart" type="input;output" filename_template="restart.$Y.nc"
                  filename_interval="output_interval" reference_time="0000-01-01_00:00:00"
                  clobber_mode="replace_files" precision="double" input_interval="initial_only"
                  output_interval="none" />
<immutable_stream name="ismip6-gis" type="input" filename_template="ismip6-gis.nc"
                  reference_time="0001-01-01_00:00:00" input_interval="none" />
<stream name="output" type="output" filename_template="output.nc" filename_interval="none"
        reference_time="0000-01-01_00:00:00" clobber_mode="replace_files" precision="double"
        output_interval="0001-00-00_00:00:00" >
{vars}
</stream>
</streams>
"""


def sha256(path: Path) -> str:
    """A file's sha256.

    Args:
        path: The file.

    Returns:
        Its hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place the cells on the fixture's layout.

    Args:
        x: The cells' x [m], on a 2 km hexagonal grid.
        y: The cells' y [m], 34 rows.

    Returns:
        ``(xk, yk, r)``: km from the west edge (odd and even rows alternate), km north, and the
        row, 0 to 33.

    Raises:
        SystemExit: When the cells are not on 34 rows.
    """
    xk = np.rint((x - x.min()) / 1000.0)
    yk = y / 1000.0
    rows = np.unique(np.round(yk, 3))
    if rows.size != 34:
        raise SystemExit(f"the fixture is laid out on 34 rows, not {rows.size}")
    return xk, yk, np.searchsorted(rows, np.round(yk, 3))


def _thickness(xk: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Lay out the ice: the grounded cliff in the south, the sheet and its shelf in the north.

    Args:
        xk: Km from the west edge.
        r: The row.

    Returns:
        The thickness [m].
    """
    sheet = np.clip(np.minimum(1500.0 - 22.0 * (xk - 4.0), 300.0 * (xk - 4.0)), 0.0, None)
    inside = (r >= 2) & (r <= 30) & (xk >= 4.0) & (xk <= 54.0)
    south = r <= 15
    h = np.where(inside & south & (xk <= 30.0), sheet, 0.0)  # the grounded cliff
    h = np.where(inside & south & (r >= 6) & (r <= 9) & (xk > 30.0) & (xk <= 36.0), 6.0, h)
    h = np.where(((r == 4) & (xk == 15.0)) | ((r == 5) & np.isin(xk, (14.0, 16.0))), 0.0, h)
    north = inside & ~south
    short = (r >= 27) & (r <= 30)
    fringe = (r >= 20) & (r <= 23)
    shelf = np.where(xk > 42.0, 650.0, sheet)  # one thickness near the front
    h = np.where(north & ~short & (xk <= 46.0), shelf, h)  # the sheet and its shelf
    h = np.where(north & fringe & (xk > 46.0) & (xk <= 48.0), 6.0, h)  # the shelf's thin fringe
    h = np.where(north & fringe & (xk > 51.0) & (xk <= 54.0), 7.0, h)  # stranded beyond a gap
    h = np.where(north & short & (xk <= 41.0), shelf, h)  # a one-cell shelf
    return np.where(north & short & (xk > 41.0) & (xk <= 43.0), 6.0, h)  # and its fringe


def _velocity(
    h: np.ndarray, xk: np.ndarray, yk: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Prescribe the velocity: seaward, turning with latitude, at rest at some front cells.

    Args:
        h: The thickness [m].
        xk: Km from the west edge.
        yk: Km north.
        r: The row.

    Returns:
        ``(u, v)`` [m/a].
    """
    ice = h > 0.0
    turn = 0.6 * np.sin(yk / 5.0)
    u = np.where(ice, 100.0 * np.cos(turn), 0.0)
    v = np.where(ice, 100.0 * np.sin(turn), 0.0)
    still = ice & np.isin(r, (13, 14)) & (xk >= 29.0) & (xk <= 30.0)  # a front cell at rest
    return np.where(still, 0.0, u), np.where(still, 0.0, v)


def _forcing(
    xk: np.ndarray, yk: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lay out the ocean forcing and the runoff by row.

    Hot where front cells run out, just above freezing and without runoff where the strip melts in
    part, cold bands, and warm at the still cells and the grounding lines.

    Args:
        xk: Km from the west edge.
        yk: Km north.
        r: The row.

    Returns:
        ``(tf3, delta_t, runoff)``: the 3-D thermal forcing [K] by cell and layer, its offset [K],
        and the runoff [kg m^-2 s^-1].
    """
    layers = np.arange(Z_OCEAN.size)
    slow = (r >= 4) & (r <= 10)
    by_row = [18.0] * 4 + [0.03] * 7 + [-1.0] * 2 + [10.0] * 2 + [18.0]
    by_row += [12.0] * 4 + [14.0] * 4 + [-1.0] * 3 + [12.0] * 5 + [5.0] * 2
    base = np.array(by_row)[r]
    tf3 = base[:, None] + np.where(slow, 0.0, 0.05)[:, None] * layers[None, :]
    delta_t = np.where(slow, 0.0, 0.2 * np.sin(xk / 7.0))
    runoff = np.where(np.sin(yk / 4.0) < -0.7, 0.0, 0.1 * (1.0 + np.sin(yk / 4.0)))
    return tf3, delta_t, np.where(slow, 0.0, runoff)


def _paint(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Paint the fixture's state, velocity and forcing at the cells' centres.

    Args:
        x: The cells' x [m], on a 2 km hexagonal grid.
        y: The cells' y [m], 34 rows.

    Returns:
        ``thickness`` and ``bedTopography`` [m]; ``u`` and ``v``, the velocity [m/a]; ``tf3``,
        the 3-D thermal forcing [K] by cell and layer; ``deltaT``, its offset [K]; and ``runoff``
        [kg m^-2 s^-1].
    """
    xk, yk, r = _rows(x, y)
    bed = 60.0 - 18.0 * xk + 30.0 * np.sin(2.0 * np.pi * yk / 18.0)
    h = _thickness(xk, r)
    u, v = _velocity(h, xk, yk, r)
    tf3, delta_t, runoff = _forcing(xk, yk, r)
    return {
        "thickness": h,
        "bedTopography": bed,
        "u": u,
        "v": v,
        "tf3": tf3,
        "deltaT": delta_t,
        "runoff": runoff,
    }


def _set_option(text: str, name: str, value: str) -> str:
    """Set one option of a namelist.

    Args:
        text: The namelist.
        name: The option.
        value: Its value, in Fortran's spelling.

    Returns:
        The namelist with the option's one line replaced.

    Raises:
        SystemExit: The option is not on exactly one line.
    """
    pattern = re.compile(rf"^(\s*){name}\s*=.*$", re.MULTILINE)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"{name}: not on exactly one line of the namelist")
    return pattern.sub(lambda m: f"{m.group(1)}{name} = {value}", text)


def _write_grid(source: Path, target: Path, fields: dict[str, np.ndarray]) -> None:
    """Write the grid with the fixture's state, velocity and forcing.

    Args:
        source: The land-ice grid.
        target: The fixture's grid.
        fields: The painted fields (`_paint`).
    """
    shutil.copyfile(source, target)
    with netCDF4.Dataset(target, "a") as ds:
        ds["thickness"][0, :] = fields["thickness"]
        ds["bedTopography"][0, :] = fields["bedTopography"]
        ds["sfcMassBal"][0, :] = 0.0
        levels = ds.dimensions["nVertInterfaces"].size
        for name, key in (("uReconstructX", "u"), ("uReconstructY", "v")):
            var = ds.createVariable(name, "f8", ("Time", "nCells", "nVertInterfaces"))
            var[0, :, :] = np.repeat((fields[key] / SECONDS_PER_YEAR)[:, None], levels, axis=1)
        ds.createDimension("nISMIP6OceanLayers", Z_OCEAN.size)
        z = ds.createVariable("ismip6shelfMelt_zOcean", "f8", ("nISMIP6OceanLayers",))
        z[:] = Z_OCEAN
        zb = ds.createVariable("ismip6shelfMelt_zBndsOcean", "f8", ("nISMIP6OceanLayers", "TWO"))
        zb[:] = Z_BOUNDS
        tf = ds.createVariable(
            "ismip6shelfMelt_3dThermalForcing", "f8", ("Time", "nCells", "nISMIP6OceanLayers")
        )
        tf[0, :, :] = fields["tf3"]
        dt = ds.createVariable("ismip6shelfMelt_deltaT", "f8", ("nCells",))
        dt[:] = fields["deltaT"]
        ro = ds.createVariable("ismip6Runoff", "f8", ("Time", "nCells"))
        ro[0, :] = fields["runoff"]


def _write_run(d: Path, grid: Path, fields: dict, namelist: str, names: list[str]) -> None:
    """Write one run's case directory.

    Args:
        d: The run's directory.
        grid: The land-ice grid.
        fields: The painted fields (`_paint`).
        namelist: The run's namelist.
        names: The fields its output stream writes.
    """
    d.mkdir(exist_ok=True)
    _write_grid(grid, d / "landice_grid.nc", fields)
    (d / "namelist.landice").write_text(namelist)
    (d / "streams.landice").write_text(
        STREAMS.format(vars="\n".join(f'    <var name="{v}"/>' for v in names))
    )


def _with_options(base: str, options: dict[str, str]) -> str:
    """Set a run's own options on the common namelist.

    Args:
        base: The namelist with the common options set.
        options: The run's own options.

    Returns:
        The run's namelist.
    """
    text = base
    for name, value in options.items():
        text = _set_option(text, name, value)
    return text


def main() -> None:
    """Write the fixture's runs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", required=True, type=Path)
    ap.add_argument("--namelist", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    with netCDF4.Dataset(args.grid) as ds:
        fields = _paint(np.asarray(ds["xCell"][:]), np.asarray(ds["yCell"][:]))
    base = args.namelist.read_text()
    for name, value in COMMON.items():
        base = _set_option(base, name, value)

    def flag(on: bool) -> str:
        return ".true." if on else ".false."

    args.out.mkdir(parents=True, exist_ok=True)
    for run, opts in FACE_MELT_RUNS.items():
        ismip6 = opts["law"] == "ismip6"
        own = {
            "config_front_mass_bal_grounded": f"'{opts['law']}'",
            "config_use_3d_thermal_forcing_for_face_melt": flag(ismip6),
            "config_basal_mass_bal_float": f"'{opts['shelf']}'",
            "config_distribute_unablatedVolumeDynCell": flag(cast("bool", opts["distribute"])),
        }
        _write_run(
            args.out / run,
            args.grid,
            fields,
            _with_options(base, own),
            OUTPUT + OUTPUT_FACE_MELT + (OUTPUT_ISMIP6 if ismip6 else []),
        )
    for run, opts in CALVING_RUNS.items():
        own = {
            "config_calving": "'specified_calving_velocity'",
            "config_calving_specified_source": "'const'",
            "config_calving_velocity_const": repr(opts["speed"]),
            "config_distribute_unablatedVolumeDynCell": flag(cast("bool", opts["distribute"])),
        }
        _write_run(
            args.out / run,
            args.grid,
            fields,
            _with_options(base, own),
            OUTPUT + OUTPUT_CALVING,
        )
    record = {
        "face_melt_runs": FACE_MELT_RUNS,
        "calving_runs": CALVING_RUNS,
        "common": COMMON,
        "grid": {"path": str(args.grid), "sha256": sha256(args.grid)},
        "namelist": {"path": str(args.namelist), "sha256": sha256(args.namelist)},
        "velocity_m_per_a": {"u": fields["u"].tolist(), "v": fields["v"].tolist()},
    }
    (args.out / "fixture.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    print(f"wrote {len(FACE_MELT_RUNS) + len(CALVING_RUNS)} runs to {args.out}")


if __name__ == "__main__":
    main()
