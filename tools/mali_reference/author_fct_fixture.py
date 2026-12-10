"""The FCT fixture: one step of MALI's transport, mass balance and remap, at the 175ca1c47b build.

Each run takes one step of MALI's flux-corrected or first-order transport of thickness and
temperature, at every order it accepts, on a small planar grid whose geometry is jittered.

MALI's ``li_tracer_advection_fct_tend`` (``mpas_li_advection_fct.F``) advects the layers as a
tracer at unit thickness, then the tracers on the old layers with the first pass's edge flux
(``mpas_li_advection.F:505-527``). Its stencils and their coefficients are set once at the start
(``li_tracer_advection_fct_shared_init``, ``computeDerivTwo``), from ``dcEdge`` and ``angleEdge``
on a planar mesh. The state painted here makes each part act in MALI's output:

- the geometry is jittered and stays a mesh: the cell centres move by up to 5% of the spacing, an
  interior edge's ``dcEdge`` and ``angleEdge`` are its cells' distance and direction, as MPAS's
  mesh converter writes them, and ``dvEdge`` and ``areaCell`` each change by up to 10%, so the
  stencils' fits are not the regular lattice's;
- grounded ice reaches the domain boundary on two sides, so the bounds read MALI's pad cell there,
  whose temperature is the Registry's default. The velocity is zero in the domain-boundary cells,
  so no ice crosses the domain boundary: MALI's transport carries flux across a domain-boundary
  edge whose cell holds dynamic ice (``mpas_li_mask.F:655-686``, ``mpas_li_velocity.F:626-636``);
- the thickness and temperature jump between neighbours and the flow turns across the grid and with
  depth, so the limiter clips and the flux changes sign; thin non-dynamic cells and an ice-free
  hole sit inside the margin, so the high-order and second-order masks each act and each are off
  somewhere;
- the layers are of unequal thickness, so the remap after the advection moves heat between them;
- the temperature solver runs before the advection in MALI's step (``fe_rk.F:300, :431``), so a run
  with the advection off writes the temperature the advection starts from. The ice is cold, the
  surface is colder and no heat enters at the bed, so no ice reaches its melting point and,
  outside the mass-balance runs, the mass balance applies nothing;
- the mass-balance runs add a floating shelf with open ocean beyond it, and the surface and floating
  basal mass balances MALI applies to the advected layers before the remap (``apply_mass_balance``,
  ``mpas_li_advection.F:960-1092``): accumulation, ablation of part of a layer, of whole layers and
  of a whole thin column, and under the shelf melt, freeze-on and the bottom layers melted through;
- the source runs add five divergent sources to those: cells at rest whose six neighbours move
  radially outward, inside MALI's advective bound (``0.5 dcEdge / |u|``,
  ``mpas_li_advection.F:1934-1935``), so the upwind step leaves layers below zero, the top two of a
  column whose speed falls with depth or every layer of one whose speed does not, under
  accumulation, ablation, basal melt or none;
- the velocity is prescribed (``config_velocity_solver = 'none'``, ``uReconstructX/Y`` read from
  the input at each interface, in m/a divided by the noleap year), and MALI writes the layers'
  normal velocity it advects with;
- one run permutes ``indexToCellID``, the global IDs the stencils are sorted by
  (``li_tracer_advection_fct_shared_init``), so whether MPAS honours a file's IDs shows in its
  output;
- the Runge-Kutta runs take the mass-balance run's step by MALI's strong-stability-preserving
  schemes, one at each of its weight tables (``fe_rk.F:358-404``): order 2, and order 3 with three
  and with four stages. The velocity is prescribed, so every stage advects with the start's, and
  the step's record holds each stage's combination with the start (``fe_rk.F:441-467``) at every
  weight the tables use.

Usage:
    author_fct_fixture.py --grid <land-ice grid> --namelist <namelist.landice> --out <dir>

``--grid`` is a planar hexagonal land-ice grid of 2 km cells with 4 layers
(``make_planar_grid.py --nx 14 --ny 16 --dc 2000 --levels 4``), and ``--namelist`` the 175ca1c47b
build's own default namelist. Writes ``<out>/<run>/`` with ``landice_grid.nc``,
``namelist.landice`` and ``streams.landice`` for each run, and ``<out>/fixture.json``, the runs'
options and the sources' digests.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import netCDF4
import numpy as np

if TYPE_CHECKING:
    from typing import Any

#: The noleap year [s]: the velocity is defined in m/a and written in m/s.
SECONDS_PER_YEAR = 31536000.0
#: The layers' fractions of the column, top first.
FRACTIONS = np.array([0.1, 0.2, 0.3, 0.4])

#: The runs: the thickness and tracer advection, the FCT's order and third-order blend, and a
#: Runge-Kutta run's order and stage count.
RUNS: "dict[str, dict[str, Any]]" = {
    "thermal_only": {"thickness": "none", "tracer": "none"},
    "fct_o3_c1": {"thickness": "fct", "tracer": "fct", "order": 3, "coef": "1.0"},
    "fct_o3": {"thickness": "fct", "tracer": "fct", "order": 3, "coef": "0.25"},
    "fct_o2": {"thickness": "fct", "tracer": "fct", "order": 2, "coef": "0.25"},
    "fct_o4": {"thickness": "fct", "tracer": "fct", "order": 4, "coef": "0.25"},
    "fo": {"thickness": "fo", "tracer": "fo"},
    "fct_ids": {"thickness": "fct", "tracer": "fct", "order": 3, "coef": "0.25", "ids": True},
    "thermal_mb": {"thickness": "none", "tracer": "none", "mb": True},
    "fct_mb": {"thickness": "fct", "tracer": "fct", "order": 3, "coef": "0.25", "mb": True},
    "fo_mb": {"thickness": "fo", "tracer": "fo", "mb": True},
    "thermal_neg": {"thickness": "none", "tracer": "none", "mb": True, "sources": True},
    "fo_neg": {"thickness": "fo", "tracer": "fo", "mb": True, "sources": True},
    "fct_neg": {
        "thickness": "fct",
        "tracer": "fct",
        "order": 3,
        "coef": "0.25",
        "mb": True,
        "sources": True,
    },
    "fct_mb_rk2": {
        "thickness": "fct",
        "tracer": "fct",
        "order": 3,
        "coef": "0.25",
        "mb": True,
        "rk": [2, 3],
    },
    "fct_mb_rk3": {
        "thickness": "fct",
        "tracer": "fct",
        "order": 3,
        "coef": "0.25",
        "mb": True,
        "rk": [3, 3],
    },
    "fct_mb_rk3_4": {
        "thickness": "fct",
        "tracer": "fct",
        "order": 3,
        "coef": "0.25",
        "mb": True,
        "rk": [3, 4],
    },
}
#: The source runs' divergent sources: the column and row, the radial speed of the ring's top
#: interface [m/a], whether the speed falls with depth, and the surface and basal mass balance at
#: the source [m/a of ice].
SOURCES = (
    (3, 5, 1300.0, True, 0.8, 0.0),  # two layers below zero, less accumulation than their deficit
    (5, 10, 1300.0, True, 20.0, 0.0),  # two layers below zero, more accumulation than the top's
    (6, 3, 1300.0, True, -2.0, 0.0),  # two layers below zero, ablation through them
    (2, 9, 1250.0, False, 0.0, 0.0),  # the whole column below zero
    (8, 11, 1250.0, False, 0.0, -5.0),  # the whole floating column below zero, basal melt
)
#: The options a mass-balance run sets: the floating ice's basal mass balance read from the input.
MASS_BALANCE = {"config_basal_mass_bal_float": "'file'"}
#: Ice's density [kg m-3], the namelist's, by which a thickness rate becomes a mass rate.
RHO_ICE = 910.0

#: The options every run sets, beside its own.
COMMON = {
    "config_velocity_solver": "'none'",
    "config_run_duration": "'0001-00-00_00:00:00'",
    "config_thermal_solver": "'temperature'",
    "config_temperature_init": "'file'",
    "config_thermal_calculate_bmb": ".false.",
    "config_surface_air_temperature_source": "'constant'",
    "config_surface_air_temperature_value": "240.0",
    "config_basal_heat_flux_source": "'constant'",
    "config_basal_heat_flux_value": "0.0",
}

#: The fields every run writes, at its start and after the step.
OUTPUT = [
    "xtime",
    "daysSinceStart",
    "simulationStartTime",
    "deltat",
    "thickness",
    "layerThickness",
    "temperature",
    "basalTemperature",
    "cellMask",
    "edgeMask",
    "normalVelocity",
    "layerNormalVelocity",
    "layerThicknessEdgeFlux",
    "uReconstructX",
    "uReconstructY",
    "sfcMassBalApplied",
    "basalMassBalApplied",
    "indexToCellID",
    "passiveTracer2d",
]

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
<stream name="output" type="output" filename_template="output.nc" filename_interval="none"
        reference_time="0000-01-01_00:00:00" clobber_mode="replace_files" precision="double"
        output_interval="0001-00-00_00:00:00" >
{vars}
</stream>
</streams>
"""


def _set_option(text: str, name: str, value: str) -> str:
    """The namelist with one option set.

    Args:
        text: The namelist.
        name: The option, which must be on exactly one line.
        value: Its value, as the namelist writes it.

    Returns:
        The namelist.

    Raises:
        SystemExit: The option is not on exactly one line.
    """
    pattern = rf"^(\s*{name}\s*=\s*).*$"
    if len(re.findall(pattern, text, re.MULTILINE)) != 1:
        raise SystemExit(f"{name}: not on exactly one line of the namelist")
    return re.sub(pattern, lambda m: m.group(1) + value, text, flags=re.MULTILINE)


def _shelf_and_mass_balance(c: np.ndarray, r: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, ...]:
    """A floating shelf at the upper right with open ocean beyond it, and the mass balances.

    The surface mass balance accumulates, ablates, ablates a whole layer or two, and ablates a
    thin column through; under the shelf the ice melts, freezes on, and has its bottom layers
    melted through.

    Args:
        c: The cells' columns.
        r: The cells' rows.
        h: The thickness without the shelf [m].

    Returns:
        The thickness and bed [m], and the surface and floating basal mass balances [m/a of ice].
    """
    sea = (c >= 6) & (r >= 8) & (r <= 13)
    bed = np.where(sea, -700.0, 50.0)
    h = np.where(sea & (c <= 9), 220.0 + 60.0 * np.sin(c + r), h)
    sfc = np.select([(c + 2 * r) % 3 == 0, (c + 2 * r) % 3 == 1], [0.8, -2.0], 0.0)
    sfc = np.where((r == 2) & ((c == 2) | (c == 3)), -200.0, sfc)
    sfc = np.where((c == 9) & (r <= 4), -20.0, sfc)
    bas = np.where((c + r) % 3 == 0, 1.0, -5.0)
    bas = np.where((c == 7) & (r == 10), -150.0, bas)
    return h, bed, np.where(h > 0.0, sfc, 0.0), np.where(sea & (h > 0.0), bas, 0.0)


def _grid_position(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's column and row on the hexagonal grid.

    Args:
        x: The cells' x [m].
        y: The cells' y [m].

    Returns:
        The columns and rows, counted from 0 at the lower left.
    """
    rows = np.unique(np.round(y, 3))
    r = np.searchsorted(rows, np.round(y, 3)).astype(float)
    c = np.zeros_like(r)
    for row in np.unique(r):
        on = r == row
        c[on] = np.argsort(np.argsort(x[on]))
    return c, r


def _add_sources(
    fields: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """The state with the divergent sources: each source at rest, its six neighbours moving away.

    Args:
        fields: The painted state, as `_paint` returns it.
        x: The cells' x [m].
        y: The cells' y [m].

    Returns:
        The state with each source's ring velocity and the source's mass balances.
    """
    c, r = _grid_position(x, y)
    out = {name: np.array(value, copy=True) for name, value in fields.items()}
    ki = np.arange(out["u"].shape[1])[None, :]
    for col, row, speed, sheared, sfc, bas in SOURCES:
        s = int(np.flatnonzero((c == col) & (r == row))[0])
        d = np.hypot(x - x[s], y - y[s])
        ring = (d > 0.0) & (d < 1.5 * d[d > 0.0].min())
        profile = speed * (1.0 - 0.12 * ki) if sheared else speed + 0.0 * ki
        out["u"][ring] = profile * ((x[ring] - x[s]) / d[ring])[:, None]
        out["v"][ring] = profile * ((y[ring] - y[s]) / d[ring])[:, None]
        out["u"][s], out["v"][s] = 0.0, 0.0
        out["sfc"][s], out["bas"][s] = sfc, bas
    return out


def _paint(
    x: np.ndarray, y: np.ndarray, boundary: np.ndarray, levels: int, mass_balance: bool
) -> dict[str, np.ndarray]:
    """The fixture's state at the cells' centres.

    Args:
        x: The cells' x [m].
        y: The cells' y [m].
        boundary: Whether each cell is on the domain boundary.
        levels: The number of layers.
        mass_balance: Whether the state carries a floating shelf and the mass balances.

    Returns:
        The thickness and bed [m], the temperature (cell, layer) [K], the velocity's components
        (cell, interface) [m/a], and the surface and floating basal mass balances [m/a of ice].
    """
    c, r = _grid_position(x, y)
    # grounded ice to the boundary at the left and the bottom, ice-free to the right
    ice = (c <= 9) & (r <= 13)
    h = 500.0 + 200.0 * np.sin(c / 2.2) * np.cos(r / 2.7) + 120.0 * ((c + r) % 4 == 0)
    h = np.where(ice, h, 0.0)
    h = np.where(ice & (c == 9) & (r >= 3) & (r <= 7), 6.0, h)  # thin, non-dynamic
    h = np.where((c == 5) & (r == 7), 0.0, h)  # an ice-free hole
    h, bed, sfc, bas = (
        _shelf_and_mass_balance(c, r, h) if mass_balance else (h, 0.0 * h + 50.0, 0.0 * h, 0.0 * h)
    )
    k = np.arange(levels)[None, :]
    temp = (
        248.0
        + 5.0 * np.sin(c[:, None] / 1.7 + k)
        + 4.0 * np.cos(r[:, None] / 2.1)
        + 6.0 * (((3 * c + r) % 5 == 0)[:, None])
        - 2.0 * k
    )
    ki = np.arange(levels + 1)[None, :]
    theta = 0.9 * np.sin(r / 3.0)[:, None] + 0.6 * np.cos(c / 2.5)[:, None] + 0.35 * ki
    speed = 450.0 * (1.0 - 0.12 * ki) * (0.6 + 0.4 * np.sin(c / 3.0 + r / 4.0))[:, None]
    moving = (h > 0.0) & ~boundary
    u = np.where(moving[:, None], speed * np.cos(theta), 0.0)
    v = np.where(moving[:, None], speed * np.sin(theta), 0.0)
    return {
        "thickness": h,
        "bedTopography": bed,
        "temperature": temp,
        "u": u,
        "v": v,
        "sfc": sfc,
        "bas": bas,
    }


def _jitter(ds: netCDF4.Dataset, seed: int = 7) -> None:
    """Move the cell centres and write the geometry they imply, and change the widths and areas.

    Args:
        ds: The grid, open for writing.
        seed: The draw's seed.
    """
    rng = np.random.default_rng(seed)
    n_cells, n_edges = ds.dimensions["nCells"].size, ds.dimensions["nEdges"].size
    coe = np.asarray(ds["cellsOnEdge"][:], np.int64) - 1
    dc = np.asarray(ds["dcEdge"][:], np.float64)
    angle = np.asarray(ds["angleEdge"][:], np.float64)
    spacing = float(np.median(dc))
    x = np.asarray(ds["xCell"][:], np.float64) + rng.uniform(-0.05, 0.05, n_cells) * spacing
    y = np.asarray(ds["yCell"][:], np.float64) + rng.uniform(-0.05, 0.05, n_cells) * spacing
    inner = (coe >= 0).all(axis=1)
    c0, c1 = coe[inner, 0], coe[inner, 1]
    dc[inner] = np.hypot(x[c1] - x[c0], y[c1] - y[c0])
    angle[inner] = np.arctan2(y[c1] - y[c0], x[c1] - x[c0])
    ds["xCell"][:] = x
    ds["yCell"][:] = y
    ds["dcEdge"][:] = dc
    ds["angleEdge"][:] = angle
    ds["dvEdge"][:] = np.asarray(ds["dvEdge"][:]) * rng.uniform(0.9, 1.1, n_edges)
    ds["areaCell"][:] = np.asarray(ds["areaCell"][:]) * rng.uniform(0.9, 1.1, n_cells)


def _write_grid(source: Path, target: Path, spec: dict) -> dict[str, np.ndarray]:
    """The grid with the fixture's geometry, state and velocity written in.

    Args:
        source: The land-ice grid.
        target: The fixture's grid.
        spec: The run: whether the cells' global IDs are permuted (``ids``), whether it carries the
            shelf and the mass balances (``mb``), and whether it carries the sources (``sources``).

    Returns:
        The painted fields.

    Raises:
        SystemExit: The grid has another number of layers than the fixture's.
    """
    target.write_bytes(source.read_bytes())
    with netCDF4.Dataset(target, "a") as ds:
        levels = ds.dimensions["nVertLevels"].size
        if levels != FRACTIONS.size:
            raise SystemExit(f"{source}: {levels} layers, not {FRACTIONS.size}")
        coc = np.asarray(ds["cellsOnCell"][:], np.int64)
        noc = np.asarray(ds["nEdgesOnCell"][:], np.int64)
        boundary = np.array([(coc[i, : noc[i]] == 0).any() for i in range(noc.size)])
        x, y = np.asarray(ds["xCell"][:]), np.asarray(ds["yCell"][:])
        fields = _paint(x, y, boundary, levels, spec.get("mb", False))
        if spec.get("sources", False):
            fields = _add_sources(fields, x, y)
        _jitter(ds)
        if spec.get("ids", False):
            ds["indexToCellID"][:] = np.random.default_rng(11).permutation(noc.size) + 1
        ds["layerThicknessFractions"][:] = FRACTIONS
        ds["thickness"][0, :] = fields["thickness"]
        ds["bedTopography"][0, :] = fields["bedTopography"]
        ds["sfcMassBal"][0, :] = fields["sfc"] * RHO_ICE / SECONDS_PER_YEAR
        ds["floatingBasalMassBal"][0, :] = fields["bas"] * RHO_ICE / SECONDS_PER_YEAR
        t = ds.createVariable("temperature", "f8", ("Time", "nCells", "nVertLevels"))
        t[0, :, :] = fields["temperature"]
        for name, key in (("uReconstructX", "u"), ("uReconstructY", "v")):
            var = ds.createVariable(name, "f8", ("Time", "nCells", "nVertInterfaces"))
            var[0, :, :] = fields[key] / SECONDS_PER_YEAR
    return fields


def main() -> None:
    """Write the fixture's runs."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", required=True, type=Path)
    ap.add_argument("--namelist", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.namelist.read_text()
    for name, value in COMMON.items():
        base = _set_option(base, name, value)
    for run, spec in RUNS.items():
        d = a.out / run
        d.mkdir(exist_ok=True)
        _write_grid(a.grid, d / "landice_grid.nc", spec)
        text = _set_option(base, "config_thickness_advection", f"'{spec['thickness']}'")
        for name, value in MASS_BALANCE.items() if spec.get("mb", False) else ():
            text = _set_option(text, name, value)
        text = _set_option(text, "config_tracer_advection", f"'{spec['tracer']}'")
        if "order" in spec:
            text = _set_option(text, "config_horiz_tracer_adv_order", str(spec["order"]))
            text = _set_option(text, "config_advection_coef_3rd_order", spec["coef"])
        if "rk" in spec:
            text = _set_option(text, "config_time_integration", "'runge_kutta'")
            text = _set_option(text, "config_rk_order", str(spec["rk"][0]))
            text = _set_option(text, "config_rk3_stages", str(spec["rk"][1]))
        (d / "namelist.landice").write_text(text)
        (d / "streams.landice").write_text(
            STREAMS.format(vars="\n".join(f'    <var name="{v}"/>' for v in OUTPUT))
        )
    record = {
        "runs": RUNS,
        "common": COMMON,
        "mass_balance": MASS_BALANCE,
        "sources": SOURCES,
        "fractions": FRACTIONS.tolist(),
        "grid": {"path": str(a.grid), "sha256": hashlib.sha256(a.grid.read_bytes()).hexdigest()},
        "namelist": {
            "path": str(a.namelist),
            "sha256": hashlib.sha256(a.namelist.read_bytes()).hexdigest(),
        },
    }
    (a.out / "fixture.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {len(RUNS)} runs to {a.out}")


if __name__ == "__main__":
    main()
