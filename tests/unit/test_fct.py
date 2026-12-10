"""MALI's flux-corrected transport (`conservation.transport`), `fast`, 0 solves.

One FCT step of thickness and temperature is held to MALI's own results, bitwise: the bank
``mali_fct`` at each order MALI accepts, and ``mali_fct_step`` with MALI's layered mass balance
and remap, their negative controls red. The composed step (`layered_step`) is the one
`test_continuity`'s negative-layer row reads. The transport's derivative is held across its
switches on a jittered hexagonal patch, whose helpers other rows read too.
"""

import dataclasses
import math
import pathlib
import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from jaxmali.conservation import mass
from jaxmali.conservation import transport as T
from jaxmali.conservation.energy import KELVIN_TO_CELSIUS, REGISTRY_TEMPERATURE_K
from jaxmali.core.config import Config, config_from_namelist
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
from jaxmali.mesh.mesh import Mesh
from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, MASK_FLOATING

if TYPE_CHECKING:
    from typing import Any

jax.config.update("jax_enable_x64", True)

_DIRS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]  # axial, counterclockwise


def _hex_connectivity(cells: list, index: dict, n: int) -> tuple:
    """The lattice's connectivity, each edge numbered when first met in `_DIRS`' order.

    Args:
        cells: The cells' axial coordinates, in cell order.
        index: Each cell's index, by its coordinates.
        n: The number of cells.

    Returns:
        ``cellsOnEdge`` (E, 2), ``edgesOnCell`` (C, 6) and ``cellsOnCell`` (C, 6), 0-based, with
        -1 for a missing cell.
    """
    edges, eoc = cast("tuple[list[Any], np.ndarray]", ([], np.full((n, 6), -1)))
    coc = np.full((n, 6), -1)
    seen = {}
    for i, (q, r) in enumerate(cells):
        for s, (dq, dr) in enumerate(_DIRS):
            j = index.get((q + dq, r + dr), -1)
            coc[i, s] = j
            key = (min(i, j), max(i, j)) if j >= 0 else (i, -1 - s)
            if key not in seen:
                seen[key] = len(edges)
                edges.append((i, j) if j >= 0 else (i, -1))
            eoc[i, s] = seen[key]
    coe = np.array(edges)
    return coe, eoc, coc


def hex_patch(nx: int = 7, ny: int = 6, seed: int = 3) -> dict:
    """MPAS-style planar connectivity on an axial hex lattice, 0-based with -1 for "none".

    The centres, ``dvEdge``, the areas and the global IDs are jittered or permuted from ``seed``.

    Args:
        nx: The cells in a row.
        ny: The rows.
        seed: The generator's seed.

    Returns:
        The grid's fields by short name: ``noc``, ``eoc``, ``coc``, ``coe``, ``dc``, ``dv``,
        ``angle``, ``area`` and ``gid``.
    """
    rng = np.random.default_rng(seed)
    cells = [(q, r) for r in range(ny) for q in range(-(r // 2), nx - (r // 2))]
    index = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    xy = np.array([[q + 0.5 * r, r * math.sqrt(3) / 2] for q, r in cells]) * 1000.0
    xy += rng.normal(0, 40.0, xy.shape)
    coe, eoc, coc = _hex_connectivity(cells, index, n)
    dvec = np.where(
        (coe[:, 1] >= 0)[:, None],
        xy[np.maximum(coe[:, 1], 0)] - xy[coe[:, 0]],
        np.array([[1.0, 0.0]]) * 1000.0,
    )
    angle = np.arctan2(dvec[:, 1], dvec[:, 0])
    dc = np.hypot(dvec[:, 0], dvec[:, 1])
    dv = dc / math.sqrt(3) * rng.uniform(0.9, 1.1, dc.size)
    area = rng.uniform(0.8, 1.2, n) * (math.sqrt(3) / 2) * 1.0e6
    gid = rng.permutation(n) + 1
    return dict(
        noc=np.full(n, 6), eoc=eoc, coc=coc, coe=coe, dc=dc, dv=dv, angle=angle, area=area, gid=gid
    )


# ---- the banks of MALI's results -------------------------------------------------------------

#: The FCT bank's runs, each an order and third-order blend MALI accepts, as its namelist sets them
_FCT_RUNS = ("fct_o3_c1", "fct_o3", "fct_o2", "fct_o4")
#: The grid's fields, by their dimensions in MPAS's file
_GRID = {
    "nEdgesOnCell": ("nCells",),
    "edgesOnCell": ("nCells", "maxEdges"),
    "cellsOnCell": ("nCells", "maxEdges"),
    "cellsOnEdge": ("nEdges", "TWO"),
    "dcEdge": ("nEdges",),
    "dvEdge": ("nEdges",),
    "angleEdge": ("nEdges",),
    "areaCell": ("nCells",),
    "xCell": ("nCells",),
    "yCell": ("nCells",),
    "zCell": ("nCells",),
    "xEdge": ("nEdges",),
    "yEdge": ("nEdges",),
    "zEdge": ("nEdges",),
    "indexToCellID": ("nCells",),
    "layerThicknessFractions": ("nVertLevels",),
    "cellsOnVertex": ("nVertices", "vertexDegree"),
}
#: The fields a row compares, as `layered_step` and `mali_step` return them
FIELDS = ("start layers", "edge flux", "thickness", "layers", "temperature")
#: The FCT row's negative controls: each changes one line of the transport module, or the pad
_DEFECTS = {
    "no_pivot": ("            take = pi > pi1\n", "            take = pi < 0.0\n"),
    "unlimited": (
        "    f_in = jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / ((t_max_new - upwind) + "
        "eps)))\n",
        "    f_in = jnp.ones_like(upwind)\n",
    ),
    "no_third_order": (
        "    coef3 = jnp.asarray(geom.coef_3rd) * coef_3rd_order\n",
        "    coef3 = jnp.asarray(geom.coef_3rd) * 0.0\n",
    ),
    "stencil_reversed": (
        "    key = np.where(cand_valid, gid[np.maximum(cand, 0)], np.iinfo(np.int64).max)\n",
        "    key = np.where(cand_valid, -gid[np.maximum(cand, 0)], np.iinfo(np.int64).max)\n",
    ),
    "pad_zero": None,
}
#: The mass-balance row's negative controls: each changes one line of the mass module, or the
#: mass balance is not applied
_MASS_DEFECTS = {
    "no_blend": (
        "            prod = held(h_l[k][None, :] * tr[:, k, :]) + held(acc[None, :] * tracer_in)\n",
        "            prod = held(h_l[k][None, :] * tr[:, k, :]) + held(acc[None, :] * tr[:, k, :])"
        "\n",
    ),
    "whole_layers": (
        "            seq.append(jnp.maximum(col[k] - rem, 0.0))\n",
        "            seq.append(jnp.where(rem > 0.0, 0.0, col[k]))\n",
    ),
    "not_applied": None,
}


def module_with(module: types.ModuleType, old: str, new: str, *more: str) -> types.ModuleType:
    """A module with passages of its source changed, each change checked to land.

    Args:
        module: The module.
        old: The passage, which must occur exactly once in the module's source.
        new: Its replacement.
        *more: Further passages and their replacements, in turn, each passage occurring exactly
            once in the source as the earlier changes leave it.

    Returns:
        The changed module.
    """
    src = pathlib.Path(cast("str", module.__file__)).read_text(encoding="utf-8")
    edits = (old, new, *more)
    changed = src
    for passage, replacement in zip(edits[::2], edits[1::2], strict=True):
        assert changed.count(passage) == 1, (
            "an injection's target is not in the module exactly once"
        )
        changed = changed.replace(passage, replacement)
        assert replacement in changed
    assert changed != src
    mod = types.ModuleType(f"{module.__name__}_changed")
    mod.__dict__["__package__"] = module.__package__
    sys.modules[mod.__name__] = mod  # a dataclass reads its module while it is built
    try:
        exec(compile(changed, cast("str", module.__file__), "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    return mod


@dataclasses.dataclass(frozen=True)
class StepModel:
    """The model a composed step is built from.

    Attributes:
        transport: The transport module.
        mass: The module whose ``apply_mass_balance_layers`` and ``masked_surface_source`` apply
            the mass balance.
        pad: The temperature at MALI's pad cell.
        rule: The negative-layer rule.
    """

    transport: types.ModuleType | types.SimpleNamespace = T
    mass: types.ModuleType | types.SimpleNamespace = mass
    pad: float = REGISTRY_TEMPERATURE_K
    rule: str = "none"


#: The model as production builds it
MODEL = StepModel()


def bank_grid(a: dict, path: pathlib.Path) -> str:
    """The bank's mesh written as MPAS's planar grid file, for the model's own readers.

    Args:
        a: The bank's arrays, its mesh's fields as ``mesh.<field>``.
        path: The file to write.

    Returns:
        The file's path.
    """
    with netCDF4.Dataset(path, "w") as ds:
        ds.on_a_sphere = "NO"
        ds.is_periodic = "NO"
        for dim, (name, axis) in {
            "nCells": ("nEdgesOnCell", 0),
            "nEdges": ("cellsOnEdge", 0),
            "maxEdges": ("edgesOnCell", 1),
            "TWO": ("cellsOnEdge", 1),
            "nVertLevels": ("layerThicknessFractions", 0),
            "nVertices": ("cellsOnVertex", 0),
            "vertexDegree": ("cellsOnVertex", 1),
        }.items():
            if f"mesh.{name}" in a:
                ds.createDimension(dim, a[f"mesh.{name}"].shape[axis])
        for name, dims in _GRID.items():
            if f"mesh.{name}" in a:
                ds.createVariable(name, a[f"mesh.{name}"].dtype, dims)[:] = a[f"mesh.{name}"]
    return str(path)


def read_bank(
    mali_bank: Callable[..., tuple[dict, dict]], directory: pathlib.Path, name: str
) -> tuple[dict, dict, str]:
    """A bank's arrays, its runs' options, and its grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        directory: Where the grid file is written.
        name: The bank.

    Returns:
        The arrays, each run's options, and the grid file.
    """
    leaves, a = mali_bank(name)
    options = {run: v["options"] for run, v in leaves["runs"].items()}
    return a, options, bank_grid(a, directory / "landice_grid.nc")


def _thermal_run(options: dict) -> str:
    """The bank's run with the advection off, whose temperature is the thermal solve's.

    Args:
        options: Each run's options.

    Returns:
        The run.
    """
    (run,) = (r for r, o in options.items() if o["config_thickness_advection"] == "'none'")
    return run


def _mass_balance(bank: tuple, run: str, cfg: Config, model: StepModel) -> tuple | None:
    """The sources MALI's ``apply_mass_balance`` takes (``mpas_li_advection.F:575-620``).

    The surface mass balance under MALI's application mask; the floating basal mass balance on
    floating ice (the grounded one is not computed, ``config_thermal_calculate_bmb`` being off);
    new ice entering at ``min(air, 0 degC)`` at the surface and at the thermal solve's basal
    temperature at the bed.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        cfg: The run's configuration.
        model: The model.

    Returns:
        The surface and basal rates [kg m-2 s-1], the surface and basal tracers, and ice's density;
        None for a bank without a mass balance.
    """
    a, options, _grid = bank
    if "input.sfcMassBal" not in a:
        return None

    def field(name: str) -> np.ndarray:
        return a.get(f"{run}.input.{name}", a[f"input.{name}"])

    h0, cm0 = a[f"{run}.0.thickness"], a[f"{run}.0.cellMask"]
    sfc = model.mass.masked_surface_source(
        jnp.asarray(field("sfcMassBal")), jnp.asarray(h0), jnp.asarray(field("bedTopography")), cfg
    )
    bas = np.where((cm0 & MASK_FLOATING) != 0, field("floatingBasalMassBal"), 0.0)
    air = jnp.full((1, h0.size), min(cfg.surface_air_temperature_value, KELVIN_TO_CELSIUS))
    basal = jnp.asarray(a[f"{_thermal_run(options)}.1.basalTemperature"])[None, :]
    return sfc, jnp.asarray(bas), air, basal, cfg.rho_ice


def layered_program(bank: tuple, run: str, model: StepModel = MODEL) -> tuple[Callable, tuple]:
    """The model's step of ``run`` from MALI's start, as MALI's step composes it, and its arguments.

    The FCT's thickness pass on the start's layers with MALI's advected velocity and its dynamic
    bit; the tracers' pass on the post-thermal temperature (the thermal run's, MALI's thermal solve
    running before its advection); the layered mass balance where the bank has one; the column sum,
    the remap (``mpas_li_advection.F:505-527``, ``:560-698``), and a negative column reset to zero
    (``fe_rk.F:1243-1261``). The order and the blend are the run's namelist's, through the scheme
    production builds.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        model: The model.

    Returns:
        The step, a function of the start's layers, the velocity, the temperature and ``dt`` that
        returns the edge flux, the thickness, the layers and the temperature after the step, the
        high-order and second-order masks and the advected layers; and those arguments.
    """
    a, options, grid = bank
    cfg = config_from_namelist("".join(f"{k} = {v}\n" for k, v in options[run].items()))
    t_mod = model.transport
    dynamic = jnp.asarray((a[f"{run}.0.cellMask"] & MASK_DYNAMIC_ICE) != 0)
    scheme = t_mod.fct_scheme_from_config(
        cfg, t_mod.fct_geometry_from_grid(grid), lambda _: dynamic
    )
    mesh, frac = load_mpas_mesh(grid), a["mesh.layerThicknessFractions"]
    sigma = t_mod.mali_sigma_grid(frac)[1]
    sources = _mass_balance(bank, run, cfg, model)

    def step(layers: jax.Array, u: jax.Array, temp: jax.Array, dt: jax.Array) -> tuple:
        new, flux, (high, second) = t_mod.fct_layer_step(mesh, scheme, None, layers, u, dt)
        advected = new
        adv = t_mod.fct_advect(
            mesh,
            scheme.geometry,
            temp,
            layers,
            flux,
            dt,
            high=high,
            second=second,
            coef_3rd_order=scheme.coef_3rd_order,
            pad=model.pad,
        )[0][None]
        if sources is not None:
            sfc, bas, air, basal, rho = sources
            new, adv = model.mass.apply_mass_balance_layers(
                new,
                adv,
                sfc * dt / rho,
                bas * dt / rho,
                air,
                basal,
                1.0,
                negative_layer_rule=model.rule,
            )
        thick = t_mod.column_sum(new)
        remap = t_mod.vertical_remap(new, adv, layer_fractions=frac, layer_interface_sigma=sigma)
        gone = thick < 0.0
        layers_new = jnp.where(gone[None, :], 0.0, remap[0])
        return flux, jnp.where(gone, 0.0, thick), layers_new, remap[1][0], high, second, advected

    return step, (
        jnp.asarray(frac[:, None] * a[f"{run}.0.thickness"][None, :]),
        jnp.asarray(a[f"{run}.1.layerNormalVelocity"][np.asarray(file_edge_map(grid))].T),
        jnp.asarray(a[f"{_thermal_run(options)}.1.temperature"].T),
        jnp.asarray(a[f"{run}.1.deltat"].item()),
    )


def layered_step(
    bank: tuple, run: str, jit: bool = False, model: StepModel = MODEL
) -> dict[str, np.ndarray]:
    """The model's step of ``run`` from MALI's start (`layered_program`), evaluated.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        jit: Whether the step is compiled, ``dt`` traced, as production's scan runs it.
        model: The model.

    Returns:
        `FIELDS`, the high-order and second-order masks, and the advected layers.
    """
    step, args = layered_program(bank, run, model)
    out = (jax.jit(step) if jit else step)(*args)
    names = (*FIELDS[1:], "high", "second", "advected")
    return {"start layers": np.asarray(args[0])} | {
        name: np.asarray(x) for name, x in zip(names, out, strict=True)
    }


def mali_step(bank: tuple, run: str) -> dict[str, np.ndarray]:
    """MALI's own step of ``run``, as the model's step returns it.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.

    Returns:
        `FIELDS`: the start's layers, the edge flux on the interior edges, the thickness, the layers
        and the temperature after the step.
    """
    a, _options, grid = bank
    interior = np.asarray(file_edge_map(grid))
    return dict(
        zip(
            FIELDS,
            (
                a[f"{run}.0.layerThickness"].T,
                a[f"{run}.1.layerThicknessEdgeFlux"][interior].T,
                a[f"{run}.1.thickness"],
                a[f"{run}.1.layerThickness"].T,
                a[f"{run}.1.temperature"].T,
            ),
            strict=True,
        )
    )


def moved(ours: dict, mali: dict) -> list[str]:
    """The fields in which the model's step is not MALI's, bitwise.

    Args:
        ours: The model's step.
        mali: MALI's.

    Returns:
        The fields.
    """
    return [name for name in FIELDS if not np.array_equal(ours[name], mali[name])]


def assert_step_premises(bank: tuple, run: str) -> None:
    """The fixture's premises: no boundary flux, and the advection starts from the thermal run.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
    """
    a, options, _grid = bank
    thermal = _thermal_run(options)
    boundary_edge = (a["mesh.cellsOnEdge"] == 0).any(axis=1)
    assert (a[f"{run}.1.layerThicknessEdgeFlux"][boundary_edge] == 0.0).all()
    assert np.array_equal(a[f"{thermal}.1.thickness"], a[f"{run}.0.thickness"])
    assert np.array_equal(a[f"{thermal}.0.temperature"], a[f"{run}.0.temperature"])


def _assert_fct_reach(bank: tuple, run: str, ours: dict) -> None:
    """The FCT bank's premises, and what acts in MALI's output of ``run``.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        ours: The model's step.
    """
    a, options, _grid = bank
    coe = a["mesh.cellsOnEdge"]
    boundary_cell = np.isin(np.arange(a["mesh.nEdgesOnCell"].size) + 1, coe[(coe == 0).any(axis=1)])
    assert_step_premises(bank, run)
    assert not a[f"{run}.1.sfcMassBalApplied"].any() and not a[f"{run}.1.basalMassBalApplied"].any()
    # iced boundary cells (the bounds read the pad), the masks each act and each are off somewhere,
    # and the setting changes MALI's step
    assert (a[f"{run}.0.thickness"][boundary_cell] > 0.0).sum() > 5
    order = int(options[run]["config_horiz_tracer_adv_order"])
    assert (ours["high"].min(), ours["high"].max()) == ((0.0, 1.0) if order != 2 else (0.0, 0.0))
    assert (ours["second"].min(), ours["second"].max()) == (0.0, 1.0)
    other = "fo" if run == "fct_o3" else "fct_o3"
    assert np.abs(a[f"{run}.1.thickness"] - a[f"{other}.1.thickness"]).max() > 1.0, other


@pytest.fixture(name="fct_bank", scope="module")
def _fct_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The FCT bank (`read_bank`).

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The arrays, each run's options, and the grid file.
    """
    return read_bank(mali_bank, tmp_path_factory.mktemp("fct"), "mali_fct")


@pytest.fixture(name="fct_step_bank", scope="module")
def _fct_step_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The FCT step's bank, with its mass balance (`read_bank`).

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The arrays, each run's options, and the grid file.
    """
    return read_bank(mali_bank, tmp_path_factory.mktemp("fct_step"), "mali_fct_step")


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("run", _FCT_RUNS)
def test_the_FCT_step_is_MALIs_bitwise(fct_bank: tuple, run: str, jit: bool) -> None:
    """One FCT step of thickness and temperature is MALI's own, bitwise, at each order it accepts.

    MALI 175ca1c47b ran one step of its flux-corrected transport on a jittered planar grid (the
    bank ``mali_fct``, ``tools/mali_reference/author_fct_fixture.py``). From MALI's start, its
    advected velocity and its post-thermal temperature, the model's step gives MALI's edge flux,
    thickness, layers and temperature on every cell, bitwise. The stencils' fits, the limiter, the
    pad cell's bounds and the remap all enter those fields. The stencils are sorted by global ID,
    which on every grid MALI reads is the cell's position: MPAS reads a field at the position its
    ID names (``add_field_indices.inc:24-28``).

    Args:
        fct_bank: The bank's arrays, its runs' options and its grid file.
        run: The run, its order and blend in its namelist.
        jit: Whether the step is compiled.
    """
    ours, mali = layered_step(fct_bank, run, jit), mali_step(fct_bank, run)
    for name in FIELDS:
        np.testing.assert_array_equal(ours[name], mali[name], err_msg=name)
    _assert_fct_reach(fct_bank, run, ours)


@pytest.mark.parametrize("defect", list(_DEFECTS))
def test_the_FCT_row_is_red_on_a_defect(fct_bank: tuple, defect: str) -> None:
    """The bank's row is red on each defect.

    The elimination without its pivoting, the limiter's inflow factor left at 1, the third-order
    term dropped, the stencils in reversed order, and the pad's temperature at 0 rather than the
    Registry's default. Each module change is checked to land.

    Args:
        fct_bank: The bank's arrays, its runs' options and its grid file.
        defect: The defect injected.
    """
    change = _DEFECTS[defect]
    model = MODEL if change is None else StepModel(transport=module_with(T, *change))
    if defect == "pad_zero":
        model = StepModel(pad=0.0)
    hit = moved(layered_step(fct_bank, "fct_o3", False, model), mali_step(fct_bank, "fct_o3"))
    print(f"\n{defect}: moves {hit}")
    assert hit, defect


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_the_FCT_step_with_its_mass_balance_is_MALIs_bitwise(
    fct_step_bank: tuple, jit: bool
) -> None:
    """One FCT step with MALI's layered mass balance and remap is MALI's own, bitwise.

    MALI 175ca1c47b ran one FCT step on the FCT fixture's state with a floating shelf and both mass
    balances (the bank ``mali_fct_step``): accumulation blended into the top layer at the air's
    temperature, ablation of part of a layer, of whole layers and of a thin column through, and
    under the shelf freeze-on at the thermal solve's basal temperature and the bottom layers melted
    through (``apply_mass_balance``, ``mpas_li_advection.F:964-1080``), then the remap. The model's
    step gives MALI's edge flux, thickness, layers and temperature on every cell, bitwise.

    Args:
        fct_step_bank: The bank's arrays, its runs' options and its grid file.
        jit: Whether the step is compiled.
    """
    a = fct_step_bank[0]
    ours, mali = layered_step(fct_step_bank, "fct_mb", jit), mali_step(fct_step_bank, "fct_mb")
    for name in FIELDS:
        np.testing.assert_array_equal(ours[name], mali[name], err_msg=name)
    # premises, and what acts in MALI's output: both signs of each mass balance, floating ice, a
    # column ablated through (MALI's applied rate falls short of the input's), whole layers melted
    # from the top and the bottom, and the FCT itself (the upwind run's thickness differs)
    assert_step_premises(fct_step_bank, "fct_mb")
    sfc, bas = a["fct_mb.1.sfcMassBalApplied"], a["fct_mb.1.basalMassBalApplied"]
    floating = (a["fct_mb.0.cellMask"] & MASK_FLOATING) != 0
    assert (sfc > 0.0).sum() > 10 and (sfc < 0.0).sum() > 10 and floating.sum() > 10
    assert (bas[floating] > 0.0).any() and (bas[floating] < 0.0).any()
    assert (sfc != a["input.sfcMassBal"]).sum() >= 1
    adv, dt = ours["advected"], a["fct_mb.1.deltat"].item()
    rho = float(fct_step_bank[1]["fct_mb"]["config_ice_density"])
    assert (-sfc * dt / rho > adv[0]).sum() >= 2 and (-bas * dt / rho > adv[-1]).sum() >= 1
    assert np.abs(a["fct_mb.1.thickness"] - a["fo_mb.1.thickness"]).max() > 1.0


@pytest.mark.parametrize("defect", list(_MASS_DEFECTS))
def test_the_mass_balance_row_is_red_on_a_defect(fct_step_bank: tuple, defect: str) -> None:
    """The mass-balance row is red on each defect.

    The accumulation entering at the top layer's own temperature rather than the air's, an
    ablation melting every layer it reaches whole, and the mass balance not applied. Each module
    change is checked to land.

    Args:
        fct_step_bank: The bank's arrays, its runs' options and its grid file.
        defect: The defect injected.
    """
    change = _MASS_DEFECTS[defect]
    if change is None:
        model = StepModel(
            mass=types.SimpleNamespace(
                apply_mass_balance_layers=lambda h, t, *_args, **_kw: (h, t),
                masked_surface_source=mass.masked_surface_source,
            )
        )
    else:
        model = StepModel(mass=module_with(mass, *change))
    ours = layered_step(fct_step_bank, "fct_mb", False, model)
    hit = moved(ours, mali_step(fct_step_bank, "fct_mb"))
    print(f"\n{defect}: moves {hit}")
    assert hit, defect


# ---- the patch -------------------------------------------------------------------------


def fct_inputs(g: dict) -> tuple:
    """The hex patch's FCT geometry and mesh.

    Args:
        g: The patch (`hex_patch`).

    Returns:
        The FCT geometry, the mesh on the patch's interior edges, and the interior edges' mask.
    """
    geom = T.fct_geometry(
        g["noc"], g["eoc"], g["coc"], g["coe"], g["dc"], g["dv"], g["angle"], g["gid"]
    )
    interior = g["coe"][:, 1] >= 0
    mesh = Mesh(
        cells_on_edge=jnp.asarray(g["coe"][interior], dtype=jnp.int32),
        area_cell=jnp.asarray(g["area"]),
        dv_edge=jnp.asarray(g["dv"][interior]),
        dc_edge=jnp.asarray(g["dc"][interior]),
        x_cell=jnp.zeros(g["noc"].size),
        y_cell=jnp.zeros(g["noc"].size),
        interior_cell_mask=jnp.ones(g["noc"].size, dtype=bool),
    )
    return geom, mesh, interior


def _state(g: dict, interior: np.ndarray, seed: int = 1) -> tuple:
    rng = np.random.default_rng(seed)
    n = g["noc"].size
    thick = np.abs(rng.normal(300.0, 120.0, n))
    thick[rng.random(n) < 0.15] = 0.0
    tracer = rng.normal(250.0, 6.0, n)
    flux = rng.normal(0.0, 1.0e-6, g["coe"].shape[0])
    flux[~interior] = 0.0  # a domain-boundary edge carries no flux (MALI's, off the dynamic mask)
    dyn = thick > 10.0
    return thick, tracer, flux, dyn


#: The primitives whose operands' order is a switch, and those whose result is one
_ORDER_SWITCHES = ("max", "min")
_RESULT_SWITCHES = ("lt", "le", "gt", "ge", "eq", "ne")


def _switch_census(fn: Callable, *args: jax.Array) -> Callable:
    """The switches ``fn`` takes, as a compiled function of its arguments.

    ``fn`` is traced once at ``args``. The census walks its program, nested calls included, and
    returns every switch's state in program order: each ``max`` and ``min`` its operands' order,
    each comparison its result, each ``select_n`` its predicate. Two points take the same branches
    where their censuses are equal.

    Args:
        fn: The function.
        *args: Its arguments at the point traced.

    Returns:
        The census, a function of ``fn``'s arguments returning a tuple of arrays.
    """
    closed = jax.make_jaxpr(fn)(*args)

    def walk(jaxpr: jax.extend.core.Jaxpr, consts: list, vals: list, out: list) -> list:
        env = dict(zip(jaxpr.constvars, consts, strict=True))
        env.update(zip(jaxpr.invars, vals, strict=True))

        def read(v: object) -> jax.Array:
            return v.val if hasattr(v, "val") else env[cast("Any", v)]

        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            name = eqn.primitive.name
            if name == "jit":
                inner = eqn.params["jaxpr"]
                outs = walk(inner.jaxpr, inner.consts, ins, out)
            else:
                outs = eqn.primitive.bind(*ins, **eqn.params)
                outs = outs if eqn.primitive.multiple_results else [outs]
            if name in _ORDER_SWITCHES:
                out.append(ins[0] >= ins[1])
            elif name in _RESULT_SWITCHES:
                out.append(outs[0])
            elif name == "select_n":
                out.append(ins[0])
            env.update(zip(eqn.outvars, outs, strict=True))
        return [read(v) for v in jaxpr.outvars]

    def census(*a: jax.Array) -> tuple:
        out: list[Any] = []
        walk(closed.jaxpr, closed.consts, list(a), out)
        return tuple(out)

    return jax.jit(census)


#: K-FCT's ladder: the probe sizes (the state's scale: the tracer's direction is O(1) K, the flux's
#: O(1e-4)), largest first, and the switch-crossing size the line integral is read at
_K_LADDER = (1.0e-1, 3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5)
_K_CROSS = 3.0e-2
_K_MIDPOINTS = 1024


def _k_fct_patch(T_mod: types.ModuleType) -> types.SimpleNamespace:
    """K-FCT's patch and state: the hex patch's geometry and mesh, its state, and the masks.

    Args:
        T_mod: The kernel module, whose masks are read.

    Returns:
        The geometry, mesh, interior edges, thickness, tracer, flux, step and masks, by name.
    """
    g = hex_patch()
    geom, mesh, interior = fct_inputs(g)
    thick, tracer, flux, dyn = _state(g, interior)
    dt = 2.0e8
    high, second = T_mod.fct_masks(mesh, geom, jnp.asarray(dyn), 3)
    return types.SimpleNamespace(
        geom=geom,
        mesh=mesh,
        interior=interior,
        thick=thick,
        tracer=tracer,
        flux=flux,
        dt=dt,
        high=high,
        second=second,
    )


def _k_fct_objective(T_mod: types.ModuleType, q: types.SimpleNamespace) -> types.SimpleNamespace:
    """K-FCT's objective on the patch: one FCT step's outputs, each weighted by a fixed random row.

    Args:
        T_mod: The kernel module, whose `fct_advect` is read.
        q: The patch and state (`_k_fct_patch`).

    Returns:
        The outputs of the tracer and the flux (``objective``), their weighted sum (``obj``, its
        third argument the row), its mapped tangent (``jv``) and the point (``t0``, ``f0``).
    """
    w = np.random.default_rng(7).normal(size=(3, q.tracer.size + 2 * int(q.interior.sum())))

    def objective(t: jax.Array, f: jax.Array) -> jax.Array:
        out = T_mod.fct_advect(
            q.mesh,
            q.geom,
            t[None],
            jnp.asarray(q.thick)[None],
            f[None],
            q.dt,
            high=q.high,
            second=q.second,
            coef_3rd_order=1.0,
        )
        return jnp.concatenate([out[0][0], out[2][0], out[2][0] * 0.0 + out[1][0].sum()])

    obj = jax.jit(
        lambda t, f, k: jnp.dot(jnp.asarray(w[k][: q.tracer.size + 2 * f.size]), objective(t, f)),
        static_argnums=2,
    )
    jv = jax.jit(
        jax.vmap(
            lambda t, f, vt, vf, k: jax.jvp(lambda a, b: obj(a, b, k), (t, f), (vt, vf))[1],
            in_axes=(0, 0, None, None, None),
        ),
        static_argnums=4,
    )
    t0 = jnp.asarray(q.tracer)
    f0 = jnp.asarray(q.flux[q.interior] * 1.0e2)  # a thickness flux (velocity x thickness)
    return types.SimpleNamespace(objective=objective, obj=obj, jv=jv, t0=t0, f0=f0)


def _k_fct_switches(p: types.SimpleNamespace) -> types.SimpleNamespace:
    """K-FCT's switch census of the objective, and its reading at the point.

    Args:
        p: The objective and the point (`_k_fct_objective`).

    Returns:
        The census (``census``), two censuses' equality (``same``) and the point's (``c0``).
    """
    switches = _switch_census(p.objective, p.t0, p.f0)

    def census(t: jax.Array, f: jax.Array) -> list[np.ndarray]:
        return [np.asarray(s) for s in switches(t, f)]

    def same(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
        return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))

    c0 = census(p.t0, p.f0)
    return types.SimpleNamespace(census=census, same=same, c0=c0)


def _k_fct_direction(
    p: types.SimpleNamespace,
    sw: types.SimpleNamespace,
    rng: np.random.Generator,
    rows: list,
    trial: int,
) -> None:
    """One direction's K-FCT reading, appended to ``rows``: its matching read and its crossing read.

    Args:
        p: The objective and the point (`_k_fct_objective`).
        sw: The switch census (`_k_fct_switches`).
        rng: The directions' generator.
        rows: The rows read so far.
        trial: The direction's number, whose remainder by 3 picks the objective's weight row.
    """
    vt = jnp.asarray(rng.normal(size=p.t0.shape))
    vf = jnp.asarray(rng.normal(size=p.f0.shape)) * 1.0e-4
    k = trial % 3
    ad = float(jax.jvp(lambda t, f: p.obj(t, f, k), (p.t0, p.f0), (vt, vf))[1])
    g_t, g_f = jax.grad(lambda t, f: p.obj(t, f, k), argnums=(0, 1))(p.t0, p.f0)
    assert np.isfinite(np.asarray(g_t)).all() and np.isfinite(np.asarray(g_f)).all()
    match, rel_a = None, None

    def fd(e: float, k: int = k, vt: jax.Array = vt, vf: jax.Array = vf) -> float:
        up = float(p.obj(p.t0 + e * vt, p.f0 + e * vf, k))
        return (up - float(p.obj(p.t0 - e * vt, p.f0 - e * vf, k))) / (2 * e)

    for e in _K_LADDER:
        if all(
            sw.same(sw.census(p.t0 + x * vt, p.f0 + x * vf), sw.c0) for x in (e, -e, e / 2, -e / 2)
        ):
            # Richardson on two matching probes: the central FD's O(ε²) truncation removed
            match, rel_a = e, abs((4.0 * fd(e / 2) - fd(e)) / 3.0 - ad) / max(abs(ad), 1e-30)
            break
    e = _K_CROSS
    up, dn = sw.census(p.t0 + e * vt, p.f0 + e * vf), sw.census(p.t0 - e * vt, p.f0 - e * vf)
    crossed = int(sum(np.sum(x != y) for x, y in zip(up, dn, strict=True)))
    diff = float(p.obj(p.t0 + e * vt, p.f0 + e * vf, k)) - float(
        p.obj(p.t0 - e * vt, p.f0 - e * vf, k)
    )
    s = jnp.asarray((np.arange(_K_MIDPOINTS) + 0.5) / _K_MIDPOINTS * 2 * e - e)
    integ = float(jnp.sum(p.jv(p.t0 + s[:, None] * vt, p.f0 + s[:, None] * vf, vt, vf, k)))
    integ *= 2 * e / _K_MIDPOINTS
    rows.append((match, rel_a, crossed, abs(integ - diff) / max(abs(diff), 1e-30)))


def _k_fct_read(T_mod: types.ModuleType, n_dirs: int = 12) -> list:
    """K-FCT's reading on the hex patch with the kernel module ``T_mod``, one row a direction.

    ``T_mod`` is the tree's module or a negative control's. Per direction: (a) the largest ladder ε
    whose ±ε states take every branch the point takes (`_switch_census`), and the central FD there
    against AD; (b) at ``_K_CROSS``, the switches crossed, and the forward difference against the
    line integral of AD along the probe.

    Args:
        T_mod: The kernel module.
        n_dirs: The directions read.

    Returns:
        Rows ``(match ε, rel (a), crossed, rel (b))``.
    """
    q = _k_fct_patch(T_mod)
    p = _k_fct_objective(T_mod, q)
    sw = _k_fct_switches(p)
    rng = np.random.default_rng(11)
    rows: list[Any] = []
    for trial in range(n_dirs):
        _k_fct_direction(p, sw, rng, rows, trial)
    return rows


def test_the_FCT_gradient_holds_ACROSS_its_switches_every_direction_scored_none_filtered() -> None:
    """FCT's derivative across its switches, every direction scored twice and none filtered.

    FCT is piecewise smooth: its limiter's clamps, its bounds' argmax / argmin, the flux's sign in
    the third-order and upwind terms and the rescale's ``min`` all switch, and `_switch_census`
    records every branch the kernel's program takes. On the hex patch at a state where the limiter
    clips, every direction is scored twice:

        (a) at the largest probe whose ±ε and ±ε/2 states take every branch the point takes
            (the matching read, chosen per direction by the census, never by the FD's own
            agreement), the Richardson central FD within 1e-6 of AD;
        (b) at ε = 3e-2, where every direction crosses at least two switches (asserted), the
            forward difference within 1e-3 of the line integral of AD along the probe. The
            forward is continuous across a kink, so the identity holds however many kinks the
            probe crosses, and it fails on a wrong derivative on either side of a switch or on
            a jump.

    A central FD across one flux-sign kink misses AD by O(1), which is why (b) integrates along the
    probe. The row can fail, as the negative-control row below shows: on a severed derivative on the
    limiter's interior branch, and on one on the negative-flux branch of the upwind term (a switch's
    own side).
    """
    rows = _k_fct_read(T)
    for i, (match, rel_a, crossed, rel_b) in enumerate(rows):
        print(
            f"\nK-FCT dir {i}: (a) ε {match} rel {rel_a} | (b) {crossed} switches crossed, "
            f"rel {rel_b:.2e}"
        )
    assert all(m is not None for m, _, _, _ in rows), "a direction crosses a switch at every probe"
    assert max(r for _, r, _, _ in rows) < 1.0e-6, rows
    assert min(c for _, _, c, _ in rows) >= 2, "a direction crosses fewer than two switches at 3e-2"
    assert max(r for _, _, _, r in rows) < 1.0e-3, rows


@pytest.mark.parametrize(
    "old,new,fires",
    [
        (  # the limiter's interior branch: its derivative severed, its value kept
            "f_in = jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / "
            "((t_max_new - upwind) + eps)))",
            "f_in = jax.lax.stop_gradient(jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / "
            "((t_max_new - upwind) + eps))))",
            "a",
        ),
        (  # a switch's own side: the upwind term's negative-flux branch, its value kept
            "dv * (held(jnp.maximum(0.0, flux) * t1) + held(jnp.minimum(0.0, flux) * t2)),",
            "dv * (held(jnp.maximum(0.0, flux) * t1) + "
            "held(jax.lax.stop_gradient(jnp.minimum(0.0, flux)) * t2)),",
            "b",
        ),
    ],
    ids=["limiter-interior-branch", "negative-flux-branch"],
)
def test_K_FCT_FIRES_on_a_severed_branch_derivative(old: str, new: str, fires: str) -> None:
    """K-FCT's negative controls: the kernel with one branch's derivative severed, its value kept.

    Each is read as the row reads it and fires the clause it names: the limiter's interior branch
    moves AD off the matching FD (a); the upwind term's negative-flux side is a switch's own branch,
    so only the directions whose probe reaches it move the line integral off the forward difference
    (b).

    Args:
        old: The kernel's text that is replaced.
        new: Its replacement, with the branch's derivative severed.
        fires: The clause the control fires, ``a`` or ``b``.
    """
    rows = _k_fct_read(module_with(T, old, new), n_dirs=6)
    if fires == "a":
        assert max(r for _, r, _, _ in rows if r is not None) > 1.0e-3, rows
    else:
        assert max(r for _, _, _, r in rows) > 1.0e-2, rows


def test_a_QUOTIENT_is_IEEEs_where_XLA_divides_by_a_broadcast_as_a_RECIPROCAL() -> None:
    """`transport.quotient` is the correctly rounded quotient where XLA multiplies by a reciprocal.

    XLA:CPU divides an array by a scalar or a broadcast divisor as a multiply by its reciprocal,
    eagerly and under ``jit`` alike, which is not the quotient MALI's build forms; array-by-array
    division is. `transport.quotient` broadcasts the divisor to the quotient's shape and holds it,
    so it is numpy's quotient bitwise in both regimes, and inside a `lax.scan` with the divisor a
    closed-over constant (production's shape); its derivative is the quotient's. The negative
    control: the plain `/` is the reciprocal multiply, off the quotient on many of the draws, in
    each regime (the row would read nothing were XLA's division the quotient here).
    """
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(3)
    a = rng.normal(size=20_000) * 1.0e3
    c = 335.0e3 * 910.0  # `latent_heat_ice * rhoi`, the grounded rate's divisor (`:2819`)
    q, r = a / c, a * (1.0 / c)
    assert int((q != r).sum()) > 100, "the draws do not separate the quotient from the reciprocal"
    with jax.disable_jit():
        plain_eager = np.asarray(jnp.asarray(a) / c)
        quot_eager = np.asarray(T.quotient(jnp.asarray(a), c))
    plain_jit = np.asarray(jax.jit(lambda x: x / c)(jnp.asarray(a)))
    quot_jit = np.asarray(jax.jit(lambda x: T.quotient(x, c))(jnp.asarray(a)))
    quot_scan = np.asarray(
        jax.jit(lambda x: jax.lax.scan(lambda s, _: (s, T.quotient(s, c)), x, None, length=1)[1])(
            jnp.asarray(a)
        )[0]
    )
    for name, got in (("eager", quot_eager), ("jit", quot_jit), ("scan", quot_scan)):
        assert np.array_equal(got, q), (name, int((got != q).sum()))
    for name, got in (("eager", plain_eager), ("jit", plain_jit)):
        assert np.array_equal(got, r) and not np.array_equal(got, q), name  # the control
    # a broadcast divisor of lower rank, and the derivative
    b = rng.uniform(1.0e2, 5.0e3, size=(3, 1))
    m = rng.normal(size=(3, 50))
    assert np.array_equal(np.asarray(jax.jit(T.quotient)(jnp.asarray(m), jnp.asarray(b))), m / b)
    gx, gy = jax.grad(lambda x, y: T.quotient(x, y).sum(), argnums=(0, 1))(jnp.asarray(2.0), 5.0)
    assert np.isclose(float(gx), 1.0 / 5.0) and np.isclose(float(gy), -2.0 / 25.0), (gx, gy)
