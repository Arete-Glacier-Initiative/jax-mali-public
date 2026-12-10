"""MALI's damage evolution under ``config_calculate_damage``, on MALI's own states, at 0 solves.

One step of the production MALI's runs, every input MALI's.

The step: MALI's end state of step 1 (thickness, damage, ``uReconstruct``, ``stiffnessFactor``) and
step 2's own ``floatingBasalMassBal``, ``layerNormalVelocity`` (formed in step 2's advection from
its start velocity), applied balances and ``deltat``, through this model's pieces —
``damage.principal_stresses``, ``damage.calculate_damage``, ``transport.advect_layers`` with MALI's
sign-trick edge value, ``mass.apply_mass_balance_layers`` (new ice at damage 0), the remap, the
layer-fraction average, and ``damage.finalize_damage`` on the masks at the thickness the advection
and mass balance left (MALI's ``thickness + calvingThickness − restoreThickness`` at the step's end)
— against MALI's damage at the step's end.

MALI's damage depends on its decomposition: its shelf melt is set on owned cells only
(``iceshelf_melt.F:1368-1372``), so a rank's damage source at a halo cell reads a melt of 0, and the
upwind step of an owned cell reads its halo neighbour's damage as its rank holds it. The model has
no decomposition. The row holds it to MALI's damage to round-off at every cell off a partition
boundary of the run's ``cellProcID``, and MALI's run departs from it within one ring of one. There
the same run at one rank, where no cell reads a halo, holds it (``tests/unit/test_damage.py``'s
bank ``mali_damage_np1``).
"""

import json
import os
import pathlib
import types
from typing import TYPE_CHECKING

import numpy as np
import pytest

from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jax import Array
    from jax.typing import ArrayLike

    from jaxmali.parameterizations.damage import DamageStep

pytestmark = pytest.mark.fidelity

#: the reference data and the MALI runs' artifacts, both from the environment, the roots
#: `tests/benchmarks/test_analysis_members_vs_mali.py` reads
_REF = os.environ.get("JAXMALI_REFERENCE_DIR", "")
_RUNS = os.path.join(os.environ.get("JAXMALI_RUNS_DIR", ""), "perf-2y")
_CASE = os.path.join(_REF, "production", "hist_08")

_ART = artifacts_dir()

#: (name, run dir, step-1 record, step-2 record, the file carrying the run's cellProcID)
FIXTURES = (
    (
        "mali_2000",
        os.path.join(_CASE, "output", "mali_2000"),
        "output_fullstep_2000.nc",
        "output_fullstep_2001.nc",
        "output_state_2000.nc",
    ),
    (
        "m1_mali_r2008",
        os.path.join(_RUNS, "m1_mali_r2008"),
        "output_fullstep_2008.nc",
        "output_fullstep_2009.nc",
        "output_state_2005.nc",
    ),
)
#: round-off: the model sums a cell's edge terms in edge order, MALI in edgesOnCell order
BAND = 1.0e-14
#: the commit before damage evolved: the writer's damage provider there, run from its own source
_PARENT = "91629b50"
#: the pre-fix arm must miss MALI by more than this (MALI's damage moves by up to 1 a step)
_PRE_FIX_MISS = 0.5


def _prefix_damage(start: np.ndarray, options: dict) -> np.ndarray:
    """The damage the parent's model writes, its provider read from git and run from its source.

    The provider is ``solver/mali/fields.py``'s ``_damage`` at ``_PARENT``. Under the case's
    ``config_calculate_damage`` it refuses, and the model it served never evolved damage, so the
    value it carries is the input's, read through the same provider without the option.

    Args:
        start: The step's start damage, the field the provider reads.
        options: The case's options, under which the provider refuses.

    Returns:
        The damage the provider writes without the options.
    """
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / _PARENT
        / "src/jaxmali/solver/mali/fields.py.txt"
    ).read_text()
    import sys

    mod = types.ModuleType("_fields_at_parent")
    sys.modules[mod.__name__] = mod  # its dataclasses resolve their module by name
    try:
        exec(compile(src, f"fields.py@{_PARENT}", "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    rec = mod.Record(t_s=0.0, xtime="", deltat_s=1.0, state={}, u_cells=None, books=None)

    def st(opts: dict) -> types.SimpleNamespace:
        return types.SimpleNamespace(options=opts, grid_field=lambda name: start)

    # the provider is private to the parent's module, which offers no public route to it
    with pytest.raises(NotImplementedError, match="config_calculate_damage"):
        mod._damage(st(options), rec)
    return np.asarray(mod._damage(st({}), rec))


def _read(path: str, names: tuple) -> dict:
    """Named variables of a NetCDF file as float64, a time-dependent one at its first time.

    Args:
        path: The file.
        names: The variables.

    Returns:
        Each variable by its name.
    """
    from netCDF4 import Dataset

    with Dataset(path) as d:
        d.set_auto_mask(False)
        out = {}
        for n in names:
            v = d[n]
            out[n] = np.asarray(v[0] if v.dimensions[0] == "Time" else v[:], np.float64)
        return out


@pytest.fixture(scope="module")
def frame() -> dict:
    """The hist_08 case, read once: its configuration, mesh, front and crevasse grids, and fields.

    Skipped when the reference or the runs are not set, or the case is not there.

    Returns:
        ``cfg``, ``mesh``, ``geom`` (the front geometry), ``cg`` (the crevasse grid), ``adj`` (the
        mask adjacency) and ``fmap`` (the file's edge map), and the grid's bed, ``damageMax`` and
        connectivity fields by their MALI names.
    """
    grid = os.path.join(_CASE, "landice_grid.nc")
    if not (_REF and os.environ.get("JAXMALI_RUNS_DIR")) or not os.path.exists(grid):
        pytest.skip("JAXMALI_REFERENCE_DIR / JAXMALI_RUNS_DIR not set, or no hist_08 case there")
    import jax

    jax.config.update("jax_enable_x64", True)
    from jaxmali.core.config import case_config_from_template
    from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
    from jaxmali.parameterizations import damage, front_geometry
    from jaxmali.parameterizations.extent import load_mask_adjacency

    g = _read(
        grid,
        (
            "bedTopography",
            "damageMax",
            "cellsOnEdge",
            "dvEdge",
            "areaCell",
            "cellsOnCell",
            "nEdgesOnCell",
        ),
    )
    return dict(
        cfg=case_config_from_template(_CASE),
        mesh=load_mpas_mesh(grid),
        geom=front_geometry.front_geometry_from_grid(grid),
        cg=damage.crevasse_grid_from_grid(grid, do_restart=False),
        adj=load_mask_adjacency(grid),
        fmap=file_edge_map(grid),
        **g,
    )


def _masks(fr: dict, h: "ArrayLike") -> "Array":
    """MALI's cell mask at a thickness, on the case's bed.

    Args:
        fr: The case (`frame`).
        h: The thickness.

    Returns:
        The cell mask.
    """
    import jax.numpy as jnp

    from jaxmali.parameterizations.extent import mali_masks_traced

    c = fr["cfg"]
    cm, _ = mali_masks_traced(
        fr["adj"],
        jnp.asarray(h),
        jnp.asarray(fr["bedTopography"]),
        rho_ice=c.rho_ice,
        rho_ocean=c.rho_ocean,
        sea_level=c.sea_level,
        dynamic_thickness=c.dynamic_thickness,
    )
    return cm


def _start(fr: dict, run: str, first: str, second: str) -> types.SimpleNamespace:
    """The step's start: MALI's two records, the start's mask and principal stresses, the source.

    Args:
        fr: The case (`frame`).
        run: The run's directory.
        first: Its step-1 record.
        second: Its step-2 record.

    Returns:
        ``c`` and ``cg``, the configuration and the crevasse grid; ``a`` and ``b``, the step-1 and
        step-2 records; ``dt_s``, the step in seconds; ``n_c`` and ``n_lev``, the cell and layer
        counts; ``cm0``, the start's cell mask; and ``source``, the damage source at a melt.
    """
    import jax.numpy as jnp

    from jaxmali.parameterizations import damage

    c, cg = fr["cfg"], fr["cg"]
    a = _read(
        os.path.join(run, first),
        ("thickness", "damage", "uReconstructX", "uReconstructY", "stiffnessFactor"),
    )
    b = _read(
        os.path.join(run, second),
        (
            "damage",
            "floatingBasalMassBal",
            "sfcMassBalApplied",
            "basalMassBalApplied",
            "deltat",
            "thickness",
            "layerNormalVelocity",
            "calvingThickness",
            "restoreThickness",
        ),
    )
    dt_s = float(b["deltat"])
    h = jnp.asarray(a["thickness"])
    n_c, n_lev = h.size, cg.fractions.size
    cm0 = _masks(fr, h)
    flow_a = jnp.full((n_c, n_lev), float(c.default_flow_param_a))
    e_max, t_max, t_min = damage.principal_stresses(
        fr["geom"],
        cg.coeffs,
        a["uReconstructX"],
        a["uReconstructY"],
        cg.interface_fractions,
        flow_a,
        cg.fractions,
        a["stiffnessFactor"],
        flow_law_exponent=c.flow_law_exponent,
    )

    def source(melt: "ArrayLike") -> "DamageStep":
        return damage.calculate_damage(
            fr["geom"],
            a["damage"],
            fr["damageMax"],
            h,
            cm0,
            e_max,
            t_max,
            t_min,
            melt,
            dt_s,
            flow_law_exponent=c.flow_law_exponent,
            rho_ice=c.rho_ice,
            rho_ocean=c.rho_ocean,
            preserve_threshold=c.damage_preserve_threshold,
            gl_setting=c.damage_gl_setting,
        )

    return types.SimpleNamespace(
        c=c, cg=cg, a=a, b=b, dt_s=dt_s, n_c=n_c, n_lev=n_lev, cm0=cm0, source=source
    )


def _advect(
    fr: dict, s: types.SimpleNamespace, own: "DamageStep", sign_trick: bool
) -> types.SimpleNamespace:
    """The layers' advection of the post-source damage over the step, at MALI's layer velocities.

    Args:
        fr: The case (`frame`).
        s: The step's start (`_start`).
        own: The damage source at MALI's melt.
        sign_trick: Whether the edge value is MALI's sign-trick form.

    Returns:
        ``frac``, the layer fractions; ``dt``, the step in years; ``h_lay``, the start's layer
        thicknesses; and ``h_adv`` and ``d_adv``, the advected layer thicknesses and damage.
    """
    import jax.numpy as jnp

    from jaxmali.conservation.transport import advect_layers
    from jaxmali.core.constants import SECONDS_PER_YEAR as SPY
    from jaxmali.mesh.io import edge_field_on_mesh

    frac = np.asarray(s.cg.fractions)
    dt = s.dt_s / SPY
    h_lay = jnp.asarray(frac[:, None] * s.a["thickness"][None, :])
    u_lay = jnp.asarray(edge_field_on_mesh(s.b["layerNormalVelocity"], fr["fmap"]).T * SPY)
    d3 = jnp.broadcast_to(own.damage[None, :], (s.n_lev, s.n_c))
    h_adv, d_adv = advect_layers(fr["mesh"], h_lay, u_lay, d3[None], dt, sign_trick=sign_trick)
    return types.SimpleNamespace(frac=frac, dt=dt, h_lay=h_lay, h_adv=h_adv, d_adv=d_adv)


def _step(
    fr: dict,
    records: tuple[str, str, str],
    *,
    sign_trick: bool = True,
    finalize_at_start: bool = False,
) -> dict:
    """This model's damage step on MALI's step-2 inputs, and the pieces the oracle reuses.

    Args:
        fr: The case (`frame`).
        records: The run's directory, and its step-1 and step-2 records.
        sign_trick: Whether the advection's edge value is MALI's sign-trick form.
        finalize_at_start: Whether the finalize reads the start's masks rather than those at the
            thickness the advection and mass balance left.

    Returns:
        ``ours``, this model's damage at the step's end; ``finish``, the step after the advection,
        from layer thicknesses and damage; ``source``, the damage source at a melt; ``own``, the
        source at MALI's melt; the records ``a`` and ``b``; ``dt``, the step in years; ``frac``,
        the layer fractions; ``u_file``, MALI's layer velocities in m/yr; and ``h_lay``, the
        start's layer thicknesses.
    """
    run, first, second = records
    import jax.numpy as jnp

    from jaxmali.conservation.mass import apply_mass_balance_layers
    from jaxmali.conservation.transport import mali_sigma_grid, vertical_remap
    from jaxmali.core.constants import SECONDS_PER_YEAR as SPY
    from jaxmali.parameterizations import damage

    s = _start(fr, run, first, second)
    own = s.source(s.b["floatingBasalMassBal"])
    adv = _advect(fr, s, own, sign_trick)
    sfc = jnp.asarray(s.b["sfcMassBalApplied"]) / s.c.rho_ice * SPY
    bas = jnp.asarray(s.b["basalMassBalApplied"]) / s.c.rho_ice * SPY
    h_after = s.b["thickness"] + s.b["calvingThickness"] - s.b["restoreThickness"]
    cm_fin = s.cm0 if finalize_at_start else _masks(fr, h_after)
    _, si = mali_sigma_grid(s.cg.fractions)

    def finish(h1: "Array", t1: "Array") -> np.ndarray:
        z = jnp.zeros((1, s.n_c))
        h2, t2 = apply_mass_balance_layers(h1, t1, sfc, bas, z, z, adv.dt)
        _, t3 = vertical_remap(
            h2, t2, layer_fractions=jnp.asarray(adv.frac), layer_interface_sigma=jnp.asarray(si)
        )
        d2 = jnp.zeros(s.n_c)
        for k, f_k in enumerate(adv.frac):
            d2 = d2 + t3[0][k] * f_k
        return np.asarray(
            damage.finalize_damage(
                fr["geom"],
                d2,
                own.damage_max,
                own.damage_nye,
                cm_fin,
                preserve=s.c.preserve_damage,
                gl_setting=s.c.damage_gl_setting,
            )
        )

    return dict(
        ours=finish(adv.h_adv, adv.d_adv),
        finish=finish,
        source=s.source,
        own=own,
        a=s.a,
        b=s.b,
        dt=adv.dt,
        frac=adv.frac,
        u_file=s.b["layerNormalVelocity"] * SPY,
        h_lay=adv.h_lay,
    )


def _boundary(fr: dict, proc: np.ndarray) -> np.ndarray:
    """Cells with a neighbour owned by another rank (within one ring of a partition boundary).

    Args:
        fr: The case (`frame`).
        proc: Each cell's rank.

    Returns:
        Whether each cell is one.
    """
    coc = np.asarray(fr["cellsOnCell"], np.int64) - 1
    noc = np.asarray(fr["nEdgesOnCell"], np.int64)
    n = proc.size
    valid = (coc >= 0) & (coc < n) & (np.arange(coc.shape[1])[None, :] < noc[:, None])
    other = proc[np.where(valid, coc, 0)] != proc[:, None]
    return np.any(valid & other, axis=1)


def _stepped(
    frame: dict, run: str, first: str, second: str, procfile: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MALI's damage step and the model's from MALI's start, and its decomposition's boundaries.

    Args:
        frame: The case.
        run: The MALI run's directory.
        first: Its step-1 record.
        second: Its step-2 record.
        procfile: The file carrying the run's ``cellProcID``.

    Returns:
        MALI's damage after the step and at its start, the model's after the step, and whether
        each cell has a neighbour on another rank (`_boundary`).
    """
    st = _step(frame, (run, first, second))
    proc = _read(os.path.join(run, procfile), ("cellProcID",))["cellProcID"].astype(np.int64)
    mali, start, ours = st["b"]["damage"], st["a"]["damage"], st["ours"]
    boundary = _boundary(frame, proc)
    return mali, start, ours, boundary


@pytest.mark.parametrize("records", FIXTURES, ids=[f[0] for f in FIXTURES])
def test_D7_MALIs_damage_step_on_MALIs_own_states(
    frame: dict, records: tuple[str, str, str, str, str]
) -> None:
    """MALI's damage step on MALI's own states, to round-off off its decomposition's boundaries.

    Args:
        frame: The case.
        records: The fixture's name, the MALI run's directory, its step-1 and step-2 records, and
            the file carrying the run's ``cellProcID``.
    """
    name, run, first, second, procfile = records
    if not os.path.exists(os.path.join(run, second)):
        pytest.skip(f"MALI run not staged at {run}")
    mali, start, ours, boundary = _stepped(frame, run, first, second, procfile)
    d_free = np.abs(ours - mali)
    # the negative controls, measured before any assert: the sign trick off, the finalize on the
    # step's start masks
    nc_sign = np.abs(_step(frame, (run, first, second), sign_trick=False)["ours"] - mali)
    nc_mask = np.abs(_step(frame, (run, first, second), finalize_at_start=True)["ours"] - mali)
    report: dict[str, Any] = {
        "fixture": name,
        "moved_cells": int((np.abs(mali - start) > 1e-12).sum()),
        "max_move": float(np.abs(mali - start).max()),
        "ours_vs_mali_max": float(d_free.max()),
        "ours_vs_mali_off_boundary": float(d_free[~boundary].max()),
        "ours_vs_mali_cells_over_band": int((d_free > BAND).sum()),
        "boundary_cells": int(boundary.sum()),
        "nc_sign_trick_off_cells_over_1e-6": int((nc_sign > 1e-6).sum()),
        "nc_finalize_at_start_cells_over_1e-6": int((nc_mask > 1e-6).sum()),
    }
    # the pre-fix arm: the parent's provider, run from its source (`_PARENT`)
    pre = _prefix_damage(start, {"config_calculate_damage": True})
    report["pre_fix_miss"] = float(np.abs(pre - mali).max())
    os.makedirs(_ART, exist_ok=True)
    np.savez(
        os.path.join(_ART, f"gD7_{name}.npz"),
        ours=ours,
        mali=mali,
        start=start,
        boundary=boundary,
    )
    with open(os.path.join(_ART, f"gD7_{name}.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))
    # the gate can fail: MALI's damage moved, by up to 1, on this step, and the parent's model,
    # which carried the input's damage, misses it by that
    assert report["moved_cells"] > 10_000, report
    assert report["pre_fix_miss"] > _PRE_FIX_MISS, report
    # MALI's damage at round-off off the partition's boundaries; MALI's run departs from it within a
    # ring of one, where its ranks read a halo (the one-rank bank's row holds the model there)
    assert report["ours_vs_mali_off_boundary"] <= BAND, report
    assert report["ours_vs_mali_max"] > BAND, report
    # the controls go red
    assert report["nc_sign_trick_off_cells_over_1e-6"] > 100, report
    assert report["nc_finalize_at_start_cells_over_1e-6"] > 100, report
