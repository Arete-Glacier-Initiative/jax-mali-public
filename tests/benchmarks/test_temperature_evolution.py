"""Evolution gate.

Our vertical 'temperature' solver vs MALI's, record to record on the authored thermal fixture
(enthalpybenchA_1000m_temp100k_warm: velocity 'none', tracer advection 'none', so the vertical
column is the only active physics and the comparison isolates
`conservation/energy.vertical_temperature_solve` exactly).

What this covers: the implicit column scheme, the frozen->PMP basal-row switch (the trajectory
crosses it), the grounded basal energy budget (groundedBasalMassBal fires, compared as a series),
and the boundary rows.

What it does not: horizontal advection of temperature (composes with the per-layer transport step)
and the floating Dirichlet row (no floating ice here; unit-tested in
tests/unit/test_temperature.py).
"""

import json
import os
import types
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from composed_temperature_arms import (
    active_cells_and_depth_averages,
    advection_bundles_record,
    advection_column_and_forcing,
    assert_the_advection_is_load_bearing,
    assert_the_three_operations_are_live,
    assert_the_window_moves_the_temperature,
    composed_record_step,
    composed_temperature_after_the_sub_steps,
    consecutive_restart_pairs,
    hist_08_case,
    hist_08_reference_paths,
    restart_pair_and_malis_sub_steps,
    step_errors_record_by_record,
)

from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any

    from jaxmali.solver.fo.assembly import FOStatic


def _conftest() -> ModuleType:
    """`tests/conftest.py`, loaded by path.

    `tests/` is not a package and the repo root is not on `sys.path` under every sanctioned runner.

    Returns:
        The loaded module.
    """
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "conftest.py")
    spec = importlib.util.spec_from_file_location("_jaxmali_tests_conftest", path)
    mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    cast("Loader", cast("ModuleSpec", spec).loader).exec_module(mod)
    return mod


pytestmark = pytest.mark.benchmark


_BUNDLE = "enthalpybenchA_1000m_temp100k_warm"
_RUN_DIR = "landice/enthalpy_benchmark/A/phase1"
_EXPECTATIONS: "dict[str, Any]" = dict(
    dt_years=25.0,
    steps_per_record=200,  # records every 5 kyr
    # coverage (all asserted): the basal boundary must cross to the PMP
    # branch during the series, and the melt budget must fire — a trajectory
    # that stays frozen never exercises the switch this gate exists for.
    coverage_bed_reaches_pmp=True,
    coverage_melt_fires=True,
    rel_gate=1e-8,
    # Measured: worst |dT| 1.592e-12 K (rel 5.305e-14), basal 1.535e-12 K, melt rel 7.219e-14:
    # machine precision across the PMP switch and the melt onset.
    last_measured_rel=7.219e-14,
)


def test_vertical_temperature_solver_reproduces_mali_evolution(
    suite_bundle: Callable[[str], str],
) -> None:
    """Check the vertical temperature solve reproduces MALI's record-to-record evolution.

    On the frictionless thermal fixture the column is the only active physics: the temperature and
    the grounded basal melt are compared at every record, relative to their own scales.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    exp = _EXPECTATIONS
    rec = _the_bundles_record(suite_bundle)

    col = _the_column_and_the_constants(exp, rec)

    # Coverage first: the switch and the budget are exercised.
    _assert_the_coverage_and_the_frictionless_fixture(col, exp, rec)

    advance = _the_record_interval_advance(col, exp, rec)

    err = _the_errors_record_by_record(advance, col, rec)

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "m7g_temperature_evolution.npz"),
        t_err=np.asarray(err.t_err),
        tb_err=np.asarray(err.tb_err),
        melt_err=np.asarray(err.melt_err),
        ours_final=err.ours_t[-1],
        mali_final=rec.temp[-1],
    )

    # Relative to the trajectory's own temperature scale (K span) and melt scale.
    t_scale = np.abs(rec.temp - 273.15).max()
    rel_t = max(err.t_err) / t_scale
    rel_melt = max(err.melt_err) / max(np.abs(rec.gbmb).max(), 1e-300)
    print(
        f"\ntemperature evolution vs MALI, {col.n_records - 1} intervals x "
        f"{exp['steps_per_record']} steps: worst |dT| {max(err.t_err):.3e} K (rel {rel_t:.3e}), "
        f"basal {max(err.tb_err):.3e} K, melt rel {rel_melt:.3e}"
    )
    rel = max(rel_t, rel_melt)
    assert rel < exp["rel_gate"], (
        f"thermal evolution disagrees (rel {rel:.3e}, gate {exp['rel_gate']}) — attribute first"
    )
    if exp["last_measured_rel"] is not None:
        assert rel <= 10 * exp["last_measured_rel"]


def _the_errors_record_by_record(
    advance: Callable, col: types.SimpleNamespace, rec: types.SimpleNamespace
) -> types.SimpleNamespace:
    """Advance each record to the next and read its temperature, basal and melt errors.

    Args:
        advance: The record-interval advance.
        col: The column and constants.
        rec: The bundle's record.

    Returns:
        ``melt_err``, ``ours_t``, ``t_err``, ``tb_err``, by name.
    """
    t_err, tb_err, melt_err = [], [], []
    ours_t = []
    for k in range(col.n_records - 1):
        out = advance(
            jnp.asarray(rec.temp[k].T),  # file (C, L) -> solver (L, C)
            jnp.asarray(rec.tb[k]),
            jnp.asarray(rec.water[k]),
            jnp.asarray(rec.h[k]),
        )
        t_ours = np.asarray(out["temperature"]).T  # back to (C, L)
        ours_t.append(t_ours)
        t_err.append(np.abs(t_ours - rec.temp[k + 1]).max())
        tb_err.append(np.abs(np.asarray(out["basal_temperature"]) - rec.tb[k + 1]).max())
        melt_err.append(np.abs(np.asarray(out["grounded_basal_mass_bal"]) - rec.gbmb[k + 1]).max())
    return types.SimpleNamespace(melt_err=melt_err, ours_t=ours_t, t_err=t_err, tb_err=tb_err)


def _the_record_interval_advance(
    col: types.SimpleNamespace, exp: dict, rec: types.SimpleNamespace
) -> "Callable[..., Any]":
    """The jitted advance over one record interval on the frictionless fixture.

    Args:
        col: The column and constants.
        exp: The row's expectations.
        rec: The bundle's record.

    Returns:
        ``advance``.
    """
    from jaxmali.conservation.energy import vertical_temperature_solve

    zeros_l = jnp.zeros((col.n_levels, col.n_cells))
    zeros_c = jnp.zeros(col.n_cells)

    @jax.jit
    def advance(t0: jnp.ndarray, tb0: jnp.ndarray, w0: jnp.ndarray, h0: jnp.ndarray) -> dict:
        def body(_: int, state: tuple) -> tuple:
            t, tbb, w = state
            out = vertical_temperature_solve(
                temperature=t,
                thickness=h0,
                surface_air_temperature=jnp.asarray(rec.air_t),
                heat_dissipation=zeros_l,
                basal_heat_flux=jnp.asarray(rec.geo),
                basal_friction_flux=zeros_c,
                basal_temperature=tbb,
                basal_water_thickness=w,
                floating_mask=jnp.zeros(col.n_cells, dtype=bool),
                layer_center_sigma=jnp.asarray(col.sc),
                layer_interface_sigma=jnp.asarray(col.si),
                dt_seconds=col.dt_s,
                rho_ice=col.rho_i,
                rho_ocean=col.rho_o,
                thermal_thickness=0.0,  # the fixture's config_thermal_thickness
            )
            return (out["temperature"], out["basal_temperature"], out["basal_water_thickness"])

        t, tbb, w = jax.lax.fori_loop(0, exp["steps_per_record"] - 1, body, (t0, tb0, w0))
        # Final step separately so the last gbmb (what MALI records) is kept.
        out = vertical_temperature_solve(
            temperature=t,
            thickness=h0,
            surface_air_temperature=jnp.asarray(rec.air_t),
            heat_dissipation=zeros_l,
            basal_heat_flux=jnp.asarray(rec.geo),
            basal_friction_flux=zeros_c,
            basal_temperature=tbb,
            basal_water_thickness=w,
            floating_mask=jnp.zeros(col.n_cells, dtype=bool),
            layer_center_sigma=jnp.asarray(col.sc),
            layer_interface_sigma=jnp.asarray(col.si),
            dt_seconds=col.dt_s,
            rho_ice=col.rho_i,
            rho_ocean=col.rho_o,
            thermal_thickness=0.0,
        )
        return out

    return advance


def _assert_the_coverage_and_the_frictionless_fixture(
    col: types.SimpleNamespace, exp: dict, rec: types.SimpleNamespace
) -> None:
    """Assert the PMP switch and the melt fire, and the fixture runs no velocity solver.

    Args:
        col: The column and constants.
        exp: The row's expectations.
        rec: The bundle's record.
    """
    if exp["coverage_bed_reaches_pmp"]:
        assert (rec.tb[3:] >= col.pmp_bed - 1e-6).any(), (
            "bed never reaches PMP — the boundary-row switch is unexercised; "
            "re-author with a warmer surface"
        )
        assert (rec.tb[1:3] < col.pmp_bed - 1.0).all(), "trajectory never in the frozen branch"
    if exp["coverage_melt_fires"]:
        assert (rec.gbmb < -1e-15).any(), "groundedBasalMassBal never fires"

    # The frictional half is identically zero here, and this row refuses to be its gate. The basal
    # energy budget MALI forms is `basalFrictionFlux + basalHeatFlux + basalConductiveFlux`
    # (mpas_li_thermal.F:2827) and this bundle runs `config_velocity_solver = 'none'`, so
    # `li_basal_friction` computes `betaSolve * basalSpeed**2` on a zero velocity field and the
    # first of the three terms is exactly 0: `basal_friction_flux=zeros_c` below is not a
    # simplification, it is the fixture. A row that passes here therefore says nothing about the
    # frictional term.
    #
    # Asserted, not commented, because the danger is someone later pointing this row at a fixture
    # that does slide and inheriting a coverage claim it never made. If the fixture gains a velocity
    # solver this assert fires and the row must either wire the friction in or be re-scoped
    # deliberately.
    #
    # Who does gate it: `test_vs_mali.py::test_grounded_bmb_flux_reproduces_global_stats`
    # (production, per record and per cell, binned by ICE SPEED) and
    # `test_composable_step.py::test_the_drained_internal_melt_is_booked_the_way_MALI_books_it`
    # (which asserts the frictional term is live on its fixture by re-solving with friction removed
    # and requiring the melt to move).
    with open(os.path.join(rec.run, "namelist.landice")) as fh:
        _nml = fh.read()
    assert "config_velocity_solver = 'none'" in _nml, (
        "this bundle now runs a velocity solver, so `basalFrictionFlux` is no longer "
        "identically zero — but this row still passes `basal_friction_flux=zeros_c` "
        "and would silently compare a DIFFERENT basal energy budget than MALI's. "
        "Wire the friction in, or re-scope the row deliberately"
    )

    # And the second blindness, named the same way: with no velocity there is no
    # strain heating (`heat_dissipation=zeros_l`), so the internal PMP capping
    # that produces `drainedInternalMeltRate` is driven by conduction alone here.
    # The booking of that term — MALI subtracts it from `basalMassBal` in
    # kg m^-2 s^-1 and divides the sum by rho_ice (mpas_li_advection.F:596, :1064)
    # — is not exercised by this row at all: it compares `groundedBasalMassBal`,
    # which is the term before the drained melt is folded in.
    assert "groundedBasalMassBal" in rec.ds_vars_checked, (
        "the compared field is the PRE-drained one"
    )


def _the_column_and_the_constants(exp: dict, rec: types.SimpleNamespace) -> types.SimpleNamespace:
    """The sigma column, the record shape, the step and the bed's PMP.

    Args:
        exp: The row's expectations.
        rec: The bundle's record.

    Returns:
        ``dt_s``, ``n_cells``, ``n_levels``, ``n_records``, ``pmp_bed``, ``rho_i``, ``rho_o``,
        ``sc``, ``si``, by name.
    """
    si = np.concatenate([[0.0], np.cumsum(rec.fractions)])
    sc = 0.5 * (si[:-1] + si[1:])
    n_records, n_cells, n_levels = rec.temp.shape
    dt_s = exp["dt_years"] * 31536000.0  # noleap year, premise-pinned
    rho_i, rho_o = 910.0, 1028.0
    pmp_bed = 273.15 - 7.9e-8 * rho_i * 9.80616 * rec.h[0, 0]
    return types.SimpleNamespace(
        dt_s=dt_s,
        n_cells=n_cells,
        n_levels=n_levels,
        n_records=n_records,
        pmp_bed=pmp_bed,
        rho_i=rho_i,
        rho_o=rho_o,
        sc=sc,
        si=si,
    )


def _the_bundles_record(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    """The bundle's run directory, its grid forcing and its output record.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``air_t``, ``ds_vars_checked``, ``fractions``, ``gbmb``, ``geo``, ``h``, ``run``, ``tb``,
        ``temp``, ``water``, by name.
    """
    run = os.path.join(suite_bundle(_BUNDLE), *_RUN_DIR.split("/"))
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        fractions = g["layerThicknessFractions"].values.squeeze().astype(np.float64)
        air_t = g["surfaceAirTemperature"].values.squeeze().astype(np.float64)
        geo = g["basalHeatFlux"].values.squeeze().astype(np.float64)
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        temp = ds["temperature"].values.astype(np.float64)  # (T, C, L)
        tb = ds["basalTemperature"].values.astype(np.float64)
        water = ds["basalWaterThickness"].values.astype(np.float64)
        h = ds["thickness"].values.astype(np.float64)
        gbmb = ds["groundedBasalMassBal"].values.astype(np.float64)
        ds_vars_checked = "groundedBasalMassBal"
    return types.SimpleNamespace(
        air_t=air_t,
        ds_vars_checked=ds_vars_checked,
        fractions=fractions,
        gbmb=gbmb,
        geo=geo,
        h=h,
        run=run,
        tb=tb,
        temp=temp,
        water=water,
    )


# ---- g2: the composed prognostic-T step, MALI-velocity-driven ---------------

_ADV_EXPECTATIONS: "dict[str, Any]" = dict(
    # What this covers: the full composed step — vertical thermal solve, then
    # per-layer upwind advection of thickness and temperature, layered
    # SMB application (accumulation blend + top-down ablation), sigma remap —
    # in MALI's own order (thermal before advection, fe_rk.F:291 vs :1193;
    # mali_source_notes had it reversed until this gate). Driven by MALI's
    # recorded per-step velocities: the advection operator on an SIA case,
    # not the operator inside our coupled system and not the rheology
    # feedback (the g4 coupled gate owns those).
    coverage_dT_margin_k=5.0,  # T must actually evolve over the window
    # fixture-relevance: with advection disabled the same comparison must
    # FAIL by a wide margin — measured 18.6 K worst-cell at step 1 — so the
    # operator is load-bearing here, not decorative.
    coverage_no_advection_fails_k=1.0,
    rel_gate=1e-8,
    # Measured: worst |dH| 6.821e-13 m, |dT| 7.390e-13 K, |dTb| 1.705e-13 K over all 200 intervals;
    # advection-off control 273 K.
    last_measured=(6.821e-13, 7.390e-13, 1.705e-13),
)


def test_composed_thermal_advection_step_reproduces_mali(
    suite_bundle: Callable[[str], str],
) -> None:
    """Check the composed prognostic temperature step reproduces MALI's records.

    The thermal solve, the per-layer advection, the layered SMB and the remap, in MALI's order and
    driven by MALI's own velocities; the same step without advection must miss.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    exp = _ADV_EXPECTATIONS
    rec = advection_bundles_record(suite_bundle)

    col = advection_column_and_forcing(rec)

    # Coverage first.
    assert_the_window_moves_the_temperature(exp, rec)

    step = composed_record_step(col, rec)

    # Fixture-relevance: the gate must be able to fail on the operator.
    no_adv_err = assert_the_advection_is_load_bearing(exp, rec, step)

    err = step_errors_record_by_record(col, rec, step)

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "thermal_advection_machinery.npz"),
        dh=np.asarray(err.dh_err),
        dt=np.asarray(err.dt_err),
        dtb=np.asarray(err.dtb_err),
        no_advection_err=no_adv_err,
    )
    t_scale = float(np.abs(rec.temp - 273.15).max())
    rel = max(max(err.dt_err) / t_scale, max(err.dh_err) / float(rec.thick.max()))
    print(
        f"\ncomposed thermal+advection step vs MALI, {col.n_records - 1} one-step intervals: "
        f"worst |dH| {max(err.dh_err):.3e} m, |dT| {max(err.dt_err):.3e} K, "
        f"|dTb| {max(err.dtb_err):.3e} K (advection-off control {no_adv_err:.1f} K)"
    )
    assert rel < exp["rel_gate"], (
        f"composed step disagrees (rel {rel:.3e}, gate {exp['rel_gate']}) — attribute first"
    )
    if exp["last_measured"] is not None:
        ref_dh, ref_dt, ref_dtb = exp["last_measured"]
        assert max(err.dh_err) <= 10 * ref_dh and max(err.dt_err) <= 10 * ref_dt


# ---------------------------------------------------------------------------
# the vertex -> cell map, computed from the mesh
# ---------------------------------------------------------------------------
_WACH_BUNDLE = "mismipplus_8000m_coupledtherm10y_gl"
_WACH_RUN_DIR = "landice/mismipplus/spin_up/8000m/run_model"
_WACH_TOL = 1.0e-13  # measured 8.33e-17; the tolerance is an fp-class floor, not a fit


def test_wachspress_weights_match_malis_own_array(suite_bundle: Callable[[str], str]) -> None:
    """Fidelity arm for ``mesh.operators.wachspress_cell_weights``.

    Our weights, computed from ``(xCell, yCell, xVertex, yVertex, verticesOnCell, nEdgesOnCell)``
    alone, against MALI's ``wachspressWeightVertex``, the array MALI itself computes at init
    (``li_setup_wachspress_vertex_to_cell_weights``, ``mpas_li_setup.F:406-417``) and writes to this
    bundle's output.

    Why this matters. MALI's thermal equation consumes cell-centered dissipation while the velocity
    solver produces it per MPAS vertex, so this map is part of MALI's model. The owned solver
    computes it, which is what makes FO's heating a function of (mesh, state) alone.

    **This arm is the weak one, and saying so is the point.** This mesh is a uniform hex grid: every
    cell's weights are identical and exactly 1/6 (asserted below, so the claim is measured rather
    than assumed). A ``1/k`` stub therefore passes here to machine precision, and the only reason
    this row is not vacuous is that the discriminating arm lives elsewhere:
    ``test_wachspress_weights_reproduce_linear_fields_on_an_irregular_ring`` in
    ``tests/unit/test_mesh_operators.py`` checks linear reproduction on an irregular ring with a
    ``1/k`` control that fires at 5.1e-01.

    A fidelity comparison on a symmetric fixture is blind to an error that is uniform there: an
    area-product mask that compares the vertex index against itself collapses the weights to
    ``areaB`` alone, agrees with MALI on this mesh to 5.5e-15, and reads 4.74e-01 on the irregular
    ring.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import netCDF4

    from jaxmali.mesh.operators import wachspress_cell_weights

    run = os.path.join(suite_bundle(_WACH_BUNDLE), *_WACH_RUN_DIR.split("/"))
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as d:
        assert "wachspressWeightVertex" in d.variables, (
            "this bundle does not bank wachspressWeightVertex, so there is no MALI-side "
            "reference here and the row cannot compare anything"
        )
        ref = np.asarray(d["wachspressWeightVertex"][:])
        voc = np.asarray(d["verticesOnCell"][:]).astype(np.int64) - 1
        neoc = np.asarray(d["nEdgesOnCell"][:]).astype(np.int64)
        xc, yc = np.asarray(d["xCell"][:]), np.asarray(d["yCell"][:])
        xv, yv = np.asarray(d["xVertex"][:]), np.asarray(d["yVertex"][:])

    _verts, w, valid = wachspress_cell_weights(xc, yc, xv, yv, voc, neoc)
    worst = float(np.abs(w - ref).max())
    n_distinct = len(np.unique(np.round(w, 12), axis=0))
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"wachspress_vs_mali_{_WACH_BUNDLE}.npz"),
        ours=w,
        mali=ref,
        valid=valid,
        worst=np.array([worst]),
        n_distinct=np.array([n_distinct]),
    )
    print(
        f"\nwachspress vs MALI [{_WACH_BUNDLE}]: worst |ours-mali| {worst:.3e} over "
        f"{ref.shape[0]} cells x {ref.shape[1]} slots; {n_distinct} distinct weight row(s)"
    )
    # The coverage claim, asserted: this fixture is symmetric, so record what it can and cannot see
    # rather than explaining it in prose.
    assert n_distinct == 1 and np.allclose(w[valid], 1.0 / 6.0, atol=1e-14), (
        f"this mesh is no longer uniform ({n_distinct} distinct rows) — if that is real it is "
        "GOOD NEWS and this arm has become discriminating, but the docstring's account of why "
        "the irregular-ring arm is needed is then wrong and must be rewritten, not left"
    )
    assert worst <= _WACH_TOL, (
        f"our Wachspress weights differ from MALI's own by {worst:.3e} (> {_WACH_TOL:.0e}) on a "
        "UNIFORM mesh where both should be exactly 1/6 — a disagreement here is a defect in the "
        "ring traversal or the signed-area convention, not a tolerance question"
    )


@pytest.mark.parametrize(
    "bundle,run_dir",
    [("dome_variable_resolution_fo", None), ("assemblytruth_humboldt3km", None)],
)
def test_wachspress_reproduces_linears_on_real_ragged_meshes(
    suite_bundle: Callable[[str], str], bundle: str, run_dir: str | None
) -> None:
    """The third arm, and it covers what neither of the other two can.

    The unit row proves the algorithm on a hand-built ring; the MALI row proves the fidelity on a
    uniform hex mesh where every cell is identical. Neither exercises **the wiring on a real ragged
    mesh** — ``fo_static`` reading ``verticesOnCell``/``nEdgesOnCell`` with a ring length that
    varies per cell, where an off-by-one in the cyclic wrap or the out-of-ring mask shows up on some
    cells and not others.

    Why these TWO FIXTURES, measured not assumed: their ring lengths are genuinely ragged —
    ``dome_variable_resolution_fo`` has k ∈ {4: 1, 5: 62, 6: 411, 7: 52} and
    ``assemblytruth_humboldt3km`` k ∈ {5: 145, 6: 1808, 7: 143, 8: 1} — and **every single cell has
    a distinct weight row** (526/526 and 2097/2097). Contrast the uniform hex bundle: 1 distinct row
    over 1105 cells. The ``k = 4`` and ``k = 8`` cells are single instances, which is exactly the
    kind of one-cell edge case a uniform fixture cannot contain.

    The oracle is again linear reproduction, which needs no reference data — so this arm is
    available on any staged bundle and does not depend on MALI having written its mesh arrays out.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
        run_dir: The run directory within the bundle, or None.
    """
    hits, st = _the_first_staged_grid(bundle, suite_bundle)

    geo = _the_wachspress_weights_and_geometry(hits, st)

    worst = _the_worst_linear_reproduction(geo)
    # Scale-aware: coordinates are metres and can be O(1e6), so an absolute
    # tolerance would be meaningless — normalise by the field's own magnitude.
    span = float(max(np.abs(geo.xc).max(), np.abs(geo.yc).max(), 1.0))

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"wachspress_ragged_{bundle}.npz"),
        weights=geo.w,
        n_edges_on_cell=geo.neoc,
        worst_linear=np.array([worst]),
        span=np.array([span]),
        n_distinct=np.array([geo.n_distinct]),
    )
    print(
        f"\nwachspress ragged [{bundle}]: k {geo.k_hist}; {geo.n_distinct}/{geo.w.shape[0]} "
        f"distinct rows; "
        f"linear reproduction worst {worst:.3e} on a span of {span:.3e} "
        f"(relative {worst / span:.3e})"
    )
    # Coverage, asserted: ragged and varying, or this arm adds nothing over the
    # uniform one it exists to complement.
    assert len(geo.k_hist) >= 3, (
        f"{bundle}'s ring lengths are {geo.k_hist} — fewer than three distinct k, so the ragged "
        "masking this arm exists to exercise is barely exercised"
    )
    assert geo.n_distinct > 0.5 * geo.w.shape[0], (
        f"only {geo.n_distinct} distinct weight rows over {geo.w.shape[0]} cells — this mesh is "
        f"more "
        "symmetric than expected and the arm is drifting toward the uniform case"
    )
    assert np.allclose(geo.w.sum(axis=1), 1.0, atol=1e-12), "not a partition of unity"
    assert np.all(geo.w[~geo.valid] == 0.0), "weight leaked outside a cell's own ring"
    assert worst / span <= 1.0e-12, (
        f"Wachspress weights do not reproduce affine fields on {bundle} (worst {worst:.3e} on "
        f"a span of {span:.3e}) — the algorithm is right on a hand-built ring, so this is the "
        "WIRING: the cyclic wrap or the out-of-ring mask is off on some ring length"
    )


def _the_worst_linear_reproduction(geo: types.SimpleNamespace) -> float:
    """The worst error of six random linears reproduced from the vertices.

    Args:
        geo: The weights and geometry.

    Returns:
        ``worst``.
    """
    rng = np.random.default_rng(2026)
    worst = 0.0
    for _ in range(6):
        a, b, c = rng.standard_normal(3)
        got = np.where(
            geo.valid, geo.w * (a + b * geo.xv[geo.verts] + c * geo.yv[geo.verts]), 0.0
        ).sum(axis=1)
        worst = max(worst, float(np.abs(got - (a + b * geo.xc + c * geo.yc)).max()))
    return worst


def _the_wachspress_weights_and_geometry(hits: list[str], st: "FOStatic") -> types.SimpleNamespace:
    """The grid's Wachspress weights, ring lengths and cell and vertex coordinates.

    Args:
        hits: The staged grid directories.
        st: The grid's static FO data.

    Returns:
        ``k_hist``, ``n_distinct``, ``neoc``, ``valid``, ``verts``, ``w``, ``xc``, ``xv``, ``yc``,
        ``yv``, by name.
    """
    import netCDF4

    with netCDF4.Dataset(os.path.join(hits[0], "landice_grid.nc")) as g:
        neoc = np.asarray(g["nEdgesOnCell"][:]).astype(np.int64)
        xv = np.asarray(g["xVertex"][:]).astype(np.float64)
        yv = np.asarray(g["yVertex"][:]).astype(np.float64)
        xc = np.asarray(g["xCell"][:]).astype(np.float64)
        yc = np.asarray(g["yCell"][:]).astype(np.float64)

    verts, w = st.wach_vertices, st.wach_weights
    assert verts is not None and w is not None
    valid = np.arange(w.shape[1])[None, :] < neoc[:, None]
    k_hist = {int(k): int((neoc == k).sum()) for k in np.unique(neoc)}
    n_distinct = len(np.unique(np.round(w, 10), axis=0))
    return types.SimpleNamespace(
        k_hist=k_hist,
        n_distinct=n_distinct,
        neoc=neoc,
        valid=valid,
        verts=verts,
        w=w,
        xc=xc,
        xv=xv,
        yc=yc,
        yv=yv,
    )


def _the_first_staged_grid(bundle: str, suite_bundle: Callable[[str], str]) -> tuple:
    """The bundle's first staged grid and namelist pair, and its static FO data.

    Args:
        bundle: The bundle's name.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``(hits, st)``.
    """
    import glob

    from jaxmali.solver.fo.assembly import fo_static

    root = suite_bundle(bundle)
    cands = [root] + sorted(glob.glob(os.path.join(root, "landice", "*", "*", "*", "*")))
    hits = [
        c
        for c in cands
        if os.path.exists(os.path.join(c, "landice_grid.nc"))
        and os.path.exists(os.path.join(c, "namelist.landice"))
    ]
    assert hits, f"{bundle} has no (landice_grid.nc, namelist.landice) pair to read"
    st = fo_static(hits[0])
    return hits, st


#: The BAND, derived. The vertical column SOLVE alone reproduces MALI's own evolution at 7.219e-14
#: relative on the enthalpy fixture (`_EXPECTATIONS["last_measured_rel"]`), but on a fixture with
#: `config_velocity_solver = 'none'` and no advection, where three of MALI's four tracer operations
#: are identically inert. This row runs the composed step on the production case's own geometry, so
#: it carries what that one legitimately cannot:
#:
#: * Advection at MALI's own layer velocities, held at the year-boundary value across MALI's two
#:   sub-steps (MALI re-solves each; we cannot without a velocity solve, and this row is 0 solves by
#:   design);
#: * the basal-water coupling, which feeds the freeze-on limiter and is carried forward by MALI
#:   across steps we do not reproduce individually.
#:
#: So the band is not 7.2e-14, and saying so is the point. It is set from what the fixed code
#: achieves with a stated multiple, and ratcheted down when the sub-step velocities become
#: available. Absolute K on the depth-averaged column, because the defect this row exists for is a
#: systematic offset (+0.004 K/yr, dead linear) and a relative norm on a ~250 K field would hide it
#: five orders down.
#:
#: Measured through this row, both arms, so the band separates them rather than inheriting a
#: differently-measured number (the free-running +0.00399 K/yr is a 15-year trajectory against
#: MALI's restart, which accumulates and carries velocity feedback; this is one year from MALI's own
#: state at MALI's own velocity: both real, and not the same quantity):
#:
#:   | layers         | severed       | fixed      |
#:   |----------------|---------------|------------|
#:   | upper (1-4)    | **+3.22e-03** | -9.25e-04  |
#:   | basal (5)      | -1.667e-02    | -1.816e-02 |
#:   | depth-averaged | +1.665e-03    | -2.273e-03 |
#:
#: The verdict is on the upper column, not the depth average. The depth average is dominated by a
#: basal term present in both arms that the fix does not touch, so banding it would either admit the
#: defect or fail on something else. The upper column is where MALI's new-ice mixing lands and where
#: the two arms separate by 6x.
_RESTART_UPPER_BAND_K = 2.0e-3

#: The basal residual is characterized, not cleared: an open item. ~-1.7e-2 K/yr in the bottom
#: layer, an order of magnitude above every other layer, present in both arms and essentially
#: unmoved by the fix (-1.67e-02 -> -1.82e-02): a second, independent term with a different
#: signature (bed-concentrated, not upper-interior). Banded as a ratchet so it cannot grow silently
#: while it waits.
_RESTART_BASAL_BAND_K = 2.5e-2
_RESTART_DT_BAND_K = 1.0e-2


def test_the_composed_temperature_step_reproduces_malis_own_restart() -> None:
    """The composed thermal step from MALI's own state, at 0 velocity solves.

    It runs at the production case's own scale.

    MALI's restart files carry the full prognostic state: ``temperature`` (98,341 x 5),
    ``waterFrac``, ``basalWaterThickness``, ``thickness`` and ``normalVelocity``. So the composed
    thermal step can be driven from MALI's own year-N state, with MALI's own layer velocities
    supplied, and landed on MALI's own year-N+1 state: per cell, per layer, with no momentum solve
    anywhere.

    **Why the column row cannot do this.**
    ``test_vertical_temperature_solver_reproduces_mali_evolution`` gates the same physical quantity
    at **7.2e-14**, on ``enthalpybenchA_1000m_temp100k_warm``, whose namelist sets
    ``config_velocity_solver = 'none'`` and advects nothing. Three of MALI's four tracer operations
    (``mpas_li_advection.F``: tracer_setup :1114, advection :560, **apply_mass_balance :617**,
    vertical_remap :698) are identically inert there, so a green verdict says nothing about them.

    **The target.** Without apply_mass_balance, ours minus MALI's, depth-averaged over thermally
    active grounded cells, grows dead-linear at **+0.004 K/yr** (**+0.00399 / +0.00802 /
    +0.01200 K** at years 1/2/3), whose predicted size from MALI's own SMB and air temperature is
    **-0.00394 K/yr** (1.3 % agreement). This row asserts the per-year increment, which is where a
    per-step omission shows up undiluted.
    """
    import netCDF4

    # Loaded by PATH, not `from tests.conftest import`: that spelling needs the REPO ROOT on
    # `sys.path`, which `python -m pytest` supplies from the cwd and the `pytest` entry point
    # (`uv run pytest`) does not.
    assert_physics_live = _conftest().assert_physics_live

    paths = hist_08_reference_paths()

    case = hist_08_case(paths)

    def _read(path: str) -> dict:
        with netCDF4.Dataset(path) as ds:
            return dict(
                T=np.asarray(ds["temperature"][0]).astype(np.float64).T,  # (L, C)
                H=np.asarray(ds["thickness"][0]).astype(np.float64),
                bT=np.asarray(ds["basalTemperature"][0]).astype(np.float64),
                bW=np.asarray(ds["basalWaterThickness"][0]).astype(np.float64),
                nv=np.asarray(ds["normalVelocity"][0]).astype(np.float64),
                # The restart carries `xtime`, not `daysSinceStart` — the day comes
                # from the stamped filename (`rst.YYYY-01-01.nc`) against the run's
                # 2000-01-01 origin, on MALI's own noleap calendar.
                day=(int(os.path.basename(path)[4:8]) - 2000) * 365.0,
            )

    rows: list[dict[str, Any]] = []

    # Consecutive years only: the row asserts a per-year increment, and the reference directory also
    # holds MALI's 2008 and 2009 restarts, so a bare zip would pair 2003 with 2008 and read a
    # five-year drift as one year's. A gap other than one year is skipped by name, never silently
    # stepped.
    pairs = consecutive_restart_pairs(paths)
    for a_path, b_path in pairs:
        pr = restart_pair_and_malis_sub_steps(_read, a_path, b_path, case)
        if not pr.sub:
            continue
        T_ours = composed_temperature_after_the_sub_steps(case, pr)

        # Thermally active grounded cells: MALI zeroes inactive columns outright,
        # so comparing them would compare two sentinels.
        avg = active_cells_and_depth_averages(T_ours, case, pr)
        rows.append(
            dict(
                year=f"{os.path.basename(a_path)[4:8]}->{os.path.basename(b_path)[4:8]}",
                n_active=int(avg.act.sum()),
                sub_steps=len(pr.sub),
                # The offset: ours against MALI's own next state.
                d_mean=float((avg.davg_ours - avg.davg_mali_b)[avg.act].mean()),
                d_rms=float(np.sqrt(((avg.davg_ours - avg.davg_mali_b)[avg.act] ** 2).mean())),
                # The increment, which is where a per-step omission shows undiluted.
                drift=float(
                    ((avg.davg_ours - avg.davg_mali_a) - (avg.davg_mali_b - avg.davg_mali_a))[
                        avg.act
                    ].mean()
                ),
                # The upper column — where MALI's new-ice mixing lands — kept
                # separate from the basal layer, which carries an independent term.
                drift_upper=float(
                    (
                        ((T_ours - pr.B["T"])[:-1] * case.frac[:-1, None]).sum(0)
                        / case.frac[:-1].sum()
                    )[avg.act].mean()
                ),
                drift_basal=float((T_ours - pr.B["T"])[-1][avg.act].mean()),
                per_layer=[float(v) for v in (T_ours - pr.B["T"])[:, avg.act].mean(1)],
            )
        )

    _bank_the_restart_rows(rows)

    assert len(rows) >= 2, f"only {len(rows)} restart pairs — the row is near-vacuous"
    for r in rows:
        print(
            f"\n{r['year']}: {r['n_active']} active grounded, {r['sub_steps']} MALI sub-steps"
            f" | depth-avg ours-MALI mean {r['d_mean']:+.6e} K rms {r['d_rms']:.6e}"
            f" | UPPER {r['drift_upper']:+.6e} BASAL {r['drift_basal']:+.6e} K/yr"
            f" | per layer " + " ".join(f"{v:+.4e}" for v in r["per_layer"])
        )

    # ========================= coverage, asserted first ========================
    # The three operations the existing 7.2e-14 row cannot exercise must be LIVE
    # here, or this row is the sixth instrument that cannot fail on its target.
    assert_the_three_operations_are_live(_read, assert_physics_live, case, paths)

    # ============================ the verdicts ===============================
    for r in rows:
        # (1) the upper column — the verdict, and the one that separates the arms.
        assert abs(r["drift_upper"]) <= _RESTART_UPPER_BAND_K, (
            f"{r['year']}: the composed temperature step drifts {r['drift_upper']:+.6e} K "
            f"in the UPPER column against MALI's own year, above the "
            f"{_RESTART_UPPER_BAND_K:.1e} K band. That is where MALI's new-ice mixing "
            "lands (surfaceTracers = min(surfaceAirTemperature, 0 degC) into the top "
            "layer, mpas_li_advection.F:991-998), and severing it reads +3.22e-03 here — "
            "so this band separates the two arms by 3.5x"
        )
        # (2) the basal residual — characterized, ratcheted, not cleared.
        assert abs(r["drift_basal"]) <= _RESTART_BASAL_BAND_K, (
            f"{r['year']}: the BASAL layer drifts {r['drift_basal']:+.6e} K against "
            f"MALI's own year, above the {_RESTART_BASAL_BAND_K:.1e} K ratchet. This "
            "term is INDEPENDENT of the fix (it reads -1.67e-02 severed and "
            "-1.82e-02 fixed) and is the block's named open item — a ratchet so it "
            "cannot grow silently, not a clearance"
        )
        assert abs(r["d_mean"]) <= _RESTART_DT_BAND_K, (
            f"{r['year']}: depth-averaged mean offset {r['d_mean']:+.6e} K against "
            f"MALI's own restart, above the {_RESTART_DT_BAND_K:.1e} K band"
        )


def _bank_the_restart_rows(rows: list[dict]) -> None:
    """Bank the restart pairs' rows and the band.

    Args:
        rows: The restart pairs' rows.
    """
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "hist_restart_temperature_gate.json"), "w") as fh:
        json.dump({"rows": rows, "band_K": _RESTART_DT_BAND_K}, fh, indent=1)
