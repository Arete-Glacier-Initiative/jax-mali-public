"""The vs-MALI checks of the thermal step at MALI's events.

A sliver column's temperature at the event instant, and the film's exhaustion in MALI's arithmetic.
"""

import json
import os
import types
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
from vs_mali_common import REFERENCE_DIR

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
from jaxmali.parameterizations import extent
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax


def check_sliver() -> None:
    """Holds our thermal step to MALI's at its sliver columns and attributes the steps."""
    paths = _sliver_paths()
    case = _sliver_case(paths)
    arr = _sliver_arrays(paths, case)
    step = _sliver_state(arr, case, paths)

    t_new, t_old = _sliver_orders(case, step)

    cmp = _sliver_compare(arr, t_new, t_old)

    # Attribution on the 15-year stream: injection steps (banked free run vs
    # MALI per step) against the steps that begin with a freshly formed sliver.
    # Which steps begin with a sliver is MALI's stream alone; the free run only
    # decides which steps inject.
    att = _sliver_attribution(paths)
    _sliver_report(arr, cmp, paths, att)
    # (1) coverage
    _sliver_verdict(cmp, att, paths)


def _sliver_verdict(
    cmp: types.SimpleNamespace, att: types.SimpleNamespace, paths: types.SimpleNamespace
) -> None:
    assert cmp.sliver_cells.size >= 1, (
        "MALI's record carries no sliver column — the order is inert here"
    )
    assert cmp.d_old[cmp.sliver_cells].max() > 0.3, (
        f"the old order misses MALI by only {cmp.d_old[cmp.sliver_cells].max():.3f} K at the "
        "slivers — "
        "the negative control does not fire, so this row cannot see the defect it pins"
    )
    # (2) the verdict
    assert cmp.d_new.max() <= 1.0e-3, (
        f"our thermal step differs from MALI's own at 3196.78 d by {cmp.d_new.max():.4f} K at cell "
        f"{int(np.argmax(cmp.d_new))} (MALI's mass-balance order, mpas_li_advection.F:984-1070)"
    )
    # (3) attribution, on the artifact and no transcription: the two largest per-step changes of the
    # difference field (the 2008 and 2014 events, 64x and 81x the median step change) and the first
    # step at which the free run leaves the 1e-5 m class (the 2001 event) each begin with a sliver.
    # The sliver steps that did not top the table (2009's, and its continuation into the 2010
    # mid-year step) are printed above, not filtered. Provenance: the selection reads the run that
    # carried the old order, and a re-bank that moves the name must not move the input silently.
    assert att.prefix_commit == "7b773cb", (
        f"the attribution's free run is {paths.traj_prefix} at commit {att.prefix_commit} — the "
        "claim is about the 7b773cb run, which carried the old mass-balance order"
    )
    # Coverage: a selection exists and every selected step begins with a sliver —
    # a step the mechanism does not touch makes the attribution vacuous.
    assert len(att.selected) >= 2 and att.first is not None, (
        f"the census selects {att.selected} — nothing leaves the 1e-5 m class, so the "
        "attribution has no injection to attribute"
    )
    for k in att.selected:
        assert att.census[k]["slivers"], (
            f"step {k} (change {att.census[k]['step_change_m']:.3e} m) of the {att.prefix_commit} "
            "run "
            "begins with no sliver — the attribution's input does not carry the mechanism"
        )
    # The staged run at the same steps: the fix removed each injection.
    for k in att.selected:
        assert k in att.census_staged, f"the staged run has no step {k}"
        pre, post = att.census[k]["step_change_m"], att.census_staged[k]["step_change_m"]
        assert post < pre, (
            f"at the sliver step {k} the staged run changes by {post:.3e} m against the "
            f"old-order run's {pre:.3e} — the fix did not remove the injection there"
        )


def _sliver_report(
    arr: types.SimpleNamespace,
    cmp: types.SimpleNamespace,
    paths: types.SimpleNamespace,
    att: types.SimpleNamespace,
) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "thermal_sliver_event_instant.json"), "w") as fh:
        json.dump(
            dict(
                day_end=arr.day_end,
                dt_s=arr.dt_s,
                sliver_cells=[int(c) for c in cmp.sliver_cells],
                max_dT_new_K=float(cmp.d_new.max()),
                max_dT_old_K=float(cmp.d_old.max()),
                at_slivers_new_K=[float(cmp.d_new[c]) for c in cmp.sliver_cells],
                at_slivers_old_K=[float(cmp.d_old[c]) for c in cmp.sliver_cells],
                t_mali_at_slivers=[[float(x) for x in arr.t_mali[:, c]] for c in cmp.sliver_cells],
                attribution_run=dict(path=paths.traj_prefix, commit=att.prefix_commit),
                selected=att.selected,
                census=att.census,
                census_staged=att.census_staged,
            ),
            fh,
            indent=1,
        )
    print(
        f"\nSLIVER CELLS at {arr.day_end:.2f} d: {cmp.sliver_cells.tolist()} "
        f"(H {[round(float(arr.h_mali[c]), 3) for c in cmp.sliver_cells]} from "
        f"{[round(float(arr.h0[c]), 3) for c in cmp.sliver_cells]}); ours-MALI there: "
        f"MALI order {[f'{cmp.d_new[c]:.4f}' for c in cmp.sliver_cells]} K, old order "
        f"{[f'{cmp.d_old[c]:.4f}' for c in cmp.sliver_cells]} K; domain max |dT| "
        f"{cmp.d_new.max():.2e} K (old order {cmp.d_old.max():.2e} K)"
    )
    print(
        f"  attribution run {paths.traj_prefix} (commit {att.prefix_commit}); selected "
        f"{att.selected}"
    )
    for k, v in att.census.items():
        vs = att.census_staged.get(k)
        print(
            f"  step {k}: max|dH| {v['max_dH_m']:.3e} step change {v['step_change_m']:.3e} "
            f"slivers={v['slivers']}; staged run's change "
            + (f"{vs['step_change_m']:.3e}" if vs else "absent")
        )


def _sliver_attribution(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import netCDF4 as nc

    recs = {}
    for p in paths.fluxes:
        with nc.Dataset(p) as d:
            for i, day in enumerate(np.asarray(d["daysSinceStart"][:]).ravel()):
                recs[round(float(day), 3)] = (
                    np.asarray(d["thickness"][i], dtype=np.float64),
                    np.asarray(d["cellMask"][i]).astype(np.int64),
                )
    days = sorted(recs)

    def step_census(traj: str) -> dict:
        census: dict = {}
        with np.load(traj) as z:
            sh, st = z["step_thickness"], z["step_t_days"]
        ours = {round(float(t), 3): sh[k] for k, t in enumerate(st)}
        d_prev = None
        for k in range(1, len(days)):
            end, start = days[k], days[k - 1]
            if end not in ours:
                continue
            diff = ours[end] - recs[end][0]
            a = np.abs(diff)
            change = np.abs(diff - d_prev).max() if d_prev is not None else a.max()
            d_prev = diff
            h_end, m_start = recs[start]
            h_prev = recs[days[k - 2]][0] if k >= 2 else None
            thin = (h_end > 0.0) & (h_end < 2.0) & ((m_start & 128) != 0)
            formed = thin & (h_prev > 3.0 * h_end) if h_prev is not None else thin
            census[f"{start:.2f}->{end:.2f}"] = dict(
                max_dH_m=float(a.max()),
                step_change_m=float(change),
                slivers=[int(c) for c in np.flatnonzero(formed)],
            )
        return census

    with open(os.path.join(paths.prefix_dir, "jaxmali_arm_meta.txt")) as fh:
        prefix_commit = fh.readline().split()[1]
    census = step_census(paths.traj_prefix)
    census_staged = step_census(paths.traj_staged)
    keys = list(census)
    changes = np.asarray([census[k]["step_change_m"] for k in keys])
    top2 = [keys[i] for i in np.argsort(-changes)[:2]]
    first = next((k for k in keys if census[k]["max_dH_m"] > 5.0e-5), None)
    selected = list(dict.fromkeys(top2 + ([first] if first else [])))
    return types.SimpleNamespace(
        prefix_commit=prefix_commit,
        census=census,
        census_staged=census_staged,
        first=first,
        selected=selected,
    )


def _sliver_compare(
    arr: types.SimpleNamespace, t_new: np.ndarray, t_old: np.ndarray
) -> types.SimpleNamespace:
    iced = (arr.h_mali > 0.0) & (arr.h0 > 0.0)
    d_new = np.where(iced[None, :], np.abs(t_new - arr.t_mali), 0.0).max(axis=0)
    d_old = np.where(iced[None, :], np.abs(t_old - arr.t_mali), 0.0).max(axis=0)
    sliver = (
        iced & (arr.h_mali < 20.0) & ((arr.t_mali.max(axis=0) - arr.t_mali.min(axis=0)) < 1.0e-6)
    )
    sliver &= arr.h0 > 3.0 * arr.h_mali
    sliver_cells = np.flatnonzero(sliver)
    return types.SimpleNamespace(d_new=d_new, d_old=d_old, sliver_cells=sliver_cells)


def _sliver_orders(
    case: types.SimpleNamespace, step: types.SimpleNamespace
) -> tuple[np.ndarray, np.ndarray]:
    from jaxmali.conservation import energy as energy_mod
    from jaxmali.conservation.energy import temperature_process_from_config

    def run_step() -> np.ndarray:
        proc = temperature_process_from_config(
            case.mesh,
            case.cfg,
            thermal=step.thermal,
            smb_fn=step.smb_fn,
            shelf_bmb_fn=lambda t, s: step.shelf,
            bed_topography=case.bed,
        )
        return np.asarray(
            cast("Any", proc)(
                case.mesh, case.cfg, step.state0, None, step.dt_yr, cast("jax.Array", 0.0)
            ).T
        )

    def old_order(
        *args: "jax.Array | float", negative_layer_rule: str = "none"
    ) -> "tuple[jax.Array, jax.Array]":
        """The old sequence, the negative control, under the default layered rule only.

        Both ablations come before both accumulations, with the same guarded blend.

        Args:
            *args: `apply_mass_balance_layers`'s positional arguments: the layer thicknesses, the
                tracers, the surface and basal mass balances, their tracers and the step.
            negative_layer_rule: The layered rule, which the call passes; only the default is taken.

        Returns:
            The layer thicknesses and the tracers after the mass balance.
        """
        h_l, tr, sfc, bas, s_t, b_t, dt = cast("Any", args)
        assert negative_layer_rule == "none", negative_layer_rule
        sfc_acc, sfc_abl = jnp.maximum(sfc, 0.0) * dt, jnp.maximum(-sfc, 0.0) * dt
        bas_acc, bas_abl = jnp.maximum(bas, 0.0) * dt, jnp.maximum(-bas, 0.0) * dt

        def eat(x: "jax.Array", ablat: "jax.Array", from_top: bool) -> "jax.Array":
            col = x if from_top else x[::-1]
            new = jnp.clip(jnp.cumsum(col, axis=0) - ablat[None, :], 0.0, col)
            return new if from_top else new[::-1]

        def accrete(
            x: "jax.Array", trc: "jax.Array", k: int, acc: "jax.Array", t_in: "jax.Array"
        ) -> "tuple[jax.Array, jax.Array]":
            new = x[k] + acc
            if trc is None or t_in is None:
                return x.at[k].set(new), trc
            prod = x[k][None, :] * trc[:, k, :] + acc[None, :] * t_in
            t_k = jnp.where(
                acc[None, :] > 0.0, prod / jnp.maximum(new[None, :], 1e-300), trc[:, k, :]
            )
            return x.at[k].set(new), trc.at[:, k, :].set(t_k)

        x = eat(eat(h_l, sfc_abl, True), bas_abl, False)
        if tr is not None:
            tr = jnp.where(((x == 0.0) & (h_l > 0.0))[None, :, :], 0.0, tr)
        x, tr = accrete(x, tr, 0, sfc_acc, s_t)
        x, tr = accrete(x, tr, x.shape[0] - 1, bas_acc, b_t)
        return x, tr

    t_new = run_step()
    shipped = energy_mod.apply_mass_balance_layers
    try:
        energy_mod.apply_mass_balance_layers = cast("Any", old_order)
        t_old = run_step()
    finally:
        energy_mod.apply_mass_balance_layers = shipped
    return t_new, t_old


def _sliver_state(
    arr: types.SimpleNamespace, case: types.SimpleNamespace, paths: types.SimpleNamespace
) -> types.SimpleNamespace:
    from jaxmali.forcing.smb import smb_provider_from_file
    from jaxmali.parameterizations.extent import floating_cells

    u_lay = (0.5 * (arr.nv[:, :-1] + arr.nv[:, 1:]) * SECONDS_PER_YEAR).T  # (L, n_edges) m/yr
    shelf = jnp.asarray(
        arr.shelf_bmb / case.cfg.rho_ice * SECONDS_PER_YEAR
    )  # the law's own value, m/yr
    bed_j = jnp.asarray(case.bed)
    thermal = dict(
        layer_fractions=case.frac,
        layer_velocity_fn=lambda m, s, c, t: s.u_layer,
        heat_dissipation_fn=lambda m, s, c: s.heat_dissipation,
        basal_friction_flux_fn=lambda m, s, c: s.basal_friction_flux,
        floating_mask_fn=lambda m, s, c: floating_cells(
            s.H,
            bed_j,
            rho_ice=case.cfg.rho_ice,
            rho_ocean=case.cfg.rho_ocean,
            sea_level=case.cfg.sea_level,
        ),
        surface_air_temperature=case.tf["surface_air_temperature"],
        basal_heat_flux=case.tf["basal_heat_flux"],
    )
    smb_fn = smb_provider_from_file(paths.smb_path, rho_ice=case.cfg.rho_ice)
    state0 = ModelState(
        H=jnp.asarray(arr.h0),
        u_edge=jnp.asarray((case.frac[:, None] * u_lay).sum(axis=0)),
        T=jnp.asarray(arr.t0),
        u_layer=jnp.asarray(u_lay),
        heat_dissipation=jnp.asarray(arr.dissip),
        basal_friction_flux=jnp.asarray(arr.fric),
        basal_T=jnp.asarray(arr.basal_t),
        basal_water=jnp.asarray(arr.basal_w),
        thermal_bmb=jnp.zeros(case.mesh.n_cells) if case.cfg.thermal_calculate_bmb else None,
        thermal_bmb_undrained=jnp.zeros(case.mesh.n_cells)
        if case.cfg.thermal_calculate_bmb
        else None,
    )
    dt_yr = arr.dt_s / SECONDS_PER_YEAR
    return types.SimpleNamespace(
        shelf=shelf, thermal=thermal, smb_fn=smb_fn, state0=state0, dt_yr=dt_yr
    )


def _sliver_arrays(
    paths: types.SimpleNamespace, case: types.SimpleNamespace
) -> types.SimpleNamespace:
    import netCDF4 as nc

    with nc.Dataset(paths.rst_path) as rst, nc.Dataset(paths.full_path) as fs:
        h0 = np.asarray(rst["thickness"][0], dtype=np.float64)
        t0 = np.asarray(rst["temperature"][0], dtype=np.float64).T
        nv = np.asarray(rst["normalVelocity"][0], dtype=np.float64)[case.emap]
        dissip = np.asarray(rst["heatDissipation"][0], dtype=np.float64).T
        fric = np.asarray(rst["basalFrictionFlux"][0], dtype=np.float64)
        basal_t = np.asarray(rst["basalTemperature"][0], dtype=np.float64)
        basal_w = np.asarray(rst["basalWaterThickness"][0], dtype=np.float64)
        t_mali = np.asarray(fs["temperature"][0], dtype=np.float64).T
        h_mali = np.asarray(fs["thickness"][0], dtype=np.float64)
        shelf_bmb = np.asarray(fs["floatingBasalMassBal"][0], dtype=np.float64)
        dt_s = float(fs["deltat"][0])
        day_end = float(fs["daysSinceStart"][0])
    return types.SimpleNamespace(
        h0=h0,
        t0=t0,
        nv=nv,
        dissip=dissip,
        fric=fric,
        basal_t=basal_t,
        basal_w=basal_w,
        t_mali=t_mali,
        h_mali=h_mali,
        shelf_bmb=shelf_bmb,
        dt_s=dt_s,
        day_end=day_end,
    )


def _sliver_case(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    from jaxmali.conservation.energy import thermal_fields_from_grid
    from jaxmali.core.config import config_from_template
    from jaxmali.parameterizations.extent import bed_topography_from_grid

    cfg = config_from_template(paths.hist)
    mesh = load_mpas_mesh(paths.grid)
    emap = np.asarray(file_edge_map(paths.grid))
    bed = bed_topography_from_grid(paths.grid)
    # MALI's restarted run (`mali_r2008`, `config_do_restart = .true.`) reads the restart stream
    tf = thermal_fields_from_grid(paths.rst_input, do_restart=True)
    frac = np.asarray(tf["layer_fractions"], dtype=np.float64)
    return types.SimpleNamespace(cfg=cfg, mesh=mesh, emap=emap, bed=bed, tf=tf, frac=frac)


def _sliver_paths() -> types.SimpleNamespace:
    import glob

    hist = os.path.join(cast("str", REFERENCE_DIR), "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    rst_path = os.path.join(hist, "output", "rst.2008-01-01.nc")
    full_path = os.path.join(hist, "output", "mali_r2008", "output_fullstep_2008.nc")
    smb_path = os.path.join(
        hist, "processed_SMB_RACMO2.3p2_ANT27_smb_climatology_1995-2017_smbNeg_over_bareland.nc"
    )
    rst_input = os.path.join(hist, "output", "restart_2008_as_input.nc")
    # (3)'s two free runs: the one that carried the old order (the attribution's
    # input, identified by the commit its meta records) and the staged one.
    traj_staged = os.path.join(hist, "output", "jaxmali_hist_trajectory.npz")
    prefix_dir = os.path.join(hist, "output", "superseded_11250_20260912")
    traj_prefix = os.path.join(prefix_dir, "jaxmali_hist_trajectory.npz")
    fluxes = sorted(
        glob.glob(os.path.join(hist, "output", "mali_full", "output_flux_all_timesteps_*.nc"))
    )
    staged = (grid, rst_path, full_path, smb_path, rst_input, traj_staged, traj_prefix)
    if not all(os.path.exists(p) for p in staged) or not fluxes:
        pytest.skip(
            "hist_08 mali_r2008/ restart-run full-state stream, rst.2008-01-01.nc, "
            "restart_2008_as_input.nc, mali_full/ or the two 15-year trajectory banks "
            "not staged (large-instance gate)"
        )
    return types.SimpleNamespace(
        hist=hist,
        grid=grid,
        rst_path=rst_path,
        full_path=full_path,
        smb_path=smb_path,
        rst_input=rst_input,
        traj_staged=traj_staged,
        prefix_dir=prefix_dir,
        traj_prefix=traj_prefix,
        fluxes=fluxes,
    )


def check_film() -> None:
    """Holds the film's exhaustion to MALI's arithmetic, bitwise, at the event instant."""
    paths = _film_paths()
    arr = _film_arrays(paths)
    sol = _film_solver(arr)

    # ---- the verdict is taken at production'S entry ----------------------------
    # The function'S own boundary is where the guard happens to WORK. `vertical_temperature_solve`
    # carries its own `jax.jit`; at that boundary XLA emits a true `divide` and the film is MALI's,
    # and inlined into a larger traced program it does not (an outer jit, a `lax.scan` and
    # `jit(lax.scan)` all left residues at 3 of MALI's 8 exhaustions and lost the 0.01 K back-off
    # there). `model.forward` is one traced `lax.scan`, so the program production compiles is the
    # inlined one, and the verdict is read there.
    #
    # A hand-built `jit(lax.scan)` rather than `compose` + a short `forward`: a composed step
    # runs advection, the mass balance and the vertical remap between the column solve and the
    # comparison, so the film would no longer be MALI's single-step quantity and this would stop
    # being a bitwise test of the film. The scan wrapper changes only the variable that matters
    # (whether the function is inlined into a larger traced program) and leaves the arithmetic under
    # test alone.
    #
    # The direct arm is kept and the two must agree bitwise, so the jit boundary is shown not to
    # decide the gate.
    res = _film_solve(sol, arr)
    _film_report(arr, res)

    # ---- the TWO shapes must agree on every branch-deciding set ----------------
    # Not bitwise on every output: the two compilation shapes reassociate, and on MALI's own
    # 98,341-cell state that is 1500 cells of `basal_conductive_flux` at 4.4e-16 and 14 of
    # `basal_temperature` at 5.7e-14 K, all on floating cells and deciding nothing (max on grounded,
    # 0.0). Demanding bitwise there would be a claim no float program makes. What must agree is what
    # a branch reads: which films exhausted to exactly zero, which were left as residues, and which
    # beds sit in the 0.01 K back-off class against MALI's own field.
    sets = _film_shapes(res, arr)

    # ---- the negative control, and it is the real defect on MALI's own state ----
    # The pre-fix expression, rebuilt from the module's own source: at the function's own jit
    # boundary it is clean (a row at that boundary passes), and inside the scan it loses one of
    # MALI's three residues and backs off a bed MALI does not. Without this the row could pass on a
    # tree where the guard was never needed.
    _film_pre_fix(arr, sol, sets)

    # Coverage
    _film_verdict(res, arr)


def _film_verdict(res: types.SimpleNamespace, arr: types.SimpleNamespace) -> None:
    assert res.residue.any() and res.exhausted_zero.any(), (
        "MALI's record carries one exhaustion class only — the arithmetic cannot be "
        "told from the rule here"
    )
    assert any(res.fused[c] != arr.w_mali[c] for c in np.flatnonzero(res.residue)), (
        "the negative control did not land: the fused update matches MALI's residues here"
    )
    # The verdict
    deciding = res.exhausted_zero | res.residue
    _bad = np.flatnonzero(deciding & (res.dw > 0.0))
    assert (res.dw[deciding] == 0.0).all(), (
        "our film differs from MALI's own on a branch-deciding cell: "
        f"{[(int(c), float(res.w_ours[c]), float(arr.w_mali[c])) for c in _bad]}"
        " — "
        "the update is not MALI's arithmetic (mpas_li_thermal.F:2852-2857)"
    )
    # elsewhere the film is metre-scale and an ulp of it is the conductive flux's
    # operation order, which decides no branch
    assert res.dw.max() <= 1.0e-15, (
        f"our film differs from MALI's own at {int(np.argmax(res.dw))} by {res.dw.max():.3e} m"
    )
    assert res.dtb.max() <= 1.0e-4, (
        f"bed temperature differs from MALI's by {res.dtb.max():.4f} K at "
        f"{int(np.argmax(res.dtb))} "
        f"({int((res.dtb > 5e-3).sum())} cells in the 0.01 K back-off class)"
    )
    assert res.dgb.max() <= 1.0e-15, f"grounded melt differs by {res.dgb.max():.3e} kg/m2/s"


def _film_pre_fix(
    arr: types.SimpleNamespace, sol: types.SimpleNamespace, sets: types.SimpleNamespace
) -> None:
    import pathlib
    import types as _types

    import jax

    from jaxmali.conservation import energy as _energy

    _src = pathlib.Path(_energy.__file__).read_text()
    _guarded = (
        "supply = basal_water_thickness / jax.lax.optimization_barrier(\n"
        '        jnp.full_like(cast("jax.Array", basal_water_thickness), dt_seconds)\n'
        "    )"
    )
    assert _src.count(_guarded) == 1, (
        "the guarded divisor is not in energy.py in the form this control reverts — "
        "either the fix moved or this control is stale"
    )
    _pre_src = _src.replace(_guarded, "supply = basal_water_thickness / dt_seconds")
    assert "optimization_barrier(\n        jnp.full_like" not in _pre_src, (
        "THE INJECTION DID NOT LAND: the reverted source still carries the barrier"
    )
    _pre = _types.ModuleType("_energy_pre_fix")
    _pre.__dict__["__file__"] = _energy.__file__
    exec(compile(_pre_src, _energy.__file__, "exec"), _pre.__dict__)
    _V = _pre.vertical_temperature_solve

    def _pre_solve(water: "jax.Array") -> "dict[str, jax.Array]":
        return _V(
            temperature=jnp.asarray(arr.t),
            thickness=jnp.asarray(arr.h),
            surface_air_temperature=jnp.asarray(arr.air),
            heat_dissipation=jnp.asarray(arr.dissip),
            basal_heat_flux=jnp.asarray(arr.geo),
            basal_friction_flux=jnp.asarray(arr.fric),
            basal_temperature=jnp.asarray(arr.tb),
            basal_water_thickness=water,
            floating_mask=jnp.asarray(arr.floating),
            layer_center_sigma=jnp.asarray(sol.sc),
            layer_interface_sigma=jnp.asarray(sol.si),
            dt_seconds=arr.dt_s,
            rho_ice=910.0,
            rho_ocean=1028.0,
            thermal_thickness=0.0,
        )

    def _pre_scanned(w: "jax.Array") -> "dict[str, jax.Array]":
        def step(carry: "jax.Array", _: "jax.Array") -> "tuple[jax.Array, dict[str, jax.Array]]":
            o = _pre_solve(carry)
            return o["basal_water_thickness"], o

        _, ys = jax.lax.scan(step, w, jnp.zeros(1))
        return {k: v[0] for k, v in ys.items()}

    _pre_direct = sets.branch_sets(_pre_solve(jnp.asarray(arr.w0)))
    _pre_scan = sets.branch_sets(jax.jit(_pre_scanned)(jnp.asarray(arr.w0)))
    print(
        f"  shapes agree (fixed): {sets.sets_direct == sets.sets_scan}; pre-fix direct "
        f"{tuple(len(x) for x in _pre_direct)} vs pre-fix scan "
        f"{tuple(len(x) for x in _pre_scan)} (zero / residue / back-off mismatch)"
    )
    assert _pre_direct != _pre_scan, (
        "the PRE-FIX code agrees across the two compilation shapes on MALI's own "
        "state, so this row cannot fail on the defect it exists to catch"
    )
    assert _pre_direct == sets.sets_direct, (
        "the pre-fix code differs from the fixed one at the function's OWN jit "
        "boundary too. That asymmetry IS the finding — the guard worked exactly "
        "where the gates measured it — and losing it means this control "
        "is testing something else"
    )
    assert len(_pre_scan[2]) > 0, (
        "the pre-fix SCAN arm leaves no bed in the 0.01 K back-off mismatch class "
        "against MALI's own field, so the control lands on nothing physical"
    )


def _film_shapes(res: types.SimpleNamespace, arr: types.SimpleNamespace) -> types.SimpleNamespace:
    def _branch_sets(o: "dict[str, jax.Array]") -> tuple[tuple[np.int64, ...], ...]:
        w_ = np.asarray(o["basal_water_thickness"])
        tb_ = np.asarray(o["basal_temperature"])
        return (
            tuple(np.flatnonzero(res.grounded & (arr.w0 > 0.0) & (w_ == 0.0))),
            tuple(np.flatnonzero(res.grounded & (arr.w0 > 0.0) & (w_ > 0.0) & (w_ < 1.0e-12))),
            tuple(np.flatnonzero(res.grounded & (np.abs(tb_ - arr.tb_mali) > 5.0e-3))),
        )

    _sets_scan, _sets_direct = _branch_sets(res.out), _branch_sets(res.out_direct)
    assert _sets_scan == _sets_direct, (
        "the column solve's BRANCH-DECIDING sets differ between its own jit boundary "
        f"and a traced scan — direct {tuple(len(x) for x in _sets_direct)} vs scan "
        f"{tuple(len(x) for x in _sets_scan)} (exhausted-to-zero / residues / back-off "
        "mismatch). That is the defect returning, and production compiles the "
        "scan"
    )
    return types.SimpleNamespace(
        sets_scan=_sets_scan, sets_direct=_sets_direct, branch_sets=_branch_sets
    )


def _film_report(arr: types.SimpleNamespace, res: types.SimpleNamespace) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "film_exhaustion_event_instant.json"), "w") as fh:
        json.dump(
            dict(
                dt_s=arr.dt_s,
                exhausted_to_zero=[int(c) for c in np.flatnonzero(res.exhausted_zero)],
                residue_cells=[int(c) for c in np.flatnonzero(res.residue)],
                residues_mali=[float(arr.w_mali[c]) for c in np.flatnonzero(res.residue)],
                residues_ours=[float(res.w_ours[c]) for c in np.flatnonzero(res.residue)],
                residues_fused=[float(res.fused[c]) for c in np.flatnonzero(res.residue)],
                max_dw_m=float(res.dw.max()),
                max_dtb_K=float(res.dtb.max()),
                n_dtb_switch=int((res.dtb > 5.0e-3).sum()),
                max_dgb=float(res.dgb.max()),
            ),
            fh,
            indent=1,
        )
    res_cells = np.flatnonzero(res.residue)
    print(
        f"\nFILM at {arr.dt_s:.0f} s from rst.2008: MALI exhausted {int(res.exhausted_zero.sum())} "
        f"cells to exactly 0 and left {int(res.residue.sum())} residues "
        f"{[float(arr.w_mali[c]) for c in res_cells]}; ours max|dw| {res.dw.max():.2e} m, "
        f"max|dTb| {res.dtb.max():.2e} K ({int((res.dtb > 5e-3).sum())} switch cells), "
        f"max|dgbmb| {res.dgb.max():.2e}; fused control at the residues "
        f"{[float(res.fused[c]) for c in res_cells]}"
    )


def _film_solve(sol: types.SimpleNamespace, arr: types.SimpleNamespace) -> types.SimpleNamespace:
    import jax

    def _scanned(w: "jax.Array") -> "dict[str, jax.Array]":
        def step(carry: "jax.Array", _: "jax.Array") -> "tuple[jax.Array, dict[str, jax.Array]]":
            o = sol.solve(carry)
            return o["basal_water_thickness"], o

        _, ys = jax.lax.scan(step, w, jnp.zeros(1))
        return {k: v[0] for k, v in ys.items()}

    out_direct = sol.solve(jnp.asarray(arr.w0))
    out = jax.jit(_scanned)(jnp.asarray(arr.w0))  # Production'S shape — the verdict's arm
    w_ours = np.asarray(out["basal_water_thickness"])
    tb_ours = np.asarray(out["basal_temperature"])
    gb_ours = np.asarray(out["grounded_basal_mass_bal"])
    grounded = (arr.h > 0.0) & ~arr.floating
    dw = np.where(grounded, np.abs(w_ours - arr.w_mali), 0.0)
    dtb = np.where(grounded, np.abs(tb_ours - arr.tb_mali), 0.0)
    dgb = np.where(grounded, np.abs(gb_ours - arr.gb_mali), 0.0)
    exhausted_zero = grounded & (arr.w0 > 0.0) & (arr.w_mali == 0.0)
    residue = grounded & (arr.w0 > 0.0) & (arr.w_mali > 0.0) & (arr.w_mali < 1.0e-12)
    # the negative control: the fused update, as XLA compiles it without the select
    fused = np.asarray(
        jax.jit(lambda w, s: jnp.maximum(w - arr.dt_s * s, 0.0))(
            jnp.asarray(arr.w0), jnp.asarray(gb_ours / 910.0)
        )
    )
    return types.SimpleNamespace(
        out_direct=out_direct,
        out=out,
        w_ours=w_ours,
        grounded=grounded,
        dw=dw,
        dtb=dtb,
        dgb=dgb,
        exhausted_zero=exhausted_zero,
        residue=residue,
        fused=fused,
    )


def _film_solver(arr: types.SimpleNamespace) -> types.SimpleNamespace:
    from jaxmali.conservation.energy import vertical_temperature_solve

    si = np.concatenate([[0.0], np.cumsum(arr.frac)])
    sc = 0.5 * (si[:-1] + si[1:])

    def _solve(water: "jax.Array") -> "dict[str, jax.Array]":
        return vertical_temperature_solve(
            temperature=jnp.asarray(arr.t),
            thickness=jnp.asarray(arr.h),
            surface_air_temperature=jnp.asarray(arr.air),
            heat_dissipation=jnp.asarray(arr.dissip),
            basal_heat_flux=jnp.asarray(arr.geo),
            basal_friction_flux=jnp.asarray(arr.fric),
            basal_temperature=jnp.asarray(arr.tb),
            basal_water_thickness=water,
            floating_mask=jnp.asarray(arr.floating),
            layer_center_sigma=jnp.asarray(sc),
            layer_interface_sigma=jnp.asarray(si),
            dt_seconds=arr.dt_s,
            rho_ice=910.0,
            rho_ocean=1028.0,
            thermal_thickness=0.0,
        )

    return types.SimpleNamespace(si=si, sc=sc, solve=_solve)


def _film_arrays(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import netCDF4 as nc

    with (
        nc.Dataset(paths.grid) as g,
        nc.Dataset(paths.rst_path) as rst,
        nc.Dataset(paths.full_path) as fs,
    ):
        frac = np.asarray(g["layerThicknessFractions"][:], dtype=np.float64).ravel()
        air = np.asarray(g["surfaceAirTemperature"][:], dtype=np.float64).squeeze()
        geo = np.asarray(rst["basalHeatFlux"][0], dtype=np.float64)
        h = np.asarray(rst["thickness"][0], dtype=np.float64)
        t = np.asarray(rst["temperature"][0], dtype=np.float64).T
        tb = np.asarray(rst["basalTemperature"][0], dtype=np.float64)
        w0 = np.asarray(rst["basalWaterThickness"][0], dtype=np.float64)
        dissip = np.asarray(rst["heatDissipation"][0], dtype=np.float64).T
        fric = np.asarray(rst["basalFrictionFlux"][0], dtype=np.float64)
        floating = (np.asarray(rst["cellMask"][0]).astype(np.int64) & extent.MASK_FLOATING) != 0
        dt_s = float(fs["deltat"][0])
        tb_mali = np.asarray(fs["basalTemperature"][0], dtype=np.float64)
        w_mali = np.asarray(fs["basalWaterThickness"][0], dtype=np.float64)
        gb_mali = np.asarray(fs["groundedBasalMassBal"][0], dtype=np.float64)
    return types.SimpleNamespace(
        frac=frac,
        air=air,
        geo=geo,
        h=h,
        t=t,
        tb=tb,
        w0=w0,
        dissip=dissip,
        fric=fric,
        floating=floating,
        dt_s=dt_s,
        tb_mali=tb_mali,
        w_mali=w_mali,
        gb_mali=gb_mali,
    )


def _film_paths() -> types.SimpleNamespace:
    hist = os.path.join(cast("str", REFERENCE_DIR), "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    rst_path = os.path.join(hist, "output", "rst.2008-01-01.nc")
    full_path = os.path.join(hist, "output", "mali_r2008", "output_fullstep_2008.nc")
    if not all(os.path.exists(p) for p in (grid, rst_path, full_path)):
        pytest.skip(
            "hist_08 mali_r2008/ restart-run full-state stream or rst.2008-01-01.nc "
            "not staged (large-instance gate)"
        )
    return types.SimpleNamespace(grid=grid, rst_path=rst_path, full_path=full_path)
