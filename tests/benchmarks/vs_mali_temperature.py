"""The vs-MALI check of the composed temperature step: the first step from the initial condition."""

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
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any


def check_first() -> None:
    """Holds our composed thermal step to MALI's first step from the initial condition."""
    paths = _first_paths()
    case = _first_case(paths)
    arr = _first_arrays(paths, case)
    step = _first_state(arr, case, paths)

    t_new, t_old = _first_orders(case, step, arr)
    cmp = _first_compare(arr, t_new, t_old, case)
    _first_report(cmp, arr)
    # Coverage
    _first_verdict(cmp)


def _first_verdict(cmp: types.SimpleNamespace) -> None:
    assert cmp.accreting.sum() >= 1, (
        "no floating cell accretes basal ice — the tracer is inert here"
    )
    assert cmp.d_old[cmp.accreting].max() > 1.0e-3, (
        f"the carried-tracer control misses MALI by only {cmp.d_old[cmp.accreting].max():.2e} K — "
        "the negative control does not fire"
    )
    # The verdict
    assert cmp.d_new.max() <= 1.0e-4, (
        f"our first step differs from MALI's own at cell {int(np.argmax(cmp.d_new))} by "
        f"{cmp.d_new.max():.4f} K (mpas_li_advection.F:1263 — basalTracers is the bed temperature "
        "the column solve just produced)"
    )


def _first_report(cmp: types.SimpleNamespace, arr: types.SimpleNamespace) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    top_old = np.argsort(-cmp.d_old)[:5]
    with open(os.path.join(art_dir, "thermal_first_step_from_initial_condition.json"), "w") as fh:
        json.dump(
            dict(
                day_end=arr.day_end,
                dt_s=arr.dt_s,
                n_accreting_floating=int(cmp.accreting.sum()),
                max_dT_new_K=float(cmp.d_new.max()),
                max_dT_old_K=float(cmp.d_old.max()),
                old_top=[(int(c), float(cmp.d_old[c])) for c in top_old],
                n_new_above_1e4=int((cmp.d_new > 1.0e-4).sum()),
            ),
            fh,
            indent=1,
        )
    print(
        f"\nFIRST STEP from the initial condition ({arr.day_end:.2f} d): ours-MALI max |dT| "
        f"{cmp.d_new.max():.2e} K ({int((cmp.d_new > 1e-4).sum())} cells above 1e-4); "
        "carried-tracer "
        f"control {cmp.d_old.max():.2e} K at "
        f"{[(int(c), round(float(cmp.d_old[c]), 5)) for c in top_old[:3]]}; "
        f"{int(cmp.accreting.sum())} floating cells accrete"
    )


def _first_compare(
    arr: types.SimpleNamespace, t_new: np.ndarray, t_old: np.ndarray, case: types.SimpleNamespace
) -> types.SimpleNamespace:
    from jaxmali.parameterizations.extent import floating_cells

    iced = (arr.h_mali > 0.0) & (arr.h0 > 0.0)
    d_new = np.where(iced[None, :], np.abs(t_new - arr.t_mali), 0.0).max(axis=0)
    d_old = np.where(iced[None, :], np.abs(t_old - arr.t_mali), 0.0).max(axis=0)
    floating0 = np.asarray(
        floating_cells(
            arr.h0,
            case.bed,
            rho_ice=case.cfg.rho_ice,
            rho_ocean=case.cfg.rho_ocean,
            sea_level=case.cfg.sea_level,
        )
    )
    accreting = iced & floating0 & (arr.shelf_bmb > 0.0)
    return types.SimpleNamespace(d_new=d_new, d_old=d_old, accreting=accreting)


def _first_orders(
    case: types.SimpleNamespace, step: types.SimpleNamespace, arr: types.SimpleNamespace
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
            cast("Callable[..., Any]", proc)(
                case.mesh, case.cfg, step.state0, None, step.dt_yr, 0.0
            ).T
        )

    t_new = run_step()
    shipped = energy_mod.apply_mass_balance_layers
    try:
        # The negative control: new basal ice at the carried bed temperature
        energy_mod.apply_mass_balance_layers = lambda h, tr, s, b, s_t, b_t, dt, **kw: shipped(
            h, tr, s, b, s_t, jnp.asarray(arr.basal_t0)[None, :], dt, **kw
        )
        t_old = run_step()
    finally:
        energy_mod.apply_mass_balance_layers = shipped
    return t_new, t_old


def _first_state(
    arr: types.SimpleNamespace, case: types.SimpleNamespace, paths: types.SimpleNamespace
) -> types.SimpleNamespace:
    from jaxmali.forcing.smb import smb_provider_from_file
    from jaxmali.parameterizations.extent import floating_cells

    u_lay = (0.5 * (arr.nv[:, :-1] + arr.nv[:, 1:]) * SECONDS_PER_YEAR).T
    shelf = jnp.asarray(arr.shelf_bmb / case.cfg.rho_ice * SECONDS_PER_YEAR)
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
        basal_T=jnp.asarray(arr.basal_t0),
        basal_water=jnp.asarray(arr.basal_w0),
        thermal_bmb=jnp.zeros(case.mesh.n_cells) if case.cfg.thermal_calculate_bmb else None,
        thermal_bmb_undrained=jnp.zeros(case.mesh.n_cells)
        if case.cfg.thermal_calculate_bmb
        else None,
    )
    dt_yr = arr.dt_s / SECONDS_PER_YEAR
    return types.SimpleNamespace(
        shelf=shelf, thermal=thermal, smb_fn=smb_fn, state0=state0, dt_yr=dt_yr
    )


def _first_arrays(
    paths: types.SimpleNamespace, case: types.SimpleNamespace
) -> types.SimpleNamespace:
    import netCDF4 as nc

    with nc.Dataset(paths.st_path) as st, nc.Dataset(paths.full_path) as fs:
        assert abs(float(st["daysSinceStart"][0])) < 1e-6, "record 0 is not the startup record"
        h0 = np.asarray(st["thickness"][0], dtype=np.float64)
        t0 = np.asarray(st["temperature"][0], dtype=np.float64).T
        nv = np.asarray(st["normalVelocity"][0], dtype=np.float64)[case.emap]
        dissip = np.asarray(st["heatDissipation"][0], dtype=np.float64).T
        fric = np.asarray(st["basalFrictionFlux"][0], dtype=np.float64)
        basal_t0 = np.asarray(st["basalTemperature"][0], dtype=np.float64)
        basal_w0 = np.asarray(st["basalWaterThickness"][0], dtype=np.float64)
        shelf_bmb = np.asarray(fs["floatingBasalMassBal"][0], dtype=np.float64)
        dt_s = float(fs["deltat"][0])
        day_end = float(fs["daysSinceStart"][0])
        t_mali = np.asarray(fs["temperature"][0], dtype=np.float64).T
        h_mali = np.asarray(fs["thickness"][0], dtype=np.float64)
    return types.SimpleNamespace(
        h0=h0,
        t0=t0,
        nv=nv,
        dissip=dissip,
        fric=fric,
        basal_t0=basal_t0,
        basal_w0=basal_w0,
        shelf_bmb=shelf_bmb,
        dt_s=dt_s,
        day_end=day_end,
        t_mali=t_mali,
        h_mali=h_mali,
    )


def _first_case(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    from jaxmali.conservation.energy import thermal_fields_from_grid
    from jaxmali.core.config import config_from_template
    from jaxmali.parameterizations.extent import bed_topography_from_grid

    cfg = config_from_template(paths.hist)
    mesh = load_mpas_mesh(paths.grid)
    emap = np.asarray(file_edge_map(paths.grid))
    bed = bed_topography_from_grid(paths.grid)
    tf = thermal_fields_from_grid(paths.grid, do_restart=cfg.do_restart)
    frac = np.asarray(tf["layer_fractions"], dtype=np.float64)
    return types.SimpleNamespace(cfg=cfg, mesh=mesh, emap=emap, bed=bed, tf=tf, frac=frac)


def _first_paths() -> types.SimpleNamespace:
    hist = os.path.join(cast("str", REFERENCE_DIR), "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    st_path = os.path.join(hist, "output", "mali_2000", "output_state_2000.nc")
    full_path = os.path.join(hist, "output", "mali_2000", "output_fullstep_2000.nc")
    smb_path = os.path.join(
        hist, "processed_SMB_RACMO2.3p2_ANT27_smb_climatology_1995-2017_smbNeg_over_bareland.nc"
    )
    if not all(os.path.exists(p) for p in (grid, st_path, full_path, smb_path)):
        pytest.skip(
            "hist_08 mali_2000/ cold-start streams (startup record + full-state step) "
            "not staged (large-instance gate)"
        )
    return types.SimpleNamespace(
        hist=hist, grid=grid, st_path=st_path, full_path=full_path, smb_path=smb_path
    )
