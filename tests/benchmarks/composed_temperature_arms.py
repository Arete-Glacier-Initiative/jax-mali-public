"""The composed temperature step's inputs and arms, on MALI's records and on its restarts.

The advection fixture's record, column and forcing, the composed record step (thermal solve,
per-layer advection, layered SMB, remap) and its coverage; the reference run's paths and case, its
consecutive restart pairs with MALI's sub-steps between them, our temperature after them, and the
coverage of the three operations the snapshot row cannot exercise. `test_temperature_evolution.py`'s
rows drive them.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh

if TYPE_CHECKING:
    from typing import Any

_PMP_SLOPE = 7.9e-8  # mpas_li_constants.F
_G = 9.80616
_ADV_BUNDLE = "eismint2f_25km_thermaladv200y"
_ADV_RUN_DIR = "landice/eismint2/decomposition_test/1proc_run"


def step_errors_record_by_record(
    col: types.SimpleNamespace, rec: types.SimpleNamespace, step: Callable
) -> types.SimpleNamespace:
    """Step each record to the next and read its thickness, temperature and basal errors.

    Args:
        col: The column and constants.
        rec: The bundle's record.
        step: The composed record step.

    Returns:
        ``dh_err``, ``dt_err``, ``dtb_err``, by name.
    """
    dh_err, dt_err, dtb_err = [], [], []
    for k in range(col.n_records - 1):
        h_new, t_new, tb_new = step(k)
        dh_err.append(float(np.abs(h_new - rec.thick[k + 1]).max()))
        dt_err.append(float(np.abs(t_new - rec.temp[k + 1]).max()))
        dtb_err.append(float(np.abs(tb_new - rec.tb[k + 1]).max()))
    return types.SimpleNamespace(dh_err=dh_err, dt_err=dt_err, dtb_err=dtb_err)


def assert_the_advection_is_load_bearing(
    exp: dict, rec: types.SimpleNamespace, step: Callable
) -> float:
    """Assert the step without advection misses MALI's next record.

    Args:
        exp: The row's expectations.
        rec: The bundle's record.
        step: The composed record step.

    Returns:
        ``no_adv_err``.
    """
    _, t_no_adv, _ = step(0, with_advection=False)
    no_adv_err = float(np.abs(t_no_adv - rec.temp[1]).max())
    assert no_adv_err > exp["coverage_no_advection_fails_k"], (
        f"advection OFF only misses by {no_adv_err:.3f} K — the operator is not "
        "load-bearing on this fixture"
    )
    return no_adv_err


def composed_record_step(
    col: types.SimpleNamespace, rec: types.SimpleNamespace
) -> "Callable[..., Any]":
    """The composed step from a record: thermal solve, advection, SMB and remap.

    Args:
        col: The column and constants.
        rec: The bundle's record.

    Returns:
        ``step``.
    """
    from jaxmali.conservation.energy import vertical_temperature_solve
    from jaxmali.conservation.mass import apply_mass_balance_layers
    from jaxmali.conservation.transport import advect_layers, vertical_remap

    def step(k: int, with_advection: bool = True) -> tuple:
        out = vertical_temperature_solve(
            temperature=jnp.asarray(rec.temp[k].T),
            thickness=jnp.asarray(rec.thick[k]),
            surface_air_temperature=rec.air_t,
            heat_dissipation=jnp.asarray(rec.dissip[k].T),
            basal_heat_flux=col.geo,
            basal_friction_flux=jnp.asarray(rec.fric[k]),
            basal_temperature=jnp.asarray(rec.tb[k]),
            basal_water_thickness=jnp.asarray(rec.water[k]),
            floating_mask=jnp.zeros(rec.mesh.n_cells, dtype=bool),
            layer_center_sigma=col.sc,
            layer_interface_sigma=col.si,
            dt_seconds=col.dt_s,
            rho_ice=col.rho_i,
            rho_ocean=col.rho_o,
            thermal_thickness=0.0,
        )
        h_l = jnp.asarray(rec.layer_h[k].T)
        t_l = out["temperature"][None]
        if with_advection:
            mid = 0.5 * (rec.nv[k][:, :-1] + rec.nv[k][:, 1:])
            u = jnp.asarray(mid[col.edge_idx].T)
            h_l, t_l = advect_layers(rec.mesh, h_l, u, t_l, col.dt_s)
        h_l, t_l = apply_mass_balance_layers(
            h_l, t_l, col.smb_ice, jnp.zeros(rec.mesh.n_cells), col.surf_tracer, None, col.dt_s
        )
        h_l, t_l = vertical_remap(h_l, t_l, layer_fractions=rec.frac)
        return (
            np.asarray(jnp.sum(h_l, axis=0)),
            np.asarray(t_l[0]).T,
            np.asarray(out["basal_temperature"]),
        )

    return step


def assert_the_window_moves_the_temperature(exp: dict, rec: types.SimpleNamespace) -> None:
    """Assert the window moves the temperature by more than its margin.

    Args:
        exp: The row's expectations.
        rec: The bundle's record.
    """
    always = (rec.thick > 0).all(axis=0)
    dT_window = float(np.abs(rec.temp[-1][always] - rec.temp[0][always]).max())
    assert dT_window > exp["coverage_dT_margin_k"], (
        f"temperature only moves {dT_window:.2f} K over the window — the fixture "
        "cannot exercise the evolution it gates"
    )


def advection_column_and_forcing(rec: types.SimpleNamespace) -> types.SimpleNamespace:
    """The sigma column, the surface forcing, the edge map and the record count.

    Args:
        rec: The bundle's record.

    Returns:
        ``dt_s``, ``edge_idx``, ``geo``, ``n_records``, ``rho_i``, ``rho_o``, ``sc``, ``si``,
        ``smb_ice``, ``surf_tracer``, by name.
    """
    from jaxmali.mesh.io import file_edge_map

    dt_s = 31536000.0
    rho_i, rho_o = 910.0, 1028.0
    si = jnp.concatenate([jnp.zeros(1), jnp.cumsum(rec.frac)])
    sc = 0.5 * (si[:-1] + si[1:])
    smb_ice = jnp.asarray(rec.smb_raw) / rho_i  # m/s ice-equivalent
    geo = jnp.full(rec.mesh.n_cells, 4.2e-2)  # config_basal_heat_flux_value
    surf_tracer = jnp.minimum(rec.air_t, 273.15)[None]  # tracer_setup, 'temperature'
    edge_idx = np.asarray(file_edge_map(os.path.join(rec.run, "landice_grid.nc")))
    n_records = rec.temp.shape[0]
    return types.SimpleNamespace(
        dt_s=dt_s,
        edge_idx=edge_idx,
        geo=geo,
        n_records=n_records,
        rho_i=rho_i,
        rho_o=rho_o,
        sc=sc,
        si=si,
        smb_ice=smb_ice,
        surf_tracer=surf_tracer,
    )


def advection_bundles_record(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    """The bundle's run directory, mesh, grid forcing and output record.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``air_t``, ``dissip``, ``frac``, ``fric``, ``layer_h``, ``mesh``, ``nv``, ``run``,
        ``smb_raw``, ``tb``, ``temp``, ``thick``, ``water``, by name.
    """
    from jaxmali.mesh.io import load_mpas_mesh

    run = os.path.join(suite_bundle(_ADV_BUNDLE), *_ADV_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        frac = jnp.asarray(g["layerThicknessFractions"].values.squeeze())
        air_t = jnp.asarray(g["surfaceAirTemperature"].values.squeeze().astype(np.float64))
        smb_raw = g["sfcMassBal"].values.squeeze().astype(np.float64)
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        temp = ds["temperature"].values.astype(np.float64)
        thick = ds["thickness"].values.astype(np.float64)
        layer_h = ds["layerThickness"].values.astype(np.float64)
        nv = ds["normalVelocity"].values.astype(np.float64)
        tb = ds["basalTemperature"].values.astype(np.float64)
        water = ds["basalWaterThickness"].values.astype(np.float64)
        dissip = ds["heatDissipation"].values.astype(np.float64)
        fric = ds["basalFrictionFlux"].values.astype(np.float64)
    return types.SimpleNamespace(
        air_t=air_t,
        dissip=dissip,
        frac=frac,
        fric=fric,
        layer_h=layer_h,
        mesh=mesh,
        nv=nv,
        run=run,
        smb_raw=smb_raw,
        tb=tb,
        temp=temp,
        thick=thick,
        water=water,
    )


def assert_the_three_operations_are_live(
    _read: Callable[[str], dict],
    assert_physics_live: Callable,
    case: types.SimpleNamespace,
    paths: types.SimpleNamespace,
) -> None:
    """Assert the three operations the snapshot row cannot exercise act here.

    Args:
        _read: Reads a restart's state.
        assert_physics_live: The suite's physics-live assertion.
        case: The case's configuration, mesh and forcing.
        paths: The reference run's paths.
    """
    A0 = _read(paths.rst[0])
    ice0 = A0["H"] > 0.0
    flt0 = (
        case.cfg.rho_ice * A0["H"]
        < case.cfg.rho_ocean * np.maximum(case.cfg.sea_level - case.bed, 0.0)
    ) & ice0
    grd0 = ice0 & ~flt0
    assert_physics_live(
        "surface mass balance (MALI's third tracer operation)",
        float(np.abs(np.asarray(case.smb_fn(1.0))[grd0]).mean()),
        floor=1.0e-3,
        fixture="hist_08's restart pair",
        otherwise="a fixture whose namelist supplies a non-trivial config_smb_source",
    )
    assert_physics_live(
        "horizontal advection (MALI's second tracer operation)",
        float(np.abs(0.5 * (A0["nv"][:, :-1] + A0["nv"][:, 1:])).max() * SECONDS_PER_YEAR),
        floor=1.0,
        fixture="hist_08's restart pair",
        otherwise="a fixture with config_velocity_solver != 'none'",
    )
    pmp = -_PMP_SLOPE * case.cfg.rho_ice * _G * A0["H"]
    at_pmp = grd0 & (np.abs(A0["bT"] - 273.15 - pmp) < 1.0e-3)
    assert_physics_live(
        "grounded cells AT the pressure-melting point (the Dirichlet basal branch)",
        float(at_pmp.sum()),
        floor=100.0,
        fixture="hist_08's restart pair",
        otherwise="a fixture whose bed reaches the PMP",
    )
    assert_physics_live(
        "FROZEN grounded cells (the flux basal branch)",
        float((grd0 & ~at_pmp).sum()),
        floor=100.0,
        fixture="hist_08's restart pair",
        otherwise="a fixture with a frozen bed somewhere",
    )


def active_cells_and_depth_averages(
    T_ours: np.ndarray, case: types.SimpleNamespace, pr: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The active grounded cells and the depth-averaged temperatures, ours and MALI's.

    Args:
        T_ours: Our temperature after the sub-steps.
        case: The case's configuration, mesh and forcing.
        pr: The restart pair and MALI's sub-steps.

    Returns:
        ``act``, ``davg_mali_a``, ``davg_mali_b``, ``davg_ours``, by name.
    """
    Hm = pr.B["H"]
    ice = Hm > 0.0
    flt = (
        case.cfg.rho_ice * Hm < case.cfg.rho_ocean * np.maximum(case.cfg.sea_level - case.bed, 0.0)
    ) & ice
    act = (ice & ~flt) & (pr.B["T"].min(0) > 0.0) & (pr.A["T"].min(0) > 0.0)
    davg_ours = (T_ours * case.frac[:, None]).sum(0)
    davg_mali_b = (pr.B["T"] * case.frac[:, None]).sum(0)
    davg_mali_a = (pr.A["T"] * case.frac[:, None]).sum(0)
    return types.SimpleNamespace(
        act=act, davg_mali_a=davg_mali_a, davg_mali_b=davg_mali_b, davg_ours=davg_ours
    )


def composed_temperature_after_the_sub_steps(
    case: types.SimpleNamespace, pr: types.SimpleNamespace
) -> np.ndarray:
    """Our temperature after MALI's sub-steps, driven by MALI's layer velocities.

    Args:
        case: The case's configuration, mesh and forcing.
        pr: The restart pair and MALI's sub-steps.

    Returns:
        ``T_ours``.
    """
    from jaxmali.conservation.energy import temperature_process
    from jaxmali.core.state import ModelState

    u_l = 0.5 * (pr.A["nv"][:, :-1] + pr.A["nv"][:, 1:]) * SECONDS_PER_YEAR
    u_layer = jnp.asarray(np.ascontiguousarray(u_l[case.emap].T))  # (L, E) m/yr

    proc = temperature_process(
        layer_fractions=case.frac,
        layer_velocity_fn=cast("Callable[..., Any]", lambda m, s, c, t, _u=u_layer: _u),
        surface_air_temperature=case.air,
        basal_heat_flux=case.geo,
        calculate_bmb=bool(case.cfg.thermal_calculate_bmb),
        smb_fn=case.smb_fn,
        bed_topography=case.bed,
    )
    st = ModelState(
        H=jnp.asarray(pr.A["H"]),
        u_edge=jnp.zeros(case.mesh.n_edges),
        solver_seed=None,
        T=jnp.asarray(pr.A["T"]),
        basal_T=jnp.asarray(pr.A["bT"]),
        basal_water=jnp.asarray(pr.A["bW"]),
        thermal_bmb=jnp.zeros(case.mesh.n_cells) if case.cfg.thermal_calculate_bmb else None,
        thermal_bmb_undrained=jnp.zeros(case.mesh.n_cells)
        if case.cfg.thermal_calculate_bmb
        else None,
    )
    t_cur = pr.A["day"] / 365.0
    for dt in pr.sub:
        st = proc(case.mesh, case.cfg, st, None, dt, t_cur)
        t_cur += dt
    T_ours = np.asarray(st.T)
    return T_ours


def restart_pair_and_malis_sub_steps(
    _read: Callable[[str], dict], a_path: str, b_path: str, case: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The pair's two restart states and MALI's sub-steps between them.

    Args:
        _read: Reads a restart's state.
        a_path: The earlier restart.
        b_path: The later restart.
        case: The case's configuration, mesh and forcing.

    Returns:
        ``A``, ``B``, ``sub``, by name.
    """
    A, B = _read(a_path), _read(b_path)
    # MALI's own sub-steps inside this year (it takes ~2), so the schedule is
    # MALI's and not a round year.
    sub = [
        float(case.deltat[j]) / SECONDS_PER_YEAR
        for j in range(len(case.gs_day))
        if A["day"] < case.gs_day[j] <= B["day"]
    ]
    return types.SimpleNamespace(A=A, B=B, sub=sub)


def consecutive_restart_pairs(paths: types.SimpleNamespace) -> list[tuple[str, str]]:
    """The restart pairs one year apart, the others printed as skipped.

    Args:
        paths: The reference run's paths.

    Returns:
        ``pairs``.
    """

    def _year(path: str) -> int:
        return int(os.path.basename(path)[4:8])

    pairs = [(a, b) for a, b in zip(paths.rst[:-1], paths.rst[1:]) if _year(b) - _year(a) == 1]
    skipped = [(a, b) for a, b in zip(paths.rst[:-1], paths.rst[1:]) if _year(b) - _year(a) != 1]
    for a, b in skipped:
        print(f"  restart pair {_year(a)}->{_year(b)} SKIPPED: not consecutive years")
    return pairs


def hist_08_case(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    """The case's configuration, mesh, edge map, grid forcing, MALI's step log and SMB.

    Args:
        paths: The reference run's paths.

    Returns:
        ``air``, ``bed``, ``cfg``, ``deltat``, ``emap``, ``frac``, ``geo``, ``gs_day``, ``mesh``,
        ``smb_fn``, by name.
    """
    import netCDF4

    from jaxmali.core.config import config_from_template
    from jaxmali.forcing.smb import smb_provider_from_file

    cfg = config_from_template(paths.hist)
    grid = os.path.join(paths.hist, "landice_grid.nc")
    mesh = load_mpas_mesh(grid)
    emap = file_edge_map(grid)
    with netCDF4.Dataset(grid) as ds:
        bed = np.asarray(ds["bedTopography"][:]).squeeze().astype(np.float64)
        frac = np.asarray(ds["layerThicknessFractions"][:]).ravel().astype(np.float64)
        air = np.asarray(ds["surfaceAirTemperature"][:]).squeeze().astype(np.float64)
        geo = np.asarray(ds["basalHeatFlux"][:]).squeeze().astype(np.float64)
    with netCDF4.Dataset(paths.gs) as ds:
        gs_day = np.asarray(ds["daysSinceStart"][:]).ravel()
        deltat = np.asarray(ds["deltat"][:]).ravel()
    smb_fn = smb_provider_from_file(paths.smb_path, rho_ice=cfg.rho_ice)
    return types.SimpleNamespace(
        air=air,
        bed=bed,
        cfg=cfg,
        deltat=deltat,
        emap=emap,
        frac=frac,
        geo=geo,
        gs_day=gs_day,
        mesh=mesh,
        smb_fn=smb_fn,
    )


def hist_08_reference_paths() -> types.SimpleNamespace:
    """The reference run's directory, restarts, global stats and SMB forcing.

    Returns:
        ``gs``, ``hist``, ``rst``, ``smb_path``, by name.
    """
    import glob

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if ref is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    hist = os.path.join(ref, "production", "hist_08")
    rst = sorted(glob.glob(os.path.join(hist, "output", "rst.*-01-01.nc")))
    gs = os.path.join(hist, "output", "mali_full", "globalStats.nc")
    smb_path = os.path.join(
        hist, "processed_SMB_RACMO2.3p2_ANT27_smb_climatology_1995-2017_smbNeg_over_bareland.nc"
    )
    if len(rst) < 2 or not (os.path.exists(gs) and os.path.exists(smb_path)):
        pytest.skip("hist_08 restart files / globalStats / SMB forcing not staged")
    return types.SimpleNamespace(gs=gs, hist=hist, rst=rst, smb_path=smb_path)
