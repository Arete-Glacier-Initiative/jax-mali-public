"""The vs-MALI checks of the transport machinery and of MALI's global statistics.

On MALI's dome longrun: single steps, a 50-year rollout and the trajectory observable against MALI's
records and ``globalStats``. On the suite's bundles: the restore process's removed volume against
MALI's calving flux. At the production case: MALI's own mass budget.
"""

import json
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from vs_mali_common import REFERENCE_DIR

from jaxmali.conservation.mass import continuity_step
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map, load_mpas_mesh
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory


def check_single_steps(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> None:
    """Steps once from each MALI thickness record and holds the result to the next.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    errs = _single_step_errors(longrun)
    assert errs[0] < 1e-10  # exact-collapse regime (measured 2.3e-13)
    assert max(errs) < 2e-3  # mixed-sign-column envelope (measured 5.9e-4 on ~700 m ice)


def _single_step_errors(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> list[float]:
    _, mesh, u_bar, thickness = longrun
    smb = jnp.zeros(mesh.n_cells)
    errs = [
        float(
            jnp.abs(
                continuity_step(mesh, thickness[k], u_bar[k], smb, dt=1.0) - thickness[k + 1]
            ).max()
        )
        for k in range(thickness.shape[0] - 1)
    ]
    return errs


def check_rollout(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> None:
    """Rolls 50 years out on MALI's velocities and holds thickness and volume to MALI's.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    roll = _rollout(longrun)

    assert float(jnp.abs(roll.h - roll.thickness[roll.n_steps]).max()) < 5e-3  # m (measured 8.1e-4)

    ours, theirs = _rollout_volumes(roll)
    assert np.abs(ours - theirs).max() / theirs.max() < 1e-12  # measured 8e-15


def _rollout_volumes(roll: types.SimpleNamespace) -> tuple[np.ndarray, np.ndarray]:
    with xr.open_dataset(os.path.join(roll.run, "globalStats.nc")) as gs:
        mali_volume = gs["totalIceVolume"].values
    ours = np.asarray(roll.volume)
    theirs = mali_volume[1 : roll.n_steps + 1]  # record 0 is the pre-step startup state
    return ours, theirs


def _rollout(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> types.SimpleNamespace:
    run, mesh, u_bar, thickness = longrun
    smb = jnp.zeros(mesh.n_cells)
    n_steps = thickness.shape[0] - 1

    h = thickness[0]
    volume = []
    for k in range(n_steps):
        h = continuity_step(mesh, h, u_bar[k], smb, dt=1.0)
        volume.append(float(jnp.sum(h * mesh.area_cell)))
    return types.SimpleNamespace(run=run, thickness=thickness, n_steps=n_steps, h=h, volume=volume)


# Every flux variable in the longrun bundle's globalStats is identically zero (sfcMassBal = 0, no
# calving, no floating ice, no GL): the flux half of the trajectory gate is vacuous on this bundle,
# stated rather than hidden. The gate asserts the vacuousness (MALI's series really are zero); the
# Substantive flux gate is test_restore_flux_reproduces_total_calving_flux below, on the restore
# bundle where totalCalvingFlux fires.
_ZERO_FLUX_VARS = (
    "totalSfcMassBal",
    "totalBasalMassBal",
    "totalCalvingFlux",
    "totalFaceMeltingFlux",
    "groundingLineFlux",
    "groundingLineMigrationFlux",
)


def check_trajectory(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> None:
    """Holds the trajectory observable of `forward` to MALI's ``globalStats`` series.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    run, mesh, u_bar, thickness = longrun
    n_steps = thickness.shape[0] - 1

    traj = _trajectory_run(u_bar, mesh, thickness, n_steps)

    mali, rel = _trajectory_mali(run, n_steps, traj)
    assert rel["volume"] < 1e-12  # the machinery check's 8e-15 class
    assert rel["hmax"] < 1e-5  # bounded by the 8.1e-4 m rollout envelope on ~700 m ice

    _trajectory_report(traj, thickness, n_steps, mali, rel)


def _trajectory_report(
    traj: "Trajectory",
    thickness: "jax.Array",
    n_steps: int,
    mali: dict[str, np.ndarray],
    rel: dict[str, float],
) -> None:
    mismatch_steps, mismatch_cells, worst_h = _area_mismatches(traj, thickness, n_steps, mali)
    print(
        f"\ntrajectory vs globalStats, {n_steps} yr: volume {rel['volume']:.3e}  "
        f"hmax {rel['hmax']:.3e}  area exact on {n_steps - mismatch_steps}/{n_steps} steps, "
        f"{mismatch_steps} eps-timing steps ({mismatch_cells} cell-steps, worst {worst_h:.3e} m)"
    )


def _trajectory_mali(
    run: str, n_steps: int, traj: "Trajectory"
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
        sel = slice(1, n_steps + 1)  # record 0 is the pre-step startup state
        mali = {
            "volume": gs["totalIceVolume"].values[sel],
            "area": gs["totalIceArea"].values[sel],
            "hmax": gs["iceThicknessMax"].values[sel],
        }
        for name in _ZERO_FLUX_VARS:
            assert not np.any(gs[name].values != 0.0), (
                f"{name} is nonzero — the flux half of this gate is no longer "
                "vacuous on this bundle; gate it substantively"
            )

    rel = {
        k: float(np.abs(np.asarray(traj.observed[k]) - mali[k]).max() / np.abs(mali[k]).max())
        for k in ("volume", "hmax")
    }
    return mali, rel


def _area_mismatches(
    traj: "Trajectory", thickness: "jax.Array", n_steps: int, mali: dict[str, np.ndarray]
) -> tuple[int, int, float]:
    # Area is a step function of iced-set membership, and membership timing is fragile exactly where
    # a cell's first ice arrives at ~1e-7 m: MALI ices a neighbour through a single layer's flux
    # where our depth-averaged edge velocity is still zero/negative (the per-layer-vs-depth-averaged
    # scheme gap). The gate encodes the attribution instead of widening a tolerance: EXACT area
    # wherever the iced sets agree, and at mismatch steps every differing cell must carry sub-eps
    # ice in whichever run iced it (measured: 4/50 mismatch steps, 36 cell-steps, worst 1.3e-5 m).
    ours_h = np.asarray(traj.observed["H"])
    ours_area = np.asarray(traj.observed["area"])
    mali_h = np.asarray(thickness[1 : n_steps + 1])
    mismatch_steps, mismatch_cells, worst_h = 0, 0, 0.0
    for k in range(n_steps):
        diff = (ours_h[k] > 0.0) ^ (mali_h[k] > 0.0)
        if diff.any():
            mismatch_steps += 1
            mismatch_cells += int(diff.sum())
            worst = max(ours_h[k][diff].max(initial=0.0), mali_h[k][diff].max(initial=0.0))
            worst_h = max(worst_h, float(worst))
            assert worst < 1e-4, (
                f"step {k + 1}: an iced-set mismatch cell carries {worst:.3e} m — "
                "that is substantive ice, not eps-arrival timing; attribute before gating"
            )
        else:
            a_rel = abs(ours_area[k] - mali["area"][k]) / mali["area"][k]
            assert a_rel < 1e-12, f"step {k + 1}: iced sets agree but area differs ({a_rel:.3e})"
    return mismatch_steps, mismatch_cells, worst_h


def _trajectory_run(
    u_bar: "jax.Array", mesh: "Mesh", thickness: "jax.Array", n_steps: int
) -> "Trajectory":
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.model import forward

    def recorded_velocity(
        _m: "Mesh",
        _config: None,
        state: "ModelState",
        _controls: "Controls",
        _dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        # dt = 1 yr from t0 = 0: t is the step index; record k drives step k+1.
        return state.with_(u_edge=u_bar[jnp.asarray(t, dtype=jnp.int32)])

    def observe(m: "Mesh", s: "ModelState") -> "dict[str, jax.Array]":
        iced = s.H > 0.0
        return {
            "volume": jnp.sum(s.H * m.area_cell),
            "area": jnp.sum(jnp.where(iced, m.area_cell, 0.0)),
            "hmax": s.H.max(),
            "H": s.H,
        }

    traj = forward(
        mesh,
        cast("Any", None),  # no process here consumes config
        ModelState(H=thickness[0], u_edge=jnp.zeros(mesh.n_edges)),
        Controls(),
        (recorded_velocity, continuity_process()),
        dt=1.0,
        n_steps=n_steps,
        observe=observe,
    )
    return traj


_RESTORE_BUNDLE = "mismipplus_8000m_restore10y_gl"


_RESTORE_RUN_DIR = "landice/mismipplus/spin_up/8000m/run_model"


_RESTORE_EXPECTATIONS = dict(
    # Prediction history: first run predicted ~1e-6 and measured 2.7e-1 — a
    # CONSTANT +0.2543 Gt/yr overcount, attributed (artifact series) to our
    # unconditional source application: MALI zeroes positive SMB over ice-free
    # ocean (mpas_li_advection.F:969), we deposited 0.3 m/yr onto open water
    # and "calved" it. Every H-level gate absorbed this silently (the extent
    # guards removed the phantom ice on both sides); only the flux comparison
    # could see it. With the application mask: 2.4e-16.
    rel_gate=1e-12,
    last_measured_rel=2.4e-16,
)


def check_restore(suite_bundle: Callable[[str], str]) -> None:
    """Holds the restore process's removed volume per step to MALI's calving flux.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    s = _restore_inputs(suite_bundle)

    flux = _restore_series(s)

    rel = _restore_report(flux, s)
    # Zero/non-zero pattern: restoration fires (non-zero side), and the
    # forcing-class amplitude has a positive derivative of removed mass.
    _restore_verdict(flux, rel, s)


def _restore_verdict(flux: types.SimpleNamespace, rel: float, s: types.SimpleNamespace) -> None:
    import jax

    assert flux.ours.max() > 0.1, "our restoration never fires — coverage lost"
    d_amp = float(jax.grad(lambda a: flux.removed_gt_yr(3, a))(1.0))
    assert d_amp > 0.0, "removed mass not differentiable-increasing in the amplitude"
    assert rel < s.exp["rel_gate"], (
        f"per-step restore flux disagrees with totalCalvingFlux by rel {rel:.3e} "
        f"(gate {s.exp['rel_gate']}) — attribute before touching the gate"
    )


def _restore_report(flux: types.SimpleNamespace, s: types.SimpleNamespace) -> float:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, "restore_flux_series.npz"), ours=flux.ours, mali=flux.theirs)

    rel = np.abs(flux.ours - flux.theirs).max() / max(flux.theirs.max(), 1e-300)
    print(
        f"\nrestore flux vs totalCalvingFlux, {s.n_steps} yr: ours max {flux.ours.max():.4f} "
        f"Gt/yr, MALI max {flux.theirs.max():.4f}, worst rel {rel:.3e}"
    )
    return rel


def _restore_series(s: types.SimpleNamespace) -> types.SimpleNamespace:
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.front import restore_calving_front_process

    def removed_gt_yr(k: int, amplitude: "float | jax.Array" = 1.0) -> "jax.Array":
        # MALI's SMB application mask (positive SMB zeroed over ice-free ocean;
        # stepping/loop.continuity_process has the full semantics + provenance).
        src = jnp.where(
            (s.thickness[k] <= 0.0) & (s.bed < s.cfg.sea_level) & (s.smb > 0.0), 0.0, s.smb
        )
        h_adv = continuity_step(s.mesh, s.thickness[k], s.u_bar[k], src, dt=1.0)
        proc = restore_calving_front_process(s.h_init, s.bed, amplitude=cast("float", amplitude))
        state = proc(
            s.mesh,
            s.cfg,
            ModelState(H=h_adv, u_edge=s.u_bar[k]),
            Controls(),
            1.0,
            cast("jax.Array", float(k)),
        )
        return jnp.sum((h_adv - state.H) * s.mesh.area_cell) * s.cfg.rho_ice / 1e12

    ours = np.array([float(removed_gt_yr(k)) for k in range(s.n_steps)])
    theirs = s.mali_flux[1 : s.n_steps + 1]
    return types.SimpleNamespace(ours=ours, removed_gt_yr=removed_gt_yr, theirs=theirs)


def _restore_inputs(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    from jaxmali.core.config import config_from_template

    exp = _RESTORE_EXPECTATIONS
    run = os.path.join(suite_bundle(_RESTORE_BUNDLE), *_RESTORE_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = config_from_template(run)
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as grid:
        fractions = grid["layerThicknessFractions"].values.squeeze()
        bed = grid["bedTopography"].values.squeeze().astype(np.float64)
        smb_field = grid["sfcMassBal"].values.squeeze()
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        thickness = jnp.asarray(ds["thickness"].values)
        u_iface = cast(
            "Any",
            edge_field_on_mesh(
                ds["normalVelocity"], file_edge_map(os.path.join(run, "landice_grid.nc"))
            ),
        ).values
    u_layer = 0.5 * (u_iface[:, :, :-1] + u_iface[:, :, 1:])
    u_bar = jnp.asarray((u_layer @ fractions) * SECONDS_PER_YEAR)
    smb = jnp.asarray(smb_field / cfg.rho_ice * SECONDS_PER_YEAR)
    with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
        mali_flux = gs["totalCalvingFlux"].values / 1e12  # kg/yr -> Gt/yr

    h_init = np.asarray(thickness[0])
    n_steps = thickness.shape[0] - 1
    return types.SimpleNamespace(
        exp=exp,
        mesh=mesh,
        cfg=cfg,
        bed=bed,
        thickness=thickness,
        u_bar=u_bar,
        smb=smb,
        mali_flux=mali_flux,
        h_init=h_init,
        n_steps=n_steps,
    )


def check_budget() -> None:
    """Holds MALI's mass budget closed, its live terms the ones the model composes."""
    census, dV = _budget_census()
    # `groundingLine*Flux` are internal-transfer diagnostics, not budget terms:
    # ice crossing the grounding line stays in the domain.
    booked = _budget_verdict(census, dV)
    _budget_write(dV, booked, census)


def _budget_write(dV: float, booked: float, census: dict[str, float]) -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "mali_mass_budget_census.json"), "w") as fh:
        json.dump({"dV_m3": dV, "booked_m3": booked, "terms_m3": census}, fh, indent=2)


def _budget_verdict(census: dict[str, float], dV: float) -> float:
    LIVE = ("totalSfcMassBal", "totalBasalMassBal", "totalCalvingFlux")
    DEAD = (
        "totalFaceMeltingFlux",
        "totalChannelMelt",
        "totalBasalMeltInput",
        "totalExternalWaterInput",
        "totalDistWaterFluxMarineMargin",
        "totalDistWaterFluxTerrestrialMargin",
        "totalChnlWaterFluxMarineMargin",
        "totalChnlWaterFluxTerrestrialMargin",
    )
    for k in LIVE + DEAD + ("totalGroundedBasalMassBal", "totalFloatingBasalMassBal"):
        assert k in census, f"{k} absent from the mass-flux census — the reference changed shape"
    for k in DEAD:
        assert census[k] == 0.0, (
            f"{k} is NON-ZERO ({census[k]:.5e} m3) in the staged reference — a mass term our "
            "model does not compose is live, so the sweep no longer covers this run"
        )
    # The two basal halves must sum to the total MALI books, or the grounded/floating split we read
    # is not the split MALI keeps.
    halves = census["totalGroundedBasalMassBal"] + census["totalFloatingBasalMassBal"]
    assert abs(halves - census["totalBasalMassBal"]) < 1e-6 * abs(census["totalBasalMassBal"])
    # Coverage: every live term must matter against the volume change.
    for k in LIVE:
        assert abs(census[k]) > 0.1 * abs(dV), (
            f"{k} is only {abs(census[k]) / abs(dV):.3f} of the volume change — this fixture "
            "cannot show that the budget is carried by the terms it names"
        )
    assert abs(census["totalGroundedBasalMassBal"]) > 1e-4 * abs(dV), (
        "the grounded basal melt is negligible in the staged reference — the term the record "
        "turns on cannot be seen here"
    )
    booked = census["totalSfcMassBal"] + census["totalBasalMassBal"] - census["totalCalvingFlux"]
    scale = max(abs(census[k]) for k in LIVE)
    assert abs(booked - dV) < 1e-9 * scale, (
        f"MALI's own budget does not close: booked {booked:.6e} m3 against dV {dV:.6e}, "
        f"residual {booked - dV:.6e} ({abs(booked - dV) / scale:.3e} of the largest term). "
        "Using its books as the reference decomposition is not licensed."
    )
    return booked


def _budget_census() -> tuple[dict[str, float], float]:
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    gpath = os.path.join(
        REFERENCE_DIR, "production", "hist_08", "output", "mali_full", "globalStats.nc"
    )
    if not os.path.exists(gpath):
        pytest.skip("hist_08 mali_full/globalStats.nc not staged (large-instance gate)")
    RHO_ICE = 910.0
    with xr.open_dataset(gpath, decode_timedelta=False) as ds:
        dt_yr = np.asarray(ds["deltat"].values).ravel() / SECONDS_PER_YEAR
        vol = np.asarray(ds["totalIceVolume"].values).ravel()
        census = {
            v: float((np.asarray(ds[v].values).ravel()[1:] * dt_yr[1:]).sum() / RHO_ICE)
            for v in ds.data_vars
            if "kg" in str(ds[v].attrs.get("units", "")).lower()
        }
    assert len(census) >= 12, (
        f"only {len(census)} mass-flux fields found by the units census — a units-attribute "
        "rename would empty this and the row would pass vacuously"
    )
    dV = float(vol[-1] - vol[0])
    return cast("tuple[dict[str, float], float]", (census, dV))
