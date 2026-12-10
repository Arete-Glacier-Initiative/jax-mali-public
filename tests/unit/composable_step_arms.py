"""The composable-step rows' rig and arms (`test_composable_step`).

The composer's rig and namelist, and the arms of the thermal, basal-melt and accumulation
rows: the column solves, the composed step with and without accumulation and the
depth-reversing column; and each wrapped row's body, which the row runs.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np

from jaxmali.core.config import Config, config_from_namelist
from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import (
    synthetic_planar_mesh,
    uniform_flow_on_edges,
)
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from typing import Any

    import jax


def composer_rig() -> tuple:
    """The composer rows' rig: a mesh, a marine bed, a uniform velocity and a zero SMB.

    Returns:
        ``(mesh, bed, vel, smb)``.
    """
    mesh = synthetic_planar_mesh(6, 5)
    bed = np.full(mesh.n_cells, -50.0)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))

    def smb(t: float) -> jnp.ndarray:
        return jnp.zeros(mesh.n_cells)

    return mesh, bed, vel, smb


HARD_FO_MODES = {
    # the composer rows assert MALI's boolean membership semantics, so the
    # process-side FO modes pin 'none' (the FO-owned channel)
    "front_maintenance_smoothing": "none",
    "bmb_flotation_smoothing": "none",
}


def cfg_lines(**overrides: str) -> str:
    """The rows' namelist, MALI's densities and flow law with the overrides given.

    Args:
        **overrides: Options by MALI's name, each with its namelist value.

    Returns:
        The namelist text.
    """
    base = {
        "config_ice_density": "910.0",
        "config_ocean_density": "1028.0",
        "config_dynamic_thickness": "10.0",
        "config_default_flowParamA": "3.17e-24",
        "config_flowLawExponent": "3.0",
    }
    base.update(overrides)
    return "\n".join(f"{k} = {v}" for k, v in base.items())


def check_thermal_boundary_field_provenance_is_the_configs() -> None:
    """The boundary fields' source options resolve in energy's own resolver."""
    import pytest

    from jaxmali.conservation.energy import temperature_process_from_config

    mesh, _, _, _ = composer_rig()
    n_layers = 4
    base_thermal = dict(
        layer_fractions=np.full(n_layers, 1.0 / n_layers),
        layer_velocity_fn=lambda m, s, c, t: jnp.zeros((n_layers, m.n_edges)),
        surface_air_temperature=np.full(mesh.n_cells, 263.15),
        basal_heat_flux=np.full(mesh.n_cells, 0.05),
    )

    # 'constant' for both: the config's values build the fields
    cfg_const = config_from_namelist(
        cfg_lines(
            config_thermal_solver="'temperature'",
            config_surface_air_temperature_source="'constant'",
            config_surface_air_temperature_value="260.0",
            config_basal_heat_flux_source="'constant'",
            config_basal_heat_flux_value="0.042",
        )
    )
    th = {k: v for k, v in base_thermal.items() if not k.startswith(("surface", "basal"))}

    # `smb_fn` is supplied throughout this row because the resolver refuses
    # without it on the `config_smb_source = 'file'` path (the mass balance
    # applied to the layered tracer is an obligation of the thermal option, and a
    # composition that cannot meet it raises rather than silently running a
    # three-operation model). This row is about boundary-field provenance, so the
    # source is a fixture detail here and its own refusal is
    # `test_the_thermal_resolver_refuses_when_it_cannot_meet_its_mass_balance_obligation`.
    def _smb(t: float) -> jnp.ndarray:
        return jnp.zeros(mesh.n_cells)

    proc = temperature_process_from_config(
        mesh, cfg_const, thermal=th, smb_fn=cast("Callable[[jax.Array], jax.Array] | None", _smb)
    )
    assert proc is not None and cast("Any", proc).conservation_position == 0

    # supplying the field under 'constant' refuses — a dict override could
    # silently disagree with the namelist
    with pytest.raises(ValueError, match="surface_air_temperature"):
        temperature_process_from_config(
            mesh,
            cfg_const,
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", _smb),
            thermal={**th, "surface_air_temperature": base_thermal["surface_air_temperature"]},
        )

    # 'file' (the Registry default) demands the field, naming its option
    cfg_file = config_from_namelist(cfg_lines(config_thermal_solver="'temperature'"))
    missing_geo = {k: v for k, v in base_thermal.items() if k != "basal_heat_flux"}
    with pytest.raises(NotImplementedError, match="config_basal_heat_flux_source"):
        temperature_process_from_config(
            mesh,
            cfg_file,
            thermal=missing_geo,
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", _smb),
        )

    # 'lapse' refuses by name
    cfg_lapse = config_from_namelist(
        cfg_lines(
            config_thermal_solver="'temperature'",
            config_surface_air_temperature_source="'lapse'",
        )
    )
    with pytest.raises(NotImplementedError, match="config_surface_air_temperature_source"):
        temperature_process_from_config(
            mesh,
            cfg_lapse,
            thermal=dict(base_thermal),
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", _smb),
        )

    # 'none' composes nothing — the resolver returns None, never a stub
    cfg_none = config_from_namelist(cfg_lines())
    assert (
        temperature_process_from_config(
            mesh,
            cfg_none,
            thermal=None,
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", _smb),
        )
        is None
    )


def check_the_composed_bmb_reaches_the_equation_as_grounded_PLUS_floating() -> None:
    """The composer's BMB closure delivers grounded plus floating basal melt to the equation."""
    import jax.numpy as jnp
    import numpy as np
    import pytest

    from jaxmali.core.state import ModelState
    from jaxmali.model import compose_from_config

    mesh, bed, vel, smb = composer_rig()
    dt = 0.25
    # A deep bed so every iced cell floats, plus a strip of ice-free ocean.
    # The strip is not decoration: `mismip_bmb_provider` gates its law on
    # `connected_ocean_mask`, whose flood fill seeds on (H <= 0 & bed < sl), so
    # an all-iced fixture leaves the floating term identically zero and the
    # additivity below would be satisfied by a closure that drops it. The
    # coverage assert on `f_alone` is what catches exactly that.
    bed = np.full(mesh.n_cells, -900.0)
    # 600 m, not 100: the 'mismip' law carries `max(Z0 - z_draft, 0)` with
    # Z0 = -100 m, so a column whose draft is shallower than 100 m melts at
    # exactly zero and the fixture is blind again. 600 m drafts to -531 m.
    h_np = np.full(mesh.n_cells, 600.0)
    h_np[:6] = 0.0
    h0 = jnp.asarray(h_np)
    iced = h_np > 0.0
    grounded = jnp.full(mesh.n_cells, -3.0)  # m/yr, the thermal column's own

    def _cfg(calc_bmb: str, float_law: str) -> Config:
        return config_from_namelist(
            fo_modes=HARD_FO_MODES,
            text=cfg_lines(
                config_thermal_solver="'temperature'",
                config_thermal_calculate_bmb=calc_bmb,
                config_basal_mass_bal_float=float_law,
            ),
        )

    n_layers = 4
    thermal = dict(
        layer_fractions=np.full(n_layers, 1.0 / n_layers),
        layer_velocity_fn=lambda m, s, c, t: jnp.zeros((n_layers, m.n_edges)),
        surface_air_temperature=np.full(mesh.n_cells, 263.15),
        basal_heat_flux=np.full(mesh.n_cells, 0.05),
    )

    def _volume_moved(calc_bmb: str, float_law: str) -> float:
        procs = compose_from_config(
            mesh,
            _cfg(calc_bmb, float_law),
            solver=vel,
            bed_topography=bed,
            smb_fn=smb,
            thermal=dict(thermal),
        )
        cont = [p for p in procs if p.__qualname__.split(".")[0] == "continuity_process"]
        assert len(cont) == 1, f"expected one continuity process, got {len(cont)}"
        # u_edge = 0: transport contributes exactly zero, so the volume moved is
        # the applied source. `thermal_bmb` is supplied rather than solved —
        # this row is about the closure that consumes it.
        st = ModelState(
            H=h0,
            u_edge=jnp.zeros(mesh.n_edges),
            solver_seed=None,
            thermal_bmb=grounded,
            thermal_bmb_undrained=grounded,
        )
        out = cont[0](mesh, _cfg(calc_bmb, float_law), st, None, dt, cast("jax.Array", 0.0))
        return float(np.sum((np.asarray(out.H) - np.asarray(h0)) * np.asarray(mesh.area_cell)))

    _assert_the_composed_bmb_is_grounded_plus_floating(_volume_moved, dt, grounded, iced, mesh)
    # And the composer refuses rather than silently dropping when the state
    # cannot supply the term the namelist turned on.
    procs = compose_from_config(
        mesh,
        _cfg(".true.", "'mismip'"),
        solver=vel,
        bed_topography=bed,
        smb_fn=smb,
        thermal=dict(thermal),
    )
    cont = [p for p in procs if p.__qualname__.split(".")[0] == "continuity_process"][0]
    bare = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), solver_seed=None)
    with pytest.raises(ValueError, match="thermal_bmb"):
        cont(mesh, _cfg(".true.", "'mismip'"), bare, None, dt, cast("jax.Array", 0.0))


def _assert_the_composed_bmb_is_grounded_plus_floating(
    _volume_moved: Callable[[str, str], float],
    dt: float,
    grounded: jnp.ndarray,
    iced: np.ndarray,
    mesh: Mesh,
) -> None:
    """Assert the four arms' volumes add: grounded plus floating, each drop exactly its own term.

    Args:
        _volume_moved: The volume one composed step moves, by the two basal options' values.
        dt: The step, in years.
        grounded: The state's ``thermal_bmb``, per cell, in m/yr.
        iced: The iced cells.
        mesh: The rig's mesh.
    """
    import numpy as np

    v_both = _volume_moved(".true.", "'mismip'")
    v_float_only = _volume_moved(".false.", "'mismip'")
    v_grounded_only = _volume_moved(".true.", "'none'")
    v_neither = _volume_moved(".false.", "'none'")

    # Coverage asserted first: both terms must be individually non-trivial, or
    # the additivity below is satisfied by zeros and this row cannot fail.
    g_alone = v_grounded_only - v_neither
    f_alone = v_float_only - v_neither
    assert abs(v_neither) < 1e-6, (
        f"with both basal sources off the step still moves {v_neither:.6e} m3 — "
        "the isolation is not clean and nothing below is attributable"
    )
    # Only the iced cells can give the term up: MALI caps ablation at the
    # available column and `continuity_process` reproduces that, so an ice-free
    # cell contributes exactly zero however large the rate is.
    expect_g = float(np.sum((np.asarray(grounded) * dt * np.asarray(mesh.area_cell))[iced]))
    assert abs(g_alone - expect_g) < 1e-6 * abs(expect_g), (
        f"the grounded term alone moved {g_alone:.6e} m3 against its own "
        f"{expect_g:.6e} — the closure is not delivering it verbatim"
    )
    assert abs(f_alone) > 1e-3 * abs(expect_g), (
        f"the floating law moved {f_alone:.6e} m3, negligible against the grounded "
        f"{expect_g:.6e} — this fixture cannot distinguish a closure that drops it"
    )

    # The identity: both configured => both applied, and additively.
    assert abs(v_both - (v_neither + g_alone + f_alone)) < 1e-6 * abs(v_both), (
        f"composed BMB moved {v_both:.6e} m3 against grounded+floating "
        f"{v_neither + g_alone + f_alone:.6e} — the closure is not the SUM of the two "
        "basal sources the namelist configures"
    )
    # Negative controls: each drop must be visible, and be exactly its own term.
    assert abs(v_both - v_float_only - g_alone) < 1e-6 * abs(v_both)
    assert abs(v_both - v_grounded_only - f_alone) < 1e-6 * abs(v_both)
    assert abs(v_both - v_float_only) > 1e-6 * abs(v_both), (
        "dropping config_thermal_calculate_bmb moved nothing — the row cannot fail "
        "on the defect it targets (the grounded melt)"
    )
    assert abs(v_both - v_grounded_only) > 1e-6 * abs(v_both), (
        "dropping config_basal_mass_bal_float moved nothing — the row cannot fail "
        "on the floating half"
    )


def check_the_drained_internal_melt_is_booked_the_way_MALI_books_it() -> None:
    """The composed temperature process books its column solve's grounded and drained melt."""
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.constants import GRAVITY, SECONDS_PER_YEAR
    from jaxmali.core.constants import (
        ICE_MELTING_POINT_PRESSURE_DEPENDENCE as PMP_PRESSURE_DEPENDENCE,
    )
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose_from_config

    col = _the_thick_warm_strain_heated_columns()
    fric = np.full(col.mesh.n_cells, 0.20)
    # Both basal classes, and the fixture refuses to be this gate without them (asserted below).
    # MALI's basal row is a three-way switch (temperature_matrix_elements:2333-2368): floating ->
    # Dirichlet, grounded at the pressure-melting point -> Dirichlet at Tpmp, otherwise a flux row.
    # On a frozen cell the flux row makes `bed_cond = -(fric + geo)` by construction, so
    # `netBasalFlux` is zero and `groundedBasalMassBal` is zero without any mask — which is the
    # reason an all-frozen fixture cannot gate the grounded melt at all. Half the columns are
    # therefore held at Tpmp.
    pmp_bed = -PMP_PRESSURE_DEPENDENCE * col.rho_ice * GRAVITY * col.H  # deg C
    at_pmp = np.zeros(col.mesh.n_cells, dtype=bool)
    at_pmp[: col.mesh.n_cells // 2] = True
    basal_t = np.where(at_pmp, pmp_bed + 273.15, 273.15 - 3.0)
    basal_w = np.full(col.mesh.n_cells, 1.0)

    # The reference the process must reproduce, taken from the column solve
    # itself rather than re-derived, so this row cannot drift from the solver.
    solve_kw = dict(
        temperature=jnp.asarray(col.T0),
        thickness=jnp.asarray(col.H),
        surface_air_temperature=jnp.asarray(col.air_t),
        heat_dissipation=jnp.asarray(col.q),
        basal_heat_flux=jnp.asarray(col.geo),
        basal_friction_flux=jnp.asarray(fric),
        basal_temperature=jnp.asarray(basal_t),
        basal_water_thickness=jnp.asarray(basal_w),
        floating_mask=jnp.zeros(col.mesh.n_cells, dtype=bool),
        layer_center_sigma=col.sc,
        layer_interface_sigma=col.si,
        dt_seconds=col.dt * SECONDS_PER_YEAR,
        rho_ice=col.rho_ice,
        rho_ocean=1028.0,
        thermal_thickness=10.0,
    )
    sol = _the_column_solve_with_its_coverage_asserted(at_pmp, col.mesh, col.rho_ice, solve_kw)
    procs = compose_from_config(
        col.mesh,
        sol.cfg,
        solver=col.vel,
        bed_topography=col.bed,
        smb_fn=col.smb,
        thermal=dict(
            layer_fractions=col.frac,
            # Zero layer velocity: the booking is what is under test, so the
            # temperature advection that follows the column solve is switched
            # off rather than left to move T between the two arms.
            layer_velocity_fn=lambda m, s, c, t: jnp.zeros((col.n_layers, m.n_edges)),
            heat_dissipation_fn=lambda m, s, c: jnp.asarray(col.q),
            basal_friction_flux_fn=lambda m, s, c: jnp.asarray(fric),
            floating_mask_fn=lambda m, s, c: jnp.zeros(m.n_cells, dtype=bool),
            surface_air_temperature=col.air_t,
            basal_heat_flux=col.geo,
        ),
    )
    thermal = [p for p in procs if p.__qualname__.split(".")[0] == "temperature_process"]
    assert len(thermal) == 1, f"expected one temperature process, got {len(thermal)}"
    st = ModelState(
        H=jnp.asarray(col.H),
        u_edge=jnp.zeros(col.mesh.n_edges),
        solver_seed=None,
        T=jnp.asarray(col.T0),
        basal_T=jnp.asarray(basal_t),
        basal_water=jnp.asarray(basal_w),
        thermal_bmb=jnp.zeros(col.mesh.n_cells),
        thermal_bmb_undrained=jnp.zeros(col.mesh.n_cells),
    )
    got = np.asarray(
        thermal[0](col.mesh, sol.cfg, st, None, col.dt, cast("jax.Array", 0.0)).thermal_bmb
    )
    # the process's booking of the column solve on the row's inputs, which the bank row holds to
    # MALI's basalMassBal
    expected_m_yr = np.asarray(
        cast("Any", thermal[0])
        .finish(col.mesh, sol.cfg, st, None, col.dt, 0.0, (sol.out, None), st.T)
        .thermal_bmb
    )

    ratio = float(got[0] / expected_m_yr[0])
    print(
        f"\nthermal_bmb booking: composed {got[0]:.6e} m/yr  booked {expected_m_yr[0]:.6e} m/yr"
        f"  ratio {ratio:.4f}  (drained {-sol.drained[0] / col.rho_ice * SECONDS_PER_YEAR:.3e},"
        f" grounded {sol.gbmb_kg[0] / col.rho_ice * SECONDS_PER_YEAR:.3e} m/yr)"
    )
    assert np.allclose(got, expected_m_yr, rtol=1e-12, atol=0.0), (
        f"the composed thermal_bmb is {got[0]:.6e} m/yr against the booking of its column solve "
        f"{expected_m_yr[0]:.6e} (ratio {ratio:.4f})"
    )


def _the_thick_warm_strain_heated_columns() -> types.SimpleNamespace:
    """The rig with thick, warm-based, strain-heated grounded columns and their layer geometry.

    Returns:
        ``H``, ``T0``, ``air_t``, ``bed``, ``dt``, ``frac``, ``geo``, ``mesh``, ``n_layers``, ``q``,
        ``rho_ice``, ``sc``, ``si``, ``smb``, ``vel``, by name.
    """
    import numpy as np

    mesh, bed, vel, smb = composer_rig()
    rho_ice, n_layers, dt = 910.0, 4, 0.5
    bed = np.full(mesh.n_cells, 100.0)  # above sea level: every column grounded
    frac = np.full(n_layers, 1.0 / n_layers)
    si = np.concatenate([[0.0], np.cumsum(frac)])
    sc = 0.5 * (si[:-1] + si[1:])

    # A thick, warm-based, strain-heated column — the configuration in which
    # both basal terms are alive at once. Thick, because the pressure-melting
    # point falls with thickness and the interior must be able to reach it;
    # heated in the bottom layer, because that is what MALI's own internal
    # capping drains; and with basal friction + geothermal set so the basal
    # energy budget itself is non-degenerate.
    H = np.full(mesh.n_cells, 1500.0)
    T0 = np.full((n_layers, mesh.n_cells), 273.15 - 1.0)
    q = np.zeros((n_layers, mesh.n_cells))
    q[-1, :] = 3.0e-7  # deg/s in the basal layer
    air_t = np.full(mesh.n_cells, 273.15 - 20.0)
    geo = np.full(mesh.n_cells, 0.05)
    return types.SimpleNamespace(
        H=H,
        T0=T0,
        air_t=air_t,
        bed=bed,
        dt=dt,
        frac=frac,
        geo=geo,
        mesh=mesh,
        n_layers=n_layers,
        q=q,
        rho_ice=rho_ice,
        sc=sc,
        si=si,
        smb=smb,
        vel=vel,
    )


def _the_column_solve_with_its_coverage_asserted(
    at_pmp: np.ndarray, mesh: Mesh, rho_ice: float, solve_kw: dict
) -> types.SimpleNamespace:
    """The column solve, its coverage asserted (both basal terms live), and the thermal config.

    Args:
        at_pmp: The columns held at the pressure-melting point.
        mesh: The rig's mesh.
        rho_ice: The ice density, in kg m^-3.
        solve_kw: The column solve's inputs, by keyword.

    Returns:
        ``cfg``, ``drained``, ``gbmb_kg``, ``out``, by name.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.energy import vertical_temperature_solve

    out = vertical_temperature_solve(**solve_kw)
    gbmb_kg = np.asarray(out["grounded_basal_mass_bal"])  # kg m^-2 s^-1
    drained = np.asarray(out["drained_internal_melt_rate"]).sum(0)  # m s^-1

    # Coverage, asserted before the verdict. This row can only fail on the drained term's scaling if
    # the drained term is (a) nonzero and (b) not negligible against the grounded one — otherwise
    # the identity below is satisfied by a factor applied to zero.
    assert np.all(drained > 0.0), (
        f"the internal PMP capping never fired (max drained {drained.max():.3e} m/s) "
        "— this fixture cannot fail on the drained term's units and must not be "
        "used as its gate"
    )
    assert at_pmp.any() and (~at_pmp).any(), "the fixture must carry BOTH basal classes"
    assert np.all(gbmb_kg[at_pmp] != 0.0), (
        f"the grounded basal energy budget is identically zero on the PMP columns "
        f"(gbmb {gbmb_kg[at_pmp][0]:.3e} kg/m2/s) — with only one live term the row "
        "degenerates to a scale check on that term and cannot separate the two"
    )
    assert np.all(gbmb_kg[~at_pmp] == 0.0), (
        "a FROZEN column emitted grounded basal melt — MALI's flux row balances the "
        "basal budget there by construction, so a nonzero value means "
        "the basal switch itself is wrong and this row's reference is not MALI's"
    )
    # The frictional half must be live (a gate's configuration is part of its coverage, and this is
    # the hole `test_temperature_evolution.py` leaves: it gates the same term on a velocity-'none'
    # fixture where basal friction is identically zero). Re-solve with friction removed and
    # require the melt to move.
    gbmb_nofric = np.asarray(
        vertical_temperature_solve(**{**solve_kw, "basal_friction_flux": jnp.zeros(mesh.n_cells)})[
            "grounded_basal_mass_bal"
        ]
    )
    fric_share = float(
        np.abs(gbmb_kg[at_pmp] - gbmb_nofric[at_pmp]).max() / np.abs(gbmb_kg[at_pmp]).max()
    )
    assert fric_share > 0.1, (
        f"removing basal friction changes the grounded melt by {fric_share:.2e} of "
        "itself — the FRICTIONAL half of the basal energy budget is inert on this "
        "fixture and it must not be used to gate it"
    )
    share = float(np.abs(drained[at_pmp] / rho_ice).max() / np.abs(gbmb_kg[at_pmp] / rho_ice).max())
    assert share > 1.0e-3, (
        f"drained melt is {share:.2e} of the grounded term — too small for the "
        "identity below to discriminate its scaling"
    )

    cfg = config_from_namelist(
        fo_modes=HARD_FO_MODES,
        text=cfg_lines(
            config_thermal_solver="'temperature'",
            config_thermal_calculate_bmb=".true.",
            config_basal_mass_bal_float="'none'",
            config_ice_density=f"{rho_ice}",
        ),
    )
    return types.SimpleNamespace(cfg=cfg, drained=drained, gbmb_kg=gbmb_kg, out=out)


def the_composed_step_without_and_with_accumulation() -> types.SimpleNamespace:
    """The composed temperature step on an inert-advection column, without and with accumulation.

    Returns:
        ``H``, ``T_off``, ``T_on``, ``acc_rate``, ``air``, ``davg_off``, ``dt``, ``frac``, ``mesh``,
        by name.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.state import ModelState
    from jaxmali.model import compose_from_config

    mesh, bed, vel, _smb = composer_rig()
    n_layers, dt = 5, 1.0
    bed = np.full(mesh.n_cells, 100.0)  # grounded, above sea level
    frac = np.full(n_layers, 1.0 / n_layers)
    H = np.full(mesh.n_cells, 1000.0)
    T0 = np.full((n_layers, mesh.n_cells), 273.15 - 10.0)  # -10 degC ice
    air = np.full(mesh.n_cells, 273.15 - 40.0)  # -40 degC air: new ice is cold
    acc_rate = 0.5  # m ice/yr of accumulation

    def _run(smb_value: float) -> np.ndarray:
        cfg = config_from_namelist(
            fo_modes=HARD_FO_MODES,
            text=cfg_lines(
                config_thermal_solver="'temperature'",
                config_thermal_calculate_bmb=".false.",
                config_basal_mass_bal_float="'none'",
            ),
        )
        procs = compose_from_config(
            mesh,
            cfg,
            solver=vel,
            bed_topography=bed,
            smb_fn=cast(
                "Callable[..., jax.Array]", lambda t, _v=smb_value: jnp.full(mesh.n_cells, _v)
            ),
            thermal=dict(
                layer_fractions=frac,
                # Zero layer velocity: advection is inert, so the only thing that
                # can move T between the two arms is the mass-balance coupling.
                layer_velocity_fn=lambda m, s, c, t: jnp.zeros((n_layers, m.n_edges)),
                surface_air_temperature=air,
                basal_heat_flux=np.zeros(mesh.n_cells),
            ),
        )
        therm = [p for p in procs if p.__qualname__.split(".")[0] == "temperature_process"]
        assert len(therm) == 1, f"expected one temperature process, got {len(therm)}"
        st = ModelState(
            H=jnp.asarray(H),
            u_edge=jnp.zeros(mesh.n_edges),
            solver_seed=None,
            T=jnp.asarray(T0),
            basal_T=jnp.full(mesh.n_cells, 273.15 - 10.0),
            basal_water=jnp.zeros(mesh.n_cells),
        )
        return np.asarray(therm[0](mesh, cfg, st, None, dt, cast("jax.Array", 0.0)).T)

    T_off = _run(0.0)
    T_on = _run(acc_rate)
    davg_off = (T_off * frac[:, None]).sum(0)
    return types.SimpleNamespace(
        H=H,
        T_off=T_off,
        T_on=T_on,
        acc_rate=acc_rate,
        air=air,
        davg_off=davg_off,
        dt=dt,
        frac=frac,
        mesh=mesh,
    )


def the_depth_reversing_layered_column() -> types.SimpleNamespace:
    """A layered state on a depth-reversing column, with the rig's solver, bed and thermal inputs.

    Returns:
        ``H``, ``air_t``, ``bed``, ``frac``, ``geo``, ``mesh``, ``smb``, ``st``, ``u_bar``, ``vel``,
        by name.
    """
    mesh, bed, vel, smb = composer_rig()
    n_layers = 3
    frac = np.array([0.2, 0.5, 0.3])
    rng = np.random.default_rng(21)
    H = jnp.asarray(400.0 + 50.0 * rng.random(mesh.n_cells))
    base = np.asarray(uniform_flow_on_edges(mesh, 40.0, 15.0))
    u_lay = jnp.asarray(np.stack([base, -0.5 * base, 0.8 * base]))  # depth reversal
    u_bar = jnp.asarray((frac[:, None] * np.asarray(u_lay)).sum(axis=0))
    air_t = np.full(mesh.n_cells, 260.0)
    geo = np.full(mesh.n_cells, 0.05)
    st = ModelState(
        H=H,
        u_edge=u_bar,
        u_layer=u_lay,
        T=jnp.asarray(np.full((n_layers, mesh.n_cells), 260.0)),
        basal_T=jnp.asarray(np.full(mesh.n_cells, 265.0)),
        basal_water=jnp.zeros(mesh.n_cells),
        thermal_bmb=jnp.zeros(mesh.n_cells),
        thermal_bmb_undrained=jnp.zeros(mesh.n_cells),
    )
    return types.SimpleNamespace(
        H=H,
        air_t=air_t,
        bed=bed,
        frac=frac,
        geo=geo,
        mesh=mesh,
        smb=smb,
        st=st,
        u_bar=u_bar,
        vel=vel,
    )
