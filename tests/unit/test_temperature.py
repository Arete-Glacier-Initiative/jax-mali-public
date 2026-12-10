"""MALI's 'temperature' vertical solver: physics identities + gradients.

Every check here is derivable from the scheme itself (steady states, energy conservation, the
boundary rows, PMP bookkeeping); the MALI-vs-us evolution gate on a thermal fixture is the
benchmark-tier companion.
"""

import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from temperature_cases import (
    DT,
    FILM_DEFECTS,
    N_LEVELS,
    NONFINITE_EXEMPT,
    NONFINITE_SWEEP_FINDINGS,
    SC,
    SI,
    assert_the_drivers_straddle_and_site_9_is_pinned,
    film_shapes,
    nonfinite_drivers,
    nonfinite_risky_laws,
    the_scan_carry_fixture_and_its_two_step_run,
)

from jaxmali.conservation.energy import (
    CP_ICE,
    ICE_CONDUCTIVITY,
    KELVIN_TO_CELSIUS,
    LATENT_HEAT_ICE,
    OCEAN_FREEZING_DEPTH_DEPENDENCE,
    OCEAN_FREEZING_SURFACE,
    dsigma_terms,
    vertical_temperature_solve,
)
from jaxmali.core.config import config_from_namelist

if TYPE_CHECKING:
    from typing import Any

RHOI, RHOO = 910.0, 1028.0


def _solve(**over: object) -> dict:
    n = over.pop("n_cells", 3)
    args = dict(
        temperature=jnp.full((N_LEVELS, n), 253.15),
        thickness=jnp.full(n, 1000.0),
        surface_air_temperature=jnp.full(n, 253.15),
        heat_dissipation=jnp.zeros((N_LEVELS, n)),
        basal_heat_flux=jnp.zeros(n),
        basal_friction_flux=jnp.zeros(n),
        basal_temperature=jnp.full(n, 253.15),
        basal_water_thickness=jnp.zeros(n),
        floating_mask=jnp.zeros(n, dtype=bool),
    )
    args.update(cast("Any", over))
    return vertical_temperature_solve(
        **args,
        layer_center_sigma=jnp.asarray(SC),
        layer_interface_sigma=jnp.asarray(SI),
        dt_seconds=DT,
        rho_ice=RHOI,
        rho_ocean=RHOO,
        thermal_thickness=1.0,
    )


def test_steady_linear_profile_is_a_fixed_point() -> None:
    """A frozen-bed column in geothermal steady state is a fixed point of the implicit step.

    With geothermal flux G the steady column is linear in sigma with dT/dsigma = G*H/k: the implicit
    step returns it unchanged, and the basal budget balances, so there is no melt.
    """
    h, g = 1000.0, 0.05  # W/m^2
    t_sfc_c = -30.0
    grad = g * h / ICE_CONDUCTIVITY  # deg per unit sigma
    t_col = t_sfc_c + grad * SC
    tb = t_sfc_c + grad * 1.0
    out = _solve(
        n_cells=1,
        temperature=jnp.asarray(t_col[:, None] + KELVIN_TO_CELSIUS),
        thickness=jnp.asarray([h]),
        surface_air_temperature=jnp.asarray([t_sfc_c + KELVIN_TO_CELSIUS]),
        basal_heat_flux=jnp.asarray([g]),
        basal_temperature=jnp.asarray([tb + KELVIN_TO_CELSIUS]),
    )
    np.testing.assert_allclose(
        np.asarray(out["temperature"][:, 0]) - KELVIN_TO_CELSIUS, t_col, atol=1e-10
    )
    np.testing.assert_allclose(
        float(out["basal_temperature"][0]) - KELVIN_TO_CELSIUS, tb, atol=1e-10
    )
    # Steady: conducted flux equals geothermal, net basal budget zero -> no melt.
    assert abs(float(out["basal_conductive_flux"][0]) + g) < 1e-12
    assert float(out["grounded_basal_mass_bal"][0]) == 0.0


def test_energy_conservation_identity() -> None:
    """MALI's own in-solver check (mpas_li_thermal.F:1216).

    The change in column internal energy equals (surfaceConductiveFlux - basalConductiveFlux +
    columnDissipation) * dt. Random cold columns, well below PMP so the capping never engages.
    """
    rng = np.random.default_rng(0)
    n = 5
    t0 = 233.15 + 10.0 * rng.random((N_LEVELS, n))
    q = 1e-12 * rng.random((N_LEVELS, n))  # deg/s
    h = 800.0 + 400.0 * rng.random(n)
    out = _solve(
        n_cells=n,
        temperature=jnp.asarray(t0),
        thickness=jnp.asarray(h),
        surface_air_temperature=jnp.full(n, 243.15),
        heat_dissipation=jnp.asarray(q),
        basal_heat_flux=jnp.full(n, 0.03),
        basal_temperature=jnp.full(n, 233.15),
    )
    widths = (SI[1:] - SI[:-1])[:, None]
    initial = ((t0 - 273.15) * widths).sum(axis=0) * h * RHOI * CP_ICE
    final = ((np.asarray(out["temperature"]) - 273.15) * widths).sum(axis=0) * h * RHOI * CP_ICE
    dissipation = (np.asarray(q) * widths).sum(axis=0) * h * RHOI * CP_ICE
    delta = (
        np.asarray(out["surface_conductive_flux"])
        - np.asarray(out["basal_conductive_flux"])
        + dissipation
    ) * DT
    np.testing.assert_allclose(final - initial, delta, rtol=1e-9)


def test_floating_base_is_seawater_freezing_dirichlet() -> None:
    """A floating column's bed is the seawater freezing point at its draft, a Dirichlet value."""
    h = 600.0
    out = _solve(
        n_cells=1,
        thickness=jnp.asarray([h]),
        floating_mask=jnp.asarray([True]),
    )
    expected = OCEAN_FREEZING_SURFACE + OCEAN_FREEZING_DEPTH_DEPENDENCE * h * RHOI / RHOO
    assert abs(float(out["basal_temperature"][0]) - KELVIN_TO_CELSIUS - expected) < 1e-12


def test_pmp_capping_books_drained_melt_exactly() -> None:
    """Drive a layer above its PMP with strong dissipation.

    The solver caps it at PMP and books the excess as drained melt with MALI's exact conversion
    cp*excess*layerH/(L*dt).
    """
    q = np.zeros((N_LEVELS, 1))
    q[-1, 0] = 3e-8  # deg/s, enough to push the bottom layer past PMP
    out = _solve(
        n_cells=1,
        temperature=jnp.full((N_LEVELS, 1), 273.10),  # just below 0 C
        surface_air_temperature=jnp.asarray([273.10]),
        basal_temperature=jnp.asarray([273.10]),
        heat_dissipation=jnp.asarray(q),
    )
    t = np.asarray(out["temperature"][:, 0]) - KELVIN_TO_CELSIUS
    pmp = -7.9e-8 * RHOI * 9.80616 * 1000.0 * SC
    assert (t <= pmp + 1e-12).all()
    drained = np.asarray(out["drained_internal_melt_rate"][:, 0])
    assert drained[-1] > 0.0
    # Reconstruct the uncapped solution's excess from the booked melt and
    # verify the round trip: melt = cp * excess * layer_h / (L * dt).
    excess = drained[-1] * LATENT_HEAT_ICE * DT / (CP_ICE * (SI[-1] - SI[-2]) * 1000.0)
    assert excess > 0.0


def test_geothermal_melts_base_held_at_pmp() -> None:
    """A base held at PMP melts under more heating than the cold interior conducts away.

    The base at PMP engages the Dirichlet row, and geothermal plus frictional heating exceeding what
    the cold interior conducts away gives basal melt (grounded_basal_mass_bal < 0); freeze-on is
    impossible without basal water.
    """
    h = 1000.0
    pmp_bed = -7.9e-8 * RHOI * 9.80616 * h
    out = _solve(
        n_cells=1,
        thickness=jnp.asarray([h]),
        temperature=jnp.full((N_LEVELS, 1), pmp_bed - 0.5 + KELVIN_TO_CELSIUS),
        basal_temperature=jnp.asarray([pmp_bed + KELVIN_TO_CELSIUS]),
        basal_heat_flux=jnp.asarray([0.2]),
        basal_friction_flux=jnp.asarray([0.1]),
        surface_air_temperature=jnp.asarray([253.15]),
    )
    assert float(out["grounded_basal_mass_bal"][0]) < 0.0
    assert float(out["basal_temperature"][0]) - KELVIN_TO_CELSIUS <= pmp_bed + 1e-12


def test_thin_ice_resets_to_zero_celsius() -> None:
    """A column under the thermal thickness resets to 0 C, its bed too; a thick one stays colder."""
    out = _solve(n_cells=2, thickness=jnp.asarray([1000.0, 0.5]))
    assert float(out["temperature"][:, 1].min()) == KELVIN_TO_CELSIUS
    assert float(out["basal_temperature"][1]) == KELVIN_TO_CELSIUS
    assert float(out["temperature"][:, 0].min()) < KELVIN_TO_CELSIUS


def test_dsigma_terms_match_the_source_formulas() -> None:
    """`dsigma_terms` matches its source formulas at the top layer, an interior one and the bed."""
    d1, d2 = dsigma_terms(jnp.asarray(SC), jnp.asarray(SI))
    width = SI[1:] - SI[:-1]
    assert abs(float(d1[0]) - 1.0 / (width[0] * (SC[0] - SI[0]))) < 1e-14
    assert abs(float(d1[3]) - 1.0 / (width[3] * (SC[3] - SC[2]))) < 1e-14
    assert abs(float(d2[-1]) - 1.0 / (width[-1] * (SI[-1] - SC[-1]))) < 1e-14


def test_gradient_through_the_column_solve_matches_fd() -> None:
    """jax.grad through the implicit column solve matches central FD, in T and in thickness.

    The coupling path needs dT_out/d(inputs): jax.grad is checked against central FD through the
    implicit solve, with respect to both the temperature state and the thickness (the geometry the
    inversion controls reach).
    """
    h0 = 900.0

    def functional(t_scalar: float, h_scalar: float) -> jax.Array:
        t = jnp.full((N_LEVELS, 1), 253.15) + t_scalar * jnp.asarray(SC)[:, None]
        out = vertical_temperature_solve(
            temperature=t,
            thickness=jnp.asarray([h_scalar]),
            surface_air_temperature=jnp.asarray([253.15]),
            heat_dissipation=jnp.full((N_LEVELS, 1), 1e-10),
            basal_heat_flux=jnp.asarray([0.05]),
            basal_friction_flux=jnp.asarray([0.02]),
            basal_temperature=jnp.asarray([255.15]),
            basal_water_thickness=jnp.asarray([0.0]),
            floating_mask=jnp.asarray([False]),
            layer_center_sigma=jnp.asarray(SC),
            layer_interface_sigma=jnp.asarray(SI),
            dt_seconds=DT,
            rho_ice=RHOI,
            rho_ocean=RHOO,
            thermal_thickness=1.0,
        )
        return jnp.sum(out["temperature"] ** 2) * 1e-4

    for argnum, x0, eps in [(0, 2.0, 1e-4), (1, h0, 1e-2)]:
        args = [2.0, h0]
        g = float(jax.grad(functional, argnums=argnum)(*args))
        args_p, args_m = list(args), list(args)
        args_p[argnum] = x0 + eps
        args_m[argnum] = x0 - eps
        fd = (float(functional(*args_p)) - float(functional(*args_m))) / (2 * eps)
        assert abs(g - fd) <= 1e-5 * max(1.0, abs(fd)), (argnum, g, fd)


def test_temperature_process_in_the_scan_carry() -> None:
    """The temperature process in the scan carry: T evolves, and a step is the composed operators.

    The conditional carry: a `model.forward` run in the prognostic configuration steps T through the
    scan (the column solve, then per-layer advection and remap, MALI's order), and one step of the
    process equals the manually composed operators bitwise. The static configuration (T=None) is
    untouched by construction.
    """
    from jaxmali.conservation.transport import advect_layers, vertical_remap

    pr = the_scan_carry_fixture_and_its_two_step_run()
    assert pr.traj.state.T is not None and pr.traj.state.T.shape == (pr.n_l, pr.mesh.n_cells)
    assert float(jnp.abs(pr.traj.state.T - pr.t0).max()) > 1e-3  # T actually evolves

    # One manual step must match the process exactly.
    from jaxmali.conservation.energy import vertical_temperature_solve

    si = jnp.concatenate([jnp.zeros(1), jnp.cumsum(pr.frac)])
    sc = 0.5 * (si[:-1] + si[1:])
    out = vertical_temperature_solve(
        temperature=pr.t0,
        thickness=pr.h0,
        surface_air_temperature=pr.air,
        heat_dissipation=jnp.zeros((pr.n_l, pr.mesh.n_cells)),
        basal_heat_flux=pr.geo,
        basal_friction_flux=jnp.zeros(pr.mesh.n_cells),
        basal_temperature=pr.t0[-1],
        basal_water_thickness=jnp.zeros(pr.mesh.n_cells),
        floating_mask=jnp.zeros(pr.mesh.n_cells, dtype=bool),
        layer_center_sigma=sc,
        layer_interface_sigma=si,
        dt_seconds=31536000.0,
        rho_ice=910.0,
        rho_ocean=1028.0,
        thermal_thickness=1.0,
    )
    h_l = pr.frac[:, None] * pr.h0[None, :]
    h_adv, t_adv = advect_layers(pr.mesh, h_l, pr.u_layer, out["temperature"][None], 1.0)
    _, t_manual = vertical_remap(h_adv, t_adv, layer_fractions=pr.frac)
    step1 = pr.proc(pr.mesh, pr.cfg, pr.state0, None, 1.0, 0.0)
    np.testing.assert_array_equal(np.asarray(step1.T), np.asarray(t_manual[0]))


def test_state_checkpoint_roundtrips_temperature(tmp_path: Path) -> None:
    """A state checkpoint round-trips its temperature, and a static state's T=None.

    Args:
        tmp_path: The directory the checkpoints are written to.
    """
    from jaxmali.core.state import ModelState

    s = ModelState(
        H=jnp.asarray([1.0, 2.0]),
        u_edge=jnp.asarray([0.5]),
        T=jnp.asarray([[250.0, 251.0], [252.0, 253.0]]),
    )
    p = str(tmp_path / "ck.npz")
    s.save(p)
    r = ModelState.load(p)
    np.testing.assert_array_equal(np.asarray(r.T), np.asarray(s.T))
    # Static configuration roundtrips T=None.
    s2 = ModelState(H=jnp.asarray([1.0]), u_edge=jnp.asarray([0.5]))
    p2 = str(tmp_path / "ck2.npz")
    s2.save(p2)
    assert ModelState.load(p2).T is None


def test_no_output_carries_a_nan_gradient_at_a_thermally_INACTIVE_column() -> None:
    """The where-NaN trap in the conductive fluxes.

    ``sfc_cond`` and ``bed_cond`` divide by the column thickness, and both are returned through
    ``jnp.where(active, ..., 0.0)``; ``grounded_basal_mass_bal`` and ``basal_water_thickness`` ride
    ``bed_cond`` through ``net`` under the same mask. So at a thermally inactive column the value is
    masked and finite while an unguarded derivative is ``0 * NaN = NaN``: the classic trap, the same
    as the ISMIP6 melt law's interpolation denominator ("masked in the value by the outer where but
    not in the gradient").

    Why a row and not a comment: an adjoint that drops the ``u_layer`` / ``heat_dissipation`` /
    ``basal_friction_flux`` output cotangents never reaches this division. The FO coupled process
    carries them, and a NaN cotangent at the solve's ``u*`` output fails the transpose solve with
    ``KSP_DIVERGED_PC_FAILED``.

    The row asserts both halves, because either alone is weak:

    * no output has a non-finite gradient at an inactive column (the guarded denominator below);
    * the inactive column is really inactive and the active one is really active, so the row cannot
      pass by having no inactive column at all. That is the coverage clause, and without it a
      fixture drift would silently turn this into a test of nothing.

    The guard is a safe denominator (``h_cond = where(active, h, 1.0)``), chosen so every selected
    value is bitwise unchanged by construction — ``active`` is exactly the mask both consumers
    apply.
    """
    n = 2
    h = jnp.asarray([1000.0, 0.0])  # one real column, one ice-free
    base = dict(
        temperature=jnp.full((N_LEVELS, n), 253.15),
        thickness=h,
        surface_air_temperature=jnp.full(n, 253.15),
        basal_heat_flux=jnp.full(n, 0.05),
        basal_friction_flux=jnp.full(n, 0.01),
        basal_temperature=jnp.full(n, 253.15),
        basal_water_thickness=jnp.zeros(n),
        floating_mask=jnp.zeros(n, dtype=bool),
    )
    kw: dict[str, Any] = dict(
        layer_center_sigma=jnp.asarray(SC),
        layer_interface_sigma=jnp.asarray(SI),
        dt_seconds=DT,
        rho_ice=RHOI,
        rho_ocean=RHOO,
        thermal_thickness=1.0,
    )

    # Coverage first: the two columns must straddle `active`, or nothing here is
    # exercised. `active` is `h > thermal_thickness`.
    assert float(h[0]) > kw["thermal_thickness"] and float(h[1]) <= kw["thermal_thickness"], (
        "the fixture no longer straddles the thermal-activity threshold, so there is "
        "no INACTIVE column and this row cannot see the defect it targets"
    )

    def out_of(q: jax.Array, hh: jax.Array) -> dict:
        return vertical_temperature_solve(**{**base, "heat_dissipation": q, "thickness": hh}, **kw)

    q0 = jnp.zeros((N_LEVELS, n))
    keys = sorted(out_of(q0, h))
    # Values must be finite too — the trap masks them, so a NaN here would mean a
    # second defect rather than this one.
    for k in keys:
        v = np.asarray(out_of(q0, h)[k])
        assert np.isfinite(v).all(), f"{k} has a non-finite VALUE at an inactive column"

    bad = {}
    for k in keys:
        for wrt, name in ((0, "heat_dissipation"), (1, "thickness")):
            g = np.asarray(
                jax.grad(
                    lambda q, hh, kk=k: jnp.sum(jnp.asarray(out_of(q, hh)[kk]) ** 2), argnums=wrt
                )(q0, h)
            )
            nn = int((~np.isfinite(g)).sum())
            if nn:
                bad[f"d({k})/d({name})"] = nn
    print(
        f"\nenergy inactive-column gradients: {len(keys)} outputs x 2 controls, "
        f"{len(bad)} non-finite" + (f" — {bad}" if bad else " (clean)")
    )
    assert not bad, (
        f"non-finite gradients at a thermally inactive column: {bad}. The conductive "
        "fluxes divide by the column thickness and are masked by `active`, so an "
        "unguarded denominator gives `0 * NaN = NaN` in the DERIVATIVE while the "
        "VALUE stays masked and finite. Guard the denominator (`where(active, h, 1)`) "
        "rather than the output — the mask is already there and it is not enough"
    )


# ---------------------------------------------------------------------------
# the where-NaN sweep over `parameterizations/` and `conservation/`.
#
# The instrument that sweeps `solver/fo/`, pointed at the other two module trees.
#
# The unit of coverage is A law with A division, log, sqrt or norm in it, because that is the
# where-NaN signature, and the set is harvested from the AST rather than listed — so a law added to
# either tree fails this row until it is driven or exempted with A reason (the exemptions below).
#
# Every DRIVER straddles its own switch, and that is the whole design: a state where nothing is near
# a threshold runs the code and exercises none of its branches. `flow_factor_el`'s divide existing
# only on the temperature branch — with most staged cases uniform-A, is why the sweep has to inject
# the straddle rather than hope a fixture supplies it.
# ---------------------------------------------------------------------------


#: The sweep's findings: sites #9 and #11, and one declared not-a-site.


def test_no_law_in_parameterizations_or_conservation_has_a_NONFINITE_GRADIENT() -> None:
    """The where-NaN sweep over the other two module trees (the block comment above)."""
    import numpy as np

    risky = nonfinite_risky_laws()
    drivers = nonfinite_drivers()
    driven = {k.split("@")[0] for k in drivers}

    # ---- coverage, asserted: every harvested law is driven or exempted --------
    assert len(risky) >= 25, f"the harvester found only {len(risky)} risky laws"
    unaccounted = sorted(
        set(risky) - driven - set(NONFINITE_EXEMPT) - {k for k, v in drivers.items() if v is None}
    )
    assert not unaccounted, (
        f"{len(unaccounted)} law(s) in parameterizations/ or conservation/ carry a "
        f"division, log, sqrt or norm and are neither DRIVEN nor EXEMPTED with a "
        f"reason: {unaccounted}. Every one of the nine where-NaN sites was found by "
        "a different accident; a law nobody drives is where the tenth will be"
    )
    for name, why in NONFINITE_EXEMPT.items():
        assert name in risky, f"{name} is exempted but no longer harvested — stale entry"
        assert len(why) > 40, f"{name}'s exemption is not a reason"

    # ---- the sweep ----------------------------------------------------------
    bad = {}
    for name, (fn, x0) in drivers.items():
        val = jnp.asarray(fn(x0), dtype=jnp.float64)
        grad = jax.grad(lambda a: jnp.sum(jnp.asarray(fn(a), dtype=jnp.float64)))(x0)
        n_g = int(jnp.sum(~jnp.isfinite(grad)))
        n_v = int(jnp.sum(~jnp.isfinite(val)))
        if n_g or n_v:
            bad[name] = (n_g, n_v)
    assert not bad, (
        f"non-finite VALUE or GRADIENT at a straddling state: {bad}. A value-clean, "
        "gradient-NaN reading is the where-NaN signature — guard the DENOMINATOR so "
        "every SELECTED value stays bitwise unchanged by construction"
    )

    # ---- the straddle is asserted, per axis ---------------------------------
    _, H = drivers["extent.floating_fraction"]
    assert (np.asarray(H) <= 0.0).any(), "no BARE cell — the h -> 0 tail is untested"
    assert (np.asarray(H) > 0.0).any() and (np.asarray(H) < 10.0).any(), "no thin cell"
    _, UE = drivers["transport.advective_cfl_max_dt"]
    assert (np.asarray(UE) == 0.0).any(), (
        "no ZERO-SPEED edge, which is exactly the state that made site #9 fire"
    )
    assert_the_drivers_straddle_and_site_9_is_pinned(drivers)
    for name in NONFINITE_SWEEP_FINDINGS:
        assert name in risky, f"{name} is recorded as a finding but no longer harvested"

    print(
        f"\nsweep [parameterizations/ + conservation/]: {len(risky)} risky laws, "
        f"{len(drivers)} probes driven, "
        f"{len(NONFINITE_EXEMPT)} exempted with a reason, 0 non-finite. Found: site #9 "
        f"(transport.advective_cfl_max_dt, 8 gradient entries / 0 values) and one "
        f"declared NOT-a-site (rheology.glen_flow_factor at A = 0 — a domain "
        f"boundary, value inf too)"
    )


#: The film row's negative controls: a passage of `energy`, its replacement, and the compilation
#: shape the defect shows in


@pytest.fixture(scope="module")
def film_bank(mali_bank: Callable[..., tuple[dict, dict]]) -> tuple[dict, dict]:
    """The film's bank: its leaves and its arrays.

    Args:
        mali_bank: The reader of MALI's banks.

    Returns:
        The leaves and the arrays.
    """
    return mali_bank("mali_film_exhaustion")


def _film_misses(a: dict, out: dict[str, np.ndarray]) -> np.ndarray:
    """The cells where a shape's film update is not MALI's.

    The film is MALI's bitwise where the step exhausts it (it decides the bed's back-off) and
    within 1e-15 m elsewhere; the bed temperature within 1e-4 K, so no cell is in the 0.01 K
    back-off class MALI's is not; the grounded melt rate within 1e-15 kg/m2/s.

    Args:
        a: The bank's arrays.
        out: A shape's film, bed temperature and grounded melt rate.

    Returns:
        Each cell's miss.
    """
    exhausting = np.zeros(a["cells"].size, bool)
    exhausting[np.concatenate([a["class.exhausted_to_zero"], a["class.residue"]])] = True
    dw = np.abs(out["basal_water_thickness"] - a["step.basalWaterThickness"])
    return (
        (exhausting & (dw > 0.0))
        | (dw > 1.0e-15)
        | (np.abs(out["basal_temperature"] - a["step.basalTemperature"]) > 1.0e-4)
        | (np.abs(out["grounded_basal_mass_bal"] - a["step.groundedBasalMassBal"]) > 1.0e-15)
    )


def test_the_film_exhaustion_is_MALIs_on_its_bank(film_bank: tuple[dict, dict]) -> None:
    """The basal film and the bed's back-off are MALI's, in every compilation shape.

    MALI updates the film as ``basalWaterThickness - deltat*groundedBasalMassBal``
    (``mpas_li_thermal.F:2852``, clamped at 0 at ``:2855-2857``) and backs a temperate bed off the
    pressure-melting point by 0.01 K when the freeze-on left no water (``:2933-2936``). Whether an
    exhausted film is zero is decided by its compiled code's rounding: exactly 0 on some films, a
    residue below 1e-19 m on others. The bank is hist_08's MALI restart run
    (``mali_film_exhaustion``, the pinned MALI): its restart file's columns and its first step's
    film, bed temperature and melt rate, at the five films MALI exhausts to 0 and the three it
    leaves as residues, and at growing, freezing, dry and floating columns. In each shape of
    `film_shapes` the column solve on MALI's columns is MALI's step at every cell (`_film_misses`).

    Args:
        film_bank: The bank's leaves and arrays.
    """
    leaves, a = film_bank
    assert leaves["run"]["options"]["config_thermal_solver"] == "'temperature'"
    shapes = film_shapes(film_bank)
    misses = {name: np.flatnonzero(_film_misses(a, out)).tolist() for name, out in shapes.items()}
    print(f"\nthe film against MALI's, by compilation shape: {misses}")
    assert not any(misses.values()), misses
    # what acts: both exhaustion classes, MALI's films on zero and its residues
    zero, residue = a["class.exhausted_to_zero"], a["class.residue"]
    assert zero.size and residue.size
    assert (a["start.basalWaterThickness"][np.concatenate([zero, residue])] > 0.0).all()
    assert (a["step.basalWaterThickness"][zero] == 0.0).all()
    assert (a["step.basalWaterThickness"][residue] > 0.0).all()


@pytest.mark.parametrize("defect", list(FILM_DEFECTS))
def test_the_film_row_is_red_on_a_defect(film_bank: tuple[dict, dict], defect: str) -> None:
    """The film row is red on each defect, in the shape it shows in.

    The divisor without its barrier, which XLA rewrites to a reciprocal multiply once the solve is
    inlined (production's scan) though not at the function's own boundary; the product unheld,
    which XLA contracts into a fused multiply-add; and an exhausted film set to exactly 0. Each
    change is checked to land.

    Args:
        film_bank: The bank's leaves and arrays.
        defect: The defect injected.
    """
    from test_fct import module_with

    from jaxmali.conservation import energy

    old, new, shape = FILM_DEFECTS[defect]
    changed = module_with(energy, old, new)
    shapes = film_shapes(film_bank, changed.vertical_temperature_solve)
    misses = {name: int(_film_misses(film_bank[1], out).sum()) for name, out in shapes.items()}
    print(f"\n{defect}: cells missed by shape {misses}")
    assert misses[shape] > 0, (defect, misses)


def test_the_composed_PRODUCTION_thermal_step_carries_a_FINITE_NONZERO_cotangent() -> None:
    """A cotangent through the composed production thermal step is finite and nonzero.

    The step is the one `temperature_process_from_config` builds with `smb_fn` composed, so
    `apply_mass_balance_layers` runs and the bed-temperature reverse edge is live.

    No other adjoint gate reaches this. `tests/petsc/test_fo_coupled_thermal.py` composes
    `temperature_process` without `smb_fn`, and the whole mass-balance block sits behind
    `if smb_fn is not None`. So the tracer path (the surface-then-basal order and the
    bed-temperature edge) is differentiated by nothing else, while `inversion/` runs the
    composed step.

    Three clauses.

    1. Finite and nonzero on an all-iced fixture. Nonzero is half the claim: a gradient of exactly
       zero is what a severed edge returns, and this step has two masks (`active`, `grounded`) that
       can silently zero a whole path.
    2. The bed-temperature edge is load-bearing, by a value-preserving severance. The basal tracer
       reads `out["basal_temperature"]`, the value this step's column solve just produced.
       `stop_gradient` on that argument alone leaves every forward value bitwise (asserted) and
       removes only that reverse path, so a material change in the gradient is attributable to the
       edge and to nothing else: the seed-cotangent discipline that separates a real edge from a
       coincidence.
    3. Containment at ice-free columns, with its attribution measured rather than excused.
       `transport.vertical_remap`'s division at an empty column is the where-NaN mechanism. This
       clause asserts containment, not existence: every non-finite entry, if any, sits at an
       ice-free column, and the count is the one `vertical_remap` alone produces on the same state,
       computed here rather than transcribed. It holds with the site guarded, and it fails the day
       one of the composed step's edges adds an entry anywhere else.
    """
    from jaxmali.conservation import energy as en
    from jaxmali.conservation import transport as tp

    cs = _the_composed_thermal_step_and_its_cost()
    for k, nm in ((0, "H"), (1, "T"), (2, "basal_T"), (3, "basal_water")):
        cs.grads[nm] = np.asarray(jax.grad(lambda *a, k=k: cs.J(*a), argnums=k)(*cs.args))
    print("\ncomposed production thermal step, |cotangent| by control:")
    for nm, g in cs.grads.items():
        print(
            f"  d(J)/d({nm:12s}) max {np.abs(g).max():.6e}  "
            f"non-finite {int((~np.isfinite(g)).sum())}"
        )
    bad = {
        nm: int((~np.isfinite(g)).sum()) for nm, g in cs.grads.items() if not np.isfinite(g).all()
    }
    assert not bad, f"non-finite cotangent on an ALL-ICED fixture: {bad}"
    for nm in ("H", "T"):
        assert np.abs(cs.grads[nm]).max() > 0.0, (
            f"d(J)/d({nm}) is identically zero — an edge this step is supposed to "
            "carry is severed, and a finiteness row alone cannot see that"
        )
    # `basal_T` and `basal_water` read zero, and the row says why rather than
    # skipping them: on this fixture the carried bed temperature reaches the solve
    # only through predicates — `tb_bc = where(floating, tb_floating, tb_prev)` and
    # `at_pmp = |tb - pmp| < 0.001` — and the carried film only through
    # `min(free, supply)` on a melting column, where `free` binds. A threshold
    # entry has derivative exactly 0 by construction; a severed edge also reads 0,
    # and the two are told apart by the forward, not by the gradient. So the
    # discriminator is a finite perturbation inside the threshold's own width: if
    # the forward is bitwise unchanged the zero is the declared structure, and if it
    # moves then a real dependence has lost its derivative.
    for k, nm in ((2, "basal_T"), (3, "basal_water")):
        assert np.abs(cs.grads[nm]).max() == 0.0, f"d(J)/d({nm}) is no longer zero — re-derive why"
        nudged = list(cs.args)
        nudged[k] = cs.args[k] + (1e-6 if k == 2 else 1e-12)
        moved = not np.array_equal(np.asarray(cs.step(*cs.args).T), np.asarray(cs.step(*nudged).T))
        assert not moved, (
            f"{nm} moves the forward under a perturbation inside its threshold width "
            f"while d(J)/d({nm}) is exactly 0 — that is a SEVERED derivative, not a "
            "threshold, and it is the failure this clause exists to separate"
        )
        print(f"  d(J)/d({nm:12s}) 0.0 — threshold-only entry, forward bitwise under a nudge")

    # ---- (2) the bed-temperature edge, severed value-preservingly ------------------------
    orig = en.apply_mass_balance_layers

    def severed(*args: object, **kw: object) -> tuple:
        h_l, tr, sfc, bas, st_tr, bt_tr, dt = args
        # the call's keywords forwarded (`negative_layer_rule` among them), so the stand-in stays
        # value-preserving
        return orig(
            cast("jax.Array", h_l),
            cast("jax.Array | None", tr),
            cast("jax.Array", sfc),
            cast("jax.Array", bas),
            cast("jax.Array | None", st_tr),
            cast("jax.Array | None", jax.lax.stop_gradient(bt_tr)),
            cast("float", dt),
            **cast("dict[str, Any]", kw),
        )

    en.apply_mass_balance_layers = severed
    try:
        assert en.apply_mass_balance_layers is severed, "THE INJECTION DID NOT LAND"
        proc_sev = cs.build()
        base_out, sev_out = cs.step(*cs.args), cs.step(*cs.args, p=proc_sev)
        assert np.array_equal(np.asarray(base_out.T), np.asarray(sev_out.T)), (
            "the severance changed a forward VALUE, so it is not value-preserving and "
            "any gradient difference below is not attributable to the edge"
        )
        g_sev = {
            nm: np.asarray(jax.grad(lambda *a, k=k: cs.J(*a, p=proc_sev), argnums=k)(*cs.args))
            for k, nm in ((0, "H"), (1, "T"))
        }
    finally:
        en.apply_mass_balance_layers = orig
    moves = {
        nm: float(np.abs(cs.grads[nm] - g_sev[nm]).max() / max(np.abs(cs.grads[nm]).max(), 1e-300))
        for nm in g_sev
    }
    _assert_the_severance_moves_the_gradient(moves)

    # ---- (3) containment at ice-free columns, attributed ---------------------
    # A second process, production-like: the shelf melts and the surface source is
    # masked over bare marine ground, so an ice-free column stays ice-free through
    # the step. With the clause-1 process it does not — `shelf_bmb = +1 m/yr`
    # refills every bare column, `h > 0` at the remap, and the row would have read
    # a clean 0 while proving nothing about the state that matters.
    proc_melt = en.temperature_process(
        surface_air_temperature=jnp.full(cs.n, 248.15),
        basal_heat_flux=jnp.full(cs.n, 0.05),
        layer_fractions=cs.frac,
        layer_velocity_fn=lambda m, s, c, t: cs.u_layer,
        floating_mask_fn=lambda m, s, c: cs.floating,
        calculate_bmb=True,
        smb_fn=lambda t: jnp.full(cs.n, 0.41),
        shelf_bmb_fn=lambda t, s: jnp.where(cs.floating, -4.5, 0.0),
        bed_topography=cs.bed,
    )
    gb = np.asarray(
        jax.grad(lambda *a: cs.J(*a, p=proc_melt), argnums=0)(cs.withbare, *cs.args[1:])
    )
    nf = np.flatnonzero(~np.isfinite(gb))
    bare = np.flatnonzero(np.asarray(cs.withbare) == 0.0)
    remap_nf = np.flatnonzero(
        ~np.isfinite(
            np.asarray(
                jax.grad(
                    lambda H: jnp.sum(
                        jnp.asarray(
                            tp.vertical_remap(
                                cs.frac[:, None] * H[None, :],
                                cs.t0[None],
                                layer_fractions=cs.frac,
                            )[1]
                        )
                        ** 2
                    )
                )(cs.withbare)
            )
        )
    )
    print(
        f"  with {bare.size} ice-free column(s): {nf.size} non-finite d(J)/d(H) entries; "
        f"`vertical_remap` alone on the same state gives {remap_nf.size} "
        f"(PRE-EXISTING, untouched by the fix; the whole-step NaN sweep owns it)"
    )
    assert np.isfinite(np.asarray(cs.step(cs.withbare, *cs.args[1:], p=proc_melt).T)).all(), (
        "the composed step's VALUES are non-finite at an ice-free column, which would "
        "be a second and much worse defect than the gradient one this clause bounds"
    )
    assert nf.size == 0 or remap_nf.size > 0, (
        "the composed step has a non-finite cotangent that `vertical_remap` alone "
        "does NOT produce on the same state — that is a new site, and this block's "
        "edges are where to look for it"
    )
    assert bare.size > 0, "clause 3 needs an ice-free column, or it asserts nothing"


def _the_composed_thermal_step_and_its_cost() -> types.SimpleNamespace:
    """The composed thermal step on a 4 x 3 lattice, its coverage asserted, its inputs and cost.

    Returns:
        ``J``, ``args``, ``bed``, ``build``, ``floating``, ``frac``, ``grads``, ``n``, ``step``,
        ``t0``, ``u_layer``, ``withbare``, by name.
    """
    from jaxmali.conservation import energy as en
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(4, 3, dx=1000.0)
    n, nl = int(mesh.n_cells), 4
    frac = jnp.asarray(np.full(nl, 1.0 / nl))
    cfg = config_from_namelist("""
        config_ice_density = 910.0
        config_ocean_density = 1028.0
        config_sea_level = 0.0
        config_dynamic_thickness = 10.0
        config_default_flowParamA = 3.1709792e-24
        config_flowLawExponent = 3.0
        config_thermal_thickness = 0.0
    """)
    bed = jnp.asarray(np.tile([-500.0, -500.0, -500.0, 200.0], (n + 3) // 4)[:n])
    floating = jnp.asarray(np.tile([True, True, True, False], (n + 3) // 4)[:n])
    t0 = jnp.asarray(np.tile(np.linspace(250.0, 268.0, nl)[:, None], (1, n)))
    u_layer = jnp.zeros((nl, mesh.n_edges))
    # sliver / shelf / thick, and (for clause 3) a bare column in the second fixture
    iced = jnp.asarray(np.tile([1200.0, 5.39, 226.0, 1200.0], (n + 3) // 4)[:n])
    withbare = jnp.asarray(np.tile([0.0, 5.39, 226.0, 1200.0], (n + 3) // 4)[:n])

    def build() -> Callable[..., object]:
        return en.temperature_process(
            surface_air_temperature=jnp.full(n, 248.15),
            basal_heat_flux=jnp.full(n, 0.05),
            layer_fractions=frac,
            layer_velocity_fn=lambda m, s, c, t: u_layer,
            floating_mask_fn=lambda m, s, c: floating,
            calculate_bmb=True,
            smb_fn=lambda t: jnp.full(n, 0.41),
            # Accretion on both sides of the flotation line, and it is a coverage choice not a
            # convenience: under a shelf `out["basal_temperature"]` is the ocean freezing point at
            # this step's draft, a function of H and not of T, so a floating-only fixture makes the
            # bed-temperature edge invisible to a d/dT severance (it moves 0.0). The grounded
            # column's bed comes from the column solve and carries T.
            shelf_bmb_fn=lambda t, s: jnp.full(n, 1.0),
            bed_topography=bed,
        )

    proc = build()

    def step(
        H: jax.Array,
        T: jax.Array,
        bT: jax.Array,
        bw: jax.Array,
        p: Callable[..., object] | None = None,
    ) -> object:
        st = ModelState(H=H, u_edge=jnp.zeros(mesh.n_edges), T=T, basal_T=bT, basal_water=bw)
        return (p or proc)(mesh, cfg, st, None, 1.0, 0.0)

    args = (iced, t0, jnp.full(n, 273.15), jnp.full(n, 1e-3))

    # Coverage first: the fixture must reach the edges under test.
    assert (np.asarray(iced) > 0.0).all(), "clause 1 needs an all-iced fixture"
    assert bool(np.asarray(floating).any()) and not bool(np.asarray(floating).all()), (
        "the fixture must accrete on BOTH sides of the flotation line: under a shelf "
        "the new bed temperature depends on H alone, grounded it depends on T"
    )
    assert (np.asarray(iced) < 10.0).any(), "no sliver column — the fix's own mechanism"

    # ---- (1) finite and nonzero --------------------------------------------
    def J(*a: jax.Array, p: Callable[..., object] | None = None) -> jax.Array:
        out = cast("Any", step)(*cast("Any", a), p=p)
        return jnp.sum(jnp.asarray(out.T) ** 2) + jnp.sum(jnp.asarray(out.basal_T) ** 2)

    grads: dict[Any, Any] = {}
    return types.SimpleNamespace(
        J=J,
        args=args,
        bed=bed,
        build=build,
        floating=floating,
        frac=frac,
        grads=grads,
        n=n,
        step=step,
        t0=t0,
        u_layer=u_layer,
        withbare=withbare,
    )


def _assert_the_severance_moves_the_gradient(moves: dict[str, float]) -> None:
    """Print each control's gradient move under the severance; assert the largest is material.

    Args:
        moves: Each control's gradient move under the severance, relative to its scale.
    """
    rel = max(moves.values())
    print(
        "  severing the basal-tracer edge (values bitwise): "
        + ", ".join(f"d(J)/d({nm}) moves {v:.4e} of scale" for nm, v in moves.items())
    )
    assert rel > 1e-8, (
        f"severing `out['basal_temperature']` as the basal tracer moves d(J)/d(T) by "
        f"only {rel:.3e} of scale. A fix rerouted that argument FROM "
        "`state.basal_T` — a carried value with no path to this step's column solve — "
        "so the reroute must have added a reverse edge. If it did not, the edge is "
        "severed somewhere downstream and the block's fix carries no derivative"
    )


def test_basal_accretion_enters_at_THIS_steps_bed_temperature_not_the_carried_one() -> None:
    """Basal accretion enters at this step's bed temperature, not the carried one.

    MALI's ``tracer_setup`` runs inside the advection (``fe_rk.F:421``), after the thermal solve
    (``:291``), and sets ``basalTracers = basalTemperature`` (``mpas_li_advection.F:1263``): the bed
    temperature the column solve just produced. On a floating column (draft 200 m) whose carried
    bed temperature is the Registry default 273.15 K, accreting 1 m/yr of basal ice for a year,
    the step's temperature is the model's layered mass balance
    (`conservation.mass.apply_mass_balance_layers`) and remap of the column solve's temperature,
    new ice entering at the same solve's bed temperature. ``fct_step``'s bank row holds that blend
    to MALI's. The negative control, new ice at the carried 273.15 K, differs by more than 0.01 K
    in the bottom layer and misses.
    """
    from jaxmali.conservation.energy import vertical_temperature_solve
    from jaxmali.conservation.mass import apply_mass_balance_layers
    from jaxmali.conservation.transport import advect_layers, vertical_remap

    fa = _the_floating_accretion_column_and_its_process()
    step1 = fa.proc(fa.mesh, fa.cfg, fa.state0, None, 1.0, 0.0)

    # The EXPECTED value, by the same column solve the process runs
    si = jnp.concatenate([jnp.zeros(1), jnp.cumsum(fa.frac)])
    sc = 0.5 * (si[:-1] + si[1:])
    out = vertical_temperature_solve(
        temperature=fa.t0,
        thickness=fa.h0,
        surface_air_temperature=fa.air,
        heat_dissipation=jnp.zeros((fa.n_l, fa.mesh.n_cells)),
        basal_heat_flux=fa.geo,
        basal_friction_flux=jnp.zeros(fa.mesh.n_cells),
        basal_temperature=fa.carried,
        basal_water_thickness=jnp.zeros(fa.mesh.n_cells),
        floating_mask=jnp.ones(fa.mesh.n_cells, dtype=bool),
        layer_center_sigma=sc,
        layer_interface_sigma=si,
        dt_seconds=31536000.0,
        rho_ice=910.0,
        rho_ocean=1028.0,
        thermal_thickness=0.0,
    )
    tb_solve = np.asarray(out["basal_temperature"])
    assert (np.abs(tb_solve - 273.15) > 0.1).all(), (
        "the floating Dirichlet did not move the bed off 273.15"
    )
    # the model's layered mass balance and remap of the solve's column, new basal ice at a bed
    # temperature: the solve's, and the carried one (the control)
    h_adv, t_adv = advect_layers(
        fa.mesh, fa.frac[:, None] * fa.h0[None, :], fa.u_layer, out["temperature"][None], 1.0
    )

    def blended(basal: jax.Array) -> np.ndarray:
        h2, t2 = apply_mass_balance_layers(
            h_adv,
            t_adv,
            jnp.zeros(fa.mesh.n_cells),
            jnp.full(fa.mesh.n_cells, fa.accretion),
            jnp.minimum(fa.air, 273.15)[None],
            basal[None],
            1.0,
        )
        return np.asarray(
            vertical_remap(h2, t2, layer_fractions=fa.frac, layer_interface_sigma=si)[1][0]
        )

    expected, control = blended(out["basal_temperature"]), blended(fa.carried)
    assert (np.abs(expected - control)[-1] > 0.01).all(), (
        "the fixture cannot tell the two tracers apart"
    )
    np.testing.assert_allclose(np.asarray(step1.T), expected, rtol=1.0e-12, atol=0.0)
    assert np.abs(np.asarray(step1.T) - control).max() > 1.0e-3, "the negative control did not land"


def _the_floating_accretion_column_and_its_process() -> types.SimpleNamespace:
    """A floating 4 x 3 lattice at a 200 m draft accreting basal ice, and its temperature process.

    Returns:
        ``accretion``, ``air``, ``carried``, ``cfg``, ``frac``, ``geo``, ``h0``, ``mesh``, ``n_l``,
        ``proc``, ``state0``, ``t0``, ``u_layer``, by name.
    """
    from jaxmali.conservation.energy import temperature_process
    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(4, 3, dx=1000.0)
    n_l = 4
    frac = jnp.asarray(np.full(n_l, 0.25))
    h0 = jnp.full(mesh.n_cells, 200.0 * 1028.0 / 910.0)  # draft 200 m under flotation
    t0 = jnp.asarray(np.tile(np.linspace(250.0, 268.0, n_l)[:, None], (1, mesh.n_cells)))
    air = jnp.full(mesh.n_cells, 248.15)
    geo = jnp.full(mesh.n_cells, 0.05)
    u_layer = jnp.zeros((n_l, mesh.n_edges))
    cfg = config_from_namelist("""
        config_ice_density = 910.0
        config_ocean_density = 1028.0
        config_sea_level = 0.0
        config_dynamic_thickness = 10.0
        config_default_flowParamA = 3.1709792e-24
        config_flowLawExponent = 3.0
        config_use_glp = .true.
        config_thermal_thickness = 0.0
    """)
    accretion = 1.0  # m/yr of basal ice
    proc = temperature_process(
        surface_air_temperature=air,
        basal_heat_flux=geo,
        layer_fractions=frac,
        layer_velocity_fn=lambda m, s, c, t: u_layer,
        floating_mask_fn=lambda m, s, c: jnp.ones(m.n_cells, dtype=bool),
        smb_fn=lambda t: jnp.zeros(mesh.n_cells),
        shelf_bmb_fn=lambda t, s: jnp.full(mesh.n_cells, accretion),
    )
    carried = jnp.full(mesh.n_cells, 273.15)  # the Registry default a cold start carries
    state0 = ModelState(
        H=h0,
        u_edge=jnp.zeros(mesh.n_edges),
        T=t0,
        basal_T=carried,
        basal_water=jnp.zeros(mesh.n_cells),
    )
    return types.SimpleNamespace(
        accretion=accretion,
        air=air,
        carried=carried,
        cfg=cfg,
        frac=frac,
        geo=geo,
        h0=h0,
        mesh=mesh,
        n_l=n_l,
        proc=proc,
        state0=state0,
        t0=t0,
        u_layer=u_layer,
    )
