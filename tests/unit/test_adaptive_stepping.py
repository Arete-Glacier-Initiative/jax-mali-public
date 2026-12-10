"""MALI's adaptive timestep as an analytic traced law.

The law itself (term order, the whole-second floor, alignment, the caps) on prescribed fields where
every term is hand-checkable; the adaptive scan end to end on the toy solver (static trip count, dt
inside the body); the count guards firing; and the FD-vs-adjoint row through the schedule — the
floor makes d(dt)/d(state) exactly zero a.e., so the adjoint is exact for the realized schedule and
this row measures what FD sees rather than assuming smooth-min noise (fe_rk.F:1326-1484).
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali import model
from jaxmali.conservation.mass import continuity_process
from jaxmali.core.config import Config
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
from jaxmali.model import CFL_BIG_NUMBER_S, adaptive_dt, adaptive_dt_unaligned, forward
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.controls import Controls
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process, Trajectory


def stepping_config(**kw: object) -> "Config":
    """A stepping configuration on the rows' fixed constants, with ``kw`` over them.

    Args:
        **kw: The fields set over the constants.

    Returns:
        The configuration.
    """
    base: dict[str, Any] = dict(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        effective_pressure_max=1.0e12,
        default_flow_param_a=3.17e-24,
        flow_law_exponent=3.0,
        thermal_thickness=0.0,
        use_glp=True,
        restore_calving_front=False,
        restore_prevent_retreat=False,
        zero_smb_over_bare_land=False,
        remove_icebergs=False,
        remove_small_islands=False,
        adaptive_timestep=True,
        adaptive_cfl_fraction=1.0,
        adaptive_force_interval=80.0,
        adaptive_max_dt=1.0e12,
        adaptive_min_dt=0.0,
    )
    base.update(kw)
    return Config(**base)


def test_adaptive_dt_terms_in_mali_order() -> None:
    """Each set_timestep term, hand-checkable.

    Dc = 1000 m and |u| = 10 m/yr give acfl = 50 yr; the fraction applies to the ACFL alone; the max
    cap and the whole-second floor apply before alignment; alignment keys off k * interval from the
    simulation start.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    u = uniform_flow_on_edges(mesh, 10.0, 0.0)
    state = ModelState(H=jnp.full(mesh.n_cells, 100.0), u_edge=u)
    cfg = stepping_config()
    acfl_s = 50.0 * SECONDS_PER_YEAR
    prop = float(adaptive_dt_unaligned(mesh, state, cfg))
    assert prop == np.floor(acfl_s), prop
    assert prop == float(int(prop)), "dt must be WHOLE seconds (fe_rk.F:1435)"
    # fraction applies to the ACFL
    assert float(
        adaptive_dt_unaligned(mesh, state, stepping_config(adaptive_cfl_fraction=0.5))
    ) == np.floor(0.5 * acfl_s)
    # max_adaptive binds after the fraction
    assert (
        float(adaptive_dt_unaligned(mesh, state, stepping_config(adaptive_max_dt=1000.0))) == 1000.0
    )
    # zero velocity: the 1e11 s bigNumber cap, not inf (mpas_li_advection.F:1899)
    still = state.with_(u_edge=jnp.zeros(mesh.n_edges))
    assert float(adaptive_dt_unaligned(mesh, still, cfg)) == np.floor(1.0e11)
    # alignment: mid-interval t is cut to the boundary when closer than the CFL
    interval_s = 80.0 * SECONDS_PER_YEAR
    t = jnp.asarray(0.75 * interval_s)
    assert float(adaptive_dt(mesh, state, cfg, t)) == 0.25 * interval_s
    # exactly on a boundary the next boundary is a FULL interval away
    assert float(adaptive_dt(mesh, state, cfg, jnp.asarray(interval_s))) == prop


def test_adaptive_forward_schedule_and_guards() -> None:
    """The adaptive forward's schedule and its guards.

    The adaptive scan: compiled step capacity, dt inside the body — every force interval closes
    exactly (whole seconds), the realized schedule is [50 yr, 30 yr] per 80 yr interval; the
    pre-flight capacity premise and the mode cross-checks fire loudly.

    **The premise is an inequality**: ``steps_per_interval`` is an upper bound, so a capacity of 3
    for a 2-step interval is legal and pads, and only a capacity of 1 is refused (an equality, the
    compiled step count, refuses a long run partway, after its solves are paid for).
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    u = uniform_flow_on_edges(mesh, 10.0, 0.0)
    state0 = ModelState(H=jnp.full(mesh.n_cells, 100.0), u_edge=u)
    cfg = stepping_config()
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))
    traj = forward(mesh, cfg, state0, None, (vel,), n_intervals=2, steps_per_interval=2)
    dts = np.asarray(traj.dts) * SECONDS_PER_YEAR
    interval_s = 80.0 * SECONDS_PER_YEAR
    np.testing.assert_allclose(dts.reshape(2, 2).sum(axis=1), interval_s, rtol=0, atol=1e-3)
    assert dts[0] == np.floor(50.0 * SECONDS_PER_YEAR)
    assert dts[1] == interval_s - dts[0]
    # A capacity ABOVE the need is legal and pads — the inequality, exercised.
    padded = forward(mesh, cfg, state0, None, (vel,), n_intervals=2, steps_per_interval=5)
    assert [int(x) for x in np.asarray(padded.steps_per_interval)] == [2, 2]
    assert int(np.asarray(padded.live).sum()) == 4 and np.asarray(padded.live).size == 10
    np.testing.assert_array_equal(
        np.asarray(padded.dts)[np.asarray(padded.live).astype(bool)], np.asarray(traj.dts)
    )
    # guards
    with pytest.raises(ValueError, match="compiled step capacity"):
        forward(mesh, cfg, state0, None, (vel,), n_intervals=1, steps_per_interval=1)
    with pytest.raises(ValueError, match="n_intervals and steps_per_interval"):
        forward(mesh, cfg, state0, None, (vel,), dt=None, n_steps=None)
    with pytest.raises(ValueError, match="not dt"):
        forward(mesh, cfg, state0, None, (vel,), dt=1.0, n_steps=2)
    with pytest.raises(ValueError, match="require config.adaptive_timestep"):
        forward(
            mesh,
            stepping_config(adaptive_timestep=False),
            state0,
            None,
            (vel,),
            dt=1.0,
            n_steps=2,
            n_intervals=2,
            steps_per_interval=2,
        )


def test_fd_vs_adjoint_through_the_schedule() -> None:
    """Reverse mode through the adaptive scan on the toy solver, against central FD.

    Measured, not assumed.

    **What it covers, asserted.** The whole-second floor makes the schedule locally constant in the
    state, but that is not why this row holds: **this fixture's ice barely moves** — max|u|
    ~1.5e-7 m/yr — so ``adaptive_dt_unaligned`` returns the no-moving-ice cap ``CFL_BIG_NUMBER_S``
    (1e11 s) and keeps returning it for a **10x change in H**. The schedule here is
    state-independent by the cap, not by the floor, so this row certifies the adjoint through a
    schedule that cannot move.

    That is a real and useful claim (the fixed-schedule limit), and a row that explains its own pass
    by a property of its fixture is asserting that property whether it says so or not: a recorded
    explanation of why a gate passes is a coverage claim, and belongs in the gate. So the cap is
    asserted below, and the moving-CFL case has its own row:
    :func:`test_fd_vs_adjoint_through_a_MOVING_cfl_with_the_schedule_HELD`.

    **And the fixed-dt variant's lane.** ``dt_fixed`` (MALI's fixed-dt mode in the adaptive scan's
    head, a declared variant, off by default) through the same scan and the same probe, its step
    from the rule's own formula at the fixture's start; held to the same band.
    """
    from toy import toy_solver

    mesh = synthetic_planar_mesh(6, 5)
    rng = np.random.default_rng(8)
    r2 = (mesh.x_cell - jnp.mean(mesh.x_cell)) ** 2 + (mesh.y_cell - jnp.mean(mesh.y_cell)) ** 2
    h0 = 800.0 * jnp.exp(-r2 / (2 * (2000.0**2))) + 50.0
    mu = jnp.asarray(1.0 + 0.5 * rng.random(mesh.n_cells))
    solver = toy_solver(mesh)
    vel = velocity_process(lambda m, s, c: solver.solve(m, s, {"muFriction": mu}))

    # Seed state0's velocity with the solve at h0, then size the force
    # interval for exactly two steps at that state (the compiled premise).
    u0 = solver.solve(mesh, ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges)), {"muFriction": mu})
    state0 = ModelState(H=h0, u_edge=u0)
    from jaxmali.model import adaptive_dt_unaligned

    probe_cfg = stepping_config(adaptive_force_interval=1.0)
    dt0_s = float(adaptive_dt_unaligned(mesh, state0, probe_cfg))
    cfg = stepping_config(adaptive_force_interval=1.5 * dt0_s / SECONDS_PER_YEAR)

    # ---- The coverage this row actually has, asserted --------------------
    # The fixture sits at the no-moving-ice cap and stays there for a 10x change
    # in H. Stating it in prose is what let the docstring claim a schedule
    # sensitivity this row does not test.
    hi = state0.with_(H=h0 * 10.0)
    hi = hi.with_(u_edge=solver.solve(mesh, hi, {"muFriction": mu}))
    dt_hi = float(adaptive_dt_unaligned(mesh, hi, probe_cfg))
    assert dt0_s == CFL_BIG_NUMBER_S and dt_hi == CFL_BIG_NUMBER_S, (
        f"the fixture no longer pins at the CFL cap (dt {dt0_s:.4e} -> {dt_hi:.4e} s "
        f"for 10x H, cap {CFL_BIG_NUMBER_S:.1e}). This row's claim is the "
        "FIXED-SCHEDULE limit; if the schedule can now move, it is testing "
        "something else and the moving-CFL row is the one that says so"
    )

    # The fixed-dt variant's lane (the declared variant, off by default): the same scan with
    # `dt_fixed`, the step from the rule's own formula at the fixture's start: n = ceil(interval /
    # the smallest adaptive proposal), dt = ceil(interval / n) whole seconds (`inversion/walks.py`'s
    # `FixedStep._n_for` / `dt_s`, pinned by `test_dt_control`)
    _check_fixed_dt_lane(cfg, dt0_s, h0, mesh, state0, vel)


def _check_fixed_dt_lane(
    cfg: "Config",
    dt0_s: "float",
    h0: "jax.Array",
    mesh: "Mesh",
    state0: "ModelState",
    vel: "Callable[..., ModelState]",
) -> "None":
    """The fixed-dt lane: its derivative against FD on a schedule of its own.

    Args:
        cfg: The configuration, its force interval 1.5 starting steps.
        dt0_s: The starting state's CFL step [s].
        h0: The starting thickness, a Gaussian dome.
        mesh: The fixture's mesh.
        state0: The starting state.
        vel: The velocity process.
    """
    import os

    interval_s = float(cast("float", cfg.adaptive_force_interval)) * SECONDS_PER_YEAR
    n_fixed = max(1, int(np.ceil(interval_s / dt0_s - 1e-9)))
    dt_fixed = float(np.ceil(interval_s / n_fixed))

    def cost(h: "jax.Array", dt_f: float | None = None, derivative: str = "held") -> "jax.Array":
        traj = forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            (vel,),
            n_intervals=1,
            steps_per_interval=2,
            dt_fixed=None if dt_f is None else jnp.asarray(dt_f),
            dt_derivative=derivative,
        )
        return jnp.sum(traj.state.H**2)

    d = jnp.asarray(np.random.default_rng(9).standard_normal(mesh.n_cells))
    eps = 1e-3
    gaps, ads, fds = {}, {}, {}
    for lane, dt_f in (("adaptive", None), ("fixed", dt_fixed)):
        g = jax.grad(cost)(h0, dt_f)
        assert bool(jnp.all(jnp.isfinite(g))), lane
        fds[lane] = float((cost(h0 + eps * d, dt_f) - cost(h0 - eps * d, dt_f)) / (2 * eps))
        ads[lane] = float(jnp.vdot(g, d))
        gaps[lane] = abs(ads[lane] - fds[lane]) / max(abs(fds[lane]), 1.0)
    fixed_dts = np.asarray(
        forward(
            mesh,
            cfg,
            state0,
            None,
            (vel,),
            n_intervals=1,
            steps_per_interval=2,
            dt_fixed=jnp.asarray(dt_fixed),
        ).dts
    )
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "adaptive_fd_adjoint.npz"),
        ad=ads["adaptive"],
        fd=fds["adaptive"],
        rel_gap=gaps["adaptive"],
        ad_fixed=ads["fixed"],
        fd_fixed=fds["fixed"],
        rel_gap_fixed=gaps["fixed"],
        n_fixed=n_fixed,
        dt_fixed_s=dt_fixed,
    )
    for lane in gaps:
        how = f" (n {n_fixed}, dt {dt_fixed:.0f} s)" if lane == "fixed" else ""
        print(
            f"\n{lane}-schedule FD vs adjoint: AD {ads[lane]:.10e} FD {fds[lane]:.10e} "
            f"rel {gaps[lane]:.2e}{how}"
        )
    # the lane runs the variant: n equal steps of the rule's dt, not the CFL's [dt0, dt0 / 2]
    assert n_fixed == 2 and np.allclose(fixed_dts * SECONDS_PER_YEAR, dt_fixed, rtol=0, atol=1.0), (
        n_fixed,
        fixed_dts * SECONDS_PER_YEAR,
    )
    # And the fixed schedule DIFFERS from the adaptive one, asserted: [dt0, dt0/2] against two equal
    # steps of 0.75 dt0 — the lane walks a schedule the CFL does not take. H does not move on this
    # fixture (its coverage is the frozen-schedule limit), so what the lane shows is that `dt_fixed`
    # threads the reverse pass on a schedule of its own; the moving-CFL row's lane is where fixed dt
    # can fail
    adaptive_dts = np.asarray(
        forward(mesh, cfg, state0, None, (vel,), n_intervals=1, steps_per_interval=2).dts
    )
    assert not np.allclose(adaptive_dts, fixed_dts, rtol=1e-6, atol=0), (adaptive_dts, fixed_dts)
    for lane, gap in gaps.items():
        assert gap <= 1e-5, f"FD/adjoint gap through the {lane} schedule: {gap:.3e}"

    # ---- The through lane's hard limit ---------------------------------------------
    # The cap binds here (asserted above): `min(acfl, cap)` takes the constant, the proposal's
    # tangent is exactly zero, and the step's dependence carried is the step held. So the derivative
    # spelling `through` reduces to the default where the schedule cannot move (the variant's
    # hard-limit requirement), and the two gradients are bitwise
    g_held = jax.grad(cost)(h0)
    g_through = jax.grad(lambda h: cost(h, None, "through"))(h0)
    assert np.array_equal(np.asarray(g_held), np.asarray(g_through)), (
        "the through derivative differs from the held one where the CFL cap binds: "
        f"max |diff| {float(np.max(np.abs(np.asarray(g_held) - np.asarray(g_through)))):.3e}"
    )


def test_prescribed_dt_reduces_to_fixed_dt_bitwise() -> None:
    """The prescribed-schedule mode, and its hard-limit gate.

    A CONSTANT prescribed schedule must be the fixed-dt run, bitwise, the reduction rule that fixes
    the mode's form rather than merely its existence.

    The arm is not vacuous and that is asserted: the trajectory has to actually move (`H` differs
    from `H0`) and the two modes have to reach it by different code (the fixed path builds
    `t0 + dt*arange`, the prescribed path accumulates whole seconds through the scan carry). A run
    that did nothing would pass a bitwise comparison trivially.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    u = uniform_flow_on_edges(mesh, 10.0, 0.0)
    state0 = ModelState(H=jnp.full(mesh.n_cells, 100.0), u_edge=u)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))
    # The prognostic term is required for the arm to mean anything: with the
    # velocity process alone H never moves and a bitwise comparison of two
    # untouched arrays passes for free. Continuity advects, and its source is
    # made time-varying so the comparison also covers the two modes' `t` axes
    # (fixed builds `t0 + dt*arange`, prescribed accumulates whole seconds) —
    # a constant source would agree even if one axis were wrong.
    mass = continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, 1.0e-6) * (1.0 + t))
    procs = (vel, mass)
    # adaptive off for the fixed arm (its own contract); on for the prescribed
    # arm, which is the point — prescribing overrides the config's rule.
    cfg_fixed = stepping_config(adaptive_timestep=False)
    n, dt = 4, 10.0
    fixed = forward(mesh, cfg_fixed, state0, None, procs, dt=dt, n_steps=n)
    pres = forward(mesh, stepping_config(), state0, None, procs, dts=[dt] * n)

    moved = float(np.max(np.abs(np.asarray(fixed.state.H) - np.asarray(state0.H))))
    assert moved > 1.0e-9, f"the fixed arm did not move ({moved:g} m) — a vacuous comparison"
    np.testing.assert_array_equal(np.asarray(pres.state.H), np.asarray(fixed.state.H))
    np.testing.assert_array_equal(np.asarray(pres.observed), np.asarray(fixed.observed))
    np.testing.assert_allclose(np.asarray(pres.dts), dt, rtol=0, atol=0)


def test_prescribed_dt_guards_fire_on_the_schedule_itself() -> None:
    """The pre-flight, which is where a prescribed run's guards belong.

    The whole schedule is known before the run, so closure, MALI's min-step hard error and
    positivity are all knowable up front rather than after the scan.

    Each negative control perturbs exactly one property and is asserted to fire on its own message,
    so a guard cannot pass by another guard's exception (an xfail is satisfied by any exception).
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    u = uniform_flow_on_edges(mesh, 10.0, 0.0)
    state0 = ModelState(H=jnp.full(mesh.n_cells, 100.0), u_edge=u)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))
    cfg = stepping_config()  # adaptive_force_interval = 80 yr

    # the positive control first: 80 yr as [50, 30] closes the interval
    ok = forward(mesh, cfg, state0, None, (vel,), dts=[50.0, 30.0])
    assert np.asarray(ok.dts).shape == (2,)

    with pytest.raises(ValueError, match="does not CLOSE"):
        forward(mesh, cfg, state0, None, (vel,), dts=[50.0, 40.0])  # sums to 90
    with pytest.raises(ValueError, match="finite and > 0"):
        forward(mesh, cfg, state0, None, (vel,), dts=[80.0, -1.0, 1.0])
    with pytest.raises(ValueError, match="min_adaptive_timestep"):
        forward(
            mesh,
            stepping_config(adaptive_min_dt=2.0 * SECONDS_PER_YEAR),
            state0,
            None,
            (vel,),
            dts=[79.0, 1.0],
        )
    with pytest.raises(ValueError, match="non-empty 1-D"):
        forward(mesh, cfg, state0, None, (vel,), dts=[])
    with pytest.raises(ValueError, match="exclusive with"):
        forward(mesh, cfg, state0, None, (vel,), dts=[80.0], n_intervals=1, steps_per_interval=1)

    # Restart: the boundary grid is absolute (k * interval from the simulation
    # start — `adaptive_dt`'s own `to_next`), so a run resuming mid-interval must
    # close the remainder. From t0 = 40 yr, [40] lands on 80 and passes; a fresh
    # full interval [80] lands on 120, steps straight over 80, and is refused.
    # Anchoring at t0 instead would accept the second and shift every boundary.
    forward(mesh, cfg, state0, None, (vel,), dts=[40.0], t0=40.0)
    with pytest.raises(ValueError, match="does not CLOSE"):
        forward(mesh, cfg, state0, None, (vel,), dts=[80.0], t0=40.0)


def test_the_cfl_reads_the_velocity_solved_at_THIS_state_not_the_previous_step() -> None:
    """MALI's step invariant, stated without re-implementing the loop.

    The dt a step takes is the CFL bound of the velocity that step solved.

    The source, and it is unambiguous. ``prepare_advection`` (``fe_rk.F:258``) is the first thing a
    step does and it is what sets ``deltat``; the ``normalVelocity`` it reads was solved at the end
    of the previous step (``fe_rk.F:639``, after that step's advection and calving), i.e. At this
    geometry. Our composed tuple runs the solver first inside the step, so the same velocity exists
    — one process later. Reading the CFL before it uses the velocity solved at the previous
    geometry, which is a different quantity and a different schedule.

    The oracle is not a second copy of the loop. ``observe`` runs at the end of the step and nothing
    after the solver touches ``u_edge``, so ``observed.u`` is the velocity that step solved; the
    invariant is checked against it directly. The negative control is the same check against the
    previous step's velocity, which must FAIL — that is what proves the fixture can tell the two
    reads apart (coverage asserted, not reported).

    On the defect it targets the realized steps read 50.000/30.000/45.097/34.903 yr against the
    invariant's 50.000/30.000/42.460/34.903 — step 2 long by 83,170,064 s = 2.637 yr (6.2 %),
    because its CFL is read from the velocity solved 30 yr earlier; on the model, 0 s on every
    step.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)

    # A velocity that moves with the state — without one, the stale read and
    # the current read are the same number and the row cannot fail.
    cfl_fixture = _cfl_fixture(mesh)
    # The tolerance is TWO seconds and it is not A BAND on the PHYSICS. dt is
    # floored to whole seconds (fe_rk.F:1435), and the same velocity expression
    # evaluated inside the scan and again here can straddle a second boundary —
    # an exact comparison would be an instrument for compiler determinism, not
    # for the read point. The defect this row targets is a whole step of
    # staleness: the coverage assert above already requires the two reads to be
    # more than a year (3.2e7 s) apart, seven orders above this tolerance.
    gap = float(np.max(np.abs(cfl_fixture.dts_s - cfl_fixture.own)))
    assert gap <= 2.0, (
        f"the realized schedule is not the CFL of the velocity each step solved (worst {gap:.0f} "
        f"s at step {int(np.argmax(np.abs(cfl_fixture.dts_s - cfl_fixture.own)))}) — MALI sets "
        "deltat from the velocity at THIS geometry (fe_rk.F:258 reading the solve at :639), and "
        "reading it one process earlier uses the PREVIOUS geometry's solve. realized "
        f"{(cfl_fixture.dts_s / SECONDS_PER_YEAR).round(3).tolist()} vs own "
        f"{(cfl_fixture.own / SECONDS_PER_YEAR).round(3).tolist()}"
    )

    # The negative control, and it restores the exact pre-fix behaviour rather
    # than approximating it: clearing the process's own declaration is what
    # sends `_forward_adaptive` back to reading the CFL off the carried state.
    # The injection is asserted to have landed before its verdict is read — a
    # control that did not apply looks exactly like one that did not fire.
    cast("Any", cfl_fixture.vel).refreshes_velocity = False
    assert cast("Any", cfl_fixture.vel).refreshes_velocity is False, (
        "the negative control did not land"
    )
    try:
        bad = forward(
            mesh,
            cfl_fixture.cfg,
            cfl_fixture.state0,
            None,
            cfl_fixture.procs,
            n_intervals=2,
            steps_per_interval=2,
            observe=lambda m, s: (jnp.sum(s.H * m.area_cell), s.u_edge),
        )
        bad_dts = np.asarray(bad.dts) * SECONDS_PER_YEAR
        bad_u = np.asarray(bad.observed[1])
        bad_t = np.concatenate([[0.0], np.cumsum(bad_dts)[:-1]])
        bad_own = np.array([cfl_fixture.cfl_of(bad_u[k], bad_t[k]) for k in range(len(bad_dts))])
        nc = float(np.max(np.abs(bad_dts - bad_own)))
    finally:
        cast("Any", cfl_fixture.vel).refreshes_velocity = True
    print(f"negative control (stale read restored): worst |realized - own| {nc:.0f} s")
    assert nc > 1.0e7, (
        f"the negative control moved the schedule by only {nc:.0f} s — this row "
        "cannot distinguish the stale read from the current one and proves nothing"
    )


def _cfl_fixture(
    mesh: "Mesh",
) -> "types.SimpleNamespace":
    """The accumulating fixture whose CFL step shortens as the ice thickens.

    Args:
        mesh: The fixture's mesh.

    Returns:
        A namespace: ``cfg``, the fixture's configuration; ``cfl_of``, the CFL step of a state, from
        its own velocity; ``dts_s``, the run's realised steps [s]; ``own``, the CFL steps read at
        each step's own state; ``procs``, the composed processes; ``state0``, the starting state;
        ``vel``, the velocity process.
    """

    def vel_fn(m: "Mesh", s: "ModelState", c: "Controls") -> "jax.Array":
        scale = (jnp.mean(s.H) / 100.0) ** 3
        return uniform_flow_on_edges(m, 10.0, 0.0) * scale

    vel = velocity_process(vel_fn)
    # Accumulation drives H up, so |u| rises and the CFL step shortens: a stale
    # read is systematically too long, which is the failure's direction.
    mass = continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, 0.07))
    procs = (vel, mass)
    cfg = stepping_config()  # force interval 80 yr, CFL fraction 1.0
    h0 = jnp.full(mesh.n_cells, 100.0)
    state0 = ModelState(
        H=h0, u_edge=vel_fn(mesh, ModelState(H=h0, u_edge=cast("Any", None)), cast("Any", None))
    )

    traj = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        n_intervals=2,
        steps_per_interval=2,
        observe=lambda m, s: (jnp.sum(s.H * m.area_cell), s.u_edge),
    )
    dts_s = np.asarray(traj.dts) * SECONDS_PER_YEAR
    u_out = np.asarray(traj.observed[1])  # (n_steps, n_edges): the step's own solve
    t_s = np.concatenate([[0.0], np.cumsum(dts_s)[:-1]])

    def cfl_of(u: "ArrayLike", t: float) -> float:
        st = ModelState(H=state0.H, u_edge=jnp.asarray(u))
        return float(adaptive_dt(mesh, st, cfg, jnp.asarray(t)))

    own = np.array([cfl_of(u_out[k], t_s[k]) for k in range(len(dts_s))])
    prev = np.array([cfl_of(u_out[max(k - 1, 0)], t_s[k]) for k in range(len(dts_s))])
    print(
        "\nadaptive schedule (yr): realized "
        + " ".join(f"{v / SECONDS_PER_YEAR:.3f}" for v in dts_s)
        + " | CFL of the step's OWN velocity "
        + " ".join(f"{v / SECONDS_PER_YEAR:.3f}" for v in own)
        + " | of the PREVIOUS step's "
        + " ".join(f"{v / SECONDS_PER_YEAR:.3f}" for v in prev)
    )

    # Coverage, asserted first: the two reads must be distinguishable on this
    # fixture, or the invariant below passes for free.
    spread = float(np.max(np.abs(own - prev)) / SECONDS_PER_YEAR)
    assert spread > 1.0, (
        f"the stale and current CFL reads differ by only {spread:.4f} yr on this "
        "fixture — it cannot tell the two apart and the assertion below is vacuous"
    )
    return types.SimpleNamespace(
        cfg=cfg, cfl_of=cfl_of, dts_s=dts_s, own=own, procs=procs, state0=state0, vel=vel
    )


def schedule_fixture(u0: float, n_intervals: int = 2) -> tuple:
    """The two-backend comparison fixture, parametrised by the flow speed.

    ``u0`` is the knob that decides whether the advective CFL bound lands on an
    exact integer second. Both cases are gated: the off-boundary row asserts the
    schedules are IDENTICAL, the boundary row asserts they are bounded. Having
    only the first would be choosing the fixture where the paths agree, which is
    a tolerance decision wearing a fixture's clothes.

    Args:
        u0: The flow speed.
        n_intervals: The forcing intervals walked.

    Returns:
        ``(mesh, config, state0, processes, observable, run)``.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)

    # A velocity that moves with the state: with a constant one the two loops agree whatever either
    # does, and the row passes for free.
    def vel_fn(m: "Mesh", s: "ModelState", c: "Controls") -> "jax.Array":
        return uniform_flow_on_edges(m, u0, 0.0) * ((jnp.mean(s.H) / 100.0) ** 3)

    vel = velocity_process(vel_fn)
    mass = continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, 0.07))
    procs = (vel, mass)
    cfg = stepping_config()
    h0 = jnp.full(mesh.n_cells, 100.0)
    state0 = ModelState(
        H=h0, u_edge=vel_fn(mesh, ModelState(H=h0, u_edge=cast("Any", None)), cast("Any", None))
    )

    def obs(m: "Mesh", s: ModelState) -> tuple:
        return (jnp.sum(s.H * m.area_cell), s.H)

    def run(spi: int) -> "Trajectory":
        return forward(
            mesh,
            cfg,
            state0,
            None,
            procs,
            n_intervals=n_intervals,
            steps_per_interval=spi,
            t0=0.0,
            observe=obs,
        )

    return mesh, cfg, state0, procs, obs, run


def test_the_scan_solves_ONCE_per_live_step_and_NEVER_for_a_padded_slot() -> None:
    """**The cost gate, and it is the one the capacity design lives or dies on.**.

    ``lax.scan`` needs its trip count at compile time; MALI closes a forcing interval in a
    data-dependent number of steps. The reconciliation is a compiled per-interval capacity with the
    slots past an interval's close skipped — and *skipped* has to mean **no velocity solve**, or
    padding a production run's 2 steps an interval to a capacity of 8 would multiply its solves.
    ``lax.cond`` executes one branch, so it does not; this row is the measurement rather than the
    claim.

    The counter is a host callback, so it counts solves that actually ran rather than ops that were
    traced — a traced-but-skipped branch would still appear in the jaxpr.

    It also carries the invariant the deleted ``adaptive_step_head`` row held: **exactly one solve
    per LIVE step**. A caller that stepped with the full tuple instead of ``adaptive_head``'s
    remainder would read two.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    solves = {"n": 0}

    def host_vel(H: "np.ndarray") -> "np.ndarray":
        solves["n"] += 1
        return np.asarray(uniform_flow_on_edges(mesh, 9.7, 0.0)) * float(
            (np.mean(np.asarray(H)) / 100.0) ** 3
        )

    def vel_fn(m: "Mesh", s: "ModelState", c: "Controls") -> "jax.Array":
        return jax.pure_callback(host_vel, jax.ShapeDtypeStruct((mesh.n_edges,), jnp.float64), s.H)

    procs = (
        velocity_process(vel_fn),
        continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, 0.07)),
    )
    cfg = stepping_config()
    h0 = jnp.full(mesh.n_cells, 100.0)
    state0 = ModelState(H=h0, u_edge=jnp.asarray(uniform_flow_on_edges(mesh, 9.7, 0.0)))

    counts = {}
    for capacity in (3, 4, 8, 16):
        solves["n"] = 0
        traj = forward(
            mesh,
            cfg,
            state0,
            None,
            procs,
            n_intervals=4,
            steps_per_interval=capacity,
            observe=lambda m, s: jnp.sum(s.H * m.area_cell),
        )
        live = int(np.asarray(traj.live).sum())
        counts[capacity] = (solves["n"], live, int(np.asarray(traj.live).size))
        print(
            f"\ncapacity {capacity:2d}: {4 * capacity:3d} slots, {live} live, "
            f"{4 * capacity - live:2d} padded -> {solves['n']} host solves"
        )

    # ---- Coverage, asserted: there must be padding to skip ----------------
    assert counts[16][2] - counts[16][1] >= 20, (
        "the widest capacity leaves fewer than 20 padded slots — this row cannot "
        "distinguish a skipped slot from a stepped one"
    )
    assert counts[3][1] == 10, (
        f"the fixture realised {counts[3][1]} live steps, not 10 — the schedule "
        "changed and the counts below are no longer the ones this row was written on"
    )

    # ---- The assertions ---------------------------------------------------
    for capacity, (n_solves, live, slots) in counts.items():
        assert n_solves == live, (
            f"capacity {capacity} ran {n_solves} velocity solves for {live} live "
            f"steps in {slots} slots. A padded slot must cost NOTHING: lax.cond "
            "executes one branch and the dead branch is the identity on the carry"
        )


def test_the_capacity_padding_is_bitwise_inert() -> None:
    """**The fixed-capacity claim, on the time axis.

    The padded run is the unpadded one, to the bit.**.

    The FEM grid's fixed capacity is admissible because at 0/1 weights the assembled answer is
    bitwise the culled one; the same statement makes a compiled step capacity admissible here, and
    it is the same kind of evidence: not a tolerance, a bit comparison.

    Why it is the identity and not a zero-length step. Masking by ``dt = 0`` would have been the
    obvious padding and it is wrong in this model: MALI's cold init runs ``li_calve_ice`` with dt
    forced to 0 precisely because threshold projections fire at dt = 0 (``mpas_li_core.F:820-843``),
    which is what ``applies_at_init`` exists for. A dt-masked dead slot would re-apply them once per
    slot — and pay a velocity solve for the privilege.
    """
    mesh, cfg, state0, procs, obs, run = schedule_fixture(9.7, n_intervals=2)
    tight = run(2)
    sched_tight = np.rint(
        np.asarray(tight.dts)[np.asarray(tight.live).astype(bool)] * SECONDS_PER_YEAR
    )

    for capacity in (3, 6, 16):
        padded = run(capacity)
        m = np.asarray(padded.live).astype(bool)
        sched = np.rint(np.asarray(padded.dts)[m] * SECONDS_PER_YEAR)
        dead = int(m.size - m.sum())
        dH = float(np.abs(np.asarray(padded.state.H) - np.asarray(tight.state.H)).max())
        print(
            f"\ncapacity {capacity:2d} ({dead:2d} padded slots): schedule "
            f"{'identical' if np.array_equal(sched, sched_tight) else 'DIFFERS'}, "
            f"max|dH| {dH:.3e}"
        )
        # Coverage: there has to be padding, or the comparison is trivial.
        assert dead > 0, f"capacity {capacity} left no padded slot to be inert about"
        np.testing.assert_array_equal(sched, sched_tight)
        assert dH == 0.0, (
            f"capacity {capacity} moved the trajectory by {dH:.3e} m — the padding "
            "is not inert, and a compiled capacity that changes the answer is a "
            "model parameter rather than an execution one"
        )
        np.testing.assert_array_equal(
            np.asarray(padded.steps_per_interval), np.asarray(tight.steps_per_interval)
        )

    # ---- Negative controls: a dead slot that is not the identity ---------
    # The failure this row exists to catch is a padding that does something, and
    # it can do two different things, so there are two controls with two definite
    # expectations rather than one disjunction.
    _check_padding_moves_nothing(run, sched_tight, tight)


def _check_padding_moves_nothing(
    run: "Callable[[int], Trajectory]",
    sched_tight: "np.ndarray",
    tight: "Trajectory",
) -> "None":
    """The capacity's dead slots: refused when they move the clock or touch the state.

    Args:
        run: The fixture's run at a step capacity.
        sched_tight: The tight run's schedule, in whole seconds.
        tight: The run at the tight capacity.
    """
    from jaxmali import model as _model

    real = _model.jax.lax.cond

    def _patched(leak: "Callable[[tuple], tuple]") -> tuple:
        calls = {"n": 0}

        def leaky(
            pred: "jax.Array", true_fn: "Callable", false_fn: "Callable", operand: object
        ) -> object:
            def held(c: object) -> object:
                calls["n"] += 1
                return leak(cast("tuple", c))

            return real(pred, true_fn, held, operand)

        return calls, leaky

    # (a) the padding advances the clock by one second per dead slot. The forcing
    #     interval then overshoots and the post-flight must refuse — a capacity
    #     whose padding moves time is not a capacity.
    # the dead slot's outputs mirror `model.forward`'s `hold`: (dt, proposed, cfl bound, cfl edge),
    # four with the per-step CFL record
    calls_a, leaky_a = _patched(
        lambda c: (
            (c[0], c[1] + 1.0, c[2]),
            (c[1] * 0.0, c[1] * 0.0, c[1] * 0.0, _model.jnp.int32(-1)),
        )
    )
    _model.jax.lax.cond = leaky_a
    try:
        with pytest.raises(ValueError, match="did not close"):
            run(6)
    finally:
        _model.jax.lax.cond = real
    assert calls_a["n"] > 0, "control (a) never ran — its verdict carries no information"

    # (b) the padding touches the state, leaving the clock alone: the schedule
    #     still closes and only the trajectory moves, which is the half a
    #     closure check cannot see. 1e-12 relative is far below any physics and
    #     far above the 0.0 this row asserts.
    calls_b, leaky_b = _patched(
        lambda c: (
            (c[0].with_(H=c[0].H * (1.0 + 1.0e-12)), c[1], c[2]),
            (c[1] * 0.0, c[1] * 0.0, c[1] * 0.0, _model.jnp.int32(-1)),
        )
    )
    _model.jax.lax.cond = leaky_b
    try:
        bad = run(6)
    finally:
        _model.jax.lax.cond = real
    assert calls_b["n"] > 0, "control (b) never ran — its verdict carries no information"
    bad_dH = float(np.abs(np.asarray(bad.state.H) - np.asarray(tight.state.H)).max())
    bad_s = np.rint(np.asarray(bad.dts)[np.asarray(bad.live).astype(bool)] * SECONDS_PER_YEAR)
    print(
        f"negative control (b): padding scales H by 1+1e-12 -> max|dH| {bad_dH:.3e} m, "
        f"schedule {'unchanged' if np.array_equal(bad_s, sched_tight) else 'moved'}"
    )
    assert bad_dH > 0.0, (
        "a padded slot that MODIFIED the state left the trajectory bitwise "
        "identical — this row cannot see a padding that is not inert"
    )


#: **The pre-move DRIVER loop's own OUTPUT, banked.** Captured from a script holding the driver's
#: host-side loop and its ``_harvest`` closure before the loop moved into the model, and re-verified
#: independently by re-running it in a ``git worktree`` detached at that tree, in which the
#: driver still holds the ``while``. The copied loop was confirmed AST-identical (docstrings
#: stripped) to that tree's own.
#:
#: **The one-scan conversion is gated against these, not against a fresh capture**, which is the
#: provenance claim that matters: the reference is the code production actually ran. The relocated
#: eager backend reproduced all seven; the one-scan path reproduces the integer-second ones bitwise
#: and the trajectory to 1 ULP in dt (below).
_PREMOVE_SHA256 = {
    "H_final": "56c54d684486efb2bebd13f683c3f195caceda51b45d2d4ef1ac4d10f8100538",
    "H_years": "c30cd4f77ca95a55e6869e50d21866071ca474dc2b68487b62537904a3febb77",
    "step_H": "7b40a2ad857d2130227954334dfa664d7e0324c3b5088aa81950b3a6e20aa1a2",
    "step_t": "018ac3d9f6e70eba20129c662fb41306c88a222881de314ad90f0b6bf96904f6",
    "dts": "3b26d2d7b86b584b1f68ca6a9de3819dfecf1804d153192d7c843e0d152ebd00",
    "spi": "3d82e8de915d1b0b0d8d8da9a8ada5dd8fb6e920a64073dba9e9d1aaa62a7a11",
    "times": "a4aef55d7b699c8cdfc27dcde11fbcef21dd3db1990b34b1d575b3264ab79d24",
}

#: The same pre-move arrays, hashed in the TWO FORMS the conversion can claim bitwise, derived from
#: the block above rather than transcribed (a hard-coded bank is a second copy of a measured array;
#: a hash of a derived view is not, and the derivation is one line, checked by the row below against
#: the banked arrays themselves).
#:
#: * ``sched_s`` — the schedule as WHOLE SECONDS, ``rint(dts * SPY)``, integer. MALI's own dt
#:   quantum, exact on both sides, asserted with ``==``.
#: * ``H_final_r9`` — the final thickness rounded to 9 decimals (nanometres). The trajectory differs
#:   from the pre-move loop's by 1 ULP in the dt handed to the processes — XLA lowers a
#:   constant-divisor division to a reciprocal multiply under ``jit`` and the eager loop ran
#:   unjitted — which is ~2.5e-17 relative and cannot survive a bitwise hash. Rounding to nanometres
#:   states the quantum instead of tolerating an unnamed one.
_PREMOVE_DERIVED_SHA256 = {
    "sched_s": "87fc742d63e8b646d249690877571ea4bb080e95a393562fbb57fa781f05cbf1",
    "H_final_r9": "620d3c1c293bbce000e9fcbcde58984343537709022eee54584e52e641ee48a3",
}

#: The same loop, off the whole-second boundary (``u0 = 9.7``, 4 forcing intervals, realised [2, 2,
#: 3, 3]), captured from the eager backend, which the block above proves is the pre-move driver loop
#: as a function (all seven hashes). ``_PREMOVE_SHA256``'s own fixture sits at
#: ``0.5 * dc / |u| = 50 yr`` exactly, an integer number of seconds, where a 2-ULP difference in
#: ``max|u|`` moves ``floor`` by a whole second — so the EXACT claim has to be made where the bound
#: is not on the boundary, and the bounded one is made there (both rows below).
_PREMOVE_OFFBOUNDARY_SHA256 = {
    "sched_s": "774daa7130a14c6b70c85e7d00cc62992d479ef153a533062d8a6dfce777a079",
    "H_final_r9": "0ade530ed46ea1fff7f30d55c22e79d098b842da01255ef2f488e0c5ba3599d7",
}


def _one_scan_run_arrays(n_years: int = 3) -> dict:
    """The pre-move driver's per-year bookkeeping, through the one traced scan that replaced it.

    The same seven arrays ``_PREMOVE_SHA256`` holds.

    The pre-move loop called ``forward`` once per forcing interval and harvested
    on the host; this makes one call over all of them, which is the change. The
    capacity is 4 against a realised [2, 2, 3], so a third of the slots are
    padded and the arrays still have to come out the same.

    Args:
        n_years: The years run.

    Returns:
        The seven arrays, by name.
    """
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(10.0, n_intervals=n_years)
    traj = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        n_intervals=n_years,
        steps_per_interval=4,
        t0=0.0,
        observe=obs,
        observe_interval=lambda m, s: s.H,
    )
    m = np.asarray(traj.live).astype(bool)
    ends = np.asarray(traj.t_ends)[m]
    spi = np.asarray(traj.steps_per_interval)
    return {
        "H_final": np.asarray(traj.state.H),
        "H_years": np.asarray(traj.interval_observed),
        "step_H": np.asarray(traj.observed[1])[m],
        "step_t": ends * 365.0,
        "dts": np.asarray(traj.dts)[m],
        "spi": spi,
        "times": ends[np.cumsum(spi) - 1],
    }


def test_the_padded_scan_reproduces_the_PRE_MOVE_driver_loops_schedule() -> None:
    """**The bitwise proof for the conversion, and its baseline is not freshly captured.

    It chains to the banked one.**.

    ``_PREMOVE_SHA256`` was taken from the driver's own host-side loop, and re-verified in a
    ``git worktree`` detached at the pre-move tree. This row re-derives those arrays through the one
    traced scan that replaced the loop, so the comparison reaches back to the code production
    actually ran rather than to an intermediate.

    **TWO FIXTURES, because the claim is different at each — and choosing only the first would be a
    tolerance decision wearing a fixture's clothes.**

    * **Off the whole-second boundary (u = 9.7): the schedule is bitwise** — 10 steps over 4 forcing
      intervals, realised [2, 2, 3, 3], identical to the second; and the final thickness is
      identical to 9 decimals (nanometres). The residual is **2.5e-17 relative**, and its mechanism
      is named rather than tolerated: XLA under ``jit`` lowers ``x / SECONDS_PER_YEAR`` (a
      compile-time constant divisor) to a multiply by the reciprocal, which differs from an IEEE
      division by 1 ULP — ``238375396.0 / 31536000.0`` is ``7.558834221207509`` unjitted and
      ``...508`` jitted. The eager loop ran op-by-op and got the division; the scan is compiled and
      gets the reciprocal. That 1 ULP is in the dt handed to the processes, and it is the whole
      difference.
    * **On the boundary (u = 10.0, where ``0.5 dc/|u|`` is exactly 50 yr): at most one floor quantum
      per step, and the alignment absorbs it.** Measured: two steps differ by exactly 1 s
      (``1576800000/946080000`` against ``1576799999/946080001``) and every per-interval sum is
      equal. A larger gap is a real disagreement and this row fails on it.

    **And a third thing this conversion fixed rather than tolerated.** The pre-move loop
    re-quantised the clock on the host every step (``t += round(dt * SPY)``), which hid that
    ``adaptive_dt``'s alignment term was not whole seconds — a float difference of two large
    numbers, drifting up to **3e-8 s** per aligned step. With one scan there is no host to do it, so
    the quantum is in the law, where MALI's own integer-second clock has it.
    """
    import hashlib

    def _sha(a: "ArrayLike") -> str:
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    # ---- Arm 1: off the boundary — the EXACT claim ------------------------
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(9.7, n_intervals=4)
    traj = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        n_intervals=4,
        steps_per_interval=8,
        t0=0.0,
        observe=obs,
    )
    live = np.asarray(traj.live).astype(bool)
    spi = [int(x) for x in np.asarray(traj.steps_per_interval)]
    sched_s = np.rint(np.asarray(traj.dts)[live] * SECONDS_PER_YEAR).astype(np.int64)
    print(f"\noff-boundary (u=9.7): spi {spi}, {int(live.sum())} live of {live.size} slots")
    # Coverage: the run must vary its steps per interval and pad, or neither the
    # schedule claim nor the capacity is being exercised.
    assert spi == [2, 2, 3, 3], f"the fixture realised {spi}, not the banked [2, 2, 3, 3]"
    assert live.size - live.sum() > 0, "no padded slot — the capacity is not exercised"
    assert _sha(sched_s) == _PREMOVE_OFFBOUNDARY_SHA256["sched_s"], (
        f"the one-scan schedule {sched_s.tolist()} s is not the pre-move loop's. "
        "The schedule is whole seconds on both sides — MALI's own dt quantum — so "
        "this claim is exact and a difference here is a difference in MALI's rule"
    )
    assert (
        _sha(np.round(np.asarray(traj.state.H), 9)) == (_PREMOVE_OFFBOUNDARY_SHA256["H_final_r9"])
    ), "the trajectory moved by more than a nanometre against the pre-move driver loop"

    # ---- Arm 2: on the boundary — the bounded claim, and the banked seven --
    _check_one_scan_schedule(_sha)


def _check_one_scan_schedule(
    _sha: "Callable[..., str]",
) -> "None":
    """The one-scan run's schedule and arrays against the driver loop's bank.

    Args:
        _sha: The digest of an array.
    """
    got = _one_scan_run_arrays()
    sha = {k: _sha(v) for k, v in got.items()}
    assert got["spi"].tolist() == [2, 2, 3], (
        f"the boundary fixture realised {got['spi'].tolist()} — the banked hashes "
        "were taken on a [2, 2, 3] schedule"
    )
    exact = sorted(k for k, v in _PREMOVE_SHA256.items() if sha[k] == v)
    ref_s = np.asarray(
        [1576800000, 946080000, 1339013194, 1183866806, 1146732838, 1071458224, 304688938],
        dtype=np.int64,
    )
    # The transcribed array is cross-checked against its own BANK, not trusted (a transcription is
    # not a citation).
    assert _sha(ref_s) == _PREMOVE_DERIVED_SHA256["sched_s"], (
        "the boundary schedule written into this row does not hash to its banked "
        "value — the transcription is wrong, not the code"
    )
    got_s = np.rint(got["dts"] * SECONDS_PER_YEAR).astype(np.int64)
    off = np.abs(got_s - ref_s)
    interval_s = round(80.0 * SECONDS_PER_YEAR)
    sums = np.add.reduceat(got_s, [0, 2, 4])
    print(
        f"on-boundary (u=10.0): bitwise {exact}; per-step |ds| {off.tolist()} s; "
        f"interval sums {sums.tolist()} vs {interval_s}"
    )
    assert exact == ["spi", "times"], (
        f"{exact} reproduce the pre-move loop bitwise on the BOUNDARY fixture. The "
        "step counts and the interval instants are integer-second quantities and "
        "must; the schedule itself is one floor quantum away by construction there"
    )
    assert off.max() <= 1, (
        f"the boundary schedule differs by up to {int(off.max())} s from the "
        "pre-move loop's. At most ONE floor quantum is a last-bit difference in "
        "max|u| crossing an exact integer second; more is a disagreement"
    )
    assert off.max() == 1, (
        "the boundary fixture no longer differs at all — it has stopped being the "
        "boundary case and the bound below is not being tested"
    )
    np.testing.assert_array_equal(sums, interval_s)


def test_fd_vs_adjoint_through_a_MOVING_cfl_with_the_schedule_HELD() -> None:
    """**The adjoint gate the other one could not be.**.

    ``test_fd_vs_adjoint_through_the_schedule`` is real, but its fixture pins the CFL at the
    no-moving-ice cap (that row now asserts it), so it certifies the adjoint through a schedule that
    cannot move. This row moves it: ``dt`` changes by 0.296x for a 1.5x change in H, asserted.

    **What is compared, and the FD arm's schedule is held.** MALI floors dt to whole seconds
    (``fe_rk.F:1435``), so ``d(dt)/d(state)`` is exactly zero almost everywhere and the adjoint is
    exact for the realised schedule — and for nothing else. An FD arm that re-chooses its own
    schedule at h +/- eps therefore measures a secant across a different function at each end.
    Measured, and it is not a small effect: at eps = 1e-3 the two arms' schedules differ by
    **77,204 s** and the free-schedule gap is **1.549e-2**, while the same eps with the schedule
    held reads **2.615e-11** — nine orders, on the same probe. So the FD arm runs
    ``_forward_prescribed`` on the schedule the adaptive run realised.

    **Banked on the pre-conversion tree.** This row was run before the one-scan conversion, in a
    detached ``git worktree``, and read **2.489e-11** with ``AD = 2.217951381873e+03``. The
    conversion reproduces both, and the AD value is bitwise identical from 0 to 54 padded slots: the
    reference is not a number the conversion produced.

    **And the fixed-dt variant's lane**: ``dt_fixed`` through the same padded scan on the same
    moving-CFL fixture, the step from the rule's own formula at the start, held to the same band and
    the same capacity independence.
    """
    moving_cfl_setup = _moving_cfl_setup()
    ads, rels = {}, {}
    for capacity in (3, 4, 8, 16):
        g = jax.grad(lambda h, _c=capacity: jnp.sum(moving_cfl_setup.adaptive(h, _c).state.H ** 2))(
            moving_cfl_setup.h0
        )
        ads[capacity] = float(jnp.vdot(g, moving_cfl_setup.d))
        rels[capacity] = abs(ads[capacity] - moving_cfl_setup.fd) / max(
            abs(moving_cfl_setup.fd), 1.0
        )
        dead = int(
            np.asarray(moving_cfl_setup.adaptive(moving_cfl_setup.h0, capacity).live).size - 10
        )
        print(
            f"  capacity {capacity:2d} ({dead:2d} padded): "
            f"AD {ads[capacity]:.12e}  rel {rels[capacity]:.3e}"
        )

    # ---- The fixed-dt variant's lane --------------------------------------------
    # `dt_fixed` through the same padded scan and the same probe. Its step is the rule's own formula
    # at the fixture's start — n = ceil(interval / the smallest adaptive proposal),
    # dt = ceil(interval / n) whole seconds (`inversion/walks.py`'s `FixedStep._n_for` / `dt_s`,
    # pinned by `test_dt_control`) — and it is held for the whole walk, so the FD arms need no held
    # schedule: nothing in the step depends on the state. The CFL falls as the ice thickens (the
    # adaptive walk's [2, 2, 3, 3]), and this fixture runs at CFL fraction 1.0, so the START's n (2,
    # a 40-year step) runs ABOVE the raw bound in the later intervals — the step MALI's fixed-dt
    # mode aborts on (`fe_rk.F:988-994`, mirrored: the model refuses it, `test_dt_derivative`'s
    # abort row). The lane therefore takes the rule's n at the walk's smallest proposal — what the
    # rule reads off the record after one walk — which is admissible everywhere: n = 3, three equal
    # steps against the CFL's [2, 2, 3, 3], asserted below.
    interval_s = float(moving_cfl_setup.cfg.adaptive_force_interval) * SECONDS_PER_YEAR
    min_bound_s = float(
        np.asarray(moving_cfl_setup.base.cfl_bound)[
            np.asarray(moving_cfl_setup.base.live).astype(bool)
        ].min()
    )
    min_bound_s *= SECONDS_PER_YEAR
    n_fixed = max(1, int(np.ceil(interval_s / min_bound_s - 1e-9)))
    dt_fixed = jnp.asarray(float(np.ceil(interval_s / n_fixed)))
    assert float(dt_fixed) <= min_bound_s, (float(dt_fixed), min_bound_s)

    def fixed(h: "jax.Array", capacity: int) -> "Trajectory":
        return forward(
            moving_cfl_setup.mesh,
            moving_cfl_setup.cfg,
            moving_cfl_setup.state0.with_(H=h),
            None,
            moving_cfl_setup.procs,
            n_intervals=4,
            steps_per_interval=capacity,
            t0=0.0,
            observe=moving_cfl_setup.obs,
            dt_fixed=dt_fixed,
        )

    fd_f = float(
        (
            jnp.sum(
                fixed(moving_cfl_setup.h0 + moving_cfl_setup.eps * moving_cfl_setup.d, 8).state.H
                ** 2
            )
            - jnp.sum(
                fixed(moving_cfl_setup.h0 - moving_cfl_setup.eps * moving_cfl_setup.d, 8).state.H
                ** 2
            )
        )
        / (2 * moving_cfl_setup.eps)
    )
    ads_f, rels_f = {}, {}
    for capacity in (3, 4, 8, 16):
        g = jax.grad(lambda h, _c=capacity: jnp.sum(fixed(h, _c).state.H ** 2))(moving_cfl_setup.h0)
        ads_f[capacity] = float(jnp.vdot(g, moving_cfl_setup.d))
        rels_f[capacity] = abs(ads_f[capacity] - fd_f) / max(abs(fd_f), 1.0)
        print(
            f"  fixed n {n_fixed} (dt {float(dt_fixed):.0f} s), capacity {capacity:2d}: "
            f"AD {ads_f[capacity]:.12e}  rel {rels_f[capacity]:.3e}"
        )
    fixed_base = fixed(moving_cfl_setup.h0, 8)
    _check_through_lane(
        moving_cfl_setup.adaptive,
        ads,
        ads_f,
        moving_cfl_setup.base,
        moving_cfl_setup.cfg,
        moving_cfl_setup.d,
        dt_fixed,
        moving_cfl_setup.eps,
        moving_cfl_setup.fd,
        fd_f,
        fixed_base,
        moving_cfl_setup.h0,
        moving_cfl_setup.mesh,
        n_fixed,
        moving_cfl_setup.obs,
        moving_cfl_setup.procs,
        rels,
        rels_f,
        moving_cfl_setup.sched,
        moving_cfl_setup.state0,
    )
    for capacity, rel in rels_f.items():
        assert rel <= 1.0e-9, f"AD/FD through the FIXED-dt scan at capacity {capacity}: {rel:.3e}"
    assert len(set(ads_f.values())) == 1, f"the fixed lane's adjoint moves with capacity: {ads_f}"

    assert [int(x) for x in np.asarray(moving_cfl_setup.base.steps_per_interval)] == [2, 2, 3, 3], (
        "the fixture no longer varies its steps per interval — a constant count "
        "would not exercise the padding this row is measuring through"
    )
    for capacity, rel in rels.items():
        assert rel <= 1.0e-9, (
            f"AD/FD through the padded scan at capacity {capacity}: {rel:.3e}. The "
            "banked pre-conversion value is 2.489e-11 (2 intervals) / 2.615e-11 "
            "(4 intervals); a tolerance is never widened to admit a disagreement "
            "we do not understand"
        )
    assert len(set(ads.values())) == 1, (
        f"the adjoint depends on the compiled capacity: {ads}. Padding must not "
        "reach the cotangent — it did not, from 2 to 54 padded slots"
    )


def _moving_cfl_setup() -> "types.SimpleNamespace":
    """The moving-CFL fixture, its coverage asserted, and the held-schedule FD.

    Returns:
        A namespace: ``adaptive``, the run on the adaptive schedule, from a thickness and a
        capacity; ``base``, the adaptive run at the starting thickness; ``cfg``, the fixture's
        configuration; ``d``, the direction; ``eps``, the FD step; ``fd``, the held-schedule FD
        derivative; ``h0``, the starting thickness; ``mesh``, the fixture's mesh; ``obs``, the
        observation; ``procs``, the fixture's processes; ``sched``, the adaptive run's live steps;
        ``state0``, the starting state.
    """
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(9.7, n_intervals=4)

    # ---- Coverage, asserted: the CFL must actually depend on the state ----
    dt_ref = float(adaptive_dt_unaligned(mesh, state0, cfg))
    hi = state0.with_(H=state0.H * 1.5)
    hi = hi.with_(u_edge=procs[0](mesh, cfg, hi, None, 0.0, 0.0).u_edge)
    dt_hi = float(adaptive_dt_unaligned(mesh, hi, cfg))
    print(
        f"\ncoverage: dt(H) {dt_ref:.4e} s, dt(1.5H) {dt_hi:.4e} s (x{dt_hi / dt_ref:.4f}), "
        f"cap {CFL_BIG_NUMBER_S:.1e}"
    )
    assert dt_ref < 0.5 * CFL_BIG_NUMBER_S, (
        f"dt = {dt_ref:.4e} s sits at the no-moving-ice cap — the schedule cannot "
        "move on this fixture and the row would certify a frozen one"
    )
    assert abs(dt_hi / dt_ref - 1.0) > 0.1, "dt does not move with the state"

    def adaptive(h: "jax.Array", capacity: int) -> "Trajectory":
        return forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            procs,
            n_intervals=4,
            steps_per_interval=capacity,
            t0=0.0,
            observe=obs,
        )

    h0 = state0.H
    d = jnp.asarray(np.random.default_rng(9).standard_normal(mesh.n_cells))
    base = adaptive(h0, 8)
    sched = np.asarray(base.dts)[np.asarray(base.live).astype(bool)]

    def frozen(h: "jax.Array") -> "jax.Array":
        t = forward(mesh, cfg, state0.with_(H=h), None, procs, dts=sched, t0=0.0, observe=obs)
        return jnp.sum(t.state.H**2)

    eps = 1.0e-3
    fd = float((frozen(h0 + eps * d) - frozen(h0 - eps * d)) / (2 * eps))
    return types.SimpleNamespace(
        adaptive=adaptive,
        base=base,
        cfg=cfg,
        d=d,
        eps=eps,
        fd=fd,
        h0=h0,
        mesh=mesh,
        obs=obs,
        procs=procs,
        sched=sched,
        state0=state0,
    )


def _check_through_lane(
    adaptive: "Callable[..., Trajectory]",
    ads: "dict[int, float]",
    ads_f: "dict[int, float]",
    base: "Trajectory",
    cfg: "Config",
    d: "jax.Array",
    dt_fixed: "jax.Array",
    eps: "float",
    fd: "float",
    fd_f: "float",
    fixed_base: "Trajectory",
    h0: "jax.Array",
    mesh: "Mesh",
    n_fixed: "int",
    obs: "Callable[..., tuple]",
    procs: "tuple[Process, ...]",
    rels: "dict[int, float]",
    rels_f: "dict[int, float]",
    sched: "np.ndarray",
    state0: "ModelState",
) -> "None":
    """The through lane's derivative against FD on the realised schedule.

    Args:
        adaptive: The run on the adaptive schedule, from a thickness and a capacity.
        ads: The adjoint's directional derivative, by capacity.
        ads_f: The fixed lane's adjoint directional derivative, by capacity.
        base: The adaptive run at the starting thickness.
        cfg: The fixture's configuration.
        d: The direction.
        dt_fixed: The fixed lane's step [s].
        eps: The FD step.
        fd: The held-schedule FD derivative.
        fd_f: The fixed lane's FD derivative.
        fixed_base: The fixed lane's run at the starting thickness.
        h0: The starting thickness.
        mesh: The fixture's mesh.
        n_fixed: The fixed lane's steps per interval.
        obs: The observation.
        procs: The fixture's processes.
        rels: The adjoint's relative error against FD, by capacity.
        rels_f: The fixed lane's relative error, by capacity.
        sched: The adaptive run's live steps.
        state0: The starting state.
    """
    import os

    fixed_steps = [int(x) for x in np.asarray(fixed_base.steps_per_interval)]

    # ---- The through lane -----------------------------------------------------------------
    # `dt_derivative="through"`: the step's two roundings pass their tangent, so the derivative
    # carries the step's dependence on its CFL velocity — the exact derivative of the forward with
    # dt unfloored, evaluated on the realised schedule. A held-schedule FD cannot judge it (the row
    # above holds its schedule by design), and a free-schedule FD on the floored forward crosses
    # whole-second jumps (`test_the_schedule_CROSSING_is_measured_not_absorbed`: a constant 1.5e-2
    # gap), so the FD arm here is the unfloored forward with its schedule free (a test-side patch of
    # the module's two named roundings; nothing under `src/` carries it). Three readings: the
    # through gradient of the unfloored forward against that FD (the tangent rule, exact up to FD
    # truncation — the row's own band), the through gradient of the production forward against it
    # (what an inversion runs; the evaluation point differs by under one second per step, so the gap
    # is bounded by the quantum over the step, here ~1e-9), and the held gradient against it — the
    # control that lets the lane fail. And what lets it fail at all, asserted: the probe moves the
    # schedule, with equal step counts.
    from unittest import mock as _mock

    import jaxmali.model as _M

    def through(h: "jax.Array", capacity: int = 8) -> "Trajectory":
        return forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            procs,
            n_intervals=4,
            steps_per_interval=capacity,
            t0=0.0,
            observe=obs,
            dt_derivative="through",
        )

    def cost_t(h: "jax.Array", _c: int = 8) -> "jax.Array":
        return jnp.sum(through(h, _c).state.H ** 2)

    ads_t = {c: float(jnp.vdot(jax.grad(cost_t)(h0, c), d)) for c in (3, 8)}
    unfloored = _mock.patch.multiple(
        _M, _floor_s=lambda x, derivative="held": x, _round_s=lambda x, derivative="held": x
    )
    with unfloored:
        tp, tm = adaptive(h0 + eps * d, 8), adaptive(h0 - eps * d, 8)
        fd_free = float((jnp.sum(tp.state.H**2) - jnp.sum(tm.state.H**2)) / (2 * eps))
        ad_t_unfloored = float(jnp.vdot(jax.grad(cost_t)(h0), d))
    sp, sm = (np.asarray(t.dts)[np.asarray(t.live).astype(bool)] for t in (tp, tm))
    assert sp.shape == sm.shape == sched.shape, (sp.shape, sm.shape, sched.shape)
    moved_s = float(np.abs(sp - sm).sum() * SECONDS_PER_YEAR)
    rel_t_unfloored = abs(ad_t_unfloored - fd_free) / abs(fd_free)
    rel_t = abs(ads_t[8] - fd_free) / abs(fd_free)
    rel_held_free = abs(ads[8] - fd_free) / abs(fd_free)
    quantum = float(np.max(1.0 / (sched * SECONDS_PER_YEAR)))  # one second over the step
    print(
        f"  THROUGH lane: FD(unfloored, schedule free; moved {moved_s:.0f} s) {fd_free:.12e}; "
        f"AD through/unfloored {ad_t_unfloored:.12e} (rel {rel_t_unfloored:.3e}); AD "
        f"through/production {ads_t[8]:.12e} (rel {rel_t:.3e}, quantum/step {quantum:.1e}); "
        f"AD held {ads[8]:.12e} (rel {rel_held_free:.3e})"
    )

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "onescan_fd_adjoint.npz"),
        fd=fd,
        ad=np.asarray([ads[c] for c in sorted(ads)]),
        capacities=np.asarray(sorted(ads)),
        rel=np.asarray([rels[c] for c in sorted(rels)]),
        schedule_s=np.rint(sched * SECONDS_PER_YEAR),
        fd_fixed=fd_f,
        ad_fixed=np.asarray([ads_f[c] for c in sorted(ads_f)]),
        rel_fixed=np.asarray([rels_f[c] for c in sorted(rels_f)]),
        n_fixed=n_fixed,
        dt_fixed_s=float(dt_fixed),
        fd_free_unfloored=fd_free,
        ad_through=ads_t[8],
        ad_through_unfloored=ad_t_unfloored,
        rel_through=rel_t,
        rel_through_unfloored=rel_t_unfloored,
        rel_held_vs_free=rel_held_free,
        schedule_moved_s=moved_s,
    )
    assert moved_s > 1.0, "the probe did not move the unfloored schedule — the lane cannot fail"
    assert rel_t_unfloored <= 1.0e-9, (ad_t_unfloored, fd_free, rel_t_unfloored)
    assert rel_t <= 1.0e-7, (ads_t[8], fd_free, rel_t, quantum)
    assert rel_held_free > 100.0 * max(rel_t, 1e-300), (rel_held_free, rel_t)
    assert len(set(ads_t.values())) == 1, f"the through adjoint moves with capacity: {ads_t}"
    assert fixed_steps == [n_fixed] * 4 and fixed_steps != [
        int(x) for x in np.asarray(base.steps_per_interval)
    ], (fixed_steps, n_fixed)


def test_the_schedule_CROSSING_is_measured_not_absorbed() -> None:
    """**The filtered probes, reported.

    A filter is a finding, and the reason the row above holds its schedule.**.

    The gate above evaluates FD on the schedule the adaptive run realised. That is a filter, and a
    filter is a finding: the probes it excludes are the ones where the schedule moved, and those
    carry exactly the physics the gate cannot see. So they are measured here instead of being
    dropped.

    ``dt`` is floored to whole seconds, so ``d(dt)/d(state)`` is zero a.e. and the adjoint carries
    no schedule sensitivity. A finite-difference probe of size eps moves the realised schedule by an
    amount linear in eps (measured below: 10x per decade), so the term it contributes to a central
    difference is O(eps)/O(eps) — a CONSTANT relative gap, which is exactly the signature observed
    and is why it does not shrink with eps the way a truncation error would. Below one whole second
    of displacement the two agree again.

    **This is a property of MALI's schedule, not of the padding.** The same table reads identically
    at every compiled capacity (2 padded slots to 54), and the adjoint is bitwise
    capacity-independent — so an inversion through this model recovers a control for the
    realised-schedule model, which this row states.
    """
    adaptive, d, h0 = _crossing_setup()

    def sched_of(tr: "Trajectory") -> "np.ndarray":
        return np.rint(
            np.asarray(tr.dts)[np.asarray(tr.live).astype(bool)] * SECONDS_PER_YEAR
        ).astype(np.int64)

    base = adaptive(h0)
    base_s = sched_of(base)
    ad = float(jnp.vdot(jax.grad(lambda h: jnp.sum(adaptive(h).state.H ** 2))(h0), d))
    rows = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-6, 1e-8):
        sp, sm = sched_of(adaptive(h0 + eps * d)), sched_of(adaptive(h0 - eps * d))
        moved = int(np.abs(sp - base_s).sum() + np.abs(sm - base_s).sum())
        fd = float(
            (
                jnp.sum(adaptive(h0 + eps * d).state.H ** 2)
                - jnp.sum(adaptive(h0 - eps * d).state.H ** 2)
            )
            / (2 * eps)
        )
        rows.append((eps, moved, abs(ad - fd) / max(abs(fd), 1.0)))
        print(f"\n  eps {eps:g}: schedule moved {moved:>8d} s   AD/FD rel {rows[-1][2]:.3e}")

    # The claims, each falsifiable.
    _check_crossing_rows(rows)


def _crossing_setup() -> "tuple[Callable[[jax.Array], Trajectory], jax.Array, jax.Array]":
    """The crossing row's fixture: the adaptive run, its start and a direction.

    Returns:
        ``adaptive``, the run on the adaptive schedule, from a thickness; ``d``, the direction;
        ``h0``, the starting thickness.
    """
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(9.7, n_intervals=4)
    h0 = state0.H
    d = jnp.asarray(np.random.default_rng(9).standard_normal(mesh.n_cells))

    def adaptive(h: "jax.Array") -> "Trajectory":
        return forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            procs,
            n_intervals=4,
            steps_per_interval=8,
            t0=0.0,
            observe=obs,
        )

    return adaptive, d, h0


def _check_crossing_rows(
    rows: "list[tuple[float, int, float]]",
) -> "None":
    """The crossing probes: the schedule moves, its gap is constant, then collapses.

    Args:
        rows: Per probe step: the step, the schedule's displacement [s] and the derivative gap.
    """
    assert rows[0][1] > 100000, "the widest probe did not move the schedule at all"
    assert rows[-1][1] == 0, "even the smallest probe moved the schedule — no frozen arm exists"
    # displacement is linear in eps: a decade of eps is a decade of seconds.
    ratio = rows[1][1] / max(rows[2][1], 1)
    assert 5.0 < ratio < 20.0, (
        f"schedule displacement scaled by {ratio:.1f}x over one decade of eps, not "
        "~10x — it is not linear in eps and the constant-gap explanation does not hold"
    )
    # and the gap is CONSTANT while the schedule moves, then collapses when it stops.
    assert abs(rows[0][2] / rows[2][2] - 1.0) < 0.05, (
        f"the free-schedule gap moved from {rows[0][2]:.3e} to {rows[2][2]:.3e} across "
        "two decades of eps — a constant relative gap is the schedule term's signature"
    )
    assert rows[-1][2] < rows[0][2] / 1000.0, (
        f"freezing the schedule ({rows[-1][1]} s moved) left the gap at {rows[-1][2]:.3e} "
        f"against {rows[0][2]:.3e} — the schedule is then not what the gap was"
    )


def test_a_ZERO_INTERVAL_run_is_MALIs_RECORD_0_DIAGNOSTIC_and_advects_nothing() -> None:
    """A zero-interval run is MALI's record-0 diagnostic and advects nothing.

    **A snapshot is a trajectory with no prognostic steps**, and it is MALI's own init rather
    than a degenerate scan.

    ``mpas_li_core.F:816-843``: with ``config_start_time == config_stop_time`` MALI solves the
    velocity on the state as read (``:819``), runs ``li_calve_ice`` at ``deltat = 0`` (``:838``),
    writes record 0 and stops. It does not advect, apply a surface mass balance, or step a thermal
    column — there is no step to do them in. That is exactly what a snapshot inversion optimizes,
    through `Model.from_case` on a zero-length case.

    Same fixture as the row above, deliberately: a 7-cell chain with a detached berg at {5, 6} and a
    velocity that depends on it (``u = u0 (1 + H[5]/100)``), so an order defect is a factor of 2
    rather than a rounding difference. Four clauses:

    1. the record's velocity is the startup solve — the pre-removal geometry;
    2. the record's thickness is post-removal — ``li_calve_ice`` at dt = 0 ran;
    3. **nothing advected**: the thickness away from the berg is ``state0``'s, bitwise. This is the
       clause that fails if the zero-interval branch folds the whole tuple instead of the head, and
       the fixture's mass process has a non-zero divergence at these cells, which is what makes it
       able to;
    4. the trajectory shape is the record's: one observation, ``t_ends = [t0]``, and no schedule
       (``dts`` / ``live`` are ``None``, the fixed-dt path's own "no schedule" shape) — so a
       driver's per-interval post-flight has nothing to check rather than something to mis-shape.

    Negative control, asserted to have landed: the whole tuple folded once by hand. It must differ
    from the reference on the thickness, or clause 3 is asserting something the fixture cannot
    violate.
    """
    from jaxmali.model import compose
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1, dx=1000.0)
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0])
    cfg = stepping_config(
        front_maintenance_smoothing="none",
        adaptive_max_dt=SECONDS_PER_YEAR,
        adaptive_force_interval=2.0,
    )

    def vel_fn(m: "Mesh", s: "ModelState", c: "Controls") -> "jax.Array":
        return uniform_flow_on_edges(m, 3.0, 0.0) * (1.0 + s.H[5] / 100.0)

    vel = velocity_process(vel_fn)
    mass = continuity_process(smb_fn=lambda t: jnp.zeros(mesh.n_cells))
    berg = remove_icebergs_process(bed)
    procs = compose(solver=vel, conservation=(mass,), parameterizations=(berg,))
    assert procs[0] is vel
    state0 = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))

    # MALI's :819 then :838, by hand.
    s = vel(mesh, cfg, state0, None, 0.0, cast("jax.Array", 0.0))
    u_startup = np.asarray(s.u_edge)
    s = berg(mesh, cfg, s, None, 0.0, cast("jax.Array", 0.0))
    ref_H = np.asarray(s.H)
    assert float(np.asarray(state0.H)[5]) == 100.0 and float(ref_H[5]) == 0.0

    # Negative control: fold the whole tuple once (i.e. take a step). Asserted to
    # have landed — it must move the thickness, or clause 3 below is vacuous.
    _check_zero_interval_record(cfg, mesh, procs, ref_H, state0, u_startup)


def _check_zero_interval_record(
    cfg: "Config",
    mesh: "Mesh",
    procs: "tuple[Callable[..., ModelState], ...]",
    ref_H: "np.ndarray",
    state0: "ModelState",
    u_startup: "np.ndarray",
) -> "None":
    """The zero-interval run against MALI's record 0, step by step.

    Args:
        cfg: The fixture's configuration.
        mesh: The fixture's mesh.
        procs: The composed processes.
        ref_H: The thickness after the startup solve and the calving at dt 0, MALI's sequence by
            hand.
        state0: The starting state.
        u_startup: The startup solve's velocity.
    """
    w = state0
    for p in procs:
        w = p(mesh, cfg, w, None, 1.0, cast("jax.Array", 0.0))
    nc_moved = float(np.abs(np.asarray(w.H) - ref_H).max())
    assert nc_moved > 1e-6, (
        f"folding the whole tuple moves the thickness by only {nc_moved:.3e} — the "
        "fixture cannot distinguish the record-0 diagnostic from a step, so clause 3 "
        "would pass without asserting anything"
    )

    traj = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        n_intervals=0,
        steps_per_interval=8,
        observe=lambda m, st: (st.H, st.u_edge),
    )
    H_obs, u_obs = (np.asarray(a) for a in traj.observed)
    assert H_obs.shape == (1, mesh.n_cells) and u_obs.shape == (1, mesh.n_edges)
    # 1 — the startup solve, on the pre-removal geometry
    np.testing.assert_array_equal(u_obs[0], u_startup)
    np.testing.assert_array_equal(np.asarray(traj.state.u_edge), u_startup)
    # 2 — li_calve_ice at dt = 0 ran
    np.testing.assert_array_equal(H_obs[0][[5, 6]], 0.0)
    # 3 — nothing advected
    np.testing.assert_array_equal(H_obs[0], ref_H)
    keep = np.array([0, 1, 2, 3], dtype=int)  # away from the removed berg
    np.testing.assert_array_equal(H_obs[0][keep], np.asarray(state0.H)[keep])
    # 4 — the record's shape, and no schedule
    np.testing.assert_array_equal(np.asarray(traj.t_ends), [0.0])
    assert traj.dts is None and traj.live is None and traj.interval_observed is None

    # A resumed zero-interval run applies no projection (`.not. config_do_restart`),
    # so the berg survives: the same distinction the transient modes draw.
    warm = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        n_intervals=0,
        steps_per_interval=8,
        t0=3.0,
        observe=lambda m, st: st.H,
    )
    assert float(np.asarray(warm.state.H)[5]) > 0.0


def test_the_cold_start_projection_fires_AFTER_the_startup_velocity_solve_in_every_mode() -> None:
    """MALI's init order, read at `mpas_li_core.F:816-843`.

    The initial velocity solve runs first on the state as read (:819), then `li_calve_ice` runs with
    dt forced to 0 (:838) — *"because many calving laws require velocity-related fields, it needs to
    be called after velocity here"*. The first timestep advects with that velocity (`fe_rk.F:258`)
    and the next solve is the end-of-step one (:639). So MALI's first step moves ice with a velocity
    solved on a geometry that still carries the icebergs its init removed.

    The defect this pins: applying the flagged processes to `state0` before the scan makes the first
    head solve see the post-removal geometry, with the schedule bitwise the same in both orders (so
    a schedule gate cannot see it).

    The fixture, and why it can fail: a 7-cell chain with a detached berg at {5, 6}, and a velocity
    that depends on the berg — `u = u0 (1 + H[5]/100)` — so the pre- and post-removal solves differ
    by a factor 2 and the order leaves a signature in the first step's velocity and its thickness.
    All three stepping modes (fixed, prescribed, adaptive at the max-dt cap so dt = 1 yr in each)
    are asserted bitwise against MALI's sequence applied by hand with the model's processes (its
    re-mask `model.remask_after_init`), and the negative control is the pre-fix order applied by
    hand: it differs from the reference at step 1 on both u and H, which is
    the number proving the row can fail. The composed tuple comes through `compose()` so the solver
    leads and the berg process carries its `li_calve_ice_position`.
    """
    mesh = synthetic_planar_mesh(7, 1, dx=1000.0)  # 0.5 dx/|u| ~ 80 yr, so the cap binds
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0])  # detached berg at 5,6
    year = SECONDS_PER_YEAR
    cfg = stepping_config(
        front_maintenance_smoothing="none",
        adaptive_max_dt=year,  # the CFL bound is ~80 yr here, so dt = 1 yr by the cap
        adaptive_force_interval=2.0,
    )
    # The fixed-dt mode refuses an adaptive config (one run has one rule); the
    # front and mass processes read neither, so the two configs are one model.
    cold_start_setup = _cold_start_setup(bed, cfg, h, mesh)

    # The negative control: the pre-fix order (projection before the first
    # solve) by hand. It must differ from the reference at step 1 — on the
    # velocity by construction (factor 2 at the berg), and on the thickness.
    w = cold_start_setup.berg(mesh, cfg, cold_start_setup.state0, None, 0.0, cast("jax.Array", 0.0))
    for p in cold_start_setup.procs:
        w = p(mesh, cfg, w, None, 1.0, cast("jax.Array", 0.0))
    assert not np.allclose(np.asarray(w.u_edge), cold_start_setup.ref[0][1]), (
        "the velocity does not see the berg"
    )
    assert np.abs(np.asarray(w.H) - cold_start_setup.ref[0][0]).max() > 1e-6, (
        "the order leaves no thickness signature"
    )

    runs = {
        "fixed": forward(
            mesh,
            cold_start_setup.cfg_fixed,
            cold_start_setup.state0,
            None,
            cold_start_setup.procs,
            dt=1.0,
            n_steps=2,
            observe=cold_start_setup.obs,
        ),
        "prescribed": forward(
            mesh,
            cfg,
            cold_start_setup.state0,
            None,
            cold_start_setup.procs,
            dts=[1.0, 1.0],
            observe=cold_start_setup.obs,
        ),
        "adaptive": forward(
            mesh,
            cfg,
            cold_start_setup.state0,
            None,
            cold_start_setup.procs,
            n_intervals=1,
            steps_per_interval=2,
            observe=cold_start_setup.obs,
        ),
    }
    for name, traj in runs.items():
        H_obs, u_obs = (np.asarray(a) for a in traj.observed)
        if traj.live is not None:
            m = np.asarray(traj.live).astype(bool)
            assert m.sum() == 2, (name, m)
            H_obs, u_obs = H_obs[m], u_obs[m]
            np.testing.assert_array_equal(np.rint(np.asarray(traj.dts)[m] * year), year)
        for k in range(2):
            np.testing.assert_array_equal(
                H_obs[k], cold_start_setup.ref[k][0], err_msg=f"{name}: H after step {k + 1}"
            )
            np.testing.assert_array_equal(
                u_obs[k], cold_start_setup.ref[k][1], err_msg=f"{name}: u after step {k + 1}"
            )
        # The first step's velocity is the startup SOLVE (pre-removal geometry) on the post-removal
        # edges (the re-mask), and the berg is gone from the first step's own record (removed at
        # init, nothing flowed in during the step).
        np.testing.assert_array_equal(u_obs[0], cold_start_setup.u_first, err_msg=name)
        np.testing.assert_array_equal(H_obs[0][[5, 6]], 0.0, err_msg=name)

    # A resumed run applies no projection at all (`.not. config_do_restart`): the
    # berg survives the whole segment because nothing in the tuple removes it
    # except at init — the in-step removal above is the same process at dt > 0,
    # so here the tuple is the solver and mass only.
    traj = forward(
        mesh,
        cold_start_setup.cfg_fixed,
        cold_start_setup.state0,
        None,
        (cold_start_setup.vel, cold_start_setup.mass),
        dt=1.0,
        n_steps=1,
        t0=3.0,
        observe=cold_start_setup.obs,
    )
    assert float(np.asarray(traj.state.H)[5]) > 0.0


def _cold_start_setup(
    bed: "np.ndarray",
    cfg: "Config",
    h: "np.ndarray",
    mesh: "Mesh",
) -> "types.SimpleNamespace":
    """The cold-start fixture and MALI's sequence by hand.

    Args:
        bed: The bed, a shallow grounded stretch then deep water.
        cfg: The adaptive configuration.
        h: The thickness, an iceberg past a gap.
        mesh: The fixture's mesh.

    Returns:
        A namespace: ``berg``, the iceberg removal; ``cfg_fixed``, the fixed-step configuration;
        ``mass``, the continuity process; ``obs``, the observation; ``procs``, the composed
        processes; ``ref``, MALI's sequence by hand: the thickness after each step; ``state0``, the
        starting state; ``u_first``, the first step's transport velocity; ``vel``, the velocity
        process.
    """
    from jaxmali.model import compose
    from jaxmali.parameterizations.front import remove_icebergs_process

    cfg_fixed = stepping_config(front_maintenance_smoothing="none", adaptive_timestep=False)

    def vel_fn(m: "Mesh", s: "ModelState", c: "Controls") -> "jax.Array":
        return uniform_flow_on_edges(m, 3.0, 0.0) * (1.0 + s.H[5] / 100.0)

    vel = velocity_process(vel_fn)
    mass = continuity_process(smb_fn=lambda t: jnp.zeros(mesh.n_cells))
    berg = remove_icebergs_process(bed)
    assert getattr(berg, "applies_at_init", False) and getattr(vel, "refreshes_velocity", False)
    procs = compose(solver=vel, conservation=(mass,), parameterizations=(berg,))
    assert procs[0] is vel, "compose() must lead with the solver for this row to mean anything"
    state0 = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))

    def obs(m: "Mesh", s: ModelState) -> tuple:
        return (s.H, s.u_edge)

    # The reference: MALI's sequence by hand. :819 solve on the state as read,
    # :838 calve at dt = 0, then step 1 advects with that velocity and calves;
    # step 2 solves at the post-step geometry (the :639 solve) and repeats.
    s = vel(mesh, cfg, state0, None, 0.0, cast("jax.Array", 0.0))
    u_startup = np.asarray(s.u_edge)
    s = berg(mesh, cfg, s, None, 0.0, cast("jax.Array", 0.0))
    assert float(np.asarray(s.H)[5]) == 0.0 and float(np.asarray(state0.H)[5]) == 100.0
    # and the first step transports on the post-removal edges: the model's re-mask after
    # li_calve_ice, which the bank row holds to MALI's
    s = model.remask_after_init(mesh, cfg, s.with_(u_edge=jnp.asarray(u_startup)), (berg,))
    u_first = np.asarray(s.u_edge)
    s = mass(mesh, cfg, s, None, 1.0, cast("jax.Array", 0.0))
    s = berg(mesh, cfg, s, None, 1.0, cast("jax.Array", 0.0))
    ref = [(np.asarray(s.H), np.asarray(s.u_edge))]
    for p in procs:
        s = p(mesh, cfg, s, None, 1.0, cast("jax.Array", 1.0))
    ref.append((np.asarray(s.H), np.asarray(s.u_edge)))
    return types.SimpleNamespace(
        berg=berg,
        cfg_fixed=cfg_fixed,
        mass=mass,
        obs=obs,
        procs=procs,
        ref=ref,
        state0=state0,
        u_first=u_first,
        vel=vel,
    )


def test_the_cold_start_REMASKS_the_first_steps_transport_to_the_POST_REMOVAL_edges(
    monkeypatch: "pytest.MonkeyPatch",
) -> None:
    """The cold start re-masks the first step's transport to the post-removal edges.

    The cold-START re-mask (the source read): MALI's ``li_calve_ice`` at dt 0
    (``mpas_li_core.F:832-843``) recomputes the masks after its removals (``mpas_li_calving.F:212``,
    ``:328-346``), and the first step's ``li_layer_normal_velocity`` zeroes the transport's velocity
    off the edges no dynamic cell touches (``mpas_li_mask.F:654-660``,
    ``mpas_li_advection.F:1925-1946``), before the CFL is read (``fe_rk.F:834``). A head velocity
    masked on the state as read keeps an edge whose only dynamic cell the init emptied, and a
    sub-dynamic neighbour's ice crosses it where MALI holds 0.

    The fixture, and why it can fail: a chain whose floating collar (cell 2, 5 m, below the 10 m
    dynamic thickness) is kept by the iceberg fill's second pass while the dynamic cell behind it
    (cell 3) is an iceberg and is removed at init (``li_remove_icebergs``), with the flow running
    from the collar into the berg. Edge 2-3 is dynamic at the head and not after the removal. In all
    three stepping modes the first step is MALI's sequence by hand with the model's re-mask
    (`model.remask_after_init`), bitwise, and cell 3 holds exactly 0.
    Negative control: the re-mask replaced by the identity (the injection is counted), and the
    collar's ice crosses into cell 3 by more than 1e-3 m. The layered state re-masks
    ``u_layer`` and keeps ``u_edge`` (MALI's ``normalVelocity`` is not re-masked), and the snapshot,
    which runs no step, keeps the startup velocity.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali import model

    mesh = synthetic_planar_mesh(7, 1, dx=1000.0)
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    remask_setup = _remask_setup(bed, mesh)
    ref_h = np.asarray(remask_setup.s.H)
    assert ref_h[3] == 0.0

    def runs() -> dict:
        return {
            "fixed": forward(
                mesh,
                remask_setup.cfg_fixed,
                remask_setup.state0,
                None,
                remask_setup.procs,
                dt=1.0,
                n_steps=1,
                observe=remask_setup.obs,
            ),
            "prescribed": forward(
                mesh,
                remask_setup.cfg,
                remask_setup.state0,
                None,
                remask_setup.procs,
                dts=[1.0],
                observe=remask_setup.obs,
            ),
            "adaptive": forward(
                mesh,
                remask_setup.cfg,
                remask_setup.state0,
                None,
                remask_setup.procs,
                n_intervals=1,
                steps_per_interval=2,
                observe=remask_setup.obs,
            ),
        }

    def first(traj: "Trajectory") -> tuple:
        H_obs, u_obs = (np.asarray(a) for a in traj.observed)
        if traj.live is not None:
            k = int(np.flatnonzero(np.asarray(traj.live))[0])
            return H_obs[k], u_obs[k]
        return H_obs[0], u_obs[0]

    for name, traj in runs().items():
        H1, u1 = first(traj)
        np.testing.assert_array_equal(H1, ref_h, err_msg=f"{name}: H after step 1")
        np.testing.assert_array_equal(
            u1, remask_setup.u_first, err_msg=f"{name}: the first step's velocity"
        )
        assert H1[3] == 0.0, name

    # the layered state: u_layer re-masked, u_edge kept
    _check_snapshot_velocity(
        remask_setup.berg,
        remask_setup.cfg,
        remask_setup.h_post,
        mesh,
        remask_setup.obs,
        remask_setup.procs,
        remask_setup.state0,
        remask_setup.u_first,
        remask_setup.u_startup,
    )

    # Negative control: no re-mask, and the collar's ice crosses into the emptied cell
    calls = []

    def identity(
        mesh_: "Mesh", config_: "Config", state_: "ModelState", flagged_: "tuple[Process, ...]"
    ) -> "ModelState":
        calls.append(1)
        return state_

    monkeypatch.setattr(model, "remask_after_init", identity)
    for name, traj in runs().items():
        H1, _u1 = first(traj)
        assert H1[3] > 1.0e-3, (name, H1)
    assert calls, "the negative control's injection did not land"


def _remask_setup(
    bed: "np.ndarray",
    mesh: "Mesh",
) -> "types.SimpleNamespace":
    """The re-mask fixture and MALI's sequence by hand, through step 1.

    Args:
        bed: The bed, a shallow grounded stretch then deep water.
        mesh: The fixture's mesh.

    Returns:
        A namespace: ``berg``, the iceberg removal; ``cfg``, the adaptive configuration;
        ``cfg_fixed``, the fixed-step configuration; ``h_post``, the thickness after the removal;
        ``obs``, the observation; ``procs``, the composed processes; ``s``, the state after MALI's
        sequence through step 1; ``state0``, the starting state; ``u_first``, the first step's
        transport velocity; ``u_startup``, the startup solve's velocity.
    """
    from jaxmali import model
    from jaxmali.model import compose
    from jaxmali.parameterizations.front import remove_icebergs_process

    h = np.array([100.0, 100.0, 5.0, 100.0, 0.0, 0.0, 0.0])  # collar 2, berg 3 behind it
    year = SECONDS_PER_YEAR
    cfg = stepping_config(
        front_maintenance_smoothing="none", adaptive_max_dt=year, adaptive_force_interval=2.0
    )
    cfg_fixed = stepping_config(front_maintenance_smoothing="none", adaptive_timestep=False)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 3.0, 0.0))
    mass = continuity_process(smb_fn=lambda t: jnp.zeros(mesh.n_cells))
    berg = remove_icebergs_process(bed)
    procs = compose(solver=vel, conservation=(mass,), parameterizations=(berg,))
    assert procs[0] is vel and getattr(berg, "dynamic_bit", None) is not None
    state0 = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))

    def obs(m: "Mesh", s: ModelState) -> tuple:
        return (s.H, s.u_edge)

    # MALI's sequence by hand: the startup solve, li_calve_ice at dt 0, the re-mask, step 1
    s = vel(mesh, cfg, state0, None, 0.0, cast("jax.Array", 0.0))
    u_startup = np.asarray(s.u_edge)
    s = berg(mesh, cfg, s, None, 0.0, cast("jax.Array", 0.0))
    h_post = np.asarray(s.H)
    assert h_post[3] == 0.0 and h_post[2] == 5.0, (
        "the fill does not remove the berg behind the collar"
    )
    u_first = np.asarray(
        model.remask_after_init(mesh, cfg, s.with_(u_edge=jnp.asarray(u_startup)), (berg,)).u_edge
    )
    coe = np.asarray(mesh.cells_on_edge)
    e23 = [e for e in range(mesh.n_edges) if sorted(coe[e].tolist()) == [2, 3]]
    assert len(e23) == 1 and u_startup[e23[0]] != 0.0 and u_first[e23[0]] == 0.0, (
        "the mechanism does not act: edge 2-3 keeps its velocity"
    )
    s = s.with_(u_edge=jnp.asarray(u_first))
    s = mass(mesh, cfg, s, None, 1.0, cast("jax.Array", 0.0))
    s = berg(mesh, cfg, s, None, 1.0, cast("jax.Array", 0.0))
    return types.SimpleNamespace(
        berg=berg,
        cfg=cfg,
        cfg_fixed=cfg_fixed,
        h_post=h_post,
        obs=obs,
        procs=procs,
        s=s,
        state0=state0,
        u_first=u_first,
        u_startup=u_startup,
    )


def _check_snapshot_velocity(
    berg: "Callable[..., ModelState]",
    cfg: "Config",
    h_post: "np.ndarray",
    mesh: "Mesh",
    obs: "Callable[..., tuple[Any, ...]]",
    procs: "tuple[Callable[..., ModelState], ...]",
    state0: "ModelState",
    u_first: "np.ndarray",
    u_startup: "np.ndarray",
) -> "None":
    """The snapshot runs no step and keeps the startup velocity.

    Args:
        berg: The iceberg removal.
        cfg: The adaptive configuration.
        h_post: The thickness after the removal.
        mesh: The fixture's mesh.
        obs: The observation.
        procs: The composed processes.
        state0: The starting state.
        u_first: The first step's transport velocity.
        u_startup: The startup solve's velocity.
    """
    from jaxmali import model

    lay = jnp.asarray(np.stack([u_startup, 2.0 * u_startup]))
    st = model.remask_after_init(
        mesh,
        cfg,
        ModelState(H=jnp.asarray(h_post), u_edge=jnp.asarray(u_startup), u_layer=lay),
        (berg,),
    )
    np.testing.assert_array_equal(np.asarray(st.u_edge), u_startup)
    np.testing.assert_array_equal(np.asarray(st.u_layer)[0], u_first)
    # the snapshot runs no step, and keeps the startup velocity
    snap = forward(mesh, cfg, state0, None, procs, n_intervals=0, steps_per_interval=1, observe=obs)
    np.testing.assert_array_equal(np.asarray(snap.observed[1])[0], u_startup)
    np.testing.assert_array_equal(np.asarray(snap.observed[0])[0], h_post)
