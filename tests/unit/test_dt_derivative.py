"""The step's derivative spelling, its declared limit, MALI's fixed-dt CFL abort, the CFL record.

0 solves: the synthetic adaptive fixtures of `test_adaptive_stepping` (a velocity that
moves with the state) and a marine fixture built here.

The four rows that gate the scan's transient derivative carry the variants' lanes
(`test_adaptive_stepping.py`'s two FD rows, `tests/petsc/test_fo_forward_mode.py`'s gate 6,
`tests/petsc/test_fo_front_variants.py`'s transient gradient); these rows hold what those lanes do
not: the default program's identity and the variants' absence from it, the forward of the
flotation-crossing limit, MALI's fixed-dt hard error on the fixed and prescribed steps, the limiting
entry the record names, and the driver's wiring.
"""

import dataclasses
import math
import re
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxmali.model as M
from jaxmali.conservation.mass import continuity_process
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
from jaxmali.model import CFL_VIOLATION, cfl_violations, forward
from jaxmali.solver.base import velocity_process

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_adaptive_stepping import schedule_fixture, stepping_config

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from re import Match
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

_REPO = Path(__file__).resolve().parents[2]


def _unfloored() -> "AbstractContextManager[object]":
    """Unfloor the forward's dt, both roundings the identity, as a context.

    The unfloored forward is the function `through`'s derivative is exact for, and the one an FD
    arm of its gates runs (the carried row's gate (a)). A test-side patch of the module's two named
    roundings; nothing under `src/` carries it.

    Returns:
        The patch, a context manager.
    """
    return mock.patch.multiple(
        M, _floor_s=lambda x, derivative="held": x, _round_s=lambda x, derivative="held": x
    )


def test_the_DEFAULT_program_is_the_one_it_was_and_the_variants_are_ABSENT_from_it() -> None:
    """Check that the default program is the one it was and the variants are absent from it.

    The default is bitwise and the variants are not in its traced program (the block's
    constraint). Three clauses on the moving-CFL fixture: (1) the jaxpr of `forward` with the
    arguments unspelled is character-for-character the jaxpr with `dt_derivative="held"` and
    `dt_limit="none"` spelled, and carries no `stop_gradient` (the through roundings are the
    straight-through form `x + stop_gradient(round(x) - x)`, so their absence is a property of
    the printed program); (2) the `through` program carries its two and its forward — J, the
    schedule, the per-step record — is bitwise the default's; (3) the trajectory under
    `flotation_crossing` where no cell crosses is bitwise the default's (the limit's hard limit,
    on a fixture whose continuity process has no bed and so declares `inf`). Nc: an unknown
    spelling is refused by name, and a non-default spelling on the fixed, prescribed and startup
    paths is refused.
    """
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(9.7, n_intervals=4)
    h0 = state0.H

    def run(h: jax.Array, **kw: object) -> M.Trajectory:
        return forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            procs,
            n_intervals=4,
            steps_per_interval=8,
            observe=obs,
            **cast("dict[str, Any]", kw),
        )

    _assert_the_default_program_carries_no_rounding(run, h0)

    base, through = run(h0), run(h0, dt_derivative="through")
    for name in ("dts", "t_ends", "live", "cfl_bound", "cfl_edge"):
        np.testing.assert_array_equal(
            np.asarray(getattr(base, name)), np.asarray(getattr(through, name))
        )
    np.testing.assert_array_equal(np.asarray(base.state.H), np.asarray(through.state.H))
    limited = run(h0, dt_limit="flotation_crossing")
    np.testing.assert_array_equal(np.asarray(base.state.H), np.asarray(limited.state.H))
    np.testing.assert_array_equal(np.asarray(base.dts), np.asarray(limited.dts))

    with pytest.raises(ValueError, match="dt_derivative must be one of"):
        run(h0, dt_derivative="straight")
    with pytest.raises(ValueError, match="dt_limit must be one of"):
        run(h0, dt_limit="dcfl")
    interval_s = cfg.adaptive_force_interval * SECONDS_PER_YEAR
    with pytest.raises(ValueError, match="ADAPTIVE scan's"):
        run(h0, dt_derivative="through", dt_fixed=jnp.asarray(interval_s / 4.0))
    with pytest.raises(ValueError, match="ADAPTIVE scan's"):
        forward(mesh, cfg, state0, None, procs, dts=[40.0, 40.0], dt_derivative="through")
    with pytest.raises(ValueError, match="ADAPTIVE scan's"):
        forward(
            mesh,
            cfg,
            state0,
            None,
            procs,
            n_intervals=0,
            steps_per_interval=1,
            dt_limit="flotation_crossing",
        )


def _assert_the_default_program_carries_no_rounding(run: Callable, h0: jax.Array) -> None:
    """Check the jaxprs: the defaults spelled change nothing, and `through` adds its roundings.

    Args:
        run: The fixture's forward of a thickness, its keywords the forward's.
        h0: The fixture's thickness.
    """

    def cost(h: jax.Array, **kw: object) -> jax.Array:
        return jnp.sum(run(h, **kw).state.H ** 2)

    jx_plain = str(jax.make_jaxpr(cost)(h0))
    jx_held = str(jax.make_jaxpr(lambda h: cost(h, dt_derivative="held", dt_limit="none"))(h0))
    jx_through = str(jax.make_jaxpr(lambda h: cost(h, dt_derivative="through"))(h0))
    assert jx_plain == jx_held, "spelling the defaults changed the traced program"
    n_sg_plain, n_sg_through = jx_plain.count("stop_gradient"), jx_through.count("stop_gradient")
    assert n_sg_through >= n_sg_plain + 2, (n_sg_plain, n_sg_through)
    assert jx_plain.count("stop_gradient") == 0, "the default program carries a stop_gradient"


def test_the_record_names_the_LIMITING_ENTRY_and_the_bound_it_set_on_every_live_step() -> None:
    """Check that the record names the limiting edge and its bound on every live step.

    The per-step limiting edge is banked by the model (`Trajectory.cfl_edge` / `.cfl_bound`), on
    the adaptive and the prescribed paths, from the velocity the step advected with. Fixture: a flow
    whose speed differs edge by edge, so the argmin is a particular edge and not a tie; the record
    is checked against a numpy recomputation from the per-step velocity the trajectory itself
    observes. Dead slots read −1 and 0.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    scale = 1.0 + 0.5 * (jnp.arange(mesh.n_edges) % 7) / 7.0
    cfg = stepping_config(adaptive_force_interval=200.0)

    def vel_fn(m: "Mesh", s: ModelState, c: object) -> jax.Array:
        return uniform_flow_on_edges(m, 8.0, 0.0) * scale * ((jnp.mean(s.H) / 100.0) ** 2)

    procs = (
        velocity_process(vel_fn),
        continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, 0.05)),
    )
    h0 = jnp.full(mesh.n_cells, 100.0)
    state0 = ModelState(
        H=h0, u_edge=vel_fn(mesh, ModelState(H=h0, u_edge=cast("jax.Array", None)), None)
    )

    def obs(m: object, s: ModelState) -> jax.Array:
        return s.u_edge

    tr = forward(mesh, cfg, state0, None, procs, n_intervals=2, steps_per_interval=8, observe=obs)
    live = np.asarray(tr.live)
    assert live.sum() >= 3 and (~live).any(), live
    u = np.asarray(tr.observed)
    dc = np.asarray(mesh.dc_edge)
    for k in np.flatnonzero(live):
        with np.errstate(divide="ignore"):
            per = 0.5 * dc / np.abs(u[k])
        assert int(np.asarray(tr.cfl_edge)[k]) == int(np.argmin(per)), k
        assert float(np.asarray(tr.cfl_bound)[k]) == pytest.approx(float(per.min()), rel=1e-12)
    assert (np.asarray(tr.cfl_edge)[~live] == -1).all() and (
        np.asarray(tr.cfl_bound)[~live] == 0
    ).all()
    # the prescribed path records the same quantity, on the schedule the adaptive run took
    sched = np.asarray(tr.dts)[live]
    pres = forward(mesh, cfg, state0, None, procs, dts=sched, observe=obs)
    np.testing.assert_array_equal(np.asarray(pres.cfl_edge), np.asarray(tr.cfl_edge)[live])
    np.testing.assert_allclose(
        np.asarray(pres.cfl_bound), np.asarray(tr.cfl_bound)[live], rtol=1e-12
    )


def test_a_FIXED_or_PRESCRIBED_step_above_its_advective_bound_is_REFUSED_as_MALI_aborts() -> None:
    """Check that a fixed or prescribed step above its advective bound is refused, as MALI aborts.

    MALI's fixed-dt mode hard-errors when ``deltat > allowableAdvecDtOnProc``: the raw advective
    bound, the CFL fraction not applied (`fe_rk.F:988-994`; MALI's set_timestep is not called in
    that mode). (1) a `dt_fixed` above the smallest bound along the walk raises `CFL_VIOLATION` from
    the post-flight, naming the step; (2) a `dt_fixed` at 0.9x that bound runs (the positive
    control) and its record agrees with the law; (3) under A trace the model refuses too
    (`model.cfl_gate`, a host check of the scan's own record, before any backward) — and under the
    declared departure `dt_cfl = "record"` (a case with `negative_layer_rule = mali_loop`) the
    jitted trajectory returns, its own record naming the steps MALI would abort on, and the caller's
    `cfl_record` hook receiving that record — and the aborted walk stops at its first violating
    step, its later slots dead; `record` without `mali_loop` is refused; (4) the prescribed path
    records: on a schedule with one step above its bound the record names that step and no other,
    and the schedule shortened at that step names none (the row's own firing fixture); under
    `dt_cfl = "abort"` (the driver's held-schedule run) it refuses.
    """
    f = _fixed_step_fixture()
    with pytest.raises(ValueError, match=re.escape(CFL_VIOLATION) + ".*fixed step"):
        f.fixed(f.dt_bad)
    n_ok = math.ceil(f.interval_s / (0.9 * f.bound_s.min()))
    dt_ok = float(math.ceil(f.interval_s / n_ok))
    ok = f.fixed(dt_ok)
    assert cfl_violations(ok.dts, ok.cfl_bound, ok.live).size == 0
    assert [int(x) for x in np.asarray(ok.steps_per_interval)] == [n_ok] * 4
    # the model reports its stop per interval (`Trajectory.stopped`): carried under the abort (an
    # admissible walk never stops), absent on every program that cannot stop
    assert np.asarray(ok.stopped).shape == (4,) and not np.asarray(ok.stopped).any()
    assert f.base.stopped is None
    # the traced call refuses as the concrete one does (nc: the admissible step runs)
    with pytest.raises(Exception, match=re.escape(CFL_VIOLATION)):
        jax.block_until_ready(jax.jit(lambda d: f.fixed(d))(jnp.asarray(f.dt_bad)))
    assert np.array_equal(
        np.asarray(jax.jit(lambda d: f.fixed(d))(jnp.asarray(dt_ok)).state.H),
        np.asarray(ok.state.H),
    ), "the gate moved the admissible trajectory"
    _assert_the_departure_records_and_the_abort_stops(f)
    _assert_the_prescribed_step_records(f)


def _fixed_step_fixture() -> types.SimpleNamespace:
    """Build the moving-CFL fixture with a fixed step above its smallest bound.

    Returns:
        The fixture, its adaptive run with the live slots and the bounds in seconds, the forcing
        interval, the inadmissible step and the fixed-step forward.
    """
    mesh, cfg, state0, procs, obs, _run = schedule_fixture(9.7, n_intervals=4)
    base = forward(mesh, cfg, state0, None, procs, n_intervals=4, steps_per_interval=8, observe=obs)
    live = np.asarray(base.live)
    bound_s = np.asarray(base.cfl_bound)[live] * SECONDS_PER_YEAR
    interval_s = cfg.adaptive_force_interval * SECONDS_PER_YEAR
    # the fixture's CFL falls as the ice thickens: a fixed step admissible at the start is not
    # admissible at the end, which is the case MALI's check exists for
    assert bound_s.min() < 0.8 * bound_s[0], bound_s
    n_bad = max(1, math.floor(interval_s / (1.2 * bound_s.min())))
    dt_bad = float(math.ceil(interval_s / n_bad))
    assert dt_bad > bound_s.min()

    def fixed(dt_s: float | jax.Array, capacity: int = 16) -> M.Trajectory:
        return forward(
            mesh,
            cfg,
            state0,
            None,
            procs,
            n_intervals=4,
            steps_per_interval=capacity,
            observe=obs,
            dt_fixed=jnp.asarray(dt_s),
        )

    return types.SimpleNamespace(
        mesh=mesh,
        cfg=cfg,
        state0=state0,
        procs=procs,
        obs=obs,
        base=base,
        live=live,
        bound_s=bound_s,
        interval_s=interval_s,
        dt_bad=dt_bad,
        fixed=fixed,
    )


def _assert_the_departure_records_and_the_abort_stops(f: types.SimpleNamespace) -> None:
    """Check the recorded walk names the violations and the aborted walk stops at its first.

    Args:
        f: The fixed-step fixture (`_fixed_step_fixture`).
    """
    # ...and the declared departure records instead, its hook handed the model's own record
    import dataclasses

    from jaxmali.model import DT_CFL_RULES

    assert DT_CFL_RULES == ("abort", "record")
    with pytest.raises(ValueError, match="mali_loop"):
        forward(
            f.mesh,
            f.cfg,
            f.state0,
            None,
            f.procs,
            n_intervals=4,
            steps_per_interval=16,
            observe=f.obs,
            dt_fixed=jnp.asarray(f.dt_bad),
            dt_cfl="record",
        )
    seen = []
    cfg_loop = dataclasses.replace(f.cfg, negative_layer_rule="mali_loop")
    traced = jax.jit(
        lambda d: forward(
            f.mesh,
            cfg_loop,
            f.state0,
            None,
            f.procs,
            n_intervals=4,
            steps_per_interval=16,
            observe=f.obs,
            dt_fixed=d,
            dt_cfl="record",
            cfl_record=lambda *r: seen.append(r),
        )
    )(jnp.asarray(f.dt_bad))
    jax.block_until_ready(traced.state.H)
    bad = cfl_violations(traced.dts, traced.cfl_bound, traced.live)
    assert bad.size >= 1, "the recorded walk hides the violation from its record"
    d_live = np.asarray(traced.dts).reshape(-1)[np.asarray(traced.live).reshape(-1)]
    assert (d_live * SECONDS_PER_YEAR <= f.dt_bad + 1.0).all()
    assert len(seen) == 1 and np.array_equal(seen[0][2], np.asarray(traced.cfl_bound))
    # the aborted walk stops at its first violating step, as MALI's does: its record, handed to the
    # hook before the refusal, is live through that step and dead after it, so the refused walk
    # solved nothing past its violation. Nc: the recorded walk (the same case and step, `record`)
    # has the same first violation and runs live slots past it
    got = []
    with pytest.raises(Exception, match=re.escape(CFL_VIOLATION)):
        jax.block_until_ready(
            jax.jit(
                lambda d: (
                    forward(
                        f.mesh,
                        cfg_loop,
                        f.state0,
                        None,
                        f.procs,
                        n_intervals=4,
                        steps_per_interval=16,
                        observe=f.obs,
                        dt_fixed=d,
                        cfl_record=lambda *r: got.append(r),
                    ).state.H
                )
            )(jnp.asarray(f.dt_bad))
        )
    d_a, lv_a, c_a = (np.asarray(x).reshape(-1) for x in got[0])
    d_r, lv_r, c_r = (np.asarray(x).reshape(-1) for x in seen[0])
    k = int(cfl_violations(d_a, c_a, lv_a)[0])
    assert k == int(cfl_violations(d_r, c_r, lv_r)[0]), "the two walks part before the violation"
    assert lv_a[k] and not lv_a[k + 1 :].any(), "the aborted walk ran past its violating step"
    assert lv_r[k + 1 :].any(), "NC: the recorded walk ran nothing past the violation"


def _assert_the_prescribed_step_records(f: types.SimpleNamespace) -> None:
    """Check the prescribed path records a step above its bound, and refuses it under the abort.

    Args:
        f: The fixed-step fixture (`_fixed_step_fixture`).
    """
    # the prescribed step records (the row's "refuses (or records)"): the adaptive run's own
    # schedule with one step lengthened past its bound (its successor shortened so the interval
    # still closes) runs, and `cfl_violations` on the returned record names that step and no
    # other; the schedule as realised names none. The prescribed path does not abort because
    # its held base step sits at the bound at CFL fraction 1.0 (this fixture), where MALI's
    # strict test would refuse the held-schedule FD arms of `test_adaptive_stepping`'s gate on
    # a rounding; the driver's `--dt-schedule` run refuses on this record (the driver row)
    sched = np.asarray(f.base.dts)[f.live].copy()
    spi = [int(x) for x in np.asarray(f.base.steps_per_interval)]
    k = spi[0] + spi[1]  # the first step of interval 2, where the bound has fallen
    extra = 1.3 * float(np.asarray(f.base.cfl_bound)[f.live][k]) - sched[k]
    assert extra > 0 and sched[k + 1] > extra
    bad_sched = sched.copy()
    bad_sched[k] += extra
    bad_sched[k + 1] -= extra
    pres_bad = forward(f.mesh, f.cfg, f.state0, None, f.procs, dts=bad_sched, observe=f.obs)
    assert cfl_violations(pres_bad.dts, pres_bad.cfl_bound).tolist() == [k]
    pres = forward(f.mesh, f.cfg, f.state0, None, f.procs, dts=sched, observe=f.obs)
    assert cfl_violations(pres.dts, pres.cfl_bound).size == 0
    # a caller holding the schedule as an input asks the model to refuse
    with pytest.raises(ValueError, match=re.escape(CFL_VIOLATION) + ".*prescribed step"):
        forward(
            f.mesh, f.cfg, f.state0, None, f.procs, dts=bad_sched, observe=f.obs, dt_cfl="abort"
        )
    forward(f.mesh, f.cfg, f.state0, None, f.procs, dts=sched, observe=f.obs, dt_cfl="abort")


def _marine_fixture(
    h_above: float | np.ndarray,
    smb: float = 0.0,
    bed_m: float = -500.0,
    h_ref: float | None = None,
) -> tuple:
    """Build a grounded column over flotation on a flat bed, under a flow that thins it.

    The flow is divergent and moves with the state (every cell thins; the upstream boundary cells
    fastest), under a uniform SMB and MALI's continuity process with the bed.

    Args:
        h_above: The height above flotation [m], a scalar or one value per cell.
        smb: The uniform SMB [m/yr].
        bed_m: The flat bed's elevation [m], marine by default.
        h_ref: On a land bed (``bed_m > 0``, flotation thickness negative), the thickness the
            height is above.

    Returns:
        The mesh, the configuration, the state, the processes, the bed and the flotation thickness.
    """
    mesh = synthetic_planar_mesh(8, 3, dx=1000.0)
    cfg = stepping_config(adaptive_force_interval=400.0, dynamic_thickness=10.0)
    bed = jnp.full(mesh.n_cells, bed_m)
    h_f = (cfg.rho_ocean / cfg.rho_ice) * (cfg.sea_level - bed)

    def vel_fn(m: "Mesh", s: ModelState, c: object) -> jax.Array:
        # speed growing along +x: divergent, every cell thins
        x = (m.x_cell[m.cells_on_edge[:, 1]] + m.x_cell[m.cells_on_edge[:, 0]]) / 2.0
        ramp = 1.0 + 0.6 * (x - m.x_cell.min()) / (m.x_cell.max() - m.x_cell.min())
        return uniform_flow_on_edges(m, 3.0, 0.0) * ramp * (jnp.mean(s.H) / 560.0)

    procs = (
        velocity_process(vel_fn),
        continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, smb), bed_topography=bed),
    )
    base = h_f if h_ref is None else jnp.asarray(h_ref, dtype=jnp.float64)
    h0 = base + jnp.asarray(h_above, dtype=jnp.float64) * jnp.ones(mesh.n_cells)
    state0 = ModelState(
        H=h0, u_edge=vel_fn(mesh, ModelState(H=h0, u_edge=cast("jax.Array", None)), None)
    )
    return mesh, cfg, state0, procs, bed, h_f


def test_the_FLOTATION_CROSSING_limit_ends_the_step_at_the_switch_and_is_MALIs_step_elsewhere() -> (
    None
):
    """Check the flotation-crossing limit ends the step at the switch and is MALI's step elsewhere.

    The declared variant `dt_limit="flotation_crossing"`. The form, by enumeration: (1) the
    gate's contract: the swing it removes is the explicit step carrying a dynamic cell across
    flotation in one update, gone at dt/2; (2) the hard limit: MALI's step wherever no cell crosses;
    (3) MALI's source: the flotation law, the explicit tendency, the dynamic threshold and the
    one-second quantum, each MALI's own term; (4) no tuned parameter; (5) off by default. Those
    leave one form: the step ends at the predicted crossing (`continuity_process.step_limit_s`'s
    docstring).

    Four clauses on a marine fixture (bed −500 m, flotation 564.8 m, a divergent flow that thins
    every cell): (1) with the ice 3 m above flotation MALI's step carries the fastest cells across
    in its first step — floating after it; (2) under the limit the first step ends at the crossing
    time: no cell floats after it, the nearest cell sits within one second's thinning of flotation,
    and the step is the limit's whole seconds (not the CFL's), with the limit a smaller step than
    MALI's; (3) the hard limit: on a land bed (the law's own domain: no flotation thickness) the
    whole trajectory under the limit is bitwise MALI's, and on the marine column under an SMB that
    thickens every cell the first step is MALI's CFL step bitwise; (4) the Zeno guard — from the
    landed state the next step is not limited to zero: the walk closes the interval. And the
    derivative under `held`: the limited step carries no gradient, exactly as the CFL step carries
    none.
    """
    p = _crossing_fixture()
    mali = p.run("none")
    live = np.asarray(mali.live)
    h_after_1 = np.asarray(mali.observed)[0]
    assert p.floating(h_after_1).any(), "MALI's first step carries no cell across — no fixture"
    assert not p.floating(p.state0.H).any()

    lim = p.run("flotation_crossing")
    live_l = np.asarray(lim.live)
    h1 = np.asarray(lim.observed)[0]
    dt1_s = float(np.asarray(lim.dts)[0]) * SECONDS_PER_YEAR
    dt_mali_s = float(np.asarray(mali.dts)[0]) * SECONDS_PER_YEAR
    rate = (h1 - np.asarray(p.state0.H)) / float(np.asarray(lim.dts)[0])  # m/yr over step 1
    gap1 = h1 - np.asarray(p.h_f)
    print(
        f"\nMALI's first step {dt_mali_s:.0f} s (floats {int(p.floating(h_after_1).sum())} cells); "
        f"limited {dt1_s:.0f} s, nearest cell {gap1.min():.3e} m above flotation, steps "
        f"{int(live_l.sum())} against {int(live.sum())}"
    )
    assert not p.floating(h1).any(), "the limited step still crossed"
    assert dt1_s < dt_mali_s and dt1_s == math.floor(dt1_s)
    # the landed cell is within one second's thinning of the switch
    one_second_m = float(np.max(-rate) / SECONDS_PER_YEAR)
    assert 0.0 <= gap1.min() <= one_second_m + 1e-9, (gap1.min(), one_second_m)
    # the Zeno guard: the walk goes on from the landed state and closes the interval
    assert (
        int(live_l.sum()) > int(live.sum())
        and abs(float(np.asarray(lim.dts)[live_l].sum()) - 400.0) < 1e-6
    )
    _assert_the_hard_limit_on_land()
    _assert_the_hard_limit_under_thickening()
    _assert_the_limited_step_carries_no_gradient(p, lim, live_l)
    _assert_the_zeno_guard_is_malis_minimum_step(p, rate)


def _crossing_fixture() -> types.SimpleNamespace:
    """Build the marine column 3 m above flotation, and its forward under a step limit.

    Returns:
        The fixture, the flotation thickness, the floating test and the forward of a limit.
    """
    mesh, cfg, state0, procs, bed, h_f = _marine_fixture(3.0)
    rho = cfg.rho_ice / cfg.rho_ocean

    def floating(h: jax.Array | np.ndarray) -> np.ndarray:
        return (np.asarray(h) > 0) & (rho * np.asarray(h) <= -np.asarray(bed))

    def run(limit: str, h: jax.Array | None = None, capacity: int = 32) -> M.Trajectory:
        st0 = state0 if h is None else state0.with_(H=h)
        return forward(
            mesh,
            cfg,
            st0,
            None,
            procs,
            n_intervals=1,
            steps_per_interval=capacity,
            observe=lambda m, s: s.H,
            dt_limit=limit,
        )

    return types.SimpleNamespace(
        mesh=mesh, cfg=cfg, state0=state0, procs=procs, h_f=h_f, floating=floating, run=run
    )


def _assert_the_hard_limit_on_land() -> None:
    """Check the trajectory under the limit is MALI's bitwise on a land-terminating column."""
    # The hard limit, two ways. (i) A land-terminating column (bed +100 m: the flotation
    # thickness is negative, `h_f > 0` excludes every cell — MALI's law has no switch on land):
    # the whole trajectory under the limit is MALI's bitwise. (ii) The marine column under an
    # SMB above its fastest thinning at the start (10 against ~2.5 m/yr): no cell's tendency
    # points at the switch in the first step, so the first step is MALI's CFL step bitwise.
    # (Height above flotation alone is not the no-crossing case — a 2,000 m column still thins
    # toward the switch within this fixture's later, longer steps — and the SMB case cannot be
    # held over the whole interval, since the flow scales with the thickness it builds.)
    mesh_l, cfg_l, state_l, procs_l, _bed_l, _hf_l = _marine_fixture(0.0, bed_m=100.0, h_ref=600.0)

    def run_l(limit: str) -> M.Trajectory:
        return forward(
            mesh_l,
            cfg_l,
            state_l,
            None,
            procs_l,
            n_intervals=1,
            steps_per_interval=32,
            observe=lambda m, s: s.H,
            dt_limit=limit,
        )

    a, b = run_l("none"), run_l("flotation_crossing")
    assert int(np.asarray(a.live).sum()) >= 2 and (np.asarray(_hf_l) < 0).all()
    np.testing.assert_array_equal(np.asarray(a.dts), np.asarray(b.dts))
    np.testing.assert_array_equal(np.asarray(a.state.H), np.asarray(b.state.H))


def _assert_the_hard_limit_under_thickening() -> None:
    """Check the first step under the limit is MALI's bitwise where an SMB thickens every cell."""
    mesh_s, cfg_s, state_s, procs_s, _bed_s, _hf_s = _marine_fixture(3.0, smb=10.0)

    def run_s(limit: str) -> M.Trajectory:
        return forward(
            mesh_s,
            cfg_s,
            state_s,
            None,
            procs_s,
            n_intervals=1,
            steps_per_interval=32,
            observe=lambda m, s: s.H,
            dt_limit=limit,
        )

    a, b = run_s("none"), run_s("flotation_crossing")
    first_thickening = np.asarray(a.observed)[0] - np.asarray(state_s.H)
    assert (first_thickening > 0).all(), "a cell thinned in the first step under the SMB"
    assert float(np.asarray(a.dts)[0]) == float(np.asarray(b.dts)[0])
    np.testing.assert_array_equal(np.asarray(a.observed)[0], np.asarray(b.observed)[0])


def _assert_the_limited_step_carries_no_gradient(
    p: types.SimpleNamespace, lim: M.Trajectory, live_l: np.ndarray
) -> None:
    """Check the limited step, like the CFL step, carries no gradient under `held`.

    Args:
        p: The crossing fixture (`_crossing_fixture`).
        lim: The limited trajectory.
        live_l: Its live slots.
    """
    # held: the limited step, like the CFL step, carries no gradient — J's gradient equals the
    # gradient with the realised schedule prescribed

    def cost(h: jax.Array) -> jax.Array:
        return jnp.sum(p.run("flotation_crossing", h).state.H ** 2)

    g = jax.grad(cost)(p.state0.H)
    sched = np.asarray(lim.dts)[live_l]
    g_held = jax.grad(
        lambda h: jnp.sum(
            forward(p.mesh, p.cfg, p.state0.with_(H=h), None, p.procs, dts=sched).state.H ** 2
        )
    )(p.state0.H)
    assert bool(jnp.all(jnp.isfinite(g)))
    np.testing.assert_allclose(np.asarray(g), np.asarray(g_held), rtol=1e-12, atol=0)


def _assert_the_zeno_guard_is_malis_minimum_step(
    p: types.SimpleNamespace, rate: np.ndarray
) -> None:
    """Check a crossing inside MALI's minimum step is not a limit.

    Args:
        p: The crossing fixture (`_crossing_fixture`).
        rate: The first limited step's thickness change per cell [m/yr].
    """
    # The zeno guard is MALI's minimum step, not the quantum: a cell whose crossing lies inside
    # `config_min_adaptive_timestep` is not a limit, because the step it would ask for is one MALI's
    # own check refuses (fe_rk.F:1440-1443). From a state whose nearest crossing is 30 s away: with
    # no minimum the first step is the 30 s crossing; with MALI's 60 s minimum that cell is not a
    # limit — it crosses freely inside the first step, which is the next crossing (the other cells'
    # 3 m, ~1.7 yr; the fixture's CFL step is ~105 yr and every cell crosses inside it, so MALI's
    # own step is not reachable here) — and no live step of the limited walk is below the minimum.
    rate_m_per_s = -rate / SECONDS_PER_YEAR  # the first limited step's thinning, per cell
    c_star = int(np.argmax(rate_m_per_s))
    h_above = np.full(p.mesh.n_cells, 3.0)
    h_above[c_star] = 30.0 * rate_m_per_s[c_star]
    mesh_z, cfg_z, state_z, procs_z, _bed_z, _hf_z = _marine_fixture(h_above)
    cfg_60 = dataclasses.replace(cfg_z, adaptive_min_dt=60.0)

    def run_z(limit: str, cfg_: "Config") -> M.Trajectory:
        return forward(
            mesh_z,
            cfg_,
            state_z,
            None,
            procs_z,
            n_intervals=1,
            steps_per_interval=32,
            observe=lambda m, s: s.H,
            dt_limit=limit,
        )

    dt_q = float(np.asarray(run_z("flotation_crossing", cfg_z).dts)[0]) * SECONDS_PER_YEAR
    lim_60 = run_z("flotation_crossing", cfg_60)  # the pre-fix tree raises here (1 s < 60 s)
    live_60 = np.asarray(lim_60.live).astype(bool)
    dt_60 = float(np.asarray(lim_60.dts)[0]) * SECONDS_PER_YEAR
    h1_60 = np.asarray(lim_60.observed)[0]
    print(
        f"the 30 s crossing: quantum floor steps {dt_q:.0f} s; under MALI's 60 s minimum the "
        f"first step is {dt_60:.0f} s and the cell crosses inside it"
    )
    assert 25.0 <= dt_q <= 31.0, dt_q
    assert dt_60 >= 60.0 and dt_60 > 1.0e6, dt_60  # the next crossing, not the 30 s one
    assert p.floating(h1_60)[c_star] and p.floating(h1_60).sum() == 1
    assert (np.asarray(lim_60.dts)[live_60] * SECONDS_PER_YEAR >= 60.0 - 1e-9).all()


def test_the_THROUGH_derivative_of_the_limited_step_matches_FD_of_the_unfloored_forward() -> None:
    """Check the through derivative of the limited step against FD of the unfloored forward.

    The two variants compose: under `through` the crossing-time limit's own dependence on
    the state is carried too (its floor is the same floor). On the marine fixture with one
    cell near the switch, the through gradient of the limited walk against central FD of the
    Unfloored limited forward (schedule free), the FD arms' schedules asserted to move under the
    probe and their step counts equal; the held gradient of the same walk misses the same FD by
    more than 100x the through's gap (the control that lets the row fail). The through
    gradient of the unfloored walk is read beside it — the tangent rule alone, at the band of
    `test_adaptive_stepping`'s FD rows.
    """
    mesh, state0, cost = _one_cell_near_the_switch()
    h0 = state0.H
    d = jnp.asarray(np.random.default_rng(5).standard_normal(mesh.n_cells))
    g_t = float(jax.grad(lambda h: cost(h, "through")[0])(h0) @ d)
    g_h = float(jax.grad(lambda h: cost(h)[0])(h0) @ d)
    eps = 1e-3
    g_tu, moved, fd = _unfloored_fd(cost, h0, d, eps)
    rel_t, rel_h = abs(g_t - fd) / abs(fd), abs(g_h - fd) / abs(fd)
    rel_tu = abs(g_tu - fd) / abs(fd)
    print(
        f"\nlimited walk: FD(unfloored, free) {fd:.9e}  through {g_t:.9e} ({rel_t:.2e}); through "
        f"on the unfloored walk {g_tu:.9e} ({rel_tu:.2e}); held {g_h:.9e} ({rel_h:.2e}); "
        f"schedule moved {moved:.1f} s"
    )
    assert moved > 1.0, "the probe did not move the limited schedule — the row cannot fail"
    # the band is the central difference's own truncation at this probe (the limited step's
    # length is gap / rate, so J's higher derivatives along the probe are O(1 / rate^k) and the
    # quotient at eps = 1e-3 m carries ~1e-6): Measured 2.70e-6 for both through readings
    # against the held gradient's 1.82e-1, so the row discriminates by 6e4
    assert rel_tu <= 1e-5, (g_tu, fd, rel_tu)
    assert rel_t <= 1e-5, (g_t, fd, rel_t)
    assert rel_h > 100.0 * rel_t, (rel_h, rel_t)


def _one_cell_near_the_switch() -> tuple:
    """Build the marine column with one cell 3 m above flotation and the rest 2,000 m.

    Returns:
        The mesh, the state, and the cost of a thickness under the limit and a derivative, with
        its trajectory.
    """
    # One cell near the switch (3 m), the rest 2,000 m above it: with many cells crossing in
    # sequence the limit's argmin switches between the FD arms and the quotient crosses a
    # kink of the min; with one binding cell the limited forward is smooth in the probe
    near = np.full(8 * 3, 2000.0)
    near[9] = 3.0
    mesh, cfg, state0, procs, bed, h_f = _marine_fixture(near)

    def cost(h: jax.Array, derivative: str = "held") -> tuple:
        tr = forward(
            mesh,
            cfg,
            state0.with_(H=h),
            None,
            procs,
            n_intervals=1,
            steps_per_interval=32,
            dt_limit="flotation_crossing",
            dt_derivative=derivative,
        )
        return jnp.sum(tr.state.H**2), tr

    return mesh, state0, cost


def _unfloored_fd(cost: Callable, h0: jax.Array, d: jax.Array, eps: float) -> tuple:
    """Run the unfloored FD arms, and the through gradient of the unfloored walk.

    Args:
        cost: The cost of a thickness under the limit (`_one_cell_near_the_switch`).
        h0: The thickness.
        d: The probe.
        eps: The probe's step [m].

    Returns:
        The through gradient of the unfloored walk along the probe, the schedule's movement
        between the arms [s] and the central difference.
    """
    with _unfloored():
        jp, tp = cost(h0 + eps * d)
        jm, tm = cost(h0 - eps * d)
        g_tu = float(jax.grad(lambda h: cost(h, "through")[0])(h0) @ d)
    sp, sm = (np.asarray(t.dts)[np.asarray(t.live)] for t in (tp, tm))
    assert sp.shape == sm.shape, (sp.shape, sm.shape)
    moved = float(np.abs(sp - sm).sum() * SECONDS_PER_YEAR)
    fd = (float(jp) - float(jm)) / (2 * eps)
    return g_tu, moved, fd


def test_an_interval_the_ABORTs_STOP_left_short_is_the_REFUSAL_and_the_rule_the_MODELs_alone() -> (
    None
):
    """Check a short interval the abort's stop left is the refusal, and the rule is the model's.

    One copy of the interval-closure rule, the model's (`model.unclosed_intervals`). The
    post-flight reads it on a concrete schedule, and the driver's closure reading reads it under a
    trace on the trajectory's own stop (`Trajectory.stopped`; the model reports it, the refusal row
    asserts).

    1. The rule, on literal spans: a short interval is a capacity's unless the abort had stopped the
       walk there; a closed interval never is. Nc: without the stop, the same short intervals are
       flagged.
    2. The DRIVER holds no copy: its closure reading calls the model's rule and decides nothing from
       the step rule. Nc: the replaced driver, which decided it from `counts >= step_capacity` under
       the abort, read from git, is red here.
    """
    year = 365.0 * 86400.0
    spans = np.array([year, 0.4 * year, 0.0, year])
    assert M.unclosed_intervals(spans, year).tolist() == [1, 2], "the rule lost a short interval"
    stopped = np.array([False, True, True, False])
    assert M.unclosed_intervals(spans, year, cast("jax.Array | None", stopped)).size == 0
    assert M.unclosed_intervals(
        spans, year, cast("jax.Array | None", np.array([False, False, True, False]))
    ).tolist() == [1]
    assert M.stops_at_violation(1.0, "abort") and not M.stops_at_violation(None, "abort")
    assert not M.stops_at_violation(1.0, "record")
    # A calendar's force grid: each interval its own span — 'gregorian' 2008's months; closed at
    # each one's own, a short one flagged. Nc: one span for all reads the closed months short (the
    # post-flight's scalar conversion refused the array outright)
    month = np.array([31.0, 29.0, 31.0, 30.0]) * 86400.0
    assert M.unclosed_intervals(month, month).size == 0
    assert M.unclosed_intervals(month - np.array([0.0, 3600.0, 0.0, 0.0]), month).tolist() == [1]
    assert M.unclosed_intervals(month, month[0]).tolist() == [1, 3], "one span reads every month"
    # ... and through the post-flight, the call site that raised: one live step a month closes,
    # a month an hour short refuses by its own span
    from types import SimpleNamespace

    cal = SimpleNamespace(adaptive_force_interval=None, adaptive_min_dt=1.0)
    d = np.stack([month, np.zeros(4)], axis=1)
    live = np.array([[True, False]] * 4)
    M.postflight_adaptive(
        cast("jax.Array", d),
        cast("jax.Array", d),
        cast("jax.Array", live),
        cast("Config", cal),
        2,
        spans_s=month,
    )
    d_short = d - np.array([[0.0, 0.0], [3600.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match=r"forcing interval 1 did not close.* of 2505600 s"):
        M.postflight_adaptive(
            d_short, d_short, cast("jax.Array", live), cast("Config", cal), 2, spans_s=month
        )

    root = Path(__file__).resolve().parents[2]

    def closure_reader(src: str) -> str:
        i = src.index("def _closure_seen(")
        return src[i : src.index("\n    def ", i + 1)]

    now = closure_reader(
        (root / "examples" / "run_case.py").read_text()
        + "\n"
        + (root / "src/jaxmali/inversion/run.py").read_text()
        + "\n"
        + (root / "src/jaxmali/runtime/run.py").read_text()
    )
    assert (
        "unclosed_intervals(" in now and "step_capacity" not in now.split("_closure_bad[0] = (")[0]
    )
    # the pre-fix driver's `_closure_seen`, banked
    old = (root / "tests/baselines/banked/pre_fix/2091c62/closure_seen.txt").read_text()
    assert "unclosed_intervals(" not in old and "counts >= step_capacity" in old, "NC did not land"


def test_the_DRIVER_carries_the_spellings_the_abort_and_the_n_RATCHET_as_written() -> None:
    """Check the driver carries the spellings, the abort and the n ratchet as written.

    The driver: `--dt-derivative` / `--dt-limit` ride the one forward-option dict into every
    `model.run` of the driver and the inversion's walks; the refusal map names MALI's CFL abort by
    the model's own string, `FixedStep.check_record` reads `cfl_violations` on the raw bound and
    raises it in the walk's PROGRAM (the hook the model's traced gate calls), a prescribed schedule
    is refused by the model (`dt_cfl="abort"`), and under `ratchet` its `n_next` is the ratchet
    (`max(self.n, n_record)`), so n does not oscillate; the per-step limiting edge and bound are
    banked beside `step_t_days`. Text pins, the shape `test_dt_control` uses; the step policy the
    driver constructs is `inversion/walks.py`'s.
    """
    src = "\n".join(
        (_REPO / p).read_text()
        for p in (
            "examples/run_case.py",
            "src/jaxmali/inversion/walks.py",
            "src/jaxmali/inversion/run.py",
            "src/jaxmali/runtime/run.py",
        )
    )
    for needle in (
        "dt_derivative = xcfg.step.dt_derivative",
        "dt_limit = xcfg.step.dt_limit",
        '_fwd_dt["dt_derivative"] = dt_derivative',
        "**(forward_opts or {}),",
        'forward_opts={k: v for k, v in _fwd_dt.items() if k in ("dt_derivative", "dt_limit")},',
        "from jaxmali.model import CFL_VIOLATION, cfl_violations",
        "over = cfl_violations(d, b)",
        "over_bound = cfl_violations(dts, bound)",
        '"n_next": max(self.n, n_record) if self.rule == "ratchet" else self.n,',
        '"step_cfl_edge": np.asarray(step_cfl_edge, dtype=np.int64),',
        # the prescribed schedule's abort is the model's, decided in its program
        '                dt_cfl="abort",\n            )',
    ):
        assert needle in src, needle
    refusals = cast("Match[str]", re.search(r"^STATE_REFUSALS = \((.*)\)$", src, re.M)).group(1)
    assert f'"{CFL_VIOLATION}"' in refusals, refusals
    # the raise is the model's string, so the trial cost maps it to a rejected trial
    assert 'f"{CFL_VIOLATION}: the fixed step' in src


def test_the_DRIVERs_GRADIENT_arm_takes_the_STIFFNESS_control_and_banks_each_step_TEMPERATURE() -> (
    None
):
    """Check the driver's gradient arm takes the stiffness control and banks step temperatures.

    The driver: `--fd-control mu|stiffness|both` chooses the control the gradient arm differentiates
    and its FD arms perturb: `mu` as before; under `stiffness` / `both` both fields ride in
    `Controls`, the unperturbed one at the case's own values, and `both` banks `theta_bar_stiffness`
    beside `theta_bar` from one reverse pass; an FD arm perturbs one field, so `both` with
    `--perturb` is refused. `--bank-steps` banks each live step's 3-D temperature
    (`step_temperature`) before the velocity, which stays the observable's last entry (readers index
    it from the end). Text pins, `test_dt_control`'s shape.
    """
    src = (
        (_REPO / "examples" / "run_case.py").read_text()
        + "\n"
        + (_REPO / "src" / "jaxmali" / "inversion" / "run.py").read_text()
        + "\n"
        + (_REPO / "src" / "jaxmali" / "runtime" / "run.py").read_text()
    )
    for needle in (
        "fd_control = xcfg.environment.fd_control",
        'raise SystemExit("--fd-control both is the gradient\'s: an FD arm perturbs ONE field")',
        "mu_run = mu_case * (1.0 + fd_eps * s_dir)\n"
        "            controls = Controls(mu_friction=jnp.asarray(mu_run))",
        "sf_run = np.asarray(st.stiff_file, dtype=np.float64) * (1.0 + fd_eps * s_dir)",
        "_c = Controls(mu_friction=ctl[0], stiffness_factor=ctl[1])",
        "theta_bar, theta_bar_stiffness = theta_bar",
        "grad_bank.update(theta_bar_stiffness=theta_bar_stiffness)",
        # the eager caller readies its inputs, and a traced stiffness runs one jitted program (an
        # eager node otherwise deadlocks), and so does `through` on mu; `mu` under the held step
        # keeps its eager call
        "state, _ctl0 = jax.block_until_ready((state, _ctl0))",
        'if fd_control != "mu" or dt_derivative != "held":\n                    _vg = jax.jit(_vg)',
        "out = out + (st_.T,)\n"
        "            # last, so every positional reader above keeps its index\n"
        "            out = out + (st_.u_edge,)",
        "step_T.append(np.asarray(observed[-2])[_row].copy())",
        '"step_temperature": step_T if step_T else np.zeros((0, 0)),',
        # `--bank-layers` banks the step's layer velocities before the surface velocity, so every
        # entry indexed from either end keeps its index
        "if bank_layers:\n                # the step's layer velocities",
        "out = out + (st_.u_layer,)\n            # the step's surface velocity",
        "step_ul.append(np.asarray(observed[-4 if thermal_on else -3])[_row].copy())",
        '"step_u_layer": step_ul if step_ul else np.zeros((0, 0, 0)),',
    ):
        assert needle in src, needle
