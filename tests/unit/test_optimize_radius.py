"""Gate the trust region's radius: its floor, its jump test and its steps across discontinuities."""

import math
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optimize_twins import event_twin, optimizer_mutated

from jaxmali.optimize import (
    fit_newton_cg,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _FitLimits = TypedDict(
        "_FitLimits", {"max_cg": int, "max_iters": int, "radius": float, "stall_window": int}
    )
    _FitLimitsStallRel = TypedDict(
        "_FitLimitsStallRel",
        {"max_cg": int, "max_iters": int, "radius": float, "stall_rel": float, "stall_window": int},
    )
    _FitLimitsGtol = TypedDict(
        "_FitLimitsGtol",
        {"gtol": float, "max_cg": int, "max_iters": int, "radius": float, "stall_window": int},
    )
    _FitLimitsGtolForcing = TypedDict(
        "_FitLimitsGtolForcing",
        {
            "cg_forcing": float,
            "gtol": float,
            "max_cg": int,
            "max_iters": int,
            "radius": float,
            "stall_window": int,
        },
    )


def test_a_DISCONTINUOUS_transient_twin_ENDS_LABELLED_where_the_replaced_loop_COLLAPSES() -> None:
    """A discontinuous transient twin ends labelled where the replaced loop collapses.

    **The jump test, on a twin with an engineered discrete event** (`event_twin`). A cost that
    jumps at the point (every trial raising `J` at every radius, the rise persisting to a step of
    1e-3 and along every masked direction) is one a trust region cannot fix by shrinking. Six
    clauses:

    1. **The event is there**: moving ``z_j`` alone across the boundary raises the cost by > 4;
    2. **Red — the replaced loop (`none`)** collapses its region below 1e-6 over ≥ 10 rejections,
       moves the cost by < 1e-3 of itself, and still calls the end converged;
    3. **Green — `stop`** ends at the first rejection whose step is shorter than the one before it:
       ``stopped = "discontinuity"``, not converged, at the start's own cost, one detection banked
       with both rises positive, the second at least the step ratio times the first, and the jump
       estimate within 2x of the engineered crossing;
    4. **Bitwise where it cannot fire**: the same twin started off the boundary (no rejected step),
       and smooth costs whose quadratic model is optimistic at length (consecutive rejections whose
       rise shrinks with the step) — `stop` is `none`, history and controls;
    5. **The rejections are the loop's carried state**: a leg stopped by its cap after two
       rejections hands them to the next (`on_step` / ``resume_state``), which detects on its first
       step; negative control — the same resume without them takes two more rejections;
    6. refused under a backtracking loop, and an unknown rule refused.
    """
    event_runs = _run_the_event_twin_with_and_without_the_stop()
    assert (
        event_runs.det["rise"] * event_runs.det["s_prev"]
        >= event_runs.det["rise_prev"] * event_runs.det["s"]
    ), event_runs.det
    assert 0.5 * event_runs.crossing <= event_runs.det["jump"] <= 2.0 * event_runs.crossing, (
        event_runs.det["jump"],
        event_runs.crossing,
    )
    print(
        f"\n  event twin: crossing +{event_runs.crossing:.3f}; none: {len(event_runs.old_rej)} "
        f"rejections, region "
        f"{min(r[3] for r in event_runs.old.inner):.2e}, {event_runs.old.stopped}; stop: "
        f"{event_runs.new.n_iters} iterations, jump "
        f"~ {event_runs.det['jump']:+.3f}"
    )
    # 4 — bitwise where the test cannot fire: the same transient with its switch inert
    # (jump 0) from off the boundary rejects nothing
    vg_f, hv_f, _, z_far, _ = event_twin(margin=0.5, jump=0.0)
    _assert_stop_is_none_where_it_cannot_fire(hv_f, event_runs.kw, vg_f, z_far)
    # 5 — the carried rejections
    states: list = []
    leg1 = fit_newton_cg(
        event_runs.vg,
        event_runs.hv,
        event_runs.z0,
        discontinuity="stop",
        on_step=states.append,
        **{**event_runs.kw, "max_iters": 2},
    )
    assert leg1.stopped == "max_iters" and len(states[-1]["rejected_here"]) == 2, states[-1]
    leg2 = fit_newton_cg(
        event_runs.vg,
        event_runs.hv,
        event_runs.z0,
        discontinuity="stop",
        resume_state=states[-1],
        **event_runs.kw,
    )
    assert leg2.stopped == "discontinuity" and leg2.discontinuity[0][0] == 3.0, leg2.discontinuity
    bare = {**states[-1], "rejected_here": []}
    leg2nc = fit_newton_cg(
        event_runs.vg,
        event_runs.hv,
        event_runs.z0,
        discontinuity="stop",
        resume_state=bare,
        **event_runs.kw,
    )
    assert leg2nc.discontinuity[0][0] > 3.0, leg2nc.discontinuity
    # 6
    with pytest.raises(ValueError, match="trust_region"):
        fit_newton_cg(
            event_runs.vg,
            event_runs.hv,
            event_runs.z0,
            discontinuity="stop",
            globalization="line_search",
            **event_runs.kw,
        )
    with pytest.raises(ValueError, match="discontinuity"):
        fit_newton_cg(
            event_runs.vg, event_runs.hv, event_runs.z0, discontinuity="watchdog", **event_runs.kw
        )


def _run_the_event_twin_with_and_without_the_stop() -> types.SimpleNamespace:
    """Run the event twin under ``none`` and ``stop``: the event, the collapse, the labelled end.

    Returns:
        ``crossing``, ``det``, ``hv``, ``kw``, ``new``, ``old``, ``old_rej``, ``vg``, ``z0``, by
        name.
    """
    from jaxmali.optimize import DISCONTINUITY_COLUMNS, DISCONTINUITY_RULES

    assert DISCONTINUITY_RULES[0] == "none" and "discontinuity" not in str(
        fit_newton_cg.__defaults__
    )
    vg, hv, cost, z0, boundary = event_twin()
    kw: _FitLimitsStallRel = dict(
        max_iters=40, max_cg=20, radius=1.0, stall_window=5, stall_rel=0.2
    )
    # 1
    z_across = z0.at[5].set(boundary - 1.0e-6)
    crossing = float(cost(z_across)) - float(cost(z0))
    assert crossing > 4.0, crossing
    # 2 — red: the replaced loop
    old = fit_newton_cg(vg, hv, z0, **kw)
    old_rej = [r for r in old.inner if not r[9]]
    assert old.stopped != "discontinuity" and old.converged, old.stopped
    assert len(old_rej) >= 10 and min(r[3] for r in old.inner) < 1.0e-6, (len(old_rej), old.inner)
    assert abs(old.cost - old.cost0) < 1.0e-3 * old.cost0, (old.cost0, old.cost)
    # 3 — green
    new = fit_newton_cg(vg, hv, z0, discontinuity="stop", **kw)
    assert new.stopped == "discontinuity" and not new.converged, new.stopped
    assert new.cost == new.cost0 and new.n_iters <= 3, (new.cost, new.n_iters)
    (row,) = new.discontinuity
    det = dict(zip(DISCONTINUITY_COLUMNS, row))
    assert det["s"] < det["s_prev"] and det["rise_prev"] > 0.0 and det["rise"] > 0.0, det
    return types.SimpleNamespace(
        crossing=crossing, det=det, hv=hv, kw=kw, new=new, old=old, old_rej=old_rej, vg=vg, z0=z0
    )


def _assert_stop_is_none_where_it_cannot_fire(
    hv_f: Callable, kw: dict, vg_f: Callable, z_far: jax.Array
) -> None:
    """Assert ``stop`` is ``none`` bitwise on the inert twin and on smooth costs.

    Args:
        hv_f: The inert twin's Newton product.
        kw: The loop's options.
        vg_f: The inert twin's value and gradient.
        z_far: The inert twin's start, off the boundary.
    """
    a = fit_newton_cg(vg_f, hv_f, z_far, **kw)
    b = fit_newton_cg(vg_f, hv_f, z_far, discontinuity="stop", **kw)
    assert all(r[9] for r in a.inner), "the inert twin must reject nothing"
    assert a.history == b.history and np.array_equal(np.asarray(a.controls), np.asarray(b.controls))
    pairs = 0
    for seed in range(4):
        rng = np.random.default_rng(seed)
        qm, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        am = jnp.asarray((qm * np.geomspace(1.0, 100.0, 16)) @ qm.T)
        target = jnp.asarray(rng.standard_normal(16))

        def smooth(z: jax.Array, am: jax.Array = am, target: jax.Array = target) -> jax.Array:
            r = z - target
            return 0.5 * r @ (am @ r) + 20.0 * jnp.sum(r**4) + 2.0 * jnp.sum(jnp.sin(3.0 * r))

        vgs = jax.jit(jax.value_and_grad(smooth))
        hvs = jax.jit(lambda z, v, s=smooth: jax.jvp(jax.grad(s), (z,), (v,))[1])
        skw: _FitLimits = dict(max_iters=60, max_cg=10, radius=100.0, stall_window=0)
        sa = fit_newton_cg(vgs, hvs, jnp.zeros(16) + 3.0, **skw)
        sb = fit_newton_cg(vgs, hvs, jnp.zeros(16) + 3.0, discontinuity="stop", **skw)
        acc = [bool(r[9]) for r in sa.inner]
        pairs += sum(1 for i in range(1, len(acc)) if not acc[i] and not acc[i - 1])
        assert sb.discontinuity == [] and sa.history == sb.history, (seed, sb.discontinuity)
        assert np.array_equal(np.asarray(sa.controls), np.asarray(sb.controls)), seed
    assert pairs >= 4, f"the smooth costs must reject CONSECUTIVELY to test anything: {pairs}"


def _step_quadratic(height: float) -> tuple[Callable, Callable, jax.Array, float]:
    """A quadratic with a step in one component, the crossing's answer in closed form.

    The fixture of `discontinuity="cross"`: the cost
    ``0.5 Σ a_i (z_i − t_i)² + height · [z_0 < b]``, the step invisible to the gradient (a switch,
    as MALI's demotion is to the held mask), its target two units across it, the start 1e-3 on the
    near side, its cost 2.032. The far side's minimum is ``height``: below the start's cost when
    ``height < 2.032`` and above it otherwise, the crossing's answer in closed form.

    Args:
        height: The step's height.

    Returns:
        ``(vg, hvp, z0, b)``: the jitted value and gradient and Newton product, the start and the
        step's position.
    """
    a = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    b = 0.5
    t = jnp.asarray([b - 2.0, 0.3, -0.2, 0.1])

    def cost(z: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(a * (z - t) ** 2) + jnp.where(z[0] < b, height, 0.0)

    z0 = jnp.asarray([b + 1.0e-3, 0.4, -0.3, 0.15])
    return jax.jit(jax.value_and_grad(cost)), jax.jit(lambda z, v: a * v), z0, b


def test_a_CROSSING_takes_a_jump_the_descent_RECOVERS_and_REDUCES_to_stop_where_it_cannot() -> None:
    """A crossing takes the jump the descent recovers, and reduces to ``stop`` where it cannot.

    **`discontinuity="cross"`**: a fit stopped at a jump one step from its start (MALI's
    floating-margin demotion at a shelf front) leaves the rest of its controls unfitted. ``cross``
    takes the jump: at the jump test's detection the smaller rejected trial becomes the point and
    the region restarts, the best before it kept. Four clauses, each from the closed form
    (`_step_quadratic`):

    1. **Green — a jump the descent recovers** (height 1.8, the far minimum 1.8 against the start's
       2.032): ``cross`` ends below the start's cost, at the far minimum, converged and not
       ``discontinuity``; red — ``stop`` on the same cost ends at the start's cost, labelled;
    2. **A jump it cannot recover reduces to ``stop``** (height 2.5, the far minimum above the
       start's cost): ``cross`` returns ``stop``'s point and cost exactly,
       ``stopped = "discontinuity"``, not converged, after the crossing's walks;
    3. **Bitwise where the test never fires**: the event twin's inert form and the smooth costs
       whose rejections shrink with the step — ``cross`` is ``none``, history and controls;
    4. **the pending best is carried state** under ``cross`` alone: ``on_step``'s record carries
       ``crossing`` (the start's cost while the crossing is pending, None once it stands), and the
       ``stop`` record carries no such key.
    """
    kw: _FitLimitsGtol = dict(max_iters=40, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    # 1
    crossed, stopped = _cross_and_stop_the_recoverable_step(kw)
    # 2
    vg2, hv2, z02, _ = _step_quadratic(2.5)
    c2 = fit_newton_cg(vg2, hv2, z02, discontinuity="cross", **kw)
    s2 = fit_newton_cg(vg2, hv2, z02, discontinuity="stop", **kw)
    assert c2.stopped == "discontinuity" and not c2.converged, c2.stopped
    assert c2.cost == s2.cost == c2.cost0, (c2.cost, s2.cost)
    assert np.array_equal(np.asarray(c2.controls), np.asarray(s2.controls))
    assert len(c2.history) > len(s2.history), "the crossing's walks are the price of trying it"
    print(
        f"\n  step quadratic: cross {crossed.cost:.6f} ({crossed.stopped}, {crossed.n_iters} "
        f"iterations) against stop {stopped.cost:.6f}; height 2.5: cross returns {c2.cost:.6f}"
    )
    # 3 — bitwise where the test cannot fire
    tw = dict(max_iters=40, max_cg=20, radius=1.0, stall_window=5, stall_rel=0.2)
    _assert_cross_is_none_where_it_cannot_fire(tw)


def _cross_and_stop_the_recoverable_step(kw: "_FitLimitsGtol") -> tuple:
    """Cross and stop the recoverable step (height 1.8), and assert the carried crossing.

    Args:
        kw: The loop's options.

    Returns:
        ``(crossed, stopped)``.
    """
    vg, hv, z0, b = _step_quadratic(1.8)
    f0 = float(vg(z0)[0])
    assert abs(f0 - 0.5 * (2.001**2 + 2 * 0.1**2 + 3 * 0.1**2 + 4 * 0.05**2)) < 1.0e-12, f0
    states: list = []
    crossed = fit_newton_cg(vg, hv, z0, discontinuity="cross", on_step=states.append, **kw)
    stopped = fit_newton_cg(vg, hv, z0, discontinuity="stop", **kw)
    assert stopped.stopped == "discontinuity" and not stopped.converged and stopped.cost == f0
    assert crossed.stopped != "discontinuity" and crossed.converged, crossed.stopped
    assert abs(crossed.cost - 1.8) < 1.0e-8 and float(crossed.controls[0]) < b, crossed.cost
    assert len(crossed.discontinuity) == 1, crossed.discontinuity
    # 4
    pending = [s["crossing"] for s in states]
    assert any(p == f0 for p in pending) and pending[-1] is None, pending
    stop_states: list = []
    fit_newton_cg(vg, hv, z0, discontinuity="stop", on_step=stop_states.append, **kw)
    assert stop_states and all("crossing" not in s for s in stop_states)
    return crossed, stopped


def _assert_cross_is_none_where_it_cannot_fire(tw: dict) -> None:
    """Assert ``cross`` is ``none`` bitwise on the inert twin and on smooth costs.

    Args:
        tw: The loop's options.
    """
    vg_f, hv_f, _, z_far, _ = event_twin(margin=0.5, jump=0.0)
    a = fit_newton_cg(vg_f, hv_f, z_far, **tw)
    c = fit_newton_cg(vg_f, hv_f, z_far, discontinuity="cross", **tw)
    assert a.history == c.history and np.array_equal(np.asarray(a.controls), np.asarray(c.controls))
    for seed in range(4):
        rng = np.random.default_rng(seed)
        qm, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        am = jnp.asarray((qm * np.geomspace(1.0, 100.0, 16)) @ qm.T)
        target = jnp.asarray(rng.standard_normal(16))

        def smooth(z: jax.Array, am: jax.Array = am, target: jax.Array = target) -> jax.Array:
            r = z - target
            return 0.5 * r @ (am @ r) + 20.0 * jnp.sum(r**4) + 2.0 * jnp.sum(jnp.sin(3.0 * r))

        vgs = jax.jit(jax.value_and_grad(smooth))
        hvs = jax.jit(lambda z, v, s=smooth: jax.jvp(jax.grad(s), (z,), (v,))[1])
        skw: _FitLimits = dict(max_iters=60, max_cg=10, radius=100.0, stall_window=0)
        sa = fit_newton_cg(vgs, hvs, jnp.zeros(16) + 3.0, **skw)
        sc = fit_newton_cg(vgs, hvs, jnp.zeros(16) + 3.0, discontinuity="cross", **skw)
        assert sc.discontinuity == [] and sa.history == sc.history, (seed, sc.discontinuity)
        assert np.array_equal(np.asarray(sa.controls), np.asarray(sc.controls)), seed


def _kinked_trough() -> tuple[Callable, Callable, jax.Array]:
    """A continuous cost the jump test misreads: a quadratic across a walled trough.

    A quadratic pulling ``z_0`` from 0.04 toward −2 across a trough ``|z_0| < 0.05`` walled by
    ``3 sqrt(|z_0| − 0.05)``. The walls are continuous and invisible to the gradient at the start,
    so a long step's rise grows like the square root of the step: at radii 1 and 0.25 the rise falls
    by less than the step did and the test fires, while a step inside the trough descends. The
    start's cost is 2.1108 and the trough's lowest 1.90125.

    Returns:
        ``(vg, hvp, z0)``: the jitted value and gradient and Newton product, and the start.
    """
    a = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    t = jnp.asarray([-2.0, 0.3, -0.2, 0.1])

    def cost(z: jax.Array) -> jax.Array:
        out = jnp.maximum(jnp.abs(z[0]) - 0.05, 0.0)
        return 0.5 * jnp.sum(a * (z - t) ** 2) + 3.0 * jnp.sqrt(out + 1e-300) * (out > 0)

    z0 = jnp.asarray([0.04, 0.4, -0.3, 0.15])
    return jax.jit(jax.value_and_grad(cost)), jax.jit(lambda z, v: a * v), z0


def test_the_jump_test_READ_AT_THE_FLOOR_descends_a_continuous_kink_and_still_crosses_a_jump() -> (
    None
):
    """The jump test read at the floor descends a continuous kink and still crosses a jump.

    **`discontinuity="cross_at_floor"`**: ``cross`` read only on a rejection at ``radius_floor``, so
    a continuous kink whose rises at long steps fire the test does not end a fit where J along the
    rejected trial still descends. Five clauses:

    1. **A continuous kink is not a jump** (`_kinked_trough`): ``stop`` ends at the start's cost on
       a detection, and ``cross`` detects too; ``cross_at_floor`` reads no detection and descends
       below the start toward the trough's lowest, ending at the floor's own label;
    2. **A jump is still crossed, at the floor** (`_step_quadratic`): at height 1.8 it detects at
       the floor, crosses and converges at the far minimum 1.8 as ``cross`` does; at 2.5 the
       crossing cannot stand and it ends ``discontinuity``, not converged, no higher than the start;
    3. **Bitwise where the test never fires**: the event twin's inert form under the same floor is
       ``none``'s history and controls;
    4. **Negative control** (asserted landed): the floor gate removed, clause 1's detection returns;
    5. refused without ``radius_floor``.
    """
    at_floor = _run_the_kink_and_the_step_at_the_floor()
    vg3, hv3, z03, _ = _step_quadratic(2.5)
    j3 = fit_newton_cg(
        vg3, hv3, z03, discontinuity="cross_at_floor", radius_floor=1.0e-4, **at_floor.kw
    )
    assert j3.stopped == "discontinuity" and not j3.converged and j3.cost <= j3.cost0, j3.cost
    print(
        f"\n  kinked trough: stop {at_floor.st.cost:.6f} (start {at_floor.f0:.6f}), cross "
        f"{len(at_floor.cr.discontinuity)} "
        f"detections, cross_at_floor {at_floor.af.cost:.6f} ({at_floor.af.stopped}, no "
        f"detection); step 1.8: "
        f"{at_floor.j.cost:.6f}; step 2.5: {j3.cost:.6f} ({j3.stopped})"
    )
    # 3
    tw: _FitLimitsStallRel = dict(
        max_iters=40, max_cg=20, radius=1.0, stall_window=5, stall_rel=0.2
    )
    vg_f, hv_f, _, z_far, _ = event_twin(margin=0.5, jump=0.0)
    a = fit_newton_cg(vg_f, hv_f, z_far, radius_floor=1.0e-3, **tw)
    c = fit_newton_cg(vg_f, hv_f, z_far, discontinuity="cross_at_floor", radius_floor=1.0e-3, **tw)
    assert a.history == c.history and np.array_equal(np.asarray(a.controls), np.asarray(c.controls))
    # 4 — negative control
    ungated = optimizer_mutated('discontinuity != "cross_at_floor" or _at_floor', "True")
    nc = ungated.fit_newton_cg(
        at_floor.vg,
        at_floor.hv,
        at_floor.z0,
        discontinuity="cross_at_floor",
        radius_floor=1.0e-3,
        **at_floor.kw,
    )
    assert len(nc.discontinuity) >= 1, "the control did not fire"
    # 5
    with pytest.raises(ValueError, match="cross_at_floor"):
        fit_newton_cg(
            at_floor.vg, at_floor.hv, at_floor.z0, discontinuity="cross_at_floor", **at_floor.kw
        )


def _run_the_kink_and_the_step_at_the_floor() -> types.SimpleNamespace:
    """Run the kinked trough and the recoverable step under the three jump rules.

    Returns:
        ``af``, ``cr``, ``f0``, ``hv``, ``j``, ``kw``, ``st``, ``vg``, ``z0``, by name.
    """
    kw: _FitLimitsGtol = dict(max_iters=60, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    vg, hv, z0 = _kinked_trough()
    f0 = float(vg(z0)[0])
    assert abs(f0 - 2.1108) < 1.0e-12, f0
    # 1
    st = fit_newton_cg(vg, hv, z0, discontinuity="stop", **kw)
    cr = fit_newton_cg(vg, hv, z0, discontinuity="cross", radius_floor=1.0e-3, **kw)
    af = fit_newton_cg(vg, hv, z0, discontinuity="cross_at_floor", radius_floor=1.0e-3, **kw)
    assert st.stopped == "discontinuity" and st.cost == f0 and len(st.discontinuity) == 1
    assert len(cr.discontinuity) >= 1, cr.discontinuity
    assert af.discontinuity == [] and af.cost < f0 - 0.15, (af.discontinuity, af.cost)
    assert af.stopped == "radius_floor" and not af.converged, af.stopped
    # 2
    vg2, hv2, z02, b = _step_quadratic(1.8)
    j = fit_newton_cg(vg2, hv2, z02, discontinuity="cross_at_floor", radius_floor=1.0e-4, **kw)
    assert j.converged and abs(j.cost - 1.8) < 1.0e-8 and float(j.controls[0]) < b, j.cost
    assert len(j.discontinuity) == 1, j.discontinuity
    return types.SimpleNamespace(af=af, cr=cr, f0=f0, hv=hv, j=j, kw=kw, st=st, vg=vg, z0=z0)


def test_the_radius_floor_DERIVED_PER_POINT_from_the_noise_keeps_a_descent_a_HELD_floor_ends() -> (
    None
):
    """The floor derived per point from the noise keeps a descent that a held floor ends.

    **`radius_floor_noise`**: each outer step's floor is `noise_length` of its own Steihaug path,
    the length at which the model's predicted reduction equals the measured σ, not one point's value
    held for a run. Six clauses:

    1. **`noise_length`, in closed form**: on the first segment ``σ = m (2a − a²)`` (0.05 on a path
       priced 2.0 at 0.1, σ 1.5), on a later one from its start (0.2172), the path's last length
       when nothing reaches σ, a banked Steihaug path at σ 3.13 gives 0.0378, and a
       boundary-truncated segment is exact with its own rz and curvature;
    2. **Green / red** on `_kinked_trough`: a held floor of 0.25 ends at the start (every trial at
       it crosses the wall), where the per-point floor at σ 1e-3 descends below it;
    3. **σ above every prediction** ends the loop at its first rejection, labelled ``radius_floor``;
    4. it composes with ``cross_at_floor`` (accepted without a ``radius_floor``);
    5. **Negative control** (asserted landed): the floor held at 0.25 in place of the derivation,
       clause 2's descent is lost;
    6. refused beside a ``radius_floor``, under a backtracking globalization, at σ ≤ 0.
    """
    from jaxmali.optimize import noise_length

    # 1
    assert abs(noise_length([(0.1, 2.0), (0.5, 3.0)], 1.5) - 0.05) < 1e-15
    assert abs(noise_length([(0.1, 2.0), (0.5, 3.0)], 2.5) - (0.1 + (1 - 0.5**0.5) * 0.4)) < 1e-15
    assert noise_length([(0.1, 2.0), (0.5, 3.0)], 5.0) == 0.5
    p_k6 = [
        (7.61502e-03, 2.21983),
        (7.16953e-01, 13.1341),
        (1.12566, 18.2333),
        (1.46983, 21.4413),
        (8.0, 54.9841),
    ]
    assert abs(noise_length(cast("list[tuple[float, ...]]", p_k6), 3.13) - 0.0378) < 5e-4, (
        noise_length(cast("list[tuple[float, ...]]", p_k6), 3.13)
    )
    # a boundary-truncated first segment (the region at 0.0156 on a segment whose own minimum lies
    # at 0.156, R = 355 t - 177.5 t^2): exact with the segment's rz and curvature, where "minimised
    # at its end" would read 0.0010
    trunc = [(0.0156, 355.0 * 0.1 - 177.5 * 0.01, 355.0, 355.0)]
    exact = (355.0 - math.sqrt(355.0**2 - 4 * 177.5 * 4.3)) / 355.0 * 0.156
    assert (
        abs(noise_length(cast("list[tuple[float, ...]]", trunc), 4.3) - exact) < 1e-12
        and abs(exact - 0.0019012) < 1e-6
    ), exact
    assert noise_length([t[:2] for t in trunc], 4.3) < 0.0011
    kw: _FitLimitsGtol = dict(max_iters=60, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    vg, hv, z0 = _kinked_trough()
    f0 = float(vg(z0)[0])
    # 2
    held = fit_newton_cg(vg, hv, z0, radius_floor=0.25, **kw)
    per_point = fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e-3, **kw)
    assert held.stopped == "radius_floor" and held.cost == f0, (held.stopped, held.cost)
    assert per_point.cost < f0 - 0.15, per_point.cost
    # 3
    big = fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e3, **kw)
    assert big.stopped == "radius_floor" and big.n_iters == 1 and big.cost == f0, (
        big.stopped,
        big.n_iters,
    )
    # 4
    cf = fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e-3, discontinuity="cross_at_floor", **kw)
    assert cf.cost < f0 - 0.15, cf.cost
    print(
        f"\n  kinked trough: held floor 0.25 {held.cost:.6f} ({held.stopped}); per point at σ 1e-3 "
        f"{per_point.cost:.6f} ({per_point.stopped}); σ 1e3 ends at {big.n_iters} step"
    )
    # 5 — negative control
    held_nc = optimizer_mutated(
        "radius_floor = noise_length(_path, float(radius_floor_noise))", "radius_floor = 0.25"
    )
    nc = held_nc.fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e-3, **kw)
    assert nc.cost == f0, "the control did not fire"
    # 6
    for bad, match in (
        (dict(radius_floor_noise=1.0, radius_floor=0.1), "radius_floor_noise"),
        (dict(radius_floor_noise=1.0, globalization="line_search"), "radius_floor_noise"),
        (dict(radius_floor_noise=0.0), "radius_floor_noise"),
    ):
        with pytest.raises(ValueError, match=match):
            fit_newton_cg(
                vg,
                hv,
                z0,
                **cast("dict[str, Any]", {**kw, "max_iters": 1}),
                **cast("dict[str, Any]", bad),
            )


def _two_block_trough() -> tuple[Callable, Callable, jax.Array, np.ndarray]:
    """Two control rows with one radius between them: a walled trough and a far soft quadratic.

    Row 0 sits in `_kinked_trough`'s trough (pulled toward −2 across walls at ``|z| = 0.05``), row 1
    is a soft quadratic whose minimum lies 40 away, as one control field can lie far from its
    minimum while another mispredicts at a modest radius. The product is the quadratic's exact
    Hessian.

    Returns:
        ``(vg, hvp, z0, row1_minimum)``: the jitted value and gradient and Newton product, the start
        and row 1's minimum.
    """
    a0 = jnp.asarray([1.0, 2.0, 3.0])
    a1 = jnp.asarray([0.01, 0.02, 0.015])
    t0 = jnp.asarray([-2.0, -1.5, -2.5])
    t1 = jnp.asarray([40.0, -35.0, 30.0])

    def cost(z: jax.Array) -> jax.Array:
        out = jnp.maximum(jnp.abs(z[0]) - 0.05, 0.0)
        walls = jnp.sum(3.0 * jnp.sqrt(out + 1e-300) * (out > 0))
        return 0.5 * jnp.sum(a0 * (z[0] - t0) ** 2) + walls + 0.5 * jnp.sum(a1 * (z[1] - t1) ** 2)

    a = jnp.stack([a0, a1])
    z0 = jnp.asarray([[0.04, 0.03, 0.02], [0.0, 0.0, 0.0]])
    return jax.jit(jax.value_and_grad(cost)), jax.jit(lambda z, v: a * v), z0, np.asarray(t1)


def test_a_FREE_rows_step_holds_the_rest_EXACTLY_and_takes_a_step_one_radius_cannot() -> None:
    """A step on its free rows holds the rest exactly and takes the step one radius could not.

    **`free`**: the controls a step moves. Five clauses:

    1. **held exactly**: with row 1 free, the result's row 0 is z0's, bitwise, and row 1 reaches its
       own minimum (40 / −35 / 30 away) to 1e-3 inside 12 iterations;
    2. **the step one radius could not take**: with every row free (``free=None``) row 0's walls
       hold the shared radius down and row 1 is still more than 30 from its minimum after as many
       iterations;
    3. **Negative control**: ``free=None`` moves row 0 (it is the mask that holds it);
    4. **Bitwise the default** with every row free (a mask of ones): controls, cost and history;
    5. refused with ``cg_recycle``.
    """
    vg, hv, z0, t1 = _two_block_trough()
    kw: _FitLimitsGtol = dict(max_iters=12, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    held = np.asarray(z0[0])
    mask = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    res = fit_newton_cg(vg, hv, z0, free=mask, **kw)
    zf = np.asarray(res.controls)
    # 1
    assert np.array_equal(zf[0], held), zf[0]
    assert np.abs(zf[1] - t1).max() < 1e-3, (zf[1], res.stopped, res.n_iters)
    # 2, 3
    shared = fit_newton_cg(vg, hv, z0, **kw)
    zs = np.asarray(shared.controls)
    assert np.abs(zs[1] - t1).max() > 30.0, zs[1]
    assert np.abs(zs[0] - held).max() > 1e-3, zs[0]
    # 4
    ones = fit_newton_cg(vg, hv, z0, free=jnp.ones_like(z0), **kw)
    assert np.array_equal(np.asarray(ones.controls), zs) and ones.cost == shared.cost
    assert ones.history == shared.history and ones.n_iters == shared.n_iters
    # 5
    with pytest.raises(ValueError, match="cg_recycle"):
        fit_newton_cg(vg, hv, z0, free=mask, cg_recycle=lambda basis, trace: lambda v: v, **kw)
    print(
        f"\n  two-block trough: row 1 free, |row 1 − min| {np.abs(zf[1] - t1).max():.2e} in "
        f"{res.n_iters} iterations ({res.stopped}); one radius {np.abs(zs[1] - t1).max():.2f} "
        f"after {shared.n_iters} ({shared.stopped}), row 0 moved {np.abs(zs[0] - held).max():.4f}"
    )


def test_a_floor_that_IS_the_path_end_ENDS_the_loop_when_rounding_puts_it_under_the_radius() -> (
    None
):
    """A floor that is the path's end ends the loop when rounding puts it under the radius.

    **The floor at the path's end.** Where the noise prices no step on a solve's path,
    `noise_length` returns the path's last length ("a rejection there ends the loop"): the boundary
    step's computed length, the radius only to rounding. It can come out one ulp under the radius,
    so ``_delta_in <= radius_floor`` misses, the region is held one ulp shorter, and the served
    re-solve re-forms the same trial (controls bitwise) on toward a ``patience`` stop reported as
    converged. Three clauses:

    1. **Green under the rounding**: every path length injected a few ulp short (that rounding,
       asserted landed), σ above every prediction still ends the loop at its first rejection,
       ``radius_floor``, not converged, at the start's cost;
    2. **Negative control**: the same injection with the replaced test (``_delta_in <= floor``
       alone) does not end there — it re-forms the rejected trial and never leaves the start;
    3. **Bitwise where the floor is priced inside the path** (σ 1e-3): the history and controls of
       the replaced test's loop.
    """
    kw: _FitLimitsGtol = dict(max_iters=60, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    vg, hv, z0 = _kinked_trough()
    f0 = float(vg(z0)[0])
    short = (
        "(float(b[_li]), -float(b[3]), float(a[2]), float(b[6]))",
        "(float(b[_li]) * (1.0 - 1.0e-15), -float(b[3]), float(a[2]), float(b[6]))",
    )
    # the replaced test is `_delta_in <= floor` alone: the predicate also reads `_held_in`, which
    # would end this loop at its second rejection by itself
    replaced = (
        "_delta_in <= float(radius_floor) or _floor_end or _held_in",
        "_delta_in <= float(radius_floor)",
    )
    # 1
    rounded = optimizer_mutated(*short)
    g1 = rounded.fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e3, **kw)
    assert g1.stopped == "radius_floor" and not g1.converged, g1.stopped
    assert g1.n_iters == 1 and g1.cost == f0, (g1.n_iters, g1.cost)
    # 2 — negative control
    old = optimizer_mutated(*short, replaced)
    nc = old.fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e3, **kw)
    assert nc.n_iters > 1 and nc.stopped != "radius_floor", ("the control did not fire", nc.stopped)
    assert nc.cost == f0 and np.array_equal(np.asarray(nc.controls), np.asarray(z0)), nc.cost
    # 3
    a = fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e-3, **kw)
    b = optimizer_mutated(*replaced).fit_newton_cg(vg, hv, z0, radius_floor_noise=1.0e-3, **kw)
    assert a.history == b.history and np.array_equal(np.asarray(a.controls), np.asarray(b.controls))
    print(
        f"\n  σ 1e3 under the rounding: {g1.stopped} at {g1.n_iters} step; the replaced test: "
        f"{nc.stopped} (converged {nc.converged}) after {nc.n_iters} at the start's cost"
    )


def test_a_rejection_at_a_FLOOR_CLAMPED_radius_is_AT_the_floor_and_cannot_RECEDE() -> None:
    """A rejection at the clamped floor is at the floor, and the region cannot recede.

    **The floor held through its own clamp.** A re-solve at a shorter radius walks a prefix of the
    rejected path, but `noise_length` takes the length linear along a later segment and ``|p(t)|``
    is convex there, so the chord places each floor a little beyond the σ-length: the re-solve at
    the clamped floor predicts just above σ and derives a floor a little inside its radius.
    ``_delta_in <= radius_floor`` then misses at every re-solve, the region recedes,
    ``cross_at_floor``'s test is never read (though it fires on those rejections), and the loop runs
    on toward ``patience``, reported converged. `_step_quadratic` at height 2.5 (every trial
    rejected at the start) with the CG run to its Newton point (``cg_forcing`` 1e-10, radius 4, the
    Cauchy point at 1.889) puts σ 2.0 in a later segment. Five clauses:

    1. **Green, ``none``**: ``radius_floor`` at the second step, not converged, at the start's cost;
    2. **Green, ``cross_at_floor``**: the test is read at the floor at step 2, detects the step's
       height (+2.5) and crosses; the crossing cannot stand, so ``discontinuity``, not converged;
    3. **Negative control** (the replaced predicate, asserted landed): the region recedes at every
       re-solve, the loop ends ``patience``, ``converged = True``, after 10 at the start's cost and
       its controls bitwise the start, and under ``cross_at_floor`` no detection is read;
    4. **The hold is carried state**, only under ``radius_floor_noise``: a leg resumed from step 1's
       state ends at its first rejection; one resumed from a sidecar without the key (every leg
       before the hold) needs one more, and a fixed ``radius_floor``'s record carries no key;
    5. **Bitwise where the hold cannot act**: a fixed ``radius_floor`` (the clamp's radius is the
       floor) and the kinked trough's per-point descent at σ 1e-3, history and controls.
    """
    held_floor = _run_the_held_floor_and_its_control()
    # 4
    states: list = []
    fit_newton_cg(
        held_floor.vg,
        held_floor.hv,
        held_floor.z0,
        radius_floor_noise=held_floor.sig,
        on_step=states.append,
        **{**held_floor.kw, "max_iters": 1},
    )
    assert states[-1]["floor_held"] is True, states[-1]
    r1 = fit_newton_cg(
        held_floor.vg,
        held_floor.hv,
        held_floor.z0,
        radius_floor_noise=held_floor.sig,
        resume_state=states[-1],
        **held_floor.kw,
    )
    assert r1.stopped == "radius_floor" and r1.n_iters == 2, (r1.stopped, r1.n_iters)
    legacy = {k: v for k, v in states[-1].items() if k != "floor_held"}
    r0 = fit_newton_cg(
        held_floor.vg,
        held_floor.hv,
        held_floor.z0,
        radius_floor_noise=held_floor.sig,
        resume_state=legacy,
        **held_floor.kw,
    )
    assert r0.stopped == "radius_floor" and r0.n_iters == 3, (r0.stopped, r0.n_iters)
    fixed_states: list = []
    fit_newton_cg(
        held_floor.vg,
        held_floor.hv,
        held_floor.z0,
        radius_floor=1.9,
        on_step=fixed_states.append,
        **{**held_floor.kw, "max_iters": 1},
    )
    assert "floor_held" not in fixed_states[-1], fixed_states[-1]
    # 5
    for kwf in (dict(radius_floor=1.9), dict(radius_floor_noise=held_floor.sig, radius=1.0)):
        x = fit_newton_cg(held_floor.vg, held_floor.hv, held_floor.z0, **{**held_floor.kw, **kwf})
        y = held_floor.old.fit_newton_cg(
            held_floor.vg, held_floor.hv, held_floor.z0, **{**held_floor.kw, **kwf}
        )
        assert x.history == y.history and np.array_equal(
            np.asarray(x.controls), np.asarray(y.controls)
        )
    kv, kh, kz = _kinked_trough()
    kk: _FitLimitsGtol = dict(max_iters=60, max_cg=8, radius=1.0, stall_window=0, gtol=1.0e-9)
    x = fit_newton_cg(kv, kh, kz, radius_floor_noise=1.0e-3, **kk)
    y = held_floor.old.fit_newton_cg(kv, kh, kz, radius_floor_noise=1.0e-3, **kk)
    assert x.history == y.history and np.array_equal(np.asarray(x.controls), np.asarray(y.controls))
    print(
        f"\n  held: none {held_floor.a.stopped} at {held_floor.a.n_iters}; cross_at_floor "
        f"{held_floor.c.stopped} (jump "
        f"{held_floor.det[0, 5]:+.4g}); the replaced predicate: {held_floor.nc.stopped} "
        f"(converged {held_floor.nc.converged}) after "
        f"{held_floor.nc.n_iters}, radii {held_floor.radii[:4].round(5).tolist()}"
    )


def _run_the_held_floor_and_its_control() -> types.SimpleNamespace:
    """Run the held floor on the height-2.5 step under ``none`` and ``cross_at_floor``, controlled.

    Returns:
        ``a``, ``c``, ``det``, ``hv``, ``kw``, ``nc``, ``old``, ``radii``, ``sig``, ``vg``, ``z0``,
        by name.
    """
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS

    kw: _FitLimitsGtolForcing = dict(
        max_iters=40, max_cg=8, radius=4.0, stall_window=0, gtol=1.0e-9, cg_forcing=1.0e-10
    )
    vg, hv, z0, _ = _step_quadratic(2.5)
    f0 = float(vg(z0)[0])
    sig = 2.0
    replaced = (
        "_delta_in <= float(radius_floor) or _floor_end or _held_in",
        "_delta_in <= float(radius_floor) or _floor_end",
    )
    # 1
    a = fit_newton_cg(vg, hv, z0, radius_floor_noise=sig, **kw)
    assert a.stopped == "radius_floor" and not a.converged, a.stopped
    assert a.n_iters == 2 and a.cost == f0, (a.n_iters, a.cost)
    # 2
    c = fit_newton_cg(vg, hv, z0, radius_floor_noise=sig, discontinuity="cross_at_floor", **kw)
    assert c.stopped == "discontinuity" and not c.converged and c.cost == f0, (c.stopped, c.cost)
    det = np.asarray(c.discontinuity)
    assert det.shape[0] == 1 and det[0, 0] == 2.0 and abs(det[0, 5] - 2.5) < 1e-6, det
    # 3 — negative control
    old = optimizer_mutated(*replaced)
    nc = old.fit_newton_cg(vg, hv, z0, radius_floor_noise=sig, **kw)
    radii = np.asarray(nc.inner)[:, list(NEWTON_CG_INNER_COLUMNS).index("delta")]
    assert nc.stopped == "patience" and nc.converged and nc.n_iters == 10, (nc.stopped, nc.n_iters)
    assert nc.cost == f0 and np.array_equal(np.asarray(nc.controls), np.asarray(z0)), nc.cost
    assert np.all(np.diff(radii[1:4]) < 0.0), ("the region did not recede", radii)
    ncc = old.fit_newton_cg(
        vg, hv, z0, radius_floor_noise=sig, discontinuity="cross_at_floor", **kw
    )
    assert ncc.stopped == "patience" and ncc.converged and len(ncc.discontinuity) == 0, ncc.stopped
    return types.SimpleNamespace(
        a=a, c=c, det=det, hv=hv, kw=kw, nc=nc, old=old, radii=radii, sig=sig, vg=vg, z0=z0
    )
