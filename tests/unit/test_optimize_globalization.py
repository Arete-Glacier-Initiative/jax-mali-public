"""Gate the outer loop's globalizations.

The line search, the deadline, the held reference, the ``trpo`` and ``trpo_capped`` steps and
the radius floor.

References:
    Nocedal, J. and Wright, S. J. (2006). Numerical Optimization, 2nd edition. Springer, New
        York.
"""

import math
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optimize_twins import optimizer_mutated, rejecting_twin

from jaxmali.optimize import (
    FitResult,
    fit_newton_cg,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _FitTrpo = TypedDict(
        "_FitTrpo",
        {
            "cg_forcing_ref": str,
            "cost_fn": "Callable[[Any], Any] | None",
            "max_cg": int,
            "max_iters": int,
            "stall_window": int,
        },
    )
    _LinearizationRetentionForOptions = TypedDict(
        "_LinearizationRetentionForOptions",
        {"globalization": str, "linearization": str},
    )
    _LinearizationStoreForOptions = TypedDict(
        "_LinearizationStoreForOptions", {"globalization": str, "linearization": str}
    )


def test_the_LINE_SEARCH_is_ARMIJO_on_the_solves_own_step_and_its_region_is_INERT() -> None:
    """The line-search globalization is Armijo on the solve's own step; its region is inert.

    **The second globalization.** ``globalization="line_search"`` (`optimize.GLOBALIZATIONS`) is
    truncated Newton-CG with Armijo backtracking — Nocedal & Wright (2006) Alg. 7.1 with Alg. 3.1's
    backtracking, its constants cited (`LINE_SEARCH_C1` 1e-4,
    `LINE_SEARCH_SHRINK` 0.5, `LINE_SEARCH_MAX_TRIALS` 10). Six clauses:

    1. **Armijo holds on every accepted step**, read off the loop's own record (the cost before from
       ``history``, the cost after, the step fraction and ``g.p``) — and the twin backtracks at
       least once, so the clause reads a shortened step;
    2. **A backtrack spends no product**: the products are exactly the inner solves' CG iterations,
       and the trial costs are one per trial;
    3. **No region**: no step exits on the boundary, and ``radius``, ``region_norm`` and
       ``hybrid_length`` are inert — changed together, the result is bitwise;
    4. **Negative curvature bails to a descent direction**: on an indefinite quadratic the first
       solve meets it at its first iteration and the step is the preconditioned steepest-descent
       one, never a walk along the negative-curvature direction;
    5. **Exhausted backtracking ends the loop**: a cost that
       no trial satisfies stops the loop at ``"line_search"`` after `LINE_SEARCH_MAX_TRIALS` trials,
       the point unmoved; and a trial the caller cannot evaluate (``+inf``) is cut back like a
       failed Armijo test;
    6. unknown spellings are refused, and ``trust_region`` is the loop's default.
    """
    import inspect

    from jaxmali.optimize import CG_EXITS, LINE_SEARCH_MAX_TRIALS

    armijo = _assert_armijo_and_an_inert_region()
    # 4: an indefinite quadratic whose preconditioned gradient is a negative-curvature direction
    n = 6
    h = jnp.asarray(np.diag([-1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    b = jnp.asarray(np.array([1.0, 0.1, 0.1, 0.1, 0.1, 0.1]))

    def quad(z: jax.Array) -> jax.Array:
        return 0.5 * z @ (h @ z) - b @ z + 0.25 * jnp.sum(z**4)

    nc = fit_newton_cg(
        jax.jit(jax.value_and_grad(quad)),
        jax.jit(lambda z, v: jax.jvp(jax.grad(quad), (z,), (v,))[1]),
        jnp.zeros(n),
        cost_fn=jax.jit(quad),
        globalization="line_search",
        max_iters=1,
        max_cg=5,
        stall_window=0,
    )
    assert nc.n_neg_curvature == 1 and CG_EXITS[int(nc.inner[0][2])] == "negative_curvature"
    assert int(nc.inner[0][1]) == 1
    step = np.asarray(nc.controls)
    assert np.allclose(step, np.asarray(b) * nc.line_search[0][armijo.ia]), (
        step,
        nc.line_search[0],
    )
    # 5: a value that never falls — the gradient still says it should, so the step is a descent
    # direction of the model and of no cost the loop can see
    stuck = fit_newton_cg(
        armijo.vg,
        armijo.hv,
        armijo.z0,
        globalization="line_search",
        **{**armijo.kw, "cost_fn": lambda z: 1e300},
    )
    assert stuck.stopped == "line_search" and not stuck.converged
    assert stuck.line_search[0][armijo.it] == LINE_SEARCH_MAX_TRIALS and math.isnan(
        stuck.line_search[0][armijo.ia]
    )
    assert np.array_equal(np.asarray(stuck.controls), np.asarray(armijo.z0))
    # 5b: a trial the caller cannot evaluate (+inf) is cut back like a failed Armijo test —
    # here every point more than 0.5 from the start, so the first step is refused at least once
    far = [0]

    def refusing(z: jax.Array, _c: Callable = armijo.kw["cost_fn"]) -> float | jax.Array:
        if float(jnp.linalg.norm(z - armijo.z0)) > 0.5:
            far[0] += 1
            return float("inf")
        return _c(z)

    cut = fit_newton_cg(
        armijo.vg,
        armijo.hv,
        armijo.z0,
        globalization="line_search",
        **{**armijo.kw, "cost_fn": refusing, "max_iters": 1},
    )
    assert far[0] >= 1 and cut.line_search[0][armijo.it] >= far[0] + 1, (far, cut.line_search)
    assert not math.isnan(cut.line_search[0][armijo.ia]), cut.line_search
    assert float(jnp.linalg.norm(cut.controls - armijo.z0)) <= 0.5 and cut.cost < float(
        armijo.vg(armijo.z0)[0]
    )
    # 6
    assert inspect.signature(fit_newton_cg).parameters["globalization"].default == "trust_region"
    with pytest.raises(ValueError, match="globalization"):
        fit_newton_cg(armijo.vg, armijo.hv, armijo.z0, globalization="wolfe", max_iters=1)


def _assert_armijo_and_an_inert_region() -> types.SimpleNamespace:
    """Run the line search on the rejecting twin: Armijo, no product a backtrack, an inert region.

    Returns:
        ``hv``, ``ia``, ``it``, ``kw``, ``vg``, ``z0``, by name.
    """
    from jaxmali.optimize import CG_EXITS, LINE_SEARCH_C1, LINE_SEARCH_COLUMNS, LINE_SEARCH_SHRINK

    vg, hv, kw, z0 = rejecting_twin()
    ls = fit_newton_cg(vg, hv, z0, globalization="line_search", **kw)
    rows = np.asarray(ls.line_search)
    # a solve whose model predicts a decrease at the rounding floor ends the loop before any trial
    floor = int(ls.stopped == "predicted_floor")
    assert rows.shape == (len(ls.inner) - floor, len(LINE_SEARCH_COLUMNS)), (rows.shape, ls.stopped)
    ia, it, isl, ic = (LINE_SEARCH_COLUMNS.index(c) for c in ("alpha", "trials", "slope", "cost"))
    # every line-search step is accepted or ends the loop, so step j starts at history[j]
    before = [c for _g, c in ls.history]
    for j, row in enumerate(rows):
        assert row[ic] < before[j] + LINE_SEARCH_C1 * row[ia] * row[isl], (j, row, before[j])
        assert row[isl] < 0.0 and row[ia] == LINE_SEARCH_SHRINK ** (row[it] - 1)
    assert rows[:, it].max() > 1, "the twin never backtracked — clause 1 read full steps only"
    print(
        f"\n  line search: {len(rows)} steps, {int(rows[:, it].sum())} trials, "
        f"alphas {sorted(set(rows[:, ia].tolist()))}; {ls.n_hvp} products"
    )
    # 2
    i_cg = 1
    assert ls.n_hvp == int(np.asarray(ls.inner)[:, i_cg].sum())
    assert ls.n_cost == int(rows[:, it].sum()) + ls.n_grad
    # 3
    exits = {CG_EXITS[int(e)] for e in np.asarray(ls.inner)[:, 2]}
    assert "boundary" not in exits, exits
    moved = fit_newton_cg(
        vg,
        hv,
        z0,
        globalization="line_search",
        **{**kw, "radius": 0.01, "hybrid_length": "tiers"},
        region_norm="m_inverse",
    )
    assert moved.history == ls.history
    assert np.array_equal(np.asarray(moved.controls), np.asarray(ls.controls))
    return types.SimpleNamespace(hv=hv, ia=ia, it=it, kw=kw, vg=vg, z0=z0)


def test_a_DEADLINE_ends_the_loop_LABELLED_where_a_step_would_START_with_its_record_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deadline ends the loop labelled where a step would start, its record whole.

    **A wall budget, so a run's final bank is written rather than lost.** An external kill loses the
    loop's per-step record (inner rows, CG traces, line-search rows — written only at the end).
    ``deadline`` (an absolute `time.time()`) ends the loop where an outer step would start after it.
    Four clauses, the clock replaced by a counter so the row is exact:

    1. **It stops labelled at a step boundary**: ``stopped = "deadline"``, not converged, after
       exactly the steps that started before it, the record whole (one inner row per step);
    2. **The steps it took are the unbounded loop's**, bitwise — the deadline reads the clock and
       nothing else;
    3. **Negative control**: with ``deadline = None`` the same loop runs past that step count;
    4. a deadline already past stops before the first step, the start's own record.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import jaxmali.optimize as opt

    vg, hv, kw, z0 = rejecting_twin()
    kw = {**kw, "max_iters": 8}
    free = fit_newton_cg(vg, hv, z0, **kw)
    assert free.n_iters >= 4 and free.stopped != "deadline", (free.n_iters, free.stopped)
    clock = {"t": 0.0}

    def tick() -> float:
        clock["t"] += 1.0
        return clock["t"]

    # the loop reads the clock once per outer step, at its head: steps 1-3 start at t = 1, 2, 3
    monkeypatch.setattr(opt.time, "time", tick)
    cut = fit_newton_cg(vg, hv, z0, deadline=3.5, **kw)
    assert cut.stopped == "deadline" and not cut.converged, cut.stopped
    assert len(cut.inner) == 3, len(cut.inner)
    assert np.array_equal(np.asarray(cut.inner)[:, :-1], np.asarray(free.inner)[:3, :-1])
    assert cut.history == free.history[: len(cut.history)]
    clock["t"] = 0.0
    early = fit_newton_cg(vg, hv, z0, deadline=0.5, **kw)
    assert early.stopped == "deadline" and early.inner == [] and early.cost == early.cost0


def _stiff_twin(
    quart: float, *, frac: float = 0.3, n: int = 40, seed: int = 11
) -> tuple[Callable, Callable, Callable, jax.Array]:
    """A stiff-mode stop in forty coordinates: the product misses curvature along the stiffest.

    Eigenvalues 1e0..1e4, the gradient carried by the stiffest, the product missing 30 % of the
    curvature along it (a Gauss–Newton shape: the model is wrong in a stiff direction and the
    gradient found after a step is several times the one predicted), and a quartic on the soft
    coordinates so a long step is rejected. After that rejection the gradient is the stiff mode's
    again — one CG iteration removes it.

    Args:
        quart: The quartic's weight on the soft coordinates.
        frac: The fraction of the stiffest curvature the product misses.
        n: The dimension.
        seed: The gradient's seed.

    Returns:
        ``(vg, hvp, cost, z0)``: the jitted value and gradient, the Newton product, the jitted cost
        and the start.
    """
    lam_np = np.logspace(0, 4, n)[::-1]
    lam, stiff = jnp.asarray(lam_np), float(lam_np[0])
    g0: Any = np.random.default_rng(seed).standard_normal(n)
    g0[0] = 100.0
    g0 = jnp.asarray(g0)

    def cost(z: jax.Array) -> jax.Array:
        return (
            0.5 * jnp.sum(lam * z * z)
            + g0 @ z
            + 0.5 * frac * stiff * z[0] ** 2
            + 0.25 * quart * jnp.sum(z[1:] ** 4)
        )

    hv = jax.jit(lambda z, v: lam * v)
    return jax.jit(jax.value_and_grad(cost)), hv, jax.jit(cost), jnp.zeros(n)


def test_the_PREDICTED_HELD_reference_survives_a_REJECTION_so_a_stiff_mode_cannot_end_it() -> None:
    """The ``predicted_held`` reference survives a rejection, so a stiff mode cannot end the step.

    **The trust region without the stiff-mode stop.** Under ``cg_forcing_ref = "predicted"`` a
    rejection leaves no reference (`optimize.py`, ``g_pred = None``), the next solve's forcing
    reverts to ``0.5 |g|``, one CG iteration meets it along a stiff direction, and the step is that
    mode's minimiser, so short that MALI's demotion rule makes ``J`` a lottery there.
    ``predicted_held`` keeps the reference across a rejection: the point did not move, so the
    accepted step's prediction for it stands. On `_stiff_twin`, six clauses:

    1. **Bitwise through the first rejection**: both spellings take the same steps, the rejected one
       included (``predicted_held`` changes only what a rejection carries);
    2. **The re-solve's forcing**: ``predicted`` reverts to ``min(eta, sqrt|g|) |g|`` exactly,
       ``predicted_held`` keeps the rejected solve's forcing exactly;
    3. **The defect and its removal**: ``predicted``'s re-solve is one iteration exiting on the
       forcing test, a step under a tenth of the region (the stiff mode's minimiser);
       ``predicted_held``'s runs more than one iteration to a step at least ten times longer — and
       over the same eight steps it ends lower;
    4. **Bitwise with no rejection**: on the twin's soft-quartic limit nothing is rejected and the
       two spellings agree in every column and in the controls;
    5. **Negative control**: an optimizer whose held reference is dropped like ``predicted``'s (the
       injection asserted landed) fails clauses 2 and 3;
    6. unknown spellings refused; Gauss–Newton's registered reference is ``predicted_held``.
    """
    from jaxmali.inversion.study import TrustRegionConfig

    _assert_the_held_reference_on_the_stiff_twin()
    # 6
    vg, hv, cost, z0 = _stiff_twin(10.0)
    with pytest.raises(ValueError, match="cg_forcing_ref"):
        fit_newton_cg(vg, hv, z0, cg_forcing_ref="held", max_iters=1)
    assert TrustRegionConfig(cg_forcing_ref="predicted_held").cg_forcing_ref == "predicted_held"
    # the Gauss–Newton default; `predicted` the replaced spelling
    assert TrustRegionConfig.for_method("gauss-newton").cg_forcing_ref == "predicted_held"


def _assert_the_held_reference_on_the_stiff_twin() -> None:
    """Assert ``predicted_held`` keeps the reference through a rejection, controlled."""
    from jaxmali.optimize import CG_EXITS, CG_FORCING_REFS, NEWTON_CG_INNER_COLUMNS

    ic = NEWTON_CG_INNER_COLUMNS
    assert CG_FORCING_REFS == ("gradient", "predicted", "predicted_held")
    kw = dict(max_iters=8, max_cg=20, radius=10.0, stall_window=0)

    def run(opt_fit: Callable, quart: float, ref: str) -> FitResult:
        vg, hv, cost, z0 = _stiff_twin(quart)
        return opt_fit(vg, hv, z0, cost_fn=cost, cg_forcing_ref=ref, **kw)

    def readings(res_p: FitResult, res_h: FitResult) -> tuple[np.ndarray, np.ndarray, int]:
        ip, ih = np.asarray(res_p.inner), np.asarray(res_h.inner)
        acc = ip[:, ic.index("accepted")]
        rej = int(np.flatnonzero(acc == 0)[0])  # the first rejection
        return ip, ih, rej

    def defect_seen(ip: np.ndarray, ih: np.ndarray, rej: int) -> list:
        """Read clauses 2-3's failures off the two inner records; empty where the fix holds.

        Args:
            ip: ``predicted``'s inner record.
            ih: ``predicted_held``'s inner record.
            rej: The first rejection's row.

        Returns:
            What failed, one string a clause.
        """
        out = []
        k = rej + 1
        g = ip[k, ic.index("gnorm")]
        if ip[k, ic.index("forcing")] != min(0.5, g**0.5) * g:
            out.append("predicted did not revert")
        if ih[k, ic.index("forcing")] != ih[rej, ic.index("forcing")]:
            out.append("predicted_held did not keep the rejected solve's forcing")
        if not (
            ip[k, ic.index("n_cg")] == 1
            and CG_EXITS[int(ip[k, ic.index("exit")])] == "forcing"
            and ip[k, ic.index("p_norm")] < 0.1 * ip[k, ic.index("delta")]
        ):
            out.append("coverage: predicted's re-solve is not the stiff mode's one-iteration step")
        if not (
            ih[k, ic.index("n_cg")] > 1
            and ih[k, ic.index("p_norm")] >= 10.0 * ip[k, ic.index("p_norm")]
        ):
            out.append("predicted_held's re-solve still ended at the stiff mode's length")
        return out

    # 1
    p, h = run(fit_newton_cg, 1000.0, "predicted"), run(fit_newton_cg, 1000.0, "predicted_held")
    ip, ih, rej = readings(p, h)
    assert rej >= 1, "coverage: the twin's first step must be ACCEPTED (it sets the reference)"
    assert np.array_equal(ip[: rej + 1, :-1], ih[: rej + 1, :-1]), "parted before the rejection"
    # 2-3
    assert defect_seen(ip, ih, rej) == [], defect_seen(ip, ih, rej)
    assert len(ip) == len(ih) and h.cost < p.cost, (h.cost, p.cost)
    print(
        f"\n  stiff twin, re-solve after the rejection at k = "
        f"{int(ip[rej + 1, ic.index('k')])}: predicted "
        f"{int(ip[rej + 1, ic.index('n_cg')])} iteration(s), |p| "
        f"{ip[rej + 1, ic.index('p_norm')]:.4g}, forcing {ip[rej + 1, ic.index('forcing')]:.4g}; "
        f"predicted_held {int(ih[rej + 1, ic.index('n_cg')])}, |p| "
        f"{ih[rej + 1, ic.index('p_norm')]:.4g}, forcing {ih[rej + 1, ic.index('forcing')]:.4g}; "
        f"cost after 8 steps {p.cost:.4f} / {h.cost:.4f}"
    )
    # 4
    q, qh = run(fit_newton_cg, 10.0, "predicted"), run(fit_newton_cg, 10.0, "predicted_held")
    assert all(r[ic.index("accepted")] for r in q.inner), "the soft limit must reject nothing"
    assert np.array_equal(np.asarray(q.inner)[:, :-1], np.asarray(qh.inner)[:, :-1])
    assert np.array_equal(np.asarray(q.controls), np.asarray(qh.controls))
    # 5 — negative control: the held reference dropped at a rejection, as `predicted` drops it
    dropped = optimizer_mutated(
        'if accept or cg_forcing_ref == "predicted":',
        "if True:",
    )
    hn = run(dropped.fit_newton_cg, 1000.0, "predicted_held")
    ip_n, ih_n, rej_n = readings(p, hn)
    seen = defect_seen(ip_n, ih_n, rej_n)
    assert "predicted_held did not keep the rejected solve's forcing" in seen, seen
    assert "predicted_held's re-solve still ended at the stiff mode's length" in seen, seen


def test_the_TRPO_globalization_steps_at_the_RADIUS_along_the_solves_direction_and_adapts_it() -> (
    None
):
    """The trpo globalization steps at the radius along the solve's direction and adapts it.

    **The trpo step: the radius sets the length, never the model's minimiser.**
    ``globalization="trpo"`` (`optimize.GLOBALIZATIONS`) is ``line_search``'s loop — the inner solve
    with no region, Armijo on the actual cost, `LINE_SEARCH_SHRINK` / `LINE_SEARCH_MAX_TRIALS` —
    with the first trial at the region's radius along the solve's direction and the radius adapted
    on the outcome (the region's x2 on a first trial accepted, the accepted length after a
    backtrack). Seven clauses on `_stiff_twin`:

    1. **The first trial is at the radius**: every step's accepted fraction of the solve's own step
       is ``(delta / |p|) * SHRINK^(trials - 1)`` — the length is the radius's whatever ``|p|`` the
       solve stopped at (coverage: steps whose solve stopped both shorter and longer than the
       radius);
    2. **Armijo holds** on every accepted step, read off the loop's own record;
    3. **The radius adapts on the outcome**: the next step's radius is ``min(2 delta, max_radius)``
       after a first trial accepted and the accepted length after a backtrack (coverage: both
       occur);
    4. **No region inside the solve**: no step exits on the boundary;
    5. **A radius far above a stiff mode's length exhausts the search**: at radius 10 the ten
       halvings never reach the stiff mode's admissible length and the loop stops ``"line_search"``,
       the point unmoved — the method's stated failure, recorded;
    6. **Negative control**: an optimizer whose first trial is the solve's own step (``alpha = 1``,
       ``line_search``'s — the injection asserted landed) fails clause 1;
    7. refused with ``region_norm = "m_inverse"``, with the jump test, with an Eisenstat–Walker
       sequence; and the composition the shipped transient store and ``gn_forward = shared`` ship in
       includes it (`study.REGION_GLOBALIZATIONS`), ``line_search`` still not.
    """
    from jaxmali.inversion import study
    from jaxmali.optimize import CG_EXITS

    trpo = _run_trpo_on_the_stiff_twin()
    for j in range(len(trpo.ls) - 1):
        nxt = (
            2.0 * trpo.dl[j]
            if trpo.trials[j] == 1
            else trpo.ls[j, trpo.lc.index("alpha")] * trpo.pn[j]
        )
        assert trpo.dl[j + 1] == pytest.approx(min(nxt, 1.0e4), rel=1e-12), (j, trpo.dl[j + 1], nxt)
    assert (trpo.trials == 1).any() and (trpo.trials > 1).any(), "coverage: both outcomes"
    # 4
    assert "boundary" not in {CG_EXITS[int(e)] for e in trpo.inner[:, trpo.ic.index("exit")]}
    print(
        f"\n  trpo at radius 1: radii {[float(f'{d:.4g}') for d in trpo.dl]}, trials "
        f"{trpo.trials.astype(int).tolist()}, cost {trpo.res.cost:.4f}"
    )
    # 5
    vg_s, hv_s, cost_s, z0_s = _stiff_twin(1000.0)
    big = fit_newton_cg(
        vg_s, hv_s, z0_s, globalization="trpo", radius=10.0, **{**trpo.kw, "cost_fn": cost_s}
    )
    assert big.stopped == "line_search" and np.array_equal(
        np.asarray(big.controls), np.asarray(z0_s)
    )
    # 6 — negative control: the first trial at the solve's own step
    own = optimizer_mutated(
        "alpha = 1.0 if (capped and hit_boundary) else delta / p_len", "alpha = 1.0"
    )
    nc = own.fit_newton_cg(trpo.vg, trpo.hv, trpo.z0, globalization="trpo", radius=1.0, **trpo.kw)
    assert trpo.first_trial_defects(nc) != [], "the control did not fire: clause 1 cannot fail"
    # 7
    for bad, match in (
        (dict(region_norm="m_inverse"), "euclidean"),
        (dict(discontinuity="stop"), "trust_region"),
        (dict(forcing="ew1"), "forcing"),
    ):
        with pytest.raises(ValueError, match=match):
            fit_newton_cg(
                trpo.vg,
                trpo.hv,
                trpo.z0,
                globalization="trpo",
                max_iters=1,
                **cast("dict[str, Any]", bad),
            )
    with pytest.raises(ValueError, match="trust_region"):
        study.trust_region_loop("gauss-newton", globalization="trpo", discontinuity="stop")
    assert study.REGION_GLOBALIZATIONS == ("trust_region", "trpo", "trpo_capped")
    held: _LinearizationStoreForOptions = dict(globalization="trpo", linearization="held")
    assert study.gn_forward_for("gauss-newton", None, **held) == "shared"
    assert study.linearization_retention_for("gauss-newton", None, **held, transient=True) == (
        "per_state"
    )
    assert study.linearization_store_for("gauss-newton", "per_state", None, None, **held) == (
        "lean",
        "current",
    )
    ls_held: _LinearizationRetentionForOptions = dict(
        globalization="line_search", linearization="held"
    )
    assert study.gn_forward_for("gauss-newton", None, **ls_held) == "separate"
    assert study.linearization_retention_for("gauss-newton", None, **ls_held) == "single"
    with pytest.raises(ValueError, match="shared"):
        study.gn_forward_for("gauss-newton", "shared", **ls_held)


def _run_trpo_on_the_stiff_twin() -> types.SimpleNamespace:
    """Run ``trpo`` on the stiff twin and assert its first trial at the radius and Armijo.

    Returns:
        ``dl``, ``first_trial_defects``, ``hv``, ``ic``, ``inner``, ``kw``, ``lc``, ``ls``, ``pn``,
        ``res``, ``trials``, ``vg``, ``z0``, by name.
    """
    from jaxmali.optimize import (
        LINE_SEARCH_C1,
        LINE_SEARCH_COLUMNS,
        LINE_SEARCH_SHRINK,
        NEWTON_CG_INNER_COLUMNS,
    )

    ic, lc = NEWTON_CG_INNER_COLUMNS, LINE_SEARCH_COLUMNS
    vg, hv, cost, z0 = _stiff_twin(10.0)
    kw: _FitTrpo = dict(
        cost_fn=cost, max_iters=8, max_cg=20, stall_window=0, cg_forcing_ref="predicted"
    )

    def first_trial_defects(res: FitResult) -> list:
        inner, ls = np.asarray(res.inner), np.asarray(res.line_search)
        out = []
        for row, lrow in zip(inner, ls):
            want = (row[ic.index("delta")] / row[ic.index("p_norm")]) * LINE_SEARCH_SHRINK ** (
                lrow[lc.index("trials")] - 1
            )
            if lrow[lc.index("alpha")] != pytest.approx(want, rel=1e-12):
                out.append((int(row[ic.index("k")]), lrow[lc.index("alpha")], want))
        return out

    res = fit_newton_cg(vg, hv, z0, globalization="trpo", radius=1.0, **kw)
    inner, ls = np.asarray(res.inner), np.asarray(res.line_search)
    assert res.stopped == "max_iters" and len(ls) == len(inner) == 8, res.stopped
    # 1
    assert first_trial_defects(res) == [], first_trial_defects(res)
    pn, dl = inner[:, ic.index("p_norm")], inner[:, ic.index("delta")]
    assert (pn > dl).any() and (pn < dl).any(), "coverage: solves both longer and shorter"
    # 2
    before = [c for _g, c in res.history]
    for j, lrow in enumerate(ls):
        lhs = before[j] + LINE_SEARCH_C1 * lrow[lc.index("alpha")] * lrow[lc.index("slope")]
        assert lrow[lc.index("cost")] < lhs, (j, lrow)
    # 3
    trials = ls[:, lc.index("trials")]
    return types.SimpleNamespace(
        dl=dl,
        first_trial_defects=first_trial_defects,
        hv=hv,
        ic=ic,
        inner=inner,
        kw=kw,
        lc=lc,
        ls=ls,
        pn=pn,
        res=res,
        trials=trials,
        vg=vg,
        z0=z0,
    )


def test_the_TRPO_CAPPED_globalization_stops_the_solve_AT_THE_RADIUS_and_steps_there() -> None:
    """The ``trpo_capped`` globalization stops the solve at the radius and steps there.

    **Trpo with its inner solve stopped at the radius.** ``trpo`` runs its unbounded solve and cuts
    the direction to the radius; ``globalization="trpo_capped"`` runs the trust region's own
    Steihaug solve, so a step costs the products the region's costs, then ``trpo``'s first trial at
    the radius, Armijo backtracking and radius rule. Seven clauses on `_stiff_twin`:

    1. **The solve stops at the radius**: every step's ``|p| <= delta``, with boundary exits
       (coverage) — and ``trpo``'s own solve runs past the radius on the same twin (coverage: the
       cap binds), at more products;
    2. **The first trial**: the accepted fraction is ``1`` (a boundary solve's point as it stands)
       or ``delta / |p|`` (an interior one scaled out to the radius), times ``SHRINK^(trials - 1)``
       (coverage: both kinds of exit);
    3. **At a boundary exit the trial is the trust region's own point, to the bit**: at a radius the
       first CG iteration crosses, the first solve and the accepted cost equal ``trust_region``'s;
    4. **Armijo holds** on every accepted step, and the radius follows ``trpo``'s rule;
    5. **Negative control**: an optimizer whose capped solve runs unbounded (the injection asserted
       landed) fails clause 1;
    6. refused with ``region_norm = "m_inverse"``, the jump test, an Eisenstat–Walker sequence and a
       radius floor;
    7. the composition the shipped transient store ships in includes it: ``shared`` walks, the
       ``per_state`` / ``lean`` / ``current`` store.
    """
    from jaxmali.optimize import (
        CG_EXITS,
        LINE_SEARCH_C1,
        LINE_SEARCH_COLUMNS,
        NEWTON_CG_INNER_COLUMNS,
    )

    ic, lc = NEWTON_CG_INNER_COLUMNS, LINE_SEARCH_COLUMNS
    capped = _run_trpo_capped_on_the_stiff_twin(ic, lc)
    one = dict(capped.kw, cost_fn=capped.cost_s, max_iters=1, radius=0.005)
    tr = fit_newton_cg(capped.vg_s, capped.hv_s, capped.z0_s, **one)
    cp = fit_newton_cg(capped.vg_s, capped.hv_s, capped.z0_s, globalization="trpo_capped", **one)
    t0, c0 = np.asarray(tr.inner)[0], np.asarray(cp.inner)[0]
    assert CG_EXITS[int(t0[ic.index("exit")])] == "boundary", "coverage: a boundary first solve"
    for col in ("n_cg", "exit", "delta", "p_norm", "predicted"):
        assert t0[ic.index(col)] == c0[ic.index(col)], col
    assert tr.history[1][1] == cp.history[1][1] and np.array_equal(
        np.asarray(tr.controls), np.asarray(cp.controls)
    ), (tr.history, cp.history)
    # 4
    before = [c for _g, c in capped.res.history]
    pn, dl = capped.inner[:, ic.index("p_norm")], capped.inner[:, ic.index("delta")]
    trials = capped.ls[:, lc.index("trials")]
    for j, lrow in enumerate(capped.ls):
        lhs = before[j] + LINE_SEARCH_C1 * lrow[lc.index("alpha")] * lrow[lc.index("slope")]
        assert lrow[lc.index("cost")] < lhs, (j, lrow)
        if j + 1 < len(capped.ls):
            nxt = 2.0 * dl[j] if trials[j] == 1 else capped.ls[j, lc.index("alpha")] * pn[j]
            assert dl[j + 1] == pytest.approx(min(nxt, 1.0e4), rel=1e-12), (j, dl[j + 1], nxt)
    print(
        f"\n  trpo_capped at radius 1: products {capped.res.n_hvp} against trpo's "
        f"{capped.free.n_hvp}; radii "
        f"{[float(f'{d:.4g}') for d in dl]}, trials {trials.astype(int).tolist()}, cost "
        f"{capped.res.cost:.4f}"
    )
    # 5 — negative control: the capped solve run unbounded, `trpo`'s
    _assert_the_capped_control_refusals_and_composition(
        capped.capped_defects, capped.hv, capped.kw, capped.vg, capped.z0
    )


def _run_trpo_capped_on_the_stiff_twin(ic: tuple, lc: tuple) -> types.SimpleNamespace:
    """Run ``trpo_capped`` on the stiff twin and assert the capped solve and its first trial.

    Args:
        ic: The loop's inner-record columns.
        lc: The line-search record's columns.

    Returns:
        ``capped_defects``, ``cost_s``, ``free``, ``hv``, ``hv_s``, ``inner``, ``kw``, ``ls``,
        ``res``, ``vg``, ``vg_s``, ``z0``, ``z0_s``, by name.
    """
    from jaxmali.optimize import CG_EXITS, LINE_SEARCH_SHRINK

    vg, hv, cost, z0 = _stiff_twin(10.0)
    kw: _FitTrpo = dict(
        cost_fn=cost, max_iters=10, max_cg=20, stall_window=0, cg_forcing_ref="predicted_held"
    )

    def capped_defects(res: FitResult) -> list:
        """Read clauses 1-2's failures off a run: a step past its radius, a first trial off rule.

        Args:
            res: The ``trpo_capped`` run.

        Returns:
            What failed, one string a step and clause.
        """
        inner, ls = np.asarray(res.inner), np.asarray(res.line_search)
        out = []
        for row, lrow in zip(inner, ls):
            k, d, pn = int(row[ic.index("k")]), row[ic.index("delta")], row[ic.index("p_norm")]
            if pn > d * (1.0 + 1e-12):
                out.append(f"step {k}: |p| {pn!r} > delta {d!r}")
            boundary = CG_EXITS[int(row[ic.index("exit")])] == "boundary"
            first = 1.0 if boundary else d / pn
            want = first * LINE_SEARCH_SHRINK ** (lrow[lc.index("trials")] - 1)
            if lrow[lc.index("alpha")] != pytest.approx(want, rel=1e-12):
                out.append(f"step {k}: alpha {lrow[lc.index('alpha')]!r} != {want!r}")
        return out

    res = fit_newton_cg(vg, hv, z0, globalization="trpo_capped", radius=1.0, **kw)
    inner, ls = np.asarray(res.inner), np.asarray(res.line_search)
    assert res.stopped == "max_iters" and len(ls) == len(inner) == 10, res.stopped
    # 1-2
    assert capped_defects(res) == [], capped_defects(res)
    exits = {CG_EXITS[int(e)] for e in inner[:, ic.index("exit")]}
    assert {"boundary", "forcing"} <= exits, f"coverage: both exits, got {exits}"
    free = fit_newton_cg(vg, hv, z0, globalization="trpo", radius=1.0, **kw)
    fi = np.asarray(free.inner)
    assert (fi[:, ic.index("p_norm")] > fi[:, ic.index("delta")]).any(), "coverage: trpo's solve"
    assert res.n_hvp < free.n_hvp, (res.n_hvp, free.n_hvp)
    # 3 — at a radius the first CG iteration crosses, the trial is the trust region's
    vg_s, hv_s, cost_s, z0_s = _stiff_twin(1000.0)
    return types.SimpleNamespace(
        capped_defects=capped_defects,
        cost_s=cost_s,
        free=free,
        hv=hv,
        hv_s=hv_s,
        inner=inner,
        kw=kw,
        ls=ls,
        res=res,
        vg=vg,
        vg_s=vg_s,
        z0=z0,
        z0_s=z0_s,
    )


def _assert_the_capped_control_refusals_and_composition(
    capped_defects: Callable[[FitResult], list], hv: Callable, kw: dict, vg: Callable, z0: jax.Array
) -> None:
    """Assert the capped solve's control fires, the refusals, and the shipped composition.

    Args:
        capped_defects: Clauses 1-2's defects of a run.
        hv: The stiff twin's Newton product.
        kw: The loop's options.
        vg: The stiff twin's value and gradient.
        z0: The stiff twin's start.
    """
    from jaxmali.inversion import study

    free_solve = optimizer_mutated(
        "delta=None if (line_search and not capped) else delta,",
        "delta=None if line_search else delta,",
    )
    nc = free_solve.fit_newton_cg(vg, hv, z0, globalization="trpo_capped", radius=1.0, **kw)
    assert any("> delta" in d for d in capped_defects(nc)), "the control did not fire"
    # 6
    for bad, match in (
        (dict(region_norm="m_inverse"), "euclidean"),
        (dict(discontinuity="stop"), "trust_region"),
        (dict(forcing="ew1"), "forcing"),
        (dict(radius_floor=0.1), "radius_floor"),
    ):
        with pytest.raises(ValueError, match=match):
            fit_newton_cg(vg, hv, z0, globalization="trpo_capped", max_iters=1, **bad)
    with pytest.raises(ValueError, match="trust_region"):
        study.trust_region_loop("gauss-newton", globalization="trpo_capped", discontinuity="stop")
    # 7
    held: _LinearizationStoreForOptions = dict(globalization="trpo_capped", linearization="held")
    assert study.trust_region_loop("gauss-newton", globalization="trpo_capped")[
        "globalization"
    ] == ("trpo_capped")
    assert study.gn_forward_for("gauss-newton", None, **held) == "shared"
    assert study.linearization_retention_for("gauss-newton", None, **held, transient=True) == (
        "per_state"
    )
    assert study.linearization_store_for("gauss-newton", "per_state", None, None, **held) == (
        "lean",
        "current",
    )


def test_a_TRUNCATED_solve_KEEPS_its_iterate_at_a_WRONG_product_and_BOUNDARY_walks_along_it() -> (
    None
):
    """A truncated solve keeps its iterate at a wrong product, where ``boundary`` walks along it.

    **A Gauss–Newton product with non-positive curvature is a wrong product.** ``pushᵀ D push + T``
    is positive semi-definite by construction, so ``dᵀHd <= 0`` means the solver returned the
    product wrong (as a derivative solve stopped at its refinement cap can).
    ``cg_negative_curvature = "truncate"`` keeps the iterate the earlier products built;
    ``"boundary"`` (Steihaug's, the default) walks along the wrong direction to the region's edge.
    On a positive semi-definite quadratic whose second product comes back sign-flipped, one outer
    step at a radius the first iterate stays inside, six clauses:

    1. ``boundary``: the step reaches the radius, exit ``negative_curvature``, one count;
    2. ``truncate``: the step is the first iterate ``(gᵀg / gᵀHg)(−g)`` — by hand — inside the
       radius, not on the boundary, exit ``negative_curvature``, one count, its predicted reduction
       the model's at that iterate;
    3. a wrong first product: both spellings take Steihaug's boundary step along ``−Mg``, bitwise
       (there is no iterate to keep);
    4. with no wrong product the two spellings are bitwise on a five-step loop;
    5. Negative control: the truncation branch disabled (injection asserted) fails clause 2;
    6. an unknown value refused.
    """
    from jaxmali.optimize import CG_EXITS

    wrong_product = _wrong_product_fixture()

    # 1
    b = wrong_product.run(fit_newton_cg, "boundary", 2)
    bp = np.asarray(b.inner)[0]
    assert bp[wrong_product.ic.index("p_norm")] == pytest.approx(
        wrong_product.kw["radius"], rel=1e-12
    ), bp
    assert (
        CG_EXITS[int(bp[wrong_product.ic.index("exit")])] == "negative_curvature"
        and b.n_neg_curvature == 1
    )
    # 2
    t = wrong_product.run(fit_newton_cg, "truncate", 2)
    assert wrong_product.truncate_defects(t) == [], wrong_product.truncate_defects(t)
    pred = -(
        float(wrong_product.g0 @ wrong_product.p1)
        + 0.5 * float(wrong_product.p1 @ (wrong_product.lam * wrong_product.p1))
    )
    assert np.asarray(t.inner)[0][wrong_product.ic.index("predicted")] == pytest.approx(
        pred, rel=1e-12
    )
    print(
        f"\n  a wrong second product: boundary |p| {bp[wrong_product.ic.index('p_norm')]:.4g}, "
        f"truncate |p| "
        f"{np.asarray(t.inner)[0][wrong_product.ic.index('p_norm')]:.4g} (the first iterate)"
    )
    # 3
    b1, t1 = (
        wrong_product.run(fit_newton_cg, "boundary", 1),
        wrong_product.run(fit_newton_cg, "truncate", 1),
    )
    assert np.array_equal(np.asarray(b1.controls), np.asarray(t1.controls))
    assert np.array_equal(np.asarray(b1.inner)[:, :-1], np.asarray(t1.inner)[:, :-1])
    # 4
    five = dict(wrong_product.kw, max_iters=5, radius=0.05)
    vg, hv, cost, z0 = wrong_product.problem(None)
    c0 = fit_newton_cg(vg, hv, z0, cost_fn=cost, cg_negative_curvature="boundary", **five)
    c1 = fit_newton_cg(vg, hv, z0, cost_fn=cost, cg_negative_curvature="truncate", **five)
    assert c0.n_neg_curvature == 0 and len(c0.inner) == 5
    assert np.array_equal(np.asarray(c0.inner)[:, :-1], np.asarray(c1.inner)[:, :-1])
    assert np.array_equal(np.asarray(c0.controls), np.asarray(c1.controls))
    # 5 — negative control
    off = optimizer_mutated(
        'elif negative_curvature == "truncate" and n_applied > 1:', "elif False:"
    )
    assert "the step is not the first iterate" in wrong_product.truncate_defects(
        wrong_product.run(off.fit_newton_cg, "truncate", 2)
    ), "the control did not fire"
    # 6
    with pytest.raises(ValueError, match="cg_negative_curvature"):
        wrong_product.run(fit_newton_cg, "skip", None)


def _wrong_product_fixture() -> types.SimpleNamespace:
    """Build the wrong-product fixture: a psd quadratic whose chosen product is sign-flipped.

    Returns:
        ``g0``, ``ic``, ``kw``, ``lam``, ``p1``, ``problem``, ``run``, ``truncate_defects``, by
        name.
    """
    from jaxmali.optimize import CG_EXITS, NEWTON_CG_INNER_COLUMNS

    ic = NEWTON_CG_INNER_COLUMNS
    n = 12
    lam = jnp.asarray(np.linspace(1.0, 40.0, n))
    g0 = jnp.asarray(np.random.default_rng(3).standard_normal(n))

    def problem(bad_call: "int | None") -> tuple[Callable, Callable, Callable, jax.Array]:
        calls = [0]

        def cost(z: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(lam * z * z) + g0 @ z

        def hv(z: jax.Array, v: jax.Array) -> jax.Array:
            calls[0] += 1
            out = lam * v
            return -out if calls[0] == bad_call else out

        return jax.jit(jax.value_and_grad(cost)), hv, jax.jit(cost), jnp.zeros(n)

    kw = dict(max_iters=1, max_cg=20, stall_window=0, radius=50.0)

    def run(opt_fit: Callable, spelling: str, bad_call: int | None) -> FitResult:
        vg, hv, cost, z0 = problem(bad_call)
        return opt_fit(vg, hv, z0, cost_fn=cost, cg_negative_curvature=spelling, **kw)

    p1 = (g0 @ g0) / (g0 @ (lam * g0)) * (-g0)
    assert float(jnp.linalg.norm(p1)) < kw["radius"], "coverage: the first iterate is inside"

    def truncate_defects(res: FitResult) -> list:
        row = np.asarray(res.inner)[0]
        out = []
        if CG_EXITS[int(row[ic.index("exit")])] != "negative_curvature" or res.n_neg_curvature != 1:
            out.append("not a negative-curvature exit")
        if not np.allclose(np.asarray(res.controls), np.asarray(p1), rtol=1e-12, atol=0.0):
            out.append("the step is not the first iterate")
        if row[ic.index("p_norm")] >= kw["radius"]:
            out.append("the step reached the boundary")
        return out

    return types.SimpleNamespace(
        g0=g0,
        ic=ic,
        kw=kw,
        lam=lam,
        p1=p1,
        problem=problem,
        run=run,
        truncate_defects=truncate_defects,
    )


def test_the_RADIUS_FLOOR_bounds_the_regions_shrink_and_a_rejection_AT_it_ends_the_loop() -> None:
    """The radius floor bounds the region's shrink, and a rejection at it ends the loop.

    **The trust region never shrinks below a length.** ``radius_floor`` makes every shrink
    ``max(delta / 4, s_f)`` and ends the loop ``stopped = "radius_floor"``, not converged, at a
    trial rejected at the floor (a re-solve at the same radius re-forms the same step). On
    `_stiff_twin`'s rejecting quartic at radius 10 (rejections at 10, 2.5, 0.625, then 0.3125 after
    two accepted steps), five clauses:

    1. **Inert above its length**: a floor below every radius the loop visits leaves it bitwise the
       floorless loop — every inner column, the controls, the history, every carried state;
    2. **It binds**: a floor above a shrink's quarter holds the radius there — every radius at or
       above it, the bound one equal to it, and the loop accepts at it and runs on;
    3. **A rejection at the floor ends the loop**: labelled, not converged, at that step, where the
       floorless loop shrinks on;
    4. **Negative controls** (each injection asserted landed): the shrink without the floor fails
       clause 2; the stop removed fails clause 3;
    5. refused under every backtracking globalization, above the starting radius, at or below zero,
       not finite.
    """
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS

    ic = NEWTON_CG_INNER_COLUMNS
    vg, hv, cost, z0 = _stiff_twin(1000.0)
    kw = dict(
        cost_fn=cost, max_iters=10, max_cg=20, stall_window=0, cg_forcing_ref="predicted_held"
    )

    def run(opt_fit: Callable, floor: float | None) -> tuple[FitResult, list]:
        states: list = []
        res = opt_fit(vg, hv, z0, radius=10.0, radius_floor=floor, on_step=states.append, **kw)
        return res, states

    def floor_defects(res: FitResult, floor: float) -> list:
        inner = np.asarray(res.inner)
        d = inner[:, ic.index("delta")]
        out = [f"radius {v!r} below the floor" for v in d if v < floor]
        if not (d == floor).any():
            out.append("coverage: no radius held AT the floor")
        return out

    _assert_the_floor_is_inert_binds_and_stops(floor_defects, ic, run)
    # 4 — negative controls
    unfloored = optimizer_mutated(
        "delta = max(0.25 * delta, float(radius_floor))", "delta = 0.25 * delta"
    )
    nb, _ = run(unfloored.fit_newton_cg, 0.1)
    assert any("below the floor" in d for d in floor_defects(nb, 0.1)), "control 1 did not fire"
    unstopped = optimizer_mutated(
        "if not accept and not crossed and _at_floor:",
        "if False:",
    )
    ns, _ = run(unstopped.fit_newton_cg, 0.5)
    assert ns.stopped != "radius_floor", "control 2 did not fire"
    # 5
    for bad, match in (
        (dict(globalization="trpo", radius_floor=0.1), "trust_region"),
        (dict(globalization="line_search", radius_floor=0.1), "trust_region"),
        (dict(radius_floor=20.0), "radius_floor"),
        (dict(radius_floor=0.0), "radius_floor"),
        (dict(radius_floor=float("nan")), "radius_floor"),
    ):
        with pytest.raises(ValueError, match=match):
            fit_newton_cg(vg, hv, z0, radius=10.0, max_iters=1, **bad)


def _assert_the_floor_is_inert_binds_and_stops(
    floor_defects: Callable[[FitResult, float], list], ic: tuple, run: Callable
) -> None:
    """Assert the floor is inert above its length, binds, and ends the loop at a rejection on it.

    Args:
        floor_defects: A run's floor defects at a floor.
        ic: The loop's inner-record columns.
        run: Runs the stiff twin's loop at a floor.
    """
    base, base_states = run(fit_newton_cg, None)
    bi = np.asarray(base.inner)
    shrunk = bi[:, ic.index("delta")]
    assert base.stopped == "max_iters" and shrunk.min() < 0.1 < 0.25 * 0.625, shrunk
    # 1
    inert, inert_states = run(fit_newton_cg, 0.5 * float(shrunk.min()))
    assert np.array_equal(np.asarray(inert.inner)[:, :-1], bi[:, :-1])
    assert np.array_equal(np.asarray(inert.controls), np.asarray(base.controls))
    assert inert.history == base.history and inert_states == base_states
    # 2
    bound, _ = run(fit_newton_cg, 0.1)
    assert floor_defects(bound, 0.1) == [], floor_defects(bound, 0.1)
    bn = np.asarray(bound.inner)
    at = int(np.flatnonzero(bn[:, ic.index("delta")] == 0.1)[0])
    assert bn[at, ic.index("accepted")] == 1.0 and bound.stopped == "max_iters", bound.stopped
    # 3
    stop, _ = run(fit_newton_cg, 0.5)
    si = np.asarray(stop.inner)
    assert stop.stopped == "radius_floor" and not stop.converged, stop.stopped
    assert si[-1, ic.index("delta")] == 0.5 and si[-1, ic.index("accepted")] == 0.0, si[-1]
    assert len(si) < len(bi) and int(si[-1, ic.index("k")]) == 5, len(si)
    print(
        f"\n  radius floor on the rejecting twin: radii none {shrunk.tolist()}; floor 0.1 "
        f"{bn[:, ic.index('delta')].tolist()}; floor 0.5 stops at k = "
        f"{int(si[-1, ic.index('k')])} ({stop.stopped})"
    )
