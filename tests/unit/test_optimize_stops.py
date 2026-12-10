"""Gate the outer loop's stops and retries.

The noise floor, the study's criterion and the time-step refusals.
"""

import math
import os
import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optimize_twins import conditioned_quadratic, event_twin

from jaxmali.optimize import (
    FitResult,
    fit_newton_cg,
)

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any, TypedDict

    _FitStops = TypedDict(
        "_FitStops",
        {
            "ftol": float,
            "max_cg": int,
            "max_iters": int,
            "patience": int,
            "radius": float,
            "stall_window": int,
        },
    )
    _FitCostedStops = TypedDict(
        "_FitCostedStops",
        {
            "cost_fn": "Callable[[Any], Any] | None",
            "ftol": float,
            "max_cg": int,
            "max_iters": int,
            "radius": float,
            "stall_window": int,
        },
    )


def _noisy_twin(
    sigma: float, *, seed: int = 0, n: int = 16
) -> tuple[Callable, Callable, Callable, np.ndarray, jax.Array]:
    """A smooth cost with noise of known amplitude, invisible to the gradient.

    A smooth cost with noise of known amplitude: a quadratic plus
    ``sigma sqrt(2) sin(1e4 w.z + 0.3)`` — deterministic, fine-scale (its phase turns over in a step
    of 1e-4), standard deviation ``sigma`` over any step the loop takes, and invisible to the
    gradient, as MALI's discrete events at the epoch solves are to the AD gradient. The smooth
    part's minimum is 0.

    Args:
        sigma: The noise's standard deviation.
        seed: The draw's seed.
        n: The dimension.

    Returns:
        ``(vg, hvp, smooth, A, z0)``: the noisy value with the smooth gradient, the Newton product,
        the smooth part, its Hessian and the start.
    """
    rng = np.random.default_rng(seed)
    qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
    am = (qm * np.geomspace(1.0, 50.0, n)) @ qm.T
    target = rng.standard_normal(n)
    w = rng.standard_normal(n)
    w /= np.linalg.norm(w)
    amj = jnp.asarray(am)

    def smooth(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (amj @ r)

    vgs = jax.jit(jax.value_and_grad(smooth))

    def vg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        f, g = vgs(z)
        return f + sigma * math.sqrt(2.0) * math.sin(1.0e4 * float(w @ np.asarray(z)) + 0.3), g

    return (
        vg,
        jax.jit(lambda z, v: amj @ v),
        smooth,
        am,
        jnp.asarray(target + 3.0 * rng.standard_normal(n)),
    )


def test_a_NOISY_twin_ENDS_at_its_MEASURED_noise_floor_where_the_old_loop_CLAIMS_success() -> None:
    """A noisy twin ends at its measured noise floor where the replaced loop claims convergence.

    **The noise floor, on a twin of known noise** (`_noisy_twin`, σ 0.05). A transient cost carries
    MALI's discrete events, which the gradient does not see; once the model prices a step below that
    noise, accepting or rejecting it is a coin toss. Five clauses:

    1. **The estimator** (`optimize.noise_level`): 64 samples at h 1e-2 around the start, less the
       smooth part's exact change, recover σ within three of its standard errors;
    2. **Red — the replaced rule (`noise=None`)** evaluates trials its model priced below σ (≥ 10 of
       them), collapses its region below 1e-6, and still ends `patience`, converged;
    3. **Green — `noise=σ̂`** ends ``stopped = "noise_floor"``, not converged, at the first trial
       priced below σ̂, without evaluating it; no evaluated trial was priced below σ̂; the smooth
       gap at the stop is below 2σ; and it spends fewer evaluations;
    4. **Bitwise until it fires**: the noise run's every row before its stop is the replaced run's,
       bitwise; and runs in which no trial is priced below σ̂ (this twin and the event twin, each
       capped before that point) equal the default's history, controls and rows;
    5. a non-positive or non-finite noise is refused, and the driver reads it from the probe's file
       (`--noise-floor`), never as a number.
    """
    noisy = _measure_the_noisy_twins_noise()
    # 2 — red
    old = fit_newton_cg(noisy.vg, noisy.hv, noisy.z0, **noisy.kw)
    old_noisy = [r for r in old.inner if r[7] < noisy.sig_hat and math.isfinite(r[8])]
    assert old.stopped == "patience" and old.converged, old.stopped
    assert len(old_noisy) >= 10 and min(r[3] for r in old.inner) < 1.0e-6, len(old_noisy)
    # 3 — green
    new = fit_newton_cg(noisy.vg, noisy.hv, noisy.z0, noise=noisy.sig_hat, **noisy.kw)
    assert new.stopped == "noise_floor" and not new.converged, new.stopped
    last = new.inner[-1]
    assert last[7] < noisy.sig_hat and math.isnan(last[8]) and not last[9], last
    assert all(r[7] >= noisy.sig_hat for r in new.inner[:-1])
    gap = float(noisy.smooth(new.controls))
    assert gap < 2.0 * noisy.sigma and new.n_cost < old.n_cost, (gap, new.n_cost, old.n_cost)
    print(
        f"\n  noisy twin: sigma {noisy.sigma} measured {noisy.sig_hat:.4f}; none: {old.stopped}, "
        f"{len(old_noisy)} trials evaluated below sigma, {old.n_cost} costs; noise: "
        f"{new.stopped} at k {int(last[0])} (predicted {last[7]:.4f}), gap {gap:.4f}, "
        f"{new.n_cost} costs"
    )

    # 4 — bitwise until it fires, and where it never does (a row's last column is its wall)
    def rows(res: FitResult, upto: int | None = None) -> list:
        return [r[:10] for r in res.inner[:upto]]

    assert rows(old, len(new.inner) - 1) == rows(new, -1)
    assert old.history[: len(new.history)] == new.history
    evg, ehv, _, ez0, _ = event_twin()
    for f, h, z, cap in ((noisy.vg, noisy.hv, noisy.z0, 6), (evg, ehv, ez0, 5)):
        a = fit_newton_cg(f, h, z, **{**noisy.kw, "max_iters": cap})
        b = fit_newton_cg(f, h, z, noise=noisy.sig_hat, **{**noisy.kw, "max_iters": cap})
        assert all(r[7] >= noisy.sig_hat for r in a.inner), (
            "the premise: no trial priced below sigma"
        )
        assert a.stopped == b.stopped == "max_iters" and rows(a) == rows(b)
        assert a.history == b.history
        assert np.array_equal(np.asarray(a.controls), np.asarray(b.controls))
    # 5
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="noise"):
            fit_newton_cg(noisy.vg, noisy.hv, noisy.z0, noise=bad, **noisy.kw)
    src = (
        (pathlib.Path(__file__).resolve().parents[2] / "examples" / "run_case.py").read_text()
        + "\n"
        + (
            pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali" / "inversion" / "run.py"
        ).read_text()
        + "\n"
        + (
            pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali" / "runtime" / "run.py"
        ).read_text()
    )
    for needle in ("xcfg.optimizer.noise_floor", "noise=_noise", 'not _nf.get("resolved")'):
        assert needle in src, needle


def _measure_the_noisy_twins_noise() -> types.SimpleNamespace:
    """Build the noisy twin and assert the noise estimator recovers its amplitude.

    Returns:
        ``hv``, ``kw``, ``sig_hat``, ``sigma``, ``smooth``, ``vg``, ``z0``, by name.
    """
    from jaxmali.optimize import noise_level

    sigma = 0.05
    vg, hv, smooth, am, z0 = _noisy_twin(sigma)
    # 1
    rng = np.random.default_rng(7)
    f0, g0 = vg(z0)
    vals, trend = [], []
    for _ in range(64):
        u = rng.standard_normal(16)
        d = 1.0e-2 * u / np.linalg.norm(u)
        vals.append(float(vg(z0 + d)[0]))
        trend.append(float(f0) + float(np.dot(g0, d)) + 0.5 * float(d @ am @ d))
    sig_hat = noise_level(cast("np.ndarray", vals), cast("np.ndarray", trend))
    assert abs(sig_hat / sigma - 1.0) < 3.0 / math.sqrt(2 * 63), sig_hat
    kw = dict(max_iters=60, max_cg=20, radius=1.0, stall_window=5, stall_rel=0.2)
    return types.SimpleNamespace(
        hv=hv, kw=kw, sig_hat=sig_hat, sigma=sigma, smooth=smooth, vg=vg, z0=z0
    )


def test_the_trust_region_loop_STOPS_on_the_studys_own_criterion_and_says_why() -> None:
    """The trust-region loop stops on the study's own criterion and says why.

    **A cap is not a target.** Without a rule that fires on a slowly improving descent (`gtol` 0,
    `ftol` 1e-9, `patience` 10), a fit runs toward its iteration cap. The window rule fires when the
    last `stall_window` improving iterates reduced the best cost by under `stall_rel`. On a
    quadratic whose CG is capped at one iteration per outer step (a slow, always-improving descent),
    a window of 5 at 50 % fires with `stopped == "stall_window"` and `converged`; with the window
    disabled the same loop runs to its cap and says `max_iters`.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.optimize import fit_newton_cg

    n = 30
    a = jnp.asarray(np.geomspace(1.0, 1.0e3, n))

    def cost(z: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(a * z * z)

    vg = jax.value_and_grad(cost)

    def hvp(_z: jax.Array, v: jax.Array) -> jax.Array:
        return a * v

    z0 = jnp.ones(n)
    res = fit_newton_cg(vg, hvp, z0, max_iters=200, max_cg=1, stall_window=5, stall_rel=0.5)
    assert res.converged and res.stopped == "stall_window", (res.stopped, res.n_iters)
    assert res.n_iters < 200
    ref = fit_newton_cg(vg, hvp, z0, max_iters=40, max_cg=1, stall_window=0)
    assert ref.stopped == "max_iters" and not ref.converged, ref.stopped
    # And the budget stop: `cost_target` ends the loop at the first accepted iterate at or below it,
    # says so, and does not call it convergence; the unnamed default is the same loop bitwise (it
    # names no target), and a start already below the target spends nothing
    js = [j for _, j in ref.history]
    target = 0.5 * (js[3] + js[4])  # between the 3rd and 4th accepted iterates
    hit = fit_newton_cg(vg, hvp, z0, max_iters=40, max_cg=1, stall_window=0, cost_target=target)
    assert hit.stopped == "cost_target" and not hit.converged, hit.stopped
    assert hit.cost <= target < js[3] and [j for _, j in hit.history] == js[:5], hit.history
    none = fit_newton_cg(vg, hvp, z0, max_iters=40, max_cg=1, stall_window=0, cost_target=None)
    assert np.array_equal(np.asarray(none.controls), np.asarray(ref.controls))
    at0 = fit_newton_cg(vg, hvp, z0, max_iters=40, max_cg=1, cost_target=float(cost(z0)) + 1.0)
    assert at0.stopped == "cost_target" and at0.n_hvp == 0 and at0.n_iters == 0


def _timestep_twin(
    *,
    n0: int,
    capacity: int = 64,
    grad_moves: bool = False,
    short: bool = False,
) -> tuple[Callable, Callable, Callable, dict]:
    """The time-step retry's analytic fixture: a quadratic whose cost carries its time step.

    The cost is ``J_n(z) = ½zᵀHz − bᵀz + 1/n`` (another step is another objective), with a CFL
    record per walk over a window of length ``T = 10``: a walk at ``n`` steps outruns its step where
    ``max|z|·T/n > 1``, and its record asks for ``ceil(max|z|·T)`` steps.
    ``cost(z)`` is the trial walk: refused with `TimeStepRefused` (after shortening the step to
    the record's, at least one more) under ``rule="retry"``, ``+inf`` under ``"ratchet"`` (the
    replaced path: ρ = −inf). ``n`` and the refusals are the caller's state, returned.
    ``grad_moves``: the step enters the gradient too,
    ``J_n(z) = ½zᵀHz − (1 + 1/n)·bᵀz``, so a prediction made with the old step's gradient is
    detectably not the new one's; ``state["events"]`` logs every walk, product and trial in order.
    ``short``: a refused walk's record asks for half the steps it needs (a walk stopped at its first
    violation sees only that step), so the step it asks for need not fix it. Every refusal carries
    ``restore``, the step put back where the refused walk found it.

    Args:
        n0: The starting step count.
        capacity: The compiled step count; a refusal past it is a failed trial.
        grad_moves: Whether the step enters the gradient too.
        short: Whether a refused walk's record asks for half the steps it needs.

    Returns:
        ``(vg, hv, cost, state)``: the value and gradient, the Newton product, the trial cost by
        rule, and the twin's state.
    """
    h, b = conditioned_quadratic(n=10, cond=30.0, seed=4)
    state: dict[str, Any] = {"n": int(n0), "refusals": 0, "walks_at": [], "events": []}

    def J(z: jax.Array) -> jax.Array:
        if grad_moves:
            return 0.5 * jnp.dot(z, h @ z) - (1.0 + 1.0 / state["n"]) * jnp.dot(b, z)
        return 0.5 * jnp.dot(z, h @ z) - jnp.dot(b, z) + 1.0 / state["n"]

    def grad(z: jax.Array) -> jax.Array:
        return h @ z - ((1.0 + 1.0 / state["n"]) * b if grad_moves else b)

    def record(z: jax.Array) -> int:
        return math.ceil(float(jnp.max(jnp.abs(z))) * 10.0 - 1e-12)

    def vg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        state["walks_at"].append(state["n"])
        state["events"].append(("vg", state["n"], np.asarray(z)))
        return J(z), grad(z)

    def hv(_z: jax.Array, v: jax.Array) -> jax.Array:
        state["events"].append(("hv", state["n"], None))
        return h @ v

    state["grad"] = grad

    cost = _trial_cost_factory(J, capacity, record, short, state)

    return vg, hv, cost, state


def _trial_cost_factory(
    J: Callable[[jax.Array], jax.Array],
    capacity: int,
    record: Callable[[jax.Array], int],
    short: bool,
    state: dict,
) -> Callable[[str], Callable[[jax.Array], float]]:
    """Build the twin's trial cost for a rule, refusing a walk that outruns its step.

    Args:
        J: The cost at the current step.
        capacity: The compiled step count.
        record: The steps a walk at a control asks for.
        short: Whether a refused walk's record asks for half its steps.
        state: The twin's state, its step, refusals and events.

    Returns:
        The trial cost under a rule, ``retry`` or ``ratchet``.
    """
    from jaxmali.optimize import TimeStepRefused

    def cost(rule: str) -> Callable[[jax.Array], float]:
        def _cost(z: jax.Array) -> float:
            state["events"].append(("cost", state["n"], np.asarray(z)))
            if record(z) > state["n"]:
                state["refusals"] += 1
                if rule == "ratchet":
                    return float("inf")
                need = math.ceil(record(z) / 2) if short else record(z)
                n_new = max(need, state["n"] + 1)
                if n_new > capacity:
                    raise TimeStepRefused("past the capacity", capacity=True)
                n_old, state["n"] = state["n"], n_new

                def _restore(n: int = n_old) -> None:
                    state["events"].append(("restore", n, None))
                    state["n"] = n

                raise TimeStepRefused(f"n -> {n_new}", restore=_restore)
            return float(J(z))

        return _cost

    return cost


def test_a_TIME_STEP_refusal_KEEPS_the_radius_re_evaluates_the_base_RESTARTS_the_stops() -> None:
    """A time-step refusal keeps the radius, re-evaluates the base and restarts the stop rules.

    A CFL fail on a fixed-dt trial is a failed step that repeats at a shorter time step, not at a
    smaller radius. `optimize.TimeStepRefused` from the trial cost: the loop keeps the region,
    re-evaluates the base at the caller's new step (base and trial share it, so ρ compares one
    objective), restarts the stop rules there and re-solves.

    1. **Reduction**: where nothing is refused the loop is the one without the hook, bitwise —
       history, controls and every inner row, with ``objective_epoch`` given;
    2. **Green**: the first trial outruns its step; the next step runs at the same radius, one more
       gradient is taken (the base at the new step), the refused row reads ρ NaN, and the loop
       converges at the shorter step;
    3. **Red, the replaced path** (``+inf``: ρ = −inf): the region is quartered;
    4. the step the record asks for past the compiled capacity is a failed trial, never a stop: ρ =
       −inf, the region quartered, the step unmoved, and the loop goes on.
    """
    kw: _FitStops = dict(
        max_iters=30, max_cg=20, radius=4.0, stall_window=0, patience=10, ftol=1e-12
    )
    z0 = jnp.zeros(10)
    # 1
    vg, hv, cost, st = _timestep_twin(n0=10_000)
    a = fit_newton_cg(vg, hv, z0, cost_fn=cost("retry"), **kw)
    vg2, hv2, cost2, st2 = _timestep_twin(n0=10_000)
    b = fit_newton_cg(vg2, hv2, z0, cost_fn=cost2("retry"), objective_epoch=lambda: st2["n"], **kw)
    assert st["refusals"] == st2["refusals"] == 0
    assert a.history == b.history and np.array_equal(np.asarray(a.controls), np.asarray(b.controls))
    # every inner column but the last, the inner solve's wall (`NEWTON_CG_INNER_COLUMNS`)
    # (the predicted-floor row's rho is NaN in both)
    assert np.array_equal(
        np.array([r[:10] for r in a.inner]), np.array([r[:10] for r in b.inner]), equal_nan=True
    )
    assert a.stopped == b.stopped
    # 2: green (the refused trial is walked again at the shorter step and the base re-walked once
    # there, in the same iteration: no refused row, no re-solve)
    _assert_the_retry_the_ratchet_and_the_capacity(kw, z0)


def _assert_the_retry_the_ratchet_and_the_capacity(kw: "_FitStops", z0: jax.Array) -> None:
    """Assert the retry keeps the region, the ratchet quarters it, the capacity fails a trial.

    Args:
        kw: The loop's options.
        z0: The start.
    """
    vg, hv, cost, st = _timestep_twin(n0=1)
    retry = fit_newton_cg(vg, hv, z0, cost_fn=cost("retry"), objective_epoch=lambda: st["n"], **kw)
    assert st["refusals"] >= 1, "the fixture's first trial must outrun its step"
    # (the last row is the predicted-floor termination's, whose rho is NaN by construction)
    assert not any(math.isnan(r[8]) for r in retry.inner[:-1]), "a refusal left its own row"
    assert max(st["walks_at"]) > 1, "the base was not re-walked at the new step"
    assert retry.converged and st["n"] > 1, (retry.stopped, st["n"])
    # 3 — red: the ratchet quarters the region at the same trial
    vg, hv, cost, st_ratchet = _timestep_twin(n0=1)
    ratchet = fit_newton_cg(vg, hv, z0, cost_fn=cost("ratchet"), **kw)
    rej = next(i for i, r in enumerate(ratchet.inner) if not r[9])
    assert ratchet.inner[rej][8] == -math.inf
    assert ratchet.inner[rej + 1][3] == 0.25 * ratchet.inner[rej][3], "the ratchet kept the region"
    # ...and the region it shrinks into: the retry never leaves the radius, the ratchet runs to
    # its cap below a sixteenth of it (16 refusals against 2, at T = 10)
    assert {r[3] for r in retry.inner} == {kw["radius"]}, sorted({r[3] for r in retry.inner})
    assert min(r[3] for r in ratchet.inner) < kw["radius"] / 16 and not ratchet.converged, (
        ratchet.stopped
    )
    assert st_ratchet["refusals"] > st["refusals"], (st_ratchet["refusals"], st["refusals"])
    # 4 — the capacity: a failed trial, never a stop
    vg, hv, cost, st = _timestep_twin(n0=1, capacity=1)
    cap = fit_newton_cg(vg, hv, z0, cost_fn=cost("retry"), objective_epoch=lambda: st["n"], **kw)
    assert st["refusals"] >= 1 and cap.stopped != "step_capacity", cap.stopped
    fail = next(i for i, r in enumerate(cap.inner) if r[8] == -math.inf)
    assert cap.inner[fail + 1][3] == 0.25 * cap.inner[fail][3], "the failed trial kept the region"
    assert st["n"] == 1, "the step moved past the capacity"


def _optimize_at(sha: str) -> types.ModuleType:
    """Load `jaxmali.optimize` at a commit, as banked, beside the live one.

    For a negative control that is the replaced loop itself.

    Args:
        sha: The commit.

    Returns:
        The module.
    """
    import importlib.util
    import sys
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = (
        root / "tests/baselines/banked/pre_fix" / sha / "src/jaxmali/optimize.py.txt"
    ).read_text()
    path = Path(tempfile.mkdtemp()) / f"_optimize_{sha}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(f"_optimize_{sha}", path)
    mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    sys.modules[cast("ModuleSpec", spec).name] = mod
    cast("Loader", cast("ModuleSpec", spec).loader).exec_module(mod)
    return mod


def test_a_refusal_a_FINER_step_cannot_fix_is_a_FAILED_trial_never_a_SERIES_nor_a_STOP() -> None:
    """A refusal a finer step does not fix is a failed trial, never a series and never a stop.

    The fixed-dt CFL retry cannot loop or stop the inversion. A refused trial is walked once more,
    at the step its own record asks for; refused again there, it is a failed trial — ρ = −inf, the
    region quartered, the step put back where the base was walked (the refusal's ``restore``), so no
    base walk follows — and the loop goes on. The twin's record asks for half the steps it needs
    (``short``: a walk stopped at its first violation sees only that step), so the step it asks for
    does not always fix it.

    1. no trial is walked more than twice at one control before it is judged, and every failed trial
       is followed by the step's restore and no base walk;
    2. the failed trial's row reads ρ = −inf and the next region is a quarter of it;
    3. the loop does not stop on a refusal, and converges.

    Negative control: the pre-fix loop, read from git (`_optimize_at`), on the same twin, walks one
    control three times or more: the series this row refuses.
    """
    from jaxmali.optimize import TimeStepRefused

    kw: _FitStops = dict(
        max_iters=60, max_cg=20, radius=4.0, stall_window=0, patience=20, ftol=1e-12
    )
    z0 = jnp.zeros(10)

    def walks_per_trial(events: list) -> list[int]:
        runs, last, n = [], None, 0
        for e in events:
            if e[0] == "cost" and last is not None and np.array_equal(e[2], last):
                n += 1
                continue
            if n:
                runs.append(n)
            last, n = (e[2], 1) if e[0] == "cost" else (None, 0)
        return runs + ([n] if n else [])

    vg, hv, cost, st = _timestep_twin(n0=1, short=True)
    res = fit_newton_cg(vg, hv, z0, cost_fn=cost("retry"), objective_epoch=lambda: st["n"], **kw)
    ev = st["events"]
    runs = walks_per_trial(ev)
    assert st["refusals"] >= 2 and max(runs) == 2, (st["refusals"], runs)
    restores = [i for i, e in enumerate(ev) if e[0] == "restore"]
    assert restores, "no refusal the finer step did not fix: the twin is not exercising item 1"
    for i in restores:
        assert ev[i - 1][0] == "cost" and ev[i - 2][0] == "cost", [e[:2] for e in ev[i - 2 : i + 1]]
        assert i + 1 == len(ev) or ev[i + 1][0] != "vg", "a base walk followed the restore"
    fails = [i for i, r in enumerate(res.inner) if r[8] == -math.inf]
    assert len(fails) == len(restores), (len(fails), len(restores))
    for i in fails:
        if i + 1 < len(res.inner):
            assert res.inner[i + 1][3] == 0.25 * res.inner[i][3], "a failed trial kept the region"
    assert res.converged and res.stopped != "step_capacity", res.stopped
    # Nc: the replaced loop walks one control again at every shorter step
    old = _optimize_at("82826f0")
    vg, hv, _cost, st2 = _timestep_twin(n0=1, short=True)

    def cost_old(z: jax.Array, _c: Callable = _cost("retry")) -> float:
        try:
            return _c(z)
        except TimeStepRefused as exc:  # the live type, re-raised as the old module's own
            raise old.TimeStepRefused(str(exc), capacity=exc.capacity) from None

    old.fit_newton_cg(vg, hv, z0, cost_fn=cost_old, objective_epoch=lambda: st2["n"], **kw)
    assert max(walks_per_trial(st2["events"])) >= 3, walks_per_trial(st2["events"])


def test_a_TIME_STEP_refusal_walks_the_TRIAL_again_then_the_BASE_ONCE_and_forms_NO_product() -> (
    None
):
    """A time-step refusal walks the trial again, then the base once, and forms no product.

    The retry's cost: a trial whose walk outran its step is walked again at the shorter step at once
    — the same control, no product, no gradient first — and once it fits, the base is re-walked once
    at that step; the predicted reduction there is the re-walk's gradient with the curvature the CG
    already formed, ``−(g′·p + ½p·Hp)``. The fixture's gradient moves with the step
    (``grad_moves``), so the old step's prediction is detectably not the new one's. Negative
    control: the replaced order (the base first, then a CG re-solve, with products, before any
    trial) fails the event clause (on the tree that carries that order).
    """
    kw = dict(max_iters=30, max_cg=20, radius=4.0, stall_window=0, patience=10, ftol=1e-12)
    vg, hv, cost, st = _timestep_twin(n0=1, grad_moves=True)
    res = fit_newton_cg(
        vg,
        hv,
        jnp.zeros(10),
        cost_fn=cost("retry"),
        objective_epoch=lambda: st["n"],
        **cast("dict[str, Any]", kw),
    )
    assert st["refusals"] >= 1 and res.converged, (st["refusals"], res.stopped)
    want = _assert_the_retry_order_and_predict(st)
    rows = [r for r in res.inner if np.isfinite(r[8])]
    assert any(abs(r[7] - want) <= 1e-9 * abs(want) for r in rows), (want, [r[7] for r in rows])


def _assert_the_retry_order_and_predict(st: dict) -> float:
    """Assert the retry's event order and give the predicted reduction at the new step.

    Args:
        st: The twin's state, its events logged.

    Returns:
        The predicted reduction at the new step, ``−(g′·p + ½p·Hp)``.
    """
    ev = st["events"]
    i = next(
        j for j, e in enumerate(ev) if e[0] == "cost" and j + 1 < len(ev) and ev[j + 1][1] > e[1]
    )
    # the refused trial is walked again, at the shorter step, at the same control — first
    assert ev[i + 1][0] == "cost" and np.array_equal(ev[i + 1][2], ev[i][2]), ev[i + 1][:2]
    # every attempt until it fits, then one base walk, and no product in between
    j = i + 1
    while ev[j][0] == "cost" and j + 1 < len(ev) and ev[j + 1][0] == "cost":
        j += 1
    base = ev[j + 1]
    assert base[0] == "vg" and not np.array_equal(base[2], ev[i][2]), base[:2]
    assert all(e[0] != "hv" for e in ev[i : j + 2]), [e[:2] for e in ev[i : j + 2]]
    # ...and nothing more at the base before the trial is judged: the next event is the accepted
    # trial's own evaluation, or a product of the next solve
    nxt = ev[j + 2]
    assert nxt[0] in ("vg", "hv") and (nxt[0] == "hv" or np.array_equal(nxt[2], ev[i][2])), nxt[:2]
    # the prediction: the new gradient and the CG's own curvature
    z_b, p_ = base[2], ev[i][2] - base[2]
    h = np.asarray(st["grad"](jnp.asarray(z_b + p_))) - np.asarray(st["grad"](jnp.asarray(z_b)))
    want = -(
        float(np.dot(np.asarray(st["grad"](jnp.asarray(z_b))), p_)) + 0.5 * float(np.dot(p_, h))
    )
    return want


def test_an_EPOCH_MOVE_at_an_accepted_point_RESTARTS_the_stop_rules_at_the_new_step() -> None:
    """An epoch move at an accepted point restarts the stop rules at the new step.

    Where the caller lengthens the step at an accepted point the objective moves, and the stop rules
    (best, the improving history, the stalled count) compare costs of one objective — so they
    restart at the accepted cost (``objective_epoch``). Negative control: the same run without the
    epoch keeps the history across the move.
    """
    h, b = conditioned_quadratic(n=8, cond=10.0, seed=6)
    state = {"n": 4, "grads": 0}

    def J(z: jax.Array) -> jax.Array:
        return 0.5 * jnp.dot(z, h @ z) - jnp.dot(b, z) + 1.0 / state["n"]

    def vg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        state["grads"] += 1
        if state["grads"] == 3:
            state["n"] = 2  # the caller lengthens the step at the second accepted point
        return J(z), h @ z - b

    seen = []
    # the trials evaluate the cost alone, so `vg` is called at the start and the accepted points
    # only
    kw: _FitCostedStops = dict(
        max_iters=6, max_cg=20, radius=10.0, stall_window=0, ftol=1e-12, cost_fn=lambda z: J(z)
    )
    fit_newton_cg(
        vg,
        lambda _z, v: h @ v,
        jnp.zeros(8),
        objective_epoch=lambda: state["n"],
        on_step=lambda s_: seen.append(s_),
        **kw,
    )
    moved = next(i for i, s_ in enumerate(seen) if s_["accepted"] and len(s_["improving"]) == 1)
    assert moved >= 1 and seen[moved]["best"] == seen[moved]["improving"][0]
    state.update(n=4, grads=0)
    seen.clear()
    fit_newton_cg(vg, lambda _z, v: h @ v, jnp.zeros(8), on_step=lambda s_: seen.append(s_), **kw)
    assert all(len(s_["improving"]) > 1 for s_ in seen), "NC: without the epoch nothing restarts"


def test_a_run_STOPPED_inside_an_outer_step_finds_every_completed_products_rows_on_disk(
    tmp_path: pathlib.Path,
) -> None:
    """A run stopped inside an outer step finds every completed product's rows on disk.

    The per-row record. With ``inner``, ``inner_trace`` and ``inner_gram`` reaching the run's bank
    only at the loop's end, and the product log only at a point, a run stopped inside an outer step
    loses every product of the step. `fit_newton_cg(on_record=)` hands each row over as it is formed
    and the driver appends it to ``<tag>_cg_record.jsonl`` (`cg_record_append`, the driver's own
    writer and reader, run here as the driver runs them).

    On a 40-dim quadratic (products per outer step 20 / 7 / 20 / 14 / 20 / 2):

    1. The hook moves nothing: the run with the record is the run without it, array for array.
    2. The record is the bank: every ``inner`` / ``inner_trace`` / ``inner_gram`` row the
       `FitResult` carries, in order, and one product row per product.
    3. A stop after product 30 (inside step 3) leaves on disk every completed product's rows: 30
       product rows, steps 1-2's two inner rows and Gram matrices, and 33 trace rows (steps 1-2's
       29, step 3's start and its three products): the uninterrupted run's, exactly.

    The control is the run with no hook: it leaves nothing. A tree without ``on_record`` is red
    here.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.optimize import cg_record_append, read_cg_record

    h, b = conditioned_quadratic(n=40, cond=1.0e4)

    def vg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        return 0.5 * z @ h @ z - b @ z, h @ z - b

    class _Stopped(Exception):
        pass

    def run(path: str | None, stop_at: int | None = None) -> FitResult:
        made = [0]

        def hvp(z: jax.Array, v: jax.Array) -> jax.Array:
            if made[0] == stop_at:
                raise _Stopped
            out = h @ v
            made[0] += 1
            if path is not None:
                cg_record_append(path, "product_log", cast("list[Any]", {"product": made[0]}))
            return out

        return fit_newton_cg(
            vg,
            hvp,
            jnp.zeros(40),
            max_iters=6,
            max_cg=20,
            cg_record=True,
            on_record=None
            if path is None
            else (lambda kind, row: cg_record_append(path, kind, row)),
        )

    ref = run(None)
    full = str(tmp_path / "full.jsonl")
    res = run(full)
    # 1
    np.testing.assert_array_equal(np.asarray(res.controls), np.asarray(ref.controls))
    # `inner`'s last column is the solve's wall (`inner_wall_s`), a draw between any two runs
    np.testing.assert_array_equal(np.asarray(res.inner)[:, :-1], np.asarray(ref.inner)[:, :-1])
    np.testing.assert_array_equal(np.asarray(res.inner_trace), np.asarray(ref.inner_trace))
    for a, c in zip(res.inner_gram, ref.inner_gram, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(c))
    steps = [int(r[1]) for r in ref.inner]
    assert steps == [20, 7, 20, 14, 20, 2], steps
    # 2
    rec = read_cg_record(full)
    assert len(rec["product_log"]) == ref.n_hvp == sum(steps)
    np.testing.assert_array_equal(np.asarray(rec["inner"], float), np.asarray(res.inner))
    np.testing.assert_array_equal(
        np.asarray(rec["inner_trace"], float), np.asarray(ref.inner_trace)
    )
    assert len(rec["inner_gram"]) == len(ref.inner_gram) == 6
    for a, c in zip(rec["inner_gram"], ref.inner_gram, strict=True):
        np.testing.assert_array_equal(np.asarray(a, float), np.asarray(c))
    # 3
    cut = str(tmp_path / "cut.jsonl")
    with pytest.raises(_Stopped):
        run(cut, stop_at=30)
    rec = read_cg_record(cut)
    assert [r["product"] for r in rec["product_log"]] == list(range(1, 31))
    np.testing.assert_array_equal(
        np.asarray(rec["inner"], float)[:, :-1], np.asarray(ref.inner[:2])[:, :-1]
    )
    assert len(rec["inner_trace"]) == (20 + 1) + (7 + 1) + (1 + 3) == 33
    np.testing.assert_array_equal(
        np.asarray(rec["inner_trace"], float), np.asarray(ref.inner_trace[:33])
    )
    assert len(rec["inner_gram"]) == 2
    # the control: no hook, no record
    with pytest.raises(_Stopped):
        run(None, stop_at=30)
    assert sorted(os.listdir(tmp_path)) == ["cut.jsonl", "full.jsonl"]
