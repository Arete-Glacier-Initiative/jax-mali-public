"""The fixed-dt step policy and the walk protocol.

The inversion's own discretisation of its objective.

**Why it is the inversion layer's.** Under `--dt-control fixed` the optimizer's step ``n`` (steps
per forcing interval) decides which model each ratio ``ρ`` compares (base and trial must share ``n``
for ρ to compare one objective), so the step policy is part of the objective, and the objective is
`inversion/`'s. A policy held in driver-local state serves one caller only. The model states the
step it is asked for and refuses one over its CFL bound (`model.cfl_gate`, ``dt_fixed`` /
``dt_cfl`` / ``cfl_record``); this module chooses ``n`` and reads the model's own record
(`Trajectory.cfl_bound`) to do it. The driver keeps the flags, the construction and the reporting.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
    Nocedal, J. and Wright, S. J. (2006). Numerical Optimization, 2nd edition. Springer, New
        York.
"""

import json
import math
import os
import time
import types
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np
from netCDF4 import Dataset

from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
from jaxmali.inversion.observations import epoch_support, window_mean, with_support
from jaxmali.optimize import cg_record_append, waypoint_bank_entries
from jaxmali.runtime.records import operator_logs, solve_counts

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState
    from jaxmali.inversion.problem import SurfaceVelocityProblem
    from jaxmali.inversion.study import TrustRegionConfig
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Model, Trajectory
    from jaxmali.solver.fo.head import FOBackend, FOSolver

#: How the fixed-dt optimizer's step moves (`--dt-step-rule`). ``retry`` (the default): a trial
#: whose walk outran its step is a failed step, repeated at the walk's own record (`dt_retry_n`)
#: with the region kept (`optimize.TimeStepRefused`), the only terminal case the record past the
#: compiled capacity; at an accepted point the step lengthens by at most 2x where the accepted
#: walk's record allows it (`dt_lengthen_n`): a trial of the step, kept only where the longer walk's
#: own record still allows it, the walk in hand serving otherwise and a failed lengthen setting a
#: floor the step never lengthens below again. ``ratchet`` (the replaced default): n_next = max(n,
#: the record's) at an accepted point, a refused trial +inf (the region shrinks), a refused base
#: walk stops the run. ``hold`` (also `--dt-hold`): n0 for the whole run, MALI's fixed-dt mode.
DT_STEP_RULES = ("retry", "ratchet", "hold")

#: The walk's opening step (`--dt-opening`). ``hold`` (the default): the opening is the held step
#: like every other. ``mali``: the opening is MALI's adaptive step at the run's start
#: (`initial_n`'s), held for the run beside ``n`` (`FixedStep.opening_s`, `model.held_step_s`), the
#: opening interval closed by its remainder step; the held count is unchanged.
DT_OPENINGS = ("hold", "mali")


def held_opening_s(spelling: str) -> "float | None":
    """A walk's opening held at the value a source leg banked.

    A walk's opening held at the value a source leg banked (`<tag>_dt_control.json`'s
    ``opening_s``), spelled ``mali:<seconds>``, so a run at a leg's accepted point steps as the
    point's walk did. ``mali`` re-derives the opening at the run's own start (`initial_n` at z0; one
    startup solve), which at a leg's point k >= 1 is not the leg's schedule. Both entries hold it:
    the inversion entry for an ``--iters 0`` walk at a leg's point, and the plain forward for a
    forward from one. None for ``hold`` and ``mali``; any other spelling, or a value that is not a
    positive whole second (`FixedStep` rounds the opening to one), is refused. The run's entry
    (`runtime/run.py`) checks the spelling before the inversion branches.

    Args:
        spelling: The ``--dt-opening`` spelling.

    Returns:
        The held opening [s], or None for a spelling in ``DT_OPENINGS``.

    Raises:
        SystemExit: If the spelling is neither in ``DT_OPENINGS`` nor ``mali:<whole seconds>``.
    """
    if spelling in DT_OPENINGS:
        return None
    head, _, val = str(spelling).partition(":")
    try:
        s = float(val)
    except ValueError:
        s = float("nan")
    if head != "mali" or not math.isfinite(s) or s <= 0.0 or s != round(s):
        raise SystemExit(
            f"--dt-opening must be one of {DT_OPENINGS} or mali:<whole seconds>, got {spelling!r}"
        )
    return s


def walk_opening(
    spelling: str, derive: Callable[[], float], say: Callable[..., Any]
) -> "float | None":
    """The fixed-dt walk's opening step [s] at the inversion entry, from ``--dt-opening``.

    ``hold`` has none (None); ``mali:<seconds>`` holds the opening a source leg banked
    (`held_opening_s`); ``mali`` takes MALI's adaptive step at this run's start, ``derive()`` (the
    caller's startup solve, `initial_n`'s second value), called for ``mali`` alone. Each held
    opening is printed.

    Args:
        spelling: The ``--dt-opening`` spelling.
        derive: MALI's adaptive step at this run's start [s], called for ``mali``.
        say: The run's log.

    Returns:
        The opening step [s], or None for ``hold``.
    """
    banked = held_opening_s(spelling)
    if banked is not None:
        say(
            f"  dt-control: the OPENING held at the source leg's banked value, "
            f"{banked / 86400:.3f} d (--dt-opening {spelling})",
            flush=True,
        )
        return banked
    if spelling != "mali":
        return None
    opening = derive()
    say(
        f"  dt-control: the OPENING held at MALI's adaptive step at the start, "
        f"{opening / 86400:.3f} d (--dt-opening mali)",
        flush=True,
    )
    return opening


def dt_retry_n(n: int, n_record: int, capacity: int) -> "int | None":
    """The steps per interval a walk refused by its own CFL record repeats at.

    The record's, at least one more step; None past the compiled ``capacity`` (the one terminal
    case).

    Args:
        n: The steps per forcing interval.
        n_record: The steps per interval the walk's CFL record implies.
        capacity: The slots per forcing interval the walk's executable is compiled for.

    Returns:
        The steps per interval to repeat at, or None past ``capacity``.
    """
    n_new = max(int(n_record), int(n) + 1)
    return None if n_new > int(capacity) else n_new


def dt_lengthen_n(n: int, n_record: int, floor: int) -> "int | None":
    """The steps per interval an accepted point tries.

    The step lengthened by at most 2x (half the steps, rounded up), where the accepted walk's record
    allows the tried step (its ``n_record`` no more than it), never below the ``floor`` a failed
    lengthen set; None when no lengthen is due.

    Args:
        n: The steps per forcing interval.
        n_record: The steps per interval the walk's CFL record implies.
        floor: The fewest steps per interval a failed lengthen left.

    Returns:
        The steps per interval to try, or None.
    """
    n_try = max(-(-int(n) // 2), int(floor))
    return n_try if (n_try < int(n) and int(n_record) <= n_try) else None


def initial_n(
    model: "Model", z0: "jax.Array", controls_of: Callable[[Any], Any]
) -> "tuple[int, float]":
    """The first iterate's step.

    The step MALI's adaptive rule takes at the start state — the startup solve at ``z0`` (one solve,
    `Model.run` at zero intervals) — as ``n`` steps per forcing interval; returns
    ``(n, the adaptive step [s])``. ``controls_of`` maps the control vector to `Controls` (the
    caller's parameterisation).

    Args:
        model: The composed model.
        z0: The first iterate's control.
        controls_of: The map from the control to the model's ``Controls``.

    Returns:
        The steps per forcing interval, and MALI's adaptive step [s].
    """
    st0 = jax.jit(lambda zz: model.run(controls=controls_of(zz), n_intervals=0).state)(
        jax.block_until_ready(jnp.asarray(z0))
    )
    cfl0 = float(model.adaptive_step_s(jax.block_until_ready(st0)))
    n0 = math.ceil(float(model.config.adaptive_force_interval) * _SPY / cfl0 - 1e-9)
    return n0, cfl0


class FixedStep:
    """The fixed-dt optimizer's step and its RECORD.

    MALI's own fixed-dt mode, the step set from each walk's CFL record. The step is
    ``ceil(interval / n)`` whole seconds, so ``n`` steps close every forcing interval with no
    remainder step; it is a traced argument of the one walk executable, so a change of ``n``
    compiles nothing. Held for an outer iterate (the base, its trials and its Gauss–Newton products
    share it); at an accepted point ``n`` becomes
    ``ceil(interval / the accepted walk's smallest adaptive step)`` (MALI's own proposal at every
    step's velocity, ``min(CFL fraction x 0.5 dc/|u|, config_max_adaptive_timestep)``), and a change
    re-walks the accepted point once at the new step before its gradient. Every walk's reading (its
    steps, the count MALI's proposal implies along it, the smallest proposal) and every change (an
    extra base walk) go to ``<tag>_dt_control.json``.

    ``hold`` (`--dt-hold`): ``n`` is fixed for the whole run (MALI's fixed-dt mode, ``config_dt``
    held, its CFL abort below the guard), so every outer iterate optimizes one model; the record's
    ``n_record`` is still read and banked.

    ``cfl`` (`--dt-cfl`): ``abort`` (the default) refuses a walk with a step over its own raw bound,
    as MALI's fixed-dt mode aborts; ``record`` banks and prints the overs and refuses nothing: a
    held step has no means of shortening, so the CFL bound is not a rule it can keep, and a walk it
    makes unstable fails as a forward instead.

    ``opening_s`` (`--dt-opening mali`): the walk's OPENING step, held for the run beside ``n``:
    MALI's adaptive step at the run's start (`initial_n`), so the first step is MALI's own first
    step and the held count is unchanged. Under a held uniform step the opening can be the walk's
    one step over its bound, and the start-up transient's overshoot there can seed a run-away. None
    is the uniform walk.

    ``rule`` (`DT_STEP_RULES`): ``retry`` repeats a refused trial at the walk's record with the
    region kept and lengthens the step at accepted points by a trial; ``ratchet`` and ``hold`` are
    `DT_STEP_RULES`' others. ``floor`` is the fewest steps per interval a failed lengthen left
    (carried across legs). The walk's record is checked in its PROGRAM, before its backward
    (`check_record`).
    """

    def __init__(
        self,
        n0: int,
        hold: bool = False,
        cfl: str = "abort",
        rule: str = "ratchet",
        floor: int = 1,
        opening_s: "float | None" = None,
        *,
        config: "Config",
        capacity: int,
        n_intervals: int,
        say: Callable[..., None] = print,
        write: "Callable[[dict], None] | None" = None,
    ) -> None:
        # the caller's construction: the case's Config, the compiled step capacity, the run's
        # forcing intervals, its printer and where its record goes
        """Hold the step policy and the run's first ``n``.

        Args:
            n0: The first iterate's steps per forcing interval.
            hold: Whether ``n`` is held for the whole run (``--dt-hold``).
            cfl: The CFL rule: ``'abort'`` or ``'record'`` (``--dt-cfl``).
            rule: How the step moves: one of ``DT_STEP_RULES``.
            floor: The fewest steps per interval a failed lengthen left.
            opening_s: The walk's opening step [s], or None for the uniform walk.
            config: The case's configuration.
            capacity: The slots per forcing interval the walk's executable is compiled for.
            n_intervals: The walk's forcing intervals.
            say: The run's log.
            write: The writer of the step's record, or None.
        """
        self._cfg = config
        self.capacity = capacity
        self.n_intervals = n_intervals
        self.say = say
        self.write = write
        self.interval_s = float(cast("float", config.adaptive_force_interval)) * _SPY
        self.n = int(n0)
        self.rule = "hold" if hold else rule
        self.hold = self.rule == "hold"
        self.cfl = cfl
        self.floor = int(floor)
        # the walk's opening step [s], held for the run beside n (`model.held_step_s`); None is the
        # uniform walk, every step the held one
        self.opening_s = None if opening_s is None else float(round(float(opening_s)))
        self.last_check: "dict | None" = None
        self.events: list = []
        self.walks: list = []

    @property
    def dt_s(self) -> float:
        """The step [s]: ``ceil(interval / n)`` whole seconds."""
        return float(math.ceil(self.interval_s / self.n))

    def dt_arg(self) -> jax.Array:
        """The step as the walk's traced argument, the opening first where one is held.

        Returns:
            The step [s], or the opening and the step [s].
        """
        if self.opening_s is None:
            return jnp.asarray(self.dt_s, dtype=jnp.float64)
        return jnp.asarray([min(self.opening_s, self.dt_s), self.dt_s], dtype=jnp.float64)

    def slots_needed(self, n: int) -> int:
        """The slots ``n`` steps per interval need.

        ``n``, and one more where the held opening is shorter than the step (the opening interval's
        remainder step).

        Args:
            n: The steps per forcing interval.

        Returns:
            The slots.
        """
        dt = float(math.ceil(self.interval_s / int(n)))
        if self.opening_s is None or self.opening_s >= dt:
            return int(n)
        return max(int(n), 1 + math.ceil((self.interval_s - self.opening_s) / dt - 1e-9))

    def _n_for(self, step_s: float) -> int:
        return max(1, math.ceil(self.interval_s / float(step_s) - 1e-9))

    def set_n(self, n: int, why: str) -> bool:
        """Set ``n``, recording the change and its reason.

        Args:
            n: The new steps per forcing interval.
            why: The change's reason.

        Returns:
            Whether ``n`` changed.

        Raises:
            SystemExit: If ``n`` needs more slots than ``capacity``.
        """
        n = int(n)
        if self.slots_needed(n) > int(self.capacity):
            raise SystemExit(
                f"--dt-control fixed: {why} asks for {n} steps per interval and the "
                f"compiled capacity is {int(self.capacity)} (--step-capacity)"
            )
        if n == self.n:
            return False
        self.events.append({"why": why, "n_from": self.n, "n_to": n})
        self.say(
            f"  dt-control {why}: {self.n} -> {n} steps per interval (dt "
            f"{self.interval_s / self.n / 86400:.3f} -> "
            f"{self.interval_s / n / 86400:.3f} d), one extra base walk",
            flush=True,
        )
        self.n = n
        self._write()
        return True

    def check_record(self, dts: "ArrayLike", live: "ArrayLike", bound: "ArrayLike") -> np.float64:
        """The walk's CFL record read in its PROGRAM.

        The hook the model's traced gate calls with the walk's own record (`model.cfl_gate`,
        `cfl_record`), before the backward: MALI's fixed-dt abort (`fe_rk.F:988-994`,
        `model.cfl_violations`) raises here under `abort`, and the record's own ``n`` is kept for
        the rule that repeats the step (`last_check`). Returns 0.0.

        Args:
            dts: Each slot's step [yr].
            live: Whether each slot took a step.
            bound: Each slot's advective bound [yr].

        Returns:
            0.0.

        Raises:
            RuntimeError: Under ``abort``, if a step exceeds its own bound.
        """
        from jaxmali.model import CFL_VIOLATION, cfl_violations

        lv = np.asarray(live).astype(bool).reshape(-1)
        idx = np.flatnonzero(lv)
        d = np.asarray(dts, dtype=np.float64).reshape(-1)[idx]
        b = np.asarray(bound, dtype=np.float64).reshape(-1)[idx]
        prop = np.minimum(
            float(self._cfg.adaptive_cfl_fraction) * b, float(self._cfg.adaptive_max_dt) / _SPY
        )
        over = cfl_violations(d, b)
        self.last_check = {
            "n": self.n,
            "n_record": self._n_for(float(prop.min()) * _SPY),
            "over_bound": int(over.size),
        }
        if over.size and self.cfl != "record":
            k = int(over[0])
            raise RuntimeError(
                f"{CFL_VIOLATION}: the fixed step ({d[k] * 365.0:.3f} d) exceeds live "
                f"step {k}'s own advective bound ({b[k] * 365.0:.3f} d) on "
                f"{over.size} step(s) of the walk — MALI's fixed-dt hard error "
                "(mpas_li_time_integration_fe_rk.F:988-994); the walk is refused before "
                "its backward"
            )
        return np.float64(0.0)

    def reading(self, bank: dict, kind: str) -> dict:
        """The walk's CFL record, read, and two rules on it.

        MALI's fixed-dt CFL abort (`fe_rk.F:988-994`, `model.cfl_violations`: a step above its own
        raw advective bound, the fraction not applied, so a step inside MALI's 0.8 margin is
        admitted) is a state the forward refuses, raised here with `model.CFL_VIOLATION` so a trial
        is rejected and a base walk stops the run as MALI's would; and the n ratchet under
        ``ratchet``: `n_next` is the larger of the current n and the record's. A rule read off the
        walk just taken can only lengthen the step by forgetting the swing that shortened it, and n
        oscillates, so n is held once a swing has set it; `n_record` keeps the record's own reading.

        Args:
            bank: The walk's banked record.
            kind: The walk's kind.

        Returns:
            The reading, by name.
        """
        from jaxmali.model import cfl_violations

        live = np.asarray(bank["live"]).astype(bool).reshape(-1)
        idx = np.flatnonzero(live)
        dts = np.asarray(bank["dts"], dtype=np.float64).reshape(-1)[idx]
        bound = np.asarray(bank["cfl_bound"], dtype=np.float64).reshape(-1)[idx]
        # MALI's own proposal at each step's velocity: the CFL step, capped at its maximum. The
        # count below is the proposal's along this (held) walk: an adaptive walk takes its own path,
        # and its count can differ from this estimate
        prop = np.minimum(
            float(self._cfg.adaptive_cfl_fraction) * bound, float(self._cfg.adaptive_max_dt) / _SPY
        )
        per_interval = live.reshape(int(self.n_intervals), -1)
        r_all = np.zeros(per_interval.size)
        r_all[idx] = dts / prop
        adaptive = int(
            sum(math.ceil(v - 1e-9) for v in r_all.reshape(per_interval.shape).sum(axis=1))
        )
        ratio = dts / (float(self._cfg.adaptive_cfl_fraction) * bound)
        over_bound = cfl_violations(dts, bound)
        n_record = self._n_for(float(prop.min()) * _SPY)
        out = {
            "kind": kind,
            "n": self.n,
            "steps": int(idx.size),
            "adaptive_steps_est": adaptive,
            "extra_steps": int(idx.size) - adaptive,
            "min_proposal_days": float(prop.min() * 365.0),
            "n_record": n_record,
            "n_next": max(self.n, n_record) if self.rule == "ratchet" else self.n,
            "cfl_ratio_max": float(ratio.max()),
            "cfl_steps_over": int((ratio > 1.0).sum()),
            "cfl_steps_over_bound": int(over_bound.size),
        }
        self.walks.append(out)
        self._write()
        self.say(
            f"  dt-control walk {kind}: dt {self.dt_s / 86400:.3f} d ({self.n}/interval), "
            f"steps {out['steps']} against ~{adaptive} at MALI's proposal along this walk (not an "
            f"adaptive walk's count); smallest adaptive step "
            f"{out['min_proposal_days']:.3f} d -> n {n_record} (held at {out['n_next']}); "
            f"CFL ratio max {out['cfl_ratio_max']:.3f} ({out['cfl_steps_over']} steps "
            f"over the proposal, {out['cfl_steps_over_bound']} over the bound)",
            flush=True,
        )
        if over_bound.size and self.cfl == "record":
            # the held step is the run's choice and it has no means of shortening it, so a step over
            # its bound is recorded; a walk the step makes unstable still fails as a forward
            # (`STATE_REFUSALS`' other two)
            self.say(
                f"  dt-control walk {kind}: {over_bound.size} step(s) over the raw bound, "
                f"max dt / bound {float((dts / bound).max()):.3f}, RECORDED (--dt-cfl "
                "record), not refused",
                flush=True,
            )
        # under `abort` an over-bound walk was refused in its PROGRAM, before its backward
        # (`check_record`), so its record never reaches here
        return out

    def state(self) -> dict:
        # a failed lengthen's floor travels with the step (retry only)
        """The policy's state a resumed leg carries.

        Returns:
            ``n``, and the floor under ``retry``, by name.
        """
        return {
            "dt_n": self.n,
            **({"dt_floor": self.floor} if self.rule == "retry" else {}),
        }

    def _write(self) -> None:
        if self.write is None:
            return
        self.write(
            {
                "events": self.events,
                "walks": self.walks,
                "extra_base_walks": len(self.events),
                **({} if self.opening_s is None else {"opening_s": self.opening_s}),
                "extra_steps": int(sum(w["extra_steps"] for w in self.walks)),
            }
        )


class WalkProtocol:
    """The walk protocol: one walk per control, and the fixed step's moves around it.

    The walk protocol: one walk per control (`gn_forward = shared`) and the fixed-dt step's moves
    around it, the inversion's own: a linearization point held in driver-local state works for one
    caller only.

    The trust region's trial linearizes (`problem.value_and_grad_linearized_seeded`): one forward,
    from which the ratio test reads ``J``. On acceptance the loop asks ``value_and_grad`` at that
    same ``z`` (`optimize.py`, the ratio test's accept branch) and is served the trial's walk: the
    gradient is the push's transpose (one adjoint sweep, no forward) and the push becomes the held
    linearization every product applies. A rejected trial's push is dropped when the next trial
    walks; at most two are held (the control's and a trial's). ``f``, ``g`` and ``H`` are one
    trajectory's. The RECORD a walk fires is held pending and committed only when the loop accepts
    its control: `value_and_grad_seeded` fires at every gradient, which under ``separate`` is the
    start and each accepted step; a rejected trial's is dropped.

    The caller supplies its forward (``forward``, ``(z, seed[, dt]) -> (observed, seed)``), its seed
    cells (``seed``, the walks', and ``hv_seed``, the products' root), the step policy (``step``: a
    `FixedStep` under `--dt-control fixed`, else None) and its reporting hooks: ``walk_key`` /
    ``mark`` / ``log_walk`` (the walk ledger), ``counts`` and ``t0`` (the pending record's stamp),
    ``closure_check`` (the epoch closure, or None), ``take_bank`` / ``clear_bank`` (`--bank-state`,
    or None), ``note_trial`` / ``note_refused``, ``commit`` (an accepted walk's gradient readout,
    record and point bank), ``trials_here`` with ``vel_of`` (the discontinuity record, when
    ``track_trials``), ``trial_refusals`` (a one-cell counter), ``say``, ``materialised_or_refused``
    and ``refusals`` (the forward's declared state refusals).
    """

    def __init__(
        self,
        *,
        problem: "SurfaceVelocityProblem",
        forward: "Callable | None",
        lin_jit: Callable,
        gnf: str,
        step: "FixedStep | None",
        capacity: int,
        seed: list,
        hv_seed: list,
        walk_key: Callable,
        mark: Callable,
        log_walk: Callable,
        counts: Callable,
        t0: float,
        closure_check: "Callable | None",
        take_bank: "Callable | None",
        clear_bank: "Callable | None",
        note_trial: Callable,
        note_refused: Callable,
        commit: Callable,
        track_trials: bool,
        trials_here: list,
        vel_of: Callable,
        trial_refusals: list,
        say: Callable[..., None],
        materialised_or_refused: Callable,
        refusals: tuple,
    ) -> None:
        """Hold the forward, the step policy and the reporting hooks.

        Args:
            problem: The inversion problem.
            forward: The caller's forward, ``(z, seed[, dt]) -> (observed, seed)``, or None.
            lin_jit: The problem's linearized cost and gradient, jitted.
            gnf: The walk spelling (``gn_forward``).
            step: The fixed-dt step policy, or None.
            capacity: The slots per forcing interval the walk's executable is compiled for.
            seed: The one-cell box holding the walks' solver seed.
            hv_seed: The one-cell box holding the products' root seed.
            walk_key: The walk's identity (``walk_key``).
            mark: The cost counters' and clock's reader (``walk_mark``).
            log_walk: The walk ledger's writer (``log_walk``).
            counts: The cost counters' reader, the pending record's stamp.
            t0: The run's start on the clock [s].
            closure_check: The epoch closure's check, or None.
            take_bank: The banked walk's taker (``--bank-state``), or None.
            clear_bank: The banked walk's clearer (``--bank-state``), or None.
            note_trial: The trial's writer (``note_trial``).
            note_refused: The refused trial's writer (``note_refused``).
            commit: An accepted walk's gradient readout, record and point bank (``commit_walk``).
            track_trials: Whether the discontinuity record is kept.
            trials_here: The trials at the current point, appended to.
            vel_of: The observable's velocity channel (``velocity_of``).
            trial_refusals: The one-cell counter of refused trials.
            say: The run's log.
            materialised_or_refused: The forward's call or its refusal
                (``materialised_or_refused``).
            refusals: The forward's declared state refusals.
        """
        self.problem = problem
        self.lin_jit = lin_jit
        self.gnf = gnf
        self.step = step
        self.capacity = capacity
        self.seed = seed
        self.hv_seed = hv_seed
        self.walk_key = walk_key
        self.mark = mark
        self.log_walk = log_walk
        self.counts = counts
        self.t0 = t0
        self.closure_check = closure_check
        self.take_bank = take_bank
        self.clear_bank = clear_bank
        self.note_trial = note_trial
        self.note_refused = note_refused
        self.commit = commit
        self.track_trials = track_trials
        self.trials_here = trials_here
        self.vel_of = vel_of
        self.trial_refusals = trial_refusals
        self.say = say
        self.materialised_or_refused = materialised_or_refused
        self.refusals = refusals
        self.held: list = [None, None]
        self.pending: list = [None]
        self.walked: dict = {"try": None}
        self.lin_cost = (
            None
            if forward is None
            else problem.value_and_grad_linearized_seeded(forward, record=self._record_pending)
        )

    def held_push(self, z: "jax.Array") -> "Callable":
        """The held linearization at ``z``.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The push.

        Raises:
            RuntimeError: Under ``shared``, if no walk linearized ``z``.
        """
        key = self.walk_key(z, self.hv_seed[0])
        if self.held[0] != key:
            if self.gnf == "shared":
                # every control a product is asked at was linearized by the walk that read its J; a
                # miss here would be a fourth walk the spelling removes
                raise RuntimeError("gn forward 'shared': a product at a control no walk linearized")
            _c0 = self.mark()
            self.held[:] = [key, jax.block_until_ready(self.lin_jit(z, self.hv_seed[0]))]
            self.log_walk("held", z, key, float("nan"), _c0)
        return self.held[1]

    def _record_pending(self, z_np: "np.ndarray", j: float, uv: "jax.Array") -> None:
        self.pending[0] = (z_np, j, uv, self.counts(), time.time() - self.t0)

    def _walk_linearized(self, z: "ArrayLike", kind: str) -> dict:
        seed_in = self.seed[0]
        key, _c0 = self.walk_key(z, seed_in), self.mark()
        self.pending[0] = None
        if self.clear_bank is not None:
            self.clear_bank()
        if self.step is not None:
            j, s, uv, push, g = cast("Callable[..., Any]", self.lin_cost)(
                z, seed_in, self.step.dt_arg()
            )
        else:
            j, s, uv, push, g = cast("Callable[..., Any]", self.lin_cost)(z, seed_in)
        j = float(jax.block_until_ready(j))
        jax.block_until_ready(g)
        if self.closure_check is not None:
            self.closure_check()
        self.log_walk(kind, z, key, j, _c0)
        self.seed[0] = s
        bank = self.take_bank() if self.take_bank is not None else None
        # this walk's CFL record, its steps against MALI's proposal along it
        dtr = self.step.reading(cast("Any", bank), kind) if self.step is not None else None
        if kind == "trial":
            # the trial's flips against the last banked point, before it is accepted; its pending
            # record carries the cost's terms (a rejected trial's terms would otherwise be lost with
            # the record)
            self.note_trial(bank, z, j, kind, self.pending[0])
        return {
            "dt_n": None if self.step is None else self.step.n,
            "dt": dtr,
            "z": np.asarray(z).tobytes(),
            "key": key,
            "seed": seed_in,
            # the seed this walk left, restored when a lengthen is refused
            "seed_out": s,
            "J": j,
            "uv": uv,
            # the push carries the walk's domain for its D
            "push": self.problem.uv_push(push, uv),
            "g": g,
            "record": self.pending[0],
            "bank": bank,
        }

    def cost(self, z: "jax.Array") -> float:
        """The cost at ``z``, from the walk there.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The cost.
        """
        self.walked["try"] = None  # a rejected trial's push goes before the next walk
        self.walked["try"] = self._walk_linearized(z, "trial")
        if self.track_trials:
            # the trials at this point, kept so a jump's cause is banked with the stop (their epoch
            # velocities); an accepted step empties them
            self.trials_here.append(
                (self.walked["try"]["J"], np.asarray(self.vel_of(self.walked["try"]["uv"])))
            )
        return self.walked["try"]["J"]

    def _walk_base(self, z: "jax.Array", kind: str) -> dict:
        """A base walk under `retry` that outran its step repeats at its record's step.

        A base walk under `retry` that outran its step repeats at its record's step (terminal past
        the compiled capacity); any other rule, or any other refusal, is the walk as it was. The
        run's START repeats until it fits: no trial exists to fail, and each repeat raises n, so the
        capacity bounds it. A base re-walked inside an iteration (``kind = "base"``) repeats once:
        refused again at the step its record asked for, it raises `TimeStepRefused` and the loop's
        trial FAILS, the step restored by the trial's own refusal.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            kind: The walk's kind: ``'start'`` or ``'base'``.

        Returns:
            The walk.

        Raises:
            RuntimeError: If the walk fails other than by its CFL record.
            ValueError: If the walk fails other than by its CFL record.
            JaxRuntimeError: If the walk fails other than by its CFL record.
            TimeStepRefused: If the record asks for more steps than the compiled capacity, or a base
                walk inside an iteration is refused again.
        """
        from jaxmali.model import CFL_VIOLATION
        from jaxmali.optimize import TimeStepRefused

        _dtc = self.step
        if _dtc is None or _dtc.rule != "retry":
            return self._walk_linearized(z, kind)
        retried = False
        while True:
            try:
                return self._walk_linearized(z, kind)
            except (jax.errors.JaxRuntimeError, ValueError, RuntimeError) as exc:
                if CFL_VIOLATION not in str(exc):
                    raise
            n_rec = cast("dict[Any, Any]", _dtc.last_check)["n_record"]
            n_new = dt_retry_n(_dtc.n, n_rec, self.capacity)
            if n_new is None:
                raise TimeStepRefused(
                    f"the {kind} walk's record asks for {max(n_rec, _dtc.n + 1)} steps per "
                    f"interval, past the compiled capacity {int(self.capacity)}",
                    capacity=True,
                )
            if retried and kind != "start":
                raise TimeStepRefused(f"the {kind} walk refused again at {_dtc.n} steps")
            retried = True
            _dtc.set_n(n_new, f"{kind} refused by its own CFL record")

    def _lengthen(self, z: "jax.Array", w: dict) -> dict:
        """Lengthen the step at an accepted point where the walk's record allows.

        At an accepted point the step lengthens by at most 2x where the accepted walk's record
        allows it: a trial of the step, kept only where the longer walk's own record still allows
        it; refused, failed or unrecorded, the walk in hand serves (its seed restored) and the tried
        n sets the floor.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            w: The accepted point's walk.

        Returns:
            The walk at the lengthened step, or ``w``.

        Raises:
            RuntimeError: If the longer walk fails other than by a declared refusal.
            ValueError: If the longer walk fails other than by a declared refusal.
            JaxRuntimeError: If the longer walk fails other than by a declared refusal.
        """
        _dtc = self.step
        n_try = dt_lengthen_n(
            cast("FixedStep", _dtc).n, w["dt"]["n_record"], cast("FixedStep", _dtc).floor
        )
        if n_try is None:
            return w
        n_keep = cast("FixedStep", _dtc).n
        cast("FixedStep", _dtc).set_n(n_try, "lengthen")
        why = None
        try:
            w2 = self._walk_linearized(z, "lengthen")
        except (jax.errors.JaxRuntimeError, ValueError, RuntimeError) as exc:
            hit = [m for m in self.refusals if m in str(exc)]
            if not hit:
                raise
            why = hit[0]
        else:
            if w2["dt"]["n_record"] > n_try:
                why = f"its own record asks for {w2['dt']['n_record']}"
        if why is None:
            return w2
        cast("FixedStep", _dtc).floor = max(cast("FixedStep", _dtc).floor, n_try + 1)
        cast("FixedStep", _dtc).set_n(
            n_keep, f"lengthen refused ({why}); floor {cast('FixedStep', _dtc).floor}"
        )
        self.seed[0] = w["seed_out"]
        return w

    def value_and_grad(self, z: "jax.Array") -> tuple:
        """The cost and its gradient at ``z``, from the walk there.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The cost and its gradient.
        """
        _dtc = self.step
        w = self.walked["try"]
        keep = None
        if w is None or w["z"] != np.asarray(z).tobytes():
            # the start (or a resumed run's): no trial walked this control; or the base re-walked
            # once at the step a time-step-refused trial now fits: that trial stays held, served if
            # the loop accepts it, and the base walks from its own seed
            keep = w
            if keep is not None:
                self.seed[0] = self.hv_seed[0]
            w = self._walk_base(z, "start" if keep is None else "base")
        elif _dtc is not None and _dtc.rule == "retry":
            # the accepted trial's walk serves unless a lengthen is kept
            w = self._lengthen(z, w)
        elif _dtc is not None and _dtc.set_n(w["dt"]["n_next"], "accepted"):
            # the accepted walk's smallest adaptive step changed n: the accepted point is re-walked
            # once at the new step before its gradient; otherwise the accepted trial's walk serves
            # the base
            w = self._walk_linearized(z, "rewalk")
        self.walked["try"] = keep
        self.trials_here.clear()  # the point moved, or its objective did: no trial is at it
        self.hv_seed[0] = w["seed"]
        self.held[:] = [w["key"], w["push"]]
        # the walk's pending record, committed now that its control is the loop's (the caller's
        # `commit`: its record, the gradient readout, the point bank, the evaluation count)
        return self.commit(w, z)

    def trial_cost(self, z: "ArrayLike") -> float:
        """The trial under ``shared``, the region globalizations'.

        `cost` with the trial cost's refusal rule. A trial the forward refuses is ``+inf``, and
        nothing (the seed, the held walk) is committed until the walk is. A trial the forward solves
        returns `cost`'s value and keeps what it keeps.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The cost, or ``inf`` where the forward refuses the state.

        Raises:
            TimeStepRefused: If the step refuses a base walk.
        """
        from jaxmali.model import CFL_VIOLATION
        from jaxmali.optimize import TimeStepRefused

        _dtc = self.step
        self.walked["try"] = None
        w, refused = self.materialised_or_refused(lambda: self._walk_linearized(z, "trial"))
        if refused == CFL_VIOLATION and _dtc is not None and _dtc.rule == "retry":
            # the trial outran its step, not the model: repeated at the walk's own record with the
            # region kept (`optimize.TimeStepRefused`)
            self.trial_refusals[0] += 1
            self.note_refused(z, refused)
            n_rec, n_old = cast("dict[Any, Any]", _dtc.last_check)["n_record"], _dtc.n
            n_new = dt_retry_n(n_old, n_rec, self.capacity)
            if n_new is None:
                raise TimeStepRefused(
                    f"the trial's record asks for {max(n_rec, n_old + 1)} steps per interval, "
                    f"past the compiled capacity {int(self.capacity)}",
                    capacity=True,
                )
            _dtc.set_n(n_new, "trial refused by its own CFL record")
            # if the loop fails this trial (refused again, or its base refused at the new step), the
            # step goes back where the refused walk found it
            raise TimeStepRefused(
                f"{n_old} -> {n_new} steps per interval",
                restore=lambda: _dtc.set_n(n_old, "the trial FAILED at the shorter step: restored"),
            )
        if refused is not None:
            self.trial_refusals[0] += 1
            self.say(f"  trial REFUSED by the forward ({refused}): +inf", flush=True)
            self.note_refused(z, refused)
            return float("inf")
        self.walked["try"] = w
        if self.track_trials:
            self.trials_here.append((w["J"], np.asarray(self.vel_of(w["uv"]))))
        return w["J"]


def fd_direction(mesh: "Mesh") -> np.ndarray:
    """The FD runs' direction in control space.

    A smooth, non-negative pattern of the mesh's own coordinates,
    ``s(x, y) = (1 + cos(2 pi x') cos(2 pi y')) / 2`` on the unit box of the domain: deterministic,
    so the gradient run and the two perturbed runs compute the same direction from the same grid and
    no file has to travel between them. The perturbation applied is ``mu -> mu * (1 + eps * s)``, so
    the directional derivative the gate compares is ``theta_bar . (mu * s)``; non-negative so the
    contributions do not cancel by construction, smooth so a 1e-3 relative move does not flip a
    mask.

    Args:
        mesh: The MPAS mesh.

    Returns:
        The direction per cell.
    """
    x = np.asarray(mesh.x_cell, dtype=np.float64)
    y = np.asarray(mesh.y_cell, dtype=np.float64)
    xs = (x - x.min()) / max(float(np.ptp(x)), 1.0)
    ys = (y - y.min()) / max(float(np.ptp(y)), 1.0)
    return 0.5 * (1.0 + np.cos(2.0 * np.pi * xs) * np.cos(2.0 * np.pi * ys))


def gradient_readout(g: dict) -> dict:
    """The gradient's own readout.

    Its norm per control row and the entry that carries its maximum, so a gradient that blows up at
    an accepted control says which field and which cell. Pure numpy on the host copy; a few floats
    per evaluation.

    Args:
        g: The gradient.

    Returns:
        Its norm per row and its largest entry's row and cell.
    """
    import jax

    out: dict[str, Any] = {"g_norm": 0.0, "g_rows": [], "g_max": 0.0, "g_argmax": []}
    try:
        total = 0.0
        for leaf in jax.tree.leaves(g):
            a = np.asarray(leaf, dtype=np.float64)
            total += float(np.sum(a * a))
            rows = a.reshape(a.shape[0], -1) if a.ndim >= 2 else a.reshape(1, -1)
            for r in rows:
                cast("Any", out["g_rows"]).append(float(np.sqrt(np.sum(r * r))))
            flat = np.abs(a).ravel()
            if flat.size and float(flat.max()) > out["g_max"]:
                out["g_max"] = float(flat.max())
                out["g_argmax"] = [int(x) for x in np.unravel_index(int(flat.argmax()), a.shape)]
        out["g_norm"] = float(np.sqrt(total))
    except Exception as e:  # a readout never fails the walk
        out["error"] = repr(e)
    return out


#: The forward's DECLARED refusals of a state: the messages it raises when a control is not a
#: solvable state rather than when something is broken: `FOBackend.solve`'s "genuinely unsolvable"
#: after its cold fallback, the stiffness underflow `assembly._check_stiffness_positive` refuses,
#: and MALI's fixed-dt CFL abort, `model.CFL_VIOLATION`, raised by `FixedStep.check_record` when a
#: held step exceeded its own raw advective bound (`fe_rk.F:988-994`), so the trust region rejects
#: the trial MALI would abort (under `--dt-cfl abort`, the default; `record` raises nothing,
#: `DT_CFL_RULES`). The trial cost maps these, and only these, to a failed trial.
STATE_REFUSALS = ("FO solve diverged", "stiffnessFactor <= 0", "Advective CFL violation")


def materialised_or_refused(call: "Callable[[], object]") -> tuple:
    """A call's output, or the refusal when the forward refused the state.

    ``(out, None)`` with ``out = call()`` MATERIALISED, or ``(None, refusal)`` when the forward
    refused the state (`STATE_REFUSALS`); any other error raises.

    **The `block_until_ready` is inside the catch, and that is the fix, not a style.** A jitted call
    whose inputs are still pending (the previous computation's seed, the trial point just formed)
    returns before its host callback runs, so the forward's refusal surfaces wherever the value is
    next read: outside a catch around the call, with a poisoned seed already stored. A single-rank
    run raises at dispatch and cannot show it. Nothing is committed (the caller's seed included)
    until this returns a materialised value.

    **The map is narrow by message, never by type.** The type that carries a host callback's error
    out of XLA depends on the dispatch path: `jax.errors.JaxRuntimeError` on a single rank, and a
    bare `ValueError` with the same ``INTERNAL: CpuCallback error calling callback`` message on the
    served multi-rank path. So the catch takes all three carriers and the declared refusal message
    decides; anything without one re-raises.

    Args:
        call: The forward's call.

    Returns:
        The output and None, or None and the refusal.

    Raises:
        RuntimeError: If the call fails other than by a declared refusal.
        ValueError: If the call fails other than by a declared refusal.
        JaxRuntimeError: If the call fails other than by a declared refusal.
    """
    import jax

    try:
        return jax.block_until_ready(call()), None
    except (jax.errors.JaxRuntimeError, ValueError, RuntimeError) as exc:
        hit = [m for m in STATE_REFUSALS if m in str(exc)]
        if not hit:
            raise
        return None, hit[0]


def flicker_census(dyn: "ArrayLike") -> dict:
    """The in-run flicker of MALI's dynamic bit along one walk.

    ``dyn`` is ``(n_states, n_cells)`` bool: the dynamic bit at t0 and after every live step, in
    order. A flip is the bit changing between consecutive states; a cell cycles when it carries a
    run of at least 3 flips at consecutive steps (a period-2 demote/promote cycle). Returns the
    counts the record states: the flips, the cells ever flipping, the cycling cells (runs >= 3 and
    >= 6), the longest run, and the share of all flips that sit in the cycling cells' columns.

    Args:
        dyn: The dynamic bit at each state, ``(n_states, n_cells)``.

    Returns:
        The flips, the cells flipping and the cycling cells, by name.
    """
    d = np.asarray(dyn, dtype=bool)
    flip = d[1:] != d[:-1]
    run = np.zeros(d.shape[1], dtype=int)
    cur = np.zeros(d.shape[1], dtype=int)
    for row in flip:
        cur = np.where(row, cur + 1, 0)
        run = np.maximum(run, cur)
    cyc = run >= 3
    total = int(flip.sum())
    return {
        "states": int(d.shape[0]),
        "flips": total,
        "cells_flipping": int(flip.any(axis=0).sum()),
        "cycling_ge3": int(cyc.sum()),
        "cycling_ge6": int((run >= 6).sum()),
        "longest_run": int(run.max()) if run.size else 0,
        "cycling_flip_share": float(flip[:, cyc].sum() / total) if total else 0.0,
    }


def walk_flips(
    dyn_a: "ArrayLike", dyn_b: "ArrayLike", closing_a: "ArrayLike", closing_b: "ArrayLike"
) -> dict:
    """What a trial's walk switched against its point's, 0 solves.

    ``dyn_*`` are two walks' ``(n_states, n_cells)`` dynamic bits (`flicker_census`'s rows) and
    ``closing_*`` each walk's state index at every epoch instant. ``epoch_pairs`` counts the (epoch,
    cell) pairs whose bit differs at the epoch instants: the pairs that enter or leave the misfit's
    domain; ``state_pairs`` counts differing (state, cell) pairs over the states both walks have, by
    index (the schedules differ, so this is a count of divergence, not of crossings at one instant).
    ``epoch_pair_cells`` lists, per epoch, the cells of those pairs, so the cells behind a jump are
    banked.

    Args:
        dyn_a: One walk's dynamic bit at each state.
        dyn_b: The other walk's.
        closing_a: One walk's state at each epoch instant.
        closing_b: The other walk's.

    Returns:
        The differing pairs, by name.
    """
    a, b = np.asarray(dyn_a, dtype=bool), np.asarray(dyn_b, dtype=bool)
    ea, eb = a[np.asarray(closing_a, dtype=int)], b[np.asarray(closing_b, dtype=int)]
    per = (ea != eb).sum(axis=1)
    m = min(a.shape[0], b.shape[0])
    return {
        "epoch_pairs": int(per.sum()),
        "epoch_pairs_per_epoch": [int(v) for v in per],
        "epoch_pair_cells": [np.flatnonzero(ea[k] != eb[k]).tolist() for k in range(ea.shape[0])],
        "state_pairs": int((a[:m] != b[:m]).sum()),
        "states_compared": int(m),
    }


def uv_history_bank(*, uv_hist: list, uv_hist_eval: list) -> dict:
    """The velocity history's bank entries.

    Args:
        uv_hist: The velocities kept, one per kept evaluation.
        uv_hist_eval: Each kept velocity's evaluation.

    Returns:
        The entries, or none where no velocity is kept.
    """
    if not uv_hist:
        return {}
    return {
        "uv_history": np.stack(uv_hist),
        "uv_history_evaluations": np.asarray(uv_hist_eval, dtype=np.int64),
    }


def note_trial(
    payload: dict,
    z_try: "ArrayLike",
    j: float,
    kind: str,
    record: tuple | None = None,
    *,
    base_walk: list,
    terms_log: list,
    trial_log: list,
    walk_dynamic: "Callable[..., tuple[np.ndarray, np.ndarray]]",
    windows_all: "np.ndarray | None",
    out_dir: str,
    rank: int,
    say: "Callable[..., None]",
    tag: str,
) -> None:
    """One trial walk's flips against the last banked point, 0 solves.

    The step's Euclidean length, its J, the epoch-instant pairs it switched, the states that differ
    by index, and its own in-run flicker: printed, kept, and rewritten to ``<tag>_trials.json`` so a
    killed run keeps it. ``record`` (the walk's pending record): its cost terms, kept, and each
    term's change against the last recorded evaluation's printed, so the term behind a jump is read
    rather than lost with the rejected trial's record.

    Args:
        payload: The walk's bank record (``_bank_walk``).
        z_try: The trial's control.
        j: The cost.
        kind: The trial's kind.
        record: The walk's pending record, or None.
        base_walk: The one-cell box holding the last banked point's walk: its dynamic rows, closing
            rows, control, cost and evaluation.
        terms_log: The cost's terms per evaluation, appended to.
        trial_log: The run's trials, appended to.
        walk_dynamic: ``walk_dynamic`` bound to the run.
        windows_all: Each epoch's observation window in model years, or None.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        say: The run's log.
        tag: The run's name in its outputs.
    """
    if rank != 0 or payload is None or base_walk[0] is None:
        return
    rows, closing = walk_dynamic(payload)
    b_rows, b_closing, b_z, b_j, b_eval = base_walk[0]
    # Every trial's controls, written whole as a refused trial's are (`_note_refused`). A rejected
    # trial's walk is otherwise unrecoverable
    z_np = np.asarray(z_try, dtype=np.float64)
    ctl = os.path.join(out_dir, f"{tag}_trial_{len(trial_log) + 1:03d}.npz")
    # the trial walk's slot bits, epoch thickness and annual-mean velocity, under the point file's
    # keys and masking (`_bank_point`), so a jump's cells and the velocity it moved are read at 0
    # solves
    from jaxmali.inversion.observations import window_coverage

    _cov = window_coverage(
        payload["t_ends"], payload["dts"], np.asarray(payload["live"], dtype=bool), windows_all
    )
    _trial_bank: dict[str, Any] = dict(
        from_evaluation=np.asarray(int(b_eval)),
        J=np.asarray(float(j)),
        dynamic_states_packed=np.packbits(rows, axis=1),
        dynamic_states_shape=np.asarray(rows.shape),
        dynamic_states_closing=closing,
        H_epochs=np.asarray(payload["H_epochs"]),
        uv_annual=np.where(
            (np.abs(_cov - 1.0) <= 1e-9)[:, None, None],
            np.asarray(payload["uv_annual"]),
            np.nan,
        ),
        window_coverage=_cov,
    )
    np.savez(ctl, z=z_np, **_trial_bank)
    row = {
        "kind": kind,
        "from_evaluation": int(b_eval),
        "length": float(np.linalg.norm(z_np - b_z)),
        "J": float(j),
        "dJ": float(j) - float(b_j),
        **walk_flips(rows, b_rows, closing, b_closing),
        "flicker": flicker_census(rows),
        "controls": os.path.basename(ctl),
    }
    _rec_uv = None if record is None else record[2]
    if isinstance(_rec_uv, dict) and "terms" in _rec_uv:
        row["terms"] = {k: float(np.asarray(v)) for k, v in _rec_uv["terms"].items()}
        if terms_log:
            # the last recorded evaluation is the point the trial left (a trust-region walk's
            # record is committed only when its control is accepted)
            _bt = terms_log[-1]
            _dt = sorted(
                ((k, v - _bt[k]) for k, v in row["terms"].items() if k in _bt),
                key=lambda kv: -abs(kv[1]),
            )
            say(
                f"  trial terms against evaluation {_bt['evaluation']}: "
                + " ".join(f"{k} {v:+.4f}" for k, v in _dt[:4]),
                flush=True,
            )
    trial_log.append(row)
    say(
        f"  trial flips: |dz| {row['length']:.4g}  dJ {row['dJ']:+.4f}  epoch pairs "
        f"{row['epoch_pairs']} {row['epoch_pairs_per_epoch']}  states differing "
        f"{row['state_pairs']} of {row['states_compared']}  in-run flips "
        f"{row['flicker']['flips']} (cycling {row['flicker']['cycling_ge3']})",
        flush=True,
    )
    with open(os.path.join(out_dir, f"{tag}_trials.json"), "w") as fh:
        json.dump(trial_log, fh, indent=1)


def note_refused(
    z_try: "ArrayLike",
    refused: object,
    *,
    base_walk: list,
    trial_log: list,
    out_dir: str,
    rank: int,
    say: "Callable[..., None]",
    tag: str,
) -> None:
    """A trial the forward REFUSED.

    Its walk banks nothing, because the bank is one callback at the walk's end. So its controls are
    written whole to ``<tag>_refused_<n>.npz``, under ``z``, the key a window case is staged from.
    The trial log gains its row, so a refused trial is reproducible as a forward at those controls.

    Args:
        z_try: The trial's control.
        refused: The forward's refusal.
        base_walk: The one-cell box holding the last banked point's walk: its dynamic rows, closing
            rows, control, cost and evaluation.
        trial_log: The run's trials, appended to.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        say: The run's log.
        tag: The run's name in its outputs.
    """
    if rank != 0 or base_walk[0] is None:
        return
    _b_z, _b_eval = base_walk[0][2], base_walk[0][4]
    n = 1 + sum(1 for r in trial_log if r.get("kind") == "refused")
    path = os.path.join(out_dir, f"{tag}_refused_{n:03d}.npz")
    z_np = np.asarray(z_try, dtype=np.float64)
    np.savez(path, z=z_np, from_evaluation=np.asarray(int(_b_eval)), refusal=np.asarray(refused))
    trial_log.append(
        {
            "kind": "refused",
            "from_evaluation": int(_b_eval),
            "length": float(np.linalg.norm(z_np - _b_z)),
            "refusal": refused,
            "controls": os.path.basename(path),
        }
    )
    say(f"  refused trial's controls banked: {path}", flush=True)
    with open(os.path.join(out_dir, f"{tag}_trials.json"), "w") as fh:
        json.dump(trial_log, fh, indent=1)


def walk_dynamic(
    payload: dict, *, epochs: dict | None, model: "Model | FixedStep", step_capacity: int
) -> "tuple[np.ndarray, np.ndarray]":
    """The walk's dynamic bit at each step, and the rows of its epoch instants.

    ``(rows, closing_rows)``: the walk's dynamic bit at t0 and after each LIVE step, and the
    row index of every epoch instant in it (t0's for an offset-0 epoch).

    Args:
        payload: The walk's bank record (``_bank_walk``).
        epochs: The case's velocity epochs, or None.
        model: The composed model, or the step policy, whose intervals are read.
        step_capacity: The slots per forcing interval of a walk's scan.

    Returns:
        The dynamic rows, and the row of each epoch instant.
    """
    live = np.asarray(payload["live"], dtype=bool)
    rows = np.concatenate(
        [
            np.asarray(payload["dynamic0"], dtype=bool)[None, :],
            np.asarray(payload["dynamic"])[live],
        ]
    )
    steps = live.reshape(model.n_intervals, step_capacity).sum(axis=1)
    ends = np.cumsum(steps)
    closing = [
        0 if int(o) == 0 else int(ends[int(o) - 1])
        for o in cast("dict[Any, Any]", epochs)["offset_years"]
    ]
    return rows, np.asarray(closing, dtype=int)


def record_point(
    z_np: "np.ndarray",
    j: float,
    uv: dict | None = None,
    counts: "np.ndarray | None" = None,
    seconds: float | None = None,
    *,
    closure_check: "Callable[[], None]",
    first_uv: list,
    ladder: list,
    last_ds: list,
    last_mb: list,
    last_uv: list,
    terms_log: list,
    uv_hist: list,
    uv_hist_eval: list,
    uv_bank: "Callable[[], dict]",
    waypoints_hit: dict,
    a_ref: "float | np.ndarray",
    be: "FOBackend",
    best: dict,
    ckpt: str,
    history: list,
    method: str,
    t0: float,
    waypoints: str,
) -> None:
    """Commit a record taken earlier.

    ``counts`` / ``seconds``: a record taken earlier and committed now (the shared walk holds its
    record pending until the loop accepts its control): the cost columns are the moment it was
    taken, as a callback inside `value_and_grad_seeded` reads them.

    Args:
        z_np: The control.
        j: The cost.
        uv: The observable, or None.
        counts: The cost counters when the record was taken, or None for now.
        seconds: The seconds when the record was taken, or None for now.
        closure_check: The epoch closure's check.
        first_uv: The one-cell box holding the first velocity.
        ladder: The waypoint ladder, built at the first evaluation.
        last_ds: The one-cell box holding the last surface change.
        last_mb: The one-cell box holding the observable's last ``mb`` channel.
        last_uv: The one-cell box holding the last velocity.
        terms_log: The cost's terms per evaluation, appended to.
        uv_hist: The velocities kept, appended to.
        uv_hist_eval: Each kept velocity's evaluation, appended to.
        uv_bank: The velocity history's bank entries (``uv_history_bank``).
        waypoints_hit: The waypoints crossed, by cost.
        a_ref: The reference rate factor.
        be: The FO backend.
        best: The best point so far, by name.
        ckpt: The checkpoint's path.
        history: Each evaluation's cost, seconds and solve counts, appended to.
        method: The optimizer method.
        t0: The run's start on the clock [s].
        waypoints: The waypoint spec (``waypoint_ladder``).
    """
    if method not in ("gauss-newton", "newton-cg"):
        # the first-order loops are jitted whole: this callback is their only host site.
        # The trust-region loop checks on the host after each evaluation instead
        closure_check()
    s, n, k, kl = solve_counts(be) if counts is None else counts
    history.append(
        (
            len(history) + 1,
            float(j),
            time.time() - t0 if seconds is None else seconds,
            s,
            n,
            k,
            kl,
        )
    )
    _has_terms = False
    if isinstance(uv, dict):
        if "terms" in uv:
            # the cost's terms at this evaluation (`problem._record_terms`)
            _terms = {k: float(np.asarray(v)) for k, v in uv["terms"].items()}
            terms_log.append({"evaluation": len(history), "J": float(j), **_terms})
            _has_terms = True
            print(
                f"  terms {len(history)}: " + " ".join(f"{k}={v:.6e}" for k, v in _terms.items()),
                flush=True,
            )
        if "ds" in uv:
            last_ds[0] = np.asarray(uv["ds"], dtype=np.float64).copy()
        if "mb" in uv:
            last_mb[0] = np.asarray(uv["mb"], dtype=np.float64).copy()
        uv = uv["uv"]
    if uv is not None:
        # the velocity alone: the support channel is the observable's, not a field
        last_uv[0] = np.asarray(uv, dtype=np.float64)[..., :2].copy()
        if first_uv[0] is None:
            first_uv[0] = last_uv[0].copy()
        if _has_terms and last_uv[0].ndim == 2:
            # a snapshot's (cells, 2): the per-iterate velocity `uv_history` banks
            uv_hist.append(last_uv[0].astype(np.float32))
            uv_hist_eval.append(len(history))
    # the first crossing of each waypoint, with the cost columns at that moment
    _record_rungs_and_checkpoint(
        a_ref,
        best,
        ckpt,
        first_uv,
        history,
        j,
        k,
        kl,
        ladder,
        last_ds,
        last_mb,
        last_uv,
        method,
        n,
        s,
        t0,
        terms_log,
        uv,
        uv_bank,
        waypoints,
        waypoints_hit,
        z_np,
    )


def _record_rungs_and_checkpoint(
    a_ref: "float | np.ndarray",
    best: "dict[Any, Any]",
    ckpt: "str",
    first_uv: "list[Any]",
    history: "list[Any]",
    j: "float",
    k: "int",
    kl: "int",
    ladder: "list[Any]",
    last_ds: "list[Any]",
    last_mb: "list[Any]",
    last_uv: "list[Any]",
    method: "str",
    n: "int",
    s: "int",
    t0: "float",
    terms_log: "list[Any]",
    uv: "dict[Any, Any] | None",
    uv_bank: "Callable[..., dict[Any, Any]]",
    waypoints: "str",
    waypoints_hit: "dict[Any, Any]",
    z_np: "np.ndarray",
) -> "None":
    """Bank each waypoint rung the cost crosses, and checkpoint the run where the cost improves.

    Args:
        a_ref: The reference rate factor.
        best: The best point so far, by name.
        ckpt: The checkpoint's path.
        first_uv: The one-cell box holding the first velocity.
        history: Each evaluation's cost, seconds and solve counts, appended to.
        j: The cost.
        k: The Newton Krylov iteration count.
        kl: The linear-solve Krylov iteration count.
        ladder: The waypoint ladder, built at the first evaluation.
        last_ds: The one-cell box holding the last surface change.
        last_mb: The one-cell box holding the observable's last ``mb`` channel.
        last_uv: The one-cell box holding the last velocity.
        method: The optimizer method.
        n: The Newton iteration count.
        s: The solve count.
        t0: The run's start on the clock [s].
        terms_log: The cost's terms per evaluation, appended to.
        uv: The observable, or None.
        uv_bank: The velocity history's bank entries (``uv_history_bank``).
        waypoints: The waypoint spec (``waypoint_ladder``).
        waypoints_hit: The waypoints crossed, by cost.
        z_np: The control.
    """
    if not ladder:
        from jaxmali.inversion.study import waypoint_ladder

        ladder.extend(waypoint_ladder(float(j), waypoints))
    for _w in ladder:
        if float(j) <= _w and _w not in waypoints_hit:
            waypoints_hit[_w] = {
                "z": np.asarray(z_np).copy(),
                # The modelled surface velocity at the rung: chi against the paper's ensemble sigma
                # needs the velocity residual itself, and without this array it cannot be recomputed
                # later at all
                "uv": None if uv is None else np.asarray(uv, dtype=np.float64).copy(),
                "J": float(j),
                "evaluation": len(history),
                "seconds": time.time() - t0,
                "solves": s,
                "newton": n,
                "ksp_newton": k,
                "ksp_linear": kl,
            }
    if j < best["J"]:
        best["J"] = float(j)
        # The checkpoint carries the run's cost columns, not only its answer: a run killed before
        # `<tag>_invert.npz` is written exists only as this file, and a checkpoint of
        # `z, cost, a_ref, method` cannot say what the descent to that `cost` cost. The cumulative
        # history and the four counters are what the final bank writes; they ride every improvement
        # so a killed run banks what it had. ...And the rungs it has crossed, with their FIELDS: `z`
        # and `uv` at every first crossing, `uv_final` for the fit at the stopping `J`, by the same
        # argument, through the one spelling the final bank writes (`waypoint_bank_entries`, which
        # states the size bound).
        np.savez(
            ckpt,
            z=z_np,
            cost=float(j),
            a_ref=a_ref,
            method=method,
            history=np.asarray(history, dtype=float),
            history_columns=np.asarray(
                ["evaluation", "J", "seconds", "solves", "newton", "ksp_newton", "ksp_linear"]
            ),
            solves=s,
            newton=n,
            ksp_newton=k,
            ksp_linear=kl,
            wall=time.time() - t0,
            waypoints_hit=np.asarray(sorted(waypoints_hit), dtype=float),
            waypoint_ladder=np.asarray(ladder, dtype=float),
            **waypoint_bank_entries(waypoints_hit),
            uv_final=np.zeros((0, 2)) if last_uv[0] is None else last_uv[0],
            **({} if first_uv[0] is None else {"uv_first": first_uv[0]}),
            **({} if last_ds[0] is None else {"ds_final": last_ds[0]}),
            **({} if last_mb[0] is None else {"mb_final": last_mb[0]}),
            **(
                cast(
                    "dict[str, Any]", {} if not terms_log else {"terms_log": json.dumps(terms_log)}
                )
            ),
            **uv_bank(),
        )


def bank_point(
    payload: dict,
    z_pt: "ArrayLike",
    j: float,
    g: "ArrayLike",
    evaluation: int,
    *,
    base_walk: list,
    epoch_op: str,
    last_g: list,
    mask_inputs: list,
    points: list,
    points_z: list,
    product_log: list,
    soffs: list[int] | None,
    walk_dynamic: "Callable[..., tuple[np.ndarray, np.ndarray]]",
    walk_log: list,
    windows_all: "np.ndarray | None",
    be: "FOBackend",
    best: dict,
    cfg: "Config",
    ckpt: str,
    epochs: dict | None,
    model: "Model",
    out_dir: str,
    rank: int,
    say: "Callable[..., None]",
    step_capacity: int,
    tag: str,
) -> None:
    """One accepted point, written whole.

    ``payload`` is the walk's `_bank_walk` record, ``g`` its gradient. The masks are MALI's
    (`extent.mali_masks`, the FO head's convention plus the initial extent) on the banked thickness,
    0 solves. The checkpoint carries the model state when this point is the best.

    Args:
        payload: The walk's bank record (``_bank_walk``).
        z_pt: The point's control.
        j: The cost.
        g: The point's gradient.
        evaluation: The point's evaluation.
        base_walk: The one-cell box holding the last banked point's walk: its dynamic rows, closing
            rows, control, cost and evaluation.
        epoch_op: The epoch operator.
        last_g: The one-cell box holding the last gradient.
        mask_inputs: The one-cell box holding the masks' inputs.
        points: The banked points' evaluation, cost and file, appended to.
        points_z: The banked points' controls, appended to.
        product_log: The Hessian products' records.
        soffs: The surface epochs' offsets [yr], or None.
        walk_dynamic: ``walk_dynamic`` bound to the run.
        walk_log: The walk ledger.
        windows_all: Each epoch's observation window in model years, or None.
        be: The FO backend.
        best: The best point so far, by name.
        cfg: The case's configuration.
        ckpt: The checkpoint's path.
        epochs: The case's velocity epochs, or None.
        model: The composed model.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        say: The run's log.
        step_capacity: The slots per forcing interval of a walk's scan.
        tag: The run's name in its outputs.

    Raises:
        RuntimeError: If the grid's interior edges are not the mesh's edges.
    """
    points_z.append(np.asarray(z_pt, dtype=np.float64))
    last_g[0] = np.asarray(g, dtype=np.float64)
    if rank != 0 or payload is None:
        return
    from jaxmali.inversion.observations import window_coverage
    from jaxmali.parameterizations.extent import mali_masks

    if mask_inputs[0] is None:
        # the mesh holds the grid's interior edges only, renumbered (`mesh/io.load_mpas_mesh`),
        # so the limiting edge is banked as the file's edge index, which a reader of the point
        # file indexes the grid's `dcEdge` with
        _load_mask_inputs(cfg, mask_inputs, model)
    adj, bed, init, file_edge = mask_inputs[0]
    live = np.asarray(payload["live"], dtype=bool)
    steps = live.reshape(model.n_intervals, step_capacity).sum(axis=1)
    epoch_closings = _epoch_closings(epochs, steps)
    cell_m = np.stack(
        [
            mali_masks(
                adj,
                h,
                bed,
                rho_ice=cfg.rho_ice,
                rho_ocean=cfg.rho_ocean,
                sea_level=cfg.sea_level,
                dynamic_thickness=cfg.dynamic_thickness,
                initial_extent=init,
                fed_tip=cfg.fed_tip_rule == "ceiling",  # the model's own rule
            )[0]
            for h in payload["H_epochs"]
        ]
    )
    cov = window_coverage(payload["t_ends"], payload["dts"], live, windows_all)
    covered = np.abs(cov - 1.0) <= 1e-9
    idx = np.asarray(payload["cfl_index"])[live].astype(np.int64)
    n_e = int(model.mesh.dc_edge.shape[0])
    state = payload["state"]
    path = os.path.join(out_dir, f"{tag}_point_{evaluation:03d}.npz")
    # the walk's dynamic bit per state (packed), its in-run flicker, and the walk kept as the base
    # the next trials' flips are counted against
    _bank_walk_point(
        base_walk,
        be,
        best,
        cell_m,
        ckpt,
        epoch_closings.closing,
        cov,
        covered,
        epoch_op,
        epochs,
        evaluation,
        file_edge,
        g,
        idx,
        j,
        live,
        n_e,
        epoch_closings.n_live,
        epoch_closings.offsets,
        out_dir,
        path,
        payload,
        points,
        product_log,
        say,
        soffs,
        state,
        tag,
        walk_dynamic,
        walk_log,
        windows_all,
        z_pt,
    )


def _load_mask_inputs(
    cfg: "Config",
    mask_inputs: "list[Any]",
    model: "Model",
) -> "None":
    """Read the mask's inputs once from the grid: adjacency, bed, initial ice and interior edges.

    Args:
        cfg: The case's configuration.
        mask_inputs: The one-cell box holding the masks' inputs.
        model: The composed model.

    Raises:
        RuntimeError: If the grid's interior edge count is not the mesh's.
    """
    from jaxmali.parameterizations.extent import bed_topography_from_grid, load_mask_adjacency

    with Dataset(cfg.grid_path) as _g:
        _coe = np.asarray(_g["cellsOnEdge"][:], dtype=np.int64)
    _file_edge = np.flatnonzero((_coe[:, 0] > 0) & (_coe[:, 1] > 0))
    if _file_edge.size != int(model.mesh.dc_edge.shape[0]):
        raise RuntimeError(
            f"--bank-state: {_file_edge.size} interior edges in {cfg.grid_path}, "
            f"{int(model.mesh.dc_edge.shape[0])} on the mesh"
        )
    mask_inputs[0] = (
        load_mask_adjacency(cfg.grid_path),
        bed_topography_from_grid(cfg.grid_path),
        np.asarray(model.state0.H) > 0.0,
        _file_edge,
    )


def _epoch_closings(
    epochs: "dict[Any, Any] | None",
    steps: "np.ndarray",
) -> "types.SimpleNamespace":
    """The live steps, each epoch's offset in years and the step that closes each epoch.

    Args:
        epochs: The case's velocity epochs, or None.
        steps: The live steps in each interval.

    Returns:
        A namespace: ``closing``, the live step that closes each epoch; ``n_live``, the live step
        count; ``offsets``, each epoch's offset in years.
    """
    n_live = int(steps.sum())
    offsets = [int(o) for o in cast("dict[Any, Any]", epochs)["offset_years"]]
    closing = [0 if o == 0 else int(np.cumsum(steps)[o - 1]) - 1 for o in offsets]
    return types.SimpleNamespace(closing=closing, n_live=n_live, offsets=offsets)


def _bank_walk_point(
    base_walk: "list[Any]",
    be: "FOBackend",
    best: "dict[Any, Any]",
    cell_m: "np.ndarray",
    ckpt: "str",
    closing: "list[int]",
    cov: "np.ndarray",
    covered: "np.ndarray",
    epoch_op: "str",
    epochs: "dict[Any, Any] | None",
    evaluation: "int",
    file_edge: "np.ndarray",
    g: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    idx: "np.ndarray",
    j: "float",
    live: "np.ndarray",
    n_e: "int",
    n_live: "int",
    offsets: "list[int]",
    out_dir: "str",
    path: "str",
    payload: "dict[Any, Any]",
    points: "list[Any]",
    product_log: "list[Any]",
    say: "Callable[..., None]",
    soffs: "list[int] | None",
    state: "dict",
    tag: "str",
    walk_dynamic: "Callable[..., tuple[np.ndarray, np.ndarray]]",
    walk_log: "list[Any]",
    windows_all: "np.ndarray | None",
    z_pt: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
) -> "None":
    """Bank a walk point: its dynamic states, flicker census, cost, gradient and epochs.

    Args:
        base_walk: The one-cell box holding the last banked point's walk: its dynamic rows,
            closing rows, control, cost and evaluation.
        be: The FO backend.
        best: The best point so far, by name.
        cell_m: The cell masks at the epochs.
        ckpt: The checkpoint's path.
        closing: The live step that closes each epoch.
        cov: Each step's coverage of its observation window.
        covered: Where a step's window is covered whole.
        epoch_op: The epoch operator.
        epochs: The case's velocity epochs, or None.
        evaluation: The point's evaluation.
        file_edge: The grid file's interior edges, in the mesh's edge order.
        g: The point's gradient.
        idx: The CFL-limiting edge-and-level index of each live step.
        j: The cost.
        live: Where the walk's steps are live.
        n_e: The mesh's edge count.
        n_live: The live step count.
        offsets: Each epoch's offset in years.
        out_dir: The run's output directory.
        path: The point's bank file.
        payload: The walk's bank record (``_bank_walk``).
        points: The banked points' evaluation, cost and file, appended to.
        product_log: The Hessian products' records.
        say: The run's log.
        soffs: The surface epochs' offsets [yr], or None.
        state: The dynamic state's fields at the point.
        tag: The run's name in its outputs.
        walk_dynamic: ``walk_dynamic`` bound to the run.
        walk_log: The walk ledger.
        windows_all: Each epoch's observation window in model years, or None.
        z_pt: The point's control.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, MASK_FLOATING

    dyn_rows, dyn_closing = walk_dynamic(payload)
    flicker = flicker_census(dyn_rows)
    base_walk[0] = (dyn_rows, dyn_closing, np.asarray(z_pt, dtype=np.float64), j, evaluation)
    np.savez(
        path,
        dynamic_states_packed=np.packbits(dyn_rows, axis=1),
        dynamic_states_shape=np.asarray(dyn_rows.shape),
        dynamic_states_closing=dyn_closing,
        flicker=json.dumps(flicker),
        z=np.asarray(z_pt, dtype=np.float64),
        J=float(j),
        gradient=np.asarray(g, dtype=np.float64),
        evaluation=int(evaluation),
        n_live_steps=n_live,
        epoch_offsets=np.asarray(offsets),
        epoch_years=np.asarray(cast("dict[Any, Any]", epochs)["epoch_start_years"]),
        epoch_closing_live_step=np.asarray(closing),
        H_epochs=np.asarray(payload["H_epochs"]),
        cell_mask_epochs=cell_m.astype(np.int32),
        dynamic_epochs=(cell_m & MASK_DYNAMIC_ICE) != 0,
        floating_epochs=(cell_m & MASK_FLOATING) != 0,
        dts_years=np.asarray(payload["dts"])[live],
        t_ends_years=np.asarray(payload["t_ends"])[live],
        cfl_edge=file_edge[idx % n_e],
        cfl_level=idx // n_e,
        cfl_speed=np.asarray(payload["cfl_speed"])[live],
        cfl_bound_years=np.asarray(payload["cfl_bound"])[live],
        uv_instant=np.asarray(payload["uv_instant"]),
        uv_end=np.asarray(payload["uv_end"]),
        uv_start=np.asarray(payload["uv_start"]),
        uv_annual=np.where(covered[:, None, None], np.asarray(payload["uv_annual"]), np.nan),
        window_coverage=cov,
        windows=np.asarray(windows_all),
        epoch_operator=np.asarray(epoch_op),
        **cast("dict[str, Any]", {f"state_{k}": np.asarray(v) for k, v in state.items()}),
        # each staged set's observable at this point (its model values, the support as the last row:
        # `_set_term_observable`'s layout)
        **cast(
            "dict[str, Any]",
            {f"set_{k}": np.asarray(v) for k, v in payload.get("sets", {}).items()},
        ),
        # the modelled surface change at the surface epochs, beside H_epochs
        **(
            cast(
                "dict[str, Any]",
                {}
                if "ds_epochs" not in payload
                else {
                    "ds_epochs": np.asarray(payload["ds_epochs"]),
                    "surface_offsets": np.asarray(soffs),
                },
            )
        ),
    )
    # the end-of-window state in `ModelState.save`'s layout, so `ModelState.load` restarts a
    # forward from it rather than from the case's start
    np.savez(os.path.join(out_dir, f"{tag}_point_{evaluation:03d}_state.npz"), **state)
    # The operator logs ride every point: the final bank is written at the run's end only, so a run
    # stopped between points would lose every derivative solve's passes and true residual. The final
    # bank's own keys, cumulative, rewritten whole (atomically) at each point; its own file, because
    # `_record` rewrites the checkpoint with its own keys alone.
    _oplog = os.path.join(out_dir, f"{tag}_oplog_ckpt.npz")
    np.savez(
        _oplog + ".tmp.npz",
        **operator_logs(be),
        walk_log=json.dumps(walk_log),
        product_log=json.dumps(product_log),
        point_evaluation=int(evaluation),
    )
    os.replace(_oplog + ".tmp.npz", _oplog)
    points.append((int(evaluation), float(j), path))
    if float(j) <= best["J"] and os.path.exists(ckpt):
        with np.load(ckpt, allow_pickle=True) as _d:
            _ck = {k: _d[k] for k in _d.files}
        _ck.update(
            {
                **{f"state_{k}": np.asarray(v) for k, v in state.items()},
                "H_epochs": np.asarray(payload["H_epochs"]),
                "cell_mask_epochs": cell_m.astype(np.int32),
                "gradient_last": np.asarray(g, dtype=np.float64),
                "point_file": np.asarray(path),
            }
        )
        np.savez(ckpt, **_ck)
    say(
        f"  point {evaluation}: J {float(j):.6f} banked ({os.path.basename(path)}; "
        f"{n_live} live steps; annual mean on {int(covered.sum())}/{len(covered)} epochs; "
        f"in-run flips {flicker['flips']} on {flicker['cells_flipping']} cells, cycling "
        f"{flicker['cycling_ge3']} (>= 6: {flicker['cycling_ge6']}, longest "
        f"{flicker['longest_run']}, {100 * flicker['cycling_flip_share']:.0f} % of flips))",
        flush=True,
    )


def dynamic_bit(h: "jax.Array", *, dyn_inputs: list, cfg: "Config") -> "jax.Array":
    # MALI's dynamic bit on a thickness, traced: the observation layer's definition
    # (`observations.dynamic_ice`), which the velocity support reads too
    """MALI's dynamic-ice bit on a thickness (``dynamic_ice``).

    Args:
        h: The ice thickness per cell [m].
        dyn_inputs: The one-cell box holding the mesh's adjacency and bed.
        cfg: The case's configuration.

    Returns:
        The dynamic bit per cell.
    """
    from jaxmali.inversion.observations import dynamic_ice
    from jaxmali.parameterizations.extent import bed_topography_from_grid, load_mask_adjacency

    if dyn_inputs[0] is None:
        dyn_inputs[0] = (
            load_mask_adjacency(cfg.grid_path),
            bed_topography_from_grid(cfg.grid_path),
        )
    adj, bed = dyn_inputs[0]
    return dynamic_ice(h, cfg, adj, bed)


def observe_banked(
    _m: "Mesh",
    st: "ModelState",
    *,
    dynamic_bit_hook: "Callable[[jax.Array], jax.Array]",
    sets_h: bool,
    sets_smb: bool,
    solver: "FOSolver",
) -> dict:
    # per slot: the surface velocity (both operators read it); which entry sets the step's CFL
    # bound, the argmin over edges of dcEdge/|u| on the post-step state's velocity (the head's
    # solve, `model.adaptive_head`; u_layer when the state carries layers, flattened
    # ``level * n_edges + edge``), with the speed there, so the point file's entry is checked
    # against the bound rather than trusted, the bound itself the MODEL's record
    # (`Trajectory.cfl_bound`); and the post-step state's dynamic bit, the set the next step's solve
    # runs on, so the walk's in-run flicker and a trial's flips against its point are counted at 0
    # solves
    """A banked walk's per-slot observable.

    Args:
        st: The model state.
        dynamic_bit_hook: ``dynamic_bit`` bound to the run.
        sets_h: Whether the staged sets read the thickness.
        sets_smb: Whether the staged sets read the applied SMB.
        solver: The FO solver.

    Returns:
        The velocity, the CFL record, the dynamic bit and what the sets read, by name.
    """
    u = st.u_layer if st.u_layer is not None else st.u_edge
    speed = jnp.ravel(jnp.abs(u))
    moving = speed > 0.0
    dc = jnp.ravel(jnp.broadcast_to(_m.dc_edge, u.shape))
    idx = jnp.argmin(jnp.where(moving, dc / jnp.where(moving, speed, 1.0), jnp.inf))
    return {
        "uv": solver.surface_velocity(st),
        "cfl_index": idx,
        "cfl_speed": speed[idx],
        "dynamic": dynamic_bit_hook(st.H),
        # the post-step thickness, which the staged sets' operators read
        **({"H": st.H} if sets_h else {}),
        # the step's applied SMB, which an effective-discharge set reads
        **(
            {"smb": cast("dict[Any, Any]", st.diagnostics)["sfcMassBalApplied"]} if sets_smb else {}
        ),
    }


def bank_schedule(dts: "np.ndarray", live: tuple, *, out_dir: str, rank: int, tag: str) -> None:
    """Write the walk's step schedule beside the run's outputs.

    Args:
        dts: Each slot's step [yr].
        live: Whether each slot took a step, per forcing interval.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        tag: The run's name in its outputs.
    """
    if rank != 0:
        return
    d, lv = np.asarray(dts, dtype=np.float64), np.asarray(live, dtype=bool)
    dts_all = [float(x) for x in d[lv]]
    with open(os.path.join(out_dir, f"{tag}_dt_schedule.json"), "w") as fh:
        json.dump(
            {
                "dts_years": dts_all,
                "source": tag,
                "steps_per_interval": [int(n) for n in lv.sum(axis=1)],
            },
            fh,
            indent=1,
        )


def observed_velocity(
    traj: "Trajectory",
    h0: "np.ndarray | jax.Array | None" = None,
    *,
    annual: bool,
    bank_schedule_hook: "Callable[..., Any]",
    bank_walk: "Callable[..., Any]",
    bed_np: "np.ndarray | jax.Array | None",
    closure_seen: "Callable[..., Any]",
    dynamic_bit_hook: "Callable[[jax.Array], jax.Array]",
    instant_uv: list,
    sets: tuple,
    soffs: "Sequence | None",
    support: bool,
    windows: "np.ndarray | None",
    windows_all: "np.ndarray | None",
    bank_state: bool,
    cfg: "Config",
    epochs: dict | None,
    model: "Model",
    snapshot: bool,
    solver: "FOSolver",
    step_capacity: int,
    surf: dict | None,
) -> "jax.Array | dict":
    """The forward's observable surface velocity.

    The forward's observable: the final state's surface velocity (a snapshot, or a
    transient against the grid's one field), or the `(n_epochs, n_cells, 2)` stack.

    ``h0`` is the thickness the walk started from (`_walk_h0`; None: the case's start). On a
    transient the staged sets read it as their first knot, and the start's dynamic bit, the
    epoch support and the point bank's epoch 0 are its. The snapshot's support is held at the
    prior start's dynamic ice (declared).

    Args:
        traj: The walk's trajectory.
        h0: The thickness the walk started from [m], or None for the case's start.
        annual: Whether each epoch is a window mean.
        bank_schedule_hook: ``bank_schedule`` bound to the run.
        bank_walk: The walk's bank writer.
        bed_np: The bed elevation per cell [m], or None.
        closure_seen: The epoch closure's recorder.
        dynamic_bit_hook: ``dynamic_bit`` bound to the run.
        instant_uv: The one-cell box the instant velocity is written to.
        sets: The cell-set terms.
        soffs: The surface epochs' offsets [yr], or None.
        support: Whether the observable carries its support channel.
        windows: Each epoch's observation window in model years, or None.
        windows_all: Each epoch's observation window in model years, or None.
        bank_state: Whether each accepted point is banked (``--bank-state``).
        cfg: The case's configuration.
        epochs: The case's velocity epochs, or None.
        model: The composed model.
        snapshot: Whether the run is a snapshot.
        solver: The FO solver.
        step_capacity: The slots per forcing interval of a walk's scan.
        surf: The case's surface epochs, or None.

    Returns:
        The observable: the velocity, or the velocity with the surface or the sets.
    """
    h0w = model.state0.H if h0 is None else h0
    if epochs is None:
        uv1 = solver.surface_velocity(traj.state)
        if not support:
            return uv1
        # the support at the state the velocity was solved on: the start state on a snapshot, the
        # last live slot's on a transient against the one field
        bits0 = dynamic_bit_hook(model.state0.H)
        if snapshot:
            return with_support(uv1, bits0)
        return with_support(
            uv1,
            epoch_support(
                bits0,
                traj.observed["dynamic"],
                traj.live,
                n_intervals=model.n_intervals,
                step_capacity=step_capacity,
                offsets=[model.n_intervals],
            )[0],
        )
    live = jnp.reshape(traj.live, (model.n_intervals, step_capacity))
    dts = jnp.reshape(traj.dts, (model.n_intervals, step_capacity))
    jax.debug.callback(
        closure_seen,
        jnp.sum(jnp.where(live, dts, 0.0), axis=1) * _SPY,
        jnp.sum(live, axis=1),
        jnp.zeros(model.n_intervals, bool) if traj.stopped is None else traj.stopped,
    )
    # The walk's realised schedule, banked: the live steps' dts in the gradient run's own shape
    # (`<tag>_dt_schedule.json`), so an FD run can hold the branch sequence this walk's adjoint
    # linearised; the last walk of the run wins the file (one walk under `--iters 0`)
    jax.debug.callback(bank_schedule_hook, dts, live)
    # under `--bank-state` the hooks return pytrees: the per-slot dict and (velocity, thickness) at
    # each close; otherwise these are arrays (the surface term reads the closes' thickness too);
    # under the `dynamic` support the per-slot hook is a dict too, carrying each slot's dynamic bit
    per_slot = traj.observed.get("uv") if isinstance(traj.observed, dict) else traj.observed
    closes = (
        traj.interval_observed[0] if (bank_state or surf is not None) else traj.interval_observed
    )
    ds = None
    if surf is not None:
        # the change of MALI's upper surface at each surface epoch's close
        from jaxmali.inversion.observations import surface_elevation_change

        ds = jnp.stack(
            [
                surface_elevation_change(
                    traj.interval_observed[1][o - 1],
                    model.state0.H,
                    cast("np.ndarray | jax.Array", bed_np),
                    rho_ice=cfg.rho_ice,
                    rho_ocean=cfg.rho_ocean,
                    sea_level=cfg.sea_level,
                )
                for o in cast("Sequence", soffs)
            ]
        )
    instant = jnp.stack(
        [
            cast("Any", per_slot)[0] if int(o) == 0 else closes[int(o) - 1]
            for o in epochs["offset_years"]
        ]
    )
    out = instant
    _set_obs = None
    if sets:
        # every staged set's values from this walk, each with the walk's support (computed once: the
        # cost reads them, and the point bank keeps them for the score)
        from jaxmali.inversion.observations import cell_sets_observable

        _set_obs = cell_sets_observable(
            sets,
            t_ends=traj.t_ends,
            live=traj.live,
            dynamic0=dynamic_bit_hook(cast("jax.Array", h0w)),
            dynamic=traj.observed["dynamic"],
            dts=traj.dts,
            h0=h0w,
            h=traj.observed.get("H"),
            uv=per_slot,
            bed=bed_np,
            config=cfg,
            smb=traj.observed.get("smb"),
        )
    if annual:
        # each epoch the time-weighted mean of the per-step velocity over its observation window
        # (slot k's velocity solved at step k's start, in force over [t_k - dt_k, t_k]); the windows
        # lie inside the run (refused above). The instant the ``instant`` operator reads is held
        # beside it, a diagnostic (`uv_instant`)
        jax.debug.callback(lambda u: instant_uv.__setitem__(0, np.asarray(u)), instant)
        out = window_mean(cast("Any", per_slot), traj.t_ends, traj.dts, traj.live, windows)
    if bank_state:
        # the walk's point bank, one callback. The annual mean over every epoch's window, the
        # uncovered ones included (0/0 there; the host masks by coverage)
        st = traj.state
        end = {"H": st.H, "u_edge": st.u_edge}
        end.update(
            {
                n: getattr(st, n)
                for n in ("T", "basal_T", "basal_water")
                if getattr(st, n) is not None
            }
        )
        end.update({f"solver_seed_{i}": s for i, s in enumerate(st.solver_seed or ())})
        h_close = traj.interval_observed[1]
        jax.debug.callback(
            bank_walk,
            {
                "H_epochs": jnp.stack(
                    [h0w if int(o) == 0 else h_close[int(o) - 1] for o in epochs["offset_years"]]
                ),
                "state": end,
                "dts": traj.dts,
                "live": traj.live,
                "t_ends": traj.t_ends,
                "cfl_index": traj.observed["cfl_index"],
                "cfl_speed": traj.observed["cfl_speed"],
                "cfl_bound": traj.cfl_bound,
                # the dynamic bit at t0 and after every slot
                "dynamic0": dynamic_bit_hook(cast("jax.Array", h0w)),
                "dynamic": traj.observed["dynamic"],
                "uv_instant": instant,
                # the velocity at the window's end, the last interval's close, beside the thickness
                # the point banks there (`state_H`). It is the close the walk already observes, by
                # the operator `uv_instant` reads, so the last epoch is scored at 0 solves
                "uv_end": closes[-1],
                # the velocity of the walk's first step, slot 0's (solved at the start, in force
                # over the first dt). No other bank observes it, and a budget over the window's
                # first year integrates its first step's flux
                "uv_start": cast("Any", per_slot)[0],
                "uv_annual": out
                if annual
                else window_mean(
                    cast("Any", per_slot), traj.t_ends, traj.dts, traj.live, windows_all
                ),
                # the modelled surface change at the surface epochs
                **({} if ds is None else {"ds_epochs": ds}),
                # each staged set's model values and support at this walk, so a point is scored per
                # dataset at 0 solves
                **({} if _set_obs is None else {"sets": _set_obs}),
            },
        )
    if support:
        # each epoch's dynamic bit at the state its velocity was solved on, from the bits this walk
        # computed (`observations.epoch_support`)
        out = with_support(
            out,
            epoch_support(
                dynamic_bit_hook(cast("jax.Array", h0w)),
                traj.observed["dynamic"],
                traj.live,
                n_intervals=model.n_intervals,
                step_capacity=step_capacity,
                offsets=epochs["offset_years"],
                **(dict(windows=windows, t_ends=traj.t_ends, dts=traj.dts) if annual else {}),
            ),
        )
    if sets:
        return {"uv": out, "sets": _set_obs}
    return out if ds is None else {"uv": out, "ds": ds}


def observe_support(
    _m: "Mesh",
    st: "ModelState",
    *,
    annual: bool,
    dynamic_bit_hook: "Callable[[jax.Array], jax.Array]",
    need_t0: bool,
    sets_h: bool,
    sets_smb: bool,
    sets_uv: bool,
    solver: "FOSolver",
) -> dict:
    # each slot's dynamic bit, which the velocity support reads at the epochs' solve states, and
    # every slot's velocity where the epoch operator reads it
    """A walk's per-slot observable with its support.

    Args:
        st: The model state.
        annual: Whether each epoch is a window mean.
        dynamic_bit_hook: ``dynamic_bit`` bound to the run.
        need_t0: Whether the start's velocity is read.
        sets_h: Whether the staged sets read the thickness.
        sets_smb: Whether the staged sets read the applied SMB.
        sets_uv: Whether the staged sets read the velocity.
        solver: The FO solver.

    Returns:
        The velocity, the dynamic bit and what the sets read, by name.
    """
    out = {"dynamic": dynamic_bit_hook(st.H)}
    if need_t0 or annual or sets_uv:
        out["uv"] = solver.surface_velocity(st)
    if sets_h:
        # the post-step thickness, which the staged sets' operators read
        out["H"] = st.H
    if sets_smb:
        # the step's applied SMB, which an effective-discharge set reads
        out["smb"] = cast("dict[Any, Any]", st.diagnostics)["sfcMassBalApplied"]
    return out


def velocity_and_thickness(_m: "Mesh", st: "ModelState", *, solver: "FOSolver") -> tuple:
    # the interval close's velocity and thickness: the epoch instant's state
    """The surface velocity and the thickness at a state.

    Args:
        st: The model state.
        solver: The FO solver.

    Returns:
        The surface velocity and the thickness.
    """
    return solver.surface_velocity(st), st.H


def take_walk_bank(*, walk_bank: list) -> object:
    """The banked walk, the box emptied.

    Args:
        walk_bank: The one-cell box holding the banked walk.

    Returns:
        The banked walk.
    """
    jax.effects_barrier()
    out, walk_bank[0] = walk_bank[0], None
    return out


def closure_check(*, closure_bad: list) -> None:
    """Stop the run if a walk did not close its epochs.

    Args:
        closure_bad: The walks that did not close, appended to.

    Raises:
        SystemExit: If a walk did not close its epochs.
    """
    if closure_bad[0] is not None:
        raise SystemExit(closure_bad[0])


def velocity_of(obs: "dict | jax.Array | None") -> "jax.Array | None":
    """The observable's velocity channel: the observable itself on a velocity-only run.

    Args:
        obs: The observable.

    Returns:
        Its velocity channel.
    """
    return obs["uv"] if isinstance(obs, dict) else obs


def walk_key(z: "jax.Array", seed: object) -> bytes:
    """A walk's identity: the control's bytes and the starting seed's.

    A walk's identity: the control's bytes and the starting seed's, what the held linearization
    is keyed on (the root is part of any memo keyed on the control).

    Args:
        z: The control, ``(n_fields, n_cells)``.
        seed: The walk's starting seed.

    Returns:
        The identity's digest.
    """
    import hashlib

    key = hashlib.sha1(np.asarray(z).tobytes())
    for leaf in jax.tree.leaves(seed):
        key.update(np.asarray(leaf).tobytes())
    return key.digest()


def walk_mark(*, be: "FOBackend") -> tuple:
    """The four cost counters and the clock.

    What a walk, a gradient or a product spent is the difference of two marks.

    Args:
        be: The FO backend.

    Returns:
        The four counters and the clock [s].
    """
    return (*solve_counts(be), time.perf_counter())


def walk_spent(m0: tuple, *, mark: "Callable[[], tuple]") -> dict:
    """The cost since a mark.

    Args:
        m0: The mark the walk started at (``walk_mark``).
        mark: The cost counters' and clock's reader (``walk_mark``).

    Returns:
        The solves, Newton steps, Krylov iterations and wall seconds, by name.
    """
    m1 = mark()
    return {
        "solves": m1[0] - m0[0],
        "newton": m1[1] - m0[1],
        "ksp_newton": m1[2] - m0[2],
        "ksp_linear": m1[3] - m0[3],
        "wall_s": m1[4] - m0[4],
    }


def log_walk(
    kind: str,
    z: "jax.Array",
    key: bytes,
    j: float,
    m0: tuple,
    *,
    spent: "Callable[[tuple], dict]",
    vg_count: list,
    walk_key_hook: "Callable[..., bytes]",
    walk_log: list,
) -> None:
    """Write one walk to the ledger.

    Args:
        kind: The walk's kind.
        z: The control, ``(n_fields, n_cells)``.
        key: The walk's identity.
        j: The cost.
        m0: The mark the walk started at (``walk_mark``).
        spent: The cost since a mark (``walk_spent``).
        vg_count: The one-cell counter of gradient evaluations.
        walk_key_hook: ``walk_key``.
        walk_log: The walk ledger, appended to.
    """
    walk_log.append(
        {
            "kind": kind,
            "walk": key.hex()[:16],
            "z": walk_key_hook(z, ()).hex()[:16],
            "J": float(j),
            **spent(m0),
            "evaluation": vg_count[0],
        }
    )


def gradient_walk(
    z: "jax.Array",
    *,
    bank_point_hook: "Callable[..., Any]",
    closure_check_hook: "Callable[[], None]",
    gradient0: list,
    gradient_log: list,
    hv_seed: list,
    log_walk_hook: "Callable[..., Any]",
    mark: "Callable[[], tuple]",
    seed: list,
    take_bank: "Callable[[], object]",
    vg_count: list,
    vg_jit: "Callable[..., Any]",
    walk_bank: list,
    walk_key_hook: "Callable[..., bytes]",
    walk_log: list,
    bank_state: bool,
    epochs: dict | None,
) -> tuple:
    """The cost and its gradient at ``z`` from one walk, its point banked.

    Args:
        z: The control, ``(n_fields, n_cells)``.
        bank_point_hook: ``bank_point`` bound to the run.
        closure_check_hook: The epoch closure's check.
        gradient0: The one-cell box holding the first gradient.
        gradient_log: The gradients' readouts, appended to.
        hv_seed: The one-cell box holding the products' root seed.
        log_walk_hook: ``log_walk`` bound to the run.
        mark: The cost counters' and clock's reader (``walk_mark``).
        seed: The one-cell box holding the walks' solver seed.
        take_bank: The banked walk's taker.
        vg_count: The one-cell counter of gradient evaluations.
        vg_jit: The cost and gradient, jitted.
        walk_bank: The one-cell box holding the banked walk.
        walk_key_hook: ``walk_key``.
        walk_log: The walk ledger, appended to.
        bank_state: Whether each accepted point is banked (``--bank-state``).
        epochs: The case's velocity epochs, or None.

    Returns:
        The cost and its gradient.
    """
    _k, _c0 = walk_key_hook(z, seed[0]), mark()
    if bank_state:
        walk_bank[0] = None
    (v, s), g = vg_jit(z, seed[0])
    if epochs is not None:
        # the closure reading arrives by callback during the execution: block, check
        jax.block_until_ready(v)
        closure_check_hook()
    jax.block_until_ready(g)
    log_walk_hook("gradient", z, _k, v, _c0)
    # the gradient's walk is its forward and its adjoint sweep, in one program
    _readout = gradient_readout(g)
    if vg_count[0] == 0:
        gradient0[0] = np.asarray(g, dtype=np.float64)
    gradient_log.append(
        {
            "evaluation": vg_count[0],
            "walk": _k.hex()[:16],
            "J": float(v),
            **{k: walk_log[-1][k] for k in ("ksp_linear", "wall_s")},
            **_readout,
        }
    )
    print(f"  gradient {vg_count[0]}: {_readout}", flush=True)
    if bank_state:
        bank_point_hook(take_bank(), z, v, g, vg_count[0])
    seed[0] = s
    hv_seed[0] = s
    vg_count[0] += 1
    return v, g


def write_dt_control(record: dict, *, out_dir: str, rank: int, tag: str) -> None:
    """Write the step's record to ``<tag>_dt_control.json``.

    Args:
        record: The step's record.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        tag: The run's name in its outputs.
    """
    if rank != 0:
        return
    with open(os.path.join(out_dir, f"{tag}_dt_control.json"), "w") as fh:
        json.dump(record, fh, indent=1)


def seeded_trial_cost(
    z: "jax.Array",
    *,
    closure_check_hook: "Callable[[], None]",
    cost_jit: "Callable[..., Any]",
    log_walk_hook: "Callable[..., Any]",
    mark: "Callable[[], tuple]",
    note_refused_hook: "Callable[..., Any]",
    seed: list,
    trial_refusals: list,
    walk_key_hook: "Callable[..., bytes]",
    epochs: dict | None,
    say: "Callable[..., None]",
) -> float:
    """The line search's trial cost.

    The seeded cost, with a state the forward refuses returned as ``+inf``: a failed trial, cut back
    like any other (a trial point the model cannot evaluate reduces
    the step; no parameter is added). Without it the line search has no way to shorten a step whose
    first trial the forward cannot solve: where the preconditioned gradient has non-positive
    curvature the inner solve bails to it unscaled (Nocedal & Wright 2006, Alg. 7.1), and SNES can
    diverge there even with the cold fallback. Only the forward's declared state refusals
    (`STATE_REFUSALS`) are mapped; anything else raises. **The trust region reads it too**: its
    region bounds the step, but a trial inside it can still be one the forward cannot solve. ρ =
    −inf rejects the trial and shrinks the region by the rule's own factor, and a trial the forward
    solves is unchanged. The trial is materialised inside the catch and the seed committed only
    after (`materialised_or_refused`).

    Args:
        z: The control, ``(n_fields, n_cells)``.
        closure_check_hook: The epoch closure's check.
        cost_jit: The seeded cost, jitted.
        log_walk_hook: ``log_walk`` bound to the run.
        mark: The cost counters' and clock's reader (``walk_mark``).
        note_refused_hook: ``note_refused`` bound to the run.
        seed: The one-cell box holding the walks' solver seed.
        trial_refusals: The one-cell counter of refused trials.
        walk_key_hook: ``walk_key``.
        epochs: The case's velocity epochs, or None.
        say: The run's log.

    Returns:
        The cost, or ``inf`` where the forward refuses the state.
    """
    _k, _c0 = walk_key_hook(z, seed[0]), mark()
    out, refused = materialised_or_refused(lambda: cost_jit(z, seed[0]))
    log_walk_hook("trial", z, _k, float("inf") if refused is not None else out[0], _c0)
    if refused is not None:
        trial_refusals[0] += 1
        say(f"  trial REFUSED by the forward ({refused}): +inf", flush=True)
        note_refused_hook(z, refused)
        return float("inf")
    v, s = out
    if epochs is not None:
        closure_check_hook()
    seed[0] = s
    return v


def commit_walk(
    w: dict,
    z: "jax.Array",
    *,
    bank_point_hook: "Callable[..., Any]",
    gradient0: list,
    gradient_log: list,
    record: "Callable[..., Any]",
    vg_count: list,
    bank_state: bool,
) -> tuple:
    # the walk's pending record, committed now that its control is the loop's: it was
    # taken where `value_and_grad_seeded` takes its own (after the forward, before the
    # transpose), so the history's cumulative columns read alike under both spellings
    """Commit an accepted walk: its gradient readout, record and point bank.

    Args:
        w: The walk.
        z: The control, ``(n_fields, n_cells)``.
        bank_point_hook: ``bank_point`` bound to the run.
        gradient0: The one-cell box holding the first gradient.
        gradient_log: The gradients' readouts, appended to.
        record: The run's record callback.
        vg_count: The one-cell counter of gradient evaluations.
        bank_state: Whether each accepted point is banked (``--bank-state``).

    Returns:
        The walk's cost and gradient.
    """
    rec = w["record"]
    record(*rec)
    # the gradient was transposed in the walk's program: its sweep is the walk's,
    # already logged (`ksp_linear` and `wall_s` there include it)
    _readout = gradient_readout(w["g"])
    if vg_count[0] == 0:
        gradient0[0] = np.asarray(w["g"], dtype=np.float64)
    gradient_log.append(
        {
            "evaluation": vg_count[0],
            "walk": w["key"].hex()[:16],
            "J": w["J"],
            "ksp_linear": 0,
            "wall_s": 0.0,
            **_readout,
        }
    )
    print(f"  gradient {vg_count[0]}: {_readout}", flush=True)
    if bank_state:
        bank_point_hook(w["bank"], z, w["J"], w["g"], vg_count[0])
    vg_count[0] += 1
    return w["J"], w["g"]


def clear_walk_bank(*, walk_bank: list) -> None:
    """Empty the banked walk's box.

    Args:
        walk_bank: The one-cell box holding the banked walk.
    """
    walk_bank[0] = None


def hessian_vector_walk(
    z: "jax.Array",
    v: "ArrayLike",
    *,
    held: list,
    held_push: "Callable[..., Any]",
    hv_count: list,
    hv_jit: "Callable[..., Any]",
    hv_seed: list,
    hv_walls: list,
    mark: "Callable[[], tuple]",
    newton: bool,
    prod_jit: "Callable[..., Any]",
    product_log: list,
    rec: "str | None",
    spent: "Callable[[tuple], dict]",
    tr: "TrustRegionConfig",
    vg_count: list,
    be: "FOBackend",
    method: str,
    say: "Callable[..., None]",
) -> "jax.Array":
    # `perf_counter`, three decimals: one decimal of `time.time()` is a large share of a short Hv's
    # reading
    """The Hessian's product along ``v`` at ``z``, recorded.

    Args:
        z: The control, ``(n_fields, n_cells)``.
        v: A control direction.
        held: The one-cell box holding the held linearization.
        held_push: The held push at ``z``.
        hv_count: The one-cell counter of products.
        hv_jit: The Hessian product, jitted.
        hv_seed: The one-cell box holding the products' root seed.
        hv_walls: The products' timings, appended to.
        mark: The cost counters' and clock's reader (``walk_mark``).
        newton: Whether the product is Newton's (else Gauss-Newton's).
        prod_jit: The held product, jitted.
        product_log: The Hessian products' records, appended to.
        rec: The CG's record's path, or None.
        spent: The cost since a mark (``walk_spent``).
        tr: The trust region's configuration.
        vg_count: The one-cell counter of gradient evaluations.
        be: The FO backend.
        method: The optimizer method.
        say: The run's log.

    Returns:
        The product.

    Raises:
        RuntimeError: If the first product did not run the method's operator.
    """
    _t_hv = time.perf_counter()
    _n0 = solve_counts(be)[1]
    _so0 = len(getattr(be, "hvp_log", None) or [])
    _lin_s = 0.0
    _m_hv = mark()
    _f0n = len(getattr(getattr(be, "ctx", None), "fill_log", None) or [])
    _t0n = len(getattr(be, "tangent_log", None) or [])
    _a0n = len(getattr(be, "adjoint_log", None) or [])
    _pk = None
    if tr.linearization == "held":
        push = held_push(jnp.asarray(z))
        _pk = held[0]
        _lin_s = time.perf_counter() - _t_hv
        out = jax.block_until_ready(prod_jit(push, jnp.asarray(z), jnp.asarray(v)))
    else:
        out = jax.block_until_ready(hv_jit(jnp.asarray(z), jnp.asarray(v), hv_seed[0]))
    _hv_s = time.perf_counter() - _t_hv
    _fn = list(getattr(getattr(be, "ctx", None), "fill_log", None) or [])[_f0n:]
    _tn = list(getattr(be, "tangent_log", None) or [])[_t0n:]
    _an = list(getattr(be, "adjoint_log", None) or [])[_a0n:]
    product_log.append(
        {
            "evaluation": vg_count[0],
            "product": hv_count[0],
            "walk": None if _pk is None else _pk.hex()[:16],
            "tangent": len(_tn),
            "adjoint": len(_an),
            # the backend's own reading: a call that found its linearization held
            "tangent_miss": sum(1 for r in _tn if not r.get("memo_hit", False)),
            "adjoint_miss": sum(1 for r in _an if not r.get("memo_hit", False)),
            # a miss served from the per-state store (no construct, no install, no fill, no PC
            # setup: the geometry and S recomputed)
            "tangent_served": sum(1 for r in _tn if r.get("lin_served") and not r.get("memo_hit")),
            "adjoint_served": sum(1 for r in _an if r.get("lin_served") and not r.get("memo_hit")),
            "linearization_s": float(sum(float(r.get("linearization", 0.0)) for r in _tn + _an)),
            "calls_s": float(sum(float(r.get("wall", 0.0)) for r in _tn + _an)),
            # the J store's reading: a fill assembles J, a restore reads it back from the store
            # (`hold_across_sweeps`)
            "fills": sum(1 for r in _fn if r.get("caller") not in ("restore", "held")),
            "restores": sum(1 for r in _fn if r.get("caller") == "restore"),
            # a state served from the per-state store (its `fill_log` row)
            "serves": sum(1 for r in _fn if r.get("caller") == "held"),
            "ksp_linear": spent(_m_hv)["ksp_linear"],
            "wall_s": _hv_s,
        }
    )
    if rec is not None:
        cg_record_append(rec, "product_log", product_log[-1])
    # The operator that ran, proved at the first product: the Newton product ``jvp(grad J)`` is the
    # only one that reaches the backend's second-order operator (`hvp_log`, one row per call);
    # Gauss–Newton's ``pushᵀ D push`` never does. A negative-curvature count cannot tell them apart
    # (it can read 0 under both), so this count is the positive control, and a label that disagrees
    # with it stops the run here rather than after an hour of the other method's curvature
    _check_first_product(
        _hv_s, _lin_s, _n0, _so0, be, hv_count, hv_walls, method, newton, rec, say, vg_count
    )
    # A heartbeat per Hv. An inner CG loop prints nothing between outer iterations, so to a watchdog
    # keyed on the log's mtime a long CG is indistinguishable from a hang. One line per Hv, with its
    # wall, makes the two distinguishable and prices the inner loop. And the Newton steps spent
    # inside it: an Hv costs no velocity solve by construction, so ``0 newton`` on every Hv is the
    # instrument's own reading, and a solve inside one shows.
    say(
        f"    hv {vg_count[0]}.{hv_count[0]}: "
        f"{_hv_s:.3f} s ({solve_counts(be)[1] - _n0} newton)"
        + (f" [linearize {_lin_s:.3f} s]" if _lin_s > 1e-3 else ""),
        flush=True,
    )
    hv_count[0] += 1
    return out


def _check_first_product(
    _hv_s: "float",
    _lin_s: "float",
    _n0: "int",
    _so0: "int",
    be: "FOBackend",
    hv_count: "list[Any]",
    hv_walls: "list[Any]",
    method: "str",
    newton: "bool",
    rec: "str | None",
    say: "Callable[..., None]",
    vg_count: "list[Any]",
) -> "None":
    """Refuse a first Hessian product the method's operator did not make; log each product.

    Args:
        _hv_s: The Hessian product's seconds.
        _lin_s: The linearization's seconds.
        _n0: The Newton iteration count before the product.
        _so0: The second-order call count before the product.
        be: The FO backend.
        hv_count: The one-cell counter of products.
        hv_walls: The products' timings, appended to.
        method: The optimizer method.
        newton: Whether the product is Newton's (else Gauss-Newton's).
        rec: The CG's record's path, or None.
        say: The run's log.
        vg_count: The one-cell counter of gradient evaluations.

    Raises:
        RuntimeError: If the first product's second-order calls do not match the method's operator.
    """
    if hv_count[0] == 0:
        _so = len(getattr(be, "hvp_log", None) or []) - _so0
        if (_so > 0) != newton:
            _want = "Newton" if newton else "Gauss–Newton"
            raise RuntimeError(
                f"OPERATOR MISMATCH: method {method} but the first Hessian product made "
                f"{_so} second-order call(s) — the {_want} operator did not run"
            )
        say(
            f"  operator: {'newton' if _so else 'gauss-newton'} "
            f"({_so} second-order call(s) at the first product)",
            flush=True,
        )
    hv_walls.append((vg_count[0], hv_count[0], _hv_s, solve_counts(be)[1] - _n0, _lin_s))
    if rec is not None:
        cg_record_append(rec, "hv_walls", list(hv_walls[-1]))


def misfit_hessian_vector(
    v: "ArrayLike",
    *,
    hv_seed: list,
    lin_gn: "Callable[..., Any]",
    lr_count: list,
    misfit_jit: "Callable[..., Any]",
    push0: list,
    be: "FOBackend",
    say: "Callable[..., None]",
    z0: "jax.Array",
) -> "np.ndarray":
    """The misfit Hessian's Gauss-Newton product along ``v`` at the first iterate.

    Args:
        v: A control direction.
        hv_seed: The one-cell box holding the products' root seed.
        lin_gn: The linearization at a control and seed.
        lr_count: The one-cell counter of products.
        misfit_jit: The misfit's product, jitted.
        push0: The one-cell box holding the first iterate's push.
        be: The FO backend.
        say: The run's log.
        z0: The first iterate's control.

    Returns:
        The product.
    """
    _t = time.perf_counter()
    _n0 = solve_counts(be)[1]
    if push0[0] is None:
        push0[0] = jax.block_until_ready(lin_gn(jnp.asarray(z0), hv_seed[0]))
    out = jax.block_until_ready(misfit_jit(push0[0], jnp.asarray(z0), jnp.asarray(v)))
    lr_count[0] += 1
    say(
        f"    lr {lr_count[0]}: {time.perf_counter() - _t:.3f} s "
        f"({solve_counts(be)[1] - _n0} newton)",
        flush=True,
    )
    return np.asarray(out)
