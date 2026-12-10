"""The composer: the model's solver, conservation equations, forcings and parameterizations.

The composer: what the model is — this solver, these conservation equations, these forcings,
these parameterizations, folded per step via ``lax.scan``. It sits above the four capability
families: ``forward`` composes tuples of the uniform ``Process`` signature, and the factories
adapting each capability to that signature live with their capability (``solver/base.py``,
``conservation/mass.py``, ``conservation/energy.py``, ``parameterizations/front.py``), so adding a
capability is additive in one place. The ordering contract is here (:func:`compose`).

Reverse mode through this scan *is* the discrete transient adjoint. Each slot of the scan is
checkpointed (:data:`STEP_CHECKPOINT`), so what a step stores for the backward is its carry and the
solver node's outputs.
"""

import math
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.conservation.mass import continuity_step
from jaxmali.conservation.transport import (
    advective_cfl_limiting_edge,
    advective_cfl_max_dt,
    ssp_combine,
)
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.diagnostic import DEFAULT_NODE_KIND

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jax.typing import ArrayLike

    from jaxmali.conservation.mass import DrainedBasalMassBalance
    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import Provider
    from jaxmali.forcing.streams import CaseForcing
    from jaxmali.parameterizations.damage import CrevasseGrid
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.parameterizations.front_geometry import FrontGeometry

# MALI's no-moving-ice cap on the advective CFL bound: ~5000 yr in seconds
# (li_layer_normal_velocity, mpas_li_advection.F:1899-1900).
CFL_BIG_NUMBER_S = 1.0e11

#: The compiled per-forcing-interval step capacity, and it is an upper bound rather than a count.
#: ``lax.scan`` needs its trip count at compile time while MALI closes a forcing interval in a
#: data-dependent number of steps; the reconciliation is the FEM grid's: **compile a fixed capacity
#: and make the padding exactly inert**. A slot past the interval's close is skipped by
#: ``lax.cond``, which executes one branch: the padding costs **zero velocity solves** and is
#: bitwise the unpadded run (``test_the_capacity_padding_is_bitwise_inert``).
#:
#: Why 8, stated as a premise rather than tuned: a yearly interval closes in a few CFL steps, and 8
#: refuses only if the CFL step falls below ``interval/8`` = 45.6 d. Raising it costs dead slots,
#: and a dead slot costs no solve, which is why the premise is an inequality
#: (:func:`_preflight_adaptive`).
#:
#: The production forward (``stack=False``) has no step capacity. There it is the length of a chunk,
#: and an interval runs as many chunks as it takes to close (`_forward_unbounded`); it bounds only a
#: stacked or differentiated forward.
DEFAULT_STEP_CAPACITY = 8

#: The per-slot checkpoint. Reverse mode through the traced scan stacks every slot's intermediates
#: over the compiled capacity, dead slots included, the largest being the vertical remap's per-cell
#: layer matrices and the per-layer edge fields. Each slot body is `jax.checkpoint`ed under a policy
#: that saves every ``pure_callback`` output (the velocity/thermal node's solve products, whose
#: recomputation would be a SOLVE) and recomputes the rest, so a slot keeps its carry plus the
#: node's outputs. Undifferentiated, a checkpoint lowers as a plain inline
#: (`jax._src.ad_checkpoint.remat_lowering`: the barrier is emitted only when ``differentiated``),
#: so the forward-only program is the same program. Tests set this to False for the negative control
#: only; ``JAXMALI_STEP_CHECKPOINT=0`` does the same for an attribution run and is never a
#: production setting.
STEP_CHECKPOINT: bool = os.environ.get("JAXMALI_STEP_CHECKPOINT", "1") != "0"


def save_solver_callbacks(prim: "jax.extend.core.Primitive", *_: object, **__: object) -> bool:
    """The checkpoint policy: save the solver node's outputs and recompute the rest.

    The checkpoint policy: the solver node's outputs are saved, everything else is
    rematerialised. The node is a ``custom_vjp`` whose forward is a ``pure_callback``, and remat's
    partial evaluation decides on the ``custom_vjp_call`` eqn as one unit: a policy naming only
    ``pure_callback`` never sees it and the backward re-enters the solver, so both names are saved.
    Recomputing the node would be a velocity solve.

    Args:
        prim: The primitive.
        *_: The primitive's other arguments, which the policy does not read.
        **__: Its parameters, which the policy does not read.

    Returns:
        Whether the primitive's outputs are saved.
    """
    # ...and the forward-mode node is a primitive, named here by the same string
    # `solver/diagnostic.VELOCITY_SOLVE_PRIMITIVE` carries (a row of `test_forward_mode_node.py`
    # binds the two): without it a checkpointed `grad` re-solves in the backward.
    #
    # ...and the thermal node's primitive, the node a `config_thermal_solver = 'temperature'` case
    # composes: recomputing it is a velocity solve plus the same-step heating export. Bound to
    # `solver/fo/head.THERMAL_SOLVE_PRIMITIVE` by the same row.
    return prim.name in (
        "pure_callback",
        "custom_vjp_call",
        "jaxmali_velocity_solve",
        "jaxmali_thermal_solve",
    )


#: **The reverse-over-reverse budget, in scan steps.**
#:
#: ``jax.grad(<jax.grad(J), v>)`` over a composed trajectory is sound: the primitive family closes
#: it, and `tests/unit/test_forward_mode_node.py`'s
#: `..._carries_every_mode_through_a_checkpointed_scan_at_round_off` holds it to a pure-JAX oracle
#: at 1e-9 through a 3-step checkpointed scan, with the host counted. What it is not is bounded: the
#: outer `grad` must transpose the whole inner reverse pass of the scan, and that trace-and-compile
#: is silent and grows with the trip count. On a production-length trajectory it did not finish,
#: after the jvp and the jvp-of-grad had succeeded and with memory to spare, so it is not a memory
#: failure.
#:
#: So the refusal is a budget and not a capability line. A blanket *"a scan in the traced program"*
#: refusal would turn the gate above red, and that gate is the external oracle for the whole
#: primitive family. Forward-over-reverse, `jax.jvp(jax.grad)`, is the path that finishes, and it is
#: what a caller over budget is told to use.
#:
#: The number: 8 steps, above the toy rig's 3 and far below a production trajectory's length. It is
#: a refusal threshold, not a performance claim: nothing between the toy's 3 steps and a production
#: length has been measured, and a caller who wants to is expected to raise it deliberately rather
#: than to discover a hang.
MAX_REVERSE_OVER_REVERSE_STEPS: int = 8


def check_reverse_over_reverse(n_steps: int) -> None:
    """Refuse a reverse-over-reverse derivative over too long a trajectory.

    Refuse ``jax.grad(<jax.grad(.), v>)`` over a trajectory longer than
    :data:`MAX_REVERSE_OVER_REVERSE_STEPS` (see that constant).

    Called by the composition's caller, because the trip count is the only thing that decides it and
    the node cannot see it: a solver node inside a snapshot objective, and the same node inside a
    short scan, both compose reverse-over-reverse and are left alone. Raises `SolverRefusal` (a
    `NotImplementedError`), so a caller that treats it as a comparison failure reports it and
    continues.

    Args:
        n_steps: The trajectory's steps.

    Raises:
        SolverRefusal: If ``n_steps`` exceeds ``MAX_REVERSE_OVER_REVERSE_STEPS``.
    """
    from jaxmali.solver.capabilities import Refusal, SolverRefusal

    n = int(n_steps)
    if n > MAX_REVERSE_OVER_REVERSE_STEPS:
        raise SolverRefusal(
            "reverse_over_reverse_on_a_trajectory",
            Refusal(
                cause=(
                    f"a {n}-step trajectory exceeds the budget of "
                    f"{MAX_REVERSE_OVER_REVERSE_STEPS} steps "
                    "(model.MAX_REVERSE_OVER_REVERSE_STEPS); the outer grad must "
                    "transpose the whole inner reverse pass of the scan and that "
                    "trace/compile is silent and unbounded. Use jax.jvp(jax.grad(.)), "
                    "which reads 384.2 s on the same case, or reduce the trip count"
                ),
                receipt=(
                    "hist_08 2-year at np=16, killed "
                    "at 1227 s and again at 3613 s of silence (rc 137) with rank 0 at "
                    "13.06 GB and 199 GB free, both times AFTER jvp and jvp(grad) had "
                    "succeeded"
                ),
            ),
        )


def checkpointed(body: Callable) -> Callable:
    """The scan body under the per-slot checkpoint (see :data:`STEP_CHECKPOINT`).

    Args:
        body: The scan body.

    Returns:
        The body under the checkpoint.
    """
    if not STEP_CHECKPOINT:
        return body
    return jax.checkpoint(body, policy=save_solver_callbacks)


# ---- The step's derivative spellings and its DECLARED limit ---------------------------------
#
# `dt_derivative`: what the derivative does at the step's TWO roundings. The forward is MALI's under
# both (`floor` and `round` in the primal, bitwise) and the spelling changes the tangent rule alone:
# * `held` (the default): the roundings' own derivative, zero almost everywhere, so the adjoint is
#   exact for the realized schedule and holds it (`adaptive_dt_unaligned`'s docstring;
#   `test_adaptive_stepping`'s held-schedule rows).
# * `through`: the tangent passes straight through both roundings, so the derivative carries the
#   step's dependence on its CFL velocity: the exact derivative of the forward with dt unfloored,
#   evaluated on the realized schedule. It exists for a held step at a step-setting surge: where a
#   surging cell's own outflow edge sets the step, the forward drains a fixed share of the cell (dt
#   ∝ 1/u) while the held derivative carries the surge's whole sensitivity, chaining over the
#   setting steps. An inversion variant, off by default (the driver's `--dt-derivative through`);
#   absent from the traced program when off (the primal calls are the plain `jnp` ones, and that is
#   asserted). Its form is the classic straight-through `x + stop_gradient(round(x) - x)`
#   (`_through`), bitwise the rounding in the primal and the identity's derivative at every order.
#
# `dt_limit`: a DECLARED step limit beside MALI's CFL, `none` by default (MALI's step).
# `flotation_crossing` is the limit local to the flotation switch: a process that declares
# `step_limit_s` (the continuity process) names the time at which an iced dynamic cell's explicit
# update would carry it across flotation, and the step ends there; MALI's step wherever no cell
# crosses. The term enters before the floor, where MALI's own extra CFL terms enter
# (`fe_rk.F:1380-1409`, ahead of `:1435`).
#
# Both are the caller's arguments in `dt_fixed`'s shape (`forward`, `Model.run`, the driver's
# flags), never read from process state.
DT_DERIVATIVES: tuple[str, ...] = ("held", "through")
DT_LIMITS: tuple[str, ...] = ("none", "flotation_crossing")
# `dt_cfl`: what a held step over its own raw advective bound does, on a concrete schedule and under
# a trace alike (`cfl_gate`). `abort` is MALI's fixed-dt mode (`fe_rk.F:988-994`) and the fixed
# step's default; `record` returns the trajectory and refuses nothing: on the fixed step a DECLARED
# departure that needs the case's `negative_layer_rule = mali_loop` (a layer the step drains to zero
# is then MALI's loop's), and the prescribed schedule's default (MALI's own realised schedule is
# admissible by construction; a caller holding a schedule as an input asks for `abort`).
DT_CFL_RULES: tuple[str, ...] = ("abort", "record")


def _through(x: jax.Array, rounded: jax.Array) -> jax.Array:
    """The straight-through form, ``x + stop_gradient(rounded - x)``.

    The value is ``rounded`` bitwise (``rounded - x`` is exact by Sterbenz for ``x >= 1``, and for
    ``0 <= x < 1`` both terms are exact), and the derivative is the identity at every order. Not a
    ``custom_jvp``, and the order is the reason: a ``custom_jvp`` rule passes the tangent at first
    order and forward-over-reverse then differentiates the rule, whose primal is the plain ``floor``
    with derivative zero, so a Hessian-vector product lost the step's tangent in its cross terms
    while the first derivative matched.

    Args:
        x: The value.
        rounded: The rounded value.

    Returns:
        ``rounded`` with the derivative of ``x``.
    """
    return x + jax.lax.stop_gradient(rounded - x)


def _floor_s(x: jax.Array, derivative: str = "held") -> jax.Array:
    """MALI's whole-second floor (``fe_rk.F:1435``), under the step's derivative spelling.

    The primal is ``jnp.floor`` in both; ``held`` is that call.


    Args:
        x: The value.
        derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.

    Returns:
        The floor, under the derivative spelling.

    Raises:
        ValueError: If ``derivative`` is not one of ``DT_DERIVATIVES``.
    """
    if derivative == "held":
        return jnp.floor(x)
    if derivative == "through":
        return _through(x, jnp.floor(x))
    raise ValueError(f"dt_derivative must be one of {DT_DERIVATIVES}, got {derivative!r}")


def _round_s(x: jax.Array, derivative: str = "held") -> jax.Array:
    """The alignment term's whole-second rounding.

    The alignment term's whole-second rounding (:func:`adaptive_dt`), under the step's derivative
    spelling. The primal is ``jnp.round`` in both.

    Args:
        x: The value.
        derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.

    Returns:
        The rounding, under the derivative spelling.

    Raises:
        ValueError: If ``derivative`` is not one of ``DT_DERIVATIVES``.
    """
    if derivative == "held":
        return jnp.round(x)
    if derivative == "through":
        return _through(x, jnp.round(x))
    raise ValueError(f"dt_derivative must be one of {DT_DERIVATIVES}, got {derivative!r}")


def _ssp_cfl_doubled(config: "Config") -> bool:
    """MALI's SSP-RK3 doubling of the advective bound.

    MALI's 4-stage SSP-RK3 doubles the advective bound, "a CFL number of 2 is theoretically
    allowed" (``fe_rk.F:881-886``, before the CFL fraction and before the fixed-dt abort's check at
    ``:1002``). Every other integrator takes the bound as it is.

    Args:
        config: The case's configuration.

    Returns:
        Whether the bound is doubled.
    """
    return (
        getattr(config, "time_integration", "forward_euler") == "runge_kutta"
        and config.rk_order == 3
        and config.rk3_stages == 4
    )


def cfl_bound_s(
    mesh: Mesh, state: ModelState, config: "Config | None" = None
) -> "tuple[jax.Array, jax.Array]":
    """The step's raw advective bound [s].

    ``min 0.5 dc/|u|`` over MALI's per-layer velocity when the state carries layers, capped at the
    no-moving-ice number — and the entry that set it. The quantity MALI's fixed-dt mode aborts on
    (``fe_rk.F:988-994``: ``deltat > allowableAdvecDtOnProc``, the bound without the CFL fraction)
    and the per-step record `Trajectory.cfl_bound` / `.cfl_edge` carries; doubled under the 4-stage
    SSP-RK3 (:func:`_ssp_cfl_doubled`).

    Args:
        mesh: The MPAS mesh.
        state: The model state.
        config: The case's configuration, or None.

    Returns:
        The bound [s] and the entry that set it.
    """
    u = state.u_layer if state.u_layer is not None else state.u_edge
    bound = jnp.minimum(advective_cfl_max_dt(mesh, u) * SECONDS_PER_YEAR, CFL_BIG_NUMBER_S)
    if config is not None and _ssp_cfl_doubled(config):
        bound = bound * 2.0
    return bound, advective_cfl_limiting_edge(mesh, u)


def adaptive_dt_unaligned(
    mesh: Mesh,
    state: ModelState,
    config: "Config",
    derivative: str = "held",
    limit_s: "jax.Array | None" = None,
) -> jax.Array:
    """set_timestep without the force-interval alignment.

    The 'proposedDt' of ``mpas_li_time_integration_fe_rk.F:1326-1443``.

      acfl [s]   = min over edges and layers of 0.5*dc/|u_mid|, capped at
                   1e11 s where nothing moves (mpas_li_advection.F:1913-1929;
                   the cross-rank allreduce is a plain min single-process).
                   MALI loops dynamic edges only — our velocities are zeroed
                   off the dynamic set by the solve's own postprocess
                   (mpas_li_velocity.F:662,674), so those edges drop out
                   through the cap identically.
      proposed   = acfl * config_adaptive_timestep_CFL_fraction  [:1378]
      proposed   = min(proposed, config_max_adaptive_timestep)   [:1431]
      proposed   = floor(proposed) — whole seconds               [:1435]

    The DCFL / calving-CFL terms are configuration-refused (reader value constraints + the
    combination guard) until their laws exist. The face-melt term is MALI's (``:1419-1425``): under
    ``config_adaptive_timestep_include_face_melting`` with a face melt on,
    ``proposed = min(proposed, config_adaptive_timestep_faceMeltingCFL_fraction *
    faceMeltingCFLdt)``, the last face melt's bound the state carries
    (``ModelState.face_melt_cfl_s``). No growth limiter and no previous-dt dependence exist in the
    source, so dt is a pure traced function of the current state, which is what lets it live inside
    the scan body. Note the floor's consequence: d(dt)/d(u) is exactly zero almost everywhere (a
    1-second staircase), so the adjoint is exact for the realized schedule; the FD-vs-adjoint gate
    measures what probes see at second-flipping boundaries rather than assuming smooth-min noise.

    Velocity: ``state.u_layer`` (MALI's per-layer midpoint velocities) when the state carries
    layers, else the depth-averaged ``u_edge``, the weaker bound by |u_bar| <= max_l |u_l| (the
    gates feed layered fields). Units: m/yr in, seconds out.

    ``derivative`` and ``limit_s`` (the module comment above :data:`DT_DERIVATIVES`): the floor's
    tangent rule, and a DECLARED extra limit [s] min'd in before the floor exactly where MALI's own
    extra CFL terms enter (``fe_rk.F:1380-1409``, ahead of ``:1435``). ``held`` with no limit is
    MALI's proposal, call for call.

    Args:
        mesh: The MPAS mesh.
        state: The model state.
        config: The case's configuration.
        derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
        limit_s: The declared limit on the step [s], or None.

    Returns:
        The proposed step [s].
    """
    u = state.u_layer if state.u_layer is not None else state.u_edge
    acfl_s = jnp.minimum(advective_cfl_max_dt(mesh, u) * SECONDS_PER_YEAR, CFL_BIG_NUMBER_S)
    if _ssp_cfl_doubled(config):
        acfl_s = acfl_s * 2.0  # SSP-RK3's doubled bound, fe_rk.F:881-886
    proposed = jnp.minimum(acfl_s * config.adaptive_cfl_fraction, config.adaptive_max_dt)
    if (
        state.face_melt_cfl_s is not None
        and getattr(config, "front_mass_bal_grounded", "none") != "none"
        and config.adaptive_include_face_melting
    ):
        proposed = jnp.minimum(
            proposed, config.adaptive_face_melting_cfl_fraction * state.face_melt_cfl_s
        )
    if limit_s is not None:
        proposed = jnp.minimum(proposed, limit_s)
    return _floor_s(proposed, derivative)


def _force_grid_s(config: "Config") -> "np.ndarray | None":
    """The calendar force grid [s since the start].

    The calendar force grid [s since the start] (`Config.adaptive_force_boundaries_s`), or ``None``
    on the year interval's absolute grid ``k * interval``.

    Args:
        config: The case's configuration.

    Returns:
        The grid [s], or None without a calendar grid.
    """
    g = getattr(config, "adaptive_force_boundaries_s", None)
    return None if g is None else np.asarray(g, dtype=np.float64)


def _year_interval_s(config: "Config") -> float:
    """The case's force interval [s], off a calendar grid.

    A case sets ``adaptive_force_interval`` [yr] or a calendar grid (`_force_grid_s`), and the
    interval is None on a calendar grid.

    Args:
        config: The case's configuration.

    Returns:
        The interval [s].

    Raises:
        ValueError: If the case sets no interval.
    """
    if config.adaptive_force_interval is None:
        raise ValueError("adaptive_force_interval is None off a calendar force grid")
    return config.adaptive_force_interval * SECONDS_PER_YEAR


def to_next_force_s(config: "Config", t_s: "jax.Array") -> "jax.Array":
    """Seconds from ``t_s`` to the force alarm's next ring.

    The year interval's absolute grid is the arithmetic it always was; a calendar grid's next
    instant is found by search (the grid runs one instant past the stop, so a step that ends there
    has its next). Traced.

    Args:
        config: The case's configuration.
        t_s: The model time [s].

    Returns:
        The seconds to the next ring.
    """
    g = _force_grid_s(config)
    if g is None:
        interval_s = _year_interval_s(config)
        return (jnp.floor(t_s / interval_s) + 1.0) * interval_s - t_s
    gj = jnp.asarray(g)
    k = jnp.minimum(jnp.searchsorted(gj, t_s, side="right"), gj.shape[0] - 1)
    return gj[k] - t_s


def _force_interval_max_s(config: "Config") -> float:
    """The longest force interval [s]: the year interval, or a calendar grid's longest span.

    Args:
        config: The case's configuration.

    Returns:
        The longest interval [s].
    """
    g = _force_grid_s(config)
    if g is None:
        return _year_interval_s(config)
    return float(np.max(np.diff(np.concatenate([[0.0], g]))))


def force_targets_s(config: "Config", t0_s: float, n_intervals: int) -> np.ndarray:
    """The scan's ``n_intervals`` interval-closing instants after ``t0_s`` [s].

    The year interval's ``(k0 + i) * interval``, or the calendar grid's next ``n_intervals``
    instants (refused past the grid's end, which is the case's stop).

    Args:
        config: The case's configuration.
        t0_s: The start time [s].
        n_intervals: The forcing intervals.

    Returns:
        The instants [s].

    Raises:
        ValueError: If the intervals run past the case's calendar grid.
    """
    g = _force_grid_s(config)
    if g is None:
        interval_s = _year_interval_s(config)
        k0 = float(np.floor(t0_s / interval_s)) + 1.0
        return (k0 + np.arange(n_intervals, dtype=np.float64)) * interval_s
    k = int(np.searchsorted(g, t0_s, side="right"))
    if k + n_intervals > g.size:
        raise ValueError(
            f"{n_intervals} force intervals after t = {t0_s:.0f} s run past the case's calendar "
            f"grid ({g.size} instants, the last at {g[-1]:.0f} s)"
        )
    return g[k : k + n_intervals]


def adaptive_dt(
    mesh: Mesh,
    state: ModelState,
    config: "Config",
    t_seconds: jax.Array,
    derivative: str = "held",
    limit_s: "jax.Array | None" = None,
) -> jax.Array:
    """MALI's adaptive timestep, term for term.

    The unaligned proposal min'd against the seconds to the next force boundary
    (``fe_rk.F:1450-1481``: the 'adaptiveTimestepForceInterval' alarm keys off the simulation start,
    so the boundary grid is ``k * config_adaptive_timestep_force_interval``). Pure and traced;
    seconds in and out.

    **The result is a whole number of seconds, and the rounding is on the alignment term.** The
    unaligned proposal already is one (``fe_rk.F:1435`` floors it); the alignment term is a float
    difference of two large numbers, and is not. MALI has no such term: its clock is the MPAS time
    manager's integer seconds, so ``secondsToNextInterval`` is exact there by construction.
    Unrounded, the aligned step falls short of the boundary by a few 1e-8 s, physically nothing and
    structurally load-bearing: the clock leaves MALI's whole-second axis, and inside one traced scan
    no host re-quantises ``t``. So the quantum is in the law.

    Under ``derivative = "through"`` the rounding passes its tangent and the interval grid's floor
    stays a floor: the grid is not a function of the state, while ``t_seconds`` is (the sum of the
    steps before it), so an earlier step's lengthening shortens the alignment step in the derivative
    as it does in the forward.

    Args:
        mesh: The MPAS mesh.
        state: The model state.
        config: The case's configuration.
        t_seconds: The model time [s].
        derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
        limit_s: The declared limit on the step [s], or None.

    Returns:
        The step [s], aligned to the force grid.
    """
    to_next = to_next_force_s(config, t_seconds)
    unaligned = adaptive_dt_unaligned(mesh, state, config, derivative, limit_s)
    return _round_s(jnp.minimum(unaligned, to_next), derivative)


def adaptive_head(
    mesh: Mesh,
    config: "Config",
    state: ModelState,
    controls: "Controls | None",
    processes: "tuple[Process, ...]",
    t_seconds: "float | jax.Array",
    after_solve: "Callable[[ModelState], ModelState] | None" = None,
    dt_fixed_s: "float | ArrayLike | None" = None,
    dt_derivative: str = "held",
    dt_limit: str = "none",
) -> "tuple[jax.Array, ArrayLike, ModelState, tuple[Process, ...], tuple[jax.Array, jax.Array]]":
    """The scan body's step HEAD.

    Hoist the velocity process, apply ``after_solve`` to its output if one is given (the cold-start
    projection, first step only: :func:`cold_start_split`), then read the CFL off the refreshed
    state.

    Returns ``(dt_seconds, proposed_seconds, state, remaining_processes, record)``.
    ``proposed_seconds`` is the UNALIGNED proposal, on which ``postflight_adaptive`` mirrors MALI's
    min-step hard error (``fe_rk.F:1440-1443``, checked BEFORE alignment there and here). ``record``
    is ``(cfl_bound_s, cfl_edge)``: the step's raw advective bound and the entry that set it
    (:func:`cfl_bound_s`), the per-step record every mode carries and the quantity MALI's fixed-dt
    abort reads. Every quantity is traced: there is one execution path and it is the scan's, so
    nothing here reads a value on the host.

    The velocity-refreshing process is hoisted ahead of the CFL read, and it is MALI's own order
    rather than a convenience. ``prepare_advection`` is the first thing a MALI step does and it is
    what sets ``deltat`` (``fe_rk.F:258-261``); the ``normalVelocity`` it reads was solved at the
    end of the previous step, after that step's advection and calving (``fe_rk.F:639``), i.e. At
    this geometry. Our composed tuple draws the step boundary one process earlier (the solver leads
    the step, :func:`compose`), so reading the CFL off the carried state would use the velocity
    solved at the previous geometry: the same rule on a different schedule, and the schedule sets
    the trajectory, so every interval split differently from MALI's runs apart from it.

    A velocity process is a pure diagnostic of the state (no velocity factory reads ``dt`` or
    ``t``), which is exactly what makes the hoist legal; ``refreshes_velocity`` is the declaration
    of that, checked by :func:`compose` and by ``tests/unit/test_adaptive_stepping.py``. With no
    solver in the tuple (``compose(solver=None)``, a prescribed velocity field) there is nothing to
    hoist and the carried velocity is the current one.

    ``dt_fixed``: the optimizer's fixed step [s], traced and never differentiated, replaces the CFL
    proposal and is aligned to the force-interval grid exactly as MALI's proposal is, so every
    interval still closes on its instant: MALI's own fixed-dt mode, the step set by the caller from
    each walk's CFL record. ``None`` is MALI's adaptive rule, the default path.

    ``dt_derivative`` / ``dt_limit``: the step's derivative spelling and its declared limit (the
    module comment above :data:`DT_DERIVATIVES`). A limit is asked of the remaining processes (the
    one that declares ``step_limit_s(mesh, config, state, controls, t_yr, kind) -> seconds`` is the
    equation whose update crosses the switch, the continuity process) and the smallest answer enters
    the proposal before the floor; a limit nobody declares is refused rather than silently absent.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        controls: The controls.
        processes: The composed processes.
        t_seconds: The model time [s].
        after_solve: The cold-start projection applied to the solve's state, or None.
        dt_fixed_s: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        dt_derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
        dt_limit: The adaptive step's declared limit: one of ``DT_LIMITS``.

    Returns:
        The step [s], the unaligned proposal [s], the state, the remaining processes and the step's
        CFL record.
    """
    t_yr = t_seconds / SECONDS_PER_YEAR
    if processes and getattr(processes[0], "refreshes_velocity", False):
        state = processes[0](mesh, config, state, controls, 0.0, cast("jax.Array", t_yr))
        if after_solve is not None:
            # The cold-START projection, between MALI's :819 and its :258 — see
            # `cold_start_split`: the startup solve sees the state as read, the
            # projections fire on its output, and the CFL is read after both.
            state = after_solve(state)
        rest = tuple(processes[1:])
    else:
        rest = tuple(processes)
    t_s = jnp.asarray(t_seconds)
    record = cfl_bound_s(mesh, state, config)
    if dt_fixed_s is not None:
        to_next = to_next_force_s(config, t_s)
        return jnp.round(jnp.minimum(dt_fixed_s, to_next)), dt_fixed_s, state, rest, record
    limit_s = None
    if dt_limit != "none":
        asked = [
            p.step_limit_s(mesh, config, state, controls, t_yr, dt_limit)
            for p in rest
            if hasattr(p, "step_limit_s")
        ]
        if not asked:
            raise NotImplementedError(
                f"dt_limit={dt_limit!r}: no process in the composed tuple declares "
                "`step_limit_s` — the limit is the continuity process's, and a tuple "
                "without it has nothing that crosses flotation"
            )
        limit_s = asked[0]
        for other in asked[1:]:
            limit_s = jnp.minimum(limit_s, other)
    proposed_s = adaptive_dt_unaligned(mesh, state, config, dt_derivative, limit_s)
    dt_s = adaptive_dt(mesh, state, config, t_s, dt_derivative, limit_s)
    return dt_s, proposed_s, state, rest, record


def _booked(
    process: "Process",
    mesh: Mesh,
    config: "Config",
    state: ModelState,
    controls: "Controls | None",
    dt: "float | jax.Array",
    t: "float | jax.Array",
) -> ModelState:
    """``process`` applied to ``state``, its removal booked where it declares one.

    A front process declaring ``books_as = "calving"`` adds the thickness it removed to the step's
    ``calvingThickness`` and the thickness it added to ``restoreThickness`` (MALI's own books: every
    removal adds the column it takes, `mpas_li_calving.F:646`, `:4330`, `:4563`; the restored
    front's addition, `:613`), and ``"face_melt"`` records its ablation as ``faceMeltingThickness``.
    A plain call when no stream reads the books, so the step's program is unchanged there.

    Args:
        process: The process.
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        controls: The controls, or None.
        dt: The step [yr].
        t: The model time [yr].

    Returns:
        The state after the process.

    Raises:
        ValueError: If the process books as other than calving or face melt.
    """
    kind = getattr(process, "books_as", None)
    if state.diagnostics is None or kind is None:
        return process(mesh, config, state, controls, dt, t)
    before = state.H
    new = process(mesh, config, state, controls, dt, t)
    if kind == "calving":
        return new.with_diagnostics(
            calvingThickness=jnp.maximum(before - new.H, 0.0),
            restoreThickness=jnp.maximum(new.H - before, 0.0),
            add=True,
        )
    if kind == "face_melt":
        return new.with_diagnostics(faceMeltingThickness=before - new.H, add=True)
    raise ValueError(f"books_as must be 'calving' or 'face_melt', got {kind!r}")


def cold_start_split(
    processes: "tuple[Process, ...]", t0: float
) -> "tuple[tuple[Process, ...], tuple[Process, ...]]":
    """Where MALI's init-time front maintenance fires.

    After the startup velocity solve, MALI's own order read at the source, not the obvious one.

    ``mpas_li_core.F:816-843``, cold init: the initial velocity solve runs first, on the state as
    read (:819, ``li_velocity_solve`` with ``solveVelo=.true.``); THEN ``li_calve_ice`` runs with
    ``deltat`` forced to 0 (:832-843, ``.not. config_do_restart``). The source says why in place:
    *"during a timestep, calving occurs before velocity, but because many calving laws require
    velocity-related fields, it needs to be called after velocity here."* The first timestep then
    reads its ``deltat`` from THAT velocity and advects with it (``fe_rk.F:258``); the next solve is
    the end-of-step one after the first step's own calving (:639). So MALI's first step moves ice
    with a velocity solved on a geometry that still carries the icebergs its init removed, and MALI
    is the reference.

    Our step leads with the solver (:func:`compose`), so "after the startup solve" is "inside the
    first step, after its head". Applying the projections to ``state0`` before the scan would have
    the first head solve the post-removal geometry, which moves the front cells beside an
    init-removed cell; the schedule is the same in both orders, so a schedule comparison cannot see
    it.

    Returns ``(at_init, after_first_solve)``, the flagged processes placed: exactly one is non-empty
    on a cold start. With no velocity-refreshing process leading the tuple there is nothing to order
    against and the projections fire on ``state0`` before the scan (a prescribed velocity field, or
    a front-only tuple such as ``test_front``'s zero-step row). A resumed run (``t0 > 0``) applies
    none: the checkpoint already carries the cleaned state (the ``.not. config_do_restart`` guard).

    Args:
        processes: The composed processes.
        t0: The start time [yr].

    Returns:
        The processes MALI applies at init, and the rest.
    """
    if t0 != 0.0:
        return (), ()
    flagged = tuple(p for p in processes if getattr(p, "applies_at_init", False))
    if not flagged:
        return (), ()
    leads = bool(processes) and bool(getattr(processes[0], "refreshes_velocity", False))
    return ((), flagged) if leads else (flagged, ())


def _apply_at_init(
    mesh: Mesh,
    config: "Config",
    state: ModelState,
    controls: "Controls | None",
    flagged: "tuple[Process, ...]",
    t0: float,
    booked: bool = False,
) -> ModelState:
    """``li_calve_ice`` at ``dt = 0``: the flagged processes, in tuple order.

    ``booked`` (the startup record's, :func:`_forward_startup`) books their removals as MALI's
    startup output does (its init ``calvingThickness``, read with ``deltat = config_dt`` by
    globalStats' first record); the first step's own projection does not, since MALI zeroes the
    books at step 1's start (``fe_rk.F:210``).

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        controls: The controls, or None.
        flagged: The processes MALI applies at a cold start's init.
        t0: The start time [yr].
        booked: Whether the removals are booked.

    Returns:
        The state after the flagged processes.
    """
    for process in flagged:
        if booked:
            state = _booked(process, mesh, config, state, controls, 0.0, t0)
        else:
            state = process(mesh, config, state, controls, 0.0, t0)
    return state


def after_first_solve(
    mesh: Mesh,
    config: "Config",
    state: ModelState,
    controls: "Controls | None",
    flagged: "tuple[Process, ...]",
    t0: float,
    is_first: "bool | jax.Array",
) -> ModelState:
    """The cold-start projection inside the step body, on the first step only.

    ``is_first`` is TRACED (``t == t0`` on the scan's own clock) and the projection rides a
    ``lax.cond``, which executes one branch: no later step pays for it, and a padded slot stays
    exactly inert.

    And the first step's transport velocity is re-masked after it: :func:`remask_after_init`. The
    startup record (``_forward_startup``) calls :func:`_apply_at_init` alone, since MALI's startup
    ``normalVelocity`` is not re-masked.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        controls: The controls, or None.
        flagged: The processes MALI applies at a cold start's init.
        t0: The start time [yr].
        is_first: Whether the step is the run's first.

    Returns:
        The state, projected on the first step only.
    """
    if not flagged:
        return state

    def init(s: "ModelState") -> "ModelState":
        s = _apply_at_init(mesh, config, s, controls, flagged, t0)
        return remask_after_init(mesh, config, s, flagged)

    return jax.lax.cond(is_first, init, lambda s: s, state)


def remask_after_init(
    mesh: Mesh, config: "Config", state: ModelState, flagged: "tuple[Process, ...]"
) -> ModelState:
    """MALI's first step after its init removal transports on the post-removal edges.

    MALI's first step after its init removal transports on the post-removal edges (the source read):
    ``li_calve_ice`` at dt 0 (``mpas_li_core.F:832-843``) recomputes the masks after its removals
    (``mpas_li_calving.F:212``, ``:328-346``), an edge is dynamic when either of its cells is
    (``mpas_li_mask.F:654-660``), and the first step's ``li_layer_normal_velocity`` zeroes the layer
    velocity off those edges (``mpas_li_advection.F:1925-1946``) before the advective CFL is read
    from it (``fe_rk.F:834``). The head's velocity was masked on the as-read state, so without this
    an edge whose only dynamic cell the removal emptied keeps its velocity, and a sub-dynamic
    neighbour's ice crosses it into a cell MALI holds empty.

    The transport's velocity is re-masked (``u_layer`` when the state carries layers, MALI's
    ``layerNormalVelocity``, else ``u_edge``, the depth-averaged form's) and ``u_edge`` stays the
    head's otherwise, as MALI's ``normalVelocity`` does. The dynamic bit is the one the init
    processes declare (``front_geometry.declares_dynamic_bit``: their own bed and adjacency); a
    flagged process declaring none is refused, never skipped. The SSP-RK step re-masks again on its
    own face-melted state (:func:`ssp_rk_process`), a superset of these zeros.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        flagged: The processes MALI applies at a cold start's init.

    Returns:
        The state with its edges remasked.
    """
    bits = [getattr(p, "dynamic_bit", None) for p in flagged]
    rules = [b for b in bits if b is not None]
    if not rules:
        raise NotImplementedError(
            "a process applied at a cold start declares no `dynamic_bit`: MALI re-masks the first "
            "step's transport velocity after li_calve_ice (mpas_li_mask.F:654-660), and the bit it "
            "reads is the init processes' own "
            "(parameterizations.front_geometry.declares_dynamic_bit)"
        )
    from jaxmali.mesh.operators import edge_cells_values

    dyn_e = jnp.any(edge_cells_values(mesh, rules[0](state.H, config)), axis=1)
    if state.u_layer is not None:
        return state.with_(u_layer=jnp.where(dyn_e[None, :], state.u_layer, 0.0))
    return state.with_(u_edge=jnp.where(dyn_e, state.u_edge, 0.0))


def _preflight_cfl(mesh: Mesh, state0: ModelState, dt: float) -> None:
    """The advective-CFL admissibility pre-flight.

    MALI treats a violation as a hard ERROR (``mpas_li_time_integration_fe_rk.F:988-994``). Checked
    on ``state0``'s velocity when it is concrete: a zero-velocity cold start carries no
    admissibility information (bound = inf, vacuously passes), and under a trace the bound is
    data-dependent, so the check skips. A held step's abort under a trace is :func:`cfl_gate`'s, and
    the adaptive step is below the bound by construction.

    Args:
        mesh: The MPAS mesh.
        state0: The start state.
        dt: The step, in the velocity's time unit.

    Raises:
        ValueError: If ``dt`` exceeds the advective bound at ``state0``.
    """
    u = state0.u_edge
    if u is None or isinstance(u, jax.core.Tracer):
        return
    try:
        bound = float(advective_cfl_max_dt(mesh, u))
    except jax.errors.ConcretizationTypeError:
        # An enclosing jit stages even concrete-operand ops: the bound is not host-readable inside
        # any dynamic trace, so the pre-flight is host-only by design.
        return
    if dt > bound:
        raise ValueError(
            f"dt = {dt} exceeds the advective CFL bound {bound:.6g} on the "
            "initial state (units follow u_edge; m/yr velocities give years) "
            "— MALI aborts on this violation (fe_rk.F:988-994). Reduce dt "
            "or step adaptively (config_adaptive_timestep)."
        )


class RunResult(NamedTuple):
    """The final state of `run` and the ice volume after each step."""

    state: ModelState  # final state
    volume: jax.Array  # (n_steps,) total ice volume time series


def run(
    mesh: Mesh,
    velocity_fn: Callable[[Mesh, ModelState], jax.Array],
    state0: ModelState,
    smb: jax.Array,
    dt: float,
    n_steps: int,
) -> RunResult:
    """Advance ``n_steps`` of (velocity diagnosis -> mass continuity).

    ``velocity_fn(mesh, state) -> u_edge`` is any :class:`VelocitySolver`-shaped callable: a
    velocity node, or a prescribed field for testing.

    Args:
        mesh: The MPAS mesh.
        velocity_fn: The velocity, ``velocity_fn(mesh, state)``.
        state0: The start state.
        smb: The surface mass balance per cell.
        dt: The step, in the velocity's time unit.
        n_steps: The steps.

    Returns:
        The final state and the volume after each step.
    """
    _preflight_cfl(mesh, state0, dt)

    def step(state: ModelState, _: None) -> "tuple[ModelState, jax.Array]":
        u = velocity_fn(mesh, state)
        h_new = continuity_step(mesh, state.H, u, smb, dt)
        new_state = state.with_(H=h_new, u_edge=u)
        return new_state, jnp.sum(h_new * mesh.area_cell)

    final_state, volume = jax.lax.scan(step, state0, None, length=n_steps)
    return RunResult(state=final_state, volume=volume)


# ---- the composable step -------------------------------------------------------
#
# A process is ``(mesh, config, state, controls, dt, t) -> ModelState``; the step folds a tuple of
# them in order (velocity diagnosis, then transport, then front maintenance). Adding a process is
# passing a longer tuple; ``forward`` is not edited. ``t`` is the step's START time [yr]:
# time-varying forcing needs it, and restart needs ``t0`` for the same reason. Trajectory
# observation is exposed as a caller-supplied observable because final-state-only observation is
# rank-deficient for inversion, a property of the forward map.

# (mesh, config, state, controls, dt [yr], t [yr]); dt and t are scalars, Python or traced
Process = Callable[[Mesh, Any, ModelState, Any, Any, Any], ModelState]


class Trajectory(NamedTuple):
    """A stepped run's final state and its per-step record."""

    state: ModelState  # final state
    observed: Any  # (n_slots, ...) pytree of the per-step observable, scan-stacked
    dts: Any = None  # adaptive/prescribed: the realized dt schedule [yr], scan-stacked
    # ---- The comparison instants are the MODEL'S ------------------------------------
    # The per-step end times [yr], accumulated in whole seconds, MALI's own dt quantum, so a
    # prescribed axis and an adaptive one are the same axis and the annual instants coincide
    # exactly. Filled by every stepping mode that has a schedule, so a caller never has to define
    # the axis itself; `None` only on the fixed-dt path, which has no `dts` either. The model's time
    # axis is the model's, not a caller's.
    t_ends: Any = None
    # The realised steps-per-interval, one entry per forcing interval — an array
    # of shape (n_intervals,) on the adaptive path, because the count is
    # data-dependent and must stay traceable. A caller reads `int(...)` of it.
    steps_per_interval: Any = ()
    # ---- The padding mask ------------------------------------------------------------
    # `True` where the slot took a step, `False` where the forcing interval had already closed and
    # `lax.cond` held the state. The schedule arrays are padded to the compiled capacity (see
    # DEFAULT_STEP_CAPACITY), so `dts`, `t_ends` and `observed` carry `n_intervals * capacity`
    # entries of which `live` selects the realised ones. Dead entries are exact repeats: dt = 0, the
    # interval's end time, and the unchanged observable.
    live: Any = None
    # The per-forcing-interval observable — `observe_interval`'s output at each
    # interval's closing instant, stacked (n_intervals, ...). These are MALI's
    # own record instants (`config_adaptive_timestep_force_interval`), which is
    # why the model emits them rather than a caller re-deriving them from a
    # per-step stack it would first have to make big enough to hold them.
    interval_observed: Any = None
    # ---- The per-step CFL RECORD -----------------------------------------------------
    # Each step's raw advective bound [yr] (`min 0.5 dc/|u|`, the fraction not applied, capped at
    # the no-moving-ice number) read off the velocity the step advected with, and the entry that set
    # it (`advective_cfl_limiting_edge`: `level * n_edges + edge` on a layered velocity, the edge on
    # a depth-averaged one; -1 on a dead slot). Filled by the adaptive and the prescribed modes,
    # `None` on the fixed-dt and startup paths. It is what MALI's fixed-dt abort (`fe_rk.F:988-994`)
    # is checked against.
    cfl_bound: Any = None
    cfl_edge: Any = None
    # ---- The abort's stop ------------------------------------------------------------
    # Per forcing interval, whether the fixed step's abort has stopped the walk by that interval's
    # close (`stops_at_violation`): its slots after the first violating step are dead, so the
    # interval does not close, and the abort refuses the walk. `None` on every program that cannot
    # stop. :func:`unclosed_intervals` reads it, so a caller's closure check under a trace is the
    # model's rule, not a second copy of it.
    stopped: Any = None


def _given(**options: "tuple[Any, Any]") -> "dict[str, Any]":
    """The keyword arguments a caller sets: each option whose value is not its default.

    A callee's own default then stands for every option left at it, so the call is the one a caller
    passing only the set options makes.

    Args:
        **options: Each option's ``(value, default)``.

    Returns:
        The options whose value is not the default, by name.
    """
    return {k: v for k, (v, default) in options.items() if not _is_default(v, default)}


def _is_default(value: object, default: object) -> bool:
    """Tell whether an option's value is its default: the same object, or an equal string or flag.

    Args:
        value: The option's value.
        default: Its default.

    Returns:
        True when the value is the default.
    """
    if value is default:
        return True
    return isinstance(value, (str, bool)) and type(value) is type(default) and value == default


def stops_at_violation(dt_fixed: "float | ArrayLike | None", dt_cfl: str) -> bool:
    """Whether a program stops at its first step over its own raw advective bound.

    The fixed step under MALI's abort (`fe_rk.F:988-994`), and no other program. The one copy of the
    predicate: the scan carries the stop under it, and the gate refuses under it.

    Args:
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.

    Returns:
        Whether the program stops.
    """
    return dt_fixed is not None and dt_cfl == "abort"


def unclosed_intervals(
    spans_s: "np.ndarray", interval_s: "ArrayLike", stopped: "jax.Array | None" = None
) -> np.ndarray:
    """The interval-closure rule, one copy.

    The forcing intervals whose live steps do not sum to the interval (``spans_s`` [s], 1 ms in
    whole seconds) because the compiled step capacity left them short, except where the abort had
    stopped the walk (``stopped``, `Trajectory.stopped`): that walk's interval is short by the stop,
    and the abort refuses it. The post-flight reads it on a concrete schedule; a caller under a
    trace reads it on the trajectory's own arrays. Returns the indices. ``interval_s`` is the one
    interval or (a calendar's force grid) each interval's own span; the post-flight hands it the
    latter on a 'gregorian' month grid.

    Args:
        spans_s: Each forcing interval's span [s].
        interval_s: The one interval [s], or each interval's own span.
        stopped: Whether each interval's walk stopped at an abort, or None.

    Returns:
        The unclosed intervals' indices.
    """
    want = np.asarray(interval_s, dtype=np.float64)
    short = np.abs(np.asarray(spans_s, dtype=np.float64) - want) > 1.0e-3
    if stopped is not None:
        short &= ~np.asarray(stopped).astype(bool)
    return np.flatnonzero(short)


def _preflight_adaptive(
    mesh: Mesh, state0: ModelState, config: "Config", capacity: int, t0_s: float
) -> None:
    """The compiled-capacity premise, checked up front on a concrete state0.

    The compiled-capacity premise, checked up front on a concrete state0 (the guard side): the scan
    compiles ``capacity`` slots per forcing interval, so the unaligned CFL step at state0 must close
    an interval in **at most** that many. A zero-velocity state0 carries no admissibility
    information (the bound is the cap) and a traced state skips; the post-flight validates the
    realized schedule.

    **The premise is an inequality.** With a capacity and ``lax.cond``-skipped padding an
    over-estimate is free (a dead slot costs no velocity solve), so the guard only has to exclude an
    under-estimate. An equality on a predicted count would refuse a run whose aligned schedule
    closes an interval in fewer steps than the count predicted from the interval's first state,
    after the solves were paid for.

    It protects gradient validity: at a step-count boundary the schedule discontinuity is a whole
    step per interval, which the adjoint cannot see (d(dt)/d(state) is zero a.e. through the floor).
    The capacity does not have to be guessed exactly.

    Args:
        mesh: The MPAS mesh.
        state0: The start state.
        config: The case's configuration.
        capacity: The compiled step capacity: slots per forcing interval.
        t0_s: The start time [s].

    Raises:
        ValueError: If the step at ``state0`` needs more slots than ``capacity``.
    """
    u = state0.u_edge
    if u is None or isinstance(u, jax.core.Tracer):
        return
    try:
        dt0 = float(adaptive_dt_unaligned(mesh, state0, config))
        moving = bool(jnp.max(jnp.abs(u)) > 0.0)
    except jax.errors.ConcretizationTypeError:
        return
    if not moving:
        return
    interval_s = _force_interval_max_s(config)
    import math

    needed = math.ceil(interval_s / dt0)
    if needed > capacity:
        raise ValueError(
            f"the compiled step capacity is {capacity} but the CFL step at "
            f"state0 ({dt0:.0f} s) needs {needed} steps to close a "
            f"{interval_s:.0f} s force interval — raise it to at least "
            f"{needed} (model.DEFAULT_STEP_CAPACITY). A dead slot costs no "
            "velocity solve, so the capacity is an upper bound to be set "
            "generously, not a count to be predicted"
        )


def _preflight_fixed(
    dt_fixed: "float | ArrayLike | None", config: "Config", capacity: float
) -> None:
    """The fixed step's capacity premise.

    ``ceil(interval / dt)`` slots close an interval, so that many must be compiled; and the step is
    MALI's whole second at or above ``config_min_adaptive_timestep``. A traced ``dt_fixed`` skips:
    the caller checks it on the host, and the post-flight checks the closure.

    Args:
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        config: The case's configuration.
        capacity: The compiled step capacity: slots per forcing interval.

    Raises:
        ValueError: If ``dt_fixed`` is not one value or a pair, is not finite or is below the least
            step, or needs more slots than ``capacity``.
    """
    if isinstance(dt_fixed, jax.core.Tracer):
        return
    import math

    pair = np.asarray(dt_fixed, dtype=np.float64).reshape(-1)
    if pair.size not in (1, 2):
        raise ValueError(
            f"dt_fixed is a held step or an (opening, held) pair, got {pair.size} values"
        )
    dt = float(pair[-1])
    interval_s = _force_interval_max_s(config)
    min_dt = float(getattr(config, "adaptive_min_dt", 0.0) or 0.0)
    for v in pair:
        if not (math.isfinite(float(v)) and float(v) >= max(min_dt, 1.0)):
            raise ValueError(
                f"dt_fixed must be finite and >= {max(min_dt, 1.0):.0f} s, got {float(v)!r}"
            )
    needed = math.ceil(interval_s / dt - 1e-9)
    if pair.size == 2:
        # the opening step, then the held step, the opening interval closed by its remainder
        opening = min(float(pair[0]), dt)
        needed = max(needed, 1 + math.ceil((interval_s - opening) / dt - 1e-9))
    if needed > capacity:
        raise ValueError(
            f"the compiled step capacity is {capacity} but dt_fixed = {dt:.0f} s needs "
            f"{needed} steps to close a {interval_s:.0f} s force interval"
        )


def held_step_s(
    dt_fixed: "float | ArrayLike", t_s: "float | jax.Array", t0_s: float
) -> "ArrayLike":
    """The held step one slot asks for.

    A scalar ``dt_fixed`` is every slot's step, the program unchanged. A pair ``(opening, held)`` is
    the walk's opening step at its first slot (``t_s == t0_s``, the whole-second clock the
    cold-start hook keys on), never longer than the held step, and the held step at every other
    slot. The head aligns each to the force grid, so the opening interval closes with a remainder
    step, as MALI closes an interval after a short step.

    Args:
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        t_s: The slot's start [s].
        t0_s: The start time [s].

    Returns:
        The step [s].
    """
    if jnp.ndim(dt_fixed) == 0:
        return dt_fixed
    pair = cast("jax.Array", dt_fixed)
    return jnp.where(t_s == t0_s, jnp.minimum(pair[0], pair[1]), pair[1])


#: MALI's fixed-dt CFL abort, as a message prefix a walk's refusal map can name
#: (`inversion.walks.STATE_REFUSALS`): a held step above the step's own advective bound is a state
#: the forward refuses, as MALI's does.
CFL_VIOLATION = "Advective CFL violation"


def fixed_step_s(config: "Config", n: int) -> float:
    """MALI's fixed-dt step at ``n`` steps per forcing interval [s].

    ``ceil(interval / n)`` whole seconds, so ``n`` steps close every interval with no remainder
    step. It is the step a caller declaring n asks the model for (``dt_fixed``; the driver's
    `--dt-fixed-n`): the model states the step, the driver does not compute one.
    `inversion.walks.FixedStep.dt_s` is the same expression on its own ``n``.

    Args:
        config: The case's configuration.
        n: The steps per forcing interval.

    Returns:
        The step [s].
    """
    if _force_grid_s(config) is not None:
        raise NotImplementedError(
            "fixed_step_s: a calendar force grid has intervals of different lengths, so n steps "
            "per interval names no single step"
        )
    return float(math.ceil(_year_interval_s(config) / int(n)))


def cfl_violations(
    dts_s: "np.ndarray | jax.Array",
    cfl_bound_s: "np.ndarray | jax.Array | None",
    live: "np.ndarray | jax.Array | None" = None,
) -> np.ndarray:
    """The steps a held schedule took ABOVE their own advective bound.

    MALI's fixed-dt mode checks every step's ``deltat`` against ``allowableAdvecDtOnProc`` (the raw
    bound, the CFL fraction not applied) and a step above it is a hard ERROR (``fe_rk.F:988-994``).
    Returns the flat indices of the live steps where ``dt > bound``; the host-side read a traced
    caller makes on `Trajectory.dts` / `.cfl_bound` (both in years), since the scan's own
    post-flight skips under a trace.

    Args:
        dts_s: Each slot's step [s].
        cfl_bound_s: Each slot's raw advective bound [s], or None.
        live: Whether each slot took a step.

    Returns:
        The violating steps' indices.
    """
    d = np.asarray(dts_s, dtype=np.float64).reshape(-1)
    b = np.asarray(cfl_bound_s, dtype=np.float64).reshape(-1)
    m = np.ones(d.shape, bool) if live is None else np.asarray(live).astype(bool).reshape(-1)
    return np.flatnonzero(m & (d > b))


def _postflight_cfl_abort(
    dts_s: "np.ndarray | jax.Array",
    cfl_bound_s: "np.ndarray | jax.Array | None",
    live: "np.ndarray | jax.Array | None",
    where: str,
) -> None:
    """MALI's fixed-dt abort on a concrete schedule.

    MALI's fixed-dt abort on a concrete schedule (skips under a trace): the held step —
    ``dt_fixed``'s or a prescribed one — may not exceed the step's own raw advective bound
    (:func:`cfl_violations`). The adaptive rule needs no such check: its step is ``fraction x`` that
    bound by construction.

    Args:
        dts_s: Each slot's step [s].
        cfl_bound_s: Each slot's raw advective bound [s], or None.
        live: Whether each slot took a step.
        where: The schedule's name in the refusal.

    Raises:
        ValueError: If a live step exceeds its own advective bound.
    """
    if isinstance(dts_s, jax.core.Tracer) or isinstance(cfl_bound_s, jax.core.Tracer):
        return
    bad = cfl_violations(dts_s, cfl_bound_s, live)
    if bad.size:
        d = np.asarray(dts_s, dtype=np.float64).reshape(-1)
        b = np.asarray(cfl_bound_s, dtype=np.float64).reshape(-1)
        k = int(bad[0])
        raise ValueError(
            f"{CFL_VIOLATION}: the {where} step {k} ({d[k]:.0f} s) exceeds the step's own "
            f"advective bound ({b[k]:.0f} s, ratio {d[k] / b[k]:.3f}) on {bad.size} step(s) — "
            "MALI's fixed-dt hard error (mpas_li_time_integration_fe_rk.F:988-994). Step "
            "shorter, or step adaptively"
        )


def cfl_gate(
    pieces: tuple,
    abort_args: tuple,
    record_args: tuple,
    *,
    abort: bool,
    record: "Callable[..., None] | None",
    where: str,
) -> tuple:
    """MALI's fixed-dt abort under a trace, and the step's record handed to its caller.

    ``pieces`` (the trajectory's state and observations) are made data-dependent on a host check of
    the scan's own record, so every derivative of them reads the check's value. ``abort_args`` is
    ``(dts_s, live, cfl_s)`` in seconds, what :func:`_postflight_cfl_abort` decides on: under
    ``abort`` it refuses BEFORE any backward runs, so a NaN there cannot fire first. ``record_args``
    is the same arrays the returned `Trajectory` carries (``.dts`` / ``.live`` / ``.cfl_bound``,
    years, computed once in the graph), handed to ``record``: a conversion on the host instead
    differs by an ulp, since XLA multiplies by the constant's reciprocal. The record enters without
    a derivative, only floating leaves are touched, and ``x * (1 + 0.0)`` is ``x`` bitwise, so where
    the check passes nothing moves.

    Args:
        pieces: The trajectory's state and observations.
        abort_args: The steps, liveness and bounds the abort decides on [s].
        record_args: The steps, liveness and bounds the trajectory carries [yr].
        abort: Whether a step over its bound refuses the run.
        record: The caller's hook for the step's own record, or None.
        where: The schedule's name in the refusal.

    Returns:
        ``pieces``, data-dependent on the check.
    """

    def check(
        d: "np.ndarray",
        lv: "np.ndarray",
        c: "np.ndarray",
        d_yr: "np.ndarray",
        lv_f: "np.ndarray",
        c_yr: "np.ndarray",
    ) -> "np.float64":
        if record is not None:
            record(np.asarray(d_yr), np.asarray(lv_f).astype(bool), np.asarray(c_yr))
        if abort:
            _postflight_cfl_abort(np.asarray(d), np.asarray(c), np.asarray(lv), where)
        return np.float64(0.0)

    rec = [jax.lax.stop_gradient(jnp.asarray(a)) for a in (*abort_args, *record_args)]
    chk = jax.pure_callback(check, jax.ShapeDtypeStruct((), jnp.float64), *rec)
    one = 1.0 + jax.lax.stop_gradient(chk)
    return jax.tree.map(
        lambda a: a * one if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, pieces
    )


def _cfl_rule(dt_cfl: "str | None", config: "Config", *, fixed: bool) -> str:
    """The step's CFL rule.

    The step's CFL rule (:data:`DT_CFL_RULES`): the mode's own default when ``None`` (the fixed step
    aborts, a prescribed schedule records), and the fixed step's ``record`` REFUSED unless the case
    declares `negative_layer_rule = mali_loop`.

    Args:
        dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.
        config: The case's configuration.
        fixed: Whether the step is held.

    Returns:
        The rule.

    Raises:
        ValueError: If ``dt_cfl`` is not one of ``DT_CFL_RULES``, or ``'record'`` is held without
            MALI's loop for a negative layer.
    """
    rule = ("abort" if fixed else "record") if dt_cfl is None else dt_cfl
    if rule not in DT_CFL_RULES:
        raise ValueError(f"dt_cfl must be one of {DT_CFL_RULES}, got {rule!r}")
    if fixed and rule == "record" and getattr(config, "negative_layer_rule", None) != "mali_loop":
        raise ValueError(
            "dt_cfl='record' steps past MALI's fixed-dt CFL refusal, where a layer can reach zero "
            "or below: the case must declare `negative_layer_rule = mali_loop` in its "
            "namelist.jaxmali (and as a departure in derivation.jaxmali)"
        )
    return rule


def postflight_adaptive(
    dts_s: jax.Array,
    proposed_s: jax.Array,
    live: jax.Array,
    config: "Config",
    capacity: int,
    cfl_bound_s: "jax.Array | None" = None,
    fixed: bool = False,
    stopped: "jax.Array | None" = None,
    spans_s: "np.ndarray | None" = None,
) -> None:
    """Check the adaptive premise along the returned schedule.

    The premise held along the trajectory, validated on the returned schedule when it is concrete
    (skips under a trace).

    Three claims, and the first is the one the capacity buys:

    1. **every forcing interval CLOSED**: its live steps sum exactly to the interval in whole
       seconds. An interval that did not close is the capacity being too small, and the message says
       by how much;
    2. MALI's min-step hard error, mirrored on the unaligned proposal exactly as the source checks
       it (``fe_rk.F:1440-1443``, before alignment) and on LIVE slots only: a padded slot proposes
       nothing;
    3. no LIVE step collapsed to zero. A zero-length live step would mean the alignment landed on
       the boundary and the liveness test did not see it.

    And a fourth on the fixed step alone (``fixed``): MALI's CFL abort,
    ``dt > the step's own raw advective bound`` (:func:`_postflight_cfl_abort`).

    ``dts_s`` and friends are ``(n_intervals, capacity)``.

    Args:
        dts_s: Each slot's step [s].
        proposed_s: Each slot's unaligned proposal [s].
        live: Whether each slot took a step.
        config: The case's configuration.
        capacity: The compiled step capacity: slots per forcing interval.
        cfl_bound_s: Each slot's raw advective bound [s], or None.
        fixed: Whether the step is held.
        stopped: Whether each interval's walk stopped at an abort, or None.
        spans_s: Each forcing interval's span [s].

    Raises:
        ValueError: If a proposal falls below the least step, a live step collapses to zero, or an
            interval does not close.
    """
    if isinstance(dts_s, jax.core.Tracer):
        return
    if fixed and cfl_bound_s is not None:
        _postflight_cfl_abort(dts_s, cfl_bound_s, live, "fixed")
    d = np.asarray(dts_s)
    p = np.asarray(proposed_s)
    m = np.asarray(live).astype(bool)
    # the year interval, or each calendar interval's own span
    interval_s = _year_interval_s(config) if spans_s is None else spans_s
    if m.any() and (p[m] < config.adaptive_min_dt).any():
        raise ValueError(
            f"proposed dt fell below config_min_adaptive_timestep "
            f"({p[m].min():.0f} < {config.adaptive_min_dt:.0f} s) — MALI's hard "
            "error (fe_rk.F:1440-1443)"
        )
    if (d[m] <= 0.0).any():
        raise ValueError("a LIVE step collapsed to zero — the liveness test missed a close")
    sums = (d * m).sum(axis=1)
    bad = unclosed_intervals(sums, interval_s, stopped)
    if bad.size:
        k = int(bad[0])
        used = int(m[k].sum())
        span_k = float(np.broadcast_to(np.asarray(interval_s, dtype=np.float64), sums.shape)[k])
        raise ValueError(
            f"forcing interval {k} did not close: {used}/{capacity} slots used, "
            f"{sums[k]:.0f} s of {span_k:.0f} s. The compiled step capacity "
            f"is too small — the CFL step fell below interval/{capacity} = "
            f"{span_k / capacity:.0f} s. Raise it (model.DEFAULT_STEP_CAPACITY); "
            "a dead slot costs no velocity solve"
        )


def _preflight_prescribed(dts_yr: np.ndarray, config: "Config", t0: float) -> None:
    """The prescribed schedule's admissibility, checked up front.

    The whole schedule is known before the run, so every check the adaptive path can only make
    afterwards is a pre-flight here.

    A multi-year fidelity comparison runs FO on MALI's own realised dt sequence, prescribed. What
    that owes:

    1. **The gate's own contract is closure of each forcing interval**, not sub-step match, and
       closure is exactly what makes the annual records comparable. A schedule read from a log can
       be truncated, mis-parsed, or start mid-interval; each of those breaks closure, and each would
       otherwise surface as a silently-shifted time axis. So closure is asserted against
       ``config.adaptive_force_interval`` with the same 1 ms tolerance ``postflight_adaptive`` uses
       on the realised one.
    2. **MALI's min-step hard error** (fe_rk.F:1440-1443) is mirrored, because a prescribed step
       below it is a step MALI itself would have refused.
    3. A zero or negative step is refused outright: a schedule, unlike a CFL proposal, has no
       mechanism that could produce one legitimately.

    The interval grid is absolute, ``k * config_adaptive_timestep_force_interval`` from the
    simulation start, which is where MALI's own alarm keys off (fe_rk.F:1450-1481, and
    :func:`adaptive_dt`'s own ``to_next``), so a RESTART at a mid-interval ``t0`` must close the
    remainder of the interval it lands in, not a fresh full one. Anchoring at ``t0`` instead would
    silently accept a schedule whose forcing boundaries have all shifted.

    Args:
        dts_yr: The schedule [yr].
        config: The case's configuration.
        t0: The start time [yr].

    Raises:
        ValueError: If the schedule is empty, not finite and positive, below the least step, or does
            not close a forcing interval.
    """
    d = np.asarray(dts_yr, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError(f"dts must be a non-empty 1-D schedule, got shape {d.shape}")
    if not np.isfinite(d).all() or (d <= 0.0).any():
        raise ValueError(f"prescribed dts must all be finite and > 0 (min {d.min():.6g} yr)")
    min_dt = getattr(config, "adaptive_min_dt", None)
    if min_dt:
        below = d * SECONDS_PER_YEAR < float(min_dt)
        if below.any():
            raise ValueError(
                f"prescribed dt below config_min_adaptive_timestep "
                f"({d[below].min() * SECONDS_PER_YEAR:.0f} < {float(min_dt):.0f} s) — "
                "MALI's own hard error (fe_rk.F:1440-1443)"
            )
    interval = getattr(config, "adaptive_force_interval", None)
    grid = _force_grid_s(config)
    if not interval and grid is None:
        return
    # Closure, in whole seconds (MALI's own dt quantum) so the arithmetic is
    # exact rather than tolerant: every forcing boundary the schedule spans must
    # be landed on. `searchsorted` finds the step that would straddle it.
    t0_s = round(float(t0) * SECONDS_PER_YEAR)
    edges = np.cumsum(np.rint(d * SECONDS_PER_YEAR)) + t0_s
    if grid is not None:
        # a calendar grid: every instant in (t0, the schedule's end]
        want = grid[(grid > t0_s + 1e-9) & (grid <= edges[-1] + 1e-9)]
    else:
        interval_s = _year_interval_s(config)
        k0 = int(np.floor(t0_s / interval_s + 1e-9)) + 1  # the first boundary after t0
        k1 = int(np.floor(edges[-1] / interval_s + 1e-9))  # the last one the run reaches
        want = interval_s * np.arange(k0, k1 + 1)
    missed = [float(w) for w in want if np.min(np.abs(edges - w)) > 1.0e-3]
    if missed:
        raise ValueError(
            f"prescribed schedule does not CLOSE {len(missed)} forcing "
            f"interval(s) (first at t = {missed[0] / SECONDS_PER_YEAR:.6f} yr; "
            f"nearest step edge "
            f"{edges[np.argmin(np.abs(edges - missed[0]))] / SECONDS_PER_YEAR:.6f} yr) "
            "— the annual records would not be comparable"
        )


def forcing_read(streams: "tuple[Any, ...]") -> "Process":
    """MALI's step-end read of the recurring forcing streams.

    MALI's step-end read (`mpas_li_core.F:489-502`): after the step's physics, the clock already
    at its end, every recurring forcing stream whose input alarm rang in the step ``(t, t + dt]`` is
    read latest-before the step's end, so its record is in force from the next step on, which is the
    "forcing at the *old* time when it is applied" the source states. The read is a new read time on
    the forcing clock (`ModelState.forcing_clock`, one slot per stream in ``streams``' order); the
    record it selects is the consumers' (`core.state.forcing_at`). Times are whole seconds since the
    case start, recovered exactly from the scan's years (every stepping path carries whole seconds),
    and the clock carries no derivative.

    Args:
        streams: The recurring forcing streams.

    Returns:
        The read, as a process; it raises ValueError on a state with no forcing clock.
    """

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        t_a = jnp.rint(t * SECONDS_PER_YEAR)
        t_b = jnp.rint((t + dt) * SECONDS_PER_YEAR)
        rang = jnp.stack([s.crossed(t_a, t_b) for s in streams])
        if state.forcing_clock is None:
            raise ValueError("a state read by recurring forcing streams carries its forcing clock")
        clock = jnp.where(rang, t_b, state.forcing_clock)
        return state.with_(forcing_clock=jax.lax.stop_gradient(clock))

    return process


def compose(
    *,
    solver: "Process | None" = None,
    conservation: "tuple[Process, ...]" = (),
    forcings: "tuple[Process, ...]" = (),
    parameterizations: "tuple[Process, ...]" = (),
    reads: "tuple[Any, ...]" = (),
) -> "tuple[Process, ...]":
    """The composition site as the physics.

    What the model is, stated in categories, with MALI's step sequence enforced here rather than
    trusted from a caller's tuple order. Returns the ordered ``Process`` tuple :func:`forward`
    folds: composing a model is naming its physics; adding a capability is one more entry in its
    category.

    The enforced order, each rule with its MALI receipt:

    1. **solver**: velocity diagnosed at the step's state (the step's thermal/transport use the
       velocity solved at this state, ``mpas_li_time_integration_fe_rk.F``). It must declare
       ``refreshes_velocity``: the adaptive loop runs it before setting the step's dt, because that
       is the velocity MALI reads the CFL from (``fe_rk.F:258`` reading the solve at ``:639``), and
       the hoist is only legal for a process that reads neither ``dt`` nor ``t``.
    2. **forcings**: supplied-data processes run before the equations that consume them. (Today's
       SMB/BMB forcings are PROVIDERS consumed inside the mass process, not processes; the slot
       exists for state-updating forcings.)
    3. **conservation**: members sorted by their DECLARED ``conservation_position``: energy before
       mass/transport (the thermal column solve precedes advection, fe_rk.F:291 vs :1193). An
       undeclared member is REFUSED, not appended (the applies_at_init discipline).
    4. **parameterizations**: front maintenance after the prognostic update (``li_calve_ice`` runs
       post-advection): the position-declaring li_calve_ice family is ordered by
       :func:`~jaxmali.parameterizations.front.li_calve_ice_sequence` (mask -> islands -> icebergs,
       the load-bearing order); integrator-side members (restore, position None) follow the family
       in caller order. The gated configurations never arm both, and this line is where that
       relative order gets re-anchored if a bundle ever does.
    5. **the forcing read**: last. MALI reads its recurring forcing streams at the end of the step,
       after the step's calving and before its output (``mpas_li_core.F:489-502``), so a record read
       there is in force from the next step (:func:`forcing_read`). ``reads`` are the recurring
       streams (`forcing.streams.CaseForcing.streams`); with none, the tuple has no read.

    Args:
        solver: The velocity process, or None.
        conservation: The conservation processes.
        forcings: The forcing processes.
        parameterizations: The parameterization processes.
        reads: The recurring forcing streams read at the step's end.

    Returns:
        The ordered processes.

    Raises:
        ValueError: If the solver does not declare ``refreshes_velocity``, or a conservation member
            declares no position or shares one.
    """
    from jaxmali.parameterizations.front import li_calve_ice_sequence

    keyed = []
    for proc in conservation:
        pos = getattr(proc, "conservation_position", None)
        if pos is None:
            raise ValueError(
                f"{getattr(proc, '__qualname__', proc)} declares no "
                "conservation_position — conservation members state their "
                "place in MALI's step (energy before mass), never rely on "
                "tuple order"
            )
        keyed.append((pos, proc))
    if len({k for k, _ in keyed}) != len(keyed):
        raise ValueError("duplicate conservation positions")
    ordered_conservation = tuple(p for _, p in sorted(keyed, key=lambda t: t[0]))

    family = tuple(
        p for p in parameterizations if getattr(p, "li_calve_ice_position", None) is not None
    )
    rest = tuple(p for p in parameterizations if getattr(p, "li_calve_ice_position", None) is None)
    ordered_params = li_calve_ice_sequence(*family) + rest if family else rest

    if solver is not None and not getattr(solver, "refreshes_velocity", False):
        raise ValueError(
            f"{getattr(solver, '__qualname__', solver)} does not declare "
            "refreshes_velocity — a solver process states that it diagnoses the "
            "velocity at the step's state and reads neither dt nor t, because "
            "the adaptive loop RUNS IT BEFORE SETTING dt (MALI reads the CFL "
            "from the velocity solved at this geometry, fe_rk.F:258 / :639). "
            "Build it with solver/base.velocity_process or one of the coupled "
            "thermal factories, which declare it"
        )
    head: tuple = () if solver is None else (solver,)
    tail: tuple = (forcing_read(tuple(reads)),) if reads else ()
    return head + tuple(forcings) + ordered_conservation + ordered_params + tail


#: MALI's integrators (``fe_rk.F:355-413``): ``(substep weights, SSP weights)`` per
#: ``(config_rk_order, stages)``. The budgets' tendency weights (1/6, 1/6, 2/3 for RK3) weight
#: MALI's applied-SMB/BMB diagnostics, which the state does not carry.
SSP_RK_TABLES = {
    (2, 2): ((1.0, 1.0), (1.0, 0.5)),
    (3, 3): ((1.0, 1.0, 1.0), (1.0, 3.0 / 4.0, 1.0 / 3.0)),
    (3, 4): ((0.5, 0.5, 0.5, 0.5), (1.0, 0.0, 2.0 / 3.0, 0.0)),
}


def rk_combination_start(config: "Config", h_start: jax.Array, h_melted: jax.Array) -> jax.Array:
    """The thickness an SSP-RK step combines its stages with, by the case's ``rk_prev_rule``.

    MALI's ``Prev``, its layers taken before the face melt (``before_face_melt``, the default:
    ``fe_rk.F:323``, ``:448``), or the face-melted column (``after_face_melt``, the declared
    variant: the step then removes the face melt it books). The two are one array where no face melt
    acts.

    Args:
        config: The case's configuration.
        h_start: The step's start thickness per cell [m].
        h_melted: The thickness after the face melt per cell [m].

    Returns:
        The thickness the stages combine with [m].
    """
    if getattr(config, "rk_prev_rule", "before_face_melt") == "after_face_melt":
        return h_melted
    return h_start


def ssp_rk_process(
    *,
    thermal: "Process",
    mass: "Process",
    solver: "Process",
    layer_fractions: "ArrayLike",
    order: int,
    stages: int,
    remove_icebergs: "Process | None" = None,
    face_melt: "Process | None" = None,
    dynamic_fn: "Callable[[Any], Any] | None" = None,
) -> "Process":
    """MALI's SSP Runge-Kutta step.

    MALI's SSP Runge-Kutta step (``config_time_integration = 'runge_kutta'``,
    ``mpas_li_time_integration_fe_rk.F:263-650``) as one conservation process: the thermal column
    solve and the step's sources once, then ``stages`` transport stages combined with the step's
    start, the velocity solved between them on the start's masks.

    MALI's order, each with its line:

    1. Once, before the stages: ``Prev`` (the layers ``prepare_advection`` formed from the step's
       thickness, ``:862``; the masks, ``:318``; the temperature after the column solve, ``:300``,
       ``:321``) and the sources every stage applies: the SMB on the step's masks, the floating and
       grounded melt (``mpas_li_advection.F:576-605``). The face melt (``face_melt``, ``:288``) acts
       after ``Prev``'s layers are taken (``prepare_advection``, ``:862``) and before the column
       solve and the masks: the column, the sources, the held masks and the first stage read its
       thickness, the combination the step start's, so it is undone in proportion 1 - 1/6 under RK3,
       as MALI's is. Under the declared variant ``rk_prev_rule = after_face_melt``
       (:func:`rk_combination_start`) the combination reads the face-melted thickness, and the step
       removes what it books.
    2. Each stage ``k`` at ``dt`` times its substep weight (``:419``): the transport, the layered
       mass balance and the remap (``advection_solver``, ``:1062-1325``), on the masks held at the
       step's start (``ModelState.mask_thickness``). From the second stage up to the third
       (``:438``, the 4-stage RK3's last is a plain update) the stage is combined with ``Prev``
       (`transport.ssp_combine`). Under RK the layer velocities are formed at every stage with the
       edge mask then current, the held one (``li_layer_normal_velocity`` inside
       ``advection_solver``, ``:1153-1166``, ``mpas_li_advection.F:2005-2026``: zero off the dynamic
       edges); forward Euler forms them once in ``prepare_advection`` (``:842-850``) with the
       start's. So the first stage transports the head's velocity, which carries the start's edge
       rules, only on the edges dynamic at the held state (``dynamic_fn``, the cell rule the FCT
       pass reads: an edge the face melt's emptying left without a dynamic cell carries zero, as
       MALI's stage-1 velocity does). The held state's dynamic edges are a subset of the start's
       (the face melt only removes ice, and each of its consequences demotes), so masking the
       stored, already-kept velocity is MALI's raw velocity masked. After the first stage the stage
       solves' own edge rules are the held state's, and the mask is not applied.
    3. After every stage but the last (``config_update_velocity_before_calving = .false.``,
       ``:538-539``): the icebergs removed at the stage's own masks (``li_remove_icebergs``,
       ``:554``; a no-op unless ``config_remove_icebergs``), then the velocity solved at the stage's
       geometry on the held masks (``:557-560``, ``updateMask = .false.``).

    The calving family, the forcing read and the final solve (the next step's head) follow in the
    composition, as after MALI's loop (``:566-650``). ``solver`` must declare its ``stage_masks``
    (``'held'``: the FO head's thermal process; ``'none'``: no solve).

    Args:
        thermal: The thermal process.
        mass: The mass process.
        solver: The velocity process.
        layer_fractions: The layer thickness fractions.
        order: The scheme's order.
        stages: The scheme's stages.
        remove_icebergs: The iceberg removal, or None.
        face_melt: The grounded face melt, or None.
        dynamic_fn: The dynamic bit of a state, or None.

    Returns:
        The step, as one conservation process.
    """
    sub, ssp = SSP_RK_TABLES[(order, stages)]
    # the thermal and mass processes' halves, methods their factories attach
    th, ms = cast("Any", thermal), cast("Any", mass)
    if getattr(solver, "stage_masks", None) not in ("held", "none"):
        raise NotImplementedError(
            f"{getattr(solver, '__qualname__', solver)} does not declare `stage_masks`: an SSP-RK "
            "stage's solve holds the step start's masks (fe_rk.F:557-560), and a solver that "
            "would take its masks from the stage's thickness is not MALI's stage solve"
        )

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        h0 = state.H
        if face_melt is not None:
            state = face_melt(mesh, config, state, controls, dt, t)
        h_mask = state.H
        h_prev = rk_combination_start(config, h0, h_mask)
        col = th.column(mesh, config, state, controls, dt, t)
        t_prev = col[0]["temperature"]
        state = th.finish(mesh, config, state, controls, dt, t, col, t_prev)
        t_src = th.surface_sources(mesh, config, state, controls, t, col[0], dt)
        m_src = ms.sources(mesh, config, state, controls, t, dt)
        s = state.with_(mask_thickness=h_mask)
        if dynamic_fn is not None:
            from jaxmali.mesh.operators import edge_cells_values

            dyn_e = jnp.any(edge_cells_values(mesh, dynamic_fn(s.with_(H=h_mask))), axis=1)
            s = s.with_(
                u_edge=jnp.where(dyn_e, s.u_edge, 0.0),
                u_layer=None if s.u_layer is None else jnp.where(dyn_e[None, :], s.u_layer, 0.0),
            )
        for k in range(len(sub)):
            dt_k = dt * sub[k]
            t_out = th.layered_stage(
                mesh, config, s, controls, dt_k, t, s.T, col, step_sources=t_src
            )
            h_out = ms.stage(mesh, config, s, controls, dt_k, t, m_src).H
            if 0 < k < 3:
                h_out, t_out = ssp_combine(ssp[k], h_prev, h_out, layer_fractions, t_prev, t_out)
            s = s.with_(H=h_out, T=t_out)
            if k < len(sub) - 1:
                if remove_icebergs is not None:
                    s = remove_icebergs(mesh, config, s, controls, dt_k, t)
                s = solver(mesh, config, s, controls, dt, t)
        return s.with_(mask_thickness=None)

    proc = cast("Any", process)
    proc.applies_at_init = False  # a rate process, inert at dt = 0
    # its `u_edge` writes are the stage velocities (the held-mask stage 1, the stage solves'), never
    # the step start's the CFL is read from (the head's, `fe_rk.F:258`): the default it had
    proc.refreshes_velocity = False
    proc.conservation_position = 0  # the step's whole prognostic update
    proc.integrator = "ssp_rk"  # its stage-weighted books are not built
    if face_melt is not None:  # the carry its face melt adds
        proc.initial_face_melt_cfl_s = cast("Any", face_melt).initial_face_melt_cfl_s
    return process


def compose_from_config(
    mesh: Mesh,
    config: "Config",
    *,
    solver: "Process | None",
    bed_topography: "np.ndarray | jax.Array",
    smb_fn: "Callable[[jax.Array], jax.Array] | None" = None,
    bmb_data: "dict[str, Any] | None" = None,
    calving_mask: "ArrayLike | None" = None,
    initial_thickness: "np.ndarray | jax.Array | None" = None,
    thermal: "dict[str, Any] | None" = None,
    mask_adjacency: "MaskAdjacency | None" = None,
    bmb_file: "Provider | None" = None,
    forcing_streams: "tuple[Any, ...]" = (),
    held_cells: "np.ndarray | None" = None,
    front_geometry: "FrontGeometry | None" = None,
    runoff: "jax.Array | None" = None,
    tf_2d: "ArrayLike | None" = None,
    crevasse_grid: "CrevasseGrid | None" = None,
) -> "tuple[Process, ...]":
    """:func:`compose` fed by config: pure dispatch, no construction sites.

    Every per-capability resolution lives with its factory as a ``*_from_config`` resolver:
    ``melt.bmb_fn_from_config`` (the BMB law), ``mass.continuity_process_from_config`` (SMB
    provenance), ``energy.temperature_process_from_config`` (thermal stepping and the boundary
    fields' provenance), ``front.front_processes_from_config`` (the four calving-family flags), and
    ``front.face_melt_process_from_config`` (the grounded face melt: a conservation member at MALI's
    step start under forward Euler, the SSP-RK step's first act under Runge-Kutta). Adding a
    capability stays additive in one place: its module gains the factory and the resolver; this
    function gains one call.

    Why a sibling of :func:`compose` exists: the two entry modes are different contracts.
    ``compose`` takes pre-built processes and enforces ordering; this takes the namelist's choices
    plus the data they require, and its guarantee is refusal by option name rather than silence.
    Folding a ``config=`` into ``compose`` would let one call mix both modes and make the refusal
    contract conditional. The guarantee itself lives in the resolvers; the production namelist
    exercises it end-to-end (``test_config.py::test_the_production_namelist_composes_the_model``).

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        solver: The velocity process, or None.
        bed_topography: The bed elevation per cell [m].
        smb_fn: The surface mass balance, or None for the case's.
        bmb_data: The ISMIP6 BMB law's ocean data, or None.
        calving_mask: The calving mask, or None.
        initial_thickness: The initial thickness per cell [m], or None.
        thermal: The thermal fields, by name, or None.
        mask_adjacency: The mesh's mask adjacency, or None.
        bmb_file: The floating BMB from the case's file, or None.
        forcing_streams: The recurring forcing streams.
        held_cells: The cells whose thickness is held, or None.
        front_geometry: The front's geometry, or None.
        runoff: The runoff per cell, or None.
        tf_2d: The thermal forcing per cell, or None.
        crevasse_grid: The crevasse fields, or None.

    Returns:
        The ordered processes.
    """
    from jaxmali.conservation.energy import temperature_process_from_config
    from jaxmali.conservation.mass import continuity_process_from_config
    from jaxmali.parameterizations.damage import damage_rule_from_config
    from jaxmali.parameterizations.front import (
        face_melt_process_from_config,
        front_processes_from_config,
    )
    from jaxmali.parameterizations.melt import bmb_fn_from_config

    # the factories read the bed and the restore extent as NumPy arrays
    bed = np.asarray(bed_topography)
    restore = None if initial_thickness is None else np.asarray(initial_thickness)
    bmb_fn = bmb_fn_from_config(
        mesh,
        config,
        bed_topography=bed,
        bmb_data=bmb_data,
        bmb_file=bmb_file,
        mask_adjacency=mask_adjacency,
    )
    # The thermal process gets the same SOURCES `continuity_process` does: `bmb_fn` here is still
    # the shelf law, before the grounded-melt closure below wraps it, because the thermal step forms
    # the grounded half from its own same-step column solve exactly as MALI does
    # (mpas_li_advection.F:573-575). MALI's damage under config_calculate_damage is a tracer of the
    # thermal process's layered stage (`damage.DamageRule`); refused where no such stage is composed
    damage_rule = damage_rule_from_config(
        config,
        geom=front_geometry,
        grid=crevasse_grid,
        mask_adjacency=mask_adjacency,
        bed_topography=bed,
    )
    thermal_proc = temperature_process_from_config(
        mesh,
        config,
        thermal=thermal,
        smb_fn=smb_fn,
        shelf_bmb_fn=bmb_fn,
        bed_topography=bed,
        damage=damage_rule,
    )
    if damage_rule is not None and thermal_proc is None:
        raise NotImplementedError(
            "config_calculate_damage with config_thermal_solver = 'none': the damage is a tracer "
            "of the layered stage the thermal process carries, which is not composed"
        )
    mass_bmb_fn: "Callable[..., Any] | None" = bmb_fn
    if thermal_proc is not None and config.thermal_calculate_bmb:
        # The TWO basal SOURCES are disjoint by mask and MALI applies both.
        # `config_thermal_calculate_bmb` makes the thermal column solve emit the grounded melt
        # (`state.thermal_bmb`); `config_basal_mass_bal_float` supplies the floating one. MALI sums
        # them into one `basalMassBal` (`mpas_li_thermal.F` writes the grounded part, the shelf-melt
        # module the floating part, and MALI's mass balance application sees the total:
        # `mpas_li_advection.F:996-1000`), and its own globalStats books them separately. Composing
        # the thermal without this line computes `thermal_bmb` and never applies it, a silent
        # omission of a term the namelist turned on, which is exactly what the *_from_config refusal
        # contract exists to prevent. Time-coupling belongs here (module docstring), and the
        # ordering is already enforced: energy is conservation_position 0, mass is 1, so
        # `thermal_bmb` is this step's when continuity reads it. Both FORMS: the stage applies the
        # drained one only where its own advection leaves the column thicker than
        # config_thermal_thickness (`mpas_li_advection.F:593-602`, `mass.DrainedBasalMassBalance`).
        mass_bmb_fn = _with_grounded_melt(bmb_fn)

    # MALI'S per-layer thickness transport is armed exactly when the layer velocities exist.
    # `config_thickness_advection = 'fo'` is per-layer unconditionally in MALI (there is no option
    # to branch on), so what decides whether we can perform it is whether the composition carries
    # layer-midpoint velocities, and that is precisely the thermal dict's `layer_velocity_fn`. Where
    # the thermal solver is 'none' there is no such field and the depth-averaged form runs, whose
    # difference from MALI's is bounded and gated (test_vs_mali.py's per_layer_vs_depth_averaged
    # row) rather than assumed negligible. Thickness and the tracer advect on the same hook by
    # construction: passing the dict's own entry is what makes that true rather than documented.
    layers = (
        {}
        if thermal_proc is None or thermal is None
        else {
            "layer_fractions": thermal.get("layer_fractions"),
            "layer_velocity_fn": thermal.get("layer_velocity_fn"),
            # the thickness advects on the tracers' FCT scheme, the same object
            "fct": thermal.get("fct"),
        }
    )
    conservation: "list[Process]" = [
        continuity_process_from_config(
            config,
            bed_topography=bed,
            smb_fn=smb_fn,
            bmb_fn=mass_bmb_fn,
            # the Dirichlet thickness rule's cells, data the option names
            held_cells=held_cells,
            **layers,
        )
    ]
    if thermal_proc is not None:
        conservation.append(thermal_proc)
    if damage_rule is not None and config.finalize_damage_after_advection:
        # the damage's finalize after continuity, on its thickness (`fe_rk.F:1300`)
        conservation.append(damage_rule.finalize_process())
    face_melt = face_melt_process_from_config(
        config,
        bed_topography=bed,
        mask_adjacency=mask_adjacency,
        front_geometry=front_geometry,
        bmb_data=bmb_data,
        runoff=runoff,
        tf_2d=tf_2d,
    )
    if face_melt is not None and config.time_integration != "runge_kutta":
        conservation.append(face_melt)  # conservation_position -1, the step's start (fe_rk.F:288)
    front = front_processes_from_config(
        config,
        bed_topography=bed,
        calving_mask=calving_mask,
        initial_thickness=restore,
        mask_adjacency=mask_adjacency,
        front_geometry=front_geometry,
        crevasse_grid=crevasse_grid,
    )
    if config.time_integration == "runge_kutta":
        # MALI's SSP-RK, the thermal and mass processes' halves in its stages (`ssp_rk_process`)
        conservation = [
            _ssp_rk_step(
                config,
                thermal=thermal_proc,
                mass=conservation[0],
                solver=solver,
                layer_fractions=layers.get("layer_fractions"),
                front=front,
                face_melt=face_melt,
                held_cells=held_cells,
                bed_topography=bed,
                mask_adjacency=mask_adjacency,
            )
        ]
    return compose(
        solver=solver,
        conservation=tuple(conservation),
        parameterizations=front,
        # the recurring forcing streams the providers above are clocked on
        reads=forcing_streams,
    )


def _with_grounded_melt(
    shelf_fn: "Callable[..., jax.Array] | None",
) -> "Callable[[float | jax.Array, ModelState], DrainedBasalMassBalance]":
    """The basal mass balance the mass equation applies: the thermal solve's grounded melt added.

    The grounded melt is the state's (``thermal_bmb``, drained, and ``thermal_bmb_undrained``),
    which the thermal process writes each step before continuity reads it; the floating melt is the
    shelf law's, where one is composed.

    Args:
        shelf_fn: The floating basal mass balance at a time and state, or None.

    Returns:
        The basal mass balance at a time and state, in its drained and undrained forms.
    """
    from jaxmali.conservation.mass import DrainedBasalMassBalance

    def bmb_fn(t: "float | jax.Array", state: "ModelState") -> "DrainedBasalMassBalance":
        grounded, undrained = state.thermal_bmb, state.thermal_bmb_undrained
        if grounded is None or undrained is None:
            raise ValueError(
                "config_thermal_calculate_bmb = .true. but state.thermal_bmb or "
                "state.thermal_bmb_undrained is None — initialize both on state0 (the "
                "thermal process fills them per step, and a None here would silently drop "
                "the grounded melt)"
            )
        if shelf_fn is None:
            return DrainedBasalMassBalance(drained=grounded, undrained=undrained)
        shelf = shelf_fn(t, state)
        return DrainedBasalMassBalance(drained=shelf + grounded, undrained=shelf + undrained)

    return bmb_fn


def _rk_refused(what: str) -> str:
    """The refusal of an SSP-RK step with an option that step does not build.

    Args:
        what: The option, as the refusal names it.

    Returns:
        The refusal's message.
    """
    return f"config_time_integration = 'runge_kutta' with {what} is not built"


def _ssp_rk_step(
    config: "Config",
    *,
    thermal: "Process | None",
    mass: "Process",
    solver: "Process | None",
    layer_fractions: "ArrayLike | None",
    front: "tuple[Process, ...]",
    face_melt: "Process | None",
    held_cells: "np.ndarray | None",
    bed_topography: "np.ndarray",
    mask_adjacency: "MaskAdjacency | None",
) -> "Process":
    """MALI's SSP-RK step from the composed halves, each refusal what that step does not build.

    Args:
        config: The case's configuration.
        thermal: The thermal process, or None.
        mass: The mass process.
        solver: The velocity process, or None.
        layer_fractions: The layer thickness fractions, or None.
        front: The front processes; MALI's iceberg removal runs between the stages.
        face_melt: The grounded face melt, or None.
        held_cells: The cells whose thickness is held, or None.
        bed_topography: The bed topography [m].
        mask_adjacency: The mesh's mask adjacency, or None.

    Returns:
        The step, as one conservation process.

    Raises:
        NotImplementedError: If the step has no thermal step with its layers, restores the calving
            front, holds cells, or has no velocity solver or mask adjacency.
    """
    from jaxmali.parameterizations.front_geometry import dynamic_bit

    if thermal is None or layer_fractions is None:
        raise NotImplementedError(
            _rk_refused(
                "a thermal step with its layers (the "
                "combination is on MALI's layers, which the composition carries with the thermal)"
            )
        )
    if config.restore_calving_front:
        raise NotImplementedError(
            _rk_refused(
                "config_restore_calving_front (MALI restores "
                "between the stages and weights the restored thickness, fe_rk.F:541-549)"
            )
        )
    if held_cells is not None:
        raise NotImplementedError(
            _rk_refused(
                "the declared Dirichlet thickness rule (a variant of ours, with no RK form in MALI)"
            )
        )
    if solver is None:
        raise NotImplementedError(_rk_refused("a velocity solver (the stages solve between them)"))
    if mask_adjacency is None:
        raise NotImplementedError(
            _rk_refused("no mask_adjacency (the stages' dynamic bit reads it)")
        )
    order = int(config.rk_order)
    bergs = tuple(p for p in front if getattr(p, "li_calve_ice_position", None) == 2)

    def dynamic_fn(s: "ModelState") -> "jax.Array":
        # the held state's dynamic bit, the accessor the FCT pass reads
        return dynamic_bit(s.H, cast("jax.Array", bed_topography), config, mask_adjacency)

    return ssp_rk_process(
        thermal=thermal,
        mass=mass,
        solver=solver,
        layer_fractions=layer_fractions,
        order=order,
        stages=2 if order == 2 else int(config.rk3_stages),
        remove_icebergs=bergs[0] if bergs else None,
        face_melt=face_melt,
        dynamic_fn=dynamic_fn,
    )


class _CaseGrids(NamedTuple):
    """The grid's fields a case's model starts from."""

    mesh: Mesh
    h0: np.ndarray  # the initial thickness [m]
    restore_extent: np.ndarray  # the restore law's extent: the original run's iced cells
    bed: np.ndarray  # the bed topography [m]
    thermal_fields: dict  # `thermal_fields_from_grid`'s fields


class _Surface(NamedTuple):
    """The surface forcing a case composes: the SMB, the air temperature and the runoff."""

    smb: Any
    air_t: Any
    runoff: Any


def _check_fct_fluxes(cfg: "Config", path: str, fct_fluxes: str) -> None:
    """Refuse an FCT fluxes spelling the case cannot take.

    Args:
        cfg: The case's configuration.
        path: The case directory.
        fct_fluxes: FCT's fluxes spelling.

    Raises:
        ValueError: If ``fct_fluxes`` is not one of its values or the case does not advect by FCT.
    """
    # FCT's fluxes spelling, a declared variant the caller passes; it acts on FCT's limiter
    # alone, so a case that does not advect by FCT refuses it
    from jaxmali.conservation.transport import FCT_FLUXES

    if fct_fluxes not in FCT_FLUXES:
        raise ValueError(f"fct_fluxes must be one of {FCT_FLUXES}, got {fct_fluxes!r}")
    if fct_fluxes != "fused" and "fct" not in (cfg.thickness_advection, cfg.tracer_advection):
        raise ValueError(
            f"fct_fluxes={fct_fluxes!r} is FCT's, and {path} advects by "
            f"{cfg.thickness_advection!r} / {cfg.tracer_advection!r}"
        )


def _check_modes(path: str) -> None:
    """Refuse a case whose ``namelist.jaxmali`` leaves a declared mode unresolved.

    Args:
        path: The case directory.

    Raises:
        NotImplementedError: If a declared mode is missing.
    """
    from jaxmali.core.config import FO_MODES, fo_modes_from_template

    modes = fo_modes_from_template(path)
    if set(modes) != set(FO_MODES):
        raise NotImplementedError(
            f"{path}/namelist.jaxmali does not resolve every declared mode "
            f"(missing {sorted(set(FO_MODES) - set(modes))}) — an arm that "
            "inherits a default is not a stated configuration"
        )


def _case_intervals(cfg: "Config", path: str) -> int:
    """The case's forcing intervals: its run length over its force interval, or its calendar's.

    The run length is the case's: ``config_start_time`` -> ``config_stop_time`` via
    ``Config.run_years``, divided by ``config_adaptive_timestep_force_interval``; on a calendar
    grid, its instants through the stop. A length that is not a whole number of intervals is
    refused rather than truncated: the record instants are the interval boundaries, so a partial
    interval would drop a record silently.

    Args:
        cfg: The case's configuration.
        path: The case directory.

    Returns:
        The number of forcing intervals.

    Raises:
        NotImplementedError: If the case states no usable run length or runs a fixed step.
    """
    grid = _force_grid_s(cfg)
    if cfg.run_years is None and grid is None:
        raise NotImplementedError(
            f"{path}/namelist.landice states no usable run length — set "
            "config_start_time and config_stop_time, at whole-year granularity. "
            "`None` means the case states neither instant or states them "
            "mid-year; there is no default, because a run length supplied "
            "anywhere but the case can disagree with the case"
        )
    # A zero-length case is the RECORD-0 diagnostic, and it is runnable:
    # `config_start_time == config_stop_time` is what MALI itself runs when it writes record 0
    # and stops, and it is what a snapshot inversion optimizes. See `_forward_startup` for
    # MALI's own init order.
    if not cfg.adaptive_timestep:
        raise NotImplementedError(
            f"{path} sets config_adaptive_timestep = .false.; the production "
            "pathway runs MALI's adaptive schedule. A fixed-dt case is a "
            "declared variant and reaches the model through forward(dt=, n_steps=)"
        )
    if grid is not None:
        return _calendar_intervals(cfg, grid)
    return _whole_intervals(cfg)


def _calendar_intervals(cfg: "Config", grid: "np.ndarray") -> int:
    """A calendar grid's intervals: its instants through the stop, which must be one of them.

    Args:
        cfg: The case's configuration.
        grid: The calendar grid's instants [s].

    Returns:
        The number of forcing intervals.

    Raises:
        ValueError: If the case states no run end.
        NotImplementedError: If the case stops between two instants of the grid.
    """
    end = cfg.run_end_s
    if end is None:
        raise ValueError("a case on a calendar force grid states its run end (`run_end_s`)")
    n_intervals = int(np.searchsorted(grid, float(end), side="right"))
    if end != 0 and float(end) not in grid:
        raise NotImplementedError(
            f"the case stops {end} s after its start, between two instants of "
            "its calendar force grid: a partial interval would drop a record silently"
        )
    return n_intervals


def _whole_intervals(cfg: "Config") -> int:
    """The run length in whole force intervals.

    Args:
        cfg: The case's configuration.

    Returns:
        The number of forcing intervals.

    Raises:
        ValueError: If the case states no run length or no interval.
        NotImplementedError: If the run is not a whole number of intervals.
    """
    run_years, interval_yr = cfg.run_years, cfg.adaptive_force_interval
    if run_years is None or interval_yr is None:
        raise ValueError("a case off a calendar force grid states its run length and its interval")
    interval = float(interval_yr)
    n_intervals = int(round(run_years / interval))
    if abs(n_intervals * interval - run_years) > 1.0e-9:
        raise NotImplementedError(
            f"the case runs {run_years} yr in "
            f"{interval} yr forcing intervals, which is not a whole number of "
            "intervals. The record instants ARE the interval boundaries "
            "(config_adaptive_timestep_force_interval), so a partial interval "
            "would drop a record silently"
        )
    return n_intervals


def _case_grids(cfg: "Config") -> _CaseGrids:
    """The grid's fields, each from the reader beside its consumer.

    Args:
        cfg: The case's configuration.

    Returns:
        The mesh, the initial thickness, the restore law's extent, the bed and the thermal fields.
    """
    from jaxmali.conservation.energy import thermal_fields_from_grid
    from jaxmali.mesh.io import initial_thickness_from_grid, load_mpas_mesh
    from jaxmali.parameterizations.extent import (
        bed_topography_from_grid,
        initial_ice_extent_from_grid,
    )

    # The grid is the `input` stream's file. `landice_grid.nc` is a symlink to it
    # in every staged case; reading the stream is what makes a case whose grid is
    # named anything else runnable.
    grid_path = cfg.grid_path
    # Every grid field comes from a reader beside its consumer (`load_mpas_mesh`,
    # `load_mask_adjacency`, `smb_provider_from_file` and the rest), so the module that
    # assembles a run is not the module that knows the file layout. Separate opens are not a
    # measurable price: netCDF opens are metadata-only and the reads dominate.
    mesh = load_mpas_mesh(grid_path)
    h0 = initial_thickness_from_grid(grid_path)
    # The restore law's extent is the original run's, not the checkpoint's: a restart file
    # carries MALI's own bit, and a restarted run never recomputes it from the checkpoint
    # (`restore_calving_front_process`). An initial-condition file has no `cellMask`, so
    # `restore_extent` is `h0` there.
    _init_ext = initial_ice_extent_from_grid(grid_path)
    restore_extent = h0 if _init_ext is None else np.where(_init_ext, 1.0, 0.0)
    bed = bed_topography_from_grid(grid_path)
    # `damage` and the writer's `layerThicknessFractions` are not read here: they are the
    # writer's inputs and the writer reads them from the grid (`solver/mali/fields`:
    # `Statics.grid_field` for `damage`, the statics' own read of `layerThicknessFractions`),
    # and a state whose `damage` the writer opened carries it through the damage rule's stage.
    # Reading them here would put an import of MALI's output side into the model layer.
    _tf = thermal_fields_from_grid(grid_path, do_restart=cfg.do_restart)
    return _CaseGrids(mesh=mesh, h0=h0, restore_extent=restore_extent, bed=bed, thermal_fields=_tf)


def _surface_forcing(cfg: "Config", forcing: "CaseForcing", grids: _CaseGrids) -> _Surface:
    """The surface forcing as a case's step reads it: its sources, lapse rate and step rules.

    Args:
        cfg: The case's configuration.
        forcing: The case's forcing (`forcing.streams.case_forcing`).
        grids: The case's grid fields: the air temperature where no stream carries it, and the bed.

    Returns:
        The SMB, the air temperature and the runoff.
    """
    smb_fn, air_t = forcing.smb, grids.thermal_fields["surface_air_temperature"]
    # the air temperature from the stream that lists it, else the grid's; under
    # config_apply_smb_sat_lapse_rate it and the SMB are corrected at the state's surface
    # (`parameterizations.surface`), read by every consumer through `forcing_at`
    if forcing.sat is not None:
        air_t = forcing.sat
    if forcing.lapse is not None:
        from jaxmali.parameterizations.surface import lapsed_forcing

        smb_fn, air_t = lapsed_forcing(
            forcing.lapse, sat=air_t, bed_topography=grids.bed, config=cfg
        )
    # under `smb_step_rule = window_mean` each step applies its window's mean of the SMB records
    # (`forcing.streams.StepMeanField`); the default reads the record in force
    if cfg.smb_step_rule == "window_mean":
        from jaxmali.forcing.streams import step_mean_field

        smb_fn = step_mean_field(smb_fn)
    # the air temperature and the runoff by the same rule, each record's law for its share of
    # the step, as MALI's month-long steps apply them: the surface boundary `min(T_air, 0 °C)`
    # and the face melt's runoff factor, the quantities their consumers apply linearly
    if cfg.sat_step_rule == "window_mean":
        air_t = _window_mean_air_temperature(cfg, air_t, smb_fn)
    runoff = forcing.runoff
    if cfg.runoff_step_rule == "window_mean":
        from jaxmali.forcing.streams import step_mean_field
        from jaxmali.parameterizations.melt import runoff_factor, runoff_of_factor

        alpha = cfg.alpha_subglacial_discharge

        def law(r: "jax.Array") -> "jax.Array":
            return runoff_factor(r, alpha)

        def inverse(f: "jax.Array") -> "jax.Array":
            return runoff_of_factor(f, alpha)

        runoff = step_mean_field(runoff, law=law, inverse=inverse)
    return _Surface(smb=smb_fn, air_t=air_t, runoff=runoff)


def _window_mean_air_temperature(cfg: "Config", air_t: object, smb_fn: object) -> object:
    """The air temperature under ``sat_step_rule = window_mean``: each record's surface boundary.

    Args:
        cfg: The case's configuration.
        air_t: The air temperature.
        smb_fn: The SMB, whose alarm grid the air temperature's must match under its own rule.

    Returns:
        The step-mean air temperature.

    Raises:
        NotImplementedError: If both rules are window means on different alarm grids.
    """
    from jaxmali.conservation.energy import surface_boundary_air_temperature
    from jaxmali.forcing.streams import step_mean_field

    air_t = step_mean_field(air_t, law=surface_boundary_air_temperature)
    if cfg.smb_step_rule == "window_mean":
        # the new ice's tracer weighs the air temperature's intervals by the SMB's
        # (`energy.temperature_process`'s new_ice_air_temperature): one grid, or refused
        from jaxmali.forcing.streams import step_rule_openings

        _o_t, _o_s = step_rule_openings(air_t), step_rule_openings(smb_fn)
        if (_o_t is None) != (_o_s is None) or (
            _o_t is not None and _o_s is not None and not np.array_equal(_o_t, _o_s)
        ):
            raise NotImplementedError(
                "sat_step_rule and smb_step_rule = window_mean on streams with different "
                "alarm grids: the new ice's tracer weighs one stream's intervals by the "
                "other's, and a union of two grids is not built"
            )
    return air_t


def _bmb_data(ismip6: "dict[str, Any]") -> "dict[str, Any]":
    """The ISMIP6 basal melt law's ocean data, from its streams' fields.

    Args:
        ismip6: The ISMIP6 fields by name.

    Returns:
        The law's data.
    """
    return dict(
        tf_3d=ismip6["tf_3d"],  # (L, nCells), or clocked records of it
        z_ocean=np.asarray(ismip6["z_ocean"]),
        basin=np.asarray(ismip6["basin"]).astype(np.int32),
        delta_t=np.asarray(ismip6["delta_t"]),
        gamma0=float(np.asarray(ismip6["gamma0"]).ravel()[0]),
        offset=0.0,  # pool state, identically zero in hist's restart (forcing/thermal.py)
        n_basins=int(np.asarray(ismip6["basin"]).max()) + 1,
    )


def _thermal_composition(
    cfg: "Config", grids: _CaseGrids, air_t: object, fct_fluxes: str
) -> "tuple[dict[str, Any] | None, dict[str, Any]]":
    """The thermal process's fields and the state's thermal start, or none without a thermal solver.

    Args:
        cfg: The case's configuration.
        grids: The case's grid fields.
        air_t: The air temperature.
        fct_fluxes: FCT's fluxes spelling.

    Returns:
        The thermal fields by name, or None; the state's thermal fields at the start.
    """
    if cfg.thermal_solver == "none":
        return None, {}
    tf = grids.thermal_fields
    from jaxmali.parameterizations.extent import floating_cells

    bed_j = jnp.asarray(grids.bed)
    thermal = dict(
        layer_fractions=tf["layer_fractions"],
        layer_velocity_fn=lambda m, s, c, t: s.u_layer,
        heat_dissipation_fn=lambda m, s, c: s.heat_dissipation,
        basal_friction_flux_fn=lambda m, s, c: s.basal_friction_flux,
        floating_mask_fn=lambda m, s, c: floating_cells(
            s.H,
            bed_j,
            rho_ice=cfg.rho_ice,
            rho_ocean=cfg.rho_ocean,
            sea_level=cfg.sea_level,
        ),
        surface_air_temperature=air_t,
        basal_heat_flux=tf["basal_heat_flux"],
    )
    if cfg.thickness_advection == "fct" or cfg.tracer_advection == "fct":
        # MALI's FCT, its stencils off the grid and its masks from the dynamic bit
        # `li_calculate_mask` writes, read through front maintenance's one accessor
        # (`front_geometry.dynamic_bit`) so the composer carries no mask rule of its own;
        # the thickness and the tracers advect on this one scheme (`compose_from_config`
        # hands it to the mass equation too)
        from jaxmali.conservation.transport import (
            fct_geometry_from_grid,
            fct_scheme_from_config,
        )
        from jaxmali.parameterizations.extent import load_mask_adjacency
        from jaxmali.parameterizations.front_geometry import dynamic_bit

        adj = load_mask_adjacency(cfg.grid_path)

        def dynamic(s: "ModelState") -> "jax.Array":
            return dynamic_bit(s.H, bed_j, cfg, adj)

        thermal["fct"] = fct_scheme_from_config(
            cfg, fct_geometry_from_grid(cfg.grid_path), dynamic, fluxes=fct_fluxes
        )
        # One array of layer FRACTIONS for both processes. The mass equation and the
        # tracers' stage each run the FCT thickness pass, the same function of the same
        # state; MALI runs it once a stage (`mpas_li_advection.F:505-527`). Two
        # `jnp.asarray` constants of the NumPy fractions kept XLA from merging the passes;
        # with one array it does (CSE), and the forward, the JVP and the VJP are byte for
        # byte the two-array program's at production's entry. FCT only: on the upwind path
        # the same merge moves the thermal solve's last bits.
        thermal["layer_fractions"] = jnp.asarray(tf["layer_fractions"])
    # The initial thermal companions are MALI'S own REGISTRY defaults, not picked:
    # `config_temperature_init = 'file'` reads `temperature` from the grid and sets nothing
    # else (`mpas_li_thermal.F:376-382`: "nothing to do"), so `basalTemperature` and
    # `basalWaterThickness` enter MALI's first thermal solve at their Registry defaults,
    # 273.15 K and 0.0 m (`Registry.xml:1772`, `:1451`), unless MALI'S stream reads them:
    # the cold start's input stream reads the water and not the bed temperature, the restart
    # stream both (`thermal_fields_from_grid`, keyed on `config_do_restart`), which is the
    # only reading that makes stepping a MALI restart a restart, and a cold start MALI's
    # cold start.
    t_init = tf["temperature"]
    n_layers = int(t_init.shape[0])
    _bw = tf.get("basal_water")
    _bt = tf.get("basal_T")
    thermal_state: "dict[str, Any]" = dict(
        T=jnp.asarray(t_init),
        u_layer=jnp.zeros((n_layers, grids.mesh.n_edges)),
        heat_dissipation=jnp.zeros((n_layers, grids.mesh.n_cells)),
        basal_friction_flux=jnp.zeros(grids.mesh.n_cells),
        basal_T=jnp.full(grids.mesh.n_cells, 273.15) if _bt is None else jnp.asarray(_bt),
        basal_water=jnp.zeros(grids.mesh.n_cells) if _bw is None else jnp.asarray(_bw),
        thermal_bmb=jnp.zeros(grids.mesh.n_cells) if cfg.thermal_calculate_bmb else None,
        thermal_bmb_undrained=(
            jnp.zeros(grids.mesh.n_cells) if cfg.thermal_calculate_bmb else None
        ),
    )
    return thermal, thermal_state


def _refuse_other_balance(cfg: "Config", path: str, backend: "str | None") -> None:
    """Refuse a backend that implements a momentum balance other than the case's.

    Args:
        cfg: The case's configuration.
        path: The case directory.
        backend: The backend's name, or None.

    Raises:
        NotImplementedError: If the backend implements another balance.
    """
    # The momentum balance is the case's; the implementation is the flag.
    # `config_velocity_solver` names the balance, and SIA is a different momentum balance from
    # FO, so `backend=` selects among implementations of the case's declared balance, and a
    # `backend` that implements a different one is REFUSED by option name rather than silently
    # overriding the namelist.
    _implements = {"fo": "FO", "sia": "sia"}
    _want = _implements.get(backend or "")
    if _want is not None and cfg.velocity_solver and cfg.velocity_solver != _want:
        raise NotImplementedError(
            f"{path}/namelist.landice says config_velocity_solver = "
            f"{cfg.velocity_solver!r} and backend={backend!r} implements {_want!r}. "
            "The case names the momentum balance; the backend selects among "
            "implementations of it (a flag may not change the trajectory). "
            f"Run it with a backend that implements {cfg.velocity_solver!r}"
        )


def _composition_data(cfg: "Config") -> "dict[str, Any]":
    """The grid data the namelist's options name, each read only where its option reads it.

    Args:
        cfg: The case's configuration.

    Returns:
        :func:`compose_from_config`'s mask adjacency, calving mask, held cells, front geometry and
        crevasse grid.
    """
    from jaxmali.conservation.mass import dirichlet_cells_from_grid
    from jaxmali.parameterizations.damage import crevasse_grid_from_grid
    from jaxmali.parameterizations.extent import load_mask_adjacency
    from jaxmali.parameterizations.front import calving_mask_from_grid
    from jaxmali.parameterizations.front_geometry import front_geometry_from_grid

    grid_path = cfg.grid_path
    return dict(
        mask_adjacency=load_mask_adjacency(grid_path),
        # The calving mask is data the option names: read off the grid when
        # `config_apply_calving_mask` is on
        calving_mask=calving_mask_from_grid(grid_path) if cfg.apply_calving_mask else None,
        # The held cells are data the option names, read off the grid only under
        # `dirichlet_thickness_rule = held` (the default composes no mask)
        held_cells=(
            dirichlet_cells_from_grid(grid_path) if cfg.dirichlet_thickness_rule == "held" else None
        ),
        # the face melt's stencils off the grid only where the namelist's face melt reads them
        front_geometry=(
            front_geometry_from_grid(grid_path)
            if cfg.front_mass_bal_grounded != "none"
            or cfg.calving == "crevasse_depth"
            or cfg.calculate_damage  # the damage source's strain rates
            else None
        ),
        # crevasse-depth calving's mesh coefficients and vertical grid, only where the
        # namelist's calving law reads them
        crevasse_grid=(
            crevasse_grid_from_grid(grid_path, do_restart=cfg.do_restart)
            if cfg.calving == "crevasse_depth" or cfg.calculate_damage
            else None
        ),
    )


def _start_clock(
    forcing: "CaseForcing", processes: "tuple[Process, ...]", h0: "np.ndarray"
) -> "dict[str, Any]":
    """The state's clocked fields at the start: the forcing clock and the face melt's carries.

    Args:
        forcing: The case's forcing.
        processes: The composed processes.
        h0: The initial thickness [m].

    Returns:
        The fields by name.
    """
    # the forcing clock: every recurring stream read at the start (`Model.run` sets it there)
    clock: "dict[str, Any]" = (
        {"forcing_clock": jnp.zeros(len(forcing.streams))} if forcing.streams else {}
    )
    # the face melt's CFL bound at its start value, where one is composed; and the shelf melt's
    # draft thickness, which the face melt writes every step (started at the case's thickness so
    # the carry keeps one structure)
    for proc in processes:
        cfl0 = getattr(proc, "initial_face_melt_cfl_s", None)
        if cfl0 is not None:
            clock["face_melt_cfl_s"] = jnp.asarray(cfl0, jnp.float64)
            clock["melt_draft_thickness"] = jnp.asarray(h0)
    return clock


def forward(
    mesh: Mesh,
    config: "Config",
    state0: ModelState,
    controls: "Controls | None",
    processes: tuple[Process, ...],
    *,
    dt: float | None = None,
    n_steps: int | None = None,
    t0: float = 0.0,
    observe: Callable[[Mesh, ModelState], Any] | None = None,
    n_intervals: int | None = None,
    steps_per_interval: int | None = None,
    dts: "np.ndarray | Sequence[float] | None" = None,
    observe_interval: Callable[[Mesh, ModelState], Any] | None = None,
    monitor: Callable[..., None] | None = None,
    dt_fixed: "float | ArrayLike | None" = None,
    dt_derivative: str = "held",
    dt_limit: str = "none",
    dt_cfl: "str | None" = None,
    cfl_record: "Callable[..., None] | None" = None,
    observe_step: "Callable[..., None] | None" = None,
    stack: bool = True,
) -> Trajectory:
    """Advance the composed processes from time ``t0``, emitting ``observe`` per step.

    Advance the composed processes from time ``t0``, emitting ``observe`` per step (default: total
    ice volume, matching :func:`run`). ``t0`` exists for restart: a resumed run must hand its
    processes the continued time axis or time-varying forcing silently rewinds.

    Three stepping modes. ``dts`` selects the third explicitly; between the other two
    ``config.adaptive_timestep`` decides:

    - Fixed (``dt``, ``n_steps``): a constant step.
    - **Prescribed (``dts``)**: a schedule given in years, scanned over, one step per entry. It
      overrides ``config.adaptive_timestep`` rather than requiring it off, because that is the whole
      use: a multi-year fidelity comparison runs FO on MALI's own realised dt sequence, and the
      production configuration has the adaptive rule on. The two questions are disjoint: *does our
      trajectory match MALI's given the same steps* (this mode) and *does our adaptive rule choose
      MALI's dt at a matched state* (the adaptive mode's own EXACT gate against MALI's ``deltat``
      records). It reduces to fixed when the array is constant, which is its hard-limit gate
      (``test_prescribed_dt_reduces_to_fixed_dt_bitwise``); the pre-flight asserts forcing-interval
      closure, MALI's min-step hard error and positivity, all of which are knowable before the run
      because the schedule is. ``Trajectory.dts`` echoes the schedule, so a prescribed and an
      adaptive run report the same field.
    - Adaptive (``n_intervals``, ``steps_per_interval``): MALI's adaptive timestep as an analytic
      traced function inside the scan body. The velocity process runs first and the CFL is read from
      its output, which is MALI's own order (``fe_rk.F:258`` sets ``deltat`` from the
      ``normalVelocity`` solved at ``:639``, i.e. at this geometry). **The carried velocity is not
      that quantity**: the solver leads the composed tuple, so the carried ``u_edge`` is the solve
      at the previous geometry, and a CFL read from it is not MALI's dt. **``steps_per_interval`` is
      a capacity, not a count**: the number of steps a forcing interval takes is data-dependent, the
      scan's trip count is not, and the two are reconciled by compiling ``n_intervals * capacity``
      slots and skipping the ones past an interval's close with ``lax.cond``: zero velocity solves
      for a dead slot, and bitwise the unpadded run. The pre-flight asserts the capacity is enough
      at state0 and the post-flight asserts every interval actually closed (both concrete-only;
      traced calls skip). **Under ``stack=False`` it is no bound**: the length of a chunk, and an
      interval runs as many chunks as it takes (`_forward_unbounded`). Time is carried in whole
      seconds (MALI floors dt to seconds), so boundary alignment is exact. MALI's first globalStats
      record is the t=0 startup write of the initialized deltat (config_dt), not a step, so
      comparisons start at record 2.

    ``observe_interval`` and ``monitor`` are the adaptive mode's two record hooks (see
    :func:`_forward_adaptive`): the first stacks a per-forcing-interval observable, the second is a
    ``jax.debug.callback`` at the same instants, called as
    ``monitor(t_ends_yr, dts_yr, live, observed, record)`` with the interval's own per-slot arrays,
    so a driver can log and checkpoint on the host without owning the loop.

    ``dt_fixed`` is the ADAPTIVE mode's fixed-step argument (:func:`_forward_adaptive`); every other
    mode refuses it.

    ``dt_derivative`` / ``dt_limit`` (the module comment above :data:`DT_DERIVATIVES`): the adaptive
    step's derivative spelling and its declared limit, both ``dt_fixed``-shaped arguments of the
    adaptive scan, and every other mode refuses a non-default (a fixed or prescribed step has no CFL
    dependence to carry and no proposal to limit).

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state0: The start state.
        controls: The controls, or None for a forward run.
        processes: The composed processes.
        dt: The fixed step [yr], or None.
        n_steps: The fixed steps, or None.
        t0: The start time [yr].
        observe: The per-step observable, ``observe(mesh, state)``, or None for the ice volume.
        n_intervals: The forcing intervals, or None.
        steps_per_interval: The compiled step capacity, or None.
        dts: The prescribed schedule [yr], or None.
        observe_interval: The per-interval observable, ``observe_interval(mesh, state)``, or None.
        monitor: The host callback at each interval's close, or None.
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        dt_derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
        dt_limit: The adaptive step's declared limit: one of ``DT_LIMITS``.
        dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.
        cfl_record: The caller's hook for the step's own CFL record, or None.
        observe_step: The host callback at each live step, or None.
        stack: Whether the fields are stacked into the trajectory (else they reach ``monitor``
            only).

    Returns:
        The trajectory.

    Raises:
        ValueError: If the arguments do not name one stepping mode, or a mode's option is not its
            own.
        NotImplementedError: If a state's diagnostics are carried into a mode that does not keep
            them.
    """
    if observe is None:
        observe = _ice_volume
    adaptive = bool(getattr(config, "adaptive_timestep", False))
    _check_step_options(
        adaptive=adaptive,
        dts=dts,
        dt_fixed=dt_fixed,
        n_intervals=n_intervals,
        stack=stack,
        dt_derivative=dt_derivative,
        dt_limit=dt_limit,
        held=(dt_cfl, cfl_record),
    )
    _cfl = (
        _cfl_rule(dt_cfl, config, fixed=dts is None)
        if dt_fixed is not None or dts is not None
        else None
    )
    _check_held_and_booked(
        state0, processes, adaptive=adaptive, dts=dts, dt_fixed=dt_fixed, n_intervals=n_intervals
    )
    if dts is not None:
        # Prescribed first: it is a deliberate override of the config's own rule,
        # not a mode the config selects, so it cannot be reached by falling
        # through the adaptive branch.
        if any(
            a is not None
            for a in (
                dt,
                n_steps,
                n_intervals,
                steps_per_interval,
                observe_interval,
                monitor,
                observe_step,
            )
        ):
            raise ValueError(
                "dts (prescribed schedule) is exclusive with dt/n_steps, "
                "n_intervals/steps_per_interval and the adaptive record hooks "
                "(observe_interval/monitor/observe_step) — a run has one step sequence"
            )
        return _forward_prescribed(
            mesh,
            config,
            state0,
            controls,
            processes,
            dts=dts,
            t0=t0,
            observe=observe,
            **_given(dt_cfl=(_cfl, "record"), cfl_record=(cfl_record, None)),
        )
    if not adaptive:
        fixed_dt, steps = _fixed_steps(
            dt, n_steps, (n_intervals, steps_per_interval, observe_interval, monitor, observe_step)
        )
        return _forward_fixed(
            mesh,
            config,
            state0,
            controls,
            processes,
            dt=fixed_dt,
            n_steps=steps,
            t0=t0,
            observe=observe,
        )
    n_intervals, steps_per_interval = _adaptive_counts(dt, n_steps, n_intervals, steps_per_interval)
    if n_intervals == 0:
        # MALI's RECORD-0 startup diagnostic: a trajectory with no prognostic
        # steps. Not the scan with a trip count of zero — that would emit no
        # velocity solve at all, and the record is the solve (mpas_li_core.F:819).
        return _forward_startup(mesh, config, state0, controls, processes, t0=t0, observe=observe)
    return _forward_adaptive(
        mesh,
        config,
        state0,
        controls,
        processes,
        n_intervals=n_intervals,
        steps_per_interval=steps_per_interval,
        t0=t0,
        observe=observe,
        observe_interval=observe_interval,
        monitor=monitor,
        **_given(
            dt_fixed=(dt_fixed, None),
            dt_derivative=(dt_derivative, "held"),
            dt_limit=(dt_limit, "none"),
            dt_cfl=(None if _cfl == "abort" else _cfl, None),
            cfl_record=(cfl_record, None),
            observe_step=(observe_step, None),
            stack=(bool(stack), True),
        ),
    )


def _ice_volume(mesh: Mesh, state: ModelState) -> "jax.Array":
    """The total ice volume [m^3], the default per-step observable.

    Args:
        mesh: The MPAS mesh.
        state: The state.

    Returns:
        The volume.
    """
    return jnp.sum(state.H * mesh.area_cell)


def _check_step_options(
    *,
    adaptive: bool,
    dts: "np.ndarray | Sequence[float] | None",
    dt_fixed: "float | ArrayLike | None",
    n_intervals: "int | None",
    stack: bool,
    dt_derivative: str,
    dt_limit: str,
    held: "tuple[str | None, Callable[..., None] | None]",
) -> None:
    """Refuse a step option outside the mode that owns it.

    Args:
        adaptive: Whether the case runs MALI's adaptive step.
        dts: The prescribed schedule [yr], or None.
        dt_fixed: The fixed-dt optimizer's step, or None.
        n_intervals: The forcing intervals, or None.
        stack: Whether the fields are stacked into the trajectory.
        dt_derivative: The adaptive step's derivative spelling.
        dt_limit: The adaptive step's declared limit.
        held: A held step's CFL rule and its record hook, each or None.

    Raises:
        ValueError: If an option is not its mode's, or not one of its values.
    """
    if not stack and (dts is not None or not adaptive or n_intervals == 0):
        raise ValueError(
            "stack=False is the adaptive scan's: it needs "
            "config.adaptive_timestep, n_intervals > 0 and no prescribed dts"
        )

    if dt_derivative not in DT_DERIVATIVES:
        raise ValueError(f"dt_derivative must be one of {DT_DERIVATIVES}, got {dt_derivative!r}")
    if dt_limit not in DT_LIMITS:
        raise ValueError(f"dt_limit must be one of {DT_LIMITS}, got {dt_limit!r}")
    adaptive_only = (dt_derivative != "held", dt_limit != "none")
    if any(adaptive_only) and (
        dts is not None or dt_fixed is not None or not adaptive or n_intervals == 0
    ):
        raise ValueError(
            f"dt_derivative={dt_derivative!r} / dt_limit={dt_limit!r} are the ADAPTIVE "
            "scan's: they need config.adaptive_timestep, n_intervals > 0, no prescribed dts "
            "and no dt_fixed (a held step has no CFL dependence to carry or to limit)"
        )
    if (held[0] is not None or held[1] is not None) and dt_fixed is None and dts is None:
        raise ValueError(
            "dt_cfl / cfl_record are a HELD step's (dt_fixed or a prescribed dts): MALI's adaptive "
            "step is a fraction of the bound by construction"
        )


def _check_held_and_booked(
    state0: ModelState,
    processes: tuple[Process, ...],
    *,
    adaptive: bool,
    dts: "np.ndarray | Sequence[float] | None",
    dt_fixed: "float | ArrayLike | None",
    n_intervals: "int | None",
) -> None:
    """Refuse a fixed step outside the adaptive scan, and books the mode does not keep.

    Args:
        state0: The start state.
        processes: The composed processes.
        adaptive: Whether the case runs MALI's adaptive step.
        dts: The prescribed schedule [yr], or None.
        dt_fixed: The fixed-dt optimizer's step, or None.
        n_intervals: The forcing intervals, or None.

    Raises:
        ValueError: If ``dt_fixed`` is given outside the adaptive scan.
        NotImplementedError: If a state's diagnostics are carried into a mode that does not keep
            them.
    """
    if dt_fixed is not None and (dts is not None or not adaptive or n_intervals == 0):
        raise ValueError(
            "dt_fixed replaces the ADAPTIVE scan's step: it needs config.adaptive_timestep, "
            "n_intervals > 0 and no prescribed dts"
        )

    if state0.diagnostics is not None and (
        dts is not None
        or not adaptive
        or any(getattr(p, "integrator", None) == "ssp_rk" for p in processes)
    ):
        # the step's books are kept by the adaptive scan's forward-Euler step (`_booked`); an SSP-RK
        # step weights each stage's (`fe_rk.F:499-512`), which is not built
        raise NotImplementedError(
            "the step's diagnostics (ModelState.diagnostics) are booked by the adaptive scan's "
            "forward-Euler step; an SSP-RK step's stage-weighted books and a prescribed "
            "schedule's are not built"
        )


def _adaptive_counts(
    dt: "float | None",
    n_steps: "int | None",
    n_intervals: "int | None",
    steps_per_interval: "int | None",
) -> "tuple[int, int]":
    """The adaptive mode's forcing intervals and step capacity, each required.

    Args:
        dt: The fixed step, which the mode refuses.
        n_steps: The fixed steps, which the mode refuses.
        n_intervals: The forcing intervals.
        steps_per_interval: The compiled step capacity.

    Returns:
        The intervals and the capacity.

    Raises:
        ValueError: If a fixed step is given or a count is missing.
    """
    if dt is not None or n_steps is not None:
        raise ValueError(
            "config.adaptive_timestep is on: pass n_intervals/steps_per_interval, not dt"
        )
    if n_intervals is None or steps_per_interval is None:
        raise ValueError(
            "config.adaptive_timestep is on: n_intervals and steps_per_interval "
            "(the compiled per-interval step CAPACITY, an upper bound — see "
            "model.DEFAULT_STEP_CAPACITY) are required"
        )
    return n_intervals, steps_per_interval


def _fixed_steps(
    dt: "float | None", n_steps: "int | None", hooks: "tuple[Any, ...]"
) -> "tuple[float, int]":
    """The fixed-dt mode's step and count, refusing the adaptive mode's arguments.

    Args:
        dt: The fixed step [yr].
        n_steps: The fixed steps.
        hooks: The adaptive mode's counts and record hooks, each None here.

    Returns:
        The step and the count.

    Raises:
        ValueError: If the step or the count is missing, or an adaptive argument is given.
    """
    if dt is None or n_steps is None:
        raise ValueError("fixed-dt mode: dt and n_steps are required")
    if any(a is not None for a in hooks):
        raise ValueError(
            "n_intervals/steps_per_interval and the record hooks "
            "(observe_interval/monitor) require config.adaptive_timestep"
        )
    return dt, n_steps


def _forward_fixed(
    mesh: Mesh,
    config: "Config",
    state0: ModelState,
    controls: "Controls | None",
    processes: tuple[Process, ...],
    *,
    dt: float,
    n_steps: int,
    t0: float,
    observe: Callable[[Mesh, ModelState], Any],
) -> Trajectory:
    """The fixed-dt mode: ``n_steps`` steps of ``dt`` [yr] from ``t0``.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state0: The start state.
        controls: The controls, or None for a forward run.
        processes: The composed processes.
        dt: The step [yr].
        n_steps: The steps.
        t0: The start time [yr].
        observe: The per-step observable.

    Returns:
        The trajectory.
    """
    _preflight_cfl(mesh, state0, dt)

    # MALI's initialization runs li_calve_ice once, with dt forced to 0, before the first step
    # (mpas_li_core.F:820-843): threshold-type front maintenance fires on the initial state,
    # rate-based laws are inert by construction. Cold init only: the call is guarded
    # `if (.not. config_do_restart)`, so a resumed run (t0 > 0, the restart convention above) must
    # not re-apply it; the checkpoint already carries the cleaned state. Processes opt in via
    # `applies_at_init`, set by their factories (calving_mask_process,
    # remove_{icebergs,small_islands}); restore does not apply at init (it lives in the integrator,
    # not li_calve_ice: mpas_li_calving.F:414 vs :534). And it RUNS after the startup velocity SOLVE
    # (:819 before :838), so with a solver leading the tuple it fires inside the first step, after
    # the head (`cold_start_split` carries the source read).
    at_init, after_solve = cold_start_split(processes, t0)
    state0 = _apply_at_init(mesh, config, state0, controls, at_init, t0)

    def step(state: "ModelState", t: "jax.Array") -> tuple:
        for k, process in enumerate(processes):
            state = process(mesh, config, state, controls, dt, t)
            if k == 0:
                state = after_first_solve(mesh, config, state, controls, after_solve, t0, t == t0)
        return state, observe(mesh, state)

    times = t0 + dt * jnp.arange(n_steps)
    final_state, observed = jax.lax.scan(checkpointed(step), state0, times)
    return Trajectory(state=final_state, observed=observed)


def _forward_prescribed(
    mesh: Mesh,
    config: "Config",
    state0: ModelState,
    controls: "Controls | None",
    processes: tuple[Process, ...],
    *,
    dts: "np.ndarray | Sequence[float]",
    t0: float,
    observe: Callable[[Mesh, ModelState], Any],
    dt_cfl: str = "record",
    cfl_record: "Callable[..., None] | None" = None,
) -> Trajectory:
    """The forward over a prescribed schedule, one scan.

    The prescribed scan (see :func:`forward`): the schedule is the scanned input, so the trip
    count is ``len(dts)`` and no trip-count premise exists to guard, which is the structural
    difference from the adaptive path, where the count is compiled and the pre/post-flight pair
    exists to defend it.

    Time is carried in whole seconds, MALI's own dt quantum (fe_rk.F floors dt to seconds and its
    log prints whole-second values), so a prescribed axis and an adaptive one are the same axis and
    the annual instants coincide exactly.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state0: The start state.
        controls: The controls, or None for a forward run.
        processes: The composed processes.
        dts: The prescribed schedule [yr].
        t0: The start time [yr].
        observe: The per-step observable, ``observe(mesh, state)``, or None for the ice volume.
        dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.
        cfl_record: The caller's hook for the step's own CFL record, or None.

    Returns:
        The trajectory.
    """
    d_yr = np.asarray(dts, dtype=np.float64).reshape(-1)
    _preflight_prescribed(d_yr, config, t0)

    # The cold-start projection, placed after the first step's head solve when a
    # solver leads the tuple — MALI's :819-then-:838 order (`cold_start_split`).
    at_init, after_solve = cold_start_split(processes, t0)
    state0 = _apply_at_init(mesh, config, state0, controls, at_init, t0)

    d_s = jnp.asarray(np.rint(d_yr * SECONDS_PER_YEAR))
    t0_s = float(t0) * SECONDS_PER_YEAR
    leads = bool(processes) and bool(getattr(processes[0], "refreshes_velocity", False))

    def step(carry: tuple, dt_s: "jax.Array") -> tuple[tuple, tuple]:
        state, t_s = carry
        dt_yr = dt_s / SECONDS_PER_YEAR
        t_yr = t_s / SECONDS_PER_YEAR
        record = None
        for k, process in enumerate(processes):
            state = process(mesh, config, state, controls, dt_yr, t_yr)
            if k == 0:
                state = after_first_solve(
                    mesh, config, state, controls, after_solve, t0, t_s == t0_s
                )
                if leads:
                    # The step's own CFL RECORD, read where MALI reads it: off the velocity this
                    # step advects with, after the head's solve
                    record = cfl_bound_s(mesh, state, config)
        if record is None:
            record = cfl_bound_s(mesh, state, config)
        return (state, t_s + dt_s), (observe(mesh, state), record[0], record[1])

    (final_state, _), (observed, cfl_s, cfl_edge) = jax.lax.scan(
        checkpointed(step), (state0, jnp.asarray(t0_s)), d_s
    )
    # The prescribed step records its bound and does not abort here. The mode's uses are MALI's own
    # realised schedule (admissible by construction: MALI took it) and the FD arms held on a
    # gradient walk's schedule, whose base step sits at the bound when the CFL fraction is 1.0 (the
    # toy gates), so a perturbation lowers the bound under the held step by rounding; MALI's strict
    # check there would refuse the arm the gate exists to run. The abort is the fixed step's
    # (`postflight_adaptive`, MALI's fixed-dt mode), and a caller that holds a schedule as an input
    # (the driver's `--dt-schedule`) asks for `dt_cfl = "abort"`: the refusal is the model's, on a
    # concrete schedule and under a trace alike.
    #
    # The returned fields keep the trajectory's build order, so the default program's equations are
    # unchanged (the gate, when asked for, follows them).
    dts_yr = d_s / SECONDS_PER_YEAR
    t_ends_yr = (jnp.asarray(t0_s) + jnp.cumsum(d_s)) / SECONDS_PER_YEAR
    cfl_yr = cfl_s / SECONDS_PER_YEAR
    if dt_cfl == "abort" or cfl_record is not None:
        final_state, observed = _prescribed_cfl_gate(
            (final_state, observed), (d_s, cfl_s), (dts_yr, cfl_yr), dt_cfl, cfl_record
        )
    return Trajectory(
        state=final_state,
        observed=observed,
        dts=dts_yr,
        # The comparison instants are the MODEL'S (see Trajectory.t_ends):
        # accumulated in whole seconds, which `d_s` already is.
        t_ends=t_ends_yr,
        cfl_bound=cfl_yr,
        cfl_edge=cfl_edge,
    )


def _prescribed_cfl_gate(
    outputs: "tuple[ModelState, Any]",
    seconds: "tuple[jax.Array, jax.Array]",
    years: "tuple[jax.Array, jax.Array]",
    dt_cfl: str,
    cfl_record: "Callable[..., None] | None",
) -> "tuple[ModelState, Any]":
    """A prescribed schedule's CFL rule and record: traced through `cfl_gate`, else on the host.

    Args:
        outputs: The final state and the observations.
        seconds: The steps and their bounds [s].
        years: The steps and their bounds [yr].
        dt_cfl: The schedule's CFL rule.
        cfl_record: The caller's hook for the step's own CFL record, or None.

    Returns:
        The final state and the observations, through the gate under a trace.
    """
    (d_s, cfl_s), (dts_yr, cfl_yr) = seconds, years
    every = jnp.ones(d_s.shape, bool)
    if isinstance(cfl_s, jax.core.Tracer):
        return cfl_gate(
            outputs,
            (d_s, every, cfl_s),
            (dts_yr, every, cfl_yr),
            abort=dt_cfl == "abort",
            record=cfl_record,
            where="prescribed",
        )
    if cfl_record is not None:
        cfl_record(np.asarray(dts_yr), np.asarray(every), np.asarray(cfl_yr))
    if dt_cfl == "abort":
        _postflight_cfl_abort(d_s, cfl_s, None, "prescribed")
    return outputs


def _forward_startup(
    mesh: Mesh,
    config: "Config",
    state0: ModelState,
    controls: "Controls | None",
    processes: "tuple[Process, ...]",
    *,
    t0: float,
    observe: Callable[[Mesh, ModelState], Any],
) -> Trajectory:
    """**MALI's RECORD-0 startup diagnostic**.

    The trajectory with no prognostic steps (``n_intervals = 0``).

    It is not a degenerate case of the scan; it is MALI'S own initialization, read at the source.
    ``mpas_li_core.F:816-843``, cold init: the velocity solve runs first on the state as read
    (``:819``, ``li_velocity_solve`` with ``solveVelo = .true.``), then ``li_calve_ice`` runs with
    ``deltat`` forced to 0 (``:832-843``, ``.not. config_do_restart`` guarded). With
    ``config_start_time == config_stop_time`` MALI writes that record and stops, which is what a
    staged diagnostic case is, and what a snapshot inversion optimizes: one velocity solve at the
    initial geometry, differentiated with respect to the controls.

    **Why it is a mode of ``forward`` and not a second entry point.** The inversion path and the
    production path are the same path rather than two paths gated equal, and a snapshot inversion
    that reached the backend directly would be the second path. The same constructor, the same
    composed tuple, the same processes; only the number of prognostic steps is zero.

    ``cold_start_split`` places the ``applies_at_init`` projections on the correct side of the
    head: after it when a velocity process leads (MALI's ``:819``-then-``:838``), before it
    otherwise. The projections do run (they are init, not a step) and they cannot change the
    velocity this trajectory carries, because that velocity was solved before them.

    One RECORD is emitted, because MALI emits one: ``observe`` fires at the startup state with a
    leading axis of 1, and ``t_ends`` carries ``t0``. ``dts`` and ``live`` stay ``None`` (there is
    no schedule, exactly as on the fixed-dt path), so a driver's interval post-flight has nothing to
    check rather than something to mis-shape.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state0: The start state.
        controls: The controls, or None for a forward run.
        processes: The composed processes.
        t0: The start time [yr].
        observe: The per-step observable, ``observe(mesh, state)``, or None for the ice volume.

    Returns:
        The trajectory of the one startup record.
    """
    if not processes:
        raise NotImplementedError(
            "a zero-interval run has no processes to diagnose with — the record-0 "
            "diagnostic IS the composed tuple's velocity head applied to state0"
        )
    at_init, after_solve = cold_start_split(processes, t0)
    state = _apply_at_init(mesh, config, state0, controls, at_init, t0, booked=True)
    # The HEAD only. MALI's init runs the velocity solve and `li_calve_ice`, and
    # nothing else — no advection, no surface mass balance, no thermal column.
    # Folding the whole tuple here would advance the state by one step with an
    # undefined dt, which is what "no prognostic steps" excludes.
    state = processes[0](mesh, config, state, controls, 0.0, t0)
    state = _apply_at_init(mesh, config, state, controls, after_solve, t0, booked=True)
    return Trajectory(
        state=state,
        observed=jax.tree.map(lambda a: jnp.asarray(a)[None], observe(mesh, state)),
        t_ends=jnp.asarray([float(t0)]),
    )


def _forward_adaptive(
    mesh: Mesh,
    config: "Config",
    state0: ModelState,
    controls: "Controls | None",
    processes: tuple[Process, ...],
    *,
    n_intervals: int,
    steps_per_interval: int,
    t0: float,
    observe: Callable[[Mesh, ModelState], Any],
    observe_interval: "Callable[[Mesh, ModelState], Any] | None" = None,
    monitor: "Callable[..., None] | None" = None,
    dt_fixed: "float | ArrayLike | None" = None,
    dt_derivative: str = "held",
    dt_limit: str = "none",
    dt_cfl: str = "abort",
    cfl_record: "Callable[..., None] | None" = None,
    observe_step: "Callable[..., None] | None" = None,
    stack: bool = True,
) -> Trajectory:
    """The forward over MALI's adaptive schedule as one traced scan.

    **MALI's adaptive schedule as one traced scan over the whole trajectory, with a data-dependent
    number of steps per forcing interval.**.

    There is one stepping path, so the path a gradient crosses is the path production runs, by
    construction rather than by a gate holding two paths equal.

    **The reconciliation is the FEM grid's.** ``lax.scan`` needs its trip count at compile time; the
    FEM grid has the same problem (a data-dependent one-ring size) and its answer is a fixed
    capacity with the padding made exactly inert. Here:

    * the outer scan runs over the ``n_intervals`` forcing intervals;
    * the inner scan runs ``capacity`` slots per interval;
    * a slot whose interval has already closed is skipped by ``lax.cond``, which executes **one
      branch**, so the padding costs **zero velocity solves** (the solve counter reads the LIVE
      count, not the slot count) and the trajectory is **bitwise** the unpadded one.

    **What makes the padding exactly inert** is that the dead branch is the identity on the carry,
    not a step with ``dt = 0``. A zero-length step is not a no-op in this model: MALI's own cold
    init runs ``li_calve_ice`` with ``dt`` forced to 0 precisely because threshold projections fire
    at dt = 0 (``mpas_li_core.F:820-843``), and the front-maintenance family declares
    ``applies_at_init`` for that reason. Masking by dt would have applied those projections once per
    dead slot.

    **The schedule is MALI's, term for term.** ``adaptive_head`` hoists the velocity process, reads
    the CFL from the velocity solved at this geometry (``fe_rk.F:258`` on the solve at ``:639``) and
    aligns to the absolute force-interval grid. Nothing about MALI's rule is simplified by the
    capacity: the capacity decides only how many slots are compiled, and the post-flight refuses if
    the realised schedule needed more.

    **The RECORD instants are the forcing boundaries.** ``observe`` fires per slot (cheap, padded);
    ``observe_interval`` fires at each interval's close and is where a caller puts the fields it
    writes per record, which the per-step stack would otherwise have to be big enough to hold.
    ``monitor``, if given, is a ``jax.debug.callback`` at the same instants: it is how a driver
    keeps its logging, checkpointing and wall accounting on the host without owning the loop, and it
    is transformation-transparent: ``jax.grad`` runs straight through it.

    ``steps_per_interval`` is the capacity: a capacity equal to an interval's step count compiles
    the identical schedule, and the pre-flight's premise is an inequality.

    **The optimizer's fixed step, ``None`` on every path but the fixed-dt optimizer's.**
    ``dt_fixed`` [s] replaces the CFL proposal in every slot's head (`adaptive_head`): MALI's own
    fixed-dt mode, aligned to the force-interval grid as the proposal is, so a walk's schedule is a
    constant of the control rather than a function of it: the trials, the gradient and the
    Gauss–Newton products of one outer iterate share it and dt has no derivative path. It lives here
    because a step's dt is decided in the scan's head; the prescribed mode (``dts=``) is a host loop
    over intervals without the record hooks the cost reads. **An ``(opening, held)`` pair** holds a
    shorter opening step at the walk's first slot (:func:`held_step_s`): a constant of the control
    like the held step, so the schedule still has no derivative path.

    **``stack=False`` stacks nothing for the run.** Each interval's per-slot observables and its
    record reach the ``monitor`` (which it requires) and leave the scan: the returned trajectory's
    ``observed`` and ``interval_observed`` are ``None`` and its schedule is the default's. **And it
    has no step capacity** (:func:`_forward_unbounded`): its interval runs the slots below as chunks
    until it closes, the first chunk this function's own program. A long forward then allocates no
    whole-run buffer of fields, which would grow with the number of intervals. The default stacks,
    as every caller that differentiates or reads the trajectory needs.

    ``dt_derivative`` / ``dt_limit``: the step's derivative spelling and its declared limit, handed
    to the head slot by slot (the module comment above :data:`DT_DERIVATIVES`). Each slot also
    records the step's raw advective bound and the entry that set it (``Trajectory.cfl_bound`` /
    ``.cfl_edge``), and under ``dt_fixed`` the post-flight reads MALI's CFL abort on it.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state0: The start state.
        controls: The controls, or None for a forward run.
        processes: The composed processes.
        n_intervals: The forcing intervals.
        steps_per_interval: The compiled step capacity: slots per forcing interval.
        t0: The start time [yr].
        observe: The per-step observable, ``observe(mesh, state)``, or None for the ice volume.
        observe_interval: The per-interval observable, ``observe_interval(mesh, state)``, or None.
        monitor: The host callback at each interval's close, or None.
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        dt_derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
        dt_limit: The adaptive step's declared limit: one of ``DT_LIMITS``.
        dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.
        cfl_record: The caller's hook for the step's own CFL record, or None.
        observe_step: The host callback at each live step, or None.
        stack: Whether the fields are stacked into the trajectory (else they reach ``monitor``
            only).

    Returns:
        The trajectory.

    Raises:
        ValueError: If the capacity is below 1, or ``stack`` is False without ``monitor``.
    """
    capacity = int(steps_per_interval)
    if capacity < 1:
        raise ValueError(f"steps_per_interval (the step capacity) must be >= 1, got {capacity}")
    if not stack and monitor is None:
        raise ValueError(
            "stack=False hands each interval's fields to the monitor, and none is given"
        )
    t0_s = float(t0) * SECONDS_PER_YEAR
    # stack=False has no step capacity (below): the capacity premise is not checked
    if dt_fixed is None:
        if stack:
            _preflight_adaptive(mesh, state0, config, capacity, t0_s)
    else:
        _preflight_fixed(dt_fixed, config, capacity if stack else math.inf)

    # The cold-start projection, placed after the first slot's head solve when a
    # solver leads the tuple — MALI's :819-then-:838 order (`cold_start_split`).
    at_init, after_solve = cold_start_split(processes, t0)
    state0 = _apply_at_init(mesh, config, state0, controls, at_init, t0)

    # The force-interval grid is absolute — ``k * config_adaptive_timestep_
    # force_interval`` from the simulation start, which is where MALI's own alarm
    # keys off (fe_rk.F:1450-1481) and what `adaptive_dt`'s `to_next` aligns to.
    # A restart at a mid-interval t0 therefore closes the remainder of the
    # interval it lands in first, exactly as `_preflight_prescribed` requires of
    # a given schedule.
    targets_np = force_targets_s(config, t0_s, n_intervals)
    spans = None if _force_grid_s(config) is None else np.diff(np.concatenate([[t0_s], targets_np]))
    # The fixed step's abort stops the walk at its first violating step, as MALI's does
    # (`fe_rk.F:988-994`): a carried flag, set by a live slot whose step exceeds its own raw bound,
    # makes every later slot dead, so a refused walk solves nothing past its violation; the gate
    # below refuses it on the record. Carried only under the abort: every other program (the
    # adaptive default, a recorded fixed step, a prescribed schedule) is untouched.
    stops = stops_at_violation(dt_fixed, dt_cfl)

    slot = _slot_fn(
        mesh,
        config,
        controls,
        processes,
        after_solve=after_solve,
        clock=(t0, t0_s),
        stops=stops,
        held=(dt_fixed, dt_derivative, dt_limit),
        observers=(observe, observe_step),
    )

    if not stack:
        return _forward_unbounded(
            mesh,
            config,
            slot,
            state0,
            t0_s,
            jnp.asarray(targets_np),
            capacity,
            stops,
            observe_interval,
            monitor,
            spans,
            dt_fixed,
            cfl_record,
        )

    interval = _interval_fn(mesh, slot, capacity, stops, (observe_interval, monitor))

    carry0: "tuple[Any, ...]" = (state0, jnp.asarray(t0_s)) + (
        (jnp.asarray(False),) if stops else ()
    )
    carry_end, per = cast(
        "tuple[tuple[Any, ...], tuple[Any, ...]]",
        jax.lax.scan(interval, carry0, jnp.asarray(targets_np)),
    )
    return _adaptive_trajectory(
        config,
        carry_end[0],
        *_per_interval(per),
        capacity,
        spans,
        stops,
        dt_fixed,
        cfl_record,
    )


def _slot_fn(
    mesh: Mesh,
    config: "Config",
    controls: "Controls | None",
    processes: tuple[Process, ...],
    *,
    after_solve: "tuple[Process, ...]",
    clock: "tuple[float, float]",
    stops: bool,
    held: "tuple[float | ArrayLike | None, str, str]",
    observers: "tuple[Callable[[Mesh, ModelState], Any], Callable[..., None] | None]",
) -> "Callable[[tuple, None], tuple]":
    """The adaptive scan's slot: one capacity slot of a forcing interval, a step or a hold.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        controls: The controls, or None.
        processes: The composed processes.
        after_solve: The cold start's processes after the first head solve.
        clock: The start [yr] and [s].
        stops: Whether a step over its own bound stops the walk (the fixed step's abort).
        held: The fixed-dt optimizer's step or None, the step's derivative spelling and its limit.
        observers: The per-step observable and the host callback at each live step, or None.

    Returns:
        The slot, ``slot(carry, None) -> (carry, outputs)``.
    """
    t0, t0_s = clock
    dt_fixed, dt_derivative, dt_limit = held
    observe, observe_step = observers

    def slot(carry: tuple, _: None) -> tuple:
        if stops:
            state, t_s, target_s, stopped = carry
        else:
            state, t_s, target_s = carry
        # The liveness test, in whole seconds. `adaptive_dt` mins against the
        # seconds to the next boundary, so a step lands short of the boundary or
        # exactly on it and never past — `t_s == target_s` is the closed state.
        live = t_s < target_s - 0.5
        if stops:
            live = live & jnp.logical_not(stopped)
            carry = (state, t_s, target_s)

        def advance(c: tuple) -> tuple[tuple, tuple]:
            state, t_s, target_s = c
            if state.diagnostics is not None:
                # MALI zeroes the step's books at its start (`fe_rk.F:210-212`)
                state = state.with_(diagnostics=jax.tree.map(jnp.zeros_like, state.diagnostics))
            dt_s, proposed_s, state, rest, (cfl_s, cfl_edge) = adaptive_head(
                mesh,
                config,
                state,
                controls,
                processes,
                t_s,
                after_solve=_after_solve_hook(mesh, config, controls, after_solve, (t0, t0_s), t_s),
                **_given(
                    dt_fixed_s=(_held_dt_s(dt_fixed, t_s, t0_s), None),
                    dt_derivative=(dt_derivative, "held"),
                    dt_limit=(dt_limit, "none"),
                ),
            )
            dt_yr = dt_s / SECONDS_PER_YEAR
            t_yr = t_s / SECONDS_PER_YEAR
            for process in rest:
                state = _booked(process, mesh, config, state, controls, dt_yr, t_yr)
            if observe_step is not None:
                # the step's final state, on the LIVE branch only, for a caller's own effect (MALI's
                # per-step streams); it returns nothing, so it holds no output
                observe_step(mesh, state, t_s + dt_s, dt_s, cfl_s)
            return (state, t_s + dt_s, target_s), (dt_s, proposed_s, cfl_s, cfl_edge)

        def hold(c: tuple) -> tuple:
            _st, t_held, _tg = c
            zero = t_held * 0.0
            return c, (zero, zero, zero, jnp.int32(-1))

        carry, (dt_s, proposed_s, cfl_s, cfl_edge) = jax.lax.cond(live, advance, hold, carry)
        out = (observe(mesh, carry[0]), dt_s, proposed_s, live, carry[1], cfl_s, cfl_edge)
        if stops:
            # the violation MALI aborts on: a live step above its own raw bound (seconds)
            carry = (*carry, stopped | (live & (dt_s > cfl_s)))
        # The slot's end time comes off the clock, not from a cumulative sum of
        # the schedule: `carry[1]` is the model's own whole-second clock, so the
        # time axis is exact rather than reconstructed. A dead slot reports the
        # interval's closing instant, which is where its held state sits.
        return carry, out

    return slot


def _after_solve_hook(
    mesh: Mesh,
    config: "Config",
    controls: "Controls | None",
    after_solve: "tuple[Process, ...]",
    clock: "tuple[float, float]",
    t_s: "jax.Array",
) -> "Callable[[ModelState], ModelState] | None":
    """The cold start's processes after the first head solve, as the head's hook, or None.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        controls: The controls, or None.
        after_solve: The processes; none makes no hook.
        clock: The start [yr] and [s].
        t_s: The step's start [s].

    Returns:
        The hook, or None.
    """
    if not after_solve:
        return None
    t0, t0_s = clock

    def hook(s: "ModelState", _t: "jax.Array" = t_s) -> "ModelState":
        return after_first_solve(mesh, config, s, controls, after_solve, t0, _t == t0_s)

    return hook


def _held_dt_s(
    dt_fixed: "float | ArrayLike | None", t_s: "jax.Array", t0_s: float
) -> "ArrayLike | None":
    """The fixed-dt optimizer's step at a slot [s], or None without one.

    Args:
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        t_s: The slot's start [s].
        t0_s: The run's start [s].

    Returns:
        The step, or None.
    """
    return None if dt_fixed is None else held_step_s(dt_fixed, t_s, t0_s)


def _interval_fn(
    mesh: Mesh,
    slot: "Callable[[tuple, None], tuple]",
    capacity: int,
    stops: bool,
    hooks: "tuple[Callable[[Mesh, ModelState], Any] | None, Callable[..., None] | None]",
) -> "Callable[[tuple, jax.Array], tuple]":
    """The adaptive scan's forcing interval: ``capacity`` slots, and the interval's records.

    Args:
        mesh: The MPAS mesh.
        slot: The slot (`_slot_fn`).
        capacity: The slots per interval.
        stops: Whether the carry holds the fixed step's stop.
        hooks: The per-interval observable and the host callback at each interval's close, each
            or None.

    Returns:
        The interval, ``interval(carry, target_s) -> (carry, per_slot)``.
    """
    observe_interval, monitor = hooks

    def interval(carry: tuple, target_s: "jax.Array") -> tuple:
        if stops:
            state, t_s, stopped = carry
            (state, t_s, _, stopped), per_slot = jax.lax.scan(
                checkpointed(slot), (state, t_s, target_s, stopped), None, length=capacity
            )
        else:
            state, t_s = carry
            (state, t_s, _), per_slot = jax.lax.scan(
                checkpointed(slot), (state, t_s, target_s), None, length=capacity
            )
        observed, dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge = per_slot
        record = None if observe_interval is None else observe_interval(mesh, state)
        if monitor is not None:
            # Ordered, so a per-interval checkpoint appends its records in the order the run
            # produced them. `jax.debug.callback` is dropped by AD rather than taped, so attaching a
            # monitor does not make the production path a different path from the inversion one,
            # which is the property this whole function exists to establish.
            #
            # The per-step CFL record rides as two trailing arguments, so a five-argument monitor
            # keeps working and a driver that banks the limiting edge per step takes them.
            jax.debug.callback(
                monitor,
                ends_s / SECONDS_PER_YEAR,
                dts_s / SECONDS_PER_YEAR,
                live,
                observed,
                record,
                cfl_s / SECONDS_PER_YEAR,
                cfl_edge,
                ordered=True,
            )
        carry_out = (state, t_s, stopped) if stops else (state, t_s)
        per = (observed, dts_s, proposed_s, live, ends_s, record, cfl_s, cfl_edge)
        return carry_out, (per + (stopped,) if stops else per)

    return interval


class _Schedule(NamedTuple):
    """An adaptive run's raw schedule, per forcing interval and slot [s]."""

    dts_s: Any
    proposed_s: Any
    live: Any
    ends_s: Any
    cfl_s: Any
    cfl_edge: Any
    stopped: Any  # the fixed step's stopped intervals, or None


def _per_interval(per: "tuple[Any, ...]") -> "tuple[tuple[Any, Any], _Schedule]":
    """The stacked scan's per-interval outputs: the observations and records, and the schedule.

    Args:
        per: The interval scan's stacked outputs.

    Returns:
        The observations and the records; the schedule.
    """
    observed, dts_s, proposed_s, live, ends_s, records, cfl_s, cfl_edge = per[:8]
    stopped = per[8] if len(per) > 8 else None
    return (observed, records), _Schedule(dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge, stopped)


def _adaptive_trajectory(
    config: "Config",
    final_state: ModelState,
    stacks: tuple,
    schedule: "_Schedule",
    width: int,
    spans: "np.ndarray | None",
    abort: bool,
    dt_fixed: "float | ArrayLike | None",
    cfl_record: "Callable[..., None] | None",
) -> Trajectory:
    """The adaptive forward's post-flight and its returned trajectory.

    The adaptive forward's post-flight and its returned trajectory, on a schedule ``width`` slots
    per forcing interval: the compiled capacity on the stacked scan, the widest interval's chunks on
    the unbounded one (:func:`_forward_unbounded`). Both forms share it.

    Args:
        config: The case's configuration.
        final_state: The scan's final state.
        stacks: The observations and the records.
        schedule: The raw schedule.
        width: The schedule's slots per forcing interval.
        spans: Each forcing interval's span [s], or None.
        abort: Whether a step over its bound refuses the run.
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        cfl_record: The caller's hook for the step's own CFL record, or None.

    Returns:
        The trajectory.
    """
    observed, records = stacks
    sch = schedule
    postflight_adaptive(
        sch.dts_s,
        sch.proposed_s,
        sch.live,
        config,
        width,
        cfl_bound_s=sch.cfl_s,
        fixed=abort,
        stopped=sch.stopped,
        spans_s=spans,
    )

    n_slots = sch.dts_s.shape[0] * width

    def flat(a: "jax.Array") -> "jax.Array":
        return a.reshape((n_slots,) + a.shape[2:])

    # the returned fields in the trajectory's build order, so the default program's equations are
    # unchanged (the gate, when asked for, follows them)
    observed_f = jax.tree.map(flat, observed)
    dts_yr = flat(sch.dts_s) / SECONDS_PER_YEAR
    t_ends_yr = flat(sch.ends_s) / SECONDS_PER_YEAR
    per_interval = sch.live.sum(axis=1)
    live_f = flat(sch.live)
    cfl_yr = flat(sch.cfl_s) / SECONDS_PER_YEAR
    cfl_edge_f = flat(sch.cfl_edge)
    if dt_fixed is not None and (abort or cfl_record is not None):
        # the held step's CFL rule and record under a trace too (`cfl_gate`); on a concrete
        # schedule the post-flight above has aborted, and the record goes to the caller
        if isinstance(sch.cfl_s, jax.core.Tracer):
            final_state, observed_f, records = cfl_gate(
                (final_state, observed_f, records),
                (sch.dts_s, sch.live, sch.cfl_s),
                (dts_yr, live_f, cfl_yr),
                abort=abort,
                record=cfl_record,
                where="fixed",
            )
        elif cfl_record is not None:
            cfl_record(np.asarray(dts_yr), np.asarray(live_f).astype(bool), np.asarray(cfl_yr))
    return Trajectory(
        state=final_state,
        observed=observed_f,
        dts=dts_yr,
        t_ends=t_ends_yr,
        steps_per_interval=per_interval,
        live=live_f,
        interval_observed=records,
        cfl_bound=cfl_yr,
        cfl_edge=cfl_edge_f,
        stopped=sch.stopped,
    )


class _IntervalSink:
    """The host side of :func:`_forward_unbounded`.

    Each chunk's per-slot fields as it runs, and at each interval's close one monitor call with the
    interval's chunks joined — the monitor's contract (one call a forcing interval, per-slot arrays)
    unchanged, the arrays as long as the interval's chunks. It keeps each interval's raw schedule
    for the post-flight and the returned trajectory. An interval whose single chunk closed it
    reaches the monitor as the arrays the callback delivered, untouched.
    """

    def __init__(self, monitor: "Callable[..., None] | None") -> None:
        """Start an empty sink.

        Args:
            monitor: The host callback at each interval's close, or None.
        """
        self.monitor = monitor
        self.chunks: list = []
        self.closed: list = []

    def push(
        self,
        ends_yr: "np.ndarray",
        dts_yr: "np.ndarray",
        live: tuple,
        observed: "ArrayLike",
        cfl_yr: "np.ndarray",
        cfl_edge: "np.ndarray",
        raw: tuple,
    ) -> None:
        self.chunks.append((ends_yr, dts_yr, live, observed, cfl_yr, cfl_edge, raw))

    def close(self, record: object, t_s: float, stopped: "ArrayLike") -> None:
        ch, self.chunks = self.chunks, []
        raws = [tuple(np.asarray(x) for x in c[6]) for c in ch]
        self.closed.append((raws, np.asarray(t_s), bool(np.asarray(stopped))))
        if self.monitor is None:
            return
        if len(ch) == 1:
            args = ch[0][:6]
        elif ch:

            def cat(*xs: "np.ndarray") -> "np.ndarray":
                return np.concatenate([np.asarray(x) for x in xs])

            cols = list(zip(*(c[:6] for c in ch)))
            args = [cat(*cols[i]) for i in (0, 1, 2)]
            args += [jax.tree.map(cat, *cols[3])]
            args += [cat(*cols[4]), cat(*cols[5])]
        else:
            # no chunk ran: the abort had stopped the walk before this interval; an interval with no
            # live step, as the stacked scan hands it (`_monitor` returns on it)
            t = np.asarray(t_s)
            e = np.zeros((0,), t.dtype)
            args = (e, e, np.zeros((0,), bool), None, e, np.zeros((0,), np.int32))
        ends, dts, live, observed, cfl, edge = args
        self.monitor(ends, dts, live, observed, record, cfl, edge)

    def schedule(self, capacity: int) -> tuple:
        """Each interval's raw schedule, padded to the widest interval's chunks.

        Each interval's raw schedule, padded to the widest interval's chunks with dead slots as
        the stacked scan pads (dt, proposal and bound 0, the edge -1, the end the interval's
        closing instant, not live): ``(dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge,
        stopped)``, the stacked scan's shapes when every interval closed in one chunk.

        Args:
            capacity: The compiled step capacity: slots per forcing interval.

        Returns:
            The schedule.
        """
        n = len(self.closed)
        width = capacity * max([len(r) for r, _, _ in self.closed] + [1])
        first = next((r[0] for r, _, _ in self.closed if r), None)
        fdt = first[0].dtype if first is not None else np.float64
        edt = first[5].dtype if first is not None else np.int32
        dts = np.zeros((n, width), fdt)
        prop = np.zeros((n, width), fdt)
        live = np.zeros((n, width), bool)
        ends = np.zeros((n, width), fdt)
        cfl = np.zeros((n, width), fdt)
        edge = np.full((n, width), -1, edt)
        stopped = np.zeros((n,), bool)
        for i, (raws, t_s, st) in enumerate(self.closed):
            ends[i] = t_s
            stopped[i] = st
            j = 0
            for d, p, e, c, lv, ed in raws:
                k = j + d.shape[0]
                dts[i, j:k], prop[i, j:k], ends[i, j:k] = d, p, e
                cfl[i, j:k], live[i, j:k], edge[i, j:k] = c, lv, ed
                j = k
        return dts, prop, live, ends, cfl, edge, stopped


def _forward_unbounded(
    mesh: Mesh,
    config: "Config",
    slot: Callable,
    state0: ModelState,
    t0_s: float,
    targets: jax.Array,
    capacity: int,
    stops: bool,
    observe_interval: "Callable[[Mesh, ModelState], Any] | None",
    monitor: "Callable[..., None] | None",
    spans: "np.ndarray | None",
    dt_fixed: "float | ArrayLike | None",
    cfl_record: "Callable[..., None] | None",
) -> Trajectory:
    """**The production forward has no step capacity**.

    ``stack=False``'s forcing interval closes however many steps it takes.

    The stacked scan compiles ``capacity`` slots an interval, and an interval that needs more is
    left short: every later year runs mis-timed against its forcing and the post-flight refuses the
    run at its end. Here the interval is a ``lax.while_loop`` over chunks, each chunk the stacked
    form's inner scan of ``capacity`` slots verbatim (`slot`, the same function), run until the
    interval closes:

    * an interval that closes within one chunk runs the stacked form's program, so a run whose every
      interval closed within its capacity is bitwise the stacked one: the state, the schedule and
      every field its monitor receives
      (`test_a_forward_STACKING_NOTHING_hands_its_monitor_the_same_fields_and_same_state`);
    * an interval that needs more runs another chunk, and the run is bitwise the stacked forward at
      a capacity that never binds: the capacity is forward-neutral, and it cannot be hit
      (`test_the_production_forward_closes_an_interval_PAST_its_capacity_bitwise_a_wider_one`).

    The chunk's slots reach the host as it runs (:class:`_IntervalSink`), and at the interval's
    close the monitor gets one call with the interval's chunks joined. The loop also ends on MALI's
    min-step hard error (a live proposal below ``config_min_adaptive_timestep``,
    ``fe_rk.F:1440-1443``), on a live step of zero length and on the fixed step's abort stop, each
    of which the post-flight refuses, so a run that cannot close an interval does not loop.

    **Only ``stack=False``.** A stacked or differentiated forward keeps the compiled capacity:
    reverse mode needs a fixed trip count, and the stacks a fixed shape. It runs eagerly: the
    schedule is read back from the host after the scan, and under a trace the trajectory carries the
    state alone.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        slot: One slot of the scan.
        state0: The start state.
        t0_s: The start time [s].
        targets: The intervals' closing instants [s].
        capacity: The compiled step capacity: slots per forcing interval.
        stops: Whether the walk stops at an abort.
        observe_interval: The per-interval observable, ``observe_interval(mesh, state)``, or None.
        monitor: The host callback at each interval's close, or None.
        spans: Each forcing interval's span [s], or None.
        dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
        cfl_record: The caller's hook for the step's own CFL record, or None.

    Returns:
        The trajectory.
    """
    sink = _IntervalSink(monitor)

    def chunk_open(c: tuple) -> "jax.Array":
        # (state, t_s, target_s[, stopped], halt)
        live = (c[1] < c[2] - 0.5) & jnp.logical_not(c[-1])
        return live & jnp.logical_not(c[3]) if stops else live

    def chunk(c: tuple) -> tuple:
        inner, per_slot = jax.lax.scan(checkpointed(slot), c[:-1], None, length=capacity)
        observed, dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge = per_slot
        jax.debug.callback(
            sink.push,
            ends_s / SECONDS_PER_YEAR,
            dts_s / SECONDS_PER_YEAR,
            live,
            observed,
            cfl_s / SECONDS_PER_YEAR,
            cfl_edge,
            (dts_s, proposed_s, ends_s, cfl_s, live, cfl_edge),
            ordered=True,
        )
        halt = jnp.logical_not(jnp.any(live)) | jnp.any(
            live & ((proposed_s < config.adaptive_min_dt) | (dts_s <= 0.0))
        )
        return (*inner, halt)

    def interval(carry: tuple, target_s: "jax.Array") -> tuple:
        c0 = (carry[0], carry[1], target_s, *carry[2:], jnp.asarray(False))
        c = jax.lax.while_loop(chunk_open, chunk, c0)
        state, t_s = c[0], c[1]
        record = None if observe_interval is None else observe_interval(mesh, state)
        jax.debug.callback(
            sink.close, record, t_s, c[3] if stops else jnp.asarray(False), ordered=True
        )
        return ((state, t_s, c[3]) if stops else (state, t_s)), None

    carry0: "tuple[Any, ...]" = (state0, jnp.asarray(t0_s)) + (
        (jnp.asarray(False),) if stops else ()
    )
    (final_state, t_end, *_), _ = jax.lax.scan(interval, carry0, targets)
    if isinstance(t_end, jax.core.Tracer):
        return Trajectory(state=final_state, observed=None)
    jax.block_until_ready(final_state)
    jax.effects_barrier()
    dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge, stopped = sink.schedule(capacity)
    schedule = tuple(jnp.asarray(a) for a in (dts_s, proposed_s, live, ends_s, cfl_s, cfl_edge))
    traj = _adaptive_trajectory(
        config,
        final_state,
        (None, None),
        _Schedule._make((*schedule, jnp.asarray(stopped) if stops else None)),
        dts_s.shape[1],
        spans,
        stops,
        dt_fixed,
        cfl_record,
    )
    # A schedule wider than the capacity returns no padding mask: a caller that reshapes the
    # schedule by its capacity (the driver's host closure check, which reads `live` only when it
    # is not None) would mis-group it, and the post-flight above has read the whole of it
    return traj if dts_s.shape[1] == capacity else traj._replace(live=None)


@dataclass(frozen=True)
class Model:
    """**A runnable MODEL, and its constructor is its own.**.

    What the composer produces for a particular case: the process tuple in MALI's enforced order,
    the state it starts from, and the solver the velocity process rides on. :meth:`from_case` builds
    it; :meth:`run` steps it.

    **Why the constructor is here and not in a module of its own.** A model is self-describing:
    `case -> mesh -> backend -> composed model` produces a `Model`, so it is a `Model` constructor.
    Nothing about a production run is in it that an inversion does not also do, and an inversion
    calls this same entry.

    **It is not a pytree.** `processes` are Python callables and `solver` is a host object with a
    lifetime; the traced things are `state0` and what :meth:`run` threads. `Controls` stay a
    separate argument to :meth:`run`: the model is the same model at any `muFriction`, and keeping
    theta explicit is what makes the adjoint's differentiated input unambiguous.

    **It carries no back-pointer to the case.** `mesh` and `config` are what the tuple was composed
    against, properties of the model, and `n_intervals` rides it because the production run is
    defined by its case: a length supplied beside the case is a length that can disagree with it.
    Everything else a caller might want (the bed, the mask adjacency, the FO modes) is reachable
    through the same readers this constructor uses, from `config.grid_path`.
    """

    mesh: Mesh
    config: Any  # jaxmali.core.config.Config
    n_intervals: int
    processes: "tuple[Process, ...]"
    state0: ModelState
    solver: Any = None
    params: dict = field(default_factory=dict)

    @classmethod
    def from_case(
        cls,
        path: str,
        *,
        backend: "str | None" = "fo",
        node_kind: str = DEFAULT_NODE_KIND,
        derivative_pc: "str | None" = None,
        adjoint_rtol: "float | None" = None,
        derivative_elem_block: "int | None" = None,
        linearization_retention: "str | None" = None,
        linearization_held: "str | None" = None,
        linearization_scope: "str | None" = None,
        capacity: "str | None" = None,  # the static's fixed-capacity vertex set
        fct_fluxes: str = "fused",  # `transport.FCT_FLUXES`
        forcing_records: "str | None" = None,  # `forcing.streams.FORCING_RECORDS`
        nonconvergence_error: "bool | None" = None,  # the FO backend's; None the case's
    ) -> "Model":
        """``<case>/`` -> a runnable model. **The one entry point.**.

        Reads ``namelist.landice`` and ``streams.landice`` (the physical configuration and its data
        half, through ``core.config.case_config_from_template``), builds the mesh and the forcings
        through their own readers, asks ``solver.factory`` for a bound velocity process, and
        composes the tuple with :func:`compose_from_config`.

        ``backend`` names an implementation of the case's momentum balance: ``"fo"`` (the default)
        or ``"sia"``, each refused where the case's ``config_velocity_solver`` names another
        balance. ``backend=None`` composes the identity velocity, the 0-solve arm the probes and the
        config-coverage rows run.

        ``node_kind`` passes through to ``solver.factory.solver_from_case``: ``"primitive"``
        composes the seam node that carries forward mode, so ``jax.jvp`` and
        ``jax.jvp(jax.grad(.))`` of the production trajectory exist. The default is the node every
        banked run used, and the two are bitwise on the forward and the transpose.

        The FO backend's arguments pass through the same way, the caller's per backend (an
        inversion's `BackendConfig`), and ``None`` lets the factory's resolvers decide
        (:func:`~jaxmali.solver.factory.solver_from_case` lists them): ``derivative_pc`` (the
        derivative preconditioner), ``adjoint_rtol`` (the derivative linear solves' tolerance; the
        declared override, else the context's own 1e-9), ``derivative_elem_block`` (the derivative
        θ-kernels' element block; ``None`` inherits the forward's), ``linearization_retention`` with
        ``linearization_held`` and ``linearization_scope`` (the per-state linearization store),
        ``capacity`` and ``nonconvergence_error``. ``fct_fluxes`` is FCT's fluxes spelling
        (`transport.FCT_FLUXES`), a declared variant off by default: ``once`` computes the low- and
        high-order fluxes once before their per-cell gathers, the forward and the VJP the default's.
        A case that does not advect by FCT refuses it. ``forcing_records`` is the clocked forcing's
        spelling (`forcing.streams.FORCING_RECORDS`): ``None`` resolves the declared override, else
        ``read``, the forwards' default; a caller that takes a derivative passes ``held``.

        **It calls readers; it opens no netCDF.** That is the test of whether a constructor does its
        job or everyone else's. It also reaches no adapter at any nesting depth: the backend's own
        configuration (``namelist.jaxmali``, ``petsc.jaxmali``, the PETSc monitors) is read by
        ``solver.factory``, because it is solver configuration.

        The run length is the case's: ``config_start_time`` -> ``config_stop_time`` via
        ``Config.run_years``, divided by ``config_adaptive_timestep_force_interval`` to give the
        number of forcing intervals. A length that is not a whole number of intervals is REFUSED
        rather than truncated: the record instants are the interval boundaries, so a partial
        interval would silently drop a record.

        Args:
            path: The case directory.
            backend: The momentum balance: ``'fo'``, ``'sia'``, or None for the identity.
            node_kind: The velocity node.
            derivative_pc: The derivative preconditioner, or None.
            adjoint_rtol: The derivative linear solves' tolerance, or None.
            derivative_elem_block: The derivative kernels' element block, or None.
            linearization_retention: The linearization store's spelling, or None.
            linearization_held: The store's held set, or None.
            linearization_scope: The store's scope, or None.
            capacity: The fixed-capacity vertex set's spelling, or None.
            fct_fluxes: FCT's fluxes spelling: one of ``transport.FCT_FLUXES``.
            forcing_records: The clocked forcing's spelling, or None.
            nonconvergence_error: Whether the FO backend raises on non-convergence, or None.

        Returns:
            The model.

        Raises:
            NotImplementedError: If the case's configuration is one the production path does not
                run.
            ValueError: If ``fct_fluxes`` is not one of its values or the case does not advect by
                FCT.
        """
        from jaxmali.core.config import (
            case_config_from_template,
            forcing_digests_beside,
            refuse_undeclared_departures,
            refuse_unreferenced_case,
        )
        from jaxmali.forcing.streams import case_forcing
        from jaxmali.solver.factory import solver_from_case

        path = path.rstrip("/")
        # The whole configuration, PHYSICS and data. The four input files a case declares in
        # `streams.landice` ride the `Config` rather than a dict beside it: which SMB field a run
        # integrates is as much "which model is this" as `config_ice_density` is.
        # `case_config_from_template` refuses a case with no complete data half, which is
        # `streams_from_template`'s own refusal.
        cfg = case_config_from_template(path)
        _check_fct_fluxes(cfg, path, fct_fluxes)
        _check_modes(path)
        # A case derived from production RUNS production's configuration: a case that declares a
        # production parent (`derivation.jaxmali`) must match the parent's namelist and deck on
        # every model option or declare each departure with a reason; an undeclared one refuses in
        # this constructor as at staging, the case-level `refuse_config_delta`. The check's forcing
        # digests start here in a child process and the refusal reads them at the end of this
        # constructor, so they run beside the geometry builds; nothing between is written or solved.
        forcing_digests = forcing_digests_beside(path)
        # a case staged with a reference's forcing derives from a reference configuration, so an
        # option of the reference it does not run and a forcing convention it changes are
        # departures the check above reads; one whose parents never reach a reference refuses
        refuse_unreferenced_case(path)
        n_intervals = _case_intervals(cfg, path)
        grids = _case_grids(cfg)
        # The forcing is read as MALI reads it: every forcing field from the input stream that
        # carries it, the record in force by MALI's stream rule (`forcing.streams.case_forcing`). A
        # stream MALI reads once is a static field through its reader, units at the seam included:
        # `smb_provider_from_file` is the one seam that ingests and converts MALI's units; a
        # recurring stream's fields are clocked, converted the same way, and read at the forcing
        # clock.
        forcing = case_forcing(cfg, records=forcing_records)
        surface = _surface_forcing(cfg, forcing, grids)
        thermal, thermal_state = _thermal_composition(cfg, grids, surface.air_t, fct_fluxes)
        _refuse_other_balance(cfg, path, backend)
        vel, solver, seed, params = solver_from_case(
            backend,
            template_dir=path,
            grid_path=cfg.grid_path,
            thermal=cfg.thermal_solver != "none",
            rho_ice=cfg.rho_ice,
            config=cfg,
            node_kind=node_kind,
            derivative_pc=derivative_pc,
            adjoint_rtol=adjoint_rtol,
            derivative_elem_block=derivative_elem_block,
            linearization_retention=linearization_retention,
            linearization_held=linearization_held,
            linearization_scope=linearization_scope,
            capacity=capacity,
            nonconvergence_error=nonconvergence_error,
        )
        processes = compose_from_config(
            grids.mesh,
            cfg,
            solver=vel,
            bed_topography=grids.bed,
            smb_fn=surface.smb,
            bmb_data=_bmb_data(forcing.ismip6),
            # `config_basal_mass_bal_float = 'file'`: the case's floatingBasalMassBal stream (MALI's
            # units in, m ice/yr out), by the same rule
            bmb_file=forcing.melt,
            initial_thickness=grids.restore_extent,
            thermal=thermal,
            forcing_streams=forcing.streams,
            runoff=surface.runoff,
            tf_2d=forcing.tf_2d,
            **_composition_data(cfg),
        )
        clock = _start_clock(forcing, processes, grids.h0)
        # the derived case's refusal, its forcing digests computed beside the builds above
        refuse_undeclared_departures(
            path,
            census_dir=artifacts_dir(),
            digests=forcing_digests,
        )
        return cls(
            mesh=grids.mesh,
            config=cfg,
            n_intervals=n_intervals,
            processes=processes,
            state0=ModelState(
                H=jnp.asarray(grids.h0),
                # Zero, and it must be: the startup solve is MALI's record-0
                # diagnostic, and a non-zero carried velocity would make the
                # first CFL read a velocity nothing solved.
                u_edge=jnp.zeros(grids.mesh.n_edges),
                solver_seed=seed,
                **thermal_state,
                **clock,
            ),
            solver=solver,
            params=params,
        )

    def adaptive_step_s(self, state: ModelState) -> jax.Array:
        """MALI's adaptive step at ``state`` [s], without the force-interval alignment.

        The proposal the CFL and the maximum step allow there (`adaptive_dt_unaligned`). The
        fixed-dt optimizer's first iterate reads it (`inversion/walks.py`): the step a caller starts
        from is the model's to state, never re-derived beside it.

        Args:
            state: The model state.

        Returns:
            The step [s].
        """
        return adaptive_dt_unaligned(self.mesh, state, self.config)

    def startup_state(
        self,
        state0: ModelState,
        startup: ModelState,
        controls: "Controls | None" = None,
        t0: float = 0.0,
    ) -> ModelState:
        """MALI's startup RECORD's state.

        MALI's startup RECORD's state (``mpas_li_core.F:819-843``): ``li_calve_ice`` at dt = 0 on
        the state as read, its removals booked as MALI's startup output books them, with the startup
        solve's velocity: ``startup``, the run's first step's head (the same solve on the same
        state), so writing the record solves nothing the run does not. The projections are where's
        and zeros, so the result is the run's own first-step state bitwise. The state as read when
        nothing applies at this start.

        Args:
            state0: The start state.
            startup: The run's first step's head state.
            controls: The controls, or None.
            t0: The start time [yr].

        Returns:
            The startup record's state.
        """
        at_init, after_solve = cold_start_split(self.processes, t0)
        state = _apply_at_init(self.mesh, self.config, state0, controls, at_init, t0, booked=True)
        state = state.with_(
            u_edge=startup.u_edge,
            solver_seed=startup.solver_seed,
            u_layer=startup.u_layer,
            heat_dissipation=startup.heat_dissipation,
            basal_friction_flux=startup.basal_friction_flux,
        )
        return _apply_at_init(self.mesh, self.config, state, controls, after_solve, t0, booked=True)

    def closing_solve(
        self, state: ModelState, controls: "Controls | None" = None, t: float = 0.0
    ) -> ModelState:
        """MALI's solve on a step's final state.

        MALI's solve on a step's final state (``fe_rk.F:636-640``, ``solveVeloAfterCalving``): the
        velocity a record written at the step's end carries. Inside a run it is the next step's head
        (the composed tuple draws the step boundary one process earlier, :func:`adaptive_head`);
        after the run's last step nothing solves, so a caller writing that record asks for it here.
        The state unchanged when the tuple has no velocity process (a prescribed velocity is already
        the current one).

        Args:
            state: The model state.
            controls: The controls, or None for a forward run.
            t: The model time [yr].

        Returns:
            The state with its velocity solved.
        """
        head = self.processes[0] if self.processes else None
        if head is None or not getattr(head, "refreshes_velocity", False):
            return state
        return head(self.mesh, self.config, state, controls, 0.0, t)

    def run(
        self,
        controls: "Controls | None" = None,
        *,
        observe: "Callable[[Mesh, ModelState], Any] | None" = None,
        observe_interval: "Callable[[Mesh, ModelState], Any] | None" = None,
        monitor: "Callable[..., None] | None" = None,
        interval: "Callable[[Trajectory], None] | None" = None,
        step_capacity: int = DEFAULT_STEP_CAPACITY,
        dts: "Sequence[np.ndarray | Sequence[float]] | None" = None,
        state0: "ModelState | None" = None,
        t0: float = 0.0,
        n_intervals: "int | None" = None,
        dt_fixed: "float | ArrayLike | None" = None,
        dt_derivative: str = "held",
        dt_limit: str = "none",
        dt_cfl: "str | None" = None,
        cfl_record: "Callable[..., None] | None" = None,
        observe_step: "Callable[..., None] | None" = None,
        stack: bool = True,
    ) -> Trajectory:
        """The trajectory: **one traced scan over the whole run.**.

        The case fixes the length (``n_intervals``) and the schedule rule
        (``config_adaptive_timestep`` and its terms); the caller supplies only what it wants
        observed and, optionally, a host-side ``monitor`` for logging and checkpointing. Nothing
        here is a model decision.

        ``controls`` is a separate ARGUMENT and stays one. The model is the same model at any
        ``muFriction``; keeping theta explicit is what makes the adjoint's differentiated input
        unambiguous and lets an inversion run the path production runs rather than a parallel one.
        It defaults to ``None``, which is what a forward run passes. The run's derivatives are
        JAX's transformations of the scan; on a decomposed mesh it carries the halo's own rules
        (`mesh.operators`): the exchange ``update_p`` and its transpose ``restrict_p``, each the
        other's linear adjoint, and the primitives ``mesh_hop`` (a stencil's neighbour reads)
        and ``mesh_collective`` (a reduction over the mesh), each with its own rule. The forcing
        streams' traced read, `forcing.streams.FORCING_RECORDS_PRIMITIVE`, is a primitive whose
        inputs are integers: it carries no tangent, and under ``grad`` the step checkpoint
        recomputes its block rather than saving one per step.

        The velocity solve is one node per step (`solver.diagnostic`). By default it is a
        ``custom_vjp``, ``velocity_node``, whose pullback is the backend's adjoint at the node's own
        converged state. Built with ``node_kind="primitive"`` (:meth:`from_case`) it is a closed
        family of primitives (`solver.diagnostic.primitive_family`), each made by its name:
        ``jaxmali_velocity_solve``, ``_tangent``, ``_adjoint``, ``_hvp`` and ``_adjoint_jvp``, whose
        jvp, transpose and partial-evaluation rules carry forward mode, reverse mode and second
        order. The FO head's thermal node, ``thermal_node``, makes the same choice: a ``custom_vjp``
        by default and in its frozen twin (`fo_thermal_velocity_process`), and the same family under
        ``jaxmali_thermal`` built as primitives.

        ``dts`` runs the same model on a prescribed schedule instead of MALI's own rule: the
        fidelity comparison on MALI's realised schedule, and a declared config delta that the driver
        refuses without ``--because``. It is a sequence of per-interval schedules, one per forcing
        interval: the prescribed mode has no ``observe_interval``, so the record instants are the
        call boundaries and the loop over them is stepping control, this layer's and not a driver's.
        ``interval`` fires after each one closes, before ``monitor``.

        ``dt_fixed``: the fixed-dt optimizer's step (:func:`forward`); ``None`` is the case's own
        rule. ``dt_derivative`` / ``dt_limit``: the adaptive step's derivative spelling and its
        declared limit, :func:`forward`'s. ``dt_cfl`` / ``cfl_record``: a held step's CFL rule
        (:data:`DT_CFL_RULES`, the mode's own default when ``None``) and the caller's hook for the
        step's own record, :func:`forward`'s. ``stack=False``: the fields reach ``monitor`` only,
        and the trajectory carries the schedule and the final state (`_forward_adaptive`). It has no
        step capacity: ``step_capacity`` is the length of a chunk, and an interval runs as many
        chunks as it takes to close (`_forward_unbounded`).

        Args:
            controls: The controls, or None for a forward run.
            observe: The per-step observable, ``observe(mesh, state)``, or None for the ice volume.
            observe_interval: The per-interval observable, ``observe_interval(mesh, state)``, or
                None.
            monitor: The host callback at each interval's close, or None.
            interval: The callback after each prescribed interval closes, or None.
            step_capacity: The compiled step capacity, or an unbounded chunk's length.
            dts: The prescribed schedule per forcing interval [yr], or None.
            state0: The start state, or None for the case's.
            t0: The start time [yr].
            n_intervals: The forcing intervals, or None for the case's.
            dt_fixed: The fixed-dt optimizer's step [s], or an (opening, held) pair, or None.
            dt_derivative: The adaptive step's derivative spelling: one of ``DT_DERIVATIVES``.
            dt_limit: The adaptive step's declared limit: one of ``DT_LIMITS``.
            dt_cfl: A held step's CFL rule: one of ``DT_CFL_RULES``, or None for the mode's default.
            cfl_record: The caller's hook for the step's own CFL record, or None.
            observe_step: The host callback at each live step, or None.
            stack: Whether the fields are stacked into the trajectory (else they reach ``monitor``
                only).

        Returns:
            The trajectory.

        Raises:
            ValueError: If ``dts`` is given with an adaptive scan's option.
            NotImplementedError: If ``dts`` is an empty schedule.
        """
        state0 = self.state0 if state0 is None else state0
        if self.state0.forcing_clock is not None:
            # The run's START is a read of every recurring forcing stream (MALI's forced
            # latest-before read, `mpas_li_core.F:166-212`, at a cold start and a restart alike), so
            # the clock is the start, whatever state the caller hands in (a checkpoint carries
            # none); within the run it is carried: the prescribed loop below threads it
            state0 = state0.with_(
                forcing_clock=jnp.full_like(
                    self.state0.forcing_clock, float(np.rint(float(t0) * SECONDS_PER_YEAR))
                )
            )
        adaptive_kw: "dict[str, Any]" = {
            **({} if dt_derivative == "held" else {"dt_derivative": dt_derivative}),
            **({} if dt_limit == "none" else {"dt_limit": dt_limit}),
        }
        cfl_kw: "dict[str, Any]" = {
            **({} if dt_cfl is None else {"dt_cfl": dt_cfl}),
            **({} if cfl_record is None else {"cfl_record": cfl_record}),
        }
        step_kw: "dict[str, Any]" = {
            **({} if observe_step is None else {"observe_step": observe_step}),
            **({} if stack else {"stack": False}),  # the unstacked forward (`_forward_adaptive`)
        }
        if dt_fixed is not None:
            if dts is not None:
                raise ValueError("dt_fixed runs the adaptive scan, not dts=")
            return forward(
                self.mesh,
                self.config,
                state0,
                controls,
                self.processes,
                observe=observe,
                t0=t0,
                n_intervals=self.n_intervals if n_intervals is None else n_intervals,
                steps_per_interval=step_capacity,
                observe_interval=observe_interval,
                monitor=monitor,
                dt_fixed=dt_fixed,
                **adaptive_kw,
                **cfl_kw,
                **step_kw,
            )
        if dts is None:
            return forward(
                self.mesh,
                self.config,
                state0,
                controls,
                self.processes,
                observe=observe,
                t0=t0,
                n_intervals=self.n_intervals if n_intervals is None else n_intervals,
                steps_per_interval=step_capacity,
                observe_interval=observe_interval,
                monitor=monitor,
                **adaptive_kw,
                **cfl_kw,
                **step_kw,
            )
        if adaptive_kw or step_kw:
            raise ValueError(
                "dt_derivative / dt_limit / observe_step / stack are the adaptive scan's, "
                "not dts='s"
            )

        # Prescribed: one call per forcing interval, the state threaded and the
        # time axis carried in whole seconds (`forward`'s own convention — a
        # float year re-derived per interval would drift the alarm).
        state = state0
        t_sec = round(t0 * SECONDS_PER_YEAR)
        traj: "Trajectory | None" = None
        for sched in dts:
            traj = forward(
                self.mesh,
                self.config,
                state,
                controls,
                self.processes,
                observe=observe,
                t0=t_sec / SECONDS_PER_YEAR,
                dts=sched,
                **cfl_kw,
            )
            state = traj.state
            ends = np.asarray(traj.t_ends)
            if interval is not None:
                interval(traj)
            t_sec = round(float(ends[-1]) * SECONDS_PER_YEAR)
            if monitor is not None:
                monitor(
                    ends,
                    np.asarray(traj.dts),
                    np.ones(len(np.asarray(traj.dts)), bool),
                    traj.observed,
                    None if observe_interval is None else observe_interval(self.mesh, state),
                    np.asarray(traj.cfl_bound),
                    np.asarray(traj.cfl_edge),
                )
        if traj is None:
            raise NotImplementedError(
                "dts= was given as an empty schedule — a prescribed run with no "
                "forcing intervals produces no trajectory"
            )
        return traj


def restart_state(state0: "ModelState", saved: "ModelState") -> "ModelState":
    """A ``--state0`` restart's state.

    The case's composed ``state0`` with every field the saved state carries substituted.

    `ModelState.save` keeps the prognostic fields and the warm seed and leaves out the same-step
    diagnostics, which the step recomputes before any read: ``u_layer``, ``heat_dissipation``,
    ``basal_friction_flux``, ``thermal_bmb``. A state loaded alone therefore has them ``None``. On a
    thermal case the scan's ``cond`` then meets two pytree structures (the advance branch fills
    them, the hold branch returns ``None``) and refuses to trace. The composed state carries them as
    the case's cold-start zeros (:meth:`Model.from_case`), which the first step overwrites as it
    does on a cold start. On a case that composes none of them, the result is the saved state field
    for field, wherever the saved state carries the field (a saved walk carries its seed).

    Args:
        state0: The case's composed start state.
        saved: The saved state.

    Returns:
        The start state with the saved fields.
    """
    import dataclasses

    sub = {f.name: getattr(saved, f.name) for f in dataclasses.fields(saved)}
    return dataclasses.replace(state0, **{k: v for k, v in sub.items() if v is not None})
