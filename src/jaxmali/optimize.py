"""The optimization layer: L-BFGS, the trust-region and line-search Newton-CG and Gauss-Newton.

The optimization layer: the methods (L-BFGS, plain and preconditioned; the trust-region and
line-search Newton–CG and Gauss–Newton loop) over Controls pytrees.

Its own top-level layer, outside core/: core/ holds the model's nouns (state, config, controls),
while this module consumes the model (forward and cost in, recovered controls out).

It never defines a cost: optimizing against a fixed target is what it does; observation operators,
covariances and background terms are the objective's (`inversion/`). ``fit`` owns the loop, the
stopping rule and the budget record; the caller owns the cost (and the transform: optimize in
``ControlTransform`` space so positivity and scaling hold by construction).

The budget is counted in calls (`FitResult.n_cost`, ``n_grad``, ``n_hvp``); the caller converts them
to solves with its own measured per-call costs.

References:
    Nocedal, J. and Wright, S. J. (2006). Numerical Optimization, 2nd edition. Springer, New
        York.
    Nash, S. G. and Nocedal, J. (1991). A numerical study of the limited memory BFGS method and
        the truncated-Newton method for large scale optimization. SIAM Journal on Optimization,
        1(3), 358-372.
    Dembo, R. S., Eisenstat, S. C. and Steihaug, T. (1982). Inexact Newton methods. SIAM Journal
        on Numerical Analysis, 19(2), 400-408.
    Dembo, R. S. and Steihaug, T. (1983). Truncated-Newton algorithms for large-scale
        unconstrained optimization. Mathematical Programming, 26(2), 190-212.
    Eisenstat, S. C. and Walker, H. F. (1994). Globally convergent inexact Newton methods. SIAM
        Journal on Optimization, 4(2), 393-422.
    Eisenstat, S. C. and Walker, H. F. (1996). Choosing the forcing terms in an inexact Newton
        method. SIAM Journal on Scientific Computing, 17(1), 16-32.
    van der Sluis, A. and van der Vorst, H. A. (1986). The rate of convergence of conjugate
        gradients. Numerische Mathematik, 48(5), 543-560.
    Kilmer, M. E. and O'Leary, D. P. (2001). Choosing regularization parameters in iterative
        methods for ill-posed problems. SIAM Journal on Matrix Analysis and Applications, 22(4),
        1204-1221.
    Chung, J., Nagy, J. G. and O'Leary, D. P. (2008). A weighted-GCV method for Lanczos-hybrid
        regularization. Electronic Transactions on Numerical Analysis, 28, 149-167.
    Gould, N. I. M., Lucidi, S., Roma, M. and Toint, Ph. L. (1999). Solving the trust-region
        subproblem using the Lanczos method. SIAM Journal on Optimization, 9(2), 504-525.
    Chamberlain, R. M., Powell, M. J. D., Lemarechal, C. and Pedersen, H. C. (1982). The
        watchdog technique for forcing convergence in algorithms for constrained optimization.
        Mathematical Programming Study, 16, 1-17.
"""

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

if TYPE_CHECKING:
    from jax.typing import ArrayLike


@dataclass(frozen=True)
class FitResult:
    """The optimizer's result: the controls and the run's counts."""

    controls: Any  # optimizer-space pytree at the best seen cost
    cost0: float
    cost: float  # best seen
    n_iters: int  # optimizer steps taken == value_and_grad evaluations
    converged: bool  # True = the stopping rule fired; False = iteration cap
    # ---- The budget, in the unit that compares methods ----------------------------
    #
    # `n_iters` counts optimizer steps, which is not a cost: a Newton-CG step costs one gradient
    # plus ``k_CG`` Hessian-vector products and an L-BFGS step costs one gradient plus whatever the
    # linesearch spent. Comparing two methods on iteration count compares nothing. These count the
    # calls, and the caller converts them to solve-equivalents with its own measured per-call costs.
    n_cost: int = 0  # objective evaluations (linesearch trials included)
    n_grad: int = 0  # gradient evaluations
    n_hvp: int = 0  # Hessian- (or Gauss-Newton-) vector products
    n_neg_curvature: int = 0  # Steihaug terminations on p^T H p <= 0
    history: list = field(default_factory=list)  # (n_grad, cost) per accepted iterate
    #: Why the loop stopped: ``"gtol"``, ``"predicted_floor"``, ``"stall_window"`` (the last
    #: `stall_window` improving iterates reduced the cost by under `stall_rel`), ``"patience"``,
    #: ``"max_iters"``; and, NOT converged, ``"discontinuity"`` (the jump test,
    #: `DISCONTINUITY_RULES`), ``"noise_floor"`` (a trial the model priced below the measured noise
    #: in the cost, `fit_newton_cg`'s ``noise``), ``"radius_floor"`` (a trial rejected at
    #: `fit_newton_cg`'s ``radius_floor``), ``"line_search"`` (the backtracking exhausted), and the
    #: budget stops ``"deadline"`` and ``"cost_target"``. A time-step refusal is never a stop: past
    #: the capacity it is a failed trial.
    stopped: str = ""
    #: One row per outer step of `fit_newton_cg`, columns `NEWTON_CG_INNER_COLUMNS`: the inner
    #: solve's iterations, why it stopped, the region and forcing it ran under, and what the ratio
    #: test made of its step.
    inner: list = field(default_factory=list)
    #: Every CG iteration of every outer step — ``(k, *CG_TRACE_COLUMNS)``. One long
    #: solve prices every `max_cg` below its length, and the two residual columns say
    #: whether a solve at its cap was converging in the metric it ran in.
    inner_trace: list = field(default_factory=list)
    #: With ``cg_record``: per outer step, the Lanczos basis's Gram matrix in the metric CG runs in,
    #: ``<r_i, M r_j> / (||r_i||_M ||r_j||_M)``, the identity in exact arithmetic, so its
    #: off-diagonal is the loss of orthogonality; and the last step's basis
    #: ``(r_j, M r_j, r_j^T M r_j)`` as numpy rows, from which `cg_ritz_pairs` builds that solve's
    #: Ritz pairs
    inner_gram: list = field(default_factory=list)
    cg_basis: Any = None
    #: products served from a rejected solve's record rather than formed (`RESOLVE_PRODUCTS`): not
    #: in ``n_hvp``, which counts what was paid
    n_hvp_served: int = 0
    #: One row per outer step under ``globalization="line_search"``, columns `LINE_SEARCH_COLUMNS`;
    #: empty under the trust region
    line_search: list = field(default_factory=list)
    #: One row per outer step under ``globalization="inexact_newton"``, columns `FORCING_COLUMNS`:
    #: the Eisenstat–Walker forcing sequence as it ran; empty otherwise
    forcing: list = field(default_factory=list)
    #: One row per detected discontinuity (`DISCONTINUITY_RULES`), columns `DISCONTINUITY_COLUMNS`;
    #: empty under ``discontinuity = "none"`` and on any loop that never met one
    discontinuity: list = field(default_factory=list)


def fit(
    cost_fn: Callable[[Any], jax.Array],
    z0: "jax.Array",
    optimizer: optax.GradientTransformationExtraArgs | None = None,
    *,
    max_iters: int = 500,
    ftol: float = 1e-9,
    patience: int = 25,
    linesearch: bool = False,
    log_every: int = 0,
) -> FitResult:
    """Minimize ``cost_fn`` over an optimizer-space controls pytree.

    Stopping rule: stop when ``patience`` consecutive steps fail to improve the best cost by
    ``ftol`` relative to the CURRENT best, else at ``max_iters``. (Anchored to the initial cost,
    ``ftol`` would demand ever larger relative improvements after a large decrease, and stop a run
    still far above the solver's noise floor.) Returns the best-seen iterate, not the last (a final
    overshooting step is not kept).

    ``linesearch=True`` is for optimizers whose update runs an internal linesearch and needs the
    cost function (``optax.lbfgs``, the right tool for a smooth deterministic misfit, where a
    first-order method needs orders of magnitude more iterations). The value/grad cached by the
    linesearch is reused (``value_and_grad_from_state``), so a solver-backed cost pays the extra
    solves only inside the linesearch itself.

    Args:
        cost_fn: The cost.
        z0: The start control.
        optimizer: The optax optimizer, or None for L-BFGS.
        max_iters: The outer iteration cap.
        ftol: The relative cost reduction an iterate counts as no progress below.
        patience: The iterations without progress the loop stops after.
        linesearch: Whether the optimizer takes the cost for its line search.
        log_every: The iterations between log lines; 0 for none.

    Returns:
        The result.
    """
    if optimizer is None:
        optimizer = optax.lbfgs() if linesearch else optax.adam(1e-2)

    if linesearch:
        vg_from_state = optax.value_and_grad_from_state(cost_fn)

        @jax.jit
        def step(z: "jax.Array", opt_state: "optax.OptState") -> tuple:
            c, g = vg_from_state(z, state=opt_state)
            updates, opt_state = optimizer.update(
                g, opt_state, z, value=c, grad=g, value_fn=cost_fn
            )
            return optax.apply_updates(z, updates), opt_state, c
    else:

        @jax.jit
        def step(z: "jax.Array", opt_state: "optax.OptState") -> tuple:
            c, g = jax.value_and_grad(cost_fn)(z)
            updates, opt_state = optimizer.update(g, opt_state, z)
            return optax.apply_updates(z, updates), opt_state, c

    opt_state = optimizer.init(z0)
    z, best_z = z0, z0
    cost0 = best = math.nan  # set at the first step: a run of no steps has no cost
    stalled = 0
    k = 0
    # The budget this loop can honestly report. One accepted step is one `value_and_grad`, so
    # `n_grad = n_cost = k`; but a linesearch's extra trials are evaluated inside the jitted step
    # and a Python counter cannot see them, so `n_cost` here is a lower bound. The ground truth for
    # a method comparison is the backend's own SOLVE count, which the caller reads off `solve_log`,
    # and it counts every trial.
    history: list = []
    for k in range(1, max_iters + 1):
        z_next, opt_state, c = step(z, opt_state)
        c = float(c)  # cost at z, before this step's update
        if log_every and (k % log_every == 0 or k == 1):
            print(f"fit iter {k}: cost {c:.6e}", flush=True)
        if k == 1:
            cost0 = best = c
        history.append((k, c))
        if c < best - ftol * abs(best):
            best, best_z, stalled = c, z, 0
        else:
            stalled += 1
            if stalled >= patience:
                return FitResult(best_z, cost0, best, k, True, k, k, 0, 0, history)
        z = z_next
    return FitResult(best_z, cost0, best, k, False, k, k, 0, 0, history)


# ---- Preconditioned L-BFGS -----------------------------------------------------
#
# Why it is here and not in the caller. `optimize.py` is the optimizer and never defines a cost; a
# preconditioner is not a cost, it is the metric the search direction is taken in, which is the
# optimizer's own business. What the caller owns is the operator: for an inverse problem the natural
# metric is the regularization's own Hessian (`inversion.regularization.tikhonov_operator`), and
# that lives with the prior because it is the prior.
#
# Why it is needed. `optax.lbfgs()` initialises its inverse-Hessian approximation with a scaled
# identity, `gamma_k = <s, y> / <y, y>`. On an area-normalised misfit over a variable-resolution
# mesh that is structurally wrong: `dJ/dz_i` carries ``area_i``, so the gradient's components span
# the whole cell-area ratio, and no scalar removes it. With `H_0 = M = T^-1` the preconditioned
# Hessian is `T^(-1/2) H_mis T^(-1/2) + I`, whose spectrum is bounded below by 1 and clusters there
# because the misfit Hessian is compact.
#
# It reproduces `optax.scale_by_lbfgs` exactly at `precondition=None`, and that is asserted rather
# than intended (`test_the_preconditioned_lbfgs_IS_optax_at_an_identity_metric`). It has to: a
# preconditioned twin compared against an unpreconditioned baseline that ran a different L-BFGS
# implementation would measure the implementation.


class PreconditionedLBFGSState(NamedTuple):
    """The two-loop recursion's memory, plus the last accepted (params, grads).

    Mirrors ``optax.ScaleByLBFGSState`` field for field so the state is interchangeable in a chain;
    the only addition is nothing: the metric is a closure, not state, because it does not change
    during a run (the prior's Hessian is constant in the control).
    """

    count: Any
    params: Any
    updates: Any
    diff_params_memory: Any
    diff_updates_memory: Any
    weights_memory: jax.Array


def _two_loop(
    updates: "optax.Updates",
    dp_mem: "optax.Updates",
    du_mem: "optax.Updates",
    rhos: "jax.Array",
    apply_h0: "Callable[[optax.Updates], optax.Updates]",
    memory_idx: "jax.Array",
) -> "optax.Updates":
    """Nocedal & Wright (2006) Algorithm 7.4 with a general ``H_0``.

    ``apply_h0`` replaces the ``gamma_k I`` of the scalar form. Written as
    ``lax.scan`` over the memory in the same order as optax's own
    ``_precondition_by_lbfgs`` so that ``apply_h0 = lambda v: gamma * v``
    reproduces it operation for operation.

    Args:
        updates: The gradient.
        dp_mem: The stored control differences.
        du_mem: The stored gradient differences.
        rhos: The stored curvature reciprocals.
        apply_h0: ``H_0``'s apply.
        memory_idx: The memory's order.

    Returns:
        The direction ``H g``.
    """
    memory_size = rhos.shape[0]
    indices = (memory_idx + jnp.arange(memory_size)) % memory_size

    def right(vec: "optax.Updates", idx: "jax.Array") -> tuple:
        dwi, dui = jax.tree.map(lambda x: x[idx], (dp_mem, du_mem))
        alpha = rhos[idx] * optax.tree.vdot(dwi, vec)
        return optax.tree.add_scale(vec, -alpha, dui), alpha

    alphas: "jax.Array"
    q, alphas = jax.lax.scan(right, updates, indices, reverse=True)
    r = apply_h0(q)

    def left(vec: "optax.Updates", idx_alpha: "tuple[jax.Array, jax.Array]") -> tuple:
        idx, alpha = idx_alpha
        dwi, dui = jax.tree.map(lambda x: x[idx], (dp_mem, du_mem))
        beta = rhos[idx] * optax.tree.vdot(dui, vec)
        return optax.tree.add_scale(vec, alpha - beta, dwi), beta

    r, _ = jax.lax.scan(left, r, (indices, alphas))
    return r


def _scale_by_preconditioned_lbfgs(
    *,
    memory_size: int = 10,
    precondition: "Callable[[Any], Any] | None" = None,
    scale_init_precond: bool = True,
) -> optax.GradientTransformation:
    """L-BFGS with ``H_0 = gamma_k M`` instead of ``gamma_k I``.

    ``precondition`` applies ``M`` to a pytree shaped like the parameters; it is
    the caller's operator and is applied once per iteration (the two-loop
    recursion touches ``H_0`` exactly once). ``None`` is the identity, which
    makes this ``optax.scale_by_lbfgs``.

    ``gamma_k`` generalises to the M-metric and must: the scalar form's
    ``<s, y> / <y, y>`` is the Rayleigh quotient that makes ``gamma_k I``
    satisfy the secant condition in the Euclidean metric; with a metric ``M``
    the corresponding scaling is ``<s, y> / <y, M y>``, which reduces to it
    exactly at ``M = I``. Using the Euclidean ``gamma_k`` with a non-identity
    ``M`` would scale the direction by a quantity in the wrong units and undo
    most of the preconditioner on the first step.

    Args:
        memory_size: L-BFGS's memory.
        precondition: The metric's apply ``M``, or None for the identity.
        scale_init_precond: Whether ``H_0`` is scaled by ``gamma_k``.

    Returns:
        The transformation.
    """
    m_apply = (lambda v: v) if precondition is None else precondition

    def init_fn(params: dict) -> "PreconditionedLBFGSState":
        zeros = jax.tree.map(lambda x: jnp.zeros((memory_size,) + x.shape, x.dtype), params)
        return PreconditionedLBFGSState(
            count=jnp.asarray(0, dtype=jnp.int32),
            params=optax.tree.zeros_like(params),
            updates=optax.tree.zeros_like(params),
            diff_params_memory=zeros,
            diff_updates_memory=zeros,
            weights_memory=jnp.zeros(memory_size),
        )

    def update_fn(
        updates: "optax.Updates", state: "PreconditionedLBFGSState", params: dict
    ) -> tuple:
        # The memory is updated from the last accepted step, exactly as optax
        # does: the linesearch may have tried several points, and only the one
        # the chain was called at defines a valid (s, y) pair.
        diff_params = optax.tree.sub(params, state.params)
        diff_updates = optax.tree.sub(updates, state.updates)
        sy = optax.tree.vdot(diff_updates, diff_params)
        weight = jnp.where(sy == 0.0, 0.0, 1.0 / jnp.where(sy == 0.0, 1.0, sy))
        # At count == 0 the differences are not defined: `state.params` and `state.updates` are
        # zeros, so `diff_*` would be the params and the gradient themselves and the first direction
        # would be built from a fictitious secant pair. optax zeroes them explicitly and so must
        # this, or the identity-metric run is not optax's after all.
        diff_params, diff_updates, weight = jax.tree.map(
            lambda x: jnp.where(state.count > 0, x, jnp.zeros_like(x)),
            (diff_params, diff_updates, weight),
        )
        idx = state.count % memory_size
        dp_mem, du_mem, rho_mem = jax.tree.map(
            lambda mem, x: mem.at[idx].set(x),
            (state.diff_params_memory, state.diff_updates_memory, state.weights_memory),
            (diff_params, diff_updates, weight),
        )
        if scale_init_precond:
            # <s, y> / <y, M y> — the M-metric Rayleigh quotient.
            num = optax.tree.vdot(diff_updates, diff_params)
            den = cast("jax.Array", optax.tree.vdot(diff_updates, m_apply(diff_updates)))
            gamma = jnp.where(den > 0.0, num / jnp.where(den > 0.0, den, 1.0), 1.0)
            # optax's own first-step heuristic, generalised to the metric, and the generalisation is
            # load-bearing, not cosmetic. optax caps ``gamma_0`` by the reciprocal gradient norm,
            # which constrains the first step to a Euclidean unit ball; with a non-identity `M` the
            # first step is `gamma_0 M g`, whose norm is `gamma_0 ||M g||`, so the Euclidean cap
            # constrains nothing. On a prior's metric `||T^-1|| ~ 1/lambda_min(T)` is large, so the
            # uncapped first step is decades too long, and it can drive `muFriction` to a state the
            # FO solver cannot converge on the first iteration. Capping `||M g||` reduces to optax's
            # exactly at `M = I`, which is why the bitwise row still holds.
            gamma = jnp.where(
                state.count == 0,
                jnp.minimum(1.0 / optax.tree.norm(m_apply(updates)), 1.0),
                gamma,
            )
        else:
            gamma = jnp.asarray(1.0)
        out = _two_loop(
            updates,
            dp_mem,
            du_mem,
            rho_mem,
            lambda v: optax.tree.scale(gamma, m_apply(v)),
            idx + 1,
        )
        return out, PreconditionedLBFGSState(
            count=state.count + 1,
            params=params,
            updates=updates,
            diff_params_memory=dp_mem,
            diff_updates_memory=du_mem,
            weights_memory=rho_mem,
        )

    # optax's protocols take any pytree; this transformation's functions read their own state
    return optax.GradientTransformation(
        cast("optax.TransformInitFn", init_fn), cast("optax.TransformUpdateFn", update_fn)
    )


def preconditioned_lbfgs(
    *,
    memory_size: int = 10,
    precondition: "Callable[[Any], Any] | None" = None,
    scale_init_precond: bool = True,
    linesearch: "optax.GradientTransformationExtraArgs | None" = None,
) -> optax.GradientTransformationExtraArgs:
    """L-BFGS with the metric-aware direction and a zoom line search.

    The full optimizer: the metric-aware direction, negated, then a zoom
    linesearch — ``optax.lbfgs``'s own composition with ``H_0`` replaced.

    The linesearch is optax's, deliberately: the baseline and the preconditioned
    twin must differ in exactly one thing, and a hand-written linesearch would
    make every comparison a comparison of two linesearches as well.

    Args:
        memory_size: L-BFGS's memory.
        precondition: The metric's apply ``M``, or None for the identity.
        scale_init_precond: Whether ``H_0`` is scaled by ``gamma_k``.
        linesearch: The line search, or None for optax's zoom.

    Returns:
        The optimizer.
    """
    if linesearch is None:
        # `optax.lbfgs`'s own default, argument for argument, including
        # `initial_guess_strategy="one"`, which is not `scale_by_zoom_linesearch`'s own default
        # ("keep"). Taking the function's default instead of the optimizer's makes the
        # identity-metric run agree with `optax.lbfgs` at iterate 1 and diverge at iterate 2: the
        # two chains are then comparing linesearches, which is precisely what the identity-metric
        # row exists to rule out.
        linesearch = optax.scale_by_zoom_linesearch(
            max_linesearch_steps=20, initial_guess_strategy="one"
        )
    return optax.chain(
        _scale_by_preconditioned_lbfgs(
            memory_size=memory_size,
            precondition=precondition,
            scale_init_precond=scale_init_precond,
        ),
        optax.scale(-1.0),
        linesearch,
    )


# ===========================================================================
# Trust-region Newton-CG / Gauss-Newton (Steihaug)
# ===========================================================================


#: Below this predicted decrease (relative to ``1 + |f|``) the trust-region
#: ratio is a quotient of rounding noise and the loop terminates. f64.
_PRED_FLOOR = 1.0e-14

#: How an outer step is globalized: a spelling of the loop, not a cell of any method's inner-solve
#: column.
#:
#: ``trust_region`` is Steihaug's loop: the inner solve walks to the region's boundary, and the
#: ratio test accepts the step or shrinks the region and re-solves.
#:
#: ``line_search`` is truncated Newton-CG with Armijo backtracking (Nocedal & Wright 2006, Alg. 7.1
#: with the backtracking of their sec. 3.1): no region, so the inner solve ends on the forcing test,
#: the cap (and the ``hybrid`` budget's subspace step at the cap iterate's own length) or negative
#: curvature, where it bails to the iterate it has (`steihaug_cg`'s ``delta = None``); the step is
#: then shortened along itself until the cost falls by Armijo's sufficient decrease. A rejected
#: trial costs one cost evaluation and no product. ``radius``, ``region_norm`` and ``hybrid_length``
#: are inert under it (nothing reads them), and ``rho`` is a reading. **A trial cost of ``+inf`` (or
#: NaN) is a trial the caller could not evaluate, and it fails Armijo like any other: the step is
#: cut back** (no parameter). The step has no region to bound it, so its first trial can be a state
#: the model refuses, as where the preconditioned gradient has non-positive curvature at the prior.
#:
#: ``inexact_newton`` is the line-search inexact Newton method as the literature states it (Dembo,
#: Eisenstat & Steihaug 1982; Dembo & Steihaug 1983; Eisenstat & Walker 1994, 1996 (Algorithm INB);
#: Nocedal & Wright 2006, Alg. 7.1). It is `line_search`'s loop with the three elements that one
#: lacks: the inner solve is truncated by the forcing test in the preconditioned norm
#: (`steihaug_cg`'s ``forcing_norm``) at an Eisenstat–Walker forcing term (`FORCING_SEQUENCES`,
#: `ew_forcing`) set across outer steps; and a failed trial is cut by EW96 sec. 3.1's safeguarded
#: quadratic interpolation (`inb_theta`) rather than halved.
#:
#: ``trpo`` is the trust region's radius as the step length on a line search's direction, Schulman
#: et al. (2015)'s TRPO step in this loop's own pieces: the inner solve is ``line_search``'s (no
#: region inside it; it bails on negative curvature), the step is that direction scaled to the
#: region's radius (never the model's minimiser), and Armijo backtracking on the actual cost accepts
#: it (``LINE_SEARCH_C1`` / ``LINE_SEARCH_SHRINK`` / ``LINE_SEARCH_MAX_TRIALS``, ``line_search``'s
#: own). The radius adapts on the outcome with the region's own growth factor: a first trial
#: accepted doubles it (to ``max_radius``), a backtracked one sets it to the length accepted. The
#: reason: after a rejection the trust region's step can be the stiff Gauss–Newton mode's minimiser,
#: very short, where MALI's floating-margin demotion makes ``J`` a lottery, while the same direction
#: at a longer length lowers ``J``: a model right at its own scale and the wrong scale for the step.
#: The radius is Euclidean (``region_norm`` ``euclidean``, the column's; ``m_inverse`` is refused).
#:
#: ``trpo_capped`` is ``trpo`` with the inner solve stopped at the radius (the trust region's own
#: Steihaug solve), so a step costs the products the region's costs. A solve that reaches the
#: boundary is the first trial as it stands (``alpha = 1``: the trust region's own trial point, to
#: the bit); one that stops inside it is scaled out to the radius. Then ``trpo``'s Armijo
#: backtracking along that direction and its radius rule.
GLOBALIZATIONS: tuple[str, ...] = (
    "trust_region",
    "line_search",
    "inexact_newton",
    "trpo",
    "trpo_capped",
)
#: How the inner SOLVE's forcing term is set across outer steps: a spelling of the loop, because the
#: sequence reads the previous step, where the column's cells configure one solve. ``column`` is the
#: inner-solve column's own test: ``min(cg_forcing, sqrt|g|) · ref`` on the Euclidean residual, a
#: constant ``cg_forcing`` wherever ``|g|`` stays large. The others are Eisenstat & Walker (1996),
#: SIAM J. Sci. Comput. 17:16-32, in the norm of the preconditioned Newton equation
#: ``M^1/2 H M^1/2 p^ = -M^1/2 g`` (the system PCG is CG on), where the Euclidean
#: test can fail to fire before another exit: ``ew1`` is Choice 1 (2.2), the agreement of the
#: gradient with its linear model at the step taken; ``ew2`` is Choice 2 (2.6) at
#: ``(gamma, alpha) = (1, (1+sqrt5)/2)`` (EW96 sec. 4's first place); ``ew2_square`` Choice 2 at
#: ``(0.9, 2)``. EW96 sec. 3.5 found these three the best, any of them "might be best for a
#: particular application". ``column`` runs under ``trust_region`` and ``line_search``, an
#: Eisenstat–Walker sequence under ``inexact_newton`` only, each pairing refused otherwise, since a
#: rejected trust-region step has no step taken to read.
FORCING_SEQUENCES: tuple[str, ...] = ("column", "ew1", "ew2", "ew2_square")
#: the golden ratio: EW96's Choice 1 safeguard exponent and Choice 2's ``alpha`` in ``ew2``
_GOLDEN: float = (1.0 + math.sqrt(5.0)) / 2.0
#: each Eisenstat–Walker sequence as ``(choice, gamma, alpha)``. Choice 1's sec. 2.1 safeguard,
#: ``max(eta, eta_prev^((1+sqrt5)/2))``, is Choice 2's at ``gamma = 1``, so one expression serves
#: both and ``(gamma, alpha)`` is the safeguard's for Choice 1
EW_FORCING: dict[str, tuple[int, float, float]] = {
    "ew1": (1, 1.0, _GOLDEN),
    "ew2": (2, 1.0, _GOLDEN),
    "ew2_square": (2, 0.9, 2.0),
}
#: EW96 sec. 3.1: the first forcing term, 1/2 for Choices 1 and 2
EW_ETA0: float = 0.5
#: EW96 sec. 3.1: Algorithm INB requires ``eta_k in [0, eta_max]``, and ``eta_max = 0.9`` there
EW_ETA_MAX: float = 0.9
#: EW96 sec. 2.1: a safeguard applies only while its value exceeds this threshold (".1")
EW_SAFEGUARD_THRESHOLD: float = 0.1
#: EW96 sec. 3.1's INB: each backtrack's ``theta`` minimises the quadratic through ``phi(0)``,
#: ``phi'(0)`` and ``phi(1)`` over ``[theta_min, theta_max] = [1/10, 1/2]`` (Nocedal & Wright
#: (3.57) is the same step, unsafeguarded)
INB_THETA_MIN: float = 0.1
INB_THETA_MAX: float = 0.5
#: the columns of `FitResult.forcing`, one row per outer step under ``inexact_newton``: the
#: forcing term the solve ran at, its unsafeguarded value, the safeguard's floor (0 below the
#: threshold), ``|g|_M``, ``|g + alpha H p|_M`` at the step taken (NaN where none was), and the
#: forcing term that step carries into the next safeguard, INB's ``1 - alpha (1 - eta)``
FORCING_COLUMNS: tuple[str, ...] = ("k", "eta", "raw", "floor", "g_m", "model_m", "carried")


def ew_forcing(
    sequence: str,
    g_m: float,
    g_m_prev: "float | None",
    model_m_prev: "float | None",
    carried_prev: "float | None",
) -> tuple[float, float, float]:
    """The ``k``-th Eisenstat–Walker forcing term, as ``(eta, raw, floor)`` (EW96 secs. 2, 3.1).

    ``g_m`` is ``|g_k|`` and ``g_m_prev`` ``|g_{k-1}|`` in the forcing test's norm; ``model_m_prev``
    is ``|g_{k-1} + H_{k-1} s_{k-1}|``, the linear model at the step taken; and ``carried_prev`` the
    previous term as INB updated it through its backtracks. ``g_m_prev`` None is the first step:
    ``EW_ETA0``.

    * Choice 1 (2.2): ``raw = | |g_k| - |g_{k-1} + H s_{k-1}| | / |g_{k-1}|``;
    * Choice 2 (2.6): ``raw = gamma (|g_k| / |g_{k-1}|)^alpha``;
    * the safeguard (sec. 2.1): ``floor = gamma carried_prev^alpha``, applied — ``max(raw, floor)``
      — only when ``floor > 0.1``;
    * ``eta = min(., EW_ETA_MAX)`` (sec. 3.1).

    Args:
        sequence: The forcing sequence: one of ``EW_FORCING``.
        g_m: The gradient's norm at the iterate.
        g_m_prev: The gradient's norm at the previous iterate, or None.
        model_m_prev: The previous step's model residual norm, or None.
        carried_prev: The previous forcing term, or None.

    Returns:
        The forcing term, its raw value and its floor.

    Raises:
        ValueError: If ``sequence`` is not one of ``EW_FORCING``, or a step past the first lacks
            ``carried_prev`` or, under Choice 1, ``model_m_prev``.
    """
    if sequence not in EW_FORCING:
        raise ValueError(f"sequence must be one of {tuple(EW_FORCING)}, got {sequence!r}")
    if g_m_prev is None:
        return EW_ETA0, EW_ETA0, 0.0
    if carried_prev is None:
        raise ValueError("a step past the first needs the previous forcing term")
    choice, gamma, alpha = EW_FORCING[sequence]
    if choice != 1:
        raw = gamma * (g_m / g_m_prev) ** alpha
    elif model_m_prev is None:
        raise ValueError("Choice 1 needs the previous step's model residual norm")
    else:
        raw = abs(g_m - float(model_m_prev)) / g_m_prev
    floor = gamma * float(carried_prev) ** alpha
    floor = floor if floor > EW_SAFEGUARD_THRESHOLD else 0.0
    return min(max(raw, floor), EW_ETA_MAX), raw, floor


def inb_theta(phi0: float, dphi0: float, phi1: float) -> float:
    """EW96 sec. 3.1's backtracking factor.

    The minimiser of the quadratic ``q`` with ``q(0) = phi0``, ``q'(0) = dphi0`` and ``q(1) = phi1``
    — ``-dphi0 / (2 (phi1 - phi0 - dphi0))`` — safeguarded to ``[INB_THETA_MIN, INB_THETA_MAX]``.
    ``phi(theta)`` is the cost along the CURRENT trial step, so ``dphi0 = alpha g.p``. A failed
    Armijo test puts ``phi1`` above ``phi0 + dphi0`` (the slope is negative), so the quadratic is
    convex and its minimiser positive. A trial the caller could not evaluate (``+inf``, NaN) has
    minimiser 0 in the limit: the lower safeguard.

    Args:
        phi0: The cost at the iterate.
        dphi0: The cost's slope along the step.
        phi1: The cost at the full step.

    Returns:
        The factor.
    """
    if not math.isfinite(phi1):
        return INB_THETA_MIN
    curvature = phi1 - phi0 - dphi0
    theta = -dphi0 / (2.0 * curvature) if curvature > 0.0 else INB_THETA_MAX
    return min(max(theta, INB_THETA_MIN), INB_THETA_MAX)


#: Armijo's sufficient-decrease constant: Nocedal & Wright (2006) sec. 3.1 ("c1 is chosen to be
#: quite small, say c1 = 1e-4"). Cited, not tuned
LINE_SEARCH_C1: float = 1.0e-4
#: the backtracking contraction: each failed trial halves the step
LINE_SEARCH_SHRINK: float = 0.5
#: at most this many trial costs per outer step; a step that satisfies Armijo at none of them ends
#: the loop (``stopped = "line_search"``): the direction is a descent direction, so this is rounding
#: or a cost the model cannot see
LINE_SEARCH_MAX_TRIALS: int = 10
#: the columns of `FitResult.line_search`, one row per outer step under ``line_search``: the
#: step fraction accepted (NaN when none was), the trial costs it took, the directional
#: derivative ``g.p`` Armijo is measured against, and the cost at the accepted point
LINE_SEARCH_COLUMNS: tuple[str, ...] = ("k", "alpha", "trials", "slope", "cost")

#: Where the re-SOLVE after a rejected trust-region step gets its products. A rejection leaves ``z``
#: where it was and shrinks the region, and the next solve re-RUNS the same Krylov recursion (same
#: ``g``, same ``H``, same ``M``) until it crosses the smaller boundary, so every product it forms
#: is one the rejected solve already formed, and the backend's (J, rhs) memo is too small to serve
#: them. ``recomputed`` forms them again, the default; ``recorded`` serves them from the rejected
#: solve's own ``(d, H d)`` while the recursion asks for the SAME direction (``array_equal``), and
#: forms a product the moment it does not. The iterates are the recomputed loop's exactly where the
#: products are deterministic; the step taken after a rejection is the region's own re-solve, not a
#: backtrack along the rejected direction. Read only under ``trust_region``; the ``hybrid`` budget's
#: retry already re-solves in its recorded subspace with no product.
RESOLVE_PRODUCTS: tuple[str, ...] = ("recomputed", "recorded")

#: What the trust region does when its objective is discontinuous at the point. Consecutive
#: rejections at one point whose increase does not shrink with the step are not a model the region
#: can fix by shrinking: along any direction a C² function's increase over a descent step vanishes
#: at least as fast as the step, so an increase that falls by less than the step's own ratio is a
#: jump (as where MALI's floating-margin demotion toggles at an epoch-closing solve).
#:
#: ``none`` is the default, bitwise: the region shrinks on, and the loop ends at ``patience``
#: (non-improving iterates, reported as converged) or the predicted-reduction floor. ``stop`` ends
#: the loop at the second such rejection, ``stopped = "discontinuity"``, not converged, with the
#: detection banked in `FitResult.discontinuity`. A loop with no rejected step, or with rejections
#: whose increase shrinks with the step, is ``none``'s exactly.
#:
#: ``cross`` takes the jump instead of stopping at it (a fit that stops at a front's jump leaves its
#: controls unfitted): a nonmonotone step (the watchdog of Chamberlain et al. 1982). At the
#: detection the smaller rejected trial becomes the point, walked with its gradient, and the region
#: restarts at the initial radius; the best cost before the crossing stays the loop's best. The
#: crossing stands when the descent from it reaches below that best; any end before then (a second
#: detection, the radius floor, patience, the cap) returns that best, ``stopped = "discontinuity"``,
#: not converged: ``stop``'s answer, its point and cost, after the extra walks. A loop the test
#: never fires on is ``none``'s exactly. The pending best is carried state (`on_step`).
#:
#: ``cross_at_floor`` is ``cross`` with the test read at the floor only: a rejection above
#: ``radius_floor`` shrinks the region as ``none`` does, and the detection is read on a rejection at
#: the floor, the length at which the model's predicted reduction is the cost's measured noise.
#: Above it a rise that does not shrink with the step is the model's miss on a continuous cost as
#: often as a jump. Needs ``radius_floor``.
DISCONTINUITY_RULES: tuple[str, ...] = ("none", "stop", "cross", "cross_at_floor")
#: the rules that take the jump (`DISCONTINUITY_RULES`)
_CROSSING_RULES: tuple[str, ...] = ("cross", "cross_at_floor")
#: the columns of `FitResult.discontinuity`, one row per detection: the outer step, the two
#: rejected steps' Euclidean lengths and cost increases, and the jump estimated from the
#: smaller — its increase plus the reduction its own model predicted
DISCONTINUITY_COLUMNS: tuple[str, ...] = ("k", "s_prev", "rise_prev", "s", "rise", "jump")


def _discontinuity_at(rejected: list) -> "tuple | None":
    """The jump test on the rejected trials at one point.

    The jump test (`DISCONTINUITY_RULES`) on the rejected trials at one point, each
    ``(s, rise, predicted)`` — the step's Euclidean length, ``f(z + p) - f(z)`` and the
    model's predicted reduction — in the order taken. Fires on the last TWO when the step
    shrank, both raised the cost, and the rise fell by less than the step did
    (``rise * s_prev >= rise_prev * s``); returns ``(s_prev, rise_prev, s, rise, jump)`` with
    ``jump = rise + predicted`` of the smaller, else None. A non-finite rise is never
    evidence: a trial the caller could not evaluate is not a jump.

    Args:
        rejected: The rejected trials at the point.

    Returns:
        The jump's reading, or None.
    """
    if len(rejected) < 2:
        return None
    (s1, a1, _), (s2, a2, p2) = rejected[-2], rejected[-1]
    if not (math.isfinite(a1) and math.isfinite(a2)):
        return None
    if s2 < s1 and a1 > 0.0 and a2 > 0.0 and a2 * s1 >= a1 * s2:
        return (s1, a1, s2, a2, a2 + p2)
    return None


def noise_level(values: "ArrayLike", trend: "ArrayLike") -> float:
    """The noise in a cost, measured.

    The sample standard deviation (ddof 1) of ``values - trend``: the cost at points sampled around
    one control, each less the change its smooth part predicts there (the gradient's first-order
    term plus whatever second-order part is known exactly). What is left is what the smooth model
    cannot see, such as MALI's discrete events at the epoch solves. The one estimator the probe's
    reader and the twin share, so the number `fit_newton_cg`'s ``noise`` receives is always this
    measurement, never a chosen tolerance.

    Args:
        values: The cost's samples.
        trend: Their trend.

    Returns:
        The noise's standard deviation.

    Raises:
        ValueError: If fewer than 2 finite samples are given in one dimension.
    """
    r = np.asarray(values, dtype=float) - np.asarray(trend, dtype=float)
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        raise ValueError(f"noise_level needs >= 2 finite samples in one dimension, got {r!r}")
    return float(np.std(r, ddof=1))


def noise_length(path: "list[tuple[float, ...]]", sigma: float) -> float:
    """The radius floor derived from the cost's noise.

    The length along one inner solve's Steihaug path at which the model's predicted reduction equals
    ``sigma``, the cost's noise as `noise_level` measures it. ``path`` is the solve's iterates in
    order, the origin excluded, each ``(length, reduction)`` or ``(length, reduction, rz, curv)``:
    the segment's own ``r^T z`` at its start and its direction's ``d^T H d`` (`CG_TRACE_COLUMNS`).
    With them each segment is the model's quadratic ``R(t) = R_0 + t rz - t^2 curv / 2`` exactly, a
    boundary-truncated one included; without them it is taken as minimised at its end, exact only on
    an interior segment. The length is linear along a segment, exact on the first. A path whose
    whole reduction is below ``sigma`` returns its last length: no step it offers is priced above
    the noise, so a rejection there ends the loop.

    Args:
        path: One solve's iterates, each its length and reduction (and ``rz``, ``curv``).
        sigma: The cost's measured noise.

    Returns:
        The length.

    Raises:
        ValueError: If ``sigma`` is not finite and positive.
    """
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise ValueError(f"noise_length needs a measured sigma (> 0, finite), got {sigma!r}")
    l0, m0 = 0.0, 0.0
    for seg in path:
        l1, m1 = float(seg[0]), float(seg[1])
        rz, cv = (float(seg[2]), float(seg[3])) if len(seg) > 3 else (math.nan, math.nan)
        if m1 >= sigma and l1 > l0 and m1 > m0:
            if math.isfinite(rz) and math.isfinite(cv) and rz > 0.0 and cv > 0.0:
                # the segment's end t_e, where R reaches m1, and the t where it reaches sigma
                t_e = (rz - math.sqrt(max(rz * rz - 2.0 * cv * (m1 - m0), 0.0))) / cv
                t_s = (rz - math.sqrt(max(rz * rz - 2.0 * cv * (sigma - m0), 0.0))) / cv
                a = t_s / t_e if t_e > 0.0 else 1.0
            else:
                # m0 + (m1 - m0)(2a - a^2) = sigma on a in (0, 1]
                a = 1.0 - math.sqrt(max(1.0 - (sigma - m0) / (m1 - m0), 0.0))
            return l0 + min(max(a, 0.0), 1.0) * (l1 - l0)
        l0, m0 = max(l0, l1), max(m0, m1)
    return l0


class TimeStepRefused(Exception):
    """A trial walk REFUSED by its own time step: the fixed step outran the walk's CFL record.

    Raised by ``cost_fn`` (or by ``value_and_grad`` for a base walk), the caller having already
    shortened the step to the record's. `fit_newton_cg` keeps the direction and the radius and walks
    the trial once more at the shorter step, then the base once there (base and trial share the
    step, so ρ compares one objective). A refusal that step does not fix (raised again,
    ``capacity``: the record's step past the caller's compiled capacity, or a base refused at it) is
    a failed trial (ρ = −inf, the region cut): ``restore``, the caller's, puts the step back where
    the refused walk found it, so the base needs no walk. Never a stop.

    """

    def __init__(
        self, message: str, *, capacity: bool = False, restore: "Callable[[], Any] | None" = None
    ) -> None:
        """Hold the refusal and its reading.

        Args:
            message: The refusal's message.
            capacity: Whether the refusal is the compiled step capacity's.
            restore: The callback that restores the walk's state, or None.
        """
        super().__init__(message)
        self.capacity = bool(capacity)
        self.restore = restore


def fit_newton_cg(
    value_and_grad: Callable[[Any], "tuple[Any, Any]"],
    hvp: Callable[[Any, Any], Any],
    z0: "jax.Array",
    *,
    cost_fn: "Callable[[Any], Any] | None" = None,
    precondition: "Callable[[Any], Any] | None" = None,
    free: "optax.Updates | None" = None,
    max_iters: int = 50,
    max_cg: int = 20,
    cg_forcing: float = 0.5,
    radius: float = 1.0,
    max_radius: float = 1.0e4,
    gtol: float = 0.0,
    ftol: float = 1e-9,
    patience: int = 10,
    stall_window: int = 20,
    stall_rel: float = 0.05,
    log_every: int = 0,
    ratio_product: str = "accumulated",
    region_norm: str = "euclidean",
    cg_stop: str = "forcing",
    cg_model_eta: float = 0.5,
    cg_record: bool = False,
    cg_reorth: str = "none",
    cost_target: "float | None" = None,
    deadline: "float | None" = None,
    cg_recycle: "Callable[[list, tuple], Callable] | None" = None,
    cg_budget: str = "fixed",
    cg_forcing_ref: str = "gradient",
    hybrid_length: str = "tiers",
    globalization: str = "trust_region",
    resolve_products: str = "recomputed",
    forcing: str = "column",
    discontinuity: str = "none",
    noise: "float | None" = None,
    radius_floor: "float | None" = None,
    radius_floor_noise: "float | None" = None,
    cg_negative_curvature: str = "boundary",
    resume_state: "dict | None" = None,
    on_step: "Callable[[dict], None] | None" = None,
    objective_epoch: "Callable[[], Any] | None" = None,
    on_record: "Callable[[str, Any], None] | None" = None,
) -> FitResult:
    """A trust-region inexact-Newton loop with Steihaug-CG inner solves.

    ``hvp(z, v)`` applies the reduced Hessian (Newton-CG) or its Gauss-Newton part (Gauss-Newton /
    Levenberg-Marquardt) at ``z``. **The two methods are one loop and differ only in that
    callable**, which is the honest structure: Gauss-Newton is Newton with the second-order term
    dropped, and giving each a function of its own would let the two drift in the trust-region rule
    and make the comparison uninterpretable.

    **Why a trust region and not a linesearch.** The Hessian is expected to be indefinite where the
    cost's discrete switches are active, not merely ill-conditioned. A linesearch on a direction
    computed from an indefinite Hessian has no meaning; Steihaug's termination on ``p^T H p <= 0``
    (walk to the trust-region boundary along the negative-curvature direction and stop) is the
    standard, and the count of those terminations (``FitResult.n_neg_curvature``) is the
    measurement, not a diagnostic. **The ``line_search`` spelling does not contradict this**: it
    never searches along a negative-curvature direction; the inner solve bails there to the iterate
    it has, which is a descent direction (the preconditioned steepest-descent step at the first
    iteration), and the count is kept the same way.

    **Preconditioned CG, in the same metric as the L-BFGS twin.** ``precondition`` applies ``M``
    (approximately ``H^-1``; for an inverse problem the prior's own ``T^-1``), which is what makes
    the two methods comparable: a run preconditioned differently from its twin measures
    preconditioning, not the method.

    **The region's norm is ``region_norm``** (`TRUST_REGION_NORMS`). The M^-1 norm is the one that
    belongs here: preconditioned CG is CG in ``p_hat = M^-1/2 p``, so Steihaug's monotonicity
    theorem (the reason "the first crossing is the only crossing") holds for ``||p||_{M^-1}`` and
    not for ``||p||_2``, which is non-monotone on a preconditioned solve. ``euclidean`` is the
    default, and the M^-1 norm is traced under either, so it is read before it is chosen.

    ``cost_fn`` defaults to re-calling ``value_and_grad`` and discarding the gradient; supply the
    cheaper value-only form when the caller has one (the ratio test needs a value at the trial
    point, not a gradient, and on a solver-backed cost that is one solve instead of one solve plus
    one adjoint).

    **The stopping rule reads the descent, not the gradient.** A gradient norm has a scale a log10
    control does not lend it, so ``gtol`` is 0; ``ftol`` and ``patience`` alone do not fire on a
    slowly improving descent (an outer step that improves `J` by 0.5 % is not a stall to `ftol`),
    and such a loop runs to its cap. ``stall_window`` / ``stall_rel`` put the window rule in the
    loop: it stops, ``converged=True``, ``stopped="stall_window"``, when the last ``stall_window``
    improving iterates reduced the best cost by less than ``stall_rel`` relative. ``stall_window=0``
    disables it.

    **The ratio test's ``H p`` IS THE CG's OWN.** ``ratio_product="accumulated"`` reads the
    predicted reduction off the ``H p`` `steihaug_cg` accumulated from the products it already
    formed; ``"recomputed"`` is the replaced spelling, one more product per outer step, kept
    selectable. The step ``p``, the trial point and the trial cost do not depend on which, so the
    iterates are the same iterates unless a ratio lands within round-off of 0.1 / 0.25 / 0.75. Every
    outer step banks one row of `NEWTON_CG_INNER_COLUMNS` in ``FitResult.inner``.

    **The stopping test is ``cg_stop``.** ``forcing`` is the Euclidean-residual test; ``model`` is
    Nash's relative-decrease test on the quadratic model (`CG_STOPS`), selectable and off: the
    forcing test can fail to fire at depth, and a rule that reads what CG monotonically reduces is
    the principled replacement for a fixed cap.

    **``globalization``: how an outer step is globalized** (`GLOBALIZATIONS`): ``trust_region``, the
    default, bitwise; ``line_search``, Armijo backtracking along the inner solve's own step with no
    region. The inner solve is the same `steihaug_cg` either way: one recursion, its length control
    selected by ``delta``. ``trpo`` is ``line_search``'s loop with the step's first trial at the
    region's radius along the inner solve's direction, and the radius adapted on the outcome
    (doubled on a first trial accepted, set to the accepted length after a backtrack): the length is
    the region's, never the model's minimiser (`GLOBALIZATIONS`). **``resolve_products``**
    (`RESOLVE_PRODUCTS`): whether the re-solve after a rejected trust-region step forms its products
    again (``recomputed``, the default, bitwise) or is served the rejected solve's own
    (``recorded``).

    **``inexact_newton`` and ``forcing``: the line-search inexact Newton method.** ``line_search``'s
    loop (no region, Armijo along the solve's own step, a refused trial cut back, ten failed trials
    ending the loop) with the inner solve's forcing test in the preconditioned norm at the
    Eisenstat–Walker term ``forcing`` names (`FORCING_SEQUENCES`, `ew_forcing`: ``|g|_M`` and the
    linear model ``|g + alpha H p|_M`` at the step taken, one ``M`` apply each and no product), and
    each failed trial cut by `inb_theta` (EW96 sec. 3.1) instead of halved. ``forcing = "column"``
    is the column's own test, the only one ``trust_region`` and ``line_search`` run, and the neutral
    default; the pairing is refused both ways. `FitResult.forcing` banks the sequence as it ran.

    **``cg_forcing_ref``: what the forcing test is measured against** (`CG_FORCING_REFS`):
    ``gradient`` is ``|g|``, the default, bitwise; ``predicted`` is ``min(|g|, |g + H p|_prev)``,
    the smaller of the gradient found and the one the previous accepted step's model predicted here,
    so a solve after a gradient jump is not ended by removing the jump. No constant enters, and
    after a rejection (the point did not move) or at the first step it is ``|g|``.
    ``predicted_held`` keeps the reference across a rejection (the point did not move, so the
    accepted step's prediction for it stands), so that a reverted forcing cannot let one CG
    iteration end the step at a stiff mode's minimiser. An accepted step sets it under both, so a
    run with no rejection is ``predicted``'s exactly.

    **``cg_negative_curvature``: what a region-bounded inner solve does at a non-positive
    curvature** (`CG_NEGATIVE_CURVATURES`): ``boundary``, Steihaug's walk to the boundary along the
    offending direction, the default, bitwise; ``truncate`` keeps the iterate the earlier products
    built, for an operator PSD by construction (Gauss–Newton with the prior), where ``dᵀHd <= 0`` is
    a wrong product. Counted in ``n_neg_curvature`` either way.

    **``cg_budget``: the inner solve's budget follows CG's own convergence phase** (`CG_BUDGETS`):
    ``accelerating`` buys one more half-cap decade where the solve is in its superlinear phase at
    the cap, up to `CG_BUDGET_CEILING` x ``max_cg``; ``fixed`` is the default, bitwise.
    **``hybrid_length``: how the ``hybrid`` budget's step length follows the ratio test**
    (`HYBRID_LENGTH_RULES`): ``tiers`` is `HYBRID_LENGTH_UPDATE`'s four-tier table, the default,
    bitwise; ``continuous`` is its lower envelope, so a perturbation of ``rho`` moves the next
    length by O(delta rho) instead of a factor of two at a threshold; ``growth`` makes only the
    growth jump continuous. Read by no other budget.

    **``cg_record``: a reading.** A preconditioned CG on an ill-conditioned misfit loses global
    orthogonality within a few iterations, and the tridiagonal rebuilt from its ``(alpha, beta)``
    then carries copies of a simple top eigenvalue (Paige's ghosts). ``cg_record`` banks each step's
    Gram matrix (the loss measured rather than inferred) and the last step's basis, from which that
    solve's Ritz pairs are built. It moves nothing the solve computes. **``cg_reorth``: the remedy,
    selectable and off.** ``"full"`` re-orthogonalises every new residual against the stored basis
    in the metric CG runs in (two modified Gram–Schmidt sweeps, host dot products against the
    ``M r_j`` the recursion already formed: no product, no ``M`` apply), so the ghosts never form.
    ``"none"`` is the three-term recursion, the default, bitwise.

    **``cg_recycle``: the preconditioner CARRIED STEP TO STEP.** ``cg_recycle(basis, trace)`` is
    called after every outer step's solve with the recorded basis and the solve's trace, and returns
    the preconditioner the next step's CG runs with; the caller builds it (the objective owns the
    prior's metric the Ritz pairs are merged in, `inversion.hessian.LowRankHessian.recycled`).
    ``None`` is the fixed ``precondition``, the default, bitwise.

    **``radius_floor``: the region never shrinks below a length.** ``None`` (the default) is the
    loop without it, bitwise. A float ``s_f``: every shrink is ``max(delta / 4, s_f)``, and a trial
    rejected at the floor ends the loop ``stopped = "radius_floor"``, not converged: the region
    cannot shrink further, and re-solving at the same radius re-forms the same step. Below the
    length at which MALI's floating-margin demotion flips average out, the ratio test reads a
    lottery, and without a floor the region shrinks into it until the jump test or ``patience`` ends
    the loop. Trust region only.

    **``radius_floor_noise``: the floor derived from the cost's measured noise, per point.** A float
    σ: each outer step's floor is `noise_length` of that step's own Steihaug path, the length at
    which the model's predicted reduction equals σ, and it acts as ``radius_floor`` does (the
    shrink, the stop, and ``cross_at_floor``'s reading). ``None`` is the loop without it, bitwise;
    refused beside a float ``radius_floor``. Trust region only. A rejection at a radius the floor's
    own clamp set is a rejection at the floor: the re-solve there derives a floor a little inside
    it, and without the hold the region recedes toward the σ-length without reaching it, the loop
    running on to ``patience``.

    **``noise``: THE MEASURED NOISE IN THE COST, and a stop that uses it.** ``None`` (the default,
    every method's registered value) is the replaced rule: the loop never reads it. A float σ (the
    cost's noise as `noise_level` measured it) ends the loop ``stopped = "noise_floor"``, not
    converged, at the first trial whose predicted reduction is below σ, before that trial's cost is
    evaluated: a step the model cannot price above the noise cannot be accepted or rejected on its
    merits, and evaluating it spends a walk on a coin toss. It reads only ``predicted``, so a run in
    which no trial is priced below σ is the default's exactly; it carries no state across legs.

    **``discontinuity``: what the region does at a point where the cost jumps**
    (`DISCONTINUITY_RULES`, `_discontinuity_at`). ``none`` shrinks on, the default, bitwise;
    ``stop`` ends the loop at the second consecutive rejection whose rise did not shrink with the
    step, ``stopped = "discontinuity"``, not converged; ``cross`` takes the smaller trial there as
    the point and restarts the region, standing only if the descent beats the best cost before the
    crossing (`DISCONTINUITY_RULES`); ``cross_at_floor`` is ``cross`` read only on a rejection at
    ``radius_floor``. The rejections at the current point are part of the loop's carried state
    (`on_step`), so a resumed leg reads the ones its predecessor took. Trust region only.

    **``free``: the controls a step MOVES.** ``None`` (the default) is the loop without it, bitwise.
    A 0/1 pytree shaped as ``z0``: the gradient, every product's input and output and the
    preconditioner's are multiplied by it, so the inner solve is Steihaug-CG on the free block's own
    reduced system and every step leaves a held control exactly where it is. The ratio test, the
    radius and every stop read that block alone, and the cost is the whole cost. One radius serves
    one block: a single radius held small by one field's ratio cannot take another field's step. The
    preconditioner must not couple a free control to a held one (the problem's are block-diagonal by
    field). Refused with ``cg_recycle``, whose recycled preconditioner is not projected.

    **A time step is part of the objective.** A trial ``cost_fn`` raising `TimeStepRefused` is a
    step that outran its time step: the region is kept, the base re-evaluated at the caller's
    shorter step, the CG re-solved there (its recorded products, hybrid subspace, model-gradient
    reference and rejected trials belong to the other step and are dropped) and the stop rules
    restarted. ``objective_epoch`` (None: the loop without it, bitwise) names the objective a
    ``value_and_grad`` evaluated: where it moves at an accepted point (the caller lengthened the
    step there) the stop rules restart at the accepted cost, because they compare costs of one
    objective. Where nothing is refused and the epoch never moves, the loop is the one without
    either, bitwise.

    **``deadline``: a WALL BUDGET, not a criterion.** An absolute `time.time()`; at the first outer
    step that would START after it the loop returns, ``stopped = "deadline"``, ``converged`` False,
    with its whole record: what a run bounded by an external kill otherwise loses (its inner rows,
    its CG traces, its line-search rows, which are written only at the end). ``None`` is the loop
    without it, bitwise. **``cost_target``: a budget stop, not a criterion.** The loop returns,
    ``stopped = "cost_target"``, ``converged`` False, the first time the best accepted cost reaches
    it: how a run is ended at a declared rung with its final bank written (a killed run keeps only
    its checkpoint). Two runs' verdict is read at a rung both cross, never at a run's own stop.

    **``resume_state`` / ``on_step``: the whole state of the loop, carried across legs.** A long run
    is run in legs, and a leg that resumed from the controls alone would restart the region at its
    initial radius and the hybrid budget at no length. ``on_step`` is called at the end of every
    outer iteration, accepted or rejected, with the loop's own variables (the step count, the
    radius, the hybrid length, the predicted-gradient reference, the improving history the stall
    window reads, the stalled count, the best and starting costs, the Eisenstat–Walker carry), and
    ``resume_state`` is such a dict handed back: the loop continues from step ``k + 1`` with every
    one of them restored, ``max_iters`` still the total cap. What a resume re-does: the gradient at
    the resumed control (one walk). What it does not carry, stated: a rejected hybrid step's retry
    subspace and a rejected solve's recorded products; the next solve is formed afresh at the
    restored radius.

    **``on_record``: THE INNER SOLVE's RECORD AS IT IS PRODUCED.** ``inner``, ``inner_trace`` and
    ``inner_gram`` reach the caller in the `FitResult` alone, so a run stopped inside an outer step
    would lose every CG iteration of its leg. ``on_record(kind, row)`` is called with
    ``"inner_trace"`` and the row ``(k, *CG_TRACE_COLUMNS)`` as each CG iteration's row is formed
    (row 0 before the first product, then one after each), ``"inner"`` and the outer step's row once
    nothing changes it (at the step's end, before a re-solve at a shorter time step, and at the
    loop's return), and ``"inner_gram"`` and the step's Gram matrix as ``cg_record`` forms it. Each
    row is the one the `FitResult` carries, in order. ``None`` (the default) calls nothing: the loop
    reads no value of the hook, so it is the loop without it, bitwise.

    Args:
        value_and_grad: The cost and its gradient.
        hvp: The Hessian's product, ``hvp(z, v)``.
        z0: The start control.
        cost_fn: The cost at a trial, or None to read it off ``value_and_grad``.
        precondition: The metric's apply ``M``, or None for the identity.
        free: The mask of the controls a step moves, or None for all.
        max_iters: The outer iteration cap.
        max_cg: The inner solve's iteration cap.
        cg_forcing: The inner solve's forcing term.
        radius: The trust region's initial radius.
        max_radius: The trust region's largest radius.
        gtol: The gradient norm the loop stops below.
        ftol: The relative cost reduction an iterate counts as no progress below.
        patience: The iterations without progress the loop stops after.
        stall_window: The improving iterates the window rule reads; 0 for none.
        stall_rel: The relative reduction over the window the loop stops below.
        log_every: The iterations between log lines; 0 for none.
        ratio_product: How the ratio test's predicted reduction is formed.
        region_norm: The trust region's norm: one of ``TRUST_REGION_NORMS``.
        cg_stop: The inner solve's stopping test: one of ``CG_STOPS``.
        cg_model_eta: The model test's tolerance.
        cg_record: Whether each inner solve's basis is recorded.
        cg_reorth: The inner solve's reorthogonalization: one of ``CG_REORTHS``.
        cost_target: The cost the loop returns at, or None.
        deadline: The wall time the loop returns at, or None.
        cg_recycle: The preconditioner carried step to step, or None.
        cg_budget: The inner solve's budget: one of ``CG_BUDGETS``.
        cg_forcing_ref: What the forcing test is measured against: one of ``CG_FORCING_REFS``.
        hybrid_length: How the hybrid step's length follows the ratio test.
        globalization: How an outer step is globalized: one of ``GLOBALIZATIONS``.
        resolve_products: Whether the products are recomputed or recorded.
        forcing: The Eisenstat-Walker sequence: one of ``FORCING_SEQUENCES``.
        discontinuity: What the region does where the cost jumps.
        noise: The cost's measured noise, or None.
        radius_floor: The trust region's least radius, or None.
        radius_floor_noise: The cost's measured noise the floor is derived from, or None.
        cg_negative_curvature: What the inner solve does at non-positive curvature: one of
            ``CG_NEGATIVE_CURVATURES``.
        resume_state: The loop's state from a previous leg, or None.
        on_step: The callback with the loop's state at each step's end, or None.
        objective_epoch: The objective's current identity, or None.
        on_record: The callback with the inner solve's record as it is produced, or None.

    Returns:
        The result.

    Raises:
        ValueError: If an option is not one of its values, two options do not compose, or a line
            search's step is not a descent.
    """
    _refuse_unknown(
        (
            ("ratio_product", ratio_product, RATIO_PRODUCTS),
            # at build, not at the first inner solve: a typo should not cost a gradient
            ("region_norm", region_norm, TRUST_REGION_NORMS),
            ("cg_stop", cg_stop, CG_STOPS),
            ("cg_reorth", cg_reorth, CG_REORTHS),
            ("cg_budget", cg_budget, CG_BUDGETS),
            ("cg_forcing_ref", cg_forcing_ref, CG_FORCING_REFS),
            ("hybrid_length", hybrid_length, tuple(HYBRID_LENGTH_RULES)),
            ("globalization", globalization, GLOBALIZATIONS),
            ("resolve_products", resolve_products, RESOLVE_PRODUCTS),
            ("forcing", forcing, FORCING_SEQUENCES),
            ("discontinuity", discontinuity, DISCONTINUITY_RULES),
        )
    )
    if noise is not None and not (math.isfinite(noise) and noise > 0.0):
        raise ValueError(f"noise is a measured standard deviation (> 0, finite), got {noise!r}")
    _refuse_unknown((("cg_negative_curvature", cg_negative_curvature, CG_NEGATIVE_CURVATURES),))
    _check_region_rules(globalization, region_norm, discontinuity, forcing)
    _check_radius_floor(globalization, discontinuity, radius, radius_floor, radius_floor_noise)
    if free is not None and cg_recycle is not None:
        raise ValueError("free with cg_recycle: the recycled preconditioner is not projected")
    options = _NewtonCgOptions(
        cost_fn=cost_fn,
        precondition=precondition,
        free=free,
        max_iters=max_iters,
        max_cg=max_cg,
        cg_forcing=cg_forcing,
        radius=radius,
        max_radius=max_radius,
        gtol=gtol,
        ftol=ftol,
        patience=patience,
        stall_window=stall_window,
        stall_rel=stall_rel,
        log_every=log_every,
        ratio_product=ratio_product,
        region_norm=region_norm,
        cg_stop=cg_stop,
        cg_model_eta=cg_model_eta,
        cg_record=cg_record,
        cg_reorth=cg_reorth,
        cost_target=cost_target,
        deadline=deadline,
        cg_recycle=cg_recycle,
        cg_budget=cg_budget,
        cg_forcing_ref=cg_forcing_ref,
        hybrid_length=hybrid_length,
        globalization=globalization,
        resolve_products=resolve_products,
        forcing=forcing,
        discontinuity=discontinuity,
        noise=noise,
        radius_floor=radius_floor,
        radius_floor_noise=radius_floor_noise,
        cg_negative_curvature=cg_negative_curvature,
        resume_state=resume_state,
        on_step=on_step,
        objective_epoch=objective_epoch,
        on_record=on_record,
    )
    return _NewtonCg(value_and_grad, hvp, z0, options).run()


def _vdot(a: "optax.Updates", b: "optax.Updates") -> float:
    """The inner product of two pytrees of real arrays, as a float.

    Args:
        a: The first pytree.
        b: The second, of ``a``'s structure.

    Returns:
        The sum over leaves of the elementwise products.
    """
    return float(cast("jax.Array", optax.tree.vdot(a, b)))


def _refuse_unknown(choices: "tuple[tuple[str, str, tuple], ...]") -> None:
    """Refuse the first option that is not one of its values.

    Args:
        choices: Each option's ``(name, value, values)``, in the order they are checked.

    Raises:
        ValueError: If an option's value is not one of its values.
    """
    for name, value, values in choices:
        if value not in values:
            raise ValueError(f"{name} must be one of {values}, got {value!r}")


def _check_region_rules(
    globalization: str, region_norm: str, discontinuity: str, forcing: str
) -> None:
    """Refuse a globalization beside an option it does not run with.

    Args:
        globalization: One of `GLOBALIZATIONS`.
        region_norm: One of `TRUST_REGION_NORMS`.
        discontinuity: One of `DISCONTINUITY_RULES`.
        forcing: One of `FORCING_SEQUENCES`.

    Raises:
        ValueError: If the jump test runs outside the trust region, the region-capped line search
            measures its step in another norm than the Euclidean one, or an Eisenstat–Walker
            sequence and the inexact Newton method are not both selected.
    """
    if discontinuity != "none" and globalization != "trust_region":
        # the test reads rejected steps at one point, which only the region takes; a backtracking
        # loop cuts its own step along one direction and has no rejection to read
        raise ValueError(
            f"discontinuity {discontinuity!r} with globalization {globalization!r}: the jump "
            "test reads the trust region's rejected steps and runs under 'trust_region' only"
        )
    if globalization in ("trpo", "trpo_capped") and region_norm != "euclidean":
        # the radius is the step's Euclidean length; a hybrid subspace step's M^-1 length is not
        # traced, so the other norm would be a length nothing measured
        raise ValueError(
            f"globalization {globalization!r} measures its step in the euclidean norm, got "
            f"region_norm {region_norm!r}"
        )
    # the Eisenstat–Walker sequences read the step taken, which a rejected trust-region step does
    # not have, and the inexact Newton method is defined by one: refused both ways
    if (forcing != "column") != (globalization == "inexact_newton"):
        raise ValueError(
            f"forcing {forcing!r} with globalization {globalization!r}: an Eisenstat–Walker "
            "sequence runs under 'inexact_newton' only, and 'inexact_newton' needs one"
        )


def _check_radius_floor(
    globalization: str,
    discontinuity: str,
    radius: float,
    radius_floor: "float | None",
    radius_floor_noise: "float | None",
) -> None:
    """Refuse a trust-region floor outside the trust region, or outside its range.

    Args:
        globalization: One of `GLOBALIZATIONS`.
        discontinuity: One of `DISCONTINUITY_RULES`.
        radius: The initial radius.
        radius_floor: The fixed floor, or None.
        radius_floor_noise: The measured sigma the floor is derived from per point, or None.

    Raises:
        ValueError: If a floor is given under another globalization than the trust region, a fixed
            floor is outside ``(0, radius]``, both floors are given, the sigma is not positive and
            finite, or the jump test at the floor runs without a floor.
    """
    if radius_floor is not None:
        # the floor bounds the region's shrink, which only the trust region has
        if globalization != "trust_region":
            raise ValueError(
                f"radius_floor with globalization {globalization!r}: the floor bounds the trust "
                "region's shrink and runs under 'trust_region' only"
            )
        if not (math.isfinite(radius_floor) and 0.0 < radius_floor <= radius):
            raise ValueError(
                f"radius_floor is a length in (0, radius = {radius!r}], got {radius_floor!r}"
            )
    if radius_floor_noise is not None:
        # the floor derived per point from the measured noise
        if radius_floor is not None or globalization != "trust_region":
            raise ValueError(
                "radius_floor_noise derives the trust region's floor per point: refused beside a "
                f"radius_floor ({radius_floor!r}) and under globalization {globalization!r}"
            )
        if not (math.isfinite(radius_floor_noise) and radius_floor_noise > 0.0):
            raise ValueError(
                f"radius_floor_noise is a measured sigma (> 0), got {radius_floor_noise!r}"
            )
    elif radius_floor is None and discontinuity == "cross_at_floor":
        raise ValueError("discontinuity 'cross_at_floor' reads the jump test at radius_floor")


def _on_free(
    value_and_grad: Callable[[Any], "tuple[Any, Any]"],
    hvp: Callable[[Any, Any], Any],
    m_apply: Callable[[Any], Any],
    free: "optax.Updates",
) -> tuple:
    """The descent's evaluations restricted to the free components.

    The gradient, the Hessian's product and the preconditioner's apply are each projected onto the
    components ``free`` marks with 1 (a 0 holds a component where it starts).

    Args:
        value_and_grad: The cost and its gradient.
        hvp: The Hessian's product at a point.
        m_apply: The preconditioner's apply.
        free: The mask, of the controls' structure.

    Returns:
        ``(value_and_grad, hvp, m_apply)``, projected.
    """
    mask = jax.tree.map(lambda a: jnp.asarray(a, dtype=float), free)

    def project(v: "optax.Updates") -> "optax.Updates":
        return jax.tree.map(lambda a, m: a * m, v, mask)

    def free_vg(z: "jax.Array") -> tuple:
        v, g = value_and_grad(z)
        return v, project(g)

    def free_hvp(z: "jax.Array", v: "optax.Updates") -> "optax.Updates":
        return project(hvp(z, project(v)))

    def free_m(v: "optax.Updates") -> "optax.Updates":
        return project(m_apply(project(v)))

    return free_vg, free_hvp, free_m


class _NewtonCgOptions(NamedTuple):
    """`fit_newton_cg`'s options, checked, as its loop reads them."""

    cost_fn: "Callable[[Any], Any] | None"
    precondition: "Callable[[Any], Any] | None"
    free: "optax.Updates | None"
    max_iters: int
    max_cg: int
    cg_forcing: float
    radius: float
    max_radius: float
    gtol: float
    ftol: float
    patience: int
    stall_window: int
    stall_rel: float
    log_every: int
    ratio_product: str
    region_norm: str
    cg_stop: str
    cg_model_eta: float
    cg_record: bool
    cg_reorth: str
    cost_target: "float | None"
    deadline: "float | None"
    cg_recycle: "Callable[[list, tuple], Callable] | None"
    cg_budget: str
    cg_forcing_ref: str
    hybrid_length: str
    globalization: str
    resolve_products: str
    forcing: str
    discontinuity: str
    noise: "float | None"
    radius_floor: "float | None"
    radius_floor_noise: "float | None"
    cg_negative_curvature: str
    resume_state: "dict | None"
    on_step: "Callable[[dict], None] | None"
    objective_epoch: "Callable[[], Any] | None"
    on_record: "Callable[[str, Any], None] | None"


@dataclass
class _Trial:
    """One outer step as the loop's stages hand it on.

    Its inner solve, the ratio test's reading of it, and what the step did. ``row`` is the step's
    `NEWTON_CG_INNER_COLUMNS` row, already in the record and completed in place; ``ew`` the
    Eisenstat–Walker term ``(eta, raw, floor, |g|_M)`` under ``inexact_newton``. ``stepped`` counts
    the time-step changes the trial took, and ``resolve`` marks a step that moved the time step and
    re-solves at the base.
    """

    cg: "CGSolve"
    hp: Any
    gnorm: float
    predicted: float
    delta_in: float
    held_in: bool
    floor_end: bool
    row: list
    formed: list
    ew: tuple = ()
    z_try: Any = None
    f_try: float = float("nan")
    rho: float = float("nan")
    accept: bool = False
    alpha: float = 1.0
    trials: int = 0
    stepped: int = 0
    resolve: bool = False


class _NewtonCg:
    """One `fit_newton_cg` descent.

    Its evaluations and their counts, its records, and the state its loop carries from one outer
    step to the next.
    """

    def __init__(
        self,
        value_and_grad: Callable[[Any], "tuple[Any, Any]"],
        hvp: Callable[[Any, Any], Any],
        z0: "jax.Array",
        o: _NewtonCgOptions,
    ) -> None:
        """Evaluate the start and set the loop's state there.

        Args:
            value_and_grad: The cost and its gradient.
            hvp: The Hessian's (or its Gauss–Newton part's) product at a point.
            z0: The start, or a resumed leg's point.
            o: The descent's options.
        """
        self.o = o
        self.trpo = o.globalization in ("trpo", "trpo_capped")
        # the inner solve stopped at the radius (the region's own Steihaug solve)
        self.capped = o.globalization == "trpo_capped"
        self.inexact = o.globalization == "inexact_newton"
        # the backtracking loops share one path; `inexact` and `trpo` select their own elements in
        # it
        self.line_search = o.globalization in (
            "line_search",
            "inexact_newton",
            "trpo",
            "trpo_capped",
        )
        m_apply: Callable[[Any], Any] = (lambda v: v) if o.precondition is None else o.precondition
        if o.free is not None:
            value_and_grad, hvp, m_apply = _on_free(value_and_grad, hvp, m_apply, o.free)
        self.value_and_grad, self.hvp, self.m_apply = value_and_grad, hvp, m_apply
        self.value_only = (
            o.cost_fn if o.cost_fn is not None else (lambda z: self.value_and_grad(z)[0])
        )
        self.counts = {"cost": 0, "grad": 0, "hvp": 0, "neg": 0, "served": 0}
        self.ls_rows: list = []
        self.forcing_rows: list = []
        self.disc_rows: list = []
        self.inner: list = []
        self.inner_trace: list = []
        self.inner_gram: list = []
        self.cg_basis: "tuple | None" = None
        #: how many `inner` rows `on_record` has been handed (`_flush_inner`)
        self.inner_sent = 0
        #: the objective the last ``value_and_grad`` evaluated (`TimeStepRefused`); constant without
        #: one
        self.epoch = None if o.objective_epoch is None else o.objective_epoch()
        self.z = z0
        self.f, self.g = self._vg(z0)
        self._epoch_moved()
        self.cost0 = self.best = self.f
        self.best_z = z0
        self.delta = float(o.radius)
        self.stalled = 0
        self.history = [(self.counts["grad"], self.f)]
        self.improving = [self.f]
        self.stopped = "max_iters"
        self.k = 0
        #: the region's floor: the fixed one, or under `radius_floor_noise` the current point's
        self.radius_floor = o.radius_floor
        # The `hybrid` budget's step length: None until the first hybrid step, which takes the cap
        # iterate's own M^-1 length (the budget's limit); then the achieved length x the ratio
        # test's factor (`hybrid_length`'s rule). A rejected hybrid step's subspace is kept and the
        # retry solved in it: a trial, no product.
        self.hyb_len: "float | None" = None
        self.retry: "HybridSubspace | None" = None
        # `cg_forcing_ref="predicted"`: the norm of the previous accepted step's model gradient
        # `g + H p` at the point it moved to; None where there is none (the first step, after a
        # rejection), and never formed under the default `gradient` reference
        self.g_pred: "float | None" = None
        # `resolve_products="recorded"`: the rejected solve's `(d, H d)` in the order the recursion
        # formed them, served to the re-solve at the same `z`; empty after any accepted step
        self.replay: list = []
        # `inexact_newton`: the previous step's `(|g|_M, |g + alpha H p|_M, carried eta)`, what
        # `ew_forcing` reads; None before the first step
        self.ew_prev: tuple = (None, None, None)
        # `discontinuity`: the rejected trials at the current point, ``(s, rise, predicted)`` in the
        # order taken; emptied by every accepted step, carried across legs
        self.rejected_here: list = []
        # `discontinuity="cross"`: the best cost before a crossing still to stand, else None
        self.crossing: "float | None" = None
        # `radius_floor_noise`: the region at the current point was set by the floor's clamp (the
        # last rejection here shrank it to its floor), so a rejection at this radius is a rejection
        # at the floor whatever the re-solve's own path derives; emptied with `rejected_here`
        self.floor_held = False

    def run(self) -> FitResult:
        """Descend from the start to a stop.

        Returns:
            The descent's result.
        """
        if self._reached(self.best):
            return self._result(False, "cost_target")
        for k in range(self._resume(), self.o.max_iters + 1):
            self.k = k
            if self.o.deadline is not None and time.time() >= self.o.deadline:
                # a wall budget, checked where an outer step would start, so the caller's final bank
                # is written rather than lost to an external kill
                self.stopped = "deadline"
                break
            gnorm = float(jnp.sqrt(optax.tree.vdot(self.g, self.g)))
            if gnorm <= self.o.gtol:
                self.stopped = "gtol"
                break
            end = self._step(gnorm)
            if end is not None:
                return end
        return self._end(self.stopped == "gtol", self.stopped)

    def _resume(self) -> int:
        resume_state = self.o.resume_state
        if not resume_state:
            return 1
        # The restored leg: every loop variable the stop rules and the next solve read, as the
        # previous leg's `on_step` left them; the control is `z0`
        k_start = int(resume_state["k"]) + 1
        self.delta = float(resume_state["delta"])
        hyb_len, g_pred = resume_state.get("hyb_len"), resume_state.get("g_pred")
        self.hyb_len = None if hyb_len is None else float(resume_state["hyb_len"])
        self.g_pred = None if g_pred is None else float(resume_state["g_pred"])
        self.improving = [float(v) for v in resume_state["improving"]]
        self.stalled = int(resume_state["stalled"])
        self.best = float(resume_state["best"])
        self.cost0 = float(resume_state["cost0"])
        self.ew_prev = tuple(resume_state.get("ew_prev", (None, None, None)))
        # a sidecar written before the jump test carries none: the test then reads only new ones
        self.rejected_here = [
            tuple(float(v) for v in r) for r in resume_state.get("rejected_here", [])
        ]
        crossing = resume_state.get("crossing")
        self.crossing = None if crossing is None else float(resume_state["crossing"])
        # a sidecar written before the hold carries none: the next rejection's clamp sets it
        self.floor_held = bool(resume_state.get("floor_held", False))
        self.k = k_start - 1
        return k_start

    def _flush_inner(self) -> None:
        on_record = self.o.on_record
        if on_record is not None:
            for row in self.inner[self.inner_sent :]:
                on_record("inner", list(row))
            self.inner_sent = len(self.inner)

    def _value(self, z: "jax.Array") -> float:
        self.counts["cost"] += 1
        return float(self.value_only(z))

    def _vg(self, z: "jax.Array") -> tuple:
        self.counts["grad"] += 1
        self.counts["cost"] += 1
        v, g = self.value_and_grad(z)
        return float(v), g

    def _hvp(self, z: "jax.Array", v: "optax.Updates") -> "optax.Updates":
        self.counts["hvp"] += 1
        return self.hvp(z, v)

    def _epoch_moved(self) -> bool:
        objective_epoch = self.o.objective_epoch
        if objective_epoch is None:
            return False
        e = objective_epoch()
        moved, self.epoch = e != self.epoch, e
        return moved

    def _reached(self, j: float) -> bool:
        cost_target = self.o.cost_target
        return False if cost_target is None else j <= float(cost_target)

    def _logs(self) -> bool:
        log_every, k = self.o.log_every, self.k
        return bool(log_every and (k % log_every == 0 or k == 1))

    def _result(self, converged: bool, why: str) -> FitResult:
        self._flush_inner()
        counts = self.counts
        return FitResult(
            self.best_z,
            self.cost0,
            self.best,
            self.k,
            converged,
            counts["cost"],
            counts["grad"],
            counts["hvp"],
            counts["neg"],
            self.history,
            stopped=why,
            inner=self.inner,
            inner_trace=self.inner_trace,
            inner_gram=self.inner_gram,
            cg_basis=self.cg_basis,
            n_hvp_served=counts["served"],
            line_search=self.ls_rows,
            forcing=self.forcing_rows,
            discontinuity=self.disc_rows,
        )

    def _end(self, converged: bool, why: str) -> FitResult:
        # `discontinuity="cross"`: an end before the crossing stood returns the best before it
        if self.crossing is not None:
            print(
                f"newton-cg: the crossing did not stand ({why} before the descent went below "
                f"{self.crossing:.6e}): the point before it is returned",
                flush=True,
            )
            return self._result(False, "discontinuity")
        return self._result(converged, why)

    def _loop_state(self, accept_flag: bool) -> dict:
        discontinuity = self.o.discontinuity
        # the rejections at the point are the jump test's state, carried only where it runs: under
        # `none` the record is the one without it, key for key
        jump_state: dict = (
            {}
            if discontinuity == "none"
            else {"rejected_here": [list(r) for r in self.rejected_here]}
        )
        if discontinuity in _CROSSING_RULES:
            jump_state["crossing"] = self.crossing
        if self.o.radius_floor_noise is not None:
            # carried only where the floor is derived per point: every other loop's record is
            # unchanged, key for key
            jump_state["floor_held"] = bool(self.floor_held)
        return {
            **jump_state,
            "k": int(self.k),
            "delta": float(self.delta),
            "hyb_len": None if self.hyb_len is None else float(self.hyb_len),
            "g_pred": None if self.g_pred is None else float(self.g_pred),
            "improving": [float(v) for v in self.improving],
            "stalled": int(self.stalled),
            "best": float(self.best),
            "cost0": float(self.cost0),
            "ew_prev": [None if v is None else float(v) for v in self.ew_prev],
            "accepted": bool(accept_flag),
        }

    def _step(self, gnorm: float) -> "FitResult | None":
        s = self._inner_solve(gnorm)
        # The predicted-reduction floor is a termination, not a ratio. Once the model predicts a
        # decrease at the rounding floor, `rho` is a quotient of two noise terms: on a converged
        # quadratic it reads a large negative value for consecutive iterations, each one quartering
        # the trust region and spending products on a converged problem. Nocedal & Wright's ratio
        # test (sec. 4.1) presumes `predicted > 0`; below the floor there is nothing left to test.
        if s.predicted <= _PRED_FLOOR * (1.0 + abs(self.f)):
            return self._result(True, "predicted_floor")
        if self.o.noise is not None and s.predicted < self.o.noise:
            return self._result(False, "noise_floor")
        if self.line_search:
            self._line_search(s)
        else:
            end = self._trust_region_trial(s)
            if end is not None or s.resolve:
                return end
        self._after_trial(s)
        if self.line_search and not s.accept:
            # the backtracking budget exhausted: the loop ends rather than re-solving the same
            # direction at the same point
            return self._result(False, "line_search")
        return self._move(s)

    def _forcing_term(self, gnorm: float) -> "tuple[float, tuple]":
        o, g = self.o, self.g
        _ref = gnorm if self.g_pred is None else min(gnorm, self.g_pred)
        _forcing = min(o.cg_forcing, gnorm**0.5) * _ref
        if not self.inexact:
            return _forcing, ()
        # The Eisenstat–Walker term, in the norm the recursion runs in
        g_m = math.sqrt(max(_vdot(g, self.m_apply(g)), 0.0))
        eta, eta_raw, eta_floor = ew_forcing(o.forcing, g_m, *self.ew_prev)
        return eta * g_m, (eta, eta_raw, eta_floor, g_m)

    def _inner_solve(self, gnorm: float) -> _Trial:
        o = self.o
        # ---- Steihaug-CG on H p = -g inside ||p|| <= delta ------------------
        _forcing, ew = self._forcing_term(gnorm)
        _delta_in = self.delta
        _held_in = self.floor_held
        _t_cg = time.perf_counter()
        # the solve's Lanczos basis, for the record or the recycled preconditioner; a retry in the
        # recorded subspace forms none
        basis: "list | None" = (
            [] if (o.cg_record or o.cg_recycle is not None) and self.retry is None else None
        )
        formed: list = []
        cg = self._cg(_forcing, basis, formed)
        p = cg.p
        self.counts["neg"] += cg.n_negative_curvature
        # ---- the ratio test -------------------------------------------------
        hp = cg.hp if o.ratio_product == "accumulated" else self._hvp(self.z, p)
        _inner_wall = time.perf_counter() - _t_cg
        predicted = -(_vdot(self.g, p) + 0.5 * _vdot(p, hp))
        _floor_end = False
        if o.radius_floor_noise is not None:
            _floor_end = self._noise_floor(cg, predicted, o.radius_floor_noise)
        _row = [
            float(self.k),
            float(cg.n_applied),
            float(CG_EXITS.index(cg.exit)),
            float(_delta_in),
            float(_forcing),
            gnorm,
            float(jnp.sqrt(optax.tree.vdot(p, p))),
            float(predicted),
            float("nan"),
            0.0,
            _inner_wall,
        ]
        self._record(cg, _row, basis)
        return _Trial(cg, hp, gnorm, predicted, _delta_in, _held_in, _floor_end, _row, formed, ew)

    def _cg(self, forcing: float, basis: "list | None", formed: list) -> "CGSolve":
        o, k, z = self.o, self.k, self.z
        if self.retry is not None:
            p_r, hp_r, bound_r, solved_r = _hybrid_step(
                self.retry, self.hyb_len, delta=self.delta, norm=o.region_norm
            )
            return CGSolve(p_r, bound_r, 0, 0, hp_r, "hybrid", (), solved_r)
        line_search, capped, delta, on_record = (
            self.line_search,
            self.capped,
            self.delta,
            o.on_record,
        )
        return steihaug_cg(
            self.g,
            (lambda v: self._hvp(z, v))
            if o.resolve_products == "recomputed"
            else served_hvp(lambda v: self._hvp(z, v), self.replay, formed, self.counts),
            self.m_apply,
            max_cg=o.max_cg,
            # `trpo_capped`'s solve is the region's: it stops at the radius
            delta=None if (line_search and not capped) else delta,
            forcing=forcing,
            forcing_norm="preconditioned" if self.inexact else "euclidean",
            negative_curvature=o.cg_negative_curvature,
            norm=o.region_norm,
            stop=o.cg_stop,
            model_eta=o.cg_model_eta,
            basis=basis,
            reorth=o.cg_reorth == "full",
            budget=o.cg_budget,
            hybrid=None if line_search else self.hyb_len,
            on_row=None
            if on_record is None
            else (lambda row: on_record("inner_trace", (float(k), *row))),
        )

    def _noise_floor(self, cg: "CGSolve", predicted: float, radius_floor_noise: float) -> bool:
        # This point's floor, from this solve's own path (a re-solve at a shorter radius walks a
        # prefix of it, so the length holds through the shrink to the length's linear
        # interpolation only: a re-solve at the floor derives one a little inside it, and
        # `floor_held` is what makes that rejection one at the floor)
        _li = 4 if self.o.region_norm == "euclidean" else 5
        # each segment's start row carries its rz, its end row the direction's curvature
        _rows = [r for r in cg.trace if math.isfinite(r[3])]
        _path: "list[tuple[float, ...]]" = [
            (float(b[_li]), -float(b[3]), float(a[2]), float(b[6]))
            for a, b in zip(_rows[:-1], _rows[1:])
        ]
        if not _path:
            _path = [(float(jnp.sqrt(optax.tree.vdot(cg.p, cg.p))), float(predicted))]
        radius_floor = noise_length(_path, float(radius_floor_noise))
        self.radius_floor = radius_floor
        # The floor is the path's end when the noise prices no shorter step on it
        # (`noise_length`'s fall-through: "a rejection there ends the loop"). That end is the
        # boundary step's computed length, the radius only to rounding: it can come out one ulp
        # under the radius, so `_delta_in <= radius_floor` would miss, the region be held one
        # ulp shorter and the served re-solve re-form the same trial, on toward a `patience`
        # stop reported as converged
        return float(radius_floor) >= max(r[0] for r in _path)

    def _record(self, cg: "CGSolve", row: list, basis: "list | None") -> None:
        o = self.o
        self.inner.append(row)
        self.inner_trace.extend((float(self.k), *r) for r in cg.trace)
        if o.cg_record and basis is not None:
            # Outside the inner wall: the reading costs host dot products, not the solve
            self.inner_gram.append(cg_gram(basis))
            if o.on_record is not None:
                o.on_record("inner_gram", self.inner_gram[-1])
            self.cg_basis = cg_basis_arrays(basis)
        if o.cg_recycle is not None and basis is not None:
            # The next step's preconditioner, from this solve's own Lanczos process
            self.m_apply = o.cg_recycle(basis, cg.trace)

    def _line_search(self, s: _Trial) -> None:
        # ---- Armijo backtracking along the solve's own step ----------------------------------
        #
        # `p` is a descent direction by construction: a positive-curvature CG iterate, the
        # preconditioned steepest-descent step where the first curvature is not positive, or a
        # subspace step whose model value is negative on a positive projected curvature. A step
        # that is not one is a defect, and is refused rather than searched
        k, f, p = self.k, self.f, s.cg.p
        slope = _vdot(self.g, p)
        if not slope < 0.0:
            raise ValueError(f"line search at step {k}: g.p = {slope!r} is not a descent")
        php = _vdot(p, s.hp)
        alpha, p_len = self._first_trial(s)
        alpha, trials, z_try, f_try, accept = self._backtrack(p, alpha, slope)
        # the ratio at the step taken — a reading here, never a decision
        pred_alpha = -(alpha * slope + 0.5 * alpha * alpha * php)
        rho = (f - f_try) / pred_alpha if pred_alpha > 0.0 else -1.0
        s.row[3], s.row[8], s.row[9] = float("nan"), float(rho), float(accept)
        if self.trpo:
            # The radius adapts on the outcome: the region's growth factor on a first trial
            # accepted, the accepted length after a backtrack; an exhausted search ends the loop
            # below, as `line_search`'s does
            s.row[3] = float(s.delta_in)
            if accept:
                self.delta = (
                    min(2.0 * self.delta, self.o.max_radius) if trials == 1 else alpha * p_len
                )
        self.ls_rows.append(
            (float(k), alpha if accept else float("nan"), float(trials), slope, f_try)
        )
        if self.inexact:
            self._carry_forcing(s, alpha, accept)
        s.z_try, s.f_try, s.rho, s.accept, s.alpha, s.trials = (
            z_try,
            f_try,
            rho,
            accept,
            alpha,
            trials,
        )

    def _first_trial(self, s: _Trial) -> "tuple[float, float]":
        if not self.trpo:
            return 1.0, float("nan")
        # the first trial is the direction at the region's radius, not at the length the inner
        # solve stopped at; a capped solve that reached the boundary is at the radius, and its
        # trial is the region's own point (alpha 1)
        capped, hit_boundary, delta = self.capped, s.cg.hit_boundary, self.delta
        p_len = float(jnp.sqrt(optax.tree.vdot(s.cg.p, s.cg.p)))
        alpha = 1.0 if (capped and hit_boundary) else delta / p_len
        return alpha, p_len

    def _backtrack(self, p: "optax.Updates", alpha: float, slope: float) -> tuple:
        f, trials = self.f, 0
        while True:
            z_try = optax.tree.add_scale(self.z, alpha, p)
            f_try = self._value(z_try)
            trials += 1
            accept = f_try < f + LINE_SEARCH_C1 * alpha * slope
            if accept or trials >= LINE_SEARCH_MAX_TRIALS:
                break
            # `inexact_newton`: EW96 sec. 3.1's safeguarded interpolation along the current step
            alpha *= inb_theta(f, alpha * slope, f_try) if self.inexact else LINE_SEARCH_SHRINK
        return alpha, trials, z_try, f_try, accept

    def _carry_forcing(self, s: _Trial, alpha: float, accept: bool) -> None:
        # the linear model at the step taken, and the term the inexact Newton method carries
        # forward: the step `alpha p` satisfies `|g + alpha H p| <= (1 - alpha (1 - eta)) |g|`
        eta, eta_raw, eta_floor, g_m = s.ew
        model_m = carried = float("nan")
        if accept:
            _gm = optax.tree.add_scale(self.g, alpha, s.hp)
            model_m = math.sqrt(max(_vdot(_gm, self.m_apply(_gm)), 0.0))
            carried = 1.0 - alpha * (1.0 - eta)
            self.ew_prev = (g_m, model_m, carried)
        self.forcing_rows.append((float(self.k), eta, eta_raw, eta_floor, g_m, model_m, carried))

    def _trust_region_trial(self, s: _Trial) -> "FitResult | None":
        z_try = optax.tree.add(self.z, s.cg.p)
        # A trial that outran its time step (`TimeStepRefused`, the caller having shortened the
        # step to the refused walk's record) is walked again at the shorter step, once, the
        # direction and the region kept: the refused attempt stopped at its first violating step
        # (`model.cfl_gate`), so the refusal cost only that partial walk. Once the trial's walk
        # fits, the base is re-walked once at that step (base and trial share it, so ρ compares
        # one objective), and the predicted reduction is recomputed there from the re-walk's
        # gradient and the curvature this CG already formed (``p·Hp``, no product: a
        # trust-region model need be first-order exact, not Hessian exact). The CG is re-solved
        # at the base only if that prediction is not positive.
        #
        # A refusal that finer step does not fix (the trial refused again at the step its own
        # record asked for, a record past the compiled capacity, or a base whose own walk at
        # that step refuses or moves it) is a failed trial: ρ = −inf and the region cut, as for
        # any failed step, the step put back where the base was walked (the first refusal's
        # ``restore``), so the base stands unwalked. Never a series of shorter steps, never a
        # stop.
        f_try, base_new, failed = self._walk_trial(z_try)
        s.z_try, s.f_try, s.stepped = z_try, f_try, int(base_new)
        if s.stepped:
            end = self._at_new_step(s, failed)
            if end is not None or s.resolve:
                return end
        f, predicted = self.f, s.predicted
        rho = (f - f_try) / predicted if predicted > 0.0 else -1.0
        accept = rho > 0.1
        s.row[8], s.row[9] = float(rho), float(accept)
        s.rho, s.accept = rho, accept
        self._ratio_update(rho, s.cg.hit_boundary)
        return None

    def _walk_trial(self, z_try: "jax.Array") -> "tuple[float, bool, bool]":
        objective_epoch = self.o.objective_epoch
        _e0 = None if objective_epoch is None else objective_epoch()
        f_try, first, failed = self._walk_once_more(z_try)
        base_new = False
        if failed is None and first is not None:
            failed, base_new = self._rewalk_base()
        if failed is None:
            return f_try, base_new, False
        f_try = float("inf")
        if not base_new and first is not None and first.restore is not None:
            first.restore()  # the step back where the base was walked: its value stands
        if not base_new and objective_epoch is not None and objective_epoch() != _e0:
            self.f, self.g = self._vg(self.z)  # a caller with no restore: the base, once
            base_new = True
        if self._logs():
            print(
                f"newton-cg iter {self.k}: TIME STEP REFUSED again ({failed}): a FAILED trial "
                f"(rho = -inf), the region cut{'' if base_new else ', the step restored'}",
                flush=True,
            )
        return f_try, base_new, True

    def _walk_once_more(self, z_try: "jax.Array") -> tuple:
        first: "TimeStepRefused | None" = None
        while True:
            try:
                return self._value(z_try), first, None
            except TimeStepRefused as exc:
                if exc.capacity or first is not None:
                    return float("nan"), first, exc
                first = exc
                if self._logs():
                    print(
                        f"newton-cg iter {self.k}: TIME STEP REFUSED ({exc}); delta "
                        f"{self.delta:.3e} kept, the trial walked once at the shorter step",
                        flush=True,
                    )

    def _rewalk_base(self) -> "tuple[TimeStepRefused | None, bool]":
        objective_epoch = self.o.objective_epoch
        _e = None if objective_epoch is None else objective_epoch()
        try:
            f_b, g_b = self._vg(self.z)  # the one re-walk of the base, at the step the trial fits
        except TimeStepRefused as exc:
            return exc, False
        self.f, self.g = f_b, g_b
        if objective_epoch is not None and objective_epoch() != _e:
            # the base's own walk moved the step: the trial's value is at another one
            return TimeStepRefused("the base's own walk moved the step"), True
        return None, True

    def _at_new_step(self, s: _Trial, failed: bool) -> "FitResult | None":
        f = self.f
        self._epoch_moved()
        self.history.append((self.counts["grad"], f))
        self.best, self.best_z, self.stalled, self.improving = f, self.z, 0, [f]
        self.g_pred, self.replay, self.retry, self.rejected_here = None, [], None, []
        self.crossing, self.floor_held = None, False
        if self.o.on_step is not None:
            self.o.on_step(self._loop_state(False))
        if self._reached(self.best):
            return self._result(False, "cost_target")
        p = s.cg.p
        s.gnorm = float(jnp.sqrt(optax.tree.vdot(self.g, self.g)))
        s.predicted = -(_vdot(self.g, p) + 0.5 * _vdot(p, s.hp))
        s.row[5], s.row[7] = s.gnorm, float(s.predicted)
        if not failed and s.predicted <= _PRED_FLOOR * (1.0 + abs(f)):
            # the direction does not reduce the model at the new step: re-solve there
            s.row[8], s.row[9] = float("nan"), 0.0
            if self._logs():
                print(
                    f"newton-cg iter {self.k}: at the shorter step the step predicts "
                    f"{s.predicted:.3e}; the CG re-solved at the base",
                    flush=True,
                )
            self._flush_inner()
            s.resolve = True
        return None

    def _ratio_update(self, rho: float, hit_boundary: bool) -> None:
        delta, radius_floor, max_radius = self.delta, self.radius_floor, self.o.max_radius
        if rho < 0.25:
            if radius_floor is None:
                delta *= 0.25
            else:
                # the region never shrinks below the floor
                self.floor_held = 0.25 * delta <= float(radius_floor)
                delta = max(0.25 * delta, float(radius_floor))
        elif rho > 0.75 and hit_boundary:
            delta = min(2.0 * delta, max_radius)
        self.delta = delta

    def _after_trial(self, s: _Trial) -> None:
        o, cg, line_search = self.o, s.cg, self.line_search
        _mu_line = (
            ""
            if o.radius_floor_noise is None or self.radius_floor is None
            else f"  floor {float(self.radius_floor):.4g}"
        )
        if cg.exit == "hybrid":
            # the length the step was solved at, then the ratio test's update of it
            _solved = cg.subspace
            _mu_line += (
                f"  len {_solved.step.length:.4g} x{_solved.mu_eff:.3g} "
                f"lam {_solved.step.lam:.3g} rank {_solved.step.rank}/{len(_solved.sub.b)}"
            )
            if not line_search:
                self.hyb_len = hybrid_next_length(_solved.step.length, s.rho, o.hybrid_length)
        elif cg.exit == "fallback":
            # Which indefiniteness sent it back to the cap iterate: a non-positive curvature past
            # the cap, or a projected operator `krylov_hybrid_step` refused
            _mu_line += " (curvature)" if cg.n_negative_curvature else " (projection)"
        # after a step change the subspace and the products are the old step's
        _fresh = not s.stepped
        self.retry = (
            cg.subspace.sub
            if (cg.exit == "hybrid" and not s.accept and not line_search and _fresh)
            else None
        )
        if o.resolve_products == "recorded":
            # a rejected CG solve's products serve its re-solve; a hybrid rejection retries in
            # its recorded subspace instead, and any accepted step moves `z`
            rejected = not s.accept and self.retry is None and not line_search and _fresh
            self.replay = s.formed if rejected else []
        if line_search:
            _mu_line += f"  alpha {s.alpha:.4g} trials {s.trials}"
            if self.inexact:
                _mu_line += f"  eta {s.ew[0]:.3g}"
        elif o.resolve_products == "recorded":
            _mu_line += f"  served {self.counts['served']}"
        if self._logs():
            print(
                f"newton-cg iter {self.k}: cost {self.f:.6e} -> {s.f_try:.6e}  rho {s.rho:+.3f}  "
                f"delta {float('nan') if line_search and not self.trpo else self.delta:.3e}  "
                f"|g| {s.gnorm:.3e}  "
                f"hvps {self.counts['hvp']}  "
                f"negcurv {self.counts['neg']}  cg {cg.n_applied} {cg.exit}" + _mu_line,
                flush=True,
            )
        self._predicted_reference(s)

    def _predicted_reference(self, s: _Trial) -> None:
        cg_forcing_ref, accept, g, hp = self.o.cg_forcing_ref, s.accept, self.g, s.hp
        if cg_forcing_ref in ("predicted", "predicted_held"):
            # the model's gradient at the trial point, from the step's own `H p` (no product); a
            # rejected step leaves the point where it was, so there is no new prediction:
            # `predicted` drops the reference there, `predicted_held` keeps the one the accepted
            # step made for this point. Under the line search the point moved by `alpha p`, so the
            # model's gradient there is `g + alpha H p`
            _gp = (
                optax.tree.add_scale(g, s.alpha, hp) if self.line_search else optax.tree.add(g, hp)
            )
            if accept or cg_forcing_ref == "predicted":
                self.g_pred = float(jnp.sqrt(optax.tree.vdot(_gp, _gp))) if accept else None

    def _move(self, s: _Trial) -> "FitResult | None":
        # a rejection at the floor: the region cannot shrink below this solve's radius, or
        # (`_floor_end`) the floor is the path's own end, so no shorter step is priced above the
        # noise, or (`_held_in`) this solve's radius is the floor the last rejection here clamped
        # the region to. The re-solve's own floor then lands a little inside it (the length is
        # linear along a later segment, `noise_length`, and the chord lies above the path), so
        # `_delta_in <= radius_floor` would miss at every re-solve and the region recede toward the
        # σ-length without reaching it, on toward a `patience` stop reported as converged with
        # `cross_at_floor`'s jump test never read
        radius_floor, _delta_in, _floor_end, _held_in = (
            self.radius_floor,
            s.delta_in,
            s.floor_end,
            s.held_in,
        )
        _at_floor = radius_floor is not None and (
            _delta_in <= float(radius_floor) or _floor_end or _held_in
        )
        jump, crossed = self._jump_test(s, _at_floor)
        end = self._take(s, jump, crossed)
        if end is not None:
            return end
        return self._stop_after(s, jump, crossed, _at_floor)

    def _jump_test(self, s: _Trial, _at_floor: bool) -> "tuple[tuple | None, bool]":
        # the rejections at this point, read by the jump test; an accepted step moves the point and
        # empties them (recorded under every rule, so a sidecar carries them)
        discontinuity, k = self.o.discontinuity, self.k
        if self.line_search:
            return None, False
        jump = None
        if s.accept:
            self.rejected_here = []
        else:
            self.rejected_here.append(
                (float(s.row[6]), float(s.f_try - self.f), float(s.predicted))
            )
            # `cross_at_floor`: the test is read on a rejection at the floor only
            if discontinuity != "none" and (discontinuity != "cross_at_floor" or _at_floor):
                jump = _discontinuity_at(self.rejected_here)
        if jump is None:
            return None, False
        self.disc_rows.append((float(k), *(float(v) for v in jump)))
        print(
            f"newton-cg iter {k}: DISCONTINUITY — rise {jump[1]:+.4g} at |p| "
            f"{jump[0]:.4g}, {jump[3]:+.4g} at {jump[2]:.4g} (a C² rise shrinks with "
            "the step); "
            f"jump ~ {jump[4]:+.4g}",
            flush=True,
        )
        # `cross`: the first detection takes the jump; one before that crossing stood ends
        return jump, discontinuity in _CROSSING_RULES and self.crossing is None

    def _take(self, s: _Trial, jump: "tuple | None", crossed: bool) -> "FitResult | None":
        if not (s.accept or crossed):
            self.stalled += 1
            return None
        self.z = s.z_try
        self.floor_held = False  # the point moved: its region is no floor's clamp
        self.f, self.g = self._vg(self.z)
        f = self.f
        self.history.append((self.counts["grad"], f))
        if self._epoch_moved():
            # the accepted point's objective moved (the caller lengthened the step): the stop
            # rules restart at its cost
            self.best, self.best_z, self.stalled, self.improving = f, self.z, 0, [f]
            self.crossing = None
        elif crossed and jump is not None:
            self._cross(jump)
        elif f < self.best - self.o.ftol * abs(self.best):
            self.best, self.best_z, self.stalled = f, self.z, 0
            self.improving.append(f)
            if self.crossing is not None:
                print(
                    f"newton-cg iter {self.k}: the crossing STANDS (cost {f:.6e} below "
                    f"{self.crossing:.6e})",
                    flush=True,
                )
                self.crossing = None
        else:
            self.stalled += 1
        if self._reached(self.best):
            return self._end(False, "cost_target")
        return None

    def _cross(self, jump: tuple) -> None:
        # The crossing: the point moves across the jump and the region restarts there, the best
        # before it kept for the crossing to beat
        radius = self.o.radius
        self.crossing, self.delta, self.stalled = self.best, radius, self.stalled + 1
        self.rejected_here, self.replay, self.retry, self.g_pred, self.hyb_len = (
            [],
            [],
            None,
            None,
            None,
        )
        print(
            f"newton-cg iter {self.k}: CROSSING — the trial at |p| {jump[2]:.4g} is the point "
            f"(cost {self.f:.6e}); the region restarts at {radius:.4g}, and the crossing stands "
            f"if the descent goes below {self.best:.6e}",
            flush=True,
        )

    def _stop_after(
        self, s: _Trial, jump: "tuple | None", crossed: bool, _at_floor: bool
    ) -> "FitResult | None":
        o, accept = self.o, s.accept
        self._flush_inner()
        if o.on_step is not None:
            o.on_step(self._loop_state(accept or crossed))
        if jump is not None and o.discontinuity == "stop":
            return self._result(False, "discontinuity")
        if jump is not None and o.discontinuity in _CROSSING_RULES and not crossed:
            return self._end(False, "discontinuity")
        if not accept and not crossed and _at_floor:  # a crossing restarted the region
            # rejected at the floor: the region cannot shrink, and a re-solve at the same radius
            # re-forms the same step
            return self._end(False, "radius_floor")
        if self.stalled >= o.patience:
            return self._end(True, "patience")
        # The window rule, in the loop: the last `stall_window` improving iterates reduced the best
        # cost by under `stall_rel` relative
        stall_window, improving = o.stall_window, self.improving
        if stall_window > 0 and len(improving) > stall_window:
            j_then, j_now = improving[-1 - stall_window], improving[-1]
            if (j_then - j_now) / max(abs(j_then), 1e-300) < o.stall_rel:
                return self._end(True, "stall_window")
        return None


def served_hvp(compute: Callable, replay: list, formed: list, counts: dict) -> Callable:
    """``v -> H v`` for one inner solve under ``resolve_products="recorded"``.

    The ``i``-th product is the rejected solve's ``i``-th when the recursion asks for the same
    direction (``array_equal``: a moved preconditioner or a moved point fails it), and is formed
    from the first direction that differs on; every pair, served or formed, is appended to
    ``formed`` for the next rejection. ``counts["served"]`` counts what was not formed.

    Args:
        compute: The Hessian's product.
        replay: The rejected solve's directions and products, served in order.
        formed: Every pair, served or formed, appended to.
        counts: The product counts, by kind.

    Returns:
        The product.
    """
    live = [True]

    def apply(v: "optax.Updates") -> "optax.Updates":
        i = len(formed)
        if live[0] and i < len(replay) and np.array_equal(np.asarray(replay[i][0]), np.asarray(v)):
            hv = replay[i][1]
            counts["served"] += 1
        else:
            live[0] = False
            hv = compute(v)
        formed.append((v, hv))
        return hv

    return apply


def to_boundary(
    p: "optax.Updates", d: "optax.Updates", delta: float, quad: "tuple | None" = None
) -> tuple:
    """The Steihaug step to the trust-region boundary.

    ``(p + tau d, tau)`` with ``tau >= 0`` the positive root of ``||p + tau d|| = delta`` in the
    region's norm.

    ``quad`` is that norm's ``(<d,d>, <p,d>, <p,p>)``; omitted, they are the Euclidean ones computed
    here, kept exactly so the Euclidean region stays bitwise.

    Args:
        p: The iterate.
        d: The direction.
        delta: The trust region's radius, or None for an uncapped solve.
        quad: The region norm's ``(<d,d>, <p,d>, <p,p>)``, or None for the Euclidean.

    Returns:
        The step ``p + tau d`` and ``tau``.
    """
    dd, pd, pp = (
        (
            _vdot(d, d),
            _vdot(p, d),
            _vdot(p, p),
        )
        if quad is None
        else quad
    )
    disc = max(pd * pd - dd * (pp - delta * delta), 0.0)
    tau = (-pd + disc**0.5) / dd if dd > 0.0 else 0.0
    return optax.tree.add_scale(p, tau, d), tau


#: Which norm the trust region is measured in. ``euclidean`` is the default; ``m_inverse`` is
#: ``sqrt(p^T M^-1 p)``, the norm Steihaug's monotonicity theorem holds in under preconditioning
#: (preconditioned CG is CG in ``p_hat = M^-1/2 p``, so it is ``||p_hat||_2 = ||p||_{M^-1}`` that
#: increases monotonically, the property that makes "the first crossing is the only crossing" true).
#: No ``M^-1`` operator is needed: ``w = M^-1 d`` obeys its own recurrence (``w <- r + beta w`` from
#: ``w_0 = r_0``), so the norm costs three dot products.
TRUST_REGION_NORMS: tuple[str, ...] = ("euclidean", "m_inverse")


#: Why A Steihaug SOLVE stopped: the four exits have opposite remedies, so "at the cap" is not a
#: reading until it names one: ``max_cg`` wants a preconditioner or a budget, ``boundary`` wants the
#: trust region to adapt, ``forcing`` has nothing left to win, ``negative_curvature`` is the
#: measurement `FitResult.n_neg_curvature` counts.
CG_EXITS: tuple[str, ...] = (
    "forcing",
    "boundary",
    "negative_curvature",
    "max_cg",
    "model",
    # the `hybrid` budget's step: Tikhonov in the recorded subspace, appended so every earlier exit
    # index still names the exit it did
    "hybrid",
    # the `hybrid` budget met indefiniteness past the cap and took the cap iterate (`fixed`'s step,
    # bitwise), and the exit counts it; appended for the same reason
    "fallback",
)

#: Which quantity the inner SOLVE's stopping test reads. ``forcing``: the Eisenstat–Walker test on
#: the Euclidean residual ``‖r‖ <= min(cg_forcing, sqrt‖g‖)·‖g‖``, which is non-monotone on a
#: preconditioned solve and can be unreachable at depth, so there only the cap or the boundary ends
#: a solve. ``model``: the relative-decrease test on the QUADRATIC MODEL ``q(p) = g·p + p·Hp/2``,
#: the one quantity CG reduces monotonically: stop once the last iteration's decrease is at most
#: ``eta`` times the AVERAGE decrease per iteration so far, ``k (q_{k-1} − q_k) <= eta (−q_k)``
#: (Nash & Nocedal 1991, ``eta`` 0.5). The model is FREE (`hp` is ``H p``), so the test costs
#: nothing the trace did not already form.
CG_STOPS: tuple[str, ...] = ("forcing", "model")

#: What a region-bounded SOLVE does at a non-positive curvature. ``boundary``: Steihaug's response
#: to an indefinite operator, the default: walk from the iterate along the offending direction to
#: the region's boundary. ``truncate``: keep the iterate the earlier, positive-curvature products
#: built (at the first iteration there is none, and the boundary step along the preconditioned
#: gradient is kept, as Steihaug's). For an operator positive semidefinite by construction
#: (Gauss–Newton with the prior, ``pushᵀ D push + T``) ``dᵀHd <= 0`` is not curvature but a product
#: the solver returned wrong, as a derivative solve at its refinement cap can, and the boundary walk
#: along it raises `J`.
CG_NEGATIVE_CURVATURES: tuple[str, ...] = ("boundary", "truncate")

#: What the forcing test's tolerance is measured against. ``gradient``: ``|g|``, the gradient found
#: at the step's start, the default. ``predicted``: ``min(|g|, |g_pred|)`` with ``g_pred = g + H p``
#: the previous accepted step's model gradient at this point. After a long step the gradient found
#: can be several times the one the model predicted, and the test, measured against the inflated
#: norm, ends the next solve once CG has removed the jump, after an iteration or two, though the
#: model was still exact. Where the gradient agrees with the prediction the two spellings are the
#: same test. ``predicted_held`` is ``predicted`` with the reference kept across a rejected
#: trust-region step: a rejection leaves the point where it was, so the prediction the accepted step
#: made for it still stands, and the re-solve at the smaller radius runs at the forcing the rejected
#: solve ran at. ``predicted`` drops it there (``g_pred = None``) and the next solve's forcing
#: reverts to ``0.5 |g|``, where one CG iteration can meet it along a stiff direction and the step
#: be that mode's minimiser, too short for a cost MALI's floating-margin demotion makes a lottery at
#: that length. An accepted step sets the reference under both spellings alike, so a loop with no
#: rejection is ``predicted``'s exactly.
CG_FORCING_REFS: tuple[str, ...] = ("gradient", "predicted", "predicted_held")

#: Whether the inner SOLVE re-orthogonalises its residuals. ``none``: the three-term recursion, the
#: default, which on an ill-conditioned misfit loses global orthogonality within a few iterations
#: (the recorded Gram; the tridiagonal's ghosts, a simple top eigenvalue appearing more than once);
#: ``full``: every new residual re-orthogonalised against all previous ones in the ``M`` inner
#: product. Selectable, off until a run decides it.
CG_REORTHS: tuple[str, ...] = ("none", "full")

#: How many iterations the inner SOLVE may spend. ``fixed``: ``max_cg``, the default.
#: ``accelerating``: at ``max_cg`` the solve buys one more decade of ``max_cg // 2`` iterations if
#: the last decade's model decrease exceeds the first decade's: CG has entered its superlinear phase
#: (van der Sluis & van der Vorst 1986: the outlying eigenvalues' Ritz values have converged and the
#: effective condition number collapsed), which is exactly where a cap cuts a solve that is still
#: paying; where CG is decelerating it stops where ``fixed`` stops. A budget, never a stopping rule:
#: it only extends. Selectable and off.
#:
#: ``hybrid``: the solve's ACCURACY and its REGULARIZATION DECOUPLED: at ``max_cg`` the solve
#: continues to the ceiling with its directions recorded, and the step is `krylov_hybrid_step` in
#: that subspace at ``μ`` times the cap iterate's own M⁻¹ length: ``max_cg`` stays the
#: regularization parameter, expressed as a length, and ``μ`` is set by the loop's own ratio test
#: with its own constants. A solve that ends before ``max_cg`` is ``fixed``'s, bitwise.
CG_BUDGETS: tuple[str, ...] = ("fixed", "accelerating", "hybrid")
#: the ``accelerating`` budget's ceiling as a multiple of ``max_cg``: one extension of half the cap.
#: Set by banked ratio tests, not tuned: a step at 1.5x the cap was accepted and one at 2x rejected,
#: so the extension may reach 1.5x and no further
CG_BUDGET_CEILING: float = 1.5

#: the columns of `FitResult.inner`, one row per outer step of `fit_newton_cg` — the
#: inner solve as the unit a lever on it is measured in. ``exit`` indexes `CG_EXITS`.
NEWTON_CG_INNER_COLUMNS: tuple[str, ...] = (
    "k",
    "n_cg",
    "exit",
    "delta",
    "forcing",
    "gnorm",
    "p_norm",
    "predicted",
    "rho",
    "accepted",
    "inner_wall_s",
)

#: the columns of `CGSolve.trace` (and of `FitResult.inner_trace`, which prepends the outer step).
#: ``r_norm`` is the EUCLIDEAN residual the forcing test reads; ``rz`` is ``r^T M r``, the residual
#: in the metric the recursion actually runs in, NaN on the row that ended the solve, where ``M r``
#: is never formed; ``model`` is ``g.p + p.Hp/2``, the quadratic model's value, i.e. minus the
#: predicted reduction. ``p_m_inv`` is ``sqrt(p^T M^-1 p)``, the norm Steihaug's monotonicity holds
#: in, and ``curv`` the direction's own ``d^T H d``, free (the recursion computes it) and the
#: reading that says where the operator runs out of curvature.
CG_TRACE_COLUMNS: tuple[str, ...] = (
    "n_cg",
    "r_norm",
    "rz",
    "model",
    "p_norm",
    "p_m_inv",
    "curv",
)

#: how `fit_newton_cg` forms ``H p`` for the predicted reduction. ``accumulated`` is the sum the CG
#: already formed; ``recomputed`` is the replaced spelling (one more product per outer step), kept
#: selectable.
RATIO_PRODUCTS: tuple[str, ...] = ("accumulated", "recomputed")


class CGSolve(NamedTuple):
    """What :func:`steihaug_cg` returns.

    The first four fields are the tuple it always returned, in order; ``hp`` is ``H p`` accumulated
    from the ``H d_i`` the recursion formed (``p = sum alpha_i d_i``, the boundary step's ``tau d``
    included — ``hd`` exists before the boundary test), ``exit`` names which of `CG_EXITS` ended it,
    and ``trace`` is one row of `CG_TRACE_COLUMNS` for the START (row 0: ``p = 0``, ``r = -g``) and
    one per iteration after — read off quantities the recursion already holds, so it moves nothing,
    and nested: rows ``0..k`` of a long solve ARE the solve at ``max_cg = k`` while no length
    control fires, so one solve prices every budget.
    """

    p: Any
    hit_boundary: bool
    n_applied: int
    n_negative_curvature: int
    hp: Any
    exit: str
    trace: tuple = ()
    #: the ``hybrid`` budget's recorded subspace (`HybridSubspace`) when its step was the subspace
    #: step: what a rejected step is re-solved in at a shorter length with no product; ``None`` for
    #: every other exit
    subspace: Any = None


def steihaug_cg(
    g: "optax.Updates",
    apply_h: "Callable[[Any], optax.Updates]",
    m_apply: "Callable[[jax.Array], jax.Array]",
    *,
    max_cg: int,
    delta: float | None,
    forcing: float,
    norm: str = "euclidean",
    stop: str = "forcing",
    model_eta: float = 0.5,
    basis: "list | None" = None,
    reorth: bool = False,
    budget: str = "fixed",
    directions: "list | None" = None,
    hybrid: "float | None" = None,
    forcing_norm: str = "euclidean",
    negative_curvature: str = "boundary",
    on_row: "Callable[[tuple], None] | None" = None,
) -> CGSolve:
    """``p`` approximately solving ``H p = -g``, by preconditioned CG.

    One loop, two length controls, selected by ``delta``:

    * ``delta`` a float: the **Steihaug** form, the trust region's: on negative curvature, or when
      the iterate would leave the trust region, redirect to the region boundary and stop.
    * ``delta = None``: **bail instead of redirect**, for a line-search globalization's uncapped
      solve, which has no region to redirect to. It returns the iterate it has, which at the first
      iteration is the preconditioned steepest-descent step, so the step degrades to a first-order
      one exactly where the Hessian is indefinite rather than producing an ascent direction.

    ``norm`` is the REGION's norm (`TRUST_REGION_NORMS`): ``euclidean``, the default, or
    ``m_inverse``, ``sqrt(p^T M^-1 p)``, the one Steihaug's monotonicity holds in under
    preconditioning. It changes the boundary test and the boundary step and nothing else; the M^-1
    norm is traced either way, so a solve reports what the other spelling's region would have seen.

    ``negative_curvature`` (`CG_NEGATIVE_CURVATURES`): with a region (``delta`` a float) a
    non-positive curvature after the first iteration either walks to the boundary along the
    offending direction (``boundary``, Steihaug's) or keeps the iterate (``truncate``), for an
    operator PSD by construction, where that curvature is a wrong product.

    ``forcing_norm`` is the norm the ``forcing`` test reads: ``euclidean``, ``|r| <= forcing``, the
    default; ``preconditioned``, ``sqrt(r^T M r) <= forcing``, the residual of the symmetrically
    preconditioned system PCG is CG on, read off the ``rz`` the recursion forms anyway (one ``M``
    apply more on the exit row than the Euclidean test, which exits before it). On a preconditioned
    Newton operator the Euclidean residual can stay above the forcing level until another exit while
    the preconditioned one reaches it.

    ``hybrid`` is the ``hybrid`` budget's M⁻¹ step length: a solve that reaches ``max_cg`` continues
    to `CG_BUDGET_CEILING` x ``max_cg`` with its directions recorded and returns `_hybrid_step` in
    that subspace at that length (``None`` is the cap iterate's own length, the budget's limit; exit
    ``hybrid``, ``subspace`` the `HybridSolve`). Read by no other budget. **Past the cap it meets
    directions the ``fixed`` SOLVE never formed, so an indefinite model can show there**: a
    non-positive curvature past the cap, or a projected operator `krylov_hybrid_step` refuses
    (`IndefiniteSubspace`), returns the cap iterate (the step ``fixed`` takes, bitwise) as exit
    ``fallback``, so the budget is never worse than ``fixed`` on such a step and the count is the
    reading of whether an indefinite subspace solve would have anything to act on. Before the cap
    the two budgets are one loop, a negative-curvature exit included.

    ``directions``, when a list, RECEIVES ``(d_j, H d_j, M^-1 d_j, alpha_j)`` for every direction
    whose product was formed with positive curvature: the Krylov subspace in the form a subspace
    step is solved in (`cg_projection`, `krylov_hybrid_step`). ``H d_j`` is the product the
    recursion already paid for and ``M^-1 d_j`` the recurrence the region's norm already runs, so
    recording costs no product and no ``M`` apply, and moves nothing the recursion computes.

    ``basis``, when a list, RECEIVES ``(r_j, M r_j, r_j^T M r_j)`` for every residual whose
    preconditioned image the recursion formed: the Lanczos basis of the preconditioned operator, up
    to the signs and scale `cg_gram` applies. Appending moves nothing the recursion computes.
    ``reorth`` re-orthogonalises each new residual against that basis in the ``M`` inner product
    (`_m_orthogonalise`); a basis is kept for it when the caller passes none.

    ``on_row`` is handed each trace row as it is appended; ``None`` calls nothing.

    Returns a :class:`CGSolve`:
    ``(p, hit_boundary, n_applications, n_negative_curvature, hp, exit)``.

    **``hp`` IS FREE.** ``p`` is a linear combination of the directions ``d_i`` and every ``H d_i``
    is formed here, so ``H p`` is the same combination of them: one ``axpy`` per iteration on a
    control-sized vector, against a Hessian-vector product (a tangent and an adjoint solve on a
    solver-backed cost) to recompute it.

    Args:
        g: The gradient.
        apply_h: The Hessian's product.
        m_apply: The preconditioner's apply.
        max_cg: The inner solve's iteration cap.
        delta: The trust region's radius, or None for an uncapped solve.
        forcing: The forcing term.
        norm: The trust region's norm: one of ``TRUST_REGION_NORMS``.
        stop: The stopping test: one of ``CG_STOPS``.
        model_eta: The model test's tolerance.
        basis: The recorded basis, appended to, or None.
        reorth: Whether each residual is reorthogonalized against the basis.
        budget: The budget: one of ``CG_BUDGETS``.
        directions: The recorded directions, appended to, or None.
        hybrid: The hybrid step's target length, or None.
        forcing_norm: The forcing test's norm: ``'euclidean'`` or ``'preconditioned'``.
        negative_curvature: What the solve does at non-positive curvature: one of
            ``CG_NEGATIVE_CURVATURES``.
        on_row: The callback with each iteration's row, or None.

    Returns:
        The solve.

    Raises:
        ValueError: If an option is not one of its values.
    """
    _refuse_unknown(
        (
            ("norm", norm, TRUST_REGION_NORMS),
            ("stop", stop, CG_STOPS),
            ("negative_curvature", negative_curvature, CG_NEGATIVE_CURVATURES),
        )
    )
    if forcing_norm not in ("euclidean", "preconditioned"):
        raise ValueError(f"forcing_norm must be euclidean or preconditioned, got {forcing_norm!r}")
    _refuse_unknown((("budget", budget, CG_BUDGETS),))
    if reorth and basis is None:
        basis = []  # the re-orthogonalisation runs against the basis it keeps
    # the `hybrid` budget records its own directions (the caller's list when it passed one)
    # and remembers the cap iterate's M^-1 length once the solve reaches `max_cg`
    hdirs = directions if directions is not None else ([] if budget == "hybrid" else None)
    options = _CgOptions(
        max_cg=max_cg,
        delta=delta,
        forcing=forcing,
        norm=norm,
        stop=stop,
        model_eta=model_eta,
        reorth=reorth,
        budget=budget,
        hybrid=hybrid,
        forcing_norm=forcing_norm,
        negative_curvature=negative_curvature,
        on_row=on_row,
    )
    return _SteihaugCg(g, apply_h, m_apply, options, basis, hdirs).run()


class _CgOptions(NamedTuple):
    """`steihaug_cg`'s options, checked, as its recursion reads them."""

    max_cg: int
    delta: "float | None"
    forcing: float
    norm: str
    stop: str
    model_eta: float
    reorth: bool
    budget: str
    hybrid: "float | None"
    forcing_norm: str
    negative_curvature: str
    on_row: "Callable[[tuple], None] | None"


class _SteihaugCg:
    """One `steihaug_cg` solve: the recursion's vectors, its counts and its trace."""

    def __init__(
        self,
        g: "optax.Updates",
        apply_h: "Callable[[Any], optax.Updates]",
        m_apply: "Callable[[jax.Array], jax.Array]",
        o: _CgOptions,
        basis: "list | None",
        hdirs: "list | None",
    ) -> None:
        """Start the recursion at ``p = 0``.

        Args:
            g: The gradient.
            apply_h: The Hessian's product.
            m_apply: The preconditioner's apply.
            o: The solve's options.
            basis: The recorded Lanczos basis, appended to, or None.
            hdirs: The recorded directions, appended to, or None.
        """
        self.g, self.apply_h, self.m_apply, self.o = g, apply_h, m_apply, o
        self.basis, self.hdirs = basis, hdirs
        self.p = jax.tree.map(jnp.zeros_like, g)
        self.hp = jax.tree.map(jnp.zeros_like, g)
        self.r = jax.tree.map(lambda a: -a, g)  # residual = -g - H p at p = 0
        self.d = m_apply(self.r)
        self.rz = _vdot(self.r, self.d)
        # ``w = M^-1 d`` by recurrence, so the M^-1 norm needs no M^-1 operator: at the
        # start ``d = M r``, hence ``M^-1 d = r``; after ``d <- M r + beta d`` it is
        # ``w <- r + beta w``. `pmp` is ``p^T M^-1 p`` accumulated the same way.
        self.w = self.r
        self.pmp = 0.0
        self.hit_boundary = False
        self.n_applied = 0
        self.n_neg = 0
        self.why = "max_cg"
        self.trace: list = []
        # the iteration limit: `max_cg`, and under the `accelerating` budget one decade more
        # when the solve is accelerating at it (`CG_BUDGETS`); `qs` the model value after each
        # completed iteration (row 0 the start) — read, never recomputed
        self.limit = o.max_cg
        self.decade = max(1, o.max_cg // 2)
        self.ceiling = int(math.floor(CG_BUDGET_CEILING * o.max_cg))
        self.qs = [0.0]
        self.q_prev: "float | None" = None  # the model's value one iteration back, for `model`
        self.cap_length: "float | None" = None
        #: the cap iterate `(p, hp, pmp)` — `fixed`'s step — the fallback returns
        self.cap_step: "tuple | None" = None

    def run(self) -> CGSolve:
        """Run the recursion to its exit.

        Returns:
            The solve.
        """
        # row 0 — the start: `r = -g`, so both residual columns have their own baseline
        r = self.r
        r_norm = float(jnp.sqrt(optax.tree.vdot(r, r)))
        self._note(self.p, self.hp, r_norm, self.rz, self.pmp, float("nan"))
        if self.basis is not None:
            self.basis.append((r, self.d, self.rz))
        while self.n_applied < self.limit:
            out = self._iterate()
            if isinstance(out, CGSolve):
                return out
            if out:
                break
        return self._solution()

    def _note(
        self,
        p: "optax.Updates",
        hp: "optax.Updates",
        r_norm: float,
        rz_now: float,
        pmp_now: float,
        curv_now: float,
    ) -> float:
        # Reads only — `CG_TRACE_COLUMNS`. The model value is free: `hp` is `H p`.
        model = _vdot(self.g, p) + 0.5 * _vdot(p, hp)
        p_norm = float(jnp.sqrt(optax.tree.vdot(p, p)))
        self.trace.append(
            (
                float(self.n_applied),
                float(r_norm),
                float(rz_now),
                model,
                p_norm,
                math.sqrt(max(pmp_now, 0.0)),
                float(curv_now),
            )
        )
        if self.o.on_row is not None:
            self.o.on_row(self.trace[-1])
        return model

    def _fallback(self, cap_step: tuple) -> CGSolve:
        # the cap iterate, and a trace row that describes it
        p, hp, pmp = cap_step
        self._note(p, hp, float("nan"), float("nan"), pmp, float("nan"))
        return CGSolve(p, False, self.n_applied, self.n_neg, hp, "fallback", tuple(self.trace))

    def _iterate(self) -> "CGSolve | bool":
        o, d = self.o, self.d
        hd = self.apply_h(d)
        self.n_applied += 1
        curv = _vdot(d, hd)
        # the region's own three inner products: `m_inverse` reads the recurrence's, `euclidean` the
        # ones `to_boundary` computes itself
        pw = _vdot(self.p, self.w)
        dw = _vdot(d, self.w)
        quad = (dw, pw, self.pmp) if o.norm == "m_inverse" else None
        if curv <= 0.0:
            return self._negative_curvature(hd, curv, (pw, dw), quad)
        alpha = self.rz / curv
        if self.hdirs is not None:
            self.hdirs.append((d, hd, self.w, alpha))
        p_next = optax.tree.add_scale(self.p, alpha, d)
        pmp_next = self.pmp + 2.0 * alpha * pw + alpha * alpha * dw
        delta = o.delta
        if delta is not None and self._outside(delta, p_next, pmp_next):
            self._to_boundary(delta, hd, (pw, dw), quad)
            self.why = "boundary"
            self._note(self.p, self.hp, float("nan"), float("nan"), self.pmp, curv)
            return True
        self.p = p_next
        self.pmp = pmp_next
        self.hp = optax.tree.add_scale(self.hp, alpha, hd)
        self.r = optax.tree.add_scale(self.r, -alpha, hd)
        if o.reorth and self.basis is not None:
            self.r = _m_orthogonalise(self.r, self.basis)
        return self._residual_tests(curv)

    def _negative_curvature(
        self, hd: "optax.Updates", curv: float, pw_dw: "tuple[float, float]", quad: "tuple | None"
    ) -> "CGSolve | bool":
        delta, negative_curvature, n_applied = (
            self.o.delta,
            self.o.negative_curvature,
            self.n_applied,
        )
        self.n_neg += 1
        self.why = "negative_curvature"
        if self.cap_step is not None:
            return self._fallback(self.cap_step)
        if delta is None:
            if n_applied == 1:
                self.p, self.hp = self.d, hd  # the preconditioned steepest-descent step
                self.pmp = pw_dw[1]
        elif negative_curvature == "truncate" and n_applied > 1:
            # the iterate the earlier, positive-curvature products built stands; the offending
            # direction is a product the solver returned wrong, not a direction
            pass
        else:
            self._to_boundary(delta, hd, pw_dw, quad)
        self._note(self.p, self.hp, float("nan"), float("nan"), self.pmp, curv)
        return True

    def _outside(self, delta: float, p_next: "optax.Updates", pmp_next: float) -> bool:
        if self.o.norm == "m_inverse":
            return math.sqrt(max(pmp_next, 0.0)) >= delta
        return float(jnp.sqrt(optax.tree.vdot(p_next, p_next))) >= delta

    def _to_boundary(
        self, delta: float, hd: "optax.Updates", pw_dw: "tuple[float, float]", quad: "tuple | None"
    ) -> None:
        # One `tau`, applied to both accumulations — and kept, because the M^-1 norm of the
        # boundary step is read from it in the euclidean spelling
        pw, dw = pw_dw
        p_b, tau = to_boundary(self.p, self.d, delta, quad)
        self.p, self.hp = p_b, optax.tree.add_scale(self.hp, tau, hd)
        self.hit_boundary = True
        self.pmp = self.pmp + 2.0 * tau * pw + tau * tau * dw

    def _residual_tests(self, curv: float) -> bool:
        o, r = self.o, self.r
        r_norm = float(jnp.sqrt(optax.tree.vdot(r, r)))
        if o.stop == "forcing" and o.forcing_norm == "euclidean" and r_norm <= o.forcing:
            self.why = "forcing"
            self._note(self.p, self.hp, r_norm, float("nan"), self.pmp, curv)
            return True
        y = self.m_apply(r)
        rz_next = _vdot(r, y)
        if (
            o.stop == "forcing"
            and o.forcing_norm == "preconditioned"
            and math.sqrt(max(rz_next, 0.0)) <= o.forcing
        ):
            self.why = "forcing"
            self._note(self.p, self.hp, r_norm, rz_next, self.pmp, curv)
            return True
        if self.basis is not None:
            self.basis.append((r, y, rz_next))
        q = self._note(self.p, self.hp, r_norm, rz_next, self.pmp, curv)
        # The model test: the last decrease against the average decrease per iteration, both of a
        # quantity CG makes monotone, never before a second iteration has given it a decrease to
        # compare
        q_prev = self.q_prev
        if (
            o.stop == "model"
            and q_prev is not None
            and self.n_applied * (q_prev - q) <= o.model_eta * (-q)
        ):
            self.why = "model"
            return True
        self.q_prev = q
        self._budget(q)
        beta = rz_next / self.rz
        self.d = optax.tree.add_scale(y, beta, self.d)
        self.w = optax.tree.add_scale(r, beta, self.w)
        self.rz = rz_next
        return False

    def _budget(self, q: float) -> None:
        o, n_applied = self.o, self.n_applied
        if o.budget == "accelerating":
            qs, decade = self.qs, self.decade
            qs.append(q)
            if n_applied == self.limit and self.limit + decade <= self.ceiling:
                if len(qs) > 2 * decade and (qs[-1 - decade] - qs[-1]) > (qs[0] - qs[decade]):
                    self.limit += decade
        if o.budget == "hybrid" and n_applied == o.max_cg and self.cap_length is None:
            self.cap_length = math.sqrt(max(self.pmp, 0.0))
            self.cap_step = (self.p, self.hp, self.pmp)
            self.limit = self.ceiling

    def _solution(self) -> CGSolve:
        o, trace = self.o, tuple(self.trace)
        cap_length, cap_step, hdirs = self.cap_length, self.cap_step, self.hdirs
        # the cap step and the directions are kept together, under the `hybrid` budget only
        if (
            cap_length is None
            or cap_step is None
            or hdirs is None
            or self.why == "negative_curvature"
        ):
            return CGSolve(
                self.p, self.hit_boundary, self.n_applied, self.n_neg, self.hp, self.why, trace
            )
        # The subspace step: past the cap, the step is Tikhonov in every direction the solve formed,
        # at the loop's target M^-1 length (None: the cap iterate's own)
        sub = _hybrid_subspace(hdirs, self.g, cap_length)
        try:
            p_h, hp_h, bound, solved = _hybrid_step(sub, o.hybrid, delta=o.delta, norm=o.norm)
        except IndefiniteSubspace:
            return self._fallback(cap_step)
        return CGSolve(p_h, bound, self.n_applied, self.n_neg, hp_h, "hybrid", trace, solved)


def _m_orthogonalise(r: "optax.Updates", basis: list) -> "optax.Updates":
    """Remove a vector's components along the stored residuals in the M inner product.

    ``r`` with its components along the stored residuals removed IN THE ``M`` inner
    product, ``<a, b>_M = a^T M b`` — the one preconditioned CG's residuals are
    orthogonal in: ``r <- r - sum_j (r . y_j / rz_j) r_j`` with ``y_j = M r_j`` already
    formed by the recursion. Two modified Gram–Schmidt sweeps ("twice is enough",
    Parlett); host dot products and axpys only.

    Args:
        r: The vector.
        basis: The recorded CG basis.

    Returns:
        The vector, orthogonalized.
    """
    for _ in range(2):
        for r_j, y_j, rz_j in basis:
            r = optax.tree.add_scale(r, -_vdot(r, y_j) / rz_j, r_j)
    return r


def cg_basis_arrays(basis: list) -> tuple:
    """A recorded CG basis as numpy rows.

    ``(R, Y, rz)`` with ``R[j]`` the flattened residual ``r_j``, ``Y[j] = M r_j`` flattened and
    ``rz[j] = r_j^T M r_j``.

    Args:
        basis: The recorded CG basis.

    Returns:
        The basis as rows.
    """
    r = np.stack([np.asarray(b[0], dtype=np.float64).reshape(-1) for b in basis])
    y = np.stack([np.asarray(b[1], dtype=np.float64).reshape(-1) for b in basis])
    return r, y, np.asarray([float(b[2]) for b in basis], dtype=np.float64)


def cg_gram(basis: list) -> np.ndarray:
    """The loss of orthogonality, measured.

    The Gram matrix of a recorded CG basis in the metric the recursion runs in,
    ``G_ij = <r_i, M r_j> / (||r_i||_M ||r_j||_M) = r_i . y_j / sqrt(rz_i rz_j)``. Preconditioned
    CG's residuals are M-orthogonal in exact arithmetic, so ``G`` is the identity there and its
    off-diagonal is the loss. Host dot products only; no product, no solve.

    Args:
        basis: The recorded CG basis.

    Returns:
        The Gram matrix.
    """
    r, y, rz = cg_basis_arrays(basis)
    s = 1.0 / np.sqrt(rz)
    return (r @ y.T) * np.outer(s, s)


#: a Ritz pair enters a recycled set only when its residual bound is below this share of
#: its value — an unconverged pair deflates a direction that is not an eigenvector
CG_RITZ_REL_RESIDUAL: float = 1.0e-2
#: two Ritz values closer than this (relative) are one eigenvalue and its ghost
CG_RITZ_GHOST_REL: float = 1.0e-3


def cg_lanczos(trace_curv: "ArrayLike", rz_basis: "ArrayLike") -> tuple:
    """``(alpha, beta, m)`` of a recorded CG solve.

    From its trace's ``curv`` column (row 0 the start, row ``j+1`` the curvature of iteration
    ``j``'s direction) and its basis's ``rz``, the ``m`` Lanczos steps both carry. ``beta_{m-1}`` —
    the Ritz residual bound's factor — needs ``rz_m``, present when the solve formed ``M r_m`` (a
    cap exit) and NaN otherwise (a boundary or forcing exit).

    Args:
        trace_curv: The solve's curvatures.
        rz_basis: The solve's residual inner products.

    Returns:
        The Lanczos ``alpha``, ``beta`` and size.
    """
    curv = np.asarray(trace_curv, float)
    rz = np.asarray(rz_basis, float)
    m = 0
    while m + 1 < len(curv) and np.isfinite(curv[m + 1]) and m < len(rz):
        m += 1
    alpha = rz[:m] / curv[1 : m + 1]
    beta = np.asarray([rz[j + 1] / rz[j] if j + 1 < len(rz) else np.nan for j in range(m)])
    return alpha, beta, m


def cg_ritz_pairs(
    r: "np.ndarray",
    y: "np.ndarray",
    rz: "np.ndarray",
    alpha: "np.ndarray",
    beta: "np.ndarray",
    m: int,
    *,
    max_pairs: int,
    rel_residual: float = CG_RITZ_REL_RESIDUAL,
    ghost_rel: float = CG_RITZ_GHOST_REL,
) -> tuple:
    """The Ritz pairs of a recorded CG SOLVE, no product.

    ``(theta, U, report)``, ``theta`` descending, ``U`` (n x k) the pairs' ``M``-images, orthonormal
    in the ``M^-1`` metric of the preconditioner the solve ran with; ``report`` one dict per Ritz
    value for the record. The Lanczos tridiagonal from ``(alpha, beta)``, the vectors
    ``u_i = sum_j S[j,i] (-1)^j y_j / sqrt(rz_j)`` normalised through the recorded Gram, never by
    assuming ``||s|| = 1``: a CG that has lost orthogonality has ghost copies, and a ghost taken as
    a second direction makes the preconditioner indefinite. One pair per ``theta`` cluster
    (``ghost_rel``), converged ones only (``rel_residual``), then a small Rayleigh–Ritz in the
    orthonormalised span.

    Args:
        r: The residuals as rows.
        y: The preconditioned residuals as rows.
        rz: The residual inner products.
        alpha: The Lanczos diagonal.
        beta: The Lanczos off-diagonal.
        m: The solve's size.
        max_pairs: The most pairs returned.
        rel_residual: The relative residual a pair is kept below.
        ghost_rel: The relative gap a repeated pair counts as a ghost within.

    Returns:
        The Ritz values, descending, their vectors and a report per value.
    """
    th, s = np.linalg.eigh(_lanczos_tridiagonal(alpha, beta, m))
    b_m = np.sqrt(beta[m - 1]) / alpha[m - 1] if np.isfinite(beta[m - 1]) else np.nan
    res = b_m * np.abs(s[m - 1, :])
    sign = (-1.0) ** np.arange(m)
    scale = 1.0 / np.sqrt(rz[:m])
    gram = (r[:m] @ y[:m].T) * np.outer(scale, scale)
    gram = 0.5 * (gram + gram.T)
    report, kept = _ritz_kept(th, sign, s, res, gram, max_pairs, (rel_residual, ghost_rel))
    if not kept:
        return np.zeros(0), np.zeros((r.shape[1], 0)), report
    th2, coef = _rayleigh_ritz(th, sign[:, None] * s[:, kept], kept, scale[:m, None], gram)
    return th2, y[:m].T @ coef, report


def _lanczos_tridiagonal(alpha: "np.ndarray", beta: "np.ndarray", m: int) -> "np.ndarray":
    """The Lanczos tridiagonal of a CG solve from its step lengths and residual ratios.

    Args:
        alpha: The solve's step lengths.
        beta: Its residual ratios.
        m: The solve's size.

    Returns:
        The ``m x m`` tridiagonal.
    """
    t = np.zeros((m, m))
    for j in range(m):
        t[j, j] = 1.0 / alpha[j] + (beta[j - 1] / alpha[j - 1] if j > 0 else 0.0)
        if j + 1 < m:
            t[j, j + 1] = t[j + 1, j] = np.sqrt(beta[j]) / alpha[j]
    return t


def _ritz_kept(
    th: "np.ndarray",
    sign: "np.ndarray",
    s: "np.ndarray",
    res: "np.ndarray",
    gram: "np.ndarray",
    max_pairs: int,
    rel_residual_ghost: "tuple[float, float]",
) -> "tuple[list, list]":
    """The Ritz values kept: converged, one per cluster, at most ``max_pairs``, descending.

    Args:
        th: The tridiagonal's eigenvalues.
        sign: The Lanczos vectors' alternating signs.
        s: The tridiagonal's eigenvectors, as columns.
        res: Each pair's residual bound.
        gram: The normalised residuals' Gram matrix.
        max_pairs: The most pairs kept.
        rel_residual_ghost: The relative residual a pair is kept below, and the relative gap a
            repeated pair counts as a ghost within.

    Returns:
        A report per value, and the indices of the values kept.
    """
    rel_residual, ghost_rel = rel_residual_ghost
    report: list = []
    kept: list = []
    for i in np.argsort(th)[::-1]:
        c = sign * s[:, i]
        nrm2 = float(c @ gram @ c)
        ghost = any(abs(th[i] - th[k]) <= ghost_rel * th[k] for k in kept)
        ok = bool(np.isfinite(res[i]) and res[i] <= rel_residual * th[i] and nrm2 > 0.0)
        report.append(
            dict(
                theta=float(th[i]),
                rel_residual=float(res[i] / th[i]),
                norm2=nrm2,
                ghost=ghost,
                kept=bool(ok and not ghost and len(kept) < max_pairs),
            )
        )
        if report[-1]["kept"]:
            kept.append(i)
    return report, kept


def _rayleigh_ritz(
    th: "np.ndarray", cm: "np.ndarray", kept: list, scale: "np.ndarray", gram: "np.ndarray"
) -> "tuple[np.ndarray, np.ndarray]":
    """The small Rayleigh–Ritz in the orthonormalised span of the kept Ritz vectors.

    Args:
        th: The tridiagonal's eigenvalues.
        cm: The kept vectors' coefficients on the ``M``-normalised basis, as columns.
        kept: The kept values' indices.
        scale: Each residual's normalisation, as a column.
        gram: The normalised residuals' Gram matrix.

    Returns:
        The refined values, descending, and their coefficients on the preconditioned residuals.
    """
    c = cm * scale  # coefficients on y_j
    gram_sel = cm.T @ gram @ cm
    lower = np.linalg.cholesky(gram_sel)
    # the small Rayleigh–Ritz in the orthonormalised basis: A_hat y_i ~ theta_i y_i
    theta = th[kept]
    ctheta = gram_sel * theta[None, :]
    li = np.linalg.inv(lower)
    b = li @ (0.5 * (ctheta + ctheta.T)) @ li.T
    th2, w = np.linalg.eigh(0.5 * (b + b.T))
    order = np.argsort(th2)[::-1]
    return th2[order], c @ li.T @ w[:, order]


def cg_projection(directions: list, g: "optax.Updates") -> tuple:
    """The Krylov subspace a recorded SOLVE built, projected.

    ``(A, S, b, D, HD)`` with ``D`` the ``(k, n)`` rows ``d_j`` a `steihaug_cg` ``directions`` list
    received, ``HD`` their products, ``A = D H Dᵀ``, ``S = D M^-1 Dᵀ`` and ``b = D g``, so a step
    ``c @ D`` has ``H p = c @ HD`` exactly, no product. Formed from the RECORDED vectors (``H d_j``
    and ``M^-1 d_j`` as the recursion held them) and never from the tridiagonal: where CG has lost
    global orthogonality the Lanczos coordinates are not an ``M^-1``-orthonormal frame and a length
    or a model read in them is wrong, while these three are exact for any combination of the
    directions. Host dot products only; no product, no solve.

    Args:
        directions: The recorded CG directions.
        g: The gradient.

    Returns:
        The projected Hessian ``A``, metric ``S`` and gradient ``b``, the directions ``D`` and their
        products ``HD``.
    """
    d = np.stack([np.asarray(x[0], dtype=np.float64).reshape(-1) for x in directions])
    hd = np.stack([np.asarray(x[1], dtype=np.float64).reshape(-1) for x in directions])
    w = np.stack([np.asarray(x[2], dtype=np.float64).reshape(-1) for x in directions])
    gg = np.asarray(g, dtype=np.float64).reshape(-1)
    a = d @ hd.T
    s = d @ w.T
    return 0.5 * (a + a.T), 0.5 * (s + s.T), d @ gg, d, hd


#: the relative eigenvalue floor below which a direction of the projected ``M^-1`` Gram is
#: numerically dependent on the others — a linear-algebra tolerance (a lost-orthogonality
#: ghost is a direction the recursion re-found), not a model parameter
KRYLOV_RANK_RCOND: float = 1.0e-10


class SubspaceStep(NamedTuple):
    """The hybrid Krylov step's coefficients and Tikhonov parameter.

    What :func:`krylov_hybrid_step` returns: ``c`` the coefficients on the directions
    (``p = Σ c_j d_j``), ``lam`` the Tikhonov parameter in the ``M^-1`` metric (0 is the
    unregularized Galerkin step in the subspace), the step's ``model`` value ``g.p +
    p.Hp/2`` and ``M^-1`` ``length``, and ``rank`` the numerical rank of the directions.
    """

    c: np.ndarray
    lam: float
    model: float
    length: float
    rank: int


class IndefiniteSubspace(ValueError):
    """`krylov_hybrid_step`'s refusal (the projected curvature is not positive) as its own type.

    A `ValueError`, so every row that pinned the refusal still reads it; its own class so the
    ``hybrid`` budget catches exactly this and falls back to the cap iterate, never a typo's
    `ValueError`.
    """


def krylov_hybrid_step(
    a: "ArrayLike", s: "ArrayLike", b: "ArrayLike", *, length: "float | None" = None
) -> SubspaceStep:
    """Hybrid regularization inside the Krylov subspace.

    Hybrid regularization inside the Krylov subspace (Kilmer & O'Leary 2001; Chung, Nagy & O'Leary
    2008): the step ``p = D c`` that minimises the Gauss–Newton model over the recorded subspace
    with a Tikhonov term in the prior's metric, ``c(λ) = argmin b.c + c.A c/2 + λ c.S c/2``, its
    parameter chosen so the step's ``M^-1`` length is ``length`` (``None``: ``λ = 0``, the Galerkin
    step; a Galerkin step already shorter than ``length`` is returned as it is: the term only ever
    shortens).

    **Why: it decouples the SOLVE's accuracy from its regularization.** A truncated CG uses one
    number for both (the iteration count), so every lever that solves more accurately also steps
    further. Here the subspace is how far the solve ran and the length is how far the step goes;
    with the length taken from the cap's own iterate this is more iterations without a longer step,
    and because that iterate lies in the larger subspace at that length, the model decrease can only
    equal or exceed it. In the language of trust regions it is the Lanczos subproblem solve (Gould,
    Lucidi, Roma & Toint 1999) with the radius set by the cap rather than by a ratio test.

    Solved in an ``S``-orthonormal frame of the directions' numerically independent span
    (`KRYLOV_RANK_RCOND` drops the lost-orthogonality ghosts), where the length is ``‖ŷ(λ)‖₂`` and
    monotone in ``λ``: bisection on ``[0, ‖b̂‖/length]``. Refuses a projected curvature that is not
    positive: a Gauss–Newton operator has none, and a step on an indefinite model is not what this
    solves.

    Args:
        a: The projected Hessian ``A``.
        s: The projected metric ``S``.
        b: The projected gradient ``b``.
        length: The step's target length, or None for the unregularized step.

    Returns:
        The step.

    Raises:
        IndefiniteSubspace: If the projected curvature is not positive.
    """
    a = np.asarray(a, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    basis, keep = _s_orthonormal_frame(s)
    ahat = basis.T @ a @ basis
    theta, u = np.linalg.eigh(0.5 * (ahat + ahat.T))
    if theta.min() <= 0.0:
        raise IndefiniteSubspace(
            f"krylov_hybrid_step: the projected curvature is not positive (min {theta.min():.3e})"
        )
    beta = u.T @ (basis.T @ b)
    lam = _tikhonov_parameter(beta, theta, length)
    c = basis @ (u @ (-beta / (theta + lam)))
    return SubspaceStep(
        c=c,
        lam=float(lam),
        model=float(b @ c + 0.5 * c @ a @ c),
        length=float(np.sqrt(max(float(c @ s @ c), 0.0))),
        rank=int(keep.sum()),
    )


def _s_orthonormal_frame(s: "np.ndarray") -> "tuple[np.ndarray, np.ndarray]":
    """An ``S``-orthonormal frame of the directions' numerically independent span.

    Args:
        s: The projected metric ``S``.

    Returns:
        The frame's columns on the directions, and which of ``S``'s scaled eigenvectors it keeps.
    """
    # each direction at unit M^-1 length first, so the rank test reads dependence (the directions'
    # own lengths span decades) and not scale
    unit = 1.0 / np.sqrt(np.diag(s))
    lam_s, q = np.linalg.eigh(s * np.outer(unit, unit))
    keep = lam_s > KRYLOV_RANK_RCOND * max(float(lam_s.max()), 0.0)
    # c = basis @ yhat and c.S c = |yhat|^2
    return unit[:, None] * (q[:, keep] / np.sqrt(lam_s[keep])[None, :]), keep


def _tikhonov_parameter(beta: "np.ndarray", theta: "np.ndarray", length: "float | None") -> float:
    """The Tikhonov parameter that brings the subspace step to its length, by bisection.

    Args:
        beta: The projected gradient in the frame's eigenbasis.
        theta: The projected curvature's eigenvalues, positive.
        length: The step's target length, or None for the unregularized step.

    Returns:
        The parameter: 0 without a length, or where the unregularized step is already no longer.
    """

    def _norm(lam: float) -> float:
        return float(np.sqrt(np.sum((beta / (theta + lam)) ** 2)))

    if length is None or not _norm(0.0) > length:
        return 0.0
    lo, hi = 0.0, float(np.linalg.norm(beta)) / float(length)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _norm(mid) > length:
            lo = mid
        else:
            hi = mid
    return hi


class HybridSubspace(NamedTuple):
    """The ``hybrid`` budget's recorded subspace.

    The projection (`cg_projection`) plus the Euclidean Gram ``e = D Dᵀ`` the loop's region is
    checked in, the cap iterate's M⁻¹ length ``l0`` the step's length is a multiple of, and the
    control's ``shape``. Everything a step at another length needs, so a rejected hybrid step is
    re-solved here at a shorter one with no product.
    """

    a: np.ndarray
    s: np.ndarray
    e: np.ndarray
    b: np.ndarray
    d: np.ndarray
    hd: np.ndarray
    l0: float
    shape: tuple


class HybridSolve(NamedTuple):
    """`CGSolve.subspace` for a ``hybrid`` step.

    The subspace, the step solved in it, and ``mu_eff`` — the step's achieved M⁻¹ length over the
    cap iterate's (below the target when the loop's own region bound it or the Galerkin step was
    already shorter).
    """

    sub: HybridSubspace
    step: SubspaceStep
    mu_eff: float


#: How the ``hybrid`` budget's step length follows the ratio test:
#: ``(rho at least, factor on the ACHIEVED M⁻¹ length)``, first match. Textbook thresholds (Conn,
#: Gould & Toint's very-successful 0.9 and Nocedal & Wright's 0.75 / 0.25) and a halving in the
#: moderate band, where the standard rule keeps the radius: the actual decrease peaks at rho 0.9-1.0
#: and falls well below it by rho 0.5 at the same subspace, so a length kept at rho 0.5 is a length
#: the step should not have. The first hybrid step takes the cap iterate's own length; the target is
#: absolute because the valid length is nearly fixed in the prior's metric while the cap iterate's
#: varies widely.
HYBRID_LENGTH_UPDATE: tuple = ((0.9, 2.0), (0.75, 1.0), (0.25, 0.5), (-math.inf, 0.25))

#: Where the continuous rule's growth ramp ends: ``rho = 1``, the ratio at which the model predicted
#: the decrease exactly: the one point above the very-successful threshold that the ratio's own
#: definition fixes, so the full growth factor is reached only by a step the model got right. Not a
#: tuned value: the four-tier table's other band ends are its own thresholds, and this is the band
#: end the table does not state.
HYBRID_LENGTH_EXACT: float = 1.0

#: How the ``hybrid`` length follows the ratio test, as a spelling: each a ramp fraction per jump of
#: `HYBRID_LENGTH_UPDATE`, ascending (0.25, 0.75, 0.9): a jump at threshold ``t`` with fraction
#: ``w`` rises linearly over ``[t, t + w (t_next - t)]``, ``t_next`` the next threshold
#: (`HYBRID_LENGTH_EXACT` for the last). ``tiers`` is the table, bitwise (every ramp 0).
#: ``continuous`` ramps every jump across its whole band, the table's lower envelope: piecewise
#: linear through (0.25, 0.25) (0.75, 0.5) (0.9, 1.0) (1.0, 2.0), never above the table, equal to it
#: on both flat ends. ``growth`` ramps only the jump that grows the length.
#:
#: Why: at a threshold the table turns a ~1e-9 product difference into a factor of two (a first
#: hybrid step just above 0.9 is doubled, one just below kept, and the doubled target can overshoot
#: the valid length into a rejected step). Continuity makes the next length move by O(delta rho).
#: The ramps START at their thresholds rather than straddling them: a ramp centred on 0.9 already
#: gives ~1.5x just above it, past where a Euclidean region bound fixes the step, which gives the
#: same rejected step.
HYBRID_LENGTH_RULES: dict[str, tuple[float, float, float]] = {
    "tiers": (0.0, 0.0, 0.0),
    "continuous": (1.0, 1.0, 1.0),
    "growth": (0.0, 0.0, 1.0),
}


def hybrid_length_factor(rho: float, ramp: "tuple[float, float, float]") -> float:
    """The hybrid step's length factor, its jumps ramped.

    `HYBRID_LENGTH_UPDATE`'s factor at ``rho`` with each of its three jumps ramped by its
    fraction in ``ramp`` (`HYBRID_LENGTH_RULES`). A fraction of 0 is the table's own jump — ``rho
    >= t`` — so ``(0, 0, 0)`` is the table exactly (the sum of its jumps is exact in binary);
    as every fraction goes to 0 the factor goes to the table's at every ``rho`` off the three
    thresholds, where the table's ``>=`` and the ramp's start disagree on a set of measure zero.

    Args:
        rho: The ratio of actual to predicted reduction.
        ramp: The fraction each of the table's three jumps is ramped by.

    Returns:
        The factor.
    """
    ups = sorted((t, f) for t, f in HYBRID_LENGTH_UPDATE if t > -math.inf)
    ends = [t for t, _f in ups[1:]] + [HYBRID_LENGTH_EXACT]
    out = HYBRID_LENGTH_UPDATE[-1][1]
    lower = out
    for (t, f), t_end, w in zip(ups, ends, ramp):
        if w == 0.0:
            s = 1.0 if rho >= t else 0.0
        else:
            s = min(max((rho - t) / (w * (t_end - t)), 0.0), 1.0)
        out += (f - lower) * s
        lower = f
    return out


def hybrid_next_length(achieved: float, rho: float, rule: str = "tiers") -> float:
    """The next ``hybrid`` target.

    ``achieved`` x the factor ``rule`` (`HYBRID_LENGTH_RULES`) gives at ``rho``. ``tiers`` is the
    first `HYBRID_LENGTH_UPDATE` factor whose threshold ``rho`` meets, the default, read off the
    table itself so it stays bitwise.

    Args:
        achieved: The step's achieved length.
        rho: The ratio of actual to predicted reduction.
        rule: The rule: one of ``HYBRID_LENGTH_RULES``.

    Returns:
        The next length.

    Raises:
        ValueError: If ``rule`` is not one of ``HYBRID_LENGTH_RULES``.
    """
    if rule not in HYBRID_LENGTH_RULES:
        raise ValueError(f"hybrid_length must be one of {tuple(HYBRID_LENGTH_RULES)}, got {rule!r}")
    if rule == "tiers":
        return float(achieved) * next(f for t, f in HYBRID_LENGTH_UPDATE if rho >= t)
    return float(achieved) * hybrid_length_factor(rho, HYBRID_LENGTH_RULES[rule])


def _hybrid_subspace(directions: list, g: "optax.Updates", l0: float) -> HybridSubspace:
    """The hybrid subspace of a recorded solve's directions at a gradient.

    The `HybridSubspace` of a recorded solve's ``directions`` at gradient ``g``, the cap
    iterate's M⁻¹ length ``l0``. The control must be one array (the production control is
    ``(2, nCells)``); a pytree control is refused rather than flattened silently.

    Args:
        directions: The recorded CG directions.
        g: The gradient.
        l0: The subspace's initial length.

    Returns:
        The subspace.

    Raises:
        ValueError: If the control is a pytree, not an array.
    """
    if len(jax.tree.leaves(g)) != 1:
        raise ValueError("the hybrid budget needs an array-valued control, not a pytree")
    a, s, b, d, hd = cg_projection(directions, g)
    e = d @ d.T
    shape = tuple(np.shape(cast("jax.Array", g)))
    return HybridSubspace(a, s, 0.5 * (e + e.T), b, d, hd, float(l0), shape)


def _hybrid_step(
    sub: HybridSubspace,
    length: "float | None",
    *,
    delta: float | None = None,
    norm: str = "euclidean",
) -> tuple:
    """The hybrid step in the subspace at a length, shortened to the region.

    ``(p, hp, bound, solve)`` — the hybrid step in ``sub`` at M⁻¹ ``length`` (``None``: the
    cap iterate's own, ``sub.l0``), shortened to the loop's region ``delta`` in ``norm`` when
    it would leave it (``bound`` True; the M⁻¹ region's length is met exactly, the Euclidean
    one by bisection on the target — both lengths fall with it), ``hp = H p`` from the
    recorded products, and the `HybridSolve` that says what was solved.

    Args:
        sub: The subspace.
        length: The step's target length, or None for the unregularized step.
        delta: The trust region's radius, or None for an uncapped solve.
        norm: The trust region's norm: one of ``TRUST_REGION_NORMS``.

    Returns:
        The step, its Hessian product, whether it was shortened to the region, and the solve.
    """
    target = sub.l0 if length is None else float(length)
    bound = False
    if delta is not None and norm == "m_inverse" and target > delta:
        target, bound = float(delta), True
    st = krylov_hybrid_step(sub.a, sub.s, sub.b, length=target)

    def _e(step: "SubspaceStep") -> float:
        return float(np.sqrt(max(float(step.c @ sub.e @ step.c), 0.0)))

    if delta is not None and norm == "euclidean" and _e(st) > delta:
        lo, hi = 0.0, target
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _e(krylov_hybrid_step(sub.a, sub.s, sub.b, length=mid)) > delta:
                hi = mid
            else:
                lo = mid
        target, bound = lo, True
        st = krylov_hybrid_step(sub.a, sub.s, sub.b, length=target)
    p = jnp.asarray((st.c @ sub.d).reshape(sub.shape))
    hp = jnp.asarray((st.c @ sub.hd).reshape(sub.shape))
    # the achieved length, not the target: a Galerkin step shorter than the target is what the
    # ratio test scores, so the loop's next target starts from it (a target grown while the
    # constraint was inactive would take several rejections to come back)
    return p, hp, bound, HybridSolve(sub, st, st.length / sub.l0 if sub.l0 > 0.0 else 0.0)


def resume_state_path(ckpt: str) -> str:
    """The trust-region state beside a checkpoint: ``<ckpt>.state.json``.

    Args:
        ckpt: The checkpoint's path.

    Returns:
        The path.
    """
    return ckpt + ".state.json"


def save_loop_state(state: dict, *, dtc_holder: list, tr_state: list, ckpt: str, rank: int) -> None:
    """Save the trust-region loop's state beside the checkpoint.

    `fit_newton_cg`'s `on_step`: the loop's state beside the checkpoint, every outer
    iteration, so a leg killed at any point resumes from its last step.

    Args:
        state: The loop's state.
        dtc_holder: The one-cell box holding the step policy, or None in it.
        tr_state: The one-cell box the state is written to.
        ckpt: The checkpoint's path.
        rank: This process's MPI rank.
    """
    if dtc_holder[0] is not None:
        # the fixed-dt optimizer's step travels with the loop's state
        state = {**state, **dtc_holder[0].state()}
    tr_state[0] = dict(state)
    if rank == 0:
        tmp = resume_state_path(ckpt) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(state, fh)
        os.replace(tmp, resume_state_path(ckpt))


#: the per-rung fields the bank and the checkpoint carry for every rung crossed
WAYPOINT_FIELDS = (
    "z",
    "uv",
    "J",
    "evaluation",
    "seconds",
    "solves",
    "newton",
    "ksp_newton",
    "ksp_linear",
)


def waypoint_bank_entries(waypoints_hit: dict) -> dict:
    """``{"waypoint_<rung>_<field>": value}`` for every rung a run has crossed.

    The one spelling every reader of a run's rungs reads, shared by the final bank and the periodic
    checkpoint, so a run killed before its final bank keeps its rung fields. A rung's `uv` is absent
    when the evaluation banked none (a method that hands `_record` no velocity), never a
    placeholder.

    Size, stated: per rung `z` is `n_cells` f8 and `uv` is `(n_cells, 2)` f8: at 102,943 cells
    0.82 MB + 1.65 MB = 2.5 MB, so a checkpoint carrying every rung of a 32-rung ladder is at most
    ~79 MB, rewritten whole at each improving evaluation.

    Args:
        waypoints_hit: The crossed waypoints, by cost.

    Returns:
        The entries.
    """
    return {
        f"waypoint_{_rung_name(w)}_{f}": d[f]
        for w, d in waypoints_hit.items()
        for f in WAYPOINT_FIELDS
        if d.get(f) is not None
    }


def _rung_name(w: object) -> str:
    """A rung's cost as a key's spelling: its decimal point a ``p``.

    Args:
        w: The rung's cost.

    Returns:
        The spelling.
    """
    return str(w).replace(".", "p")


def _rms(v: np.ndarray) -> float:
    """The root mean square of an array's entries, NaN for an empty one.

    Args:
        v: The array.

    Returns:
        The root mean square.
    """
    return float(np.sqrt(np.mean(v * v))) if v.size else float("nan")


def _waypoint_field_stats(
    z_np: np.ndarray, z_prev: "np.ndarray | None", area_np: np.ndarray, prior_np: np.ndarray
) -> dict:
    """The friction field's own statistics at a waypoint, 0 solves.

    `Q1/Q5` (RMS |z - z_prior| in the finest against the coarsest cell-area quintile) and its
    distance to the previous waypoint (median, p05-p95 width, RMS).

    Args:
        z_np: The control at the waypoint.
        z_prev: The control at the previous waypoint, or None.
        area_np: The cells' areas [m^2].
        prior_np: The prior control.

    Returns:
        The statistics, by name.
    """
    dz0 = np.asarray(z_np)[0] - prior_np[0]
    q = np.quantile(area_np, [0.2, 0.8])
    fine, coarse = area_np <= q[0], area_np >= q[1]
    out = {"Q1Q5": _rms(dz0[fine]) / max(_rms(dz0[coarse]), 1e-300)}
    if z_prev is None:
        out.update(dz_median=float("nan"), dz_width=float("nan"), dz_rms=float("nan"))
    else:
        d = np.asarray(z_np)[0] - np.asarray(z_prev)[0]
        p5, p95 = np.quantile(d, [0.05, 0.95])
        out.update(dz_median=float(np.median(d)), dz_width=float(p95 - p5), dz_rms=_rms(d))
    return out


def waypoint_metrics(
    area_np: np.ndarray, prior_np: np.ndarray, reg_of: Callable, waypoints_hit: dict
) -> dict:
    """Each crossed waypoint's metrics, computed from the banked controls.

    `R`, `misfit`, ``chi_rms``, `Q1/Q5` and the leg-to-leg field distance at every waypoint
    crossed, computed after the run from the banked `z`s (0 solves, outside any callback).

    Args:
        area_np: The cells' areas [m^2].
        prior_np: The prior control.
        reg_of: The regularization's terms at a control.
        waypoints_hit: The crossed waypoints, by cost.

    Returns:
        Each waypoint's metrics, by cost.
    """
    out = {}
    prev = None
    for _w in sorted(waypoints_hit, reverse=True):
        _d = waypoints_hit[_w]
        r = float(reg_of(jnp.asarray(_d["z"])))
        tag_w = f"waypoint_{str(_w).replace('.', 'p')}"
        out[f"{tag_w}_R"] = r
        out[f"{tag_w}_misfit"] = float(_d["J"]) - r
        out[f"{tag_w}_chi_rms"] = float(np.sqrt(max(2.0 * (float(_d["J"]) - r), 0.0)))
        for k, v in _waypoint_field_stats(
            _d["z"], prev, area_np=area_np, prior_np=prior_np
        ).items():
            out[f"{tag_w}_{k}"] = float(v)
        prev = _d["z"]
    return out


def descent_table(history: "np.ndarray") -> str:
    """J against every cost axis the run spent, not against iterations alone.

    A SOLVE is not a unit of work (its cost is the Newton steps inside it), and a Gauss-Newton or
    Newton-CG Hessian-vector product spends KSP iterations and no Newton steps. So a run scored on
    one axis prices some other run's whole claim at zero: a smoother control's is a Newton-step
    reduction by construction, and a Hessian method's inner loop is Krylov work with no Newton in
    it. The pair is the unit.

    Columns are cumulative at the first evaluation that reached each J target, so the table reads as
    "what it cost to get here" in four currencies at once.

    Args:
        history: Each evaluation's cost, seconds and solve counts.

    Returns:
        The table.
    """
    if history.size == 0:
        return "  (no descent recorded)"
    j = history[:, 1]
    rows = [
        "  DESCENT, in every unit the arm spent:",
        f"    {'J <=':>10s} {'eval':>6s} {'solves':>7s} {'newton':>8s} {'ksp_N':>8s} "
        f"{'ksp_lin':>8s} {'seconds':>9s}",
    ]
    for tgt in (1.0e4, 3.0e3, 1.0e3, 3.0e2, 158.25, 1.0e2, 5.0e1, 3.0e1, 2.1e1):
        hit = np.flatnonzero(j <= tgt)
        if hit.size == 0:
            rows.append(f"    {tgt:10.2f} {'-':>6s}")
            continue
        r = history[hit[0]]
        rows.append(
            f"    {tgt:10.2f} {int(r[0]):6d} {int(r[3]):7d} {int(r[4]):8d} {int(r[5]):8d} "
            f"{int(r[6]):8d} {r[2]:9.1f}"
        )
    last = history[-1]
    rows.append(
        f"    {'final':>10s} {int(last[0]):6d} {int(last[3]):7d} {int(last[4]):8d} "
        f"{int(last[5]):8d} {int(last[6]):8d} {last[2]:9.1f}   J = {j[-1]:.6e}"
    )
    return "\n".join(rows)


def cg_record_path(out_dir: str, tag: str) -> str:
    """The inner SOLVE's RECORD as it is produced.

    ``inner``, ``inner_trace``, ``inner_gram`` (`cg_record_bank`), ``hv_walls`` and ``product_log``
    reach the final bank at the run's end only, and the product log the op-log checkpoint at each
    point, so a run stopped inside an outer step would lose every product of the step. Rank 0
    appends each row here as it is produced (the optimizer's through `optimize.fit_newton_cg`'s
    ``on_record``, the products' from the product closure), and the final bank is unchanged.

    Args:
        out_dir: The run's output directory.
        tag: The run's name in its outputs.

    Returns:
        The path.
    """
    return os.path.join(out_dir, f"{tag}_cg_record.jsonl")


def _jsonable(v: object) -> object:
    if isinstance(v, np.generic):
        return v.item()
    if hasattr(v, "__array__"):
        return np.asarray(v).tolist()
    raise TypeError(f"{type(v).__name__} is not JSON serialisable")


def cg_record_append(path: str, kind: str, row: list) -> None:
    """One line, ``[kind, row]``, appended to the record and the file closed.

    On a network filesystem a closed write is on the server (close-to-open), so a kill loses no row
    it had finished.

    Args:
        path: The record's path.
        kind: The row's kind.
        row: The row.
    """
    with open(path, "a") as fh:
        fh.write(json.dumps([kind, row], default=_jsonable) + "\n")


def read_cg_record(path: str) -> dict:
    """`cg_record_append`'s file as ``{kind: [row, ...]}``, in the order produced.

    A last line a kill cut short is dropped.

    Args:
        path: The record's path.

    Returns:
        The rows, by kind.
    """
    out: dict = {}
    with open(path) as fh:
        for line in fh:
            if line.endswith("\n"):
                kind, row = json.loads(line)
                out.setdefault(kind, []).append(row)
    return out


def cg_record_bank(res: "FitResult") -> dict:
    """`optimize.FitResult`'s recorded CG basis as npz entries.

    Empty when the run did not record, so a first-order or unrecorded run banks nothing new.

    Args:
        res: The result.

    Returns:
        The entries.
    """
    grams = list(getattr(res, "inner_gram", []) or [])
    if not grams:
        return {}
    m = max(g.shape[0] for g in grams)
    padded = np.full((len(grams), m, m), np.nan)
    for i, g in enumerate(grams):
        padded[i, : g.shape[0], : g.shape[1]] = g
    out = {"inner_gram": padded}
    if getattr(res, "cg_basis", None) is not None:
        r, y, rz = res.cg_basis
        out.update(cg_basis_r=r, cg_basis_y=y, cg_basis_rz=rz)
    return out
