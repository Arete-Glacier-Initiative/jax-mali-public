"""Gate the optimizer layer's methods on analytic problems.

**Why analytic and why in the `fast` tier.** Every one of these rows is about the optimizer (the
direction, the metric, the trust region, the negative-curvature branch), and none of them is about
ice. A quadratic with a known Hessian is the only fixture on which "this is the exact Newton step"
and "the preconditioned method is optax at an identity metric" are assertions rather than
impressions, and it runs in milliseconds so it runs per commit. Solver-backed inversions measure a
different thing.

**The row that matters most is the identity-metric one.** An unpreconditioned L-BFGS is compared
against a preconditioned twin, and if the two ran different L-BFGS implementations the comparison
would measure the implementation. `_scale_by_preconditioned_lbfgs(precondition=None)` must be
`optax.scale_by_lbfgs`, iterate for iterate.
"""

import math
import pathlib
import types
from collections.abc import Callable, Sequence
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from optimize_bars import (
    SNAPSHOT_BANK,
    TRANSIENT_BANK,
    TRANSIENT_BAR_KEY,
    assert_the_remaining_controls_fire,
    bar_defects,
    meta_defects,
    newton_misfit_form_defaults,
    objective_time_normalisation,
    objective_velocity_support,
    transient_bar_defects,
    transient_meta_defects,
)
from optimize_twins import conditioned_quadratic, quadratic, rejecting_twin

from jaxmali.optimize import (
    fit,
    fit_newton_cg,
    preconditioned_lbfgs,
)


def _scaled_quadratic(
    n: int = 40, scale_range: float = 1.0e4, seed: int = 0
) -> tuple[jax.Array, jax.Array]:
    """A well-conditioned quadratic wrapped in a per-component scale spanning ``scale_range``.

    ``H = S^(1/2) R S^(1/2)``: a well-conditioned ``R`` (cond 10) wrapped in a per-component scale
    ``S`` spanning ``scale_range``.

    **This is an area-normalised cost's structure, and the generic `conditioned_quadratic` here
    would be a fixture that cannot show what the row claims.** An area-normalised cost puts
    ``area_i`` into ``dJ/dz_i``, so the conditioning the prior preconditioner removes is mostly a
    diagonal scale (on a real mesh the operator's condition number is close to its cell-area
    ratio). A rotationally-generic ``H`` has no such structure, and a diagonal metric is useless
    against it.

    Args:
        n: The dimension.
        scale_range: The scale's span, the condition number it adds.
        seed: The draw's seed.

    Returns:
        ``(H, b)``, ``b`` scaled as ``H`` is.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    r = (q * np.linspace(1.0, 10.0, n)) @ q.T
    s = np.sqrt(np.geomspace(1.0, scale_range, n))
    h = (s[:, None] * r) * s[None, :]
    h = 0.5 * (h + h.T)
    return jnp.asarray(h), jnp.asarray(rng.standard_normal(n) * s)


def _run_chain(
    opt: optax.GradientTransformationExtraArgs,
    f: Callable[[jax.Array], jax.Array],
    z0: jax.Array,
    steps: int,
) -> list[np.ndarray]:
    """Run one optax chain for ``steps`` accepted iterations.

    Args:
        opt: The optax transformation.
        f: The cost.
        z0: The start.
        steps: The accepted iterations.

    Returns:
        Every iterate, the start first.
    """
    vg = optax.value_and_grad_from_state(f)
    state = opt.init(z0)
    z = z0
    out = [np.asarray(z)]
    for _ in range(steps):
        v, g = vg(z, state=state)
        upd, state = opt.update(g, state, z, value=v, grad=g, value_fn=f)
        z = cast("jax.Array", optax.apply_updates(z, upd))
        out.append(np.asarray(z))
    return out


def test_the_preconditioned_lbfgs_IS_optax_at_an_identity_metric() -> None:
    """The preconditioned L-BFGS is `optax.lbfgs` at an identity metric, iterate for iterate.

    Clause 1 of the method comparison's validity: the baseline and the twin share an implementation,
    so the only difference between them is ``H_0``.

    Asserted **bitwise**, iterate for iterate, over 12 steps of a linesearched chain on an
    ill-conditioned quadratic, against `optax.lbfgs()` itself. It can be bitwise because every
    operation is the same expression in the same order, and a tolerance would hide the defect this
    row catches: a chain that takes `scale_by_zoom_linesearch`'s own default
    `initial_guess_strategy="keep"` in place of `optax.lbfgs`'s `"one"` agrees at iterate 1 and
    departs by **4.597e-01** at iterate 2. A 1e-12 tolerance fails on it too, but a 1e-2 one does
    not, and the difference is a linesearch — exactly the confound this row exists to remove.

    Coverage asserted: the run must actually move — two chains that both sat still would agree
    perfectly.
    """
    h, b = conditioned_quadratic()
    f = quadratic(h, b)
    z0 = jnp.zeros(b.shape)
    mine = _run_chain(preconditioned_lbfgs(precondition=None), f, z0, 12)
    theirs = _run_chain(optax.lbfgs(), f, z0, 12)
    z_star = np.asarray(jnp.linalg.solve(h, b))
    moved = np.abs(theirs[-1] - theirs[0]).max() / np.abs(z_star).max()
    assert moved > 0.1, (
        f"the reference chain moved {moved:.3e} of ||z*||; nothing is being compared"
    )
    for k, (a, c) in enumerate(zip(mine, theirs)):
        assert np.array_equal(a, c), (
            f"iterate {k} differs from optax.lbfgs by "
            f"{np.abs(a - c).max() / max(np.abs(c).max(), 1e-300):.3e} — MEASURED BITWISE, "
            "so any difference at all is a difference in the algorithm"
        )


def test_preconditioning_by_the_EXACT_inverse_hessian_takes_the_NEWTON_step_immediately() -> None:
    """Preconditioning by the exact inverse Hessian takes the Newton step at once.

    The hard-limit gate for the metric: at ``M = H^-1`` on a quadratic, the first L-BFGS direction
    is the exact Newton step, so one accepted iteration lands on the minimiser.

    It is the property that says the metric enters where it is supposed to (inside the two-loop
    recursion's ``H_0``) rather than as a rescaling of the final direction — those are the same
    thing only when the memory is empty, which is exactly step 1, which is why the row also checks
    step 5 of an ill-conditioned run.

    Negative control: the same chain at ``M = I`` must not be at the minimiser after one step, or
    the fixture is too easy to discriminate.
    """
    h, b = conditioned_quadratic(cond=1.0e6)
    f = quadratic(h, b)
    z_star = jnp.linalg.solve(h, b)
    z0 = jnp.zeros(b.shape)
    h_inv = jnp.linalg.inv(h)

    def err_after(opt: optax.GradientTransformationExtraArgs, steps: int) -> float:
        z = _run_chain(opt, f, z0, steps)[-1]
        return np.abs(z - np.asarray(z_star)).max() / np.abs(np.asarray(z_star)).max()

    # `scale_init_precond=False`, and the reason is the point of the row: optax's
    # ``gamma_0`` heuristic caps the first step to a unit ball (`min(1, 1/|g|)`),
    # which is a sensible default and is exactly what destroys an already-exact
    # Newton direction. With the heuristic on the same metric needs two steps
    # (3.5e-12, asserted below) — so the row measures the metric either way, and
    # separating the two is what makes the one-step claim meaningful.
    exact = preconditioned_lbfgs(precondition=lambda v: h_inv @ v, scale_init_precond=False)
    err = err_after(exact, 1)
    err_scalar = err_after(preconditioned_lbfgs(precondition=None, scale_init_precond=False), 1)
    assert err_scalar > 0.1, (
        f"the UNpreconditioned arm is already within {err_scalar:.3e} after one step — "
        "this fixture cannot show that the metric did anything"
    )
    assert err < 1e-8, f"M = H^-1 did not take the Newton step: relative error {err:.3e}"
    with_heuristic = err_after(
        preconditioned_lbfgs(precondition=lambda v: h_inv @ v, scale_init_precond=True), 2
    )
    assert with_heuristic < 1e-8, (
        f"with optax's gamma_0 cap the exact metric needs two steps and left {with_heuristic:.3e}"
    )


@pytest.mark.parametrize("cond", [1.0e3, 1.0e5])
def test_the_metric_BEATS_the_scalar_gamma_on_an_ill_conditioned_quadratic(cond: float) -> None:
    """The metric beats the scalar gamma on an ill-conditioned quadratic.

    The preconditioned method's claim, on the one fixture where it can be asserted rather than
    measured: an exactly-quadratic problem whose conditioning is a per-component scale.

    ``M`` here is the inverse diagonal of ``H``, not ``H^-1``: a deliberately imperfect metric,
    because the real preconditioner (eq. 7's Hessian) is the regularization's and not the full
    reduced Hessian's. The assertion is that a partial metric still buys a large factor, which is
    the mechanism the preconditioned method rests on.

    The fixture is `_scaled_quadratic`, not `conditioned_quadratic`: on a rotationally-generic `H`
    a diagonal metric is useless and this row fails at both condition numbers. An area-normalised
    cost's conditioning is a per-component scale, so a fixture without that structure would
    assert something the real problem does not claim.

    Args:
        cond: The quadratic's condition number.
    """
    h, b = _scaled_quadratic(scale_range=cond, seed=3)
    f = quadratic(h, b)
    z_star = np.asarray(jnp.linalg.solve(h, b))
    z0 = jnp.zeros(b.shape)
    diag = jnp.diag(h)

    def err_curve(opt: optax.GradientTransformationExtraArgs, steps: int = 25) -> list[float]:
        return [
            np.abs(z - z_star).max() / np.abs(z_star).max() for z in _run_chain(opt, f, z0, steps)
        ]

    plain = err_curve(preconditioned_lbfgs(precondition=None))
    metric = err_curve(preconditioned_lbfgs(precondition=lambda v: v / diag))
    target = 1e-6

    def first_below(curve: list[float]) -> int:
        hits = [i for i, e in enumerate(curve) if e < target]
        return hits[0] if hits else len(curve) + 1

    n_plain, n_metric = first_below(plain), first_below(metric)
    assert n_metric < n_plain, (
        f"cond {cond:g}: the metric arm reached {target:g} in {n_metric} steps and the "
        f"scalar arm in {n_plain} — the preconditioner bought nothing "
        f"(final errors {metric[-1]:.3e} vs {plain[-1]:.3e})"
    )


def test_newton_cg_is_ONE_loop_and_gauss_newton_is_the_same_loop_with_a_different_hvp() -> None:
    """Newton-CG is one loop, and Gauss–Newton is the same loop with a different ``hvp``.

    Newton-CG and Gauss–Newton both go through ``fit_newton_cg``; the only difference is the ``hvp``
    callable. Asserted by running the same quadratic through it twice — once with the exact Hessian
    and once with a Gauss-Newton-shaped surrogate — and checking both converge and both report their
    own Hv budget.

    A quadratic is solved by Steihaug-CG in at most ``n`` inner iterations, so the outer loop should
    accept its first step and stop: that is the assertion, not "it eventually got there".
    """
    h, b = conditioned_quadratic(n=30, cond=1.0e3, seed=5)
    z_star = np.asarray(jnp.linalg.solve(h, b))
    f = quadratic(h, b)
    vg = jax.value_and_grad(f)

    res_full = fit_newton_cg(
        vg, lambda z, v: h @ v, jnp.zeros(b.shape), max_iters=20, max_cg=40, radius=1e3
    )
    err = np.abs(np.asarray(res_full.controls) - z_star).max() / np.abs(z_star).max()
    assert err < 1e-5, f"exact-Hessian Newton-CG left {err:.3e}"
    assert res_full.n_hvp > 0 and res_full.n_grad > 0
    # It terminates on its own, on the predicted-reduction floor rather than on the iteration cap:
    # past convergence the ratio is a quotient of rounding noise, and without the floor each
    # iteration quarters the trust region on a solved problem.
    assert res_full.converged, "the loop ran to its iteration cap on a quadratic"

    # A pd surrogate standing in for J^T W J: same loop, no negative curvature.
    surrogate = h + jnp.eye(h.shape[0])
    res_gn = fit_newton_cg(
        vg, lambda z, v: surrogate @ v, jnp.zeros(b.shape), max_iters=60, max_cg=40, radius=1e3
    )
    err_gn = np.abs(np.asarray(res_gn.controls) - z_star).max() / np.abs(z_star).max()
    assert err_gn < 1e-4, f"Gauss-Newton surrogate left {err_gn:.3e}"
    assert res_full.n_neg_curvature == 0 and res_gn.n_neg_curvature == 0


def test_steihaug_DETECTS_negative_curvature_and_walks_to_the_trust_region_boundary() -> None:
    """Steihaug detects negative curvature and walks to the trust region's boundary.

    **Negative curvature, detected**, gated on a problem where the answer is known:
    `solver/fo/head.py`'s ``hvp`` docstring predicts an indefinite reduced Hessian where the GLP
    staircase is active, and a method that cannot detect indefiniteness cannot report it.

    The fixture is an explicitly indefinite quadratic (one negative eigenvalue). Two clauses:

    1. ``n_neg_curvature > 0`` — the branch fired;
    2. the accepted step sits on the trust-region boundary, which is what Steihaug does with a
       negative-curvature direction and what distinguishes it from a method that would have taken an
       unbounded step.

    Negative control: the same loop on the pd version of the same matrix must report
    ``n_neg_curvature == 0``, so a row that counted every iteration would fail here.
    """
    n = 20
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    d_pd = np.geomspace(1.0, 100.0, n)
    d_ind = d_pd.copy()
    d_ind[0] = -5.0  # One negative eigenvalue
    h_ind = jnp.asarray((q * d_ind) @ q.T)
    h_pd = jnp.asarray((q * d_pd) @ q.T)
    b = jnp.asarray(rng.standard_normal(n))

    def make(h: jax.Array) -> Callable:
        return jax.value_and_grad(quadratic(h, b))

    # delta = 10: large enough that CG reaches the negative direction. Measured on
    # this fixture, Steihaug hits the trust-region boundary first at delta = 0.5
    # and 2.0 (0 negative-curvature terminations, 4 and 7 Hv) and meets the
    # negative direction at delta = 10 (1 termination, 8 Hv) — which is Steihaug
    # behaving correctly in all three, and is why the radius is part of the
    # fixture rather than a default.
    delta = 10.0
    res = fit_newton_cg(
        make(h_ind), lambda z, v: h_ind @ v, jnp.zeros(n), max_iters=1, max_cg=50, radius=delta
    )
    assert res.n_neg_curvature > 0, (
        "Steihaug did not detect negative curvature on a matrix with an eigenvalue of -5"
    )
    step = np.linalg.norm(np.asarray(res.controls))
    assert abs(step - delta) < 1e-6 * delta or step < 1e-12, (
        f"the accepted step has norm {step:.6f}, neither ON the boundary {delta} nor rejected"
    )

    res_pd = fit_newton_cg(
        make(h_pd), lambda z, v: h_pd @ v, jnp.zeros(n), max_iters=1, max_cg=50, radius=delta
    )
    assert res_pd.n_neg_curvature == 0, "the PD control reported negative curvature"


def test_fit_records_a_BUDGET_that_compares_methods_rather_than_iterations() -> None:
    """``FitResult`` records a budget that compares methods, not iterations.

    ``FitResult`` carries call counts, not just ``n_iters``: an L-BFGS step and a Newton-CG step are
    not the same unit of work, and methods are scored in gradient-equivalents. The row asserts the
    counts are populated and ordered as the arithmetic requires (``n_cost >= n_grad``: every
    gradient evaluation carries a value, and a linesearch adds value-only trials).
    """
    h, b = conditioned_quadratic(n=12, cond=100.0, seed=9)
    f = quadratic(h, b)
    res = fit_newton_cg(
        jax.value_and_grad(f), lambda z, v: h @ v, jnp.zeros(b.shape), max_iters=6, radius=1e3
    )
    assert res.n_grad >= 1 and res.n_hvp >= 1
    assert res.n_cost >= res.n_grad
    assert len(res.history) >= 1 and res.history[0][1] == res.cost0
    # `fit` keeps its own contract: the defaults leave the new fields at zero
    # rather than reporting a wrong count.
    plain = fit(f, jnp.zeros(b.shape), max_iters=5, linesearch=True)
    assert plain.n_hvp == 0 and plain.n_neg_curvature == 0


# ---- the inner solve without a region ---------------------------------------


def test_the_curvature_design_block_BAILS_where_the_trust_region_would_REDIRECT() -> None:
    """With no region the curvature design block bails where the trust region would redirect.

    **A caller with no region runs `fit_newton_cg`'s own recursion, at ``delta=None``** (the
    backtracking globalizations' inner solve).

    `steihaug_cg` is extracted rather than copied, and ``delta`` selects the length control: a float
    gives the Steihaug redirect-to-the-boundary the trust-region loop needs, ``None`` gives
    bail-instead-of-redirect for a caller with no region to redirect to. Three clauses, and the
    third is the one that makes the extraction honest rather than a second CG:

    1. on indefinite curvature at the first iteration, ``delta=None`` returns exactly ``-M g``, the
       preconditioned steepest-descent step (the curvature design block's), so the solve degrades to
       preconditioned steepest descent where the Hessian is indefinite instead of returning an
       ascent direction;
    2. the trust-region form returns a step on the boundary there, a different vector;
    3. on a positive-definite problem with a region too large to bind, the two agree bitwise: one
       recursion, two length controls.
    """
    from jaxmali.optimize import steihaug_cg

    indefinite = _assert_the_bail_is_preconditioned_steepest_descent()
    p_tr, hit_tr, _, neg_tr, *_ = steihaug_cg(
        indefinite.g, indefinite.ap, indefinite.m_apply, max_cg=8, delta=0.7, forcing=0.0
    )
    assert hit_tr and neg_tr == 1
    assert abs(float(np.linalg.norm(np.asarray(p_tr))) - 0.7) < 1e-9, (
        "the trust-region form did not walk to the boundary"
    )
    assert not np.allclose(np.asarray(p_tr), indefinite.d0), (
        "the two length controls returned the same step"
    )

    # ---- 3: positive definite, region too large to bind -> bitwise equal -----
    h_pd = (indefinite.q * indefinite.lam) @ indefinite.q.T

    def ap_pd(v: jax.Array) -> jax.Array:
        return jnp.asarray(h_pd @ np.asarray(v))

    a_none, _, na, *_ = steihaug_cg(
        indefinite.g, ap_pd, indefinite.m_apply, max_cg=6, delta=None, forcing=1e-12
    )
    a_big, hit_big, nb, *_ = steihaug_cg(
        indefinite.g, ap_pd, indefinite.m_apply, max_cg=6, delta=1e9, forcing=1e-12
    )
    assert not hit_big and na == nb
    assert np.array_equal(np.asarray(a_none), np.asarray(a_big)), (
        "the two length controls are not the same recursion on a non-binding region"
    )


def _assert_the_bail_is_preconditioned_steepest_descent() -> types.SimpleNamespace:
    """Build the indefinite fixture and assert ``delta=None`` bails to ``-M g`` on it.

    Returns:
        ``ap``, ``d0``, ``g``, ``lam``, ``m_apply``, ``q``, by name.
    """
    from jaxmali.optimize import steihaug_cg

    rng = np.random.default_rng(11)
    n = 10
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.geomspace(1.0, 50.0, n)
    g = jnp.asarray(rng.standard_normal(n))

    def m_apply(v: jax.Array) -> jax.Array:
        return jax.tree.map(lambda x: x / 2.0, v)

    # ---- 1 & 2: indefinite, negative curvature on the very first direction ---
    d0 = np.asarray(m_apply(-g))
    h_ind = (q * lam) @ q.T
    # force <d0, H d0> <= 0 by construction rather than by luck — a fixture that
    # happened not to hit negative curvature would pass clause 3 and measure
    # nothing at all in clauses 1 and 2
    h_ind = h_ind - (float(d0 @ h_ind @ d0) / float(d0 @ d0) + 1.0) * np.eye(n)
    assert float(d0 @ h_ind @ d0) <= 0.0, "the fixture failed to make the first curvature negative"

    def ap(v: jax.Array) -> jax.Array:
        return jnp.asarray(h_ind @ np.asarray(v))

    p_bail, hit_b, n_b, neg_b, *_ = steihaug_cg(g, ap, m_apply, max_cg=8, delta=None, forcing=0.0)
    assert neg_b == 1 and n_b == 1 and not hit_b
    assert np.array_equal(np.asarray(p_bail), d0), (
        "the bail did not return the preconditioned steepest-descent step, so Newton-CG "
        "does not degrade to preconditioned steepest descent on indefinite curvature"
    )
    return types.SimpleNamespace(ap=ap, d0=d0, g=g, lam=lam, m_apply=m_apply, q=q)


def test_the_waypoint_ladder_is_DERIVED_from_the_arms_own_start_and_carries_the_anchors() -> None:
    """The waypoint ladder is derived from the arm's own start and carries the anchors.

    **The measurement schedule is configuration, not driver code.**
    `inversion.study.waypoint_ladder` derives the rungs from the run's own starting `J`: nothing at
    or above `J0` (a resumed run would otherwise fire the rungs it has already passed at its first
    evaluation), a geometric sequence at the declared ratio down to the floor, the configured
    anchors (158.25, 100) folded in where they fall in range, and an explicit list accepted as
    given.
    """
    from jaxmali.inversion.study import WAYPOINT_ANCHORS, waypoint_ladder

    fresh = waypoint_ladder(14956.0)
    assert all(w < 14956.0 for w in fresh) and fresh == tuple(sorted(fresh, reverse=True))
    assert all(a in fresh for a in WAYPOINT_ANCHORS), "an in-range anchor is missing"
    assert min(fresh) >= 1.0 and len(set(fresh)) == len(fresh)
    ratios = np.asarray(fresh[:-1]) / np.asarray(fresh[1:])
    assert ratios.max() <= math.sqrt(2.0) * (1 + 1e-9), "a gap wider than the declared ratio"
    resumed = waypoint_ladder(16.36)
    assert resumed and max(resumed) < 16.36 and not any(a in resumed for a in WAYPOINT_ANCHORS)
    assert waypoint_ladder(1000.0, "auto:2") == tuple(
        sorted({1000.0 / 2**k for k in range(1, 10)} | {158.25, 100.0}, reverse=True)
    )
    assert waypoint_ladder(50.0, "20, 5, 30") == (30.0, 20.0, 5.0)
    with pytest.raises(ValueError):
        waypoint_ladder(0.0)


def test_the_RE_SOLVE_after_a_REJECTION_is_SERVED_the_rejected_products_and_moves_nothing() -> None:
    """The re-solve after a rejection is served the rejected solve's products, moving nothing.

    **A rejected trust-region step need not discard its solve.** A rejection leaves ``z`` where it
    was and shrinks the region, and the re-solve re-runs the same Krylov recursion until it crosses
    the smaller boundary, so each product it forms the rejected solve already formed.
    ``resolve_products="recorded"`` (`optimize.RESOLVE_PRODUCTS`) serves them. Four clauses:

    1. **Motion**: on a twin that rejects, ``recorded`` is ``recomputed`` bitwise — history,
       controls, the inner record and every CG iteration's trace;
    2. **The price**: products are served (> 0), and served + formed is exactly what ``recomputed``
       formed, so every served product is one the recomputed loop paid for;
    3. **The guard is what makes it safe** — negative control: with a preconditioner recycled
       between solves (`cg_recycle`, so a re-solve's directions are not the rejected solve's),
       ``recorded`` is still bitwise; with the direction check removed (served by position) the
       iterates move, and the injection is asserted to have landed;
    4. unknown spellings are refused, and ``recomputed`` is the loop's default.
    """
    import jaxmali.optimize as opt

    vg, hv, kw, z0 = rejecting_twin()
    rc = fit_newton_cg(vg, hv, z0, **kw)
    rr = fit_newton_cg(vg, hv, z0, resolve_products="recorded", **kw)
    rejected = [int(r[0]) for r in rc.inner if not r[9]]
    assert len(rejected) >= 2, f"the twin rejects too little to serve anything: {rejected}"
    assert rc.history == rr.history
    assert np.array_equal(np.asarray(rc.controls), np.asarray(rr.controls))
    assert np.array_equal(
        np.asarray(rc.inner)[:, :10], np.asarray(rr.inner)[:, :10], equal_nan=True
    )
    assert np.array_equal(np.asarray(rc.inner_trace), np.asarray(rr.inner_trace), equal_nan=True)
    assert rr.n_hvp_served > 0 and rc.n_hvp_served == 0
    assert rr.n_hvp + rr.n_hvp_served == rc.n_hvp, (rr.n_hvp, rr.n_hvp_served, rc.n_hvp)
    print(f"\n  recorded: {rr.n_hvp_served} of {rc.n_hvp} products served over {rejected}")

    # 3: a preconditioner that moves between solves, so a re-solve asks for other directions
    def recycling() -> Callable:
        scale = [3.0]

        def recycle(_basis: list, _trace: Sequence) -> Callable[[jax.Array], jax.Array]:
            scale[0] *= 1.1
            return cast("Callable[[jax.Array], jax.Array]", lambda v, s=scale[0]: v / s)

        return recycle

    # the twin's first two rejections (steps 6 and 8) are all this clause needs
    kw = {**kw, "max_iters": 10}
    base = fit_newton_cg(vg, hv, z0, cg_recycle=recycling(), **kw)
    guarded = fit_newton_cg(vg, hv, z0, cg_recycle=recycling(), resolve_products="recorded", **kw)
    assert base.history == guarded.history and guarded.n_hvp_served == 0, guarded.n_hvp_served
    real = opt.served_hvp

    def by_position(
        compute: Callable[[jax.Array], jax.Array], replay: list, formed: list, counts: dict
    ) -> Callable[[jax.Array], jax.Array]:
        def apply(v: jax.Array) -> jax.Array:
            i = len(formed)
            hv_ = replay[i][1] if i < len(replay) else compute(v)
            counts["served"] += i < len(replay)
            formed.append((v, hv_))
            return hv_

        return apply

    try:
        opt.served_hvp = by_position
        assert opt.served_hvp is by_position, "the injection did not land"
        blind = fit_newton_cg(vg, hv, z0, cg_recycle=recycling(), resolve_products="recorded", **kw)
    finally:
        opt.served_hvp = real
    assert blind.n_hvp_served > 0, "the control served nothing — it tests nothing"
    assert blind.history != base.history, "NC did not FIRE: serving by position moved nothing"

    # 4
    import inspect

    assert inspect.signature(fit_newton_cg).parameters["resolve_products"].default == "recomputed"
    with pytest.raises(ValueError, match="resolve_products"):
        fit_newton_cg(vg, hv, z0, resolve_products="cached", max_iters=1)


#: the outer loop a bar ran when its record carries no outer-loop key
PRE_OUTER_LOOP = {
    "globalization": "trust_region",
    "resolve_products": "recomputed",
    # the column's own forcing test, no Eisenstat–Walker sequence
    "forcing": "column",
    # the region shrinks on at a jump: no jump test
    "discontinuity": "none",
}


def test_the_OUTER_LOOP_is_REGISTERED_beside_the_column_and_leaves_every_COLUMN_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outer loop is registered beside the column and leaves every column untouched.

    **The globalization is a registered spelling, not a cell.** `study.TRUST_REGION_LOOP` holds, per
    method, how its outer step is globalized (`optimize.GLOBALIZATIONS`) and where a re-solve's
    products come from (`optimize.RESOLVE_PRODUCTS`), resolved by one function
    (`study.trust_region_loop`) that the driver calls. Five clauses:

    1. **Gauss–Newton ships the trust region's original loop**, `fit_newton_cg`'s own (neutral)
       default, and **Newton-CG's differs in one cell**: `resolve_products = recorded`; the neutral
       default stays the replaced `recomputed`;
    2. **The columns are untouched**: neither spelling is a `TrustRegionConfig` field, and
       Gauss–Newton's column is its banked bar's line (the partition row transcribes it);
    3. the resolver puts a given value over the method's entry, validates both sets and refuses an
       unknown method or spelling name;
    4. the driver resolves through it, passes both to the loop and writes the `outer loop:` meta
       line, and refuses the flags on a method that does not run the loop;
    5. Negative control: Newton-CG's registered globalization moved → its bar is named.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import dataclasses
    import inspect
    import json

    import jaxmali.inversion.study as study
    from jaxmali.inversion.study import TRUST_REGION_LOOP, TrustRegionConfig, trust_region_loop
    from jaxmali.optimize import FORCING_SEQUENCES, GLOBALIZATIONS, RESOLVE_PRODUCTS

    # 1
    fit = inspect.signature(fit_newton_cg).parameters
    assert set(TRUST_REGION_LOOP) == set(study.TRUST_REGION_METHODS)
    assert TRUST_REGION_LOOP["gauss-newton"] == PRE_OUTER_LOOP
    assert {k: fit[k].default for k in PRE_OUTER_LOOP} == PRE_OUTER_LOOP
    assert TRUST_REGION_LOOP["newton-cg"] == {**PRE_OUTER_LOOP, "resolve_products": "recorded"}
    assert GLOBALIZATIONS[0] == "trust_region" and RESOLVE_PRODUCTS[0] == "recomputed"
    assert FORCING_SEQUENCES[0] == "column" and study.PRE_OUTER_LOOP == PRE_OUTER_LOOP
    # an entry or meta line missing a key ran `PRE_OUTER_LOOP`'s spelling of it
    assert study.outer_loop_ran(None) == PRE_OUTER_LOOP
    assert study.outer_loop_ran({"resolve_products": "recorded"}) == {
        **PRE_OUTER_LOOP,
        "resolve_products": "recorded",
    }
    # 2
    fields = {f.name for f in dataclasses.fields(TrustRegionConfig)}
    assert not fields & set(PRE_OUTER_LOOP), fields & set(PRE_OUTER_LOOP)
    # 3
    assert trust_region_loop("newton-cg", globalization="line_search", resolve_products=None) == {
        "globalization": "line_search",
        "resolve_products": "recorded",
        "forcing": "column",
        "discontinuity": "none",
    }
    assert trust_region_loop("newton-cg", globalization="inexact_newton", forcing="ew1") == {
        "globalization": "inexact_newton",
        "resolve_products": "recorded",
        "forcing": "ew1",
        "discontinuity": "none",
    }
    assert trust_region_loop("gauss-newton", discontinuity="stop")["discontinuity"] == "stop"
    for bad in (
        dict(globalization="wolfe"),
        dict(resolve_products="cached"),
        dict(forcing="choice3"),
        dict(forcing="ew2"),  # an Eisenstat–Walker sequence under the trust region
        dict(globalization="inexact_newton"),  # the inexact Newton method without one
        dict(discontinuity="watchdog"),
        dict(discontinuity="stop", globalization="line_search"),  # the region's only
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            trust_region_loop("newton-cg", **bad)
    with pytest.raises(ValueError, match="method"):
        trust_region_loop("lbfgs")
    with pytest.raises(ValueError, match="spelling"):
        trust_region_loop("newton-cg", radius="1.0")
    # 4
    repo = pathlib.Path(__file__).resolve().parents[2]
    driver = (
        (repo / "examples" / "run_case.py").read_text()
        + "\n"
        + (repo / "src" / "jaxmali" / "inversion" / "run.py").read_text()
        + "\n"
        + (repo / "src" / "jaxmali" / "runtime" / "run.py").read_text()
    )
    for needle in (
        "trust_region_loop(",
        'globalization=_loop["globalization"]',
        'resolve_products=_loop["resolve_products"]',
        'forcing=_loop["forcing"]',
        'discontinuity=_loop["discontinuity"]',
        "xcfg.optimizer.discontinuity",
        "format_configuration_line(OUTER_LOOP_MARKER, _loop)",
        "xcfg.optimizer.globalization",
        "xcfg.optimizer.resolve_products",
        "xcfg.optimizer.forcing",
        "does not run it",
        # every outer loop's trials go through the refusal-mapping trial cost: the backtracking
        # loops' and the trust region's (a refused trial through the unmapped `cost_seeded` would
        # end the run)
        "cost_fn=trial_cost,",
    ):
        assert needle in driver, needle
    # 5
    with open(SNAPSHOT_BANK) as fh:
        bars = json.load(fh)["bars"]
    moved = {**TRUST_REGION_LOOP, "newton-cg": {**PRE_OUTER_LOOP, "globalization": "line_search"}}
    monkeypatch.setattr(study, "TRUST_REGION_LOOP", moved)
    (defect,) = bar_defects(bars)
    assert defect.startswith("newton-cg: the bar") and "outer loop" in defect, defect


def test_every_TRUST_REGION_method_has_a_BAR_at_its_SHIPPED_configuration_with_its_OPERATOR_proved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every trust-region method has a bar at its shipped configuration, its operator proved.

    Every trust-region method has a bar, `fast`, 0 solves, so no default can move a method with
    nothing to re-price. Each trust-region method's bar (`SNAPSHOT_BANK`, on the humboldt twin)
    must have run exactly what `TrustRegionConfig.for_method(method)` resolves (so a default that
    moves a method turns this row red until the run that re-prices its bar is registered), at the
    bar's run (`BAR_RUN`), and carry the operator's positive control: a second-order count for
    Newton-CG, zero for Gauss–Newton. Negative controls: the Newton product's default spelling
    moved, a bar's rank count moved off the bar's run, and Newton-CG's column's budget flipped are
    each named.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import json

    import jaxmali.inversion.study as study

    with open(SNAPSHOT_BANK) as fh:
        bars = json.load(fh)["bars"]
    assert newton_misfit_form_defaults() == {"curvature"}
    assert bar_defects(bars) == []
    # Negative control 2: the Newton product's default spelling moved -> named
    (defect,) = bar_defects(bars, misfit_defaults={"composed"})
    assert "newton_misfit_form" in defect and "composed" in defect, defect
    (defect,) = bar_defects({**bars, "gauss-newton": {**bars["gauss-newton"], "np": 16}})
    assert defect.startswith("gauss-newton: not the twin's arm"), defect
    flipped = {**study.TRUST_REGION_METHODS["newton-cg"], "cg_budget": "accelerating"}
    monkeypatch.setitem(study.TRUST_REGION_METHODS, "newton-cg", flipped)
    (defect,) = bar_defects(bars)
    assert defect.startswith("newton-cg: the bar") and "cg_budget" in defect, defect


def test_every_TRANSIENT_bar_runs_the_configuration_the_CODE_resolves_and_its_KEY_is_REASONED(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every transient bar runs the configuration the code resolves, and its key is reasoned.

    **The transient baseline is banked, not made a gate** (`fast`, 0 solves). `TRANSIENT_BANK`'s bar
    carries a transient Gauss–Newton inversion's figures on the humboldt 2-year twin, two epochs
    under the objective's time normalisation, with a key wider than the snapshot bar's
    (`TRANSIENT_BAR_KEY`, every entry with the reason it invalidates a transient cost figure). This
    row is the detector: it goes red when the configuration the code resolves is not the one the bar
    was measured at, so the bar's run is repeated only when it fires. The case-side keys (the files'
    hashes) are not read here. Negative controls: the column, an operator spelling, a store bound
    and the time normalisation each moved, each named — and the walk spelling. **The twin gate's
    ratchet is held here too**: the twin's last reading, both arms, on every key the code decides,
    so each control that moves a code-decided key fires on the twin as well. The twin gate banks its
    readings to `twin_gate.json` (`fo_inversion_checks.TWIN_GATE_BANK`), and the row reads them
    there beside the bar.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import json

    from jaxmali.solver.fo import solve

    repo = pathlib.Path(__file__).resolve().parents[2]
    twin_gate = json.loads((repo / "tests" / "baselines" / "banked" / "twin_gate.json").read_text())
    transient = {
        m: {**bar, "twin": twin_gate[m]}
        for m, bar in json.loads(TRANSIENT_BANK.read_text())["bars"].items()
    }
    assert set(transient) == {"gauss-newton"}, sorted(transient)
    assert all(isinstance(v, str) and v for v in TRANSIENT_BAR_KEY.values())
    assert objective_time_normalisation() == "time_mean"
    assert transient_bar_defects(transient) == []
    twin = ["snapshot", "transient"] if transient["gauss-newton"].get("twin") else []

    def fired(defects: list, *needles: str, twin_arms: list = twin) -> None:
        on_bar = [d for d in defects if " twin " not in d]
        on_twin = [d for d in defects if " twin " in d]
        assert len(on_bar) == 1 and all(n in on_bar[0] for n in needles), defects
        assert len(on_twin) == len(twin_arms), (twin_arms, defects)
        assert all(n in d for d in on_twin for n in needles[1:] or needles), defects

    # Negative controls
    d = transient_bar_defects(transient, normalisation="sum")
    fired(d, "normalisation", twin_arms=twin[1:])
    # the velocity support, on the bar and on both twin arms
    assert objective_velocity_support() == "dynamic"
    fired(transient_bar_defects(transient, velocity_support="unmasked"), "velocity support")
    monkeypatch.setattr(solve, "JAC_STORE_MB", solve.JAC_STORE_MB * 4)
    fired(transient_bar_defects(transient), "store bounds")
    monkeypatch.undo()
    # a spelling the twin's candidate declares is the candidate's, not the code's: it fires on
    # the bar alone; one it does not declare fires on both (the fusion flip, under any candidate)
    readings = (transient["gauss-newton"].get("twin") or {}).get("readings") or [{}]
    declared = readings[-1].get("candidate", {}).get("env", {})
    monkeypatch.setenv("JAXMALI_FO_JACOBIAN_RETENTION", "hold_across_sweeps")
    fired(
        transient_bar_defects(transient),
        "operator configuration",
        "fo_jacobian_retention",
        twin_arms=[] if "JAXMALI_FO_JACOBIAN_RETENTION" in declared else twin,
    )
    assert_the_remaining_controls_fire(fired, monkeypatch, transient)


def test_the_BAR_REGISTRY_states_its_RESOLUTION_and_its_own_spread_HOLDS_it() -> None:
    """The bar registry states its resolution, and its own spread holds it.

    **The instrument's resolution, stated.** The default's counts reproduce exactly across boots
    while its wall is a draw, so a lever that does not move the path can only tie on a count axis: a
    count-axis falsifier is unfalsifiable for it. `SNAPSHOT_BANK`'s and `TRANSIENT_BANK`'s
    `resolution` say so for each method's bar, and this row holds the statement to the registry's
    own entries — the bar and its spread carry one count triple on as many distinct boots as stated,
    and the stated wall range is theirs — so a spread entry added later that breaks the claim turns
    this red rather than leaving a stale sentence. Negative control, on each bank: a spread entry's
    KSP count moved is named.
    """
    import copy
    import json

    for path, m in ((SNAPSHOT_BANK, "newton-cg"), (TRANSIENT_BANK, "gauss-newton")):
        bank = json.loads(path.read_text())
        assert _resolution_defects(bank) == [], path.name
        moved = copy.deepcopy(bank)
        moved["spread"][f"{m}/boots"][0]["ksp"] += 1
        (defect,) = _resolution_defects(moved)
        assert defect.startswith(f"{m}:") and "counts" in defect, defect


def _resolution_defects(bank: dict) -> list:
    """Each method's stated resolution against the registry's own entries.

    Args:
        bank: A bars' bank.

    Returns:
        The defects, one string each, led by the method.
    """
    # the arms are resolved by name over the bars and every spread
    entries = list(bank["bars"].values()) + [a for v in bank["spread"].values() for a in v]
    by_name = {a["arm"]: a for a in entries}
    out = [] if len(by_name) == len(entries) else ["an arm is registered twice"]
    if set(bank["resolution"]) != set(bank["bars"]):
        out.append(f"the resolution is stated for {sorted(bank['resolution'])}, not each bar")
    for key, res in bank["resolution"].items():
        arms = [by_name[a] for a in res["arms"]]
        counts = {(a["evaluations"], a["newton"], a["ksp"]) for a in arms}
        walls = [a["wall_s"] for a in arms]
        lo, hi = res["wall_s_spread"]
        held = {
            "boots": len({a["boot"] for a in arms}) == res["boots"] >= 3,
            "counts": counts == {(res["evaluations"], res["newton"], res["ksp"])},
            "wall spread": [min(walls), max(walls)] == res["wall_s_spread"],
            "reference": res["reference_arm"] in res["arms"]
            and lo <= res["reference_wall_s"] <= hi
            and res["reference_wall_s"] == by_name[res["reference_arm"]]["wall_s"],
            "statement": "can only tie on a count axis" in res["statement"],
        }
        out += [f"{key}: {k} not held" for k, ok in held.items() if not ok]
    return out


def test_every_snapshot_bar_is_its_arms_banked_meta() -> None:
    """Every snapshot bar and spread entry is its arm's own meta, banked beside it.

    A transcription is a second copy of a measured record (`meta_defects`): each figure, the boot,
    the commit, the rank count, the inner solve, the outer loop and the Newton product's spelling
    are held to the arm's `meta.txt`, and the meta to the digest of its banked text. Negative
    controls: a transcribed count moved, a meta's inner-solve line edited and a meta's text changed
    are each named.
    """
    import copy
    import json

    bank = json.loads(SNAPSHOT_BANK.read_text())
    assert len(bank["metas"]) == 2 + sum(len(v) for v in bank["spread"].values())
    assert meta_defects(bank) == []
    moved = copy.deepcopy(bank)
    moved["bars"]["gauss-newton"]["ksp"] += 1
    (defect,) = meta_defects(moved)
    assert defect.startswith(moved["bars"]["gauss-newton"]["arm"]) and "ksp" in defect, defect
    arm = bank["bars"]["newton-cg"]["arm"]
    edited = copy.deepcopy(bank)
    edited["metas"][arm] = edited["metas"][arm].replace("cg_reorth=full", "cg_reorth=none")
    defects = meta_defects(edited)
    assert any("inner solve" in d for d in defects) and all(d.startswith(arm) for d in defects)
    assert any("not the one the arm wrote" in d for d in defects), defects


def test_every_transient_bar_is_its_arms_banked_meta() -> None:
    """Every transient bar and spread entry is its arm's own meta, banked beside it.

    As the snapshot bars' (`meta_defects`), and the transient key's measured readings too
    (`transient_meta_defects`): the step capacity, the observations line, the velocity support, the
    store bounds, the walk spelling, the retain direction, the operator configuration and the memory
    (the summed peak and what the per-state store held), with the memory ratchet's same-boot control
    and its readings. Negative controls: a transcribed count, the bar's summed peak and step
    capacity, its store's entries, the control's peak and a ratchet reading each moved, and a meta's
    observations line edited, are each named.
    """
    import copy
    import json

    bank = json.loads(TRANSIENT_BANK.read_text())
    bar = bank["bars"]["gauss-newton"]
    assert len(bank["metas"]) == 2 + len(bank["spread"]["gauss-newton/boots"])
    assert transient_meta_defects(bank) == []

    def moved(*path: "str | int") -> list:
        b = copy.deepcopy(bank)
        node = b["bars"]["gauss-newton"]
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] += 1
        return transient_meta_defects(b)

    arm, rep = bar["arm"], bar["memory"]["replaced"]["arm"]
    (d,) = moved("ksp")
    assert d.startswith(arm) and "ksp" in d, d
    assert moved("memory", "peak_rss_sum_mb") == [f"{arm}: the memory is not the meta's"]
    assert moved("memory", "store", "entries") == [f"{arm}: the memory is not the meta's"]
    assert moved("memory", "replaced", "peak_rss_sum_mb") == [
        f"{rep}: the memory is not the meta's"
    ]
    assert moved("step_capacity") == [f"{arm}: the step_capacity is not the meta's"]
    (d,) = moved("memory", "ratchets", -1, "readings_mb", 0)
    assert d.endswith("the ratchet's reading is not the meta's"), d
    line = bar["observations_line"]
    edited = copy.deepcopy(bank)
    edited["metas"][arm] = edited["metas"][arm].replace(line, line.replace("time_mean", "sum"))
    defects = transient_meta_defects(edited)
    assert any("observations_line" in d for d in defects), defects
    assert any("not the one the arm wrote" in d for d in defects), defects
