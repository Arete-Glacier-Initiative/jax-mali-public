"""Gate the inner solve's CG record: the products it returns, its trace and its recorded basis."""

import types
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.optimize import (
    CGSolve,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _FitPreconditioned = TypedDict(
        "_FitPreconditioned",
        {
            "cost_fn": "Callable[[Any], Any] | None",
            "max_cg": int,
            "max_iters": int,
            "precondition": "Callable[[Any], Any] | None",
            "radius": float,
            "stall_window": int,
        },
    )
    _FitPreconditionedDefaultRadius = TypedDict(
        "_FitPreconditionedDefaultRadius",
        {
            "cost_fn": "Callable[[Any], Any] | None",
            "max_cg": int,
            "max_iters": int,
            "precondition": "Callable[[Any], Any] | None",
            "stall_window": int,
        },
    )


def test_the_CG_RETURNS_H_p_on_EVERY_exit_and_the_ratio_test_SPENDS_NO_product_on_it() -> None:
    """The CG returns ``H p`` on every exit, and the ratio test spends no product on it.

    The ratio test's ``H p``. The predicted reduction needs ``H p``, and ``p = sum alpha_i d_i``
    with every ``H d_i`` formed inside the CG, so recomputing it would spend one product per outer
    step. Two halves:

    1. **The accumulation is ``H p`` on all four exits**, each reached by construction and the set
       asserted (a fixture that happened to end every solve on the forcing tolerance would never
       exercise the boundary step's ``tau d`` — the one term an accumulation is likely to drop).
    2. **The loop's iterates do not move.** ``p``, the trial point and the trial cost are
       independent of which ``H p`` the ratio reads, so ``ratio_product="accumulated"`` and
       ``"recomputed"`` give the same history and the same controls bitwise, the same CG record, and
       differ in ``n_hvp`` by exactly one product per outer step.

    Negative control, injected in-row: an accumulation that drops the boundary step's ``tau d`` (the
    value-preserving kind — ``p`` untouched) must fail half 1 on the boundary exits and nowhere
    else.
    """
    import jaxmali.optimize as opt
    from jaxmali.optimize import steihaug_cg

    rng = np.random.default_rng(5)
    n = 24
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    exit_cases = _assert_the_accumulated_hp_is_exact_on_every_exit(n, q, rng)
    try:
        opt.to_boundary = lambda p, d, delta, quad=None: (
            exit_cases.real(p, d, delta, quad)[0],
            0.0,
        )
        fired = {}
        for name, (h, kw) in exit_cases.cases.items():
            cg = steihaug_cg(exit_cases.g, exit_cases.ap(h), exit_cases.m_apply, **kw)
            exact = h @ np.asarray(cg.p)
            fired[name] = float(np.linalg.norm(np.asarray(cg.hp) - exact) / np.linalg.norm(exact))
    finally:
        opt.to_boundary = exit_cases.real
    on_boundary = {
        k for k, (e, _) in exit_cases.seen.items() if e in ("boundary", "negative_curvature")
    }
    assert all(fired[k] > 1e-3 for k in on_boundary), f"the control did not fire: {fired}"
    assert all(fired[k] < 1e-12 for k in set(exit_cases.cases) - on_boundary), fired

    # ---- half 2: the loop, both spellings, on a non-quadratic cost ---------------
    _assert_the_ratio_product_moves_no_iterate(exit_cases.h_pd, exit_cases.m_apply, n, rng)


def _assert_the_accumulated_hp_is_exact_on_every_exit(
    n: int, q: np.ndarray, rng: np.random.Generator
) -> types.SimpleNamespace:
    """Assert the accumulated ``H p`` is ``H @ p`` on every CG exit, each reached by construction.

    Args:
        n: The fixture's dimension.
        q: An orthogonal basis of that dimension.
        rng: The fixture's random generator.

    Returns:
        ``ap``, ``cases``, ``g``, ``h_pd``, ``m_apply``, ``real``, ``seen``, by name.
    """
    import jaxmali.optimize as opt
    from jaxmali.optimize import CG_EXITS, steihaug_cg

    h_pd = (q * np.geomspace(1.0, 400.0, n)) @ q.T
    g = jnp.asarray(rng.standard_normal(n))

    def m_apply(v: jax.Array) -> jax.Array:
        return v / 3.0

    def ap(h: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        return lambda v: jnp.asarray(h @ np.asarray(v))

    d0 = np.asarray(m_apply(-g))
    h_neg = h_pd - (float(d0 @ h_pd @ d0) / float(d0 @ d0) + 1.0) * np.eye(n)
    # a second-iteration negative curvature: positive along d0, negative after —
    # the exit where `hp` already holds one accumulated term when `tau d` joins it
    h_neg2 = h_pd - 2.0 * np.outer(q[:, 0], q[:, 0]) * 1.0
    h_neg2 = h_neg2 - 3.0 * np.outer(q[:, 1], q[:, 1]) * 1.0
    cases = {
        "forcing": (h_pd, dict(max_cg=200, delta=1e9, forcing=1e-10)),
        "max_cg": (h_pd, dict(max_cg=5, delta=1e9, forcing=1e-14)),
        "boundary": (h_pd, dict(max_cg=50, delta=0.05, forcing=1e-14)),
        "boundary_late": (h_pd, dict(max_cg=50, delta=0.4, forcing=1e-14)),
        "negative_curvature": (h_neg, dict(max_cg=50, delta=0.7, forcing=1e-14)),
        "negative_curvature_late": (h_neg2, dict(max_cg=50, delta=1e3, forcing=1e-14)),
        # the model exit: Nash's relative-decrease test on the quadratic model, reached by
        # construction on the pd quadratic with every other length control made inert
        "model": (h_pd, dict(max_cg=200, delta=1e9, forcing=1e-14, stop="model")),
        # the hybrid exit: past the cap the step is formed in the recorded subspace and its `H p`
        # from the recorded products, never accumulated
        "hybrid": (h_pd, dict(max_cg=5, delta=1e9, forcing=1e-14, budget="hybrid")),
        # the fallback exit: `h_neg2`'s negative curvature arrives at iteration 11, so a cap at 8
        # meets it past the cap and returns the cap iterate
        "fallback": (h_neg2, dict(max_cg=8, delta=1e3, forcing=1e-14, budget="hybrid")),
    }
    seen = {}
    for name, (h, kw) in cases.items():
        cg = steihaug_cg(g, ap(h), m_apply, **cast("dict[str, Any]", kw))
        seen[name] = (cg.exit, cg.n_applied)
        exact = h @ np.asarray(cg.p)
        err = float(np.linalg.norm(np.asarray(cg.hp) - exact) / np.linalg.norm(exact))
        assert err < 1e-12, f"{name}: the accumulated H p is {err:.2e} off H @ p"
    assert {e for e, _ in seen.values()} == set(CG_EXITS), (
        f"the fixture does not reach every exit: {seen}"
    )
    assert seen["boundary_late"][1] > 1 and seen["negative_curvature_late"][1] > 1, (
        f"no exit was reached with a term already accumulated: {seen}"
    )

    # ---- the negative control: drop the boundary step's tau d from hp only ------
    real = opt.to_boundary
    return types.SimpleNamespace(
        ap=ap, cases=cases, g=g, h_pd=h_pd, m_apply=m_apply, real=real, seen=seen
    )


def _assert_the_ratio_product_moves_no_iterate(
    h_pd: np.ndarray, m_apply: Callable[[jax.Array], jax.Array], n: int, rng: np.random.Generator
) -> None:
    """Assert the loop's iterates and CG record do not move with the ratio test's product.

    Args:
        h_pd: The positive-definite operator of the cost's quadratic part.
        m_apply: The preconditioner.
        n: The dimension.
        rng: The fixture's random generator.
    """
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS, fit_newton_cg

    a = jnp.asarray(h_pd)
    target = jnp.asarray(rng.standard_normal(n))

    def cost(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (a @ r) + 0.05 * jnp.sum(jnp.cosh(0.3 * r))

    vg = jax.jit(jax.value_and_grad(cost))
    hv = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])
    kw: _FitPreconditioned = dict(
        cost_fn=jax.jit(cost),
        precondition=m_apply,
        max_iters=12,
        max_cg=4,
        radius=0.3,
        stall_window=0,
    )
    acc = fit_newton_cg(vg, hv, jnp.zeros(n), ratio_product="accumulated", **kw)
    rec = fit_newton_cg(vg, hv, jnp.zeros(n), ratio_product="recomputed", **kw)
    assert acc.history == rec.history, "the iterates moved with the ratio test's product"
    assert np.array_equal(np.asarray(acc.controls), np.asarray(rec.controls))
    assert acc.n_iters == rec.n_iters and acc.n_iters >= 6
    assert rec.n_hvp - acc.n_hvp == len(rec.inner), (
        f"{rec.n_hvp} - {acc.n_hvp} products is not one per outer step ({len(rec.inner)})"
    )
    i_cg, i_exit, i_rho, i_wall = (
        NEWTON_CG_INNER_COLUMNS.index(c) for c in ("n_cg", "exit", "rho", "inner_wall_s")
    )
    ia, ir = np.asarray(acc.inner), np.asarray(rec.inner)
    keep = [j for j in range(len(NEWTON_CG_INNER_COLUMNS)) if j not in (i_rho, i_wall)]
    pred = NEWTON_CG_INNER_COLUMNS.index("predicted")
    keep.remove(pred)
    assert np.array_equal(ia[:, keep], ir[:, keep]), "the CG record moved"
    # the two ratios are the same number to the accumulation's round-off
    assert np.allclose(ia[:, i_rho], ir[:, i_rho], rtol=1e-9, atol=0.0)
    assert np.allclose(ia[:, pred], ir[:, pred], rtol=1e-9, atol=0.0)
    assert int(ia[:, i_cg].sum()) == acc.n_hvp, "with the ratio product gone, n_hvp IS the CG's"
    # coverage: the loop's own solves end more than one way, so the record is a record
    assert len({int(e) for e in ia[:, i_exit]}) >= 2, ia[:, i_exit]
    with pytest.raises(ValueError, match="ratio_product"):
        fit_newton_cg(vg, hv, jnp.zeros(n), ratio_product="fresh", **kw)


def test_the_CG_TRACE_is_a_READING_and_its_PREFIX_is_the_shorter_solve() -> None:
    """The CG trace is a reading, and its prefix is the shorter solve.

    The inner solve's per-iteration record: the instrument that lets one long Steihaug solve price
    every CG budget below its length, which is what makes a fixed-state probe affordable on a
    solver-backed operator (a product is a tangent and an adjoint solve). Two clauses, each one a
    way the instrument could lie:

    1. **The columns are what they say** — ``g.p + p.Hp/2`` and ``‖-g - H p‖`` against the exact
       ``H`` and the iterate a solve of that length returns, at several iterations, including the
       boundary row (whose step is ``p + tau d``, the one row an accumulation can get wrong); and
       the model value descends, as CG's iterates do;
    2. **Nested**: the first ``k`` rows of a long solve are the solve at ``max_cg = k``, bitwise,
       while no length control fires — asserted on a solve where none does, with the coverage that
       the long solve really is longer than the short ones.

    That it moves nothing is not this row's to say: the trace is always taken, so a
    solve-against-solve comparison here could not fail. It is a reading of quantities the recursion
    already holds, and the gate is production's entry (the Gauss–Newton twin's `z` against its
    banked hash) beside `fit_newton_cg`'s own digit-for-digit rows.
    """
    trace_case = _trace_fixture()

    i_model, i_rz, long, tr = _assert_the_trace_columns_and_their_prefixes(
        trace_case.ap, trace_case.g, trace_case.h, trace_case.m_apply
    )

    # 3. The recorded basis: a reading, and its Gram is the loss of orthogonality measured.
    #    Recording is bitwise the unrecorded solve (unlike the trace it is optional, so here a
    #    solve-against-solve comparison can fail); the basis carries one row per formed `M r` with
    #    the trace's own `rz`; `cg_gram` is `r_i^T M r_j / (||r_i||_M ||r_j||_M)` against a dense
    #    `M`; and on the banked spectrum at the prior (the smooth one, 1.24x per rank with a top
    #    gap of 2.3x against the late field's 5.8x, `banked_spectra`) the off-diagonal still
    #    crosses the 1e-3 orthogonality threshold, so the reading can fire (coverage asserted, not
    #    assumed; a hand-shaped leading gap is what makes ghosts form early).

    basis = _record_the_basis_bitwise(trace_case.ap, trace_case.g, long, trace_case.m_apply, tr)
    b6 = _assert_the_gram_and_record_the_prior_basis(basis, i_rz, tr)
    _assert_the_loop_records_and_recycles_bitwise(
        b6, trace_case.h, trace_case.m_apply, trace_case.n, trace_case.rng
    )

    # 4. The recorded directions: the subspace a subspace step is solved in. Recording is bitwise
    #    the unrecorded solve (optional, so the comparison can fail); `H d` is the product the
    #    recursion formed and `M^-1 d` the recurrence the region's norm runs (against a dense
    #    `M^-1`); and `cg_projection` reproduces the trace's own model and M^-1 length at every row
    #    from the recorded CG coefficients, for every field.
    projected = _record_the_directions_and_project(
        trace_case.ap, trace_case.g, trace_case.h, trace_case.n
    )
    _assert_the_coefficients_reproduce_the_trace(projected, i_model)

    # 5. The hybrid step (`krylov_hybrid_step`): Tikhonov inside the recorded subspace, its
    #    parameter set by a target M^-1 length. Against a dense `H` and `M^-1`: (a) lam = 0 is the
    #    Galerkin step, which is the CG iterate while orthogonality holds; (b) a target length is
    #    met to round-off and the model value is exact; (c) no feasible point of the span at that
    #    length does better (20,000 random draws); (d) at a shorter iterate's own length the larger
    #    subspace buys a strictly larger decrease (more iterations without a longer step, by
    #    construction at least as good); (e) on the banked late spectrum, which loses orthogonality
    #    within the solve, the ghost directions are dropped (rank < k), the Galerkin model is at
    #    least CG's own, and the negative control (the step's length read with the directions' M^-1
    #    Gram replaced by its diagonal, i.e. the orthonormal-frame assumption the ghosts break) is
    #    wrong by more than 1 %. Handing the solver that diagonal outright keeps every ghost, and it
    #    refuses: the projected curvature of 40 near-dependent directions is zero to round-off.
    _assert_the_hybrid_step_in_the_recorded_span(trace_case, projected)
    _assert_the_late_spectrum_drops_its_ghosts(i_model, projected.i_pm)


def _assert_the_coefficients_reproduce_the_trace(
    projected: types.SimpleNamespace, i_model: int
) -> None:
    """Check the recorded CG coefficients reproduce the trace's model and length at every row.

    Args:
        projected: The recorded directions and their projections, as
            `_record_the_directions_and_project` returns them.
        i_model: The trace's model-value column.
    """
    for k in range(1, 13):
        c = np.zeros(12)
        c[:k] = projected.alpha[:k]
        model_k = float(projected.b_p @ c + 0.5 * c @ projected.a_p @ c)
        assert abs(model_k - projected.tr_m[k, i_model]) <= 1e-12 * abs(
            projected.tr_m[k, i_model]
        ), k
        assert (
            abs(np.sqrt(c @ projected.s_p @ c) - projected.tr_m[k, projected.i_pm])
            <= 1e-12 * projected.tr_m[k, projected.i_pm]
        ), k


def _assert_the_hybrid_step_in_the_recorded_span(
    trace_case: types.SimpleNamespace, projected: types.SimpleNamespace
) -> None:
    """Check the hybrid step against the dense span: its length, its model, its optimality.

    Args:
        trace_case: The trace rows' fixture, as `_trace_fixture` builds it.
        projected: The recorded directions and their projections, as
            `_record_the_directions_and_project` returns them.
    """
    from jaxmali.optimize import krylov_hybrid_step, steihaug_cg

    g_np = np.asarray(trace_case.g)
    target = _galerkin_half_length(
        projected.a_p, projected.b_p, projected.d_p, projected.ref, projected.s_p
    )
    hy = krylov_hybrid_step(projected.a_p, projected.s_p, projected.b_p, length=target)
    p_hy = hy.c @ projected.d_p
    assert hy.lam > 0.0 and abs(np.sqrt(p_hy @ (p_hy / projected.md)) - target) <= 1e-12 * target
    assert abs(hy.model - float(g_np @ p_hy + 0.5 * p_hy @ (trace_case.h @ p_hy))) <= 1e-12 * abs(
        hy.model
    )
    best = _best_random_draw_at_length(projected.d_p, g_np, trace_case.h, projected.md, target)
    assert best >= hy.model - 1e-12 * abs(hy.model), (best, hy.model)
    for k_short in (4, 7):
        short = np.asarray(
            steihaug_cg(
                trace_case.g,
                trace_case.ap,
                projected.m_var,
                max_cg=k_short,
                delta=1e9,
                forcing=1e-14,
            ).p
        )
        l_short = float(np.sqrt(short @ (short / projected.md)))
        m_short = float(g_np @ short + 0.5 * short @ (trace_case.h @ short))
        at = krylov_hybrid_step(projected.a_p, projected.s_p, projected.b_p, length=l_short)
        print(f"  k={k_short}: CG model {m_short:.6f}; hybrid in K_12 at its length {at.model:.6f}")
        assert at.model < m_short and abs(at.length - l_short) <= 1e-12 * l_short


def _trace_fixture() -> types.SimpleNamespace:
    """Build the trace rows' fixture: a cond-900 quadratic and a scalar preconditioner.

    Returns:
        ``ap``, ``g``, ``h``, ``m_apply``, ``n``, ``rng``, by name.
    """
    rng = np.random.default_rng(8)
    n = 30
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.geomspace(1.0, 900.0, n)) @ q.T
    g = jnp.asarray(rng.standard_normal(n))

    def m_apply(v: jax.Array) -> jax.Array:
        return v / 2.0

    def ap(v: jax.Array) -> jax.Array:
        return jnp.asarray(h @ np.asarray(v))

    return types.SimpleNamespace(ap=ap, g=g, h=h, m_apply=m_apply, n=n, rng=rng)


def _assert_the_trace_columns_and_their_prefixes(
    ap: Callable[[jax.Array], jax.Array],
    g: jax.Array,
    h: np.ndarray,
    m_apply: Callable[[jax.Array], jax.Array],
) -> tuple:
    """Assert the trace's columns against the exact ``H`` and its prefixes against shorter solves.

    Args:
        ap: The Hessian product.
        g: The gradient.
        h: The dense Hessian.
        m_apply: The preconditioner.

    Returns:
        ``(i_model, i_rz, long, tr)``.
    """
    from jaxmali.optimize import CG_TRACE_COLUMNS, steihaug_cg

    i_model, i_r, i_rz = (CG_TRACE_COLUMNS.index(c) for c in ("model", "r_norm", "rz"))
    long = steihaug_cg(g, ap, m_apply, max_cg=18, delta=1e9, forcing=1e-14)
    tr = np.asarray(long.trace)
    # row 0 is the start (p = 0, r = -g), then one row per iteration
    assert long.exit == "max_cg" and len(tr) == long.n_applied + 1 == 19
    g_np = np.asarray(g)
    assert tr[0, i_model] == 0.0 and abs(tr[0, i_r] - np.linalg.norm(g_np)) < 1e-12
    assert abs(tr[0, i_rz] - float(g_np @ (g_np / 2.0))) < 1e-12, "row 0's M-residual is not g.Mg"
    # 1. the columns, against the exact H, from the iterate a prefix solve returns
    for k in (1, 4, 9, 18):
        short = steihaug_cg(g, ap, m_apply, max_cg=k, delta=1e9, forcing=1e-14)
        # 2. nested, bitwise
        assert np.array_equal(np.asarray(short.trace), tr[: k + 1], equal_nan=True), (
            f"prefix {k} moved"
        )
        p = np.asarray(short.p)
        exact = float(g_np @ p + 0.5 * p @ (h @ p))
        assert abs(tr[k, i_model] - exact) <= 1e-12 * abs(exact), (k, tr[k, i_model], exact)
        r_exact = float(np.linalg.norm(-g_np - h @ p))
        assert abs(tr[k, i_r] - r_exact) <= 1e-9 * r_exact, (k, tr[k, i_r], r_exact)
    assert np.all(np.diff(tr[:, i_model]) < 0.0), "the model value is not descending"
    assert np.all(np.isfinite(tr[:, i_rz])) and np.all(tr[:, i_rz] > 0.0)
    # the boundary row: its step is p + tau d, and its model value is still exact
    edge = steihaug_cg(g, ap, m_apply, max_cg=18, delta=0.2, forcing=1e-14)
    assert edge.exit == "boundary" and edge.n_applied > 1, (edge.exit, edge.n_applied)
    pe = np.asarray(edge.p)
    exact = float(np.asarray(g) @ pe + 0.5 * pe @ (h @ pe))
    assert abs(edge.trace[-1][i_model] - exact) <= 1e-12 * abs(exact)
    assert abs(float(np.linalg.norm(pe)) - 0.2) < 1e-12
    return i_model, i_rz, long, tr


def _record_the_basis_bitwise(
    ap: Callable[[jax.Array], jax.Array],
    g: jax.Array,
    long: CGSolve,
    m_apply: Callable[[jax.Array], jax.Array],
    tr: np.ndarray,
) -> list:
    """Record the long solve's basis and assert the recording moves nothing.

    Args:
        ap: The Hessian product.
        g: The gradient.
        long: The 18-iteration unrecorded solve.
        m_apply: The preconditioner.
        tr: Its trace.

    Returns:
        The recorded basis, one entry an iteration.
    """
    from jaxmali.optimize import steihaug_cg

    basis: list = []
    rec = steihaug_cg(g, ap, m_apply, max_cg=18, delta=1e9, forcing=1e-14, basis=basis)
    assert np.array_equal(np.asarray(rec.p), np.asarray(long.p))
    assert np.array_equal(np.asarray(rec.hp), np.asarray(long.hp))
    assert np.array_equal(np.asarray(rec.trace), tr, equal_nan=True) and rec.exit == long.exit
    return basis


def _assert_the_gram_and_record_the_prior_basis(basis: list, i_rz: int, tr: np.ndarray) -> list:
    """Assert the basis arrays and Gram against a dense ``M``; record the prior spectrum's basis.

    Args:
        basis: The long solve's recorded basis.
        i_rz: The trace's ``rz`` column.
        tr: The long solve's trace.

    Returns:
        The prior spectrum's 24-iteration basis.
    """
    from jaxmali.optimize import cg_basis_arrays, cg_gram, steihaug_cg

    r_b, y_b, rz_b = cg_basis_arrays(basis)
    assert len(basis) == len(tr) and np.array_equal(rz_b, tr[:, i_rz])
    gram = cg_gram(basis)
    dense = (r_b @ (0.5 * r_b).T) / np.sqrt(np.outer(rz_b, rz_b))
    assert np.allclose(gram, dense, rtol=0.0, atol=1e-12) and np.allclose(np.diag(gram), 1.0)
    import banked_spectra as bs

    h6, m6, g6 = bs.calibration_operator("prior")
    b6: list = []
    steihaug_cg(
        jnp.asarray(g6),
        lambda v: jnp.asarray(h6 @ np.asarray(v)),
        lambda v: jnp.asarray(m6 * np.asarray(v)),
        max_cg=24,
        delta=1e12,
        forcing=1e-300,
        basis=b6,
    )
    return b6


def _assert_the_loop_records_and_recycles_bitwise(
    b6: list,
    h: np.ndarray,
    m_apply: Callable[[jax.Array], jax.Array],
    n: int,
    rng: np.random.Generator,
) -> None:
    """Assert the prior's basis loses orthogonality, and the loop's record and recycling hook.

    Args:
        b6: The basis recorded on the banked prior spectrum.
        h: The fixture's dense Hessian.
        m_apply: The preconditioner.
        n: The dimension.
        rng: The fixture's random generator.
    """
    from jaxmali.optimize import CG_TRACE_COLUMNS, cg_gram, fit_newton_cg

    off = np.abs(cg_gram(b6) - np.eye(len(b6)))
    lost = next(j for j in range(len(b6)) if off[:j, j].max(initial=0.0) > 1e-3)
    print(f"\n  the PRIOR's banked spectrum: M-orthogonality lost past 1e-3 at iteration {lost}")
    assert lost < 24, "coverage: the fixture never loses orthogonality — the Gram cannot fire"
    # ...and the loop: `cg_record` banks one Gram per outer step and the last basis, and
    # moves nothing — the result is bitwise the unrecorded loop's
    target = jnp.asarray(rng.standard_normal(n))

    def cost(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (jnp.asarray(h) @ r) + 0.05 * jnp.sum(jnp.cosh(0.3 * r))

    vg = jax.jit(jax.value_and_grad(cost))
    hv = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])
    kw: _FitPreconditionedDefaultRadius = dict(
        cost_fn=jax.jit(cost), precondition=m_apply, max_iters=4, max_cg=12, stall_window=0
    )
    plain = fit_newton_cg(vg, hv, jnp.zeros(n), **kw)
    recd = fit_newton_cg(vg, hv, jnp.zeros(n), cg_record=True, **kw)
    assert np.array_equal(np.asarray(plain.controls), np.asarray(recd.controls))
    assert np.array_equal(
        np.asarray(plain.inner_trace), np.asarray(recd.inner_trace), equal_nan=True
    )
    assert len(recd.inner_gram) == len(recd.inner) and not plain.inner_gram
    assert plain.cg_basis is None and recd.cg_basis[0].shape[1] == n
    # ...and the recycling hook: `cg_recycle(basis, trace)` is called once per outer step with that
    # step's recorded basis, and what it returns is the preconditioner the next step's CG applies;
    # `None` is the fixed metric, bitwise
    seen, applied = [], []

    def hook(basis: list, trace: Sequence) -> Callable[[jax.Array], jax.Array]:
        seen.append((len(basis), len(trace), np.asarray([b[2] for b in basis])))
        step = len(seen)

        def m_next(v: jax.Array, step: int = step) -> jax.Array:
            applied.append(step)
            return m_apply(v)

        return m_next

    rec = fit_newton_cg(vg, hv, jnp.zeros(n), cg_recycle=hook, **kw)
    none = fit_newton_cg(vg, hv, jnp.zeros(n), cg_recycle=None, **kw)
    assert np.array_equal(np.asarray(none.controls), np.asarray(plain.controls))
    assert len(seen) == len(rec.inner), (len(seen), len(rec.inner))
    i_rz = CG_TRACE_COLUMNS.index("rz")
    first = np.asarray(rec.inner_trace)
    first = first[first[:, 0] == 1][:, 1 + i_rz]
    assert np.array_equal(seen[0][2], first[: seen[0][0]]), "the hook got another solve's basis"
    # the step-k preconditioner is applied only by step k+1's CG
    assert applied and set(applied) <= set(range(1, len(seen))), sorted(set(applied))
    # the hook returns the same metric here, so the loop is bitwise the unhooked one
    assert np.array_equal(np.asarray(rec.controls), np.asarray(plain.controls))


def _record_the_directions_and_project(
    ap: Callable[[jax.Array], jax.Array], g: jax.Array, h: np.ndarray, n: int
) -> types.SimpleNamespace:
    """Record a solve's directions, assert them against dense products and project onto them.

    Args:
        ap: The Hessian product.
        g: The gradient.
        h: The dense Hessian.
        n: The dimension.

    Returns:
        ``a_p``, ``alpha``, ``b_p``, ``d_p``, ``i_pm``, ``m_var``, ``md``, ``ref``, ``s_p``,
        ``tr_m``, by name.
    """
    from jaxmali.optimize import CG_TRACE_COLUMNS, cg_projection, steihaug_cg

    md = np.random.default_rng(11).uniform(0.5, 2.0, n)

    def m_var(v: jax.Array) -> jax.Array:
        return jnp.asarray(md * np.asarray(v))

    ref = steihaug_cg(g, ap, m_var, max_cg=12, delta=1e9, forcing=1e-14)
    dirs: list = []
    got = steihaug_cg(g, ap, m_var, max_cg=12, delta=1e9, forcing=1e-14, directions=dirs)
    assert np.array_equal(np.asarray(got.p), np.asarray(ref.p))
    assert np.array_equal(np.asarray(got.trace), np.asarray(ref.trace), equal_nan=True)
    assert len(dirs) == got.n_applied == 12
    for d_j, hd_j, w_j, _a in dirs:
        assert np.array_equal(np.asarray(hd_j), h @ np.asarray(d_j))
        assert np.allclose(np.asarray(w_j), np.asarray(d_j) / md, rtol=1e-12, atol=0.0)
    a_p, s_p, b_p, d_p, hd_p = cg_projection(dirs, g)
    tr_m = np.asarray(ref.trace)
    i_pm = CG_TRACE_COLUMNS.index("p_m_inv")
    alpha = np.asarray([x[3] for x in dirs])
    return types.SimpleNamespace(
        a_p=a_p,
        alpha=alpha,
        b_p=b_p,
        d_p=d_p,
        i_pm=i_pm,
        m_var=m_var,
        md=md,
        ref=ref,
        s_p=s_p,
        tr_m=tr_m,
    )


def _galerkin_half_length(
    a_p: np.ndarray, b_p: np.ndarray, d_p: np.ndarray, ref: CGSolve, s_p: np.ndarray
) -> float:
    """Assert the Galerkin step is the CG iterate and give half its length.

    Args:
        a_p: The Hessian projected onto the recorded directions.
        b_p: The gradient projected onto them.
        d_p: The recorded directions, one per row.
        ref: The unrecorded 12-iteration solve.
        s_p: The directions' ``M^-1`` Gram.

    Returns:
        Half the Galerkin step's ``M^-1`` length.
    """
    from jaxmali.optimize import krylov_hybrid_step

    gal = krylov_hybrid_step(a_p, s_p, b_p)
    assert gal.lam == 0.0 and gal.rank == 12
    p_gal = gal.c @ d_p
    assert np.linalg.norm(p_gal - np.asarray(ref.p)) <= 1e-9 * np.linalg.norm(np.asarray(ref.p))
    target = 0.5 * gal.length
    return target


def _best_random_draw_at_length(
    d_p: np.ndarray, g_np: np.ndarray, h: np.ndarray, md: np.ndarray, target: float
) -> float:
    """Take the lowest model value of 20,000 random points of the span at a length.

    Args:
        d_p: The recorded directions, one per row.
        g_np: The gradient.
        h: The dense Hessian.
        md: The preconditioner's diagonal.
        target: The ``M^-1`` length the points are scaled to.

    Returns:
        The lowest model value among the draws.
    """
    draws = np.random.default_rng(12).standard_normal((20000, 12)) @ d_p
    draws *= (target / np.sqrt(np.sum(draws * (draws / md), axis=1)))[:, None]
    best = float(np.min(draws @ g_np + 0.5 * np.sum(draws * (draws @ h), axis=1)))
    return best


def _assert_the_late_spectrum_drops_its_ghosts(i_model: int, i_pm: int) -> None:
    """Assert the hybrid step drops the late spectrum's ghost directions, controlled.

    Args:
        i_model: The trace's model column.
        i_pm: The trace's ``M^-1`` length column.
    """
    import banked_spectra as bs2

    from jaxmali.optimize import cg_projection, krylov_hybrid_step, steihaug_cg

    hl, ml, gl = cast("tuple[Any, Any, Any]", bs2.calibration_operator("late"))
    gl = jnp.asarray(gl)
    dl: list = []
    late = steihaug_cg(
        gl,
        lambda v: jnp.asarray(hl @ np.asarray(v)),
        lambda v: jnp.asarray(ml * np.asarray(v)),
        max_cg=40,
        delta=1e12,
        forcing=1e-300,
        directions=dl,
    )
    a_l, s_l, b_l, d_l, _ = cg_projection(dl, gl)
    gal_l = krylov_hybrid_step(a_l, s_l, b_l)
    print(f"  banked late spectrum, 40 directions: numerical rank {gal_l.rank}")
    assert gal_l.rank < 40, "coverage: no ghost direction — the rank test could not fire"
    assert gal_l.model <= float(np.asarray(late.trace)[-1, i_model]) * (1.0 - 1e-6)
    tgt = 0.5 * float(np.asarray(late.trace)[20, i_pm])
    ok = krylov_hybrid_step(a_l, s_l, b_l, length=tgt)
    p_ok = ok.c @ d_l
    assert abs(np.sqrt(p_ok @ (p_ok / ml)) - tgt) <= 1e-9 * tgt
    with pytest.raises(ValueError, match="not positive"):
        krylov_hybrid_step(a_l, np.diag(np.diag(s_l)), b_l, length=tgt)
    miss = abs(np.sqrt(np.sum(ok.c**2 * np.diag(s_l))) - tgt) / tgt
    print(f"  negative control (the Gram's diagonal only): length off by {miss:.1%}")
    assert miss > 0.01, "the negative control did not fire — the Gram's off-diagonal is inert"
