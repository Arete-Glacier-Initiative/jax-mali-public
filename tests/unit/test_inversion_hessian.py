"""The objective's Hessians, gated on analytic problems.

Two operators live here and neither row is about ice. **The reduced Hessian**
(`SurfaceVelocityProblem.hessian_operator`) is the composed operator — JAX's `jvp` / `vjp` /
`jvp(grad(.))` of the caller's forward — and it is gated against `jax.hessian` of the assembled cost
on a problem whose "solver" is a smooth analytic map: the only fixture on which "the operator is the
Hessian" is an assertion rather than an impression, at 0 solves. A hand composition of the solver's
tangent, adjoint and second-order product with a hand-applied chain rule is not the Hessian when it
drops the log10 control's own curvature (`ln10 · g_mis · v`, 18 % of the product on this fixture).
The Gauss–Newton row asserts the Gauss–Newton operator is `c Aᵀ D A c + T`, positive semi-definite,
and materially not the Hessian. **The low-rank misfit Hessian** is gated on its factorisation and
its Woodbury apply — that it recovers the generalized eigenpairs of `H_mis v = lambda T v`, that
`(T + H_mis)^-1` is exact at full rank and a better preconditioner than `T^-1` at partial rank —
with the product count asserted, because the whole point of the construction is how many products it
costs. Milliseconds, so per commit.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from inversion_rigs import LN10, analytic_problem, exact_hv, velocity_observable

from jaxmali.inversion.hessian import low_rank_misfit_hessian
from jaxmali.inversion.problem import SurfaceVelocityProblem

if TYPE_CHECKING:
    from numpy.random import Generator


def _fixture(n: int = 60, r: int = 8, seed: int = 2) -> tuple:
    """The misfit Hessian ``H_mis = A^T A`` of rank ``r`` and an SPD, ill-conditioned prior ``T``.

    ``A`` is an observation operator with ``r`` rows whose singular values decay over two decades —
    the data-informed spectrum's own shape, and what makes a partial rank worth having.

    Args:
        n: The control's length.
        r: The misfit Hessian's rank.
        seed: The generator's seed.

    Returns:
        ``(h_mis, t, t_inv)``: the misfit Hessian, the prior and its inverse.
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((r, n)) * (3.0 * np.geomspace(1.0, 1.0e-2, r))[:, None]
    h_mis = a.T @ a
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    t = (q * np.geomspace(1.0, 1.0e3, n)) @ q.T
    t = 0.5 * (t + t.T)
    t_inv = np.linalg.inv(t)
    return h_mis, t, t_inv


def _build(
    h_mis: np.ndarray, prior: tuple, rank: int, oversample: int = 10, seed: int = 0
) -> tuple:
    """The low-rank misfit Hessian of ``h_mis`` under the prior, its products counted.

    Args:
        h_mis: The misfit Hessian, dense.
        prior: ``(T, T^-1)``: the prior's precision and its inverse, dense.
        rank: The retained rank.
        oversample: The sketch's oversampling.
        seed: The sketch's seed.

    Returns:
        ``(lr, products)``: the factorisation, and the products its construction took.
    """
    t, t_inv = prior
    count = {"n": 0}

    def hvp(v: np.ndarray) -> np.ndarray:
        count["n"] += 1
        return h_mis @ np.asarray(v).reshape(-1)

    lr = low_rank_misfit_hessian(
        hvp,
        t_apply=lambda v: t @ np.asarray(v).reshape(-1),
        t_inv_apply=lambda v: t_inv @ np.asarray(v).reshape(-1),
        shape=(h_mis.shape[0],),
        rank=rank,
        oversample=oversample,
        seed=seed,
    )
    return lr, count["n"]


def test_the_factorisation_RECOVERS_the_generalized_eigenpairs_and_counts_its_products() -> None:
    """At a covering rank the factorisation recovers the generalized eigenpairs, at a known cost.

    At a rank that covers the misfit Hessian's (8 of 8, oversampled by 10) the retained eigenvalues
    are the generalized ones to round-off, the vectors are T-orthonormal, and the low-rank ``H_mis``
    reproduces the true product on a random direction; and the construction cost exactly
    ``2 (rank + oversample)`` products.
    """
    h_mis, t, t_inv = _fixture()
    lr, n_prod = _build(h_mis, (t, t_inv), rank=8)
    assert n_prod == 2 * (8 + 10) == lr.n_products
    # the generalized eigenvalues of H_mis v = lambda T v, largest first
    import scipy.linalg as sla

    lam_true = np.sort(sla.eigh(h_mis, t, eigvals_only=True))[::-1][:8]
    assert np.allclose(lr.eigenvalues, lam_true, rtol=1e-8, atol=1e-8), (lr.eigenvalues, lam_true)
    gram = lr.vectors.T @ t @ lr.vectors
    assert np.allclose(gram, np.eye(8), atol=1e-9), "the vectors are not T-orthonormal"
    v = np.random.default_rng(5).standard_normal(h_mis.shape[0])
    assert np.allclose(lr.apply_hessian(v), h_mis @ v, rtol=1e-8, atol=1e-8)


def test_the_ORTHONORMALISATION_holds_on_a_NUMERICALLY_RANK_DEFICIENT_sketch() -> None:
    """The sketch's T-orthonormal basis by classical Gram–Schmidt, twice per column.

    At rank + oversample = 110 on an exact-rank-100 misfit Hessian the sketch is numerically
    rank-deficient (ZᵀTZ is not positive definite in floating point), the case a weaker
    orthonormalisation loses (a block form of the same sweeps reads the eigenvalues orders of
    magnitude further off). The retained eigenvalues are the generalized ones to round-off and the
    vectors T-orthonormal. The row can fail on a single sweep, or on a column projected off part of
    the basis.
    """
    import scipy.linalg as sla

    h_mis, t, t_inv = _fixture(n=200, r=100, seed=4)
    lr, n_prod = _build(h_mis, (t, t_inv), rank=100)
    assert n_prod == 2 * 110
    lam_true = np.sort(sla.eigh(h_mis, t, eigvals_only=True))[::-1][:100]
    assert np.allclose(lr.eigenvalues, lam_true, rtol=1e-8, atol=1e-10), np.max(
        np.abs(lr.eigenvalues - lam_true) / lam_true
    )
    gram = lr.vectors.T @ t @ lr.vectors
    assert np.allclose(gram, np.eye(100), atol=1e-9), np.abs(gram - np.eye(100)).max()


def test_the_WOODBURY_apply_is_the_exact_inverse_at_full_rank_and_beats_the_prior_below_it() -> (
    None
):
    """The Woodbury apply is the exact inverse at full rank and beats the prior alone below it.

    `(T + H_mis)^-1 g` by Sherman–Morrison–Woodbury on the factorisation equals the dense inverse
    to round-off when the rank covers the misfit's; at half the rank it is still a strictly better
    approximation than `T^-1` alone — the preconditioner `fit_newton_cg` would take — measured as
    the residual of the Newton system it approximates. A rank-0 factorisation is exactly `T^-1`.
    """
    h_mis, t, t_inv = _fixture()
    g = np.random.default_rng(9).standard_normal(h_mis.shape[0])
    exact = np.linalg.solve(t + h_mis, g)
    full, _ = _build(h_mis, (t, t_inv), rank=8)
    assert np.allclose(full.apply_inverse(g), exact, rtol=1e-8, atol=1e-8)
    half, _ = _build(h_mis, (t, t_inv), rank=4)

    def resid(x: np.ndarray) -> float:
        return float(np.linalg.norm((t + h_mis) @ x - g) / np.linalg.norm(g))

    r_prior, r_half = resid(t_inv @ g), resid(half.apply_inverse(g))
    print(f"\n  Newton-system residual: prior alone {r_prior:.3e}, rank-4 Woodbury {r_half:.3e}")
    # four of eight directions on a spectrum decaying two decades carry all but a
    # few percent of the misfit's part; the residual must fall by an order
    assert r_half < 0.1 * r_prior, (r_half, r_prior)
    zero, n0 = _build(h_mis, (t, t_inv), rank=0, oversample=0)
    assert n0 == 0 and np.allclose(zero.apply_inverse(g), t_inv @ g)


# ---- the reduced hessian on an analytic "solver" ------------------------------------


def test_the_FULL_NEWTON_operator_IS_the_hessian_of_the_cost_on_the_log10_control() -> None:
    """The full Newton operator is `jax.hessian` of the cost on the log10 control, to round-off.

    `hessian_operator(observation_of, newton=True)` applied to a random direction equals
    `jax.hessian` of the assembled cost on `z = log10 theta` to round-off, and the chain's own
    curvature `ln10 · g_mis · v` is a material part of it at the test point (asserted, so the
    fixture can fail on exactly the term a hand composition drops).
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    op = problem.hessian_operator(observation_of, newton=True)
    hv = np.asarray(op(z, v))
    exact = exact_hv(cost, z, v)
    g_mis = np.asarray(jax.grad(lambda zz: problem.misfit(observation_of(zz)))(jnp.asarray(z)))
    share = float(np.linalg.norm(LN10 * g_mis * np.asarray(v)) / np.linalg.norm(exact))
    rel = float(np.linalg.norm(hv - exact) / np.linalg.norm(exact))
    print(f"\n  full Newton: |Hv - exact|/|exact| {rel:.3e}; chain term share {share:.3f}")
    assert share > 0.05, "the chain term is negligible at this point — the row cannot fail on it"
    assert rel < 1e-8, f"the full Newton operator is not the Hessian: rel diff {rel:.3e}"


def test_GAUSS_NEWTON_operator_is_c_AtDA_c_plus_T_positive_semidefinite_not_the_hessian() -> None:
    """The Gauss–Newton operator.

    With `newton=False` the apply equals the Hessian of the cost with the model made affine in `z`
    at the point (the tangent along the frozen chain — an independent `jax.hessian` of a quadratic,
    `c Aᵀ D A c + T`) to round-off; its quadratic form is non-negative on random directions
    (`D >= 0`, the structural difference between Gauss–Newton and Newton); and it differs
    materially from the full Newton product, so the two rows are two operators.
    """
    gn = _the_gauss_newton_product_and_its_affine_oracle()

    exact_gn = exact_hv(gn.gn_cost, gn.z, gn.v)
    rel = float(np.linalg.norm(gn.hv - exact_gn) / np.linalg.norm(exact_gn))
    full = exact_hv(gn.cost, gn.z, gn.v)
    gap = float(np.linalg.norm(full - gn.hv) / np.linalg.norm(full))
    quads = [
        float(np.sum(p * np.asarray(gn.op(gn.z, p))))
        for p in np.random.default_rng(11).standard_normal((4, 2, gn.z.shape[1]))
    ]
    print(
        f"\n  Gauss-Newton: |Hv - c AtDA c v - T v| rel {rel:.3e}; gap to full Newton {gap:.3f}; "
        f"quadratic forms min {min(quads):.3e}"
    )
    assert rel < 1e-8, f"the Gauss-Newton operator is not c AtDA c + T: rel diff {rel:.3e}"
    assert gap > 1e-3, "Gauss-Newton and full Newton agree here — the fixture has no curvature"
    assert min(quads) >= 0.0, quads


def _the_gauss_newton_product_and_its_affine_oracle() -> types.SimpleNamespace:
    """The Gauss–Newton apply on the analytic problem, and its affine-model cost oracle.

    Returns:
        ``cost``, ``gn_cost``, ``hv``, ``op``, ``v``, ``z``, by name.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    op = problem.hessian_operator(observation_of, newton=False)
    hv = np.asarray(op(z, v))
    z_j = jnp.asarray(z)
    theta0 = 10.0**z_j
    uv0 = forward(theta0)

    def gn_cost(zz: jax.Array) -> jax.Array:
        dtheta = theta0 * LN10 * (zz - z_j)
        uv = uv0 + jax.jvp(forward, (theta0,), (dtheta,))[1]
        return problem.misfit(velocity_observable(uv)) + problem.regularization(zz)

    return types.SimpleNamespace(cost=cost, gn_cost=gn_cost, hv=hv, op=op, v=v, z=z)


#: the objective contract's clauses, in the order `_contract_defects` reads them
CONTRACT_CLAUSES = ("affine", "offset", "hessian", "form", "domain")


def _contract_defects(
    problem: SurfaceVelocityProblem, uvs: list, clauses: tuple = CONTRACT_CLAUSES
) -> list:
    """The first clause of the objective contract ``problem.misfit`` breaks at the stacked points.

    Among ``clauses``, the first clause of `SurfaceVelocityProblem`'s objective contract (its class
    docstring) that ``problem.misfit`` breaks at the points ``uvs``. ``D`` is the problem's own
    ``D`` at each point (`curvature_at`, clause 4: the tabulated diagonal on the point's domain),
    stacked like ``uv``.

    * ``affine`` — ``grad I(u2) - grad I(u1) = D (u2 - u1)`` on every consecutive pair that shares
      its domain: the gradient is affine with the diagonal slope the Gauss–Newton product multiplies
      by;
    * ``offset`` — `d_misfit_du` is ``grad I``: the offset the curvature form hard-codes;
    * ``hessian`` — ``jax.hessian(I) = diag(D)``, densely, zero off the domain;
    * ``form`` — `misfit_curvature_form` is the same function as `misfit`, value for value;
    * ``domain`` — ``D`` at the point is zero off `domain` and the tabulated `curvature` on it,
      bitwise (the domain the misfit compares on is the one ``D`` carries).

    Args:
        problem: The problem whose misfit is held to the contract.
        uvs: The points, each an observable ``(..., n_cells, 2)``.
        clauses: The clauses to run, a subset of `CONTRACT_CLAUSES`.

    Returns:
        One finding naming the first broken clause (or a curvature of the wrong shape), or ``[]``.

    Raises:
        ValueError: When a clause is not one of `CONTRACT_CLAUSES`.
    """
    # the component axis is last: `(n_cells, 2)`, or `(n_epochs, n_cells, 2)`

    d, d_at = _the_curvature_at_the_first_point(problem, uvs)
    if d.shape != np.shape(uvs[0]) or d.shape[-1] != 2:
        return [f"shape: curvature {d.shape} is not two components per cell of {np.shape(uvs[0])}"]
    u0 = jnp.asarray(uvs[0])
    # One executable over every point (the fixture's cost is dispatch, not arithmetic)
    g = list(np.asarray(jax.jit(jax.vmap(jax.grad(problem.misfit)))(jnp.asarray(np.stack(uvs)))))
    scale = max(float(np.abs(x).max()) for x in g) or 1.0
    for clause in clauses:
        if clause == "affine":
            found = _affine_defects(problem, uvs, g, scale, d_at)
            if found:
                return found
        elif clause == "offset":
            du = np.stack([np.asarray(c) for c in problem.d_misfit_du(u0)], axis=-1)
            err = float(np.abs(du - g[0]).max()) / scale
            if err > 1e-12:
                return [f"offset: d_misfit_du is {err:.2e} off grad I"]
        else:
            found = _curvature_clause_defects(clause, problem, u0, d)
            if found:
                return found
    return []


def _affine_defects(
    problem: SurfaceVelocityProblem, uvs: list, g: list, scale: float, d_at: Callable
) -> list:
    """The ``affine`` clause: the gradient's change on each consecutive pair sharing its domain.

    Args:
        problem: The problem whose misfit is held to the contract.
        uvs: The stacked points.
        g: ``grad I`` at each point.
        scale: The largest ``|grad I|`` over the points, the errors' unit.
        d_at: The problem's curvature ``D`` at a point.

    Returns:
        The first pair's finding where ``grad I(u2) - grad I(u1)`` is off ``D (u2 - u1)``, or
        ``[]``.
    """
    for i in range(len(uvs) - 1):
        if not np.array_equal(
            np.asarray(problem.domain(jnp.asarray(uvs[i]))),
            np.asarray(problem.domain(jnp.asarray(uvs[i + 1]))),
        ):
            continue  # across a domain change the misfit is not one quadratic
        want = d_at(uvs[i]) * (np.asarray(uvs[i + 1]) - np.asarray(uvs[i]))
        err = float(np.abs((g[i + 1] - g[i]) - want).max()) / scale
        if err > 1e-12:
            return [f"affine: grad I({i + 1}) - grad I({i}) is {err:.2e} off D (u2 - u1)"]
    return []


def _curvature_clause_defects(
    clause: str, problem: SurfaceVelocityProblem, u0: jax.Array, d: np.ndarray
) -> list:
    """The ``hessian``, ``form`` and ``domain`` clauses at the first point.

    Args:
        clause: The clause to run.
        problem: The problem whose misfit is held to the contract.
        u0: The first point.
        d: The problem's curvature ``D`` at ``u0``.

    Returns:
        The clause's finding where ``problem.misfit`` breaks it, or ``[]``.

    Raises:
        ValueError: When ``clause`` is not one of `CONTRACT_CLAUSES`.
    """
    if clause == "hessian":
        h = np.asarray(jax.jit(jax.hessian(problem.misfit))(u0)).reshape(d.size, d.size)
        err = float(np.abs(h - np.diag(d.reshape(-1))).max()) / float(d.max())
        if err > 1e-12:
            return [f"hessian: jax.hessian(I) is {err:.2e} off diag(D)"]
    elif clause == "form":
        a, b = float(problem.misfit(u0)), float(problem.misfit_curvature_form(u0))
        if abs(a - b) > 1e-12 * abs(a):
            return [f"form: misfit_curvature_form {b:.6e} is not misfit {a:.6e}"]
    elif clause == "domain":
        dom = np.asarray(problem.domain(u0))[..., None]
        tab = np.stack([np.asarray(c) for c in problem.curvature], axis=-1)
        if not np.array_equal(d, np.where(dom, tab, 0.0)):
            return ["domain: D at the point is not the tabulated D on the misfit's domain"]
    else:
        raise ValueError(f"no contract clause {clause!r}")
    return []


def _the_curvature_at_the_first_point(problem: SurfaceVelocityProblem, uvs: list) -> tuple:
    """The problem's own curvature ``D`` at the first point, and the map giving it at any point.

    Args:
        problem: The problem whose misfit is held to the contract.
        uvs: The stacked points.

    Returns:
        ``(d, d_at)``.
    """

    def d_at(uv: np.ndarray) -> np.ndarray:
        return np.stack([np.asarray(c) for c in problem.curvature_at(jnp.asarray(uv))], axis=-1)

    d = d_at(uvs[0])
    return d, d_at


def test_the_OBJECTIVE_CONTRACT_holds_and_a_HUBER_an_L1_or_a_CORRELATED_misfit_is_REFUSED() -> None:
    """The objective contract holds, and a Huber, an L1 or a correlated misfit is refused.

    The contract `problem.py` imposes on any objective, asserted. The Gauss–Newton product's
    observation-space curvature is ``D · du``, the Newton default differentiates
    ``½ Σ D (u − u_obs)²``, and `d_misfit_du` is ``D (u − u_obs)``: all three are eq. 6 only while
    ``∂I/∂u`` is affine with a constant diagonal slope ``D`` and that offset. A violation runs — the
    gradient stays `jax.grad`'s and correct — so nothing downstream goes red (the class docstring's
    point 2). Five clauses:

    1. **The shipped misfit holds it** at random points over three decades of residual, observed and
       unobserved cells alike, on all of `CONTRACT_CLAUSES`;
    2. **The relaxations the docstring names are refused**, each an override of ``misfit`` alone
       whose injection is asserted to have landed (its value moves): a huber and an L1 misfit (not
       affine), a correlated-error misfit (affine, slope not diagonal) and one re-weighted by the
       observed area (affine and diagonal, the wrong ``D``) — each by ``affine``;
    3. **Every clause can fire on its own**: run alone, ``hessian`` refuses the L1 and the
       correlated controls; ``offset`` refuses a misfit carrying a linear term (an observation bias
       — affine with slope ``D``, so ``affine`` and ``hessian`` pass it); ``form`` refuses one
       carrying a constant (every derivative clause passes it);
    4. **The silent direction, shown on the correlated control**: the Gauss–Newton operator the
       class builds runs on it, finite, and is materially not that cost's Gauss–Newton Hessian;
    5. **The domain (clause 4)**: at points carrying the model's fill at observed cells every clause
       holds with ``D`` at the point; negative control — a problem whose ``D`` does not carry the
       domain (the tabulated `curvature`) is refused.
    """
    cc = _the_unmasked_rig_holding_the_contract()
    assert cc.stale_defects, "the control did not fire: a D without the domain passes the contract"
    print(f"\n  stale D: REFUSED — {cc.stale_defects[0]}")

    r = _the_relaxed_misfits_refused_and_the_correlated_one(cc.problem, cc.rng, cc.uv0, cc.uvs)
    z_j = jnp.asarray(cc.z)
    theta0 = 10.0**z_j
    uvl = cc.forward(theta0)

    def gn_cost(zz: jax.Array) -> jax.Array:
        dtheta = theta0 * LN10 * (zz - z_j)
        return r.misfit(uvl + jax.jvp(cc.forward, (theta0,), (dtheta,))[1]) + r.regularization(zz)

    exact_gn = exact_hv(jax.jit(gn_cost), cc.z, cc.v)
    ran = np.asarray(jax.jit(r.hessian_operator(cc.observation_of, newton=False))(cc.z, cc.v))
    gap = float(np.linalg.norm(ran - exact_gn) / np.linalg.norm(exact_gn))
    assert np.all(np.isfinite(ran)) and gap > 1e-2, gap
    print(f"  correlated: the class's Gauss-Newton product runs, {gap:.3f} off the true one")


def _the_unmasked_rig_holding_the_contract() -> types.SimpleNamespace:
    """The unmasked rig holding the contract, fills included, and a stale ``D``'s findings.

    Returns:
        ``forward``, ``observation_of``, ``problem``, ``rng``, ``stale_defects``, ``uv0``, ``uvs``,
        ``v``, ``z``, by name.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem(velocity_support="unmasked")
    rng = np.random.default_rng(7)
    uv0 = np.stack([problem.u_obs, problem.v_obs], axis=1)
    uvs = [uv0 + s * rng.standard_normal(uv0.shape) for s in (0.3, 1.0, 3.0, 10.0)]
    assert _contract_defects(problem, uvs) == []
    # 5, clause 4: points carrying the model's fill at two observed cells (the same two at every
    # point, so each pair shares its domain) hold every clause, the domain clause included; negative
    # control: a problem whose D does not carry the domain (the tabulated D at every point,
    # `curvature`) is refused
    fill = [0, 5]
    assert np.asarray(problem.observed)[fill].all()
    uvs_fill = [np.where(np.isin(np.arange(len(u)), fill)[:, None], 0.0, u) for u in uvs]
    assert not np.asarray(problem.domain(jnp.asarray(uvs_fill[0])))[fill].any()
    assert _contract_defects(problem, uvs_fill) == []
    _f = {f: getattr(problem, f) for f in problem.__dataclass_fields__ if f != "cache"}
    stale = type(
        "StaleD", (SurfaceVelocityProblem,), {"curvature_at": lambda self, uv: self.curvature}
    )(**_f)
    stale_defects = _contract_defects(stale, uvs_fill)
    return types.SimpleNamespace(
        forward=forward,
        observation_of=observation_of,
        problem=problem,
        rng=rng,
        stale_defects=stale_defects,
        uv0=uv0,
        uvs=uvs,
        v=v,
        z=z,
    )


def _the_relaxed_misfits_refused_and_the_correlated_one(
    problem: SurfaceVelocityProblem, rng: np.random.Generator, uv0: np.ndarray, uvs: list
) -> SurfaceVelocityProblem:
    """Each relaxed misfit refused by its clause, its injection asserted; the correlated problem.

    Args:
        problem: The shipped problem.
        rng: The row's generator, for the observation bias.
        uv0: The observations, ``(n_cells, 2)``.
        uvs: The points the contract is run at.

    Returns:
        ``r``.
    """
    keep = jnp.asarray(problem.observed)
    area = jnp.asarray(problem.cell_area)
    total = jnp.sum(area)
    obs = jnp.stack([jnp.asarray(problem.u_obs), jnp.asarray(problem.v_obs)], axis=1)
    err = jnp.stack([jnp.asarray(problem.err_u), jnp.asarray(problem.err_v)], axis=1)
    n = uv0.shape[0]
    corr = jnp.asarray(np.eye(n) + 0.4 * (np.eye(n, k=1) + np.eye(n, k=-1)))
    bias = jnp.asarray(rng.standard_normal(uv0.shape))

    def _scaled(uv: jax.Array) -> jax.Array:
        return jnp.where(keep[:, None], (uv - obs) / err, 0.0)

    def _huber(uv: jax.Array) -> jax.Array:
        x = jnp.abs(_scaled(uv))
        return jnp.sum(jnp.where(x < 1.0, 0.5 * x**2, x - 0.5) * area[:, None]) / total

    def _l1(uv: jax.Array) -> jax.Array:
        return jnp.sum(jnp.abs(_scaled(uv)) * area[:, None]) / total

    def _correlated(uv: jax.Array) -> jax.Array:
        w = _scaled(uv) * jnp.sqrt(area)[:, None]
        return 0.5 * jnp.sum(w * (corr @ w)) / total

    def _observed_area(uv: jax.Array) -> jax.Array:
        return 0.5 * jnp.sum(_scaled(uv) ** 2 * area[:, None]) / jnp.sum(jnp.where(keep, area, 0.0))

    # name: (misfit, the clauses run, the clause that must refuse it)
    controls = {
        "huber": (_huber, CONTRACT_CLAUSES, "affine"),
        "l1": (_l1, CONTRACT_CLAUSES, "affine"),
        "correlated": (_correlated, CONTRACT_CLAUSES, "affine"),
        "observed_area": (_observed_area, CONTRACT_CLAUSES, "affine"),
        "l1, hessian alone": (_l1, ("hessian",), "hessian"),
        "correlated, hessian alone": (_correlated, ("hessian",), "hessian"),
        "biased": (
            lambda uv: problem.misfit(uv) + jnp.sum(bias * uv) / total,
            CONTRACT_CLAUSES,
            "offset",
        ),
        "shifted": (lambda uv: problem.misfit(uv) + 1.0, CONTRACT_CLAUSES, "form"),
    }
    fields = {f: getattr(problem, f) for f in problem.__dataclass_fields__ if f != "cache"}
    relaxed = {}
    for name, (misfit, clauses, want) in controls.items():
        cls = type(
            "Relaxed", (SurfaceVelocityProblem,), {"misfit": lambda self, uv, _m=misfit: _m(uv)}
        )
        relaxed[name] = cls(**fields)
        u2 = jnp.asarray(uvs[2])
        assert float(relaxed[name].misfit(u2)) != float(problem.misfit(u2)), (
            f"{name}: the injection did not land — its misfit is the shipped one"
        )
        defects = _contract_defects(relaxed[name], uvs, clauses)
        assert defects and defects[0].startswith(want), (name, defects)
        print(f"\n  {name}: REFUSED — {defects[0]}")
    # 4: it runs, and the class's Gauss–Newton operator is not that cost's Gauss–Newton Hessian
    r = relaxed["correlated"]
    return r


def test_the_OBJECTIVE_CONTRACT_holds_on_STACKED_EPOCHS_and_ONE_epoch_IS_the_snapshot() -> None:
    """The objective contract holds on stacked epochs, and one stacked epoch is the snapshot.

    The contract's clause 3, met by the transient, `fast`, literal inputs. `SurfaceVelocityProblem`
    takes observations with a leading epoch axis and its misfit is the time mean of eq. 6 over the
    epochs (the class docstring's clause 3). Three clauses:

    1. **The hard limit**: one stacked epoch is the snapshot — the misfit, its gradient, the
       curvature and `d_misfit_du` bitwise the unstacked problem's;
    2. **The time mean**: three identical epochs read the snapshot's value (to round-off), so the
       regularization weights ``gamma_s`` / ``gamma_a``, calibrated against one instant, keep their
       balance;
    3. **The contract on three different epochs** — different observations, errors and observed
       masks — on all of `CONTRACT_CLAUSES`. Negative control: a misfit that sums over the epochs
       while the curvature keeps the mean is refused by ``affine``, its injection asserted to have
       landed.
    """
    problem, *_ = analytic_problem(velocity_support="unmasked")
    fields = {f: getattr(problem, f) for f in problem.__dataclass_fields__ if f != "cache"}
    rng = _the_snapshot_clauses_and_their_generator(fields, problem)

    # 3
    observed = np.repeat(np.asarray(problem.observed)[None], 3, axis=0)
    observed[1, [0, 5]] = False  # each epoch its own coverage, as observed epochs have
    observed[2, [9]] = False
    stacked = SurfaceVelocityProblem(
        **{
            **fields,
            "u_obs": np.stack([np.asarray(problem.u_obs) * (1.0 + 0.1 * e) for e in range(3)]),
            "v_obs": np.stack([np.asarray(problem.v_obs) * (1.0 - 0.05 * e) for e in range(3)]),
            "err_u": np.stack([np.asarray(problem.err_u) * (1.0 + 0.5 * e) for e in range(3)]),
            "err_v": np.stack([np.asarray(problem.err_v) * (1.0 + 0.3 * e) for e in range(3)]),
            "observed": observed,
        }
    )
    base = np.stack([stacked.u_obs, stacked.v_obs], axis=-1)
    uvs = [base + s * rng.standard_normal(base.shape) for s in (0.3, 1.0, 3.0, 10.0)]
    assert _contract_defects(stacked, uvs) == []
    sfields = {f: getattr(stacked, f) for f in stacked.__dataclass_fields__ if f != "cache"}
    summed = type(
        "Summed",
        (SurfaceVelocityProblem,),
        {"misfit": lambda self, uv: SurfaceVelocityProblem.misfit(self, uv) * self.n_epochs},
    )(**sfields)
    u2 = jnp.asarray(uvs[2])
    assert float(summed.misfit(u2)) != float(stacked.misfit(u2)), "the injection did not land"
    defects = _contract_defects(summed, uvs)
    assert defects and defects[0].startswith("affine"), defects


def _the_snapshot_clauses_and_their_generator(
    fields: dict, problem: SurfaceVelocityProblem
) -> "Generator":
    """Clauses 1 and 2: one stacked epoch is the snapshot, three identical ones its mean.

    Args:
        fields: The problem's dataclass fields, its cache excluded.
        problem: The unmasked snapshot problem.

    Returns:
        ``rng``.
    """
    obs_keys = ("u_obs", "v_obs", "err_u", "err_v", "observed")
    n = np.asarray(problem.u_obs).shape[0]
    rng = np.random.default_rng(11)
    uv0 = np.stack([problem.u_obs, problem.v_obs], axis=1) + rng.standard_normal((n, 2))

    # 1
    one = SurfaceVelocityProblem(**{**fields, **{k: np.asarray(fields[k])[None] for k in obs_keys}})
    assert problem.n_epochs is None and one.n_epochs == 1
    u_j = jnp.asarray(uv0)
    assert float(one.misfit(u_j[None])) == float(problem.misfit(u_j))
    g_one = np.asarray(jax.grad(one.misfit)(u_j[None]))[0]
    assert np.array_equal(g_one, np.asarray(jax.grad(problem.misfit)(u_j)))
    for a, b in zip(one.curvature, problem.curvature):
        assert np.array_equal(np.asarray(a)[0], np.asarray(b))
    for a, b in zip(one.d_misfit_du(u_j[None]), problem.d_misfit_du(u_j)):
        assert np.array_equal(np.asarray(a)[0], np.asarray(b))

    # 2
    three = SurfaceVelocityProblem(
        **{**fields, **{k: np.repeat(np.asarray(fields[k])[None], 3, axis=0) for k in obs_keys}}
    )
    mean = float(three.misfit(jnp.repeat(u_j[None], 3, axis=0)))
    assert three.n_epochs == 3 and abs(mean - float(problem.misfit(u_j))) <= 1e-14 * abs(mean)
    return rng
