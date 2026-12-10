"""The Newton product's Taylor test, on an analytic cost with a calibration's structure.

The instrument is `inversion/hessian_taylor.py`. 0 solves.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.inversion import hessian_taylor as ht


def _problem(
    n: int = 40, m: int = 30, seed: int = 7
) -> tuple[
    Callable[[jax.Array], jax.Array],
    Callable[[jax.Array], jax.Array],
    jax.Array,
    jax.Array,
    Callable[[jax.Array, jax.Array], jax.Array],
]:
    """``J(z) = I(F(10^z)) + R(z)``, an analytic cost with a calibration's structure.

    A nonlinear forward of ``theta = 10^z`` (so the Newton product carries the forward's
    second-order term as well as the chain's), eq. 6's diagonal misfit, and a quadratic prior in
    ``z`` (eq. 7's shape: ``T`` and no chain term). The start sits away from the optimum, so the
    misfit gradient, and the chain term, are large, as at a calibration's prior.

    Args:
        n: The controls.
        m: The observations.
        seed: The draws' seed.

    Returns:
        The cost, its misfit, the prior's precision, the start, and the Gauss–Newton product.
    """
    rs = np.random.default_rng(seed)
    a = jnp.asarray(rs.standard_normal((m, n)) / np.sqrt(n))
    d = jnp.asarray(rs.uniform(0.5, 2.0, m))
    b = jnp.asarray(rs.standard_normal(m))
    lap = np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    t = jnp.asarray(0.05 * lap + 0.01 * np.eye(n))
    zp = jnp.asarray(rs.uniform(-0.3, 0.3, n))

    def forward(z: jax.Array) -> jax.Array:
        u = a @ (10.0**z)
        return u + 0.1 * jnp.sin(u)

    def misfit(z: jax.Array) -> jax.Array:
        r = forward(z) - b
        return 0.5 * jnp.sum(d * r * r)

    def cost(z: jax.Array) -> jax.Array:
        e = z - zp
        return misfit(z) + 0.5 * e @ (t @ e)

    def gauss_newton(z: jax.Array, v: jax.Array) -> jax.Array:
        """``Jᵀ D J v + T v`` with ``J`` the residual's z-Jacobian: no second derivative.

        Args:
            z: The controls.
            v: The direction.

        Returns:
            The product.
        """
        _, du = jax.jvp(forward, (z,), (v,))
        _, pull = jax.vjp(forward, z)
        return pull(d * du)[0] + t @ v

    z0 = zp + jnp.asarray(rs.uniform(0.2, 0.6, n))
    return cost, misfit, t, z0, gauss_newton


def _certify(
    cost: Callable[[jax.Array], jax.Array],
    misfit: Callable[[jax.Array], jax.Array],
    z0: jax.Array,
    v: jax.Array,
    hv_of: Callable[[jax.Array, jax.Array], np.ndarray],
) -> dict:
    """The Taylor test's verdict on a product along ``v``.

    Args:
        cost: The cost.
        misfit: Its misfit.
        z0: The start.
        v: The direction.
        hv_of: The product under test.

    Returns:
        The instrument's verdict.
    """
    g_of = jax.jit(jax.grad(cost))
    g0 = np.asarray(g_of(z0))
    eps = ht.ladder()
    grads = [np.asarray(g_of(z0 + e * v)) for e in eps]
    c = ht.chain_term(np.asarray(jax.jit(jax.grad(misfit))(z0)), np.asarray(v))
    return ht.verdict(g0, grads, eps, hv_of(z0, v), c)


def _certify_the_product(
    cost: Callable[[jax.Array], jax.Array],
    misfit: Callable[[jax.Array], jax.Array],
    z0: jax.Array,
    t: jax.Array,
) -> tuple[jax.Array, Callable[[jax.Array, jax.Array], np.ndarray]]:
    """The Newton product passes the Taylor test on two directions, and a defective one fails it.

    The directions are the preconditioned gradient and a smooth random one.

    Args:
        cost: The cost.
        misfit: Its misfit.
        z0: The start.
        t: The prior's precision.

    Returns:
        The preconditioned gradient's direction, and the Newton product.
    """
    g0 = jax.grad(cost)(z0)
    t_inv = jnp.linalg.inv(t)
    v1 = t_inv @ g0
    v1 = v1 / jnp.linalg.norm(v1)
    xi = jnp.asarray(np.random.default_rng(ht.SEED).standard_normal(z0.shape))
    v2 = t_inv @ xi
    v2 = v2 / jnp.linalg.norm(v2)

    _newton = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])

    def newton(z: jax.Array, v: jax.Array) -> np.ndarray:
        return np.asarray(_newton(z, v))

    for name, v in (("pg", v1), ("smooth", v2)):
        out = _certify(cost, misfit, z0, v, newton)
        assert out["hc1"], (name, out["slopes"])
        assert out["hc2"], (name, out["slopes_defect"])
        assert out["chain_share"] > 1e-2, (name, out["chain_share"])

        def defect(z: jax.Array, vv: jax.Array) -> np.ndarray:
            c = ht.chain_term(np.asarray(jax.grad(misfit)(z)), np.asarray(vv))
            return newton(z, vv) - c

        bad = _certify(cost, misfit, z0, v, defect)
        assert not bad["hc1"], (name, "the defective product PASSED", bad["slopes"])
    return v1, newton


def _ladder(
    cost: Callable[[jax.Array], jax.Array], z0: jax.Array, v1: jax.Array
) -> tuple[np.ndarray, tuple, list[np.ndarray]]:
    """The cost's gradient at the start, and along ``v1`` at each step of the ladder.

    Args:
        cost: The cost.
        z0: The start.
        v1: The direction.

    Returns:
        The gradient at the start, the ladder's steps, and the gradient at each.
    """
    g_of = jax.jit(jax.grad(cost))
    g0 = np.asarray(g_of(z0))
    eps = ht.ladder()
    grads = [np.asarray(g_of(z0 + e * v1)) for e in eps]
    return g0, eps, grads


def _assert_the_chain_is_jaxs(
    cost: Callable[[jax.Array], jax.Array],
    misfit: Callable[[jax.Array], jax.Array],
    t: jax.Array,
    z0: jax.Array,
    v1: jax.Array,
) -> None:
    """The chain term is the Newton product less the theta-space Hessian pulled back, all in JAX.

    Args:
        cost: The cost.
        misfit: Its misfit.
        t: The prior's precision.
        z0: The start.
        v1: The direction.
    """

    def misfit_theta(theta: jax.Array) -> jax.Array:
        return misfit(jnp.log10(theta))

    theta = 10.0**z0
    hv = jax.jvp(jax.grad(cost), (z0,), (v1,))[1]
    pull = ht.LN10 * theta
    h_theta_v = jax.jvp(jax.grad(misfit_theta), (theta,), (pull * v1,))[1]
    no_chain = ht.LN10 * theta * h_theta_v + t @ v1
    c = ht.chain_term(np.asarray(jax.grad(misfit)(z0)), np.asarray(v1))
    atol = 1e-12 * float(jnp.abs(hv).max())
    np.testing.assert_allclose(np.asarray(hv - no_chain), c, rtol=1e-9, atol=atol)


def _gauss_newton_along(
    forward: Callable[[jax.Array], jax.Array],
    z0: jax.Array,
    v: jax.Array,
    dw: jax.Array,
    t: jax.Array,
) -> tuple[jax.Array, np.ndarray]:
    """The forward's tangent along ``v``, and the Gauss–Newton product, ``Jᵀ D J v + T v``.

    Args:
        forward: The forward.
        z0: The start.
        v: The direction.
        dw: The misfit's weights.
        t: The prior's precision.

    Returns:
        The tangent, and the product.
    """
    _, du = jax.jvp(forward, (z0,), (v,))
    _, pull = jax.vjp(forward, z0)
    hgn = np.asarray(pull(dw[:, None] * du)[0] + (t @ v.T).T)
    return du, hgn


def test_the_TAYLOR_TEST_passes_the_NEWTON_product_and_sees_the_DROPPED_CHAIN_TERM() -> None:
    """The Taylor test passes the Newton product, and sees the dropped chain term.

    **The instrument, on a cost where the answer is known.**

    1. ``jvp(grad J)``, the Newton product a calibration runs, reaches slope 2 on the last two pairs
       of the pre-registered ladder (``hc1``), on both directions: the preconditioned gradient and a
       smooth random one.
    2. The defect's remainder (a dropped ``ln10 · g_I ⊙ v``, computed from the same gradients) stays
       at slope ~1 (``hc2``): the coverage the row asserts.
    3. Negative control: the defective product handed in as the product fails ``hc1``. A
       value-preserving corruption (the gradient is untouched), so this isolates the second-order
       coverage.
    4. The chain formula has an external oracle: ``H v`` minus the theta-space Hessian pulled back
       (``(ln10)^2 diag(theta) H_theta diag(theta) v + T v``, all JAX) is ``c`` to round-off: the
       probe's hand-written ``ln10 · g_I ⊙ v`` is checked, not trusted.
    """
    cost, misfit, t, z0, gauss_newton = _problem()
    v1, newton = _certify_the_product(cost, misfit, z0, t)

    # the reading: the curvature along v split: Gauss–Newton's form (>= 0 by construction), the
    # chain's (ln10 Σ g_I v²) and the forward's second-order remainder
    g0, eps, grads = _ladder(cost, z0, v1)
    g_i = np.asarray(jax.grad(misfit)(z0))
    c1 = ht.chain_term(g_i, np.asarray(v1))
    hgn = np.asarray(gauss_newton(z0, v1))
    out = ht.verdict(g0, grads, eps, newton(z0, v1), c1, hgn=hgn, v=np.asarray(v1))
    assert np.isclose(out["q_chain"], ht.LN10 * float(np.sum(g_i * np.asarray(v1) ** 2)))
    assert np.isclose(out["q_newton"], float(np.asarray(v1) @ newton(z0, v1)))
    assert out["q_gauss_newton"] >= 0.0, out["q_gauss_newton"]
    parts = out["q_gauss_newton"] + out["q_chain"] + out["q_forward_second_order"]
    assert np.isclose(parts, out["q_newton"], rtol=1e-12), (parts, out["q_newton"])

    # 4 — the chain term against JAX: theta-space Hessian of the misfit, pulled back
    _assert_the_chain_is_jaxs(cost, misfit, t, z0, v1)


def test_the_SPLIT_reads_q_minus_ONE_on_a_POWER_LAW_and_the_CELL_q_is_its_EXPONENT() -> None:
    """The split reads ``q − 1`` on a power law, and the cell ``q`` is its exponent.

    **The physics, on a forward where it is exact.** For a local power law ``u ∝ θ^q`` the chain's
    curvature form is ``(ln10)² r F q`` and the forward's ``(ln10)² r F q(q−1)``, so
    ``q_forward / q_chain = q − 1`` whatever the residual: the ratio reads the forward's
    sensitivity, the magnitude the residual. On a per-cell power law (both velocity components
    ``∝ θ_friction^q``, stiffness inert) along any friction direction the ratio is ``q − 1`` to
    round-off and every cell's ``q`` is ``q``: at ``q = −3`` (the fast-sliding analog, ratio −4) and
    ``q = 0.06`` (near-insensitive, ratio −0.94). The three forms sum to ``q_newton`` and
    Gauss–Newton's is non-negative.
    """
    rs = np.random.default_rng(284)
    n = 30
    c0 = jnp.asarray(rs.uniform(0.5, 2.0, n))
    dw = jnp.asarray(rs.uniform(0.5, 2.0, n))
    obs = jnp.asarray(rs.uniform(0.2, 3.0, (n, 2)))
    lap = np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    t = jnp.asarray(0.05 * lap + 0.01 * np.eye(n))
    z0 = jnp.asarray(rs.uniform(-0.4, 0.4, (2, n)))
    for q in (-3.0, 0.06):

        def forward(z: jax.Array, q: float = q) -> jax.Array:
            f = c0 * (10.0 ** z[0]) ** q
            return jnp.stack([f, 0.5 * f], axis=1)

        def misfit(z: jax.Array, forward: Callable[[jax.Array], jax.Array] = forward) -> jax.Array:
            r = forward(z) - obs
            return 0.5 * jnp.sum(dw[:, None] * r * r)

        def cost(z: jax.Array, misfit: Callable[[jax.Array], jax.Array] = misfit) -> jax.Array:
            return misfit(z) + 0.5 * jnp.sum(z * (t @ z.T).T)

        v = jnp.zeros((2, n)).at[0].set(jnp.asarray(rs.standard_normal(n)))
        hv = np.asarray(jax.jvp(jax.grad(cost), (z0,), (v,))[1])
        du, hgn = _gauss_newton_along(forward, z0, v, dw, t)
        c = ht.chain_term(np.asarray(jax.grad(misfit)(z0)), np.asarray(v))
        out = ht.split(hv, c, v, hgn=hgn, u=np.asarray(forward(z0)), du=np.asarray(du))
        assert np.isclose(out["ratio_forward_over_chain"], q - 1.0, rtol=1e-9), (q, out)
        assert np.isclose(out["q_eff"], q, rtol=1e-8, atol=1e-10), (q, out)
        parts = out["q_gauss_newton"] + out["q_chain"] + out["q_forward_second_order"]
        assert np.isclose(parts, out["q_newton"], rtol=1e-12) and out["q_gauss_newton"] >= 0.0
        assert np.allclose(out["cell_q_p10_p50_p90"], q, rtol=1e-9), (q, out)
        assert out["weight_friction"] == 1.0
