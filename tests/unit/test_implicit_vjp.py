"""The implicit-diff machinery, validated where ground truth exists.

Toy nonlinear system F(u, theta) = u^3 + u - theta (elementwise): unique root, Newton converges
globally. The primal solve uses ``lax.while_loop`` (not reverse-differentiable), exactly like an
external solver, so agreement below proves the IFT wrapper supplies the gradients, not autodiff
leaking through the solve.
"""

from typing import cast

import jax
import jax.numpy as jnp
from implicit import make_implicit_solver
from jax.typing import ArrayLike


def residual(u: ArrayLike, theta: ArrayLike) -> jax.Array:
    """The toy system's residual, ``u^3 + u - theta``, elementwise.

    Args:
        u: The state.
        theta: The parameter.

    Returns:
        The residual at ``u``.
    """
    return cast("jax.Array", u**3 + u - theta)


def _newton_solve(theta: ArrayLike) -> jax.Array:
    """Newton with ``while_loop``: opaque to reverse mode, as an external solver would be.

    Args:
        theta: The parameter.

    Returns:
        The root, to a residual of 1e-13 or after 100 iterations.
    """

    def cond(carry: tuple[jax.Array, jax.Array]) -> jax.Array:
        u, it = carry
        return jnp.logical_and(jnp.max(jnp.abs(residual(u, theta))) > 1e-13, it < 100)

    def body(carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        u, it = carry
        u_new = u - residual(u, theta) / (3 * u**2 + 1)
        return u_new, it + 1

    u_final, _ = jax.lax.while_loop(
        cond, body, cast("tuple[jax.Array, jax.Array]", (jnp.zeros_like(theta), 0))
    )
    return u_final


def test_forward_solves_the_root() -> None:
    """The wrapped solver's forward value is the root."""
    theta = jnp.array([0.5, 1.0, 2.0, -3.0, 10.0])
    solver = make_implicit_solver(_newton_solve, residual)
    u = solver(theta)
    assert jnp.allclose(residual(u, theta), 0.0, atol=1e-12)


def test_gradient_matches_analytic() -> None:
    """du_i/dtheta_i = 1/(3 u_i^2 + 1); loss = sum(sin(u)) has a closed-form gradient."""
    theta = jnp.array([0.5, 1.0, 2.0, -3.0, 10.0])
    solver = make_implicit_solver(_newton_solve, residual)

    grad = jax.grad(lambda th: jnp.sum(jnp.sin(solver(th))))(theta)

    u = solver(theta)
    expected = jnp.cos(u) / (3 * u**2 + 1)
    assert jnp.allclose(grad, expected, rtol=1e-10)


def test_gradient_matches_finite_differences() -> None:
    """FD directional derivative — the validation we will use for the real MALI node."""
    theta = jnp.array([0.5, 1.0, 2.0, -3.0, 10.0])
    solver = make_implicit_solver(_newton_solve, residual)

    def loss(th: jax.Array) -> jax.Array:
        return jnp.sum(jnp.sin(solver(th)))

    direction = jnp.array([1.0, -2.0, 0.5, 3.0, -1.0])
    eps = 1e-6
    fd = (loss(theta + eps * direction) - loss(theta - eps * direction)) / (2 * eps)
    ad = jnp.dot(jax.grad(loss)(theta), direction)
    assert jnp.allclose(ad, fd, rtol=1e-6)
