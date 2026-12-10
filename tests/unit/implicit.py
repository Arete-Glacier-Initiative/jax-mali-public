"""Implicit-function-theorem ``custom_vjp`` machinery.

At a converged root ``F(u*, theta) = 0``:

    du/dtheta = -J^{-1} dF/dtheta,   J = dF/du |_{u*}

so the VJP for a cotangent ``seed`` on ``u*`` is

    lam       = J^{-T} seed          (adjoint solve)
    theta_bar = -(dF/dtheta)^T lam

``lam`` is the adjoint variable (the PDE-constraint Lagrange multiplier). The residual *vector*
plays no role; only the two operators do.

:func:`make_implicit_solver` builds this for any solver whose residual is expressible in JAX (dense
adjoint solve; fine for tests and small problems). The FO solver replaces both the primal solve and
the adjoint solve with backend calls behind :class:`~jaxmali.solver.diagnostic.DiagnosticSolver`
(:mod:`jaxmali.solver.fo`): the same math, the operators applied inside the solver.
"""

from typing import TYPE_CHECKING, Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

if TYPE_CHECKING:
    from typing import Any


def ift_pullback(
    residual_fn: Callable[[ArrayLike, object], jax.Array],
    u_star: ArrayLike,
    theta: object,
    seed: ArrayLike,
) -> object:
    """The IFT VJP at a converged root.

    ``lam = J^{-T} seed``, then ``theta_bar = -(dF/dtheta)^T lam``, by a dense adjoint solve (fine
    for tests and small problems). One home for the math, two consumers: the traced
    :func:`make_implicit_solver` wrapper, and backends that carry the same adjoint behind the
    callback seam (the toy backend).

    Args:
        residual_fn: ``(u, theta) -> F``, differentiable in both arguments.
        u_star: The converged root ``u*``.
        theta: The parameters, a pytree.
        seed: The cotangent on ``u*``.

    Returns:
        ``theta_bar``, the cotangent on ``theta``: a pytree of its structure.
    """
    jac = jax.jacobian(residual_fn, argnums=0)(u_star, theta)  # J = dF/du at u*
    lam = jnp.linalg.solve(jac.T, seed)  # J^T lam = seed
    _, vjp_theta = jax.vjp(lambda th: residual_fn(u_star, th), theta)
    (theta_bar,) = vjp_theta(lam)  # (dF/dtheta)^T lam
    return jax.tree.map(jnp.negative, theta_bar)


def make_implicit_solver(
    solve_fn: "Callable[[Any], jax.Array]",
    residual_fn: "Callable[[ArrayLike, Any], jax.Array]",
) -> Callable[[object], jax.Array]:
    """Wrap ``theta -> u*`` with an IFT-based ``custom_vjp``.

    Args:
        solve_fn: ``theta -> u*``. It may be non-differentiable inside (Newton with
            ``while_loop``, an external process, ...): it is never differentiated through.
        residual_fn: ``(u, theta) -> F``, pure JAX, differentiable in both arguments. Only its
            linearization at ``(u*, theta)`` is used.

    Returns:
        A function ``theta -> u*`` that reverse mode differentiates by the IFT.
    """

    @jax.custom_vjp
    def solver(theta: object) -> jax.Array:
        return solve_fn(theta)

    def fwd(theta: object) -> tuple[jax.Array, tuple[jax.Array, object]]:
        u_star = solve_fn(theta)
        return u_star, (u_star, theta)

    def bwd(residuals: tuple[jax.Array, object], seed: jax.Array) -> tuple[object]:
        u_star, theta = residuals
        return (ift_pullback(residual_fn, u_star, theta, seed),)

    solver.defvjp(fwd, bwd)
    return solver
