"""The analytic rig the inversion-Hessian rows share.

A `SurfaceVelocityProblem` on a 1-D chain whose solver is a smooth analytic map, the default
observable of a velocity, and the dense Hessian-vector product the operators are held to: on
this rig an operator's claim to be a Hessian is an assertion at 0 solves.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.inversion.observations import with_support
from jaxmali.inversion.problem import SurfaceVelocityProblem

LN10 = float(np.log(10.0))


def velocity_observable(uv: jax.Array) -> jax.Array:
    """The default observable of a raw velocity.

    Its support channel, every cell dynamic — what `analytic_problem`'s ``observation_of`` returns.

    Args:
        uv: The raw velocity, ``(..., n_cells, 2)``.

    Returns:
        The velocity with its support channel, every cell dynamic.
    """
    return with_support(uv, jnp.ones(jnp.shape(uv)[:-1], bool))


def analytic_problem(n: int = 10, seed: int = 3, velocity_support: str = "dynamic") -> tuple:
    """A `SurfaceVelocityProblem` on a 1-D chain whose solver is a smooth nonlinear analytic map.

    A chain of ``n`` cells with non-uniform areas, two unobserved cells and a non-uniform prior,
    whose "solver" is a smooth nonlinear map ``theta -> (u, v)`` with a neighbour coupling — so the
    composed operator's jvp/vjp are jax's over an analytic map, and the exact Hessian of the
    assembled cost on the log10 control is `jax.hessian`'s. The observations are the map at a
    perturbed field, so the misfit gradient at the test point is far from zero: the chain's own
    curvature term is `ln10 · g_mis · v` and a row on a point where `g_mis ~ 0` could not fail on
    its absence.

    Args:
        n: The chain's length.
        seed: The generator's seed.
        velocity_support: The problem's velocity support, ``dynamic`` or ``unmasked``.

    Returns:
        ``(problem, forward, observation_of, cost, z, v)``: the problem, the map of ``theta``, the
        observable and the assembled cost of ``z = log10 theta``, the test point and a random
        direction.
    """
    rng = np.random.default_rng(seed)
    area = 1.0 + 0.5 * rng.random(n)
    coe = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
    dc = np.full(n - 1, 1.0)
    dv = 0.8 + 0.4 * rng.random(n - 1)
    prior = np.stack([np.log10(3.0) + 0.1 * rng.standard_normal(n), 0.05 * rng.standard_normal(n)])
    s_mat = np.zeros((n, n))
    for i in range(n):
        s_mat[i, i] = 0.5
        if i > 0:
            s_mat[i, i - 1] = 0.25
        if i < n - 1:
            s_mat[i, i + 1] = 0.25
    s_j = jnp.asarray(s_mat)

    def forward(theta: jax.Array) -> jax.Array:
        mu, s = theta[0], theta[1]
        u = s / mu + 0.3 * (s_j @ mu)
        v = jnp.sqrt(mu) * s**2 + 0.2 * (s_j @ s)
        return jnp.stack([u, v], axis=1)

    theta_true = 10.0 ** (prior + 0.3 * rng.standard_normal((2, n)))
    uv_obs = np.asarray(forward(jnp.asarray(theta_true)))
    observed = np.ones(n, dtype=bool)
    observed[[2, 7]] = False
    problem = SurfaceVelocityProblem(
        u_obs=uv_obs[:, 0],
        v_obs=uv_obs[:, 1],
        err_u=np.full(n, 0.5),
        err_v=np.full(n, 0.7),
        observed=observed,
        cell_area=area,
        prior=prior,
        cells_on_edge=coe,
        dc_edge=dc,
        dv_edge=dv,
        gamma_s=0.5,
        gamma_a=0.3,
        velocity_support=velocity_support,
    )
    z = prior + 0.2 * rng.standard_normal((2, n))
    v = rng.standard_normal((2, n))

    def observation_of(z: jax.Array) -> jax.Array:
        # the default observable: the velocity with its support channel, every cell dynamic, so the
        # domain is the observed set and the operators run the default's shapes; the rows that test
        # clause 4 itself build the `unmasked` operator on the raw velocity
        uv = forward(10.0 ** jnp.asarray(z))
        return velocity_observable(uv) if velocity_support == "dynamic" else uv

    def cost(z: jax.Array) -> jax.Array:
        return problem.cost(observation_of(z), z)

    return problem, forward, observation_of, cost, z, v


def exact_hv(cost: Callable[[jax.Array], jax.Array], z: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The exact Hessian-vector product: `jax.hessian` of ``cost`` at ``z``, dense, on ``v``.

    Args:
        cost: The scalar cost of the control.
        z: The control.
        v: The direction, shaped like ``z``.

    Returns:
        ``H v``, shaped like ``z``.
    """
    n2 = int(np.prod(np.shape(z)))
    h = np.asarray(jax.hessian(cost)(jnp.asarray(z))).reshape(n2, n2)
    return (h @ np.asarray(v).reshape(-1)).reshape(np.shape(z))
