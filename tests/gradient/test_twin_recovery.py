"""Twin recovery, toy tier.

Forward at theta_true -> targets; perturb; minimize the misfit; recover theta_true. No observations
model, no container, no reference data: the velocity is a toy analytic function of the controls, so
this validates the whole Controls -> transform -> cost -> grad -> step chain with an exact gradient,
before Albany, trajectories or mask flips are involved.

This is strictly stronger than the FD gates: FD proves the gradient locally correct; twin recovery
proves it usable — descent over finite steps, transform scaling, no dead or swamped parameters,
model actually invertible. Two toy constructions drive the cost to machine zero while theta stays
5-14% wrong, because their theta->velocity maps have exact null spaces:

* the symmetric edge mean ``(theta_a + theta_b)/2``: a planar quad mesh is bipartite, so the
  checkerboard mode is annihilated on every edge;
* any fixed asymmetric weights ``w0 theta_a + w1 theta_b``: the separable mode
  ``theta ~ (-w0/w1)^(i+j)`` satisfies every row and column edge simultaneously.

Generic per-edge weights (fixed random draw) kill the structured null spaces, and the recovery drops
from 5e-2 to 5e-5. When a twin misbehaves, this is the checklist: cost at zero + wrong theta = null
space, not optimizer.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaxmali.core.controls import Controls, ControlTransform
from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.model import run
from jaxmali.optimize import fit

if TYPE_CHECKING:
    from typing import Any

_DT = 0.05  # years; the toy flow is ~1 m/yr on unit cells, CFL ~ 0.05
_OBS_STEPS = (2, 4, 8)  # multi-time observations: final-state-only was
# rank-deficient in practice (rel error plateaued at 9e-2 with the cost
# still falling — under-observation, not optimizer failure)
_ITERS = 8000


def _toy_problem() -> tuple[Callable[[Controls], jax.Array], Controls, ControlTransform, jax.Array]:
    """Build the generic-weights toy twin.

    Returns:
        The cost, the start in transform space, the transform, and the true controls.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1.0)
    n = mesh.n_cells
    rng = np.random.default_rng(2026)

    theta_true = jnp.asarray(30.0 * (1.0 + 0.3 * rng.standard_normal(n)))
    weights = jnp.asarray(0.2 + rng.random((mesh.n_edges, 2)))  # generic, fixed
    state0 = ModelState(H=jnp.full(n, 1.0), u_edge=jnp.zeros(mesh.n_edges))
    smb = jnp.zeros(n)
    coe = jnp.clip(mesh.cells_on_edge, 0, n - 1)

    def forward(theta: jax.Array, n_steps: int) -> jax.Array:
        def velocity(m: Mesh, s: ModelState) -> jax.Array:
            return 1.0 + 0.01 * (
                weights[:, 0] * theta[coe[:, 0]] + weights[:, 1] * theta[coe[:, 1]]
            )

        return run(mesh, velocity, state0, smb=smb, dt=_DT, n_steps=n_steps).state.H

    targets = {k: forward(theta_true, k) for k in _OBS_STEPS}

    # Optimize in transform space: log-mu positivity by construction, scaled to
    # O(1), the transform doing its job inside a real descent loop.
    transform = ControlTransform(mu_scale=30.0)
    z0 = Controls(mu_friction=jnp.zeros(n))  # theta = mu_scale everywhere

    def cost(z: Controls) -> jax.Array:
        theta = transform.to_physical(z).mu_friction
        total: Any = 0.0
        for k in _OBS_STEPS:
            r = forward(cast("jax.Array", theta), k) - targets[k]
            total = total + 0.5 * jnp.vdot(r, r)
        return total

    return cost, z0, transform, theta_true


def test_toy_twin_recovery() -> None:
    """The Adam path through `jaxmali.optimize.fit` recovers the true controls to 1e-3.

    The ungated tier exercises the same loop a solver's twin uses.
    """
    cost, z0, transform, theta_true = _toy_problem()
    result = fit(
        cost, cast("jax.Array", z0), optax.adam(0.02), max_iters=_ITERS, ftol=1e-14, patience=500
    )

    theta_rec = cast("jax.Array", transform.to_physical(result.controls).mu_friction)
    rel = float(jnp.linalg.norm(theta_rec - theta_true) / jnp.linalg.norm(theta_true))
    reduction = result.cost0 / max(result.cost, 1e-300)
    print(
        f"\ntoy twin: rel recovery {rel:.3e}, cost reduction {reduction:.1e}x, "
        f"{result.n_iters} iters (converged={result.converged})"
    )
    assert bool(jnp.all(theta_rec > 0.0))  # positivity by construction, exercised
    assert reduction >= 1.0e3, f"cost only fell {reduction:.1e}x"
    assert rel < 1.0e-3, f"recovery {rel:.3e} (gate 1e-3)"


def test_toy_twin_recovery_lbfgs() -> None:
    """The line-search path (``optax.lbfgs`` through `fit`) recovers them too, without a solver.

    L-BFGS is one of the optimizer's methods, so its path is exercised in the ungated tier.
    """
    cost, z0, transform, theta_true = _toy_problem()
    result = fit(
        cost, cast("jax.Array", z0), linesearch=True, max_iters=400, ftol=1e-14, patience=50
    )

    theta_rec = cast("jax.Array", transform.to_physical(result.controls).mu_friction)
    rel = float(jnp.linalg.norm(theta_rec - theta_true) / jnp.linalg.norm(theta_true))
    reduction = result.cost0 / max(result.cost, 1e-300)
    print(
        f"\ntoy twin (lbfgs): rel recovery {rel:.3e}, cost reduction {reduction:.1e}x, "
        f"{result.n_iters} iters (converged={result.converged})"
    )
    assert reduction >= 1.0e3, f"cost only fell {reduction:.1e}x"
    assert rel < 1.0e-3, f"recovery {rel:.3e} (gate 1e-3)"
