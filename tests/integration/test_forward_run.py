"""Short forward runs on the synthetic mesh: budgets close, nothing blows up."""

import jax
import jax.numpy as jnp

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import uniform_flow_on_edges
from jaxmali.model import run


def test_volume_budget_closes_over_run(mesh: Mesh, state: ModelState) -> None:
    """A run's volume budget closes.

    Twenty steps of a uniform flow under a constant SMB: the volume after the last step is the
    start's plus the SMB's integral over the run, and the thickness stays finite.

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh, at rest.
    """
    smb = jnp.full(mesh.n_cells, 0.5)
    dt, n_steps = 0.1, 20

    def velocity_fn(m: Mesh, s: ModelState) -> jax.Array:
        return uniform_flow_on_edges(m, vx=60.0, vy=25.0)

    result = run(mesh, velocity_fn, state, smb, dt=dt, n_steps=n_steps)

    v0 = jnp.sum(state.H * mesh.area_cell)
    expected_final = v0 + n_steps * dt * jnp.sum(smb * mesh.area_cell)
    assert jnp.allclose(result.volume[-1], expected_final, rtol=1e-12)
    assert result.volume.shape == (n_steps,)
    assert jnp.all(jnp.isfinite(result.state.H))
