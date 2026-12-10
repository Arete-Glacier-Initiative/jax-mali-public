"""Gradients through the multi-step scan — the transient adjoint contract.

With a prescribed (state-independent) velocity, two QoIs have closed forms:
- final volume is linear in H0 with gradient = area_cell (transport conserves volume);
- final volume gains dt * sum(smb * area) per step, so d(volume)/d(smb) = n*dt*area.
A nonlinear QoI is checked against finite differences.
"""

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import uniform_flow_on_edges
from jaxmali.model import run

N_STEPS = 5
DT = 0.1


def _make_velocity_fn(mesh: Mesh) -> Callable[[Mesh, ModelState], jax.Array]:
    u = uniform_flow_on_edges(mesh, vx=80.0, vy=-30.0)
    return lambda _mesh, _state: u


def _final_volume(mesh: Mesh, state0: ModelState, smb: ArrayLike) -> jax.Array:
    result = run(
        mesh, _make_velocity_fn(mesh), state0, cast("jax.Array", smb), dt=DT, n_steps=N_STEPS
    )
    return jnp.sum(result.state.H * mesh.area_cell)


def test_dvolume_dsmb_analytic(mesh: Mesh, state: ModelState) -> None:
    """The final volume's gradient in the SMB is the step count times dt times the cell area.

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh, at rest.
    """
    grad = jax.grad(lambda smb: _final_volume(mesh, state, smb))(jnp.zeros(mesh.n_cells))
    assert jnp.allclose(grad, N_STEPS * DT * mesh.area_cell, rtol=1e-12)


def test_dvolume_dh0_analytic(mesh: Mesh, state: ModelState) -> None:
    """The final volume's gradient in the initial thickness is the cell area.

    Transport conserves volume, so the final volume is linear in the initial thickness.

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh, at rest.
    """
    grad = jax.grad(lambda h0: _final_volume(mesh, state.with_(H=h0), jnp.zeros(mesh.n_cells)))(
        state.H
    )
    assert jnp.allclose(grad, mesh.area_cell, rtol=1e-12)


def test_nonlinear_qoi_matches_finite_differences(mesh: Mesh, state: ModelState) -> None:
    """A nonlinear quantity's gradient matches a central finite difference.

    ``sum(H_final^2)`` exercises the upwind nonlinearity; FD is the ground truth.

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh, at rest.
    """

    def loss(smb: ArrayLike) -> jax.Array:
        result = run(
            mesh, _make_velocity_fn(mesh), state, cast("jax.Array", smb), dt=DT, n_steps=N_STEPS
        )
        return jnp.sum(result.state.H**2)

    smb0 = jnp.full(mesh.n_cells, 0.2)
    direction = jnp.sin(jnp.arange(mesh.n_cells, dtype=jnp.float64))
    # loss ~ O(1e7); eps=1e-5 puts central FD in the roundoff-dominated regime
    # (cancellation error scales like eps_machine * loss / eps), not truncation —
    # eps=1e-2 keeps FD accurate to ~1e-8 relative without approaching a step large
    # enough to leave the locally-linear regime.
    eps = 1e-2
    fd = (loss(smb0 + eps * direction) - loss(smb0 - eps * direction)) / (2 * eps)
    ad = jnp.dot(jax.grad(loss)(smb0), direction)
    assert jnp.allclose(ad, fd, rtol=1e-6)
