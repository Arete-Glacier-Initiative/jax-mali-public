"""ModelState must be a well-behaved pytree (scan carry, grad target)."""

import jax
import jax.numpy as jnp

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh


def test_flatten_roundtrip(state: ModelState) -> None:
    """A state flattened and rebuilt has the same fields.

    Args:
        state: The dome on that mesh, at rest.
    """
    leaves, treedef = jax.tree.flatten(state)
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert jnp.array_equal(rebuilt.H, state.H)
    assert jnp.array_equal(rebuilt.u_edge, state.u_edge)


def test_functional_update(state: ModelState) -> None:
    """`ModelState.with_` returns a new state with the field replaced.

    Args:
        state: The dome on that mesh, at rest.
    """
    new = state.with_(H=state.H + 1.0)
    assert jnp.allclose(new.H, state.H + 1.0)
    assert new is not state


def test_grad_through_state(mesh: Mesh, state: ModelState) -> None:
    """The volume's gradient with respect to the state is the cell area in the thickness.

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh, at rest.
    """
    grad = jax.grad(lambda s: jnp.sum(s.H * mesh.area_cell))(state)
    assert jnp.allclose(grad.H, mesh.area_cell)
