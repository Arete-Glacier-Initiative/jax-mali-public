"""The model's partition and a rank's local mesh (0 solves).

The partition is the FO solve's column cut, and a rank's local mesh closes the edge-adjacent
operators over its owned cells.
"""

import dataclasses
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike

from jaxmali.mesh import operators
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.partition import cell_partition, local_mesh, uniform_cut
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.solver.fo.solve import spatial_column_order


def _fixture() -> tuple[Mesh, np.ndarray]:
    """A 37 x 23 lattice whose FO columns are an irregular blob.

    The blob is the ice, so non-column cells surround it.

    Returns:
        The mesh and its column cells, shuffled: the solve numbers its columns in its own order, not
        the cells'.
    """
    mesh = synthetic_planar_mesh(37, 23, dx=1.0e3)
    x, y = np.asarray(mesh.x_cell), np.asarray(mesh.y_cell)
    cx, cy = x.mean(), y.mean()
    blob = ((x - cx) / 14e3) ** 2 + ((y - cy) / 8e3) ** 2 + 0.3 * np.sin(x / 3e3) < 1.0
    cols = np.flatnonzero(blob)
    # the solve numbers its columns in its own order, not the cells': shuffled, so the two
    # numberings differ
    return mesh, np.random.default_rng(20261030).permutation(cols)


@pytest.mark.parametrize("size", (1, 2, 3, 7, 16))
def test_the_PARTITION_is_the_FO_solves_column_cut_and_every_cell_has_ONE_owner(size: int) -> None:
    """The partition is the FO solve's column cut, and every cell has one owner.

    Args:
        size: The number of ranks.
    """
    mesh, cols = _fixture()
    x, y = np.asarray(mesh.x_cell), np.asarray(mesh.y_cell)
    part = cell_partition(x, y, cols, size)
    assert part.owner.shape == x.shape and part.owner.min() >= 0 and part.owner.max() < size
    assert sum(part.owned(r).size for r in range(size)) == x.size
    # the FO solve's own order and cut: a column's cell lands on its column's rank
    order = spatial_column_order(np.column_stack([x[cols], y[cols]]))
    assert np.array_equal(part.column_order, order), (
        "the partition's column order is not the solve's"
    )
    rank_at = np.repeat(np.arange(size), uniform_cut(cols.size, size))
    assert np.array_equal(part.owner[cols[order]], rank_at)
    # every rank owns cells, and the non-column cells all have an owner
    assert all(part.owned(r).size for r in range(size))
    # the negative control: another curve gives another cut, so the agreement above can fail
    if size > 1:
        other = cell_partition(x, y, cols, size, curve="morton")
        assert not np.array_equal(other.owner[cols], part.owner[cols]), (
            "a Morton cut reproduced Hilbert's"
        )


def _edge_ops(mesh: Mesh, f: ArrayLike, u: ArrayLike) -> dict[str, jax.Array]:
    return {
        "divergence": operators.divergence(mesh, cast("jax.Array", u)),
        "neighbor_max": operators.neighbor_max(mesh, cast("jax.Array", cast("jax.Array", f))),
        "neighbor_count": operators.neighbor_count(
            mesh, cast("jax.Array", cast("jax.Array", f) > 0.5)
        ),
        "neighbor_abs_diff_max": operators.neighbor_abs_diff_max(
            mesh, cast("jax.Array", cast("jax.Array", f))
        ),
        "neighbor_at_least_two": operators.neighbor_at_least_two(
            mesh, cast("jax.Array", cast("jax.Array", f))
        ),
    }


@pytest.mark.parametrize("size", (2, 7))
def test_a_LOCAL_MESH_closes_the_edge_operators_over_its_owned_cells_and_its_ids_round_trip(
    size: int,
) -> None:
    """A local mesh closes the edge operators over its owned cells, and its ids round-trip.

    Args:
        size: The number of ranks.
    """
    mesh, cols = _fixture()
    part = cell_partition(np.asarray(mesh.x_cell), np.asarray(mesh.y_cell), cols, size)
    rng = np.random.default_rng(7)
    f = jnp.asarray(rng.uniform(size=mesh.n_cells))
    u = jnp.asarray(rng.normal(size=mesh.n_edges))
    whole = _edge_ops(mesh, f, u)
    coe = np.asarray(mesh.cells_on_edge)
    for r in range(size):
        lm = local_mesh(mesh, part, r)
        owned = part.owned(r)
        assert np.array_equal(lm.cells[: lm.n_owned], owned) and (lm.ring[: lm.n_owned] == 0).all()
        assert np.array_equal(lm.to_global(np.arange(lm.cells.size)), lm.cells)
        assert np.array_equal(lm.to_local(lm.cells), np.arange(lm.cells.size))
        # every edge an owned cell touches is local
        touching = np.flatnonzero(np.isin(coe, owned).any(axis=1))
        assert np.isin(touching, lm.edges).all()
        local = _edge_ops(lm.mesh, f[lm.cells], u[lm.edges])
        for name, w in whole.items():
            assert np.array_equal(np.asarray(local[name])[: lm.n_owned], np.asarray(w)[owned]), (
                f"rank {r}: {name}'s owned outputs differ on the local mesh"
            )
    # the negative control: drop one edge an owned cell reads, and the closure check must fail
    lm = local_mesh(mesh, part, 0)
    keep = np.ones(lm.edges.size, bool)
    keep[np.flatnonzero((lm.ring[np.asarray(lm.mesh.cells_on_edge)] == 0).any(axis=1))[0]] = False
    broken = dataclasses.replace(
        lm.mesh,
        cells_on_edge=np.asarray(lm.mesh.cells_on_edge)[keep],
        dv_edge=np.asarray(lm.mesh.dv_edge)[keep],
        dc_edge=np.asarray(lm.mesh.dc_edge)[keep],
    )
    bad = operators.divergence(broken, u[lm.edges[keep]])
    assert not np.array_equal(
        np.asarray(bad)[: lm.n_owned], np.asarray(whole["divergence"])[part.owned(0)]
    )
