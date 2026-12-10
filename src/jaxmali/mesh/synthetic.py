"""Synthetic planar meshes in MPAS conventions, for tests and examples.

A regular square lattice is a valid (degenerate-hexagon) Voronoi tessellation: cells are squares of
side ``dx``, edges connect lattice neighbors, ``dv_edge = dc_edge = dx``, ``area_cell = dx**2``.
Unit tests stay exact (divergence and gradient identities hold to machine precision) while
exercising the same gather/scatter machinery as a real MPAS mesh. Nothing downstream assumes
squares.
"""

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from jaxmali.mesh.mesh import Mesh

if TYPE_CHECKING:
    from jaxmali.parameterizations.extent import MaskAdjacency


def synthetic_planar_mesh(nx: int, ny: int, dx: float = 1.0) -> Mesh:
    """Square-lattice Voronoi mesh with implicit no-flux domain boundary.

    Cell index = ``iy * nx + ix``. Edge normals point +x (between horizontal neighbors) or
    +y (between vertical neighbors), i.e. from ``cells_on_edge[:,0]`` to ``[:,1]``.

    Args:
        nx: Cells along x.
        ny: Cells along y.
        dx: Cell side [m].

    Returns:
        The mesh, its interior cells those with all four neighbours.
    """
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))  # (ny, nx); ravel order = iy*nx+ix

    edges = []
    # +x edges: (ix, iy) -> (ix+1, iy)
    for y in range(ny):
        for x in range(nx - 1):
            edges.append((y * nx + x, y * nx + x + 1))
    # +y edges: (ix, iy) -> (ix, iy+1)
    for y in range(ny - 1):
        for x in range(nx):
            edges.append((y * nx + x, (y + 1) * nx + x))
    cells_on_edge = np.asarray(edges, dtype=np.int32)

    n_cells = nx * ny
    n_edges = cells_on_edge.shape[0]

    # Interior cells have all 4 neighbors.
    interior = (ix > 0) & (ix < nx - 1) & (iy > 0) & (iy < ny - 1)

    return Mesh(
        cells_on_edge=jnp.asarray(cells_on_edge),
        area_cell=jnp.full((n_cells,), dx * dx),
        dv_edge=jnp.full((n_edges,), dx),
        dc_edge=jnp.full((n_edges,), dx),
        x_cell=jnp.asarray((ix.ravel() + 0.5) * dx),
        y_cell=jnp.asarray((iy.ravel() + 0.5) * dx),
        interior_cell_mask=jnp.asarray(interior.ravel()),
    )


def uniform_flow_on_edges(mesh: Mesh, vx: float, vy: float) -> jnp.ndarray:
    """Edge-normal component of a uniform velocity ``(vx, vy)`` on a planar mesh.

    Uses edge orientation inferred from cell-center geometry, so it works for any planar
    :class:`Mesh` — synthetic or loaded via :func:`jaxmali.mesh.io.load_mpas_mesh`.

    Args:
        mesh: A planar mesh.
        vx: The velocity's x component.
        vy: The velocity's y component.

    Returns:
        The normal component on each edge, from its first cell to its second.
    """
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    nx_hat = (mesh.x_cell[c1] - mesh.x_cell[c0]) / mesh.dc_edge
    ny_hat = (mesh.y_cell[c1] - mesh.y_cell[c0]) / mesh.dc_edge
    return vx * nx_hat + vy * ny_hat


def synthetic_mask_adjacency(mesh: Mesh) -> "MaskAdjacency":
    """Build a test mesh's mask adjacency from its ``cells_on_edge``.

    The result is a :class:`~jaxmali.parameterizations.extent.MaskAdjacency`. Each cell's
    neighbours are the far ends of its incident edges. On a production grid this matches
    ``extent.load_mask_adjacency`` cell for cell.

    It cannot reproduce MPAS's boundary pad slots, which is why production loads the adjacency from
    the file. MPAS pads a boundary cell's ``cellsOnCell`` with a pad slot and counts it in
    ``nEdgesOnCell``, and ``mali_masks`` reads it unguarded: the slot carries bed 0 and mask 0, an
    open-ocean neighbour that can demote the cell. A culled edge set does not record those slots.
    ``cells_on_vertex`` cannot be reconstructed and is empty here; it feeds only the vertex mask,
    which the front processes never read.

    Args:
        mesh: A mesh whose ``cells_on_edge`` lists each edge's two cells.

    Returns:
        Each cell's neighbours, padded with ``n_cells``, and the edge list with its boundary slots
        mapped to ``n_cells``.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import MaskAdjacency

    coe = _np.asarray(mesh.cells_on_edge)
    n = int(mesh.n_cells)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in coe:
        a, b = int(a), int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            if b not in nbrs[a]:
                nbrs[a].append(b)
            if a not in nbrs[b]:
                nbrs[b].append(a)
    max_edges = max((len(x) for x in nbrs), default=1) or 1
    coc = _np.full((n, max_edges), n, dtype=_np.int64)
    for i, x in enumerate(nbrs):
        coc[i, : len(x)] = x
    return MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=_np.array([len(x) for x in nbrs], dtype=_np.int64),
        cells_on_cell=coc,
        cells_on_vertex=_np.zeros((0, 3), dtype=_np.int64),
        cells_on_edge=_np.where(coe < 0, n, coe).astype(_np.int64),
    )
