"""MPAS Voronoi mesh as a JAX pytree.

The mesh mirrors MPAS's native data structures (the connectivity MALI uses): cells are
Voronoi polygons, edges carry fluxes between cell pairs. All index arrays are 0-based
internally (MPAS files are 1-based; conversion happens in :mod:`jaxmali.mesh.io`).

Conventions
-----------
- ``cells_on_edge[e] = (c0, c1)``: the edge normal points from ``c0`` to ``c1``; a positive
  edge-normal velocity/flux is flow from ``c0`` into ``c1``.
- Only edges with two valid cells are stored for now (interior edges). Domain boundaries are
  therefore implicit no-flux. Real MPAS meshes with boundary edges (``cellsOnEdge`` entry of
  0) are handled at load time in :mod:`jaxmali.mesh.io`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax

if TYPE_CHECKING:
    import numpy as np


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Mesh:
    """Frozen pytree of MPAS mesh connectivity and geometry.

    All spatial operators are pure functions ``f(mesh, field)`` in
    :mod:`jaxmali.mesh.operators`; nothing else may touch the index arrays directly.
    """

    # Connectivity, int32
    cells_on_edge: "jax.Array | np.ndarray"  # (n_edges, 2), 0-based; normal points [ :,0] -> [:,1]
    # The file-edge map (each kept edge's position in the file's nEdges dimension) is a file-layout
    # concern: it lives with the adapter, `jaxmali.mesh.io.file_edge_map(grid_path)`, not in this
    # pytree.

    # Geometry, float64 or float32
    area_cell: "jax.Array | np.ndarray"  # (n_cells,) Voronoi cell area
    dv_edge: "jax.Array | np.ndarray"  # (n_edges,) edge length (Voronoi edge)
    dc_edge: "jax.Array | np.ndarray"  # (n_edges,) distance between the two cell centers
    x_cell: "jax.Array | np.ndarray"  # (n_cells,)
    y_cell: "jax.Array | np.ndarray"  # (n_cells,)

    # Masks
    interior_cell_mask: "jax.Array | np.ndarray"  # (n_cells,) bool: full complement of edges

    @property
    def n_cells(self) -> int:
        """The number of cells."""
        return self.area_cell.shape[0]

    @property
    def n_edges(self) -> int:
        """The number of edges the mesh stores, the interior ones."""
        return self.dv_edge.shape[0]
