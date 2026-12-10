"""Albany FEM dof <-> MPAS cell and edge mapping, for reading Albany's files.

MALI's velocity output is depth-averaged edge-normal velocity ``u_out = A'.P.x``: ``x`` is Albany's
FEM solution (2 dofs per node; FEM nodes are MPAS cell centres, extruded through
``n_ifaces = n_layers + 1`` interface levels), ``P`` is MALI's nodal->edge interpolation
(``Interface_velocity_solver.cpp:859-975``), and ``A'`` is the interface-pair-mean + layer-fraction
collapse (:func:`jaxmali.solver.mali.adapter.forward_layer_velocities`).

This module holds ``P``'s geometry (:func:`build_edge_interp`, applied by ``apply_edge_interp``),
the cells that are FEM-mesh vertices (:func:`fem_vertex_cells`: MALI builds one FEM triangle per
dynamic vertex; ``Interface_velocity_solver.cpp:597-654`` numbers the triangles' cells by their
global cell id), and the reader of Albany's MatrixMarket arrays (:func:`read_mm_array`), which the
assembly gates read.
"""

import netCDF4
import numpy as np

from jaxmali.mesh import fem as _fem

_DYNAMIC_ICE_BIT = 2  # li_mask_ValueDynamicIce (MALI mpas_li_mask.F)
# The nodal->edge projection is the model's output-convention rule, written once in mesh/fem.py;
# this module keeps the public name and the file-reading adapter over it.
apply_edge_interp = _fem.apply_edge_projection


def build_edge_interp(grid_path: str) -> _fem.EdgeInterp:
    """Geometry of MALI's nodal->edge interpolation, from the MPAS grid file.

    It delegates to ``mesh.io.edge_projection_from_file``, the one reader.

    Args:
        grid_path: The MPAS grid file.

    Returns:
        The interpolation's geometry.
    """
    from jaxmali.mesh.io import edge_projection_from_file

    return edge_projection_from_file(grid_path)


def fem_vertex_cells(grid_path: str, vertex_mask: np.ndarray) -> np.ndarray:
    """Sorted 0-based ids of the cells that are FEM-mesh vertices.

    The file-reading adapter over the one FE-vertex rule (``mesh.fem.fem_vertex_cells``: cells of
    the triangle-forming vertices, the rule Albany implements).

    Args:
        grid_path: The MPAS grid file.
        vertex_mask: MALI's ``vertexMask`` at the solve's state.

    Returns:
        The cell ids.
    """
    from jaxmali.mesh import fem as _fem

    with netCDF4.Dataset(grid_path) as ds:
        cells_on_vertex = ds["cellsOnVertex"][:].filled(0).astype(np.int64) - 1
        n_cells = ds.dimensions["nCells"].size
    return _fem.fem_vertex_cells(
        cells_on_vertex, vertex_mask, dynamic_bit=_DYNAMIC_ICE_BIT, n_cells=n_cells
    )


def read_mm_array(path: str) -> np.ndarray:
    """Values of a MatrixMarket dense-array file (one column).

    The fork's sensitivity export writes them (``dgdp_*`` and ``*_map`` files).

    Args:
        path: The file.

    Returns:
        The values.
    """
    with open(path) as f:
        rows = [line.strip() for line in f if line.strip() and not line.startswith("%")]
    n = int(rows[0].split()[0])
    return np.array([float(v) for v in rows[1 : 1 + n]])
