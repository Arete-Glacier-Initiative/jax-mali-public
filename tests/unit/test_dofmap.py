"""The dofmap's links on a two-edge grid: MALI's nodal->edge interpolation P and the FEM cells.

P's fidelity against MALI's own outputs is `tests/benchmarks/test_dofmap_fidelity.py`.
"""

import pathlib

import netCDF4
import numpy as np
import pytest

from jaxmali.solver.mali import dofmap


@pytest.fixture()
def grid_path(tmp_path: pathlib.Path) -> str:
    """Write a grid of four cells around one interior edge of a regular dual mesh.

    The mesh is equilateral, and a second, degenerate boundary edge must come out invalid.

    Args:
        tmp_path: Where the grid file is written.

    Returns:
        The grid file's path.
    """
    path = str(tmp_path / "grid.nc")
    h = np.sqrt(3.0) / 2
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", 4)
        ds.createDimension("nEdges", 2)
        ds.createDimension("nVertices", 2)
        ds.createDimension("TWO", 2)
        ds.createDimension("vertexDegree", 3)
        var = ds.createVariable("xCell", "f8", ("nCells",))
        var[:] = [0.0, 1.0, 0.5, 0.5]
        var = ds.createVariable("yCell", "f8", ("nCells",))
        var[:] = [0.0, 0.0, h, -h]
        var = ds.createVariable("xVertex", "f8", ("nVertices",))
        var[:] = [0.5, 0.5]
        var = ds.createVariable("yVertex", "f8", ("nVertices",))
        var[:] = [1 / (2 * np.sqrt(3.0)), -1 / (2 * np.sqrt(3.0))]  # circumcenters
        var = ds.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))
        var[:] = [[1, 2], [3, 0]]  # 1-based; second edge misses a cell
        var = ds.createVariable("verticesOnEdge", "i4", ("nEdges", "TWO"))
        var[:] = [[1, 2], [1, 0]]
        var = ds.createVariable("cellsOnVertex", "i4", ("nVertices", "vertexDegree"))
        var[:] = [[1, 2, 3], [1, 2, 4]]
    return path


def test_regular_edge_reduces_to_two_cell_mean(grid_path: str) -> None:
    """A regular interior edge is its two cells' mean, and the degenerate edge is invalid.

    Args:
        grid_path: The two-edge grid file.
    """
    interp = dofmap.build_edge_interp(grid_path)
    assert list(interp.valid) == [True, False]
    np.testing.assert_allclose(interp.normal[0], [1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(sorted(interp.bary[0]), [0.0, 0.5, 0.5], atol=1e-15)


def test_fem_vertex_cells_are_cells_of_dynamic_vertices(grid_path: str) -> None:
    # vertex 0 dynamic (bit 2), vertex 1 not: the FEM cells are vertex 0's cells.
    """The FEM cells are the cells of the dynamic vertices.

    Args:
        grid_path: The two-edge grid file.
    """
    cells = dofmap.fem_vertex_cells(grid_path, np.array([2, 1]))
    np.testing.assert_array_equal(cells, [0, 1, 2])
