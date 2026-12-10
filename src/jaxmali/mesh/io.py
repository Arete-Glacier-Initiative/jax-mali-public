"""Read an MPAS grid file into the model's `Mesh` and the fields a run starts from.

The grid files are the ones MALI reads, a COMPASS case's ``landice_grid.nc`` among them, so a run
shares MALI's discretization. MPAS stores 1-based indices with 0 for no cell; they become 0-based
here.

Only interior edges, those with two cells, enter the `Mesh`. An edge with one cell (a
``cellsOnEdge`` entry of 0) is dropped, so the model's domain boundary is closed, as in
`jaxmali.mesh.synthetic`: no flux crosses it. MALI's is not: it sets a boundary edge's dynamic bit
where its one cell holds dynamic ice (``mpas_li_mask.F:655-686``) and carries that edge's flux.
``interior_cell_mask`` marks the cells all of whose edges (``nEdgesOnCell``) are interior.
"""

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import xarray as xr

from jaxmali.mesh.mesh import Mesh

if TYPE_CHECKING:
    from jaxmali.mesh.fem import EdgeInterp


def load_mpas_mesh(path: str) -> Mesh:
    """Read a planar MPAS grid file into a `Mesh`.

    Rejects connectivity that wraps. ``mesh/operators.py`` reads no coordinates (``grad_edge``
    divides by ``dc_edge``), but ``solver/mali/dofmap.build_edge_interp`` forms cell-centre and
    vertex coordinate differences, so an edge across a periodic seam would get a spurious normal and
    midpoint. A wrapped edge's cell-centre distance disagrees with its ``dcEdge`` by O(1) relative,
    where a non-wrapping mesh agrees to roundoff. The ``is_periodic`` attribute is not the test:
    compass's MISMIP+ grid declares ``is_periodic = YES`` with both periods set, yet stores
    non-wrapping connectivity with a real perimeter.

    Args:
        path: The grid file.

    Returns:
        The mesh: its interior edges with their lengths, the cells' areas and centres, and which
        cells keep every edge.

    Raises:
        NotImplementedError: For a spherical mesh, or one whose connectivity wraps.
        ValueError: Where ``cellsOnEdge`` names a cell the file does not hold.
    """
    with xr.open_dataset(path) as ds:
        if str(ds.attrs.get("on_a_sphere", "NO")).strip().upper() == "YES":
            raise NotImplementedError(f"{path}: spherical meshes not supported (planar only)")

        cells_on_edge = np.asarray(ds["cellsOnEdge"].values, dtype=np.int64)  # 1-based; 0 = none
        area_cell = np.asarray(ds["areaCell"].values, dtype=np.float64)
        dv_edge = np.asarray(ds["dvEdge"].values, dtype=np.float64)
        dc_edge = np.asarray(ds["dcEdge"].values, dtype=np.float64)
        x_cell = np.asarray(ds["xCell"].values, dtype=np.float64)
        y_cell = np.asarray(ds["yCell"].values, dtype=np.float64)
        n_edges_on_cell = np.asarray(ds["nEdgesOnCell"].values, dtype=np.int64)

    n_cells = area_cell.shape[0]
    # Out-of-range indices would be silently clipped by JAX gather/scatter downstream, so
    # a corrupt file must fail here, not corrupt results later.
    if cells_on_edge.min() < 0 or cells_on_edge.max() > n_cells:
        raise ValueError(f"{path}: cellsOnEdge outside [0, nCells={n_cells}]")

    interior_edge, cells_on_edge = _interior_edges(cells_on_edge, dc_edge, x_cell, y_cell, path)

    interior_edges_per_cell = np.bincount(cells_on_edge.ravel(), minlength=n_cells)
    interior_cell_mask = interior_edges_per_cell == n_edges_on_cell

    return Mesh(
        cells_on_edge=jnp.asarray(cells_on_edge, dtype=jnp.int32),
        area_cell=jnp.asarray(area_cell),
        dv_edge=jnp.asarray(dv_edge[interior_edge]),
        dc_edge=jnp.asarray(dc_edge[interior_edge]),
        x_cell=jnp.asarray(x_cell),
        y_cell=jnp.asarray(y_cell),
        interior_cell_mask=jnp.asarray(interior_cell_mask),
    )


def _interior_edges(
    cells_on_edge: np.ndarray,
    dc_edge: np.ndarray,
    x_cell: np.ndarray,
    y_cell: np.ndarray,
    path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """The edges with two cells, and their cells 0-based; a mesh whose connectivity wraps refused.

    Args:
        cells_on_edge: Each file edge's two cells, 1-based, 0 for none.
        dc_edge: Each file edge's ``dcEdge``.
        x_cell: The cells' x coordinates.
        y_cell: The cells' y coordinates.
        path: The grid file, for the refusal.

    Returns:
        Which file edges are interior, and those edges' two cells, 0-based.

    Raises:
        NotImplementedError: Where an interior edge's cell-centre distance disagrees with its
            ``dcEdge``.
    """
    interior_edge = (cells_on_edge[:, 0] > 0) & (cells_on_edge[:, 1] > 0)
    cells_on_edge = cells_on_edge[interior_edge] - 1  # 0-based

    # Wrapped connectivity (see the docstring), tested directly rather than through the is_periodic
    # attribute.
    c0, c1 = cells_on_edge[:, 0], cells_on_edge[:, 1]
    dc = dc_edge[interior_edge]
    span = np.hypot(x_cell[c1] - x_cell[c0], y_cell[c1] - y_cell[c0])
    wrapped = (dc > 0) & (np.abs(span - dc) > 1e-9 * dc)
    if wrapped.any():
        raise NotImplementedError(
            f"{path}: {int(wrapped.sum())} of {len(dc)} interior edges wrap "
            "(cell-centre distance disagrees with dcEdge) — coordinate-based "
            "interpolation in solver/mali/dofmap.build_edge_interp would be wrong on them"
        )
    return interior_edge, cells_on_edge


def file_edge_map(path: str) -> np.ndarray:
    """Each mesh edge's position in the file's ``nEdges`` dimension.

    The mesh keeps the interior edges in the file's order (`load_mpas_mesh`). File layout is the
    adapter's concern, not the mesh pytree's.

    Args:
        path: The grid file.

    Returns:
        The file index of each interior edge, in order.
    """
    with xr.open_dataset(path) as ds:
        cells_on_edge = np.asarray(ds["cellsOnEdge"].values, dtype=np.int64)
    interior_edge = (cells_on_edge[:, 0] > 0) & (cells_on_edge[:, 1] > 0)
    return np.flatnonzero(interior_edge).astype(np.int32)


def edge_field_on_mesh(
    field: "xr.DataArray | np.ndarray", file_map: np.ndarray
) -> "xr.DataArray | np.ndarray":
    """A field over the file's edges, taken onto the mesh's edges.

    Args:
        field: An xarray ``DataArray``, taken along its ``nEdges`` dimension, or an array whose
            leading axis is the file's edges.
        file_map: Each mesh edge's file index (`file_edge_map`).

    Returns:
        The field at the mesh's edges, of the type given.
    """
    index = np.asarray(file_map)
    if hasattr(field, "isel"):
        return field.isel(nEdges=index)
    return np.asarray(field)[index]


def edge_projection_from_file(path: str) -> "EdgeInterp":
    """The model's nodal-to-edge projection geometry, read from an MPAS grid file.

    The one file-reading wrapper over `jaxmali.mesh.fem.edge_projection`, which the MALI adapter's
    ``dofmap.build_edge_interp`` and the owned FO backend both read.

    Args:
        path: The grid file.

    Returns:
        The projection's geometry.
    """
    import netCDF4

    from jaxmali.mesh import fem

    with netCDF4.Dataset(path) as ds:
        return fem.edge_projection(
            ds["xCell"][:].filled(np.nan),
            ds["yCell"][:].filled(np.nan),
            ds["xVertex"][:].filled(np.nan),
            ds["yVertex"][:].filled(np.nan),
            ds["cellsOnEdge"][:].filled(0) - 1,
            ds["verticesOnEdge"][:].filled(0) - 1,
            ds["cellsOnVertex"][:].filled(0) - 1,
        )


def initial_thickness_from_grid(path: str) -> np.ndarray:
    """``thickness`` at record 0, the prognostic field a run starts from.

    An MPAS grid file carries ``Time`` as an unlimited dimension with a single record, the run's
    initial condition. A file with more records is a restart, which enters elsewhere.

    Args:
        path: The grid file.

    Returns:
        The thickness of each cell, in metres.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        return np.asarray(ds["thickness"][0]).astype(np.float64)


def layer_fractions_from_grid(path: str) -> np.ndarray:
    """``layerThicknessFractions``, the grid's vertical layering, as written.

    Each layer that needs it reads the file itself: the thermal column solve, the transport, the
    output record's weighting, and the SIA solver's no-slip profile (``mpas_li_sia.F:317-328``). It
    raises where other readers return ``None``: a grid file without it cannot drive a vertical
    profile.

    Args:
        path: The grid file.

    Returns:
        Each layer's fraction of the column, top first.

    Raises:
        NotImplementedError: Where the file carries no ``layerThicknessFractions``.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        if "layerThicknessFractions" not in ds.variables:
            raise NotImplementedError(
                f"{path} carries no layerThicknessFractions — a vertical velocity "
                "profile has no layering to accumulate over. A depth-averaged "
                "consumer wants one of the optional readers instead"
            )
        return np.asarray(ds["layerThicknessFractions"][:]).squeeze().astype(np.float64)
