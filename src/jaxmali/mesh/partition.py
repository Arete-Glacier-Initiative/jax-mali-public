"""The model's partition and a rank's local mesh.

N processes each run a serial JAX computation over the cells they own; the halo is explicit and
host-side, and PETSc owns the parallel matrix. This module computes the partition and the local
mesh; no operator runs here.

**The partition is the FO solve's column cut.** `solver.fo.solve` orders the FO columns along a
Hilbert curve of their (x, y) (`spatial_column_order`) and cuts them into contiguous runs of
`n_cols // size` (+1 on the first `n_cols % size`). A cell that is an FO column belongs to that
column's rank; every other cell goes where its centre falls on the same curve, keyed in the columns'
frame (their bounding box). The velocity solve and the model step then share their owned sets, so
the velocity node gets its own rows without a gather.

The curve's keys are written here because `mesh/` sits below `solver/`;
`tests/unit/test_mesh_partition.py` binds them to `spatial_column_order`'s order on the columns.

**A rank's local mesh** is its owned cells (ascending global id), then its halo rings (each
ascending), with every edge that has an endpoint at depth below `rings`. Ring 1 closes every
edge-adjacent operator in `mesh/operators.py` over the owned cells: each owned output reads only the
edges incident to the cell and their far cells. The flood fill is a global fixed point, so a
distributed one exchanges ring 1 at every hop and reduces "changed" over the world.
"""

from dataclasses import dataclass

import numpy as np

from jaxmali.mesh.mesh import Mesh

#: the curve's resolution per axis, `spatial_column_order`'s
CURVE_BITS = 16


def _spatial_keys(
    xy: np.ndarray, lo: np.ndarray, span: np.ndarray, *, curve: str = "hilbert"
) -> np.ndarray:
    """Keys of points on a space-filling curve over the frame ``[lo, lo + span]``.

    The quantisation and the curve are `solver.fo.solve.spatial_column_order`'s, so on that
    function's own points and frame (their bounding box) a stable sort of these keys is its order.
    A point outside the frame is clipped to its edge, which places it at the nearest boundary cell
    of the curve's grid.

    Args:
        xy: The points, ``(n, 2)``.
        lo: The frame's lower corner.
        span: The frame's extent per axis.
        curve: ``'hilbert'`` or ``'morton'``.

    Returns:
        One key per point.

    Raises:
        ValueError: An unknown curve.
    """
    xy = np.asarray(xy, dtype=np.float64)
    q = np.floor((xy - lo) / span * (2**CURVE_BITS - 1)).astype(np.int64)
    q = np.clip(q, 0, 2**CURVE_BITS - 1)
    x, y = q[:, 0].copy(), q[:, 1].copy()
    key = np.zeros(xy.shape[0], dtype=np.int64)
    if curve == "morton":
        for b in range(CURVE_BITS):
            key |= ((x >> b) & 1) << (2 * b + 1)
            key |= ((y >> b) & 1) << (2 * b)
    elif curve == "hilbert":
        side = 1 << (CURVE_BITS - 1)
        while side > 0:
            rx = ((x & side) > 0).astype(np.int64)
            ry = ((y & side) > 0).astype(np.int64)
            key += side * side * ((3 * rx) ^ ry)
            swap = ry == 0
            flip = swap & (rx == 1)
            x_f = np.where(flip, side - 1 - x, x)
            y_f = np.where(flip, side - 1 - y, y)
            x, y = np.where(swap, y_f, x_f), np.where(swap, x_f, y_f)
            side >>= 1
    else:
        raise ValueError(f"unknown curve {curve!r} — 'morton' or 'hilbert'")
    return key


def uniform_cut(n: int, size: int) -> np.ndarray:
    """The FO solve's per-rank column counts: ``n // size``, one more on the first ``n % size``.

    Args:
        n: The number of columns.
        size: The number of ranks.

    Returns:
        Each rank's column count.
    """
    return np.asarray([n // size + (1 if r < n % size else 0) for r in range(size)], dtype=np.int64)


@dataclass(frozen=True)
class CellPartition:
    """Every cell's owning rank, and the FO columns' order and cut it was derived from.

    ``owner`` is (n_cells,) int64 over ``size`` ranks; ``column_order`` the column ids in curve
    order; ``cols_per`` the uniform cut.
    """

    owner: np.ndarray
    size: int
    column_order: np.ndarray
    cols_per: np.ndarray

    def owned(self, rank: int) -> np.ndarray:
        """A rank's cells.

        Args:
            rank: The rank.

        Returns:
            Its cells, ascending global id.
        """
        return np.flatnonzero(self.owner == rank).astype(np.int64)


def cell_partition(
    x_cell: np.ndarray,
    y_cell: np.ndarray,
    column_cells: np.ndarray,
    size: int,
    *,
    curve: str = "hilbert",
) -> CellPartition:
    """The model's partition from the FO solve's.

    The FO columns are cut as the solve cuts them, and every other cell is placed by its key in the
    columns' frame. A column's cell gets exactly its column's rank. A non-column cell gets the rank
    whose run of column keys holds its key: the largest r with ``key >= K_r``, ``K_r`` the key of
    rank r's first column (rank 0 below ``K_1``).

    Args:
        x_cell: Cell centres' x.
        y_cell: Cell centres' y.
        column_cells: The MPAS cell of each FO column, in the solve's column numbering.
        size: The number of ranks.
        curve: The space-filling curve, as :func:`_spatial_keys` takes it.

    Returns:
        The partition.

    Raises:
        ValueError: More ranks than columns, or one cell the cell of two columns.
    """
    xy = np.column_stack([np.asarray(x_cell, np.float64), np.asarray(y_cell, np.float64)])
    cols = np.asarray(column_cells, dtype=np.int64)
    n_cols = int(cols.size)
    if size < 1 or size > n_cols:
        raise ValueError(f"cell_partition: {size} ranks over {n_cols} FO columns")
    if np.unique(cols).size != n_cols:
        raise ValueError("cell_partition: an MPAS cell is the cell of two FO columns")
    col_xy = xy[cols]
    lo = col_xy.min(axis=0)
    span = np.maximum(col_xy.max(axis=0) - lo, 1e-30)
    col_keys = _spatial_keys(col_xy, lo, span, curve=curve)
    order = np.argsort(col_keys, kind="stable").astype(np.int64)
    cols_per = uniform_cut(n_cols, size)
    first = np.concatenate([[0], np.cumsum(cols_per)[:-1]])
    rank_at = np.repeat(np.arange(size, dtype=np.int64), cols_per)
    boundary = col_keys[order[first[1:]]]
    keys = _spatial_keys(xy, lo, span, curve=curve)
    owner = np.searchsorted(boundary, keys, side="right").astype(np.int64)
    owner[cols[order]] = rank_at
    return CellPartition(owner=owner, size=size, column_order=order, cols_per=cols_per)


@dataclass(frozen=True)
class LocalMesh:
    """A rank's local mesh.

    ``cells`` are global ids: the ``n_owned`` owned first, ascending, then each halo ring,
    ascending. ``ring`` is each local cell's depth (0 owned, k the k-th ring), ``edges`` the global
    edge ids, ascending, and ``mesh`` the local `Mesh`, its ``cells_on_edge`` in local ids and
    every geometric array gathered.
    """

    rank: int
    cells: np.ndarray
    n_owned: int
    ring: np.ndarray
    edges: np.ndarray
    mesh: Mesh

    def to_global(self, local_ids: np.ndarray) -> np.ndarray:
        """Global ids of local cells.

        Args:
            local_ids: Local cell ids.

        Returns:
            Their global ids.
        """
        return self.cells[np.asarray(local_ids, dtype=np.int64)]

    def to_local(self, global_ids: np.ndarray) -> np.ndarray:
        """Local ids of cells this rank holds.

        Args:
            global_ids: Global cell ids.

        Returns:
            Their local ids.

        Raises:
            KeyError: A cell this rank does not hold.
        """
        g = np.asarray(global_ids, dtype=np.int64)
        perm = np.argsort(self.cells, kind="stable").astype(np.int64)
        held = self.cells[perm]
        pos = np.minimum(np.searchsorted(held, g), held.size - 1)
        if not np.array_equal(held[pos], g):
            missing = np.setdiff1d(g, self.cells)[:8]
            raise KeyError(f"rank {self.rank} holds none of {missing} (local mesh)")
        return perm[pos]


def local_mesh(mesh: Mesh, part: CellPartition, rank: int, *, rings: int = 1) -> LocalMesh:
    """A rank's local mesh with its halo rings by edge adjacency.

    It carries every edge with an endpoint at depth below ``rings``, so ring 1 carries exactly the
    edges an owned cell's edge-adjacent operators read.

    Args:
        mesh: The global mesh.
        part: The partition.
        rank: The rank.
        rings: The number of halo rings.

    Returns:
        The local mesh.

    Raises:
        ValueError: Fewer than one ring.
        AssertionError: An edge reaches past the outermost ring.
    """
    if rings < 1:
        raise ValueError("local_mesh: a local mesh needs at least one halo ring")
    coe = np.asarray(mesh.cells_on_edge, dtype=np.int64)
    n = int(np.asarray(mesh.area_cell).shape[0])
    depth = np.full(n, -1, dtype=np.int64)
    depth[part.owner == rank] = 0
    for k in range(1, rings + 1):
        inner = depth[coe] == k - 1
        reach = np.concatenate([coe[inner[:, 0], 1], coe[inner[:, 1], 0]])
        depth[reach[depth[reach] < 0]] = k
    near = (depth[coe] >= 0) & (depth[coe] < rings)
    edges = np.flatnonzero(near.any(axis=1)).astype(np.int64)
    cells = np.concatenate([np.flatnonzero(depth == k) for k in range(rings + 1)]).astype(np.int64)
    local_of = np.full(n, -1, dtype=np.int64)
    local_of[cells] = np.arange(cells.size, dtype=np.int64)
    lcoe = local_of[coe[edges]]
    if (lcoe < 0).any():  # an edge reaching past the outermost ring: the closure is broken
        raise AssertionError(f"local_mesh: rank {rank}'s edges reach cells outside its rings")
    lm = Mesh(
        cells_on_edge=np.ascontiguousarray(lcoe.astype(np.asarray(mesh.cells_on_edge).dtype)),
        area_cell=np.asarray(mesh.area_cell)[cells],
        dv_edge=np.asarray(mesh.dv_edge)[edges],
        dc_edge=np.asarray(mesh.dc_edge)[edges],
        x_cell=np.asarray(mesh.x_cell)[cells],
        y_cell=np.asarray(mesh.y_cell)[cells],
        interior_cell_mask=np.asarray(mesh.interior_cell_mask)[cells],
    )
    return LocalMesh(
        rank=rank,
        cells=cells,
        n_owned=int((depth == 0).sum()),
        ring=depth[cells],
        edges=edges,
        mesh=lm,
    )
