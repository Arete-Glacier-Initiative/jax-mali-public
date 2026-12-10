"""FEM grid construction: the MPAS dual triangulation, culled and extruded to wedges.

FEM grid construction: the MPAS dual triangulation, culled to dynamic ice, extruded to wedge
columns.

This is the construction MALI's interface performs before every Albany solve
(``Interface_velocity_solver.cpp``: ``velocity_solver_compute_2d_grid`` :354-725,
``velocity_solver_extrude_3d_grid`` :727-768), reproduced so the owned solver's per-solve dynamic
grid is ours to build. Statement for statement:

- one FE triangle per MPAS vertex carrying dynamic ice, in vertex-index order; its three FE vertices
  are the vertex's ``cellsOnVertex`` cells, with vertices 1 and 2 swapped when the signed area (on
  raw xCell/yCell) is negative (:698-712, CCW orientation);
- the FE vertex set is every cell touching a dynamic vertex, in cell-index order (:607-643,
  ``fCellToVertex``);
- boundary edges are MPAS edges with at least one adjacent triangle where the other is missing
  (:492-530); the ice-margin subset (the lateral-BC sideset) requires an adjacent cell that is
  neither dynamic nor level-0 Dirichlet-masked (:577-587);
- Dirichlet nodes come from the per-(cell, interface) mask with the vertical reversed (:659-668:
  file interface ``il`` → FEM level ``nLayers − il``, bottom-first);
- the extrusion puts node (cell, level) at
  ``z = elev + (levelsNormalizedThickness[level] − 1) · thick`` [km] (``Interface.cpp:208``), with
  ``levelsNormalizedThickness`` the cumsum of the file's ``layerThicknessFractions`` reversed to
  bottom-first (:727-740). z is traced: differentiable in the (elevation, thickness) columns, which
  makes the FEM geometry a function of the model state.

Wedge connectivity is ``[b0, b1, b2, t0, t1, t2]`` per (triangle, layer) in the triangle's
(post-swap) vertex order, as ``IceSheet.exo``'s ``connect1``. Element and node numbering here is
local (layer-major); Albany's global gid convention (``il·stride + cell``) stays in ``solver/fo``.

The FEM<->MPAS transfer maps live here too: the nodal->edge projection is the model's
output-convention rule, MALI's ``get_prism_velocity_on_FEdges``, consumed by every velocity solver
that produces the model's ``u_edge`` (the MALI adapter's pullback and the owned FO solver's
forward), so it is written once here and ``solver/mali/dofmap`` delegates. The mask rules and the
margin and extension field semantics are `parameterizations/extent.py`'s; this module consumes their
outputs.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike


class DualTopology(NamedTuple):
    """Static MPAS arrays the construction needs, 0-based, numpy.

    Invalid entries (file value 0) are -1.

    """

    x_cell: np.ndarray  # (n_cells,) [m] — raw MPAS coordinates
    y_cell: np.ndarray  # (n_cells,)
    cells_on_vertex: np.ndarray  # (n_vertices, 3)
    cells_on_edge: np.ndarray  # (n_edges, 2)
    vertices_on_edge: np.ndarray  # (n_edges, 2)


class FemGrid(NamedTuple):
    """The constructed wedge grid, local numbering.

    The constructed wedge grid, local numbering (node = level·n_columns + column, element =
    layer·n_triangles + triangle — layer-major, the exo file's own prism order).
    """

    coords: jax.Array  # (n_nodes, 3) [km]; z traced in (elev, thick)
    conn: np.ndarray  # (n_elems, 6) wedge6, local node ids
    node_cell: np.ndarray  # (n_nodes,) MPAS cell of each node's column
    node_level: np.ndarray  # (n_nodes,) FEM level, 0 = bottom
    columns: np.ndarray  # (n_columns,) MPAS cells that are FE vertices, sorted
    tri_cells: np.ndarray  # (n_triangles, 3) MPAS cells, post-swap order
    tri_vertex: np.ndarray  # (n_triangles,) source MPAS vertex
    basal_elems: np.ndarray  # layer-0 elements
    lateral_elems: np.ndarray  # (n_margin_sides,) elements with a margin quad
    lateral_sides: np.ndarray  # (n_margin_sides,) exo side id 1..3
    dirichlet_nodes: np.ndarray  # local node ids
    # Fixed capacity. The grid may be built over a superset of the dynamic triangles so its shape
    # stops moving with the active set. `elem_weight` is 1.0 on the elements the culled build would
    # have had and 0.0 on the padding; at 0/1 the assembled answer is bitwise the culled one, and
    # the smooth front variant makes the same weight fractional, which is where the marine-margin
    # gradient comes from. `node_real` is the culled build's node set, which makes an index-keyed
    # comparison meaningful across two numberings. None when there is no padding, and that matters:
    # "padded with every weight 1" and "not padded" are the same arithmetic and a different graph. A
    # weight multiply and a guarded denominator are value-exact but add reverse-mode nodes, which
    # move the `temperature` adjoint at the 1e-11 level while the Jacobian blocks stay bitwise. So
    # the unpadded grid must be graph-identical, and `None` is how the assembly knows to emit
    # nothing at all.
    elem_weight: "np.ndarray | jax.Array | None"  # (n_elems,) 1.0 real / 0.0 padded
    node_real: np.ndarray | None  # (n_nodes,) bool — in the culled build's node set
    lateral_weight: "np.ndarray | jax.Array | None"  # (n_margin_sides,) 1.0 real / 0.0 padded
    # (n_nodes,) constraint weight in [0, 1]: 1.0 where no real element touches the node, 0.0 where
    # one does. The row is `w*u + (1-w)*F(u)`, so w = 1 is a homogeneous Dirichlet row and w = 0 a
    # free one, and the set no longer moves with the active set (it keys the solver context).
    node_constraint: np.ndarray | None


def fem_triangle_vertices(
    cells_on_vertex: np.ndarray, vertex_mask: np.ndarray, *, dynamic_bit: int, n_cells: int
) -> np.ndarray:
    """The FE-triangle rule, written once.

    An MPAS vertex forms a FEM triangle iff it carries dynamic ice and its ``cellsOnVertex`` row is
    fully valid; the build's ``changeTrianglesOwnership`` path skips invalid-cell vertices
    (``Interface_velocity_solver.cpp:26,395-412``; MISMIP's channel walls). Consumed by
    :func:`build_fem_grid` and, via ``solver/mali/dofmap.fem_vertex_cells``, by the gates that read
    Albany's files: one rule, two solvers.

    Args:
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based (negative: none), ``(n_vertices, 3)``.
        vertex_mask: MALI's vertex mask words (``extent.mali_masks``).
        dynamic_bit: MALI's dynamic-ice bit in the mask words.
        n_cells: The number of cells.

    Returns:
        The MPAS vertices that form FEM triangles.
    """
    dyn = (np.asarray(vertex_mask).astype(np.int64) & dynamic_bit) != 0
    cov = np.asarray(cells_on_vertex).astype(np.int64)
    valid = ((cov >= 0) & (cov < n_cells)).all(axis=1)
    return np.flatnonzero(dyn & valid)


def sorted_unique(a: np.ndarray) -> np.ndarray:
    """The sorted unique values of an integer array.

    ``np.unique(a)`` for a 1-D integer array, skipped when the array already is sorted and
    unique.

    Bitwise identical (`np.unique` returns the sorted unique values, which is the array itself when
    `np.diff(a) > 0` everywhere), and the check is about 250x cheaper than the sort it guards. Every
    producer of a vertex or cell set in this module is already `np.flatnonzero` or `np.unique`, so
    the fast path is the one production takes; the slow path stays for a caller that hands over
    something else.

    Args:
        a: The integer array.

    Returns:
        Its sorted unique values.
    """
    a = np.asarray(a)
    if a.ndim == 1 and a.size and bool(np.all(np.diff(a) > 0)):
        return a
    return np.unique(a)


def fem_vertex_cells(
    cells_on_vertex: np.ndarray, vertex_mask: np.ndarray, *, dynamic_bit: int, n_cells: int
) -> np.ndarray:
    """The FE-vertex cells, Albany's vertexToFCell set.

    The FE-vertex cells: the triangles' cells, sorted unique, Albany's ``vertexToFCell`` set
    (``Interface_velocity_solver.cpp:607-643``: cells touching a triangle-forming vertex).

    Args:
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based (negative: none), ``(n_vertices, 3)``.
        vertex_mask: MALI's vertex mask words (``extent.mali_masks``).
        dynamic_bit: MALI's dynamic-ice bit in the mask words.
        n_cells: The number of cells.

    Returns:
        The cells of the FEM triangles.
    """
    tri_v = fem_triangle_vertices(
        cells_on_vertex, vertex_mask, dynamic_bit=dynamic_bit, n_cells=n_cells
    )
    return np.unique(np.asarray(cells_on_vertex).astype(np.int64)[tri_v])


def normalized_interfaces(layer_thickness_fractions: np.ndarray) -> np.ndarray:
    """The normalized level thicknesses from the bed to the surface.

    ``levelsNormalizedThickness``: cumsum of the file's (top-first)
    layer fractions reversed to bottom-first, 0 at the bed, 1 at the
    surface (``Interface_velocity_solver.cpp:731-741``).

    Args:
        layer_thickness_fractions: The layer thickness fractions, top first.

    Returns:
        The interfaces' normalized heights, from the bed (0) to the surface (1).
    """
    ratios = np.asarray(layer_thickness_fractions, dtype=np.float64)[::-1]
    out = np.zeros(ratios.size + 1)
    # The interface accumulates with += in level order; np.cumsum matches.
    out[1:] = np.cumsum(ratios)
    return out


def extrude_node_coords(
    topo: "DualTopology",
    node_cell: "np.ndarray",
    node_level: "np.ndarray",
    lnt: "np.ndarray",
    thickness_km: "ArrayLike",
    elevation_km: "ArrayLike",
) -> "jax.Array":
    """The wedge extrusion's traced half.

    Node (x, y, z) in km from the per-column geometry, at a fixed node structure.

    One definition, two callers: :func:`build_fem_grid` (which discovers the structure) and the
    owned solver's adjoint, which re-evaluates the same geometry as a function of (thickness, bed)
    with the structure held. The masks are a staircase and carry no derivative, as in the forward.

    Args:
        topo: The dual mesh's topology.
        node_cell: Each node's cell.
        node_level: Each node's level.
        lnt: The normalized interfaces (``normalized_interfaces``).
        thickness_km: The extended ice thickness per cell [km], traced.
        elevation_km: The extended upper-surface elevation per cell [km], traced.

    Returns:
        The nodes' coordinates, ``(n_nodes, 3)`` [km].
    """
    thick = jnp.asarray(thickness_km)[node_cell]
    elev = jnp.asarray(elevation_km)[node_cell]
    z = elev + (jnp.asarray(lnt)[node_level] - 1.0) * thick
    xy = np.stack([topo.x_cell[node_cell], topo.y_cell[node_cell]], 1) / 1000.0
    return jnp.concatenate([jnp.asarray(xy), z[:, None]], axis=1)


def capacity_one_ring(
    cells_on_vertex: np.ndarray, vertex_mask: np.ndarray, *, dynamic_bit: int, n_cells: int
) -> np.ndarray:
    """A capacity vertex set: the dynamic triangles plus their one-ring.

    The one ring is the conservative choice: it is correct for any finite step whatever the ramp
    does at zero, which the tighter constructions (the per-step margin ring, the trajectory union)
    are not, at several times their element count. It is used where a gate wants the set that cannot
    be too small, not the cheapest one.

    Built from `cellsOnVertex` alone: the dynamic vertices' cells, then every vertex touching one of
    them. No state beyond the mask, so it is a pure function of the inputs the cull already has.

    Args:
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based (negative: none), ``(n_vertices, 3)``.
        vertex_mask: MALI's vertex mask words (``extent.mali_masks``).
        dynamic_bit: MALI's dynamic-ice bit in the mask words.
        n_cells: The number of cells.

    Returns:
        The capacity's MPAS vertices.
    """
    cov = np.asarray(cells_on_vertex).astype(np.int64)
    dyn = fem_triangle_vertices(cov, vertex_mask, dynamic_bit=dynamic_bit, n_cells=n_cells)
    if dyn.size == 0:
        return dyn
    cells = np.unique(cov[dyn])
    return np.flatnonzero(np.isin(cov, cells).any(axis=1))


def build_fem_grid(
    topo: DualTopology,
    vertex_mask: np.ndarray,
    cell_mask: np.ndarray,
    dirichlet_mask: np.ndarray,
    thickness_km: "ArrayLike",
    elevation_km: "ArrayLike",
    layer_thickness_fractions: np.ndarray,
    *,
    dynamic_bit: int,
    capacity_vertices: np.ndarray | None = None,
    capacity_lateral: np.ndarray | None = None,
    cell_fraction: "ArrayLike | None" = None,
    lateral_smoothing: bool = False,
    dynamic_fraction_vertices: "Callable | None" = None,
    lateral_margin_fraction: "Callable | None" = None,
) -> FemGrid:
    """Construct the wedge grid at one model state.

    ``vertex_mask``/``cell_mask`` are MALI mask words (``extent.mali_masks``); ``dirichlet_mask`` is
    (n_cells, n_layers+1) in file (top-first) interface order; ``thickness_km``/``elevation_km`` are
    the extended per-cell geometry columns (``extent.fem_geometry_columns``), traced.

    ``capacity_vertices`` is an MPAS vertex set the grid is built over instead of the dynamic set,
    so the mesh shape stops moving as the active set migrates. It must be a superset of the dynamic
    set (a capacity missing a dynamic triangle would silently drop physics, so that is asserted).
    Triangles outside the dynamic set carry ``elem_weight`` 0.0 and their nodes are homogeneous
    Dirichlet, which is what non-dynamic ice means: zero velocity, exact at the hard limit. At 0/1
    weights the assembled answer is bitwise the culled one.

    The lateral sideset is computed from the dynamic triangles and then re-indexed into the capacity
    element numbering.

    Args:
        topo: The dual mesh's topology.
        vertex_mask: MALI's vertex mask words (``extent.mali_masks``).
        cell_mask: MALI's cell mask words.
        dirichlet_mask: The Dirichlet bit per cell and interface, ``(n_cells, n_layers + 1)``, top
            first.
        thickness_km: The extended ice thickness per cell [km], traced.
        elevation_km: The extended upper-surface elevation per cell [km], traced.
        layer_thickness_fractions: The layer thickness fractions, top first.
        dynamic_bit: MALI's dynamic-ice bit in the mask words.
        capacity_vertices: The MPAS vertex set the grid is built over, or None.
        capacity_lateral: The lateral sides' superset, or None.
        cell_fraction: The ice fraction per cell, or None.
        lateral_smoothing: Whether the lateral front is smoothed (``'derived'``).
        dynamic_fraction_vertices: The extent law read with ``cell_fraction``, or None.
        lateral_margin_fraction: The extent law read with ``cell_fraction``, or None.

    Returns:
        The wedge grid.

    Raises:
        ValueError: If a capacity set omits a dynamic vertex or a margin side, a margin edge names a
            cell off its triangle, or a fraction or the smoothing lacks what it reads.
    """
    dyn_v = (np.asarray(vertex_mask).astype(np.int64) & dynamic_bit) != 0
    dyn_c = (np.asarray(cell_mask).astype(np.int64) & dynamic_bit) != 0
    n_layers = int(np.asarray(layer_thickness_fractions).size)

    # --- triangles: dynamic vertices, vertex-index order, CCW ------------
    fem_triangles = _fem_triangles(capacity_vertices, dynamic_bit, topo, vertex_mask)

    # --- extrusion: nodes (level-major), traced z -------------------------
    coords, n_cols, node_cell, node_level = _fem_nodes(
        fem_triangles.columns, elevation_km, layer_thickness_fractions, n_layers, thickness_km, topo
    )

    # --- wedges: layer-major elements ------------------------------------
    margin_topology = _margin_topology(
        dyn_v,
        n_cols,
        n_layers,
        topo,
        fem_triangles.tri_cells,
        fem_triangles.tri_cols,
        fem_triangles.tri_vertex,
        fem_triangles.tri_vertex_dyn,
    )
    # Edges with an invalid MPAS vertex are skipped outright (:498-500), not treated as boundary.
    margin_sides = _margin_sides(
        margin_topology.coe,
        dirichlet_mask,
        dyn_c,
        margin_topology.has_any,
        margin_topology.t2,
        fem_triangles.tri_cells,
        margin_topology.tri_pos,
        margin_topology.valid_v,
    )
    # A fixed lateral set, carrying a weight. `lateral_elems` keys the solver context, so a set that
    # moves with the front regenerates the context at every front event. The set comes from the
    # caller and is fixed; the physics goes in the weight. The superset is the trajectory union, the
    # allocation `capacity_vertices` uses: on a designed trajectory about 1.5x a single state's
    # pairs, where every side of every capacity triangle would be hundreds of times larger and
    # roughly double the forward assembly for a u-independent term. Bitwise at the hard limit by
    # construction: a side outside the state's margin gets weight 0 and `fo_residual` multiplies the
    # traction by it, so the integral is term for term the culled one.
    element_weights = _element_weights(
        capacity_lateral,
        margin_sides.m_idx,
        margin_sides.m_tri,
        n_layers,
        margin_topology.nt,
        margin_sides.sides,
        margin_topology.tri_pos,
    )
    # The ramp. `elem_weight` is `extent.dynamic_fraction_vertices(cell_fraction)[tri_vertex]`: or
    # -> max over the triangle's three cells, the smooth form MALI's boolean any rule fixes (a mixed
    # triangle must read 1, where an area cut would read a fraction). At the hard limit it is
    # bitwise `tri_real`: `dynamic_fraction` at width -> 0 is `mali_masks`' dynamic bit exactly,
    # `max` of 0/1 values is that bit's `or_last`, and `tri_pos` indexes the dynamic triangles, so
    # the two constructions agree entry for entry. `node_real` stays host-side and boolean and is
    # not derived from the fraction. It drives the gid stride, which comes from the real columns: a
    # padded column would shift every gid and invalidate the rhs_map lookup, the dgdp decode and
    # every comparison keyed by gid.
    if cell_fraction is not None and (
        dynamic_fraction_vertices is None or lateral_margin_fraction is None
    ):
        raise ValueError(
            "a cell fraction needs the extent laws it is read through: the solver passes "
            "`dynamic_fraction_vertices` and `lateral_margin_fraction` (parameterizations.extent)"
        )
    elem_weight, smooth_lat = _element_and_lateral_weights(
        element_weights.base_w,
        cell_fraction,
        margin_sides.diri_c0,
        dynamic_fraction_vertices,
        element_weights.lateral_elems,
        lateral_margin_fraction,
        element_weights.lateral_sides,
        lateral_smoothing,
        n_layers,
        element_weights.padded,
        topo,
        fem_triangles.tri_cells,
        element_weights.tri_real,
        fem_triangles.tri_vertex,
    )
    node_weights = _node_weights(
        element_weights.base_w,
        cell_fraction,
        fem_triangles.columns,
        dirichlet_mask,
        element_weights.lateral_elems,
        n_cols,
        n_layers,
        element_weights.padded,
        smooth_lat,
        topo,
        fem_triangles.tri_cells,
        element_weights.tri_real,
    )
    # Padded nodes are homogeneous Dirichlet, which is what the physics says: non-dynamic ice
    # carries zero velocity, exact at the hard limit. They are also perfectly conditioned and
    # decoupled, so the Newton and Krylov iteration counts are unchanged. They are not in
    # `dirichlet_nodes`: the solver context is keyed by `conn + dirichlet_nodes + lateral_elems`, so
    # padded nodes in the set would make the set move with the active set. In a weight they do not.
    # `node_constraint` is 1.0 on a node no real element touches and 0.0 elsewhere, and the row
    # becomes `w*u + (1-w)*F(u)`, identical to the hard Dirichlet row at w = 1 and to the free row
    # at w = 0, so the answer is bitwise unchanged while the shape stops moving. The constraint
    # stays 0/1 and host-side. A continuous `1 - max(incident w)` would plant a partial Dirichlet
    # condition on marginal nodes the physics determines perfectly well, and move the forward by a
    # large fraction of the velocity scale. It is not needed: the weighted residual row for a node
    # is `sum_e w_e * (its element contributions)`; if the incident weights are all `w`, the row is
    # `w x` the unweighted row, a nonzero scalar multiple, hence the same equation with the same
    # solution. So a down-weighted row needs no constraint at all; the constraint's only job is to
    # keep an exactly singular row from appearing, which happens only where a node is padded. Padded
    # is well defined at fractional weights: it is the capacity-versus-dynamic-set question,
    # host-known and boolean, and the fractional weights do not enter it. A real node's largest
    # incident weight is bounded away from zero by construction (a dynamic cell has `h > H_dyn`, so
    # its ramp value is at least `rho(1/2) = 1/2`), so `node_real` never labels a node whose row
    # could vanish.
    node_constraint = None
    if node_weights.node_real is not None and not node_weights.node_real.all():
        node_constraint = 1.0 - node_weights.node_real.astype(np.float64)
        if cell_fraction is not None and elem_weight is not None:
            # The constraint switches at zero, not at the threshold. `node_real` asks whether a
            # dynamic triangle touches the column, so under the ramp the constraint would flip where
            # the crossing cell's fraction passes 1/2: a whole column of nodes swapping a
            # homogeneous Dirichlet row for a free one in the middle of the ramp's support. A row is
            # exactly singular iff every incident element weight is 0, not iff no dynamic element
            # touches it. So the test is `max_e w_e == 0`, and compact support makes that a real
            # condition rather than a limit: a node a full half-width below threshold on its whole
            # ring reads exactly 0. Bitwise at 0/1 weights, hence on every default path:
            # `max_e w_e > 0` is "some incident element is real", which is `node_real` (asserted
            # below). It stays 0/1: a node is constrained or it is not.
            node_constraint = _unweighted_node_constraint(
                margin_topology.conn, elem_weight, node_cell, node_constraint
            )

    return FemGrid(
        coords=coords,
        conn=margin_topology.conn,
        node_cell=node_cell,
        node_level=node_level,
        columns=fem_triangles.columns,
        tri_cells=fem_triangles.tri_cells,
        tri_vertex=fem_triangles.tri_vertex,
        basal_elems=margin_topology.basal_elems,
        lateral_elems=element_weights.lateral_elems,
        lateral_sides=element_weights.lateral_sides,
        dirichlet_nodes=np.sort(node_weights.dirichlet_nodes),
        elem_weight=elem_weight,
        node_real=node_weights.node_real,
        lateral_weight=node_weights.lateral_weight,
        node_constraint=node_constraint,
    )


def _fem_triangles(
    capacity_vertices: "np.ndarray | None",
    dynamic_bit: "int",
    topo: "DualTopology",
    vertex_mask: "np.ndarray",
) -> "types.SimpleNamespace":
    """The solve's triangles, counterclockwise, and their columns: the dynamic or capacity set's.

    Args:
        capacity_vertices: The MPAS vertex set the grid is built over, or None.
        dynamic_bit: MALI's dynamic-ice bit in the mask words.
        topo: The dual mesh's topology.
        vertex_mask: MALI's vertex mask words (``extent.mali_masks``).

    Returns:
        A namespace: ``columns``, the mesh cells that carry a column, ascending; ``tri_cells``, each
        triangle's three cells, counterclockwise; ``tri_cols``, each triangle's three columns;
        ``tri_vertex``, the triangles' vertices, the solve's set; ``tri_vertex_dyn``, the dynamic
        triangles' vertices.

    Raises:
        ValueError: If the capacity set omits a dynamic vertex.
    """
    cov = np.asarray(topo.cells_on_vertex).astype(np.int64)
    tri_vertex_dyn = fem_triangle_vertices(
        cov, vertex_mask, dynamic_bit=dynamic_bit, n_cells=int(topo.x_cell.size)
    )
    if capacity_vertices is None:
        tri_vertex = tri_vertex_dyn
    else:
        cap = sorted_unique(np.asarray(capacity_vertices).astype(np.int64))
        # The fully-valid-cellsOnVertex filter is a property of the MESH, not of
        # the state, so it applies to the capacity set too: a vertex whose row
        # carries an invalid cell can never form a triangle at any state.
        valid = ((cov >= 0) & (cov < int(topo.x_cell.size))).all(axis=1)
        cap = cap[valid[cap]]
        # Both operands are unique by construction (`tri_vertex_dyn` is `fem_triangle_vertices`'
        # `np.flatnonzero` and `cap` is `sorted_unique`); without the flag `setdiff1d` sorts and
        # uniques both sides again on every solve.
        missing = np.setdiff1d(tri_vertex_dyn, cap, assume_unique=True)
        if missing.size:
            raise ValueError(
                f"capacity_vertices omits {missing.size} DYNAMIC vertices "
                f"(first: {missing[:5].tolist()}). A capacity that is not a superset "
                "of the active set drops physics silently, which is the one failure "
                "this construction must not have."
            )
        tri_vertex = cap
    tri_cells = cov[tri_vertex]
    x = topo.x_cell[tri_cells]
    y = topo.y_cell[tri_cells]
    signed2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    flip = signed2 < 0.0
    tri_cells[flip] = tri_cells[flip][:, [0, 2, 1]]

    # --- FE vertices (columns): cells of those triangles, cell order -----
    # A scatter, not a sort: marking a boolean and taking `flatnonzero` gives the same sorted unique
    # array as `np.unique`, bitwise, in one pass over each, and the presence array is `col_of_cell`.
    present = np.zeros(topo.x_cell.size, dtype=bool)
    present[tri_cells.ravel()] = True
    columns = np.flatnonzero(present).astype(np.int64)
    col_of_cell = np.full(topo.x_cell.size, -1, dtype=np.int64)
    col_of_cell[columns] = np.arange(columns.size)
    tri_cols = col_of_cell[tri_cells]  # (nt, 3) local column ids
    return types.SimpleNamespace(
        columns=columns,
        tri_cells=tri_cells,
        tri_cols=tri_cols,
        tri_vertex=tri_vertex,
        tri_vertex_dyn=tri_vertex_dyn,
    )


def _fem_nodes(
    columns: "np.ndarray",
    elevation_km: "ArrayLike",
    layer_thickness_fractions: "np.ndarray",
    n_layers: "int",
    thickness_km: "ArrayLike",
    topo: "DualTopology",
) -> "tuple[jax.Array, int, np.ndarray, np.ndarray]":
    """The prism nodes' coordinates, cells and levels.

    Args:
        columns: The mesh cells that carry a column, ascending.
        elevation_km: The extended upper-surface elevation per cell [km], traced.
        layer_thickness_fractions: The layer thickness fractions, top first.
        n_layers: The layer count.
        thickness_km: The extended ice thickness per cell [km], traced.
        topo: The dual mesh's topology.

    Returns:
        ``coords``, the nodes' coordinates [km]; ``n_cols``, the column count; ``node_cell``, each
        node's cell; ``node_level``, each node's level, 0 at the bed.
    """
    n_cols = columns.size
    lnt = normalized_interfaces(layer_thickness_fractions)
    node_cell = np.tile(columns, n_layers + 1)
    node_level = np.repeat(np.arange(n_layers + 1), n_cols)
    coords = extrude_node_coords(topo, node_cell, node_level, lnt, thickness_km, elevation_km)
    return coords, n_cols, node_cell, node_level


def _margin_topology(
    dyn_v: "np.ndarray",
    n_cols: "int",
    n_layers: "int",
    topo: "DualTopology",
    tri_cells: "np.ndarray",
    tri_cols: "np.ndarray",
    tri_vertex: "np.ndarray",
    tri_vertex_dyn: "np.ndarray",
) -> "types.SimpleNamespace":
    """The prisms' connectivity and the dynamic triangles' margin edges.

    Args:
        dyn_v: The dynamic vertices.
        n_cols: The column count.
        n_layers: The layer count.
        topo: The dual mesh's topology.
        tri_cells: Each triangle's three cells, counterclockwise.
        tri_cols: Each triangle's three columns.
        tri_vertex: The triangles' vertices, the solve's set.
        tri_vertex_dyn: The dynamic triangles' vertices.

    Returns:
        A namespace: ``basal_elems``, the basal prisms, the bottom layer's; ``coe``, the edges'
        cells, ``cellsOnEdge`` as integers; ``conn``, the prisms' six nodes each; ``has_any``, the
        margin edges with a triangle on either side; ``nt``, the triangle count; ``t2``, each edge's
        two dynamic triangles, -1 where none; ``tri_pos``, each dynamic triangle's position in the
        capacity set; ``valid_v``, the edges' real vertices.
    """
    nt = tri_cells.shape[0]
    bottom = tri_cols[None, :, :] + n_cols * np.arange(n_layers)[:, None, None]
    conn = np.concatenate([bottom, bottom + n_cols], axis=2).reshape(nt * n_layers, 6)
    basal_elems = np.arange(nt)

    # --- margin (lateral-BC) sides ----------------------------------------
    voe = np.asarray(topo.vertices_on_edge).astype(np.int64)
    coe = np.asarray(topo.cells_on_edge).astype(np.int64)
    # The margin set is a property of the dynamic triangles, not of the capacity set: an edge is a
    # margin edge because the ice ends there. Built over the padded set it would move the calving
    # front out to the capacity boundary, away from MALI's front. So the topology below runs on the
    # dynamic triangles and the result is re-indexed into capacity numbering, which keeps the
    # lateral integral bitwise at 0/1 weights.
    tri_of_vertex = np.full(dyn_v.size + 1, -1, dtype=np.int64)  # +1 pad slot
    tri_pos = np.searchsorted(tri_vertex, tri_vertex_dyn)
    tri_of_vertex[tri_vertex_dyn] = np.arange(tri_vertex_dyn.size)
    valid_v = (voe >= 0) & (voe < dyn_v.size)
    t2 = np.where(valid_v, tri_of_vertex[np.clip(voe, 0, dyn_v.size - 1)], -1)
    has_any = (t2 >= 0).any(axis=1)
    return types.SimpleNamespace(
        basal_elems=basal_elems,
        coe=coe,
        conn=conn,
        has_any=has_any,
        nt=nt,
        t2=t2,
        tri_pos=tri_pos,
        valid_v=valid_v,
    )


def _margin_sides(
    coe: "np.ndarray",
    dirichlet_mask: "np.ndarray",
    dyn_c: "np.ndarray",
    has_any: "np.ndarray",
    t2: "np.ndarray",
    tri_cells: "np.ndarray",
    tri_pos: "np.ndarray",
    valid_v: "np.ndarray",
) -> "types.SimpleNamespace":
    """The margin edges' triangles and quad faces, and the Dirichlet cells.

    Args:
        coe: The edges' cells, ``cellsOnEdge`` as integers.
        dirichlet_mask: The Dirichlet bit per cell and interface, ``(n_cells, n_layers + 1)``, top
            first.
        dyn_c: The dynamic cells.
        has_any: The margin edges with a triangle on either side.
        t2: Each edge's two dynamic triangles, -1 where none.
        tri_cells: Each triangle's three cells, counterclockwise.
        tri_pos: Each dynamic triangle's position in the capacity set.
        valid_v: The edges' real vertices.

    Returns:
        A namespace: ``diri_c0``, the cells whose surface is a Dirichlet point; ``m_idx``, the
        margin edges; ``m_tri``, the margin edges' triangles, in capacity numbering; ``sides``, the
        margin edges' quad face ids.

    Raises:
        ValueError: If a margin edge names a cell that is not a vertex of its own triangle.
    """
    is_boundary = valid_v.all(axis=1) & has_any & (t2 < 0).any(axis=1)
    valid_c = (coe >= 0) & (coe < dyn_c.size)
    diri_c0 = np.asarray(dirichlet_mask)[:, 0] != 0
    on_margin_c = np.where(valid_c, ~dyn_c[np.clip(coe, 0, dyn_c.size - 1)], False) & np.where(
        valid_c, ~diri_c0[np.clip(coe, 0, dyn_c.size - 1)], False
    )
    margin_edge = is_boundary & valid_c.all(axis=1) & on_margin_c.any(axis=1)
    m_idx = np.flatnonzero(margin_edge)
    # `t2` indexes the dynamic triangle list; map to capacity triangle ids.
    m_tri = tri_pos[np.max(t2[m_idx], axis=1)] if m_idx.size else np.zeros(0, dtype=np.int64)
    # Which quad face: the local positions of the edge's two cells in the triangle (exo side ids:
    # 1 = pair(0,1), 2 = pair(1,2), 3 = pair(0,2), shards Wedge<6> face ordinals +1). `argmax` on a
    # boolean row returns the first True, and a triangle's three cells are distinct, so first is
    # only. Membership is asserted, naming the count of missing cells.
    if m_idx.size:
        m_tc = tri_cells[m_tri]  # (m, 3) the triangle's cells
        hit0 = m_tc == coe[m_idx, 0][:, None]
        hit1 = m_tc == coe[m_idx, 1][:, None]
        if not (hit0.any(axis=1).all() and hit1.any(axis=1).all()):
            raise ValueError(
                f"{int((~(hit0.any(axis=1) & hit1.any(axis=1))).sum())} margin edges "
                "name a cell that is not a vertex of their own triangle"
            )
        p0 = np.argmax(hit0, axis=1)
        p1 = np.argmax(hit1, axis=1)
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        # exo side ids: 1 = pair(0,1), 2 = pair(1,2), 3 = pair(0,2)
        sides = np.where(hi == 1, 1, np.where(lo == 1, 2, 3)).astype(np.int64)
    else:
        sides = np.zeros(0, dtype=np.int64)
    return types.SimpleNamespace(diri_c0=diri_c0, m_idx=m_idx, m_tri=m_tri, sides=sides)


def _element_weights(
    capacity_lateral: "np.ndarray | None",
    m_idx: "np.ndarray",
    m_tri: "np.ndarray",
    n_layers: "int",
    nt: "int",
    sides: "np.ndarray",
    tri_pos: "np.ndarray",
) -> "types.SimpleNamespace":
    """The lateral elements and sides, and each triangle's real or padded weight.

    Args:
        capacity_lateral: The lateral sides' superset, or None.
        m_idx: The margin edges.
        m_tri: The margin edges' triangles, in capacity numbering.
        n_layers: The layer count.
        nt: The triangle count.
        sides: The margin edges' quad face ids.
        tri_pos: Each dynamic triangle's position in the capacity set.

    Returns:
        A namespace: ``base_w``, the margin pairs' membership as 0/1 weights over the capacity
        pairs, or None; ``lateral_elems``, the lateral prisms, every layer's; ``lateral_sides``, the
        lateral prisms' quad face ids; ``padded``, whether the capacity set pads the dynamic
        triangles; ``tri_real``, the triangles of the dynamic set.

    Raises:
        ValueError: If the lateral capacity omits a side that is margin at this state.
    """
    margin_pairs = set(zip(m_tri.tolist(), sides.tolist())) if m_idx.size else set()
    if capacity_lateral is None:
        lateral_elems = (
            np.concatenate([m_tri + il * nt for il in range(n_layers)])
            if m_idx.size
            else np.zeros(0, dtype=np.int64)
        )
        lateral_sides = np.tile(sides, n_layers) if m_idx.size else np.zeros(0, dtype=np.int64)
        base_w = None
    else:
        cl = np.asarray(capacity_lateral, dtype=np.int64).reshape(-1, 2)
        # The set is built once, outside the comprehension: a generator's `if` clause re-evaluates
        # per item.
        cl_pairs = set(map(tuple, cl.tolist()))
        missing = [p for p in margin_pairs if (p[0], p[1]) not in cl_pairs]
        if missing:
            raise ValueError(
                f"capacity_lateral omits {len(missing)} sides that ARE margin at this "
                f"state (first: {missing[:5]}). A lateral superset that is not a "
                "superset drops the calving-front traction silently, which is the one "
                "failure this construction must not have"
            )
        lateral_elems = np.concatenate([cl[:, 0] + il * nt for il in range(n_layers)])
        lateral_sides = np.tile(cl[:, 1], n_layers)
        # Same membership, one pass: pack (elem, side) into a single integer
        # key and test with `np.isin`. `sides` is 1..3, so `elem * 4 + side` is
        # injective. Bitwise — a 0/1 float from a boolean either way.
        _m_key = (
            (m_tri.astype(np.int64) << 2) | sides if m_idx.size else np.zeros(0, dtype=np.int64)
        )
        base_w = np.isin((cl[:, 0] << 2) | cl[:, 1], _m_key).astype(np.float64)

    # --- element weights, real nodes, padded Dirichlet -------
    # A triangle is real iff it is in the dynamic set. Layer-major, matching the element numbering
    # above.
    tri_real = np.zeros(nt, dtype=bool)
    tri_real[tri_pos] = True
    padded = not tri_real.all()
    return types.SimpleNamespace(
        base_w=base_w,
        lateral_elems=lateral_elems,
        lateral_sides=lateral_sides,
        padded=padded,
        tri_real=tri_real,
    )


def _element_and_lateral_weights(
    base_w: "np.ndarray | None",
    cell_fraction: "ArrayLike | None",
    diri_c0: "np.ndarray",
    dynamic_fraction_vertices: "Callable | None",
    lateral_elems: "np.ndarray",
    lateral_margin_fraction: "Callable | None",
    lateral_sides: "np.ndarray",
    lateral_smoothing: "bool",
    n_layers: "int",
    padded: "bool",
    topo: "DualTopology",
    tri_cells: "np.ndarray",
    tri_real: "np.ndarray",
    tri_vertex: "np.ndarray",
) -> "tuple[jax.Array | np.ndarray | None, jax.Array | None]":
    """The prisms' weights and the smooth lateral weight.

    Args:
        base_w: The margin pairs' membership as 0/1 weights over the capacity pairs, or None.
        cell_fraction: The ice fraction per cell, or None.
        diri_c0: The cells whose surface is a Dirichlet point.
        dynamic_fraction_vertices: The extent law giving each vertex's dynamic fraction, or None.
        lateral_elems: The lateral prisms, every layer's.
        lateral_margin_fraction: The extent law read with ``cell_fraction``, or None.
        lateral_sides: The lateral prisms' quad face ids.
        lateral_smoothing: Whether the lateral front is smoothed (``'derived'``).
        n_layers: The layer count.
        padded: Whether the capacity set pads the dynamic triangles.
        topo: The dual mesh's topology.
        tri_cells: Each triangle's three cells, counterclockwise.
        tri_real: The triangles of the dynamic set.
        tri_vertex: The triangles' vertices, the solve's set.

    Returns:
        Each prism's weight (1 real and 0 padded, the dynamic fraction under a cell fraction, or
        None when none is padded), and the smooth lateral weight under the derived smoothing, or
        None.

    Raises:
        ValueError: If the derived lateral smoothing is asked without a lateral capacity.
    """
    if cell_fraction is not None:
        frac_v = cast("Callable", dynamic_fraction_vertices)(
            cell_fraction, np.asarray(topo.cells_on_vertex), int(topo.x_cell.size)
        )
        elem_weight: jax.Array | np.ndarray | None = jnp.tile(
            jnp.asarray(frac_v, dtype=jnp.float64)[tri_vertex], n_layers
        )
    elif padded:
        elem_weight = np.tile(tri_real.astype(np.float64), n_layers)
    else:
        elem_weight = None
    # The smooth lateral weight. Under the variant the calving-front sideset's membership is smooth
    # too: `extent.lateral_margin_fraction`, the hard rule's own composition (margin_edge above: own
    # triangle dynamic and across triangle not and some edge cell non-dynamic non-Dirichlet),
    # or->max / and->x / not->1-x, exact at boolean input against `margin_pairs` membership. Applied
    # over whatever pair set exists (the fixed capacity superset, or the per-state set), so the
    # forward and the theta-sweep share one definition. It rides rank 2's selector, with no variant
    # of its own (thresholds.py's `lateral_front_traction_sideset` row). `lateral_smoothing` is the
    # selector (`lateral_front_smoothing` in the FO mode file), separate from the superset:
    # supplying the superset for the structural (bitwise, 0/1-weight) wiring must not switch on
    # fractional hydrostatic pressure at the calving front. A structural allocation and a boundary
    # condition are two decisions. The superset remains required for the smooth weight, and its
    # absence raises: on a per-state pair set the set is host-rebuilt at every state, so the
    # membership's crossing derivative cannot exist however smooth the weight. Under a fixed
    # superset the weight reaching 0 is the set change, and the event becomes differentiable.
    if lateral_smoothing and base_w is None:
        raise ValueError(
            "lateral_front_smoothing = 'derived' needs a LATERAL SUPERSET "
            "(`capacity_lateral`): on a per-state pair set the sideset is rebuilt "
            "host-side at every state, so the membership carries no crossing "
            "derivative however smooth the weight is (measured: share +0.0007 "
            "while the base-state forward drift grew 0.3615 -> 0.4216 max). "
            "Supply `capacity_lateral` (the trajectory union) or select 'none'"
        )
    smooth_lat = None
    if (
        lateral_smoothing
        and cell_fraction is not None
        and base_w is not None
        and lateral_elems.size
    ):
        n_pairs = lateral_elems.size // n_layers
        pair_arr = np.stack(
            [np.asarray(lateral_elems[:n_pairs]), np.asarray(lateral_sides[:n_pairs])], axis=1
        )
        lat_topo = lateral_pair_topology(pair_arr, tri_cells, tri_vertex, topo, diri_c0)
        smooth_lat = jnp.tile(
            cast("Callable", lateral_margin_fraction)(cell_fraction, frac_v, *lat_topo), n_layers
        )
    # A node is real iff its column carries a real triangle — i.e. iff the culled
    # build would have had it. Padding a column that the culled build already had
    # would be a numbering change dressed as capacity.
    return elem_weight, smooth_lat


def _node_weights(
    base_w: "np.ndarray | None",
    cell_fraction: "ArrayLike | None",
    columns: "np.ndarray",
    dirichlet_mask: "np.ndarray",
    lateral_elems: "np.ndarray",
    n_cols: "int",
    n_layers: "int",
    padded: "bool",
    smooth_lat: "jax.Array | None",
    topo: "DualTopology",
    tri_cells: "np.ndarray",
    tri_real: "np.ndarray",
) -> "types.SimpleNamespace":
    """The Dirichlet nodes, the lateral weights and which nodes are real.

    Args:
        base_w: The margin pairs' membership as 0/1 weights over the capacity pairs, or None.
        cell_fraction: The ice fraction per cell, or None.
        columns: The mesh cells that carry a column, ascending.
        dirichlet_mask: The Dirichlet bit per cell and interface, ``(n_cells, n_layers + 1)``, top
            first.
        lateral_elems: The lateral prisms, every layer's.
        n_cols: The column count.
        n_layers: The layer count.
        padded: Whether the capacity set pads the dynamic triangles.
        smooth_lat: The smooth lateral weight under the derived smoothing, or None.
        topo: The dual mesh's topology.
        tri_cells: Each triangle's three cells, counterclockwise.
        tri_real: The triangles of the dynamic set.

    Returns:
        A namespace: ``dirichlet_nodes``, the nodes the Dirichlet condition holds;
        ``lateral_weight``, each lateral side's weight, 1 real and 0 padded, or None; ``node_real``,
        the nodes a real triangle's column carries.
    """
    if padded or cell_fraction is not None:
        # The same scatter as `columns` above, over the real triangles only:
        # a column is real iff some real triangle names its cell. `np.unique`
        # + `np.isin` was 28.85 ms at AIS against 2.44 ms here, bitwise —
        # membership is membership however the set is spelled.
        cell_real = np.zeros(topo.x_cell.size, dtype=bool)
        if tri_real.any():
            cell_real[tri_cells[tri_real].ravel()] = True
        col_real = cell_real[columns]
        node_real = np.tile(col_real, n_layers + 1)
        lateral_weight: jax.Array | np.ndarray | None = (
            smooth_lat
            if smooth_lat is not None
            else (
                np.ones(lateral_elems.size, dtype=np.float64)
                if base_w is None
                else np.tile(base_w, n_layers)
            )
        )
    else:
        node_real = None
        lateral_weight = None if base_w is None else np.tile(base_w, n_layers)

    # --- dirichlet nodes ---------------------------------------------------
    dm = np.asarray(dirichlet_mask)
    cols_mask = dm[columns]  # (n_cols, n_layers+1), file top-first
    cidx, il_file = np.nonzero(cols_mask != 0)
    il_fem = n_layers - il_file
    dirichlet_nodes = il_fem * n_cols + cidx
    return types.SimpleNamespace(
        dirichlet_nodes=dirichlet_nodes, lateral_weight=lateral_weight, node_real=node_real
    )


def _unweighted_node_constraint(
    conn: "np.ndarray",
    elem_weight: "jax.Array | np.ndarray",
    node_cell: "np.ndarray",
    node_constraint: "np.ndarray",
) -> "np.ndarray":
    """The constraint on the nodes no weighted element touches, checked at 0/1 weights.

    Args:
        conn: The prisms' six nodes each.
        elem_weight: Each prism's weight, 1 real and 0 padded, or None when none is padded.
        node_cell: Each node's cell.
        node_constraint: Each node's constraint, 1 where no real prism touches it.

    Returns:
        Each node's constraint, 1 where no real prism touches it.
    """
    w_e = np.asarray(elem_weight, dtype=np.float64)
    node_max_w = np.zeros(node_cell.size, dtype=np.float64)
    np.maximum.at(node_max_w, conn.ravel(), np.repeat(w_e, conn.shape[1]))
    nc_new = (node_max_w <= 0.0).astype(np.float64)
    if set(np.unique(w_e).tolist()) <= {0.0, 1.0}:
        assert np.array_equal(nc_new, node_constraint), (
            "at 0/1 element weights the zero-switching constraint is not "
            "bitwise `1 - node_real` — the hard limit is what makes every "
            "banked padded comparison still mean what it says"
        )
    node_constraint = nc_new
    return node_constraint


# ---- FEM <-> MPAS transfer maps (the model's output convention) -----------

BELONG_TO_TRIA_EPS = 1e-3  # belongToTria default (Interface_velocity_solver.hpp:267)


class EdgeInterp(NamedTuple):
    """Horizontal part of P: per file edge, 3 cell weights and a unit normal.

    ``valid`` marks edges with both neighbor cells and a containing triangle;
    the per-solve dynamic-ice zero-mask is applied separately (it depends on
    H, not geometry).
    """

    cells: "np.ndarray | jax.Array"  # (n_file_edges, 3) 0-based cell ids
    bary: (
        "np.ndarray | jax.Array"  # (n_file_edges, 3) barycentric weights at the dual-edge midpoint
    )
    normal: "np.ndarray | jax.Array"  # (n_file_edges, 2) unit normal, cell0 -> cell1 direction
    valid: "np.ndarray | jax.Array"  # (n_file_edges,) bool


def edge_projection(
    x_cell: np.ndarray,
    y_cell: np.ndarray,
    x_vertex: np.ndarray,
    y_vertex: np.ndarray,
    cells_on_edge: np.ndarray,
    vertices_on_edge: np.ndarray,
    cells_on_vertex: np.ndarray,
) -> EdgeInterp:
    """Geometry of MALI's nodal->edge interpolation, array-level.

    Faithful to ``get_prism_velocity_on_FEdges``: normal = normalized cell-centre difference;
    value = barycentric interpolation at the midpoint of the edge's two MPAS vertices, on whichever
    adjacent triangle (MPAS vertex) contains it, clamped to the first whole triangle when neither
    does. On a regular mesh this reduces to the two-cell mean.

    Args:
        x_cell: The cells' x [m].
        y_cell: The cells' y [m].
        x_vertex: The vertices' x [m].
        y_vertex: The vertices' y [m].
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based (negative: none).
        vertices_on_edge: MPAS's ``verticesOnEdge``, 0-based (negative: none).
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based (negative: none), ``(n_vertices, 3)``.

    Returns:
        The interpolation's triangles, weights and normals per edge.
    """
    c0, c1 = cells_on_edge[:, 0], cells_on_edge[:, 1]
    v0, v1 = vertices_on_edge[:, 0], vertices_on_edge[:, 1]
    ok = (c0 >= 0) & (c1 >= 0) & (v0 >= 0) & (v1 >= 0)

    nx, ny = x_cell[c1] - x_cell[c0], y_cell[c1] - y_cell[c0]
    nn = np.hypot(nx, ny)
    ok &= nn > 0
    nn = np.where(nn == 0, 1.0, nn)
    normal = np.stack([nx / nn, ny / nn], axis=1)
    mx = 0.5 * (x_vertex[v0] + x_vertex[v1])
    my = 0.5 * (y_vertex[v0] + y_vertex[v1])

    # Both candidate triangles at once: (n_edges, 2 candidates, 3 triangle nodes).
    edge_triangles = _edge_triangles(cells_on_vertex, mx, my, v0, v1, x_cell, y_cell)

    # First containing candidate; else first whole candidate with clamped weights.
    clamped_weights = _clamped_weights(edge_triangles.bary, edge_triangles.contains)
    candidate = np.where(
        clamped_weights.use_clamped,
        np.argmax(edge_triangles.whole, axis=1),
        np.argmax(edge_triangles.contains, axis=1),
    )
    ok &= np.where(clamped_weights.use_clamped, edge_triangles.whole.any(axis=1), True)

    pick = (np.arange(edge_triangles.tri.shape[0]), candidate)
    return EdgeInterp(
        cells=np.where(ok[:, None], edge_triangles.tri[pick], 0),
        bary=np.where(
            ok[:, None],
            np.where(
                clamped_weights.use_clamped[:, None],
                clamped_weights.clamped[pick],
                edge_triangles.bary[pick],
            ),
            0.0,
        ),
        normal=np.where(ok[:, None], normal, 0.0),
        valid=ok,
    )


def _edge_triangles(
    cells_on_vertex: "np.ndarray",
    mx: "np.ndarray",
    my: "np.ndarray",
    v0: "np.ndarray",
    v1: "np.ndarray",
    x_cell: "np.ndarray",
    y_cell: "np.ndarray",
) -> "types.SimpleNamespace":
    """The two triangles about each dual edge, and the edge midpoint's weights in each.

    Args:
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based (negative: none), ``(n_vertices, 3)``.
        mx: The dual edges' midpoints' x [m].
        my: The dual edges' midpoints' y [m].
        v0: Each edge's first vertex.
        v1: Each edge's second vertex.
        x_cell: The cells' x [m].
        y_cell: The cells' y [m].

    Returns:
        A namespace: ``bary``, the edge midpoint's barycentric weights in each candidate triangle;
        ``contains``, which candidate triangles hold the midpoint, to MALI's tolerance; ``tri``, the
        two candidate triangles' cells; ``whole``, the candidate triangles whose three cells are
        real.
    """
    tri = cells_on_vertex[np.stack([v0, v1], axis=1)]
    xs, ys = x_cell[tri], y_cell[tri]
    det = (xs[..., 0] - xs[..., 2]) * (ys[..., 1] - ys[..., 2]) - (xs[..., 1] - xs[..., 2]) * (
        ys[..., 0] - ys[..., 2]
    )
    whole = (tri >= 0).all(axis=2) & (det != 0)
    det = np.where(det == 0, 1.0, det)
    rx, ry = mx[:, None] - xs[..., 2], my[:, None] - ys[..., 2]
    l0 = ((ys[..., 1] - ys[..., 2]) * rx - (xs[..., 1] - xs[..., 2]) * ry) / det
    l1 = (-(ys[..., 0] - ys[..., 2]) * rx + (xs[..., 0] - xs[..., 2]) * ry) / det
    bary = np.stack([l0, l1, 1.0 - l0 - l1], axis=2)  # (n_edges, 2, 3)
    # MALI's own containment tolerance, not a tight geometric test: belongToTria's default is
    # eps = 1e-3 in barycentric units, and the first two selection branches use the weights as
    # computed, slightly negative ones included. Only the boundary branch clamps. On a regular mesh
    # the dual-edge midpoint lies on the two candidate triangles' shared edge, so either choice
    # collapses to the two-cell mean; on an irregular mesh the midpoint sits just outside the first
    # triangle and a tight test falls through to the second, picking a different interpolation than
    # MALI's on a few percent of edges.
    contains = whole & (bary >= -BELONG_TO_TRIA_EPS).all(axis=2)
    return types.SimpleNamespace(bary=bary, contains=contains, tri=tri, whole=whole)


def _clamped_weights(
    bary: "np.ndarray",
    contains: "np.ndarray",
) -> "types.SimpleNamespace":
    """The barycentric weights clamped to the triangle, and where neither triangle holds.

    Args:
        bary: The edge midpoint's barycentric weights in each candidate triangle.
        contains: Which candidate triangles hold the midpoint, to MALI's tolerance.

    Returns:
        A namespace: ``clamped``, the weights clamped to the triangle and renormalised;
        ``use_clamped``, the edges where neither triangle holds the midpoint.
    """
    clamped = np.maximum(bary, 0.0)
    clamped /= clamped.sum(axis=2, keepdims=True).clip(min=np.finfo(float).tiny)
    use_clamped = ~contains.any(axis=1)
    return types.SimpleNamespace(clamped=clamped, use_clamped=use_clamped)


def apply_edge_projection(
    interp: EdgeInterp, u_x: "np.ndarray | jax.Array", u_y: "np.ndarray | jax.Array"
) -> "jax.Array":
    """Forward P on file-level arrays: ``(n_cells, n_ifaces)`` -> ``(n_file_edges, n_ifaces)``.

    Both sides share MALI's vertical file convention (no flip here). Invalid edges return zero,
    matching MALI's output on masked edges. The fidelity check: ``P`` applied to MALI's cell
    velocities (`uReconstructX`, `uReconstructY`) must reproduce MALI's ``normalVelocity``.

    Traced (jnp), so a solver that owns its whole path gets ``P^T`` by AD over this one definition
    instead of a second, hand-written map. ``solver/mali/``'s hand-transposed linear maps govern the
    MALI seam, where the adjoint runs inside Albany and only vectors cross; that convention does not
    reach here.

    Args:
        interp: The interpolation (``edge_projection``).
        u_x: The x velocity per cell and interface.
        u_y: The y velocity per cell and interface.

    Returns:
        The normal velocity per edge and interface.
    """
    ux, uy = jnp.asarray(u_x), jnp.asarray(u_y)
    nx, ny = interp.normal[:, 0:1], interp.normal[:, 1:2]
    un = jnp.zeros((interp.cells.shape[0], ux.shape[1]), dtype=ux.dtype)
    for j in range(3):
        c = interp.cells[:, j]
        un = un + interp.bary[:, j : j + 1] * (nx * ux[c] + ny * uy[c])
    return jnp.where(interp.valid[:, None], un, 0.0)


def depth_average(u_iface: "jax.Array", fractions: "np.ndarray") -> "jax.Array":
    """The layer-fraction depth average of interface-level values.

    Forward ``A'``: interface-level values -> the layer-fraction depth average,
    ``sum_l fractions[l] * 0.5 * (u[:, l] + u[:, l+1])``; fractions in the file (top-first) order,
    matching the interface-level file layout.

    Traced for the same reason as :func:`apply_edge_projection`, and written as an explicit weighted
    sum: no portable expression reproduces a BLAS gemv's summation order, so it differs from numpy's
    ``@`` by one ulp.

    Args:
        u_iface: The values per interface, last axis.
        fractions: The layer thickness fractions.

    Returns:
        The depth average.
    """
    f = jnp.asarray(np.asarray(fractions).squeeze())
    u = jnp.asarray(u_iface)
    return (0.5 * (u[:, :-1] + u[:, 1:]) * f).sum(axis=-1)


class LateralPairTopology(NamedTuple):
    """State-free host indices for the smooth lateral membership.

    State-free host indices for the smooth lateral membership (`extent.lateral_margin_fraction`),
    one row per (triangle, side) pair: the pair's own dual vertex, the vertex across its MPAS edge
    (the pad slot ``n_vertices`` when the across triangle is outside the mesh or capacity, fraction
    exactly 0 there), the edge's two cells, their layer-0 non-Dirichlet flags, and the hard rule's
    outright-skip validity (an edge with an invalid MPAS vertex is never margin, `build_fem_grid`'s
    own :498-500 note).
    """

    own_vertex: np.ndarray  # (P,)
    across_vertex: np.ndarray  # (P,) — n_vertices = pad
    edge_cells: np.ndarray  # (P, 2)
    not_diri: np.ndarray  # (P, 2) float 0/1
    valid: np.ndarray  # (P,) float 0/1


def lateral_pair_topology(
    pairs: np.ndarray,
    tri_cells: np.ndarray,
    tri_vertex: np.ndarray,
    topo: DualTopology,
    diri_c0: np.ndarray,
) -> LateralPairTopology:
    """Host, once per pair set (state-free).

    ``pairs`` is (P, 2) — (capacity-triangle index, exo side id 1..3); sides map to the triangle's
    local cell pairs exactly as the construction's ``pair_to_side`` does (1 = (0,1), 2 = (1,2), 3 =
    (0,2)).

    Args:
        pairs: The lateral pairs: capacity triangle and side, ``(P, 2)``.
        tri_cells: Each capacity triangle's cells.
        tri_vertex: Each capacity triangle's MPAS vertex.
        topo: The dual mesh's topology.
        diri_c0: Each cell's Dirichlet bit.

    Returns:
        The pairs' topology.

    Raises:
        ValueError: If a pair's dual vertex is not on its MPAS edge.
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    lateral_edges = _lateral_edges(pairs, topo)
    for k, (t, sd) in enumerate(pairs):
        la, lb = lateral_edges.side_locals[int(sd)]
        c1, c2 = int(tri_cells[t, la]), int(tri_cells[t, lb])
        lateral_edges.ecells[k] = (c1, c2)
        lateral_edges.own[k] = int(tri_vertex[t])
        e = cast("int", lateral_edges.edge_of.get((c1, c2) if c1 < c2 else (c2, c1)))
        if e is None:
            # no MPAS edge between the face's cells — cannot be margin; the
            # hard rule could never have selected it
            lateral_edges.across[k] = lateral_edges.n_vertices
            lateral_edges.valid[k] = 0.0
            continue
        v1, v2 = int(lateral_edges.voe[e, 0]), int(lateral_edges.voe[e, 1])
        if v1 == lateral_edges.own[k]:
            other = v2
        elif v2 == lateral_edges.own[k]:
            other = v1
        else:
            raise ValueError(
                f"lateral pair {int(t)}/{int(sd)}: its dual vertex {int(lateral_edges.own[k])} is "
                f"not on the MPAS edge {e} between its face cells — topology inconsistency"
            )
        if other < 0:
            # an invalid MPAS vertex: the hard rule skips such edges outright (never margin), so the
            # smooth weight is exactly 0 too
            lateral_edges.across[k] = lateral_edges.n_vertices
            lateral_edges.valid[k] = 0.0
        else:
            lateral_edges.across[k] = other
    not_diri = 1.0 - np.asarray(diri_c0, dtype=np.float64)[lateral_edges.ecells]
    return LateralPairTopology(
        own_vertex=lateral_edges.own,
        across_vertex=lateral_edges.across,
        edge_cells=lateral_edges.ecells,
        not_diri=not_diri,
        valid=lateral_edges.valid,
    )


def _lateral_edges(
    pairs: "np.ndarray",
    topo: "DualTopology",
) -> "types.SimpleNamespace":
    """The edges by cell pair, and the lateral pairs' arrays to fill.

    Args:
        pairs: The lateral pairs: capacity triangle and side, ``(P, 2)``.
        topo: The dual mesh's topology.

    Returns:
        A namespace: ``across``, each pair's cell across the edge; ``ecells``, each pair's edge's
        two cells; ``edge_of``, the edge between each pair of cells, by the pair sorted;
        ``n_vertices``, the vertex count; ``own``, each pair's own cell; ``side_locals``, each quad
        face id's two local cell positions; ``valid``, each pair's weight, 0 where its edge is
        missing; ``voe``, the edges' vertices, ``verticesOnEdge``.
    """
    side_locals = {1: (0, 1), 2: (1, 2), 3: (0, 2)}
    coe = np.asarray(topo.cells_on_edge)
    voe = np.asarray(topo.vertices_on_edge)
    n_vertices = int(np.asarray(topo.cells_on_vertex).shape[0])
    edge_of = {}
    for e in range(coe.shape[0]):
        a, b = int(coe[e, 0]), int(coe[e, 1])
        if a >= 0 and b >= 0:
            edge_of[(a, b) if a < b else (b, a)] = e
    P = pairs.shape[0]
    own = np.empty(P, dtype=np.int64)
    across = np.empty(P, dtype=np.int64)
    ecells = np.empty((P, 2), dtype=np.int64)
    valid = np.ones(P, dtype=np.float64)
    return types.SimpleNamespace(
        across=across,
        ecells=ecells,
        edge_of=edge_of,
        n_vertices=n_vertices,
        own=own,
        side_locals=side_locals,
        valid=valid,
        voe=voe,
    )
