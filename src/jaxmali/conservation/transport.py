"""Layer transport: upwind and flux-corrected advection, the sigma remap and the CFL bound.

Layer transport: per-layer upwind advection, flux-corrected transport, the sigma remap, and the
advective CFL bound, MALI's ``mpas_li_advection.F`` and ``mpas_li_advection_fct*.F`` machinery (line
references in each docstring).
"""

import math
import types
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.operators import (
    cell_edges_values,
    cell_neighbors,
    divergence,
    edge_cells_values,
    edge_stencil_values,
    mesh_any,
    mesh_argmin,
    mesh_min,
    sign_trick_to_edge,
    upwind_to_edge,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState


def advect_layers(
    mesh: Mesh,
    layer_thickness: jax.Array,
    layer_u_edge: jax.Array,
    tracers: jax.Array | None,
    dt: float,
    sign_trick: bool = False,
) -> "tuple[jax.Array, jax.Array | None]":
    """One first-order upwind step of per-layer thickness and tracer advection.

    One first-order upwind step of per-layer thickness (and tracer) advection, MALI's
    ``advect_thickness_tracers_upwind`` (``mpas_li_advection.F:1506-1790``): thickness and every
    tracer share it.

    Per layer k: upstream layer thickness on each edge by velocity sign
    (``calculate_layerThicknessEdge``, fe_rk.F:1489), flux ``u_l * dv * H_edge_l``, tracers advected
    as ``H*T`` products with the upstream tracer value (nonnegative tracers, MALI's sign-trick
    semantics; temperature crosses in Kelvin). Where a layer empties, its tracer resets to zero, as
    the product/thickness division demands.

    Shapes: layer_thickness (L, C); layer_u_edge (L, E) at layer midpoints (average interface
    velocities first, MALI's ``li_layer_normal_velocity``); tracers (T, L, C) or None. Units are the
    caller's (u*dt consistent). Returns (layer_thickness_new, tracers_new).

    ``sign_trick``: the tracer's edge value is MALI's own form,
    :func:`mesh.operators.sign_trick_to_edge`, the upwind value for a non-negative tracer and MALI's
    for a negative one (its damage). Off, the program is the upwind one unchanged.

    Args:
        mesh: The MPAS mesh.
        layer_thickness: Each layer's thickness per cell, ``(L, C)``.
        layer_u_edge: Each layer's midpoint normal velocity per edge, ``(L, E)``.
        tracers: The tracers per layer and cell, ``(T, L, C)``, or None.
        dt: The step's length, in the velocity's time unit.
        sign_trick: Whether the edge thickness takes MALI's sign-trick upwind form.

    Returns:
        The advected layer thicknesses, and the tracers (None where ``tracers`` is).
    """

    def one_layer(h_l: "jax.Array", u_l: "jax.Array") -> tuple:
        h_up = upwind_to_edge(mesh, h_l, u_l)
        flux = u_l * h_up * mesh.dv_edge
        return h_l - dt * divergence(mesh, flux), flux

    h_new, flux = jax.vmap(one_layer)(layer_thickness, layer_u_edge)
    if tracers is None:
        return h_new, None

    def one_tracer_layer(t_l: "jax.Array", u_l: "jax.Array", flux_l: "jax.Array") -> "jax.Array":
        t_up = (sign_trick_to_edge if sign_trick else upwind_to_edge)(mesh, t_l, u_l)
        return divergence(mesh, flux_l * t_up)

    div_ht = jax.vmap(lambda t_lay: jax.vmap(one_tracer_layer)(t_lay, layer_u_edge, flux))(tracers)
    ht_new = layer_thickness[None, :, :] * tracers - dt * div_ht
    safe = h_new[None, :, :] > 0.0
    tracers_new = jnp.where(safe, ht_new / jnp.where(safe, h_new[None, :, :], 1.0), 0.0)
    return h_new, tracers_new


# Flux-corrected transport: `config_thickness_advection` / `config_tracer_advection` = 'fct', MALI
# 175ca1c47's `li_tracer_advection_fct_tend`.
#
# MALI's build is `-O3 -m64 -fdefault-real-8` with no `-march`: double literals, the x86-64
# baseline, no fused multiply-add, no reassociation. So MALI's arithmetic is IEEE double in source
# order, and XLA:CPU's contraction of `a + b*c` into an FMA is the one rewrite that would move it:
# every such product below is held (`held`), the guard `parameterizations.surface` and `energy.py`
# use for the same class.


def held(x: jax.Array) -> jax.Array:
    """``x`` materialised: XLA cannot contract a held product into a fused multiply-add.

    Args:
        x: The value to hold.

    Returns:
        ``x`` unchanged, materialised.
    """
    return jnp.where(x == x, x, 0.0)


def quotient(num: "ArrayLike", den: "float | ArrayLike") -> jax.Array:
    """``num / den`` as IEEE's quotient, the division MALI's build performs.

    XLA:CPU divides by a scalar or a broadcast divisor as a multiply by its reciprocal, eagerly and
    under ``jit`` alike (about 1.5% of draws of ``x / c`` come out 1 ulp off the quotient), so the
    divisor is broadcast to the quotient's shape and held. Under ``vmap`` an unbatched divisor is
    broadcast after the barrier, so a mapped division takes its divisor as a mapped argument
    (:func:`fct_advect`) or happens outside the map.

    Args:
        num: The numerator.
        den: The denominator.

    Returns:
        ``num / den`` as a true quotient.
    """
    shape = jnp.broadcast_shapes(jnp.shape(num), jnp.shape(den))
    return num / jax.lax.optimization_barrier(jnp.broadcast_to(jnp.asarray(den, float), shape))


class FCTGeometry(NamedTuple):
    """MALI's FCT stencils on the mesh, the static half of ``li_tracer_advection_fct_shared_init``.

    MALI's FCT stencils on the mesh, the static half of ``li_tracer_advection_fct_shared_init``
    (``mpas_li_advection_fct_shared.F:81-369``):

    * ``cell_edges`` (C, M): ``edgesOnCell`` in its order as mesh-edge indices, ``n_edges`` in an
      empty slot or for a domain-boundary edge (off the mesh; its flux is zero, asserted where
      MALI's is read); ``cell_edge_sign`` is ``edgeSignOnCell`` (−1 where the cell is the edge's
      first, ``mpas_li_mesh.F:559-563``), 0 in an empty slot; ``cell_edge_dv`` its ``dvEdge``;
    * ``cells_on_cell`` (C, M): ``cellsOnCell``, ``n_cells`` for MALI's pad cell (a missing
      neighbour, read as no ice, and by the bounds as the tracer's pad value, :func:`fct_advect`);
      ``valid_slot`` marks the slots MALI's loops visit;
    * ``stencil`` (E, S): each mesh edge's ``advCellsForEdge`` in global-ID order (the order its sum
      runs), ``n_cells`` in a pad slot; ``coef`` / ``coef_3rd`` its ``advCoefs`` / ``advCoefs3rd``.
      MALI's pad cell, when a stencil holds it, carries coefficient 0 (its cell's fit is skipped,
      ``:497-502``) and value 0, so it is dropped.
    """

    cell_edges: np.ndarray
    cell_edge_sign: np.ndarray
    cell_edge_dv: np.ndarray
    cells_on_cell: np.ndarray
    valid_slot: np.ndarray
    stencil: np.ndarray
    coef: np.ndarray
    coef_3rd: np.ndarray


def migs(a: np.ndarray) -> np.ndarray:
    """MPAS's Gaussian elimination with scaled partial pivoting, on a stack of matrices.

    MPAS's ``mpas_migs`` / ``mpas_elgs`` (Tao Pang's scaled partial-pivoting elimination,
    ``mpas_matrix_operations.F:456-564``) on a stack of matrices (..., n, n), each operation in the
    source's order, so every matrix's arithmetic is the scalar routine's.

    The rows are swapped in storage where ``elgs`` swaps ``indx`` (storage row ``p`` holds the
    source's row ``indx(p)``, its scale beside it): each element sees the source's operations in the
    source's order, bitwise the index-vector form, on contiguous slices.

    Args:
        a: The matrices, ``(..., n, n)``.

    Returns:
        Their inverses, ``(..., n, n)``.
    """
    stack = a.shape[:-2]
    n = a.shape[-1]
    a = a.reshape((-1, n, n)).copy()
    perm = _elgs(a, n)
    b = (perm[:, :, None] == np.arange(n)).astype(np.float64)  # the identity's row indx(p)
    for i in range(n - 1):  # every row below i at once: b(j) - a(j,i) * b(i), the source's
        b[:, i + 1 :] = b[:, i + 1 :] - a[:, i + 1 :, i][:, :, None] * b[:, i, None, :]
    x = np.zeros_like(a)
    x[:, n - 1] = b[:, n - 1] / a[:, n - 1, n - 1][:, None]
    for j in range(n - 2, -1, -1):
        xj = b[:, j]
        for k in range(j + 1, n):
            xj = xj - a[:, j, k][:, None] * x[:, k]
        x[:, j] = xj / a[:, j, j][:, None]
    return x.reshape(stack + (n, n))


def _elgs(
    a: "np.ndarray",
    n: "int",
) -> "np.ndarray":
    """MPAS's ``ELGS``: each matrix eliminated in place with scaled partial pivoting.

    Args:
        a: The matrices, ``(..., n, n)``.
        n: The matrices' order.

    Returns:
        Each matrix's pivot order.
    """
    g = a.shape[0]
    rows = np.arange(g)
    c = np.zeros((g, n))
    for i in range(n):
        c1 = np.zeros(g)
        for j in range(n):
            c1 = np.maximum(c1, np.abs(a[:, i, j]))
        c[:, i] = c1
    perm = np.tile(np.arange(n), (g, 1))  # the source's indx
    for j in range(n - 1):
        pi1 = np.zeros(g)
        k: np.ndarray | int = np.full(g, j)
        for i in range(j, n):
            pi = np.abs(a[:, i, j]) / c[:, i]
            take = pi > pi1
            pi1 = np.where(take, pi, pi1)
            k = np.where(take, i, k)
        for arr in (a, c, perm):
            held = arr[:, j].copy()
            arr[:, j] = arr[rows, k]
            arr[rows, k] = held
        pj = a[:, j + 1 :, j] / a[:, j, j][:, None]  # every row below j at once: each element
        a[:, j + 1 :, j] = pj  # is the source's a(i,k) - pj(i) * a(j,k), unchanged
        a[:, j + 1 :, j + 1 :] = a[:, j + 1 :, j + 1 :] - pj[:, :, None] * a[:, j, None, j + 1 :]
    return perm


def fct_geometry(
    n_edges_on_cell: np.ndarray,
    edges_on_cell: np.ndarray,
    cells_on_cell: np.ndarray,
    cells_on_edge: np.ndarray,
    dc_edge: np.ndarray,
    dv_edge: np.ndarray,
    angle_edge: np.ndarray,
    index_to_cell_id: np.ndarray,
) -> FCTGeometry:
    """:class:`FCTGeometry` from MALI's file connectivity.

    :class:`FCTGeometry` from MALI's file connectivity (0-based, −1 where the file holds 0),
    computed as MALI computes it:

    * ``computeDerivTwo`` (``mpas_li_advection_fct_shared.F:391-775``, the planar branch): per cell
      with every neighbour present, the quadratic fit ``b = (AᵀA)⁻¹Aᵀ`` over the cell and its
      neighbours at ``dcEdge (cos θ, sin θ)``, θ = ``angleEdge`` (− π on the edge's second cell), by
      ``mpas_poly_fit_2`` (the weights are the identity, so ``AᵀH`` is ``Aᵀ`` exactly) and
      :func:`migs`; then ``derivTwo = 2cos²θ b₄ + 2cosθsinθ b₅ + 2sin²θ b₆`` per edge side;
    * the per-edge coefficients (``:181-351``): ``derivTwo`` accumulated onto the stencil in the
      source's order (cell 1, its neighbours, cell 2, its neighbours; the third-order term with cell
      2's sign flipped), then ``−(dc² ·)/12``, ``+ 0.5`` on the edge's two cells, ``× dvEdge``.

    Every sum runs in the source's order and the trigonometry is libm's (``math.cos``): MALI's
    binary imports libmvec's two-lane ``cos`` / ``sin`` too, and which loop vectorises is the
    compiler's, so the coefficients' last bit is that library class.

    Args:
        n_edges_on_cell: ``nEdgesOnCell``.
        edges_on_cell: ``edgesOnCell``, 0-based.
        cells_on_cell: ``cellsOnCell``, 0-based.
        cells_on_edge: ``cellsOnEdge``, 0-based.
        dc_edge: ``dcEdge`` [m].
        dv_edge: ``dvEdge`` [m].
        angle_edge: ``angleEdge`` [rad].
        index_to_cell_id: ``indexToCellID``.

    Returns:
        The geometry.
    """
    fct_index_arrays = _fct_index_arrays(
        cells_on_cell,
        cells_on_edge,
        dc_edge,
        dv_edge,
        edges_on_cell,
        index_to_cell_id,
        n_edges_on_cell,
    )
    # the angle each cell sees on each of its edges (`:559-567`, `:737-741`)
    fct_edge_frames = _fct_edge_frames(
        angle_edge,
        fct_index_arrays.cells,
        fct_index_arrays.coc,
        fct_index_arrays.coe,
        fct_index_arrays.dc,
        fct_index_arrays.eoc,
        fct_index_arrays.valid,
    )
    # A: row 0 the cell itself, row i+1 neighbour i; an unvisited row is zero and adds exact zeros
    d_side = _fct_deriv_two(
        fct_edge_frames.cos_v,
        fct_edge_frames.do_cell,
        fct_index_arrays.eoc,
        fct_edge_frames.first,
        fct_index_arrays.m,
        fct_index_arrays.n_cells,
        fct_index_arrays.n_file_edges,
        fct_edge_frames.sin_v,
        fct_index_arrays.valid,
        fct_edge_frames.xp,
        fct_edge_frames.yp,
    )

    # the mesh's edges: the file's interior ones (`mesh.io.load_mpas_mesh`'s subset)
    fct_mesh_edges = _fct_mesh_edges(fct_index_arrays.coe, d_side, fct_index_arrays.n_file_edges)
    # the stencil: the two cells and their neighbours, unique, in global-ID order
    stencil, width = _fct_stencil_cells(
        fct_mesh_edges.c1,
        fct_mesh_edges.c2,
        fct_index_arrays.coc,
        fct_index_arrays.gid,
        fct_index_arrays.n_cells,
        fct_mesh_edges.n_edges,
        fct_index_arrays.valid,
    )
    adv, adv3, pos, rows = _fct_stencil_sums(
        fct_mesh_edges.c1,
        fct_mesh_edges.c2,
        fct_index_arrays.coc,
        fct_mesh_edges.dmesh,
        fct_index_arrays.m,
        fct_index_arrays.n_cells,
        fct_mesh_edges.n_edges,
        stencil,
        fct_index_arrays.valid,
        width,
    )
    dce = fct_index_arrays.dc[fct_mesh_edges.interior][:, None]
    adv = -((dce * dce) * adv / 12.0)
    adv3 = -((dce * dce) * adv3 / 12.0)
    adv, adv3 = _fct_stencil_coefficients(
        adv,
        adv3,
        fct_mesh_edges.c1,
        fct_mesh_edges.c2,
        fct_index_arrays.dv,
        fct_mesh_edges.interior,
        fct_index_arrays.n_cells,
        pos,
        rows,
        stencil,
    )

    mesh_edge = np.where(
        fct_index_arrays.valid, fct_mesh_edges.file_to_mesh[fct_edge_frames.e_safe], -1
    )
    on_mesh = mesh_edge >= 0
    sign = np.where(fct_edge_frames.first, -1.0, 1.0)
    return FCTGeometry(
        cell_edges=np.where(on_mesh, mesh_edge, fct_mesh_edges.n_edges).astype(np.int32),
        cell_edge_sign=np.where(on_mesh, sign, 0.0),
        cell_edge_dv=np.where(on_mesh, fct_index_arrays.dv[fct_edge_frames.e_safe], 0.0),
        cells_on_cell=np.where(
            fct_index_arrays.valid & (fct_index_arrays.coc >= 0),
            fct_index_arrays.coc,
            fct_index_arrays.n_cells,
        ).astype(np.int32),
        valid_slot=fct_index_arrays.valid,
        stencil=stencil.astype(np.int32),
        coef=adv,
        coef_3rd=adv3,
    )


def _fct_index_arrays(
    cells_on_cell: "np.ndarray",
    cells_on_edge: "np.ndarray",
    dc_edge: "np.ndarray",
    dv_edge: "np.ndarray",
    edges_on_cell: "np.ndarray",
    index_to_cell_id: "np.ndarray",
    n_edges_on_cell: "np.ndarray",
) -> "types.SimpleNamespace":
    """The mesh's connectivity as integer arrays, and the cells' slot validity.

    Args:
        cells_on_cell: ``cellsOnCell``, 0-based.
        cells_on_edge: ``cellsOnEdge``, 0-based.
        dc_edge: ``dcEdge`` [m].
        dv_edge: ``dvEdge`` [m].
        edges_on_cell: ``edgesOnCell``, 0-based.
        index_to_cell_id: ``indexToCellID``.
        n_edges_on_cell: ``nEdgesOnCell``.

    Returns:
        A namespace: ``cells``, the cell indices; ``coc``, the cells' neighbours, ``cellsOnCell`` as
        integers; ``coe``, the edges' cells, ``cellsOnEdge`` as integers; ``dc``, the distance
        between the edge's cells [m]; ``dv``, the edge lengths [m]; ``eoc``, the cells' edges,
        ``edgesOnCell`` as integers; ``gid``, the cells' global ids; ``m``, the maximum edges of a
        cell; ``n_cells``, the cell count; ``n_file_edges``, the file's edge count; ``valid``, the
        cells' real edge slots.
    """
    noc = np.asarray(n_edges_on_cell, np.int64)
    eoc = np.asarray(edges_on_cell, np.int64)
    coc = np.asarray(cells_on_cell, np.int64)
    coe = np.asarray(cells_on_edge, np.int64)
    dc = np.asarray(dc_edge, np.float64)
    dv = np.asarray(dv_edge, np.float64)
    gid = np.asarray(index_to_cell_id, np.int64)
    n_cells, m = coc.shape
    n_file_edges = coe.shape[0]
    valid = np.arange(m)[None, :] < noc[:, None]
    cells = np.arange(n_cells)
    return types.SimpleNamespace(
        cells=cells,
        coc=coc,
        coe=coe,
        dc=dc,
        dv=dv,
        eoc=eoc,
        gid=gid,
        m=m,
        n_cells=n_cells,
        n_file_edges=n_file_edges,
        valid=valid,
    )


def _fct_edge_frames(
    angle_edge: "np.ndarray",
    cells: "np.ndarray",
    coc: "np.ndarray",
    coe: "np.ndarray",
    dc: "np.ndarray",
    eoc: "np.ndarray",
    valid: "np.ndarray",
) -> "types.SimpleNamespace":
    """Each cell's edges in its local frame: their direction, sides and positions.

    Args:
        angle_edge: ``angleEdge`` [rad].
        cells: The cell indices.
        coc: The cells' neighbours, ``cellsOnCell`` as integers.
        coe: The edges' cells, ``cellsOnEdge`` as integers.
        dc: The distance between the edge's cells [m].
        eoc: The cells' edges, ``edgesOnCell`` as integers.
        valid: The cells' real edge slots.

    Returns:
        A namespace: ``cos_v``, the cosine of each edge's angle as its cell sees it; ``do_cell``,
        the cells whose neighbours are all on the mesh; ``e_safe``, the cells' edges, padded slots
        at edge 0; ``first``, whether the cell is its edge's first cell; ``sin_v``, the sine of each
        edge's angle as its cell sees it; ``xp``, the x offset to each neighbour, in the cell's
        frame [m]; ``yp``, the y offset to each neighbour, in the cell's frame [m].
    """
    e_safe = np.where(valid, eoc, 0)
    first = coe[e_safe, 0] == cells[:, None]
    angle = np.where(first, angle_edge[e_safe], angle_edge[e_safe] - math.pi)
    flat = angle[valid]
    cos_v = np.zeros_like(angle)
    sin_v = np.zeros_like(angle)
    cos_v[valid] = np.fromiter(map(math.cos, flat.tolist()), float, flat.size)
    sin_v[valid] = np.fromiter(map(math.sin, flat.tolist()), float, flat.size)
    xp = np.where(valid, dc[e_safe] * cos_v, 0.0)
    yp = np.where(valid, dc[e_safe] * sin_v, 0.0)
    do_cell = ~np.any(valid & (coc < 0), axis=1)
    return types.SimpleNamespace(
        cos_v=cos_v, do_cell=do_cell, e_safe=e_safe, first=first, sin_v=sin_v, xp=xp, yp=yp
    )


def _fct_deriv_two(
    cos_v: "np.ndarray",
    do_cell: "np.ndarray",
    eoc: "np.ndarray",
    first: "np.ndarray",
    m: "int",
    n_cells: "int",
    n_file_edges: "int",
    sin_v: "np.ndarray",
    valid: "np.ndarray",
    xp: "np.ndarray",
    yp: "np.ndarray",
) -> "np.ndarray":
    """MPAS's ``derivTwo``: each edge side's second-derivative coefficients on the cell's list.

    Args:
        cos_v: The cosine of each edge's angle as its cell sees it.
        do_cell: The cells whose neighbours are all on the mesh.
        eoc: The cells' edges, ``edgesOnCell`` as integers.
        first: Whether the cell is its edge's first cell.
        m: The maximum edges of a cell.
        n_cells: The cell count.
        n_file_edges: The file's edge count.
        sin_v: The sine of each edge's angle as its cell sees it.
        valid: The cells' real edge slots.
        xp: The x offset to each neighbour, in the cell's frame [m].
        yp: The y offset to each neighbour, in the cell's frame [m].

    Returns:
        The second-derivative coefficients per file edge and side, on the cell's list.
    """
    amat = np.zeros((n_cells, m + 1, 6))
    amat[:, 0, 0] = 1.0
    amat[:, 1:, 0] = np.where(valid, 1.0, 0.0)
    amat[:, 1:, 1] = xp
    amat[:, 1:, 2] = yp
    amat[:, 1:, 3] = xp * xp
    amat[:, 1:, 4] = xp * yp
    amat[:, 1:, 5] = yp * yp
    atha = np.zeros((n_cells, 6, 6))
    for k in range(m + 1):  # matmul(ath, a): each element summed over k in order
        atha = atha + amat[:, k, :, None] * amat[:, k, None, :]
    inv = migs(atha)
    bmat = np.zeros((n_cells, 6, m + 1))
    for k in range(6):  # matmul(atha_inv, ath)
        bmat = bmat + inv[:, :, k, None] * amat[:, None, :, k]
    cos2t = cos_v * cos_v
    sin2t = sin_v * sin_v
    costsint = cos_v * sin_v
    # derivTwo(j, side, iEdge) for j over the cell's list (itself, then its neighbours)
    deriv = (
        (2.0 * cos2t)[:, :, None] * bmat[:, None, 3, :]
        + (2.0 * costsint)[:, :, None] * bmat[:, None, 4, :]
    ) + (2.0 * sin2t)[:, :, None] * bmat[:, None, 5, :]
    deriv = np.where((valid & do_cell[:, None])[:, :, None], deriv, 0.0)
    d_side = np.zeros((n_file_edges, 2, m + 1))
    slot_c, slot_s = np.nonzero(valid)
    side = np.where(first[slot_c, slot_s], 0, 1)
    d_side[eoc[slot_c, slot_s], side] = deriv[slot_c, slot_s]
    return d_side


def _fct_mesh_edges(
    coe: "np.ndarray",
    d_side: "np.ndarray",
    n_file_edges: "int",
) -> "types.SimpleNamespace":
    """The interior edges in mesh numbering, with their two cells and coefficients.

    Args:
        coe: The edges' cells, ``cellsOnEdge`` as integers.
        d_side: The second-derivative coefficients per file edge and side, on the cell's list.
        n_file_edges: The file's edge count.

    Returns:
        A namespace: ``c1``, each mesh edge's first cell; ``c2``, each mesh edge's second cell;
        ``dmesh``, the second-derivative coefficients of the mesh's edges; ``file_to_mesh``, each
        file edge's mesh edge, -1 for a boundary edge; ``interior``, the file edges with a cell on
        each side; ``n_edges``, the mesh's edge count, the interior file edges.
    """
    interior = (coe[:, 0] >= 0) & (coe[:, 1] >= 0)
    file_to_mesh = np.full(n_file_edges, -1, np.int64)
    file_to_mesh[interior] = np.arange(int(interior.sum()))
    n_edges = int(interior.sum())
    c1, c2 = coe[interior, 0], coe[interior, 1]
    dmesh = d_side[interior]
    return types.SimpleNamespace(
        c1=c1, c2=c2, dmesh=dmesh, file_to_mesh=file_to_mesh, interior=interior, n_edges=n_edges
    )


def _fct_stencil_cells(
    c1: "np.ndarray",
    c2: "np.ndarray",
    coc: "np.ndarray",
    gid: "np.ndarray",
    n_cells: "int",
    n_edges: "int",
    valid: "np.ndarray",
) -> "tuple[np.ndarray, int]":
    """The advection stencil's cells per edge.

    Its two cells and their neighbours, unique, in global-ID order.

    Args:
        c1: Each mesh edge's first cell.
        c2: Each mesh edge's second cell.
        coc: The cells' neighbours, ``cellsOnCell`` as integers.
        gid: Each cell's global ID.
        n_cells: The cell count.
        n_edges: The mesh's edge count, the interior file edges.
        valid: The cells' real edge slots.

    Returns:
        The stencil's cells per edge (``n_cells`` past an edge's last), and the stencil's width.
    """
    cand = np.concatenate([c1[:, None], c2[:, None], coc[c1], coc[c2]], axis=1)
    cand_valid = np.concatenate([np.ones((n_edges, 2), bool), valid[c1], valid[c2]], axis=1) & (
        cand >= 0
    )
    key = np.where(cand_valid, gid[np.maximum(cand, 0)], np.iinfo(np.int64).max)
    order = np.argsort(key, axis=1, kind="stable")
    key_s = np.take_along_axis(key, order, 1)
    cand_s = np.take_along_axis(cand, order, 1)
    keep = (key_s != np.iinfo(np.int64).max) & np.concatenate(
        [np.ones((n_edges, 1), bool), key_s[:, 1:] != key_s[:, :-1]], axis=1
    )
    width = int(keep.sum(axis=1).max())
    rank = np.cumsum(keep, axis=1) - 1
    stencil = np.full((n_edges, width), n_cells, np.int64)
    r_e, r_s = np.nonzero(keep)
    stencil[r_e, rank[r_e, r_s]] = cand_s[r_e, r_s]
    return stencil, width


def _fct_stencil_sums(
    c1: "np.ndarray",
    c2: "np.ndarray",
    coc: "np.ndarray",
    dmesh: "np.ndarray",
    m: "int",
    n_cells: "int",
    n_edges: "int",
    stencil: "np.ndarray",
    valid: "np.ndarray",
    width: "int",
) -> "tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], np.ndarray], np.ndarray]":
    """The mesh's second-derivative sums on each edge's stencil.

    Args:
        c1: Each mesh edge's first cell.
        c2: Each mesh edge's second cell.
        coc: The cells' neighbours, ``cellsOnCell`` as integers.
        dmesh: The second-derivative coefficients of the mesh's edges.
        m: The maximum edges of a cell.
        n_cells: The cell count.
        n_edges: The mesh's edge count, the interior file edges.
        stencil: The stencil's cells per edge.
        valid: The cells' real edge slots.
        width: The stencil's width.

    Returns:
        The second-order sums per edge and stencil cell, the third-order sums, the function giving
        a cell's place in its edge's stencil, and the edges' indices.
    """
    rows = np.arange(n_edges)

    def pos(cell: np.ndarray) -> np.ndarray:
        return np.argmax(stencil == cell[:, None], axis=1)

    adv = np.zeros((n_edges, width))
    adv3 = np.zeros((n_edges, width))
    for cell_of, side_i, sign3 in ((c1, 0, 1.0), (c2, 1, -1.0)):
        p = pos(cell_of)
        adv[rows, p] = adv[rows, p] + dmesh[:, side_i, 0]
        adv3[rows, p] = adv3[rows, p] + sign3 * dmesh[:, side_i, 0]
        for s in range(m):
            nb = coc[cell_of, s]
            live = valid[cell_of, s] & (nb >= 0)
            p = pos(np.where(live, nb, n_cells))
            add = np.where(live, dmesh[:, side_i, s + 1], 0.0)
            adv[rows, p] = np.where(live, adv[rows, p] + add, adv[rows, p])
            adv3[rows, p] = np.where(live, adv3[rows, p] + sign3 * add, adv3[rows, p])
    return adv, adv3, pos, rows


def _fct_stencil_coefficients(
    adv: "np.ndarray",
    adv3: "np.ndarray",
    c1: "np.ndarray",
    c2: "np.ndarray",
    dv: "np.ndarray",
    interior: "np.ndarray",
    n_cells: "int",
    pos: "Callable[[np.ndarray], np.ndarray]",
    rows: "np.ndarray",
    stencil: "np.ndarray",
) -> "tuple[np.ndarray, np.ndarray]":
    """The second- and third-order advection coefficients per edge and stencil cell.

    Args:
        adv: The scaled second-order sums per edge and stencil cell.
        adv3: The scaled third-order sums per edge and stencil cell.
        c1: Each mesh edge's first cell.
        c2: Each mesh edge's second cell.
        dv: The edge lengths [m].
        interior: The file edges with a cell on each side.
        n_cells: The cell count.
        pos: The function giving a cell's place in its edge's stencil.
        rows: The edges' indices.
        stencil: The stencil's cells per edge.

    Returns:
        The second-order coefficients (the edge's two cells' centred half added) and the
        third-order ones, each weighted by the edge's length and zero off the stencil.
    """
    for cell_of in (c1, c2):
        p = pos(cell_of)
        adv[rows, p] = adv[rows, p] + 0.5
    dve = dv[interior][:, None]
    adv = np.where(stencil < n_cells, dve * adv, 0.0)
    adv3 = np.where(stencil < n_cells, dve * adv3, 0.0)
    return adv, adv3


def fct_geometry_from_grid(grid_path: str) -> FCTGeometry:
    """:func:`fct_geometry` from an MPAS grid file (the reader beside its consumer).

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The geometry of the grid's connectivity.
    """
    import netCDF4

    with netCDF4.Dataset(grid_path) as ds:

        def idx(name: str) -> np.ndarray:
            return ds[name][:].filled(0).astype(np.int64) - 1

        return fct_geometry(
            ds["nEdgesOnCell"][:].filled(0),
            idx("edgesOnCell"),
            idx("cellsOnCell"),
            idx("cellsOnEdge"),
            np.asarray(ds["dcEdge"][:], np.float64),
            np.asarray(ds["dvEdge"][:], np.float64),
            np.asarray(ds["angleEdge"][:], np.float64),
            np.asarray(ds["indexToCellID"][:], np.int64),
        )


def fct_masks(mesh: Mesh, geom: FCTGeometry, dynamic: jax.Array, order: int) -> tuple:
    """MALI's per-step FCT masks.

    MALI's per-step FCT masks (``mpas_li_advection_fct_shared.F:164-199``, `:357-361`) from the
    dynamic-ice bit: ``boundaryCell`` is a cell with a non-dynamic neighbour (MALI's pad cell counts
    as one), ``advMaskHighOrder`` an edge whose cells are neither (zero at order 2), and
    ``advMask2ndOrder`` an edge with dynamic ice on both sides. Returns the two edge masks as 0/1
    floats.

    Args:
        mesh: The MPAS mesh.
        geom: The FCT stencil geometry.
        dynamic: Each cell's dynamic-ice bit.
        order: The horizontal advection order (2 or 3).

    Returns:
        ``advMaskHighOrder`` and ``advMask2ndOrder``, per edge, as 0/1 floats.
    """
    dyn = jnp.asarray(dynamic, dtype=bool)
    nb = cell_neighbors(geom.cells_on_cell, dyn, False)
    boundary = jnp.any(jnp.asarray(geom.valid_slot) & ~nb, axis=1)
    pair_b = edge_cells_values(mesh, boundary)
    pair_d = edge_cells_values(mesh, dyn)
    high = ~(pair_b[:, 0] | pair_b[:, 1])
    if order == 2:
        high = jnp.zeros_like(high)
    second = pair_d[:, 0] & pair_d[:, 1]
    return high.astype(jnp.float64), second.astype(jnp.float64)


def _columns(a: jax.Array) -> list:
    """``a``'s columns, the slices ``a[:, j]`` taken by ``lax.split``.

    The forward and its JVP hold the same slices. The VJP differs: the transpose of a column slice
    pads it back to the whole gathered array, so a loop over 8 slots or 13 stencil cells would build
    each cotangent as a chain of pads and adds, evaluated per element. ``split``'s transpose is one
    ``concatenate``; the forward, JVP and VJP are byte for byte the slicing program's.

    Args:
        a: A two-dimensional array.

    Returns:
        Its columns, in order.
    """
    return [c[:, 0] for c in jax.lax.split(a, [1] * a.shape[1], axis=1)]


#: The FCT fluxes' spelling: a declared variant in `model._through`'s terms, off by default and
#: absent from the default's traced program. ``fused`` (the default): XLA fuses the low- and
#: high-order fluxes' computation, the stencil's included, into every per-cell gather that reads
#: them, so it runs once per cell slot in the forward and in both derivative sweeps. ``once``: the
#: two fluxes are one buffer before those gathers (:func:`computed_once`). The forward, the VJP and
#: the VJP program's own primal are the default's byte for byte. The JVP's last bits move (≤ 2e-14
#: norm-relative), since the tangent's products are not held and their contraction follows the
#: fusion layout. FD-gated at first and second order (`tests/unit/test_traced_step_options.py`). It
#: speeds the inversion's held `jax.linearize` product form (`inversion/problem.py`).
FCT_FLUXES: tuple[str, ...] = ("fused", "once")


def _fluxes_once(fluxes: str) -> bool:
    if fluxes not in FCT_FLUXES:
        raise ValueError(f"fct_fluxes must be one of {FCT_FLUXES}, got {fluxes!r}")
    return fluxes == "once"


def computed_once(
    x: "tuple[jax.Array, jax.Array]", live: jax.Array
) -> "tuple[jax.Array, jax.Array]":
    """Float arrays packed into one buffer, computed before the gathers that read it.

    ``x`` (a tuple of float arrays) as one buffer, computed before the gathers that read it
    (:data:`FCT_FLUXES`' ``once``). ``optimization_barrier`` cannot do this, because XLA removes the
    barrier before fusion. A ``lax.cond`` on a runtime predicate can, since its result is a buffer.
    Its branches are the identity and ``x * 1.0`` (exact); they differ so the simplifier keeps
    the conditional. ``live`` is a runtime boolean, unbatched under the caller's ``vmap``.

    Args:
        x: The float arrays.
        live: A runtime boolean.

    Returns:
        ``x``, as one computed buffer.
    """
    return jax.lax.cond(
        live, lambda a: a, lambda a: jax.tree_util.tree_map(lambda b: b * 1.0, a), x
    )


def fct_layer(
    mesh: Mesh,
    geom: FCTGeometry,
    tracer: jax.Array,
    thickness: jax.Array,
    flux: jax.Array,
    dt: float,
    high: jax.Array,
    second: jax.Array,
    coef_3rd_order: float,
    pad: float = 0.0,
    dv_layer: jax.Array | None = None,
    live: jax.Array | None = None,
) -> tuple:
    """One layer of ``li_tracer_advection_fct_tend``.

    One layer of ``li_tracer_advection_fct_tend`` (``mpas_li_advection_fct.F:182-475``), in the
    source's order: the provisional thickness, the neighbours' bounds, the high-order flux over the
    stencil less the upwind flux, the limiter's factors, the rescaled flux, and the tracer after the
    limited horizontal flux. Returns ``(tracer_new, tend, edge_flux)``.

    ``pad`` is the tracer's value at MALI's pad cell, which the bounds read at a domain-boundary
    cell (:func:`fct_advect`). ``dv_layer`` is ``dvEdge`` as this layer's own array, the edge
    flux's divisor (:func:`fct_advect` maps it; absent, ``mesh.dv_edge``). ``live``, given, is
    :data:`FCT_FLUXES`' ``once``: the runtime predicate :func:`computed_once` reads.

    Args:
        mesh: The MPAS mesh.
        geom: The FCT stencil geometry.
        tracer: The layer's tracer per cell.
        thickness: The layer's thickness per cell.
        flux: The layer's thickness-weighted normal velocity per edge.
        dt: The step's length, in the flux's time unit.
        high: ``advMaskHighOrder``, per edge, as 0/1 floats.
        second: ``advMask2ndOrder``, per edge, as 0/1 floats.
        coef_3rd_order: MALI's third-order coefficient (``config_advection_coef_3rd_order``).
        pad: The tracer's value at MALI's pad cell.
        dv_layer: ``dvEdge`` as this layer's own array, or None for ``mesh.dv_edge``.
        live: ``FCT_FLUXES``' ``once`` predicate, or None.

    Returns:
        The tracer after the limited flux, its tendency, and the edge flux.
    """
    fct_layer_constants = _fct_layer_constants(geom, mesh)
    # the provisional layer thickness (`:188-215`)
    h_inv = _fct_inverse_provisional_thickness(
        fct_layer_constants.area,
        dt,
        fct_layer_constants.eps,
        flux,
        geom,
        fct_layer_constants.n_slots,
        fct_layer_constants.sign,
        thickness,
    )
    # the bounds from the neighbours, MALI's pad cell reading the tracer field's own value there
    # (`:247-266`)
    ho, low, t_max, t_min = _fct_fluxes_and_bounds(
        coef_3rd_order,
        fct_layer_constants.dv,
        flux,
        geom,
        high,
        mesh,
        fct_layer_constants.n_slots,
        pad,
        second,
        tracer,
    )
    # the limiter's factors (`:348-397`)
    inv_a = 1.0 / fct_layer_constants.area
    if live is not None:
        low, ho = computed_once((low, ho), live)
    low_c = _columns(cell_edges_values(geom.cell_edges, low, 0.0))
    ho, th, work = _fct_limited_tendency(
        dt,
        fct_layer_constants.eps,
        geom,
        h_inv,
        ho,
        inv_a,
        low_c,
        mesh,
        fct_layer_constants.n_slots,
        fct_layer_constants.sign,
        t_max,
        t_min,
        thickness,
        tracer,
    )
    ho_c = _columns(cell_edges_values(geom.cell_edges, ho, 0.0))
    sf2 = inv_a[:, None] * fct_layer_constants.sign
    for j in range(fct_layer_constants.n_slots):
        work = work + held(sf2[:, j] * ho_c[j])
    tracer_new = (th + held(dt * work)) * h_inv
    # `layerThicknessEdgeFlux = (lowOrderFlx + highOrderFlx) / dvEdge` (`:467-472`), a quotient: the
    # divisor is the layer's own array. Held as `mesh.dv_edge` it would be unbatched under
    # `fct_advect`'s `vmap`, which broadcasts the barrier's output to the layers, and the divide by
    # a broadcast is rewritten into a reciprocal multiply, eager and jitted alike, leaving a sixth
    # of the layer-edge fluxes 1 ulp off MALI's and the tracers' pass off MALI's on the cells
    # advected with them.
    edge_flux = _fct_edge_flux(fct_layer_constants.dv, dv_layer, ho, low)
    return tracer_new, work, edge_flux


def _fct_layer_constants(
    geom: "FCTGeometry",
    mesh: "Mesh",
) -> "types.SimpleNamespace":
    """The layer step's constants: its tolerance, the edge signs and the cell metrics.

    Args:
        geom: The FCT stencil geometry.
        mesh: The MPAS mesh.

    Returns:
        A namespace: ``area``, the cell areas [m^2]; ``dv``, the edge lengths [m]; ``eps``, the
        tolerance a bound's denominator is floored at; ``n_slots``, the edge slots of a cell;
        ``sign``, each cell edge's outward sign.
    """
    eps = 1.0e-10
    sign = jnp.asarray(geom.cell_edge_sign)
    n_slots = sign.shape[1]
    area = mesh.area_cell
    dv = mesh.dv_edge
    return types.SimpleNamespace(area=area, dv=dv, eps=eps, n_slots=n_slots, sign=sign)


def _fct_inverse_provisional_thickness(
    area: "jax.Array | np.ndarray",
    dt: "float",
    eps: "float",
    flux: "jax.Array",
    geom: "FCTGeometry",
    n_slots: "int",
    sign: "jax.Array",
    thickness: "jax.Array",
) -> "jax.Array":
    """The reciprocal of the thickness the low-order fluxes leave, guarded where it vanishes.

    Args:
        area: The cell areas [m^2].
        dt: The step's length, in the flux's time unit.
        eps: The tolerance a bound's denominator is floored at.
        flux: The layer's thickness-weighted normal velocity per edge.
        geom: The FCT stencil geometry.
        n_slots: The edge slots of a cell.
        sign: Each cell edge's outward sign.
        thickness: The layer's thickness per cell.

    Returns:
        The reciprocal of the provisional thickness, 0 where it vanishes.
    """
    flux_c = cell_edges_values(geom.cell_edges, flux, 0.0)
    # The divisors are hidden from the algebraic simplifier (`energy.py:237-273`'s remedy for the
    # same class): inside the scan XLA rewrites `dt / area` and `/ dv` for a constant mesh array
    # into a reciprocal multiply, 1 ulp off MALI's quotient on a quarter of the factors.
    sf = (dt / jax.lax.optimization_barrier(area))[:, None] * jnp.asarray(geom.cell_edge_dv) * sign
    h_prov = thickness
    flux_cj = _columns(flux_c)
    for j in range(n_slots):
        h_prov = h_prov + held(sf[:, j] * flux_cj[j])
    pos = h_prov > eps
    h_inv = jnp.where(pos, 1.0 / jnp.where(pos, h_prov, 1.0), 0.0)
    return h_inv


def _fct_fluxes_and_bounds(
    coef_3rd_order: "float",
    dv: "jax.Array | np.ndarray",
    flux: "jax.Array",
    geom: "FCTGeometry",
    high: "jax.Array",
    mesh: "Mesh",
    n_slots: "int",
    pad: "float",
    second: "jax.Array",
    tracer: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array, jax.Array]":
    """The high-order and upwind fluxes and the tracer's local bounds.

    Args:
        coef_3rd_order: MALI's third-order coefficient (``config_advection_coef_3rd_order``).
        dv: The edge lengths [m].
        flux: The layer's thickness-weighted normal velocity per edge.
        geom: The FCT stencil geometry.
        high: ``advMaskHighOrder``, per edge, as 0/1 floats.
        mesh: The MPAS mesh.
        n_slots: The edge slots of a cell.
        pad: The tracer's value at MALI's pad cell.
        second: ``advMask2ndOrder``, per edge, as 0/1 floats.
        tracer: The layer's tracer per cell.

    Returns:
        ``ho``, the high-order flux, less the upwind flux; ``low``, the upwind flux; ``t_max``, the
        tracer's local maximum, the cell's and its neighbours'; ``t_min``, the tracer's local
        minimum, the cell's and its neighbours'.
    """
    nbr = _columns(cell_neighbors(geom.cells_on_cell, tracer, pad))
    valid = jnp.asarray(geom.valid_slot)
    t_max = tracer
    t_min = tracer
    for j in range(n_slots):
        t_max = jnp.where(valid[:, j], jnp.maximum(t_max, nbr[j]), t_max)
        t_min = jnp.where(valid[:, j], jnp.minimum(t_min, nbr[j]), t_min)
    # the high-order flux, less the upwind flux (`:276-329`)
    sten = _columns(edge_stencil_values(geom.stencil, tracer, 0.0))
    coef = jnp.asarray(geom.coef)
    coef3 = jnp.asarray(geom.coef_3rd) * coef_3rd_order
    wgt = flux * high
    sgn = jnp.where(jnp.signbit(flux), -1.0, 1.0)
    flx = jnp.zeros_like(flux)
    for i in range(coef.shape[1]):
        flx = flx + held((sten[i] * wgt) * (coef[:, i] + coef3[:, i] * sgn))
    t1, t2 = _columns(edge_cells_values(mesh, tracer))
    weight = ((second * (1.0 - high)) * (dv * 0.5)) * flux
    low = held(
        cast(
            "jax.Array",
            dv * (held(jnp.maximum(0.0, flux) * t1) + held(jnp.minimum(0.0, flux) * t2)),
        )
    )
    ho = flx + held(weight * (t1 + t2))
    ho = ho - held(low * (high + second * (1.0 - high)))
    return ho, low, t_max, t_min


def _fct_limited_tendency(
    dt: "float",
    eps: "float",
    geom: "FCTGeometry",
    h_inv: "jax.Array",
    ho: "jax.Array",
    inv_a: "jax.Array | np.ndarray",
    low_c: "list[Any]",
    mesh: "Mesh",
    n_slots: "int",
    sign: "jax.Array",
    t_max: "jax.Array",
    t_min: "jax.Array",
    thickness: "jax.Array",
    tracer: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The limited high-order flux and the accumulated tracer tendency.

    Args:
        dt: The step's length, in the flux's time unit.
        eps: The tolerance a bound's denominator is floored at.
        geom: The FCT stencil geometry.
        h_inv: The reciprocal of the provisional thickness, 0 where it vanishes.
        ho: The high-order flux, less the upwind flux.
        inv_a: The reciprocal cell areas.
        low_c: The upwind flux on each cell's edges, by slot.
        mesh: The MPAS mesh.
        n_slots: The edge slots of a cell.
        sign: Each cell edge's outward sign.
        t_max: The tracer's local maximum, the cell's and its neighbours'.
        t_min: The tracer's local minimum, the cell's and its neighbours'.
        thickness: The layer's thickness per cell.
        tracer: The layer's tracer per cell.

    Returns:
        ``ho``, the high-order flux, less the upwind flux; ``th``, the thickness after the step;
        ``work``, the tracer's accumulated tendency.
    """
    ho_c = _columns(cell_edges_values(geom.cell_edges, ho, 0.0))
    sf1 = sign * inv_a[:, None]
    work = jnp.zeros_like(tracer)
    f_out = jnp.zeros_like(tracer)
    f_in = jnp.zeros_like(tracer)
    for j in range(n_slots):
        work = work + held(sf1[:, j] * low_c[j])
        q = sf1[:, j] * ho_c[j]
        f_out = f_out + jnp.minimum(0.0, q)
        f_in = f_in + jnp.maximum(0.0, q)
    th = held(tracer * thickness)
    upwind = (th + held(dt * work)) * h_inv
    t_min_new = upwind + held(held(dt * f_out) * h_inv)
    t_max_new = upwind + held(held(dt * f_in) * h_inv)
    f_in = jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / ((t_max_new - upwind) + eps)))
    f_out = jnp.minimum(1.0, jnp.maximum(0.0, (upwind - t_min) / ((upwind - t_min_new) + eps)))
    # the rescaled high-order flux (`:406-415`) and the accumulated tendency (`:424-451`)
    (fo0, fo1), (fi0, fi1) = (
        _columns(edge_cells_values(mesh, f_out)),
        _columns(edge_cells_values(mesh, f_in)),
    )
    ho = held(jnp.maximum(0.0, ho) * jnp.minimum(fo0, fi1)) + held(
        jnp.minimum(0.0, ho) * jnp.minimum(fi0, fo1)
    )
    return ho, th, work


def _fct_edge_flux(
    dv: "jax.Array | np.ndarray",
    dv_layer: "jax.Array | None",
    ho: "jax.Array",
    low: "jax.Array",
) -> "jax.Array":
    """The edge's tracer flux per unit layer width, zero where the width is.

    Args:
        dv: The edge lengths [m].
        dv_layer: ``dvEdge`` as this layer's own array, or None for ``mesh.dv_edge``.
        ho: The high-order flux, less the upwind flux.
        low: The upwind flux.

    Returns:
        The edge's tracer flux per unit width of the layer.
    """
    den = dv if dv_layer is None else dv_layer
    ok = den > 0.0
    edge_flux = jnp.where(
        ok, (low + ho) / jax.lax.optimization_barrier(jnp.where(ok, den, 1.0)), 0.0
    )
    return edge_flux


def fct_advect(
    mesh: Mesh,
    geom: FCTGeometry,
    tracer: jax.Array,
    thickness: jax.Array,
    flux: jax.Array,
    dt: float,
    *,
    high: jax.Array,
    second: jax.Array,
    coef_3rd_order: float,
    pad: float = 0.0,
    fluxes: str = "fused",
) -> tuple:
    """MALI's FCT advection of a layered tracer, layer by layer.

    MALI's FCT advection of a layered tracer, layer by layer (``tracer``, ``thickness`` (L, C);
    ``flux`` (L, E), the thickness-weighted normal velocity; ``dt`` in the flux's time unit).
    Returns ``(tracer_new, tend, edge_flux)``: the tracer after the limited horizontal flux, the
    tendency, and ``(low + high) / dvEdge`` (MALI's ``layerThicknessEdgeFlux``).

    MALI calls it twice a stage (``mpas_li_advection.F:505-527``): for the thickness, as the tracer,
    with unit thickness and ``layerNormalVelocity`` as the flux (the new layers are then
    ``h + tend·dt``, ``:515``), and for the tracers, on the old layers with the first call's
    ``edge_flux`` as the flux.

    ``pad`` is the tracer's value at MALI's pad cell (index ``nCells + 1``, which ``cellsOnCell``
    names for a missing neighbour): the bounds loop visits it at every domain-boundary cell
    (``mpas_li_advection_fct.F:247-266``), and it holds what the field's allocation left there, its
    Registry default, since no stream writes it: 0 for a layer thickness (the thickness pass),
    273.15 K for ``temperature`` (``Registry.xml:1929``; ``tracer_setup`` copies the whole field,
    ``mpas_li_advection.F:1357``). At an iced boundary cell a melting-point pad lifts the upper
    bound to 273.15 K. The high-order stencil's pad slots carry coefficient 0, so the bounds are its
    only reader.

    ``fluxes`` is :data:`FCT_FLUXES`' spelling: ``fused`` (the default) or ``once``, whose runtime
    predicate is read off the tracer outside the map, so it stays unbatched under it.

    Args:
        mesh: The MPAS mesh.
        geom: The FCT stencil geometry.
        tracer: The tracer per layer and cell, ``(L, C)``.
        thickness: The layer thicknesses per cell, ``(L, C)``.
        flux: The thickness-weighted normal velocity per layer and edge, ``(L, E)``.
        dt: The step's length, in the flux's time unit.
        high: ``advMaskHighOrder``, per edge, as 0/1 floats.
        second: ``advMask2ndOrder``, per edge, as 0/1 floats.
        coef_3rd_order: MALI's third-order coefficient (``config_advection_coef_3rd_order``).
        pad: The tracer's value at MALI's pad cell.
        fluxes: ``FCT_FLUXES``' spelling: how the edge fluxes are computed.

    Returns:
        The tracer after the limited flux, its tendency, and the edge flux.
    """
    live = (tracer[0, 0] == tracer[0, 0]) if _fluxes_once(fluxes) else None
    dv_layers = jnp.broadcast_to(mesh.dv_edge, flux.shape)  # the edge flux's divisor, per layer
    return jax.vmap(
        lambda t, h, f, d: fct_layer(
            mesh, geom, t, h, f, dt, high, second, coef_3rd_order, pad, dv_layer=d, live=live
        )
    )(tracer, thickness, flux, dv_layers)


def fct_thickness(
    mesh: Mesh,
    geom: FCTGeometry,
    layers: jax.Array,
    layer_velocity: jax.Array,
    dt: float,
    *,
    high: jax.Array,
    second: jax.Array,
    coef_3rd_order: float,
    fluxes: str = "fused",
) -> tuple:
    """MALI's FCT thickness step.

    MALI's FCT thickness step (``mpas_li_advection.F:508-515``): the layers advected as the tracer
    at unit thickness, then ``layerThickness + tend·dt``. Returns ``(layers_new, edge_flux)``, the
    flux the tracers' pass advects with. ``fluxes``: :func:`fct_advect`'s.

    Args:
        mesh: The MPAS mesh.
        geom: The FCT stencil geometry.
        layers: The layer thicknesses per cell, ``(L, C)``.
        layer_velocity: The layer-midpoint normal velocity per layer and edge.
        dt: The step's length, in the velocity's time unit.
        high: ``advMaskHighOrder``, per edge, as 0/1 floats.
        second: ``advMask2ndOrder``, per edge, as 0/1 floats.
        coef_3rd_order: MALI's third-order coefficient (``config_advection_coef_3rd_order``).
        fluxes: ``FCT_FLUXES``' spelling: how the edge fluxes are computed.

    Returns:
        The new layer thicknesses, and the edge flux the tracers' pass advects with.
    """
    ones = layers * 0.0 + 1.0
    _, tend, edge_flux = fct_advect(
        mesh,
        geom,
        layers,
        ones,
        layer_velocity,
        dt,
        high=high,
        second=second,
        coef_3rd_order=coef_3rd_order,
        fluxes=fluxes,
    )
    return layers + held(tend * dt), edge_flux


class FCTScheme(NamedTuple):
    """What an FCT step reads beside the state.

    The geometry, MALI's dynamic-ice bit at a state (``dynamic_fn(state) -> (n_cells,) bool``, the
    composer's: `extent.dynamic_fraction`, the rule ``li_calculate_mask`` writes), and
    ``li_tracer_advection_fct_init``'s order and its third-order blend
    (``mpas_li_advection_fct.F:576-588``: the coefficient at order 3, zero at 2 and 4), and the
    fluxes' spelling (:data:`FCT_FLUXES`, the caller's argument).
    """

    geometry: FCTGeometry
    dynamic_fn: Any
    order: int
    coef_3rd_order: float
    fluxes: str = "fused"


def fct_scheme_from_config(
    config: "Config",
    geometry: FCTGeometry,
    dynamic_fn: "Callable[[ModelState], jax.Array] | None",
    fluxes: str = "fused",
) -> FCTScheme:
    """The FCT scheme a namelist's advection order selects.

    :class:`FCTScheme` at the namelist's ``config_horiz_tracer_adv_order`` and
    ``config_advection_coef_3rd_order``, with the caller's ``fluxes`` spelling.

    Args:
        config: The case's configuration.
        geometry: The FCT stencil geometry.
        dynamic_fn: Each cell's dynamic-ice bit at a state.
        fluxes: ``FCT_FLUXES``' spelling: how the edge fluxes are computed.

    Returns:
        The scheme.
    """
    _fluxes_once(fluxes)
    order = int(config.horiz_tracer_adv_order)
    coef = float(config.advection_coef_3rd_order) if order == 3 else 0.0
    return FCTScheme(
        geometry=geometry, dynamic_fn=dynamic_fn, order=order, coef_3rd_order=coef, fluxes=fluxes
    )


def fct_layer_step(
    mesh: Mesh,
    scheme: FCTScheme,
    state: "ModelState",
    layers: jax.Array,
    u_layers: jax.Array,
    dt: float,
) -> tuple:
    """The stage's FCT thickness pass at ``state``'s masks.

    ``(layers_new, edge_flux, masks)``, the masks returned so the tracers' pass reads the same ones
    (MALI sets them once a step, `fe_rk.F:333-342`). An SSP-RK stage's masks are its step start's
    (`state.mask_thickness`).

    Args:
        mesh: The MPAS mesh.
        scheme: The FCT scheme.
        state: The model state.
        layers: The layer thicknesses per cell, ``(L, C)``.
        u_layers: The layer-midpoint normal velocity per layer and edge.
        dt: The stage's length [yr].

    Returns:
        The new layer thicknesses, the edge flux, and the two masks.
    """
    held = getattr(state, "mask_thickness", None)
    at = state if held is None else state.with_(H=held)
    high, second = fct_masks(mesh, scheme.geometry, scheme.dynamic_fn(at), scheme.order)
    new, flux = fct_thickness(
        mesh,
        scheme.geometry,
        layers,
        u_layers,
        dt,
        high=high,
        second=second,
        coef_3rd_order=scheme.coef_3rd_order,
        fluxes=scheme.fluxes,
    )
    return new, flux, (high, second)


def column_sum(layers: jax.Array) -> jax.Array:
    """``sum(layerThickness, 1)`` as gfortran evaluates it: the layers added in order from zero.

    Args:
        layers: The layer values per cell, ``(L, C)``.

    Returns:
        Their column sum per cell.
    """
    total = jnp.zeros_like(layers[0])
    for k in range(layers.shape[0]):
        total = total + layers[k]
    return total


def ssp_combine(
    weight: float,
    h_prev: jax.Array,
    h_stage: jax.Array,
    layer_fractions: "ArrayLike",
    t_prev: "jax.Array | None" = None,
    t_stage: "jax.Array | None" = None,
) -> tuple:
    """MALI's SSP Runge-Kutta combination of a stage with the step's start.

    MALI's SSP Runge-Kutta combination of a stage with the step's start (``fe_rk.F:447-467``): the
    layers ``w * Prev + (1 - w) * layer``, each ``thickness * fraction``
    (``li_calculate_layerThickness``, ``mpas_li_setup.F:684``: ``Prev`` from ``prepare_advection``,
    ``fe_rk.F:862``, the stage's after its clamp, ``:1262``); the thickness their column sum
    (``:450``); the temperature ``(w * T_Prev * h_Prev + (1 - w) * T * h_stage) / h`` where the
    combined layer is positive, the stage's elsewhere (``:454-467``). Every product is held, so XLA
    rounds as MALI's scalar loop does. Returns ``(H, T)`` (``T`` None without ``t_prev``).

    Args:
        weight: The step start's weight ``w``.
        h_prev: The thickness per cell at the step's start [m].
        h_stage: The stage's thickness per cell [m].
        layer_fractions: MALI's layer thickness fractions.
        t_prev: Each layer's temperature at the step's start, or None.
        t_stage: The stage's temperature per layer, or None.

    Returns:
        The combined thickness, and the combined temperature (None without ``t_prev``).
    """
    frac = jnp.asarray(layer_fractions)[:, None]
    lay_prev = h_prev[None, :] * frac
    lay_stage = h_stage[None, :] * frac
    w, v = weight, 1.0 - weight
    lay = held(w * lay_prev) + held(v * lay_stage)
    h = column_sum(lay)
    if t_prev is None:
        return h, None
    pos = lay > 0.0
    num = held(held(w * t_prev) * lay_prev) + held(held(v * cast("jax.Array", t_stage)) * lay_stage)
    return h, jnp.where(pos, num / jnp.where(pos, lay, 1.0), cast("jax.Array", t_stage))


def mali_sigma_grid(layer_fractions: "np.ndarray | jax.Array") -> tuple[np.ndarray, np.ndarray]:
    """MALI's vertical grid from its layer fractions.

    MALI's vertical grid from its layer fractions,
    ``(layer_center_sigma, layer_interface_sigma)``, by ``mpas_li_setup.F:231-238``'s recursion:
    each centre the previous centre plus half of each adjacent fraction, each interface the previous
    plus a fraction, the bed interface exactly 1, on the host at construction (the midpoints of a
    ``cumsum`` differ from it in the last bit).

    Args:
        layer_fractions: MALI's layer thickness fractions, top down.

    Returns:
        The layer midpoints' and the interfaces' sigma coordinates.
    """
    f = np.asarray(layer_fractions, dtype=np.float64).ravel()
    n = f.shape[0]
    sc, si = np.empty(n), np.empty(n + 1)
    sc[0], si[0] = 0.5 * f[0], 0.0
    for k in range(1, n):
        sc[k] = sc[k - 1] + 0.5 * f[k - 1] + 0.5 * f[k]
        si[k] = si[k - 1] + f[k - 1]
    si[n] = 1.0
    return sc, si


def vertical_remap(
    layer_thickness: jax.Array,
    tracers: jax.Array | None,
    *,
    layer_fractions: jax.Array,
    layer_interface_sigma: "ArrayLike | None" = None,
) -> tuple:
    """MALI's first-order sigma remap.

    MALI's first-order sigma remap (``vertical_remap``, ``mpas_li_advection.F``): after advection
    the layers no longer satisfy ``H_l = sigma_l * H``; rebin ``H*T`` conservatively onto the sigma
    grid by interval overlap. Returns (layer_thickness_new, tracers_new) with
    ``layer_thickness_new = fractions * H`` exactly; empty columns pass through unchanged (MALI
    skips them).

    In MALI's loop order (``mpas_li_advection.F:2131-2186``; an ``einsum`` would reorder it): the
    column's thickness summed layer by layer, the input interfaces by their recursion with the bed
    pinned to 1, the output interfaces MALI's ``layerInterfaceSigma`` (``layer_interface_sigma``,
    :func:`mali_sigma_grid`'s from the fractions when absent), and each output layer's ``hTsum``
    accumulated over the input layers in order from zero, every product held from its add.

    Args:
        layer_thickness: The layer thicknesses per cell after advection, ``(L, C)``.
        tracers: The tracers per layer and cell, or None.
        layer_fractions: MALI's layer thickness fractions.
        layer_interface_sigma: The output interfaces' sigma coordinates, or None for
            ``mali_sigma_grid``'s.

    Returns:
        The remapped layer thicknesses, and tracers (None where ``tracers`` is).
    """
    frac = jnp.asarray(layer_fractions)
    if layer_interface_sigma is None:
        layer_interface_sigma = mali_sigma_grid(np.asarray(layer_fractions))[1]
    si_out = jnp.asarray(layer_interface_sigma)
    h, n, si_in = _remap_input_interfaces(layer_thickness)
    h_new = frac[:, None] * h[None, :]
    if tracers is None:
        return jnp.where(h[None, :] > 0.0, h_new, layer_thickness), None
    rows = []
    for k2 in range(n):
        acc = jnp.zeros_like(tracers[:, 0, :])
        for k1 in range(n):
            zhi = jnp.minimum(si_in[k1 + 1], si_out[k2 + 1])
            zlo = jnp.maximum(si_in[k1], si_out[k2])
            overlap = held(jnp.maximum(zhi - zlo, 0.0) * h)
            acc = acc + held(tracers[:, k1, :] * overlap[None, :])
        rows.append(acc)
    ht_sum = jnp.stack(rows, axis=1)  # (T, L, C)
    keep = h[None, None, :] > 0.0
    # Guard the denominator with the consumer's own mask. `ht_sum / jnp.maximum(h_new, 1e-300)` is a
    # clean 0 at an empty column, but its derivative `-ht_sum / max(h_new, 1e-300)**2` underflows to
    # 0/0 = NaN in f64, which the `where`'s zero cotangent does not remove. `keep` is exactly the
    # mask the result is selected by, so every selected value is bitwise unchanged by construction.
    tracers_new = ht_sum / jnp.where(keep, h_new[None, :, :], 1.0)
    return (
        jnp.where(h[None, :] > 0.0, h_new, layer_thickness),
        jnp.where(keep, tracers_new, tracers),
    )


def _remap_input_interfaces(
    layer_thickness: "jax.Array",
) -> "tuple[jax.Array, int, list[jax.Array]]":
    """The input column's total thickness, its layer count and its interface sigmas.

    Args:
        layer_thickness: The layer thicknesses per cell after advection, ``(L, C)``.

    Returns:
        ``h``, the column's total thickness, summed in layer order; ``n``, the input layer count;
        ``si_in``, the input layers' interface sigmas, top down.
    """
    n = layer_thickness.shape[0]
    h = layer_thickness[0]
    for k in range(1, n):  # (C,), MALI's sum in layer order
        h = h + layer_thickness[k]
    safe_h = jnp.where(h > 0.0, h, 1.0)
    si_in = [jnp.zeros_like(h)]
    for k in range(1, n):
        si_in.append(si_in[-1] + layer_thickness[k - 1] / safe_h)
    si_in.append(jnp.ones_like(h))  # MALI pins the last input interface to exactly 1
    return h, n, si_in


def advective_cfl_max_dt(mesh: Mesh, u_edge: jax.Array) -> jax.Array:
    """MALI's advective CFL limit on our fields.

    ``min over edges of 0.5 * dcEdge / |u|`` (``mpas_li_advection.F:1928-1938``). MALI applies it
    per layer on dynamic edges; given the depth-averaged velocity this bound is the weaker one,
    since max layer speed >= |u_bar|. Units follow ``u_edge``: m/yr velocities give the limit in
    years. At fixed dt MALI treats a violation as a hard error
    (``mpas_li_time_integration_fe_rk.F:988-994``), not a warning; a step taken above this limit can
    over-drain a cell (negative thickness), so this function is the cause-side check.

    Args:
        mesh: The MPAS mesh.
        u_edge: The edge-normal velocity, per edge or per layer and edge [m yr^-1].

    Returns:
        The step bound, in the velocity's time unit.
    """
    # Guard the denominator. `jnp.maximum(speed, 1e-300)` is not a guard for the derivative: at
    # `speed = 0` the unselected branch evaluates `0.5*dc/1e-300`, reverse mode forms
    # `-0.5*dc/max(...)**2`, which overflows to inf, and `inf * 0` (the `where` mask) is NaN: clean
    # values, NaN gradient. `jnp.where(ok, jnp.maximum(speed, 1e-300), 1.0)` keeps every selected
    # value bitwise and divides by 1.0 on the branch the outer `where` discards, so it changes only
    # the derivative's finiteness.
    speed = jnp.abs(u_edge)
    ok = speed > 0.0
    denom = jnp.where(ok, jnp.maximum(speed, 1e-300), 1.0)
    per_edge = jnp.where(ok, 0.5 * mesh.dc_edge / denom, jnp.inf)
    # mesh-wide: `jnp.min` on one program, the world's minimum in a world
    return mesh_min(per_edge)


def advective_cfl_limiting_edge(mesh: Mesh, u_edge: jax.Array) -> jax.Array:
    """The entry that sets the advective CFL bound.

    The argmin of ``0.5 * dcEdge / |u|`` over the flattened velocity, ``level * n_edges + edge``
    when ``u_edge`` carries layers (MALI's per-layer loop), the edge index when it is
    depth-averaged, and ``-1`` where nothing moves. A diagnostic read beside
    :func:`advective_cfl_max_dt` and recorded per step by the scan (``Trajectory.cfl_edge``), never
    a term of the step: the same guarded quotient, so the entry it names is the one the bound was
    read from. ``int32``, so a padded slot's ``-1`` and a live slot's index share one dtype through
    ``lax.cond``.

    Args:
        mesh: The MPAS mesh.
        u_edge: The edge-normal velocity, per edge or per layer and edge [m yr^-1].

    Returns:
        The limiting entry's flattened index, or ``-1``, as ``int32``.
    """
    # elementwise on the velocity's own shape, then the mesh-wide `any` and the argmin in its
    # flattened order: the same entries in the same order as flattening first, so the same index
    speed = jnp.abs(u_edge)
    ok = speed > 0.0
    dc = jnp.broadcast_to(mesh.dc_edge, u_edge.shape)
    per = jnp.where(ok, 0.5 * dc / jnp.where(ok, jnp.maximum(speed, 1e-300), 1.0), jnp.inf)
    return jnp.where(mesh_any(ok), mesh_argmin(per), -1).astype(jnp.int32)
