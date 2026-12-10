"""Assembled sparse Jacobian of the FO residual: numerics only.

Element-local blocks by ``jacfwd`` over the residual's own element kernels
(``assembly.volume_kernel`` / ``basal_kernel``, the single physics source), vmapped over elements
and scattered straight into CSR: one vectorised pass, a 12×12 dense block per wedge plus a 6×6 per
basal side, which is what Albany/Sacado does.

Sparsity is the element pattern with SDBC rows reduced to their diagonal, per component
(``grid.dirichlet_comps``: MISMIP's free-slip walls constrain U1 only; treating Dirichlet nodes as
fully constrained loses all wall-U0 coupling and stalls Newton, and the value gate's per-component
skip is that fix's standing instrument). Constrained columns scatter to a dump slot (exact zeros,
matching Albany's stored zeros and the derivative of the SDBC overwrite); the solve variant plants
1.0 on constrained diagonals so Newton holds ``du = 0`` there. The lateral term is u-independent and
contributes nothing.
"""

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.core.constants import GRAVITY
from jaxmali.solver.fo import assembly
from jaxmali.solver.fo.assembly import FOGrid

if TYPE_CHECKING:
    from collections.abc import Callable


class FOJacobian(NamedTuple):
    """Static Jacobian machinery for one grid.

    CSR pattern + the element blocks' scatter positions (a trailing dump slot absorbs constrained
    rows/columns).
    """

    n_dofs: int
    indptr: np.ndarray
    indices: np.ndarray
    pos_volume: np.ndarray  # (ne, 6, 2, 6, 2) CSR data positions (or dump)
    pos_basal: np.ndarray  # (nb, 3, 2, 3, 2)
    diri_diag_pos: np.ndarray  # CSR data positions of the SDBC diagonals
    # ``(positions, weights)`` for the capacity constraint rows' diagonals, or ``None`` on every
    # unpadded path. Separate from ``diri_diag_pos`` because those are set to 1 and these are added;
    # see ``scatter_blocks``. Built by ``constraint_diagonals``.
    constraint_diag_pos: tuple | None = None
    # The restriction this pattern was built under, ``(own_node, elems, basal_sel)``, or ``None``
    # when it spans the whole mesh. It is the memo key and the discriminator: a context handed a
    # pattern has to know whether ``pos_volume`` still needs slicing to its own element set, and
    # inferring that from a shape would be an incomplete key. Compared elementwise by
    # :meth:`restricted_to`.
    local_from: tuple | None = None

    def restricted_to(self, own_node: np.ndarray, elems: np.ndarray, basal_sel: np.ndarray) -> bool:
        """True when this pattern was built under exactly this restriction.

        Identity first (the shared-pattern path always hits it: one :class:`FOJacobian` per
        structure, handed to every context that rank builds), then elementwise, which is what makes
        the key complete rather than merely fast. There is no third branch: a pattern that is
        neither identical nor equal is refused, never adopted against a near miss.

        Args:
            own_node: The rank's own nodes, a boolean over nodes, or None for the whole mesh.
            elems: The rank's incident elements, or None for the whole mesh.
            basal_sel: The rank's positions into ``grid.basal_elems``, or None for the whole mesh.

        Returns:
            Whether this pattern was built under exactly this restriction.
        """
        if self.local_from is None:
            return False
        a, b, c = self.local_from
        for held, want in ((a, own_node), (b, elems), (c, basal_sel)):
            if held is want:
                continue
            if held.shape != np.shape(want) or not np.array_equal(held, want):
                return False
        return True


def _node_adjacency(grid: FOGrid) -> list:
    """Per-node set of element-adjacent nodes (self included).

    Args:
        grid: The FO grid.

    Returns:
        Each node's element-adjacent nodes, itself included.
    """
    n = grid.coords.shape[0]
    adj: list[set[int]] = [set() for _ in range(n)]
    for el in grid.conn:
        for a in el:
            adj[a].update(int(x) for x in el)
    return adj


class _ElementParts(NamedTuple):
    """The element kernels' inputs, shared by the forward blocks and the derivative fill."""

    xc: jax.Array
    flow_factor: jax.Array
    stiff_log_n: jax.Array
    s_n: jax.Array
    conn: jax.Array
    qwj: jax.Array
    nbj: jax.Array
    dnbj: jax.Array
    n: float
    ff: float
    rho_g: float


def build_fo_jacobian_vectorised(
    grid: FOGrid,
    *,
    own_node: np.ndarray | None = None,
    elems: np.ndarray | None = None,
    basal_sel: np.ndarray | None = None,
) -> FOJacobian:
    """The CSR pattern and block scatter positions with no Python loops.

    Restricted to the rank's own rows when asked. ``own_node`` is a boolean over nodes, the rank's
    own, node granularity being exact because the row cut is at column boundaries and a column is
    whole vertical lines. ``elems`` is the rank's incident element set
    (:func:`solve.element_ownership_for_rank`'s ``incident``, not ``owner``: a row's column list
    needs every element that touches an owned node, which is precisely the incident cover) and
    ``basal_sel`` positions into ``grid.basal_elems``. All three ``None`` is the whole mesh.
    Unrestricted, every rank would build the entire mesh's pattern and keep its own rows: the
    build's peak, not its retained product, would set the per-rank footprint.

    The restriction is exact, not an approximation: a node's adjacency comes only from elements
    containing it, and every element containing an owned node is in ``elems`` by ``incident``'s own
    definition. So the owned rows' column lists, and therefore ``indices``, ``keys`` and every
    position derived from them, are the same entries the full build produces for those rows, in the
    same ascending order.

    Vectorised because the loop version's cost is CPython's, and it is the whole cost of a FEM
    regeneration at continental size.

    The mechanism rests on a property the loop version already has: each row's column slice is
    ascending (``cs = [2*m + c for m in sorted(adj[node]) for c in (0,1)]``) and rows ascend, so the
    global array of keys ``r * n_dofs + c`` is sorted by construction. Every one of the ``ne * 144``
    dict lookups therefore collapses to a single ``np.searchsorted`` of the broadcast query keys
    against that sorted array. Keys fit int64 while ``n_dofs**2`` stays below int64's 9.2e18 (about
    3e9 dofs).

    The node adjacency is built the same way: every (a, b) pair within an element is adjacent, so
    ``np.unique`` over the broadcast pairs gives it sorted, replacing ``ne * 36`` set operations.

    Dirichlet rows and columns go to the dump slot by ``np.where`` rather than ``continue``, which
    is what keeps the whole thing branch-free.

    Args:
        grid: The FO grid.
        own_node: The rank's own nodes, a boolean over nodes, or None for the whole mesh.
        elems: The rank's incident elements, or None for the whole mesh.
        basal_sel: The rank's positions into ``grid.basal_elems``, or None for the whole mesh.

    Returns:
        The CSR pattern and the blocks' scatter positions.

    Raises:
        ValueError: If the restriction is given in part, or the pattern's size exceeds int32.
    """
    # All three or none. A half-restriction is not a smaller pattern, it is a wrong one (restricting
    # the rows without the elements leaves ghost columns unbuilt, restricting the elements without
    # the rows leaves owned rows short) and both failures are silent in the assembled values.
    # Refused, not defaulted.
    _refuse_partial_restriction(own_node, elems, basal_sel)
    n_nodes = int(grid.coords.shape[0])
    n_dofs = 2 * n_nodes
    conn_full = np.asarray(grid.conn, dtype=np.int64)
    # The element set is the only O(ne) input, so restricting it here is what makes every array
    # below divide with rank count.
    conn = conn_full if elems is None else conn_full[np.asarray(elems, dtype=np.int64)]
    ne, nn = conn.shape
    if own_node is None:
        own_node = np.ones(n_nodes, dtype=bool)
    else:
        own_node = np.asarray(own_node, dtype=bool)
        assert own_node.shape == (n_nodes,), (
            f"own_node must be a boolean over the {n_nodes} nodes, got {own_node.shape}"
        )
    own_dof = np.repeat(own_node, 2)

    # --- the Dirichlet dof set, as a boolean over rows ------------------------
    diri_dof = _dirichlet_dofs(n_dofs, grid)

    counts, diri_own, indices, indptr, nnz = _csr_rows(
        conn, nn, own_node, own_dof, diri_dof, n_dofs, n_nodes
    )

    # --- positions: one searchsorted over the globally sorted keys -------------
    return _scatter_positions(
        n_dofs,
        counts,
        indices,
        nnz,
        diri_dof,
        own_dof,
        grid,
        basal_sel,
        conn_full,
        diri_own,
        elems,
        own_node,
        indptr,
        conn,
    )


def _refuse_partial_restriction(
    own_node: "np.ndarray | None", elems: "np.ndarray | None", basal_sel: "np.ndarray | None"
) -> "None":
    _given = (own_node is not None, elems is not None, basal_sel is not None)
    if any(_given) and not all(_given):
        raise ValueError(
            "build_fo_jacobian's restriction is all-or-nothing: got own_node="
            f"{_given[0]}, elems={_given[1]}, basal_sel={_given[2]}"
        )


def _owned_adjacency_pairs(
    conn: "np.ndarray", nn: "int", own_node: "np.ndarray", n_nodes: "int"
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    a_all = np.repeat(conn, nn, axis=1).ravel()
    b_all = np.tile(conn, (1, nn)).ravel()
    if not own_node.all():
        keep_pair = own_node[a_all]
        a_all, b_all = a_all[keep_pair], b_all[keep_pair]
    pair_keys = np.unique(a_all * n_nodes + b_all)
    del a_all, b_all
    pa = pair_keys // n_nodes
    pb = pair_keys % n_nodes
    k = np.bincount(pa, minlength=n_nodes)  # neighbours per node (0 where unowned)
    return k, pair_keys, pb


def _dirichlet_dofs(n_dofs: "int", grid: "FOGrid") -> "np.ndarray":
    diri_dof = np.zeros(n_dofs, dtype=bool)
    dn = np.asarray(grid.dirichlet_nodes, dtype=np.int64)
    if dn.size and len(grid.dirichlet_comps):
        comps = np.asarray(list(grid.dirichlet_comps), dtype=np.int64)
        diri_dof[(2 * dn[:, None] + comps[None, :]).ravel()] = True
    return diri_dof


def _csr_rows(
    conn: "np.ndarray",
    nn: "int",
    own_node: "np.ndarray",
    own_dof: "np.ndarray",
    diri_dof: "np.ndarray",
    n_dofs: "int",
    n_nodes: "int",
) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]":
    # --- adjacency: every (a, b) within an element, uniqued and sorted ---------
    # Restricted on `a` (the row node) and not on `b`: an owned row's column list is its full
    # adjacency, ghosts included, or the matrix row would be short.
    k, pair_keys, pb = _owned_adjacency_pairs(conn, nn, own_node, n_nodes)

    # --- per-row counts: 2*k neighbours-dofs, or 1 for a constrained row ------
    # A row this rank does not own gets zero entries — including a Dirichlet one,
    # which would otherwise claim its diagonal slot and corrupt the next row's.
    kd = np.repeat(k, 2)  # per dof row
    counts = np.where(own_dof, np.where(diri_dof, 1, 2 * kd), 0).astype(np.int64)
    indptr = np.zeros(n_dofs + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    nnz = int(indptr[-1])

    indices, diri_own = _column_indices(
        pair_keys, pb, k, n_nodes, nnz, own_dof, diri_dof, counts, indptr
    )
    return counts, diri_own, indices, indptr, nnz


def _column_indices(
    pair_keys: "np.ndarray",
    pb: "np.ndarray",
    k: "np.ndarray",
    n_nodes: "int",
    nnz: "int",
    own_dof: "np.ndarray",
    diri_dof: "np.ndarray",
    counts: "np.ndarray",
    indptr: "np.ndarray",
) -> "tuple[np.ndarray, np.ndarray]":
    # --- indices: per node, the ascending [2*pb, 2*pb+1] block, once per comp --
    cols_per_node = np.empty(2 * pair_keys.size, dtype=np.int64)
    cols_per_node[0::2] = 2 * pb
    cols_per_node[1::2] = 2 * pb + 1
    node_off = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(2 * k, out=node_off[1:])
    src_start = np.repeat(node_off[:-1], 2)  # per dof row

    indices = np.empty(nnz, dtype=np.int64)
    free = own_dof & ~diri_dof
    if free.any():
        lens = counts[free]
        starts = indptr[:-1][free]
        total = int(lens.sum())
        # ragged gather: destination and source offsets without a Python loop
        run = np.repeat(np.cumsum(lens) - lens, lens)
        within = np.arange(total, dtype=np.int64) - run
        dst = np.repeat(starts, lens) + within
        src = np.repeat(src_start[free], lens) + within
        indices[dst] = cols_per_node[src]
    diri_own = diri_dof & own_dof
    if diri_own.any():
        rows_d = np.flatnonzero(diri_own)
        indices[indptr[rows_d]] = rows_d  # the diagonal, exactly as the loop does
    return indices, diri_own


def _scatter_positions(
    n_dofs: "int",
    counts: "np.ndarray",
    indices: "np.ndarray",
    nnz: "int",
    diri_dof: "np.ndarray",
    own_dof: "np.ndarray",
    grid: "FOGrid",
    basal_sel: "np.ndarray | None",
    conn_full: "np.ndarray",
    diri_own: "np.ndarray",
    elems: "np.ndarray | None",
    own_node: "np.ndarray",
    indptr: "np.ndarray",
    conn: "np.ndarray",
) -> "FOJacobian":
    row_of = np.repeat(np.arange(n_dofs, dtype=np.int64), counts)
    keys = row_of * n_dofs + indices
    dump = nnz

    # Positions are int32, and the bound is checked rather than assumed. They index the CSR `data`
    # array, so their range is [0, nnz]; int64 would double `pos_volume` for nothing, and memory,
    # not time, is what binds on the largest meshes. `keys` stays int64: its max is row*n_dofs+col,
    # which int32 cannot hold; the narrowing is on the output of the search, never its input.
    if nnz > np.iinfo(np.int32).max:
        raise ValueError(
            f"nnz = {nnz} exceeds int32; pos_volume/pos_basal must widen to int64 "
            "(and scatter_blocks with them)"
        )
    pos_dtype = np.int32

    def block_positions(node_sets: np.ndarray) -> np.ndarray:
        ns = np.asarray(node_sets, dtype=np.int64)
        m, p = ns.shape
        if m == 0:
            return np.full((0, p, 2, p, 2), dump, dtype=pos_dtype)
        r = 2 * ns[:, :, None, None, None] + np.arange(2)[None, None, :, None, None]
        c = 2 * ns[:, None, None, :, None] + np.arange(2)[None, None, None, None, :]
        r = np.broadcast_to(r, (m, p, 2, p, 2))
        c = np.broadcast_to(c, (m, p, 2, p, 2))
        pos = np.searchsorted(keys, (r * n_dofs + c).ravel()).reshape(m, p, 2, p, 2)
        # A row this rank does not own has no slot to scatter into, so it goes to
        # the dump — the same slot a constrained row/column already goes to, and
        # exactly what the full build's positions became once the context rebased
        # them to the rank's row range.
        bad = diri_dof[r] | diri_dof[c] | ~own_dof[r]
        return np.where(bad, dump, pos).astype(pos_dtype, copy=False)

    be = np.asarray(grid.basal_elems, dtype=np.int64)
    if basal_sel is not None:
        be = be[np.asarray(basal_sel, dtype=np.int64)]
    bnodes = conn_full[be][:, list(assembly.WEDGE_BOTTOM)]
    diri_rows = np.flatnonzero(diri_own).astype(np.int64)
    restricted = (
        None
        if elems is None
        else (own_node, np.asarray(elems, dtype=np.int64), np.asarray(basal_sel, dtype=np.int64))
    )
    return FOJacobian(
        n_dofs=n_dofs,
        indptr=indptr,
        indices=indices,
        pos_volume=block_positions(conn),
        pos_basal=block_positions(bnodes),
        diri_diag_pos=indptr[diri_rows],
        local_from=restricted,
    )


def build_fo_jacobian_loops(grid: FOGrid) -> FOJacobian:
    """The static half: CSR pattern + block scatter positions.

    Args:
        grid: The FO grid.

    Returns:
        The CSR pattern and the blocks' scatter positions.
    """
    n_nodes = grid.coords.shape[0]
    n_dofs = 2 * n_nodes
    diri = {2 * int(nd) + c for nd in grid.dirichlet_nodes for c in grid.dirichlet_comps}
    cols_i = _loop_row_columns(n_nodes, _node_adjacency(grid), diri)
    counts = np.array([len(c) for c in cols_i], dtype=np.int64)
    indptr = np.zeros(n_dofs + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)
    indices = np.concatenate([np.array(c, dtype=np.int64) for c in cols_i])
    nnz = int(indices.size)
    dump = nnz  # trailing slot; sliced off after accumulation

    pos_of = {}
    for r in range(n_dofs):
        for k in range(indptr[r], indptr[r + 1]):
            pos_of[(r, int(indices[k]))] = int(k)

    def block_positions(node_sets: np.ndarray) -> np.ndarray:
        ne, nn = node_sets.shape
        pos = np.full((ne, nn, 2, nn, 2), dump, dtype=np.int64)
        for e in range(ne):
            pos[e] = _loop_element_positions(node_sets[e], pos[e], diri, pos_of)
        return pos

    bnodes = grid.conn[grid.basal_elems][:, list(assembly.WEDGE_BOTTOM)]
    diri_rows = np.array(sorted(diri), dtype=np.int64)
    return FOJacobian(
        n_dofs=n_dofs,
        indptr=indptr,
        indices=indices,
        pos_volume=block_positions(grid.conn),
        pos_basal=block_positions(bnodes),
        diri_diag_pos=indptr[diri_rows],  # each SDBC row holds exactly its diagonal
    )


def _loop_row_columns(n_nodes: int, adj: list, diri: set[int]) -> list[list[int]]:
    rows_i: list[list[int]] = []
    cols_i: list[list[int]] = []
    for node in range(n_nodes):
        neigh = sorted(adj[node])
        for comp in range(2):
            r = 2 * node + comp
            if r in diri:
                rows_i.append([r])
                cols_i.append([r])
                continue
            cs = [2 * m + c for m in neigh for c in range(2)]
            rows_i.append([r] * len(cs))
            cols_i.append(cs)
    return cols_i


def _loop_element_positions(
    nodes: np.ndarray, pos: np.ndarray, diri: set[int], pos_of: dict[tuple[int, int], int]
) -> np.ndarray:
    pos = pos.copy()
    nn = nodes.shape[0]
    for a in range(nn):
        for ca in range(2):
            r = 2 * int(nodes[a]) + ca
            if r in diri:
                continue  # constrained row -> dump
            for b in range(nn):
                for cb in range(2):
                    c = 2 * int(nodes[b]) + cb
                    if c in diri:
                        continue  # constrained column -> dump (stored zero)
                    pos[a, ca, b, cb] = pos_of[(r, c)]
    return pos


def fo_jacobian_blocks(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    geometry: tuple | None = None,
    elem_block: int | None = assembly.ELEM_BLOCK,
    with_state: bool = False,
    lateral_weight: jax.Array | None = None,
    lateral_nodes: jax.Array | None = None,
    lateral_valid: jax.Array | None = None,
    state_only: bool = False,
) -> tuple:
    """The per-element dense Jacobian blocks of the residual.

    The traced half: per-element dense blocks by jacfwd of the residual's own kernels, (ne, 6, 2, 6,
    2) volume and (nb, 3, 2, 3, 2) basal, both (out_node, out_comp, in_node, in_comp). Jit/cache
    this per grid.

    The capacity weight is applied here too. ``fo_residual`` multiplies both the volume and the
    basal element output by ``elem_w(grid)``; without the same factor here, on a fixed-capacity grid
    the Jacobian would carry the padded elements' full contribution against a residual that excludes
    them: J would not be dF/du, the Newton direction would not be a descent direction for ‖F‖, and
    the line search fails whatever the linear solver. A gate that measures only the residual cannot
    see it. Same skip-when-None discipline as the residual: an unpadded grid must stay
    graph-identical, not merely value-identical.

    ``with_state=True`` is the derivative fill: one element pass returning ``(j_vol, j_bas, F, S)``,
    the operator, the residual and the retained linearization state
    ``S = (mu, dmu/dA, dmu/deps, dmu/dk)`` per element per QP. It requires the retained geometry
    table (``geometry``). J and F are the forward's own construction, `jacfwd` of the full kernel
    with the geometry given, the primal kept (`_jacfwd_with_primal`), so the operator is bitwise
    `blocks_jit`'s and the residual `residual_jit`'s; S is the viscosity law at the element with its
    three partials from one `jax.linearize`, computed beside them (J built from S, the stress map
    with the viscosity linearised at the state, is slower and is not used). Its consumers: the
    adjoint's IFT premise check reads F, the transpose solve uses J, and the sweep consumes S
    instead of re-deriving it. The forward's own spelling below is untouched; the three lateral
    arguments exist only so the residual's own term can be assembled.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, or None to recompute it.
        elem_block: The element block the kernels walk, the residual's.
        with_state: Whether the fill returns the residual and the retained state too.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        state_only: Whether only the retained state is returned (with ``with_state``).

    Returns:
        The volume and basal blocks; under ``with_state`` the residual and the retained state too,
        or the state alone under ``state_only``.
    """
    n = grid.n_glen
    ff = 10.0 ** (-10.0 * grid.homotopy)
    rho_g = grid.rho_ice * GRAVITY
    # The input blend takes the live constraint set: without `node_constraint=`, `node_w` would
    # fall back to the closed-over grid's weights while the residual (`assembly.fo_residual`) passes
    # the live ones. The two are identical on every fresh context, and differ the moment a compiled
    # kernel is re-entered by a context whose constraint set moved: the shared executable would zero
    # u at the nodes the donor had constrained, and J would be the exact Jacobian of a different
    # function. Gated by `test_the_jacobian_blends_the_input_velocity_with_the_LIVE_constraint_set`.
    u = assembly.apply_dirichlet(
        jnp.asarray(u, dtype=jnp.float64), grid, dirichlet_values, node_constraint=node_constraint
    )
    s_n = jnp.asarray(fields["surface"])
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    xc, flow_factor, qwj, nbj, dnbj, dnb_mapj = _element_inputs(grid, fields, coords, conn, s_n)
    if with_state and grid.depth_integrated:
        # the retained linearization state feeds the derivative path, whose closed forms are not
        # built for the I4 wedge (`assembly.layered_rule`)
        raise NotImplementedError(
            "Depth Integrated Model: the derivative fill's retained state is not built for the "
            "I4 wedge"
        )

    stiff_log_n = jnp.asarray(fields["stiffness_log"])
    # ``geometry`` is the once-per-state hoist, and it lands here as well as in the residual for the
    # reason `elem_w` is applied here: J must be the Jacobian of the same function the residual
    # evaluates. Feeding the cache to one side only would make J exact for a different forward. Same
    # two-path structure, same graph-identity discipline.
    #
    # The same block size as the residual, and it is not a style choice: the two must map the
    # element axis identically or J is the exact Jacobian of a different function, the same failure
    # mode `elem_w` is applied here to avoid. Both default to `assembly.ELEM_BLOCK`.
    if with_state and state_only:
        # The S-only kernel: the retained linearization state alone (the law's one `linearize` per
        # element per QP on the 46-flop strain inputs), for a backward step whose J the forward
        # already filled and the store restores. `geometry` is required exactly as the fill requires
        # it.
        return _element_state(
            u, grid, geometry, elem_block, (xc, flow_factor, stiff_log_n, s_n, conn, nbj, n, ff)
        )
    if with_state:
        return _derivative_fill(
            u,
            grid,
            fields,
            dirichlet_values,
            coords,
            elem_weight,
            node_constraint,
            geometry,
            elem_block,
            lateral_weight,
            lateral_nodes,
            lateral_valid,
            _ElementParts(xc, flow_factor, stiff_log_n, s_n, conn, qwj, nbj, dnbj, n, ff, rho_g),
        )
    return _forward_blocks(
        u,
        grid,
        fields,
        coords,
        elem_weight,
        node_constraint,
        geometry,
        elem_block,
        _ElementParts(xc, flow_factor, stiff_log_n, s_n, conn, qwj, nbj, dnbj, n, ff, rho_g),
        dnb_mapj,
    )


def _element_inputs(
    grid: FOGrid, fields: dict, coords: jax.Array, conn: jax.Array, s_n: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    qw, nb, dnb, _nb_map, dnb_map = assembly.volume_rule(grid)
    xc = coords[conn]
    flow_factor = assembly.flow_factor_el(grid, fields, xc, s_n, conn)
    qwj, nbj, dnbj = jnp.asarray(qw), jnp.asarray(nb), jnp.asarray(dnb)
    dnb_mapj = None if dnb_map is None else jnp.asarray(dnb_map)
    return xc, flow_factor, qwj, nbj, dnbj, dnb_mapj


def _forward_blocks(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    coords: jax.Array,
    elem_weight: jax.Array | None,
    node_constraint: jax.Array | None,
    geometry: tuple | None,
    elem_block: int | None,
    parts: _ElementParts,
    dnb_mapj: jax.Array | None,
) -> tuple:
    j_vol = _volume_jacobian(u, grid, geometry, elem_block, parts, dnb_mapj)
    ew = assembly.elem_w(grid, elem_weight)
    if ew is not None:
        j_vol = j_vol * ew[:, None, None, None, None]
    bnodes, cols, tw, tb = _basal_columns(u, grid, fields, parts.conn, coords)
    j_bas = jax.vmap(
        lambda ub, bce, hb, bb, mb, neb: jax.jacfwd(
            lambda w: assembly.basal_kernel(w, bce, hb, bb, mb, neb, tw, tb, grid)
        )(ub)
    )(*cols)
    if ew is not None:
        j_bas = j_bas * ew[jnp.asarray(grid.basal_elems)][:, None, None, None, None]
    return _constraint_scaled(j_vol, j_bas, grid, node_constraint, parts.conn, bnodes)


def _volume_jacobian(
    u: jax.Array,
    grid: FOGrid,
    geometry: tuple | None,
    elem_block: int | None,
    parts: _ElementParts,
    dnb_mapj: jax.Array | None,
) -> jax.Array:
    xc, flow_factor, stiff_log_n, s_n, conn, qwj, nbj, dnbj, n, ff, rho_g = parts
    if geometry is None:
        return assembly.map_elements(
            lambda ue, xe, se, fe, ke: jax.jacfwd(
                lambda w: assembly.volume_kernel(
                    w,
                    xe,
                    se,
                    fe,
                    ke,
                    qwj,
                    nbj,
                    dnbj,
                    n,
                    ff,
                    rho_g,
                    guard_degenerate=grid.elem_weight is not None,
                    dnb_map=dnb_mapj,
                )
            )(ue),
            (u[conn], xc, s_n[conn], flow_factor, stiff_log_n[conn]),
            elem_block,
        )
    return assembly.map_elements(
        lambda ue, xe, se, fe, ke, gg, gm: jax.jacfwd(
            lambda w: assembly.volume_kernel(
                w,
                xe,
                se,
                fe,
                ke,
                qwj,
                nbj,
                dnbj,
                n,
                ff,
                rho_g,
                guard_degenerate=grid.elem_weight is not None,
                geom=(gg, gm),
            )
        )(ue),
        (
            u[conn],
            xc,
            s_n[conn],
            flow_factor,
            stiff_log_n[conn],
            geometry[0],
            geometry[1],
        ),
        elem_block,
    )


def _basal_columns(
    u: jax.Array, grid: FOGrid, fields: dict, conn: jax.Array, coords: jax.Array
) -> tuple[jax.Array, tuple, jax.Array, jax.Array]:
    bnodes = conn[jnp.asarray(grid.basal_elems)][:, jnp.asarray(np.array(assembly.WEDGE_BOTTOM))]
    bc = coords[bnodes]
    tw, tb = (jnp.asarray(x) for x in assembly.basal_rule(grid))
    h_n = jnp.asarray(fields["thickness"])
    b_n = jnp.asarray(fields["bed"])
    mu_n = jnp.asarray(fields["mu"])
    ne_n = jnp.asarray(fields["n_eff"])
    cols = (u[bnodes], bc, h_n[bnodes], b_n[bnodes], mu_n[bnodes], ne_n[bnodes])
    return bnodes, cols, tw, tb


def _constraint_scaled(
    j_vol: jax.Array,
    j_bas: jax.Array,
    grid: FOGrid,
    node_constraint: jax.Array | None,
    conn: jax.Array,
    bnodes: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    # ---- the capacity constraint weight scales the element blocks -----------
    # The row is `w*u + (1-w)*F(u)`, so dF/du picks up a factor (1-w) on the output node's rows and
    # a `+w` on its diagonal. The diagonal is planted by `scatter_blocks` (which already owns the
    # SDBC diagonal); here the element blocks are scaled.
    ncw = assembly.node_w(grid, node_constraint)
    if ncw is not None:
        # Both axes. The row is `w*u + (1-w)*F(u_eff)` with `u_eff = (1-w)*u`, so
        #     dF/du = (1-w_out) * (dF/du_eff) * (1-w_in) + w_out * I,
        # the output-node factor from the row blend and the input-node factor from
        # `apply_dirichlet`'s blend. Scaling only the rows would leave a real row coupled to a
        # constrained node's column: mathematically harmless (that value is forced to 0) but an
        # extra nonzero in the operator, and it moves the Krylov space. The identity term is planted
        # by `scatter_blocks`, exactly as the hard SDBC diagonal is.
        rw = (1.0 - ncw)[conn][:, :, None, None, None]
        cw = (1.0 - ncw)[conn][:, None, None, :, None]
        j_vol = j_vol * rw * cw
        j_bas = (
            j_bas
            * (1.0 - ncw)[bnodes][:, :, None, None, None]
            * (1.0 - ncw)[bnodes][:, None, None, :, None]
        )
    return j_vol, j_bas


def _jacfwd_with_primal(
    f: "Callable[[jax.Array], jax.Array]", x: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """``jax.jacfwd(f)(x)`` AND ``f(x)`` from the one forward-mode pass.

    `jacfwd`'s own construction (``vmap(jvp, out_axes=(None, -1))`` over the standard basis, the
    tangent axis unravelled to ``x``'s shape) with the primal it computes and drops kept instead.
    Single-array input and output.

    Args:
        f: The function.
        x: The point.

    Returns:
        ``f(x)`` and its Jacobian.
    """
    basis = jnp.eye(x.size, dtype=x.dtype).reshape((x.size,) + x.shape)
    y, jac = jax.vmap(lambda t: jax.jvp(f, (x,), (t,)), out_axes=(None, -1))(basis)
    return y, jac.reshape(y.shape + x.shape)


def _element_state(
    u: "jax.Array", grid: "FOGrid", geometry: tuple | None, elem_block: int | None, parts: tuple
) -> tuple:
    """``(mu, dmu_dA, dmu_deps, dmu_dk)`` per element per QP at ``(u, theta)``.

    The fill's retained state by itself, the same lines as `_derivative_fill`'s element body minus
    the `jacfwd` beside them. Held to the fill's own S bitwise by `test_fo_adjoint.py`'s retention
    row: if XLA's fusion without the Jacobian beside it moved a bit, the retention would be refused
    there.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, which the fill requires.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        parts: The element kernels' static inputs, unpacked in the fill's order.

    Returns:
        ``(mu, dmu_dA, dmu_deps, dmu_dk)`` per element per QP.

    Raises:
        ValueError: If ``geometry`` is None.
    """
    xc, flow_factor, stiff_log_n, s_n, conn, nbj, n, ff = parts
    if geometry is None:
        raise ValueError("the S-only kernel consumes the retained QP geometry table")

    def one(
        ue: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
    ) -> tuple:
        ugrad0 = assembly.strain_rates(ue, gg)
        eps0 = assembly.effective_strain(ugrad0)
        kq = jnp.einsum("qn,n->q", nbj, ke)
        mu0, lin = jax.linearize(
            lambda a, e, k: assembly.viscosity_qp(a, e, k, n, ff), fe, eps0, kq
        )
        z_a, z_e, z_k = jnp.zeros_like(fe), jnp.zeros_like(eps0), jnp.zeros_like(kq)
        l_a = lin(jnp.ones_like(fe), z_e, z_k)
        l_e = lin(z_a, jnp.ones_like(eps0), z_k)
        l_k = lin(z_a, z_e, jnp.ones_like(kq))
        return mu0, l_a, l_e, l_k

    mu, l_a, l_e, l_k = assembly.map_elements(
        one,
        (u[conn], xc, s_n[conn], flow_factor, stiff_log_n[conn], geometry[0], geometry[1]),
        elem_block,
    )
    return mu, l_a, l_e, l_k


def _derivative_fill(
    u: "jax.Array",
    grid: "FOGrid",
    fields: dict,
    dirichlet_values: "jax.Array | None",
    coords: "jax.Array",
    elem_weight: "jax.Array | None",
    node_constraint: "jax.Array | None",
    geometry: tuple | None,
    elem_block: int | None,
    lateral_weight: "jax.Array | None",
    lateral_nodes: "jax.Array | None",
    lateral_valid: "jax.Array | None",
    parts: _ElementParts,
) -> tuple:
    """``fo_jacobian_blocks(with_state=True)``'s body — see that docstring.

    Returns ``(j_vol, j_bas, F, (mu, dmu_dA, dmu_deps, dmu_dk))`` with the state arrays shaped
    ``(n_elements, n_qp)``.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, which the fill requires.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        parts: The element kernels' static inputs, unpacked in the fill's order.

    Returns:
        The volume and basal blocks, the residual and the retained state.

    Raises:
        ValueError: If ``geometry`` is None.
    """
    if geometry is None:
        raise ValueError(
            "the derivative fill consumes the retained QP geometry table; install the state "
            "(which hoists it) before filling"
        )
    r_el, j_vol, mu, l_a, l_e, l_k = _volume_fill(u, grid, geometry, elem_block, parts)
    ew = assembly.elem_w(grid, elem_weight)
    if ew is not None:
        j_vol = j_vol * ew[:, None, None, None, None]
    bnodes, cols, tw, tb = _basal_columns(u, grid, fields, parts.conn, coords)
    rb, j_bas = jax.vmap(
        lambda ub, bce, hb, bb, mb, neb: _jacfwd_with_primal(
            lambda w: assembly.basal_kernel(w, bce, hb, bb, mb, neb, tw, tb, grid), ub
        )
    )(*cols)
    if ew is not None:
        j_bas = j_bas * ew[jnp.asarray(grid.basal_elems)][:, None, None, None, None]
    j_vol, j_bas = _constraint_scaled(j_vol, j_bas, grid, node_constraint, parts.conn, bnodes)
    res = assembly.fo_residual(
        u,
        grid,
        fields,
        dirichlet_values=dirichlet_values,
        coords=coords,
        elem_weight=elem_weight,
        node_constraint=node_constraint,
        lateral_weight=lateral_weight,
        lateral_nodes=lateral_nodes,
        lateral_valid=lateral_valid,
        geometry=geometry,
        elem_block=elem_block,
        element_terms=(r_el, rb),
    )
    return j_vol, j_bas, res, (mu, l_a, l_e, l_k)


def _volume_fill(
    u: jax.Array, grid: FOGrid, geometry: tuple, elem_block: int | None, parts: _ElementParts
) -> tuple:
    xc, flow_factor, stiff_log_n, s_n, conn, qwj, nbj, dnbj, n, ff, rho_g = parts
    guard = grid.elem_weight is not None

    def one(
        ue: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
    ) -> tuple:
        # J and F by the forward's own construction (`jacfwd` of the full kernel with the geometry
        # given, the primal kept), so the fill's operator is bitwise `blocks_jit`'s and its
        # residual `residual_jit`'s. Building J from the stress map with the viscosity linearised
        # at S is slower (XLA fuses the direct kernel's tangents better), so the state is computed
        # beside the operator, not under it.
        r_e, j_e = _jacfwd_with_primal(
            lambda w: assembly.volume_kernel(
                w,
                xe,
                se,
                fe,
                ke,
                qwj,
                nbj,
                dnbj,
                n,
                ff,
                rho_g,
                guard_degenerate=guard,
                geom=(gg, gm),
            ),
            ue,
        )
        # The retained state: the viscosity law evaluated once more at this element with its three
        # partials from one `linearize` (three unit tangents read dmu/dA, dmu/deps, dmu/dk); the
        # strain and the effective strain are 46 flops/QP from u and the table
        ugrad0 = assembly.strain_rates(ue, gg)
        eps0 = assembly.effective_strain(ugrad0)
        kq = jnp.einsum("qn,n->q", nbj, ke)
        mu0, lin = jax.linearize(
            lambda a, e, k: assembly.viscosity_qp(a, e, k, n, ff), fe, eps0, kq
        )
        z_a, z_e, z_k = jnp.zeros_like(fe), jnp.zeros_like(eps0), jnp.zeros_like(kq)
        l_a = lin(jnp.ones_like(fe), z_e, z_k)
        l_e = lin(z_a, jnp.ones_like(eps0), z_k)
        l_k = lin(z_a, z_e, jnp.ones_like(kq))
        return r_e, j_e, mu0, l_a, l_e, l_k

    return assembly.map_elements(
        one,
        (u[conn], xc, s_n[conn], flow_factor, stiff_log_n[conn], geometry[0], geometry[1]),
        elem_block,
    )


def constraint_diagonals(
    jac: FOJacobian, grid: FOGrid, *, own_dof: np.ndarray | None = None
) -> tuple | None:
    """The capacity constraint rows' diagonal positions and weights, or None.

    ``(positions, weights)`` for the capacity constraint rows' diagonals, or ``None`` when the
    grid carries no constraint weight.

    Static per grid: the positions come from the CSR pattern and the weights from the construction,
    neither of which moves within a context. Only nodes with a nonzero weight are listed, so at the
    hard limit this is exactly the padded set and it costs one `np.add.at` over that set per fill.

    The skip is per (node, component), not per node. A dof that is both capacity-constrained and a
    file SDBC dof is skipped here, because `scatter_blocks` sets those diagonals to 1 afterwards and
    adding first would only be overwritten. Skipping the whole node looks equivalent and is not:
    MISMIP's deck constrains U1 alone (free-slip walls), so a padded node on a wall would have its
    component-0 diagonal set by the SDBC and its component-1 diagonal planted by nobody, a
    structurally singular row. The blocks and the residual can both be correct while the assembled
    operator is not.

    Args:
        jac: The grid's static Jacobian machinery.
        grid: The FO grid.
        own_dof: The rank's own dofs, or None for every dof.

    Returns:
        The constraint rows' diagonal positions and weights, or None.
    """
    if grid.node_constraint is None:
        return None
    n_dof = 2 * int(np.asarray(grid.node_constraint).size)
    diri_dof = np.zeros(n_dof, dtype=bool)
    dn = np.asarray(grid.dirichlet_nodes, dtype=np.int64)
    if dn.size:
        for c in tuple(grid.dirichlet_comps):
            diri_dof[2 * dn + c] = True
    # ---- the set is static; only the weights move ----------------------------
    # The set is not keyed on this state's weights: it is baked into the persistent context, which
    # under a fixed capacity is never rebuilt (the context key is conn + dirichlet_nodes +
    # lateral_elems, all fixed by the capacity), so a set keyed on the weights would freeze at the
    # first state; and with fractional weights `w > 0` is not even a well-defined set to freeze.
    #
    # Every non-Dirichlet dof is the correct static superset: at `w = 0` the row is `0*u + 1*F(u)`,
    # which is the free row, so a dof in the set but unconstrained costs nothing. The fill then
    # filters on the current weights, which keeps the `np.add.at` bitwise identical to a set keyed
    # on the weights wherever the two agree, including the `-0.0 + 0.0 = +0.0` case a blanket add
    # would change.
    #
    # Under a restricted pattern the rows this rank does not own carry no entries at all, so "every
    # non-Dirichlet dof has a diagonal" is only asked of the owned ones. The assert below stays a
    # real check on that set (it is what catches a per-node rather than per-(node, component) skip)
    # and the context supplies the mask rather than the function inferring it from an empty row,
    # which would make a genuinely missing diagonal indistinguishable from an unowned one.
    keep_dof = ~diri_dof if own_dof is None else (~diri_dof & np.asarray(own_dof, dtype=bool))
    dofs = np.flatnonzero(keep_dof)
    if dofs.size == 0:
        return None
    # The diagonal slots, vectorised over the whole pattern rather than a Python loop per dof: the
    # set is O(n_dof), and a loop would be one `searchsorted` per dof at context construction.
    row_of_entry = np.repeat(np.arange(n_dof, dtype=np.int64), np.diff(jac.indptr))
    diag_slot = np.full(n_dof, -1, dtype=np.int64)
    hit = np.flatnonzero(np.asarray(jac.indices, dtype=np.int64) == row_of_entry)
    diag_slot[row_of_entry[hit]] = hit
    pos = diag_slot[dofs]
    missing = dofs[pos < 0]
    assert missing.size == 0, (
        f"{missing.size} dof(s) have no diagonal entry in the CSR pattern (first: "
        f"{missing[:5].tolist()}) — a constrained row must at least be able to hold "
        "its own identity"
    )
    return pos, dofs


def scatter_perm(jac: FOJacobian) -> np.ndarray:
    """The static permutation that sorts the scatter's targets, computed once per grid and rank.

    The static permutation that sorts the scatter's targets, computed once per (grid, rank); it is
    what makes the device form of the scatter possible at all. Stable, and that is the whole
    correctness argument (see :func:`scatter_blocks`).

    Args:
        jac: The grid's static Jacobian machinery.

    Returns:
        The stable permutation.
    """
    pos = np.concatenate([np.asarray(jac.pos_volume).ravel(), np.asarray(jac.pos_basal).ravel()])
    return np.argsort(pos, kind="stable")


def scatter_blocks(
    jac: FOJacobian,
    j_vol: np.ndarray,
    j_bas: np.ndarray,
    *,
    solve_diagonal: float | None = 1.0,
    sorted_segment: bool = False,
    perm: np.ndarray | None = None,
    node_constraint: np.ndarray | jax.Array | None = None,
) -> np.ndarray:
    """Accumulate the dense blocks into CSR ``data``.

    Accumulate the dense blocks into CSR ``data`` (the trailing dump slot absorbs constrained
    rows/columns).

    Two forms, the second the device path's:

    * ``sorted_segment=False`` (the host default): ``np.add.at``, which accumulates in the order of
      its index array. Deterministic and order-faithful on CPU, which is what bitwise element
      partitioning rests on.
    * ``sorted_segment=True``: ``jax.ops.segment_sum`` over :func:`scatter_perm`'s stable sort. A
      scatter-add lowered to atomics on a device has no defined summation order; sorting the targets
      removes the atomics, because each output slot becomes one contiguous segment reduced in one
      place. Without it rank invariance on a device degrades from bitwise to tolerance.

    They agree bitwise, because a stable sort groups by target while preserving the within-target
    order, so each slot receives the same terms in the same sequence. The volume entries are
    concatenated before the basal ones because that is the order the two ``np.add.at`` calls ran in,
    and a slot touched by both must not swap them.

    The host path keeps ``np.add.at`` because it is several times faster on CPU than the sorted
    ``segment_sum``, and on CPU it already gives the determinism the sorted form exists for; the
    sorted form is a precondition for a device. ``np.add.reduceat`` is disqualified outright: it
    sums each segment pairwise, not left to right, so it is not bitwise.

    ``perm`` is :func:`scatter_perm`'s output, hoisted out of the per-fill loop by the caller;
    ignored when ``sorted_segment`` is False.

    Args:
        jac: The grid's static Jacobian machinery.
        j_vol: The volume blocks.
        j_bas: The basal blocks.
        solve_diagonal: The SDBC rows' diagonal value, or None to leave them.
        sorted_segment: Whether the device path's sorted ``segment_sum`` accumulates.
        perm: :func:`scatter_perm`'s output, read under ``sorted_segment``.
        node_constraint: The capacity constraint weight per node, or None.

    Returns:
        The CSR ``data``.

    Raises:
        ValueError: If the grid carries a constraint weight and ``node_constraint`` is None.
    """
    if not sorted_segment:
        data = np.zeros(jac.indices.size + 1)
        np.add.at(data, np.asarray(jac.pos_volume).ravel(), np.asarray(j_vol).ravel())
        np.add.at(data, np.asarray(jac.pos_basal).ravel(), np.asarray(j_bas).ravel())
        data = data[:-1]
    else:
        pos = np.concatenate(
            [np.asarray(jac.pos_volume).ravel(), np.asarray(jac.pos_basal).ravel()]
        )
        vals = np.concatenate([np.asarray(j_vol).ravel(), np.asarray(j_bas).ravel()])
        if perm is None:
            perm = scatter_perm(jac)
        # `np.asarray` of a JAX array is read-only and the Dirichlet diagonals below
        # are a host-side overwrite, so this copy is not incidental.
        data = np.array(
            jax.ops.segment_sum(
                jnp.asarray(vals[perm]),
                jnp.asarray(pos[perm]),
                num_segments=jac.indices.size + 1,
                indices_are_sorted=True,
            )[:-1],
            copy=True,
        )
    if solve_diagonal is not None and jac.diri_diag_pos.size:
        data[jac.diri_diag_pos] = solve_diagonal
    # ---- `+w` on the constrained nodes' diagonals ----------------------------
    # The hard SDBC rows above are set (they carry nothing else). These are added, because the row
    # is `w*u + (1-w)*F(u)` and the second term is already in `data`: at w = 1 the element
    # contributions have been scaled to zero and this leaves exactly the identity row a hard
    # Dirichlet would have planted.
    if jac.constraint_diag_pos is not None:
        pos_c, dofs_c = jac.constraint_diag_pos
        if node_constraint is None:
            raise ValueError(
                "the grid carries a constraint weight but none reached the fill. The "
                "SET is static and the WEIGHTS are not (see `constraint_diagonals`): "
                "under a fixed capacity the context is never rebuilt, so a weight "
                "read from the construction grid is the FIRST state's."
            )
        w_all = np.repeat(np.asarray(node_constraint, dtype=np.float64), 2)[dofs_c]
        live = w_all > 0.0
        np.add.at(data, pos_c[live], w_all[live])
    return data


def fo_jacobian_values(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    jac: FOJacobian,
    dirichlet_values: jax.Array | None = None,
    *,
    solve_diagonal: float | None = 1.0,
) -> np.ndarray:
    """CSR ``data`` for J(u).

    Blocks then scatter (the one-call form the gates use; the solve caches a jitted
    ``fo_jacobian_blocks`` instead).

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        jac: The grid's static Jacobian machinery.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        solve_diagonal: The SDBC rows' diagonal value, or None to leave them.

    Returns:
        The CSR ``data`` of J(u).
    """
    j_vol, j_bas = fo_jacobian_blocks(u, grid, fields, dirichlet_values)
    return scatter_blocks(
        jac, j_vol, j_bas, solve_diagonal=solve_diagonal, node_constraint=grid.node_constraint
    )


def build_fo_jacobian(
    grid: FOGrid,
    *,
    own_node: np.ndarray | None = None,
    elems: np.ndarray | None = None,
    basal_sel: np.ndarray | None = None,
) -> FOJacobian:
    """The static half: CSR pattern + block scatter positions.

    Vectorised (:func:`build_fo_jacobian_vectorised`); :func:`build_fo_jacobian_loops` is the
    retained reference the equality gate compares against.

    ``own_node`` / ``elems`` / ``basal_sel`` restrict the build to one rank's rows and elements; see
    :func:`build_fo_jacobian_vectorised`. Omitting them builds the whole mesh, which is what every
    gate outside :class:`FOSolveContext` does and what the equality row compares the restricted
    build against.

    Args:
        grid: The FO grid.
        own_node: The rank's own nodes, a boolean over nodes, or None for the whole mesh.
        elems: The rank's incident elements, or None for the whole mesh.
        basal_sel: The rank's positions into ``grid.basal_elems``, or None for the whole mesh.

    Returns:
        The CSR pattern and the blocks' scatter positions.
    """
    return build_fo_jacobian_vectorised(grid, own_node=own_node, elems=elems, basal_sel=basal_sel)
