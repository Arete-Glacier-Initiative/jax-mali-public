"""The free-component rule's census: the pieces of the velocity solve's element graph nothing holds.

A component of the finite-element graph with no grounded dynamic node and no Dirichlet node, and a
piece that hangs on one node of the rest with no support of its own, carry rigid motions in the
Jacobian's null space: there Albany's solve fails and MALI advects the failed iterate. The census
(:func:`free_fe_components`) names their dynamic cells, which the free-component rule takes out of
the solve (`extent.mali_masks`' ``solve_exclude``).
"""

from typing import TYPE_CHECKING

import numpy as np

from jaxmali.parameterizations.extent import (
    MASK_ALBANY_ACTIVE,
    MASK_DYNAMIC_ICE,
    MASK_FLOATING,
    MASK_ICE,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from scipy.sparse import csr_matrix


def free_fe_components(
    cell_mask: np.ndarray,
    vertex_mask: np.ndarray,
    cells_on_vertex: np.ndarray,
    *,
    dirichlet_mask: "np.ndarray | None" = None,
) -> np.ndarray:
    """The free-component rule's census.

    The dynamic cells of every component of the velocity solve's finite-element graph that holds no
    grounded dynamic node and no Dirichlet node.

    The graph is Albany's (`mpas_li_mask.F:529-548`, `Interface_velocity_solver.cpp:390`, `:439`):
    one triangle per Albany-active vertex (``vertex_mask``'s bit: a valid vertex with a dynamic
    cell), its three cells its nodes. A component with no grounded dynamic node and no Dirichlet
    node (a cell pinned at any interface level of ``dirichlet_mask``) carries its rigid motions in
    the Jacobian's null space: the state where Albany's solve fails and MALI advects the failed
    iterate, and where our derivative solves stagnate. Returns a boolean per cell; all False when
    every component is supported.

    And a piece hanging on one node: a set of nodes that shares exactly one node with the rest of
    its component (no element holds a node from both sides) and holds no support of its own rotates
    rigidly about that node with no strain, no friction and no Dirichlet node: one rigid motion in
    the null space, the rule's own contract, which a component-level census cannot see. The forward
    then returns a large rigid rotation of the piece and every adjoint whose right-hand side loads
    it stagnates; with the piece out of the grid the solves converge. Its dynamic cells are
    returned. On MPAS's triangles a cut node is a non-dynamic cell (a dynamic one activates every
    element around it, and two of them hold a node of each side), so the piece's elements are active
    through its own dynamic cells alone and taking those out takes the piece out of the grid in one
    pass.

    Args:
        cell_mask: MALI's cell mask words.
        vertex_mask: MALI's vertex mask words.
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based.
        dirichlet_mask: The Dirichlet bit per cell and interface, or None.

    Returns:
        The free components' dynamic cells.
    """
    cm = np.asarray(cell_mask).astype(np.int64)
    n = cm.size
    cov = np.asarray(cells_on_vertex).astype(np.int64)
    act = (np.asarray(vertex_mask).astype(np.int64) & MASK_ALBANY_ACTIVE) != 0
    tri = cov[act]
    free = np.zeros(n, dtype=bool)
    if tri.size == 0:
        return free
    lab = _element_components(n, tri)
    node = np.zeros(n, dtype=bool)
    node[tri.ravel()] = True
    dyn = (cm & MASK_DYNAMIC_ICE) != 0
    grounded = ((cm & MASK_ICE) != 0) & ((cm & MASK_FLOATING) == 0)
    rim = (
        np.zeros(n, dtype=bool)
        if dirichlet_mask is None
        else np.asarray(dirichlet_mask).reshape(n, -1).astype(bool).any(axis=1)
    )
    support = node & ((grounded & dyn) | rim)
    supported = np.unique(lab[support])
    free = node & dyn & ~np.isin(lab, supported)
    return free | (hanging_pieces(n, tri, node & ~free, support) & dyn)


def _element_components(n: int, tri: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # a vertex's cells are one element: chain them (any vertex degree; MPAS's is 3)
    rows = np.concatenate([tri[:, j] for j in range(tri.shape[1] - 1)])
    cols = np.concatenate([tri[:, j + 1] for j in range(tri.shape[1] - 1)])
    graph = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    _, lab = connected_components(graph, directed=False)
    return lab


def hanging_pieces(n: int, tri: np.ndarray, node: np.ndarray, support: np.ndarray) -> np.ndarray:
    """The nodes of the unsupported pieces of the element graph that share one node with the rest.

    :func:`hanging_pieces_dfs`'s set, computed on a quotient of the graph.

    The set is a property of the graph, not of a traversal: for every cut node ``p`` of a component,
    each component of (component − ``p``) holding no support node. So any exact search for cut nodes
    returns it; a Python DFS over every active node would dominate the grid build at continental
    scale.

    1. Only a node whose link is disconnected can be a cut node. If the neighbours of ``v`` are
       joined through the elements around ``v`` that lie wholly in the node set, any path through
       ``v`` re-routes around it. On MPAS's triangles the elements around a cell are its polygon's
       vertices in cyclic order, so the link's components are the runs of consecutive full elements
       plus the neighbours reached only through non-full ones: ``N − E`` of them, with ``N``
       neighbours and ``E`` full elements, or one when the whole fan is full (``N = E``)
       (:func:`cut_candidates`, vectorised).
    2. Contracting the rest preserves every candidate's cut. The components of the graph minus the
       candidates are connected and hold no candidate, so contracting each one changes no
       connectivity of (graph − ``p``) for a candidate ``p``. The supports add over each contracted
       set.
    3. The same Tarjan runs on the quotient (:func:`_tarjan_hanging`, separators restricted to the
       candidates), and its set is expanded back through the labels.

    A mesh without that fan structure takes the DFS: an element that is not a triangle of three
    distinct nodes, or a graph edge in more than two full elements. Gated bitwise against the DFS
    (`tests/unit/test_front_variants.py`).

    Args:
        n: The number of nodes.
        tri: Each element's three nodes.
        node: The nodes in the set.
        support: Whether each node is a support node.

    Returns:
        The hanging pieces' nodes.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    csr = node_graph(n, tri)
    indptr, indices = csr.indptr, csr.indices
    cand = cut_candidates(n, tri, node, indptr, indices)
    if cand is None:
        return hanging_pieces_dfs(n, tri, node, support)
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    cols = indices.astype(np.int64)
    live = node[rows] & node[cols] & (rows != cols)
    keep = node & ~cand
    kk = live & keep[rows] & keep[cols]
    g = coo_matrix((np.ones(int(kk.sum()), dtype=np.int8), (rows[kk], cols[kk])), shape=(n, n))
    nq, lab = connected_components(g, directed=False)
    return _quotient_hanging(nq, lab, rows, cols, live, cand, node, support)


def _quotient_hanging(
    nq: int,
    lab: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    live: np.ndarray,
    cand: np.ndarray,
    node: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    from scipy.sparse import coo_matrix

    # the quotient's edges: every live edge with a candidate end, between the two ends' labels
    ce = live & (cand[rows] | cand[cols])
    qr, qc = lab[rows[ce]], lab[cols[ce]]
    q = coo_matrix((np.ones(qr.size, dtype=np.int8), (qr, qc)), shape=(nq, nq)).tocsr()
    q.sum_duplicates()
    q_node = np.zeros(nq, dtype=bool)
    q_node[lab[node]] = True
    q_sup = np.bincount(lab[node], weights=support[node].astype(np.int64), minlength=nq)
    q_cut = np.zeros(nq, dtype=bool)
    q_cut[lab[cand]] = True
    hang_q = _tarjan_hanging(q.indptr, q.indices, q_node, q_sup.astype(np.int64), q_cut)
    return node & hang_q[lab]


def node_graph(n: int, tri: np.ndarray) -> "csr_matrix":
    """The node graph the hinge search walks.

    Every pair of an element's nodes adjacent (a chained path would make an element's middle node a
    false cut node), as a CSR.

    Args:
        n: The number of nodes.
        tri: Each element's three nodes.

    Returns:
        The graph.
    """
    from scipy.sparse import coo_matrix

    d = tri.shape[1]
    pairs = [(j, k) for j in range(d) for k in range(j + 1, d)]
    r = np.concatenate([tri[:, j] for j, _ in pairs] + [tri[:, k] for _, k in pairs])
    c = np.concatenate([tri[:, k] for _, k in pairs] + [tri[:, j] for j, _ in pairs])
    return coo_matrix((np.ones(r.size, dtype=np.int8), (r, c)), shape=(n, n)).tocsr()


def cut_candidates(
    n: int, tri: np.ndarray, node: np.ndarray, indptr: np.ndarray, indices: np.ndarray
) -> "np.ndarray | None":
    """The nodes whose link is disconnected.

    The nodes whose link is disconnected (:func:`hanging_pieces`, step 1): ``N − E ≥ 2``, with ``N``
    the node's neighbours in the node set and ``E`` the elements around it wholly in the node set.
    Returns None when the mesh lacks MPAS's fan structure, which the count needs: an element that is
    not a triangle of three distinct nodes, or an edge in more than two full elements.

    Args:
        n: The number of nodes.
        tri: Each element's three nodes.
        node: The nodes in the set.
        indptr: The node graph's CSR row pointers.
        indices: The node graph's CSR column indices.

    Returns:
        The candidates, or None without MPAS's fan structure.
    """
    if tri.ndim != 2 or tri.shape[1] != 3:
        return None
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    if np.any((a == b) | (b == c) | (a == c)):
        return None
    full = tri[node[a] & node[b] & node[c]]
    if full.size:
        e = np.sort(np.concatenate([full[:, [0, 1]], full[:, [1, 2]], full[:, [0, 2]]]), axis=1)
        _, per_edge = np.unique(e[:, 0] * np.int64(n) + e[:, 1], return_counts=True)
        if per_edge.max() > 2:
            return None
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    live = node[rows] & node[indices] & (rows != indices)
    n_nb = np.bincount(rows[live], minlength=n)
    n_full = np.bincount(full.ravel(), minlength=n)
    return node & (n_nb - n_full >= 2)


def _tarjan_hanging(
    indptr: np.ndarray, indices: np.ndarray, node: np.ndarray, sup0: np.ndarray, cut: np.ndarray
) -> np.ndarray:
    """:func:`hanging_pieces_dfs`'s Tarjan on a weighted graph.

    ``sup0`` the support count of each node, and only a node in ``cut`` may separate. Returns the
    nodes of every component of (component − ``p``) with zero support, over every cut node ``p`` in
    ``cut``. One reusable marker in place of a full-length array per cut node.

    Args:
        indptr: The node graph's CSR row pointers.
        indices: The node graph's CSR column indices.
        node: The nodes in the set.
        sup0: Each node's support count.
        cut: The nodes that may separate.

    Returns:
        The hanging pieces' nodes.
    """
    walk = _LowLink(indptr, indices, node, sup0)
    hang = np.zeros(node.size, dtype=bool)
    mark = np.zeros(node.size, dtype=bool)
    for root, comp, seps in walk.components():
        for p, kids in seps.items():
            if not cut[p] or (p == root and len(kids) < 2):
                continue
            for ch in kids:
                if walk.sup[ch] == 0:
                    hang[walk.subtree(ch)] = True
            if p != root and walk.rest_support(root, p, kids, sup0) == 0:
                for ch in kids:
                    mark[walk.subtree(ch)] = True
                mark[p] = True
                rest = comp[~mark[comp]]
                hang[rest] = True
                for ch in kids:
                    mark[walk.subtree(ch)] = False
                mark[p] = False
    return hang


def hanging_pieces_dfs(
    n: int, tri: np.ndarray, node: np.ndarray, support: np.ndarray
) -> np.ndarray:
    """The nodes of the unsupported pieces of the element graph that share one node with the rest.

    One DFS over the node graph (every pair of an element's nodes adjacent; a chained path would
    make an element's middle node a false cut node), Tarjan's low-link: a child subtree with
    ``low >= pre[parent]`` reaches the rest only through the parent, so it is a component of the
    graph minus that node; so is the parent's remaining side. A side with no support node hangs.
    Iterative (no recursion limit) and linear in the graph.

    Args:
        n: The number of nodes.
        tri: Each element's three nodes.
        node: The nodes in the set.
        support: Whether each node is a support node.

    Returns:
        The hanging pieces' nodes.
    """
    csr = node_graph(n, tri)
    walk = _LowLink(csr.indptr, csr.indices, node, support)
    hang = np.zeros(n, dtype=bool)
    for root, comp, seps in walk.components():
        for p, kids in seps.items():
            if p == root and len(kids) < 2:
                continue  # a root with one child is not a cut node
            side = np.zeros(n, dtype=bool)
            for ch in kids:
                members = walk.subtree(ch)
                side[members] = True
                if walk.sup[ch] == 0:
                    hang[members] = True
            if p != root:
                rest = np.zeros(n, dtype=bool)
                rest[comp] = True
                rest &= ~side
                rest[p] = False
                if rest.any() and walk.rest_support(root, p, kids, support) == 0:
                    hang |= rest
    return hang


class _LowLink:
    """Tarjan's low-link walk of a node graph, iterative (no recursion limit), one root at a time.

    A child subtree with ``low >= pre[parent]`` reaches the rest only through the parent, so it is
    a component of the graph minus that node; its parent is a separator of it.
    """

    def __init__(
        self, indptr: np.ndarray, indices: np.ndarray, node: np.ndarray, sup0: np.ndarray
    ) -> None:
        """Start a walk with no node visited.

        Args:
            indptr: The node graph's CSR row pointers.
            indices: The node graph's CSR column indices.
            node: The nodes in the set.
            sup0: Each node's support count.
        """
        m = node.size
        self.indptr, self.indices, self.node = indptr, indices, node
        self.pre = np.full(m, -1, dtype=np.int64)
        self.low = np.zeros(m, dtype=np.int64)
        self.last = np.zeros(m, dtype=np.int64)  # the largest pre-order index in the subtree
        self.sup = sup0.astype(np.int64)  # support count in the subtree, accumulated post-order
        self.order = np.zeros(m, dtype=np.int64)  # node by pre-order index
        self.t = 0

    def components(self) -> "Iterator[tuple[int, np.ndarray, dict]]":
        """Walk each component of the node set.

        Yields:
            Each component's root, its nodes in pre-order, and each separator's children.
        """
        for root in np.flatnonzero(self.node):
            if self.pre[root] >= 0:
                continue
            start = self.t
            seps = self._walk(int(root))
            yield int(root), self.order[start : self.t], seps

    def subtree(self, ch: int) -> np.ndarray:
        """A walked node's subtree.

        Args:
            ch: The node.

        Returns:
            The subtree's nodes.
        """
        return self.order[self.pre[ch] : self.last[ch] + 1]

    def rest_support(self, root: int, p: int, kids: list, sup0: np.ndarray) -> int:
        """The support of a component's side that holds neither a separator nor its children.

        Args:
            root: The component's root.
            p: The separator.
            kids: Its separated children.
            sup0: Each node's own support count.

        Returns:
            The support count.
        """
        return int(self.sup[root]) - int(sup0[p]) - sum(int(self.sup[ch]) for ch in kids)

    def _enter(self, w: int) -> None:
        self.pre[w] = self.low[w] = self.t
        self.order[self.t] = w
        self.t += 1

    def _walk(self, root: int) -> dict:
        self._enter(root)
        stack = [(root, -1, self.indptr[root])]
        seps: dict = {}  # node -> its separated children
        while stack:
            u, parent, k = stack[-1]
            if k < self.indptr[u + 1]:
                stack[-1] = (u, parent, k + 1)
                w = self.indices[k]
                if w == u or not self.node[w]:
                    continue
                if self.pre[w] < 0:
                    self._enter(w)
                    stack.append((w, u, self.indptr[w]))
                elif w != parent:
                    self.low[u] = min(self.low[u], self.pre[w])
                continue
            stack.pop()
            self.last[u] = self.t - 1
            if parent >= 0:
                self.low[parent] = min(self.low[parent], self.low[u])
                self.sup[parent] += self.sup[u]
                if self.low[u] >= self.pre[parent]:
                    seps.setdefault(parent, []).append(u)
        return seps
