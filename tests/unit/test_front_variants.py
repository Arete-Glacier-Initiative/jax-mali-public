"""The two front variants: the rules' own claims, on synthetic meshes (`fast`, 0 solves).

Each rule has a guarantee and an invariant; these rows hold the claims a mask alone can decide. The
defect each rule removes, on a MALI-suite fixture that reaches it, and the variants through the
transient derivative rows are `petsc` and `fidelity` rows.

* The fed-tip rule (`extent.fed_tip_promoted`, `mali_masks(fed_tip=True)`, the traced
  `dynamic_fraction(fed_tip=True)`): a 1e36-sentinel cell takes its thinnest dynamic neighbour as
  the 0.95 test's reference, to a fixed point; with none, MALI's demotion stands.
* The free-component rule (`free_components.free_fe_components`,
  `mali_masks(solve_exclude=…)`): a component of the solve's FE graph with no grounded dynamic
  and no Dirichlet node leaves the solve.

Every row's failure mode is named beside it, and each negative control asserts its injection landed.
"""

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.parameterizations import extent, free_components

if TYPE_CHECKING:
    import pathlib
    from typing import Any, TypedDict

    import jax

    _MaliMasksOptions = TypedDict(
        "_MaliMasksOptions",
        {"dynamic_thickness": float, "rho_ice": float, "rho_ocean": float, "sea_level": float},
    )

RHO_I, RHO_W, H_DYN = 910.0, 1028.0, 10.0
_MK: "_MaliMasksOptions" = dict(
    rho_ice=RHO_I, rho_ocean=RHO_W, sea_level=0.0, dynamic_thickness=H_DYN
)


def _lattice(nx: int, ny: int, perm: "np.ndarray | None" = None) -> extent.MaskAdjacency:
    """A square-lattice adjacency with vertices.

    A square-lattice MaskAdjacency with vertices (each interior lattice corner touches four cells;
    MPAS's are three, and the census chains any degree). ``perm`` renumbers the cells: new index
    ``perm[old]`` — the order-independence rows' instrument.

    Args:
        nx: The lattice's columns.
        ny: Its rows.
        perm: The new index of each old cell, or none.

    Returns:
        The adjacency.
    """
    n = nx * ny
    p = np.arange(n) if perm is None else np.asarray(perm)

    def c(ix: int, iy: int) -> int:
        return int(p[iy * nx + ix])

    nbrs: list[list[int]] = [[] for _ in range(n)]
    for iy in range(ny):
        for ix in range(nx):
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                jx, jy = ix + dx, iy + dy
                if 0 <= jx < nx and 0 <= jy < ny:
                    nbrs[c(ix, iy)].append(c(jx, jy))
    coc = np.full((n, 4), n, dtype=np.int64)
    for i, x in enumerate(nbrs):
        coc[i, : len(x)] = x
    cov = [
        [c(ix, iy), c(ix + 1, iy), c(ix + 1, iy + 1), c(ix, iy + 1)]
        for iy in range(ny - 1)
        for ix in range(nx - 1)
    ]
    coe = sorted({tuple(sorted((a, b))) for a in range(n) for b in nbrs[a]})
    return extent.MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=np.array([len(x) for x in nbrs], dtype=np.int64),
        cells_on_cell=coc,
        cells_on_vertex=np.asarray(cov, dtype=np.int64),
        cells_on_edge=np.asarray(coe, dtype=np.int64),
    )


def _dyn(cell_mask: np.ndarray) -> np.ndarray:
    return (np.asarray(cell_mask).astype(np.int64) & extent.MASK_DYNAMIC_ICE) != 0


def _tongue(nx: int = 8, ny: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """A floating shelf with a tongue two cells long beyond a one-cell root.

    A floating shelf (columns 0-3, 400 m) with a one-cell-wide protrusion at row 2: the root (4, 2)
    and a tongue of two cells beyond it, (5, 2) and (6, 2) — the 27414 / 27417 shape. The root is a
    margin (ocean at (4, 1) and (4, 3)) and dynamic (its non-margin neighbour (3, 2) is 400 m); each
    tip's iced neighbours are margin cells, so both read the 1e36 sentinel.

    Args:
        nx: The lattice's columns.
        ny: Its rows.

    Returns:
        The thickness and the bed, by cell.
    """
    h = np.zeros((ny, nx))
    h[:, :4] = 400.0
    h[2, 4] = 400.0  # the root
    h[2, 5] = 390.0  # fed by the root: 390 >= 0.95 x 400
    h[2, 6] = 380.0  # fed by (5, 2) once it is dynamic: 380 >= 0.95 x 390
    bed = np.full((ny, nx), -900.0)  # everything floats (910/1028 x 400 = 354 < 900)
    return h.ravel(), bed.ravel()


def _cell(nx: int, ix: int, iy: int) -> int:
    return iy * nx + ix


# ---- The fed-tip rule ---------------------------------------------------------------------------


def test_the_FED_TIP_rule_promotes_a_fed_sentinel_to_its_FIXED_POINT_and_leaves_MALIs_mask() -> (
    None
):
    """The fed-tip rule promotes a fed sentinel to its fixed point, and leaves MALI's mask.

    MALI demotes both tongue cells by the sentinel; the rule promotes both — the second only because
    the first became its dynamic neighbour, i.e. only at the fixed point (a single pass promotes
    one: "two adjacent tips cannot leave one fed with no ceiling"). Every other cell's bit is
    MALI's: the rule acts only at fed sentinel cells. Can fail: a one-pass rule leaves (6, 2)
    demoted; a rule that touched non-sentinel cells changes a shelf bit.
    """
    nx, ny = 8, 5
    adj = _lattice(nx, ny)
    h, bed = _tongue(nx, ny)
    mali = _dyn(extent.mali_masks(adj, h, bed, **_MK)[0])
    rule = _dyn(extent.mali_masks(adj, h, bed, fed_tip=True, **_MK)[0])
    t1, t2 = _cell(nx, 5, 2), _cell(nx, 6, 2)
    assert not mali[t1] and not mali[t2], "MALI's sentinel must demote both tips (the premise)"
    assert rule[t1] and rule[t2], "the fixed point must promote BOTH tips"
    others = np.ones(h.size, bool)
    others[[t1, t2]] = False
    assert np.array_equal(rule[others], mali[others]), "the rule moved a non-sentinel cell"


def test_an_UNFED_sentinel_keeps_MALIs_demotion_and_a_thin_one_stays_below_its_ceiling() -> None:
    """An unfed sentinel keeps MALI's demotion, and a thin one stays below its ceiling.

    The ceiling is MALI's 0.95 against the thinnest dynamic neighbour; with none MALI's demotion
    stands. Two cases: (a) a tip whose root is itself demoted (no dynamic neighbour) stays demoted;
    (b) a fed tip below 0.95 x its feeder stays demoted (the ceiling, not a promotion of every
    sentinel). Can fail: a rule promoting every sentinel ("no demotion without an inland neighbour",
    the case study's rejected alternative) promotes both.
    """
    nx, ny = 8, 5
    adj = _lattice(nx, ny)
    h, bed = _tongue(nx, ny)
    h = h.copy()
    h[_cell(nx, 5, 2)] = 300.0  # (b): 300 < 0.95 x 400
    rule = _dyn(extent.mali_masks(adj, h, bed, fed_tip=True, **_MK)[0])
    assert not rule[_cell(nx, 5, 2)], "a fed tip below its ceiling was promoted"
    assert not rule[_cell(nx, 6, 2)], "a tip with no dynamic neighbour was promoted"


def test_the_FED_TIP_fixed_point_does_not_depend_on_CELL_ORDER() -> None:
    """The fed-tip fixed point does not depend on cell order.

    Promotions only add, so the fixed point is the least one above MALI's set and no numbering can
    change it. Instrument: the same geometry under three random renumberings, the promoted set
    mapped back. Can fail: an in-place sweep that promotes in index order and reads its own writes
    would depend on the order on a chain of tips.
    """
    nx, ny = 8, 5
    h, bed = _tongue(nx, ny)
    base = _dyn(extent.mali_masks(_lattice(nx, ny), h, bed, fed_tip=True, **_MK)[0])
    rng = np.random.default_rng(304)
    for _ in range(3):
        perm = rng.permutation(h.size)  # new index of old cell
        hp, bp = np.empty_like(h), np.empty_like(bed)
        hp[perm], bp[perm] = h, bed
        got = _dyn(extent.mali_masks(_lattice(nx, ny, perm), hp, bp, fed_tip=True, **_MK)[0])
        assert np.array_equal(got[perm], base), "the fixed point moved under a renumbering"


def test_the_TRACED_dynamic_bit_IS_mali_masks_under_both_rules_inside_jit() -> None:
    """The traced dynamic bit is `mali_masks`'s under both rules, inside jit.

    The front processes (the fill, the islands) read the dynamic bit through the traced
    `dynamic_fraction`; the solve reads `mali_masks`. One rule, two implementations: they must agree
    bitwise, inside `jax.jit` (the claim is about a compiled program). Can fail: the traced loop's
    reference or its stopping test drifting from the host fixed point.
    """
    import jax
    import jax.numpy as jnp

    nx, ny = 8, 5
    adj = _lattice(nx, ny)
    h0, bed = _tongue(nx, ny)
    # a second geometry at the ceiling's edge: the first tip at 0.925 of its feeder (demoted under
    # 0.95), so a traced reference that drifted off 0.95 changes a bit here
    h1 = h0.copy()
    h1[_cell(nx, 5, 2)] = 370.0
    for h, fed in ((h0, False), (h0, True), (h1, True)):
        want = _dyn(extent.mali_masks(adj, h, bed, fed_tip=fed, **_MK)[0])

        @jax.jit
        def bit(hh: jax.Array, fed: bool = fed) -> jax.Array:
            return (
                extent.dynamic_fraction(
                    hh,
                    dynamic_thickness=H_DYN,
                    adj=adj,
                    bed_topography=jnp.asarray(bed),
                    rho_ice=RHO_I,
                    rho_ocean=RHO_W,
                    sea_level=0.0,
                    fed_tip=fed,
                )
                > 0.5
            )

        assert np.array_equal(np.asarray(bit(jnp.asarray(h))), want), f"fed_tip={fed}"


def test_the_fed_tip_rule_under_a_SMOOTH_demotion_is_REFUSED() -> None:
    """The rule is built on the boolean bit; a smooth demotion with it would run half-applied."""
    adj = _lattice(4, 3)
    h, bed = np.full(12, 100.0), np.full(12, -900.0)
    with pytest.raises(NotImplementedError, match="fed-tip"):
        extent.dynamic_fraction(
            cast("jax.Array", h),
            dynamic_thickness=H_DYN,
            width=5.0,
            adj=adj,
            bed_topography=cast("jax.Array | None", bed),
            rho_ice=RHO_I,
            rho_ocean=RHO_W,
            sea_level=0.0,
            fed_tip=True,
        )


# ---- The free-component rule --------------------------------------------------------------------


def _block(
    nx: int = 10,
    ny: int = 7,
    *,
    grounded_block: bool = False,
    rim_on_block: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A grounded sheet and its shelf, an ocean moat, and a floating block beyond it.

    A grounded sheet (columns 0-1) feeding a floating shelf (columns 2-3), then an ocean moat two
    cells wide (4-5), then a 3 x 3 floating block (6-8, rows 2-4; its centre a non-margin cell, so
    its rim is dynamic against it) and ocean beyond. The block is free in the FE graph exactly when
    nothing joins it to grounded dynamic ice and no Dirichlet node sits on it: ``grounded_block``
    grounds it on its own bed, ``rim_on_block`` pins its centre.

    Args:
        nx: The lattice's columns.
        ny: Its rows.
        grounded_block: Ground the block on its own bed.
        rim_on_block: Pin the block's centre with a Dirichlet node.

    Returns:
        The thickness, the bed and the Dirichlet mask, by cell.
    """
    h = np.zeros((ny, nx))
    bed = np.full((ny, nx), -900.0)
    bed[:, :2] = 100.0
    h[:, :4] = 400.0
    h[2:5, 6:9] = 60.0
    if grounded_block:
        bed[2:5, 6:9] = 0.0
    diri = np.zeros((ny * nx, 3), dtype=np.int64)
    if rim_on_block:
        diri[_cell(nx, 7, 3)] = 1
    return h.ravel(), bed.ravel(), diri


def test_the_FREE_COMPONENT_census_finds_a_detached_block_and_only_it() -> None:
    """The free-component census finds a detached block, and only it.

    The block beyond a two-cell non-dynamic moat has no grounded dynamic node: free, all six of its
    cells; the shelf, joined to grounded ice, is not. Can fail: a census that counted any ice node
    as support (the moat's cells are ice-free, but a non-dynamic grounded node would be one), or
    that joined components through non-dynamic cells, would miss it.
    """
    nx, ny = 10, 7
    adj = _lattice(nx, ny)
    h, bed, diri = _block(nx, ny)
    cm, vm, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, **_MK)
    # the block's dynamic cells: its centre and edge midpoints — MALI's own sentinel demotes its
    # four corners on a square lattice (their only iced neighbours are margins)
    want = np.zeros(h.size, bool)
    for ix, iy in ((7, 3), (6, 3), (8, 3), (7, 2), (7, 4)):
        want[_cell(nx, ix, iy)] = True
    block = np.zeros(h.size, bool)
    for iy in range(2, 5):
        for ix in (6, 7, 8):
            block[_cell(nx, ix, iy)] = True
    assert np.array_equal(_dyn(cm) & block, want), "the block's dynamic set (the premise)"
    free = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
    assert np.array_equal(free, want), np.flatnonzero(free)


def test_a_GROUNDED_node_or_a_DIRICHLET_node_SUPPORTS_the_block() -> None:
    """A grounded node or a Dirichlet node supports the block.

    Grounded dynamic ice in the block carries basal drag; a Dirichlet node on it pins its rigid
    modes. Either removes it from the census. Can fail: a census ignoring Dirichlet nodes, or
    counting only the sheet's grounded ice as support.
    """
    nx, ny = 10, 7
    adj = _lattice(nx, ny)
    for kw in (dict(grounded_block=True), dict(rim_on_block=True)):
        h, bed, diri = _block(nx, ny, **kw)
        cm, vm, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, **_MK)
        free = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
        assert not free.any(), (kw, np.flatnonzero(free))


def test_a_free_component_leaves_the_SOLVE_mask_and_ONLY_it() -> None:
    """A free component leaves the solve's mask, and only it.

    `solve_exclude` clears the free cells' dynamic bit (so no albany-active vertex touches them) and
    moves no other cell's word; the cell mask the rest of the model reads is the call without it.
    Can fail: an exclusion that also demoted the block's neighbours, or left an active vertex on the
    block (a free component still in the grid).
    """
    nx, ny = 10, 7
    adj = _lattice(nx, ny)
    h, bed, diri = _block(nx, ny)
    cm, vm, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, **_MK)
    free = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
    assert free.sum() == 5, "the fixture's block is not the free component (the premise)"
    cx, vx, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, solve_exclude=free, **_MK)
    assert not _dyn(cx)[free].any(), "a free cell is still dynamic in the solve's mask"
    act = (np.asarray(vx).astype(np.int64) & extent.MASK_ALBANY_ACTIVE) != 0
    assert not np.isin(adj.cells_on_vertex[act], np.flatnonzero(free)).any(), (
        "an albany-active vertex still touches the free component"
    )
    rest = ~free
    assert np.array_equal(_dyn(cx)[rest], _dyn(cm)[rest]), "the exclusion moved another cell"
    again = free_components.free_fe_components(cx, vx, adj.cells_on_vertex, dirichlet_mask=diri)
    assert not again.any(), "removing a free component freed another"


def _hex(nx: int, ny: int, perm: "np.ndarray | None" = None) -> extent.MaskAdjacency:
    """A hexagonal-cell adjacency, one triangle per vertex.

    A hexagonal-cell MaskAdjacency — MPAS's element shape, one triangle per vertex (the square
    lattice's four-cell elements cannot hold a hinge: two elements around a cell always share one of
    its edge neighbours). Cell centres on a triangular lattice (odd rows offset by half a cell), the
    vertices its Delaunay triangles, the neighbours their edges. ``perm`` renumbers cells.

    Args:
        nx: The lattice's columns.
        ny: Its rows.
        perm: The new index of each old cell, or none.

    Returns:
        The adjacency.
    """
    from scipy.spatial import Delaunay

    n = nx * ny
    p = np.arange(n) if perm is None else np.asarray(perm)
    xy = np.array(
        [(ix + 0.5 * (iy % 2), iy * np.sqrt(3) / 2) for iy in range(ny) for ix in range(nx)]
    )
    tri = p[Delaunay(xy).simplices]
    edges = {
        tuple(sorted((int(a), int(b))))
        for t in tri
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    }
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    coc = np.full((n, 6), n, dtype=np.int64)
    for i, x in enumerate(nbrs):
        coc[i, : len(x)] = sorted(x)
    return extent.MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=np.array([len(x) for x in nbrs], dtype=np.int64),
        cells_on_cell=coc,
        cells_on_vertex=np.asarray(tri, dtype=np.int64),
        cells_on_edge=np.asarray(sorted(edges), dtype=np.int64),
    )


def _hinged(
    nx: int = 10,
    ny: int = 7,
    *,
    neck_h: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A floating piece hanging from a shelf by one neck cell, on hexagonal cells.

    The failing state on the hexagonal lattice: a grounded sheet (columns 0-1) feeding a floating
    shelf (columns 2-3), a floating piece (the hexagon (6, 3) and its six neighbours, 60 m) and
    between them one neck cell (4, 3), every other cell of columns 4-8 bare. The neck touches the
    shelf at (3, 3) and the piece at (5, 3); its other four neighbours are bare, so the two
    triangles between them hold no dynamic cell while the neck is not dynamic: the neck is then the
    piece's only node in common with the rest. Its iced neighbours are both margins, so it is a 1e36
    sentinel: MALI demotes it at any thickness, and the fed-tip rule promotes it only at >= 0.95 x
    its thinnest dynamic neighbour (the piece's 60 m).

    Args:
        nx: The lattice's columns.
        ny: Its rows.
        neck_h: The neck's thickness.

    Returns:
        The thickness, the bed and the Dirichlet mask, by cell.
    """
    h = np.zeros((ny, nx))
    bed = np.full((ny, nx), -900.0)
    bed[:, :2] = 100.0
    h[:, :4] = 400.0
    for ix, iy in ((6, 3), (5, 3), (7, 3), (6, 2), (7, 2), (6, 4), (7, 4)):
        h[iy, ix] = 60.0
    h[3, 4] = neck_h
    return h.ravel(), bed.ravel(), np.zeros((ny * nx, 3), dtype=np.int64)


_PIECE = ((6, 3), (5, 3), (7, 3), (6, 2), (7, 2), (6, 4), (7, 4))


def _assert_a_dynamic_neck_holds_it(
    adj: extent.MaskAdjacency,
    nx: int,
    ny: int,
    neck: int,
) -> None:
    """With the neck dynamic (400 m, promoted by the fed-tip rule), nothing hangs.

    Args:
        adj: The hexagonal adjacency.
        nx: Its columns.
        ny: Its rows.
        neck: The neck cell.
    """
    hd, bd, dd = _hinged(nx, ny, neck_h=400.0)
    cd, vd, _ = extent.mali_masks(adj, hd, bd, dirichlet_mask=dd, fed_tip=True, **_MK)
    assert _dyn(cd)[neck], "the premise: the fed-tip rule promotes a 400 m neck"
    assert not free_components.free_fe_components(
        cd, vd, adj.cells_on_vertex, dirichlet_mask=dd
    ).any()


def test_a_piece_HANGING_on_one_node_is_found_and_a_DYNAMIC_neck_holds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A piece hanging on one node is found, and a dynamic neck holds it.

    The failing state, on hexagonal cells. The piece shares one node with the shelf (the component
    census sees a single supported component) and rotates about it: the census returns the piece's
    seven dynamic cells, nothing else. With the neck dynamic (400 m, promoted by the fed-tip rule)
    every triangle around it is active, two of them hold a node of each side, and nothing hangs.
    Negative control: the hinge search disabled (`hanging_pieces` returns nothing): the piece is
    missed, the injection asserted to have landed.

    Args:
        monkeypatch: Disables the hinge search for the control.
    """
    nx, ny = 10, 7
    adj = _hex(nx, ny)
    piece = np.zeros(nx * ny, bool)
    for ix, iy in _PIECE:
        piece[_cell(nx, ix, iy)] = True
    neck = _cell(nx, 4, 3)
    h, bed, diri = _hinged(nx, ny)
    cm, vm, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, **_MK)
    assert not _dyn(cm)[neck] and _dyn(cm)[piece].all(), (
        "the premise: a demoted neck, a dynamic piece"
    )
    got = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
    assert np.array_equal(got, piece), np.flatnonzero(got)
    _assert_a_dynamic_neck_holds_it(adj, nx, ny, neck)
    calls = {"n": 0}

    def _none(n: int, *a: object, **k: object) -> np.ndarray:
        calls["n"] += 1
        return np.zeros(n, bool)

    monkeypatch.setattr(free_components, "hanging_pieces", _none)
    missed = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
    assert calls["n"] > 0, "the injection did not land"
    assert not missed.any(), "the NC did not fire"


def _fragmented_draws(
    rng: np.random.Generator,
    covs: list[np.ndarray],
    n: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The random fragmented masks: active triangles, their nodes, and a sparse support.

    Args:
        rng: The row's generator.
        covs: The triangles' cells, in the lattice's numbering and in a renumbering.
        n: The cell count.

    Returns:
        Each draw's active triangles, its nodes and its support.
    """
    draws = []
    for i in range(240):
        cov = covs[int(i % 3 == 0)]
        field = rng.normal(size=n)
        # a little smoothing over the triangles makes ragged connected regions, not salt
        acc = np.zeros(n)
        np.add.at(acc, cov.ravel(), np.repeat(field[cov].mean(axis=1), 3))
        field = field + acc / 6.0
        act = field[cov].mean(axis=1) > rng.uniform(-0.6, 0.4)
        act &= rng.random(act.size) > rng.uniform(0.0, 0.25)
        tri = cov[act]
        node = np.zeros(n, bool)
        node[tri.ravel()] = True
        support = node & (rng.random(n) < rng.uniform(0.002, 0.03))
        draws.append((tri, node, support))
    return draws


def _assert_a_wrong_candidate_set_is_caught(
    monkeypatch: pytest.MonkeyPatch,
    draws: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    n: int,
) -> None:
    """With half the candidates dropped some draw differs, so the comparison can fail.

    Args:
        monkeypatch: Drops half the candidates.
        draws: The row's draws.
        n: The cell count.
    """
    real = free_components.cut_candidates
    calls = {"n": 0}

    def _half(*a: object) -> np.ndarray:
        calls["n"] += 1
        c = cast("np.ndarray", real(*cast("Any", a)))
        keep = np.flatnonzero(c)[::2]
        out = np.zeros_like(c)
        out[keep] = True
        return out

    monkeypatch.setattr(free_components, "cut_candidates", _half)
    differ = sum(
        not np.array_equal(
            free_components.hanging_pieces(n, tri, node, support),
            free_components.hanging_pieces_dfs(n, tri, node, support),
        )
        for tri, node, support in draws
    )
    assert calls["n"] == len(draws), "the injection did not land"
    assert differ > 0, "the NC did not fire: a wrong candidate set passes the comparison"


def test_the_QUOTIENT_hinge_search_is_the_DFS_bitwise_on_fragmented_hexagonal_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The quotient hinge search is the dfs's, bitwise, on fragmented hexagonal masks.

    `free_components.hanging_pieces` (the candidates' quotient) returns `hanging_pieces_dfs`'s set
    exactly, on 240 random fragmented masks of a 40 x 30 hexagonal lattice: active vertices from a
    thresholded random field with random holes, so the margins are ragged and pinched, support a
    sparse random subset, and every third draw renumbered (the dfs's order follows the numbering;
    the set must not). Coverage, asserted: the quotient path is the one taken (the fan guard holds
    on MPAS's triangles), the draws carry cut-node candidates and hanging pieces. Negative control:
    half the candidates dropped (the injection asserted to have landed): some draw differs, so the
    comparison can fail on a wrong candidate set.

    Args:
        monkeypatch: Drops half the candidates for the control.
    """
    rng = np.random.default_rng(31711)
    nx, ny = 40, 30
    n = nx * ny
    covs = [np.asarray(_hex(nx, ny, p).cells_on_vertex) for p in (None, rng.permutation(n))]
    draws = _fragmented_draws(rng, covs, n)
    n_cand = n_hang = 0
    for tri, node, support in draws:
        csr = free_components.node_graph(n, tri)
        cand = free_components.cut_candidates(n, tri, node, csr.indptr, csr.indices)
        assert cand is not None, "the fan guard refused MPAS's triangles: the DFS fallback ran"
        want = free_components.hanging_pieces_dfs(n, tri, node, support)
        got = free_components.hanging_pieces(n, tri, node, support)
        assert np.array_equal(got, want), (np.flatnonzero(got ^ want)[:20], int(cand.sum()))
        n_cand += int(cand.sum())
        n_hang += int(want.any())
    print(f"\n  {len(draws)} draws: {n_cand} candidates, {n_hang} draws with a hanging piece")
    assert n_cand > 1000 and n_hang >= 40, (n_cand, n_hang)
    _assert_a_wrong_candidate_set_is_caught(monkeypatch, draws, n)


def test_a_HANGING_piece_leaves_the_grid_in_ONE_pass_and_moves_nothing_else() -> None:
    """A hanging piece leaves the grid in one pass, and moves nothing else.

    Taking the hanging piece's dynamic cells out of the solve's mask leaves no albany-active vertex
    on the piece, moves no other cell's dynamic bit, and a further census is empty — the one pass
    `fo_grid_at_state` takes. Can fail: an exclusion that left a piece triangle active through the
    neck, or that demoted the shelf beside it.
    """
    nx, ny = 10, 7
    adj = _hex(nx, ny)
    h, bed, diri = _hinged(nx, ny)
    cm, vm, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, **_MK)
    free = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=diri)
    assert free.sum() == len(_PIECE)
    cx, vx, _ = extent.mali_masks(adj, h, bed, dirichlet_mask=diri, solve_exclude=free, **_MK)
    act = (np.asarray(vx).astype(np.int64) & extent.MASK_ALBANY_ACTIVE) != 0
    assert not np.isin(adj.cells_on_vertex[act], np.flatnonzero(free)).any()
    assert np.array_equal(_dyn(cx)[~free], _dyn(cm)[~free]), "the exclusion moved another cell"
    assert not free_components.free_fe_components(
        cx, vx, adj.cells_on_vertex, dirichlet_mask=diri
    ).any()


def test_the_HANGING_census_does_not_depend_on_CELL_ORDER() -> None:
    """The hanging census does not depend on cell order.

    The cut node is a property of the graph, not of the dfs's root or visiting order: three
    renumberings, the same cells. Can fail: a low-link that read the piece only from one side of the
    cut (a dfs rooted inside the piece finds the shelf as the separated subtree, and the piece is
    then the parent's remaining side).
    """
    nx, ny = 10, 7
    h, bed, diri = _hinged(nx, ny)
    want = np.zeros(nx * ny, bool)
    for ix, iy in _PIECE:
        want[_cell(nx, ix, iy)] = True
    for seed in (0, 1, 2):
        perm = np.random.default_rng(seed).permutation(nx * ny)
        adj = _hex(nx, ny, perm)
        hp, bp, dp = np.empty_like(h), np.empty_like(bed), np.empty_like(diri)
        hp[perm], bp[perm], dp[perm] = h, bed, diri
        cm, vm, _ = extent.mali_masks(adj, hp, bp, dirichlet_mask=dp, **_MK)
        got = free_components.free_fe_components(cm, vm, adj.cells_on_vertex, dirichlet_mask=dp)
        assert np.array_equal(got[perm], want), seed


# ---- Configuration ------------------------------------------------------------------------------


def test_the_front_variants_are_DECLARED_modes_DEPARTURES_and_REFUSED_by_MALI_s_solver(
    tmp_path: "pathlib.Path",
) -> None:
    """The front variants are declared modes and departures, refused by MALI's solver declaration.

    Config carries the choice (namelist.jaxmali, `FO_MODES`), the default is MALI's, a case derived
    from production that selects one departs (`case_departures` keys `jaxmali:<mode>`), the process
    side reads it off `Config`, and MALI's solver declaration (`MALI_CAPABILITIES`) refuses it by
    its declared name. Can fail: a variant read but not recorded as a departure would ship
    undeclared, or pass for MALI's solver on MALI's masks.

    Args:
        tmp_path: Where the two cases are written.
    """
    from jaxmali.core.config import case_departures, config_with_fo_modes, fo_modes_from_text
    from jaxmali.core.variants import FO_MODES
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    assert FO_MODES["fed_tip_rule"]["default"] == "none"
    assert FO_MODES["free_component_rule"]["default"] == "none"
    modes = fo_modes_from_text("fed_tip_rule = ceiling\nfree_component_rule = out_of_solve\n")
    assert modes["fed_tip_rule"] == "ceiling" and modes["free_component_rule"] == "out_of_solve"
    from jaxmali.core.config import config_from_namelist

    base = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n"
    )
    assert base.fed_tip_rule == "none"
    assert config_with_fo_modes(base, modes).fed_tip_rule == "ceiling"
    for name in ("front_fed_tip_ceiling", "front_free_component_out_of_solve"):
        assert name in MALI_CAPABILITIES.refused
    # the departure census: two cases differing only in namelist.jaxmali
    nml = "&velocity_solver\n    config_velocity_solver = 'FO'\n/\n"
    for d in ("parent", "case"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "namelist.landice").write_text(nml)
        (tmp_path / d / "albany_input.yaml").write_text("ANONYMOUS:\n  Problem: {}\n")
    (tmp_path / "case" / "namelist.jaxmali").write_text("fed_tip_rule = ceiling\n")
    dep = case_departures(str(tmp_path / "case"), str(tmp_path / "parent"))
    assert dep == {"jaxmali:fed_tip_rule": ("none", "ceiling")}, dep


#: the mask calls that are MALI's rule by construction, each with its reason: every other call of
#: `mali_masks` / `dynamic_fraction` in the walked tree (`src/jaxmali`; the `tools/` glob finds
#: nothing in core) reports the model's mask and must pass the case's front rule. None is: the tree
#: calls the masks only to report the model's
_MALI_RULE_SITES: dict[str, str] = {}


def test_every_MODEL_mask_call_passes_the_cases_FRONT_RULE() -> None:
    """Every model mask call passes the case's front rule.

    A model mask carries the case's front rule, a convention with a firing row. The fed-tip rule
    makes the choice live at every site that reports the model's mask, and a site
    that keeps MALI's rule reports MALI's bit on a fed-tip case, not the model's. An AST sweep:
    every call of `mali_masks` / `_mali_masks` / `dynamic_fraction` passes ``fed_tip=`` unless its
    file is a declared MALI-rule site or it is the smooth extent (a ``width=`` the variant is
    refused beside). Can fail: a mask call without ``fed_tip=`` outside the declared sites (such as
    the walk's dynamic bit, the points' `cell_mask_epochs` or the writer's `cellMask` without
    it); and the declaration must name only files that exist and call the masks.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    names = {"mali_masks", "_mali_masks", "dynamic_fraction"}
    offenders, declared_hit = [], set()
    files = sorted(root.glob("src/jaxmali/**/*.py")) + sorted(root.glob("tools/**/*.py"))
    for f in files:
        rel = f.relative_to(root).as_posix()
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name not in names:
                continue
            site = next((s for s in _MALI_RULE_SITES if rel.startswith(s)), None)
            if site is not None:
                declared_hit.add(site)
                continue
            kws = {k.arg for k in node.keywords}
            width = next((k.value for k in node.keywords if k.arg == "width"), None)
            smooth = width is not None and not (
                isinstance(width, ast.Constant) and width.value is None
            )
            if "fed_tip" not in kws and not smooth:
                offenders.append(f"{rel}:{node.lineno} {name}")
    assert not offenders, offenders
    assert declared_hit == set(_MALI_RULE_SITES), set(_MALI_RULE_SITES) - declared_hit
