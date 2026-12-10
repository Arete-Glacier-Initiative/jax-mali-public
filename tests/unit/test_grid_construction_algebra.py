"""The host-side grid construction's algebraic identities, and its masks held to MALI's.

Three optimizations of `fo_grid_at_state`, each a claim that a cheaper spelling computes the same
thing:

  | spelling | replaced | the claim |
  |---|---|---|
  | `extent.or_last` / `and_last` | `arr.any(1)` / `arr.all(1)` | or/and is associative |
  | `fem.sorted_unique` | `np.unique` | a strictly increasing array is its sorted-unique |
  | `build_fem_grid`'s side ids | a Python loop over margin edges | `argmax` is `list.index` |

None needs a real ice sheet to falsify, so their rows run on inputs chosen to break them; the
banked motion digests are the proof that the optimizations landed without moving a number.

`extent.mali_masks` is held to MALI's own cell, vertex and edge words on a bank of MALI's run,
``mali_masks_boundary`` (MALI fab1754df3, a MISMIP+ run), where the Dirichlet special case and the
vertex validity guard act.
The marine extension's rows compare its full-length and compact spellings.
"""

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.mesh import fem
from jaxmali.parameterizations import extent

if TYPE_CHECKING:
    import types
    from typing import Any, TypedDict

    import jax

    _Densities = TypedDict("_Densities", {"rho_ice": float, "rho_ocean": float})


# --------------------------------------------------------------------------
# 1. the unrolled column reduce
# --------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4, 9, 12])
@pytest.mark.parametrize("p", [0.0, 0.05, 0.5, 0.95, 1.0])
def test_the_unrolled_column_reduce_is_numpy_any_and_all(k: int, p: float) -> None:
    """Check `or_last` and `and_last` against `np.any` and `np.all`.

    The saturated ends (p = 0 and p = 1) are included, which is where a reduce that drops a column
    looks correct: with every entry equal, skipping one changes nothing.

    Args:
        k: The column count.
        p: The probability of a true entry.
    """
    rng = np.random.default_rng(1234 + k)
    a = rng.random((97, k)) < p
    np.testing.assert_array_equal(extent.or_last(a), a.any(axis=1))
    np.testing.assert_array_equal(extent.and_last(a), a.all(axis=1))
    # a non-contiguous view: the unrolled form indexes columns, so a strided
    # input must not change the answer
    b = np.repeat(a, 2, axis=1)[:, ::2]
    assert not b.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(extent.or_last(b), b.any(axis=1))


def test_the_unrolled_reduce_can_fail_when_a_column_is_dropped() -> None:
    """Show that a reduce over k-1 of the k columns disagrees where one column carries the True.

    The negative control, as a positive assertion. This is the defect the row above exists to
    catch, and it is asserted here rather than described so the row cannot silently stop covering
    it.
    """
    a = np.zeros((5, 4), dtype=bool)
    a[:, -1] = True  # only the last column is True
    dropped = a[:, :-1].any(axis=1)
    assert not np.array_equal(dropped, a.any(axis=1))
    np.testing.assert_array_equal(extent.or_last(a), a.any(axis=1))


# --------------------------------------------------------------------------
# 2. sorted_unique
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arr, why",
    [
        (np.array([0, 1, 2, 7, 9]), "already sorted unique — the fast path"),
        (np.array([9, 7, 2, 1, 0]), "descending"),
        (np.array([0, 0, 1, 1, 5]), "sorted WITH duplicates — the case `np.diff > 0` rejects"),
        (np.array([5]), "single element"),
        (np.zeros(0, dtype=np.int64), "empty"),
        (np.array([3, 1, 4, 1, 5, 9, 2, 6]), "unsorted with a duplicate"),
    ],
)
def test_sorted_unique_is_np_unique(arr: np.ndarray, why: str) -> None:
    """Check `fem.sorted_unique` against `np.unique`, value and dtype.

    Args:
        arr: The input.
        why: What the case covers.
    """
    got, want = fem.sorted_unique(arr), np.unique(arr)
    np.testing.assert_array_equal(got, want)
    assert got.dtype == want.dtype, why


def test_sorted_unique_returns_the_input_object_only_when_it_may(
    request: pytest.FixtureRequest,
) -> None:
    """Check that the fast path's identity return fires only where the input is the answer.

    A duplicate or a descending run must not be handed back unchanged.

    Args:
        request: Pytest's request, unread.
    """
    a = np.array([0, 1, 2, 7, 9])
    assert fem.sorted_unique(a) is a
    for bad in (np.array([0, 0, 1]), np.array([2, 1, 0])):
        assert fem.sorted_unique(bad) is not bad


# --------------------------------------------------------------------------
# 3. the vectorized margin-side ids
# --------------------------------------------------------------------------
def _reference_side_ids(
    m_idx: np.ndarray, m_tri: np.ndarray, tri_cells: np.ndarray, coe: np.ndarray
) -> np.ndarray:
    """Compute the margin sides' ids by the Python loop `build_fem_grid` replaced, verbatim.

    Args:
        m_idx: The margin edges.
        m_tri: Each margin edge's triangle.
        tri_cells: Each triangle's three cells.
        coe: The cells on each edge.

    Returns:
        Each margin edge's side id within its triangle, 1 to 3.
    """
    pair_to_side = {frozenset((0, 1)): 1, frozenset((1, 2)): 2, frozenset((0, 2)): 3}
    sides = np.empty(m_idx.size, dtype=np.int64)
    for k, (e, t) in enumerate(zip(m_idx, m_tri)):
        cells = list(tri_cells[t])
        pos = frozenset((cells.index(coe[e, 0]), cells.index(coe[e, 1])))
        sides[k] = pair_to_side[pos]
    return sides


def test_the_vectorized_side_ids_reproduce_the_loop_on_every_pair_and_permutation() -> None:
    """Check every pair of a triangle's cells, in either order, against the loop.

    Each combination of which two of the triangle's three cells, and which order they appear in
    `cellsOnEdge`, is checked: 6 per triangle. The permutation half is the point: `argmax` returns
    the first match, so a triangle whose cells were reordered by the ccw flip must still give the
    same side id, and a pair given in the other order must give the same one too.
    """
    rng = np.random.default_rng(0)
    tri_cells = np.array([[10, 20, 30], [30, 10, 20], [20, 30, 10], [7, 3, 5]], dtype=np.int64)
    rows, m_tri, coe = cast("tuple[list[Any], Any, Any]", ([], [], []))
    for t in range(tri_cells.shape[0]):
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                rows.append(len(rows))
                m_tri.append(t)
                coe.append([tri_cells[t, i], tri_cells[t, j]])
    m_idx = np.array(rows, dtype=np.int64)
    m_tri = np.array(m_tri, dtype=np.int64)
    coe = np.array(coe, dtype=np.int64)

    m_tc = tri_cells[m_tri]
    p0 = np.argmax(m_tc == coe[m_idx, 0][:, None], axis=1)
    p1 = np.argmax(m_tc == coe[m_idx, 1][:, None], axis=1)
    lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
    got = np.where(hi == 1, 1, np.where(lo == 1, 2, 3)).astype(np.int64)

    np.testing.assert_array_equal(got, _reference_side_ids(m_idx, m_tri, tri_cells, coe))
    assert set(np.unique(got).tolist()) == {1, 2, 3}, "all three side ids must be reached"
    assert rng is not None


#: The boundary row's negative controls: a passage of `extent` and its replacement
_BOUNDARY_DEFECTS = {
    "no_dirichlet_special_case": ("    if dirichlet_mask is not None:\n", "    if False:\n"),
    "no_validity_guard": (
        "    vertex |= _bit(active_v & valid_vertex, MASK_ALBANY_ACTIVE)\n",
        "    vertex |= _bit(active_v, MASK_ALBANY_ACTIVE)\n",
    ),
}


def _bank_and_grid(
    mali_bank: Callable[..., tuple[dict, dict]],
    tmp_path_factory: pytest.TempPathFactory,
    name: str,
) -> tuple[dict, dict, str]:
    """A bank of MALI's masks: its leaves, its arrays, and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.
        name: The bank.

    Returns:
        The leaves, the arrays and the grid file.
    """
    from test_fct import bank_grid

    leaves, a = mali_bank(name)
    path = pathlib.Path(tmp_path_factory.mktemp(name)) / "landice_grid.nc"
    return leaves, a, bank_grid(a, path)


@pytest.fixture(scope="module")
def boundary_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The masks' boundary bank: its leaves, its arrays, and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    return _bank_and_grid(mali_bank, tmp_path_factory, "mali_masks_boundary")


def _masks_on_bank(
    bank: tuple[dict, dict, str], dirichlet: str, ext: "types.ModuleType" = extent
) -> tuple[tuple, ...]:
    """The model's masks on MALI's record, MALI's, and the words read.

    The model's masks take MALI's thickness, bed and Dirichlet mask, and the initial extent (bit 1,
    history MALI carries) from MALI's own word. The words read are the drawn cells and their
    vertices and edges, where the patch's four rings hold every cell the stages read.

    Args:
        bank: The bank's leaves, arrays and grid file.
        dirichlet: The bank's array of the Dirichlet mask.
        ext: The extent module.

    Returns:
        The model's cell, vertex and edge words; MALI's; and the words read of each.
    """
    leaves, a, grid = bank
    options = leaves["run"]["options"]
    adj = ext.load_mask_adjacency(grid)
    words = ext.mali_masks(
        adj,
        a["step.thickness"],
        a["grid.bedTopography"],
        rho_ice=float(options["config_ice_density"]),
        rho_ocean=float(options["config_ocean_density"]),
        sea_level=float(options["config_sea_level"]),
        dynamic_thickness=float(options["config_dynamic_thickness"]),
        dirichlet_mask=a[dirichlet],
        initial_extent=(a["step.cellMask"] & extent.MASK_INITIAL_EXTENT) != 0,
    )
    drawn = np.zeros(adj.n_cells + 1, bool)
    drawn[a["core"]] = True
    read = (
        drawn[:-1],
        drawn[adj.cells_on_vertex].any(axis=1),
        drawn[adj.cells_on_edge].any(axis=1),
    )
    return words, (a["step.cellMask"], a["step.vertexMask"], a["step.edgeMask"]), read


def test_the_boundary_masks_are_MALIs_on_its_bank(boundary_bank: tuple[dict, dict, str]) -> None:
    """The vertex mask's two boundary branches are MALI's, on MALI's own run.

    The bank is MALI's run of the 2 km MISMIP+ case with the ISMIP6 melt law
    (``mali_masks_boundary``, MALI fab1754df3), its record 5, at the cells of four vertices of each
    branch: the Dirichlet special case, which raises the Albany active and margin-neighbour bits on
    a vertex between a dynamic and a non-dynamic Dirichlet cell and one extended cell; and the
    validity guard, which leaves a vertex with a cell outside the domain inactive beside an active
    cell. `extent.mali_masks` gives MALI's words bitwise at every drawn cell and at each of their
    vertices and edges.

    Args:
        boundary_bank: The bank's leaves, arrays and grid file.
    """
    leaves, _a, grid = boundary_bank
    assert leaves["provenance"]["mpas_li_git_commit"].startswith("fab1754df3")
    words, mali, read = _masks_on_bank(boundary_bank, "grid.dirichletVelocityMask")
    for name, ours, theirs, at in zip(("cell", "vertex", "edge"), words, mali, read):
        print(f"\n{name} mask: {int(at.sum())} words read")
        np.testing.assert_array_equal(np.asarray(ours)[at], theirs[at], err_msg=name)
    # what acts: MALI's words at the vertices read carry both branches
    adj = extent.load_mask_adjacency(grid)
    cv, vertex = adj.cells_on_vertex[read[1]], mali[1][read[1]]
    special = int(((vertex & extent.MASK_ALBANY_MARGIN_NEIGHBOR) != 0).sum())
    active = (np.append(mali[0], 0)[cv] & extent.MASK_ALBANY_ACTIVE) != 0
    guarded = active.any(axis=1) & (cv == adj.n_cells).any(axis=1)
    print(f"special case at {special} vertices; guard at {int(guarded.sum())}")
    assert special > 0
    assert guarded.any() and not (vertex[guarded] & extent.MASK_ALBANY_ACTIVE).any()


@pytest.mark.parametrize("defect", list(_BOUNDARY_DEFECTS))
def test_the_boundary_row_is_red_on_a_defect(
    boundary_bank: tuple[dict, dict, str], defect: str
) -> None:
    """The boundary row is red on each defect: no Dirichlet special case, and no validity guard.

    Args:
        boundary_bank: The bank's leaves, arrays and grid file.
        defect: The defect injected.
    """
    from test_fct import module_with

    ext = module_with(extent, *_BOUNDARY_DEFECTS[defect])
    words, mali, read = _masks_on_bank(boundary_bank, "grid.dirichletVelocityMask", ext)
    missed = {
        name: int((np.asarray(ours)[at] != theirs[at]).sum())
        for name, ours, theirs, at in zip(("cell", "vertex", "edge"), words, mali, read)
    }
    print(f"\n{defect}: words missed {missed}")
    assert missed["vertex"] > 0, defect


# --------------------------------------------------------------------------
# 5. the marine extension's shape
# --------------------------------------------------------------------------
def _lattice_adjacency(nx: int, ny: int) -> extent.MaskAdjacency:
    """Build a `MaskAdjacency` with pad slots that count and a real ``cells_on_vertex``.

    These are the two things `synthetic_mask_adjacency` cannot give: ``n_edges_on_cell`` includes
    the pad slots, as MPAS writes it and as the extension's stages read them unguarded. A
    triangular lattice on an ``nx x ny`` grid: cell (i, j) neighbours (i±1, j), (i, j±1),
    (i+1, j-1), (i-1, j+1); each unit cell contributes the two triangles (i,j)-(i+1,j)-(i,j+1) and
    (i+1,j)-(i,j+1)-(i+1,j+1).

    Args:
        nx: The lattice's first extent.
        ny: Its second.

    Returns:
        The adjacency.
    """
    from jaxmali.parameterizations.extent import MaskAdjacency

    n = nx * ny

    def cid(i: int, j: int) -> int:
        return i * ny + j if (0 <= i < nx and 0 <= j < ny) else n

    offs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    coc = np.full((n, len(offs)), n, dtype=np.int64)
    for i in range(nx):
        for j in range(ny):
            for k, (di, dj) in enumerate(offs):
                coc[cid(i, j), k] = cid(i + di, j + dj)
    cov, coe = [], []
    for i in range(nx):
        for j in range(ny):
            if i + 1 < nx and j + 1 < ny:
                cov.append([cid(i, j), cid(i + 1, j), cid(i, j + 1)])
                cov.append([cid(i + 1, j), cid(i, j + 1), cid(i + 1, j + 1)])
            for di, dj in ((1, 0), (0, 1), (1, -1)):
                coe.append([cid(i, j), cid(i + di, j + dj)])
    # a handful of vertices with an invalid cell, which is the
    # `valid_vertex` branch (`cv < n`)
    cov.append([cid(0, 0), cid(1, 0), n])
    return MaskAdjacency(
        n_cells=n,
        # The pad slots count: every cell reports the full neighbour list length,
        # so a boundary cell's pad slot participates exactly as MPAS's does.
        n_edges_on_cell=np.full(n, len(offs), dtype=np.int64),
        cells_on_cell=coc,
        cells_on_vertex=np.asarray(cov, dtype=np.int64),
        cells_on_edge=np.asarray(coe, dtype=np.int64),
    )


def _reference_extension_branch(
    h: "jax.Array", bed: "jax.Array", sel: extent.FemGeometrySelection, flotation: tuple
) -> "tuple[jax.Array, jax.Array]":
    """Evaluate the extension law on the target set and scatter it in.

    The replaced compact spelling of `fem_geometry_columns`, and the oracle for the full-length
    rewrite. Its shape is `ext.target.size`, which moves every step: that is the defect, and
    keeping the spelling here is what lets the row prove the rewrite computes the same thing.

    Args:
        h: The thickness [m].
        bed: The bed's elevation [m].
        sel: The geometry selection.
        flotation: The ice's and the ocean's densities and the sea level.

    Returns:
        The columns' thickness and surface elevation [km].
    """
    import jax.numpy as jnp

    rho_ice, rho_ocean, sea_level = flotation

    h_j = jnp.asarray(h, dtype=jnp.float64)
    bed_j = jnp.asarray(bed, dtype=jnp.float64)
    lower = extent.lower_surface(
        h_j, bed_j, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
    )
    eps_km = extent.MIN_THICKNESS_M / 1000.0
    thick = jnp.maximum(h_j / 1000.0, eps_km)
    elev = lower / 1000.0 + thick
    ext = sel.extension
    if ext.target.size:
        t_m, e_m = extent.extended_margin_fields(
            h_j, bed_j, ext, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
        )
        thick = thick.at[ext.target].set(t_m / 1000.0)
        elev = elev.at[ext.target].set(e_m / 1000.0)
    thick = jnp.where(jnp.asarray(sel.orphan), 3.0 * eps_km, thick)
    elev = jnp.where(jnp.asarray(sel.orphan), (1.0 - rho_ice / rho_ocean) * (3.0 * eps_km), elev)
    thick = jnp.where(jnp.asarray(sel.nonmarine), eps_km, thick)
    elev = jnp.where(jnp.asarray(sel.nonmarine), bed_j / 1000.0 + eps_km, elev)
    return thick, elev


def _marine_states(nx: int, ny: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build states that put a varying number of cells in the marine-extension set.

    An ice disc of growing radius on the lattice: the extension target set is the
    non-dynamic marine ring outside the front, so its size grows with the front's
    circumference — which is the property the rows below need and which a 1-D
    front does not have (a straight front's ring length is constant, and the first
    draft of these rows read a single target count and said so).

    Args:
        nx: The lattice's first extent.
        ny: Its second.

    Returns:
        Six states, each its thickness and bed.
    """
    rng = np.random.default_rng(202)
    n = nx * ny
    ii, jj = np.divmod(np.arange(n), ny)
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    r = np.hypot(ii - cx, jj - cy)
    bed = np.full(n, -400.0)
    bed[r < 2.0] = 150.0  # a grounded core, so both branches are reached
    out = []
    for k in range(6):
        h = np.where(r < 2.5 + 0.7 * k, 300.0 + 5.0 * k, 0.0)
        h = np.where((r >= 2.5 + 0.7 * k) & (r < 3.2 + 0.7 * k), 4.0, h)
        out.append((h + rng.normal(0.0, 1e-6, n), bed))
    return out


def test_the_full_length_extension_reproduces_the_compact_one_in_VALUE_and_GRADIENT() -> None:
    """Check the full-length marine-extension branch against the compact one it replaced.

    It is bitwise in the columns and bitwise in `d/d(thickness, bed)`. The gradient half is not
    decoration. The rewrite turned a scatter into a `where`, and a scatter's transpose is a gather
    while a `where`'s is a mask — so a value-only row could pass while the adjoint routed a
    cotangent to the wrong cell. `route_marine_extension_gradient` is a separate transpose and is
    untouched; this covers the path `fo_state_fields` differentiates.
    """
    import jax
    import jax.numpy as jnp

    adj = _lattice_adjacency(17, 15)
    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    seen_counts = set()
    for h, bed in _marine_states(17, 15):
        cm, _, _ = extent.mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
        sel = extent.fem_geometry_selection(adj, h, bed, cm, sea_level=0.0, **rho)
        seen_counts.add(int(np.asarray(sel.extension.target).size))

        def functional(mod_fn: Callable, hh: jax.Array, bb: jax.Array) -> jax.Array:
            t, e = mod_fn(hh, bb)
            w = jnp.arange(t.size, dtype=jnp.float64) % 5.0 + 1.0
            return jnp.sum(w * t) + jnp.sum(w[::-1] * e)

        def live(hh: jax.Array, bb: jax.Array) -> tuple[jax.Array, jax.Array]:
            return extent.fem_geometry_columns(adj, hh, bb, cm, sea_level=0.0, selection=sel, **rho)

        def ref(hh: jax.Array, bb: jax.Array) -> tuple[jax.Array, jax.Array]:
            return _reference_extension_branch(hh, bb, sel, (rho["rho_ice"], rho["rho_ocean"], 0.0))

        for a, b in zip(
            live(cast("jax.Array", h), cast("jax.Array", bed)),
            ref(cast("jax.Array", h), cast("jax.Array", bed)),
        ):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        ga = jax.grad(lambda hh, bb: functional(live, hh, bb), argnums=(0, 1))(
            jnp.asarray(h), jnp.asarray(bed)
        )
        gb = jax.grad(lambda hh, bb: functional(ref, hh, bb), argnums=(0, 1))(
            jnp.asarray(h), jnp.asarray(bed)
        )
        for a, b in zip(ga, gb):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert len(seen_counts) > 1, (
        f"every state produced the same extension target count {seen_counts} — the row "
        "cannot see a shape-dependence defect it was written for"
    )


def test_a_selection_PADDED_out_of_range_reproduces_the_unpadded_map_on_BOTH_branches() -> None:
    """Check that a selection padded out of range reproduces the unpadded map on both branches.

    `FOBackend.kernel_selection` pads the marine-extension index arrays to a capacity with
    `n_cells` as the padding target (out of range) and 0 as the padding source, so a retained jit
    wrapper sees one signature at a pattern. The θ-state map must then be bitwise the unpadded one,
    in value and in d/d(thickness, bed), on both of its branches: the traced one (the padding
    dropped by JAX's default scatter mode) and the host one (an explicit in-range filter; under
    `jax.disable_jit()` an out-of-range index raises `IndexError` without it). Coverage: the
    capacity exceeds the live count at every state, so a padding index is present in every
    comparison, and at least two states with a non-empty target set are compared.
    """
    import jax
    import jax.numpy as jnp

    adj = _lattice_adjacency(17, 15)
    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)

    def functional(cols_fn: Callable, hh: jax.Array, bb: jax.Array) -> jax.Array:
        t, e = cols_fn(hh, bb)
        w = jnp.arange(t.size, dtype=jnp.float64) % 5.0 + 1.0
        return jnp.sum(w * t) + jnp.sum(w[::-1] * e)

    n_states = 0
    for h, bed in _marine_states(17, 15):
        cm, _, _ = extent.mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
        sel = extent.fem_geometry_selection(adj, h, bed, cm, sea_level=0.0, **rho)
        n = int(np.asarray(sel.extension.target).size)
        if n == 0:
            continue
        cap = max(1 << int(n - 1).bit_length() if n > 1 else 1, n + 1)  # a padded index present
        tgt = np.full(cap, int(adj.n_cells), dtype=np.int64)
        tgt[:n] = np.asarray(sel.extension.target, dtype=np.int64)
        src = np.zeros(cap, dtype=np.int64)
        src[:n] = np.asarray(sel.extension.source, dtype=np.int64)
        padded = sel._replace(extension=extent.MarineExtension(target=tgt, source=src))

        def columns(
            s_: extent.FemGeometrySelection, hh: jax.Array, bb: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return extent.fem_geometry_columns(adj, hh, bb, cm, sea_level=0.0, selection=s_, **rho)

        for branch in ("host", "traced"):
            if branch == "traced":
                # the selection as a jit ARGUMENT: its leaves are tracers inside, which is
                # the sweep's own spelling (`state_of_theta(cell_m_, sel_, …)`)
                def cols(
                    s_: extent.FemGeometrySelection, hh: jax.Array, bb: jax.Array
                ) -> tuple[jax.Array, jax.Array]:
                    return jax.jit(columns)(s_, hh, bb)
            else:
                cols = columns  # numpy selection: the host branch, `jax.disable_jit`'s path
            for a, b in zip(
                cols(padded, cast("jax.Array", h), cast("jax.Array", bed)),
                cols(sel, cast("jax.Array", h), cast("jax.Array", bed)),
            ):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            g_pad = jax.grad(
                lambda hh, bb: functional(lambda x, y: cols(padded, x, y), hh, bb), argnums=(0, 1)
            )(jnp.asarray(h), jnp.asarray(bed))
            g_raw = jax.grad(
                lambda hh, bb: functional(lambda x, y: cols(sel, x, y), hh, bb), argnums=(0, 1)
            )(jnp.asarray(h), jnp.asarray(bed))
            for a, b in zip(g_pad, g_raw):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        n_states += 1
    assert n_states >= 2, f"{n_states} state(s) with a non-empty target set — the row needs two"


def test_the_extension_branch_COMPILES_NOTHING_when_the_target_count_MOVES() -> None:
    """Check that the extension branch compiles nothing when the target count moves.

    The defect this row exists for, as a positive assertion. The compact branch evaluated its law on
    the ``(n_target,)`` set, so every eager JAX primitive in it was keyed on a size that moves with
    the front: most solves meet a size not seen before and compile again. The full-length form has
    one shape forever.

    Compiles, not milliseconds: a wall-clock threshold here would be a timing row in the fast tier
    and would drift with the box. The count is exact and it is what the defect actually was.
    """
    import jax

    n_compiles = [0]
    try:
        import jax.monitoring as jm

        cast("Any", jm).register_event_listener(
            lambda name, **kw: (
                n_compiles.__setitem__(0, n_compiles[0] + 1) if "compile" in name else None
            )
        )
    except Exception:
        pytest.skip(
            "fixture: this jax build exposes no jax.monitoring event listener, so the "
            "compile-count instrument is unavailable; run: on a jax build whose "
            "jax.monitoring.register_event_listener exists"
        )

    # A lattice and A state family nothing else in this module touches. Shared with the row above,
    # which runs first and warms every shape, the compile counter would read 0 whichever branch was
    # live and the row could not fail; the shapes here are reached by no other row, which is what
    # makes the count meaningful.
    adj = _lattice_adjacency(19, 16)
    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    states = _marine_states(19, 16)
    counts, after_warm = [], None
    for i, (h, bed) in enumerate(states):
        cm, _, _ = extent.mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
        sel = extent.fem_geometry_selection(adj, h, bed, cm, sea_level=0.0, **rho)
        counts.append(int(np.asarray(sel.extension.target).size))
        before = n_compiles[0]
        t, e = extent.fem_geometry_columns(adj, h, bed, cm, sea_level=0.0, selection=sel, **rho)
        jax.block_until_ready(t)
        jax.block_until_ready(e)
        if i == 0:
            after_warm = n_compiles[0]  # the first state is allowed to compile
        else:
            assert n_compiles[0] == before, (
                f"state {i} compiled {n_compiles[0] - before} executable(s) after the "
                f"warm-up. Target counts so far {counts}: a shape that tracks the front "
                "re-traces the whole branch on every step, which is what the full-length "
                "form removes"
            )
    assert len(set(counts)) > 1, (
        f"the extension target count never moved ({set(counts)}) — with a FIXED count the "
        "compact form compiles once too, so this row would pass against the defect"
    )
    assert after_warm is not None


def test_the_extension_branch_TRACES_with_the_cell_mask_as_a_TRACER() -> None:
    """Check that the extension branch traces with the cell mask as a tracer.

    A defect the concrete rows cannot see. A full-length rewrite that took the mask's length from
    ``np.asarray(cell_mask).size`` makes a Host read. Every row above passes ``cell_mask`` as
    concrete numpy, and the value/gradient row differentiates with respect to ``(thickness, bed)``
    only, so none of them could fail on a line that only breaks when the mask is a tracer.
    ``head.py``'s theta sweep jits ``_sweep`` with ``cell_m_`` traced, where that read raises JAX's
    tracer-conversion error.

    So this row traces the branch with the mask as a jit ARGUMENT. The mask's length is a property
    of the MESH (`adj.n_cells`), never of the mask's values, and this row is the standing statement
    of that.
    """
    import jax
    import jax.numpy as jnp

    adj = _lattice_adjacency(13, 11)
    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    h, bed = _marine_states(13, 11)[2]
    cm, _, _ = extent.mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
    sel = extent.fem_geometry_selection(adj, h, bed, cm, sea_level=0.0, **rho)
    assert int(np.asarray(sel.extension.target).size) > 0, (
        "the state must REACH the extension branch, or the trace proves nothing"
    )

    # Both host-derived structures the sweep passes as arguments: the mask and
    # the selection. Each was a separate regression from the same rewrite
    # (`cell_mask.size`, then `ext.target` as a numpy scatter index), and the
    # second was invisible to a row that traced only the first — so the row
    # traces both.
    traced = jax.jit(
        lambda hh, bb, mm, ss: extent.fem_geometry_columns(
            adj, hh, bb, mm, sea_level=0.0, selection=ss, **rho
        )
    )
    t_j, _e_j = traced(jnp.asarray(h), jnp.asarray(bed), jnp.asarray(cm), sel)
    t_e, _e_e = extent.fem_geometry_columns(adj, h, bed, cm, sea_level=0.0, selection=sel, **rho)
    # The thickness is bitwise; the elevation is not, and that is XLA's re-association
    # (`elev = lower/1000 + thick`), which is why tracing `grid_at_state` was declined. The claim
    # here is that the branch traces at all with a traced mask, not that jit is bitwise.
    np.testing.assert_array_equal(np.asarray(t_j), np.asarray(t_e))
