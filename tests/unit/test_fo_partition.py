"""The element ownership map, the decomposition's index construction, gated before it runs.

Fast tier by construction: `element_ownership` is a pure function of (connectivity, column map,
per-rank column counts), so every row here drives it with synthetic inputs: no reference data, no
solver, no solves. The expensive half (partitioned assembly, the explicit halo, bitwise
np=1-vs-np=4) is gated elsewhere; this is the piece that must be right before any of it is worth
running, and it costs nothing to keep.

Why the map lives beside the column partition rather than in its own module: PETSc already computes
and asserts a partition of this problem, and a second independent one would have to be reconciled
with it. `element_ownership` consumes exactly the `cols_per` that `FOSolveContext` hands PETSc, so
the two cannot disagree by construction.
"""

from typing import cast

import numpy as np
import pytest

from jaxmali.solver.fo.solve import element_ownership


def _line_mesh(n_cols: int, n_layers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """A chain of triangles over ``n_cols`` columns: element k touches columns (k, k+1, k+2).

    Deliberately the worst case for a contiguous partition: every element straddles, so the halo is
    never empty and the map cannot pass by owning everything locally.

    Args:
        n_cols: The columns.
        n_layers: The layers, each the same chain.

    Returns:
        The connectivity, and each node's column.
    """
    tri = np.stack([np.arange(n_cols - 2), np.arange(1, n_cols - 1), np.arange(2, n_cols)], 1)
    conn = np.concatenate([tri + il * 0 for il in range(n_layers)])
    return conn, np.arange(n_cols)


def _cols_per(n_cols: int, size: int) -> list[int]:
    """Split ``n_cols`` columns over ``size`` ranks, the first ranks taking one more.

    Args:
        n_cols: The columns.
        size: The ranks.

    Returns:
        Each rank's column count.
    """
    return [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)]


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
def test_every_element_is_owned_exactly_once(size: int) -> None:
    """Partition of unity, the first gate: every element is owned exactly once.

    An ownership map that double-counts an element double-counts its physics, and one that drops an
    element drops it silently: both are invisible in a residual norm.

    Args:
        size: The number of ranks.
    """
    conn, node_column = _line_mesh(64, n_layers=3)
    owner, perm, starts, _halo, _inc = element_ownership(
        conn, node_column, cast("np.ndarray", _cols_per(64, size))
    )
    assert owner.shape == (conn.shape[0],)
    assert (owner >= 0).all() and (owner < size).all()
    counts = np.bincount(owner, minlength=size)
    assert int(counts.sum()) == conn.shape[0], "elements lost or duplicated"
    assert np.array_equal(np.sort(perm), np.arange(conn.shape[0])), "perm is not a bijection"
    assert starts[-1] == conn.shape[0] and starts[0] == 0
    # coverage asserted: the split must be real, or the row proves nothing.
    if size > 1:
        assert (counts > 0).all(), f"a rank owns no elements: {counts.tolist()}"


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_each_ranks_elements_are_one_CONTIGUOUS_slice(size: int) -> None:
    """Each rank's elements are one contiguous slice of the permutation.

    A forward-looking choice, asserted rather than intended: whatever the decomposition uses for MPI
    ranks is what a device mesh uses later (two mechanisms would make the second a rewrite). A
    contiguous slice is what a `jax.sharding.PartitionSpec` shards along, so the claim is checked
    here, at zero cost, instead of discovered to be false when someone tries to shard.

    Args:
        size: The number of ranks.
    """
    conn, node_column = _line_mesh(64, n_layers=2)
    owner, perm, starts, _halo, _inc = element_ownership(
        conn, node_column, cast("np.ndarray", _cols_per(64, size))
    )
    for r in range(size):
        sl = perm[starts[r] : starts[r + 1]]
        assert (owner[sl] == r).all(), f"rank {r}'s slice contains another rank's elements"
    assert sum(int(starts[r + 1] - starts[r]) for r in range(size)) == conn.shape[0]


def test_the_permutation_is_STABLE_so_the_within_rank_reduction_order_is_unchanged() -> None:
    """The permutation is stable, so a rank's reduction order is the serial run's.

    Bitwise np-invariance is the standing standard, and an unstable sort would trade it for nothing.
    Within a rank the elements must keep their original relative order, so the per-rank reduction
    sums the same terms in the same sequence the serial run does.

    Negative control: an unstable ordering of the same owner array is constructed and shown to
    violate the property, so the assertion is not vacuously true of any permutation.
    """
    conn, node_column = _line_mesh(48, n_layers=2)
    owner, perm, starts, _halo, _inc = element_ownership(
        conn, node_column, cast("np.ndarray", _cols_per(48, 4))
    )
    for r in range(4):
        sl = perm[starts[r] : starts[r + 1]]
        assert (np.diff(sl) > 0).all(), f"rank {r}'s elements are reordered among themselves"
    rng = np.random.default_rng(0)
    shuffled = np.concatenate([rng.permutation(perm[starts[r] : starts[r + 1]]) for r in range(4)])
    assert not all((np.diff(shuffled[starts[r] : starts[r + 1]]) > 0).all() for r in range(4)), (
        "the injection did not land — the shuffle happened to stay sorted"
    )


@pytest.mark.parametrize("size", [2, 4])
def test_the_halo_is_non_empty_and_is_exactly_the_off_rank_columns(size: int) -> None:
    """The halo is non-empty and is exactly the off-rank columns a rank's elements touch.

    A wedge spans 3 columns and columns are whole-per-rank, so a boundary element contributes to
    rows owned by two ranks. The explicit exchange exists to give that a fixed reduction order,
    which PETSc's off-process ``MatSetValues`` cannot (arrival order).

    Coverage: the fixture is the worst case (every element straddles), so a map that quietly owned
    everything locally would fail here rather than pass with an empty halo.

    Args:
        size: The number of ranks.
    """
    n_cols = 64
    conn, node_column = _line_mesh(n_cols, n_layers=2)
    cols_per = _cols_per(n_cols, size)
    owner, _perm, _starts, halo, _inc = element_ownership(
        conn, node_column, cast("np.ndarray", cols_per)
    )
    col_start = np.concatenate([[0], np.cumsum(cols_per)])
    rank_of_col = np.searchsorted(col_start[1:], np.arange(n_cols), side="right")
    assert len(halo) == size
    assert any(h.size for h in halo), "no rank has a halo — the partition is not exercised"
    for r in range(size):
        assert (rank_of_col[halo[r]] != r).all(), f"rank {r}'s halo contains its own columns"
        touched = np.unique(node_column[conn[owner == r]])
        assert set(halo[r].tolist()) == set(touched[rank_of_col[touched] != r].tolist())
    # every halo column is owned by someone: no column falls off the partition
    for r in range(size):
        assert (rank_of_col[halo[r]] < size).all()


def test_np1_owns_everything_and_has_no_halo() -> None:
    """At one rank the map is the identity and the halo is empty.

    The degenerate case, asserted because it is the one the serial path takes: otherwise every
    serial run pays for a decomposition it does not have.
    """
    conn, node_column = _line_mesh(32, n_layers=3)
    owner, perm, starts, halo, _inc = element_ownership(
        conn, node_column, cast("np.ndarray", _cols_per(32, 1))
    )
    assert (owner == 0).all()
    assert np.array_equal(perm, np.arange(conn.shape[0])), "np=1 permutes the elements"
    assert starts.tolist() == [0, conn.shape[0]]
    assert halo[0].size == 0


def test_the_single_rank_ownership_equals_the_full_map_at_every_rank_count() -> None:
    """`element_ownership_for_rank` agrees with `element_ownership` exactly.

    Why it exists: the full function returns `halo_cols` and `incident` as lists over all ranks, so
    at np=16 every rank would build sixteen incident sets (each an `(ne, 6)` comparison and a
    `flatnonzero` over every element) and use one, a cost that grows with the rank count. The
    single-rank path is what the context calls; the full map is kept because `test_fo_np4.py`'s
    partition-of-unity arm needs every rank at once, and that is a gate rather than a hot path.

    Two things are asserted, and the second is the coverage: the two paths agree on all three
    products at every rank count, and the fixture actually produces a non-trivial partition (a halo
    somewhere, and more than one owner); otherwise the agreement is between two functions that both
    returned nothing.
    """
    from jaxmali.solver.fo.solve import element_ownership, element_ownership_for_rank

    conn, node_column = _line_mesh(64, n_layers=4)
    n_cols = int(node_column.max()) + 1
    for size in (1, 2, 4, 8, 16):
        cols_per = _cols_per(n_cols, size)
        owner, _perm, _starts, halo, inc = element_ownership(
            conn, node_column, cast("np.ndarray", cols_per)
        )
        if size > 1:
            assert any(h.size for h in halo), f"np={size}: no halo — partition not exercised"
            assert len(set(owner.tolist())) > 1, f"np={size}: one owner — nothing partitioned"
        for r in range(size):
            owned_r, incident, halo_r = element_ownership_for_rank(
                conn, node_column, cast("np.ndarray", cols_per), r
            )
            # the members, not the count: a map that owns the right number of the wrong elements
            # passes a count check and reassembles a wrong field, the coverage the dissipation
            # partition needs. `owned_r.size` is the count, so the stronger assertion loses nothing.
            assert np.array_equal(owned_r, np.flatnonzero(owner == r)), (
                f"np={size} rank {r}: owned element SET"
            )
            assert owned_r.size == int((owner == r).sum()), f"np={size} rank {r}: owned count"
            assert np.array_equal(incident, inc[r]), f"np={size} rank {r}: incident set"
            assert np.array_equal(halo_r, halo[r]), f"np={size} rank {r}: halo columns"
