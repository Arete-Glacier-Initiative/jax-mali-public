"""The FO backend's structure key is a digest of its pattern, and the host-side ledgers it ticks.

A key of `conn.tobytes() + dirichlet_nodes.tobytes()` scales with the mesh (tens of MB at
continental scale), and the backend holds its key twice (`pat_key`, and inside `struct_key` /
`ctx_key`), replicated on every rank. A 32-byte digest carries the same identity: equal structures
give equal keys, a moved `conn` or a moved Dirichlet set gives a different one, and the key no
longer scales with the mesh.
"""

from __future__ import annotations

import types
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.solver.fo.head import FOBackend

if TYPE_CHECKING:
    from typing import Any, Literal

    import jax
    import pytest

    from jaxmali.mesh.fem import FemGrid
    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.solve import FOSolveContext


def _grid(conn: np.ndarray, diri: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(conn=np.asarray(conn, dtype=np.int64), dirichlet_nodes=np.asarray(diri))


def test_the_pattern_key_is_small_and_separates_conn_and_the_dirichlet_set() -> None:
    """Check that the pattern key is a short digest that moves with `conn` and the Dirichlet set."""
    rng = np.random.default_rng(0)
    conn = rng.integers(0, 50_000, size=(200_000, 6))
    diri = np.arange(0, 1000, 3, dtype=np.int64)
    k = FOBackend.pattern_key(cast("FOGrid", _grid(conn, diri)))
    assert isinstance(k, bytes) and len(k) <= 64, f"key is {len(k)} bytes — the raw bytes came back"
    assert k == FOBackend.pattern_key(cast("FOGrid", _grid(conn.copy(), diri.copy())))
    moved = conn.copy()
    moved[12345, 2] += 1
    assert k != FOBackend.pattern_key(cast("FOGrid", _grid(moved, diri))), (
        "a moved conn did not move the key"
    )
    assert k != FOBackend.pattern_key(cast("FOGrid", _grid(conn, diri[:-1]))), (
        "a moved Dirichlet set did not"
    )


class _NoCopy(np.ndarray):
    """An array whose `tobytes()` refuses: the key must hash its buffer in place."""

    def tobytes(self, order: Literal["K", "A", "C", "F"] | None = "C") -> bytes:
        """Refuse the copy.

        Args:
            order: The copy's layout, unread.

        Raises:
            AssertionError: Always; the key must hash the buffer in place.
        """
        raise AssertionError(f"the pattern key copied a {self.shape} array through tobytes()")


def test_the_pattern_key_HASHES_ITS_BUFFERS_IN_PLACE_and_its_digest_is_the_concatenations() -> None:
    """Check that the pattern key hashes its buffers in place, to the concatenation's digest.

    `sha256(conn.tobytes() + dirichlet_nodes.tobytes())` copies `conn` twice before hashing it
    (seconds of rank 0's window on a 4 km mesh). Hashing the two buffers in turn is the same digest,
    so every key, store and memo keyed on it is unchanged. Red on the copying spelling: `_NoCopy`
    refuses the copy.
    """
    import hashlib

    rng = np.random.default_rng(5)
    conn = rng.integers(0, 50_000, size=(200_000, 6), dtype=np.int64)
    cases: list[tuple[np.ndarray, np.ndarray]] = [
        (conn, np.arange(0, 1000, 3, dtype=np.int64)),
        (
            np.asfortranarray(conn),
            np.arange(7, dtype=np.int32),
        ),  # a Fortran layout and another dtype
        (conn[::2], np.arange(0, 40, 2, dtype=np.int64)[::-1]),  # strided views
        (conn[:0], np.zeros(0, dtype=np.int64)),  # empty
    ]
    for c, d in cases:
        g = SimpleNamespace(conn=c, dirichlet_nodes=d)
        old = hashlib.sha256(c.tobytes() + d.tobytes()).digest()
        assert FOBackend.pattern_key(cast("FOGrid", g)) == old, (
            c.shape,
            c.flags["C_CONTIGUOUS"],
            d.dtype,
        )
    g = SimpleNamespace(
        conn=conn.view(_NoCopy), dirichlet_nodes=np.arange(5, dtype=np.int64).view(_NoCopy)
    )
    assert (
        FOBackend.pattern_key(cast("FOGrid", g))
        == hashlib.sha256(conn.tobytes() + np.arange(5).tobytes()).digest()
    )


def test_the_seed_census_on_an_UNCHANGED_node_set_records_what_the_LOOKUP_records() -> None:
    """Check that the seed census on an unchanged node set records what the lookup records.

    `seed_census` recognises an unchanged node set before its sorted lookup. Under the fixed
    capacity that is every warm solve, and there the lookup's answer is known: every node carried,
    from its own index, none dropped. The record must be the lookup's, entry for entry. The control
    forces the lookup on the same inputs (`np.array_equal` patched to refuse), and the injection is
    asserted to have taken the slow path (its `argsort` called). A moved node set still takes the
    lookup and reports its new and dropped nodes.
    """
    import unittest.mock as mock

    p = _census_nodes()

    def fg(
        real: np.ndarray,
        diri: list[int],
        nc: np.ndarray = p.node_cell,
        nl: np.ndarray = p.node_level,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            node_cell=nc,
            node_level=nl,
            node_real=real,
            dirichlet_nodes=np.asarray(diri, dtype=np.int64),
        )

    def census(prev_fg: SimpleNamespace, next_fg: SimpleNamespace, r: np.ndarray) -> dict:
        be = FOBackend.__new__(FOBackend)
        be.static = cast("Any", SimpleNamespace(n_if=p.n_if))
        be.fg_prev = None
        be.ctx = None
        be.phase_s = {}
        assert be.seed_census(cast("FemGrid", prev_fg), r) is None
        return cast("dict[Any, Any]", be.seed_census(cast("FemGrid", next_fg), r))

    real0 = p.rng.random(p.n) > 0.2
    real1 = real0.copy()
    real1[:3] = ~real1[:3]
    r = p.rng.standard_normal((p.n, 2))
    a, b = fg(real0, [1, 4]), fg(real1, [1, 5])
    real_argsort = np.argsort
    calls: list[Any] = []
    with mock.patch.object(
        np, "argsort", lambda *x, **k: cast("Any", calls).append(1) or real_argsort(*x, **k)
    ):
        fast = census(a, b, r)
    # The default takes the fast PATH: one argsort, the top-12's (two on the pre-fix tree)
    assert len(calls) == 1, len(calls)
    calls.clear()
    with (
        mock.patch.object(np, "array_equal", lambda *x, **k: False),
        mock.patch.object(
            np, "argsort", lambda *x, **k: cast("Any", calls).append(1) or real_argsort(*x, **k)
        ),
    ):
        slow = census(a, b, r)
    assert len(calls) >= 2  # the injection landed: the lookup's argsort ran (and the top-12's)
    assert fast == slow, (fast, slow)
    assert fast["counts"]["carried"] + fast["counts"]["status_changed"] == p.n
    assert fast["counts"]["new"] == 0 and fast["counts"]["dropped"] == 0
    # a moved node set takes the lookup: one cell's column replaced by a new cell's
    nc2 = p.node_cell.copy()
    nc2[p.node_cell == 11] = 13
    moved = census(a, fg(real1, [1, 5], nc=nc2), r)
    assert moved["counts"]["new"] == p.n_if and moved["counts"]["dropped"] == p.n_if


def _census_nodes() -> types.SimpleNamespace:
    """Lay out six columns of three levels, their nodes in a random order.

    Returns:
        The generator, the level count, each node's cell and level, and the node count.
    """
    rng = np.random.default_rng(11)
    n_if, cells = 3, np.array([7, 2, 9, 4, 11, 5])
    node_cell = np.repeat(cells, n_if)
    node_level = np.tile(np.arange(n_if), cells.size)
    perm = rng.permutation(node_cell.size)
    node_cell, node_level = node_cell[perm], node_level[perm]
    n = node_cell.size
    return types.SimpleNamespace(
        rng=rng, n_if=n_if, node_cell=node_cell, node_level=node_level, n=n
    )


def test_the_census_TOP_12_is_the_full_sorts_answer_WITHOUT_sorting_every_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the census's top twelve are the full sort's answer, without sorting every node.

    `seed_census` ranks its twelve worst nodes on rank 0 at every solve;
    `np.argsort(e)[::-1][:12]` would sort every FEM node. `top_descending` partitions the twelve
    out and sorts those; where they are not finite, distinct and above the rest it takes the full
    sort. Its answer is the full sort's, index for index, on distinct values, on ties at and inside
    the boundary, on NaN and infinities, and below twelve values. On distinct values it sorts
    twelve, not the array (the negative control: the full sort's one `argsort` is over every value).

    Args:
        monkeypatch: Pytest's patcher, which counts the sorts.
    """
    from jaxmali.solver.fo import head

    rng = np.random.default_rng(5)
    cases = [rng.random(n) for n in (1, 7, 12, 13, 400, 20_000)]
    cases += [rng.integers(0, 6, 300).astype(float)]  # ties everywhere
    tie = rng.random(500)
    tie[[3, 77]] = 2.0  # a tie inside the twelve
    edge = rng.random(500)
    edge[np.argsort(edge)[-12]] = np.sort(edge)[-13]  # a tie at the boundary
    nan, inf = rng.random(500), rng.random(500)
    nan[9], inf[[4, 8]] = np.nan, [np.inf, -np.inf]
    cases += [tie, edge, nan, inf, np.zeros(50)]
    for e in cases:
        want = np.argsort(e)[::-1][:12]
        got = head.top_descending(e, 12)
        assert np.array_equal(got, want), (e.size, got, want)
    # on distinct values the only sort is the twelve's
    sizes: list = []
    real = np.argsort
    monkeypatch.setattr(
        np, "argsort", lambda a, *x, **k: cast("Any", sizes).append(np.size(a)) or real(a, *x, **k)
    )
    head.top_descending(cases[5], 12)
    assert sizes == [12], sizes
    sizes.clear()
    np.argsort(cases[5])[::-1][:12]  # the pre-fix spelling, for the control
    assert sizes == [20_000], sizes
    # and the census ranks by it
    import inspect

    assert "top = top_descending(e, 12)" in inspect.getsource(head.FOBackend.seed_census)


def test_a_seeded_solve_PRESCRIBES_ZERO_where_its_START_is_zero_at_a_Dirichlet_node() -> None:
    """Check that a seeded solve prescribes zero where its start holds zero at a Dirichlet node.

    MALI hands Albany one array as the guess and the Dirichlet values (`uReconstructX/Y`,
    `mpas_li_velocity_external.F:621-622`), and each solve's root overwrites it, zeroed off the FE
    mesh (`Interface_velocity_solver.cpp:1000-1002`) — so at a Dirichlet cell the array holds the
    file's value (in the mesh, held exactly) or zero (it has left). `FOBackend. held_dirichlet`
    prescribes zero where the start holds an exact zero at a Dirichlet node and the file's value
    elsewhere, on the components the deck constrains: a cell-space seed through `fo_file_velocity`'s
    override (a padded node keeps its zero), a node-space root as it is. A start that is a guess and
    no more (a scaled or perturbed root) prescribes the file's values. The cold seed
    (`initial_seed`) carries the file's values at the Dirichlet slots on the constrained components
    and zero elsewhere, so the first solve prescribes the file's, to the bit. The control is the
    parent's rule, the file's values everywhere, which differs at the returned cell.
    """
    from jaxmali.solver.fo.assembly import fo_file_velocity

    p = _seeded_columns()
    file_dv = fo_file_velocity(p.be.static, p.fg)[p.diri]
    ff = {"thickness": np.ones(p.node_cell.size), "dirichlet_values": file_dv}
    at2 = p.node_cell[p.diri] == 2

    # The cold SEED: the file's values at the Dirichlet slots, zero elsewhere, and the first solve
    # prescribes the file's values from it, to the bit
    (cold,) = FOBackend.initial_seed(p.be)
    slots = p.diri_mask != 0
    assert np.array_equal(cold[slots], np.stack([p.urx, p.ury], axis=-1)[slots])
    assert not np.any(cold[~slots])
    assert np.array_equal(p.held(p.be, ff, p.fg, cold)["dirichlet_values"], file_dv)
    # A root whose cells all stayed in the mesh, and a padded column the start must not drive
    seed = np.stack([p.urx, p.ury], axis=-1)
    seed[4] = 7.0
    same = p.held(p.be, ff, p.fg, seed)
    assert np.array_equal(same["dirichlet_values"], file_dv)
    assert not np.any(same["dirichlet_values"][p.node_cell[p.diri] == 4])
    # Cell 2 left the FE mesh at the previous solve (MALI's zero-fill) and is back: zero there
    gone = seed.copy()
    gone[2] = 0.0
    dv = p.held(p.be, ff, p.fg, gone)["dirichlet_values"]
    assert not np.any(dv[at2]) and np.array_equal(dv[~at2], file_dv[~at2])
    assert np.abs(file_dv[at2]).max() > 1.0  # the control: the parent's rule holds the file's there
    # A guess and no more: a scaled start and a random node-space root prescribe the file's values;
    # a node-space root's zeros prescribe zero
    assert np.array_equal(p.held(p.be, ff, p.fg, -25.0 * seed)["dirichlet_values"], file_dv)
    root = p.rng.standard_normal((p.node_cell.size, 2)) + 3.0
    assert np.array_equal(p.held(p.be, ff, p.fg, root)["dirichlet_values"], file_dv)
    root[p.node_cell == 2] = 0.0
    assert np.array_equal(p.held(p.be, ff, p.fg, root)["dirichlet_values"], dv)
    assert p.held(p.be, ff, p.fg, None) is ff and p.held(p.be, ff, p.fg, np.zeros((2, 2))) is ff
    assert p.held(p.be, {"thickness": ff["thickness"]}, p.fg, seed).keys() == {"thickness"}
    # A deck constraining U1 only (MISMIP's walls): U0 is the file's whatever the start holds, and
    # the cold seed carries U1 alone
    be1 = p.backend((1,))
    dv1 = p.held(be1, ff, p.fg, gone)["dirichlet_values"]
    assert np.array_equal(dv1[:, 0], file_dv[:, 0]) and not np.any(dv1[at2, 1])
    (cold1,) = FOBackend.initial_seed(be1)
    assert not np.any(cold1[..., 0]) and np.array_equal(cold1[slots, 1], p.ury[slots])


def _seeded_columns() -> types.SimpleNamespace:
    """Lay out four columns of three levels on five cells, three of them Dirichlet cells.

    Returns:
        The generator, the file's velocity components and Dirichlet mask, a backend builder by the
        constrained components, the nodes' cells, the Dirichlet nodes, the grid, the backend that
        constrains both components and the held-Dirichlet rule.
    """
    n_cells, n_if = 5, 3
    rng = np.random.default_rng(3)
    urx = rng.standard_normal((n_cells, n_if)) * 100.0
    ury = rng.standard_normal((n_cells, n_if)) * 100.0
    diri_mask = np.zeros((n_cells, n_if), dtype=np.int32)
    diri_mask[[1, 2, 4]] = 1

    def backend(comps: tuple[int, ...]) -> SimpleNamespace:
        return SimpleNamespace(
            static=SimpleNamespace(
                h_file=np.zeros(n_cells),
                n_if=n_if,
                urx=urx,
                ury=ury,
                diri_mask=diri_mask,
                params={"dirichlet_comps": comps},
                file_level=lambda nl: (n_if - 1) - nl,
            )
        )

    cells = np.array([0, 1, 2, 4])  # cell 3 is in no column
    node_cell = np.repeat(cells, n_if)
    node_level = np.tile(np.arange(n_if), cells.size)
    node_real = node_cell != 4  # cell 4's column is padded
    diri = np.flatnonzero(np.isin(node_cell, [1, 2, 4]))
    fg = SimpleNamespace(
        node_cell=node_cell, node_level=node_level, node_real=node_real, dirichlet_nodes=diri
    )
    be = backend((0, 1))
    held = FOBackend.held_dirichlet
    return types.SimpleNamespace(
        rng=rng,
        urx=urx,
        ury=ury,
        diri_mask=diri_mask,
        backend=backend,
        node_cell=node_cell,
        diri=diri,
        fg=fg,
        be=be,
        held=held,
    )


def test_the_betaSolve_export_evaluates_EVERY_basal_node_so_its_shapes_do_not_move_with_the_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that the `betaSolve` export evaluates every basal node, so its shapes stay fixed.

    `FOBackend.beta_solve_cells` is eager JAX, and an eager op compiles one executable per input
    shape, which the process keeps. Gathered at the real basal nodes, whose count moves with the
    state under a fixed capacity, every solve would compile ~20 executables (most of a run's
    persistent-cache entries, and rank-0 memory for each new shape). The export evaluates every
    basal node of the grid, whose set the capacity fixes, and reads the real ones. Literal inputs:
    two states of one 4-column, 3-level grid, 3 and 2 real columns. The export equals the per-state
    evaluation bit for bit, and the node set the evaluation sees is the same on both states. Nc: the
    gathered spelling (`basal & node_real`) sees 3 and 2 nodes.

    Args:
        monkeypatch: Pytest's patcher, which records the node sets the evaluation sees.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly

    p = _basal_columns()

    def recording(
        u_: jax.Array, grid_: SimpleNamespace, ff_: dict, nodes: np.ndarray, **kw: object
    ) -> tuple:
        p.seen.append(np.asarray(nodes).size)
        return p.real_fn(u_, grid_, ff_, nodes, **kw)

    monkeypatch.setattr(assembly, "fo_basal_beta_nodes", recording)
    me = SimpleNamespace(static=SimpleNamespace(h_file=np.zeros(6)))
    for real_cols in ([0, 1, 3], [1, 3]):
        node_real = np.isin(np.arange(p.n) // 3, real_cols)
        fg = SimpleNamespace(node_level=p.level, node_real=node_real, node_cell=p.cell)
        got = FOBackend.beta_solve_cells(
            cast("FOBackend", me), p.u, p.grid, p.ff, cast("FemGrid", fg)
        )
        b = np.flatnonzero((p.level == 0) & node_real)  # the per-state evaluation (pre-fix)
        beta, _usq, h_b, b_b = p.real_fn(p.u, p.grid, p.ff, b)
        beta = jnp.where(p.grid.rho_ice * h_b > -p.grid.rho_ocean * b_b, beta, 0.0)
        want = np.zeros(6)
        want[p.cell[b]] = np.asarray(beta) * assembly.ALBANY_STRESS_UNIT_PA
        assert np.array_equal(got, want), f"real columns {real_cols}: {got} against {want}"
        assert np.count_nonzero(got) >= 1, "the fixture zeroed every cell: it compares nothing"
    assert p.seen == [4, 4], (
        f"the evaluation saw node sets of sizes {p.seen}: they move with the state"
    )


def _basal_columns() -> types.SimpleNamespace:
    """Lay out four columns of three levels with their basal fields and a velocity.

    Returns:
        The nodes' levels and cells, the node count, the grid's parameters, the fields, the
        velocity, the list the recording evaluation appends to and the evaluation it wraps.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly

    level = np.tile(np.arange(3), 4)  # 4 columns of 3 levels, column-major node order
    cell = np.repeat(np.array([5, 1, 3, 0]), 3)
    rng = np.random.default_rng(7)
    n = level.size
    grid = SimpleNamespace(
        n_eff_type="constant",
        zero_n_floating_nodes=True,
        rho_ice=910.0,
        rho_ocean=1028.0,
        basal_power=0.2,
        u_norm_reg=1e-4,
        node_constraint=None,
        dirichlet_comps=(),
        dirichlet_nodes=np.zeros(0, dtype=np.int64),
        use_glp=True,
        zero_beta_floating=None,
    )
    ff = {
        "thickness": jnp.asarray([900.0, 0, 0, 30.0, 0, 0, 1500.0, 0, 0, 2000.0, 0, 0]),
        "bed": jnp.asarray([-200.0, 0, 0, -900.0, 0, 0, 100.0, 0, 0, -300.0, 0, 0]),
        "mu": jnp.asarray(rng.uniform(1e3, 1e5, n)),
    }
    u = jnp.asarray(rng.normal(size=(n, 2)) * 300.0)
    seen: list[Any] = []
    real_fn = assembly.fo_basal_beta_nodes
    return types.SimpleNamespace(
        level=level, cell=cell, n=n, grid=grid, ff=ff, u=u, seen=seen, real_fn=real_fn
    )


def test_the_thermal_nodes_HOST_call_is_split_into_ITS_OWN_solves_entry_by_both_closures() -> None:
    """Check that the thermal node's host call is split into its own solve's entry by both closures.

    The node's forward host call runs solve -> heating -> layer interpolation; with only the
    solve ticked, rank 0's heating would sit in the window's unsplit scan remainder. `host_ticks`
    writes the split into the solve's own `solve_log` entry, and only when that solve appended one
    (the negative control: a call whose solve appended nothing writes nowhere, so a store hit or a
    raised solve cannot stamp a previous solve's entry). Both forward closures (the default node's
    `host`, the primitive node's `host_solve`) call it after their outputs are built.
    """
    import ast
    import inspect

    from jaxmali.solver.fo import head

    be = SimpleNamespace(solve_log=[{"newton": 3, "timings": {"total": [9.0, 1]}}])
    head.host_ticks(cast("FOBackend", be), 0, 10.0, 12.5, 13.0, 13.25)
    got = be.solve_log[-1]["timings"]
    assert set(got) == {
        "total",
        "host_fields_and_solve",
        "host_heating",
        "host_u_layers",
        "host_outputs",
    }
    assert got["total"] == [9.0, 1], "the SNES total moved"
    assert [got[k] for k in ("host_fields_and_solve", "host_heating", "host_u_layers")] == [
        [2.5, 1],
        [0.5, 1],
        [0.25, 1],
    ]
    assert got["host_outputs"][0] >= 0.0 and got["host_outputs"][1] == 1
    # The BANK: the forward run's record keeps a fixed list of an entry's keys, and the split rides
    # `timings`
    import re
    from pathlib import Path

    drv = (
        (Path(__file__).resolve().parents[2] / "examples" / "run_case.py").read_text()
        + "\n"
        + (
            Path(__file__).resolve().parents[2] / "src" / "jaxmali" / "inversion" / "run.py"
        ).read_text()
        + "\n"
        + (
            Path(__file__).resolve().parents[2] / "src" / "jaxmali" / "runtime" / "run.py"
        ).read_text()
    )
    banked = drv[drv.index('"solve_ledger": json.dumps(') :][:2000]
    assert re.search(r'^\s+"timings",$', banked, re.M), "the forward arm no longer banks `timings`"
    before = {k: (dict(v) if isinstance(v, dict) else v) for k, v in be.solve_log[-1].items()}
    head.host_ticks(
        cast("FOBackend", be), 1, 20.0, 21.0, 22.0, 23.0
    )  # this call's solve appended nothing
    assert be.solve_log[-1] == before, "a solve that appended no entry stamped the previous one"
    head.host_ticks(
        cast("FOBackend", SimpleNamespace()), 0, 0.0, 0.0, 0.0, 0.0
    )  # a backend with no log: no-op

    tree = ast.parse(inspect.getsource(head))
    ticked = {
        fn.name
        for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        and fn.name in ("host", "host_solve")
        and any(
            isinstance(c, ast.Call) and getattr(c.func, "id", None) == "host_ticks"
            for c in ast.walk(fn)
        )
        and any(
            isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "heating"
            for c in ast.walk(fn)
        )
    }
    assert ticked == {"host", "host_solve"}, f"forward host closures that tick: {sorted(ticked)}"


def test_the_HEATINGs_betaSolve_export_is_TICKED_APART_and_only_when_a_writer_asked() -> None:
    """Check that the heating's `betaSolve` export is ticked apart, and only when a writer asked.

    Solve 2 is the first call to run the writer's `betaSolve` export
    (`FOBackend.beta_solve_cells`, registered at the writer's set-up after the startup solve), and
    a heating ticked whole leaves the export's share unreadable. `heating` now times the export into
    `beta_export_s` and `host_ticks` writes it as `host_beta_export`, beside (and inside)
    `host_heating`. The negative control: with no export (`beta_export_s` None, no writer
    registered one) no key is written, so a record without it says the export did not run.
    """
    import ast
    import inspect

    from jaxmali.solver.fo import head

    be = SimpleNamespace(solve_log=[{"timings": {}}], beta_export_s=0.125)
    head.host_ticks(cast("FOBackend", be), 0, 10.0, 12.5, 13.0, 13.25)
    got = be.solve_log[-1]["timings"]
    assert got["host_beta_export"] == [0.125, 1] and got["host_heating"] == [0.5, 1]
    be = SimpleNamespace(solve_log=[{"timings": {}}], beta_export_s=None)
    head.host_ticks(cast("FOBackend", be), 0, 10.0, 12.5, 13.0, 13.25)
    assert "host_beta_export" not in be.solve_log[-1]["timings"]
    # the timer brackets the export, and `heating` clears it on every call
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(head.FOBackend.heating)))
    sets = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "attr", None) == "beta_export_s" for t in n.targets)
    ]
    assert len(sets) == 2, "heating must clear the export's seconds and set them after it"
    assert isinstance(sets[0].value, ast.Constant) and sets[0].value.value is None


def test_the_HEATING_exports_PORTIONS_are_TICKED_with_JAXs_compile_events() -> None:
    """Check that the heating export's portions are ticked: send, walk, gather, verdict, compiles.

    Outside the `betaSolve` export, solve 2's heating carries the dissipation export at an
    unrebound state, which takes the unheld branch on every rank. `heating` copies the context's
    `thermal_timings` and JAX's compile meter on each side of the export, `heating_split` takes the
    differences, and `host_ticks` writes them as `host_heating_<name>`. The negative controls: a
    backend with no split writes no key, and a split read across no change reads zero on every
    portion.
    """
    import ast
    import inspect
    import textwrap

    from jaxmali.runtime import compile_meter
    from jaxmali.solver.fo import head

    ctx = SimpleNamespace(
        thermal_timings={"primal_send": 0.5, "primal_kernel": 2.0, "primal_gather": 1.0},
        diss_held=False,
    )
    th0 = {"primal_send": 0.25, "primal_kernel": 1.5, "primal_gather": 0.0}
    cm0 = {k: (v[0] - 0.75, v[1] - 3) for k, v in compile_meter().items()}
    split = head.heating_split(cast("FOSolveContext | None", ctx), th0, cm0)
    assert (
        split["send"] == [0.25, 1] and split["kernel"] == [0.5, 1] and split["gather"] == [1.0, 1]
    )
    assert split["held"] == [0.0, 1]
    assert {k for k in split if k.startswith("jax_")} == {f"jax_{k}" for k in compile_meter()}
    assert all(
        abs(split[f"jax_{k}"][0] - 0.75) < 1e-12 and split[f"jax_{k}"][1] == 3
        for k in compile_meter()
    )
    be = SimpleNamespace(solve_log=[{"timings": {}}], beta_export_s=None, heating_split=split)
    head.host_ticks(cast("FOBackend", be), 0, 10.0, 12.5, 13.0, 13.25)
    got = be.solve_log[-1]["timings"]
    assert got["host_heating_gather"] == [1.0, 1] and got["host_heating_held"] == [0.0, 1]
    # Nc 1: no split, no key; nc 2: no change, zero on every portion
    be = SimpleNamespace(solve_log=[{"timings": {}}], beta_export_s=None)
    head.host_ticks(cast("FOBackend", be), 0, 10.0, 12.5, 13.0, 13.25)
    assert not any(k.startswith("host_heating_") for k in be.solve_log[-1]["timings"])
    same = head.heating_split(
        cast("FOSolveContext | None", SimpleNamespace(thermal_timings=dict(th0), diss_held=True)),
        th0,
        {k: tuple(v) for k, v in compile_meter().items()},
    )
    assert all(v[0] == 0.0 for k, v in same.items() if k != "held") and same["held"] == [1.0, 1]
    # the copies bracket the export inside `heating`, and the split is taken after it
    tree = ast.parse(textwrap.dedent(inspect.getsource(head.FOBackend.heating)))
    lines = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                nm = getattr(t, "id", None) or getattr(t, "attr", None)
                if nm in ("_th0", "_cm0", "heating_split"):
                    lines[nm] = n.lineno
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "heating_from_nodes":
            lines["call"] = n.lineno
    assert (
        lines["_th0"] < lines["call"] and lines["_cm0"] < lines["call"] < lines["heating_split"]
    ), lines


def test_the_COMPILE_METER_counts_JAXs_own_executable_and_trace_events() -> None:
    """Check that the compile meter counts JAX's own executable and trace events.

    `runtime.compile_meter` sums JAX's compile events in the process, installed once as a
    listener on JAX's monitoring. A fresh jitted function at a fresh shape is one trace and one
    executable request, a hit or a miss. The negative control: a second call at the same shape is
    served from the in-process cache and moves no count. Installed in every process that compiles,
    by `configure_compilation_cache`.
    """
    import inspect

    import jax
    import jax.numpy as jnp

    from jaxmali import runtime

    m = runtime.compile_meter()
    assert runtime.compile_meter() is m and set(m) == {"executable", "cache_read", "trace", "lower"}
    f = jax.jit(lambda x: jnp.sin(x) * 3.0 + 1.0)
    x = jnp.arange(7.0 + (id(f) % 5)).block_until_ready()  # its own executable, before the copy
    before = {k: tuple(v) for k, v in m.items()}
    f(x).block_until_ready()
    after = {k: tuple(v) for k, v in m.items()}
    assert after["executable"][1] == before["executable"][1] + 1, (before, after)
    assert after["trace"][1] >= before["trace"][1] + 1, (before, after)
    assert after["executable"][0] > before["executable"][0]
    f(x).block_until_ready()
    assert {k: tuple(v) for k, v in m.items()} == after, "a cached call moved the meter"
    assert "compile_meter()" in inspect.getsource(runtime.configure_compilation_cache)


def test_a_WORKERs_EXPORTS_are_LOGGED_per_call_with_their_verdict_and_compile_share() -> None:
    """Check that a worker's exports are logged per call with their verdict and compile share.

    The worker's half: the served `dissipation` command appends each call's seconds, its verdict
    (`held`: the installed state on both counts and no cover payload) and its share of the worker's
    compile meter to `dissipation_calls`, in call order, beside the counts the ledger already keeps.
    And every command inside which the meter moved goes to `cmd_jax` (its index, name, seconds and
    meter share), so a rank-0 wait in a broadcast for its workers has a worker record that splits
    it. Wiring, read from the source: the served world runs in the petsc tier.
    """
    import inspect

    from jaxmali.solver.fo import solve

    src = inspect.getsource(solve)
    i = src.index('elif cmd == "dissipation":')
    j = src.index('elif cmd == "derivative_fill":', i)

    def squeeze(s: str) -> str:  # whitespace-free, so a reformat cannot move a match
        return "".join(s.split())

    body = squeeze(src[i:j])

    def at(s: str, text: str = body) -> int:
        return text.index(squeeze(s))

    at("_dm0 = {k: tuple(v) for k, v in compile_meter().items()}")
    assert at("_dt0 = time.perf_counter()") < at("ctx.dissipation_elements(")
    assert at('led["dissipations"] += 1') < at('led.setdefault("dissipation_calls", []).append(')
    at('"held": bool(meta["same_grid"] and meta["same_fields"] and not meta.get("cover"))')
    # every command: the copy at its start (after its wait is booked), the record at its end
    loop = squeeze(inspect.getsource(solve.serve_fo_workers))
    assert at("led.update(wait_s=0.0, cmd_s={}, book_s=0.0, cmd_jax=[])", loop) < at(
        "cmd, meta, arrays = recv_command()", loop
    )
    assert at('led["wait_s"] += _t_cmd - _t_wait', loop) < at("_jm0 = {k: tuple(v)", loop)
    assert at("_c[1] += 1", loop) < at("if any(_jm1[k][1] != _jm0[k][1] for k in _jm1):", loop)
    assert at('led["cmd_jax"].append(', loop) < at('led["memory"].append(_row)', loop)


def test_the_DRIVERs_rest_of_a_solve_is_TICKED_so_its_phases_split_driver_s() -> None:
    """Check that the driver's rest of a solve is ticked, so its phases split `driver_s`.

    A warm solve's `driver_s` (the call less the SNES) has parts outside every `phase_s` leaf:
    the state's digests and the store's lookup, the structure keys (`conn`'s digest, every solve),
    the seed's maps in and out, and the SNES call outside its own total. Each gets its leaf.
    `state_key` is written after `construct`, which resets `phase_s`; `structure_keys` only where
    no `pattern` tick follows, since on a rebuild a banked run reads the keys inside `pattern`.
    Wiring, read from the source.
    """
    import ast
    import inspect

    from jaxmali.solver.fo import head

    tree = ast.parse(inspect.getsource(head))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FOBackend")
    meth = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    def written(fn: ast.FunctionDef) -> dict:
        out = []
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if (
                        isinstance(t, ast.Subscript)
                        and isinstance(t.value, ast.Attribute)
                        and t.value.attr == "phase_s"
                        and isinstance(t.slice, ast.Constant)
                    ):
                        out.append((t.slice.value, n.lineno))
        return dict(out)

    solve, construct = written(meth["solve"]), written(meth["construct"])
    assert {"state_key", "seed_in", "snes_call", "seed_out"} <= set(solve), sorted(solve)
    assert "structure_keys" in construct, sorted(construct)
    # state_key is entered after `construct` (which resets the ledger) returns
    calls = [
        n.lineno
        for n in ast.walk(meth["solve"])
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "construct"
    ]
    assert min(calls) < solve["state_key"], "state_key is written before `construct` resets it"
    # and structure_keys is guarded on no `pattern` tick
    src = inspect.getsource(head.FOBackend.construct)
    assert 'if "pattern" not in self.phase_s:\n            self.phase_s["structure_keys"]' in src
