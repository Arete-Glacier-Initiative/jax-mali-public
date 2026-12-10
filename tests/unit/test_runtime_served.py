"""Rank 0 drives over the PETSc world: the control-flow rows, fast tier.

The served FO world (`runtime/petsc.py`) has three invariants a solve cannot test and a control-flow
row can: rank 0 releases the workers exactly once; the
payload round-trips an `FOGrid` and the state dicts bitwise; and the worker's wait is the
non-spinning idiom (`MPI_Irecv` + `MPI_Test` + sleep), because this build's blocking receive spins
at 100 % of a core. Driven with a fake transport so it needs no MPI; the real np=2 row is
`tests/petsc/test_fo_served.py`.
"""

import ast
import os
import pathlib
from typing import TYPE_CHECKING, NoReturn, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Any

    import jax

    from jaxmali.solver.fo.solve import FOSolveContext

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _FakeComm:
    def __init__(self, rank: int, size: int) -> None:
        self._r, self._s = rank, size

    def getRank(self) -> int:
        return self._r

    def getSize(self) -> int:
        return self._s


class _FakeTransport:
    sent: list = []

    def __init__(self, rank: int, size: int) -> None:
        self.rank, self.size = rank, size

    @staticmethod
    def send_command(cmd: str, meta: dict, arrays: dict) -> None:
        _FakeTransport.sent.append(cmd)


def _fake_world(monkeypatch: pytest.MonkeyPatch, rank: int, size: int) -> "ModuleType":
    from jaxmali.runtime import petsc as P

    monkeypatch.setattr(P, "communicator", lambda: _FakeComm(rank, size))
    monkeypatch.setattr(P, "served_transport", lambda: _FakeTransport(rank, size))
    monkeypatch.setattr(P, "served", False)
    monkeypatch.setattr(P, "transport", None)
    _FakeTransport.sent = []
    return P


def test_rank0_drives_releases_the_workers_EXACTLY_ONCE_and_a_worker_never_drives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 releases the workers exactly once, and a worker never drives.

    The driver returning, raising and releasing by itself each send one ``exit``; a worker rank runs
    the worker and leaves the world after; at np=1 no world is entered.

    Args:
        monkeypatch: Puts the fake world in place.
    """
    P = _fake_world(monkeypatch, 0, 2)
    # the driver returns: one `exit`, flags cleared
    out = P.rank0_drives(lambda: pytest.fail("the worker ran on rank 0"), lambda: "driven")
    assert out == "driven" and _FakeTransport.sent == ["exit"]
    assert not P.in_served_world() and not P.driving() and not P.serving()
    # the driver raises: still exactly one `exit`, and the exception propagates
    P = _fake_world(monkeypatch, 0, 2)

    def _boom() -> NoReturn:
        raise RuntimeError("driver failed mid-run")

    with pytest.raises(RuntimeError, match="driver failed"):
        P.rank0_drives(lambda: None, _boom)
    assert _FakeTransport.sent == ["exit"]
    # the driver released by itself: the finally's release is a no-op (idempotent)
    P = _fake_world(monkeypatch, 0, 2)

    def _self_release() -> int:
        P.release_workers()
        return 1

    assert P.rank0_drives(lambda: None, _self_release) == 1
    assert _FakeTransport.sent == ["exit"]
    # a worker rank runs the worker, never the driver, and leaves the world after
    P = _fake_world(monkeypatch, 1, 2)
    seen = []

    def _worker() -> str:
        seen.append((P.driving(), P.serving()))
        return "served"

    assert P.rank0_drives(_worker, lambda: pytest.fail("the driver ran on a worker")) == "served"
    assert seen == [(False, True)] and _FakeTransport.sent == []
    assert not P.in_served_world()
    # np=1: no world is entered at all — the hard limit every np=1 gate relies on
    P = _fake_world(monkeypatch, 0, 1)
    assert P.rank0_drives(lambda: pytest.fail("worker at np=1"), lambda: "serial") == "serial"
    assert not P.in_served_world() and _FakeTransport.sent == []


def test_send_command_refuses_off_the_driving_rank_and_recv_off_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command is refused off the driving rank, and a receive off a served worker.

    Args:
        monkeypatch: Puts the fake world in place.
    """
    P = _fake_world(monkeypatch, 0, 1)
    with pytest.raises(RuntimeError, match="not driving"):
        P.send_command("solve", {}, {})
    with pytest.raises(RuntimeError, match="not a served worker"):
        P.recv_command()


def test_the_grid_and_state_payloads_round_trip_BITWISE_with_dtypes_preserved() -> None:
    """The grid and state payloads round-trip bitwise, their dtypes kept.

    A rebind payload replaces a held grid's non-structural fields, and a state dict's None travels
    as None.
    """
    pytest.importorskip("petsc4py")
    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.solve import (
        fields_from_payload,
        fields_payload,
        grid_from_payload,
        grid_payload,
    )

    rng = np.random.default_rng(7)
    grid = FOGrid(
        coords=rng.standard_normal((12, 3)),
        conn=rng.integers(0, 12, (5, 6)).astype(np.int64),
        node_gid0=np.arange(12, dtype=np.int64),
        basal_elems=np.array([0, 2], dtype=np.int64),
        lateral_elems=np.array([1], dtype=np.int64),
        lateral_sides=np.array([2], dtype=np.int64),
        dirichlet_nodes=np.zeros(0, dtype=np.int64),
        dirichlet_comps=(0, 1),
        basal_power=1.0,
        u_norm_reg=1e-5,
        rho_ice=910.0,
        rho_ocean=1028.0,
        n_glen=3.0,
        a_si=1e-16,
        homotopy=0.0,
        use_glp=True,
        node_level=np.zeros(12, dtype=np.int64),
        node_column=np.arange(12, dtype=np.int64),
        node_real=np.ones(12, dtype=bool),
        elem_weight=np.ones(5),
        node_constraint=None,
    )
    meta, arrays = grid_payload(grid)
    assert all(isinstance(v, np.ndarray) for v in arrays.values())
    assert "node_constraint" in meta and meta["node_constraint"] is None
    back = grid_from_payload(meta, {k: v.copy() for k, v in arrays.items()})
    import dataclasses

    for f in dataclasses.fields(grid):
        a, b = getattr(grid, f.name), getattr(back, f.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), f.name
        else:
            assert a == b, f.name
    # a rebind payload replaces the non-structural fields of a held grid
    moved = grid_from_payload({}, {"grid.elem_weight": np.zeros(5)}, base=back)
    assert (
        np.array_equal(cast("np.ndarray", moved.elem_weight), np.zeros(5))
        and moved.conn is back.conn
    )
    # the state dicts, None included
    keys, flat = fields_payload("f", {"a": np.arange(3.0), "b": None})
    assert keys == ["a", "b"] and flat["f.b"] is None
    d = fields_from_payload("f", keys, flat)
    assert (
        np.array_equal(cast("dict[Any, Any]", d)["a"], np.arange(3.0))
        and cast("dict[Any, Any]", d)["b"] is None
    )
    assert fields_payload("w", None) == (None, {}) and fields_from_payload("w", None, {}) is None


def test_a_VERDICT_FAILED_heating_u_pullback_ships_the_DIRICHLET_values_alone_under_dirichlet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verdict-failed heating pullback ships the Dirichlet values alone under ``dirichlet``.

    The payload: when the driving rank's verdict fails (a per-state serve clears the install's
    identity), `fo_heating_u_payload = dirichlet` sends the worker the Dirichlet values beside
    `u_nodes`, `diss_bar` and `coords` and nothing of the grid or the nodal fields: at 4 km the grid
    and fields are ≈ 0.42 GB a worker, a surge that wide worlds cannot hold. The control, the same
    call under `whole`: the grid and the fields travel. The worker's half (it passes its own grid
    and the received values to the same kernel) is the np 2 row's, `test_fo_served.py`.

    Args:
        monkeypatch: Makes this rank the driving one, and sets the payload option.
    """
    pytest.importorskip("petsc4py")
    import types

    from jaxmali.runtime import petsc as P
    from jaxmali.solver.fo import solve as S
    from jaxmali.solver.fo.assembly import FOGrid

    grid = FOGrid(
        coords=np.zeros((12, 3)),
        conn=np.zeros((5, 6), dtype=np.int64),
        node_gid0=np.arange(12, dtype=np.int64),
        basal_elems=np.array([0, 2], dtype=np.int64),
        lateral_elems=np.array([1], dtype=np.int64),
        lateral_sides=np.array([2], dtype=np.int64),
        dirichlet_nodes=np.array([0, 3], dtype=np.int64),
        dirichlet_comps=(0, 1),
        basal_power=1.0,
        u_norm_reg=1e-5,
        rho_ice=910.0,
        rho_ocean=1028.0,
        n_glen=3.0,
        a_si=1e-16,
        homotopy=0.0,
        use_glp=True,
        elem_weight=np.ones(5),
    )
    dv = np.array([[1.5, -2.0], [0.25, 0.0]])
    fields = {"beta": np.arange(12.0), "temperature_el": np.ones(5), "dirichlet_values": dv}
    monkeypatch.setattr(P, "driving", lambda: True)

    def sent_under(value: str) -> tuple[dict, dict]:
        monkeypatch.setenv("JAXMALI_FO_HEATING_U_PAYLOAD", value)
        got = []
        ctx = types.SimpleNamespace(
            grid_installed=lambda g: False,
            fields_installed=lambda f: False,
            served_send=lambda cmd, meta, arrays, **kw: got.append((cmd, meta, arrays)),
            geom=None,
            elem_state=None,
        )
        # the send precedes the state check, which a bare context fails: the command is
        # composed and handed over exactly as on a real driving rank
        with pytest.raises(RuntimeError, match="no retained linearization state"):
            S.FOSolveContext.dissipation_u_pullback(
                cast("FOSolveContext", ctx), np.zeros((12, 2)), np.zeros(5), grid, fields
            )
        assert len(got) == 1 and got[0][0] == "dissipation_u_vjp", got
        return got[0][1], got[0][2]

    meta, arrays = sent_under("dirichlet")
    assert meta["same_grid"] is False and meta.get("dirichlet_only") is True, meta
    assert set(arrays) == {"u_nodes", "diss_bar", "coords", "f.dirichlet_values"}, sorted(arrays)
    assert np.array_equal(arrays["f.dirichlet_values"], dv)
    assert "grid" not in meta and "fields" not in meta, meta
    # the control: `whole` sends the grid and the fields — the clause above can fail
    meta_w, arrays_w = sent_under("whole")
    assert "dirichlet_only" not in meta_w and "grid" in meta_w and "fields" in meta_w, meta_w
    assert {"grid.coords", "grid.conn", "f.beta", "f.temperature_el"} <= set(arrays_w), sorted(
        arrays_w
    )
    assert np.array_equal(arrays_w["f.dirichlet_values"], arrays["f.dirichlet_values"])


def test_a_VERDICT_FAILED_forward_heating_export_ships_COVER_rows_under_cover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verdict-failed forward heating export ships cover rows under ``cover``.

    The payload: when the driving rank's verdict fails (a state whose structure keys match the
    binding is not rebound, so the context holds another state's grid object),
    `fo_heating_payload = cover` sends the grid's per-state arrays as each worker's cover rows
    (`coords`, the constraint weight) and incident elements (the element weight), the fields
    likewise, and nothing of the structure: at 4 km the whole grid and fields with the walk on them
    are ≈ 0.55 GB a worker, which a wide world cannot hold at a trial walk. Control 1, the same call
    under `whole`: the connectivity and every field travel whole. Control 2, a grid of another
    structure under `cover`: whole, since a worker's local grid cannot walk it. The worker's half
    (its local grid at the carried arrays, the same walk) is the np 2 row's, `test_fo_served.py`.

    Args:
        monkeypatch: Makes this rank the driving one, and sets the payload option.
    """
    pytest.importorskip("petsc4py")
    import types

    from jaxmali.runtime import petsc as P
    from jaxmali.solver.fo import solve as S
    from jaxmali.solver.fo.assembly import FOGrid

    grid = FOGrid(
        coords=np.arange(36.0).reshape(12, 3),
        conn=np.zeros((5, 6), dtype=np.int64),
        node_gid0=np.arange(12, dtype=np.int64),
        basal_elems=np.array([0, 2], dtype=np.int64),
        lateral_elems=np.array([1], dtype=np.int64),
        lateral_sides=np.array([2], dtype=np.int64),
        dirichlet_nodes=np.array([0, 3], dtype=np.int64),
        dirichlet_comps=(0, 1),
        basal_power=1.0,
        u_norm_reg=1e-5,
        rho_ice=910.0,
        rho_ocean=1028.0,
        n_glen=3.0,
        a_si=1e-16,
        homotopy=0.0,
        use_glp=True,
        elem_weight=np.ones(5),
        node_constraint=np.zeros(12),
    )
    dv = np.array([[1.5, -2.0], [0.25, 0.0]])
    fields = {"beta": np.arange(12.0), "temperature_el": np.ones(5), "dirichlet_values": dv}
    monkeypatch.setattr(P, "driving", lambda: True)

    def sent_under(value: str, same_structure: bool = True) -> tuple[dict, dict, dict]:
        monkeypatch.setenv("JAXMALI_FO_HEATING_PAYLOAD", value)
        got = []
        ctx = types.SimpleNamespace(
            grid_installed=lambda g: False,
            fields_installed=lambda f: False,
            _same_structure=lambda g: same_structure,
            served_send=lambda cmd, meta, arrays, **kw: got.append((cmd, meta, arrays, kw)),
        )
        # the send precedes the walk, which a bare context cannot run: the command is composed
        # and handed over exactly as on a real driving rank
        with pytest.raises(AttributeError, match="owned_elems"):
            S.FOSolveContext.dissipation_elements(
                cast("FOSolveContext", ctx), cast("jax.Array", np.zeros((12, 2))), grid, fields
            )
        assert len(got) == 1 and got[0][0] == "dissipation", got
        return got[0][1:]

    meta, arrays, kw = sent_under("cover")
    assert meta["same_grid"] is False and meta.get("cover") is True, meta
    assert set(arrays) == {
        "u_nodes",
        "coords",
        "grid.coords",
        "grid.node_constraint",
        "grid.elem_weight",
        "f.beta",
        "f.temperature_el",
        "f.dirichlet_values",
    }, sorted(arrays)
    assert not any(k in arrays for k in ("grid.conn", "grid.dirichlet_nodes", "grid.basal_elems"))
    assert {"u_nodes", "grid.coords", "grid.node_constraint", "f.beta"} <= set(kw["rows"]), kw
    assert "f.dirichlet_values" not in kw["rows"] and "f.temperature_el" not in kw["rows"], kw
    assert set(kw["erows"]) == {"grid.elem_weight", "f.temperature_el"}, kw
    assert np.array_equal(arrays["grid.coords"], grid.coords)
    # control 1: `whole` sends the structure and every field whole — the clauses above can fail
    meta_w, arrays_w, kw_w = sent_under("whole")
    assert "cover" not in meta_w and "grid" in meta_w and "fields" in meta_w, meta_w
    assert {"grid.conn", "grid.dirichlet_nodes", "grid.coords", "f.beta"} <= set(arrays_w)
    assert set(kw_w["rows"]) == {"u_nodes", "coords"} and not kw_w["erows"], kw_w
    # control 2: a grid of another structure travels whole under `cover`
    meta_s, arrays_s, _kw = sent_under("cover", same_structure=False)
    assert "cover" not in meta_s and "grid.conn" in arrays_s, meta_s


def test_the_transport_refuses_dtypes_it_cannot_broadcast_bitwise() -> None:
    """The transport refuses a dtype it cannot broadcast bitwise; a None travels in the header."""
    from jaxmali.runtime.petsc import FoMpi

    t = FoMpi.__new__(FoMpi)
    t.rank, t.size = 0, 1
    sent = []
    cast("Any", t).bcast_obj = lambda obj=None: sent.append(obj)
    cast("Any", t).bcast_array = lambda a=None, shape=None, dtype=None: a
    with pytest.raises(TypeError, match="cannot be broadcast bitwise"):
        t.send_command("x", {}, {"o": np.array([object()])})
    t.send_command("x", {}, {"ok": np.arange(3), "none": None})  # a None travels in the header
    assert sent == [("x", {}, [("ok", ((3,), "<i8")), ("none", None)])]


def test_the_worker_wait_is_TEST_AND_SLEEP() -> None:
    """The worker's wait is a posted receive, tested with a sleep between tests.

    This build's ``MPI_Recv`` and `MPI_Bcast` spin at 100 % of a core over a park, so the wake path
    must be the non-spinning idiom (a posted `MPI_Irecv` tested with a sleep between tests), never a
    blocking receive or a bare probe loop, and `bcast_obj`, the command channel every worker loop
    blocks in, must be its caller.
    """
    from jaxmali.runtime.petsc import FoMpi

    src = open(os.path.join(_REPO, "src", "jaxmali", "runtime", "petsc.py")).read()
    tree = ast.parse(src)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    wait = ast.get_source_segment(src, fns["_wait_for_wake"])
    assert (
        "MPI_Irecv" in cast("str", wait)
        and "MPI_Test" in cast("str", wait)
        and "time.sleep(" in cast("str", wait)
    ), wait
    assert "MPI_Recv(" not in cast("str", wait) and "MPI_Probe" not in cast("str", wait), wait
    bcast = ast.get_source_segment(src, fns["bcast_obj"])
    assert "_wait_for_wake()" in cast("str", bcast) and "_wake_workers()" in cast("str", bcast), (
        bcast
    )
    # the interval is priced: milliseconds, one wake per command
    assert 0.0 < FoMpi.WAKE_SLEEP_S <= 0.005, FoMpi.WAKE_SLEEP_S


def test_fo_driver_enters_the_served_world_by_rank0_drives_and_a_worker_builds_no_model() -> None:
    """The FO driver enters the served world through `rank0_drives`, and a worker builds no model.

    The FO driver at np>1 goes through `rank0_drives(serve, body)` (in `runtime.petsc.launch`, which
    the run's `main` hands both): the worker is `serve_fo`, which calls `serve_fo_workers` and
    nothing that builds a model; the driver is `_body`.
    """
    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    tree = ast.parse(src)
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    main_src = ast.get_source_segment(src, fns["main"])
    # `_body`'s argv and environment reads are its caller's: the lambda hands them in after
    # the same two positional arguments
    assert "return launch(" in cast(
        "str", main_src
    ) and "lambda: _body(\n            None,\n            worker_ledger,\n" in cast("str", main_src)
    assert (
        "lambda: serve_fo(\n"
        '            cast("str", _flag("--out-dir", os.path.join(sys.argv[1], "output"))),'
        " worker_ledger\n"
        "        )," in cast("str", main_src)
    )
    psrc = open(os.path.join(_REPO, "src", "jaxmali", "runtime", "petsc.py")).read()
    pfns = {n.name: n for n in ast.walk(ast.parse(psrc)) if isinstance(n, ast.FunctionDef)}
    launch_src = ast.get_source_segment(psrc, pfns["launch"])
    assert 'return int(cast("int | None", rank0_drives(serve, body)) or 0)' in cast(
        "str", launch_src
    ), launch_src
    # the worker program is the served FO backend's, `solver/factory.py`
    fsrc = open(os.path.join(_REPO, "src", "jaxmali", "solver", "factory.py")).read()
    ffns = {n.name: n for n in ast.walk(ast.parse(fsrc)) if isinstance(n, ast.FunctionDef)}
    serve_src = ast.get_source_segment(fsrc, ffns["serve_fo"])
    assert "serve_fo_workers(" in cast("str", serve_src)
    for forbidden in ("_body(", "Model.", "from_case", "model.run", "forward("):
        assert forbidden not in cast("str", serve_src), forbidden
    # **Served is the default**, and the shape is read in one place so the `run config:` line a run
    # carries cannot disagree with the branch that ran. `JAXMALI_FO_REPLICATED=1` opts out and the
    # replicated shape stays gated (this module's np=2 row runs both).
    assert "fo_served()" in cast("str", launch_src), launch_src
    # the reading lives in the runtime layer (`runtime/petsc.py`) and the driver imports it, so
    # `main`'s branch and the `run config:` line ask one function
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)]
    assert any(
        n.module == "jaxmali.runtime.petsc" and "fo_served" in [a.name for a in n.names]
        for n in imports
    )
    src_fn = ast.get_source_segment(psrc, pfns["fo_served"])
    assert 'os.environ.get("JAXMALI_FO_REPLICATED", "0") != "1"' in cast("str", src_fn), src_fn
    assert 'os.environ.get("JAXMALI_FO_SERVED") == "1"' in cast("str", src_fn), src_fn
    # One reading: the run-config writer must ask the same function, never re-derive
    rsrc = open(os.path.join(_REPO, "src", "jaxmali", "runtime", "records.py")).read()
    rfns = {n.name: n for n in ast.walk(ast.parse(rsrc)) if isinstance(n, ast.FunctionDef)}
    cfg = ast.get_source_segment(rsrc, rfns["run_config"])
    assert "fo_served()" in cast("str", cfg), (
        "`run_config` re-derives the shape instead of asking `fo_served`, so an "
        "arm's recorded `fo_shape` can disagree with the branch that ran it"
    )


def test_the_walk_DESCENDS_a_jaxmali_object_and_REFUSES_a_jax_one() -> None:
    """The memory census descends a jaxmali object and refuses a jax one.

    The memory census walks what a rank holds (identity-keyed and dtype-carrying) and its deny-list
    is matched as a root package.

    **A prefix match would swallow the whole model.**
    `str(type(o).__module__).startswith(("jax", "petsc4py", "numpy"))` is true for
    `jaxmali.solver.fo.solve`, so the walk would refuse to descend into every object it exists to
    walk, and a served worker holding hundreds of megabytes would census as **0 arrays**. That reads
    as a correct filter and produces a silent zero: the failure mode an instrument cannot be allowed
    to have, since a census reporting nothing is indistinguishable from a rank holding nothing.

    Three properties, 0 solves: the walk enters a `jaxmali` object; it does not enter a refused root
    package; and it counts a shared array once (the economy hands one pattern to several contexts,
    so per-holder counting invents megabytes that are not there).
    """
    import dataclasses

    import jax.numpy as jnp

    from jaxmali.solver.fo.solve import NO_WALK, walk_arrays

    # The two readings, on the exact string that broke it: as a root package it is
    # not refused; as a prefix it is. The second assertion is the control — if the
    # deny-list ever stopped containing a prefix of `jaxmali`, this row would pass
    # while proving nothing.
    assert "jaxmali.solver.fo.solve".split(".")[0] not in NO_WALK
    assert "jaxmali.solver.fo.solve".startswith(tuple(NO_WALK)), (
        "the prefix reading this row exists to forbid must still be TRUE for a "
        "jaxmali module — otherwise the control proves nothing"
    )

    shared = np.zeros((1000, 3), dtype=np.int32)

    @dataclasses.dataclass
    class _Holder:
        a: np.ndarray
        b: np.ndarray
        n: int

    class _Ctx:
        def __init__(self) -> None:
            self.held = _Holder(shared, np.zeros(500, dtype=np.float64), 3)
            self.also = shared  # the same array, reached by a second path
            self.d = {"k": np.zeros(250, dtype=np.int64)}

    # The test's own classes live in this module, whose root package is `tests`
    # — not refused — so the walk descends them exactly as it descends `jaxmali`.
    rows = walk_arrays(cast("str", _Ctx()), "ctx")
    paths = {r[0] for r in rows}
    assert len(rows) == 3, f"identity dedup failed: {rows}"
    assert sum(1 for r in rows if r[3] == (1000, 3)) == 1, (
        f"the shared array was counted twice: {rows}"
    )
    assert {r[2] for r in rows} == {"int32", "float64", "int64"}, rows
    assert any(p.endswith(".held.a") or p.endswith(".also") for p in paths), paths

    # A refused root: a jax object exposes no attributes worth walking, and its
    # bytes are counted by `jax_live` / ``mallinfo`` instead.
    assert walk_arrays(jnp.zeros(4).aval, "aval") == []


def test_the_row_keys_a_WORKER_finds_depend_on_the_NOTE_SEQUENCE_alone_never_on_its_allocator() -> (
    None
):
    """The row keys a worker finds depend on the note sequence alone, never on its allocator.

    The row a cross-rank memo miss fires. A served worker's linear memo and Jacobian restore key on
    rank 0's digests, which it reads from its row keys (`_sha_bytes` / `u_digest` → `held_key`); a
    worker that finds no entry hashes its own cover bytes, misses where rank 0 hits and enters a
    collective alone, so the world deadlocks. That run completes or hangs, and a run can complete on
    a store that loses notes, so no digest gate can see this. Here two workers receive one command
    sequence (`receive_rows`' shape: 1-3 fresh keyed arrays a command, some kept across commands)
    under different allocator histories, the axis the code treats as fixed: every command must find
    its own notes on both, and the two must find exactly the same. Red on a weak spelling whose
    store loses a same-command note when a recycled id takes a dead entry's place.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    plan = np.random.default_rng(20261030).integers(1, 4, size=3000)

    def worker(noise_seed: int) -> list[tuple[bool, ...]]:
        ctx = FOSolveContext.__new__(FOSolveContext)
        ctx.row_keys = {}
        noise = np.random.default_rng(noise_seed)
        kept, found = [], []
        for c, k in enumerate(plan):
            n = 1000 + int(noise.integers(0, 3))
            arrs = [np.full(n, np.nan) for _ in range(int(k))]
            for j, a in enumerate(arrs):
                ctx.note_row_key(a, FOSolveContext.row_key(np.full(3, float(c * 4 + j))))
            found.append(tuple(ctx.held_key(a) is not None for a in arrs))
            if noise.random() < 0.5:  # a worker keeps some arrays past their command
                kept.append(arrs[-1])
                kept = kept[-int(noise.integers(2, 7)) :]
            tmp = [np.empty(int(noise.integers(1, 50))) for _ in range(int(noise.integers(0, 4)))]
            del arrs, tmp
        return found

    a, b = worker(1), worker(2)
    lost = [c for c, f in enumerate(a) if not all(f)] + [c for c, f in enumerate(b) if not all(f)]
    assert not lost, f"{len(lost)} commands lost a note made in the same command, first {lost[:5]}"
    assert a == b, "two workers on one command sequence found different entries"


def test_a_WORKERs_wall_is_its_WAIT_its_COMMANDS_and_its_BOOKKEEPING_and_NOTHING_unledgered(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A worker's wall is its wait, its commands and its bookkeeping, and nothing unledgered.

    The worker's own wall, split. With the ledger on, a worker banks the seconds it waited in
    `recv_command` (`wait_s`), each command's seconds and count (`cmd_s`) and the loop's bookkeeping
    (`book_s`), and their sum is the loop's whole life: the fake transport sleeps a known time
    before each command, so the wait is measured against a clock the loop does not own (an external
    oracle), and a command the loop never ran cannot appear. With the ledger off the ledger carries
    none of the three (the default path records nothing). Driven with a fake transport, so it needs
    no MPI and no PETSc.

    Args:
        monkeypatch: Puts the fake receive and the served flag in place.
        tmp_path: Where the worker banks its ledger.
    """
    import json
    import time

    from jaxmali.runtime import petsc as P
    from jaxmali.solver.fo.solve import serve_fo_workers

    gap = 0.05
    plan: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("drop_pattern", {}, {}),
        ("drop_pattern", {}, {}),
        ("exit", {"reason": "released"}, {}),
    ]

    def run(role_file: str | None) -> tuple[dict, float]:
        q = list(plan)

        def recv() -> tuple[str, dict, dict]:
            time.sleep(gap)
            return q.pop(0)

        monkeypatch.setattr(P, "serving", lambda: True)
        monkeypatch.setattr(P, "recv_command", recv)
        monkeypatch.delenv(P.EVENT_LOG_ENV, raising=False)
        t0 = time.perf_counter()
        led = serve_fo_workers(role_file=role_file)
        return led, time.perf_counter() - t0

    path = str(tmp_path / "rank1.json")
    led, life = run(path)
    assert set(led["cmd_s"]) == {"drop_pattern"} and led["cmd_s"]["drop_pattern"][1] == 2, led[
        "cmd_s"
    ]
    assert led["wait_s"] >= 0.9 * len(plan) * gap, led["wait_s"]
    split = led["wait_s"] + sum(v[0] for v in led["cmd_s"].values()) + led["book_s"]
    assert split <= life and life - split < 0.25 * gap, (split, life)
    assert "petsc_events" not in led  # unmetered: the worker banks no event report
    banked = json.load(open(path))
    assert banked["cmd_s"] == led["cmd_s"] and banked["wait_s"] == led["wait_s"], banked
    off, _ = run(None)
    for k in ("wait_s", "cmd_s", "book_s", "petsc_events"):
        assert k not in off, k
