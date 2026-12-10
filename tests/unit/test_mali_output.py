"""MALI output readers against the real MALI run output (the mali-smoke-test bundle).

Data-gated like test_mesh_io.py. ``output.nc`` is MALI's own output for the bundle's circular-shelf
case, a fidelity target, so these tests pin the shapes/alignment the fidelity rows consume.
"""

import os
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import xarray as xr

from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map
from jaxmali.solver.mali.output import open_output_state

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.mali.output import StreamManager

pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def output_ds(smoke_bundle_dir: str) -> xr.Dataset:
    """MALI's output state for the smoke bundle.

    Args:
        smoke_bundle_dir: The staged bundle.

    Returns:
        The output state.
    """
    return open_output_state(os.path.join(smoke_bundle_dir, "output.nc"))


@pytest.fixture(scope="module")
def smoke_fmap(smoke_bundle_dir: str) -> np.ndarray:
    # The file-edge map is backend/adapter data (off the Mesh pytree); these tests pin the
    # file->mesh alignment, so they derive it from the same grid the mesh was loaded from.
    """Each kept edge's position in the smoke grid file.

    Args:
        smoke_bundle_dir: The staged bundle.

    Returns:
        The file-edge map.
    """
    return file_edge_map(os.path.join(smoke_bundle_dir, "landice_grid.nc"))


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_output_state_shapes_match_mesh(output_ds: xr.Dataset, smoke_mesh: "Mesh") -> None:
    """The output state's shapes match the mesh's.

    Args:
        output_ds: MALI's output state.
        smoke_mesh: The smoke grid's mesh.
    """
    assert output_ds.sizes["nCells"] == smoke_mesh.n_cells
    assert output_ds["thickness"].dims == ("Time", "nCells")
    assert output_ds["normalVelocity"].dims == ("Time", "nEdges", "nVertInterfaces")
    # Full file edge set, of which the mesh keeps the interior subset.
    assert output_ds.sizes["nEdges"] >= smoke_mesh.n_edges


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_edge_alignment_is_bitwise(
    smoke_bundle_dir: str,
    smoke_mesh: "Mesh",
    smoke_fmap: np.ndarray,
) -> None:
    """The grid file's edges align with the mesh's, bitwise.

    Selecting the grid file's dvEdge through edge_field_on_mesh must reproduce mesh.dv_edge exactly
    (same bytes) — pins the file->Mesh edge index mapping.

    Args:
        smoke_bundle_dir: The staged bundle.
        smoke_mesh: The smoke grid's mesh.
        smoke_fmap: The file-edge map.
    """
    with xr.open_dataset(os.path.join(smoke_bundle_dir, "landice_grid.nc")) as grid:
        dv = cast("xr.DataArray", edge_field_on_mesh(grid["dvEdge"], smoke_fmap)).values
    assert dv.shape == (smoke_mesh.n_edges,)
    assert np.array_equal(dv, np.asarray(smoke_mesh.dv_edge))


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_normal_velocity_lands_on_mesh_edges(
    output_ds: xr.Dataset,
    smoke_mesh: "Mesh",
    smoke_fmap: np.ndarray,
) -> None:
    """MALI's solved velocity subsets onto our edge set: right shape, finite, nonzero.

    Args:
        output_ds: MALI's output state.
        smoke_mesh: The smoke grid's mesh.
        smoke_fmap: The file-edge map.
    """
    u: Any = edge_field_on_mesh(output_ds["normalVelocity"], smoke_fmap)
    assert u.shape == (
        output_ds.sizes["Time"],
        smoke_mesh.n_edges,
        output_ds.sizes["nVertInterfaces"],
    )
    values = u.values
    assert np.isfinite(values).all()
    assert np.abs(values).max() > 0.0  # a converged solve has real flow


def test_the_WRITER_times_its_host_step_and_books_rank_0s_memory_per_model_year(
    tmp_path: pathlib.Path,
) -> None:
    """The writer times its host step, and books rank 0's memory per model year.

    The writer's two instruments, on a bare instance (literal inputs). The census books one JSON
    line per call — VmRSS / VmHWM, JAX's live arrays, the traced heap and the lines that grew since
    the last census (a 781 KB array allocated between two calls is named with its size) — and the
    timing file carries the host step's seconds and each stream's. Wiring: the census is opened by
    `MEM_CENSUS_ENV` alone, the manager splits provide / analysis / append, and nothing either
    writes reaches a record. Can fail: a census that books no growth, a timing file without the
    streams' split, a census on by default.

    Args:
        tmp_path: Where the files are written.
    """
    import inspect
    import json
    import tracemalloc
    import types

    from jaxmali.solver.mali import output as out

    w = object.__new__(out.RunWriter)
    split = dict(records=2, provide_s=0.1, analysis_s=0.0, append_s=0.2)
    cast("Any", w).manager = types.SimpleNamespace(out_dir=str(tmp_path), timing={"output": split})
    w.timing = dict(steps=3, host_step_s=1.0, to_host_s=0.2, write_s=0.5, startup_s=0.1)
    w.census_prev = None
    tracemalloc.start(1)
    try:
        w.census(0.0, "2008-01-01_00:00:00")
        held = [np.ones(100_000)]
        w.census(3.1536e7, "2009-01-01_00:00:00")
    finally:
        tracemalloc.stop()
    assert held[0].nbytes == 800_000
    rows = [json.loads(ln) for ln in open(tmp_path / "mem_census.jsonl")]
    assert [r["xtime"][:4] for r in rows] == ["2008", "2009"]
    assert rows[0]["grew_since_last_kb"] == [] and rows[1]["vmrss_kb"] > 0
    assert any(g[1] >= 700 for g in rows[1]["grew_since_last_kb"]), rows[1]["grew_since_last_kb"]
    assert set(rows[1]["jax_live"]) == {"count", "bytes", "largest"}
    w.write_timing()
    t = json.load(open(tmp_path / "writer_timing.json"))
    assert t["host"]["steps"] == 3 and t["streams"]["output"] == split
    assert out.MEM_CENSUS_ENV == "JAXMALI_MEM_CENSUS"
    init = inspect.getsource(out.RunWriter.__init__)
    assert "os.environ.get(MEM_CENSUS_ENV" in init and "tracemalloc.start(1)" in init
    write = inspect.getsource(out.StreamManager.write)
    assert all(f'tm["{k}"] +=' in write for k in ("provide_s", "analysis_s", "append_s"))


def _replaced_append(
    m: "StreamManager",
    st: "dict[str, Any]",
    path: str,
    values: "dict[str, Any]",
) -> None:
    """The replaced `StreamManager.append`: each variable defined beside its own write.

    Args:
        m: The bare manager.
        st: The stream: its options, names and files.
        path: The file.
        values: The record's values, by name.
    """
    import netCDF4

    from jaxmali.solver.mali import registry

    s = st["s"]
    new = path not in st["files"]
    with netCDF4.Dataset(path, "w" if new else "a", format="NETCDF3_64BIT_OFFSET") as ds:
        if new:
            st["files"][path] = 0
            ds.setncatts(m.global_attrs())
            # the writer's file_id, which every new file carries, so the bytes compare the orders
            # alone
            from jaxmali.solver.mali.output import file_id

            ds.setncattr("file_id", file_id(m.statics.mesh_attributes, path))
            ds.createDimension("Time", None)
        k = st["files"][path]
        for n in st["names"]:
            v = registry.variable(n)
            dims = v["dimensions"]
            timed = "Time" in dims
            if not new and not timed:
                continue
            arr = values[n]
            if v["type"] == "text":
                raw = np.zeros(64, "S1")
                b = str(arr).encode()[:64]
                raw[: len(b)] = np.frombuffer(b, "S1")
                arr = raw
            else:
                arr = np.asarray(arr, dtype=registry.file_dtype(n, s.precision))
            for d, size in zip([d for d in dims if d != "Time"], arr.shape):
                if d not in ds.dimensions:
                    ds.createDimension(d, size)
            if n not in ds.variables:
                out = ds.createVariable(n, arr.dtype, dims)
                out.setncatts({a: v[a] for a in ("units", "long_name") if v.get(a) is not None})
            if timed:
                ds[n][k] = arr
            else:
                ds[n][:] = arr
        st["files"][path] = k + 1


def _recording_dataset() -> tuple[list[object], type, type]:
    """The writer's netCDF dataset class, delegated, recording its definitions and writes.

    Returns:
        The events in call order, the real class, and the recording one.
    """
    import netCDF4

    events: list[Any] = []
    real = netCDF4.Dataset

    class Recorder:
        """The writer's Dataset, delegated, with its definitions and writes in call order.

        Args:
            *a: The real dataset's positional arguments.
            **k: Its keyword arguments.
        """

        def __init__(self, *a: object, **k: object) -> None:
            events.append(("open", a[1] if len(a) > 1 else k.get("mode"), "memory" in k))
            self._ds = real(*cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))

        def __enter__(self) -> "Recorder":
            return self

        def __exit__(self, *exc: object) -> None:
            self._ds.close()

        def createVariable(self, *a: object, **k: object) -> netCDF4.Variable:
            events.append("define")
            return self._ds.createVariable(*cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))

        def createDimension(self, *a: object, **k: object) -> netCDF4.Dimension:
            events.append("define")
            return self._ds.createDimension(
                *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k)
            )

        def __getitem__(self, name: str) -> netCDF4.Variable:
            events.append("write")  # `append` indexes a variable only to write it
            return self._ds[name]

        def __getattr__(self, name: str) -> object:
            return getattr(self._ds, name)

    return events, real, Recorder


def _assert_definitions_precede_values(
    events: list[object],
    append: Callable[..., None] | None,
    j: int,
) -> None:
    """An arm's record opens as the writer's protocol says, and defines before it writes.

    On a new file every definition precedes the first value, and the replaced order's late
    definitions fire the recorder.

    Args:
        events: The recorder's events for the record, its opens taken out in place.
        append: The replaced append, or none for the writer's own.
        j: The record's index.
    """
    opened = [e for e in events if isinstance(e, tuple)]
    if append is None:
        # a new file is built in memory, a later record appended in place
        assert opened == [("open", "w" if j == 0 else "a", j == 0)], opened
    events[:] = [e for e in events if not isinstance(e, tuple)]
    if j == 0:
        first = events.index("write")
        late = [e for e in events[first:] if e == "define"]
        if append is None:
            assert not late, f"the writer defined {len(late)} after its first value"
        else:
            assert len(late) >= 4, (
                "the recorder cannot fire on the replaced order",
                events,
            )


def test_a_NEW_stream_file_DEFINES_every_variable_first_and_writes_the_replaced_orders_BYTES(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new stream file defines every variable first, and writes the replaced order's bytes.

    `StreamManager.append` defines every dimension and variable of a new file before it writes a
    value, because netCDF-3 moves every byte already written each time a variable is defined after
    data exists (several times slower for a large record on a network filesystem, the bytes
    identical). On a bare manager (literal inputs), two records (a new file, then an append) written
    by the writer and by the replaced order (`_replaced_append`) are the same bytes, and on the new
    file every definition precedes the first value. Can fail: a definition after a write (the
    recorder fires on the replaced order, its negative control), and any byte of the two files
    differing.

    Args:
        tmp_path: Where the arms' files are written.
        monkeypatch: Fixes the file id and records the writer's dataset calls.
    """
    import types

    import netCDF4

    from jaxmali.solver.mali import output as out

    # a file's id is a digest of its name, and the arms write differently named files
    monkeypatch.setattr(out, "file_id", lambda mesh, path: "0123456789")

    events, real, Recorder = _recording_dataset()

    monkeypatch.setattr(netCDF4, "Dataset", Recorder)
    names = ("xtime", "xCell", "cellsOnCell", "thickness", "normalVelocity", "daysSinceStart")
    rng = np.random.default_rng(3)
    statics = dict(xCell=rng.random(5), cellsOnCell=rng.integers(0, 5, (5, 3)).astype(np.int64))

    def record(i: int) -> "dict[str, Any]":
        return dict(
            statics,
            xtime=f"2016-01-0{i + 1}_00:00:00",
            thickness=rng.random(5),
            normalVelocity=rng.random((7, 4)),
            daysSinceStart=float(i),
        )

    recs = [record(0), record(1)]
    files = {}
    arms = (
        ("writer", None, False),
        ("background", None, True),
        ("replaced", _replaced_append, False),
    )
    for label, append, background in arms:
        m: Any = object.__new__(out.StreamManager)
        m.options, m.records_written = {"config_dt": "0000-00-00_01:00:00"}, {}
        m.background, m.worker, m.jobs, m.timing = background, None, [], {}
        m.statics = types.SimpleNamespace(
            mesh_attributes=dict(on_a_sphere="NO", sphere_radius=0.0, parent_id="f\np")
        )
        st = dict(s=types.SimpleNamespace(name="output", precision="double"), names=names, files={})
        path = str(tmp_path / f"{label}.nc")
        for j, values in enumerate(recs):
            events.clear()
            (m.append if append is None else lambda *a: append(m, *a))(st, path, values)
            m.drain() if append is None else None  # RunWriter's protocol: drained before the next
            _assert_definitions_precede_values(events, append, j)
        files[label] = open(path, "rb").read()
    assert len(files["writer"]) > 0 and files["writer"] == files["replaced"]
    assert files["background"] == files["replaced"]
    assert not list(tmp_path.glob("*.part"))
    with real(str(tmp_path / "writer.nc")) as ds:
        assert len(ds.dimensions["Time"]) == 2 and ds["thickness"].shape == (2, 5)
        assert np.array_equal(ds["thickness"][1], recs[1]["thickness"])
        assert np.array_equal(ds["cellsOnCell"][:], statics["cellsOnCell"])


def test_the_RUN_WRITER_writes_each_record_on_the_managers_WORKER_in_order_under_the_lock() -> None:
    """The run writer writes each record on the manager's worker, in order, under the lock.

    ``RunWriter.complete`` hands each record's whole write (providers, analysis, appends, new files)
    to the stream manager's one worker and returns; the write runs on that thread, in record order,
    under the process's netCDF lock; the next host step drains before it takes the lock (the worker
    needs it), and a write that failed on the worker is raised there. Can fail: without
    ``background`` (the stager's check) the write is done at the call, on the calling thread — the
    arm that shows the worker arm is not inline.
    """
    import inspect
    import threading
    import types

    from jaxmali.runtime import NETCDF_LOCK
    from jaxmali.solver.mali import output as out

    def manager(background: bool) -> out.StreamManager:
        m: Any = object.__new__(out.StreamManager)
        m.background, m.worker, m.jobs = background, None, []
        m.gate, m.seen = threading.Event(), []

        def write(rec: types.SimpleNamespace) -> None:
            m.gate.wait(10)
            if rec.state.get("fail"):
                raise RuntimeError("the worker's write failed")
            # an RLock has no public query of its owner
            m.seen.append(
                (rec.k, threading.current_thread().name, cast("Any", NETCDF_LOCK)._is_owned())
            )

        m.write = write
        return m

    def writer(m: out.StreamManager) -> out.RunWriter:
        w: Any = object.__new__(out.RunWriter)
        w.manager, w.beta, w.timing = m, False, {}
        return w

    def rec(k: int, **state: bool) -> types.SimpleNamespace:
        return types.SimpleNamespace(k=k, state=state, u_cells=None)

    m: Any = manager(True)
    w: Any = writer(m)
    for k in range(3):
        w.complete(rec(k), None, {}, None)
    assert m.seen == [], "the record's write ran on the run's path"
    m.gate.set()
    m.drain()
    assert [s[0] for s in m.seen] == [0, 1, 2]
    assert all(n.startswith(f"jaxmali-writer-{id(m)}_") and held for _k, n, held in m.seen), m.seen
    assert w.timing["record_write_s"] >= 0.0
    w.complete(rec(3, fail=True), None, {}, None)
    with pytest.raises(RuntimeError, match="worker's write failed"):
        m.drain()
    m.worker.shutdown()
    # the host step drains before it takes the lock the worker writes under
    host = inspect.getsource(out.RunWriter.host_step)
    assert host.index("self.manager.drain()") < host.index("with NETCDF_LOCK")
    assert "self.manager.submit(" in inspect.getsource(out.RunWriter.complete)

    inline: Any = manager(False)
    inline.gate.set()
    cast("Any", writer(inline)).complete(rec(0), None, {}, None)
    assert inline.seen and inline.seen[0][1] == threading.current_thread().name


def test_every_NEW_file_carries_the_meshs_MPAS_attributes_as_MALI_propagates_them(
    tmp_path: pathlib.Path,
) -> None:
    """Every new file carries the mesh's MPAS attributes, as MALI propagates them.

    MALI reads ``on_a_sphere``, ``sphere_radius``, ``mesh_spec``, ``parent_id``, ``file_id`` (and on
    a planar mesh ``is_periodic``, ``x_period``, ``y_period``) from a restart
    (`mpas_bootstrapping.F:270-370`); a restart without them is a sphere to MPAS, and MALI refused
    our ``rst`` at its FO init ("External velocity solvers cannot be run with a spherical mesh").
    Every new file carries the input's values (``parent_id`` its ``file_id`` over its ``parent_id``,
    `:317-320`; MPAS's defaults where absent) and a ten-character ``file_id``. Control: a grid
    without them reads MPAS's defaults, not the first grid's.

    Args:
        tmp_path: Where the files are written.
    """
    import inspect

    import netCDF4

    from jaxmali.solver.mali import fields
    from jaxmali.solver.mali import output as out

    g = tmp_path / "grid.nc"
    with netCDF4.Dataset(g, "w") as d:
        d.setncatts(
            dict(
                on_a_sphere="NO",
                sphere_radius=0.0,
                is_periodic="NO",
                mesh_spec="1.0",
                parent_id="p1\np0",
                file_id="f2",
            )
        )
    m = fields.mesh_attributes_from_grid(str(g))
    assert m == dict(
        on_a_sphere="NO",
        sphere_radius=0.0,
        is_periodic="NO",
        x_period=0.0,
        y_period=0.0,
        parent_id="f2\np1\np0",
        mesh_spec="1.0",
    )
    bare = tmp_path / "bare.nc"
    netCDF4.Dataset(bare, "w").close()
    assert fields.mesh_attributes_from_grid(str(bare)) == dict(
        on_a_sphere="NO",
        sphere_radius=1.0,
        is_periodic="NO",
        x_period=0.0,
        y_period=0.0,
        parent_id="",
        mesh_spec="0.0",
    )
    g_att = out.global_attrs({"config_dt": "'0000-01-00_00:00:00'"}, m)
    assert {k: g_att[k] for k in m} == m and g_att["config_dt"] == "'0000-01-00_00:00:00'"
    a, b = out.file_id(m, "/r/rst.2009-01-01.nc"), out.file_id(m, "/r/rst.2010-01-01.nc")
    assert a == out.file_id(m, "/s/rst.2009-01-01.nc") and a != b
    assert all(len(x) == 10 and x.isalnum() and x == x.lower() for x in (a, b))
    assert 'ds.setncattr("file_id", file_id(self.statics.mesh_attributes, path))' in (
        inspect.getsource(out.StreamManager.create)
    )
    assert "mesh_attributes=mesh_attributes_from_grid(grid_path)" in inspect.getsource(
        fields.statics_from_case
    )
