"""The writer's providers on MALI's own fields against MALI's own output (0 solves).

* ``normalVelocity`` from MALI's own ``uReconstruct`` and thickness on every ``output_state`` record
  of the production ``mali_full`` against MALI's ``normalVelocity``: P·uReconstruct, zeroed off the
  dynamic edges and on the uphill dynamic-margin ones (``mpas_li_velocity.F:545-558``), the startup
  record on the masks of the state its solve ran on. Negative control: the uphill cleanup off misses
  MALI on thousands of edges.
* every input-carried field and the mesh block against MALI's own ``rst.2001-01-01.nc``: equal.
* a field is read only from a stream that lists it. The production grid holds a ``damageMax`` its
  input stream does not list, so MALI's opens at its Registry default 0 and its
  ``rst.2001-01-01.nc`` reads 0 on every cell its damage never raised; the pre-fix arm, the parent's
  frame run from its source, opens the grid's.
* the one reader of MALI's output (`output.annual_records`): MALI's production run and our
  production run read alike, the surface velocity against each file's own ``surfaceSpeed``.
* the writer's records on a restart are MALI's: MALI's own 2008 restart of the production case
  (its ``globalStats`` output) writes no startup record and rings from its restart, its 2000 cold
  start (``mali_2000``) writes one; the parent's writer wrote a startup record on a restart and, on
  the driver's restart from a saved state, rang from the case's start.
"""

import os
import pathlib
import types
from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Any

    from jaxmali.solver.mali.fields import Record, Statics
    from jaxmali.solver.mali.output import StreamManager

pytestmark = pytest.mark.fidelity

_REF = os.environ.get("JAXMALI_REFERENCE_DIR", "")
_CASE = os.path.join(_REF, "production", "hist_08")
_MF = os.path.join(_CASE, "output", "mali_full")
_EPS = float(np.finfo(np.float64).eps)
#: P's three barycentric terms summed in another association than MALI's: a few ulp of the
#: record's largest edge value
BAND_ULP = 8.0
#: the input-field rule's parent: `statics_from_case.input_field` read any variable a file held
_PARENT_INPUT = "4836918a"
#: fix a band: the opening value is MALI's, bitwise
BAND_EXACT = 0.0
#: the pre-fix arm opens the grid's damageMax, up to 1.02 where MALI's restart reads 0
_PRE_FIX_DAMAGE_MAX = 0.01
#: the restart rule's parent: the writer's clock was the case's start and every stream wrote its
#: startup record on a restart
_PARENT_RESTART = "8354ab6d"


@pytest.fixture(scope="module")
def frame() -> tuple:
    """MALI's production case's writer statics, initial thickness and active packages.

    Skips without the reference directory's production case.

    Returns:
        ``(statics, initial thickness, active packages)``.
    """
    grid = os.path.join(_CASE, "landice_grid.nc")
    if not _REF or not os.path.exists(grid):
        pytest.skip("JAXMALI_REFERENCE_DIR not set, or no hist_08 case there")
    import jax
    from netCDF4 import Dataset

    jax.config.update("jax_enable_x64", True)
    from jaxmali.core.config import case_config_from_template, namelist_options
    from jaxmali.solver.mali import fields, registry

    with Dataset(grid) as g:
        g.set_auto_mask(False)
        h0 = np.asarray(g["thickness"][0], np.float64)
    st = fields.statics_from_case(
        _CASE, case_config_from_template(_CASE), initial_thickness=h0, n_ranks=16
    )
    active = registry.active_packages(
        namelist_options(open(os.path.join(_CASE, "namelist.landice")).read())
    )
    return st, h0, active


def _records() -> Iterator[tuple[str, int, dict]]:
    """Each record of MALI's production ``output_state`` files.

    Yields:
        ``(file, record index, {name: field})`` for ``uReconstructX``, ``uReconstructY``,
        ``thickness`` and ``normalVelocity``.
    """
    from netCDF4 import Dataset

    for f in (
        "output_state_2000.nc",
        "output_state_2005.nc",
        "output_state_2010.nc",
        "output_state_2015.nc",
    ):
        with Dataset(os.path.join(_MF, f)) as d:
            d.set_auto_mask(False)
            for k in range(len(d.dimensions["Time"])):
                names = ("uReconstructX", "uReconstructY", "thickness", "normalVelocity")
                yield f, k, {n: np.asarray(d[n][k]) for n in names}


def test_normalVelocity_from_MALIs_uReconstruct_is_MALIs_on_every_record(
    frame: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check ``normalVelocity`` from MALI's ``uReconstruct`` is MALI's on every record.

    P·uReconstruct, zeroed off the dynamic edges and on the uphill dynamic-margin ones
    (``mpas_li_velocity.F:545-558``), the startup record on the masks of the state its solve ran on.
    Negative control: the uphill cleanup off misses MALI on thousands of edges.

    Args:
        frame: The case's writer statics, initial thickness and active packages.
        monkeypatch: pytest's monkeypatch fixture.
    """
    st, h0, _ = frame
    worst, n_rec, n_nc = cast("tuple[float, int, list[Any]]", (0.0, 0, []))
    for f, k, r in _records():
        nv = _ours_and_malis_normal_velocity(f, h0, k, r, st)
        assert np.array_equal(nv.ours != 0, nv.theirs != 0), (f, k, "support")
        worst = max(
            worst, float(np.abs(nv.ours - nv.theirs).max() / (np.abs(nv.theirs).max() * _EPS))
        )
        n_rec += 1
        if k == 1 and f == "output_state_2000.nc":
            # the control: the uphill cleanup off (`li_velocity_solve`'s quality control dropped)
            _append_the_uphill_off_support_misses(monkeypatch, n_nc, nv, r, st)
    print(
        f"normalVelocity: {n_rec} records, worst {worst:.2f} ulp of the record's largest; "
        f"control {n_nc}"
    )
    assert n_rec == 16, n_rec
    assert worst <= BAND_ULP, worst
    assert n_nc and n_nc[0] > 1000, n_nc


def _append_the_uphill_off_support_misses(
    monkeypatch: pytest.MonkeyPatch,
    n_nc: list,
    nv: types.SimpleNamespace,
    r: dict,
    st: "Statics",
) -> None:
    """Count the edges ``normalVelocity`` misses MALI's support on with the uphill cleanup off.

    Args:
        monkeypatch: pytest's monkeypatch fixture.
        n_nc: Edges missed per control record, appended to.
        nv: Our and MALI's ``normalVelocity`` on the record, and its cell velocity.
        r: The record's fields, by MALI's names.
        st: The writer's statics.
    """
    from jaxmali.parameterizations import extent
    from jaxmali.solver.mali import fields

    with monkeypatch.context() as m:
        m.setattr(extent, "uphill_margin_edges", lambda *a, **kw: np.zeros(st.dv_edge.size, bool))
        rec1 = fields.Record(
            t_s=0.0,
            xtime="",
            deltat_s=1.0,
            state={"H": r["thickness"]},
            u_cells=nv.u,
            books=None,
        )
        nc = fields.provide("normalVelocity", st, rec1)
    n_nc.append(int(((nc != 0) != (nv.theirs != 0)).sum()))


def _ours_and_malis_normal_velocity(
    f: str, h0: np.ndarray, k: int, r: dict, st: "Statics"
) -> types.SimpleNamespace:
    """Form our ``normalVelocity`` on one MALI record beside MALI's own.

    Args:
        f: The MALI output file's name.
        h0: The case's initial thickness.
        k: The record's index in the file.
        r: The record's fields, by MALI's names.
        st: The writer's statics.

    Returns:
        ``ours``, ``theirs``, ``u``, by name.
    """
    from jaxmali.solver.mali import fields

    u = np.stack([r["uReconstructX"], r["uReconstructY"]], -1) * fields.SCYR
    startup = (f, k) == ("output_state_2000.nc", 0)
    rec = fields.Record(
        t_s=0.0,
        xtime="",
        deltat_s=1.0,
        state={"H": r["thickness"]},
        u_cells=u,
        books=None,
        solved_H=h0 if startup else None,
    )
    ours = fields.provide("normalVelocity", st, rec)
    theirs = r["normalVelocity"]
    return types.SimpleNamespace(ours=ours, theirs=theirs, u=u)


def test_the_INPUT_CARRIED_fields_and_the_mesh_are_MALIs_restart(frame: tuple) -> None:
    """Check every input-carried field and the mesh block equal MALI's ``rst.2001-01-01.nc``.

    Args:
        frame: The case's writer statics, initial thickness and active packages.
    """
    from jaxmali.solver.mali import fields, registry

    st, h0, active = frame
    fields.mesh_providers(registry.stream_members("basicmesh", active))
    rec = fields.Record(t_s=0.0, xtime="", deltat_s=1.0, state={"H": h0}, u_cells=None, books=None)
    names = list(fields.INPUT_CARRIED) + list(registry.stream_members("basicmesh", active))
    absent, bad, ok = _compare_with_malis_restart(names, rec, st)
    print(f"restart: {ok} equal, absent from MALI's restart {absent}")
    assert not bad, bad
    assert ok >= 60, ok


def _compare_with_malis_restart(names: list, rec: "Record", st: "Statics") -> tuple:
    """Compare each named field with MALI's ``rst.2001-01-01.nc``.

    Args:
        names: The fields to compare.
        rec: The record the providers form the fields from.
        st: The writer's statics.

    Returns:
        ``(absent, bad, ok)``.
    """
    from netCDF4 import Dataset

    from jaxmali.solver.mali import fields

    bad, ok, absent = [], 0, []
    with Dataset(os.path.join(_CASE, "output", "rst.2001-01-01.nc")) as d:
        d.set_auto_mask(False)
        for n in names:
            if n not in d.variables:
                absent.append(n)
                continue
            v = d[n]
            theirs = np.asarray(v[0] if v.dimensions and v.dimensions[0] == "Time" else v[:])
            ours = np.asarray(fields.provide(n, st, rec))
            if theirs.dtype.kind == "S":
                same = ours.tobytes().rstrip(b"\x00 ") == theirs.tobytes().rstrip(b"\x00 ")
            else:
                same = ours.shape == theirs.shape and np.array_equal(
                    ours.astype(theirs.dtype), theirs
                )
            ok += same
            if not same:
                bad.append(n)
    return absent, bad, ok


def _statics_at(parent: str, h0: np.ndarray) -> "Statics":
    """Run ``fields.statics_from_case`` from ``parent``'s source on the production case.

    Read from git at that commit, at MALI's np = 16.

    Args:
        parent: The parent commit.
        h0: The case's initial thickness.

    Returns:
        The parent's writer statics.
    """
    import sys
    import types

    from jaxmali.core.config import case_config_from_template

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / parent
        / "src/jaxmali/solver/mali/fields.py.txt"
    ).read_text()
    mod = types.ModuleType("_fields_at_parent")
    sys.modules[mod.__name__] = mod  # its dataclasses resolve their module by name
    try:
        exec(compile(src, f"fields.py@{parent}", "exec"), mod.__dict__)
        cfg = case_config_from_template(_CASE)
        return mod.statics_from_case(_CASE, cfg, initial_thickness=h0, n_ranks=16)
    finally:
        sys.modules.pop(mod.__name__, None)


def test_damageMax_OPENS_at_MALIs_Registry_default_where_its_input_stream_does_not_list_it(
    frame: tuple,
) -> None:
    """Check ``damageMax`` opens at MALI's Registry default where its input stream omits it.

    ``RunWriter.open`` opens ``ModelState.damage_max`` from ``input_field("damageMax")``
    (`solver/mali/output.py`), and MALI's ``li_calculate_damage`` only ever overwrites it with a
    damage above ``config_damage_preserve_threshold`` (`mpas_li_calving.F:3667-3671`), so on a cell
    whose damage MALI never raised its restart holds the opening value. The production case's input
    stream does not list ``damageMax`` (the Registry's ``input`` pool), so that value is the
    Registry default 0, not the up to 1.02 its grid holds.

    Args:
        frame: The case's writer statics, initial thickness and active packages.
    """
    from netCDF4 import Dataset

    st, h0, _ = frame
    with Dataset(os.path.join(_CASE, "landice_grid.nc")) as g:
        g.set_auto_mask(False)
        grid = np.asarray(g["damageMax"][0], np.float64)
    with Dataset(os.path.join(_CASE, "output", "rst.2001-01-01.nc")) as d:
        d.set_auto_mask(False)
        mali = np.asarray(d["damageMax"][0], np.float64)
    # the mechanism acting in MALI's output: the grid's value, not read
    unread = (grid != 0.0) & (mali == 0.0)
    ours = np.asarray(st.input_field("damageMax"), np.float64)
    pre = np.asarray(_statics_at(_PARENT_INPUT, h0).input_field("damageMax"), np.float64)
    worst = float(np.abs(ours[unread] - mali[unread]).max())
    pre_worst = float(np.abs(pre[unread] - mali[unread]).max())
    print(
        f"damageMax: {int(unread.sum())} cells where the grid holds one and MALI's restart reads 0;"
        f" ours {worst:.3g}, the pre-fix arm {pre_worst:.3g}; ours nonzero {int((ours != 0).sum())}"
    )
    assert int(unread.sum()) > 400, int(unread.sum())
    assert worst <= BAND_EXACT, worst
    assert not np.any(ours), "MALI's Registry default is 0 on every cell"
    assert pre_worst > _PRE_FIX_DAMAGE_MAX, pre_worst


def test_ANNUAL_RECORDS_reads_MALIs_runs_and_ours_alike() -> None:
    """Check the reader of MALI's output reads MALI's runs and ours alike.

    The one reader of MALI's output (`output.annual_records`), on MALI's own production run and
    our production run: each record at 1 January of the files the case's
    ``output`` stream declares, the surface velocity the top interface. The oracle is MALI's own
    ``surfaceSpeed`` (the top interface's speed, MALI's writer): a reader taking another interface
    misses it.
    """
    from netCDF4 import Dataset, chartostring

    runs = _annual_runs()
    worst, seen, moved = 0.0, [], {}
    for case, run, y0 in runs:
        ann = _annual_records_and_last_time(case, run, y0)
        for f in sorted(os.listdir(os.path.join(run, "output"))):
            if not f.startswith(("output_state_", "output_2d_")):
                continue
            with Dataset(os.path.join(run, "output", f)) as d:
                xt = [s.strip() for s in chartostring(np.asarray(d["xtime"][:]))]
                if ann.last in xt:
                    d.set_auto_mask(False)
                    bed = np.asarray(d["bedTopography"][xt.index(ann.last)], np.float64)
                    break
        assert np.array_equal(ann.a["bed_topography"][-1], bed)
        moved[os.path.basename(run)] = float(
            np.abs(ann.a["bed_topography"][-1] - ann.a["bed_topography"][0]).max()
        )
        seen.append((os.path.basename(run), int(ann.a["years"][0]), int(ann.a["years"][-1])))
        for f in sorted(os.listdir(os.path.join(run, "output"))):
            if f.startswith(("output_state_", "output_2d_")):
                path = os.path.join(run, "output", f)
                break
        worst = _worst_surface_speed_misfit(ann, path, worst)
    print(
        f"annual_records: {seen}, surfaceSpeed against the file's own {worst:.2e};"
        f" bed moved {moved}"
    )
    assert worst <= 1e-14, worst


def _worst_surface_speed_misfit(ann: types.SimpleNamespace, path: str, worst: float) -> float:
    """Fold the first record's surface-speed misfit against its file into the worst.

    Args:
        ann: The run's annual records.
        path: The run's first state or 2D output file.
        worst: The worst relative misfit so far.

    Returns:
        ``worst``.
    """
    from netCDF4 import Dataset

    with Dataset(path) as d:
        d.set_auto_mask(False)
        sp = np.asarray(d["surfaceSpeed"][0], np.float64)
        h = np.asarray(d["thickness"][0], np.float64)
    ours_sp = np.hypot(ann.a["u_surface"][0], ann.a["v_surface"][0])
    assert np.array_equal(ann.a["thickness"][0], h)
    worst = max(worst, float(np.abs(ours_sp - sp).max() / sp.max()))
    return worst


def _annual_records_and_last_time(case: str, run: str, y0: int) -> types.SimpleNamespace:
    """Read a run's annual records and check their years.

    Args:
        case: The case directory.
        run: The run directory.
        y0: The run's first year.

    Returns:
        ``a``, ``last``, by name.
    """
    from jaxmali.solver.mali.output import annual_records

    a = annual_records(case, run)
    assert a["years"][0] == y0 and np.all(np.diff(a["years"]) == 1), a["years"]
    # each record's own bed: the last record's against its file's
    last = a["xtime"][-1]
    return types.SimpleNamespace(a=a, last=last)


def _annual_runs() -> list[tuple[str, str, int]]:
    """The MALI and production runs whose annual records are read, skipping without two.

    Returns:
        ``runs``.
    """
    ours = os.path.join(os.path.dirname(_REF), "artifacts", "perf-2y", "s314_h8s2")
    runs = [(_CASE, _CASE, 2000), (_CASE, ours, 2000)]
    runs = [r for r in runs if os.path.isdir(os.path.join(r[1], "output"))]
    if not _REF or len(runs) < 2:
        pytest.skip("JAXMALI_REFERENCE_DIR not set, or the runs are not staged")
    return runs


def _stream_records(
    mod: "ModuleType",
    run: tuple[str, str],
    steps: list,
    st: "Statics",
    then_clock: float | None = None,
    **kw: object,
) -> dict:
    """The records ``mod.StreamManager`` writes per stream.

    ``(file, xtime)``, for a startup record and one record at each instant of ``steps``, on
    ``case``'s namelist and the streams the production case declares (MALI's reference runs add
    fields no provider forms); values are not formed, only which stream writes which record where.

    Args:
        mod: The output module whose ``StreamManager`` writes.
        run: The case directory and its start time.
        steps: The instants of the records after the startup one.
        st: The writer's statics.
        then_clock: The clock set after the build, as ``RunWriter`` sets it at step 1, or None.
        **kw: Further keywords of ``StreamManager``.

    Returns:
        Each stream's records, ``(file, xtime)``, by stream name.
    """
    case, start = run

    from jaxmali.solver.mali.output import seconds_to_xtime

    m = _the_case_stream_manager(case, kw, mod, st, start)
    if then_clock is not None:
        m.set_clock(
            cast("Any", then_clock)
        )  # `RunWriter`'s order: built at the case's start, set at step 1
    got: dict = {}
    cur: dict[Any, Any] = {}

    def append(s_: dict, path: str, values: dict) -> None:
        t = m.start_s + int(round(cur["r"].t_s))
        got.setdefault(s_["s"].name, []).append((os.path.basename(path), seconds_to_xtime(t)))

    # the head's StreamManager names them `append` and `analysis`; the parent's, with underscores
    legacy = hasattr(m, "_append")
    setattr(m, "_append" if legacy else "append", append)
    setattr(
        m,
        "_analysis" if legacy else "analysis",
        lambda rec: type("_Any", (dict,), {"__missing__": lambda self, k: None})(),
    )
    _write_each_record(cur, m, steps)
    return got


def _write_each_record(cur: dict, m: "StreamManager", steps: list) -> None:
    """Write a startup record and one record at each instant of ``steps``.

    Args:
        cur: The record being written, by key ``r``.
        m: The stream manager.
        steps: The instants of the records after the startup one.
    """
    import types

    from jaxmali.solver.mali.output import xtime_to_seconds

    clock = getattr(m, "clock_s", m.start_s)
    recs = [types.SimpleNamespace(t_s=float(clock - m.start_s), startup=True)]
    recs += [
        types.SimpleNamespace(t_s=float(xtime_to_seconds(x) - m.start_s), startup=False)
        for x in steps
    ]
    for r in recs:
        cur["r"] = r
        m.write(cast("Record", r))


def _the_case_stream_manager(
    case: str, kw: dict, mod: "ModuleType", st: "Statics", start: str
) -> "StreamManager":
    """Build ``mod.StreamManager`` on the case's namelist and the production case's streams.

    Args:
        case: The case directory.
        kw: Further keywords of ``StreamManager``.
        mod: The output module whose ``StreamManager`` is built.
        st: The writer's statics.
        start: The case's start time.

    Returns:
        ``m``.
    """
    from jaxmali.core.config import namelist_options
    from jaxmali.core.streams import output_streams_from_template
    from jaxmali.solver.mali import registry

    keep = {x.name for x in output_streams_from_template(_CASE)}
    streams = tuple(x for x in output_streams_from_template(case) if x.name in keep)
    opts = namelist_options(open(os.path.join(case, "namelist.landice")).read())
    m = mod.StreamManager(
        streams, registry.active_packages(opts), st.options, st, "/x", start, **kw
    )
    return m


def test_the_WRITERs_records_on_a_RESTART_are_MALIs_own_restart_and_a_cold_start_is_unchanged(
    frame: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the writer's records on a restart are MALI's, and a cold start's are unchanged.

    MALI's restart (``config_do_restart``) writes no startup record in any stream — ``output``'s
    is skipped there (``mpas_li_core.F:872-878``) and the analysis members' startup computation with
    it (``:861``) — and an output alarm, created at the clock's start and calibrated to the stream's
    reference time (``mpas_stream_manager.F:6223-6243``, the reference defaulting to that start,
    ``:382``), is reset at the start (``mpas_li_core.F:160-161``): its first ring is the first after
    the restart. The oracle is MALI's own production 2008 restart, whose ``globalStats`` begins at
    its first step's end under ``config_AM_globalStats_write_on_startup = .true.``, beside its 2000
    cold start, which writes the startup record under the same option. The driver's restart from a
    saved state (``--state0`` at whole year ``t0``, the case's own start kept) is MALI's restart at
    that instant, so it writes the records MALI's restart writes. The pre-fix arm
    (``_PARENT_RESTART``'s `solver/mali/output.py`, executed from its source) wrote the startup
    record on the restart and, from a saved state, labelled it the case's start and rang ``output``
    and ``restart`` at the first step.

    Args:
        frame: The case's writer statics, initial thickness and active packages.
        monkeypatch: pytest's monkeypatch fixture.
    """
    st, _h0, _ = frame
    mali = _malis_restart_and_cold_clocks(monkeypatch)

    ours = _assert_ours_are_malis_records(mali, st)

    _assert_the_parent_misses_the_restart(mali, ours, st)


def _answer_the_parents_newer_build_calls(mp: pytest.MonkeyPatch) -> None:
    """Answer the parent's two calls into names that left with the newer MALI build.

    The parent's writer asks `solver.mali.fields` whether the case books the newer build's grounded
    budget, which it read as ``grounded_budget_rule == 'dynamic_fringe'`` with ``'any_floating'``
    where the configuration has no such field, so False on every configuration here; and it passes
    that answer to `solver.mali.registry.resolve_members` as ``newer``, whose overlay it selects.
    Each is answered as the parent answered it: False, and the members without the overlay.

    Args:
        mp: The monkeypatch the parent's arm runs under.
    """
    from jaxmali.solver.mali import fields, registry

    resolve = registry.resolve_members

    def resolve_without_the_overlay(*args: object, newer: bool = False, **kw: object) -> tuple:
        assert newer is False, "the parent selected the newer build's overlay"
        return resolve(*cast("Any", args), **cast("Any", kw))

    mp.setattr(fields, "newer_budget", lambda _st: False, raising=False)
    mp.setattr(registry, "resolve_members", resolve_without_the_overlay)


def _assert_the_parent_misses_the_restart(
    mali: types.SimpleNamespace, ours: types.SimpleNamespace, st: "Statics"
) -> None:
    """Assert the parent's writer writes a startup record on a restart.

    Args:
        mali: MALI's restart and cold-start clocks and paths.
        ours: Our writer's records on the restart and the cold start.
        st: The writer's statics.
    """
    import sys
    import types

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / _PARENT_RESTART
        / "src/jaxmali/solver/mali/output.py.txt"
    ).read_text()
    pre = types.ModuleType("_output_at_parent")
    sys.modules[pre.__name__] = pre
    try:
        with pytest.MonkeyPatch.context() as mp:
            _answer_the_parents_newer_build_calls(mp)
            exec(compile(src, f"output.py@{_PARENT_RESTART}", "exec"), pre.__dict__)
            pre_r = _stream_records(pre, (mali.r2008, "2008-01-01_00:00:00"), mali.steps_r, st)
            pre_d = _stream_records(pre, (_CASE, "2000-01-01_00:00:00"), mali.steps_r, st)
            pre_c = _stream_records(pre, (_CASE, "2000-01-01_00:00:00"), mali.steps_c, st)
    finally:
        sys.modules.pop(pre.__name__, None)
    extra_r = float(sum(len(v) for v in pre_r.values()) - sum(len(v) for v in ours.ours_r.values()))
    extra_d = float(sum(len(v) for v in pre_d.values()) - sum(len(v) for v in ours.ours_r.values()))
    print(
        f"MALI's 2008 restart: globalStats {mali.mali_r}; ours {ours.ours_r['globalStatsOutput']};"
        f" the pre-fix arm {pre_r['globalStatsOutput']}"
        f" ({extra_r:.0f} records MALI does not write);"
        f" from a saved state the pre-fix arm writes {extra_d:.0f} more: output {pre_d['output']},"
        f" restart {pre_d['restart']}"
    )
    assert pre_c == ours.ours_c, "a cold start's records are the parent's"
    assert pre_r["globalStatsOutput"][0][1] == "2008-01-01_00:00:00"
    assert extra_r > BAND_EXACT, extra_r
    assert extra_d > BAND_EXACT, extra_d


def _assert_ours_are_malis_records(
    mali: types.SimpleNamespace, st: "Statics"
) -> types.SimpleNamespace:
    """Assert our writer's records on a restart and a cold start are MALI's.

    Args:
        mali: MALI's restart and cold-start clocks and paths.
        st: The writer's statics.

    Returns:
        ``ours_c``, ``ours_r``, by name.
    """
    import inspect

    from jaxmali.solver.mali import output as out

    ours_r = _stream_records(
        out, (mali.r2008, "2008-01-01_00:00:00"), mali.steps_r, st, restart=True
    )
    ours_d = _stream_records(
        out, (_CASE, "2000-01-01_00:00:00"), mali.steps_r, st, t0_s=8 * 31_536_000
    )
    ours_w = _stream_records(
        out, (_CASE, "2000-01-01_00:00:00"), mali.steps_r, st, then_clock=252_288_000
    )
    # the writer sets the clock at its first step's head, before the startup record
    host = inspect.getsource(out.RunWriter.host_step)
    assert host.index("self.manager.set_clock(") < host.index("self._write_startup(at)")
    ours_c = _stream_records(out, (_CASE, "2000-01-01_00:00:00"), mali.steps_c, st)
    flux_r = [
        ("output_flux_all_timesteps_%d.nc" % y, x)
        for y in (2008, 2009)
        for x in mali.xt(mali.mr, "output_flux_all_timesteps_%d.nc" % y)
    ]
    flux_c = [
        ("output_flux_all_timesteps_%d.nc" % y, x)
        for y in (2000, 2001)
        for x in mali.xt(mali.m2000, "output_flux_all_timesteps_%d.nc" % y)
    ]
    assert [x for _, x in ours_r["globalStatsOutput"]] == mali.mali_r, ours_r["globalStatsOutput"]
    assert ours_r["output_flux"] == flux_r, ours_r["output_flux"]
    assert [x for _, x in ours_r["output"]] == ["2009-01-01_00:00:00"], ours_r["output"]
    assert ours_d == ours_r and ours_w == ours_r, (ours_d, ours_w, ours_r)
    assert [x for _, x in ours_c["globalStatsOutput"]] == mali.mali_c, ours_c["globalStatsOutput"]
    assert ours_c["output"] == [
        ("output_state_2000.nc", x) for x in mali.xt(mali.m2000, "output_state_2000.nc")
    ], ours_c["output"]
    assert ours_c["output_flux"] == flux_c, ours_c["output_flux"]
    return types.SimpleNamespace(ours_c=ours_c, ours_r=ours_r)


def _malis_restart_and_cold_clocks(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Read MALI's restart and cold-start ``globalStats`` clocks, skipping without them.

    Args:
        monkeypatch: pytest's monkeypatch fixture.

    Returns:
        ``m2000``, ``mali_c``, ``mali_r``, ``mr``, ``r2008``, ``steps_c``, ``steps_r``, ``xt``, by
        name.
    """
    from netCDF4 import Dataset, chartostring

    from jaxmali.core.config import case_config_from_template
    from jaxmali.solver.mali import fields

    r2008 = os.path.join(_REF, "production", "hist_08_mali_r2008")
    m2000 = os.path.join(_CASE, "output", "mali_2000")
    mr = os.path.join(_CASE, "output", "mali_r2008")
    if not all(os.path.exists(p) for p in (r2008, os.path.join(mr, "globalStats.nc"), m2000)):
        pytest.skip("MALI's hist_08 2008 restart or 2000 cold start is not staged")

    def xt(*f: str) -> list[str]:
        with Dataset(os.path.join(*f)) as d:
            return [x.strip() for x in chartostring(np.asarray(d["xtime"][:]))]

    monkeypatch.setattr(fields, "provide", lambda *a, **k: None)
    mali_r = xt(mr, "globalStats.nc")
    mali_c = xt(m2000, "globalStats.nc")
    assert case_config_from_template(r2008).do_restart
    assert not case_config_from_template(_CASE).do_restart
    # the mechanism acting in MALI's own output: the cold start's startup record, none on restart
    assert mali_c[0] == "2000-01-01_00:00:00" and mali_r[0] != "2008-01-01_00:00:00", (
        mali_c,
        mali_r,
    )
    steps_r, steps_c = mali_r, mali_c[1:]
    return types.SimpleNamespace(
        m2000=m2000,
        mali_c=mali_c,
        mali_r=mali_r,
        mr=mr,
        r2008=r2008,
        steps_c=steps_c,
        steps_r=steps_r,
        xt=xt,
    )


def test_a_RESTARTs_clock_and_initial_extent_are_MALIs_own_restart() -> None:
    """On MALI's own restart.

    A restart reads the ``restart`` stream alone (``mpas_li_core.F:177-185``), from the stream's
    file at the start: the production case's 2008 restart reads ``rst.2008-01-01.nc``, which its
    2000 run wrote, beside the 2000 grid. That file's ``simulationStartTime`` is the 2000 run's, and
    ``daysSinceStart`` counts from it (``:324-342``). The initial ice extent, ``cellMask`` bit 1, is
    the one the restart carries (``mpas_li_mask.F:246-252``). The oracle is MALI's 2008-2009 run
    from that restart: its ``simulationStartTime``, its ``daysSinceStart`` and its bit 1 on every
    record of every file. The writer's values come from the record's time alone, so the per-record
    ``t_s`` is the record's xtime less the case's start. On the pre-fix tree the restart read the
    2000 grid's ``input`` pool, which carries no ``simulationStartTime``: it wrote 2008 and counted
    from it, 2,920 days off on every record. Bit 1 agrees on both trees here (the 2000 grid's
    thickness is the 2000 extent); a fixture whose restart extent differs from its grid's separates
    them.
    """
    import glob

    from netCDF4 import Dataset

    from jaxmali.core.config import case_config_from_template
    from jaxmali.mesh.io import initial_thickness_from_grid
    from jaxmali.solver.mali import fields
    from jaxmali.solver.mali.output import xtime_to_seconds

    case = os.path.join(_REF, "production", "hist_08_mali_r2008")
    mr = os.path.join(_CASE, "output", "mali_r2008")
    files = sorted(glob.glob(os.path.join(mr, "*.nc")))
    if not os.path.exists(os.path.join(case, "rst.2008-01-01.nc")) or not files:
        pytest.skip("JAXMALI_REFERENCE_DIR not set, or MALI's hist_08 2008 restart is not staged")
    st = fields.statics_from_case(
        case,
        case_config_from_template(case),
        initial_thickness=initial_thickness_from_grid(os.path.join(case, "landice_grid.nc")),
    )
    t0 = xtime_to_seconds(st.start_time)
    out: dict[str, Any] = {
        "start": st.start_time,
        "ours": fields.sim_start(st, cast("Record", None)),
        # the pre-fix tree has no offset: 0, so its arm runs to the asserts
        "origin days": getattr(st, "days_origin_s", 0.0) / 86400.0,
        "files": {},
    }
    for f in files:
        with Dataset(f) as d:
            d.set_auto_mask(False)
            v = d.variables
            if "daysSinceStart" not in v:
                continue
            _book_the_files_restart_clock(f, out, st, t0, v)
    from jaxmali.runtime.records import artifacts_dir

    d = cast("Any", os.path.join(artifacts_dir()))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "mali_r2008_restart_clock.json"), "w") as fh:
        import json

        json.dump(out, fh, indent=1)
    assert out["start"] == "2008-01-01_00:00:00", out  # the stream clock's origin: the case's start
    # it can fail: the restart's start is 2,920 days after the origin MALI counts from, on every
    # record of MALI's run (two globalStats records, four output files of one record each)
    assert out["origin days"] == 2920.0, out
    assert len(out["files"]) == 5 and sum(r["records"] for r in out["files"].values()) == 6, out
    assert sum(r.get("bit 1 records equal", 0) for r in out["files"].values()) == 4, out
    for r in out["files"].values():
        assert r["simulationStartTime"] == out["ours"] == "2000-01-01_00:00:00", out
        assert r["max |daysSinceStart - MALI's|"] == 0.0, out
        assert r.get("bit 1 records equal", r["records"]) == r["records"], out


def _book_the_files_restart_clock(f: str, out: dict, st: "Statics", t0: float, v: dict) -> None:
    """Book one MALI output file's clock and initial-extent records.

    Args:
        f: The MALI output file's name.
        out: The verdict, its ``files`` entry booked into.
        st: The writer's statics.
        t0: The restart's start, in seconds.
        v: The file's variables.
    """
    from jaxmali.solver.mali import fields
    from jaxmali.solver.mali.output import xtime_to_seconds

    xt = [bytes(x).decode().strip("\x00 ") for x in np.asarray(v["xtime"][:])]
    days = np.asarray(v["daysSinceStart"][:], np.float64)
    ours = [
        float(
            fields.days(
                st,
                fields.Record(
                    t_s=float(xtime_to_seconds(x) - t0),
                    xtime=x,
                    deltat_s=0.0,
                    state={},
                    u_cells=None,
                    books=None,
                ),
            )
        )
        for x in xt
    ]
    row = {
        "records": len(xt),
        "simulationStartTime": np.asarray(v["simulationStartTime"][:])
        .tobytes()
        .decode()
        .strip("\x00 "),
        "max |daysSinceStart - MALI's|": float(np.max(np.abs(np.asarray(ours) - days))),
    }
    if "cellMask" in v:
        b1 = (np.asarray(v["cellMask"][:]) & 1) != 0
        row["bit 1 records equal"] = int(sum(np.array_equal(r, st.initial_extent) for r in b1))
    out["files"][os.path.basename(f)] = row
