"""MALI's ``timeAveraging`` accumulator in the stream writer: its inputs and its Registry members.

MALI keeps a dt-weighted running mean of its step fields (`mpas_li_time_average_coupled.F:106-182`)
and zeroes it at the clock's start (`mpas_li_core.F:391`). The row drives a real `StreamManager`
through a literal step and holds the wiring: the books the accumulator's inputs read, and the
struct's members as MALI's Registry holds them.
"""

import pathlib
import types
from typing import TYPE_CHECKING

import numpy as np
import pytest

from jaxmali.core.streams import OutputStream
from jaxmali.solver.mali import fields, output, registry

if TYPE_CHECKING:
    from typing import Any

RHO = 910.0
N = 5
SRC = [src for _, src, _ in output.AVERAGED]
MONTHS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]  # noleap
#: the struct's members a record holds: the accumulated time, the accumulator's means, and the
#: member neither of MALI's routines sets
MEMBERS = ("timeAccumulatedCoupled", *(m for m, _, _ in output.AVERAGED), "avgBareIceAblation")


def _statics(interval: "str | None", n: int = N) -> fields.Statics:
    cfg = types.SimpleNamespace(rho_ice=RHO, budget_closure_rule="mali")
    opts: dict[str, Any] = {"config_write_output_on_startup": True}
    if interval is not None:
        opts["config_timeaveraging_interval"] = interval
    return fields.Statics(
        config=cfg,
        area_cell=np.ones(n),
        dv_edge=np.ones(3),
        cells_on_edge=np.zeros((3, 2), np.int64),
        bed=np.zeros(n),
        layer_fractions=np.ones(1),
        mask_adjacency=None,
        initial_extent=np.ones(n, bool),
        edge_projection=None,
        grid_field=lambda name: None,
        options=opts,
        start_time="2008-01-01_00:00:00",
    )


def _stream() -> OutputStream:
    return OutputStream(
        name="output",
        type="output",
        immutable=False,
        filename_template="out/o_$Y.nc",
        filename_interval="0001-00-00_00:00:00",
        reference_time="2008-01-01_00:00:00",
        output_interval="0001-00-00_00:00:00",
        precision="double",
        members=(("var", "xtime", ""), ("var_struct", "timeAveraging", "")),
    )


def _steps(years: int, seed: int = 7) -> list[tuple[int, int, dict[str, np.ndarray]]]:
    """Monthly steps from 2008-01-01.

    Args:
        years: The years of steps.
        seed: The fields' random seed.

    Returns:
        Each step's end and its dt (s), and its eight literal fields.
    """
    rng = np.random.default_rng(seed)
    out, t = [], 0
    for _ in range(years):
        for d in MONTHS:
            dt = d * 86400
            t += dt
            out.append((t, dt, {s: rng.normal(size=N) for s in SRC}))
    return out


def _feed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each record's state the averaged inputs the writer reads.

    Args:
        monkeypatch: Sets the provider.
    """
    real = fields.provide
    monkeypatch.setattr(
        fields,
        "provide",
        lambda name, st, rec: rec.state[name] if name in SRC else real(name, st, rec),
    )


def _drive(
    m: output.StreamManager, steps: list[tuple[int, int, dict[str, np.ndarray]]], t0_s: int
) -> None:
    """Write the startup record and each step's through a stream manager.

    Args:
        m: The stream manager.
        steps: Each step's end and dt (s), after 2008-01-01, and its fields.
        t0_s: The clock's start, in seconds after 2008-01-01.
    """
    sec0 = output.xtime_to_seconds("2008-01-01_00:00:00")
    m.write(
        fields.Record(
            t_s=float(t0_s),
            xtime=output.seconds_to_xtime(sec0 + t0_s),
            deltat_s=0.0,
            state={},
            u_cells=None,
            books=None,
            startup=True,
        )
    )
    for t, dt, f in steps:
        m.write(
            fields.Record(
                t_s=float(t),
                xtime=output.seconds_to_xtime(sec0 + t),
                deltat_s=float(dt),
                state=f,
                u_cells=None,
                books={},
            )
        )


def _files(out_dir: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Read back the files a run wrote.

    Args:
        out_dir: The run's directory.

    Returns:
        Each file's variables, by the file's stem.
    """
    import netCDF4

    files = {}
    for path in sorted(out_dir.rglob("*.nc")):
        with netCDF4.Dataset(path) as ds:
            files[path.stem] = {v: np.asarray(ds[v][:]) for v in ds.variables if v != "xtime"}
    return files


def _run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    interval: str | None,
    steps: list[tuple[int, int, dict[str, np.ndarray]]],
    *,
    t0_s: int = 0,
) -> tuple[output.StreamManager, dict[str, dict[str, np.ndarray]]]:
    """Run the steps through a real `StreamManager` on the literal fields; read its files back.

    Args:
        tmp_path: The run's directory.
        monkeypatch: Makes the step fields the literal ones.
        interval: The averaging interval as the namelist spells it, or None to leave it unset.
        steps: The steps, as `_steps` makes them.
        t0_s: The clock's start, in seconds after 2008-01-01.

    Returns:
        The stream manager, and each file's variables by its stem.
    """
    _feed(monkeypatch)
    m = output.StreamManager(
        (_stream(),),
        frozenset(),
        _statics(interval).options,
        _statics(interval),
        str(tmp_path),
        "2008-01-01_00:00:00",
        t0_s=t0_s,
    )
    _drive(m, steps, t0_s)
    return m, _files(tmp_path)


def _misses(got: dict[str, np.ndarray], k: int, a: dict, record: str) -> dict[str, int]:
    """Each member's cells where a written record is not MALI's, bitwise.

    Args:
        got: A file's variables.
        k: The record in the file.
        a: The bank's arrays.
        record: MALI's record in the bank.

    Returns:
        The count of cells off MALI's, by member.
    """
    return {n: int(np.sum(np.ravel(got[n][k]) != np.ravel(a[f"{record}.{n}"]))) for n in MEMBERS}


def test_the_accumulator_reads_its_inputs_BOOKS_and_the_REGISTRY_holds_its_members(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The accumulator reads its inputs' books, and MALI's Registry holds its members.

    Wiring: a stream carrying `timeAveraging` opens the books its inputs read (the applied rates'
    column, the calving, the face melt); MALI's Registry (fab1754df31's, the stored one) holds the
    struct's six members in its order, and refuses a member and a stream it lacks
    (``avgSMBFlux``, ``minmesh``), as MALI refuses a stream naming what it lacks. Can fail: an
    accumulator input with no provider, a member out of the Registry's order, the struct gaining a
    member the stored Registry lacks.

    Args:
        tmp_path: The run's directory.
        monkeypatch: Makes the step fields the literal ones.
    """
    m, _ = _run(tmp_path, monkeypatch, "'0001-00-00_00:00:00'", _steps(1)[:1])
    assert {
        "sfcMassBalApplied",
        "basalMassBalApplied",
        "thicknessBeforeContinuity",
        "calvingThickness",
        "faceMeltingThickness",
    } <= m.needs()
    bank6 = (
        "timeAccumulatedCoupled",
        "avgCalvingFlux",
        "avgFaceMeltFlux",
        "avgFloatingBMBFlux",
        "avgBareIceAblation",
        "avgBareIceAblationApplied",
    )
    s = OutputStream(
        name="output",
        type="output",
        immutable=False,
        filename_template="o.nc",
        members=(("var_struct", "timeAveraging", ""),),
    )
    assert registry.resolve_members(s, frozenset()) == bank6
    assert registry.struct_members("timeAveraging") == bank6
    with_minmesh = OutputStream(
        name="output",
        type="output",
        immutable=False,
        filename_template="o.nc",
        members=(("var_struct", "timeAveraging", ""), ("stream", "minmesh", "")),
    )
    with pytest.raises(KeyError, match="minmesh"):
        registry.resolve_members(with_minmesh, frozenset())
    with pytest.raises(KeyError, match="not a variable of MALI's Registry"):
        registry.resolve_members(
            OutputStream(
                name="o",
                type="output",
                immutable=False,
                filename_template="o.nc",
                members=(("var", "avgSMBFlux", ""),),
            ),
            frozenset(),
        )
    assert {src for _, src, _ in output.AVERAGED} <= set(fields.PROVIDERS)
