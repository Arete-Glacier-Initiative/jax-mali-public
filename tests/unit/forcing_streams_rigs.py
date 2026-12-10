"""The forcing streams' test fixtures: the files, streams, twin and rule rigs the rows read.

Each builder writes MALI-format forcing files on a reference mesh, opens the stream a case
declares on them, and returns the processes or fields a row steps through; the helpers read
back what a step applied.
"""

import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.streams import InputStream
from jaxmali.forcing.streams import (
    ClockedField,
    ForcingStream,
)

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.core.state import ModelState
    from jaxmali.forcing.streams import StepMeanField
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory
    from jaxmali.parameterizations.surface import LapsedField

DAY = 86400


START = "2005-01-01_00:00:00"


def noleap_stamp(day: int) -> str:
    """A noleap stamp ``day`` days after START (inside 2005).

    Args:
        day: Days after the start.

    Returns:
        The stamp, in MPAS's ``YYYY-MM-DD_hh:mm:ss`` form.
    """
    cum = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)
    m = max(i for i in range(12) if cum[i] <= day)
    return f"2005-{m + 1:02d}-{day - cum[m] + 1:02d}_00:00:00"


def write_forcing_file(
    path: Path,
    values: np.ndarray | list,
    stamps: list[str] | None = None,
    var: str = "sfcMassBal",
) -> str:
    """Write a forcing file of records over the cells, with their ``xtime`` stamps where given.

    Args:
        path: The file to write.
        values: The records, one row per record and one column per cell.
        stamps: Each record's ``xtime`` stamp, or None for a file with no time stamps.
        var: The variable the records are written as.

    Returns:
        The file's path.
    """
    import netCDF4

    values = np.asarray(values, dtype=np.float64)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", values.shape[-1])
        ds.createDimension("StrLen", 64)
        ds.createVariable(var, "f8", ("Time", "nCells"))[:] = values
        if stamps is not None:
            x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            for i, st in enumerate(stamps):
                x[i, :] = np.array(list(st.ljust(64)), dtype="S1")
    return str(path)


def smb_stream(
    path: str,
    interval: str,
    reference: str = "",
    name: str = "ismip6_smb",
    var: str = "sfcMassBal",
) -> InputStream:
    """The input stream a case declares on a forcing file: one variable at an input interval.

    Args:
        path: The forcing file.
        interval: The stream's ``input_interval``.
        reference: The stream's ``reference_time``, empty for none.
        name: The stream's name.
        var: The variable the stream reads.

    Returns:
        The stream.
    """
    return InputStream(
        name=name,
        path=path,
        variables=(var,),
        input_interval=interval,
        reference_time=reference,
    )


def resting_twin(tmp_path: Path) -> "tuple[Mesh, tuple, ModelState]":
    """The model-level fixture: a 30-cell mesh at rest, continuity with a clocked uniform SMB.

    The SMB's records 1..6 are at days 0, 5, 12, 20, 30, 40, on a 10-day grid on day 3 + 10k, and
    the continuity is composed with the step-end read.

    Args:
        tmp_path: The directory the SMB's file is written in.

    Returns:
        The mesh, the composed processes and the start state.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.model import compose

    days = [0, 5, 12, 20, 30, 40]
    mesh = synthetic_planar_mesh(6, 5)
    vals = np.arange(1.0, 7.0)[:, None] * np.ones(mesh.n_cells)
    p = write_forcing_file(tmp_path / "smb.nc", vals, [noleap_stamp(d) for d in days])
    s = ForcingStream(
        smb_stream(p, "0000-00-10_00:00:00", "2005-01-04_00:00:00"),
        START,
        span_s=200 * DAY,
    )
    smb = ClockedField(s, jnp.asarray(vals), 0)
    procs = compose(
        conservation=(
            continuity_process(smb_fn=cast("Callable[[jax.Array], jax.Array] | None", smb)),
        ),
        reads=(s,),
    )
    state0 = ModelState(
        H=jnp.full(mesh.n_cells, 100.0),
        u_edge=jnp.zeros(mesh.n_edges),
        forcing_clock=jnp.zeros(1),
    )
    return mesh, procs, state0


def applied_smb_rate(traj: "Trajectory", state0: "ModelState", dts_days: list[int]) -> np.ndarray:
    """The thickness rate each step applied, read off the trajectory's first cell.

    Args:
        traj: The forward's trajectory.
        state0: The state the forward started from.
        dts_days: Each step's length in days.

    Returns:
        Each step's thickness change over its length, in m/yr.
    """
    h = np.concatenate([[float(state0.H[0])], np.asarray(traj.observed)[:, 0]])
    return np.diff(h) / (np.asarray(dts_days) * DAY / SECONDS_PER_YEAR)


def monthly_records(tmp_path: Path, n_cells: int) -> tuple[ForcingStream, np.ndarray, np.ndarray]:
    """Twelve noleap monthly records of 2005 at the month starts, on a monthly grid from the start.

    Each month's value is distinct (``(m + 1)^2``): the stream MALI's force interval steps.

    Args:
        tmp_path: The directory the records' file is written in.
        n_cells: The cell count.

    Returns:
        The stream, the records' values and the months' lengths [d].
    """
    cum = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    vals = (np.arange(12.0) + 1.0)[:, None] ** 2 * np.ones(n_cells)
    p = write_forcing_file(tmp_path / "months.nc", vals, [noleap_stamp(d) for d in cum])
    s = ForcingStream(smb_stream(p, "0000-01-00_00:00:00"), START, span_s=400 * DAY)
    return s, vals, np.diff(np.append(cum, 365))


def step_and_read(
    mesh: "Mesh",
    proc: Callable[..., "ModelState"],
    read: Callable[..., "ModelState"],
    h0: float,
    dts_days: list,
) -> tuple[np.ndarray, jnp.ndarray]:
    """The step and its step-end read, in the order `model.compose` runs them.

    The SMB each step applies is read off the thickness it adds (no flow, no bed: the source is
    applied raw).

    Args:
        mesh: The mesh.
        proc: The continuity process.
        read: The streams' step-end read (`model.forcing_read`).
        h0: The uniform start thickness [m].
        dts_days: The steps [d].

    Returns:
        The SMB each step applies, one row a step, and the final thickness.
    """
    from jaxmali.core.state import ModelState

    state = ModelState(
        H=jnp.full(mesh.n_cells, h0),
        u_edge=jnp.zeros(mesh.n_edges),
        forcing_clock=jnp.zeros(1),
    )
    t, out = 0.0, []
    for d in dts_days:
        dt = d * DAY / SECONDS_PER_YEAR
        h = state.H
        state = read(mesh, None, proc(mesh, None, state, None, dt, t), None, dt, t)
        out.append(np.asarray((state.H - h) / dt))
        t += dt
    return np.asarray(out), state.H


def _lapsed(base: ClockedField, n: int) -> "LapsedField":
    """A lapse-corrected field on ``base``: a static −6.5 K/km rate, a zero reference, a 100 m bed.

    The correction is then the same nonzero number on every cell of a 50 m column.

    Args:
        base: The field the correction is added to.
        n: The cell count.

    Returns:
        The lapse-corrected field.
    """
    from jaxmali.parameterizations.surface import LapsedField

    return LapsedField(
        base=base,
        rate=lambda t: jnp.full(n, -0.0065),
        reference=jnp.zeros(n),
        bed_topography=jnp.full(n, 100.0),
        rho_ice=910.0,
        rho_ocean=1028.0,
    )


def stream_schedules(lens: np.ndarray) -> tuple[list, list]:
    """MALI's schedule (each step a month, ending on the grid) and each month in two parts.

    Args:
        lens: The months' lengths [d].

    Returns:
        The two schedules' steps [d].
    """
    return list(lens), [p for d in lens for p in (15, d - 15)]


def build_the_lapsed_smb_and_its_step_mean(tmp_path: Path) -> types.SimpleNamespace:
    """Build the lapse-corrected SMB and its step mean; assert the default traces no ``dt``.

    Args:
        tmp_path: The directory the records' files are written in.

    Returns:
        ``corr``, ``lapsed``, ``lens``, ``read``, ``st0``, ``v``, ``vals``, by name.
    """
    import jax

    from jaxmali.core.state import ModelState, forcing_at
    from jaxmali.forcing.streams import StepMeanField, step_mean_field
    from jaxmali.model import forcing_read

    n = 3
    s, vals, lens = monthly_records(tmp_path, n)
    f = ClockedField(s, jnp.asarray(vals), 0)
    lapsed = _lapsed(f, n)
    v = cast("LapsedField", step_mean_field(lapsed))
    assert isinstance(v.base, StepMeanField) and v.rate is lapsed.rate  # a static rate as is
    read = forcing_read((s,))
    st0 = ModelState(H=jnp.full(n, 50.0), u_edge=jnp.zeros(1), forcing_clock=jnp.zeros(1))
    j0 = str(jax.make_jaxpr(lambda x: forcing_at(x, lapsed, 0.1))(st0))
    j1 = str(jax.make_jaxpr(lambda x: forcing_at(x, lapsed, 0.1, 0.2))(st0))
    assert j0 == j1, "the default's lapse-corrected field reads the step's dt"
    corr = np.asarray(lapsed.correction(st0, 0.0))
    assert np.all(corr != 0.0)
    return types.SimpleNamespace(
        corr=corr, lapsed=lapsed, lens=lens, read=read, st0=st0, v=v, vals=vals
    )


def build_the_air_temperature_fields(tmp_path: Path) -> types.SimpleNamespace:
    """Build the air temperatures and their boundary's step means; assert the default reads no dt.

    Args:
        tmp_path: The directory the records' files are written in.

    Returns:
        ``f_t``, ``lapsed``, ``lens``, ``n``, ``read``, ``s``, ``st0``, ``temp``, ``v_l``, ``v_t``,
        by name.
    """
    import jax

    from jaxmali.conservation.energy import surface_boundary_air_temperature
    from jaxmali.core.state import ModelState, forcing_at
    from jaxmali.forcing.streams import StepMeanField, step_mean_field
    from jaxmali.model import forcing_read

    n = 3
    s, _, lens = monthly_records(tmp_path, n)
    # cell 0 above the melting point in January and February, the others below
    temp = np.array([[275.0 + m, 250.0 + 2 * m, 240.0 - m] for m in range(12)])
    temp[2:, 0] = 260.0
    f_t = ClockedField(s, jnp.asarray(temp), 0)
    v_t = step_mean_field(f_t, law=surface_boundary_air_temperature)
    assert isinstance(v_t, StepMeanField) and v_t.law_values is not None
    lapsed = _lapsed(f_t, n)
    v_l = cast("LapsedField", step_mean_field(lapsed, law=surface_boundary_air_temperature))
    assert isinstance(v_l.base, StepMeanField) and v_l.rate is lapsed.rate
    read = forcing_read((s,))
    st0 = ModelState(H=jnp.full(n, 50.0), u_edge=jnp.zeros(1), forcing_clock=jnp.zeros(1))
    j0 = str(jax.make_jaxpr(lambda x: forcing_at(x, f_t, 0.1))(st0))
    j1 = str(jax.make_jaxpr(lambda x: forcing_at(x, f_t, 0.1, 0.2))(st0))
    assert j0 == j1, "the default's clocked field reads the step's dt"
    return types.SimpleNamespace(
        f_t=f_t,
        lapsed=lapsed,
        lens=lens,
        n=n,
        read=read,
        s=s,
        st0=st0,
        temp=temp,
        v_l=v_l,
        v_t=v_t,
    )


def build_the_tracer_smb(lens: np.ndarray, s: ForcingStream) -> tuple:
    """Build the SMB the new ice's tracer weighs by, and the months' bounds [d].

    Args:
        lens: The months' lengths [d].
        s: The monthly stream.

    Returns:
        ``(cum, v_smb)``.
    """
    from jaxmali.forcing.streams import step_mean_field

    smb_vals = np.array([[1e-5 * (m % 3 + 1), 1e-5 * (0.3 * m - 1.0), -1e-5] for m in range(12)])
    v_smb = step_mean_field(ClockedField(s, jnp.asarray(smb_vals), 0))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    return cum, v_smb


def split_the_step_over_its_intervals(
    dt: float, st: "ModelState", t: float, v_smb: "StepMeanField", v_t: "StepMeanField"
) -> types.SimpleNamespace:
    """Split a step that crosses intervals over its records, asserting the shares sum to one.

    Args:
        dt: The step [a].
        st: The state at the step's start.
        t: The step's start [a].
        v_smb: The SMB's step mean.
        v_t: The air temperature boundary's step mean.

    Returns:
        ``acc``, ``per``, ``w``, by name.
    """
    from jaxmali.core.state import forcing_parts

    inside, _rec, sh, per = forcing_parts(st, v_t, t, dt)
    assert np.isclose(float(np.sum(sh)), 1.0) and not bool(inside)
    acc = np.maximum(np.asarray(forcing_parts(st, v_smb, t, dt)[3]), 0.0)
    w = np.asarray(sh)
    return types.SimpleNamespace(acc=acc, per=per, w=w)


def assert_the_tracer_is_its_hand_sum(
    acc: np.ndarray, bc: np.ndarray, per: jnp.ndarray, tr: np.ndarray, w: np.ndarray
) -> None:
    """Assert the tracer is its hand sum, and the column's value where nothing accumulates.

    Args:
        acc: Each record's accumulation over the step.
        bc: The step's boundary, the column's value.
        per: Each record's boundary.
        tr: The tracer.
        w: Each record's share of the step.
    """
    den = w @ acc
    hand = np.where(den > 0, (w @ (acc * np.asarray(per))) / np.where(den > 0, den, 1), bc)
    np.testing.assert_allclose(tr, hand, rtol=1e-14)
    assert tr[2] == bc[2], "a cell with no accumulation takes the column's value"


def assert_the_tracer_inside_an_interval_is_the_column(
    n: int, s: ForcingStream, st0: "ModelState", v_t: "StepMeanField"
) -> None:
    """Assert that inside one interval the new ice's tracer is the column's value, bitwise.

    Args:
        n: The cell count.
        s: The monthly stream.
        st0: The start state.
        v_t: The air temperature boundary's step mean.
    """
    from jaxmali.conservation.energy import accumulation_weighted_air_temperature
    from jaxmali.core.state import forcing_parts
    from jaxmali.forcing.streams import step_mean_field

    smb = cast("StepMeanField", step_mean_field(ClockedField(s, jnp.ones((12, n)), 0)))
    air = jnp.asarray([271.0, 252.0, 230.0])
    dt = 10.0 * DAY / SECONDS_PER_YEAR
    tr = accumulation_weighted_air_temperature(
        forcing_parts(st0, v_t, 0.0, dt), forcing_parts(st0, smb, 0.0, dt), air
    )
    assert np.array_equal(np.asarray(tr), np.asarray(air))


def build_the_runoff_fields(tmp_path: Path) -> types.SimpleNamespace:
    """Build the runoff records and their face-melt factor's step mean; check the inverse.

    Args:
        tmp_path: The directory the records' files are written in.

    Returns:
        ``alpha``, ``f_q``, ``lens``, ``read``, ``runoff``, ``st0``, ``v_q``, by name.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.streams import StepMeanField, step_mean_field
    from jaxmali.model import forcing_read
    from jaxmali.parameterizations.melt import runoff_factor, runoff_of_factor

    n, alpha = 3, 0.39
    s, _, lens = monthly_records(tmp_path, n)
    # zero from April to November on cell 0, everywhere positive on cell 1, none on cell 2
    runoff = np.array([[3e-5 * (m in (0, 1, 2, 11)), 1e-5 * (m + 1), 0.0] for m in range(12)])
    f_q = ClockedField(s, jnp.asarray(runoff), 0)
    v_q = step_mean_field(
        f_q,
        law=lambda r: runoff_factor(r, alpha),
        inverse=lambda m: runoff_of_factor(m, alpha),
    )
    assert isinstance(v_q, StepMeanField) and v_q.law_values is not None
    fac = np.asarray(runoff_factor(jnp.asarray(runoff), alpha))
    np.testing.assert_allclose(
        np.asarray(runoff_factor(runoff_of_factor(jnp.asarray(fac), alpha), alpha)),
        fac,
        rtol=1e-14,
    )
    read = forcing_read((s,))
    st0 = ModelState(H=jnp.full(n, 50.0), u_edge=jnp.zeros(1), forcing_clock=jnp.zeros(1))
    return types.SimpleNamespace(
        alpha=alpha, f_q=f_q, lens=lens, read=read, runoff=runoff, st0=st0, v_q=v_q
    )


def read_rig(
    tmp_path: Path, n_rec: int = 30, m: int = 24
) -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray]:
    """The read form's rig: three monthly streams over a 3-year run, each field built held and read.

    The streams are an SMB with exact and negative zeros, an air temperature either side of 0 °C and
    a runoff zero on half the cells; the run's last six grid intervals hold the file's last record.

    Args:
        tmp_path: The directory the streams' files are written in.
        n_rec: The records in each file.
        m: The cell count.

    Returns:
        The held and the read fields by variable, the steps' starts and lengths [a], and an offset
        on each cell.
    """
    import netCDF4

    from jaxmali.forcing.streams import RecordSource, field_series, step_blocks

    rig = _draw_the_read_rig_records(m, n_rec)
    for i, (var, vals) in enumerate(
        (
            ("sfcMassBal", rig.smb),
            ("surfaceAirTemperature", rig.sat),
            ("ismip6Runoff", rig.run),
        )
    ):
        p = str(tmp_path / f"{var}.nc")
        with netCDF4.Dataset(p, "w") as ds:
            ds.createDimension("Time", None)
            ds.createDimension("nCells", m)
            ds.createDimension("StrLen", 64)
            ds.createVariable(var, "f4", ("Time", "nCells"))[:] = vals
            x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            for k, st in enumerate(rig.stamps):
                x[k, :] = np.array(list(st.ljust(64)), dtype="S1")
        s = ForcingStream(
            smb_stream(p, "0000-01-00_00:00:00", name=var, var=var),
            START,
            span_s=rig.span,
        )
        first, n = s.window.start, s.window.stop - s.window.start
        ki, kr = step_blocks(s, first, n, rig.bound)
        rig.held[var] = ClockedField(
            s, jnp.asarray(rig.conv[var](field_series(p, var, s.window))), i, first
        )
        rig.read[var] = ClockedField(
            s, None, i, first, RecordSource(p, var, s.window, rig.conv[var], kr, ki)
        )
    dts = rig.rng.uniform(DAY, rig.bound, 40)
    dts[::5], dts[::7] = rig.bound, 3 * DAY
    ts = np.concatenate([[0.0], np.cumsum(dts)[:-1]])
    keep = ts + dts < rig.span - DAY
    return (
        rig.held,
        rig.read,
        ts[keep] / SECONDS_PER_YEAR,
        dts[keep] / SECONDS_PER_YEAR,
        rig.rng.normal(0, 1e-6, m),
    )


def _draw_the_read_rig_records(m: int, n_rec: int) -> types.SimpleNamespace:
    """Draw the read rig's records, their stamps and unit conversions, its span and step bound.

    Args:
        m: The cell count.
        n_rec: The records in each file.

    Returns:
        ``bound``, ``conv``, ``held``, ``read``, ``rng``, ``run``, ``sat``, ``smb``, ``span``,
        ``stamps``, by name.
    """
    rng = np.random.default_rng(1)
    stamps = [f"{2005 + k // 12:04d}-{k % 12 + 1:02d}-01_00:00:00" for k in range(n_rec)]
    smb = rng.normal(0, 1e-5, (n_rec, m))
    smb[:, :4], smb[:, 4:6] = 0.0, -0.0
    sat = 263.0 + 15.0 * rng.standard_normal((n_rec, m))
    run = np.abs(rng.normal(0, 1e-6, (n_rec, m)))
    run[:, : m // 2] = 0.0
    conv = {
        "sfcMassBal": lambda x: x / 910.0 * SECONDS_PER_YEAR,
        "surfaceAirTemperature": lambda x: x,
        "ismip6Runoff": lambda x: x,
    }
    span, bound = 3 * 365 * DAY, 6307200.0  # f8's config_max_adaptive_timestep
    held, read = cast("tuple[dict[Any, Any], dict[Any, Any]]", ({}, {}))
    return types.SimpleNamespace(
        bound=bound,
        conv=conv,
        held=held,
        read=read,
        rng=rng,
        run=run,
        sat=sat,
        smb=smb,
        span=span,
        stamps=stamps,
    )
