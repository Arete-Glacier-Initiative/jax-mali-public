"""The forcing-stream rule (`forcing/streams.py`): when MALI reads a forcing stream's records.

`fast`, 0 solves, on literal inputs. MALI reads a forcing stream at initialisation (an
``initial_only`` stream exactly at the start, a recurring one latest-before it) and at the end of
every step whose interval ``(t_n, t_{n+1}]`` holds a point of the stream's alarm grid ``R + k·I``
(`mpas_li_core.F:148-212`, `:489-502`; `mpas_timekeeping.F:854-963`). The record in force during
a step is the latest at or before the stream's last read time, clock state the model carries
(`ModelState.forcing_clock`).
"""

import inspect
import types
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
from forcing_streams_rigs import (
    DAY,
    START,
    applied_smb_rate,
    assert_the_tracer_inside_an_interval_is_the_column,
    assert_the_tracer_is_its_hand_sum,
    build_the_air_temperature_fields,
    build_the_lapsed_smb_and_its_step_mean,
    build_the_runoff_fields,
    build_the_tracer_smb,
    monthly_records,
    noleap_stamp,
    read_rig,
    resting_twin,
    smb_stream,
    split_the_step_over_its_intervals,
    step_and_read,
    stream_schedules,
    write_forcing_file,
)

from jaxmali.core.config import Config
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.streams import forcing_stream_census
from jaxmali.forcing.streams import (
    ClockedField,
    ForcingStream,
    alarm_grid,
    parse_interval,
    stamp_seconds,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    import jax

    from jaxmali.core.state import ModelState
    from jaxmali.inversion.study import ExperimentConfig
    from jaxmali.mesh.mesh import Mesh


def test_the_ALARM_GRID_is_MPASs_R_plus_kI_in_whole_noleap_seconds() -> None:
    """The alarm grid is MPAS's ``R + k·I`` in whole noleap seconds.

    The grid against MPAS's own arithmetic, hand-computed: a 10-day interval anchored on the 4th
    (days 3, 13, ...; the start off the grid), a monthly one at the start (on it), a 2-month one
    anchored on the 16th (Nov 16, Jan 16, Mar 16), and a 91 d 6 h one. The row fails on a grid
    anchored at the start instead of the reference, a 30-day month, or a leap day.
    """
    assert stamp_seconds("2005-03-01_00:00:00") - stamp_seconds(START) == 59 * DAY
    assert parse_interval("0000-01-00_00:00:00") == (1, 0)
    assert parse_interval("0001-00-00_00:00:00") == (12, 0)
    assert parse_interval("0000-00-91_06:00:00") == (0, 91 * DAY + 6 * 3600)
    g = alarm_grid("2005-01-04_00:00:00", "0000-00-10_00:00:00", START, -30 * DAY, 30 * DAY)
    np.testing.assert_array_equal(g // DAY, [-27, -17, -7, 3, 13, 23])
    g = alarm_grid(START, "0000-01-00_00:00:00", START, -40 * DAY, 100 * DAY)
    np.testing.assert_array_equal(g // DAY, [-31, 0, 31, 59, 90])
    g = alarm_grid("2005-01-16_00:00:00", "0000-02-00_00:00:00", START, -60 * DAY, 80 * DAY)
    np.testing.assert_array_equal(g // DAY, [-46, 15, 74])
    g = alarm_grid(START, "0000-00-91_06:00:00", START, 0, 366 * DAY)
    np.testing.assert_array_equal(g, np.arange(5) * (91 * DAY + 6 * 3600))
    with pytest.raises(NotImplementedError, match="mixes months"):
        parse_interval("0000-01-05_00:00:00")
    with pytest.raises(NotImplementedError, match="after the 28th"):
        alarm_grid("2005-01-30_00:00:00", "0000-01-00_00:00:00", START, 0, 100 * DAY)


def test_the_INITIAL_READ_takes_MALIs_record_or_REFUSES_where_MALI_errors(
    tmp_path: Path,
) -> None:
    """The initial read takes MALI's record, or refuses where MALI errors.

    The initial read's three ``initial_only`` cases: no xtime (record 1), an exact record (that
    record), and xtime with no record at the start (MALI's exact read errors); and the recurring
    one: latest-before the start, refused when the first record is after it or when the grid holds
    the start with no record there. The row fails on record 0 taken where MALI reads another, or a
    run MALI refuses accepted.

    Args:
        tmp_path: A temporary directory.
    """
    span = 400 * DAY
    two = [[1.0, 1.0], [2.0, 2.0]]
    p = write_forcing_file(tmp_path / "a.nc", two)
    assert ForcingStream(smb_stream(p, "initial_only"), START, span_s=span).initial_record == 0
    p = write_forcing_file(tmp_path / "b.nc", two, ["2004-12-01_00:00:00", START])
    assert ForcingStream(smb_stream(p, "initial_only"), START, span_s=span).initial_record == 1
    p = write_forcing_file(tmp_path / "c.nc", two, ["2004-12-01_00:00:00", "2005-02-01_00:00:00"])
    with pytest.raises(ValueError, match="EXACT"):
        ForcingStream(smb_stream(p, "initial_only"), START, span_s=span)
    # a restart reads initial_only fields from the restart file: one record is what it holds,
    # several are refused
    one = ForcingStream(
        smb_stream(
            write_forcing_file(tmp_path / "d.nc", [[3.0, 3.0]], ["1999-01-01_00:00:00"]),
            "initial_only",
        ),
        START,
        span_s=span,
        do_restart=True,
    )
    assert one.initial_record == 0 and one.static
    with pytest.raises(NotImplementedError, match="restart"):
        ForcingStream(smb_stream(p, "initial_only"), START, span_s=span, do_restart=True)
    # recurring: latest-before the start (records 2004-12-01, 2005-02-01; a grid off the start)
    s = ForcingStream(
        smb_stream(p, "0000-00-10_00:00:00", "2005-01-04_00:00:00"), START, span_s=span
    )
    assert s.initial_record == 0 and not s.static
    late = write_forcing_file(
        tmp_path / "e.nc", two, ["2005-01-02_00:00:00", "2005-02-01_00:00:00"]
    )
    with pytest.raises(ValueError, match="finds none"):
        ForcingStream(
            smb_stream(late, "0000-00-10_00:00:00", "2005-01-04_00:00:00"),
            START,
            span_s=span,
        )
    # a monthly grid on the start rings at init: MALI's exact read needs a record there
    with pytest.raises(ValueError, match="EXACT read of a ringing stream"):
        ForcingStream(smb_stream(p, "0000-01-00_00:00:00"), START, span_s=span)


def test_a_step_CROSSING_TWO_grid_points_reads_ONCE_latest_before_its_END(
    tmp_path: Path,
) -> None:
    """A step crossing two grid points reads once, latest-before its end.

    Grid days 3, 13, 23, 33, 43; records at days 0, 5, 12, 20, 30, 40. The step (31, 45] crosses 33
    and 43 and is one read at 45, which takes day 40 directly; (4, 8] crosses nothing; (21, 23] ends
    on a point and rings. The row fails on one read per grid point, a read at the grid point instead
    of the step end, or a half-open interval on the wrong side.

    Args:
        tmp_path: A temporary directory.
    """
    days = [0, 5, 12, 20, 30, 40]
    p = write_forcing_file(
        tmp_path / "r.nc",
        np.arange(1.0, 7.0)[:, None] * [1.0, 1.0],
        [noleap_stamp(d) for d in days],
    )
    s = ForcingStream(
        smb_stream(p, "0000-00-10_00:00:00", "2005-01-04_00:00:00"),
        START,
        span_s=80 * DAY,
    )

    def crossed(a: float, b: float) -> bool:
        return bool(s.crossed(cast("jax.Array", a * DAY), cast("jax.Array", b * DAY)))

    assert crossed(0, 4) and not crossed(4, 8) and crossed(21, 23) and crossed(31, 45)
    assert not crossed(23, 31)
    assert int(s.record_index(45 * DAY)) == 5 and int(s.record_index(44 * DAY)) == 5
    assert int(s.record_index(39 * DAY)) == 4 and int(s.record_index(99 * DAY)) == 5


def test_the_rule_HOLDS_only_the_records_its_window_REACHES(tmp_path: Path) -> None:
    """A clocked field holds only the records its window reaches.

    A forcing file can hold hundreds of annual records (GB of thermal forcing) where a run reaches a
    few, so a clocked field holds a window. Twelve annual records 1998-2009 (Jan 1), a 2005 start, a
    grid reaching 2007-01-01: the window is 2005 .. 2007 (the start's record to the latest before
    the grid's end), and a clocked field holds those three and reads each at its own read time. The
    row fails on the whole file held, a window starting at record 0, or an offset dropped (2006 read
    as 2005).

    Args:
        tmp_path: A temporary directory.
    """
    years = range(1998, 2010)
    p = write_forcing_file(
        tmp_path / "ann.nc",
        np.asarray([[float(y)] * 2 for y in years]),
        [f"{y}-01-01_00:00:00" for y in years],
    )
    s = ForcingStream(smb_stream(p, "0001-00-00_00:00:00"), START, span_s=2 * 365 * DAY)
    assert s.window == slice(7, 10), s.window
    vals = np.asarray([[float(y)] * 2 for y in years])[s.window]
    f = ClockedField(s, jnp.asarray(vals), 0, s.window.start)
    for tau, year in (
        (0, 2005),
        (364 * DAY, 2005),
        (365 * DAY, 2006),
        (730 * DAY, 2007),
    ):
        assert float(f.at(tau)[0]) == year, (tau, float(f.at(tau)[0]))


def test_the_SCAN_applies_the_rule_at_its_OWN_step_ends_and_the_interval_DECIDES(
    tmp_path: Path,
) -> None:
    """The scans apply the rule at their own step ends, and the interval decides.

    The twin row: the prescribed scan (MALI's own schedule mode) and the fixed-dt scan apply the
    record the rule selects at their own step ends, read off the thickness each step adds and the
    clock each step leaves. Hand-computed: steps (days) 4,4,4,9,2,8,14,1 apply 1,1,1,1,4,4,4,6; a
    rule reading latest-before the step start, with no interval, would apply 1,1,2,3,4,4,4,6, so the
    interval demonstrably decides. The row fails on a read before the step's physics (the record in
    force one step early), a clock not carried, or a read every step.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.model import forward

    mesh, procs, state0 = resting_twin(tmp_path)
    cfg = Config(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        effective_pressure_max=1.0e12,
        default_flow_param_a=3.17e-24,
        flow_law_exponent=3.0,
        thermal_thickness=0.0,
        use_glp=True,
        restore_calving_front=False,
        restore_prevent_retreat=False,
        zero_smb_over_bare_land=False,
        remove_icebergs=False,
        remove_small_islands=False,
        # the prescribed schedule closes one forcing interval: its 46 days
        adaptive_force_interval=46 * DAY / SECONDS_PER_YEAR,
    )

    def obs(m: "Mesh", s: "ModelState") -> tuple[jnp.ndarray, jnp.ndarray | None]:
        return (s.H, s.forcing_clock)

    d = [4, 4, 4, 9, 2, 8, 14, 1]
    traj = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        dts=np.asarray(d) * DAY / SECONDS_PER_YEAR,
        observe=lambda m, s: s.H,
    )
    np.testing.assert_allclose(
        applied_smb_rate(traj, state0, d), [1, 1, 1, 1, 4, 4, 4, 6], rtol=1e-10
    )
    clocks = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        dts=np.asarray(d) * DAY / SECONDS_PER_YEAR,
        observe=obs,
    ).observed[1]
    np.testing.assert_array_equal(np.asarray(clocks)[:, 0] / DAY, [4, 4, 4, 21, 23, 23, 45, 45])
    # the fixed-dt scan: 8 steps of 4 days read at 4, 16, 24 (grid 3, 13, 23)
    fixed = forward(
        mesh,
        cfg,
        state0,
        None,
        procs,
        dt=4 * DAY / SECONDS_PER_YEAR,
        n_steps=8,
        observe=lambda m, s: s.H,
    )
    np.testing.assert_allclose(
        applied_smb_rate(fixed, state0, [4] * 8), [1, 1, 1, 1, 3, 3, 4, 4], rtol=1e-10
    )


def test_the_STREAM_CENSUS_refuses_what_the_rule_does_not_reproduce(
    tmp_path: Path,
) -> None:
    """The stream census refuses what the rule does not reproduce.

    The configuration half of the census: a field on two input streams, on a ``none`` or
    ``final_only`` stream, from a time-templated file, or on an input stream with no interval; and
    `streams_from_template` reads only ``type="input"`` streams: an output stream listing the melt
    (a core-MALI case's per-step stream) is not where MALI reads it, and an ``input;output`` stream
    carrying a forcing field is refused. The row fails on a refusal missing, or an output stream
    taken as the melt input.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.core.streams import streams_from_template

    a = smb_stream("/x/a.nc", "0000-01-00_00:00:00")
    with pytest.raises(NotImplementedError, match="listed by 2 input streams"):
        forcing_stream_census((a, smb_stream("/x/b.nc", "initial_only", name="other")), where="c")
    for iv, msg in (
        ("none", "never reads"),
        ("final_only", "only at the stop"),
        ("", "refuses"),
    ):
        with pytest.raises(NotImplementedError, match=msg):
            forcing_stream_census((smb_stream("/x/a.nc", iv),), where="c")
    with pytest.raises(NotImplementedError, match="time-templated"):
        forcing_stream_census((smb_stream("/x/smb_$Y.nc", "0001-00-00_00:00:00"),), where="c")
    forcing_stream_census((a,), where="c")  # one recurring stream per field: accepted

    head = """<streams>
<immutable_stream name="input" type="input" filename_template="grid.nc"
    input_interval="initial_only"/>
<stream name="ismip6_smb" type="input" filename_template="smb.nc"
    input_interval="0000-01-00_00:00:00" reference_time="2005-01-16_00:00:00">
    <var name="sfcMassBal"/>
</stream>
<stream name="ismip6_TF" type="input" filename_template="tf.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
</stream>
<stream name="ismip6_params" type="input" filename_template="par.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_basin"/>
</stream>
<stream name="floating_melt" type="input" filename_template="melt.nc"
    input_interval="0000-00-91_06:00:00">
    <var name="floatingBasalMassBal"/>
</stream>
"""
    out = """<stream name="output_fullstep" type="output" filename_template="out_$Y.nc"
    output_interval="0000-00-00_00:00:01">
    <var name="floatingBasalMassBal"/>
    <var name="sfcMassBal"/>
</stream>
"""
    (tmp_path / "streams.landice").write_text(head + out + "</streams>\n")
    got = streams_from_template(str(tmp_path))
    assert got["__floatingBasalMassBal__"] == str(tmp_path / "melt.nc")
    by = {s.name: s for s in got["__forcing_streams__"]}
    assert "output_fullstep" not in by
    assert by["ismip6_smb"].input_interval == "0000-01-00_00:00:00"
    assert by["ismip6_smb"].reference_time == "2005-01-16_00:00:00"
    assert by["input"].variables == () and by["floating_melt"].reference_time == ""
    both = out.replace('type="output"', 'type="input;output"')
    (tmp_path / "streams.landice").write_text(head + both + "</streams>\n")
    with pytest.raises(NotImplementedError, match="input;output"):
        streams_from_template(str(tmp_path))


def test_the_SMB_STEP_RULE_default_READS_and_window_mean_REDUCES_to_it_on_MALIs_schedule(
    tmp_path: Path,
) -> None:
    """`smb_step_rule`'s reduction row: ``window_mean`` reduces to the read on MALI's schedule.

    1. The default's program: the step's ``dt`` reaches `forcing_at`, which no default provider
       reads; `sources` traced with and without it is the same jaxpr text.
    2. The hard limit: on MALI's own schedule (each step a month, ending on the grid) and on any
       sequence that puts no grid point strictly inside a step (each month in two parts), the window
       mean is the read rule, thickness bitwise at every step.
    3. It acts where the default departs from MALI's month-long steps: at a 0.2 a step the read rule
       applies January, March, May, August and October, at 1/3 a January, May and September
       (hand-computed: step starts 0, 73, 146, 219, 292 and 0, 121.67, 243.33 days, each the record
       read at the end of the step before); the window mean applies the year's month-weighted mean
       to round-off, which is what MALI's month-long steps apply.

    The row fails on a mean over the wrong records, an interval split at the wrong instant, or a
    default that reads the dt.

    Args:
        tmp_path: A temporary directory.
    """
    smb_rig = _build_the_smb_rule_processes(tmp_path)
    assert smb_rig.j0 == smb_rig.j1, "the default's sources read the step's dt"
    # 2. MALI's schedule, and each month in two parts
    halves = [p for d in smb_rig.lens for p in (15, d - 15)]
    for dts in (list(smb_rig.lens), halves):
        a, ha = step_and_read(smb_rig.mesh, smb_rig.default, smb_rig.read, 50.0, dts)
        b, hb = step_and_read(smb_rig.mesh, smb_rig.variant, smb_rig.read, 50.0, dts)
        assert np.array_equal(a, b) and np.array_equal(np.asarray(ha), np.asarray(hb)), dts[:4]
    month_mean = float((smb_rig.vals[:, 0] * smb_rig.lens).sum() / 365)
    np.testing.assert_allclose(a[:, 0], np.repeat(smb_rig.vals[:, 0], 2), rtol=1e-12)
    # 3. the fixed steps
    for n, months in ((5, [0, 2, 4, 7, 9]), (3, [0, 4, 8])):
        dts = [365.0 / n] * n
        a, _ = step_and_read(smb_rig.mesh, smb_rig.default, smb_rig.read, 50.0, dts)
        b, _ = step_and_read(smb_rig.mesh, smb_rig.variant, smb_rig.read, 50.0, dts)
        np.testing.assert_allclose(a[:, 0], smb_rig.vals[months, 0], rtol=1e-12)
        np.testing.assert_allclose(b[:, 0].mean(), month_mean, rtol=1e-12)
        assert abs(a[:, 0].mean() / month_mean - 1.0) > 0.01, (
            n,
            a[:, 0].mean(),
            month_mean,
        )


def _build_the_smb_rule_processes(tmp_path: Path) -> types.SimpleNamespace:
    """Build the SMB rule's default and ``window_mean`` processes on twelve monthly records.

    Args:
        tmp_path: The directory the records' files are written in.

    Returns:
        ``default``, ``j0``, ``j1``, ``lens``, ``mesh``, ``read``, ``vals``, ``variant``, by name.
    """
    import jax

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.streams import StepMeanField
    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.model import forcing_read

    mesh = synthetic_planar_mesh(6, 5)
    s, vals, lens = monthly_records(tmp_path, mesh.n_cells)
    f = ClockedField(s, jnp.asarray(vals), 0)
    read = forcing_read((s,))
    default, variant = (
        continuity_process(smb_fn=cast("Callable[[jax.Array], jax.Array] | None", f)),
        continuity_process(
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", StepMeanField(f))
        ),
    )
    st = ModelState(
        H=jnp.full(mesh.n_cells, 50.0),
        u_edge=jnp.zeros(mesh.n_edges),
        forcing_clock=jnp.zeros(1),
    )
    j0 = str(jax.make_jaxpr(lambda x: cast("Any", default).sources(mesh, None, x, None, 0.1))(st))
    j1 = str(
        jax.make_jaxpr(lambda x: cast("Any", default).sources(mesh, None, x, None, 0.1, 0.2))(st)
    )
    return types.SimpleNamespace(
        default=default,
        j0=j0,
        j1=j1,
        lens=lens,
        mesh=mesh,
        read=read,
        vals=vals,
        variant=variant,
    )


def test_the_SMB_STEP_RULE_on_a_LAPSE_CORRECTED_SMB_REDUCES_to_the_read_and_corrects_each_record(
    tmp_path: Path,
) -> None:
    """The SMB step rule on a lapse-corrected SMB reduces to the read, and corrects each record.

    ``smb_step_rule = window_mean`` on the lapse rule's SMB
    (`parameterizations.surface.LapsedField`):

    1. The default's program: a lapse-corrected field read with the step's ``dt`` traces the jaxpr
       it traces without one.
    2. The hard limit: on MALI's schedule, and each month in two parts, the rule is the record in
       force plus the correction, bitwise.
    3. It acts: at 0.2 a and 1/3 a steps it is each record's share plus the step's correction,
       against a hand sum, and not the read rule.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.core.state import forcing_at

    lapse_rig = build_the_lapsed_smb_and_its_step_mean(tmp_path)
    for dts in stream_schedules(lapse_rig.lens):
        st, t = lapse_rig.st0, 0.0
        for d in dts:
            dt = d * DAY / SECONDS_PER_YEAR
            a, b = (
                forcing_at(st, lapse_rig.lapsed, t),
                forcing_at(st, lapse_rig.v, t, dt),
            )
            assert np.array_equal(np.asarray(a), np.asarray(b)), (t, dt)
            st = lapse_rig.read(None, None, st, None, dt, t)
            t += dt
    cum = np.concatenate([[0.0], np.cumsum(lapse_rig.lens)])
    for nstep in (5, 3):
        st, t = lapse_rig.st0, 0.0
        for _ in range(nstep):
            dt = 1.0 / nstep
            share = np.clip(
                np.minimum((t + dt) * 365.0, cum[1:]) - np.maximum(t * 365.0, cum[:-1]),
                0.0,
                None,
            )
            hand = share / share.sum() @ lapse_rig.vals + lapse_rig.corr
            got = np.asarray(forcing_at(st, lapse_rig.v, t, dt))
            np.testing.assert_allclose(got, hand, rtol=1e-14)
            assert not np.allclose(got, np.asarray(forcing_at(st, lapse_rig.lapsed, t)), rtol=1e-6)
            st = lapse_rig.read(None, None, st, None, dt, t)
            t += dt


def test_the_AIR_TEMPERATURE_STEP_RULE_REDUCES_to_the_read_and_averages_the_BOUNDARY(
    tmp_path: Path,
) -> None:
    """The air-temperature step rule reduces to the read, and averages the boundary, not the record.

    `sat_step_rule`'s reduction row, on literal records at 0 solves:

    1. The default's program: a step's ``dt`` reaching `forcing_at` moves no default provider; a
       clocked field's jaxpr is the same with and without it (the lapse-corrected one's is the SMB
       rule's row).
    2. The hard limit: on MALI's schedule (each step a month, or each month in two parts) the rule
       is the record in force, bitwise, with and without the lapse rule's correction.
    3. It acts, and on the law: at 0.2 a and 1/3 a steps it applies the month-weighted mean of the
       boundary ``min(T, 0 °C)`` against a hand sum; where a record is above the melting point the
       mean of the record gives another value (the boundary is nonlinear), so a rule averaging the
       record could not pass.
    4. The new ice's tracer (`energy.accumulation_weighted_air_temperature`): inside one interval
       the column's value bitwise; across intervals each interval's boundary for its share of the
       step's accumulation, against a hand sum; where nothing accumulates, the column's.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.conservation.energy import accumulation_weighted_air_temperature
    from jaxmali.core.state import forcing_at, forcing_parts

    air_rig = build_the_air_temperature_fields(tmp_path)
    for dts in stream_schedules(air_rig.lens):
        st, t = air_rig.st0, 0.0
        for d in dts:
            dt = d * DAY / SECONDS_PER_YEAR
            for f, v in ((air_rig.f_t, air_rig.v_t), (air_rig.lapsed, air_rig.v_l)):
                a, b = forcing_at(st, f, t), forcing_at(st, v, t, dt)
                assert np.array_equal(np.asarray(a), np.asarray(b)), (
                    type(f).__name__,
                    t,
                    dt,
                )
            st = air_rig.read(None, None, st, None, dt, t)
            t += dt
    # the SMB the tracer weighs by: cell 0 accumulates in every month, by different amounts; cell 1
    # ablates early and accumulates late; cell 2 always ablates
    cum, v_smb = build_the_tracer_smb(air_rig.lens, air_rig.s)
    fired = 0
    for nstep in (5, 3):
        st, t = air_rig.st0, 0.0
        for _ in range(nstep):
            dt = 1.0 / nstep
            share = np.clip(
                np.minimum((t + dt) * 365.0, cum[1:]) - np.maximum(t * 365.0, cum[:-1]),
                0.0,
                None,
            )
            share = share / share.sum()
            bc_hand = share @ np.minimum(air_rig.temp, 273.15)
            bc = np.asarray(forcing_at(st, air_rig.v_t, t, dt))
            np.testing.assert_allclose(bc, bc_hand, rtol=1e-14)
            if share[:2].sum() > 0 and share[2:].sum() > 0:
                naive = np.minimum(share @ air_rig.temp, 273.15)
                assert abs(naive[0] - bc_hand[0]) > 0.1, (t, naive, bc_hand)
                fired += 1
            # 4. the tracer
            tr = np.asarray(
                accumulation_weighted_air_temperature(
                    forcing_parts(st, air_rig.v_t, t, dt),
                    forcing_parts(st, v_smb, t, dt),
                    jnp.asarray(bc),
                )
            )
            parts = split_the_step_over_its_intervals(dt, st, t, v_smb, air_rig.v_t)
            assert_the_tracer_is_its_hand_sum(parts.acc, bc, parts.per, tr, parts.w)
            st = air_rig.read(None, None, st, None, dt, t)
            t += dt
    assert fired >= 1, "the boundary's control read no step crossing the melting point's months"
    # 4. inside one interval the tracer is the column's value, bitwise
    assert_the_tracer_inside_an_interval_is_the_column(
        air_rig.n, air_rig.s, air_rig.st0, air_rig.v_t
    )


def test_the_RUNOFF_STEP_RULE_REDUCES_to_the_read_and_averages_the_FACE_MELT_LAW(
    tmp_path: Path,
) -> None:
    """The runoff step rule reduces to the read, and averages the face-melt law, not the runoff.

    `runoff_step_rule`'s reduction row, on literal records at 0 solves:

    1. The hard limit: on MALI's schedule (each step a month, or each month in two parts) the rule
       is the record in force, bitwise.
    2. It acts, and on the law: at 0.2 a and 1/3 a steps the face melt at the rule's runoff is the
       month-weighted mean of the face melt's speed (``(A d q^α + B) TF^β``), against a hand sum;
       where the runoff is zero in some of a step's months the face melt at the step's mean runoff
       is another value (the law is nonlinear in q), so a rule averaging the record could not pass.
       The inverse round-trips its factor to round-off.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.core.state import forcing_at
    from jaxmali.parameterizations.melt import ismip6_face_melt_speed

    runoff_rig = build_the_runoff_fields(tmp_path)
    for dts in stream_schedules(runoff_rig.lens):
        st, t = runoff_rig.st0, 0.0
        for d in dts:
            dt = d * DAY / SECONDS_PER_YEAR
            a, b = (
                forcing_at(st, runoff_rig.f_q, t),
                forcing_at(st, runoff_rig.v_q, t, dt),
            )
            assert np.array_equal(np.asarray(a), np.asarray(b)), (t, dt)
            st = runoff_rig.read(None, None, st, None, dt, t)
            t += dt
    bed = jnp.asarray([-300.0, -500.0, -200.0])
    tf = jnp.asarray([1.5, 2.0, 0.5])
    law_kw = dict(
        sea_level=0.0,
        coefficient=3e-4,
        alpha=runoff_rig.alpha,
        intercept=0.15,
        beta=1.18,
        add_tf=0.0,
    )

    def speed(q: jnp.ndarray) -> np.ndarray:
        return np.asarray(ismip6_face_melt_speed(bed, q, tf, **law_kw))

    cum = np.concatenate([[0.0], np.cumsum(runoff_rig.lens)])
    fired = 0
    for nstep in (5, 3):
        st, t = runoff_rig.st0, 0.0
        for _ in range(nstep):
            dt = 1.0 / nstep
            share = np.clip(
                np.minimum((t + dt) * 365.0, cum[1:]) - np.maximum(t * 365.0, cum[:-1]),
                0.0,
                None,
            )
            share = share / share.sum()
            sp_hand = share @ np.stack([speed(jnp.asarray(r)) for r in runoff_rig.runoff])
            np.testing.assert_allclose(
                speed(forcing_at(st, runoff_rig.v_q, t, dt)), sp_hand, rtol=1e-13
            )
            if share[[0, 1, 2, 11]].sum() > 0 and share[3:11].sum() > 0:
                naive = speed(jnp.asarray(share @ runoff_rig.runoff))
                assert abs(naive[0] / sp_hand[0] - 1.0) > 1e-3, (t, naive, sp_hand)
                fired += 1
            st = runoff_rig.read(None, None, st, None, dt, t)
            t += dt
    assert fired >= 1, "the face melt's control read no step mixing runoff and dry months"


def test_the_READ_form_is_the_HELD_form_bitwise_in_every_consumer_and_holds_no_window(
    tmp_path: Path,
) -> None:
    """The read form is the held form bitwise in every consumer, and holds no window.

    A clocked field read per step from its file (`RecordSource`) gives the held form's bytes in
    every consumer: the record in force, the step mean, the step mean of a law, an offset (the lapse
    rule's correction) and the alarm-grid parts the new ice's tracer weighs. It does so inside a
    jitted, checkpointed scan under the model's own policy, and gives the same gradient where no
    state-dependent quantity enters per interval (the inversion case's SMB rule). It holds no window
    (``values`` is None, the step's block is 4 of the 30 records), reads each record from the file a
    bounded number of times, and its read is never a saved residual: the policy
    (`model.save_solver_callbacks`) saves every ``pure_callback``, so the read is its own primitive
    and is recomputed. The row fails on a block that misses a weighted record, a shifted index, a
    law applied to the mean, a read the policy saves per step, or a block the size of the window.

    Args:
        tmp_path: A temporary directory.
    """
    import jax
    from jax.ad_checkpoint import print_saved_residuals

    from jaxmali import model as M
    from jaxmali.conservation.energy import (
        accumulation_weighted_air_temperature,
        surface_boundary_air_temperature,
    )
    from jaxmali.forcing.streams import FORCING_RECORDS_PRIMITIVE, step_mean_field
    from jaxmali.parameterizations.melt import runoff_factor, runoff_of_factor

    held, read, ty, dty, off = read_rig(tmp_path)
    assert all(
        f.values is None and f.source.block == 4 and f.n_records == 30 for f in read.values()
    )

    def providers(f: dict) -> dict:
        return dict(
            smb=step_mean_field(f["sfcMassBal"]),
            sat=step_mean_field(f["surfaceAirTemperature"], law=surface_boundary_air_temperature),
            run=step_mean_field(
                f["ismip6Runoff"],
                law=lambda r: runoff_factor(r, 0.39),
                inverse=lambda q: runoff_of_factor(q, 0.39),
            ),
            at=f["sfcMassBal"],
        )

    def walk(p: dict, scale: jnp.ndarray, offset_terms: bool = True) -> tuple:
        def body(c: jnp.ndarray, x: tuple) -> tuple:
            t, dt = x
            d = dict(
                smb=p["smb"].step_mean(t, dt),
                run=p["run"].step_mean(t, dt),
                sat=p["sat"].step_mean(t, dt),
                at=p["at"].at(jnp.rint(t * SECONDS_PER_YEAR)),
            )
            v = jnp.sum(d["smb"] * scale) + jnp.sum(d["run"] * scale)
            if offset_terms:
                o = scale * jnp.asarray(off)
                d["smb_off"] = p["smb"].step_mean(t, dt, offset=o)
                d["acc"] = accumulation_weighted_air_temperature(
                    p["sat"].step_parts(t, dt),
                    p["smb"].step_parts(t, dt, offset=o),
                    d["sat"],
                )
                v = v + jnp.sum(d["smb_off"] * d["acc"])
            return c + v, d

        return jax.lax.scan(M.checkpointed(body), 0.0, (jnp.asarray(ty), jnp.asarray(dty)))

    ph, pr = providers(held), providers(read)
    (ch, dh), (cr, dr) = (
        jax.jit(lambda s: walk(ph, s))(1.0),
        jax.jit(lambda s: walk(pr, s))(1.0),
    )
    assert len(ty) >= 15, len(ty)
    for k in dh:
        assert np.asarray(dh[k]).tobytes() == np.asarray(dr[k]).tobytes(), k
    assert float(ch) == float(cr)
    g = [jax.jit(jax.grad(lambda s, p=p: walk(p, s, offset_terms=False)[0]))(1.0) for p in (ph, pr)]
    assert float(g[0]) == float(g[1]), g
    # the read is recomputed under grad, never saved; the policy is what would save a callback
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_saved_residuals(lambda s: walk(pr, s)[0], 1.0)
    assert buf.getvalue().strip() and "forcing_records" not in buf.getvalue()
    assert not M.save_solver_callbacks(type("P", (), {"name": FORCING_RECORDS_PRIMITIVE})())
    assert M.save_solver_callbacks(type("P", (), {"name": "pure_callback"})())
    # bounded file reads: each record a few times over the forward and the backward, not per step
    for f in read.values():
        assert 0 < f.source.records_read <= 4 * f.n_records, (
            f.source.var,
            f.source.records_read,
        )


def test_a_READ_field_REFUSES_a_step_past_its_block_and_the_HELD_spelling_is_SELECTABLE(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read field refuses a step past its block, and the held spelling is selectable.

    The read form's two declarations. A step longer than the case's bound reaches past the block (a
    200-day step against 73 days' 4 intervals): the read refuses, naming the held spelling, rather
    than weigh a block that misses records. The held spelling: ``JAXMALI_FORCING_RECORDS=held``
    builds the held window through `case_forcing`'s one resolver, ``read`` the source, and an
    unknown value raises. Its scope: ``read`` is the forwards' default; the caller's argument wins
    over nothing set, a caller disagreeing with a set override raises, and the driver passes
    ``held`` exactly when its walk takes a derivative (`--invert`, `--gradient`, an FD arm), through
    `Model.from_case` to `case_forcing`. The row fails on a silent short block, the override not
    read, or the inversion moved onto the read form.

    Args:
        tmp_path: A temporary directory.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import jax

    from jaxmali.forcing import streams as fs

    _, read, _, _, _ = read_rig(tmp_path)
    with pytest.raises(Exception, match="reaches past its block"):
        jax.block_until_ready(
            jax.jit(lambda t: read["sfcMassBal"].window_mean(t, t + 200 * DAY))(10.0 * DAY)
        )
    assert fs.FORCING_RECORDS_ENV == "JAXMALI_FORCING_RECORDS" and fs.FORCING_RECORDS[0] == "read"
    for value in fs.FORCING_RECORDS:
        monkeypatch.setenv(fs.FORCING_RECORDS_ENV, value)
        assert fs.forcing_records_spelling() == value
    monkeypatch.setenv(fs.FORCING_RECORDS_ENV, "stacked")
    with pytest.raises(ValueError, match="not one of"):
        fs.forcing_records_spelling()
    monkeypatch.delenv(fs.FORCING_RECORDS_ENV)
    assert fs.forcing_records_spelling() == "read" and fs.forcing_records_spelling("held") == "held"
    monkeypatch.setenv(fs.FORCING_RECORDS_ENV, "read")
    assert fs.forcing_records_spelling("read") == "read"
    with pytest.raises(ValueError, match="disagrees"):
        fs.forcing_records_spelling("held")
    with pytest.raises(ValueError, match="not one of"):
        fs.forcing_records_spelling("stacked")
    src = open(fs.__file__).read()
    body = src[src.index("def case_forcing(") :]
    assert "records = forcing_records_spelling(records)" in body and 'records == "read"' in body
    import os

    from jaxmali import model as jm

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert "forcing = case_forcing(cfg, records=forcing_records)" in open(jm.__file__).read()
    assert inspect.signature(jm.Model.from_case).parameters["forcing_records"].default is None
    from types import SimpleNamespace as NS

    from jaxmali.inversion.study import BackendConfig, model_options

    drv = (
        open(os.path.join(root, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(root, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(root, "src", "jaxmali", "runtime", "run.py")).read()
    )
    assert "**model_options(xcfg, study_backend)," in drv and "forcing_records" not in drv
    for invert, gradient, perturb, want in (
        (None, False, None, None),
        ("gauss-newton", False, None, "held"),
        (None, True, None, "held"),
        (None, False, 1e-3, "held"),
    ):
        x = NS(
            optimizer=NS(invert=invert),
            environment=NS(gradient=gradient, perturb=perturb),
            step=NS(fct_fluxes="fused"),
        )
        got = model_options(cast("ExperimentConfig", x), BackendConfig())
        assert got["forcing_records"] == want and got["fct_fluxes"] == "fused"
        assert set(got) <= set(inspect.signature(jm.Model.from_case).parameters)


def test_every_netCDF_call_a_HOST_CALLBACK_makes_holds_the_PROCESS_LOCK_which_SERIALISES_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every netCDF call a host callback makes holds the process lock, which serialises the calls.

    netCDF-C, and the HDF5 under it, is not thread-safe, and XLA:CPU runs a scan's independent host
    callbacks concurrently: unlocked reader threads on a case's forcing files crash within seconds
    (``NetCDF: HDF error``, then a segmentation fault). Every netCDF call a callback makes holds
    `runtime.NETCDF_LOCK`: two fields' reads (`RecordSource.host`, each missing its records) and the
    stream writer's step (`RunWriter.host_step`), entered from three threads at once, never overlap
    inside the file layer. The row fails on a read or the writer's step outside the lock, or two
    locks. The negative control: with the lock replaced by a no-op in both modules, the same three
    threads overlap.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import contextlib
    import threading
    import time
    from types import SimpleNamespace as NS

    from jaxmali import runtime
    from jaxmali.forcing import streams as fs
    from jaxmali.solver.mali import output as out

    assert fs.NETCDF_LOCK is runtime.NETCDF_LOCK and out.NETCDF_LOCK is runtime.NETCDF_LOCK
    state = {"in": 0, "max": 0, "slow": False}
    guard = threading.Lock()

    def file_call(*_a: object, **_k: object) -> None:
        with guard:
            state["in"] += 1
            state["max"] = max(state["max"], state["in"])
        if state["slow"]:
            time.sleep(0.15)
        with guard:
            state["in"] -= 1

    def fake_series(path: str, var: str, records: slice) -> np.ndarray:
        file_call()
        return np.ones((records.stop - records.start, 3))

    monkeypatch.setattr(fs, "field_series", fake_series)

    def run_three() -> int:
        state.update(max=0, slow=False)
        a = fs.RecordSource("a.nc", "sfcMassBal", slice(0, 12), lambda r: r, 2, 2)
        b = fs.RecordSource("b.nc", "ismip6Runoff", slice(0, 12), lambda r: r, 2, 2)
        writer = NS(
            timing={"to_host_s": 0.0, "startup_s": 0.0, "write_s": 0.0, "steps": 0},
            started=False,
            _write_startup=file_call,
            _pending=None,
            manager=NS(start_s=0, set_clock=lambda _s: None, drain=lambda: None),
            _STATE=("H",),
            _prev_H=None,
            _census_year=None,
        )
        writer.timing["host_step_s"] = 0.0
        state.update(max=0, slow=True)
        go = threading.Barrier(3)
        calls = (
            lambda: cast("Any", a.host)(4, True, size=2, finite=False),
            lambda: cast("Any", b.host)(6, True, size=2, finite=False),
            lambda: cast("Any", out.RunWriter.host_step)(
                cast("Any", writer), 0.0, 1.0, 1.0, {"H": np.zeros(3)}
            ),
        )
        threads = [threading.Thread(target=lambda c=c: (go.wait(), c())) for c in calls]
        [cast("Any", t).start() for t in threads]
        [cast("Any", t).join() for t in threads]
        assert a.records_read == 3 and b.records_read == 3 and writer.started, "a call missed"
        return state["max"]

    assert run_three() == 1, "two netCDF calls from host callbacks overlapped"
    # the negative control: the lock a no-op in both modules, the injection asserted to have
    # landed
    monkeypatch.setattr(fs, "NETCDF_LOCK", contextlib.nullcontext())
    monkeypatch.setattr(out, "NETCDF_LOCK", contextlib.nullcontext())
    assert fs.NETCDF_LOCK is not runtime.NETCDF_LOCK and out.NETCDF_LOCK is not runtime.NETCDF_LOCK
    assert run_three() >= 2, "the NC did not overlap: the row cannot see a missing lock"
