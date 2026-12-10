"""The forcing-stream rule: a case's forcing read as MALI reads it.

Every forcing is an input stream of the case's ``streams.landice``: its file, variables,
``input_interval`` and ``reference_time``, on `Config.forcing_streams` (`core.config.InputStream`,
read and censused by `core.config.streams_from_template`). MALI reads it on one path:

* at initialisation, an ``initial_only`` stream once, at exactly the start time: record 1 when its
  file has no seekable ``xtime`` (with MALI's warning), an error when it has one and no record at
  the start (`mpas_li_core.F:148-159`; `mpas_stream_manager.F:3522-3533`, `:3831-3841`);
* at initialisation, every recurring stream by a forced read of the latest record at or before the
  start (`mpas_li_core.F:166-212`), after the exact read where its alarm grid holds the start;
* at the end of each step, the clock already at t_{n+1}, every stream whose input alarm rings: the
  latest record at or before t_{n+1}, held piecewise constant (`mpas_li_core.F:489-502`).

The input alarm's grid is ``R + k·I``: ``I`` the interval, ``R`` the stream's ``reference_time``
(the start when absent; `xml_stream_parser.c:1323-1328`, `mpas_stream_manager.F:6237-6243`). It
rings at a step's end when a grid point lies in the step ``(t_n, t_{n+1}]``, and its reset moves it
to the latest point at or before t_{n+1} (`mpas_timekeeping.F:854-963`), so a stream is read at most
once a step. The record in force during a step is the latest record at or before the stream's last
read time (the start, or the end of the latest step that crossed a grid point), a quantity of the
step sequence, so the model carries it (`ModelState.forcing_clock`, advanced by `model.compose`'s
step-end read); this module is the rule as functions of time alone and takes no state.

Time is whole seconds since the case start on the case's calendar (`config_calendar_type`, 'noleap'
or 'gregorian', `core.calendar`), so a record and a step end are compared exactly.

:func:`case_forcing` is the reader `model.Model.from_case` calls: a field whose stream MALI reads
once (``initial_only``, or a single record, which every read returns) is a static field, through the
static readers and arithmetic (`forcing.smb.smb_provider_from_file`,
`forcing.thermal.ismip6_forcing_from_files`); a field of a recurring stream with several records is
a :class:`ClockedField` and the stream joins the clock. The rule clocks the fields MALI forces a run
with: the SMB, the ocean TF and the ``'file'`` melt, the air temperature and the lapse rule's two
rates; any other consumed field that varies in time is refused.

What the rule does not reproduce is refused with its reason (the census's file half;
`core.config.forcing_stream_census` is the configuration half): an interval mixing months with days,
a monthly grid anchored after the 28th, a recurring stream whose first record is after the start, an
exact read MALI would fail, a restart's multi-record ``initial_only`` stream (its record is in the
restart file, not the stream).

Under ``read`` (:data:`FORCING_RECORDS`, the default) a clocked field holds no records: each step
reads the block of records its span can reach from the file when the rule reads them
(:class:`RecordSource`, a keyed host read inside the one scan), so rank 0 holds a step's block and
not the run's window; ``held`` holds the window.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import math
import os
import threading
import types
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.extend.core as jex_core
import jax.numpy as jnp
import numpy as np
from jax.interpreters import mlir

from jaxmali.core.calendar import DAY, days_before, parse_interval, parse_stamp, stamp_seconds
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.streams import InputStream, forcing_stream_for
from jaxmali.runtime import NETCDF_LOCK

if TYPE_CHECKING:
    from collections.abc import Callable

    import netCDF4
    from jax.typing import ArrayLike

    from jaxmali.core.config import Config

#: the ISMIP6 law's per-cell parameters, read together from one stream
FORCING_PARAMS = ("ismip6shelfMelt_basin", "ismip6shelfMelt_gamma0", "ismip6shelfMelt_deltaT")

#: How a recurring stream's records reach the scan, a replaced spelling kept selectable. ``read``
#: (the default): each step reads the records its span can reach from the file when the rule reads
#: them (:class:`RecordSource`), so rank 0 holds a step's block, not the run's window. ``held``: the
#: window's records are constants of the scan, so rank 0's memory grows with the run.
#: :data:`FORCING_RECORDS_ENV` is the arm-level override. A field whose case states no step bound
#: (no adaptive step: a fixed step is the caller's argument), or whose step can reach every interval
#: of its grid, is held under both, since a block would be its window.
FORCING_RECORDS_ENV = "JAXMALI_FORCING_RECORDS"
FORCING_RECORDS = ("read", "held")


def forcing_records_spelling(records: "str | None" = None) -> str:
    """The forcing-records spelling in force.

    The caller's ``records``, else the declared override :data:`FORCING_RECORDS_ENV`, else ``read``;
    a caller that disagrees with a set override raises.

    ``read`` is the forwards' default: a long forward holds no window. A walk that takes a
    derivative passes ``held`` (the driver's `--invert`, `--gradient` and its FD arms).

    Args:
        records: The caller's forcing-records spelling, or None.

    Returns:
        The spelling: the caller's, else the override's, else ``read``.

    Raises:
        ValueError: If the caller's spelling disagrees with the override, or either is not a
            spelling.
    """
    env = os.environ.get(FORCING_RECORDS_ENV)
    for name, value in (("records", records), (FORCING_RECORDS_ENV, env)):
        if value is not None and value not in FORCING_RECORDS:
            raise ValueError(f"{name}={value!r} is not one of {FORCING_RECORDS}")
    if records is not None and env is not None and env != records:
        raise ValueError(
            f"the caller's records={records!r} disagrees with {FORCING_RECORDS_ENV}={env!r}"
        )
    return records or env or FORCING_RECORDS[0]


#: the read's primitive, named so the step checkpoint (`model.save_solver_callbacks`, which saves
#: every ``pure_callback``'s output) recomputes a step's block under ``grad`` instead of saving one
#: per step; the held form's records are constants of the scan and are never residuals. Its inputs
#: are integers (the block's first record, whether the step fits it), so it carries no tangent;
#: impl, abstract evaluation and lowering go through the callback, as the solver node's do
#: (`solver/diagnostic.py`).
FORCING_RECORDS_PRIMITIVE = "jaxmali_forcing_records"


def _records_impl(
    lo: "jax.Array", ok: "jax.Array", *, source: "RecordSource", size: int, finite: bool
) -> "jax.Array":
    return jax.pure_callback(
        functools.partial(source.host, size=size, finite=finite),
        jax.ShapeDtypeStruct((size, *source.shape), jnp.float64),
        lo,
        ok,
    )


_records_p = jex_core.Primitive(FORCING_RECORDS_PRIMITIVE)
_records_p.def_impl(_records_impl)
_records_p.def_abstract_eval(
    lambda lo, ok, *, source, size, finite: jax.core.ShapedArray((size, *source.shape), jnp.float64)
)
mlir.register_lowering(_records_p, mlir.lower_fun(_records_impl, multiple_results=False))


def alarm_grid(
    reference: str, interval: str, start: str, lo_s: int, hi_s: int, calendar: str = "noleap"
) -> np.ndarray:
    """The input alarm's grid ``R + k·I`` inside ``[lo_s, hi_s]``, in whole seconds since ``start``.

    The input alarm's grid ``R + k·I`` inside ``[lo_s, hi_s]``, in whole seconds since ``start``
    (int64, ascending), on ``calendar``. A monthly grid is the reference's day and time in every
    ``I``-th month: exact for a day of month at most 28, and refused past it (the calendar clamps
    such a day, and the rule does not reproduce the clamp).

    Args:
        reference: The stream's reference time.
        interval: The stream's input interval.
        start: The case's start time.
        lo_s: The first instant to cover [s since ``start``].
        hi_s: The last instant to cover [s since ``start``].
        calendar: The case's calendar.

    Returns:
        The grid points [s since ``start``], ascending, as int64.
    """
    months, seconds = parse_interval(interval)
    t_start = stamp_seconds(start, calendar)
    if seconds:
        r = stamp_seconds(reference, calendar) - t_start
        k: np.ndarray | int = np.arange(
            math.floor((lo_s - r) / seconds), math.ceil((hi_s - r) / seconds) + 1
        )
        pts: np.ndarray | list[int] = r + seconds * cast("np.ndarray", k).astype(np.int64)
    else:
        alarm_anchor = _alarm_anchor(reference, start)
        lo_m = alarm_anchor.lead + math.floor(lo_s / (31 * DAY)) - 1
        hi_m = alarm_anchor.lead + math.ceil(hi_s / (28 * DAY)) + 1
        pts = []
        for k in range(math.floor(lo_m / months) - 1, math.ceil(hi_m / months) + 2):
            total = 12 * alarm_anchor.ry + (alarm_anchor.rm - 1) + k * months
            y, m = total // 12, total % 12 + 1
            pts.append(
                (days_before(y, m, calendar) + alarm_anchor.rd - 1) * DAY
                + alarm_anchor.rs
                - t_start
            )
        pts = np.asarray(pts, dtype=np.int64)
    return cast("np.ndarray", pts)[
        (cast("np.ndarray", pts) >= lo_s) & (cast("np.ndarray", pts) <= hi_s)
    ]


def _alarm_anchor(
    reference: "str",
    start: "str",
) -> "types.SimpleNamespace":
    """The monthly alarm grid's anchor: the reference stamp's fields and the start's month lead.

    Args:
        reference: The stream's reference time.
        start: The case's start time.

    Returns:
        A namespace: ``lead``, the months from the reference stamp's month to the start's; ``rd``,
        the reference stamp's day; ``rm``, the reference stamp's month; ``rs``, the reference
        stamp's seconds into its day; ``ry``, the reference stamp's year.

    Raises:
        NotImplementedError: If the reference stamp's day is past the 28th, which the calendar
            clamps.
    """
    ry, rm, rd, rs = parse_stamp(reference)
    if rd > 28:
        raise NotImplementedError(
            f"reference_time {reference!r}: a monthly alarm grid anchored after the 28th is "
            "clamped by the calendar, which the forcing-stream rule does not reproduce"
        )
    sy, sm, _, _ = parse_stamp(start)
    lead = 12 * (sy - ry) + (sm - rm)  # months from the reference's month to the start's
    return types.SimpleNamespace(lead=lead, rd=rd, rm=rm, rs=rs, ry=ry)


def _stamps(ds: "netCDF4.Dataset") -> "list[str] | None":
    if "xtime" not in ds.variables:
        return None
    return [b"".join(np.ma.filled(r, b" ")).decode().strip() for r in ds["xtime"][:]]


class ForcingStream:
    """One input stream under MALI's rule.

    Its records' times and its alarm grid in whole seconds since the case start (``start``,
    `Config.start_time`), the record its initial read selects, whether a step crosses its grid, and
    the record at a read time. ``span_s`` is the last instant the grid must cover. ``do_restart`` is
    `config_do_restart`: a restart reads its ``initial_only`` fields from the restart file and runs
    no exact read (`mpas_li_core.F:148`).
    """

    def __init__(
        self,
        spec: InputStream,
        start: str,
        *,
        span_s: int,
        do_restart: bool = False,
        calendar: str = "noleap",
    ) -> None:
        """Read the stream's record times and lay out its alarm grid.

        Args:
            spec: The stream as ``streams.landice`` declares it.
            start: The case's start time.
            span_s: The last instant the grid must cover [s since ``start``].
            do_restart: ``config_do_restart``.
            calendar: The case's calendar.

        Raises:
            NotImplementedError: If the file has xtime records and the case states no start time, or
                the stream is initial_only with several records on a restart.
            ValueError: If the records are not strictly ascending, or the start has no record where
                MALI's read at the start needs one.
        """
        import netCDF4

        self.spec = spec
        self.name = spec.name
        iv = spec.input_interval
        self.recurring = iv != "initial_only"
        with netCDF4.Dataset(spec.path) as ds:
            self.n_records = int(ds.dimensions["Time"].size) if "Time" in ds.dimensions else 1
            stamps = _stamps(ds)
        if stamps is not None and not start:
            raise NotImplementedError(
                f"stream {self.name!r}: {spec.path} has xtime records and the case states no "
                "config_start_time to place them against"
            )
        t_start = stamp_seconds(start, calendar) if stamps is not None else 0
        self.record_s = (
            None
            if stamps is None
            else np.asarray([stamp_seconds(s, calendar) - t_start for s in stamps], dtype=np.int64)
        )
        if self.record_s is not None and not (np.diff(self.record_s) > 0).all():
            raise ValueError(f"{spec.path}: xtime records are not strictly ascending")
        self.grid_s = None
        if not self.recurring:
            self._read_initial(spec, start, do_restart)
            return
        months, seconds = parse_interval(iv)
        if self.record_s is None:
            # no seekable xtime: MALI reads record 1 at every read (`mpas_stream_manager.F:3831`)
            self.initial_record = 0
            return
        if self.record_s[0] > 0:
            raise ValueError(
                f"stream {self.name!r}: the first record of {spec.path} is "
                f"{self.record_s[0]} s after the start — MALI's latest-before read at the start "
                "finds none"
            )
        step = seconds if seconds else 31 * DAY * months
        self.grid_s = alarm_grid(
            spec.reference_time or start, iv, start, -2 * step, int(span_s), calendar
        )
        if not do_restart and np.any(self.grid_s == 0) and not np.any(self.record_s == 0):
            raise ValueError(
                f"stream {self.name!r}: its alarm grid holds the start and {spec.path} has no "
                "record there — MALI's initial EXACT read of a ringing stream errors"
            )
        self.initial_record = int(np.searchsorted(self.record_s, 0, side="right") - 1)

    def _read_initial(self, spec: InputStream, start: str, do_restart: bool) -> None:
        """Select an initial_only stream's record: the one at the start, which MALI reads exactly.

        Args:
            spec: The stream as ``streams.landice`` declares it.
            start: The case's start time.
            do_restart: ``config_do_restart``.

        Raises:
            NotImplementedError: If the stream has several records on a restart.
            ValueError: If the file has xtime records and none at the start.
        """
        # the initial read: exactly the start (MPAS reads at the exact time); no xtime -> record 1
        self.initial_record = 0
        if do_restart:
            if self.n_records > 1:
                raise NotImplementedError(
                    f"stream {self.name!r} is initial_only with {self.n_records} records and "
                    "the case is a restart (config_do_restart): MALI reads the field from the "
                    "restart file, whose record the stream does not say"
                )
        elif self.record_s is not None:
            hit = np.nonzero(self.record_s == 0)[0]
            if hit.size != 1:
                raise ValueError(
                    f"stream {self.name!r} is initial_only and {spec.path} has no record at "
                    f"the start {start} — MALI's initial read is EXACT and errors "
                    "(`mpas_stream_manager.F:3836-3839`)"
                )
            self.initial_record = int(hit[0])

    @property
    def static(self) -> bool:
        """Read once in effect.

        ``initial_only``, one record (every read returns it), or no xtime (every read returns record
        1).
        """
        return not self.recurring or self.n_records == 1 or self.record_s is None

    def crossed(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "jax.Array":
        """Whether the step ``(t_a_s, t_b_s]`` holds a grid point.

        MALI reads the stream at its end. Traced.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            Whether the step holds a grid point.
        """
        g = jnp.asarray(self.grid_s, dtype=jnp.float64)
        return jnp.searchsorted(g, t_b_s, side="right") > jnp.searchsorted(g, t_a_s, side="right")

    def record_index(self, tau_s: "float | jax.Array") -> "jax.Array":
        """The latest record at or before the read time ``tau_s``.

        The latest record at or before the read time ``tau_s`` (MALI's latest-before seek, holding
        the last record past the file's end). Traced.

        Args:
            tau_s: The read time [s since the case start].

        Returns:
            The record's index.
        """
        r = jnp.asarray(self.record_s, dtype=jnp.float64)
        return jnp.clip(jnp.searchsorted(r, tau_s, side="right") - 1, 0, r.shape[0] - 1)

    @property
    def window(self) -> slice:
        """The records a run reaches on the stream.

        The records a run reaches, from the one its initial read selects to the latest at or
        before the grid's last instant (``span_s``): the rule holds these and no others (a long
        stream may hold far more records than a run's window).
        """
        last = int(
            np.searchsorted(
                cast("np.ndarray", self.record_s), cast("np.ndarray", self.grid_s)[-1], side="right"
            )
            - 1
        )
        return slice(self.initial_record, max(last, self.initial_record) + 1)


def _intervals(
    stream: ForcingStream, first: int, n: int
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """A stream's field's intervals, as :meth:`ClockedField.intervals` gives them.

    :meth:`ClockedField.intervals` of a field of ``stream`` holding ``n`` records from
    ``first``.

    Args:
        stream: The input stream.
        first: The first record the field holds.
        n: The number of records the field holds.

    Returns:
        Each interval's opening and closing [s] and the record held over it.
    """
    g = np.asarray(stream.grid_s, dtype=np.float64)
    opening = np.unique(np.concatenate([[0.0], g[g > 0]]))
    closing = np.concatenate([opening[1:], [np.inf]])
    rec = np.searchsorted(cast("np.ndarray", stream.record_s), opening, side="right") - 1 - first
    return opening, closing, np.clip(rec, 0, n - 1)


def step_blocks(stream: ForcingStream, first: int, n: int, bound_s: float) -> "tuple[int, int]":
    """The most intervals and records one bounded step reaches on a stream's grid.

    ``(intervals, records)``: the most of each a step of at most ``bound_s`` seconds reaches on
    ``stream``'s grid. A step starting in interval ``i`` ends before ``i``'s closing plus the bound,
    so it overlaps the intervals opening before that, and the records they hold, which never
    outnumber them. Each at most its whole count.

    Args:
        stream: The input stream.
        first: The first record the field holds.
        n: The number of records the field holds.
        bound_s: The step bound [s].

    Returns:
        The most intervals and the most records one step reaches.
    """
    opening, closing, _ = _intervals(stream, first, n)
    ends = np.searchsorted(opening, closing + float(bound_s), side="left")
    span = int(np.max(ends - np.arange(opening.size)))
    return min(span, int(opening.size)), min(span, int(n))


class RecordSource:
    """One clocked field's records, read from its file when the rule reads them.

    ``window`` is the stream's (:attr:`ForcingStream.window`); ``convert`` maps the file's records
    ``(n, ...)`` to the consumer's units and layout (the held form's conversion, elementwise or a
    transpose, so a block's rows are the held window's bitwise). ``block`` / ``iblock`` are
    :func:`step_blocks`' records and intervals, the size of every step's block.

    :meth:`records` is the traced read (:data:`FORCING_RECORDS_PRIMITIVE`); :meth:`host` runs on the
    host under a lock (XLA:CPU dispatches independent callbacks concurrently) and touches no JAX. It
    keeps the last ``block + 2`` records (a step's neighbours share most of its block; a backward
    sweep re-reads its step's from the file), refuses a step that reaches past its block (a step
    longer than the case's bound), and under ``finite`` a non-finite record (the held form refuses
    its window's at build for a step rule, whose zero weight on one is not zero, `step_mean_field`).
    ``records_read`` counts the records read from the file.
    """

    def __init__(
        self,
        path: str,
        var: str,
        window: slice,
        convert: "Callable[[np.ndarray], np.ndarray]",
        block: int,
        iblock: int,
    ) -> None:
        """Hold the field's file and window; nothing is read until a step reads it.

        Args:
            path: The forcing file.
            var: The field's variable name.
            window: The stream's window of records.
            convert: The map from the file's records to the consumer's units and layout.
            block: The records in every step's block.
            iblock: The intervals in every step's block.
        """
        self.path, self.var, self.convert = path, var, convert
        self.start = int(window.start)
        self.n = int(window.stop) - int(window.start)
        self.block, self.iblock = int(block), int(iblock)
        self.capacity = self.block + 2
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self._lock = threading.Lock()
        self.records_read = 0
        self.finite_reads = False  # set by `step_mean_field`: a step rule's block is refused
        self.shape = tuple(self._read(0, 1).shape[1:])

    def _read(self, a: int, b: int) -> np.ndarray:
        # the file is read under the process's netCDF lock: this runs on XLA's callback threads,
        # beside the other fields' reads and the stream writer's step (`runtime.NETCDF_LOCK`)
        with NETCDF_LOCK:
            rows = field_series(self.path, self.var, slice(self.start + a, self.start + b))
        rows = np.asarray(self.convert(rows), dtype=np.float64)
        self.records_read += b - a
        for i, k in enumerate(range(a, b)):
            self.cache[k] = np.array(rows[i])
        return rows

    def host(
        self, lo: "np.ndarray | int", ok: "np.ndarray", *, size: int, finite: bool
    ) -> np.ndarray:
        """The records ``lo .. lo + size - 1`` of the window, ``(size, ...)`` float64.

        Args:
            lo: The block's first record.
            ok: Whether the step lies within its block.
            size: The number of records to read.
            finite: Whether a non-finite record is refused.

        Returns:
            The records, ``(size, ...)`` float64.

        Raises:
            ValueError: If the step reaches past its block, the records lie outside the window, or
                under ``finite`` a record is not finite.
        """
        lo = int(lo)
        if not bool(ok):
            raise ValueError(
                f"{self.var} ({self.path}): a step reaches past its block of {self.iblock} alarm "
                "intervals — it is longer than the case's step bound (config_max_adaptive_timestep)"
                f"; {FORCING_RECORDS_ENV}=held holds the window"
            )
        if lo < 0 or lo + size > self.n:
            raise ValueError(f"{self.var}: records {lo}..{lo + size - 1} outside 0..{self.n - 1}")
        with self._lock:
            want = range(lo, lo + size)
            missing = [k for k in want if k not in self.cache]
            if missing:
                self._read(min(missing), max(missing) + 1)
            for k in want:
                self.cache.move_to_end(k)
            out = np.stack([self.cache[k] for k in want])
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        if finite and not bool(np.isfinite(out).all()):
            raise ValueError(
                f"window_mean on {self.var} ({self.path}): records {lo}..{lo + size - 1} hold "
                "non-finite values, and a zero weight on them is not zero"
            )
        return out

    def records(
        self, lo: "jax.Array", ok: "ArrayLike", size: int, finite: bool = False
    ) -> "jax.Array":
        """The traced read of :meth:`host`'s block.

        Args:
            lo: The block's first record.
            ok: Whether the step lies within its block.
            size: The number of records to read.
            finite: Whether a non-finite record is refused.

        Returns:
            The records, ``(size, ...)``.
        """
        return _records_p.bind(
            jnp.asarray(lo), jnp.asarray(ok), source=self, size=int(size), finite=bool(finite)
        )


@dataclasses.dataclass(frozen=True)
class ClockedField:
    """A field of a recurring stream.

    ``values`` ``(n_window, ...)`` (the records of its stream's :attr:`~ForcingStream.window`, from
    record ``first``) in the consumer's units and layout, and the slot of the model's forcing clock
    holding its stream's last read time. The field in force is :meth:`at` that time; a consumer
    reads it through `core.state.forcing_at`.

    Under ``read`` ``values`` is ``None`` and ``source`` (a :class:`RecordSource`) reads each step's
    block of the window: the held arithmetic on the block, the step's intervals and records
    restricted to it (:meth:`block_window`), bitwise the held form's where every weight the step
    carries lies in the block.
    """

    stream: ForcingStream
    values: Any
    clock_slot: int
    first: int = 0
    source: "RecordSource | None" = None

    @property
    def n_records(self) -> int:
        """The number of records the field holds."""
        return int(self.values.shape[0]) if self.source is None else self.source.n

    def at(self, tau_s: "float | jax.Array") -> "jax.Array":
        """The record in force at ``tau_s``.

        Args:
            tau_s: The read time [s since the case start].

        Returns:
            The record.
        """
        k = self.stream.record_index(tau_s) - self.first
        if self.source is None:
            return self.values[jnp.clip(k, 0, self.values.shape[0] - 1)]
        return self.source.records(jnp.clip(k, 0, self.n_records - 1), True, 1)[0]

    def window_mean(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "jax.Array":
        """The step's mean over ``[t_a_s, t_b_s]``.

        The step's mean over ``[t_a_s, t_b_s]`` (whole seconds) of the records MALI holds when its
        steps end on the stream's alarm grid (its force interval,
        ``config_adaptive_timestep_force_interval``, the month or less MALI's adaptive steps take):
        the forced read at the start holds until the first grid point after it, and the read at each
        grid point (the latest record at or before it) until the next. Each record enters in
        proportion to its overlap with the step. ``smb_step_rule = window_mean``'s kernel
        (`StepMeanField`).

        A step that holds no grid point strictly inside it lies in one interval, and on a step
        sequence where no step does, every grid point at or before it is a step's end, so the
        forcing clock read there and :meth:`at` the clock's time returns that interval's record.
        Such a step selects the record rather than weighing it: a weight of ``overlap / span``
        compiles as ``overlap * (1 / span)`` where the span is a constant (XLA's division rewrite),
        0.9999999999999999 and not 1, so only a selection is bitwise.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            The step's mean of the records.
        """
        if self.source is not None:
            inside, k, weights, values = self.block_window(t_a_s, t_b_s)
            return jnp.where(inside, values[k], jnp.tensordot(weights, values, axes=1))
        inside, k, weights = self.window(t_a_s, t_b_s)
        mean = jnp.tensordot(weights, self.values, axes=1)
        return jnp.where(inside, self.values[k], mean)

    def window(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "tuple[Any, Any, Any]":
        """:meth:`window_mean`'s step over ``[t_a_s, t_b_s]``.

        ``(inside, k, weights)`` — whether the step lies in one interval of the alarm grid, the
        record that interval holds (an index into ``values``), and each record's share of the step
        (``weights @ values`` is the step's mean). Traced.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            Whether the step lies in one interval, the record that interval holds, and each record's
            share of the step.
        """
        _, _, rec = self.intervals()
        share = np.zeros((rec.size, self.values.shape[0]))
        share[np.arange(rec.size), rec] = 1.0
        inside, j, overlap = self.interval_shares(t_a_s, t_b_s)
        return inside, jnp.asarray(rec)[j], overlap @ jnp.asarray(share)

    def block_parts(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "tuple[Any, ...]":
        """The read form's block of intervals and records for a step.

        The read form: the step's block of :attr:`RecordSource.iblock` intervals from ``j0`` and of
        :attr:`RecordSource.block` records from ``lo``: ``(inside, j, shares, j0, lo, values)``,
        ``j`` and ``shares`` :meth:`interval_shares`' (over every interval), ``values`` the block's
        records. ``j0`` is the start's interval and ``lo`` the record it holds, each clamped as a
        slice of its axis clamps, so the blocks hold every interval the step overlaps and every
        record those hold.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            Whether the step lies in one interval, its interval, the intervals' shares, the block's
            first interval and first record, and the block's records.
        """
        opening, _, rec = self.intervals()
        ki, kr = cast("RecordSource", self.source).iblock, cast("RecordSource", self.source).block
        inside, j, shares = self.interval_shares(t_a_s, t_b_s)
        rec_j = jnp.asarray(rec)
        j0 = jnp.clip(j, 0, opening.size - ki)
        lo = jnp.clip(rec_j[j0], 0, self.n_records - kr)
        j_end = jnp.searchsorted(jnp.asarray(opening), t_b_s, side="left") - 1
        values = cast("RecordSource", self.source).records(
            lo, j_end < j0 + ki, kr, finite=cast("RecordSource", self.source).finite_reads
        )
        return inside, j, shares, j0, lo, values

    def block_window(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "tuple[Any, Any, Any, Any]":
        """:meth:`window` on the step's block.

        :meth:`window` on the step's block (the read form): ``(inside, k, weights, values)``, ``k``
        and ``weights`` over the block's records ``values``. Each weight is the held form's dot over
        the intervals restricted to the block of intervals, which holds every one the step overlaps
        — the zeros outside it are exact — so it is the held weight.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            Whether the step lies in one interval, the record it holds, each record's weight, and
            the block's records.
        """
        _, _, rec = self.intervals()
        inside, j, shares, j0, lo, values = self.block_parts(t_a_s, t_b_s)
        rec_j = jnp.asarray(rec)
        rb = jax.lax.dynamic_slice_in_dim(rec_j, j0, cast("RecordSource", self.source).iblock) - lo
        share = (
            rb[:, None] == jnp.arange(cast("RecordSource", self.source).block)[None, :]
        ).astype(jnp.float64)
        weights = (
            jax.lax.dynamic_slice_in_dim(shares, j0, cast("RecordSource", self.source).iblock)
            @ share
        )
        return inside, rec_j[j] - lo, weights, values

    def intervals(self) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """The alarm grid's intervals over the run.

        Each one's opening and closing [s] and the record (an index into ``values``) MALI holds over
        it — the read at its opening.

        Returns:
            Each interval's opening and closing [s] and the record held over it.
        """
        return _intervals(self.stream, self.first, self.n_records)

    def interval_shares(self, t_a_s: "jax.Array", t_b_s: "jax.Array") -> "tuple[Any, Any, Any]":
        """The step ``[t_a_s, t_b_s]`` over :meth:`intervals`.

        ``(inside, j, shares)`` — whether it lies in one interval, that interval's index, and each
        interval's share of the step. Traced.

        Args:
            t_a_s: The step's start [s since the case start].
            t_b_s: The step's end [s since the case start].

        Returns:
            Whether the step lies in one interval, its interval, and each one's share.
        """
        opening, closing, _ = self.intervals()
        span = t_b_s - t_a_s
        overlap = jnp.maximum(
            jnp.minimum(t_b_s, jnp.asarray(closing)) - jnp.maximum(t_a_s, jnp.asarray(opening)), 0.0
        )
        shares = overlap / jnp.where(span > 0, span, 1.0)
        # the interval holding the step's start, and whether the step ends inside it
        j = jnp.clip(
            jnp.searchsorted(jnp.asarray(opening), t_a_s, side="right") - 1, 0, opening.size - 1
        )
        inside = t_b_s <= jnp.asarray(closing)[j]
        return inside, j, shares


@dataclasses.dataclass(frozen=True)
class StepMeanField:
    """A clocked field under ``smb_step_rule = window_mean``.

    Read with a step's ``dt`` (`core.state.forcing_at`), it is the step's mean of the records MALI
    holds over the step (:meth:`ClockedField.window_mean`), so a fixed step longer than the force
    interval applies every record it spans for its share of the step, as MALI's month-long steps
    apply each. Read without one (the flotation-crossing predictor, which projects a step start's
    tendency) it is the record in force, the default's. The clock is the wrapped field's, so the
    step-end read is unchanged.

    ``sat_step_rule`` and ``runoff_step_rule`` take the same mean of the air temperature and the
    runoff, whose consumers are nonlinear in the record: the thermal solve's boundary
    ``min(0, T_air)`` (``mpas_li_thermal.F:945``) and the grounded face melt's
    ``(A d q^α + B) TF^β`` (``mpas_li_iceshelf_melt.F:1641-1643``). MALI's month-long steps apply
    the law of each record for its month, so the mean is the law's: ``law`` maps a record to the
    quantity the consumer applies linearly, and ``inverse`` maps the step's mean of it back to a
    value the consumer, applying ``law``, applies as that mean (the boundary's cap is its own
    inverse's identity: ``inverse = None``). A step inside one interval selects the record itself,
    so the consumer runs the default's arithmetic on it. ``law_values`` is ``law`` over the records,
    formed once (:func:`step_mean_field`).

    ``offset`` (`parameterizations.surface.LapsedField`, under ``config_apply_smb_sat_lapse_rate``):
    the step's lapse correction, added to each record before the law as MALI adds it to the record
    in force (``mpas_li_advection.F:1169-1172``), the step start's surface held over the step.
    """

    field: ClockedField
    law: Any = None
    inverse: Any = None
    law_values: Any = None

    @property
    def clock_slot(self) -> int:
        """The wrapped field's clock slot."""
        return self.field.clock_slot

    @property
    def stream(self) -> ForcingStream:
        """The wrapped field's stream."""
        return self.field.stream

    def at(self, tau_s: "float | jax.Array") -> "jax.Array":
        """The wrapped field's record in force at ``tau_s``.

        Args:
            tau_s: The read time [s since the case start].

        Returns:
            The record.
        """
        return self.field.at(tau_s)

    def step_mean(
        self, t: "float | jax.Array", dt: float, offset: "ArrayLike | None" = None
    ) -> "jax.Array":
        """The step's mean of the records, ``law`` applied, or the record in force.

        Args:
            t: The step's start [yr].
            dt: The step's length [yr].
            offset: An offset added to each record, or None.

        Returns:
            The step's mean, ``offset`` added.
        """
        t_a = jnp.rint(t * SECONDS_PER_YEAR)
        t_b = jnp.rint((t + dt) * SECONDS_PER_YEAR)
        if self.law is None:
            mean = self.field.window_mean(t_a, t_b)
            return mean if offset is None else mean + offset
        if self.field.source is not None:
            # the read form: the law of each of the block's records
            inside, k, weights, values = self.field.block_window(t_a, t_b)
            record = values[k] if offset is None else values[k] + offset
            applied = self.law(values if offset is None else values + offset)
        else:
            inside, k, weights = self.field.window(t_a, t_b)
            values = self.field.values
            record = values[k] if offset is None else values[k] + offset
            applied = self.law_values if offset is None else self.law(values + offset)
        mean = jnp.tensordot(weights, applied, axes=1)
        return jnp.where(inside, record, mean if self.inverse is None else self.inverse(mean))

    def step_parts(
        self, t: "ArrayLike", dt: "ArrayLike", offset: "ArrayLike | None" = None
    ) -> "tuple[Any, Any, Any, Any]":
        """The step over the alarm grid's intervals, for a consumer that weighs records.

        The step over the alarm grid's intervals, for a consumer that weighs one field's records by
        another's (the new ice's tracer): ``(inside, record, shares, per_interval)``: whether the
        step lies in one interval, the record in force there (``offset`` added), each interval's
        share of the step, and each interval's record, ``offset`` added and ``law`` applied,
        ``(n_intervals, ...)``.

        Args:
            t: The step's start [yr].
            dt: The step's length [yr].
            offset: An offset added to each record, or None.

        Returns:
            Whether the step lies in one interval, the record in force there, each interval's share,
            and each interval's record with ``law`` applied.
        """
        t_a = jnp.rint(t * SECONDS_PER_YEAR)
        t_b = jnp.rint((t + dt) * SECONDS_PER_YEAR)
        _, _, rec = self.field.intervals()
        if self.field.source is not None:
            # the read form: the intervals and records of the step's block; one grid and one bound
            # give the air temperature and the SMB the same block of intervals
            inside, j, shares, j0, lo, values = self.field.block_parts(t_a, t_b)
            rb = jax.lax.dynamic_slice_in_dim(jnp.asarray(rec), j0, self.field.source.iblock) - lo
            record = values[jnp.asarray(rec)[j] - lo]
            per = values[rb]
            shares = jax.lax.dynamic_slice_in_dim(shares, j0, self.field.source.iblock)
            if offset is not None:
                record, per = record + offset, per + offset
            return inside, record, shares, per if self.law is None else self.law(per)
        inside, j, shares = self.field.interval_shares(t_a, t_b)
        values = self.field.values
        record = values[jnp.asarray(rec)[j]]
        per = values[jnp.asarray(rec)]
        if offset is not None:
            record, per = record + offset, per + offset
        return inside, record, shares, per if self.law is None else self.law(per)


def step_rule_openings(provider: object) -> "np.ndarray | None":
    """The alarm-grid interval openings [s] a step-rule provider weighs over.

    The alarm-grid interval openings [s] a step-rule provider weighs over (a corrected forcing's
    record's), ``None`` for a provider no step rule wraps.

    Args:
        provider: A forcing provider.

    Returns:
        The openings [s], or None.
    """
    base = getattr(provider, "base", provider) if hasattr(provider, "at_state") else provider
    field = getattr(base, "field", None)
    return None if field is None else field.intervals()[0]


def step_mean_field(
    provider: object,
    law: "Callable[[jax.Array], jax.Array] | None" = None,
    inverse: "Callable[[jax.Array], jax.Array] | None" = None,
) -> object:
    """A step rule's ``window_mean`` on a case's provider.

    A :class:`ClockedField` becomes a :class:`StepMeanField` (the mean of ``law`` of each record
    when a consumer's law is given); a field MALI reads once is its own step mean and is returned as
    it is. A lapse-corrected field (`parameterizations.surface.LapsedField`, read at a state) takes
    the rule on its record and its rate, the correction added to each record before the law.

    Args:
        provider: A forcing provider.
        law: A consumer's law applied to each record before the mean, or None.
        inverse: The law's inverse, applied to the mean, or None.

    Returns:
        The provider under the step rule, or the provider itself.

    Raises:
        ValueError: If a clocked field's records hold non-finite values.
    """
    if isinstance(provider, ClockedField):
        if provider.source is not None:
            # the read form: each block refused as it is read (`RecordSource`)
            provider.source.finite_reads = True
            return StepMeanField(provider, law, inverse)
        if not bool(np.isfinite(np.asarray(provider.values)).all()):
            raise ValueError(
                f"window_mean on stream {provider.stream.name!r}: the records hold non-finite "
                "values, and a zero weight on them is not zero"
            )
        if law is None:
            return StepMeanField(provider)
        return StepMeanField(provider, law, inverse, jnp.asarray(law(provider.values)))
    if hasattr(provider, "at_state") and hasattr(provider, "base") and hasattr(provider, "rate"):
        return dataclasses.replace(
            cast("Any", provider),
            base=step_mean_field(provider.base, law, inverse),
            rate=step_mean_field(provider.rate),
        )
    return provider


@dataclasses.dataclass(frozen=True)
class CaseForcing:
    """A case's forcing under the rule.

    ``smb`` [m ice/yr] a ``t -> field`` provider or a :class:`ClockedField`; ``ismip6`` the ISMIP6
    law's data with ``tf_3d`` in the law's layout ``(L, nCells)`` (static) or clocked records of it;
    ``melt`` the ``'file'`` melt [m ice/yr] (``None`` unless the case selects it); ``streams`` the
    clocked streams in clock-slot order.

    ``sat`` the air temperature [K] where a stream other than the grid lists it (``None``: the
    grid's, read beside the thermal solve, `conservation.energy`); ``lapse`` the lapse rule's fields
    in MALI's units under ``config_apply_smb_sat_lapse_rate`` (``None`` otherwise): ``sfc_mass_bal``
    [kg m^-2 s^-1] (the SMB the rule corrects before the unit conversion, as MALI sums them),
    ``smb_rate`` [kg m^-2 s^-1 m^-1], ``sat_rate`` [K m^-1], each a provider, and ``reference`` [m]
    the static ``surfaceElevationRef``. The correction is a state-derived closure,
    `parameterizations.surface`'s.

    Under ``config_front_mass_bal_grounded = 'ismip6'``, ``runoff`` the subglacial discharge the
    face-melt law reads (``ismip6Runoff``, kg m^-2 s^-1, MALI's units as the law takes them), and
    ``tf_2d`` the 2-D thermal forcing [K] its form without
    ``config_use_3d_thermal_forcing_for_face_melt`` reads (``ismip6_2dThermalForcing``), where a
    stream lists it (``None`` otherwise: MALI's field then keeps its zero default).
    """

    smb: Any
    ismip6: dict
    melt: Any
    streams: tuple
    sat: Any = None
    lapse: "dict | None" = None
    runoff: Any = None
    tf_2d: Any = None


def field_series(path: str, var: str, records: "slice | None" = None) -> np.ndarray:
    """The records ``records`` of ``var`` in ``path``.

    The records ``records`` of ``var`` in ``path`` (every record when ``None``), float64,
    ``(n, ...)`` — read from the file as a slice, so a window holds only what it reaches.

    Args:
        path: The forcing file.
        var: The field's variable name.
        records: The records to read, or None for every record.

    Returns:
        The records, ``(n, ...)`` float64.

    Raises:
        ValueError: If the file carries no ``var``.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        if var not in ds.variables:
            raise ValueError(f"{path} carries no {var} field")
        v = ds[var]
        return np.asarray(v[:] if records is None else v[records]).astype(np.float64)


def _carries(path: str, var: str) -> bool:
    """Whether the file ``path`` carries ``var``.

    Args:
        path: The forcing file.
        var: The field's variable name.

    Returns:
        Whether it does.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        return var in ds.variables


def _time_invariant(stream: ForcingStream, var: str) -> None:
    """A consumed field the rule does not clock: refused when it varies in time on its stream.

    Args:
        stream: The input stream.
        var: The field's variable name.

    Raises:
        NotImplementedError: If the field varies in time on its stream.
        ValueError: If the stream's file carries no ``var``.
    """
    import netCDF4

    with netCDF4.Dataset(stream.spec.path) as ds:
        if var not in ds.variables:
            raise ValueError(f"{stream.spec.path} carries no {var} field")
        dims = ds[var].dimensions
    if "Time" in dims and stream.n_records > 1:
        raise NotImplementedError(
            f"stream {stream.name!r} carries {var} over {stream.n_records} records; the "
            "forcing-stream rule reads the SMB, the ocean TF and the 'file' melt by its alarms "
            f"and {var} from one record"
        )


def case_forcing(config: "Config", records: "str | None" = None) -> CaseForcing:
    """The forcing a case's `Config` declares, read by the rule.

    The forcing a case's `Config` declares, read by the rule (see the module docstring); ``records``
    is the caller's forcing-records spelling (:func:`forcing_records_spelling`).

    Args:
        config: The case's configuration.
        records: The caller's forcing-records spelling, or None.

    Returns:
        The case's forcing.
    """
    span_s = _stream_span_s(config)
    opened: dict = {}
    clocked: list = []
    # the case's step bound sizes a step's block; a case without one holds its window
    records = forcing_records_spelling(records)
    bound_s = float(config.adaptive_max_dt) if config.adaptive_timestep else None

    def stream_of(var: str) -> ForcingStream:
        spec = forcing_stream_for(config.forcing_streams, var)
        if spec is None:
            raise NotImplementedError(f"the case declares no input stream carrying {var}")
        if spec.name not in opened:
            opened[spec.name] = ForcingStream(
                spec,
                config.start_time,
                span_s=span_s,
                do_restart=config.do_restart,
                calendar=config.calendar,
            )
        return opened[spec.name]

    def clock(
        stream: ForcingStream, var: str, convert: "Callable[[np.ndarray], np.ndarray]"
    ) -> ClockedField:
        """``var``'s records on ``stream``'s clock in ``convert``'s units and layout.

        Read per step under ``read`` (:class:`RecordSource`), the window held otherwise.

        Args:
            stream: The input stream.
            var: The field's variable name.
            convert: The map from the file's records to the consumer's units and layout.

        Returns:
            The clocked field.
        """
        if stream not in clocked:
            clocked.append(stream)
        first = stream.window.start
        slot = clocked.index(stream)
        if records == "read" and bound_s is not None:
            n = stream.window.stop - first
            ki, kr = step_blocks(stream, first, n, bound_s)
            if ki < _intervals(stream, first, n)[0].size:
                src = RecordSource(stream.spec.path, var, stream.window, convert, kr, ki)
                return ClockedField(stream, None, slot, first, src)
        values = convert(field_series(stream.spec.path, var, stream.window))
        return ClockedField(stream, jnp.asarray(values), slot, first)

    rho = dict(rho_ice=config.rho_ice)
    smb = _smb_field(stream_of, clock, rho)

    ism = _ocean_forcing(stream_of, clock)

    def provided(
        var: str, convert: "Callable[[np.ndarray], np.ndarray] | None" = None
    ) -> "ClockedField | Callable[[float | jax.Array], jax.Array]":
        """``var`` from its stream, in ``convert``'s units.

        A ``t -> field`` provider where MALI reads it once, else a :class:`ClockedField` on its
        stream's clock.

        Args:
            var: The field's variable name.
            convert: The map from the file's records to the consumer's units and layout.

        Returns:
            The field's provider.
        """
        m = stream_of(var)
        to = (lambda x: x) if convert is None else convert
        if m.static:
            static = _read_once(m, var, to)
            return static
        return clock(m, var, to)

    melt_temperature_and_lapse = _melt_temperature_and_lapse(config, provided, rho, stream_of)
    runoff, tf_2d = _face_melt_fields(config, provided)
    return CaseForcing(
        smb=smb,
        ismip6=ism,
        melt=melt_temperature_and_lapse.melt,
        streams=tuple(clocked),
        sat=melt_temperature_and_lapse.sat,
        lapse=melt_temperature_and_lapse.lapse,
        runoff=runoff,
        tf_2d=tf_2d,
    )


def _stream_span_s(config: "Config") -> int:
    """The last instant the streams' alarm grids must cover [s since the case start].

    The run's years and one more, or one year past the stop on the case's calendar where that is
    later.

    Args:
        config: The case's configuration.

    Returns:
        The span [s].
    """
    span_s = int(((config.run_years or 0) + 1) * SECONDS_PER_YEAR)
    if config.run_end_s is not None:  # the stop on the case's calendar, one year past it covered
        span_s = max(span_s, int(config.run_end_s + SECONDS_PER_YEAR))
    return span_s


def _smb_field(
    stream_of: "Callable[[str], ForcingStream]",
    clock: "Callable[..., ClockedField]",
    rho: "dict[str, float]",
) -> "Callable[..., jax.Array] | ClockedField":
    """The surface mass balance, ice equivalent, from the stream that carries it.

    The file's provider where MALI reads it once, else the field on its stream's clock.

    Args:
        stream_of: The stream that carries a named field.
        clock: A field's records on its stream's clock.
        rho: The ice density the ice-equivalent conversion reads.

    Returns:
        The SMB's provider.
    """
    from jaxmali.forcing.smb import smb_ice_equivalent, smb_provider_from_file

    s = stream_of("sfcMassBal")
    if s.static:
        smb: Callable[..., jax.Array] | ClockedField = smb_provider_from_file(
            s.spec.path, **rho, record=None if s.n_records == 1 else s.initial_record
        )
    else:
        smb = clock(s, "sfcMassBal", lambda x: smb_ice_equivalent(x, **rho))
    return smb


def _ocean_forcing(
    stream_of: "Callable[[str], ForcingStream]", clock: "Callable[..., ClockedField]"
) -> "dict[str, Any]":
    """The ISMIP6 ocean forcing: the 3D thermal forcing and the melt parameterization's fields.

    The parameters and the ocean's depth levels are read from one record; the thermal forcing,
    ``(L, nCells)``, once where MALI reads it once, else on its stream's clock.

    Args:
        stream_of: The stream that carries a named field.
        clock: A field's records on its stream's clock.

    Returns:
        The forcing's fields by name.
    """
    from jaxmali.forcing.thermal import ismip6_forcing_from_files

    tf = stream_of("ismip6shelfMelt_3dThermalForcing")
    params = {stream_of(v).name for v in FORCING_PARAMS}
    par = _ismip6_params_stream(params, stream_of, tf)
    for v in FORCING_PARAMS:
        _time_invariant(par, v)
    _time_invariant(tf, "ismip6shelfMelt_zOcean")
    ism: dict[str, Any] = ismip6_forcing_from_files(
        tf.spec.path,
        par.spec.path,
        tf_record=None if tf.n_records == 1 else tf.initial_record,
    )
    if tf.static:
        ism["tf_3d"] = np.ascontiguousarray(np.asarray(ism["tf_3d"]).T)  # (L, nCells)
    else:
        ism["tf_3d"] = clock(
            tf,
            "ismip6shelfMelt_3dThermalForcing",
            lambda x: np.ascontiguousarray(np.transpose(x, (0, 2, 1))),
        )
    return ism


def _read_once(
    m: "ForcingStream", var: str, to: "Callable[[np.ndarray], np.ndarray]"
) -> "Callable[[float | jax.Array], jax.Array]":
    """A ``t -> field`` provider of ``var``'s one record on ``m``, the record MALI reads.

    Args:
        m: The input stream.
        var: The field's variable name.
        to: The map from the file's record to the consumer's units and layout.

    Returns:
        The provider, the same field at every time.
    """
    k = m.initial_record
    one = (
        field_series(m.spec.path, var).squeeze()
        if m.n_records == 1
        else field_series(m.spec.path, var, slice(k, k + 1))[0]
    )
    field = jnp.asarray(to(one))

    def static(t: "float | jax.Array", _f: "jax.Array" = field) -> "jax.Array":
        return _f

    return static


def _face_melt_fields(
    config: "Config",
    provided: "Callable[..., Callable[..., jax.Array] | ClockedField]",
) -> "tuple[ClockedField | Callable | None, ClockedField | Callable | None]":
    """The grounded face melt's forcing: the subglacial runoff and the 2D thermal forcing.

    Read under ``config_front_mass_bal_grounded = 'ismip6'``: the runoff where the face melt reads
    the 3D thermal forcing, else the 2D thermal forcing where its stream's file carries it (MALI's
    zero default where it does not).

    Args:
        config: The case's configuration.
        provided: The provider of a named forcing field, its stream's records clocked.

    Returns:
        The runoff's provider and the 2D thermal forcing's, each or both None.
    """
    runoff = tf_2d = None
    if config.front_mass_bal_grounded == "ismip6":
        if config.use_3d_thermal_forcing_for_face_melt:
            runoff = provided("ismip6Runoff")
        else:
            # MALI's input stream lists it (Registry.xml's ismip6GroundedFaceMelt package): read
            # where the stream's file carries it, MALI's zero default where it does not
            spec = forcing_stream_for(config.forcing_streams, "ismip6_2dThermalForcing")
            if spec is not None and _carries(spec.path, "ismip6_2dThermalForcing"):
                tf_2d = provided("ismip6_2dThermalForcing")
    return runoff, tf_2d


def _ismip6_params_stream(
    params: "set[str]",
    stream_of: "Callable[..., ForcingStream]",
    tf: "ForcingStream",
) -> "ForcingStream":
    """The ISMIP6 law's parameter stream, refused unless its parameters share one file.

    Args:
        params: The names of the streams that carry the ISMIP6 law's parameters.
        stream_of: The stream that carries a named field.
        tf: The stream that carries the ISMIP6 thermal forcing.

    Returns:
        The stream that carries the ISMIP6 law's three parameters.

    Raises:
        NotImplementedError: If the three parameters are not one stream, or zOcean is not the TF's
            stream.
    """
    if len(params) != 1 or stream_of("ismip6shelfMelt_zOcean") is not tf:
        raise NotImplementedError(
            "the ISMIP6 law's data is read as two files — zOcean beside the TF, the three "
            f"parameters together; this case lists them on {sorted(params)} and "
            f"{stream_of('ismip6shelfMelt_zOcean').name!r}"
        )
    par = stream_of(FORCING_PARAMS[0])
    return par


def _melt_temperature_and_lapse(
    config: "Config",
    provided: "Callable[..., Callable[..., jax.Array] | ClockedField]",
    rho: "dict[str, float]",
    stream_of: "Callable[..., ForcingStream]",
) -> "types.SimpleNamespace":
    """The floating basal melt, the surface air temperature and the lapse fields from the streams.

    Args:
        config: The case's configuration.
        provided: The provider of a named forcing field, its stream's records clocked.
        rho: The ice density the ice-equivalent conversion reads.
        stream_of: The stream that carries a named field.

    Returns:
        A namespace: ``lapse``, the lapse rule's fields (the SMB, its lapse rates and the reference
        surface), or None; ``melt``, the floating basal mass balance's provider, ice equivalent, or
        None; ``sat``, the surface air temperature's provider, or None where the grid's is read.

    Raises:
        NotImplementedError: If the reference surface's stream carries more than one record.
    """
    from jaxmali.forcing.smb import smb_ice_equivalent

    melt = None
    if config.basal_mass_bal_float == "file":
        melt = provided("floatingBasalMassBal", lambda x: smb_ice_equivalent(x, **rho))

    # the air temperature from the stream that lists it; the grid's otherwise, which
    # `conservation.energy`'s reader supplies
    t_spec = forcing_stream_for(config.forcing_streams, "surfaceAirTemperature")
    sat = None if t_spec is None or t_spec.name == "input" else provided("surfaceAirTemperature")
    lapse = None
    if config.apply_smb_sat_lapse_rate:
        ref = stream_of("surfaceElevationRef")
        if not ref.static:
            raise NotImplementedError(
                f"stream {ref.name!r} carries surfaceElevationRef over {ref.n_records} records; "
                "the lapse rule reads the reference surface from one record"
            )
        lapse = dict(
            sfc_mass_bal=provided("sfcMassBal"),
            smb_rate=provided("sfcMassBalLapseRate"),
            sat_rate=provided("surfaceAirTemperatureLapseRate"),
            reference=np.asarray(
                cast("Callable[[float | jax.Array], jax.Array]", provided("surfaceElevationRef"))(
                    0.0
                )
            ),
        )
    return types.SimpleNamespace(lapse=lapse, melt=melt, sat=sat)
