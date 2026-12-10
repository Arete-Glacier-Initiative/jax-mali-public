"""The PETSc world's lifecycle: the runtime-owned communicator.

The one place PETSc's process-level state is touched: solvers receive a communicator, never
initialize one (world lifecycle is the runtime's, not a solver's). The world is PETSc's own MPICH,
and this module also holds what crosses ranks in it: the reductions (:func:`gather_disjoint`,
:func:`reduce_add`), the halo transport and the rank-0-drives transport of the served world.

Import side effects are confined to :func:`ensure_initialized`: importing this module does nothing
to the process.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np

if TYPE_CHECKING:
    import ctypes

    from jax.typing import ArrayLike, DTypeLike
    from petsc4py import PETSc

_petsc = None


def ensure_initialized() -> "types.ModuleType":
    """Initialize petsc4py exactly once and return the ``PETSc`` module.

    Without petsc4py the import raises ImportError here, at first use, so the rest of the package
    imports without it.

    Returns:
        The ``PETSc`` module.
    """
    global _petsc
    if _petsc is None:
        import petsc4py

        petsc4py.init([])
        from petsc4py import PETSc

        _petsc = PETSc
        _abort_world_on_raise(PETSc.COMM_WORLD)
    return _petsc


def _abort_world_on_raise(comm: "PETSc.Comm") -> None:
    """A raise on any rank ends the WORLD at once.

    An uncaught exception on one rank ran its exit handlers (PETSc's finalize, then MPI's)
    while the other ranks waited in a collective for it, until a timeout or for good. So when the
    world has more than one rank, an uncaught exception, on the main thread or another, prints its
    traceback and calls `MPI_Abort` on the world, and the launcher ends every rank. A world of one
    rank is untouched; a caught exception never reaches the hook.

    `MPI_Abort` is reached through PETSc's own MPICH by ctypes, as `FoMpi` reaches every MPI call
    (petsc4py's ``Comm`` has no ``abort``), bound here rather than inside the hook, so the hook
    loads nothing while it ends the world.

    Args:
        comm: The world's communicator.
    """
    if comm.getSize() <= 1:
        return
    import ctypes as ct
    import sys
    import threading
    import traceback

    import petsc4py

    lib = ct.CDLL(
        os.path.join(petsc4py.get_config()["PETSC_DIR"], "lib", "libmpi.so.12"), mode=ct.RTLD_GLOBAL
    )
    handle = ct.c_int(int(comm.fortran))
    rank, size = comm.getRank(), comm.getSize()

    def _end(exc_type: type, exc: "BaseException | None", tb: "types.TracebackType | None") -> None:
        try:
            sys.stdout.flush()
            sys.stderr.write(
                f"\n[rank {rank} of {size}] uncaught {exc_type.__name__}: "
                "ending the world (MPI_Abort)\n"
            )
            traceback.print_exception(exc_type, exc, tb)
            sys.stderr.flush()
        finally:
            lib.MPI_Abort(handle, 1)

    def _end_thread(args: "threading.ExceptHookArgs") -> None:
        if not issubclass(args.exc_type, SystemExit):
            _end(args.exc_type, args.exc_value, args.exc_traceback)

    sys.excepthook = _end
    threading.excepthook = _end_thread


def communicator() -> "PETSc.Comm":
    """The communicator solvers run on.

    COMM_WORLD, identical to a serial world at np=1 and the row-distributed linear algebra at np>1.
    Solvers never choose their own world.

    Returns:
        The communicator.
    """
    return ensure_initialized().COMM_WORLD


_prefix_counter = 0


def new_options_prefix() -> str:
    """A process-unique PETSc options prefix.

    The runtime hands these out because the hazard is structural: PETSc's options database is
    process-global by design, so two solver contexts sharing a prefix (or writing the bare database)
    give order-dependent results, exactly the failure mode a preconditioner recipe that varies per
    fixture would trigger, and persistent contexts make any leak persistent too. Constraint (gated
    by ``tests/benchmarks/test_fo_solve.py::test_option_prefix_isolation``): nothing in this
    codebase writes an unprefixed option; every PETSc object gets its owner's prefix via
    ``setOptionsPrefix`` and options are set through :func:`set_scoped_options` only.

    Returns:
        The prefix.
    """
    global _prefix_counter
    _prefix_counter += 1
    return f"jm{_prefix_counter}_"


def set_scoped_options(prefix: str, options: dict) -> list[str]:
    """Write ``options`` under ``prefix`` — the one option-writing path.

    Returns the fully-qualified keys so the owner can delete them at
    close().


    Args:
        prefix: The context's prefix.
        options: The options, by key.

    Returns:
        The fully-qualified keys.
    """
    petsc = ensure_initialized()
    opts = petsc.Options()
    keys = []
    for k, v in (options or {}).items():
        opts[f"{prefix}{k}"] = v
        keys.append(f"{prefix}{k}")
    return keys


def clear_scoped_options(keys: list[str]) -> None:
    """Remove a context's options at the end of its lifecycle.

    Args:
        keys: The fully-qualified keys.
    """
    petsc = ensure_initialized()
    opts = petsc.Options()
    for k in keys:
        if k in opts:
            del opts[k]


# ---- The V-cycle attribution ---------------------------------------------------------
# What a linear solve's wall is made of, read off PETSc's own event log per population: the
# forward's Newton solves (one preconditioner setup per Newton step, each serving one short GMRES)
# and the derivative path's refined solves (one setup per linearization, serving dozens of FGMRES
# solves).
#
# **The log is begun on every rank, together, before the ranks part**, never inside a solve.
# `PETSc.Log.begin` duplicates `PETSc.COMM_WORLD`, which is collective, and a served worker
# asleep in its wake loop never answers: the np=2 probe deadlocks that way
# (`tests/harness/fo_served_probe.py`'s `main`).
#
# **TWO stages, because PCMG pushes one.** With `-pc_mg_log` the V-cycle's interior (the smoothers'
# and the coarse solve's own KSPs, their mat-vecs, the per-level MGSmooth / MGResid / MGInterp
# events) is logged under PCMG's "MG Apply" stage, while the outer Krylov's `PCApply` (one per
# V-cycle), its mat-vecs and `PCSetUp` stay in the main stage. PETSc's default handler counts a
# nested event of the same name once per stage (depth > 1 is not re-counted), so the main stage's
# `KSPSolve` / `PCApply` / `MatMult` are exactly the outer solve's; the split was verified on a
# two-level PCMG (one main-stage `PCApply` per FGMRES iteration, the level smoothers under "MG
# Apply").
#
# The environment switch the driver reads; off is the production path.
EVENT_LOG_ENV = "JAXMALI_FO_PETSC_LOG"
#: The stages read, by name: PETSc's own and PCMG's (`mg.c`'s `stageApply`).
EVENT_LOG_STAGES = ("Main Stage", "MG Apply")
#: The events read, by PETSc's registered names (`KSPSolveTranspos` is truncated
#: in PETSc itself). The level events exist only under `-pc_mg_log`.
EVENT_LOG_EVENTS = (
    "KSPSolve",
    "KSPSolveTranspos",
    "PCApply",
    "PCSetUp",
    "MatMult",
    "MatMultTranspose",
    "KSPGMRESOrthog",
    "MGSetup Level 0",
    "MGSetup Level 1",
    "MGSmooth Level 0",
    "MGSmooth Level 1",
    "MGResid Level 1",
    "MGInterp Level 1",
    "PCSetUp_GAMG+",
    "SNESJacobianEval",
    "SNESFunctionEval",
)
#: count, seconds, flops. Not the message and reduction counts: they read 0 on this
#: build at np=2 whatever the count, so no column carries them. The
#: coarse operator's PtAP is not here either — PETSc routes it through the
#: MatProduct events GAMG's own setup also uses; `jacobian_coarse_ptap` is its segment.
_EVENT_FIELDS = ("count", "time", "flops")
#: Per-population deltas accumulated over the process's life, and span counts.
_event_totals: dict = {}
_event_spans: dict = {}


def event_log_requested() -> bool:
    """Did the operator ask for the attribution (``JAXMALI_FO_PETSC_LOG=1``)?

    Returns:
        Whether the attribution was asked for.
    """
    return os.environ.get(EVENT_LOG_ENV) == "1"


def begin_event_log() -> None:
    """Begin PETSc's default event log.

    Collective: every rank calls it, together, before any rank drives or serves (see the block
    comment above).
    """
    ensure_initialized().Log.begin()


def event_log_active() -> bool:
    """Is PETSc's event log running in this process?

    Returns:
        Whether the event log is running.
    """
    return bool(ensure_initialized().Log.isActive())


def _event_snapshot() -> dict:
    petsc = ensure_initialized()
    out: dict = {}
    for stage_name in EVENT_LOG_STAGES:
        sid = int(petsc.Log.Stage(stage_name))
        row = out.setdefault(stage_name, {})
        for ev in EVENT_LOG_EVENTS:
            info = petsc.Log.Event(ev).getPerfInfo(stage=sid)
            row[ev] = [float(info.get(f, 0.0)) for f in _EVENT_FIELDS]
    return out


class EventSpan:
    """A metering span: PETSc's event deltas over its body, booked to its population."""

    __slots__ = ("population", "before")

    def __init__(self, population: str) -> None:
        """Open the span for ``population``.

        Args:
            population: The span's population.
        """
        self.population = population
        self.before: dict = {}

    def __enter__(self) -> "EventSpan":
        """Snapshot PETSc's event log.

        Returns:
            The span.
        """
        self.before = _event_snapshot()
        return self

    def __exit__(self, *exc: object) -> None:
        """Book the event log's deltas since the snapshot to the population.

        Args:
            *exc: The exception, if any, ignored.
        """
        after = _event_snapshot()
        acc = _event_totals.setdefault(self.population, {})
        for stage_name, row in after.items():
            srow = acc.setdefault(stage_name, {})
            for ev, vals in row.items():
                prev = self.before[stage_name][ev]
                cur = srow.setdefault(ev, [0.0] * len(_EVENT_FIELDS))
                for i, (a, b) in enumerate(zip(vals, prev)):
                    cur[i] += a - b
        _event_spans[self.population] = _event_spans.get(self.population, 0) + 1


class _NoSpan:
    __slots__ = ()

    def __enter__(self) -> "_NoSpan":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


_NO_SPAN = _NoSpan()


def no_event_span(population: str) -> _NoSpan:
    """The shared no-op span, for any population.

    Args:
        population: The population, ignored.

    Returns:
        The no-op span.
    """
    return _NO_SPAN


def event_span_binding() -> "Callable[[str], EventSpan | _NoSpan]":
    """The span a solver context binds once, at construction.

    The metering span when the event log is running, a shared no-op when it is not. The production
    path therefore carries no branch on the instrument — it calls the bound callable unconditionally
    — and with the log off nothing is read.

    Returns:
        The span's constructor.
    """
    return EventSpan if event_log_active() else no_event_span


def event_report() -> dict:
    """The per-population deltas, the span counts, and the process totals.

    The per-population deltas, the span counts, and the process totals (so the work outside every
    span — the derivative path's direct Jacobian fills and their coarse PtAP — is the remainder,
    reported rather than lost).

    Returns:
        The report.
    """
    return {
        "fields": list(_EVENT_FIELDS),
        "populations": {k: {s: dict(r) for s, r in v.items()} for k, v in _event_totals.items()},
        "spans": dict(_event_spans),
        "process": _event_snapshot() if event_log_active() else {},
    }


def gather_disjoint(
    local_values: "np.ndarray",
    indices: "np.ndarray",
    n_global: int,
    comm: "PETSc.Comm | None" = None,
) -> "np.ndarray":
    """Reassemble a replicated array from disjoint rank-local pieces.

    Insert, never sum, so the result is bitwise the concatenation of what the ranks computed.

    ``local_values[k]`` is this rank's value for global slot ``indices[k]``. Every slot must be
    written by at most one rank; slots no rank writes come back ``0.0``. Returns ``(n_global,)``
    float64 on every rank.

    **Why insert and not an allreduce-sum.** A sum over one contributor and ``size - 1`` zeros is
    value-exact for a finite positive number and is not bitwise in general: ``0.0 + (-0.0)`` is
    ``+0.0``. Insert copies the bits, so the reduction contributes no floating-point operation, and
    the partition leaves the arithmetic unchanged by construction.

    **Why PETSc and not mpi4py.** There is no mpi4py in this environment, so ``tompi4py()``
    raises ImportError. A distributed ``Vec`` plus ``Scatter.toAll`` is the tompi4py-free allgather.

    At ``size == 1`` this is a pure scatter into a zeroed array with no PETSc object created, which
    is the hard limit the serial path relies on.

    Args:
        local_values: This rank's values.
        indices: Each value's global slot.
        n_global: The number of global slots.
        comm: The communicator, or None for :func:`communicator`'s.

    Returns:
        The ``(n_global,)`` array, on every rank.

    Raises:
        ValueError: If the indices and values differ in count.
    """
    vals = np.ascontiguousarray(np.asarray(local_values, dtype=np.float64).ravel())
    idx = np.ascontiguousarray(np.asarray(indices, dtype=np.int64).ravel())
    if idx.size != vals.size:
        raise ValueError(f"gather_disjoint: {idx.size} indices for {vals.size} values")
    out = np.zeros(int(n_global), dtype=np.float64)
    petsc = ensure_initialized()
    comm = communicator() if comm is None else comm
    if comm.getSize() == 1:
        out[idx] = vals
        return out
    v = petsc.Vec().createMPI((petsc.DECIDE, int(n_global)), comm=comm)
    v.set(0.0)
    # `petsc.IntType` is the pin's index width, not numpy's default. This build is
    # 32-bit (`--download-mpich` without `--with-64-bit-indices`), so an int64
    # index array raises "Cannot cast ... according to the rule 'safe'" — an
    # int64 default is what numpy hands back from `flatnonzero`.
    v.setValues(idx.astype(petsc.IntType), vals, addv=petsc.InsertMode.INSERT_VALUES)
    v.assemble()
    sct, full = petsc.Scatter.toAll(v)
    sct.scatter(v, full, mode="forward")
    out[:] = full.getArray(readonly=True)
    sct.destroy()
    full.destroy()
    v.destroy()
    return out


def reduce_add(
    locals_: "list | tuple",
    comm: "PETSc.Comm | None" = None,
    *,
    rows: "list | None" = None,
    shapes: "list | None" = None,
) -> list:
    """Add partial sums across the ranks.

    :func:`gather_disjoint`'s twin for the case where the ranks' contributions overlap.

    Each rank passes the same list of arrays with the same shapes; every rank gets back the
    element-wise sum over ranks. Returns float64 arrays of the input shapes, IDENTICAL on every rank
    to the last bit.

    **Why add and not `gather_disjoint`'s insert, which is the whole difference between this and the
    dissipation's partition.** There the ranks' element sets are disjoint and each element's value
    is consumed once, so a slot has exactly one writer and copying the bits reassociates nothing.
    Here the element sets are still disjoint and the parameters they contribute to are not: a cell's
    thickness reaches every element in its column, and elements in one column can be owned by two
    ranks. Each rank's array is therefore a partial sum over the whole parameter space, not an owned
    value, and insert would silently keep one rank's share and throw the rest away: a wrong gradient
    exactly at the partition boundary, which is the class no norm and no shape check can see.

    **The reduction order is rank order, and that is a construction rather than a hope.** Every
    element is summed **in ascending rank order, left to right**: ``c_0 + c_1 + … + c_{size-1}``,
    written as a loop so the order is in the source rather than in numpy's choice of reduction
    strategy for ``sum(axis=0)``. So the result is bitwise reproducible run to run, and every rank
    that reads it reads the same bytes. An MPI allreduce would have been one call, and it delegates
    the order to the implementation's choice of algorithm; a `Vec` assembled with ADD_VALUES
    delegates it to the message arrival order at each owner, which is not deterministic at all.

    **Each row is summed by the rank that owns it.** The rows are split over the ranks as PETSc
    splits a ``Vec``'s (PETSc's default split: ``n // size`` each, one more on the first
    ``n % size``). An all-to-all sends every rank's contribution to each block's owner, the owner
    runs the loop above on its block, and the owned sums are gathered: to rank 0 alone in a served
    world, to every rank in the replicated one. Each element's additions are the same operands in
    the same order as when one rank sums every block, so the result is bitwise the same; the bytes
    only move. Gathering ``size`` full copies of the payload to one rank would cost linear in
    ``size``; here each rank sends and receives one payload and rank 0 gathers one more. The
    transfers are MPICH's own collectives on the PETSc world's communicator in bytes
    (:class:`FoMpi`), so no index space of ``size x n`` exists, which this build's 32-bit indices
    could not hold at production payloads and rank counts.

    One collective for the whole list, deliberately: five parameters is five latencies otherwise,
    and a sweep returns every registered name at once.

    At ``size == 1`` this is a copy with no MPI call made: the hard limit the np=1 gates and the
    banked digests rely on, and the reason the partitioned path can be the only path.

    **In a served WORLD the sum lands on rank 0 only.** Every consumer of the sum on a served worker
    discards it (the ``sweep``, ``dissipation_u_vjp``, ``tangent`` and ``hvp`` command handlers
    return nothing to anyone), so the owned sums are gathered to rank 0 alone, and a worker returns
    zeros of the input shapes. The replicated shape (no served world: every rank runs a head and
    reads the sum) gathers them to every rank. The choice is a property of the WORLD, read
    identically on every rank, so the collective matches.

    **An array given by rows.** ``rows[i]`` (sorted global row ids along the leading axis, or None)
    says this rank's ``locals_[i]`` holds those rows of an array of global shape ``shapes[i]`` and
    is +0.0 everywhere else: a rank's node-length output is nonzero only at its cover. Whether an
    array goes by rows is the same on every rank (the collective's structure). Such an array is
    reduced on its own (`_reduce_add_rows`): each rank sends its rows' (index, value) pairs to the
    rows' owners, so the transfer is the covers' total, not ``size`` times the mesh. The owner adds
    them in ascending rank order exactly as the loop above would, a rank that does not hold a row
    having contributed +0.0 there; adding +0.0 changes a partial sum only when it is −0.0 (to +0.0),
    and a left-to-right sum is −0.0 only when every term is, so the dense sum is the sparse sum with
    −0.0 made +0.0 wherever some rank does not hold the row. Bitwise, signed zeros included. An
    array given whole goes by the dense path.

    Args:
        locals_: This rank's arrays, one per summed array.
        comm: The communicator, or None for :func:`communicator`'s.
        rows: For each array, the global row ids this rank holds, or None for the whole array.
        shapes: For each array given by rows, its global shape.

    Returns:
        The sums, identical on every rank.

    Raises:
        ValueError: If the rows would overflow MPI's int byte displacements.
        RuntimeError: If the communicator is not the world's.
    """
    if rows is not None and any(r is not None for r in rows):
        return _reduce_add_split(locals_, comm, rows, shapes)
    arrs = [np.ascontiguousarray(np.asarray(a, dtype=np.float64)) for a in locals_]
    comm = communicator() if comm is None else comm
    size = comm.getSize()
    if size == 1:
        return [a.copy() for a in arrs]
    shapes = [a.shape for a in arrs]
    flat = np.ascontiguousarray(
        np.concatenate([a.ravel() for a in arrs]) if arrs else np.zeros(0), dtype=np.float64
    )
    n = int(flat.size)
    if 8 * n >= 2**31:
        raise ValueError(f"reduce_add: {n} rows overflow MPI's int byte displacements")
    mpi = _reduction_transport()
    if mpi.size != size:
        raise RuntimeError(f"reduce_add: a {size}-rank communicator on the {mpi.size}-rank world")
    rank = mpi.rank
    # PETSc's own split of n rows over the ranks (PetscSplitOwnership)
    stage_owned_blocks = _stage_owned_blocks(flat, mpi, n, rank, size)
    # Ascending rank order over this rank's block, the dense loop's order
    part = stage_owned_blocks.staged[0].copy()
    for r in range(1, size):
        part += stage_owned_blocks.staged[r]
    if driving() or serving():
        total = mpi.gatherv(part, stage_owned_blocks.split, stage_owned_blocks.first, n)
        if serving():
            total = np.zeros(n)
    else:
        total = mpi.allgatherv(part, stage_owned_blocks.split, stage_owned_blocks.first, n)
    out, off = [], 0
    for shp in shapes:
        k = int(np.prod(shp)) if shp else 1
        out.append(cast("np.ndarray", total)[off : off + k].reshape(shp))
        off += k
    return out


def _stage_owned_blocks(
    flat: "np.ndarray",
    mpi: "FoMpi",
    n: "int",
    rank: "int",
    size: "int",
) -> "types.SimpleNamespace":
    """PETSc's split of the rows over the ranks, and every rank's part of this rank's block.

    Args:
        flat: This rank's array, flattened.
        mpi: The reduction's transport.
        n: The flat array's size.
        rank: This rank.
        size: The rank count.

    Returns:
        A namespace: ``first``, each rank's first row; ``split``, each rank's block size;
        ``staged``, Every rank's part of this rank's block, one row per rank.
    """
    split = np.full(size, n // size, dtype=np.int64)
    split[: n % size] += 1
    first = np.concatenate([[0], np.cumsum(split)[:-1]])
    mine = int(split[rank])
    staged = np.empty((size, mine))
    mpi.alltoallv(flat, split, first, staged, np.full(size, mine), mine * np.arange(size))
    return types.SimpleNamespace(first=first, split=split, staged=staged)


def _reduce_add_split(
    locals_: list | tuple, comm: "PETSc.Comm | None", rows: list, shapes: "list | None"
) -> list:
    """`reduce_add` over a list some of whose arrays go by rows.

    The whole arrays by the dense path, the rest by `_reduce_add_rows`, the results back in the
    list's order.

    Args:
        locals_: This rank's arrays, one per summed array.
        comm: The communicator, or None for :func:`communicator`'s.
        rows: For each array, the global row ids this rank holds, or None for the whole array.
        shapes: For each array given by rows, its global shape.

    Returns:
        The sums, in the list's order.

    Raises:
        ValueError: If an array given by rows has no global shape.
    """
    whole = [i for i, r in enumerate(rows) if r is None]
    by_rows = [i for i, r in enumerate(rows) if r is not None]
    if shapes is None:
        raise ValueError("reduce_add: an array given by rows needs its global shape")
    out: list = [None] * len(locals_)
    if whole:
        for i, v in zip(whole, reduce_add([locals_[i] for i in whole], comm), strict=True):
            out[i] = v
    got = _reduce_add_rows(
        [locals_[i] for i in by_rows],
        [rows[i] for i in by_rows],
        [shapes[i] for i in by_rows],
        comm,
    )
    for i, v in zip(by_rows, got, strict=True):
        out[i] = v
    return out


def _reduce_add_rows(
    locals_: list, rows: list, shapes: list, comm: "PETSc.Comm | None" = None
) -> list:
    """The by-rows half of `reduce_add` (its docstring states the rule).

    The global flat index space is the arrays' global sizes end to end, split over the ranks as
    PETSc splits a ``Vec``'s rows; every rank sends each owner the (index, value) pairs of its own
    rows in that owner's block (the counts first, then the pairs, interleaved, in one all-to-all),
    and the owner sums them in ascending rank order and fixes the signed zeros. The owned sums are
    gathered as the dense path gathers them; a served worker gets zeros of its own (row-shaped)
    inputs.

    Args:
        locals_: This rank's arrays, one per summed array.
        rows: For each array, the global row ids this rank holds, or None for the whole array.
        shapes: For each array given by rows, its global shape.
        comm: The communicator, or None for :func:`communicator`'s.

    Returns:
        The sums.

    Raises:
        ValueError: If an array does not match its rows, or the pairs would overflow MPI's int byte
            displacements.
        RuntimeError: If the communicator is not the world's.
    """
    comm = communicator() if comm is None else comm
    size = comm.getSize()
    n, offs = _flat_layout(shapes)
    idx_parts, val_parts = [], []
    for a, rw, shp, off in zip(locals_, rows, shapes, offs, strict=True):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        rw = np.asarray(rw, dtype=np.int64)
        tail = int(np.prod(shp[1:])) if len(shp) > 1 else 1
        if a.shape[0] != rw.size or a.size != rw.size * tail:
            raise ValueError(f"reduce_add: {a.shape} given by {rw.size} rows of {tuple(shp)}")
        idx_parts.append(off + (rw[:, None] * tail + np.arange(tail, dtype=np.int64)).reshape(-1))
        val_parts.append(a.reshape(-1))
    idx = np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.int64)
    val = np.concatenate(val_parts) if val_parts else np.zeros(0)
    if size == 1:
        total: np.ndarray | None
        total = np.zeros(n)
        total[idx] = val
        return _split_flat(total, shapes)
    if 16 * n >= 2**31:
        raise ValueError(f"reduce_add: {n} rows by pairs overflow MPI's int byte displacements")
    mpi = _reduction_transport()
    if mpi.size != size:
        raise RuntimeError(f"reduce_add: a {size}-rank communicator on the {mpi.size}-rank world")
    rank = mpi.rank
    # PETSc's own split of the n global rows (PetscSplitOwnership), as the dense path
    sum_owned_rows = _sum_owned_rows(idx, mpi, n, rank, size, val)
    # the +0.0 a rank that does not hold a row contributed: it turns a -0.0 sum to +0.0
    sum_owned_rows.part[
        (sum_owned_rows.part == 0.0)
        & np.signbit(sum_owned_rows.part)
        & (sum_owned_rows.held < size)
    ] = 0.0
    if driving() or serving():
        total = mpi.gatherv(sum_owned_rows.part, sum_owned_rows.cnt, sum_owned_rows.first, n)
        if serving():
            return [np.zeros(np.shape(a)) for a in locals_]
    else:
        total = mpi.allgatherv(sum_owned_rows.part, sum_owned_rows.cnt, sum_owned_rows.first, n)
    return _split_flat(cast("np.ndarray", total), shapes)


def _flat_layout(
    shapes: "list[Any]",
) -> "tuple[int, np.ndarray]":
    """The flat index space's size and each array's offset in it, the arrays end to end.

    Args:
        shapes: For each array given by rows, its global shape.

    Returns:
        ``n``, the flat row count; ``offs``, each array's offset in the flat index space.
    """
    gsizes = [int(np.prod(s)) if s else 1 for s in shapes]
    offs = np.concatenate([[0], np.cumsum(gsizes)[:-1]]).astype(np.int64)
    n = int(sum(gsizes))
    return n, offs


def _sum_owned_rows(
    idx: "np.ndarray",
    mpi: "FoMpi",
    n: "int",
    rank: "int",
    size: "int",
    val: "np.ndarray",
) -> "types.SimpleNamespace":
    """This rank's block of the sum: each rank's rows sent to their owner, added in rank order.

    Args:
        idx: This rank's rows' indices, ascending.
        mpi: The reduction's transport.
        n: The flat row count.
        rank: This rank.
        size: The rank count.
        val: This rank's rows' values.

    Returns:
        A namespace: ``cnt``, each rank's block size in rows; ``first``, each rank's first row;
        ``held``, How many ranks sent each of this rank's rows; ``part``, This rank's block of the
        sum.
    """
    cnt = np.full(size, n // size, dtype=np.int64)
    cnt[: n % size] += 1
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    mine = int(cnt[rank])
    # what this rank sends each owner: its rows in that owner's block (idx is ascending)
    cut = np.searchsorted(idx, first)
    scnt = np.diff(np.append(cut, idx.size)).astype(np.int64)
    ones, ar = np.ones(size, np.int64), np.arange(size, dtype=np.int64)
    rcnt = np.empty(size, np.int64)
    mpi.alltoallv(scnt.view(np.float64), ones, ar, rcnt.view(np.float64), ones, ar)
    pairs = np.empty(2 * idx.size)
    pairs[0::2] = idx.view(np.float64)
    pairs[1::2] = val
    rdsp = np.concatenate([[0], np.cumsum(2 * rcnt)[:-1]]).astype(np.int64)
    recv = np.empty(int(2 * rcnt.sum()))
    mpi.alltoallv(pairs, 2 * scnt, 2 * cut, recv, 2 * rcnt, rdsp)
    # Ascending rank order over this rank's block: rank 0's rows copied (its array is the
    # dense loop's first operand, +0.0 where it holds nothing), every later rank's added
    part = np.zeros(mine)
    held = np.zeros(mine, dtype=np.int64)
    for r in range(size):
        seg = recv[rdsp[r] : rdsp[r] + 2 * rcnt[r]]
        li = np.ascontiguousarray(seg[0::2]).view(np.int64) - first[rank]
        if r == 0:
            part[li] = seg[1::2]
        else:
            part[li] += seg[1::2]
        held[li] += 1
    return types.SimpleNamespace(cnt=cnt, first=first, held=held, part=part)


def _split_flat(total: np.ndarray, shapes: list) -> list:
    out, off = [], 0
    for shp in shapes:
        k = int(np.prod(shp)) if shp else 1
        out.append(total[off : off + k].reshape(shp))
        off += k
    return out


# ---- The halo transport -------------------------------------------------------------
#
# A distributed model step runs each rank's scan over its own cells plus a halo
# (`mesh.partition.local_mesh`: the owned cells first, ascending, then the rings). Before an
# operator reads a neighbour, every ghost takes its owner's value: :func:`halo_exchange`, a copy of
# bytes, so a ghost is bitwise its owner's. It is the only halo collective: the distributed
# stencil's backward (`mesh.operators.halo_stencil`) exchanges the OUTPUT cotangent the same way and
# sums each owned cell on its owner, so no partial sum crosses ranks. The moves are the FO world's
# binding (`FoMpi.alltoallv`); `transport` takes any object with `rank`, `size` and that
# `alltoallv`, which is how a unit row stands ranks up as threads.


class HaloPlan(NamedTuple):
    """One rank's halo exchange, built once per partition by :func:`halo_plan`.

    It sends the local rows ``send_index`` (grouped by destination rank, ascending: ``send_rows[r]``
    of them from ``send_first[r]``) and its GHOST rows ``recv_index`` receive each rank's values,
    grouped by source the same way. ``n_owned`` leads the ``n_local`` rows.
    """

    n_local: int
    n_owned: int
    send_index: np.ndarray
    send_rows: np.ndarray
    send_first: np.ndarray
    recv_index: np.ndarray
    recv_rows: np.ndarray
    recv_first: np.ndarray


def _firsts(rows: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(rows)[:-1]]).astype(np.int64)


def halo_plan(
    cells: "ArrayLike", n_owned: int, ghost_owner: "ArrayLike", *, transport: "FoMpi | None" = None
) -> HaloPlan:
    """Collective.

    ``cells``: this rank's local cells' GLOBAL ids, the ``n_owned`` owned first and ascending
    (`mesh.partition.local_mesh`'s order); ``ghost_owner``: the owning rank of each ghost
    ``cells[n_owned:]``. Each rank asks each owner for its ghosts by global id in one all-to-all
    (the counts first), and the owner records which of its own rows to send, in the order asked.
    Raises when a rank is asked for a cell it does not own.

    Args:
        cells: This rank's local cells' global ids, the owned first and ascending.
        n_owned: The number of owned cells.
        ghost_owner: Each ghost's owning rank.
        transport: The served world's transport, or None for the bound one.

    Returns:
        The plan.

    Raises:
        ValueError: If the owners do not match the ghosts, or a rank lists or is asked for a cell
            against its ownership.
    """
    mpi = _reduction_transport() if transport is None else transport
    size, rank = mpi.size, mpi.rank
    cells = np.ascontiguousarray(np.asarray(cells, dtype=np.int64))
    n_local = int(cells.size)
    ghosts = np.arange(n_owned, n_local, dtype=np.int64)
    owner = np.asarray(ghost_owner, dtype=np.int64)
    if owner.shape != ghosts.shape or (owner.size and (owner.min() < 0 or owner.max() >= size)):
        raise ValueError(f"halo_plan: {owner.size} owners for {ghosts.size} ghosts on {size} ranks")
    if np.any(owner == rank):
        raise ValueError(f"halo_plan: rank {rank} lists a cell it owns as a ghost")
    order = np.lexsort((ghosts, owner))  # by owner, then by local row
    recv_index = ghosts[order]
    halo_counts = _halo_counts(owner, size)
    mpi.alltoallv(
        halo_counts.recv_rows.view(np.float64),
        halo_counts.ones,
        halo_counts.ar,
        halo_counts.send_rows.view(np.float64),
        halo_counts.ones,
        halo_counts.ar,
    )
    send_first = _firsts(halo_counts.send_rows)
    asked = np.ascontiguousarray(cells[recv_index])
    want = np.empty(int(halo_counts.send_rows.sum()), np.int64)
    mpi.alltoallv(
        asked.view(np.float64),
        halo_counts.recv_rows,
        halo_counts.recv_first,
        want.view(np.float64),
        halo_counts.send_rows,
        send_first,
    )
    owned = cells[:n_owned]
    pos = np.searchsorted(owned, want).astype(np.int64)
    if want.size and (pos.max() >= n_owned or not np.array_equal(owned[pos], want)):
        raise ValueError(f"halo_plan: rank {rank} was asked for cells it does not own")
    return HaloPlan(
        n_local,
        int(n_owned),
        pos,
        halo_counts.send_rows,
        send_first,
        recv_index,
        halo_counts.recv_rows,
        halo_counts.recv_first,
    )


def _halo_counts(
    owner: "np.ndarray",
    size: "int",
) -> "types.SimpleNamespace":
    """The halo rows each rank receives, where each rank's rows start, and the unit counts.

    Args:
        owner: The rank owning each ghost row.
        size: The rank count.

    Returns:
        A namespace: ``ar``, the ranks' indices, the exchange's unit displacements; ``ones``, Ones
        per rank, the exchange's unit counts; ``recv_first``, Where each rank's received rows start;
        ``recv_rows``, the rows received from each rank; ``send_rows``, the rows sent to each rank,
        filled by the exchange.
    """
    recv_rows = np.bincount(owner, minlength=size).astype(np.int64)
    recv_first = _firsts(recv_rows)
    ones, ar = np.ones(size, np.int64), np.arange(size, dtype=np.int64)
    send_rows = np.empty(size, np.int64)
    return types.SimpleNamespace(
        ar=ar, ones=ones, recv_first=recv_first, recv_rows=recv_rows, send_rows=send_rows
    )


def _halo_values(values: "ArrayLike", plan: HaloPlan) -> tuple:
    v = np.ascontiguousarray(np.asarray(values))
    if v.dtype != np.float64 or v.shape[:1] != (plan.n_local,):
        raise ValueError(
            f"halo: float64 rows of {plan.n_local} local cells, got {v.dtype} {v.shape}"
        )
    return v, (int(np.prod(v.shape[1:])) if v.ndim > 1 else 1)


def halo_exchange(
    values: "ArrayLike", plan: HaloPlan, *, transport: "FoMpi | None" = None
) -> np.ndarray:
    """Replace each ghost row with its owner's value, a collective.

    Collective: ``values`` (float64, the local cells along the leading axis) with every
    ghost row replaced by its owner's: copied bytes, so a ghost is bitwise its owner's. The
    owned rows are untouched.

    Args:
        values: The local cells' values, float64.
        plan: The halo plan.
        transport: The served world's transport, or None for the bound one.

    Returns:
        ``values`` with every ghost row replaced by its owner's.
    """
    mpi = _reduction_transport() if transport is None else transport
    v, tail = _halo_values(values, plan)
    out = v.copy()
    send = np.ascontiguousarray(v[plan.send_index]).reshape(-1)
    recv = np.empty(plan.recv_index.size * tail)
    mpi.alltoallv(
        send,
        plan.send_rows * tail,
        plan.send_first * tail,
        recv,
        plan.recv_rows * tail,
        plan.recv_first * tail,
    )
    out[plan.recv_index] = recv.reshape((-1, *v.shape[1:]))
    return out


# ---- Rank-0-drives for the FO WORLD -------------------------------------------------
#
# Why this exists. Replicated, every rank runs the whole program: the prognostic loop, the forcings,
# the mesh and the full-domain FEM grid (`fo_grid_at_state`) are computed and held once per rank,
# and that redundancy is the replicated memory intercept. The trace is already broken at the
# velocity solve (the `custom_vjp` forward is a host callback), so by the time PETSc runs the
# process is ordinary Python with MPI available: the workers do not need the prognostic state at
# all, they need to arrive at each collective together with the same inputs. Rank 0 computes the
# state and broadcasts the arrays the solve consumes; a worker installs the bytes it receives and
# enters the same collective: bitwise, no halo exchange, no change of reduction order.
#
# What this module owns is the PETSc world's lifecycle half (the served-mode state,
# `enter_served_world`, and `rank0_drives`: petsc4py owns MPI_Init/Finalize, and the release message
# is the solver's `exit`) and nothing of the command vocabulary, which is the solver's
# (`solver/fo/solve.py`'s `serve_fo_workers`).

served = False
transport = None

_MPI_BYTE = 0x4C00010D  # MPICH ABI (mpi.h:177); verified by MPI_Type_size at binding


class FoMpi:
    """A minimal ctypes facade over PETSc's own MPICH, for the served FO world.

    ctypes because there is no mpi4py in this environment and ``tompi4py()`` raises. The handles
    are integers under MPICH (``typedef int MPI_Comm``, mpi.h:266) and the Fortran handle is the C
    handle, so petsc4py's ``Comm.fortran`` is the communicator; rank, size and ``sizeof(MPI_BYTE)``
    are checked against petsc4py at construction, so a wrong handle fails loudly here rather than
    deadlocking later.

    **The workers do not spin.** A worker parked in a blocking ``MPI_Recv`` or ``MPI_Bcast`` on this
    MPICH build burns 100 % of a core. FO has a long serial section (the model step between solves),
    so :meth:`bcast_obj`, the command channel every worker blocks in, wakes the workers first: the
    root ``MPI_Send``s one byte per worker, a worker posts ``MPI_Irecv`` and loops ``MPI_Test`` with
    a 1 ms sleep between tests, and only then does everyone enter the broadcast, so a parked worker
    idles at about 1 % of a core. The global yield knobs (``MPIR_CVAR_POLLS_BEFORE_YIELD``,
    ``MPIR_CVAR_ENABLE_HEAVY_YIELD``) are refused because they would add latency to every one of the
    thousands of small reductions a Krylov solve issues.

    ``JAXMALI_FO_WAKE_SLEEP_S`` overrides the interval as a diagnostic (0 = a busy poll, the shape
    the workers must never ship with) so a run can ask whether the idle itself changes what follows
    it.
    """

    WAKE_TAG = 71
    WAKE_SLEEP_S = float(os.environ.get("JAXMALI_FO_WAKE_SLEEP_S", "0.001"))
    _CHUNK = 1 << 30  # MPI counts are C ints; 1 GiB chunks keep every count under 2^31

    def __init__(self) -> None:
        """Bind MPICH's handles and check them against petsc4py.

        Raises:
            RuntimeError: If the MPICH binding does not agree with petsc4py.
        """
        import ctypes as ct
        import pickle

        import petsc4py

        self._ct = ct
        self._pickle = pickle
        pd = petsc4py.get_config()["PETSC_DIR"]
        self.lib = ct.CDLL(os.path.join(pd, "lib", "libmpi.so.12"), mode=ct.RTLD_GLOBAL)
        comm = communicator()
        self.comm = ct.c_int(int(comm.fortran))
        self.BYTE = ct.c_int(_MPI_BYTE)
        r, sz_, byt = ct.c_int(), ct.c_int(), ct.c_int()
        rcs = (
            self.lib.MPI_Comm_rank(self.comm, ct.byref(r)),
            self.lib.MPI_Comm_size(self.comm, ct.byref(sz_)),
            self.lib.MPI_Type_size(self.BYTE, ct.byref(byt)),
        )
        if rcs != (0, 0, 0) or (r.value, sz_.value, byt.value) != (
            comm.getRank(),
            comm.getSize(),
            1,
        ):
            raise RuntimeError(
                "the MPICH binding does not agree with petsc4py: "
                f"rank {r.value}/{comm.getRank()} size {sz_.value}/{comm.getSize()} "
                f"sizeof(MPI_BYTE) {byt.value} — the communicator handle or the "
                "MPI_BYTE constant is not this MPICH's"
            )
        self.rank, self.size = r.value, sz_.value
        self._status = ct.create_string_buffer(64)  # larger than MPICH's MPI_Status
        self._wake_one = np.ones(1, dtype=np.uint8)
        self._wake_buf = np.zeros(1, dtype=np.uint8)

    # ---- the non-spinning wake ------------------------------------------------
    def _wake_workers(self) -> None:
        ct = self._ct
        for w in range(1, self.size):
            self.lib.MPI_Send(
                self._wake_one.ctypes.data_as(ct.c_void_p),
                1,
                self.BYTE,
                w,
                self.WAKE_TAG,
                self.comm,
            )

    def _wait_for_wake(self) -> None:
        """Wait for the root's wake, the core idle between tests.

        ``MPI_Irecv`` + ``MPI_Test`` + sleep: the worker's core is idle between
        tests and the latency is at most one interval per command.
        """
        import time

        ct = self._ct
        req, flag = ct.c_void_p(0), ct.c_int(0)
        self.lib.MPI_Irecv(
            self._wake_buf.ctypes.data_as(ct.c_void_p),
            1,
            self.BYTE,
            0,
            self.WAKE_TAG,
            self.comm,
            ct.byref(req),
        )
        while True:
            self.lib.MPI_Test(ct.byref(req), ct.byref(flag), self._status)
            if flag.value:
                return
            if self.WAKE_SLEEP_S > 0.0:
                time.sleep(self.WAKE_SLEEP_S)

    # ---- broadcasts -----------------------------------------------------------
    def _bcast_buffer(self, ptr: int, nbytes: int) -> None:
        ct = self._ct
        off = 0
        while off < nbytes:
            n = min(self._CHUNK, nbytes - off)
            rc = self.lib.MPI_Bcast(ct.c_void_p(ptr + off), n, self.BYTE, 0, self.comm)
            if rc != 0:
                raise RuntimeError(f"MPI_Bcast failed with rc={rc}")
            off += n

    def _bcast_bytes(self, data: "bytes | None" = None) -> bytes:
        n = np.zeros(1, dtype=np.int64)
        if self.rank == 0:
            n[0] = len(cast("bytes", data))
        self._bcast_buffer(n.ctypes.data, 8)
        buf = (
            np.frombuffer(cast("bytes", data), dtype=np.uint8)
            if self.rank == 0
            else np.empty(int(n[0]), dtype=np.uint8)
        )
        if int(n[0]):
            self._bcast_buffer(buf.ctypes.data, int(n[0]))
        return cast("bytes", data if self.rank == 0 else buf.tobytes())

    def bcast_obj(self, obj: tuple | None = None) -> "tuple | None":
        """Broadcast a pickled object from the root to the sleeping workers.

        The command channel: root wakes the workers and broadcasts a pickled
        object; a worker sleeps until woken, then receives it.

        Args:
            obj: The object, on the root; None on a worker.

        Returns:
            The object, on every rank.
        """
        if self.size > 1:
            if self.rank == 0:
                self._wake_workers()
            else:
                self._wait_for_wake()
        data = self._bcast_bytes(
            self._pickle.dumps(obj, protocol=self._pickle.HIGHEST_PROTOCOL)
            if self.rank == 0
            else None
        )
        return obj if self.rank == 0 else self._pickle.loads(data)

    def bcast_array(
        self,
        arr: "np.ndarray | None" = None,
        shape: tuple | None = None,
        dtype: "DTypeLike | None" = None,
    ) -> "np.ndarray":
        """Root passes ``arr``; a worker passes ``(shape, dtype)``.

        Bytes are copied, never converted: the worker's array is bitwise the root's.

        Args:
            arr: The array, on the root; None on a worker.
            shape: The array's shape, on a worker.
            dtype: The array's dtype, on a worker.

        Returns:
            The array, on every rank.
        """
        a = (
            np.ascontiguousarray(arr)
            if self.rank == 0
            else np.empty(cast("tuple[int, ...]", shape), dtype=np.dtype(dtype))
        )
        if a.nbytes:
            self._bcast_buffer(a.ctypes.data, a.nbytes)
        return a

    # ---- the reduction's moves (:func:`reduce_add`) ------------------------------
    # float64 rows moved as bytes: counts and displacements in rows here, in bytes at the call
    # (MPI's are C ints; `reduce_add` refuses a payload past 2^31 bytes)
    def _p(self, a: "np.ndarray") -> "ctypes.c_void_p":
        return a.ctypes.data_as(self._ct.c_void_p)

    @staticmethod
    def _bytes(rows: "np.ndarray") -> "np.ndarray":
        return np.ascontiguousarray(np.asarray(rows, dtype=np.int64) * 8, dtype=np.int32)

    def alltoallv(
        self,
        send: "np.ndarray",
        send_rows: "np.ndarray | list[Any]",
        send_first: "np.ndarray",
        recv: "np.ndarray",
        recv_rows: "np.ndarray",
        recv_first: "np.ndarray",
    ) -> None:
        """Exchange rows between every pair of ranks.

        Every rank sends ``send[send_first[r]:][:send_rows[r]]`` to rank ``r`` and
        receives rank ``r``'s rows at ``recv.flat[recv_first[r]:]`` — copied bytes.

        Args:
            send: The rows this rank sends.
            send_rows: The rows sent to each rank.
            send_first: Each destination's first row in ``send``.
            recv: The buffer the rows arrive in.
            recv_rows: The rows received from each rank.
            recv_first: Each source's first row in ``recv``.

        Raises:
            RuntimeError: If the MPI call fails.
        """
        sc, sd = self._bytes(cast("np.ndarray", send_rows)), self._bytes(send_first)
        rc, rd = self._bytes(recv_rows), self._bytes(recv_first)
        code = self.lib.MPI_Alltoallv(
            self._p(send),
            self._p(sc),
            self._p(sd),
            self.BYTE,
            self._p(recv),
            self._p(rc),
            self._p(rd),
            self.BYTE,
            self.comm,
        )
        if code != 0:
            raise RuntimeError(f"MPI_Alltoallv failed with rc={code}")

    def gatherv(
        self, part: "np.ndarray", rows: "np.ndarray | list[Any]", first: "np.ndarray", n: int
    ) -> "np.ndarray | None":
        """Gather each rank's part onto rank 0.

        Rank ``r``'s ``part`` (``rows[r]`` values) lands at ``first[r]`` of an ``(n,)``
        array on rank 0; the other ranks get None.

        Args:
            part: This rank's part.
            rows: Each rank's value count.
            first: Each rank's offset in the whole.
            n: The whole's length.

        Returns:
            The whole, on rank 0; None elsewhere.

        Raises:
            RuntimeError: If the MPI call fails.
        """
        out = np.empty(n if self.rank == 0 else 0)
        rc, rd = self._bytes(cast("np.ndarray", rows)), self._bytes(first)
        code = self.lib.MPI_Gatherv(
            self._p(part),
            int(part.nbytes),
            self.BYTE,
            self._p(out),
            self._p(rc),
            self._p(rd),
            self.BYTE,
            0,
            self.comm,
        )
        if code != 0:
            raise RuntimeError(f"MPI_Gatherv failed with rc={code}")
        return out if self.rank == 0 else None

    def allgatherv(
        self, part: "np.ndarray", rows: "np.ndarray | list[Any]", first: "np.ndarray", n: int
    ) -> "np.ndarray":
        """:meth:`gatherv` with the ``(n,)`` array on every rank.

        Args:
            part: This rank's part.
            rows: Each rank's value count.
            first: Each rank's offset in the whole.
            n: The whole's length.

        Returns:
            The whole, on every rank.

        Raises:
            RuntimeError: If the MPI call fails.
        """
        out = np.empty(n)
        rc, rd = self._bytes(cast("np.ndarray", rows)), self._bytes(first)
        code = self.lib.MPI_Allgatherv(
            self._p(part),
            int(part.nbytes),
            self.BYTE,
            self._p(out),
            self._p(rc),
            self._p(rd),
            self.BYTE,
            self.comm,
        )
        if code != 0:
            raise RuntimeError(f"MPI_Allgatherv failed with rc={code}")
        return out

    # ---- each rank its own rows ------------------------------------------------------
    def _scatterv_rows(
        self,
        a: "np.ndarray | None" = None,
        rows: list | None = None,
        *,
        shape: tuple | None = None,
        dtype: "DTypeLike | None" = None,
        counts: "ArrayLike | None" = None,
    ) -> "np.ndarray | None":
        """Root passes the whole array ``a`` and ``rows``.

        Root passes the whole array ``a`` and ``rows`` (one index array per rank, its own included,
        into ``a``'s leading axis); a worker passes ``shape``, ``dtype`` and ``counts`` (every
        rank's row count) from the command header. Rank ``r`` receives ``a[rows[r]]``, its bytes
        copied (`MPI_Scatterv`); the root receives nothing (it holds ``a``) and returns None.

        Args:
            a: The whole array, on the root.
            rows: One index array per rank, on the root.
            shape: The whole array's shape, on a worker.
            dtype: The whole array's dtype, on a worker.
            counts: Every rank's row count, on a worker.

        Returns:
            This worker's rows; None on the root.

        Raises:
            ValueError: If the scatter overflows MPI's int displacements.
            RuntimeError: If the MPI call fails.
        """
        tail = tuple(shape[1:]) if shape is not None else tuple(cast("np.ndarray", a).shape[1:])
        dt = np.dtype(dtype) if dtype is not None else cast("np.ndarray", a).dtype
        row_b = int(np.prod(tail, dtype=np.int64)) * dt.itemsize
        if self.rank == 0:
            blocks = [np.zeros(0, np.uint8)] + [
                np.ascontiguousarray(cast("np.ndarray", a)[np.asarray(cast("list[Any]", rows)[r])])
                .reshape(-1)
                .view(np.uint8)
                for r in range(1, self.size)
            ]
            send = np.concatenate(blocks) if self.size > 1 else np.zeros(0, np.uint8)
            cb = np.asarray([b.size for b in blocks], dtype=np.int64)
            if int(cb.sum()) >= 2**31:
                raise ValueError(
                    f"a row scatter of {int(cb.sum())} bytes overflows MPI's int displacements"
                )
            sc = np.ascontiguousarray(cb, dtype=np.int32)
            sd = np.ascontiguousarray(np.concatenate([[0], np.cumsum(cb)[:-1]]), dtype=np.int32)
            recv = np.zeros(0, np.uint8)
        else:
            send, sc, sd = np.zeros(0, np.uint8), np.zeros(0, np.int32), np.zeros(0, np.int32)
            recv = np.empty(int(cast("np.ndarray", counts)[self.rank]) * row_b, dtype=np.uint8)
        code = self.lib.MPI_Scatterv(
            self._p(send),
            self._p(sc),
            self._p(sd),
            self.BYTE,
            self._p(recv),
            int(recv.size),
            self.BYTE,
            0,
            self.comm,
        )
        if code != 0:
            raise RuntimeError(f"MPI_Scatterv failed with rc={code}")
        return None if self.rank == 0 else recv.view(dt).reshape((-1,) + tail)

    def gather_index(self, local: "np.ndarray") -> "list | None":
        """Every rank's int64 index array, gathered to rank 0 as a list in rank order.

        Every rank's int64 index array, gathered to rank 0 as a list in rank order (None elsewhere):
        how rank 0 learns each rank's rows once per structure.

        Args:
            local: This rank's index array.

        Returns:
            Every rank's array in rank order, on rank 0; None elsewhere.
        """
        loc = np.ascontiguousarray(local, dtype=np.int64)
        ones, ranks = np.ones(self.size, np.int64), np.arange(self.size, dtype=np.int64)
        lens = self.gatherv(np.asarray([float(loc.size)]), ones, ranks, self.size)
        n = None if lens is None else np.asarray(lens, dtype=np.int64)
        counts = n if n is not None else np.zeros(self.size, np.int64)
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        vals = self.gatherv(loc.view(np.float64), counts, first, int(counts.sum()))
        if vals is None:
            return None
        flat = vals.view(np.int64)
        return [flat[first[r] : first[r] + counts[r]].copy() for r in range(self.size)]

    # ---- the array-bearing command protocol -----------------------------------
    def send_command(self, cmd: str, meta: dict, arrays: dict, rows: "dict | None" = None) -> None:
        """Send one command, its header and its arrays, from the root.

        Root: one command = a pickled header ``(cmd, meta, specs)`` through `bcast_obj` (which
        wakes the workers) followed by each array's raw buffer. ``arrays`` maps names to ndarrays or
        None; a None travels in the header. ``rows`` maps a name to the per-rank row sets its array
        is scattered by (`_scatterv_rows`) instead of broadcast whole.

        Args:
            cmd: The command.
            meta: Its header.
            arrays: Its arrays by name, a None travelling in the header.
            rows: The per-rank row sets of the arrays scattered by rows, or None.

        Raises:
            TypeError: If an array's dtype cannot be broadcast bitwise.
        """
        specs, live = cast("list[tuple[str, Any]]", []), []
        for name, a in arrays.items():
            if a is None:
                specs.append((name, None))
                continue
            a = np.ascontiguousarray(a)
            if a.dtype.hasobject or not a.dtype.isnative:
                raise TypeError(f"{name}: dtype {a.dtype} cannot be broadcast bitwise")
            if rows is not None and name in rows:
                idx = rows[name]
                specs.append((name, ("rows", a.shape, a.dtype.str, [int(len(i)) for i in idx])))
                live.append((a, idx))
            else:
                specs.append((name, (a.shape, a.dtype.str)))
                live.append((a, None))
        self.bcast_obj((cmd, meta, specs))
        for a, idx in live:
            if idx is None:
                self.bcast_array(a)
            else:
                self._scatterv_rows(a, idx)

    def recv_command(self) -> tuple:
        """Receive the next command on a worker.

        A worker: block (asleep) for the next command -> ``(cmd, meta, arrays)``; an
        array sent by rows arrives as a `RowsPart`.

        Returns:
            ``(cmd, meta, arrays)``.
        """
        cmd, meta, specs = cast("tuple", self.bcast_obj())
        arrays: dict[Any, Any] = {}
        for name, spec in specs:
            if spec is None:
                arrays[name] = None
            elif len(spec) == 4 and spec[0] == "rows":
                _, shape, dtype, counts = spec
                block = self._scatterv_rows(shape=shape, dtype=dtype, counts=counts)
                arrays[name] = RowsPart(cast("np.ndarray", block), tuple(shape), np.dtype(dtype))
            else:
                arrays[name] = self.bcast_array(None, shape=spec[0], dtype=spec[1])
        return cmd, meta, arrays


class RowsPart:
    """A worker's share of an array scattered by rows.

    ``rows`` is its rows in the order the root's row set listed them, ``shape`` and ``dtype`` the
    whole array's. The receiving context, which holds that row set, rebuilds what it needs.
    """

    __slots__ = ("rows", "shape", "dtype")

    def __init__(self, rows: np.ndarray, shape: tuple, dtype: "DTypeLike") -> None:
        """Hold a worker's rows of a scattered array.

        Args:
            rows: Its rows, in the order the root's row set lists them.
            shape: The whole array's shape.
            dtype: The whole array's dtype.
        """
        self.rows, self.shape, self.dtype = rows, shape, dtype


def served_transport() -> "FoMpi":
    """The FO world's transport, in one place so a control-flow row can fake it.

    The FO world's transport, in one place so a control-flow row can fake it
    (`tests/unit/test_runtime_served.py` drives every lifecycle invariant with no MPI at all).

    Returns:
        The transport.
    """
    return FoMpi()


_reduction_binding = None


def _reduction_transport() -> "FoMpi":
    """The binding :func:`reduce_add` moves its rows through.

    The served world's own transport, or — in the replicated shape, which has none — one bound here
    once, with the same checks (it issues no communication until a reduction does).

    Returns:
        The transport.
    """
    global _reduction_binding
    if transport is not None:
        return transport
    if _reduction_binding is None:
        _reduction_binding = served_transport()
    return _reduction_binding


def enter_served_world() -> int:
    """All ranks call this, once.

    Declares the PETSc world rank-0-driven and binds the transport (no collective is issued here).
    Returns this rank. At ``size == 1`` the world is trivially served — there is nobody to drive —
    so every `driving()`-guarded broadcast is a no-op by construction, which is the hard limit the
    np=1 gates and the banked digests rely on.

    Returns:
        This rank.
    """
    global served, transport
    if served:
        return communicator().getRank()
    transport = served_transport()
    served = True
    return transport.rank


def in_served_world() -> bool:
    """Whether this process entered a served world.

    Returns:
        Whether it did.
    """
    return served


def driving() -> bool:
    """True on rank 0 of a served world with workers.

    The one rank whose collective-entering calls must broadcast first.

    Returns:
        Whether this rank drives.
    """
    return served and transport is not None and transport.rank == 0 and transport.size > 1


def serving() -> bool:
    """True on a worker rank of a served world.

    Returns:
        Whether this rank serves.
    """
    return served and transport is not None and transport.rank != 0


def send_command(
    cmd: str, meta: "dict | None" = None, arrays: "dict | None" = None, rows: "dict | None" = None
) -> float:
    """Broadcast one command from rank 0 and time it.

    Rank 0 only: broadcast one command; returns the seconds it took (the
    state-scatter tick the solve ledger banks as ``served_bcast``). ``rows`` names the
    arrays scattered by rows rather than broadcast (`FoMpi.send_command`).

    Args:
        cmd: The command.
        meta: Its header, or None.
        arrays: Its arrays by name, or None.
        rows: The per-rank row sets of the arrays scattered by rows, or None.

    Returns:
        The seconds the broadcast took.

    Raises:
        RuntimeError: If this rank is not driving a served world.
    """
    import time

    if not driving():
        raise RuntimeError("send_command: this rank is not driving a served world")
    t0 = time.perf_counter()
    cast("FoMpi", transport).send_command(cmd, dict(meta or {}), dict(arrays or {}), rows=rows)
    return time.perf_counter() - t0


def gather_index(local: "np.ndarray") -> "list | None":
    """Every rank's int64 index array to rank 0, in rank order.

    Every rank's int64 index array to rank 0, in rank order (None elsewhere) — on the served world's
    transport (`FoMpi.gather_index`); collective, called by every rank.

    Args:
        local: This rank's index array.

    Returns:
        Every rank's array in rank order, on rank 0; None elsewhere.
    """
    return cast("FoMpi", transport).gather_index(local)


def recv_command() -> tuple:
    """A worker: block (asleep) for the next command -> ``(cmd, meta, arrays)``.

    Returns:
        ``(cmd, meta, arrays)``.

    Raises:
        RuntimeError: If this rank is not a served worker.
    """
    if not serving():
        raise RuntimeError("recv_command: this rank is not a served worker")
    return cast("FoMpi", transport).recv_command()


def release_workers() -> None:
    """Rank 0: send ``exit`` exactly once.

    Idempotent — a second call is a no-op, so a driver that released and a ``finally`` that releases
    again cannot broadcast to ranks that have already left their loop.
    """
    global served, transport
    if not served or transport is None:
        return
    if transport.rank == 0 and transport.size > 1:
        transport.send_command("exit", {"reason": "released"}, {})
    transport = None
    served = False


def leave_served_world() -> None:
    """A worker: forget the served world after its serve loop returned."""
    global served, transport
    transport = None
    served = False


def rank0_drives(worker: "Callable[[], object]", driver: "Callable[[], int]") -> object:
    """**The FO entry point under `mpiexec`**.

    All ranks enter; workers run ``worker()`` (which returns when released) and rank 0 runs
    ``driver()``, releasing the workers EXACTLY ONCE in a ``finally`` whether the driver returned or
    raised. Returns the driver's value on rank 0 and the worker's on a worker, verbatim. petsc4py
    owns MPI_Init/Finalize, and the release is the solver's ``exit``.

    At ``size == 1`` it is ``driver()`` (no world to enter, nothing to release), so a serial
    invocation is the plain call.

    Args:
        worker: A worker's program.
        driver: Rank 0's program.

    Returns:
        The driver's value on rank 0, the worker's on a worker.
    """
    if communicator().getSize() == 1:
        return driver()
    rank = enter_served_world()
    if rank != 0:
        try:
            return worker()
        finally:
            leave_served_world()
    try:
        return driver()
    finally:
        release_workers()


def petsc_event_report() -> dict:
    """PETSc's per-population event report, imported where it is read.

    The trajectory bank asks for it only under the FO backend with the log begun.

    Returns:
        The report.
    """
    from jaxmali.runtime.petsc import event_report

    return event_report()


def fo_served() -> bool:
    """Is this FO run rank-0-driven?

    The one reading: :func:`launch`'s branch and the run's configuration record
    (`records.run_config`'s ``fo_shape``) ask this, so the provenance a banked run carries cannot
    disagree with the shape it ran.

    Served by default; `JAXMALI_FO_REPLICATED=1` opts out, and `JAXMALI_FO_SERVED=1` forces it on.

    Returns:
        Whether the run is rank-0-driven.
    """
    if os.environ.get("JAXMALI_FO_SERVED") == "1":
        return True
    return os.environ.get("JAXMALI_FO_REPLICATED", "0") != "1"


def launch(body: Callable[[], int], serve: Callable[[], Any], *, fo: bool, petsc_log: bool) -> int:
    """One run in the FO WORLD'S shape.

    ``body`` on every rank, or rank 0 driving and the others in ``serve``; ``fo`` and ``petsc_log``
    are the entry's readings of the backend and of ``JAXMALI_FO_PETSC_LOG``. A non-FO backend is
    ``body()``.

    **`--backend fo` at np > 1 has TWO shapes, and served is the default** (:func:`fo_served`). The
    rank-0-driven shape runs through :func:`rank0_drives`: rank 0 runs ``body`` (the whole
    prognostic loop, once); every other rank runs ``serve`` (`solver.fo.solve.serve_fo_workers`),
    which holds a solver context and nothing else (no model, no mesh, no forcings, no full-domain
    FEM grid) and enters each PETSc collective when rank 0's context broadcasts the command. The
    trajectory is bitwise the replicated one (the workers' kernels see the same bytes;
    `tests/petsc/test_fo_served.py`), and the summed peak RSS falls by the replicated copies.
    `JAXMALI_FO_REPLICATED=1` selects the replicated shape, ``body`` on every rank.

    Each rank writes its role and counts to `<out-dir>/_ranks/rank<k>.json`: the driver from
    `runtime/run.py`, a served worker from `serve_fo_workers` when the worker ledger is on, and a
    served worker's says `model_steps: 0`.

    Args:
        body: The run.
        serve: A worker's serve loop.
        fo: Whether the backend is FO.
        petsc_log: Whether ``JAXMALI_FO_PETSC_LOG`` asks for PETSc's event log.

    Returns:
        The run's exit status.
    """
    # **Served is the default at np > 1.** It beats the replicated shape on both axes on the same
    # tree at production scale (summed peak RSS and s/Newton, Newton and KSP counts identical), and
    # the trajectory difference between the two shapes is at the np=16 repeat floor.
    # `JAXMALI_FO_REPLICATED=1` selects the replicated shape, which stays gated
    # (`tests/petsc/test_fo_served.py` runs both at np=2 and compares every output with
    # `array_equal`). A flag is admitted for what cannot change the trajectory, and this is that.
    #
    # The V-cycle attribution: PETSc's event log is begun here, on every rank, together, before the
    # ranks part, never inside a solve: the begin duplicates PETSC_COMM_WORLD (collective), and a
    # served worker asleep in its wake loop never answers it. Off unless asked for.
    if fo and petsc_log:
        ensure_initialized()
        begin_event_log()
    if fo and fo_served():
        ensure_initialized()
        if communicator().getSize() > 1:
            return int(cast("int | None", rank0_drives(serve, body)) or 0)
    return body()
