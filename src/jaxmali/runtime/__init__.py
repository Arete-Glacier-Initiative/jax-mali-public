"""The runtime family: execution machinery, classified by what it is.

The family holds the MPI world's lifecycle, rank-0-drives command transport, the worker serve loop,
the launch in `run.py` and a run's record in `records.py`, classified by what it is, not by who
calls it. The architecture test holds its imports: it may not import the inversion, the optimizer or
the data layer.

This module owns the process's XLA:CPU pool, its compilation cache and the netCDF lock.
"""

import os
import tempfile
import threading
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Any

#: The process's netCDF lock. netCDF-C, and the HDF5 under it, is not thread-safe, and XLA:CPU runs
#: a scan's independent host callbacks concurrently (`solver.fo.head._serialised`): the forcing
#: reads (`forcing.streams.RecordSource`, a ``pure_callback``) and the stream writer's step
#: (`solver.mali.output.RunWriter`, a ``jax.debug.callback``) among them. Two reads entering
#: netCDF-C at once fail with ``NetCDF: HDF error`` and then a segmentation fault. Every netCDF call
#: a host callback makes holds it, so a rank's stream I/O is serial, as MALI's is. Re-entrant: a
#: writer holding it may read the grid.
NETCDF_LOCK = threading.RLock()

#: The thread name XLA:CPU gives every worker of its intra-op Eigen pool. It is
#: the one observable that says how wide that pool actually is — see
#: :func:`observed_xla_pool`. A jax bump that renames it must go red rather than
#: silently mis-key the compilation cache, which is what
#: ``test_the_XLA_pool_is_OBSERVABLE_by_thread_name`` is for.
XLA_POOL_THREAD = "tf_XLAEigen"

#: ``JAXMALI_XLA_POOL=<n>`` forms the pool at ``n`` before anything compiles (see
#: :func:`form_xla_pool`): a launcher override, never a default.
POOL_ENV = "JAXMALI_XLA_POOL"


def observed_xla_pool() -> int:
    """This process's XLA:CPU intra-op parallelism, observed: the live ``tf_XLAEigen`` threads.

    **Why an observation and not the affinity.** The affinity is what jax reads when it builds the
    pool; it is not what the pool is afterwards. The two come apart the moment anything narrows the
    mask, lets jax form the pool, and widens back, which is exactly what :func:`form_xla_pool` does.
    A key derived from the mask would then read 2 while the executables were compiled at 1: the
    contamination the keying exists to prevent (identical cache keys, different adjoints; see
    ``configure_compilation_cache``). The thread count follows the mask at formation and is
    unchanged by a later widening, which is both what makes the lever work and what makes this the
    right thing to key on.

    Returns:
        The live pool threads, ``0`` when the pool has not been formed yet.
    """
    n = 0
    try:
        tasks = os.listdir("/proc/self/task")
    except OSError:
        return 0
    for t in tasks:
        try:
            with open(f"/proc/self/task/{t}/comm") as fh:
                if fh.read().strip() == XLA_POOL_THREAD:
                    n += 1
        except OSError:
            continue
    return n


def _force_xla_pool() -> None:
    """Run the smallest possible computation, so the pool exists and can be observed.

    Pool formation is otherwise an accident of whichever op ran first; this makes it an event the
    runtime owns.
    """
    import jax.numpy as jnp

    jnp.ones((2,)).sum().block_until_ready()


def _one_cpu_per_core(cpus: "set[int] | list[int]") -> list[int]:
    """One logical CPU per physical core of ``cpus``.

    The cores are read from ``/sys/.../topology/thread_siblings_list`` rather than assumed (a ``c``
    and ``c + PHYS`` layout is usual on x86 and is not guaranteed — the launch's binding reads the
    map for the same reason).

    Args:
        cpus: The logical CPUs.

    Returns:
        The first of ``cpus``, in order, on each physical core.
    """
    seen: set = set()
    out: list[int] = []
    for c in sorted(cpus):
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as fh:
                key = fh.read().strip()
        except OSError:
            key = str(c)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def form_xla_pool(width: "int | None" = None) -> int:
    """Form the XLA:CPU intra-op pool at ``width`` threads, and restore the mask.

    The default width is one thread per physical core of this process's current mask.

    **The production mask gives a two-thread pool on one core.** The launch's binding gives a rank
    one physical core and both its SMT siblings, a mask of two. jax reads that mask and builds a
    two-thread pool, partitioning the element batch across two threads that share one core's FP64
    units: partition overhead against no added throughput. ``--xla_cpu_multi_thread_eigen=false``
    does nothing.

    The pool is read once and baked in at compile time, so the lever is to narrow the affinity only
    while jax forms it and widen back: pool 1, mask still 2, the process ending with both CPUs. A
    rank that runs the prognostic scan is not narrowed (:func:`size_xla_pool`).

    **The default is physical cores, the rule one layer down**: the binding sets ``OMP_NUM_THREADS``
    to the physical core count, because the second hardware thread of a core is not a second core to
    a BLAS kernel. XLA's pool is the same quantity for the same reason.

    ``JAXMALI_XLA_POOL`` overrides the width, for a diagnostic run that wants a pool the default
    rule does not give. It is an override and is recorded as one: a run's record writes an
    ``xla pool override:`` line only when it is set (`runtime/records.py`).

    The pool cannot be formed twice (jax reads the affinity once), so a caller that arrives late at
    a different width is refused: it would otherwise get a key describing a pool it did not create.

    Args:
        width: The pool's threads; ``None`` for one per physical core.

    Returns:
        The observed pool.

    Raises:
        RuntimeError: When the pool already exists at a different width, or the narrowing did not
            land.
    """
    env = os.environ.get(POOL_ENV)
    if env:
        width = int(env)
    already = observed_xla_pool()
    mask = set(os.sched_getaffinity(0))
    narrowed = _one_cpu_per_core(mask) if width is None else sorted(mask)[: max(1, int(width))]
    want = len(narrowed)
    if already:
        if already != want:
            raise RuntimeError(
                f"form_xla_pool({width}): the XLA:CPU pool is already formed at {already} "
                f"threads and cannot be re-formed at {want} — it is read once, at the first "
                "computation, and baked into every executable compiled afterwards"
            )
        return already
    os.sched_setaffinity(0, set(narrowed))
    try:
        _force_xla_pool()
    finally:
        os.sched_setaffinity(0, mask)
    got = observed_xla_pool()
    if got != want:
        raise RuntimeError(
            f"form_xla_pool({width}): asked for {want} threads on CPUs {narrowed} and "
            f"observed {got} — the narrowing did not land, so every executable compiled "
            "after this point would carry a parallelism the cache key does not describe"
        )
    return got


def xla_parallelism() -> int:
    """This process's XLA:CPU intra-op parallelism: the pool, observed, formed first if need be.

    The affinity is what jax sizes the pool from, and therefore the right answer only in a process
    that never touches its own mask; :func:`form_xla_pool` touches it, so the key is the
    observation. **A key that cannot be computed raises**; it never falls back to a nearest match,
    because a wrong key is a stale executable with a different reduction order and no message.

    Returns:
        The pool's threads.

    Raises:
        RuntimeError: When no pool thread exists after a computation ran.
    """
    n = observed_xla_pool()
    if n:
        return n
    _force_xla_pool()
    n = observed_xla_pool()
    if n:
        return n
    raise RuntimeError(
        "xla_parallelism: no "
        f"{XLA_POOL_THREAD!r} thread exists after a computation ran — this jax "
        "no longer names its intra-op pool threads, so the compilation cache key "
        "cannot be computed and must not be guessed"
    )


#: A compilation-cache root shared between hosts, which outlives the temporary directory; unset,
#: each user keeps a cache of their own under the temporary directory.
CACHE_ROOT_ENV = "JAXMALI_JAX_CACHE_ROOT"
#: Where the kernel reads the host's product name from its firmware (DMI).
_DMI_PRODUCT = "/sys/devices/virtual/dmi/id/product_name"


def host_kind() -> str:
    """The host's kind, for a cache key shared between hosts.

    The kind is the product name the host's firmware reports through DMI (a cloud instance reports
    its instance type). **A key that cannot be computed raises**: an unreadable or empty name is
    refused, never replaced by a guess.

    Returns:
        The product name.

    Raises:
        RuntimeError: When the name is unreadable, or is not a product name.
    """
    try:
        kind = open(_DMI_PRODUCT).read().strip()
    except OSError as e:
        raise RuntimeError(
            f"host_kind: {_DMI_PRODUCT} is unreadable ({e}); a shared "
            "compilation cache cannot be keyed on this host"
        ) from e
    if not kind or "/" in kind:
        raise RuntimeError(f"host_kind: {_DMI_PRODUCT} reads {kind!r}, not a product name")
    return kind


def configure_compilation_cache() -> str:
    """Point JAX's compilation cache at a directory keyed on this process's XLA:CPU parallelism.

    The pool is formed at ``JAXMALI_XLA_POOL`` first when the launcher set one.

    **The keying is a correctness property, not a speed one.** A different parallelism gives a
    different reduction order and a different ``sha(dgdH)``, and a run reusing another parallelism's
    cache inherits that reduction order (the result follows the cache, not the run-time thread
    count). JAX's own cache key does not cover it: identical keys, different results. So a shared
    cache across parallelisms silently substitutes a different reduction order into the adjoint.

    **The pool is formed and the key is read in one place, and that is the point.** The two cannot
    come apart: whatever ``form_xla_pool`` built is what :func:`xla_parallelism` then observes.
    Keying on the affinity instead would read the mask the launcher left the process holding, which
    after the narrow→warm→widen lever is not the pool.

    **One definition, every caller**: pytest (``tests/conftest.py``) and every launched rank call
    this same function, so no path compiles uncached or unkeyed.

    **It must be called in the process that compiles, never inherited.** Under either MPI runtime a
    rank's parallelism may differ from its launcher's, and the key has to reflect that rank's,
    because that is what sets its reduction order. Passing a parent's directory down would key the
    cache to the wrong parallelism, precisely the failure the keying exists to prevent.

    Returns:
        The cache's directory.
    """
    import jax

    if os.environ.get(POOL_ENV):
        # The knob is never silent: a process that sets it and does not itself
        # call `form_xla_pool` still gets the pool it asked for, and the key that
        # goes with it. `form_xla_pool` reads the override itself, so the width
        # is resolved in one place.
        form_xla_pool()
    d = os.environ.get("JAXMALI_JAX_CACHE_DIR")
    if d is None and os.environ.get(CACHE_ROOT_ENV):
        # A shared root outlives a reboot, and is keyed on the host's kind as well: the temporary
        # directory may empty at every boot, so every first run after one recompiles. An
        # executable is compiled for its host's CPU, and one kind of host's must not be served to
        # another's, so the kind (its product name) is part of the directory beside the pool.
        d = os.path.join(
            os.environ[CACHE_ROOT_ENV], host_kind(), f"jaxmali-jaxcache-p{xla_parallelism()}"
        )
    if d is None:
        d = os.path.join(
            tempfile.gettempdir(), f"jaxmali-jaxcache-{os.getuid()}-p{xla_parallelism()}"
        )
    jax.config.update("jax_compilation_cache_dir", d)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    slots = os.environ.get(COMPILE_SLOTS_ENV)
    if slots:
        bound_concurrent_compiles(int(slots))
    compile_meter()
    return d


#: JAX's own compile events, by the meter's name for each. ``executable`` is `pxla.py`'s span around
#: ``compile_or_get_cached`` (a cache hit's read or a miss's compile and write), ``cache_read`` a
#: hit's read alone (`compiler.py:425-441`), ``trace`` and ``lower`` the jaxpr trace and the MLIR
#: lowering (`dispatch.py:59-61`)
_COMPILE_EVENTS = {
    "/jax/core/compile/backend_compile_duration": "executable",
    "/jax/compilation_cache/cache_retrieval_time_sec": "cache_read",
    "/jax/core/compile/jaxpr_trace_duration": "trace",
    "/jax/core/compile/jaxpr_to_mlir_module_duration": "lower",
}
_COMPILE_METER: dict[str, list] = {}


def compile_meter() -> dict[str, list]:
    """This process's seconds and counts of JAX's compile events.

    The meter is ``{name: [seconds, count]}`` with the names of :data:`_COMPILE_EVENTS`, summed
    since it was installed. It is installed once, by the first call
    (:func:`configure_compilation_cache` makes it in every process that compiles), as a listener on
    JAX's own monitoring events; later calls return the same live dict, so a caller reads a
    portion's share as the difference of two copies.

    **Why**: an eager walk dispatches every primitive as its own executable, and under a 0.0 s
    threshold every one is a persistent-cache entry, so its first call per shape reads the cache's
    directory (`configure_compilation_cache`). The heating export at an unrebound state is such a
    walk, and without the meter its time has no split between the executables' reads and the
    arithmetic.

    **A clock, not a change**: the listener adds to two numbers and returns. It reads no array and
    alters no option, and JAX calls it after the event it reports.

    Returns:
        The live meter.
    """
    if _COMPILE_METER:
        return _COMPILE_METER
    from jax import monitoring

    for name in _COMPILE_EVENTS.values():
        _COMPILE_METER[name] = [0.0, 0]

    def _on_duration(event: str, duration_secs: float, **_kw: str | int) -> None:
        name = _COMPILE_EVENTS.get(event)
        if name is not None:
            m = _COMPILE_METER[name]
            m[0] += float(duration_secs)
            m[1] += 1

    monitoring.register_event_duration_secs_listener(_on_duration)
    return _COMPILE_METER


#: ``JAXMALI_COMPILE_SLOTS=<k>``: at most ``k`` processes of one host compile an XLA executable at
#: once (:func:`bound_concurrent_compiles`, installed by :func:`configure_compilation_cache` in
#: every process that compiles). Unset: no bound. A launcher override, as :data:`POOL_ENV` is.
COMPILE_SLOTS_ENV = "JAXMALI_COMPILE_SLOTS"
#: the host-local directory of the slots' lock files (one per slot, shared by every process of one
#: user): a user's own, since another user's lock files would refuse its processes
COMPILE_SLOT_DIR = f"/dev/shm/jaxmali-compile-slots-{os.getuid()}"


def bound_concurrent_compiles(slots: int, slot_dir: str = COMPILE_SLOT_DIR) -> None:
    """At most ``slots`` processes of this host run XLA's backend compile at once.

    JAX's one compile entry, ``jax._src.compiler.backend_compile_and_load`` (`compiler.py:290`, on a
    cache miss from ``_compile_and_write_cache``, with no cache from ``compile_or_get_cached``), is
    wrapped so a process holds an exclusive ``flock`` on its slot's file (rank
    ``PMI_RANK mod slots``, the pid without a launcher rank) while it compiles.

    **Why**: at a high rank count every rank compiles the same derivative kernel cold at the same
    instant, and a compile's working set is per process, so the wave's peak is one compile per rank.
    Bounded, it is ``slots`` compiles.

    **It is motion**: the module, its options and the executable are untouched (the cache key is
    computed before the call), and only when a process compiles moves. A compile calls no MPI, so a
    process waiting for its slot holds no collective another needs; ``flock`` is released when the
    process exits. It is installed once per process.

    Args:
        slots: The processes that may compile at once.
        slot_dir: The directory of the slots' lock files.

    Raises:
        ValueError: When ``slots`` is below 1.
        RuntimeError: When a different bound is already installed.
    """
    import fcntl

    # JAX exports no route to its backend compile, so the bound wraps the private one
    from jax._src import compiler

    if slots < 1:
        raise ValueError(f"{COMPILE_SLOTS_ENV} must be a positive slot count, got {slots}")
    inner = compiler.backend_compile_and_load
    have = getattr(inner, "jaxmali_slots", None)
    if have is not None:
        if have != slots:
            raise RuntimeError(f"the compile bound is installed at {have} slots, not {slots}")
        return
    os.makedirs(slot_dir, exist_ok=True)
    rank = int(os.environ.get("PMI_RANK", os.getpid()))
    fd = os.open(os.path.join(slot_dir, f"slot{rank % slots}"), os.O_CREAT | os.O_RDWR, 0o666)

    def bounded(*args: object, **kwargs: object) -> object:  # JAX's own signature, passed through
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            return inner(*args, **kwargs)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    cast("Any", bounded).jaxmali_slots = slots
    compiler.backend_compile_and_load = bounded


def size_xla_pool(*, runs_the_model: bool) -> int:
    """Size this rank's XLA:CPU intra-op pool and return its observed width.

    **A rank that runs the prognostic scan must not be narrowed.** The production mask is fake
    parallelism (:func:`form_xla_pool`), and narrowing the pool to one thread speeds the residual
    and Jacobian kernels. On a rank that runs the scan the narrowed pool hangs the run: the startup
    solve completes on every rank and the first model step deadlocks, rank 0's threads all parked in
    ``futex_do_wait``. The same tree with the pool forced back to 2 runs; the hang recurs with the
    mask still at 2 and only the pool narrowed, and in the served shape with the driver narrowed.
    The binding was never the variable; the pool is.

    **But the served shape still unlocks the lever, one level in.** What hangs is the scan, not the
    solve: the pool-1 ranks converged the startup solve first. In the served shape (the default;
    ``JAXMALI_FO_REPLICATED=1`` opts out) only rank 0 runs the scan, so the workers, where the
    Jacobian kernels' wall lives, take the narrow pool while the driver keeps the wide one.

    **And the mixed pool is legitimate because the forward is bitwise across pools**, kept by
    `tests/petsc/test_fo_pool_bitwise.py`: that row is the gate this shape stands on.

    ``JAXMALI_XLA_POOL`` overrides both cases (`form_xla_pool` reads it).

    Args:
        runs_the_model: Whether this rank runs the prognostic scan.

    Returns:
        The observed pool.
    """
    from jaxmali.runtime import form_xla_pool, xla_parallelism

    if runs_the_model and not os.environ.get("JAXMALI_XLA_POOL"):
        # No narrowing: whatever jax builds from this rank's mask, which is what every banked run
        # used. Observed rather than assumed, so the compilation-cache key still describes the pool
        # that exists.
        return xla_parallelism()
    try:
        declared = int(os.environ.get("OMP_NUM_THREADS", "") or 0)
    except ValueError:
        declared = 0
    return form_xla_pool(declared or None)


#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "FoMpi": "jaxmali.runtime.petsc",
    "begin_event_log": "jaxmali.runtime.petsc",
    "configuration_diff": "jaxmali.runtime.records",
    "enter_served_world": "jaxmali.runtime.petsc",
    "halo_exchange": "jaxmali.runtime.petsc",
    "halo_plan": "jaxmali.runtime.petsc",
    "leave_served_world": "jaxmali.runtime.petsc",
    "no_event_span": "jaxmali.runtime.petsc",
    "parse_configuration_line": "jaxmali.runtime.records",
    "rank0_drives": "jaxmali.runtime.petsc",
    "read_rank_hwm": "jaxmali.runtime.records",
    "release_workers": "jaxmali.runtime.petsc",
    "run_config": "jaxmali.runtime.records",
    "served_transport": "jaxmali.runtime.petsc",
}


def __getattr__(name: str) -> object:
    """Import a name of the package's modules on first use.

    Args:
        name: The attribute requested of the package.

    Returns:
        The named function or class of the module `_LAZY` maps it to.

    Raises:
        AttributeError: The package has no attribute of that name.
    """
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target), name)
