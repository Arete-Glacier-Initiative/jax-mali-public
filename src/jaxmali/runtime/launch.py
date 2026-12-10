"""The FO MPI launch: ``python -m jaxmali.runtime.launch <np> <tool.py> [args...]``.

One launcher, so the launch's control flow is never copied. Each fact below is stated where it is
enforced:

1. FO runs under the MPI that PETSc builds with ``--download-mpich``, which petsc4py links. Two MPI
   implementations cannot initialize in one process, so mpiexec is resolved from petsc4py rather
   than from ``PATH``, and Open MPI's ``OMPI_MCA_*`` lever is not set here.
2. Binding is not optional. jax sizes its XLA:CPU intra-op pool from CPU affinity and ignores
   ``intra_op_parallelism_threads``, so unbound ranks oversubscribe the CPUs.
3. The ranks run the interpreter that runs the launch, never ``uv run``, which reinstalls jaxmali
   into the environment underneath a live run.

mpiexec starts each rank as ``<python> -I <this file> --bind <threads> <command...>``, the per-rank
binding, which sets the rank's CPU mask and environment and then runs the command in its place.
Isolated mode reads nothing but the standard library, so this module imports only that at its top.

Two queries print a launch's policy and exit, so a caller that starts Python itself runs under the
policy a launch runs under, with no second copy of the rule: ``--page-policy`` prints
``GLIBC_TUNABLES``, and ``--malloc-policy [np]`` prints the malloc pair as lines to ``eval``.
"""

import collections
import dataclasses
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from typing import NoReturn

#: the launch's name in its own messages and in the launch layer a run records
PROG = "jaxmali.runtime.launch"
#: the malloc pair (`_policy`), each variable with the value a launch gives it when unset
_PAIR = (("MALLOC_TRIM_THRESHOLD_", "0"), ("MALLOC_MMAP_THRESHOLD_", "131072"))
#: the variables a linear-algebra or OpenMP kernel sizes its threads from
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class _Refused(Exception):
    """A launch or a binding the settings or the host cannot give, with its exit status."""

    def __init__(self, code: int, message: str) -> None:
        """Hold the refusal.

        Args:
            code: The exit status the command reports.
            message: What was refused and why, written to standard error.
        """
        super().__init__(message)
        self.code = code


def _local_rank(environ: Mapping[str, str]) -> int:
    """Read this process's rank on its host, as the launcher's MPI names it.

    Args:
        environ: The environment.

    Returns:
        The rank, 0 when no MPI names it.
    """
    return int(
        _first_set(
            environ, "MPI_LOCALRANKID", "PMI_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", default="0"
        )
    )


def _first_set(environ: Mapping[str, str], *names: str, default: str) -> str:
    """Read the first of several variables that is set to a value that is not empty.

    Args:
        environ: The environment.
        *names: The variables, in order.
        default: The value when none is set.

    Returns:
        The first value that is not empty, or the default.
    """
    for name in names:
        if environ.get(name):
            return environ[name]
    return default


# ---- The per-rank binding ----
# Why a binding of our own and not `-bind-to`: hydra's `-bind-to core` gives each rank one core
# and has no width argument, and jax sizes its XLA:CPU intra-op pool from CPU affinity (note 2
# above), so a thread axis is a per-rank affinity width. Hydra is given `-bind-to none` and this
# binds, so there is one mechanism rather than two that can disagree.
#
# **The unit is a physical core, with both its hardware threads.** Binding a rank to one logical
# CPU deadlocked the first model step, every rank parked in ``futex_do_wait``: jax sizes the pool
# from the mask, and a rank that runs the scan on a pool of one hangs (`runtime.size_xla_pool`). At
# one thread a rank this reproduces `-bind-to core` exactly.
#
# The core-to-CPU map is read from the kernel through lscpu rather than assumed (the ``c`` and
# ``c + cores`` layout is usual on x86 but not guaranteed), and a binding refuses when ranks x
# threads does not fit.


def _core_map() -> list[tuple[int, int]]:
    """Read which physical core each logical CPU belongs to.

    Returns:
        Each online CPU and its core, in lscpu's order.
    """
    out = subprocess.run(
        ["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=True
    ).stdout
    rows = [ln.split(",") for ln in out.splitlines() if ln and not ln.startswith("#")]
    return [(int(cpu), int(core)) for cpu, core in rows]


@dataclasses.dataclass(frozen=True)
class _Layout:
    """How the ranks on a host are laid out over its physical cores.

    Attributes:
        threads: The cores a rank.
        phys: The host's physical cores.
        nloc: The ranks on this host, 0 when the launcher's MPI does not say.
        r0: The cores rank 0 is given.
        exclusive: Whether rank 0's cores are its own, the workers laid out after them.
        base: The first core the workers are laid out from.
        avail: The cores the workers are laid out over.
        workers: The ranks laid out.
        stride: The cores between two workers' first cores.
        fractional: Whether the slots are spaced by a fraction of a slot instead of by the stride.
    """

    threads: int
    phys: int
    nloc: int
    r0: int
    exclusive: bool
    base: int
    avail: int
    workers: int
    stride: int
    fractional: bool

    def start(self, i: int) -> int:
        """Find the first core of a worker's slot.

        Args:
            i: The worker's place among the ranks laid out.

        Returns:
            The slot's first physical core.
        """
        if self.fractional:
            return self.base + self.threads * ((i * (self.avail // self.threads)) // self.workers)
        return self.base + i * self.stride


# ---- A partial occupancy spreads over the host ----
# Starting rank r's cores at r x T packs the ranks into the first L3 groups and the first NUMA node
# when np x T is below the host's cores, and leaves the rest idle. The start is r x stride, stride =
# T x floor(cores / (np x T)): a multiple of T, so a rank's T cores never straddle an L3 group whose
# size T divides, and the ranks spread evenly over the host. At full occupancy (np x T = cores) the
# stride is T. np is the ranks on this host as the launcher's MPI names it; unset, the stride is T.
# `JAXMALI_FO_BIND_LAYOUT=packed` keeps r x T at every occupancy.
#
# Above half occupancy the integer stride is T, which packs the first NUMA node: with
# cores / 2 < np x T < cores the workers would fill the host from its first core, loading one node
# more than the other, and the slowest rank sets every collective. There a worker's slot is spaced
# by the fraction cores / (np x T) of T-wide slots (floor(i x slots / np)), so the idle cores spread
# over the host and each node carries its share.
#
# ---- Rank 0's wider mask may be its own ----
# `JAXMALI_FO_RANK0_EXCLUSIVE=1` (with `JAXMALI_FO_RANK0_CORES` above T) gives rank 0 cores
# 0..R0-1 and lays the workers out over the remaining cores, from core R0, by the same rule over
# what is left, so no core is shared. It is for a host with one hardware thread per core: rank 0
# runs the scan, and a pool of one deadlocks the model step (`runtime.size_xla_pool`), so there rank
# 0 needs two cores where one core's two threads give it a pool of two elsewhere.


def _layout(threads: int, phys: int, nloc: int, environ: Mapping[str, str]) -> _Layout:
    """Lay the ranks out over the host.

    Args:
        threads: The cores a rank.
        phys: The host's physical cores.
        nloc: The ranks on this host, 0 when the launcher's MPI does not say.
        environ: The environment, which selects rank 0's width, the layout and the exclusive mode.

    Returns:
        The layout.

    Raises:
        _Refused: On an unknown layout, or an exclusive rank 0 no wider than a worker.
    """
    r0 = int(environ.get("JAXMALI_FO_RANK0_CORES") or "1")
    layout = environ.get("JAXMALI_FO_BIND_LAYOUT") or "spread"
    if layout not in {"spread", "packed"}:
        raise _Refused(6, f"JAXMALI_FO_BIND_LAYOUT must be spread or packed, got {layout}")
    base, avail, workers = 0, phys, nloc
    exclusive = (environ.get("JAXMALI_FO_RANK0_EXCLUSIVE") or "0") == "1"
    if exclusive:
        if r0 <= threads:
            raise _Refused(
                7,
                "JAXMALI_FO_RANK0_EXCLUSIVE=1 needs JAXMALI_FO_RANK0_CORES above the threads "
                f"({r0} <= {threads})",
            )
        base, avail, workers = r0, phys - r0, nloc - 1
    spread = layout == "spread" and workers > 0
    stride = threads
    if spread and threads * (avail // (workers * threads)) > threads:
        stride = threads * (avail // (workers * threads))
    fractional = spread and stride == threads and workers * threads < avail
    return _Layout(threads, phys, nloc, r0, exclusive, base, avail, workers, stride, fractional)


# ---- Rank 0 may be given a wider mask ----
# `JAXMALI_FO_RANK0_CORES=<n>` gives rank 0 the first n physical cores while every worker keeps its
# own. Rank 0 drives the model step alone, and the workers sleep between commands, so their cores
# are idle during it. Rank 0 runs the scan, so its XLA:CPU pool is the one jax builds from its mask
# (`runtime.size_xla_pool`), and a wider mask widens it. The run stays bitwise because the forward
# is bitwise across pools (`tests/petsc/test_fo_pool_bitwise.py`).
#
# **It overlaps, and it has to.** At full occupancy the workers hold every core, so rank 0's extra
# cores are workers' cores. The workers are asleep during the model step, which this speeds, but
# the widening is paid for during the SNES, where every rank is busy. Workers are not moved, so
# `JAXMALI_FO_RANK0_CORES=1` is the default binding, bit for bit.
#
# `JAXMALI_FO_RANK0_MASK=gaps` (overlap mode, `JAXMALI_FO_RANK0_CORES` above T) gives rank 0 its own
# slot's T cores and then the lowest R0 - T cores that no worker's slot holds, in place of cores
# 0..R0-1. Every worker keeps its cores, and the mask keeps its width, so rank 0's pool is
# unchanged. Where the stride spaces the workers out, the range mask would share cores with the
# first workers; gaps shares none and moves no worker. Too few free cores refuses, as does gaps
# with the exclusive mode (no worker shares rank 0's cores there) or with no rank count. `range`
# (the default) is cores 0..R0-1.


def _rank0_gaps(lo: int, layout: _Layout) -> list[int]:
    """Give rank 0 its own slot and then the lowest cores no worker's slot holds.

    Args:
        lo: Rank 0's first core.
        layout: The layout.

    Returns:
        Rank 0's cores.

    Raises:
        _Refused: When fewer cores than rank 0's widening are free of workers.
    """
    t, wide = layout.threads, layout.r0 - layout.threads
    held = {c for r in range(1, layout.nloc) for c in range(layout.start(r), layout.start(r) + t)}
    free = [c for c in range(layout.phys) if not lo <= c < lo + t and c not in held]
    if len(free) < wide:
        raise _Refused(
            8,
            f"JAXMALI_FO_RANK0_MASK=gaps needs {wide} cores no worker holds; "
            f"the host has {len(free)}",
        )
    return list(range(lo, lo + t)) + free[:wide]


def _rank_cores(rank: int, layout: _Layout, mask: str) -> list[int]:
    """Choose a rank's physical cores.

    Args:
        rank: The rank on this host.
        layout: The layout.
        mask: Rank 0's widening, ``range`` or ``gaps``.

    Returns:
        The rank's cores.

    Raises:
        _Refused: When the cores are past the host's, on an unknown mask, or when gaps cannot apply.
    """
    t, r0, exclusive = layout.threads, layout.r0, layout.exclusive
    lo = 0 if exclusive and rank == 0 else layout.start(rank - 1 if exclusive else rank)
    hi = r0 - 1 if rank == 0 and r0 > t else lo + t - 1
    if hi >= layout.phys:
        raise _Refused(
            4,
            f"rank {rank} x {t} threads needs cores {lo}-{hi} but the host has {layout.phys} "
            "physical cores",
        )
    if mask not in {"range", "gaps"}:
        raise _Refused(8, f"JAXMALI_FO_RANK0_MASK must be range or gaps, got {mask}")
    if rank == 0 and r0 > t and mask == "gaps":
        if exclusive or layout.nloc <= 1:
            raise _Refused(
                8,
                "JAXMALI_FO_RANK0_MASK=gaps is the overlap mode's and needs the ranks on this "
                f"host (exclusive {int(exclusive)}, ranks {layout.nloc})",
            )
        return _rank0_gaps(lo, layout)
    return list(range(lo, hi + 1))


# ---- One logical CPU per core is selectable ----
# `JAXMALI_FO_CPUS_PER_CORE=1` gives a rank the first hardware thread of each of its cores instead
# of both. On a rank that runs the scan it gives a pool of one, which hangs (the binding's unit,
# above); in the served shape only rank 0 runs the scan. The default is every CPU of the core,
# which is `-bind-to core`.


def _bind_cpus(
    threads: int, core_map: list[tuple[int, int]], environ: Mapping[str, str]
) -> list[int]:
    """Choose this rank's CPUs.

    Args:
        threads: The cores a rank.
        core_map: Each CPU and its physical core.
        environ: The rank's environment: its rank and rank count, and the binding's settings.

    Returns:
        The CPUs, ascending.

    Raises:
        _Refused: When the settings or the host cannot give the binding.
    """
    rank = _local_rank(environ)
    nloc = int(
        _first_set(
            environ, "MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "PMI_SIZE", default="0"
        )
    )
    layout = _layout(threads, len({core for _, core in core_map}), nloc, environ)
    mask = environ.get("JAXMALI_FO_RANK0_MASK") or "range"
    cores = set(_rank_cores(rank, layout, mask))
    per_core = int(environ.get("JAXMALI_FO_CPUS_PER_CORE") or "0")
    seen: collections.Counter[int] = collections.Counter()
    cpus = []
    for cpu, core in core_map:
        if core in cores:
            seen[core] += 1
            if per_core == 0 or seen[core] <= per_core:
                cpus.append(cpu)
    if not cpus:
        raise _Refused(5, f"no CPUs for cores {min(cores)}-{max(cores)}")
    return sorted(cpus)


def _bind(threads: str, command: list[str], environ: Mapping[str, str]) -> NoReturn:
    """Bind this rank and run its command in its place.

    OpenMP counts physical cores: the second hardware thread of a core is not a second core to a
    linear-algebra kernel, and the threads are cores a rank. The malloc pair on the workers only
    (`_policy`) is set per rank here, because glibc reads it when the command starts; rank 0 keeps
    the dynamic thresholds its serial host work is fast under.

    Args:
        threads: The cores a rank, as the launch passes it.
        command: The command to run.
        environ: The rank's environment.
    """
    cpus = _bind_cpus(int(threads), _core_map(), environ)
    env = {**environ, **dict.fromkeys(_THREAD_VARS, threads)}
    if env.get("JAXMALI_MALLOC_PAIR_RANKS") == "workers" and _local_rank(environ) != 0:
        env.update({name: env.get(name) or value for name, value in _PAIR})
    os.execvpe("taskset", ["taskset", "-c", ",".join(map(str, cpus)), *command], env)


# ---- The page policy is part of the launch ----
# XLA:CPU allocates its buffers through glibc's malloc, and under `transparent_hugepage=madvise`
# nothing madvises them (numpy madvises its arrays of 4 MB and more itself; jax does not), so the
# Jacobian's working set sits on 4 KB pages and its kernels pay for the translation misses.
#
# `glibc.malloc.hugetlb=1` makes glibc ``MADV_HUGEPAGE`` its own chunks, which reaches every buffer
# XLA hands a kernel, the jit outputs included. The assembly kernels speed up and the peak resident
# set stays flat, which is why this is the default and THP `always` is not: that policy huge-pages
# every mapping in the process and grows the resident set.
#
# It needs no root and is per process, so it belongs to the launch rather than the host. An explicit
# `glibc.malloc.hugetlb=` in the caller's environment wins (0 measures without it); anything else in
# `GLIBC_TUNABLES` is kept.
#
# ---- The malloc pair, on the workers and not on rank 0 ----
# `MALLOC_TRIM_THRESHOLD_=0` with `MALLOC_MMAP_THRESHOLD_=131072` removes the arena's
# retained-but-free heap. That heap is each worker's, so the pair cuts the summed peak resident set
# by the workers' share. On rank 0 the pair costs wall time instead: under a fixed 128 KB mmap
# threshold every large host array is a fresh, page-faulted mapping, and rank 0's serial host work
# (the state's grid, the construct, the output maps) slows under it.
#
# So a launch with a rank count runs the pair on the workers only (`workers`): the binding exports
# it for every rank but 0, and rank 0 keeps glibc's dynamic thresholds. A query with no rank count
# keeps the pair on every rank. `JAXMALI_MALLOC_PAIR=0` (off everywhere: glibc's dynamic
# thresholds, which no value restores once the variable is set) and `=1` (on everywhere) stay
# selectable, and a caller's explicit `MALLOC_*` values win.


def _policy(np: str, environ: Mapping[str, str]) -> dict[str, str]:
    """Compose a launch's environment: the threads a rank, the malloc pair and the page policy.

    The threads a rank are a launcher concern, not a model one: jax sizes its pool from CPU
    affinity (note 2), so T threads a rank is T cores a rank, which the binding applies. One thread
    reproduces `-bind-to core` exactly.

    Args:
        np: The rank count, empty for a query that names none.
        environ: The caller's environment.

    Returns:
        The environment the launch hands mpiexec, before its launch layer.
    """
    env = dict(environ)
    threads = env.get("THREADS") or "1"
    env.update(dict.fromkeys(_THREAD_VARS, threads))
    env.pop("JAXMALI_MALLOC_PAIR_RANKS", None)
    choice = env.get("JAXMALI_MALLOC_PAIR") or ("workers" if re.fullmatch(r"[0-9]+", np) else "1")
    if choice == "workers":
        env["JAXMALI_MALLOC_PAIR_RANKS"] = "workers"
    elif choice != "0":
        env.update({name: env.get(name) or value for name, value in _PAIR})
    tunables = env.get("GLIBC_TUNABLES") or ""
    if "glibc.malloc.hugetlb=" not in tunables:
        env["GLIBC_TUNABLES"] = (
            f"{tunables}:glibc.malloc.hugetlb=1" if tunables else "glibc.malloc.hugetlb=1"
        )
    return env


def _query(argv: list[str], environ: Mapping[str, str]) -> str:
    """Answer a policy query.

    glibc reads `GLIBC_TUNABLES` and `MALLOC_*` when a process starts, so a caller ``eval``s the
    answer before it starts Python. A pair that is off is printed as ``unset``, never as an empty
    value: glibc reads an empty `MALLOC_*` as a number, and an empty value is not glibc's dynamic
    default.

    Args:
        argv: ``--page-policy``, or ``--malloc-policy`` and an optional rank count.
        environ: The caller's environment.

    Returns:
        The text to print.
    """
    env = _policy(argv[1] if len(argv) > 1 else "", environ)
    if argv[0] == "--page-policy":
        return env["GLIBC_TUNABLES"]
    names = [name for name, _ in _PAIR] + ["JAXMALI_MALLOC_PAIR_RANKS"]
    return "\n".join(f"export {n}={env[n]}" if env.get(n) else f"unset {n}" for n in names)


def _clock(seconds: float) -> str:
    """Write a duration as the shell's ``time`` does.

    Args:
        seconds: The duration.

    Returns:
        Minutes and seconds, such as ``1m2.345s``.
    """
    return f"{int(seconds // 60)}m{seconds % 60:.3f}s"


def _launch(np: str, tool: str, args: list[str], environ: Mapping[str, str]) -> int:
    """Run a tool on ranks of PETSc's MPI, each bound to its cores.

    Under mpiexec a rank's `sys.argv` begins at the tool: it cannot see the launch, the rank count,
    the binding or the page policy, which change a run's speed and memory and so belong in its
    provenance. The launch exports them as `JAXMALI_LAUNCH`, and the run writes the string into its
    directory's ``meta.txt`` beside the commit and the run configuration.

    The ranks receive the caller's environment, and the launch requires none of it: a variable is
    required where it is read. The reference tree, `JAXMALI_REFERENCE_DIR`, is never defaulted;
    the gates and captures that read it skip or refuse where it is unset, and a forward run of a
    case reads nothing from it.

    Args:
        np: The rank count.
        tool: The script each rank runs.
        args: The script's arguments.
        environ: The caller's environment.

    Returns:
        mpiexec's exit status.
    """
    # imported here: the queries and the binding read nothing but the standard library
    import petsc4py

    env = _policy(np, environ)
    threads = env["OMP_NUM_THREADS"]
    env["JAXMALI_LAUNCH"] = (
        f"{PROG} np={np} threads={threads} GLIBC_TUNABLES={env['GLIBC_TUNABLES']} "
        f"malloc_pair_ranks={env.get('JAXMALI_MALLOC_PAIR_RANKS') or 'all'}"
    )
    mpiexec = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    # say what the node looks like before anything is measured
    memory = subprocess.run(["free", "-g"], capture_output=True, text=True, check=False).stdout
    with open("/proc/loadavg") as fh:
        load = " ".join(fh.read().split()[:3])
    print(
        f"FO-MPI  np={np}  threads={threads}  tool={tool}  mpiexec={mpiexec}\n"
        f"        GLIBC_TUNABLES={env['GLIBC_TUNABLES']}  "
        f"MALLOC_TRIM_THRESHOLD_={env.get('MALLOC_TRIM_THRESHOLD_') or '<unset>'}\n"
        f"        args: {' '.join(args)}\n"
        f"{(memory.splitlines() + ['', ''])[1]}\n"
        f"        load: {load}",
        flush=True,
    )
    here = os.path.abspath(__file__)
    command = [mpiexec, "-n", np, "-bind-to", "none", sys.executable, "-I", here, "--bind"]
    command += [threads, sys.executable, tool, *args]
    start, before = time.monotonic(), os.times()
    rc = subprocess.run(command, env=env, check=False).returncode
    after = os.times()
    print(
        f"\nreal\t{_clock(time.monotonic() - start)}\n"
        f"user\t{_clock(after.children_user - before.children_user)}\n"
        f"sys\t{_clock(after.children_system - before.children_system)}",
        file=sys.stderr,
        flush=True,
    )
    if rc == 0:
        print("FO-MPI-DONE rc=0", flush=True)
    return rc


def _environment_at_start() -> dict[str, str]:
    """Read the environment this process was started with, as the kernel holds it.

    A launch hands its ranks its caller's environment. Run as a module, the launch has imported
    the package, and jax's import sets variables of its own when they are unset
    (``TF_CPP_MIN_LOG_LEVEL``, ``TPU_SKIP_MDS_QUERY``), which `os.environ` then carries.

    Returns:
        Each variable and its value.
    """
    with open("/proc/self/environ", "rb") as fh:
        entries = os.fsdecode(fh.read()).split("\0")
    return dict(entry.split("=", 1) for entry in entries if "=" in entry)


def main(argv: list[str]) -> int:
    """Launch, bind one rank, or answer a policy query.

    Args:
        argv: The command line after the program: ``<np> <tool.py> [args...]``,
            ``--bind <threads> <command...>``, ``--page-policy``, or ``--malloc-policy [np]``.

    Returns:
        The exit status.
    """
    environ = _environment_at_start()
    if argv[:1] in (["--page-policy"], ["--malloc-policy"]):
        print(_query(argv, environ))
        return 0
    bind = argv[:1] == ["--bind"]
    if len(argv) < (3 if bind else 2):
        form = "--bind <threads> <command...>" if bind else "<np> <tool.py> [args...]"
        print(f"usage: python -m {PROG} {form}", file=sys.stderr)
        return 2
    try:
        if bind:
            _bind(argv[1], argv[2:], environ)
        return _launch(argv[0], argv[1], argv[2:], environ)
    except _Refused as refusal:
        print(f"{PROG}: {refusal}", file=sys.stderr)
        return refusal.code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
