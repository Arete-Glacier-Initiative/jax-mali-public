"""The XLA:CPU intra-op pool is a variable this repository owns.

`tests/conftest.py` records that jax sizes that pool from CPU affinity, that
``intra_op_parallelism_threads`` in `XLA_FLAGS` is silently ignored, and that the partitioning is
baked in at compile time, which is why the persistent compilation cache's directory is keyed on it:
identical JAX cache keys return different adjoints at different pool widths. The pool itself needs
an owner too: `runtime/launch.py`'s binding gives a rank one physical core and both its SMT
siblings, jax reads that mask and builds a two-thread pool, and the two threads share one core's
double-precision units (slower residual and Jacobian assembly).

`runtime.form_xla_pool` narrows the mask only while jax forms the pool and widens back. From that
moment the affinity is not the pool, and a cache key derived from the mask would name a parallelism
the executables were not compiled at: the exact contamination the keying exists to prevent. So the
key is the observed pool (`tf_XLAEigen` threads), and these rows are what fires if it ever goes
back.

Every row runs a subprocess: pool formation happens once per process, so an in-process row could
only ever test whichever width this pytest already built. `fast` tier, 0 solves.
"""

import json
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Callable

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_REPO, ".venv", "bin", "python")


def _run(body: str, env_extra: dict | None = None) -> dict:
    """Run ``body`` in a fresh interpreter and return the JSON it prints last.

    Args:
        body: The program, run after the tree's own source is put first on the path.
        env_extra: Environment beside the parent's, the pool and cache keys unset.

    Returns:
        The last line's JSON.
    """
    env = dict(os.environ)
    env.pop("JAXMALI_JAX_CACHE_DIR", None)
    env.pop("JAXMALI_XLA_POOL", None)
    env.update(env_extra or {})
    src = "import json, os, sys\nsys.path.insert(0, %r)\n" % os.path.join(_REPO, "src") + body
    p = subprocess.run(
        [_PY if os.path.exists(_PY) else sys.executable, "-c", src],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO,
        timeout=600,
    )
    assert p.returncode == 0, f"subprocess failed rc={p.returncode}\n{p.stdout}\n{p.stderr}"
    return json.loads(p.stdout.strip().splitlines()[-1])


def _wide_enough() -> int:
    n = len(os.sched_getaffinity(0))
    if n < 2:
        pytest.skip(
            "fixture has no second logical CPU, so the pool and the mask cannot "
            "disagree here and the discriminator these rows turn on does not exist. "
            "The fixture that WOULD exercise it is any host with >= 2 logical CPUs."
        )
    return n


def test_the_XLA_pool_is_OBSERVABLE_by_thread_name() -> None:
    """The XLA pool is observable by its threads' name.

    The key rests on one observation — that XLA:CPU names its intra-op workers ``tf_XLAEigen`` — so
    a jax bump that renames them must go red here rather than make every key uncomputable at run
    time in a production process.

    Coverage asserted: the count is nonzero and equals the mask when nothing has narrowed it, which
    is the only configuration in which the pool and the affinity are known to agree. A row asserting
    only "nonzero" would pass on a pool of any width.
    """
    n = _wide_enough()
    out = _run(
        "from jaxmali.runtime import observed_xla_pool, XLA_POOL_THREAD\n"
        "before = observed_xla_pool()\n"
        "import jax.numpy as jnp\n"
        "jnp.ones((2,)).sum().block_until_ready()\n"
        "print(json.dumps({'name': XLA_POOL_THREAD, 'before': before,\n"
        "                  'after': observed_xla_pool(),\n"
        "                  'affinity': len(os.sched_getaffinity(0))}))\n"
    )
    assert out["before"] == 0, "the pool existed before any computation ran"
    assert out["after"] == out["affinity"] == n, (
        f"{out['name']} threads {out['after']} against a mask of {out['affinity']} — "
        "jax no longer sizes the pool from the affinity, or no longer names its "
        "pool threads, and `runtime.xla_parallelism` cannot compute the cache key"
    )


def test_the_compilation_cache_key_is_the_OBSERVED_POOL_and_not_the_AFFINITY() -> None:
    """The firing row: the compilation cache key is the observed pool, not the affinity.

    Form the pool at one thread, widen the mask back to the whole box, and the cache directory must
    say ``-p1``.

    It reads ``-pN`` — N being the mask — the moment anyone derives the key from
    ``sched_getaffinity`` again.

    The negative control is in the same subprocess: it also reports the key the affinity mask
    gives, and the row asserts the two disagree. Without that the assertion is vacuous on a
    one-CPU box, where the pool and the mask are both 1 and any key passes.
    """
    n = _wide_enough()
    out = _run(
        "from jaxmali.runtime import form_xla_pool, configure_compilation_cache\n"
        "formed = form_xla_pool(1)\n"
        "d = configure_compilation_cache()\n"
        "aff = len(os.sched_getaffinity(0))\n"
        "print(json.dumps({'formed': formed, 'dir': d, 'affinity': aff,\n"
        "                  'old_rule_dir': d.rsplit('-p', 1)[0] + '-p%d' % aff}))\n"
    )
    assert out["formed"] == 1
    assert out["affinity"] == n, "form_xla_pool did not restore the mask it narrowed"
    assert out["dir"].endswith("-p1"), (
        f"the cache directory is {out['dir']!r} after the pool was formed at 1 thread "
        f"with a mask of {out['affinity']} CPUs — the key is describing the MASK, not "
        "the POOL, so executables compiled at one parallelism will be reused at another"
    )
    # the control: the discriminator is live — the retired rule gives a different
    # answer here, so the assertion above could have failed.
    assert out["old_rule_dir"] != out["dir"], (
        "the affinity-derived key and the pool-derived key agree in this environment, "
        "so this row cannot fail on the defect it exists to catch"
    )


def test_a_SHARED_cache_root_keys_the_directory_on_the_HOST_KIND_beside_the_POOL(
    tmp_path: pathlib.Path,
) -> None:
    """A shared cache root keys the directory on the host's kind, beside the pool.

    ``JAXMALI_JAX_CACHE_ROOT`` puts the cache on a root that survives a reboot, at
    ``<root>/<host kind>/jaxmali-jaxcache-p<pool>`` — the pool keyed as before, the host's kind
    beside it, because an executable compiled for one CPU must not be served to another's.

    Three lanes in one subprocess (the function reads the environment at every call), the host's DMI
    name replaced by a file this row writes, so the row is the same on any host: the root set gives
    the keyed directory; unset, the user's own directory under the temporary directory; and a kind
    that cannot be read raises rather than sharing one directory between kinds (the negative
    control: the same call, the name file missing).

    Args:
        tmp_path: Where the row's files are written.
    """
    dmi = tmp_path / "product_name"
    dmi.write_text("example-product\n")
    root = str(tmp_path / "cache")
    out = _run(
        "from jaxmali import runtime as R\n"
        "R._DMI_PRODUCT = %r\n"
        "os.environ['JAXMALI_JAX_CACHE_ROOT'] = %r\n"
        "shared = R.configure_compilation_cache()\n"
        "del os.environ['JAXMALI_JAX_CACHE_ROOT']\n"
        "local = R.configure_compilation_cache()\n"
        "os.environ['JAXMALI_JAX_CACHE_ROOT'] = %r\n"
        "R._DMI_PRODUCT = %r\n"
        "try:\n"
        "    R.configure_compilation_cache()\n"
        "    unread = ''\n"
        "except RuntimeError as e:\n"
        "    unread = str(e)\n"
        "print(json.dumps({'shared': shared, 'local': local, 'unread': unread,\n"
        "                  'p': R.xla_parallelism()}))\n"
        % (str(dmi), root, root, str(tmp_path / "x"))
    )
    p = out["p"]
    assert out["shared"] == os.path.join(root, "example-product", f"jaxmali-jaxcache-p{p}"), out
    local = os.path.join(tempfile.gettempdir(), f"jaxmali-jaxcache-{os.getuid()}-p{p}")
    assert out["local"] == local, out
    assert "host_kind" in out["unread"], f"an unreadable host kind did not raise: {out}"


def test_form_xla_pool_defaults_to_PHYSICAL_cores_not_logical_CPUs() -> None:
    """`form_xla_pool` defaults to physical cores, not logical CPUs.

    The default width is one thread per physical core of the mask — the rule the binding already
    applies to ``OMP_NUM_THREADS`` (*"the second hardware thread of a core is not a second core to a
    BLAS kernel"*), applied to the one pool that had no owner.

    Skipped where the box exposes no SMT, because there the two readings coincide and the row would
    assert nothing.
    """
    cpus = sorted(os.sched_getaffinity(0))
    sibs = set()
    for c in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as fh:
                sibs.add(fh.read().strip())
        except OSError:
            sibs.add(str(c))
    if len(sibs) == len(cpus):
        pytest.skip(
            "fixture has no SMT sibling in this mask, so physical cores and logical "
            "CPUs are the same number here. The fixture that WOULD exercise it is an "
            "SMT host with both siblings of a core in the mask (production's is)."
        )
    out = _run(
        "from jaxmali.runtime import form_xla_pool\n"
        "print(json.dumps({'formed': form_xla_pool(),\n"
        "                  'affinity': len(os.sched_getaffinity(0))}))\n"
    )
    assert out["formed"] == len(sibs), (
        f"the default pool came out at {out['formed']} threads against {len(sibs)} "
        f"physical cores in a mask of {out['affinity']} logical CPUs"
    )
    assert out["formed"] < out["affinity"], "the default did not narrow anything"


def test_the_pool_cannot_be_formed_twice_at_a_DIFFERENT_width() -> None:
    """The pool cannot be formed twice at a different width.

    jax reads the affinity once, so a second `form_xla_pool` at another width cannot do what it
    says. It raises rather than returning a number the executables do not honour: a key that cannot
    be computed raises and never falls back to a nearest match, at the pool level.
    """
    _wide_enough()
    out = _run(
        "import jax.numpy as jnp\n"
        "jnp.ones((2,)).sum().block_until_ready()\n"
        "from jaxmali.runtime import form_xla_pool, observed_xla_pool\n"
        "try:\n"
        "    form_xla_pool(1)\n"
        "    raised = ''\n"
        "except RuntimeError as e:\n"
        "    raised = str(e)\n"
        "print(json.dumps({'raised': raised, 'pool': observed_xla_pool()}))\n"
    )
    assert "already formed" in out["raised"], (
        "form_xla_pool returned silently after the pool was already built at "
        f"{out['pool']} threads — the caller would then key its cache on a width "
        "no executable was compiled at"
    )


def test_JAXMALI_XLA_POOL_forms_the_pool_and_the_key_FOLLOWS_it() -> None:
    """`JAXMALI_XLA_POOL` forms the pool, and the key follows it.

    The production route: `runtime/launch.py`'s binding owns the mask and therefore the intended
    pool, and exports it; `configure_compilation_cache` forms it and reads the key from the same
    observation, in one call, so the two cannot come apart by construction.
    """
    n = _wide_enough()
    out = _run(
        "from jaxmali.runtime import configure_compilation_cache, observed_xla_pool\n"
        "d = configure_compilation_cache()\n"
        "print(json.dumps({'dir': d, 'pool': observed_xla_pool(),\n"
        "                  'affinity': len(os.sched_getaffinity(0))}))\n",
        env_extra={"JAXMALI_XLA_POOL": "1"},
    )
    assert (out["pool"], out["affinity"]) == (1, n)
    assert out["dir"].endswith("-p1"), out["dir"]


def _META_KW(worker_ledger: str) -> dict:
    """What the script passes `open_arm_meta` beside its own arguments.

    Args:
        worker_ledger: The value the script's ``--worker-ledger`` reads.

    Returns:
        The keyword arguments.
    """
    from jaxmali.runtime.records import repo_git
    from jaxmali.solver.factory import diss_budget_mb
    from jaxmali.validation.conformance import format_run_config

    return dict(
        git=repo_git,
        worker_ledger=worker_ledger,
        diss_budget_mb=diss_budget_mb(),
        format_run_config=format_run_config,
    )


def _driver_source_without_comments() -> str:
    """The driver's source, without its comments and docstrings.

    The driver is `examples/run_case.py`, `inversion/run.py` and `runtime/run.py`. A row asserting a
    call site on its source cannot be satisfied by prose describing one.

    Returns:
        The three sources, unparsed without their comments and docstrings.
    """
    import ast

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body.pop(0)
    return ast.unparse(tree)


def test_the_FO_DRIVER_SIZES_ITS_POOL_before_anything_compiles() -> None:
    """The call-site row: the FO driver sizes its pool before anything compiles.

    It is the one row the others cannot replace.

    `runtime.form_xla_pool` can be perfect and worth nothing if the production driver never calls it
    — the same gap as a capture harness that is never run. So this asserts the call, on
    comment-stripped source, and asserts it precedes `configure_compilation_cache()`: the pool must
    be formed before the key that describes it is read, and before any executable is built.

    It also asserts the call takes no width. Passing one here would move the decision out of
    `form_xla_pool`'s physical-core rule into a second place, and `JAXMALI_XLA_POOL` — which
    `form_xla_pool` reads itself — would then be silently ignored on the one path that matters.
    """
    src = _driver_source_without_comments()
    # the sizing sits beside `form_xla_pool` (`runtime/__init__.py`); the driver imports it back and
    # calls it at both entry points
    import inspect

    import jaxmali.runtime as rt

    assert "from jaxmali.runtime import size_xla_pool" in src
    assert "form_xla_pool(" in inspect.getsource(rt.size_xla_pool), (
        "the driver's pool sizing never calls form_xla_pool, so production runs "
        "with the pool jax builds from the SMT-sibling mask — the +9.1 % / +12.4 % "
        "fake parallelism the record measured"
    )
    # both entry points size it, and they size it differently. A rank that runs the prognostic scan
    # must not be narrowed: a pool of one deadlocks the first model step, while the startup solve
    # completes on the same ranks. The served worker runs no scan, so it takes the narrow pool,
    # which is where most of the Jacobian wall is.
    assert "size_xla_pool(runs_the_model=True)" in src, (
        "the model body does not size its pool, so the compilation-cache key is "
        "read from a pool nothing established"
    )
    import jaxmali.solver.factory as fac

    # the worker program is the served FO backend's, `solver/factory.py`'s
    assert "size_xla_pool(runs_the_model=False)" in inspect.getsource(fac.serve_fo), (
        "the served worker does not narrow its pool: fifteen of sixteen ranks keep "
        "the SMT-sibling pool, exactly where the Jacobian kernels run"
    )
    assert src.index("size_xla_pool(") < src.index("configure_compilation_cache()"), (
        "the driver sizes the pool AFTER keying the compilation cache, so the key "
        "describes a pool that did not exist when it was read"
    )


def _host_binding(tmp: pathlib.Path, cpus_per_core: int, cores: int) -> Callable[..., list[int]]:
    """A synthetic host, on which `runtime/launch.py`'s binding runs as it is.

    ``lscpu`` and ``taskset`` are replaced on ``PATH``, the first printing the map (``cpu c + j x
    cores`` on core ``c``), the second printing the list it was handed: the binding itself is what
    runs.

    Args:
        tmp: Where the host's commands are written.
        cpus_per_core: The host's hardware threads per core.
        cores: The host's cores.

    Returns:
        The binding of one rank on the host.
    """

    def bind(
        threads: int, np_: int, rank: int, extra: dict[str, str] | None = None, rc: int = 0
    ) -> list[int]:
        """The CPUs the binding gives one rank.

        Args:
            threads: The threads per rank.
            np_: The ranks.
            rank: The rank's local index.
            extra: The binding's environment, beside the parent's.
            rc: The exit code expected.

        Returns:
            The rank's CPUs, or none where the binding is expected to refuse.
        """
        bin_ = os.path.join(tmp, f"bin_{cpus_per_core}_{cores}")
        if not os.path.isdir(bin_):
            os.makedirs(bin_)
            with open(os.path.join(bin_, "map.txt"), "w") as fh:
                fh.write("# CPU,Core\n")
                for j in range(cpus_per_core):
                    for c in range(cores):
                        fh.write(f"{c + j * cores},{c}\n")
            with open(os.path.join(bin_, "lscpu"), "w") as fh:
                fh.write(f"#!/bin/bash\ncat {os.path.join(bin_, 'map.txt')}\n")
            with open(os.path.join(bin_, "taskset"), "w") as fh:
                fh.write('#!/bin/bash\necho "$2"\n')
            for f in ("lscpu", "taskset"):
                os.chmod(os.path.join(bin_, f), 0o755)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MPI_", "PMI_", "OMPI_"))}
        env.update(PATH=bin_ + os.pathsep + env["PATH"], MPI_LOCALRANKID=str(rank))
        env["MPI_LOCALNRANKS"] = str(np_)
        env.pop("JAXMALI_FO_RANK0_CORES", None)
        env.pop("JAXMALI_FO_BIND_LAYOUT", None)
        env.pop("JAXMALI_FO_RANK0_MASK", None)
        env.update(extra or {})
        p = subprocess.run(
            [
                sys.executable,
                "-I",
                os.path.join(_REPO, "src", "jaxmali", "runtime", "launch.py"),
                "--bind",
                str(threads),
                "true",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        assert p.returncode == rc, (p.returncode, p.stderr)
        return [int(c) for c in p.stdout.strip().split(",")] if rc == 0 else []

    return bind


def test_fo_bind_SPREADS_a_partial_occupancy_and_is_TODAYS_map_at_full(
    tmp_path: pathlib.Path,
) -> None:
    """The FO bind spreads a partial occupancy, and is the packed map at full.

    `runtime/launch.py`'s spread. The packed layout starts rank r's cores at r x T, so np x T below
    the box's cores packs the ranks into the first L3 groups and the first NUMA node. The default
    starts them at r x stride, stride = T x floor(cores / (np x T)). Two synthetic hosts: a wide one
    (192 cores, one thread each, 24 L3 groups of 8, NUMA nodes 0-95 / 96-191) and a two-thread one
    (16 cores, two threads each, CPU c and c + 16 on core c).

    1. Full occupancy is the packed map, bitwise: the wide host's np = 48 x 4 gives rank r cores
       4r..4r+3 (inside one L3 group, 24 ranks a node) and the two-thread host's np = 16 x 1 gives
       rank r both threads of core r, the `-bind-to core` map.
    2. A partial occupancy spreads: the wide host's np = 16 x 4 gives rank r cores 12r..12r+3,
       eight ranks a node, each inside one L3 group; the two-thread host's np = 8 x 1 gives rank r
       core 2r.

    The packed layout (clause 3) puts clause 2 onto cores 0-63 / cores 0-7: red there.

    Args:
        tmp_path: Where the row's files are written.
    """
    bind_wide = _host_binding(tmp_path, 1, 192)
    bind_smt = _host_binding(tmp_path, 2, 16)
    wide = {r: bind_wide(4, 48, r) for r in (0, 1, 2, 23, 24, 47)}
    for r, cpus in wide.items():
        assert cpus == list(range(4 * r, 4 * r + 4)), (r, cpus)
    smt = {r: bind_smt(1, 16, r) for r in (0, 1, 15)}
    for r, cpus in smt.items():
        assert cpus == [r, r + 16], (r, cpus)
    spread = {r: bind_wide(4, 16, r) for r in range(16)}
    for r, cpus in spread.items():
        assert cpus == list(range(12 * r, 12 * r + 4)), (r, cpus, "a partial occupancy packs")
        assert len({c // 8 for c in cpus}) == 1, (r, cpus, "a rank straddles an L3 group")
    per_node = [sum(1 for cpus in spread.values() if cpus[0] // 96 == n) for n in (0, 1)]
    assert per_node == [8, 8], per_node
    for r in (0, 3, 7):
        assert bind_smt(1, 8, r) == [2 * r, 2 * r + 16], r
    # 3. The replaced layout stays selectable: `packed` is r x T at every occupancy
    packed = {"JAXMALI_FO_BIND_LAYOUT": "packed"}
    assert bind_wide(4, 16, 5, packed) == [20, 21, 22, 23]
    assert bind_smt(1, 8, 3, packed) == [3, 19]
    # 4. Rank 0's wider mask may be its own: on the wide host's one thread per core rank 0 needs two
    #    cores for its pool of two, and with `JAXMALI_FO_RANK0_EXCLUSIVE=1` np = 191 x 1 gives
    #    rank 0 cores 0-1 and worker r core r + 1 — all 192 cores, none shared. Without it rank 0's
    #    widening overlaps worker 1's core, as `JAXMALI_FO_RANK0_CORES` alone does; exclusive with
    #    no widening is refused.
    own = {"JAXMALI_FO_RANK0_CORES": "2", "JAXMALI_FO_RANK0_EXCLUSIVE": "1"}
    assert bind_wide(1, 191, 0, own) == [0, 1]
    for r in (1, 2, 94, 95, 189, 190):
        assert bind_wide(1, 191, r, own) == [r + 1], r
    shared = {"JAXMALI_FO_RANK0_CORES": "2"}
    assert bind_wide(1, 191, 0, shared) == [0, 1]
    assert bind_wide(1, 191, 1, shared) == [1]
    bind_wide(1, 191, 1, {"JAXMALI_FO_RANK0_EXCLUSIVE": "1"}, rc=7)
    # 5. Above half occupancy the workers spread over both nodes: the integer stride is 1 there, and
    #    at np = 128 (rank 0 on cores 0-1, 127 workers) a stride of 1 packs 94 workers on node 0 and
    #    33 on node 1, which the balance below refuses. Each node carries its share and no core is
    #    shared; np = 64 (an integer stride of 3) is the stride's own map.
    for np_ in (128, 181):

        def core(r: int, np_: int = np_) -> int:
            return bind_wide(1, np_, r, own)[0]

        first, last = core(1), core(np_ - 1)
        assert first == 2 and last <= 191, (np_, first, last)
        assert core(2) > first and core(np_ - 2) < last, np_  # increasing, so no core is shared
        lo, hi = 1, np_ - 1  # the first worker on node 1, by bisection on the monotone layout
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (mid + 1, hi) if core(mid) < 96 else (lo, mid)
        on_node0 = lo - 1
        assert abs(on_node0 - (np_ - 1 - on_node0)) <= 1, (np_, on_node0)
    for r in (1, 2, 32, 63):
        assert bind_wide(1, 64, r, own) == [2 + 3 * (r - 1)], r


def test_fo_bind_GAPS_gives_rank_0_the_cores_NO_WORKER_holds_and_keeps_every_worker_and_the_width(
    tmp_path: pathlib.Path,
) -> None:
    """The gaps mask gives rank 0 the cores no worker holds, keeping every worker and the width.

    `JAXMALI_FO_RANK0_MASK=gaps`. On a 128-core box (one thread each) at np 64 with
    `JAXMALI_FO_RANK0_CORES=16`, the range mask gives rank 0 cores 0-15, inside which workers 1-7
    sit (cores 2-14). Gaps gives rank 0 core 0 and the odd cores 1-29: sixteen cores (so the pool
    jax sizes from the mask stays 16), none a worker's, and every worker's core is the range
    layout's. Unset or `range` is the range mask. It refuses with too few free cores (the two-thread
    host at np 16, every core a worker's), with the exclusive mode, and on an unknown value. A bind
    that ignores the variable gives rank 0 cores 0-15: red.

    Args:
        tmp_path: Where the row's files are written.
    """
    bind_128 = _host_binding(tmp_path, 1, 128)
    bind_smt = _host_binding(tmp_path, 2, 16)
    lines = {"JAXMALI_FO_RANK0_CORES": "16"}
    gaps = {**lines, "JAXMALI_FO_RANK0_MASK": "gaps"}
    assert bind_128(1, 64, 0, lines) == list(range(16))
    assert bind_128(1, 64, 0, {**lines, "JAXMALI_FO_RANK0_MASK": "range"}) == list(range(16))
    g0 = bind_128(1, 64, 0, gaps)
    assert g0 == [0] + list(range(1, 30, 2)), g0
    workers = {r: bind_128(1, 64, r, gaps) for r in range(1, 64)}
    for r, cpus in workers.items():
        assert cpus == [2 * r], (r, cpus)
    for r in (1, 7, 8, 63):
        assert bind_128(1, 64, r, lines) == workers[r], r
    assert not {c for cpus in workers.values() for c in cpus} & set(g0)
    # the two-thread host at np 16 x 1: every core is a worker's (or rank 0's own), so no gap exists
    bind_smt(1, 16, 0, {"JAXMALI_FO_RANK0_CORES": "8", "JAXMALI_FO_RANK0_MASK": "gaps"}, rc=8)
    bind_128(1, 64, 0, {**gaps, "JAXMALI_FO_RANK0_EXCLUSIVE": "1"}, rc=8)
    bind_128(1, 64, 0, {**lines, "JAXMALI_FO_RANK0_MASK": "odd"}, rc=8)


def test_WORKER_LEDGER_off_hands_the_workers_NO_ledger_path_and_the_meta_SAYS_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker ledger off hands the workers no ledger path, and the meta says so.

    The worker ledger is performance instrumentation inside the solver and can slow production, so
    the driver's `--worker-ledger off` hands `serve_fo_workers` no ``role_file`` while ``hwm_file``
    (each rank's peak, ``_rss/rank<k>.txt``) stays; the run's meta says so, and an unknown value is
    refused before any world starts. ``on`` (the default) is the call as it was. A driver that hands
    the path either way is red on the third call's ``None``.

    Args:
        monkeypatch: Stands in for the world, the pool and the workers' call.
    """
    import tempfile

    import jaxmali.runtime as rt
    import jaxmali.runtime.petsc as rp
    import jaxmali.solver.fo.solve as fs
    from jaxmali.runtime.records import open_arm_meta
    from jaxmali.solver.factory import serve_fo

    seen: list = []

    class _Comm:
        @staticmethod
        def getRank() -> int:
            return 3

    import jaxmali.solver.factory as fac

    # the worker program is `solver/factory.py`'s: its pool sizing is read there
    monkeypatch.setattr(fac, "size_xla_pool", lambda **k: 1)
    monkeypatch.setattr(rt, "configure_compilation_cache", lambda: None)
    monkeypatch.setattr(rp, "communicator", lambda: _Comm())
    monkeypatch.setattr(fs, "serve_fo_workers", lambda **k: seen.append(k))
    with tempfile.TemporaryDirectory() as d:
        metas = {}
        # each command line, and the value the script reads from it (`--worker-ledger`, ``on``
        # when absent)
        for argv, ledger in (
            ([], "on"),
            (["--worker-ledger", "on"], "on"),
            (["--worker-ledger", "off"], "off"),
        ):
            monkeypatch.setattr(sys, "argv", ["run_case.py", "case", *argv])
            serve_fo(d, ledger)
            open_arm_meta(d, "tmpl", 16, "fo", pool=1, **_META_KW(ledger))
            metas[tuple(argv)] = open(os.path.join(d, "meta.txt")).read()
    # an unknown value: the script, run as a command, refuses it before any world starts
    env = {**os.environ, "PYTHONPATH": os.path.join(_REPO, "src")}
    p = subprocess.run(
        [sys.executable, os.path.join(_REPO, "examples", "run_case.py"), "case"]
        + ["--worker-ledger", "x"],
        capture_output=True,
        text=True,
        env=env,
        cwd=_REPO,
        timeout=600,
    )
    assert p.returncode != 0 and "--worker-ledger must be one of" in p.stderr, p.stderr[-2000:]
    ranks = os.path.join(d, "_ranks", "rank3.json")
    assert [k["role_file"] for k in seen] == [ranks, ranks, None], seen
    assert all(k["hwm_file"] == os.path.join(d, "_rss", "rank3.txt") for k in seen), seen
    assert "worker ledger: off" in metas[("--worker-ledger", "off")]
    assert not any("worker ledger" in metas[a] for a in ((), ("--worker-ledger", "on")))


_STANDIN_CHILD = """
import json, os, sys, time
sys.path.insert(0, sys.argv[5])
from jax._src import compiler
def standin(*a, **k):
    t0 = time.time(); time.sleep(0.4); return [t0, time.time()]
compiler.backend_compile_and_load = standin
os.environ["PMI_RANK"] = sys.argv[3]
from jaxmali.runtime import bound_concurrent_compiles
bound_concurrent_compiles(int(sys.argv[1]), sys.argv[2])
time.sleep(max(0.0, float(sys.argv[4]) - time.time()))
print(json.dumps(compiler.backend_compile_and_load()))
"""


def _concurrency(lanes: dict, n: int = 4) -> dict:
    """The most stand-in compiles in flight at once, per lane.

    Each lane is ``{name: (slots, slot_dir)}``, over ``n`` processes, every lane's processes
    released at one instant (one import wait for all).

    Args:
        lanes: Each lane's slots and slot directory, by name.
        n: The processes per lane.

    Returns:
        Each lane's peak, by name.
    """
    import time

    start = time.time() + 10.0
    py = _PY if os.path.exists(_PY) else sys.executable
    src = os.path.join(_REPO, "src")
    procs = {
        (name, r): subprocess.Popen(
            [py, "-c", _STANDIN_CHILD, str(slots), d, str(r), str(start), src],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name, (slots, d) in lanes.items()
        for r in range(n)
    }
    spans: dict = {name: [] for name in lanes}
    for (name, _), p in procs.items():
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err[-2000:]
        spans[name].append(json.loads(out.strip().splitlines()[-1]))
    peaks = {}
    for name, sp in spans.items():
        live = peak = 0
        for _, d in sorted([(a, 1) for a, _ in sp] + [(b, -1) for _, b in sp]):
            live += d
            peak = max(peak, live)
        peaks[name] = peak
    return peaks


def test_the_COMPILE_BOUND_holds_at_most_its_SLOTS_compiling_and_sits_on_the_seam_JAX_calls(
    tmp_path: pathlib.Path,
) -> None:
    """The compile bound holds at most its slots compiling, and sits on the seam JAX calls.

    `runtime.bound_concurrent_compiles` (a run dies when hundreds of ranks compile one derivative
    kernel cold at once): four processes released together, each "compiling" a 0.4 s stand-in
    through the bound — at one slot no two overlap, at two slots (rank mod 2) at most two, at four
    all four (the negative control: the stand-ins do overlap unbounded, so the bound is what
    serialises them). And in a fresh process a real `jax.jit` compile goes through the wrapper
    (`JAXMALI_COMPILE_SLOTS` read by `configure_compilation_cache`), returning the unbounded value:
    the bound sits on the seam JAX actually calls, and moves no result.

    Args:
        tmp_path: Where the row's files are written.
    """
    import numpy as np

    peaks = _concurrency({k: (k, str(tmp_path / f"s{k}")) for k in (1, 2, 4)})
    assert peaks[1] == 1 and peaks[2] <= 2, peaks
    assert peaks[4] == 4, peaks  # the control: unbounded, they overlap
    got = _run(
        "from jax._src import compiler\n"
        "calls = []\n"
        "inner = compiler.backend_compile_and_load\n"
        "def counted(*a, **k):\n"
        "    calls.append(1); return inner(*a, **k)\n"
        "compiler.backend_compile_and_load = counted\n"
        "from jaxmali.runtime import configure_compilation_cache\n"
        "configure_compilation_cache()\n"
        "import jax, jax.numpy as jnp\n"
        "bound = getattr(compiler.backend_compile_and_load, 'jaxmali_slots', None)\n"
        "y = jax.jit(lambda x: jnp.sin(x) * 3.0 + x)(jnp.arange(5.0))\n"
        "print(json.dumps({'bound': bound, 'calls': len(calls), 'y': [float(v) for v in y]}))\n",
        {"JAXMALI_COMPILE_SLOTS": "3", "JAXMALI_JAX_CACHE_DIR": str(tmp_path / "cache")},
    )
    assert got["bound"] == 3 and got["calls"] >= 1, got
    x = np.arange(5.0)
    np.testing.assert_allclose(got["y"], np.sin(x) * 3.0 + x, rtol=1e-15)


def test_the_COMPILE_SLOT_files_are_each_users_own() -> None:
    """Each user's processes take their compile slots in a directory of that user's own.

    The first process on a host to bound its compiles creates the slot files, and a second user's
    processes could not open them. In two fresh processes whose user ids read differently, the
    default directory differs, and each names its own id.
    """
    body = "os.getuid = lambda: %d\nfrom jaxmali.runtime import COMPILE_SLOT_DIR\n"
    body += "print(json.dumps({'dir': COMPILE_SLOT_DIR}))\n"
    dirs = {uid: _run(body % uid)["dir"] for uid in (4242, 4343)}
    assert dirs[4242] != dirs[4343], dirs
    assert all(str(uid) in os.path.basename(d) for uid, d in dirs.items()), dirs
