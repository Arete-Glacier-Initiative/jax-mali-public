"""A run's records: its provenance and its ledgers, `meta.txt`'s lines and the per-rank peaks.

Execution machinery, so the runtime layer's; no other runtime module holds a run's records.

The meta format's keys are here too: every line a run writes under one of these markers is read back
by `parse_configuration_line`, so the marker and its reader live in one module.
"""

import glob
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.runtime.petsc import fo_served

if TYPE_CHECKING:
    from typing import IO, Any

    import jax

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.fo.head import FOBackend

#: The driver's own block in the run directory's `meta.txt`. Everything below
#: this marker was written by this process; everything above it (when there is
#: anything) by whatever launched it.
DRIVER_META_MARKER = "---- jaxmali driver meta ----"


#: The resolved operator configuration, enumerated. Every performance figure carries four qualifiers
#: (fixture, np, boot state, memo state). A spelling written into `meta.txt` only when overridden
#: leaves two runs that differ only in a default flipped between their commits with identical metas,
#: citable for each other. This line is the enumeration: every `FO_SPELLINGS` key as resolved
#: through the one resolver (env -> the case's file -> the table default) at the moment the backend
#: was built, plus the seam node kind. A line, never a `run config:` key, and not a disqualifier: it
#: is written on every FO run, and a run banked without it is reconstructed from the tree at its
#: commit, labelled as such.
OPERATOR_CONFIGURATION_MARKER = "operator configuration:"


#: the trust-region run's inner SOLVE, resolved (`study.TrustRegionConfig` with the method's own
#: default linearization applied): the second half of the same enumeration, written by the Hessian
#: methods only
INNER_SOLVE_MARKER = "inner solve:"


#: the trust-region run's outer loop spellings, resolved (`study.trust_region_loop`), registered
#: beside the inner-solve column, so on a line of their own
OUTER_LOOP_MARKER = "outer loop:"


#: the Gauss–Newton step's walks per control (`study.GN_FORWARDS`): a meta line of its own; a run
#: without it ran ``separate``, the only spelling there was
GN_FORWARD_MARKER = "gn forward:"


#: the derivative stores' bounds as the process resolved them: a run without this line ran the
#: constants (u* 256, tangent stash 256, J 96 MB per rank)
STORE_BOUNDS_MARKER = "store bounds:"


#: which derivative fills the J store keeps, as the process resolved it (`solve.jacobian_retain`): a
#: run without this line ran ``directed``, the only behaviour there was
JAC_RETAIN_MARKER = "jacobian retain:"


def jac_store_reading(be: "FOBackend") -> dict:
    """Rank 0's retained-Jacobian store as it stands, and every rank's owned row count.

    The bytes per state a bound in states is sized from. Empty where there is no context.

    Args:
        be: The FO backend.

    Returns:
        The store's reading, empty without a context.
    """
    ctx = getattr(be, "ctx", None)
    if ctx is None or not hasattr(ctx, "jac_store_bytes"):
        return {}
    store = getattr(ctx, "jac_store", {}) or {}
    rng = []
    mat = getattr(ctx, "mat", None)
    if mat is not None:
        rng = [int(x) for x in mat.getOwnershipRanges()]
    out = {
        "jac_store_entries": int(len(store)),
        "jac_store_bytes": int(ctx.jac_store_bytes()),
        "jac_store_ownership_ranges": np.asarray(rng, dtype=np.int64),
    }
    # the per-state store's two halves: the context's counters on rank 0 and the head's entries with
    # their host bytes (`FOBackend.lin_store_reading`)
    if hasattr(be, "lin_store_reading"):
        # the counts and bytes as ints; the held set and the scope as the spellings they are
        out.update(
            {
                k: (str(v) if isinstance(v, str) else int(v))
                for k, v in be.lin_store_reading().items()
            }
        )
    return out


#: the per-state linearization store as it stands: rank 0's context counters and the head's entries,
#: one line; a run without it ran `single` and held nothing
LIN_STORE_MARKER = "lin store:"


def lin_store_line(be: "FOBackend") -> "str | None":
    """The per-state store's counters at a run's end.

    `lin store:`: the per-state store's counters at the end of a run, or None where the backend
    has none (a non-FO backend, a backend built before the store existed).

    Args:
        be: The FO backend.

    Returns:
        The line, or None where the backend has no store.
    """
    if not hasattr(be, "lin_store_reading"):
        return None
    return format_configuration_line(LIN_STORE_MARKER, be.lin_store_reading())


def format_configuration_line(marker: str, conf: dict) -> str:
    """One `meta.txt` line: ``<marker> k1=v1 k2=v2 ...`` in key order.

    Values are rendered with ``str`` and REFUSED if they would not read back (a space or an ``=``
    inside a value would split into a different dict).

    Args:
        marker: The line's marker.
        conf: The configuration.

    Returns:
        The line.

    Raises:
        ValueError: If a value would not read back.
    """
    parts = []
    for k in sorted(conf):
        v = str(conf[k])
        if " " in v or "=" in v or " " in str(k) or "=" in str(k):
            raise ValueError(f"{marker} value {k}={v!r} would not round-trip")
        parts.append(f"{k}={v}")
    return f"{marker} " + " ".join(parts)


def parse_configuration_line(meta: str, marker: str) -> "dict | None":
    """The configuration a run's record wrote under a marker.

    The dict `format_configuration_line` wrote under ``marker``, or None when the run predates
    it: the last such line, because a directory a second run replaces keeps one driver block
    (`open_arm_meta`).

    Args:
        meta: The run's ``meta.txt`` text.
        marker: The line's marker.

    Returns:
        The configuration, or None where the run predates the marker.
    """
    found = None
    for line in meta.splitlines():
        if line.startswith(marker):
            body = line[len(marker) :].split()
            found = dict(kv.split("=", 1) for kv in body)
    return found


def configuration_diff(a: dict, b: dict) -> dict:
    """The keys on which two resolved configurations differ.

    ``{key: (a's value, b's value)}`` for every key on which two resolved configurations differ,
    a key absent on one side reading ``None`` there. Empty means the two runs ran the same resolved
    configuration, the precondition for any comparison of their walls.

    Args:
        a: One configuration.
        b: The other.

    Returns:
        ``{key: (a's value, b's value)}`` for each key that differs.
    """
    out = {}
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out[k] = (a.get(k), b.get(k))
    return out


def _thp_policy() -> str:
    """The kernel's active transparent-hugepage policy.

    The bracketed token in ``/sys/kernel/mm/transparent_hugepage/enabled``, which reads
    ``always [madvise] never``.

    **The bracket is the whole reading** and getting it wrong is silent: ``"never" in enabled`` is
    TRUE on every box. It is recorded because a system-wide ``THP=always`` appears in no file and
    moves both s/Newton and memory, so nothing downstream could otherwise tell such a run from a
    default one.

    Returns:
        The policy.
    """
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as fh:
            for tok in fh.read().split():
                if tok.startswith("[") and tok.endswith("]"):
                    return tok[1:-1]
    except OSError:
        pass
    return "<unknown>"


def repo_git(*a: str) -> str:
    """``git <a>`` in the checkout this module runs from, its output stripped.

    "" where git is unavailable (a run's provenance: the commit and the tree it loaded).

    Args:
        *a: The git command's arguments.

    Returns:
        Its output.
    """
    import subprocess

    repo = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    try:
        return subprocess.run(
            ["git", *a], cwd=repo, capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):  # no git
        return ""


def _boot_id() -> str:
    """This boot's kernel-generated id, or ``unknown``.

    Per boot, unlike the hostname, which on this instance is derived from the private IP and
    survives a stop/start, so the hostname cannot tell a run from a bank made on another boot.

    Returns:
        The id.
    """
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            return fh.read().strip()
    except OSError:
        return "unknown"


#: the three operator ledgers a run may carry, and the `meta.txt` key each one's sum is written
#: under. The tangent's and the HVP's exist because those operators had no per-operator wall and
#: could only be got by subtracting totals whose boundaries differ.
OPERATOR_LOGS = (
    ("adjoint_log", "adjoint_wall_s", "adjoints"),
    ("tangent_log", "tangent_wall_s", "tangent_calls"),
    ("hvp_log", "hvp_wall_s", "hvp_calls"),
)


def linear_ksp_of(backend: "FOBackend") -> int:
    """The process's non-SNES Krylov total.

    The process's non-SNES Krylov total (every transpose, tangent and HVP solve) off
    ``FOBackend.linear_ksp_total``: ``FOSolveContext.linear_ksp_total``, the counter taken at
    ``linear_solve``, summed over every context the backend built (the live context's alone would
    lose a cold fallback's predecessor). ``0`` on a backend that has none (the identity arm).

    It takes the backend, because ``close_arm_meta`` runs outside the inversion loop's closure over
    its own ``be``.

    Args:
        backend: The FO backend.

    Returns:
        The total.
    """
    return int(getattr(backend, "linear_ksp_total", 0) or 0)


def forward_rows_of(backend: "FOBackend", start: int) -> list:
    """The forward calls a composition issued after a ledger row.

    ``[(where, newton, ksp), ...]`` for the forward calls a composition issued after ledger row
    ``start``: a solved call reads ``solve``, a call served from the u* store ``store``; a backward
    linearization's own re-solve is excluded.

    Args:
        backend: The FO backend.
        start: The ledger row after which calls count.

    Returns:
        ``[(where, newton, ksp), ...]``.
    """
    return [
        (str(r.get("where", "solve")), int(r.get("newton", 0)), int(r.get("ksp", 0)))
        for r in (getattr(backend, "solve_log", []) or [])[start:]
        if r.get("where") != "linearization"
    ]


#: the linearization retention a backend that predates the argument reads as
_LIN_RETENTION_TABLE_DEFAULT = "single"


# ---- The cost units are Newton steps and KSP iterations, not solves ------
# A SOLVE is not a unit of work: its cost is the Newton steps inside it, and that is exactly the
# axis a smoother control (better-conditioned momentum solves) and a looser stopping tolerance move
# along. Reporting `solves` alone makes a Newton-step reduction by construction invisible, and
# leaves cheaper solves an inference from wall clock.
#
# And neither unit alone is sufficient. A Gauss–Newton or Newton–CG Hessian-vector product spends
# KSP iterations and no Newton steps (two linear solves on the retained (J, PC)), so a run scored on
# Newton alone would price the inner loop at zero, and a run scored on KSP alone would not see a
# stopping-tolerance change at all. The pair is reported.
#
# `solve_log` sees only the SNES solves, so the tangent's and the transpose's Krylov work is
# invisible to it. The counter is the context's, not the DRIVER'S: a count at the driver's own
# linear-solve sites misses the adjoint the velocity node issues inside the jitted `value_and_grad`,
# so a first-order run, which never calls a driver-side tangent or transpose, would read zero. Every
# non-SNES Krylov solve in the process passes through `FOSolveContext.linear_solve`, so the count
# is taken there and is complete by construction: the same argument `jac_state_key` makes for
# keying on PETSc's own `Mat.stateGet()` rather than on a list of callers.
def solve_counts(backend: "FOBackend") -> tuple:
    """The forward solves' count, their Newton and KSP totals, and the linear KSP total.

    Args:
        backend: The FO backend.

    Returns:
        ``(solves, newton, ksp, linear_ksp)``.
    """
    led = list(getattr(backend, "solve_log", []) or [])
    n = sum(int(r.get("newton", 0)) for r in led)
    k = sum(int(r.get("ksp", 0)) for r in led)
    return len(led), n, k, linear_ksp_of(backend)


# Every context's linear-SOLVE log, in the order the contexts served. The log lives on the context,
# and the cold fallback replaces the context (`head.py`'s cold-fallback branch), so banking
# `be.ctx`'s log alone would erase a retired context's rows. The backend carries them
# (`FOBackend.linear_solve_log`), complete by construction and read at every bank.
def operator_logs(backend: "FOBackend") -> dict:
    """The four per-operator logs, banked as JSON.

    `FOBackend` declares `solve_log` / `adjoint_log` / `tangent_log` / `hvp_log` in `__init__` and
    appends at every operator's call sites with no flag and no guard, so a run that does not
    serialise them produces segment splits and per-operator walls and drops them at exit.

    What it buys: a spelling flip becomes a re-price instead of a run: a derivative spelling's cost
    is recoverable arithmetically from these columns; without them it is a re-run.

    Four constraints:
    * `fill` is its own segment in all three derivative operators: timed inside a neighbour, it
      would make the derivative ratios instrument artefacts. Rows are copied verbatim.
    * The logs, never `last_*_segments`: that slot persists between calls and carries `"n"`, the
      call index, for exactly this reason.
    * Under `jax.jvp(jax.grad(.))` the adjoint and HVP are one fused call, so an `hvp_log` row with
      `fused=True` already contains its primal half; the flag is banked per row rather than resolved
      here.
    * Every figure carries its configuration: see `operator_stack`.

    Args:
        backend: The FO backend.

    Returns:
        The four logs, as JSON strings by name.
    """
    import json as _json

    out = {}
    for name in ("solve_log", "adjoint_log", "tangent_log", "hvp_log"):
        out[f"oplog_{name}"] = _json.dumps(list(getattr(backend, name, []) or []), default=float)
    # The fifth log: the context's own per-solve record (direction, digests, Krylov count and the
    # residual curve of every transpose and tangent solve), from which `adjoint_rtol`'s value is
    # read rather than projected. Every context's rows, in order: a cold fallback replaces the
    # context, and the backend carries the retired ones'.
    out["oplog_linear_solve_log"] = _json.dumps(
        list(getattr(backend, "linear_solve_log", None) or []),
        default=float,
    )
    # The V-cycle attribution: PETSc's own event log per population, rank 0's, when the operator
    # began it (`JAXMALI_FO_PETSC_LOG=1`)
    from jaxmali.runtime.petsc import event_log_active, event_report

    if event_log_active():
        out["petsc_events"] = _json.dumps(event_report())
    return out


def operator_stack(backend: "FOBackend", node_kind: str) -> dict:
    """The five fields every operator figure is quoted with.

    The five fields every operator figure is quoted with, and **every one of them raises rather than
    defaulting**.

    The configuration columns exist so a figure is not compared against one measured on a different
    stack, and a `"?"` in one would carry nothing while the record reads complete.
    `solver/fo/solve.py`'s own resolvers raise on an unknown value for the same reason, so this
    reads them rather than re-deriving the resolution order.

    Args:
        backend: The FO backend.
        node_kind: The seam node's kind.

    Returns:
        The five fields.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo.solve import (
        backward_fusion,
        derivative_spellings,
        jacobian_retention,
        solution_retention,
        store_install,
        thermal_second_order_spelling,
    )

    tangent, hvp = derivative_spellings()
    return {
        "node_kind": str(node_kind),
        # the backend's ARGUMENT, read off the backend that was built
        "fo_linearization_retention": str(
            getattr(backend, "linearization_retention", _LIN_RETENTION_TABLE_DEFAULT)
        ),
        # the held set and the scope, the backend's arguments too
        "fo_linearization_held": str(
            getattr(backend, "linearization_held", FO_SPELLINGS["fo_linearization_held"]["default"])
        ),
        "fo_linearization_scope": str(
            getattr(
                backend, "linearization_scope", FO_SPELLINGS["fo_linearization_scope"]["default"]
            )
        ),
        # the fixed capacity's vertex set, the backend's argument too
        "fo_capacity": str(getattr(backend, "capacity", FO_SPELLINGS["fo_capacity"]["default"])),
        "fo_tangent_spelling": tangent,
        "fo_hvp_spelling": hvp,
        "fo_thermal_second_order": thermal_second_order_spelling(),
        "fo_solution_retention": solution_retention(),
        "fo_store_install": store_install(),
        "fo_jacobian_retention": jacobian_retention(),
        "fo_backward_fusion": backward_fusion(),
        # The store's own reading, because the expectation is falsifiable: the retention is directed
        # (only a forward tangent sweep inserts), so a gradient-only run must hold an empty store.
        # Banked, not assumed.
        "u_store_entries": len(getattr(backend, "u_store", {}) or {}),
        "u_store_hits": int(getattr(backend, "n_u_store_hits", 0) or 0),
        "u_store_in_place": int(getattr(backend, "n_u_store_in_place", 0) or 0),
    }


def newton_per_solve(backend: "FOBackend") -> list:
    """The per-SOLVE Newton counts, not their sum.

    A mean hides the shape, and the sum cannot express a claim like "one Newton step per state
    step", which is a statement about the maximum: a run that takes two on one step and none on
    another sums to the same number as one that takes one on each. Banked for every method; it costs
    nothing.

    Args:
        backend: The FO backend.

    Returns:
        Each solve's Newton count.
    """
    return [int(r.get("newton", 0)) for r in (getattr(backend, "solve_log", []) or [])]


def rows_brief(rows_json: str) -> str:
    """``solve:17/88 store:0/0 ...`` — a forward ledger on one `meta.txt` line.

    Args:
        rows_json: The ledger as JSON.

    Returns:
        The line.
    """
    return " ".join(f"{w}:{n}/{k}" for w, n, k in json.loads(str(rows_json)))


def operator_walls(grad_bank: dict) -> dict:
    """``{meta key: value}`` for every operator ledger present.

    The sum of its per-call ``wall`` and the call count. One definition for all three, so a tangent
    figure and an adjoint figure cannot mean different things.

    Args:
        grad_bank: The run's gradient bank.

    Returns:
        ``{meta key: value}``.
    """
    out: dict = {}
    for bank_key, wall_key, count_key in OPERATOR_LOGS:
        if bank_key not in grad_bank or wall_key == "adjoint_wall_s":
            continue  # the adjoint's pair is written above, in its own block
        rows = json.loads(grad_bank[bank_key])
        if not rows:
            continue
        out[wall_key] = f"{sum(float(r.get('wall', 0.0)) for r in rows):.1f}"
        out[count_key] = len(rows)
    return out


def close_arm_meta(out_dir: str, **outcome: object) -> None:
    """The outcome half — ``rc/wall/solves`` in `RUN_CONTRACT`'s words — appended when the run ends.

    Split from :func:`open_arm_meta` deliberately: a run that dies still leaves the configuration it
    died under, which is the half a post-mortem needs and the half a crash would otherwise take with
    it.

    Args:
        out_dir: The run's output directory.
        **outcome: The outcome's entries, by key.
    """
    path = os.path.join(out_dir, "meta.txt")
    try:
        with open(path, "a") as fh:
            for k, v in outcome.items():
                fh.write(f"{k}: {v}\n")
            fh.write(f"driver finished {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            fh.write("DRIVER_DONE\n")
    except OSError:  # an unwritable run directory
        pass


def read_rank_hwm(d: str) -> np.ndarray:
    """Every rank's ``VmHWM`` file under ``d``.

    Every rank's ``VmHWM`` file under ``d`` (``rank*.txt``, MB), in sorted-name order; a missing or
    unparsable file is skipped.

    Read concurrently: on a network filesystem each read is a round trip, and one after another a
    large world's files cost rank 0 a share of every checkpoint. The order of the values is the
    files' order, so every sum and maximum taken over them is unchanged.

    Args:
        d: The directory.

    Returns:
        Each rank's peak [MB].
    """
    import glob
    from concurrent.futures import ThreadPoolExecutor

    files = sorted(glob.glob(os.path.join(d, "rank*.txt")))

    def one(f: str) -> "float | None":
        try:
            with open(f) as fh:
                return float(fh.read().strip())
        except (OSError, ValueError):
            return None

    if not files:
        return np.zeros(0)
    with ThreadPoolExecutor(max_workers=min(32, len(files))) as ex:
        vals = [v for v in ex.map(one, files) if v is not None]
    return np.asarray(vals, dtype=float)


def peak_rss_table(out_dir: str, rank: int, grace: float = 2.0) -> np.ndarray:
    """The per-rank peak RSS table.

    Per-rank peak RSS (MB, `VmHWM`): the exit table's `peak RSS/rank` cell, and the quantity a
    long run lives or dies on.

    **No collective. Each rank writes its own file and rank 0 reads them.** A collective anywhere on
    an exception path hangs instead of failing, and the driver's `checkpoint` runs in a `finally`: a
    long run that hangs burns the box with no traceback. A file per rank cannot hang, is crash-safe
    (a rank that dies still leaves its last value), and works identically on every backend.

    `VmHWM`, never `ru_maxrss`. Returns what it actually found plus the rank count, so a partial
    gather is visible rather than silently reported as the whole box.

    Args:
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        grace: How long rank 0 waits for the files [s].

    Returns:
        Each rank's peak RSS [MB], empty off rank 0.
    """
    try:
        from jaxmali.solver.fo.solve import vm_hwm_mb

        d = os.path.join(out_dir, "_rss")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"rank{rank}.txt"), "w") as fh:
            fh.write(f"{vm_hwm_mb():.3f}\n")
        if rank != 0:
            return np.zeros(0)
        # A short grace so slower ranks land their file; whatever is present
        # is what gets reported, with its count.
        time.sleep(grace)
        return read_rank_hwm(d)
    except OSError:  # a rank's file that cannot be written reports nothing; anything else raises
        return np.zeros(0)


def print_solve_log(log: list, logged: int, rank: int) -> int:
    """The per-solve series, printed as it happens.

    A mean hides the shape, and a Newton count is only interpretable beside the seed's residual,
    because the warm seed is sometimes nearly a root and sometimes worse than zero.

    Args:
        log: The solve log.
        logged: The rows already printed.
        rank: This process's MPI rank.

    Returns:
        The rows printed so far.
    """
    # Rank 0 only: printed on every rank, each ledger line would land once per rank in one merged
    # stdout. `logged` still advances on every rank.
    if rank != 0:
        logged = len(log)
        return logged
    for _i, _r in enumerate(log[logged:], 1):
        print(
            f"    solve {logged + _i:3d}  newton {_r['newton']:3d}  "
            f"ksp {_r['ksp']:4d}  F0 {_r['f_norm_start']:.4e} -> "
            f"{_r['f_norm_end']:.3e}  wall {_r['wall_s']:7.1f}s  "
            f"ctx {_r['context_builds']}  pat {_r['pattern_builds']}  "
            f"fb {_r['fallbacks']}  ops {_r.get('operator_moves', '-')}  "
            f"lat {_r.get('lateral_rebinds', '-')}/{_r.get('lateral_shapes', '-')}  "
            f"moved {_r.get('structure_moved', '-')}",
            flush=True,
        )
        # The DRIVER-side split and the census: the per-solve wall outside the SNES, and the seed's
        # attribution, neither reachable from year totals.
        _p = _r.get("phase_s") or {}
        print(
            "        driver {:7.2f}s = grid {:.2f} + pattern {:.2f} + ctx {:.2f}"
            " + seed_guard {:.2f} + rest {:.2f}".format(
                _r.get("driver_s", float("nan")),
                _p.get("grid_at_state", 0.0),
                _p.get("pattern", 0.0),
                _p.get("context", 0.0),
                _p.get("seed_guard", 0.0),
                _r.get("driver_s", 0.0)
                - sum(
                    _p.get(k, 0.0) for k in ("grid_at_state", "pattern", "context", "seed_guard")
                ),
            ),
            flush=True,
        )
        # The guard's own split: the three terms are printed rather than inferred.
        if any(k in _p for k in ("guard_adopt", "guard_zero", "guard_census")):
            print(
                "        seed_guard    {:.2f}s = adopt {:.2f} + zero {:.2f}"
                " + census {:.2f} (of which fg host read {:.2f})".format(
                    _p.get("seed_guard", 0.0),
                    _p.get("guard_adopt", 0.0),
                    _p.get("guard_zero", 0.0),
                    _p.get("guard_census", 0.0),
                    _p.get("guard_fg_host", 0.0),
                ),
                flush=True,
            )
        _pr = _r.get("phase_rss_kb") or {}
        if _pr:
            _ph = _r.get("phase_hwm_inc_mb") or {}
            print(
                "        driver rss    "
                + "  ".join(
                    f"{k} {v / 1024.0:+.0f}MB(hwm {_ph.get(k, 0.0):+.0f})" for k, v in _pr.items()
                )
                + f"  solve {_r.get('solve_rss_kb', 0) / 1024.0:+.0f}MB"
                + f"(hwm {_r.get('solve_hwm_inc_mb', 0.0):+.0f})",
                flush=True,
            )
        # The peak partition, ranked: `entry + own` per phase, so the line answers "what would
        # cutting this buy" rather than "what reached the ceiling first". The MODEL is max over
        # phases; anything below the argmax is not on the critical path for the peak.
        _pk = _r.get("phase_peak_mb") or {}
        if _pk:
            _rk = sorted(_pk.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
            print(
                "        peak partition "
                + "  ".join(f"{k} {e + o:.0f}MB(own {o:.0f})" for k, (e, o) in _rk),
                flush=True,
            )
        _g = _r.get("grid_phase_s") or {}
        if _g:
            print(
                "        grid_at_state " + "  ".join(f"{k} {v:.2f}" for k, v in _g.items()),
                flush=True,
            )
        # The stash, read rather than assumed: `residual_reused` counts the SNES first-call
        # evaluations `adopt` saved; a warm solve reading 0 here paid for its stash and never used
        # it.
        _tk = _r.get("timings") or {}
        if _tk:
            print(
                "        snes ticks    "
                + "  ".join(
                    f"{k} {v[0]:.2f}s/{v[1]}"
                    for k, v in _tk.items()
                    if k
                    in (
                        "residual",
                        "residual_reused",
                        "qp_geometry",
                        "jacobian_blocks",
                        "jacobian_setvalues",
                        "scatter_toall",
                        "ksp_pc_other",
                    )
                ),
                flush=True,
            )
        _d = _r.get("seed_diag")
        if _d:
            _c, _e = _d["counts"], _d["energy_share"]
            print(
                "        seed census  new {new}  dropped {dropped}  "
                "status_changed {status_changed}  carried {carried}  "
                "padded {padded}".format(**_c),
                flush=True,
            )
            print(
                "        seed energy  "
                + "  ".join(f"{k} {v:.4f}" for k, v in _e.items())
                + f"   total {_d['energy_total']:.4e}",
                flush=True,
            )
    logged = len(log)
    return logged


def timed_checkpoint(
    final: bool = False, *, checkpoint_impl: "Callable[[bool], None]", io_s: list
) -> None:
    """Run a checkpoint and add its seconds to the I/O total.

    Args:
        final: Whether it is the run's last.
        checkpoint_impl: The checkpoint.
        io_s: The accumulator it adds to, in its first entry [s].
    """
    _t_io = time.time()
    try:
        checkpoint_impl(final)
    finally:
        io_s[0] += time.time() - _t_io


def write_checkpoint(
    final: bool,
    *,
    last: dict,
    trajectory_arrays: "Callable[[], tuple[dict, dict]]",
    bank: "TrajectoryBank",
    hwm_current: bool,
    io_nc_s: list,
    io_nc_series: list,
    io_npz_s: list,
    io_npz_series: list,
    io_s: list,
    io_series: list,
    out_dir: str,
    rank: int,
    rss_interval_kb: list,
    rss_series: list,
    tbmb_fields: list,
    tbmb_series: list,
) -> None:
    # Safe in A `finally` because the gather is collective-free (file per rank, rank 0 reads). A
    # short grace here rather than the 2 s the end-of-run call uses: ranks arrive together, and this
    # runs once per interval.
    #
    # The final call adds nothing to the per-interval series, so a run's series has one row per
    # interval. One end-of-run entry survives, in the RSS series, because the run's true peak is
    # read there.
    """Bank the trajectory and the per-interval series at an interval's close.

    Args:
        final: Whether it is the run's last.
        last: The interval's closing record.
        trajectory_arrays: The arrays the npz carries, split by whether they gain rows.
        bank: The trajectory bank.
        hwm_current: Whether every rank's peak file is current.
        io_nc_s: The accumulator it adds to, in its first entry [s].
        io_nc_series: The per-interval series it appends to.
        io_npz_s: The accumulator it adds to, in its first entry [s].
        io_npz_series: The per-interval series it appends to.
        io_s: The accumulator it adds to, in its first entry [s].
        io_series: The per-interval series it appends to.
        out_dir: The run's output directory.
        rank: This process's MPI rank.
        rss_interval_kb: Rank 0's resident set at the interval's three boundaries [kB].
        rss_series: The peak RSS series [MB].
        tbmb_fields: The grounded basal mass balance per cell at each checkpoint.
        tbmb_series: Its domain sum at each checkpoint.
    """
    _tb = None if final else last.get("thermal_bmb")
    if _tb is not None:
        tbmb_series.append(float(np.sum(np.asarray(_tb))))
        # The per-cell field at every checkpoint, not just the last one. The domain sum cannot
        # distinguish "the right magnitude on the wrong cells" from "the wrong magnitude", and the
        # final field alone cannot see a drift. One field per record is small beside the trajectory
        # npz.
        tbmb_fields.append(np.asarray(_tb, dtype=float).copy())
    if not final:
        io_series.append(io_s[0])
        io_npz_series.append(io_npz_s[0])
        io_nc_series.append(io_nc_s[0])
    _pr = peak_rss_table(out_dir, rank, grace=0.0 if hwm_current else 0.4)
    if _pr.size:
        rss_series.append(float(_pr.max()))
    if rank != 0:
        return
    # The DRIVER-side twin of `FOSolveContext._rss_tick`: rank 0's VmRSS at the interval's three
    # boundaries (after the solves and the model step, before any write; after the npz checkpoint;
    # after the netCDF record), so between-solve growth is split between the step and the writers.
    from jaxmali.solver.fo.solve import vm_rss_kb as _rss_now

    _r_step = _rss_now()
    _t_npz = time.time()
    growing, index = trajectory_arrays()
    if final:
        bank.finalize(growing, index)
    else:
        bank.checkpoint(growing, index)
    io_npz_s[0] += time.time() - _t_npz
    _r_npz = _rss_now()
    rss_interval_kb.append([int(_r_step), int(_r_npz), int(_rss_now())])


def record_fields(m: "Mesh", st_: "ModelState", *, thermal_on: bool) -> dict:
    """The per-record observable: the state's fields at the interval's close.

    The per-record observable: the state's own fields, at the instant the forcing interval
    closes.

    The velocity comes off the state, not off the backend's host-side leftover.
    `state.solver_seed[0]` is `FOBackend.seed_from_nodes(u*, fg)`, the same `(n_cells, n_if, 2)`
    array `FOBackend.last_seed` holds, so a per-record velocity needs no host read between years,
    which one scan could not make. A backend that threads no seed records no per-record velocity.

    Args:
        m: The mesh.
        st_: The state.
        thermal_on: Whether the run is thermal.

    Returns:
        The record's fields.
    """
    out = {"H": st_.H}
    if thermal_on:
        out["T"] = cast("jax.Array", st_.T)
        out["basal_T"] = cast("jax.Array", st_.basal_T)
        out["basal_water"] = cast("jax.Array", st_.basal_water)
    if st_.thermal_bmb is not None:
        out["thermal_bmb"] = st_.thermal_bmb
    if st_.solver_seed is not None:
        out["u_nodes"] = st_.solver_seed[0]
    return out


#: The selectors the `derivative spellings:` meta line enumerates: the replaced spellings of the
#: tangent, the HVP and the tangent's output-map pushforward. `operator_configuration` carries every
#: spelling as resolved; this line carries the raw override, and only when one is set.
DERIVATIVE_SPELLING_ENVS = (
    "JAXMALI_FO_TANGENT_SPELLING",
    "JAXMALI_FO_HVP_SPELLING",
    "JAXMALI_FO_OUTPUT_PUSHFORWARD",
)


def run_config(np_ranks: int, backend_kind: str) -> dict:
    """The run configuration this process is actually executing under.

    Raw environment values, never a re-derived predicate: `phase_peaks` records
    what ``JAXMALI_FO_PHASE_PEAKS`` was set to rather than what
    ``solve.PHASE_PEAKS`` made of it, so there is no second spelling of the
    truthiness rule to drift from the first.

    Args:
        np_ranks: The MPI rank count.
        backend_kind: The backend.

    Returns:
        The configuration.
    """
    tun = os.environ.get("GLIBC_TUNABLES", "")
    hugetlb = "<unset>"
    for field in tun.split(":"):
        if field.startswith("glibc.malloc.hugetlb="):
            hugetlb = field.split("=", 1)[1] or "<unset>"
    return {
        "np": np_ranks,
        "threads": os.environ.get("OMP_NUM_THREADS", "<unset>"),
        "backend": backend_kind,
        "fo_shape": "served" if fo_served() else "replicated",
        "thp": _thp_policy(),
        "glibc.malloc.hugetlb": hugetlb,
        "MALLOC_TRIM_THRESHOLD_": os.environ.get("MALLOC_TRIM_THRESHOLD_", "<unset>"),
        "MALLOC_MMAP_THRESHOLD_": os.environ.get("MALLOC_MMAP_THRESHOLD_", "<unset>"),
        "phase_peaks": os.environ.get("JAXMALI_FO_PHASE_PEAKS", "<unset>") or "<unset>",
    }


def open_arm_meta(
    out_dir: str,
    template: str,
    np_ranks: int,
    backend_kind: str,
    pool: int = 0,
    *,
    git: Callable[..., str],
    worker_ledger: str,
    diss_budget_mb: int,
    format_run_config: Callable[[dict], str],
) -> str:
    """**The production PATH emits its own provenance.**.

    `validation/conformance.RUN_CONTRACT` requires *"the commit that ran, the box, the command,
    rc/wall/solves"* in every run directory. ``" ".join(sys.argv)`` cannot carry it: under
    ``mpiexec`` that argv cannot see `runtime/launch.py`, the rank count, ``-bind-to`` or
    ``GLIBC_TUNABLES``, exactly the knobs that move s/Newton and summed RSS. Its readers include
    `tests/benchmarks/test_adaptive_dt.py`'s staleness guard.

    **One filename.** The driver writes into the launcher's own `meta.txt`, appending its block
    below `DRIVER_META_MARKER` rather than clobbering the header the launcher wrote before the run
    began, so a run directory has one meta whoever produced it, and `check_run_directory`'s contract
    element keeps meaning what it meant. A directory that already carries a driver block is from a
    previous run, so the file is rewritten rather than grown: two runs' provenance in one file
    attributes numbers to whichever block a reader happens to match first.

    Returns the path; rank 0 only (the caller guards). ``git``, ``worker_ledger``,
    ``diss_budget_mb`` and ``format_run_config`` are the caller's: its checkout's reader, its
    `--worker-ledger`, the FO assembly's budget (`solver.factory.diss_budget_mb`) and the run
    contract's formatter (`validation.conformance.format_run_config`), passed in so this function
    reads no flag.

    Args:
        out_dir: The run's output directory.
        template: The case directory.
        np_ranks: The MPI rank count.
        backend_kind: The backend.
        pool: The XLA pool's width.
        git: ``git`` in the checkout the run loaded.
        worker_ledger: The ``--worker-ledger`` spelling.
        diss_budget_mb: The heating export's peak budget [MB].
        format_run_config: The run-config line's format.

    Returns:
        The ``meta.txt`` path.
    """
    import socket

    _git = git
    path = os.path.join(out_dir, "meta.txt")
    head = ""
    if os.path.exists(path):
        existing = open(path).read()
        head = "" if DRIVER_META_MARKER in existing else existing
    body = [
        DRIVER_META_MARKER,
        f"commit {_git('rev-parse', '--short', 'HEAD')}  {_git('log', '-1', '--format=%s')}",
        f"dirty: {len([ln for ln in _git('status', '--short').splitlines() if ln])} paths",
        f"box {socket.gethostname()} {os.cpu_count()} vCPU",
        f"case {template}",
        f"command: {' '.join(sys.argv)}",
        # The layer `sys.argv` structurally cannot see. `runtime/launch.py` exports it, so a run
        # launched through the production launcher records the launcher, its rank count, its binding
        # and its page policy; a bare invocation records `direct` and is thereby distinguishable
        # from one.
        f"launch: {os.environ.get('JAXMALI_LAUNCH', 'direct')}",
        # The pool is recorded as an observation: the number of live `tf_XLAEigen` threads this rank
        # actually built, not the width something asked for. It moves s/Newton, so it is in the
        # file. It is not a `run config:` key: on the default path it is a function of the commit
        # and the binding, so a key would make every run banked before it incomparable for a
        # difference already carried by `commit`.
        f"xla pool: {pool} threads ({os.cpu_count()} vCPU box, mask "
        f"{len(os.sched_getaffinity(0))})",
        *(
            [f"xla pool override: {os.environ['JAXMALI_XLA_POOL']}"]
            if os.environ.get("JAXMALI_XLA_POOL")
            else []
        ),
        # The Newton-tolerance override is a probe instrument: a run carrying it is not a floor the
        # default path can be held to, and this line says so.
        *(
            [f"fo tolerance override: {os.environ['JAXMALI_FO_NORM_F_TOL']}"]
            if os.environ.get("JAXMALI_FO_NORM_F_TOL")
            else []
        ),
        # The adjoint tolerance override: the linear solves' `adjoint_rtol`, a probe instrument; the
        # same treatment as the Newton tolerance above.
        *(
            [f"adjoint rtol override: {os.environ['JAXMALI_FO_ADJOINT_RTOL']}"]
            if os.environ.get("JAXMALI_FO_ADJOINT_RTOL")
            else []
        ),
        # The V-cycle attribution is an instrument: PETSc's event log times every event and PCMG
        # pushes a log stage per V-cycle, so a run carrying it is an attribution, never a floor.
        *(
            [f"petsc event log: {os.environ['JAXMALI_FO_PETSC_LOG']}"]
            if os.environ.get("JAXMALI_FO_PETSC_LOG") == "1"
            else []
        ),
        # The census is an instrument, so the run it produces is not a floor: it walks the live set
        # and calls `malloc_trim(0)` at the end of the run, which perturbs nothing timed but does
        # change the process's final RSS. Recorded as a line, never as a `run config:` key: a new
        # key would make every run banked before it incomparable.
        *(
            [f"worker census: {os.environ['JAXMALI_FO_CENSUS']}"]
            if os.environ.get("JAXMALI_FO_CENSUS")
            else []
        ),
        # The heating export's peak budget: a DECLARED memory option that trades summed peak RSS for
        # s/Newton, so a run carrying it is not a floor the default path can be held to. Recorded as
        # a line, never as a `run config:` key, for the same reason.
        #
        # The boot this run ran on. Runs on different boots of the instance differ in s/Newton on
        # arithmetically identical code by more than a no-regression band, and nothing else in the
        # record says which boot a run came from. `_boot_id` is per boot and free; the hostname is
        # not (it is derived from the private IP and survives a stop/start).
        f"boot: {_boot_id()}",
        # a line, written only when the workers were handed no ledger (`WORKER_LEDGER`)
        *(
            ["worker ledger: off (--worker-ledger off; per-rank memory: _rss/, rss_timeline)"]
            if worker_ledger == "off"
            else []
        ),
        f"dissipation budget: {diss_budget_mb} MB",
        *(
            [f"dissipation budget override: {os.environ['JAXMALI_FO_DISS_PEAK_MB']} MB"]
            if os.environ.get("JAXMALI_FO_DISS_PEAK_MB")
            else []
        ),
        # The derivative spellings: a replaced spelling of the tangent or the HVP is selectable at
        # run time so the two can be timed on one tree in one boot (`solve.derivative_spellings`).
        # The raw values, as `run_config` records its knobs, written only when a selector is set,
        # so a run without one keeps its meta. A replaced spelling is not the production path. A
        # line, never a `run config:` key.
        *(
            [
                "derivative spellings: "
                + " ".join(
                    f"{k}={os.environ.get(k) or '<unset>'}" for k in DERIVATIVE_SPELLING_ENVS
                )
            ]
            if any(os.environ.get(k) for k in DERIVATIVE_SPELLING_ENVS)
            else []
        ),
        format_run_config(run_config(np_ranks, backend_kind)),
        f"driver started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
    ]
    with open(path, "w") as fh:
        fh.write(head + ("\n".join(body)))
    return path


# ---- The trajectory BANK: the run's npz checkpoint, linear in run length. Per interval
# `checkpoint()` writes only the records new since the last call; at the end `finalize()` streams
# the one whole-file npz every consumer reads; after a crash `assemble()` rebuilds the same dict
# from the parts.

_PARTS_SUFFIX = ".parts"
_INDEX = "index.npz"


class TrajectoryBank:
    """Linear-cost checkpoints for the driver's trajectory npz."""

    def __init__(self, npz_path: str) -> None:
        """Open the bank beside ``npz_path``.

        Args:
            npz_path: The npz's path.
        """
        self.npz_path = npz_path
        self.parts_dir = npz_path + _PARTS_SUFFIX
        #: rows already banked per growing key
        self._banked: dict[str, int] = {}
        self._n_parts = 0

    # ---- the per-interval write --------------------------------------------
    def checkpoint(self, growing: dict[str, list], index: dict[str, object]) -> int:
        """Bank the rows not yet on disk, and rewrite the index.

        Bank the rows of each ``growing`` array not yet on disk, and rewrite the small ``index``
        whole. Returns the number of new rows written (summed over keys), so a caller can see a call
        that banked nothing.

        **A growing value may be the DRIVER'S own list of records, and it should be.** Stacking a
        whole record list (`np.asarray(Hs)`) into a fresh array on every interval costs O(run
        length) memory per call even where the bytes written are O(new records). Only the rows past
        ``done`` are stacked here, so a list of per-record arrays costs O(new) memory as well as
        O(new) bytes; an ndarray is still accepted and sliced the same way.

        Args:
            growing: The arrays that gain rows over the run, by key.
            index: The arrays written whole, by key.

        Returns:
            The new rows written.
        """
        os.makedirs(self.parts_dir, exist_ok=True)
        new: dict[str, np.ndarray] = {}
        n_new = 0
        for k, v in growing.items():
            n = len(v)
            done = self._banked.get(k, 0)
            if n > done:
                new[k] = np.ascontiguousarray(np.asarray(v[done:]))
                n_new += int(n - done)
                self._banked[k] = int(n)
                if isinstance(v, list):  # the rows on disk leave memory
                    v[done:n] = [None] * (n - done)
        if new:
            np.savez(
                os.path.join(self.parts_dir, f"rec_{self._n_parts:04d}.npz"),
                **cast("dict[str, Any]", new),
            )
            self._n_parts += 1
        np.savez(
            os.path.join(self.parts_dir, _INDEX),
            **cast("dict[str, Any]", {k: np.asarray(v) for k, v in index.items()}),
        )
        return n_new

    # ---- the end of the run --------------------------------------------------
    def finalize(self, growing: dict[str, list], index: dict[str, object]) -> str:
        """Bank the rows not yet on disk and write the whole npz once.

        Bank the rows not yet on disk, then write the whole-file npz once, streamed from the
        parts, and drop the parts. Members come in ``growing``'s then ``index``'s order, as
        `np.savez` of the merged dict wrote them: a growing member with rows on disk is its header,
        then its row-blocks in part order cast to their common dtype (`np.asarray` of the stacked
        list's); any other member is written whole as `np.savez` writes it. Every reader is
        unchanged: `np.load` returns the stacked file's arrays, leaf for leaf.

        Args:
            growing: The arrays that gain rows over the run, by key.
            index: The arrays written whole, by key.

        Returns:
            The npz's path.

        Raises:
            ValueError: If a member's parts do not stack.
        """
        self.checkpoint(growing, index)
        parts = sorted(glob.glob(os.path.join(self.parts_dir, "rec_*.npz")))
        heads: dict[str, list[tuple]] = {}
        for p in parts:
            with zipfile.ZipFile(p) as zf:
                for name in zf.namelist():
                    with zf.open(name) as f:
                        heads.setdefault(name[: -len(".npy")], []).append((p, *_npy_header(f)))
        path = self.npz_path if self.npz_path.endswith(".npz") else self.npz_path + ".npz"
        fmt = np.lib.format
        with zipfile.ZipFile(
            path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as out:
            for k, v in {**growing, **index}.items():
                with out.open(k + ".npy", "w", force_zip64=True) as f:
                    if k not in growing or k not in heads:
                        fmt.write_array(f, np.asanyarray(v), allow_pickle=True)
                        continue
                    blocks = heads[k]
                    rows = {b[1][1:] for b in blocks}
                    if len(rows) != 1 or any(b[2] for b in blocks):
                        raise ValueError(f"{k}: the parts' row shapes {rows} do not stack")
                    dtype = np.result_type(*(b[3] for b in blocks))
                    shape = (sum(b[1][0] for b in blocks), *rows.pop())
                    header = {
                        "descr": fmt.dtype_to_descr(dtype),
                        "fortran_order": False,
                        "shape": shape,
                    }
                    try:
                        fmt.write_array_header_1_0(f, header)
                    except ValueError:
                        fmt.write_array_header_2_0(f, header)
                    for p, *_ in blocks:
                        with np.load(p, allow_pickle=False) as z:
                            f.write(np.ascontiguousarray(z[k].astype(dtype, copy=False)).data)
        shutil.rmtree(self.parts_dir, ignore_errors=True)
        return self.npz_path

    # ---- the crash path --------------------------------------------------------
    @staticmethod
    def assemble(parts_dir: str) -> dict[str, np.ndarray]:
        """Rebuild the whole-file dict from a parts directory.

        Growing arrays are the concatenation of their row-blocks in part order, index arrays are
        read whole. Raises when the directory carries no index (nothing was banked).

        Args:
            parts_dir: The parts directory.

        Returns:
            The whole-file dict.

        Raises:
            FileNotFoundError: If the directory carries no index.
        """
        index_path = os.path.join(parts_dir, _INDEX)
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"{parts_dir}: no {_INDEX} — no checkpoint was banked")
        out: dict[str, np.ndarray] = {}
        with np.load(index_path, allow_pickle=False) as z:
            for k in z.files:
                out[k] = z[k]
        blocks: dict[str, list[np.ndarray]] = {}
        for p in sorted(glob.glob(os.path.join(parts_dir, "rec_*.npz"))):
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    blocks.setdefault(k, []).append(z[k])
        for k, parts in blocks.items():
            out[k] = np.concatenate(parts, axis=0)
        return out


def _npy_header(f: "IO[bytes]") -> tuple:
    """(shape, fortran_order, dtype) of an open ``.npy`` member, its data unread.

    Args:
        f: The open member.

    Returns:
        ``(shape, fortran_order, dtype)``.

    Raises:
        ValueError: If the member's format is not one this bank writes.
    """
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    raise ValueError(f"an .npy member of format {version} is not one this bank writes")


def artifacts_dir() -> str:
    """Name the directory a run or a row writes its evidence to.

    Returns:
        ``$JAXMALI_ARTIFACTS_DIR``, or when it is unset ``jaxmali-artifacts-<uid>`` under the
        platform's temporary directory (`tempfile.gettempdir`), one per user, so users sharing a
        host never write into each other's.
    """
    return os.environ.get(
        "JAXMALI_ARTIFACTS_DIR",
        os.path.join(tempfile.gettempdir(), f"jaxmali-artifacts-{os.getuid()}"),
    )
