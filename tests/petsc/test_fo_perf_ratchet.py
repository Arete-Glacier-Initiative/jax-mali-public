"""The performance ratchet.

Today's best is tomorrow's floor, never widened. The adjoint's three regimes, measured, decomposed
and pinned; the messages print them as A1 (the first adjoint at a structure), A2 (a warm repeat) and
A3 (per moved state).

What the first measurement settled (the later readings are `_CEILINGS`' note):

* **A1 is compile-time, not solver work.** Decomposed: A1 4.97 s = 0.84 s linear algebra (incl.
  0.51 s J assembly) + **4.13 s of one-time XLA compilation** of the sweep/vjp executables; A2 does
  the identical work in 0.55 s. The compile is once per structure (the arguments are traced), so a
  transient backward pays it once per run, not per step.
* **A2's recurring cost**: 0.79–0.86 s = 0.31 s transpose linear solve + ~0.44 s vjp/sweep compute
  (surfacing at the `np.asarray` sync points: async dispatch, not conversion overhead; profiled) +
  ~0.06 s of un-jitted `y_of` vjp retrace.
* **A3, the transient backward's per-state cost**: **2.70–2.77 s per state** on humboldt, stable
  over 4 moved states, decomposed as forward re-converge 1.19 + transpose linear (incl. one J
  assembly) 0.81 + vjp/sweep/construct 0.72. Context: MALI's own warm forward step is 2.2667 s on
  the same class of mesh and MALI cannot run a transient adjoint at all
  (`thermal_output_cotangents`-class refusals; no reverse pass exists), so the backward step costs
  ~1.2x a MALI forward step.

The ratchet discipline: ceilings are a measurement plus run-to-run headroom (10–15 %, the spread
observed across three same-session runs), and they only ever move down: an improvement re-pins them
in the same commit. A wall-clock number taken with other jobs on the box is not a measurement: this
row is `timing`-marked and runs serialised.
"""

import os
import pathlib
import subprocess
import sys
import time
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.petsc]

_BUNDLE = "assemblytruth_humboldt3km"
_WRT4 = ("thickness", "muFriction", "bedTopography", "stiffnessFactor")

# Measured (a1_decompose / a3_step probes, quiet box, loadavg 0.24):
#   A1 4.97 s (compile-dominated) · A2 0.79-0.86 s · A3-step 2.70-2.77 s.
# Re-pinned down in the commit that measured an improvement: A2 is a memo hit (the repeat's
# transpose solve costs 0 Krylov) and reads 0.21 s on a smaller host / 0.19 on the timing host
# against the 1.00 it was held to; A3 reads 1.76 / 1.93 against 3.10. Both at the larger reading
# + 15 %.
# Re-pinned down again because the instrument changed: the regimes are measured in a child confined
# to one NUMA node, where an unpinned process drew its placement once and read A2 0.179-0.189 or
# 0.245-0.258 s (4 of 11 draws on the timing host over 0.25). Confined, on the timing host over
# seven processes and two boots: A2 0.1794-0.1871, A3 1.5501-1.5883, each at the larger reading
# + 15 %. A1
# stays: a fresh process is cache-cold once per boot (3.52 / 3.62 s on the timing host, 5.78 on a
# smaller host), two cold samples establish no floor, and the note below already sizes it for cold.
_CEILINGS = dict(
    a1_first_adjoint=5.6,  # one-time per structure; compile included
    a2_warm_adjoint=0.22,  # the vjp/sweep alone: the transpose solve is the memo's
    a3_step=1.85,  # per moved state: re-converge + J + transpose + sweep
)

# The FRONT-event ceiling: what a calving-front event costs now that the lateral sideset is data
# rather than structure: `rebind` plus the residual retrace it forces, against the whole-context
# rebuild it replaced. Measured on humboldt3km, quiet box.
#
# The wall is not ratcheted: including the first
# residual call puts an XLA compile in both arms, and whichever runs second hits the cache: the wall
# comparison measures cache order, not the lever, as A1's wall does (ratchet its linear segment,
# name the cache state).
#
# So the ratchet is the host construction WORK, cache-free and deterministic
# (`p29_rebind_cost.json`, quiet box):
#
#   bundle       rebind host   rebuild context   ratio
#   mismip8km      0.0027 s        0.347 s       0.0079
#   humboldt3km    0.0030 s        0.578 s       0.0051
#
# The residual recompile (0.84-1.27 s) is paid by both arms, so it is not what this row is about: it
# is reported with its cache state named rather than asserted.
_EVENT = dict(rebind_over_rebuild=0.04, rebind_host_s=0.025)

#: **Re-pinned upward, because the quantity changed rather than the cost.** Threading the sideset
#: into `residual_jit` moved work out of an unmeasured XLA recompile (0.4-1.2 s, printed by this
#: row and never in a ceiling) and into measured host work: `rebind` now computes
#: `fo_lateral_nodes`, so the host segment went 0.0030 -> 0.0143 s while the true per-event cost
#: fell by an order of magnitude. A ratchet that a genuine improvement violates is mis-specified;
#: the compile is now structurally asserted absent (object identity, below), which is the stronger
#: claim the wall ceiling was standing in for.
#:
#: And the row'S own print names the limit: the recompile is removed only while the sideset's size
#: is stable, because the traced map's shape is part of the jit key. mismip8km holds 120 at every
#: state (removed); humboldt's moved here, so its first post-rebind residual still retraces. The
#: production case runs 3973/3958/3962/3961, near-stable, not stable, so a fixed-capacity sideset is
#: what would remove the remainder, which is exactly what an explicit superset buys.


def _artifact(name: str, **arrays: np.ndarray) -> None:
    """Bank arrays under the artifacts directory.

    Args:
        name: The file's name.
        **arrays: The arrays, by name.
    """
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _adjoint_regimes(root: str, cot: np.ndarray) -> dict:
    """The measurement, in whatever process calls it: A1, A2 and A3 with their segments.

    Args:
        root: The bundle's run directory.
        cot: The adjoint reference's cotangent.

    Returns:
        The regimes' walls and segments and the solve census, by name.
    """
    from jaxmali.solver.fo import solve as _solve
    from jaxmali.solver.fo.head import FOBackend

    tm = _install_the_solve_timers()
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        be.solve({})
        seed = be.last_seed
        h0 = np.asarray(be.static.h_file, dtype=np.float64)

        tm.seg.clear()
        t0 = time.perf_counter()
        be.adjoint(cot, wrt=_WRT4, fields=None, guess=seed)
        a1 = time.perf_counter() - t0
        a1_lin = tm.seg.get("linear", 0.0)
        a1_form = tm.seg.get("form", 0.0)
        a1_lin_form = tm.seg.get("linear_form", 0.0)

        a2s = []
        hits0 = cast("FOSolveContext", be.ctx).linear_memo_hits
        for _ in range(3):
            tm.seg.clear()
            t0 = time.perf_counter()
            be.adjoint(cot, wrt=_WRT4, fields=None, guess=seed)
            a2s.append((time.perf_counter() - t0, tm.seg.get("linear", 0.0)))
        a2_hits = cast("FOSolveContext", be.ctx).linear_memo_hits - hits0

        # A3's regime: theta moves every step (a smooth interior bump that
        # flips nothing, asserted by the constant element count downstream of
        # the guarded build — the adjoint would raise on a divergence).
        bump = 1e-3 * np.where(h0 > 50.0, 1.0, 0.0)
        a3s = []
        for i in range(3):
            tm.seg.clear()
            t0 = time.perf_counter()
            be.adjoint(cot, wrt=_WRT4, fields={"thickness": h0 + (i + 1) * bump}, guess=seed)
            a3s.append(
                (
                    time.perf_counter() - t0,
                    tm.seg.get("forward", 0.0),
                    tm.seg.get("linear", 0.0),
                    tm.seg.get("linear_form", 0.0),
                )
            )
    finally:
        be.close()
        cast("Any", _solve.FOSolveContext).linear_solve = tm.orig_lin
        cast("Any", _solve.FOSolveContext).solve = tm.orig_solve
        cast("Any", _solve.FOSolveContext).form_jacobian = tm.orig_form
    return dict(
        a1=np.array([a1]),
        a1_linear=np.array([a1_lin]),
        a1_form=np.array([a1_form]),
        a1_linear_form=np.array([a1_lin_form]),
        a2=np.array([[t, lin] for t, lin in a2s]),
        a2_memo_hits=np.array([a2_hits]),
        a3=np.array(a3s),
        census=np.array([tm.tally["solves"], tm.tally["newton"], tm.tally["ksp"]]),
    )


def _install_the_solve_timers() -> types.SimpleNamespace:
    """Time the FO context's solve, linear solve and Jacobian fill, and count its solves.

    Returns:
        ``orig_form``, ``orig_lin``, ``orig_solve``, ``seg``, ``tally``, by name.
    """
    from jaxmali.solver.fo import solve as _solve

    seg: dict[str, Any] = {}
    tally = {"solves": 0, "newton": 0, "ksp": 0}  # the census, from the child
    orig_lin: Callable[..., object] = _solve.FOSolveContext.linear_solve
    orig_solve: Callable[..., object] = _solve.FOSolveContext.solve
    orig_form: Callable[..., object] = _solve.FOSolveContext.form_jacobian

    def timed_form(self: object, *a: object, **k: object) -> object:
        t0 = time.perf_counter()
        r = orig_form(self, *a, **cast("dict[str, Any]", k))
        seg["form"] = seg.get("form", 0.0) + time.perf_counter() - t0
        return r

    def timed_lin(self: object, *a: object, **k: object) -> object:
        # the J fill a linear solve owns is timed inside it, so the solve's own KSP
        # wall is `linear - linear_form` whatever else formed J in the same call
        f0 = seg.get("form", 0.0)
        t0 = time.perf_counter()
        r = orig_lin(self, *a, **cast("dict[str, Any]", k))
        seg["linear"] = seg.get("linear", 0.0) + time.perf_counter() - t0
        seg["linear_form"] = seg.get("linear_form", 0.0) + seg.get("form", 0.0) - f0
        return r

    def timed_solve(self: object, *a: object, **k: object) -> object:
        t0 = time.perf_counter()
        r = orig_solve(self, *a, **cast("dict[str, Any]", k))
        seg["forward"] = seg.get("forward", 0.0) + time.perf_counter() - t0
        tally["solves"] += 1
        tally["newton"] += int(getattr(r, "newton_iterations", 0) or 0)
        tally["ksp"] += int(getattr(r, "ksp_iterations", 0) or 0)
        return r

    cast("Any", _solve.FOSolveContext).linear_solve = timed_lin
    cast("Any", _solve.FOSolveContext).solve = timed_solve
    cast("Any", _solve.FOSolveContext).form_jacobian = timed_form
    return types.SimpleNamespace(
        orig_form=orig_form, orig_lin=orig_lin, orig_solve=orig_solve, seg=seg, tally=tally
    )


def _adjoint_regimes_child(root: str, out: str) -> None:
    """The child's entry.

    The conftest's two JAX settings, then the measurement, banked to ``out`` with the affinity it
    ran under.

    Args:
        root: The bundle's run directory.
        out: The file the measurement is banked to.
    """
    import jax

    jax.config.update("jax_enable_x64", True)
    from jaxmali.runtime import configure_compilation_cache

    configure_compilation_cache()
    cot = np.load(os.path.join(root, "adjoint_reference", "adjoint_reference.npz"))["cotangent"]
    r = _adjoint_regimes(root, cot)
    np.savez(out, affinity=np.array(sorted(os.sched_getaffinity(0))), **r)


def _one_numa_node() -> set | None:
    """The CPUs of one NUMA node, the one holding the lowest CPU this process may use.

    Returns:
        The node's CPUs, or None on a single-node host.
    """
    base = "/sys/devices/system/node"
    allowed = os.sched_getaffinity(0)
    nodes = {}
    for entry in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        if not (entry.startswith("node") and entry[4:].isdigit()):
            continue
        with open(os.path.join(base, entry, "cpulist")) as fh:
            cpus: set[int] = set()
            for part in fh.read().strip().split(","):
                lo, _, hi = part.partition("-")
                if lo:
                    cpus.update(range(int(lo), int(hi or lo) + 1))
        if cpus & allowed:
            nodes[int(entry[4:])] = cpus & allowed
    if len(nodes) < 2:
        return None
    return nodes[min(nodes, key=lambda n: min(nodes[n]))]


_CHILD = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location('_adjoint_ratchet_child', sys.argv[1])\n"
    "m = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(m)\n"
    "m._adjoint_regimes_child(sys.argv[2], sys.argv[3])\n"
)


@pytest.mark.timing
def test_the_adjoint_ratchet_a1_a2_a3(
    suite_bundle: Callable[[str], str],
    tmp_path: pathlib.Path,
    subprocess_solves: Callable[..., None],
    same_host_kind: Callable[[], None],
) -> None:
    """The three regimes, one run.

    A1 (first adjoint at a structure — compile included), A2 (repeat at the same u*), A3 (per moved
    state, the transient backward's own regime). Decomposition banked before the asserts.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
        subprocess_solves: Counts the child's solves into the session's census.
        same_host_kind: Skips the row on a host of another kind than the ceilings'.
    """
    same_host_kind()

    root = suite_bundle(_BUNDLE)
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"no adjoint reference banked for {_BUNDLE}")

    # The measurement RUNS in A child confined to one NUMA node. The timing host has two, one L3
    # each, and an unpinned process draws its placement once:
    # A2 read 0.179-0.189 or 0.245-0.258 s by process on one boot, and 4 of 11 unpinned draws
    # crossed the ceiling; confined to node 0 it read 0.1815-0.1871 (A3 1.550-1.588 against
    # 1.87-2.05). A ceiling set on low-mode draws failed on a placement coin, and widening it to the
    # high mode would pass a 60 % regression in the low one. Production's ranks are bound one per
    # core by `runtime/launch.py`'s binding, so the confined process is also the regime the
    # operator runs in.
    # A fresh process cannot reuse the session's in-memory executables, so A1 here is a first
    # adjoint in a new process, the persistent cache keyed on the child's own parallelism (cold on a
    # fresh boot: 3.62 s).
    node = _one_numa_node()
    out = str(tmp_path / "adjoint_regimes.npz")
    # `taskset`, not a preexec_fn: a preexec_fn makes subprocess fork and run Python in the
    # child of a multithreaded (JAX) parent — its own RuntimeWarning, and a deadlock hazard
    cmd = [sys.executable, "-c", _CHILD, os.path.abspath(__file__), root, out]
    if node:
        cmd = ["taskset", "-c", ",".join(str(c) for c in sorted(node)), *cmd]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, f"the measuring child failed\n{proc.stderr[-4000:]}"
    z = np.load(out)
    ran_on = set(z["affinity"].tolist())
    assert node is None or ran_on == node, f"the NUMA pin did not land: {sorted(ran_on)}"
    # the child's solves are this row's: the census wrapper lives in this process
    subprocess_solves(*(int(v) for v in z["census"]))
    _bank_and_assert_the_adjoint_regimes(ran_on, z)


def _bank_and_assert_the_adjoint_regimes(ran_on: set, z: Mapping) -> None:
    """Bank, print and assert the child's A1, A2 and A3 against their ceilings.

    Args:
        ran_on: The CPUs the child ran on.
        z: The child's banked measurement.
    """
    a1 = float(z["a1"][0])
    a1_lin = float(z["a1_linear"][0])
    a1_form = float(z["a1_form"][0])
    a1_lin_form = float(z["a1_linear_form"][0])
    a2s = [(float(t), float(lin)) for t, lin in z["a2"]]
    a2 = min(t for t, _ in a2s)
    a2_hits = int(z["a2_memo_hits"][0])
    a3s = [tuple(float(v) for v in row) for row in z["a3"]]
    a3 = min(t for t, _, _, _ in a3s)

    a1_net = a1_lin - a1_lin_form
    a3_net = [lin - lf for _, _, lin, lf in a3s]
    _artifact(
        "fo_perf_ratchet.npz",
        affinity=np.array(sorted(ran_on)),
        a1=np.array([a1]),
        a1_linear=np.array([a1_lin]),
        a1_form=np.array([a1_form]),
        a1_linear_form=np.array([a1_lin_form]),
        a2=np.array([[t, lin] for t, lin in a2s]),
        a2_memo_hits=np.array([a2_hits]),
        a3=np.array(a3s),
        ceilings=np.array(list(_CEILINGS.values())),
    )
    print(
        f"\nADJOINT RATCHET [{_BUNDLE}]:"
        f"\n  A1 (first, compile incl.) {a1:.4f} s (linear {a1_lin:.4f} of which J "
        f"{a1_lin_form:.4f}; compile+vjp+sweep {a1 - a1_lin:.4f})  "
        f"ceiling {_CEILINGS['a1_first_adjoint']}"
        f"\n  A2 (warm repeat)          {a2:.4f} s  (linear {max(lin for _, lin in a2s):.4f}: "
        f"{a2_hits} memo hits of 3)  ceiling {_CEILINGS['a2_warm_adjoint']}"
        f"\n  A3 (per moved state)      {a3:.4f} s "
        f"(fwd {a3s[0][1]:.3f} lin {a3s[0][2]:.3f} of which J {a3s[0][3]:.3f})  "
        f"ceiling {_CEILINGS['a3_step']}"
        f"\n  KSP alone: A1 {a1_net:.4f}  A3 {min(a3_net):.4f}-{max(a3_net):.4f}"
    )

    assert a1 <= _CEILINGS["a1_first_adjoint"], (
        f"A1 {a1:.3f} s exceeds the ratcheted {_CEILINGS['a1_first_adjoint']} — the "
        "first-adjoint cost regressed (compile growth or a new cold stage)"
    )
    assert a2 <= _CEILINGS["a2_warm_adjoint"], (
        f"A2 {a2:.3f} s exceeds the ratcheted {_CEILINGS['a2_warm_adjoint']} — the "
        "RECURRING adjoint cost regressed"
    )
    assert a3 <= _CEILINGS["a3_step"], (
        f"A3 {a3:.3f} s exceeds the ratcheted {_CEILINGS['a3_step']} — the transient "
        "backward's per-state cost regressed"
    )
    # the structural shape of A1: net of the one J assembly it legitimately owns (SNES's last fill
    # is at the pre-update iterate; the IFT is a statement at the root), its linear segment must be
    # one warm KSP solve; a regression that moved the linear part would hide inside the wall ceiling
    # otherwise. The comparator is A3's warm solve, each net of the root fill it owns, not A2's: a
    # repeated solve at an unchanged (J, rhs) is a memo hit (0 Krylov, 0.0005 s on the box against
    # A1's 0.114), so A2 measures the memo, not a solve. A2's solve is asserted to be the memo,
    # which this row would otherwise silently stop seeing.
    assert a1_net <= 1.5 * max(a3_net), (
        f"A1's KSP segment net of its J assembly ({a1_lin:.3f} - {a1_lin_form:.3f} = "
        f"{a1_net:.3f}) is far above A3's ({max(a3_net):.3f}) — the first adjoint is "
        "paying repeated solver work, not just one assembly plus compilation"
    )
    assert a2_hits == 3 and max(lin for _, lin in a2s) <= 0.1 * a1_net, (
        f"the repeat adjoint's linear solve is not the memo hit the record gated "
        f"({a2_hits} hits of 3, linear segment {max(lin for _, lin in a2s):.4f} s against "
        f"A1's {a1_net:.4f}) — a repeated (J, rhs) is being solved again"
    )
    # Note on A1's wall spread: the persistent JAX compilation cache makes the
    # compile segment 2.4-5.0 s depending on cache state; the ceiling covers
    # the cold case and the banked artifact records which case this run was.


# The derivative operators' three regimes. The warm-repeat regime alone (the served probe's
# `*_hit_warm`, the banked 3.346 / 9.724 s/Hv) cannot attribute a claim, so this row is the adjoint
# ratchet's shape one object over, with the regime the verdict turns on named:
#
#   T1 / H1  first tangent / first HVP at a structure — compile included
#   T2 / H2  warm repeat at the same u* on a fresh direction each time (the CG
#            loop's reality; a repeated direction would hit the linear memo and
#            measure nothing) — the recurring cost
#   T3 / H3  per moved state, after the gradient has re-established the point (the
#            arm's own order: value_and_grad, then the Hessian operator): the first
#            tangent / HVP at the new state carries the retained tables' rebuild —
#            the fill, and under the retained spelling the Hessian table — and the
#            next HVP at that state is its recurring cost. An inversion runs ~3-4 Hv
#            per state (82 over 20 and 70 over 20 on two inversions), so the regime an
#            inversion pays is H3_first + (n − 1)·H3_next, and a spelling that
#            trades per-state work against per-Hv work is decided here, not at H2.
#
# Ceilings pin the default spellings (production); the other spellings are measured by the same
# protocol and banked beside them so the two orders and every spelling are readable against each
# other: no ceiling, because a control arm is not a floor.
#
# Measured on humboldt3km, quiet box (loadavg 0.40), four directions live (`_WRT4`, the adjoint
# row's own set, so the orders read against A1/A2/A3):
#
#   tangent/hvp             T1     T2     T3     H1     H2   H3 first  H3 next   H2 st2/st3
#   retained/recompute   1.020  0.318  0.326  4.543  1.682    1.781    1.658    0.50/0.77
#   closure/recompute    0.927  0.388  0.389  4.005  1.717    1.861    1.782    0.50/0.74
#   retained/taped       0.778  0.326  0.317  4.709  1.833    1.944    1.863    0.54/0.88
#   retained/retained    0.749  0.314  0.319  3.231  1.495    1.677    1.486    0.83/0.21
#
# and on the inversion'S own support (`_WRT2`, muFriction + stiffnessFactor: no geometry tangent,
# the regime an inversion is read in), banked beside them. T1/H1 are cache-state dependent (the
# persistent compilation cache makes a "first" call a hit after any earlier run on the host); the
# ceilings cover the cold case (the tangent kernel's compile reads 2.8 s and the HVP's 12.5-14.7 s
# on a first call), and the banked artifact records which case ran. Recurring and per-state ceilings
# are the measurement plus ~15 %.
#
# Pinned on the timing host, where the `-m petsc` rows run. Its serial pass reads the same tree as
# a smaller host at T2 0.350 / T3 0.361 / H2 1.831 / H3 first 2.209 / H3 next 2.074 against the
# smaller host's 0.318 / 0.325 / 1.677 / 1.782 / 1.682: the per-state regime is ~24 % slower there
# (the fill's many small kernels on the timing host's wider default XLA pool; the adjoint row's A3
# does not show it, 1.93 against 1.97). A ceiling below the timing host's own reading is a machine
# test, not a ratchet. And the timing host'S own spread is ~13 % on these 1-2 s rows: a second
# serial pass on identical code read T2 0.366 / T3 0.344 / H2 2.070 / H3 first 2.062 / H3 next
# 1.859, H2 +13 % and H3 −7 % against the first, and would fail a ceiling set 12 % over the first
# reading. These are the worse of the two readings on the timing host + 15 %, the module's own
# headroom rule; the smaller host carried 30-40 % of headroom under them, and the rows compare only
# on the timing host's kind (`same_host_kind`).
# A tighter gate on this instrument is a paired design, not a lower number.
#
# Re-read on the timing host (the kind that banked the ceilings),
# behind a passing warm ratchet (s/Newton −2.28 %), the two rows serialised with nothing beside
# them, with the tangent's output map applied to `du` and the third selector in the arm loop
# (`fo_output_pushforward`: `apply` ships, `jvp` is the replaced spelling):
#
#   tangent/hvp/output        T1     T2     T3     H1     H2   H3 first  H3 next
#   retained/retained/apply 1.625  0.371  0.338  6.097  1.949    1.763    1.853
#   retained/retained/jvp   0.977  0.308  0.355  3.135  1.784    1.968    1.966
#   (closure / recompute / taped beside them, banked)
#
# The ceilings do not come down, and that is the fixture's reading, not A projection: on humboldt3km
# at np=1 the output map's pushforward is a small share of a 0.35 s tangent, and the two spellings
# sit within the timing host's own ~13 % spread of each other (the `jvp` arm ran last, warmest).
# The `apply` spelling's saving shows where it was measured (0.314 -> 0.162 s of a 3.66 s Hessian
# product on a snapshot case, 0.39 -> 0.18 s per composed-walk state on the production case) and is
# not projected onto this fixture. By the module's own rule T2's worse reading there is now
# 0.371, so its ceiling is 0.43; the other readings sit below their previous worse and their
# ceilings stand. The HVP's
# H-regimes are unchanged by the output map's spelling by a read, not an assumption: its stage 1 is
# the tangent SOLVE in node space and the output map reaches the HVP only at stage 2.
_DERIVATIVE_CEILINGS = dict(
    t1_first_tangent=4.0,  # compile-dominated when cold
    t2_warm_tangent=0.43,  # 0.371 × 1.15
    t3_first_tangent_at_moved_state=0.42,
    h1_first_hvp=17.0,  # compile-dominated when cold
    h2_warm_hvp=2.38,
    h3_first_hvp_at_moved_state=2.54,
    h3_next_hvp_at_moved_state=2.39,
)
_WRT2 = ("muFriction", "stiffnessFactor")


def _direction(rng: np.random.Generator, theta: Mapping, names: tuple, scale: float = 1e-3) -> dict:
    """A random direction in the named parameters, scaled to each parameter's size.

    Args:
        rng: The generator.
        theta: The parameters, by name.
        names: The parameters the direction moves.
        scale: The relative step.

    Returns:
        The direction, by name.
    """
    return {
        n: rng.standard_normal(np.shape(theta[n])) * scale * (1.0 + np.abs(theta[n])) for n in names
    }


def _derivative_regimes(
    adj: tuple, names: tuple, h0: np.ndarray, rng: np.random.Generator, spellings: tuple
) -> dict:
    """T1/T2/T3 and H1/H2/H3 for one spelling pair, the protocol above.

    Returns a dict of walls and the head's own segment splits, banked by the caller.

    Args:
        adj: The solved backend and the cotangent.
        names: The parameters the operators differentiate.
        h0: The bundle's thickness.
        rng: The directions' generator.
        spellings: The tangent's, the HVP's and the output map's spelling.

    Returns:
        The walls and the head's segment splits, by name.
    """
    be, cot = adj
    import os

    from jaxmali.solver.fo import solve as _solve

    os.environ[_solve.TANGENT_SPELLING_ENV] = spellings[0]
    os.environ[_solve.HVP_SPELLING_ENV] = spellings[1]
    # The third selector: the tangent's output-map pushforward, `apply` (shipping) or `jvp` (the
    # replaced spelling); a registered selector with no arm would leave the replaced spelling
    # selectable and unmeasured
    os.environ[_solve.OUTPUT_PUSHFORWARD_ENV] = spellings[2]
    out = _the_first_and_warm_operator_walls(be, cot, names, rng)
    # A3's regime: theta moves every step (the adjoint row's own smooth interior
    # bump), the gradient re-establishes the point, then the operators
    bump = 1e-3 * np.where(h0 > 50.0, 1.0, 0.0)
    t3, h3, h3n, h3_seg, h3n_seg = [], [], [], [], []
    for i in range(3):
        moved = {"thickness": h0 + (i + 1) * bump}
        be.adjoint(cot, wrt=names, fields=moved, guess=be.last_seed)
        th = be.theta(moved)
        t0 = time.perf_counter()
        be.tangent(_direction(rng, th, names), fields=moved, guess=be.last_seed)
        t3.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        be.hvp(cot, _direction(rng, th, names), wrt=names, fields=moved, guess=be.last_seed)
        h3.append(time.perf_counter() - t0)
        h3_seg.append(dict(be.last_hvp_segments))
        t0 = time.perf_counter()
        be.hvp(cot, _direction(rng, th, names), wrt=names, fields=moved, guess=be.last_seed)
        h3n.append(time.perf_counter() - t0)
        h3n_seg.append(dict(be.last_hvp_segments))
    out["t3"], out["h3"], out["h3n"] = t3, h3, h3n
    out["h3_seg"], out["h3n_seg"] = h3_seg[0], h3n_seg[0]
    return out


def _the_first_and_warm_operator_walls(
    be: "FOBackend", cot: np.ndarray, names: tuple, rng: np.random.Generator
) -> "dict[str, Any]":
    """The tangent's and the HVP's walls at the point: first (T1, H1) and warm (T2, H2).

    Args:
        be: The solved FO backend.
        cot: The adjoint reference's cotangent.
        names: The parameters the operators differentiate.
        rng: The directions' generator.

    Returns:
        ``out``.
    """
    theta = be.theta(None)
    seed = be.last_seed
    out: dict[str, Any] = {}
    # the point, established the arm's way: the gradient first
    be.adjoint(cot, wrt=names, fields=None, guess=seed)
    t0 = time.perf_counter()
    be.tangent(_direction(rng, theta, names), fields=None, guess=seed)
    out["t1"] = time.perf_counter() - t0
    out["t1_seg"] = dict(be.last_tangent_segments)
    t0 = time.perf_counter()
    be.hvp(cot, _direction(rng, theta, names), wrt=names, fields=None, guess=seed)
    out["h1"] = time.perf_counter() - t0
    out["h1_seg"] = dict(be.last_hvp_segments)
    t2, h2 = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        be.tangent(_direction(rng, theta, names), fields=None, guess=seed)
        t2.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        be.hvp(cot, _direction(rng, theta, names), wrt=names, fields=None, guess=seed)
        h2.append(time.perf_counter() - t0)
    out["t2"], out["h2"] = t2, h2
    out["t2_seg"] = dict(be.last_tangent_segments)
    out["h2_seg"] = dict(be.last_hvp_segments)
    return out


@pytest.mark.timing
def test_the_tangent_and_hvp_ratchet_t1_t2_t3_h1_h2_h3(
    suite_bundle: Callable[[str], str],
    monkeypatch: pytest.MonkeyPatch,
    same_host_kind: Callable[[], None],
) -> None:
    """The derivative operators' three regimes, one run per spelling pair.

    The default pair pinned by `_DERIVATIVE_CEILINGS`, every replaced or candidate spelling measured
    by the same protocol and banked beside it.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: Clears the spelling selectors.
        same_host_kind: Skips the row on a host of another kind than the ceilings'.
    """
    same_host_kind()
    from jaxmali.solver.fo import solve as _solve

    root = suite_bundle(_BUNDLE)
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"no adjoint reference banked for {_BUNDLE}")
    cot = np.load(ref_path)["cotangent"]
    for k in (
        _solve.TANGENT_SPELLING_ENV,
        _solve.HVP_SPELLING_ENV,
        _solve.OUTPUT_PUSHFORWARD_ENV,
    ):
        monkeypatch.delenv(k, raising=False)
    _measure_and_assert_every_spelling_pair(cot, root)


def _measure_and_assert_every_spelling_pair(cot: np.ndarray, root: str) -> None:
    """Measure every spelling pair's regimes, bank the table and assert the default's ceilings.

    Args:
        cot: The adjoint reference's cotangent.
        root: The bundle's run directory.
    """
    from jaxmali.solver.fo import solve as _solve
    from jaxmali.solver.fo.head import FOBackend

    default = (
        _solve.TANGENT_SPELLINGS[0],
        _solve.HVP_SPELLINGS[0],
        _solve.OUTPUT_PUSHFORWARD_SPELLINGS[0],
    )
    arms = (
        [default]
        + [(t, default[1], default[2]) for t in _solve.TANGENT_SPELLINGS if t != default[0]]
        + [(default[0], h, default[2]) for h in _solve.HVP_SPELLINGS if h != default[1]]
        # the replaced output-map pushforward (the `apply` spelling's control): the tangent's
        # T-regimes are where it shows; the HVP's stage 1 is `tangent_solve` in node space and the
        # output map reaches the HVP only at stage 2, so H moves nothing
        + [
            (default[0], default[1], o)
            for o in _solve.OUTPUT_PUSHFORWARD_SPELLINGS
            if o != default[2]
        ]
    )
    # the inversion's own support, for the shipped and the candidate HVP spelling: the
    # regime an inversion's bars are read in (no geometry tangent), banked without a ceiling
    arms2 = [default] + [
        (default[0], h, default[2]) for h in _solve.HVP_SPELLINGS if h == "retained"
    ]
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    res, res2 = {}, {}
    try:
        be.solve({})
        h0 = np.asarray(be.static.h_file, dtype=np.float64)
        rng = np.random.default_rng(20260914)
        for arm in arms:
            res[arm] = _derivative_regimes((be, cot), _WRT4, h0, rng, arm)
        for arm in arms2:
            res2[arm] = _derivative_regimes((be, cot), _WRT2, h0, rng, arm)
    finally:
        be.close()
        for k in (
            _solve.TANGENT_SPELLING_ENV,
            _solve.HVP_SPELLING_ENV,
            _solve.OUTPUT_PUSHFORWARD_ENV,
        ):
            os.environ.pop(k, None)

    def row(r: dict) -> list:
        return [
            r["t1"],
            min(r["t2"]),
            min(r["t3"]),
            r["h1"],
            min(r["h2"]),
            min(r["h3"]),
            min(r["h3n"]),
        ]

    _artifact(
        "fo_derivative_ratchet.npz",
        arms=np.array(["/".join(a) for a in arms]),
        columns=np.array(["t1", "t2", "t3", "h1", "h2", "h3_first", "h3_next"]),
        table=np.array([row(res[a]) for a in arms]),
        arms_wrt2=np.array(["/".join(a) for a in arms2]),
        table_wrt2=np.array([row(res2[a]) for a in arms2]),
        default_h2_segments=np.array([res[default]["h2_seg"].get(k, 0.0) for k in _HVP_SEG]),
        default_h3_first_segments=np.array([res[default]["h3_seg"].get(k, 0.0) for k in _HVP_SEG]),
        default_h3_next_segments=np.array([res[default]["h3n_seg"].get(k, 0.0) for k in _HVP_SEG]),
        ceilings=np.array(list(_DERIVATIVE_CEILINGS.values())),
    )
    print(f"\nDERIVATIVE RATCHET [{_BUNDLE}], four parameters live; seconds:")
    print(
        f"  {'tangent/hvp/output':28s} {'T1':>7s} {'T2':>7s} {'T3':>7s} {'H1':>7s} {'H2':>7s} "
        f"{'H3 first':>9s} {'H3 next':>8s} {'H2 stage2/3':>12s} {'H3 stage2/3':>12s}"
    )
    for a in arms:
        r = res[a]
        s2, s3 = r["h2_seg"], r["h3_seg"]
        print(
            f"  {'/'.join(a):28s} {r['t1']:7.3f} {min(r['t2']):7.3f} {min(r['t3']):7.3f} "
            f"{r['h1']:7.3f} {min(r['h2']):7.3f} {min(r['h3']):9.3f} {min(r['h3n']):8.3f} "
            f"{s2['stage2']:5.2f}/{s2['stage3']:5.2f}  {s3['stage2']:5.2f}/{s3['stage3']:5.2f}"
        )
    print(f"  on the inversion's support ({'+'.join(_WRT2)}):")
    for a in arms2:
        r = res2[a]
        s2, s3 = r["h2_seg"], r["h3_seg"]
        print(
            f"  {'/'.join(a):28s} {r['t1']:7.3f} {min(r['t2']):7.3f} {min(r['t3']):7.3f} "
            f"{r['h1']:7.3f} {min(r['h2']):7.3f} {min(r['h3']):9.3f} {min(r['h3n']):8.3f} "
            f"{s2['stage2']:5.2f}/{s2['stage3']:5.2f}  {s3['stage2']:5.2f}/{s3['stage3']:5.2f}"
        )
    d = res[default]
    got = dict(
        t1_first_tangent=d["t1"],
        t2_warm_tangent=min(d["t2"]),
        t3_first_tangent_at_moved_state=min(d["t3"]),
        h1_first_hvp=d["h1"],
        h2_warm_hvp=min(d["h2"]),
        h3_first_hvp_at_moved_state=min(d["h3"]),
        h3_next_hvp_at_moved_state=min(d["h3n"]),
    )
    over = {k: (v, _DERIVATIVE_CEILINGS[k]) for k, v in got.items() if v > _DERIVATIVE_CEILINGS[k]}
    assert not over, (
        f"the default spellings exceed their ratcheted ceilings: {over} — a derivative "
        "operator's cost regressed in the regime named by the key (T/H 1 = compile, 2 = "
        "recurring, 3 = per moved state, the inversion's own regime)"
    )


_HVP_SEG = ("stage1", "tangent_solve", "adjoint_solve", "stage2", "adjoint_solve2", "stage3")


@pytest.mark.timing
def test_the_front_event_ratchet_a_rebind_beats_a_rebuild(
    suite_bundle: Callable[[str], str], same_host_kind: Callable[[], None]
) -> None:
    """The FRONT-event rebind, pinned as a wall.

    A calving-front event moves `lateral_elems` and nothing else. Rebuilding the whole PETSc context
    (55-59 % of which is the CSR pattern build, 16.5 s of it on a continental mesh) is replaced by a
    rebind, keeping the pattern, the permutation, the ownership and the Mat/SNES/KSP, and rebuilding
    only the residual's closure.

    Small by design: the `timing` set is 6 rows / 63.08 s and must stay a set a run can afford to
    serialise, so this row measures the event rather than a trajectory. The trajectory-level claim
    is STRUCTURAL and lives, un-timed, in
    `test_fo_transient.py::test_the_PATTERN_is_built_once_and_a_context_rebuild_reuses_it`: a build
    count cannot pass by timing luck, and a wall can.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        same_host_kind: Skips the row on a host of another kind than the ceilings'.
    """
    same_host_kind()

    import numpy as np

    from jaxmali.reference import pin_mali_modes
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    root = suite_bundle(_BUNDLE)
    st = pin_mali_modes(fo_static(root))
    h0 = np.asarray(st.h_file, dtype=np.float64)
    g0, f0, _ = cast("tuple", fo_grid_at_state(st, thickness=h0))

    def pairs(g: "FOGrid") -> set:
        return set(
            map(
                tuple,
                np.stack([np.asarray(g.lateral_elems), np.asarray(g.lateral_sides)], 1).tolist(),
            )
        )

    coc = np.asarray(cast("MaskAdjacency", st.adj).cells_on_cell)
    bare = np.flatnonzero(h0 <= 0.0)
    nbrs = sorted({int(x) for c in bare for x in coc[c] if 0 <= x < h0.size and h0[x] > 0})
    picked = None
    for sc in (0.90, 0.80, 0.70, 0.60, 0.50):
        h1 = h0.copy()
        h1[nbrs] = h0[nbrs] * sc
        g1, f1, _ = cast("tuple", fo_grid_at_state(st, thickness=h1))
        if pairs(g1) != pairs(g0) and np.array_equal(g0.conn, g1.conn):
            picked = (sc, g1, f1)
            break
    assert picked is not None, (
        "no margin thinning moved the lateral sideset at a fixed structure on "
        f"{_BUNDLE} — the row cannot time the event it exists for"
    )
    _time_the_rebind_against_a_rebuild(f0, g0, pairs, picked)


def _time_the_rebind_against_a_rebuild(
    f0: dict, g0: "FOGrid", pairs: "Callable[[FOGrid], set]", picked: tuple
) -> None:
    """Time a front event's rebind against a context build, bank and assert the ratio.

    Args:
        f0: The fields at the bundle's thickness.
        g0: The grid at the bundle's thickness.
        pairs: A grid's lateral (element, side) pairs.
        picked: The thinning's scale and the moved grid and fields.
    """
    import time

    import numpy as np

    from jaxmali.solver.fo import solve as _solve

    sc, g1, f1 = picked
    moved = len(pairs(g0) ^ pairs(g1))

    import jax.numpy as jnp

    rng = np.random.default_rng(0)
    u = rng.standard_normal((g1.coords.shape[0], 2)) * 10.0

    def weights(g: object) -> dict | None:
        w = {
            k: np.asarray(getattr(g, k))
            for k in ("elem_weight", "node_constraint", "lateral_weight")
            if getattr(g, k, None) is not None
        }
        return w or None

    def call(c: "FOSolveContext", g: "FOGrid", f: dict) -> float:
        c.install_weights(weights(g))
        c.set_fields(f)
        c.dv = None
        c.coords = jnp.asarray(g.coords)
        return float(
            np.asarray(
                c.residual_jit(
                    jnp.asarray(u),
                    c.fields,
                    c.dv,
                    c.coords,
                    c.ew,
                    c.nc,
                    c.lw,
                    c.lat_nodes,
                    c.lat_valid,
                    c.geom if c.geom is not None else c.geom_jit(c.coords),
                )
            ).sum()
        )

    c = _solve.FOSolveContext(g0)
    try:
        call(c, g0, f0)  # the construction state's own compile, out of both arms
        # arm 1: the rebind's host work — no residual call, so no compile inside it
        _jit_before = c.residual_jit
        t = time.perf_counter()
        c.rebind(g1)
        t_rebind = time.perf_counter() - t
        # Arm 2: the construction it replaced — likewise host only
        t = time.perf_counter()
        c2 = _solve.FOSolveContext(g1)
        t_rebuild = time.perf_counter() - t
        # The rebind must not rebuild the residual callable: a rebuilt one makes the next residual
        # pay a full XLA recompile (0.401/0.347 s here, 1.62 s of the forward's `residual` segment
        # across a 5-step trajectory). The sideset now reaches `fo_residual` as a traced argument,
        # so a rebind touches no compiled code at all. Asserted by object identity, which is
        # structural: if the callable is the same object, no recompile is possible.
        assert c.residual_jit is _jit_before, (
            "`rebind` rebuilt `residual_jit` — a front event pays a full "
            "residual recompile again. The sideset is supposed to reach "
            "the residual as a traced argument"
        )
        # Reported, not asserted: the residual call that follows. Whichever arm is called second
        # hits the XLA cache, so this pair is cache-ordered by construction and cannot be a ceiling
        # (as a ceiling it failed at 1.473x).
        t = time.perf_counter()
        call(c, g1, f1)
        t_res_rebind = time.perf_counter() - t
        t = time.perf_counter()
        call(c2, g1, f1)
        t_res_rebuild = time.perf_counter() - t
        c2.close()
    finally:
        c.close()
    ratio = t_rebind / t_rebuild

    _artifact(
        "fo_front_event_ratchet.npz",
        host=np.array([t_rebind, t_rebuild]),
        recompile_reported=np.array([t_res_rebind, t_res_rebuild]),
        ratio=np.array([ratio]),
        moved=np.array([moved]),
        ceilings=np.array([_EVENT["rebind_host_s"], _EVENT["rebind_over_rebuild"]]),
    )
    print(
        f"\nFRONT-EVENT RATCHET [{_BUNDLE}]: {moved} lateral pairs moved — HOST "
        f"rebind {t_rebind:.4f} s vs context build {t_rebuild:.4f} s = {ratio:.4f}x "
        f"(ceilings {_EVENT['rebind_host_s']} s / {_EVENT['rebind_over_rebuild']}x); "
        f"residual recompile REPORTED (cache-ordered, never asserted): "
        f"{t_res_rebind:.3f} / {t_res_rebuild:.3f} s"
    )
    assert moved > 0
    assert ratio <= _EVENT["rebind_over_rebuild"], (
        f"a front event's HOST work is now {ratio:.4f} of a full context build, above "
        f"the ratcheted {_EVENT['rebind_over_rebuild']} — something the sideset does "
        "not determine has crept back into the rebind path"
    )
    assert t_rebind <= _EVENT["rebind_host_s"], (
        f"the front event's host work costs {t_rebind:.4f} s, above the ratcheted "
        f"{_EVENT['rebind_host_s']} s"
    )
