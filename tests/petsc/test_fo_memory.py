"""The solve context's per-state memory, gated.

`FOSolveContext.install_geometry` rebuilds the hoisted QP-geometry table, (ne, nqp, 6, 3) f64 plus
(ne, nqp), 11.6 kB per local element at deg 8, 521 MB at np=16's 44,954 elements, on every state.
Spelled `self.geom = block_until_ready(self.geom_jit(self.coords))` it holds the old table for the
length of the build: two live copies, and with the slice-free element map the per-rank peak on the
production case at np=16 is set exactly there, between solves, on the driver path (the HWM
increments: every SNES phase +0). Dropping the reference first lowers the np=16 peak/rank from 4232
to 3724 MB (max) and 4103 to 3531 (median) with s/Newton 4.035 -> 4.051, Newton/KSP identical.

The row runs the real method on a staged bundle at np=1 (a solve context, hence the petsc tier) and
measures its rebuild with the `VmHWM` reset: the minimal reproducer that confirmed the mechanism at
1/16, 1/8 and 1/4 of the production case. The two-table spelling is kept inline as the negative
control, so the row cannot pass by measuring nothing.

**The thresholds.** `fo_qp_geometry` builds in blocks, into one preallocated output, so the `vmap`
build's per-element intermediates (every element's Jacobian, inverse and determinant at once, ~1.06x
the table) are gone from both arms: the fixed path reads **0.05x** the table and the double-buffer
control **1.00x** (the extra table alone).
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.fo import solve as _solve
from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

if TYPE_CHECKING:
    from typing import Any

pytestmark = [pytest.mark.petsc]

_BUNDLE = "assemblytruth_humboldt3km"


def _hwm_kb() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return 0


def _rss_kb() -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0


def _rebuild_peak_mb(fn: Callable[[], object]) -> float:
    fn()  # warm the path once so the measurement is the rebuild, not a compile
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    r0 = _rss_kb()
    fn()
    return (_hwm_kb() - r0) / 1024.0


@pytest.mark.skipif(
    not os.path.exists("/proc/self/clear_refs"), reason="environment: no VmHWM reset"
)
def test_the_geometry_rebuild_holds_ONE_table_and_the_two_table_spelling_holds_two(
    suite_bundle: Callable[[str], str],
) -> None:
    """The geometry rebuild holds one table, and the two-table spelling holds two.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    root = suite_bundle(_BUNDLE)
    st = pin_mali_modes(fo_static(root))
    g0, f0, _ = cast(
        "tuple", fo_grid_at_state(st, thickness=np.asarray(st.h_file, dtype=np.float64))
    )
    c = _solve.FOSolveContext(g0)
    try:
        c.install_geometry()
        table_mb = sum(int(x.nbytes) for x in cast("tuple[Any, ...]", c.geom)) / 1024.0**2
        assert table_mb > 8.0, (
            f"{_BUNDLE}'s table is {table_mb:.1f} MB — below the page-level noise"
        )

        def old_spelling() -> None:  # the pre-fix line, verbatim: assign over the held reference
            c.geom = jax.block_until_ready(c.geom_jit(c.coords))

        p_fixed = _rebuild_peak_mb(c.install_geometry)
        p_old = _rebuild_peak_mb(old_spelling)
        print(
            f"\n{_BUNDLE}: table {table_mb:.1f} MB; rebuild peak fixed {p_fixed:.1f} MB "
            f"({p_fixed / table_mb:.2f}x), old spelling {p_old:.1f} MB ({p_old / table_mb:.2f}x)"
        )
        # Coverage: the control holds two tables, so the instrument can fire. Under a plain `vmap`
        # build the control reads 1.95x: one extra table (1.0x) plus the full-batch per-element
        # intermediates (0.95x). With the build blocked the intermediates are gone from both arms,
        # so the control is the double buffer alone and reads 1.00x. The threshold follows the
        # mechanism.
        assert p_old >= 0.8 * table_mb, (
            f"the old spelling peaked at {p_old / table_mb:.2f}x the table — this row can no "
            "longer see the double buffer it exists to catch"
        )
        # And the ceiling comes down with the measurement (today's best is tomorrow's floor). 1.3x
        # was calibrated when the intermediates were unavoidable; at 1.3x this row would pass with
        # them back (0.95x) and stop gating the 494 MB/rank the blocked build saves. Measured here:
        # 0.05x.
        assert p_fixed <= 0.3 * table_mb, (
            f"the geometry rebuild peaked at {p_fixed / table_mb:.2f}x the table: either "
            "`install_geometry` holds two tables again, or the build stopped being blocked "
            "and is materialising every element's Jacobian, inverse and determinant at once"
        )
    finally:
        c.destroy() if hasattr(c, "destroy") else None


def test_solve_RELEASES_the_previous_linearization_BEFORE_it_builds_the_next(
    suite_bundle: Callable[[str], str],
) -> None:
    """The solve releases the previous linearization before it builds the next.

    `FOBackend.solve` nulls `lin` at its top, so `construct` never runs with two full-domain (grid,
    ffields, FemGrid) sets live. Measured on a continental mesh at np=16: the rebuild holding the
    previous set +184 MB RSS / +252 HWM against +141 / +205 dropped first: 43 MB RSS / 47 MB HWM per
    rank on the default path, ~2.6 GiB summed at np=16.

    The instrument is the retained bytes and an observer, not a `VmHWM` delta, and that is a
    decision, not a convenience: measured as the geometry row above measures (`construct`'s peak
    with the set held against dropped), on this bundle the linearization retains **2.5 MB**, below
    what the ``clear_refs`` reset resolves, so the comparison would pass or fail on allocator noise.
    What is measured here instead is exact: how many bytes the release drops (deterministic, and it
    scales: the same set is 43 MB/rank on the continental mesh), and whether the shipped path
    arrives at `construct` with them already gone.

    The control is the observer run against a live `lin`: it must report the banked dict when
    `construct` is called with the set held (the pre-fix condition, verbatim), or a `None` from the
    shipped path proves nothing.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(suite_bundle(_BUNDLE))
    be.static = pin_mali_modes(be.static)
    be.solve({})
    assert be.lin is not None, "the solve banked no linearization — nothing to release"
    lin_mb = (
        sum(
            int(v.nbytes)
            for v in jax.tree_util.tree_leaves([be.lin.get(k) for k in ("grid", "fg", "ffields")])
            if hasattr(v, "nbytes")
        )
        / 1024.0**2
    )
    print(f"\n{_BUNDLE}: the released linearization retains {lin_mb:.2f} MB per rank")
    # Coverage: the release has to drop something material, or the row gates nothing.
    assert lin_mb > 1.0, (
        f"the banked linearization is only {lin_mb:.2f} MB on {_BUNDLE} — the release "
        "this row gates would be worth nothing, so the row can no longer fail on its target"
    )

    seen: list[Any] = []
    real = be.construct
    cast("Any", be).construct = lambda th: (cast("Any", seen).append(be.lin), real(th))[1]
    try:
        # Control: the pre-fix condition — `construct` entered with the previous
        # set still live. The observer must see it, or the gate below is vacuous.
        be.construct(be.theta({}))
        assert seen == [be.lin] and seen[0] is not None, (
            "the observer did not report the live linearization it was handed — it cannot "
            "distinguish the pre-fix condition from the fixed one"
        )
        seen.clear()
        # The gate: the shipped path releases before it constructs.
        be.solve({})
    finally:
        cast("Any", be).construct = real
    assert seen and seen[0] is None, (
        "`FOBackend.solve` reached `construct` with the previous linearization still "
        f"live ({type(seen[0]).__name__ if seen else 'no call observed'}) — two "
        "full-domain sets are held across the rebuild"
    )
    assert be.lin is not None, "the solve after the release banked no linearization"


def test_the_phase_peak_partition_is_OPT_IN_and_its_sites_go_through_the_GUARD(
    suite_bundle: Callable[[str], str],
) -> None:
    """The phase-peak partition is opt-in, and its sites go through the guard.

    The partition is a measurement lever, so it does not ride the default path. It costs **+1.15 %
    on an np=1 humboldt solve** (4.075 -> 4.122 s mean) — ~11 ``clear_refs`` writes and 11 extra
    `/proc` reads per solve, and nothing costs wall on the default path, a measurement lever least
    of all.

    Two clauses, one structural and one behavioural, because either alone passes on a broken tree.
    **Structural**: every phase-peak site opens through `phase_peak_open` (one guard, not one per
    site — a site added without it would pay the syscalls forever and nothing would say so) and the
    flag defaults off. **Behavioural**: with it off the ledger is empty, with it on it populates —
    so the flag is proven to do something in both directions rather than merely to exist.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    import re

    import jaxmali.solver.fo.solve as _sv
    from jaxmali.solver.fo.head import FOBackend

    # ---- Structural: the default is off, and every site goes through the guard
    assert _sv.PHASE_PEAKS is False, (
        "the phase-peak partition is ON by default — it costs +1.15 % of an np=1 solve "
        "and the default path does not pay for a measurement"
    )
    src = (
        pathlib.Path(_sv.__file__).read_text()
        + pathlib.Path(_sv.__file__.replace("solve.py", "head.py")).read_text()
    )
    body = "\n".join(
        ln for ln in src.splitlines() if not ln.lstrip().startswith("#") and ":#:" not in ln
    )
    # the guard lives in the opener; no site may reset or read the mark directly
    stray = [
        ln.strip()
        for ln in body.splitlines()
        if re.search(r"_vm_peak_reset\(\)", ln) and "def _vm_peak_reset" not in ln
    ]
    assert stray == ["_vm_peak_reset()"], (
        "a phase-peak site calls `_vm_peak_reset()` outside `phase_peak_open`, so it pays "
        f"the syscall with the partition OFF: {stray}"
    )
    n_open = body.count("phase_peak_open()")
    n_close = body.count("phase_peak_close(")
    assert n_open >= 5 and n_close >= 5, (
        f"the partition has collapsed to {n_open} opens / {n_close} closes — it no longer "
        "brackets the phases the model is built on"
    )

    # ---- Behavioural: off -> empty, on -> populated. Both directions.
    def ledger(on: bool) -> dict:
        saved = _sv.PHASE_PEAKS
        _sv.PHASE_PEAKS = on
        try:
            be = FOBackend(suite_bundle(_BUNDLE))
            be.static = pin_mali_modes(be.static)
            be.solve({})
            be.solve({})
            return {**be.phase_peak, **getattr(be.ctx, "peaks", {})}
        finally:
            _sv.PHASE_PEAKS = saved

    off, on = ledger(False), ledger(True)
    print(f"\nphase-peak ledger: OFF {len(off)} entries, ON {len(on)} entries {sorted(on)}")
    assert off == {}, f"the ledger populated with the partition OFF: {off}"
    assert len(on) >= 2, (
        f"the ledger did not populate with the partition ON ({on}) — the flag controls nothing, "
        "which would make the OFF assertion above meaningless"
    )


def test_the_phase_PEAK_model_reproduces_the_processs_own_VmHWM(
    suite_bundle: Callable[[str], str],
) -> None:
    """The phase-peak model reproduces the process's own `VmHWM`.

    The memory readout answers the question it is asked, and this row is what stops it going back to
    lying.

    `phase_hwm_inc_mb` (the HWM each phase raised) is order-dependent, because `VmHWM` is a monotone
    maximum: it names the phase that reached the ceiling first, not the one that needs the most.
    Measured: cutting `guard_adopt`'s transient by 382 MB at np=16 moved the process peak by
    **nothing**, because `grid_at_state` rose 147 MB into the space it left, while the ledger named
    `guard_adopt` the target.

    The fix is two numbers per phase, with `VmHWM` reset at each boundary (``clear_refs`` mode 5,
    the mechanism `test_element_block_map.py` already uses): ``resident_at_entry`` and ``own_peak``.
    Then `phase_peak = entry + own`, the process peak is the max over phases, and **cutting phase X
    lowers the process peak only if X is the unique argmax and the runner-up is materially below
    it**: a prediction, checkable before an arm is spent rather than after.

    The model is asserted, not printed, and that is the whole point: a phase set that does not cover
    the run under-predicts, and an under-predicting readout is exactly the instrument being
    replaced. Two clauses:

    * the model reproduces the process `VmHWM` (it cannot exceed it — every phase peak is a `VmHWM`
      reading — so the bound that matters is below);
    * dropping the argmax drops the model materially, which is the coverage assertion: a partition
      of one phase would satisfy the first clause trivially.

    **And it is measured in a fresh process.** An ``own_peak`` is the resident set a phase adds, and
    in an xdist worker the rows that ran before leave a freed-but-resident arena that a later
    phase's transient fits inside, its own-peak then reads 0, and the process peak is attributed to
    whichever phase happened to grow the arena first: the order-dependent reading this row exists to
    retire, produced by the row's own environment. Measured on the box: entries 3,066 MB from the
    worker's history, `snes` own **0.0**, the gap 21 MB against a 2 % clause of 65; reproduced on a
    smaller host with a 3 GB freed arena under a retained trim threshold, `context` own 216 → 17.6
    MB. The instrument's precondition is a resident set that is its own, so the three solves run in
    a subprocess (the tree under test on `PYTHONPATH`, where the venv's editable install serves
    another checkout; the partition switched on by its environment flag), and the row judges what it
    prints.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    import json
    import subprocess
    import sys
    import textwrap

    import jaxmali

    root = suite_bundle(_BUNDLE)
    code = textwrap.dedent(
        f"""
        import json
        from jaxmali.reference import pin_mali_modes
        from jaxmali.solver.fo.head import FOBackend
        from jaxmali.solver.fo.solve import vm_hwm_mb
        be = FOBackend({root!r})
        be.static = pin_mali_modes(be.static)
        for _ in range(3):  # cold build + two warm solves, so every leaf has fired
            be.solve({{}})
        peaks = {{**be.phase_peak, **getattr(be.ctx, "peaks", {{}})}}
        out = dict(
            peaks={{k: [float(e), float(o)] for k, (e, o) in peaks.items()}},
            measured=float(vm_hwm_mb()),
        )
        be.close()
        print("PHASE_PEAKS " + json.dumps(out))
        """
    )
    src = str(pathlib.Path(jaxmali.__file__).resolve().parents[1])
    env = {
        **os.environ,
        "JAXMALI_FO_PHASE_PEAKS": "1",  # the partition is opt-in; this row opts in
        "PYTHONPATH": src
        + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=1200, env=env
    )
    assert proc.returncode == 0, f"the fresh-process measurement failed:\n{proc.stderr[-3000:]}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("PHASE_PEAKS ")]
    assert len(lines) == 1, (
        f"expected one PHASE_PEAKS line, got {len(lines)}:\n{proc.stdout[-2000:]}"
    )
    out = json.loads(lines[0][len("PHASE_PEAKS ") :])
    peaks = {k: (float(e), float(o)) for k, (e, o) in out["peaks"].items()}
    measured = float(out["measured"])
    assert peaks, "no phase recorded an own-peak — the instrument did not run"
    ranked = sorted(peaks.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
    print(f"\n{'phase':24s} {'entry MB':>10s} {'own peak':>10s} {'phase peak':>11s}")
    for k, (e, o) in ranked:
        print(f"{k:24s} {e:10.1f} {o:10.1f} {e + o:11.1f}")
    model = ranked[0][1][0] + ranked[0][1][1]
    runner_up = (ranked[1][1][0] + ranked[1][1][1]) if len(ranked) > 1 else 0.0
    print(
        f"MODEL max(entry+own) = {model:.1f} MB  MEASURED VmHWM = {measured:.1f} MB  "
        f"ratio {model / measured:.4f}   argmax {ranked[0][0]!r}, runner-up "
        f"{runner_up:.1f} MB ({model - runner_up:.1f} MB of headroom to cut into)"
    )
    assert model <= measured + 1.0, (
        f"a phase peaked ABOVE the process high-water mark ({model:.1f} > {measured:.1f} MB), "
        "which is impossible unless the reset is leaking a previous phase's peak in"
    )
    assert model >= 0.98 * measured, (
        f"THE PHASE SET DOES NOT COVER THE RUN: the model predicts {model:.1f} MB against a "
        f"measured VmHWM of {measured:.1f} ({100 * model / measured:.1f} %). The peak is being "
        "set somewhere no phase brackets, so the readout cannot say what cutting would buy — "
        "which is the failure this instrument exists to fix. Bracket the missing phase"
    )
    # Coverage: without the argmax the model must fall, or one phase is the whole
    # partition and the first clause is satisfied by a tautology.
    assert len(ranked) >= 2 and runner_up <= 0.98 * model, (
        f"the model is carried by a single phase ({ranked[0][0]!r} at {model:.1f} MB with the "
        f"runner-up at {runner_up:.1f}) — this row would pass on a one-phase partition, which "
        "says nothing about coverage"
    )


def _reachable_arrays(
    obj: object, path: str = "", depth: int = 0, seen: set[int] | None = None
) -> list[tuple[int, str, str]]:
    """Every array reachable from a context, with its dtype.

    The dtype column is the point. `nbytes` totals say a context holds 172 MB; they do not say that
    **48 % of it is 64-bit integers indexing arrays whose length is bounded by `nnz`**, which
    `jacobian.build_fo_jacobian` decides against in writing.

    Args:
        obj: The object walked.
        path: Its path from the context.
        depth: Its depth below the context; the walk stops past 3.
        seen: The ids already walked.

    Returns:
        Each array's bytes, path and dtype.
    """
    seen = set() if seen is None else seen
    if depth > 3 or id(obj) in seen:
        return []
    seen.add(id(obj))
    try:
        return [(int(cast("Any", obj).nbytes), path, str(cast("Any", obj).dtype))]
    except (AttributeError, TypeError, ValueError):
        pass
    if isinstance(obj, tuple | list):
        out = []
        for i, x in enumerate(obj):
            out += _reachable_arrays(x, f"{path}[{i}]", depth + 1, seen)
        return out
    if isinstance(obj, type) or (callable(obj) and not hasattr(obj, "_fields")):
        return []
    d = getattr(obj, "__dict__", None) or {
        f: getattr(obj, f, None) for f in getattr(obj, "_fields", ())
    }
    if not isinstance(d, dict):
        return []
    out = []
    for k, v in d.items():
        out += _reachable_arrays(v, f"{path}.{k}" if path else k, depth + 1, seen)
    return out


def test_the_context_holds_NO_WRITE_ONLY_TABLE_and_its_index_tables_stay_int32(
    suite_bundle: Callable[[str], str],
) -> None:
    """The context holds no write-only table, and its index tables stay int32.

    **Two resident terms of `b`, both defects rather than trade-offs.**

    `b/rank` at np=16 is one partition's memory, and on the production case it is 1186 MB of which
    the QP geometry cache is 46 % (refused on wall). An allocation-site census of what remains
    found:

    * **`_scatter_perm` was write-only**: built once per (grid, rank) and read nowhere (its own
      comment said *"carried for the GPU move ... not used per fill"*), while holding `argsort`'s
      int64 output over `ne*144 + nb*36` entries: **53.1 MB per rank on the production case at
      np=16, 0.83 GiB summed**, resident for the whole run.
    * **`pos_volume` was widened back to int64.** `jacobian.build_fo_jacobian` narrows it to
      int32 deliberately, with its own bound check (int64 would double `pos_volume` for nothing),
      and `FOSolveContext`'s rebase did `p = np.asarray(inv[p])` where `inv` is int64, so the
      result took its dtype: **25.9 MB per rank**, a decision documented at one site and undone at
      another.

    Together **−79.0 MB/rank, 1.235 GiB summed, −2.32 %** at np=16, all of it resident at SNES
    entry, so it lowers the process peak rather than a transient (the half a ≤ 50 MB transient
    ceiling leaves available).

    The capability is asserted to survive, not just the absence: `scatter_perm` still builds the
    permutation on demand, which is all `scatter_blocks`' sorted form and `test_fo_np4.py`'s
    agreement gate ever needed.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    from jaxmali.solver.fo.jacobian import scatter_perm

    root = suite_bundle(_BUNDLE)
    st = pin_mali_modes(fo_static(root))
    g0, _f0, _ = cast(
        "tuple", fo_grid_at_state(st, thickness=np.asarray(st.h_file, dtype=np.float64))
    )
    c = _solve.FOSolveContext(g0)
    try:
        c.install_geometry()
        rows = sorted(_reachable_arrays(c), reverse=True)
        total = sum(r[0] for r in rows)
        wide = [r for r in rows if r[2] in ("int64", "uint64")]
        wide_bytes = sum(r[0] for r in wide)
        print(f"\n  reachable {total / 1e6:.1f} MB; 64-bit integer {wide_bytes / 1e6:.1f} MB")
        for nb, path, dt in rows[:6]:
            print(f"    {nb / 1e6:8.1f} MB  {dt:8s} {path}")

        # (1) The position tables are int32 where `build_fo_jacobian` put them.
        for name in ("pos_volume", "pos_basal"):
            arr = getattr(c.jac_local, name)
            assert np.asarray(arr).dtype == np.int32, (
                f"jac_local.{name} is {np.asarray(arr).dtype}; `jacobian.build_pattern` "
                "narrows it to int32 on purpose and the context's rebase must not widen it "
                "back — at hist_08/np=16 that costs 25.9 MB per rank for values bounded by "
                "`local_nnz`, which is smaller than the `nnz` the construction already checked"
            )

        # (2) Nothing write-only the size of the scatter permutation.
        perm = scatter_perm(c.jac_local)
        assert not hasattr(c, "_scatter_perm"), (
            "the context holds `_scatter_perm` again. It is read NOWHERE — the host "
            "scatter uses `np.add.at` — and it is `argsort`'s int64 output over "
            f"{perm.size} entries, {perm.nbytes / 1e6:.1f} MB here and 53.1 MB per rank at "
            "hist_08/np=16"
        )
        # And the capability survives: the sorted form still builds its own.
        assert perm.shape == (
            int(np.asarray(c.jac_local.pos_volume).size)
            + int(np.asarray(c.jac_local.pos_basal).size),
        ), perm.shape

        # (3) Coverage asserted, and the threshold is one the pre-fix tree fails. Measured on this
        # bundle: before, 82.0 of 171.8 MB (47.7 %) was 64-bit integers; after, 12.9 of 120.0
        # (10.8 %). A row asserting only "the two arrays are right" would pass on a tree that
        # widened a third one.
        share = wide_bytes / max(total, 1)
        assert share <= 0.20, (
            f"{100 * share:.1f} % of the context's reachable bytes are 64-bit integers "
            f"({wide_bytes / 1e6:.1f} of {total / 1e6:.1f} MB) — the pre-fix tree read "
            "47.7 % and the fixed one 10.8 %. The offenders: "
            + ", ".join(f"{p} ({n / 1e6:.1f} MB)" for n, p, _ in wide[:4])
        )
        assert total > 50e6, (
            f"only {total / 1e6:.1f} MB reachable — the walk did not find the context's "
            "arrays, so the share above is computed over nothing"
        )
    finally:
        c.close()


#: One fresh process, three build / solve / close cycles on the bundle: a warm cycle (it compiles),
#: then cycle A with the close's trim stubbed out and cycle B with the shipped close. Right after
#: each close, before the context is released, the script calls glibc's `malloc_trim(0)` itself,
#: through its own ctypes handle, and prints what that independent trim returned: what the close
#: left behind.
_CYCLE_SCRIPT = r"""
import ctypes
import sys

import jax

jax.config.update("jax_enable_x64", True)
from jaxmali.solver.fo import solve as _solve
from jaxmali.solver.fo.assembly import fo_grid_from_bank

libc = ctypes.CDLL(None)


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0


grid, fields = fo_grid_from_bank(sys.argv[1])
dv = fields.get("dirichlet_values")


def left_by_close():
    ctx = _solve.FOSolveContext(grid)
    ctx.solve(fields, None, dirichlet_values=dv)
    ctx.close()
    closed = rss_mb()
    libc.malloc_trim(0)
    left = closed - rss_mb()
    del ctx
    libc.malloc_trim(0)
    return left


left_by_close()
shipped = _solve._trim_heap
_solve._trim_heap = lambda: None
a_left = left_by_close()
_solve._trim_heap = shipped
b_left = left_by_close()
print("LEFT_MB", a_left, b_left)
"""


def test_a_CLOSED_context_RETURNS_the_allocators_retention_to_the_OS(
    suite_bundle: Callable[[str], str], tmp_path: pathlib.Path
) -> None:
    """A closed context returns the allocator's retention to the OS.

    `FOSolveContext.close()` ends with glibc's `malloc_trim(0)` on the rank that closes it. A 4 km
    step's cold fallbacks (a fresh context per DIVERGED_MAX_IT solve) kept +0.11-0.25 GB a served
    worker each, and a context-cycle probe named it: not the context's objects (0 live petsc4py
    objects after the close), not JAX's caches (`jax.clear_caches()` returned nothing), but freed
    pages glibc keeps, 180-300 MB a cycle on humboldt3km at np = 1 that the trim returns.

    The instrument is an independent trim in one process. One process closes a context with the
    close's trim stubbed out (A) and with the shipped close (B), and right after each close, before
    the context is released, calls `malloc_trim(0)` through its own ctypes handle, never
    `_trim_heap`. What that trim returns is what the close left. It reads before the release: the
    arrays a closed context still holds (its geometry, permutation and Jacobian patterns, 129 MB on
    this bundle) are freed only when the context is, and whether glibc returns them at the free (an
    mmap'd chunk) or keeps them for a trim follows its dynamic mmap threshold, set by the
    allocation history rather than by the close. Read after the release, B carries 35-75 MB of them
    whatever the close does. A must leave at least 100 MB (glibc keeps a closed context's pages, so
    the row can fire), and B at most a quarter of A's (the close returned them). The negative
    control is the trim injected out of `_trim_heap`: B then leaves what A leaves.

    **On a 4 KB heap, pinned.** The launcher exports `glibc.malloc.hugetlb=1`, and an inheriting
    subprocess reads split huge pages as returned memory. The row below gates the huge-page heap,
    where the trim is skipped; this one runs where the trim returns pages: `glibc.malloc.hugetlb=0`.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the cycle script is written.
    """
    import json
    import subprocess
    import sys

    root = suite_bundle(_BUNDLE)
    script = tmp_path / "cycle.py"
    script.write_text(_CYCLE_SCRIPT)
    src = str(pathlib.Path(_solve.__file__).resolve().parents[3])
    out = subprocess.run(
        [sys.executable, str(script), root],
        capture_output=True,
        text=True,
        timeout=1800,
        env={
            **os.environ,
            "PYTHONPATH": src,
            "JAX_PLATFORMS": "cpu",
            "GLIBC_TUNABLES": "glibc.malloc.hugetlb=0",
        },
    )
    assert out.returncode == 0, out.stderr[-2000:]
    a_left, b_left = (float(x) for x in out.stdout.split("LEFT_MB")[-1].split()[:2])
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_close_trim.json"), "w") as fh:
        json.dump({"bundle": _BUNDLE, "left_untrimmed_mb": a_left, "left_shipped_mb": b_left}, fh)
    print(f"\n{_BUNDLE}: a close left {a_left:.1f} MB untrimmed, {b_left:.1f} MB shipped")
    assert a_left >= 100.0, (
        f"a close without its trim left only {a_left:.1f} MB for glibc to return: the row can no "
        "longer see the retention it gates"
    )
    assert b_left <= 0.25 * a_left, (
        f"the shipped close left {b_left:.1f} MB against {a_left:.1f} MB without its trim: "
        "`malloc_trim` no longer reaches `FOSolveContext.close()`"
    )


#: One fresh process under `glibc.malloc.hugetlb=1` (every launched arm's page policy), three
#: build / solve / close cycles: a warm cycle and cycle B with the shipped close, then cycle A with
#: the replaced close (the trim forced on the huge-page heap). B runs first, so it closes on a heap
#: no trim has split: run second, an injected trim met A's leftovers and split 8 pages to A's 23,
#: a negative control that fired by a margin of 2. Around each close it reads the kernel's
#: `thp_split_pmd` and the bytes this process maps in 4 KB pages inside its anonymous
#: huge-page-eligible mappings (a split huge page's remaining subpages land there).
_THP_SCRIPT = r"""
import ctypes
import sys

import jax

jax.config.update("jax_enable_x64", True)
from jaxmali.solver.fo import solve as _solve
from jaxmali.solver.fo.assembly import fo_grid_from_bank

libc = ctypes.CDLL(None)


def split_pmd():
    for line in open("/proc/vmstat"):
        if line.startswith("thp_split_pmd "):
            return int(line.split()[1])
    return -1


def pte_mapped_kb():
    tot, anon, rss, ahp = 0, False, 0, 0
    for line in open("/proc/self/smaps"):
        head = line.split()
        if "-" in head[0] and ":" not in head[0]:
            anon = len(head) < 6 or head[5] == "[heap]"
        elif head[0] == "Rss:":
            rss = int(head[1])
        elif head[0] == "AnonHugePages:":
            ahp = int(head[1])
        elif head[0] == "THPeligible:" and anon and int(head[1]) == 1:
            tot += rss - ahp
    return tot


grid, fields = fo_grid_from_bank(sys.argv[1])
dv = fields.get("dirichlet_values")


def cycle():
    ctx = _solve.FOSolveContext(grid)
    ctx.solve(fields, None, dirichlet_values=dv)
    s0, p0 = split_pmd(), pte_mapped_kb()
    ctx.close()
    del ctx
    return split_pmd() - s0, pte_mapped_kb() - p0


cycle()
b = cycle()
_solve._trim_heap = lambda: libc.malloc_trim(0)
a = cycle()
print("THP", a[0], a[1], b[0], b[1], int(_solve._huge_page_heap()))
"""


def test_a_CLOSED_context_on_a_HUGE_PAGE_heap_SPLITS_no_huge_page_the_trim_would_strand(
    suite_bundle: Callable[[str], str], tmp_path: pathlib.Path
) -> None:
    """A closed context on a huge-page heap splits no huge page the trim would strand.

    **On a huge-page heap `FOSolveContext.close()` does not trim.** Under `glibc.malloc.hugetlb=1`
    glibc's arenas are 2 MB transparent huge pages, and `malloc_trim`'s ``MADV_DONTNEED`` on each
    free chunk's 4 KB interior splits every huge page a free chunk covers in part. The discarded
    subpages leave the process's RSS but stay allocated, mapped by no process, until reclaim runs
    the kernel's deferred split. Two cold fallbacks of a np=64 production run left 40.06 GiB that
    way (25,128 split pages, `thp_split_pmd` 28,178, ``thp_split_page`` 0).

    The oracle is the kernel's, not the code's: `thp_split_pmd` (`/proc/vmstat`) and this process's
    own `smaps`. A split huge page's remaining subpages move from `AnonHugePages` to 4 KB `Rss` in
    its huge-page-eligible anonymous mappings. One process under `glibc.malloc.hugetlb=1` closes a
    context with the shipped close (B) and then with the replaced close (A: the trim forced). A must
    split at least 4 huge pages and map at least 4 MB in 4 KB pages after its close, so the row can
    fire. B must split at most a quarter of A's pages and map at most a quarter of A's bytes. The
    negative control is `_huge_page_heap` injected to read False: B then trims and reads what A
    reads.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the cycle script is written.
    """
    import json
    import subprocess
    import sys

    if "[never]" in open("/sys/kernel/mm/transparent_hugepage/enabled").read():
        pytest.skip(
            "environment: RUN ON A BOX WITH THP ENABLED — transparent_hugepage is `never` here, "
            "so no heap sits on huge pages and the close's trim splits nothing"
        )
    root = suite_bundle(_BUNDLE)
    script = tmp_path / "thp_cycle.py"
    script.write_text(_THP_SCRIPT)
    src = str(pathlib.Path(_solve.__file__).resolve().parents[3])
    out = subprocess.run(
        [sys.executable, str(script), root],
        capture_output=True,
        text=True,
        timeout=1800,
        env={
            **os.environ,
            "PYTHONPATH": src,
            "JAX_PLATFORMS": "cpu",
            "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
        },
    )
    assert out.returncode == 0, out.stderr[-2000:]
    a_split, a_pte, b_split, b_pte, huge = (int(x) for x in out.stdout.split("THP")[-1].split()[:5])
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_close_thp.json"), "w") as fh:
        json.dump(
            {
                "bundle": _BUNDLE,
                "replaced_close": {"thp_split_pmd": a_split, "pte_mapped_kb": a_pte},
                "shipped_close": {"thp_split_pmd": b_split, "pte_mapped_kb": b_pte},
                "huge_page_heap": bool(huge),
            },
            fh,
        )
    print(
        f"\n{_BUNDLE} under glibc.malloc.hugetlb=1: the replaced close split {a_split} huge pages "
        f"(+{a_pte / 1024:.1f} MB in 4 KB pages), the shipped close {b_split} "
        f"(+{b_pte / 1024:.1f} MB)"
    )
    assert huge == 1, "the subprocess does not see its heap on huge pages: the setting did not land"
    # the gate's own clause first, so its negative control reads it: with the skip injected out, B's
    # close trims the unsplit heap (26 pages when measured) and A's then finds few (coverage clause)
    assert b_split <= 0.25 * max(a_split, 0) and b_pte <= 0.25 * max(a_pte, 0), (
        f"the shipped close split {b_split} huge pages (+{b_pte} kB) against the trim's {a_split} "
        f"(+{a_pte} kB): `FOSolveContext.close()` trims a huge-page heap again"
    )
    assert a_split >= 4 and a_pte >= 4096, (
        f"the trim forced on the huge-page heap split {a_split} huge pages (+{a_pte} kB in 4 KB "
        "pages): the row can no longer see the stranding it gates"
    )
