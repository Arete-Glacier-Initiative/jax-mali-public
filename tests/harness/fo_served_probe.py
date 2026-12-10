"""The served-vs-replicated probe.

The same scripted FO sequence in the two SPMD shapes, on a bundle, under the pinned mpiexec:

    $PETSC_DIR/bin/mpiexec -n 2 python tests/harness/fo_served_probe.py <bundle> <out.npz>
    $PETSC_DIR/bin/mpiexec -n 2 python tests/harness/fo_served_probe.py <bundle> <out.npz> \
        --replicated
    python tests/harness/fo_served_probe.py <bundle> <out.npz>            # np=1, the band's anchor

served (default): `runtime.petsc.rank0_drives` — rank 0 drives the sequence on a `FOBackend`, every
other rank sits in `solver.fo.solve.serve_fo_workers` with a tripwire armed: `fo_grid_at_state` is
patched to raise on a worker, so a worker that ever builds the full-domain grid kills the run
instead of passing. Replicated (`--replicated`): every rank runs the sequence itself, the np>1
shape the served one is held against.

The sequence drives every collective-entering method the served protocol mirrors
(the docstring in `solve.py` lists them), each at least once:
  1. a cold solve at the file state              -> build, install, solve
  2. a warm solve at a moved state, same mask     -> install, adopt (+gather, norm),
                                                    residual_norm (the cold comparator),
                                                    solve
  3. a warm solve across a margin move            -> rebind, install, adopt, solve
  4. heating at that state                        -> dissipation (gather_disjoint)
  5. adjoint at the same state (memo hit)         -> linear_solve (transpose)
  6. adjoint at the previous state (memo miss)    -> rebind, install, adopt, solve,
                                                    linear_solve
  7. tangent at that state (memo hit)             -> tangent, linear_solve (forward)
  7b. the HVP at that state (memo hit)            -> tangent, linear_solve x3, hvp x2
  7c. the tangent and the HVP again, warm         -> the same commands; the recurring cost
  6b. the theta-residual primal, per rank         -> sweep_primal (0 solves; the
                                                    cost model's denominator)
  6c. adjoint at a moved state with that state's   -> rebind, install, adopt (the
      own u* threaded in (memo miss, no solve) x4     fused fill), linear_solve, sweep
      (the production regime)
  8. a forced context rebuild: the pattern path    -> close, drop_pattern, build (a
     nothing in production reaches: the context       second context), install, adopt,
     is stable (`pattern: False` on every solve       solve
     of every banked trajectory)
  9. close                                        -> close
The outputs are written on rank 0; each rank writes `<out>.rank<k>.json` with its
role, so the gate can assert a served worker reports `model_steps: 0` and a
replicated rank 1 reports `replicated` — the instrument distinguishes the shapes.
The structure ledger travels too (`constraint_symdiff`, the lateral sizes, the
operator moves, `pattern`), so the gate asserts the sequence moved structure
rather than trusting that it did.

A case directory (`namelist.jaxmali` present: the production case) is built the way
`solver/factory.py` builds it (the case's own FO modes and PETSc options); a bundle takes MALI's
pinned modes, as the petsc rig does.
"""

import json
import os
import sys
import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, NoReturn, cast

import numpy as np
from fo_served_arms import (
    close_and_unwrap_the_context,
    heating_at_a_fresh_state_after_the_serve,
    moved_state_and_inversion_support,
    retry_a_failed_solve_and_rebuild_the_context,
    solve_and_take_the_first_derivatives,
    thermal_arms,
)

if TYPE_CHECKING:
    from typing import Any, NotRequired, TypedDict

    from jaxmali.solver.fo.head import FOBackend

    _FOBackendOptions = TypedDict(
        "_FOBackendOptions",
        {
            "capacity": str | None,
            "linearization_held": str | None,
            "linearization_retention": str | None,
            "linearization_scope": str | None,
            "norm_f_scaled_tol": NotRequired[float | None],
        },
    )


def _boot_id() -> str:
    """This machine's boot id, or ``"unknown"``.

    The kernel's own, so two arms can be told apart by the only thing that decides whether their
    compile caches are shared: `/tmp` does not survive a stop.

    Returns:
        The kernel's boot id, or ``"unknown"`` where it cannot be read.
    """
    try:
        with open("/proc/sys/kernel/random/boot_id") as fh:
            return fh.read().strip()
    except OSError:
        return "unknown"


def _sequence(be: "FOBackend", out_path: str, rank: int, role: str) -> None:

    h0, rec, st, walls = _start_at_the_file_state(be, role)

    # ---- the counters and segment timers ---------------------------------------
    # A wall alone cannot show the failure mode the np=1 row exists to detect, "the backend
    # re-converged an iterate it already held"
    # (`test_fo_adjoint.py::test_adjoint_beats_forward_on_the_retained_context`). That row asserts
    # forward calls == 0, J assemblies == 0 and PCSetUp == 0; this records the same three per
    # regime, so a ratio published here names what its numerator did as well as how long it took.
    # The timers are the ones `test_fo_perf_ratchet.py` monkeypatches onto `form_jacobian` /
    # `linear_solve` / `solve`: reused, not reinvented.
    counters = _install_the_counters_and_timers()

    #: the `(tangent, hvp)` spelling pair, kept as soon as a context reports one
    seen_spellings: list = []

    def _run(name: str, fn: Callable[[], object]) -> object:
        base = dict(counters.tally)
        pc0 = counters.pcsetup()
        counters.ksp_seen.clear()
        t0 = time.perf_counter()
        out = fn()
        walls[name] = time.perf_counter() - t0
        if counters.ksp_seen:
            counters.ksp_log[name] = list(counters.ksp_seen)
        _t = dict(getattr(be, "last_tangent_segments", {}) or {})
        if _t and _t.get("n") != counters.seen_tan[0]:
            counters.seen_tan[0] = _t["n"]
            counters.tan_seg[name] = _t
        _h = dict(getattr(be, "last_hvp_segments", {}) or {})
        if _h and _h.get("n") != counters.seen_hvp[0]:
            counters.seen_hvp[0] = _h["n"]
            counters.hvp_seg[name] = _h
        # Only a fresh split: `last_adjoint_segments` persists on the backend, so
        # keying on its presence would attribute the previous adjoint's segments to
        # the arms after it (`heating`, `tangent_hit`, `close`). `n` is the call index.
        _s = dict(getattr(be, "last_adjoint_segments", {}) or {})
        if _s and _s.get("n") != counters.seen_adj[0]:
            counters.seen_adj[0] = _s["n"]
            counters.adj_seg[name] = _s
            _sw = dict(getattr(getattr(be, "ctx", None), "sweep_timings", {}) or {})
            counters.sweep_split[name] = {
                k: _sw.get(k, 0.0) - counters.sw_base.get(k, 0.0)
                for k in ("bcast", "kernel", "reduce")
            }
            counters.sw_base.clear()
            counters.sw_base.update(_sw)
        # The spelling pair is remembered when it exists, not read at the end. `_sweep_kernels` sets
        # it on the context that ran the adjoints, and step 8 forces a rebuild, so by `close` the
        # backend holds a fresh context that has built no derivative kernels and reports nothing:
        # read at the end, it is empty on the served np=2 gate.
        _sp = getattr(getattr(be, "ctx", None), "sweep_spellings", None)
        if _sp and len(_sp) == 2:
            seen_spellings[:] = list(_sp)
        counters.counts[name] = (
            counters.tally["forward"] - base["forward"],
            counters.tally["jac"] - base["jac"],
            counters.pcsetup() - pc0,
        )
        counters.segs[name] = (
            counters.tally["forward_s"] - base["forward_s"],
            counters.tally["form_s"] - base["form_s"],
            counters.tally["linear_s"] - base["linear_s"],
        )
        return out

    # 1. cold
    solved = solve_and_take_the_first_derivatives(_run, be, h0, st)
    # 7d. The moved-state regime: the tangent and the HVP at h3, a state the adjoint established
    #     above (`adjoint_threaded_h3`) and no derivative kernel has run at. The first call after a
    #     state move carries the retained tables' rebuild (the fill; under the retained HVP spelling
    #     the Hessian table too), which is what an inversion pays once per outer iteration and what
    #     a warm repeat at one state never shows. `hvp_moved_next` is the recurring cost at that
    #     state, on the same direction (bitwise `hv3`).
    moved = moved_state_and_inversion_support(_run, solved.at_margin, be, solved.dh, solved.h3)
    t_ms_moved = _run(
        "tangent_moved_ms",
        lambda: be.tangent(moved.support.v_ms, fields={"thickness": solved.h2}, guess=solved.seed2),
    )
    hv_ms_moved = _run(
        "hvp_moved_ms",
        lambda: cast(
            "dict[str, np.ndarray]",
            be.hvp(
                solved.at_margin.cot,
                moved.support.v_ms,
                wrt=moved.support.wrt_ms,
                fields={"thickness": solved.h2},
                guess=solved.seed2,
            ),
        )["muFriction"],
    )
    # 7f. The thermal node's tangent and HVP, off by default.
    #
    # `JAXMALI_PROBE_THERMAL=1` adds four arms and nothing else moves: they run after every arm the
    # ratchet reads, so a default run's sequence, its memo schedule and its workers' peak are the
    # bank's by construction rather than by comparison — the reason this is a flag and not an
    # addition. What they price is the delta against the arms immediately above them, which is the
    # only number the thermal twin owes: `tangent_thermal_hit` against `tangent_hit` is the three
    # thermal channels' cost over the same single tangent solve (one partitioned element traversal,
    # `dissipation_tangent`, plus the head's two cheap chains), and `hvp_thermal_hit` against
    # `hvp_hit` is the thermal exports' second derivative (one scalar's HVP on the owned elements,
    # plus the head's).
    #
    # Same state, same direction and the same cotangent set as `adjoint_thermal_hit` (step 5b), so
    # the pair is comparable to the reverse reading on the same arm.
    thermal = thermal_arms(_run, solved.at_margin, be, solved.dh, solved.h2)
    # 7g. Off by default (`JAXMALI_PROBE_SERVED_THERMAL=1`; a default run's sequence is untouched):
    #    leave h2 for h3, then the thermal adjoint returning to h2 from its start `seed2`, the
    #    (state, start) the moved-state tangent and HVP linearized at. Under `per_state` the head
    #    serves that linearization from its own store (`_serve_from_store`) and the context serves
    #    its held entry, with no install (a transient product's path at every served state), and a
    #    serve clears the install's identity, so the heating u-pullback's verdict fails on the
    #    driving rank and the command takes its payload branch (`fo_heating_u_payload`), the
    #    first-product surge's. Under `single` h2 is rebuilt and installed afresh, so the held
    #    branch.
    if os.environ.get("JAXMALI_PROBE_SERVED_THERMAL", "0") == "1":
        _run(
            "leave_h2",
            lambda: be.adjoint(
                solved.at_margin.cot, wrt=("thickness",), fields={"thickness": solved.h3}
            ),
        )
        g3ts: Any = _run(
            "adjoint_thermal_served",
            lambda: be.adjoint(
                solved.at_margin.cot,
                wrt=("thickness", "muFriction"),
                fields={"thickness": solved.h2},
                guess=solved.seed2,
                thermal_cotangents=solved.at_margin.tcots,
            ),
        )
    else:
        g3ts = {"thickness": np.zeros(1), "muFriction": np.zeros(1)}
    # 7h. With 2b's flag and after 7g's serve: a fresh state of h2's structure keys, solved and
    #    exported, the trial walk's first state's condition: the serve left the context holding h2's
    #    held grid object, the head does not rebind, the verdict fails
    hx2c = heating_at_a_fresh_state_after_the_serve(
        _run, solved.unrebound, be, solved.h2, solved.seed2
    )
    # 7b. A warm solve whose first attempt is reported failed: the head retries it under FGMRES on
    #    the same context (the KSP type travels with the served `solve` command), so both shapes
    #    must return the same root bitwise and count one rescue. Placed before step 8 so the forced
    #    rebuild stays the ledger's last row (the row's pattern-path coverage clause reads it there)
    ledger = retry_a_failed_solve_and_rebuild_the_context(
        counters.fail_next, _run, be, solved.h3, seen_spellings
    )
    close_and_unwrap_the_context(counters.orig, _run, be, rank, ledger.spellings)
    if rank == 0:
        np.savez(
            out_path,
            u1=solved.u1,
            u2=solved.u2,
            u3=solved.at_margin.u3,
            u4=ledger.u4,
            u5=ledger.u5,
            retry=np.asarray(ledger.retry, dtype=np.int64),
            heat=np.asarray(solved.at_margin.hx["heat_dissipation"]),
            flux=np.asarray(solved.at_margin.hx["basal_friction_flux"]),
            g3_thickness=np.asarray(solved.at_margin.g3["thickness"]),
            g3_mu=np.asarray(solved.at_margin.g3["muFriction"]),
            # the thermal-cotangent adjoint at the same hit: outputs compared bitwise across shapes;
            # its segment and the pullback's kernel/reduce split are timing series (the `_s` suffix
            # rule)
            g3t_thickness=np.asarray(solved.at_margin.g3t["thickness"]),
            g3t_mu=np.asarray(solved.at_margin.g3t["muFriction"]),
            # step 7g's, zeros unless `JAXMALI_PROBE_SERVED_THERMAL=1`
            g3ts_thickness=np.asarray(g3ts["thickness"]),
            g3ts_mu=np.asarray(g3ts["muFriction"]),
            # steps 2b and 7h's, zeros unless `JAXMALI_PROBE_UNREBOUND_HEATING=1`
            heat_unrebound=np.asarray(solved.hx2["heat_dissipation"]),
            flux_unrebound=np.asarray(solved.hx2["basal_friction_flux"]),
            heat_unrebound_served=np.asarray(hx2c["heat_dissipation"]),
            flux_unrebound_served=np.asarray(hx2c["basal_friction_flux"]),
            thermal_seg_s=np.array(
                [
                    solved.at_margin.thermal_seg.get(k, 0.0)
                    for k in ("output_vjp", "thermal", "linear", "sweep")
                ]
            ),
            thermal_split_s=np.array(
                [solved.at_margin.thermal_split.get(k, 0.0) for k in ("kernel", "reduce")]
            ),
            g2_thickness=np.asarray(solved.g2["thickness"]),
            t2=np.asarray(solved.at_hit.t2),
            hv2=np.asarray(solved.at_hit.hv2),
            t2w=np.asarray(solved.at_hit.t2w),
            hv2w=np.asarray(solved.at_hit.hv2w),
            # the moved-state regime's outputs: compared bitwise across shapes like `hv2`; `hv3n`
            # must equal `hv3` (a warm repeat at the state)
            t3=np.asarray(moved.t3),
            hv3=np.asarray(moved.hv3),
            hv3n=np.asarray(moved.hv3n),
            # the inversion's own support (step 7e), bitwise across shapes like the
            # rest; `hv_ms_w` must equal `hv_ms`
            t_ms=np.asarray(moved.support.t_ms),
            hv_ms=np.asarray(moved.support.hv_ms),
            hv_ms_w=np.asarray(moved.support.hv_ms_w),
            t_ms_moved=np.asarray(t_ms_moved),
            hv_ms_moved=np.asarray(hv_ms_moved),
            # step 7f's four arms' outputs, `zeros(1)` unless the flag is set: the thermal tangent's
            # four channels and the thermal HVP, which is what a served-vs-replicated row compares
            # (the element dissipation's tangent is insert-gathered and its second derivative
            # Add-reduced, and neither reduction is visible to a single-rank run)
            t_th=np.asarray(thermal.t_th),
            t_th_lay=np.asarray(thermal.t_th_lay),
            t_th_heat=np.asarray(thermal.t_th_heat),
            t_th_flux=np.asarray(thermal.t_th_flux),
            hv_th=np.asarray(thermal.hv_th),
            # step 7f's four arms, empty unless `JAXMALI_PROBE_THERMAL=1`: the thermal tangent's own
            # split and the thermal HVP's, first and warm
            thermal_tan_seg_s=np.array(
                [
                    thermal.thermal_tan_seg.get(k, 0.0)
                    for k in ("jvp", "linear", "output_jvp", "thermal")
                ]
            ),
            thermal_hvp_seg_s=np.array(
                [
                    [
                        d.get(k, 0.0)
                        for k in (
                            "stage1",
                            "tangent_solve",
                            "adjoint_solve",
                            # the head half only: the element dissipation's second order superposes
                            # onto stage2/stage3 and has no segment of its own
                            "thermal_head_second_order",
                            "stage2",
                            "adjoint_solve2",
                            "stage3",
                        )
                    ]
                    for d in (thermal.thermal_hvp_seg, thermal.thermal_hvp_seg_warm)
                ]
            ),
            newton=np.array([r["newton"] for r in ledger.log]),
            ksp=np.array([r["ksp"] for r in ledger.log]),
            f_norm_end=np.array([r["f_norm_end"] for r in ledger.log]),
            context_builds=np.array([r["context_builds"] for r in ledger.log]),
            lateral_rebinds=np.array([r.get("lateral_rebinds", 0) for r in ledger.log]),
            operator_moves=np.array([r.get("operator_moves", 0) for r in ledger.log]),
            constraint_symdiff=np.array([int(m.get("constraint_symdiff", 0)) for m in ledger.sm]),
            lateral_old=np.array([int((m.get("lateral") or (0, 0))[0]) for m in ledger.sm]),
            lateral_new=np.array([int((m.get("lateral") or (0, 0))[1]) for m in ledger.sm]),
            pattern_moved=np.array([bool(m.get("pattern", False)) for m in ledger.sm]),
            walls_keys=np.array(list(walls)),
            walls=np.array([walls[k] for k in walls]),
            # counts are deterministic and are compared across repeat runs; the
            # segment walls are not, and the gate excludes them by prefix
            count_keys=np.array(list(counters.counts)),
            counts=np.array([counters.counts[k] for k in counters.counts], dtype=np.int64),
            seg_keys=np.array(list(counters.segs)),
            seg_s=np.array([counters.segs[k] for k in counters.segs]),
            # (output vjp, transpose solve, sweep) per adjoint regime
            adj_seg_keys=np.array(list(counters.adj_seg)),
            adj_seg_s=np.array(
                [
                    [counters.adj_seg[k][p] for p in ("output_vjp", "linear", "sweep")]
                    for k in counters.adj_seg
                ]
            ),
            # inside the sweep: broadcast / kernel / add reduction
            sweep_split_keys=np.array(list(counters.sweep_split)),
            sweep_split_s=np.array(
                [
                    [counters.sweep_split[k][p] for p in ("bcast", "kernel", "reduce")]
                    for k in counters.sweep_split
                ]
            ),
            served_bcast_s=np.array([ledger.served_bcast]),
            solve_wall_s=np.array([ledger.solve_wall]),
            n_margin=np.array([int(solved.margin.size)]),
            # ---- the cost model's inputs ------------------------------
            # the theta-residual primal, per rank, warm (min of 3), seconds
            primal_walls_s=np.asarray(solved.at_margin.primal_walls, dtype=np.float64),
            # the threaded regime's segments: the head's construct phases and the context's adopt
            # buckets, per arm; and whether the premise held
            thr_keys=np.array(list(solved.thr_seg)),
            thr_cols=np.array(list(solved.thr_columns)),
            thr_seg_s=np.array([solved.thr_seg[k] for k in solved.thr_seg]),
            thr_adopted=np.array([solved.thr_adopted[k] for k in solved.thr_seg]),
            # the tangent's (jvp, linear, output_jvp) and the HVP's stage split
            tan_seg_keys=np.array(list(counters.tan_seg)),
            tan_seg_s=np.array(
                [
                    [counters.tan_seg[k][p] for p in ("jvp", "linear", "output_jvp")]
                    for k in counters.tan_seg
                ]
            ),
            hvp_seg_keys=np.array(list(counters.hvp_seg)),
            hvp_seg_names=np.array(
                ["stage1", "tangent_solve", "adjoint_solve", "stage2", "adjoint_solve2", "stage3"]
            ),
            hvp_seg_s=np.array(
                [
                    [
                        counters.hvp_seg[k][p]
                        for p in (
                            "stage1",
                            "tangent_solve",
                            "adjoint_solve",
                            "stage2",
                            "adjoint_solve2",
                            "stage3",
                        )
                    ]
                    for k in counters.hvp_seg
                ]
            ),
            # every linear solve's Krylov record per regime: total iterations and
            # pass count are deterministic (compared across shapes and repeats); the
            # achieved residual rides in the json
            adj_ksp_keys=np.array([k for k in counters.ksp_log for _ in counters.ksp_log[k]]),
            adj_ksp_transpose=np.array(
                [int(r[0]) for k in counters.ksp_log for r in counters.ksp_log[k]]
            ),
            adj_ksp_passes=np.array(
                [len(r[1]) for k in counters.ksp_log for r in counters.ksp_log[k]]
            ),
            adj_ksp_its=np.array([r[2] for k in counters.ksp_log for r in counters.ksp_log[k]]),
        )
    rec.update(
        {
            "model_steps": 0,
            # What this arm actually built: the context's own `(tangent, hvp)` spelling pair, read
            # off the object rather than off the environment and captured before `close` (above), so
            # an arm cannot be attributed to a spelling by its tag alone.
            "spellings": ledger.spellings,
            # The boot, in the repo: a cross-boot offset on arithmetically identical forward code
            # (+3.48 %, five times the ratchet's band) makes the boot part of an arm's provenance,
            # and it is written here, from the probe's own process, because that is the half a
            # commit can audit. A reader needs it with `spellings` to decide whether an arm is cold
            # for its own kernels.
            "boot": _boot_id(),
            "solves": len(ledger.log),
            "walls": {k: round(v, 3) for k, v in walls.items()},
            "counts_forward_jac_pcsetup": counters.counts,
            "seg_forward_form_linear_s": {
                k: [round(x, 3) for x in v] for k, v in counters.segs.items()
            },
            "adj_seg_out_linear_sweep_s": {
                k: [round(v[p], 3) for p in ("output_vjp", "linear", "sweep")]
                for k, v in counters.adj_seg.items()
            },
            "sweep_bcast_kernel_reduce_s": {
                k: [round(v[p], 3) for p in ("bcast", "kernel", "reduce")]
                for k, v in counters.sweep_split.items()
            },
            "served_bcast_s": ledger.served_bcast,
            "solve_wall_s": ledger.solve_wall,
            # the thermal-cotangent adjoint's segments (output vjp, the thermal pullback, transpose,
            # sweep) and the pullback's own split
            "adj_thermal_seg_s": {
                k: round(solved.at_margin.thermal_seg.get(k, 0.0), 3)
                for k in ("output_vjp", "thermal", "linear", "sweep")
            },
            "thermal_kernel_reduce_s": {
                k: round(solved.at_margin.thermal_split.get(k, 0.0), 3)
                for k in ("kernel", "reduce")
            },
            "primal_walls_s": [
                round(float(x), 4) for x in np.asarray(solved.at_margin.primal_walls)
            ],
            "threaded_seg_s": {
                k: dict(zip(solved.thr_columns, [round(x, 3) for x in v]))
                for k, v in solved.thr_seg.items()
            },
            "threaded_adopted": solved.thr_adopted,
            "tan_seg_jvp_linear_out_s": {
                k: [round(v[p], 3) for p in ("jvp", "linear", "output_jvp")]
                for k, v in counters.tan_seg.items()
            },
            "hvp_seg_s": {
                k: {p: round(x, 3) for p, x in v.items() if p != "n"}
                for k, v in counters.hvp_seg.items()
            },
            "ksp_transpose_passes_its_rel": {
                k: [[bool(r[0]), list(r[1]), r[2], r[3]] for r in v]
                for k, v in counters.ksp_log.items()
            },
            # rank 0's half of the per-state store (the np=2 row's `per_state` lane compares it with
            # the worker's own, read before its context closes)
            "lin_store": dict(getattr(be, "lin_store_reading", dict)() or {}),
        }
    )
    _write_the_record(out_path, rank, rec)


def _write_the_record(out_path: str, rank: int, rec: dict) -> None:
    """Write the rank's record beside the arrays, as ``<out_path>.rank<rank>.json``.

    Args:
        out_path: The arrays' path.
        rank: The rank.
        rec: The record.
    """
    with open(f"{out_path}.rank{rank}.json", "w") as fh:
        json.dump(rec, fh)


def _start_at_the_file_state(be: "FOBackend", role: str) -> tuple:
    """Read the file state's thickness, and start the rank's record and the arms' walls.

    Args:
        be: The FO backend the sequence drives.
        role: The rank's role: ``driver``, ``replicated`` or ``serial``.

    Returns:
        ``(h0, rec, st, walls)``.
    """
    st = be.static
    h0 = np.asarray(st.h_file, dtype=np.float64)
    rec: dict = {"role": role, "size_note": "see json"}
    walls: dict = {}
    return h0, rec, st, walls


def _install_the_counters_and_timers() -> types.SimpleNamespace:
    """Count and time the context's solves, Jacobians and linear solves, and arm an injection.

    The context's ``solve``, ``form_jacobian`` and ``linear_solve`` are wrapped: each call adds its
    wall to a tally and, for a forward or a Jacobian, its count; a linear solve's Krylov record is
    kept; and an armed injection reports the next forward attempt failed.

    Returns:
        The injection's flag, the current arm's Krylov records, the unwrapped methods, the PCSetUp
        count's reader, the last adjoint, HVP and tangent call indices, the sweep timings' base, the
        tally, and by arm the adjoint segments, counts, HVP segments, Krylov records, segments,
        sweep splits and tangent segments, by name.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    counts: dict = {}
    segs: dict = {}
    _tally = {"forward": 0, "jac": 0, "form_s": 0.0, "linear_s": 0.0, "forward_s": 0.0}
    #: One forward attempt reported failed (its result's `converged` cleared, nothing else touched),
    #: armed by step 7b below, so the head's real FGMRES retry runs through the served world's
    #: `solve` command on every rank
    _fail_next = [False]
    _orig = (FOSolveContext.solve, FOSolveContext.form_jacobian, FOSolveContext.linear_solve)
    #: Every linear solve's Krylov record, per regime: (transpose, passes, total iterations,
    #: achieved true residual), so a transpose wall has a count behind it.
    ksp_log: dict = {}
    _ksp_seen: list = []

    def _wrap(key: str | None, tkey: str, fn: Callable[..., object]) -> Callable[..., object]:
        def inner(self: FOSolveContext, *a: object, **k: object) -> object:
            t0 = time.perf_counter()
            try:
                out: Any = fn(self, *a, **k)
                if key == "forward" and _fail_next[0]:
                    _fail_next[0] = False
                    out = out._replace(converged=False)  # the failed-attempt injection (step 7b)
                if tkey == "linear_s":
                    _ksp_seen.append(
                        (
                            bool(k.get("transpose", False)),
                            tuple(
                                int(p)
                                for p in cast("tuple[int, ...]", self.last_transpose_ksp_passes)
                            ),
                            int(self.last_transpose_ksp),
                            float(out[1]),
                        )
                    )
                return out
            finally:
                _tally[tkey] += time.perf_counter() - t0
                if key:
                    _tally[key] += 1

        return inner

    cast("Any", FOSolveContext).solve = _wrap("forward", "forward_s", _orig[0])
    cast("Any", FOSolveContext).form_jacobian = _wrap("jac", "form_s", _orig[1])
    cast("Any", FOSolveContext).linear_solve = _wrap(None, "linear_s", _orig[2])

    # The PCSetUp column needs `Log.begin()`: `PETSc.Log` counts nothing until it is called, and
    # without it every forward solve reads `(1, 16, 0)`, sixteen Jacobian assemblies and zero
    # preconditioner setups, which no Newton solve can do. It is called in `main()` on every rank
    # (see the note there), and the forward's own count is asserted nonzero by the ratchet row, so
    # the column cannot go silent.

    def _pcsetup() -> int:
        try:
            from petsc4py import PETSc

            return int(PETSc.Log.Event("PCSetUp").getPerfInfo().get("count", 0))
        except Exception:  # logging unavailable is not a failure
            return 0

    #: Where an adjoint's wall goes. `FOBackend.last_adjoint_segments` partitions the method's own
    #: wall into (output vjp, transpose solve, sweep) and this records it per regime, so the ratio
    #: published here names what its numerator spent as well as how long it took: with
    #: `linear_solve`'s tick alone, `linear_s / wall` is the only handle and everything else a
    #: remainder.
    adj_seg: dict = {}
    #: (broadcast, kernel, reduce) inside the sweep itself, per regime — the split that says whether
    #: the residual after partitioning is the un-partitioned theta->fields map, the transport or the
    #: add reduction
    sweep_split: dict = {}
    _sw_base: dict = {}
    _seen_adj = [None]
    #: the tangent's (jvp, linear, output jvp) and the HVP's stage split
    tan_seg: dict = {}
    hvp_seg: dict = {}
    _seen_tan = [None]
    _seen_hvp = [None]
    return types.SimpleNamespace(
        fail_next=_fail_next,
        ksp_seen=_ksp_seen,
        orig=_orig,
        pcsetup=_pcsetup,
        seen_adj=_seen_adj,
        seen_hvp=_seen_hvp,
        seen_tan=_seen_tan,
        sw_base=_sw_base,
        tally=_tally,
        adj_seg=adj_seg,
        counts=counts,
        hvp_seg=hvp_seg,
        ksp_log=ksp_log,
        segs=segs,
        sweep_split=sweep_split,
        tan_seg=tan_seg,
    )


def _inflow_direction(case: str, rings: int = 8) -> np.ndarray:
    """A non-negative direction in ``muFriction`` concentrated on the cells near the inflow edge.

    The inflow edge is the cells with a non-zero Dirichlet velocity; the direction is
    ``1 - ring / (rings + 1)`` on the cells within ``rings`` of it, and zero beyond.

    Args:
        case: The case directory, whose ``landice_grid.nc`` holds the Dirichlet velocity.
        rings: The rings the direction reaches.

    Returns:
        The direction on the cells.
    """
    from netCDF4 import Dataset

    with Dataset(os.path.join(case, "landice_grid.nc")) as g:
        g.set_auto_mask(False)
        on = np.asarray(g["dirichletVelocityMask"][0]) > 0
        u = np.hypot(np.asarray(g["uReconstructX"][0]), np.asarray(g["uReconstructY"][0]))
        nbr = np.asarray(g["cellsOnCell"][:]) - 1
        noc = np.asarray(g["nEdgesOnCell"][:])
    seeds = ((u > 0) & on).any(axis=-1) if on.ndim > 1 else ((u > 0) & on)
    ring = np.full(seeds.size, -1)
    ring[seeds] = 0
    front = np.flatnonzero(seeds)
    for k in range(1, rings + 1):
        nxt = sorted({int(j) for c in front for j in nbr[c, : noc[c]] if j >= 0 and ring[j] < 0})
        ring[nxt] = k
        front = np.asarray(nxt, dtype=int)
    return np.where(ring >= 0, 1.0 - ring / (rings + 1.0), 0.0)


def _thermal_fd(be: "FOBackend", out_path: str, rank: int, role: str) -> None:
    """Hold the thermal adjoint's heating part against central FD near the inflow edge.

    Run in place of `_sequence` under ``JAXMALI_PROBE_THERMAL_FD=1``.
    ``J(mu) = sum(heat_bar * heat_dissipation(mu))`` with ``heat_bar`` a fixed random cotangent (the
    other two thermal cotangents and the ``u_edge`` seed zero), and ``mu -> mu (1 + eps s)`` along
    `_inflow_direction`; the adjoint is `FOBackend.adjoint(..., thermal_cotangents=...)` at the
    case's state, whose served worker runs the heating u-pullback on the held branch. Every solve is
    a fresh state (``single``), a diagonal one in ``mu`` (no mask moves). Rank 0 writes the gate's
    values to ``out_path``, and every rank writes its role and the relative error beside it.

    Args:
        be: The FO backend.
        out_path: The ``.npz`` the gate's values are written to.
        rank: The rank.
        role: The rank's role.
    """
    fd_rig = _thermal_fd_rig(be)
    g = cast(
        "dict[str, np.ndarray]",
        be.adjoint(
            np.zeros(int(be.n_file_edges)),
            wrt=("muFriction",),
            fields={"thickness": fd_rig.h0, "muFriction": fd_rig.mu0},
            thermal_cotangents=(
                np.zeros((fd_rig.n_lay, int(be.n_file_edges))),
                fd_rig.heat_bar,
                np.zeros(fd_rig.h0.size),
            ),
        ),
    )
    jp = fd_rig.j_at(fd_rig.mu0 * (1.0 + fd_rig.eps * fd_rig.s))
    jm = fd_rig.j_at(fd_rig.mu0 * (1.0 - fd_rig.eps * fd_rig.s))
    gmu = np.asarray(g["muFriction"], dtype=np.float64)
    dd = float(gmu @ (fd_rig.mu0 * fd_rig.s))
    fd = (jp - jm) / (2.0 * fd_rig.eps)
    rel = abs(dd - fd) / max(abs(fd), 1e-300)
    if rank == 0:
        np.savez(
            out_path,
            theta_bar_mu=gmu,
            direction=fd_rig.s,
            objectives=np.array([fd_rig.j0, jp, jm]),
            eps=np.array([fd_rig.eps]),
            directional=np.array([dd]),
            fd=np.array([fd]),
            rel=np.array([rel]),
        )
        print(
            f"THERMAL FD [{sys.argv[1]}]: J {fd_rig.j0:.12e}  J+ {jp:.12e}  J- {jm:.12e}  eps "
            f"{fd_rig.eps:g}\n"
            f"  theta_bar . (mu s) {dd:.12e}  central FD {fd:.12e}  rel {rel:.3e}  "
            f"({int((fd_rig.s > 0).sum())} cells in the direction, "
            f"{time.perf_counter() - fd_rig.t0:.1f} s)",
            flush=True,
        )
    be.close()
    with open(f"{out_path}.rank{rank}.json", "w") as fh:
        json.dump({"role": role, "boot": _boot_id(), "rel": rel}, fh)


def _thermal_fd_rig(be: "FOBackend") -> types.SimpleNamespace:
    """Set up the FD gate: the state, direction, cotangent and objective, read at the start.

    Args:
        be: The FO backend the sequence drives.

    Returns:
        ``eps``, ``h0``, ``heat_bar``, ``j0``, ``j_at``, ``mu0``, ``n_lay``, ``s``, ``t0``, by name.
    """
    st = be.static
    h0 = np.asarray(st.h_file, dtype=np.float64)
    mu0 = np.asarray(st.mu_file, dtype=np.float64)
    n_lay = int(np.asarray(st.ltf).size)
    eps = float(os.environ.get("JAXMALI_PROBE_FD_EPS", "1e-3"))
    s = _inflow_direction(sys.argv[1])
    rng = np.random.default_rng(20261102)
    heat_bar = rng.standard_normal((h0.size, n_lay))

    def j_at(mu: np.ndarray) -> float:
        fields = {"thickness": h0, "muFriction": mu}
        be.solve(fields, seed=None)
        heat = np.asarray(
            cast("dict[str, np.ndarray]", be.heating(fields))["heat_dissipation"]
        )  # (n_layers, n_cells)
        return float(np.sum(heat_bar * heat.T))

    t0 = time.perf_counter()
    # mu0 first, and its adjoint before any other state: the cold solve builds the context at
    # mu0's grid, so the heating u-pullback's verdict holds and the worker runs the held branch
    # (the gate's). A state the context was not built or rebound at fails the verdict — the
    # trial walk's mechanism — and its u-pullback takes the payload branch, which ships the
    # Dirichlet values from rank 0 under either value (measured: the first order, forwards first,
    # read `dissipation_u_vjp_unheld` 1 and identical lanes). The FD forwards follow.
    j0 = j_at(mu0)
    return types.SimpleNamespace(
        eps=eps, h0=h0, heat_bar=heat_bar, j0=j0, j_at=j_at, mu0=mu0, n_lay=n_lay, s=s, t0=t0
    )


def main() -> int:
    """Run the probe's sequence, or the thermal FD gate, in the served or the replicated shape.

    The arguments are read from ``sys.argv``: the bundle or case directory, the output path, and
    ``--replicated``. Above one rank, rank 0 drives and every other rank serves with a tripwire
    armed on `fo_grid_at_state`, unless ``--replicated`` runs the sequence on every rank.

    Returns:
        0, or 1 on a served worker whose loop ended with no exit reason.
    """
    bundle, out_path = sys.argv[1], sys.argv[2]
    # the thermal FD gate runs its own sequence in the same world
    seq = _thermal_fd if os.environ.get("JAXMALI_PROBE_THERMAL_FD", "0") == "1" else _sequence
    replicated = "--replicated" in sys.argv
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from jaxmali.reference import pin_mali_modes
    from jaxmali.runtime import configure_compilation_cache
    from jaxmali.runtime.petsc import communicator, ensure_initialized, rank0_drives

    configure_compilation_cache()
    ensure_initialized()
    rank, size = communicator().getRank(), communicator().getSize()
    # PETSc logging, on every rank, before the ranks part. ``PetscLogDefaultBegin`` creates its
    # handler on ``PETSC_COMM_WORLD``, whose first ``PetscCommDuplicate`` is an ``MPI_Comm_dup``:
    # collective. Called on rank 0 alone (inside `_sequence`), the served np=2 gate deadlocks, as
    # its docstring says a missed mirror does, with the worker asleep in the wake loop and no
    # command to answer. Every rank calls it here, together, before anyone drives or serves.
    try:
        from petsc4py import PETSc as _PETSc

        _PETSc.Log.begin()
    except Exception:  # logging unavailable is not a failure
        pass

    def _backend() -> "FOBackend":
        from jaxmali.solver.factory import (
            capacity_for_case,
            derivative_pc_for_case,
            linearization_held_for_case,
            linearization_retention_for_case,
            linearization_scope_for_case,
        )
        from jaxmali.solver.fo.head import FOBackend

        # the derivative PC through the one resolver: an arm's launcher that sets the declared
        # override `JAXMALI_FO_DERIVATIVE_PC` still reaches this rig, and the per-state store's
        # spelling the same way (the np=2 row's `per_state` lane sets
        # `JAXMALI_FO_LINEARIZATION_RETENTION`)
        _dpc = derivative_pc_for_case(bundle)
        _lin = linearization_retention_for_case(bundle)
        # ...and its held set and scope (the row's lanes set `JAXMALI_FO_LIN_HELD` /
        # `JAXMALI_FO_LIN_SCOPE`), the backend's arguments through the same resolver shape
        _args: _FOBackendOptions = dict(
            linearization_retention=_lin,
            linearization_held=linearization_held_for_case(bundle),
            linearization_scope=linearization_scope_for_case(bundle),
            capacity=capacity_for_case(bundle),  # the static's, the fifth argument
        )
        # the factory's probe instrument (`JAXMALI_FO_NORM_F_TOL`, solver/factory.py), read the same
        # way: unset, the deck's own Newton tolerance (the inflow-edge FD gate sets 1e-9)
        if os.environ.get("JAXMALI_FO_NORM_F_TOL"):
            _args["norm_f_scaled_tol"] = float(os.environ["JAXMALI_FO_NORM_F_TOL"])
        if os.path.exists(os.path.join(bundle, "namelist.jaxmali")):
            # a case: built as `solver/factory.py` builds it
            from jaxmali.core.config import fo_modes_from_template, fo_petsc_options_from_template
            from jaxmali.solver.factory import PRODUCTION_MONITORS
            from jaxmali.solver.fo.assembly import apply_fo_modes

            be = FOBackend(
                bundle,
                petsc_options={**PRODUCTION_MONITORS, **fo_petsc_options_from_template(bundle)},
                derivative_pc=_dpc,
                **_args,
            )
            be.static = apply_fo_modes(be.static, fo_modes_from_template(bundle))
            return be
        be = FOBackend(bundle, derivative_pc=_dpc, **_args)
        be.static = pin_mali_modes(be.static)  # MALI's own modes, explicit (the rig's clause 2)
        return be

    if replicated or size == 1:
        seq(_backend(), out_path, rank, "replicated" if size > 1 else "serial")
        return 0

    def worker() -> int:
        import jaxmali.solver.fo.assembly as _asm
        from jaxmali.solver.fo.solve import serve_fo_workers

        def _tripwire(*a: object, **k: object) -> NoReturn:
            raise AssertionError(
                f"rank {rank}: a served WORKER built the full-domain FEM grid — the "
                "served shape must never reach fo_grid_at_state off rank 0"
            )

        _asm.fo_grid_at_state = _tripwire
        led = serve_fo_workers(role_file=f"{out_path}.rank{rank}.json")
        return 0 if led["exit_reason"] else 1

    return int(
        cast("Any", rank0_drives(worker, lambda: (seq(_backend(), out_path, 0, "driver"), 0)[1]))
        or 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
