"""The served world is bitwise the replicated one.

rank-0-drives for the FO backend, gated at np=2 against the replicated shape.

Why this row exists. Replicated under `mpiexec -n P`, the whole program runs on every rank and its
memory is replicated with it. The served shape keeps the prognostic loop on rank 0 and sends the
workers the arrays each collective needs (`runtime/petsc.py`'s transport; `solve.py`'s command
vocabulary). The claim is bitwise, by the argument that a worker's kernels see byte-identical
operands — and an argument is not a measurement, so the same scripted sequence runs in both shapes
as separate process sets under the pinned mpiexec (the external element) and every output is
compared with ``array_equal``.

Coverage, asserted. The sequence (`tests/harness/fo_served_probe.py`) drives every
collective-entering method the served protocol mirrors — build, rebind, install, solve, adopt,
residual_norm, dissipation, linear_solve (both directions), close — and the worker's ledger proves
it did: the row asserts the counts are non-zero for each. A missed mirror is a deadlock rather than
a wrong number, so the subprocess timeout is this row's firing mode for that class.

The instrument distinguishes the shapes: the replicated arm's rank 1 writes ``role: replicated``,
the served arm's ``role: worker`` with ``model_steps: 0``, and a served worker that reaches the
full-domain grid build trips an assertion armed in the probe (`fo_grid_at_state` patched to raise on
workers).

The performance addendum's three failure modes, each checked here at np=2 (and at np=16 on a compute
box): the state scatter is ticked (``served_bcast`` in the solve ledger — asserted small against the
solve wall); the workers do not spin (`runtime/petsc.py`: test-and-sleep, measured); the adjoint
path is in the sequence (memo hit and memo miss) and compared bitwise, not just the forward.
"""

import json
import os
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

pytestmark = [pytest.mark.petsc]
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROBE = os.path.join(_REPO, "tests", "harness", "fo_served_probe.py")
_BUNDLE = "assemblytruth_humboldt3km"
#: The outputs compared bitwise across the two shapes: the declared list. It includes the thermal
#: adjoint's `g3t_*`: under `fo_heating_u_dirichlet = dropped` a served worker's heating u-pullback
#: prescribes zero velocity at the fixture's non-zero Dirichlet nodes (rel 8.7e-13 here), and with
#: the installed values the two shapes are bitwise
_BITWISE_KEYS = (
    "u1",
    "u2",
    "u3",
    "u4",
    # The warm solve whose first attempt is reported failed, retried under FGMRES — the KSP type
    # travels with the served `solve` command to every rank
    "u5",
    "heat",
    "flux",
    "g3_thickness",
    "g3_mu",
    "g3t_thickness",
    "g3t_mu",
    "g2_thickness",
    "t2",
    "hv2",
    "t2w",
    "hv2w",
    # the moved-state regime: the first tangent/HVP at a state no derivative kernel has run at,
    # bitwise across shapes like the rest
    "t3",
    "hv3",
    "hv3n",
    # the inversion's own support (step 7e)
    "t_ms",
    "hv_ms",
    "hv_ms_w",
    "t_ms_moved",
    "hv_ms_moved",
)
_COUNT_KEYS = ("newton", "ksp", "context_builds", "lateral_rebinds", "operator_moves")


def _mpiexec() -> str:
    path = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(path):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    return path


def _run(
    root: str,
    out: str,
    *flags: str,
    n: int = 2,
    census: "str | None" = None,
    extra_env: "dict | None" = None,
) -> None:
    cmd = ([_mpiexec(), "-n", str(n)] if n > 1 else []) + [
        sys.executable,
        _PROBE,
        root,
        out,
        *flags,
    ]
    env = dict(os.environ)
    env.setdefault("JAXMALI_ARTIFACTS_DIR", os.path.dirname(out))
    if census is not None:
        env["JAXMALI_FO_CENSUS"] = census
    env.update(extra_env or {})
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env)
    assert proc.returncode == 0, (
        f"probe {' '.join(flags) or 'served'} at np={n} failed (rc {proc.returncode}):\n"
        f"{proc.stdout[-3000:]}\n{proc.stderr[-4000:]}"
    )


def test_the_served_world_is_BITWISE_the_replicated_one_at_np2(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check the served world is bitwise the replicated one at np=2.

    The probe runs served, replicated, serial and served warm; every declared output is compared
    with ``array_equal`` and the worker's ledger proves the sequence reached each mirrored
    collective.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    runs = _run_the_four_arms(suite_bundle, tmp_path)
    # What a repeat may move is a rule, not a list: a wall clock is the one thing a repeat is
    # guaranteed to move, and a list of timing series goes red (*"the served arm is not
    # repeatable"*) on each new series the probe gains. The convention the probe already follows is
    # the suffix: a seconds series ends in `_s`. So the rule is the suffix plus `walls`, and the
    # next timing series is excluded by being named correctly rather than by editing this row.
    _assert_the_shapes_agree_bar_timing(runs)

    # ---- the instrument distinguishes the shapes ------------------------------
    w1 = _assert_the_roles_and_the_ledger(runs)
    # ---- what a released worker no longer holds, asserted from the census walk rather than stated:
    # no full-mesh grid, no economy pattern or permutation, no full-frame indptr/indices on the
    # context, and no element array anywhere at the mesh's element count — the local cover is the
    # only element-indexed shape left.
    _assert_the_worker_holds_its_partition_alone(runs, w1)

    # ---- bitwise, every output the sequence produced ---------------------------
    # the gradients are in this list: with the sweep partitioned both shapes compute it on the same
    # owned sets in the same rank order, so served-vs-replicated stays exact. It is not the
    # measurement of the partition — that is
    # `test_fo_adjoint.py::test_the_parameter_sweep_partitions_and_the_reduction_is_ADD`, which
    # holds lambda fixed and bands the partition against an in-row control. Here lambda itself moves
    # with the rank count (GAMG is built from the partition), so a np=2-vs-np=1 gradient comparison
    # would be measuring the preconditioner rather than the sweep. `hv2` is the HVP: three served
    # solves and three partitioned residual stages, compared bitwise across the two shapes like the
    # gradient.
    _assert_the_outputs_and_counts_are_bitwise(runs)

    # ---- the np=1 anchor: the rank axis moves the answer at ~1e-11 relative (GAMG is built from
    # the partition), so the band is the np4 gate's
    _assert_the_scatter_is_ticked_and_small(runs)

    # ---- the `per_state` lane -----------------------------------------------------
    # The per-state linearization store adds a served command (`serve_lin`), a collective insert at
    # every fill (a Mat duplicate, a coarse `PtAP` copy, a KSP/PC per state) and an eviction count
    # that rides the fill-bearing commands' meta — the served-world deadlock class has three known
    # instances and this is where a fourth would show, as a timeout. The same sequence runs served
    # and replicated under the declared override, every output compared bitwise, and the worker's
    # own ledger proves its store inserted in lockstep with rank 0's.
    p, ps_env = _assert_the_per_state_lane_is_bitwise(runs, tmp_path)

    # ---- the held-set and scope lanes --------------------------------------------------
    # One lane per non-default value of `fo_linearization_held`, and one for
    # `fo_linearization_scope = control`: the serve under a partial held set rebuilds what is not
    # held with the miss path's own collectives (the head's `install`, a fill of the context's
    # `mat`, a PtAP, a KSP/PC) and the scope drops entries at a `lin_drop` command — every one a new
    # place for the served-world deadlock class to show (a timeout here). Each lane runs served and
    # replicated under its declaration, every output bitwise, and both ranks' stores in lockstep:
    # the same held set, the same inserts / hits / evictions.
    _assert_each_held_and_scope_lane_is_bitwise(p, ps_env, runs, tmp_path)


def _assert_each_held_and_scope_lane_is_bitwise(
    p: dict, ps_env: dict, runs: types.SimpleNamespace, tmp_path: Path
) -> None:
    """Assert each held and scope lane is bitwise across the shapes.

    Args:
        p: The served per-state arm's outputs.
        ps_env: The per-state lane's environment.
        runs: What :func:`_run_the_four_arms` hands on.
        tmp_path: A temporary directory.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo.solve import HELD_COVER_ROWS

    lanes = [("held", v) for v in FO_SPELLINGS["fo_linearization_held"]["values"][1:]]
    lanes += [("scope", v) for v in FO_SPELLINGS["fo_linearization_scope"]["values"][1:]]
    for kind, value in lanes:
        env_l = dict(ps_env)
        env_l["JAXMALI_FO_LIN_HELD" if kind == "held" else "JAXMALI_FO_LIN_SCOPE"] = value
        srv_l, rep_l = (str(tmp_path / f"{k}_{kind}_{value}.npz") for k in ("served", "rep"))
        _run(runs.root, srv_l, extra_env=env_l)
        _run(runs.root, rep_l, "--replicated", extra_env=env_l)
        pl, ql = np.load(srv_l), np.load(rep_l)
        for k in _BITWISE_KEYS + _COUNT_KEYS:
            assert np.array_equal(pl[k], ql[k]), (
                f"{k}: {kind}={value} — served differs from replicated at np=2 (max |d| "
                f"{np.max(np.abs(pl[k] - ql[k])):.3e})"
            )
        w1l = json.load(open(srv_l + ".rank1.json"))
        d0l = json.load(open(srv_l + ".rank0.json"))
        sw, sd = w1l.get("lin_store") or {}, d0l.get("lin_store") or {}
        print(f"{kind}={value} lane: worker store {sw}; driver store {sd}")
        assert w1l["role"] == "worker", w1l
        assert (
            sw.get("lin_store_held")
            == sd.get("lin_store_held")
            == (value if kind == "held" else "all")
        ), (sw, sd)
        assert (
            sw.get("lin_store_scope")
            == sd.get("lin_store_scope")
            == (value if kind == "scope" else "all")
        ), (sw, sd)
        assert sw.get("lin_store_inserts", 0) > 0, "the worker's store never inserted"
        # the counts, cumulative over the sequence's two contexts (the driver's post-close
        # reading carries the totals and the backend's arguments, not a live entry count)
        for k in ("lin_store_inserts", "lin_store_evictions", "lin_store_hits"):
            assert sw.get(k) == sd.get(k), (kind, value, k, sw, sd)
        assert w1l.get("lin_serves", 0) == sw.get("lin_store_hits", 0), (w1l, sw)
        if kind == "held" and value in HELD_COVER_ROWS:
            # The cover is sufficient, and the lane ran on it. Coverage, asserted off the worker's
            # own ledger: every one of its inserts held cover rows, and its cover is a strict part
            # of the mesh — so every array a serve rebuilt on the worker was NaN outside that cover,
            # and the served arm's outputs above are bitwise the replicated arm's (every rank whole,
            # no cover anywhere). A kernel reading outside the cover would have put a NaN in one of
            # them (the gated row's negative control shows a missing row is loud). Rank 0 holds
            # whole arrays.
            assert (
                sw.get("lin_store_cover_inserts") == cast("int", sw.get("lin_store_inserts")) > 0
            ), sw
            assert 0 < sw.get("lin_store_cover_rows", 0) < sw.get("lin_store_nodes", 0), sw
            assert sd.get("lin_store_cover_inserts", 0) == 0, sd
            print(
                f"held={value} lane: the worker's cover {sw['lin_store_cover_rows']} of "
                f"{sw['lin_store_nodes']} nodes, {sw['lin_store_cover_inserts']} cover inserts"
            )
        if kind == "scope":
            # Reported, not asserted: how many entries the probe's sequence gives a scope to drop is
            # the sequence's (its derivative calls sit at few controls — the scope is keyed on the
            # control, so its thickness moves are one control's states); the drop itself is gated at
            # np=1 (the gated row's three-control lane, the held sets' and the rejected-step row's
            # arms), and what this lane claims is the lockstep above — both ranks' drops counted
            # alike — and the bits
            print(f"scope={value} lane: {sw.get('lin_store_evictions', 0)} drop(s) at np=2")
        moved_l = [k for k in _BITWISE_KEYS + _COUNT_KEYS if not np.array_equal(p[k], pl[k])]
        print(f"{kind}={value} lane against the `all` per_state lane (served): {moved_l}")


def _assert_the_per_state_lane_is_bitwise(runs: types.SimpleNamespace, tmp_path: Path) -> tuple:
    """Assert the per-state retention lane is bitwise across the shapes.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.
        tmp_path: A temporary directory.

    Returns:
        ``(p, ps_env)``.
    """
    ps_env = {"JAXMALI_FO_LINEARIZATION_RETENTION": "per_state"}
    srv_ps, rep_ps = (str(tmp_path / f"{k}.npz") for k in ("served_ps", "replicated_ps"))
    _run(runs.root, srv_ps, extra_env=ps_env)
    _run(runs.root, rep_ps, "--replicated", extra_env=ps_env)
    p, q = np.load(srv_ps), np.load(rep_ps)
    for k in _BITWISE_KEYS + _COUNT_KEYS:
        assert np.array_equal(p[k], q[k]), (
            f"{k}: per_state — served differs from replicated at np=2 (max |d| "
            f"{np.max(np.abs(p[k] - q[k])):.3e})"
        )
    w1p = json.load(open(srv_ps + ".rank1.json"))
    d0p = json.load(open(srv_ps + ".rank0.json"))
    assert w1p["role"] == "worker", w1p
    # the counters are cumulative over the sequence's two contexts (the forced rebuild)
    store_w, store_d = w1p.get("lin_store") or {}, d0p.get("lin_store") or {}
    print(f"per_state lane: worker store {store_w}; driver store {store_d}")
    assert store_w.get("lin_store_inserts", 0) > 0, "the worker's store never inserted"
    for k in ("lin_store_inserts", "lin_store_evictions", "lin_store_hits"):
        assert store_w.get(k) == store_d.get(k), (k, store_w, store_d)
    assert w1p.get("lin_serves", 0) == store_w.get("lin_store_hits", 0), (w1p, store_w)
    # the single-slot lane's outputs against the per-state lane's — reported: at np>1 a linear solve
    # is a function of its history, so bitwise is not claimed
    moved = [k for k in _BITWISE_KEYS + _COUNT_KEYS if not np.array_equal(runs.a[k], p[k])]
    print(f"per_state lane against single (served): {len(moved)} output(s) differ: {moved}")
    return p, ps_env


def _assert_the_scatter_is_ticked_and_small(runs: types.SimpleNamespace) -> None:
    """Assert the state scatter is ticked and small against the solve wall.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.
    """
    for k in ("u1", "u2", "u3"):
        rel = np.max(np.abs(runs.a[k] - runs.c[k])) / max(np.max(np.abs(runs.c[k])), 1e-300)
        assert rel < 1e-6, (k, rel)

    # ---- the state scatter is ticked, and it is small --------------------------
    bcast, wall = float(runs.a["served_bcast_s"][0]), float(runs.a["solve_wall_s"][0])
    assert bcast > 0.0, "served_bcast was never ticked — the scatter is unmeasured"
    n_solves = len(runs.a["newton"])
    print(
        f"\nserved_bcast {bcast * 1e3:.1f} ms over {n_solves} solves; SNES wall {wall:.2f} s; "
        f"scatter share {100 * bcast / max(wall, 1e-9):.2f} %"
    )
    walls_s = dict(zip(runs.a2["walls_keys"].tolist(), runs.a2["walls"].tolist()))
    walls_r = dict(zip(runs.b["walls_keys"].tolist(), runs.b["walls"].tolist()))
    print(
        "phase walls served(warm) / replicated(warm) (s): "
        + "  ".join(f"{k} {walls_s[k]:.2f}/{walls_r[k]:.2f}" for k in walls_s)
    )
    assert bcast < 0.05 * max(wall, 1e-9), (
        f"the state scatter is {100 * bcast / wall:.1f} % of the SNES wall at np=2 — "
        "the addendum's first failure mode"
    )


def _assert_the_outputs_and_counts_are_bitwise(runs: types.SimpleNamespace) -> None:
    """Assert the declared outputs and counts are bitwise across the shapes.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.
    """
    keys = _BITWISE_KEYS
    for k in keys:
        assert np.array_equal(runs.a[k], runs.b[k]), (
            f"{k}: served differs from replicated at np=2 (max |d| "
            f"{np.max(np.abs(runs.a[k] - runs.b[k])):.3e}) — the served shape must be BITWISE"
        )
    for k in ("newton", "ksp", "context_builds", "lateral_rebinds", "operator_moves"):
        assert np.array_equal(runs.a[k], runs.b[k]), (k, runs.a[k], runs.b[k])
    # One retry, one rescue, no cold fallback, in both shapes (step 7b of the probe)
    assert runs.a["retry"].tolist() == runs.b["retry"].tolist() == [1, 1, 0], (
        runs.a["retry"].tolist(),
        runs.b["retry"].tolist(),
    )
    # A warm repeat is the first call to the bit: the compiled kernel serves every call at its
    # structure, and the same (u*, du, lam, dlam) go in
    assert np.array_equal(runs.a["t2"], runs.a["t2w"]) and np.array_equal(
        runs.a["hv2"], runs.a["hv2w"]
    ), (
        "the warm tangent/HVP differ from their first call — the kernel is not serving "
        "one executable per structure, or a solve moved between the two"
    )
    assert np.array_equal(runs.a["hv3"], runs.a["hv3n"]), (
        "the HVP repeated at the moved state differs from its first call there"
    )
    assert np.array_equal(runs.a["hv_ms"], runs.a["hv_ms_w"]), (
        "the HVP on the inversion's support differs from its warm repeat"
    )
    # The transpose's Krylov record is deterministic too: FGMRES on the same (J, PC) from a zero
    # start takes the same iterations in both shapes, and the pass count says the single run
    # converged the true residual (1 pass).
    for k in ("adj_ksp_keys", "adj_ksp_transpose", "adj_ksp_passes", "adj_ksp_its"):
        assert np.array_equal(runs.a[k], runs.b[k]), (k, runs.a[k].tolist(), runs.b[k].tolist())
    passes = dict(zip([str(k) for k in runs.a["adj_ksp_keys"]], runs.a["adj_ksp_passes"].tolist()))
    print(
        "  transpose/tangent KSP: "
        + "  ".join(
            f"{str(k)}:{int(t)}/{int(p)}p/{int(i)}it"
            for k, t, p, i in zip(
                runs.a["adj_ksp_keys"],
                runs.a["adj_ksp_transpose"],
                runs.a["adj_ksp_passes"],
                runs.a["adj_ksp_its"],
            )
        )
    )
    assert passes, "no linear solve was recorded — the Krylov instrument is blind"
    assert max(runs.a["adj_ksp_passes"].tolist()) <= 2, (
        f"a linear solve needed {max(runs.a['adj_ksp_passes'].tolist())} refinement passes: "
        f"FGMRES on "
        "the true residual is expected to converge in ONE, and the safety net is not "
        "supposed to be the method"
    )
    # ---- coverage, asserted: the sequence moved structure -------------------------
    # A fixture whose front never moves would take none of the rebind / operator / lateral branches
    # and this row would pass green having tested nothing it exists for. The probe's own structure
    # ledger says what moved.
    assert int(runs.a["n_margin"][0]) > 0, "the margin move found no dynamic-margin cell to zero"
    assert int(runs.a["constraint_symdiff"].max()) > 0, (
        f"the constraint set never moved ({runs.a['constraint_symdiff'].tolist()}) — the operator "
        "path was not exercised"
    )
    assert bool((runs.a["lateral_old"] != runs.a["lateral_new"]).any()), (
        f"the lateral set never changed size ({runs.a['lateral_old'].tolist()} -> "
        f"{runs.a['lateral_new'].tolist()}) — the rebind path was not exercised"
    )
    assert int(runs.a["operator_moves"][-1]) >= 1, runs.a["operator_moves"].tolist()
    # the pattern path, reached only by the forced rebuild (no production trajectory moves the
    # pattern): stated and driven rather than left absent
    assert bool(runs.a["pattern_moved"][-1]) and int(runs.a["context_builds"][-1]) == 2, (
        runs.a["pattern_moved"].tolist(),
        runs.a["context_builds"].tolist(),
    )


def _assert_the_worker_holds_its_partition_alone(runs: types.SimpleNamespace, w1: dict) -> None:
    """Assert the worker releases the full grid and keeps only its partition.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.
        w1: The worker's rank-1 ledger.
    """
    cen = json.load(open(os.path.join(runs.census_dir, "rank1.json")))
    retained = cen["retained"]
    paths = [r["path"] for r in retained]
    assert w1["full_grid_released"] >= 1, w1
    assert not [p for p in paths if p.startswith("last_ctx.grid")], paths
    assert not [
        p for p in paths if p.startswith("economy.pattern") or p.startswith("economy.perm")
    ], [p for p in paths if p.startswith("economy.")]
    assert not [r for r in retained if r["path"].startswith("last_ctx.jac[") and r["mb"] > 0.5], [
        r for r in retained if r["path"].startswith("last_ctx.jac")
    ]
    local_conn = [r for r in retained if r["path"].endswith("local_grid.conn")]
    assert local_conn, paths
    n_local = local_conn[0]["shape"][0]
    element_arrays = [r for r in retained if len(r["shape"]) == 2 and r["shape"][1] == 6]
    assert all(r["shape"][0] == n_local for r in element_arrays), element_arrays
    # The compact worker: its node arrays carry its cover's rows alone, so no array it retains has
    # the mesh's node or dof length (at np = 2) — and the cover is a strict part of the mesh, or the
    # assertion is vacuous
    n_mesh = int(w1["mesh_nodes"])
    assert 0 < int(w1["held_nodes"]) < n_mesh, (w1["held_nodes"], n_mesh)
    # the census lists every array at the mesh's node or dof length, with no size cut
    # (`worker_census(mesh_nodes=)`): its `retained` listing keeps 0.5 MB and up, below
    # which this bundle's node arrays sit, so a clause on it could not fire here
    assert "mesh_length" in cen and not cen["mesh_length"], cen.get("mesh_length")
    assert n_local < int(runs.a["n_elems_full"][0]) if "n_elems_full" in runs.a.files else True


def _assert_the_roles_and_the_ledger(runs: types.SimpleNamespace) -> "dict[str, Any]":
    """Assert each rank's role and the worker's command ledger.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.

    Returns:
        ``w1``.
    """
    w1 = json.load(open(runs.srv + ".rank1.json"))
    r1 = json.load(open(runs.rep + ".rank1.json"))
    d0 = json.load(open(runs.srv + ".rank0.json"))
    assert w1["role"] == "worker" and w1["model_steps"] == 0, w1
    assert r1["role"] == "replicated", r1
    assert d0["role"] == "driver", d0
    # The ledger is written on a clock, not per command: the worker's ledger gains one `memory` row
    # per command and is rewritten whole, so a per-command write costs O(commands) per command
    # (measured: a product wall grew 167 -> 369 s on it; py-spy: two of three samples of a worker
    # inside the dump). A loop that writes once per command makes, so
    # `ledger_writes == commands` there and this fires; the fixed loop writes at most every 30 s
    # plus at `close` and at exit
    assert w1["commands"] >= 20 and 1 <= w1["ledger_writes"] < w1["commands"] // 2, (
        w1["commands"],
        w1.get("ledger_writes"),
    )
    # every mirrored command was exercised at least once, proved by the worker's ledger
    for key, floor in (
        ("contexts_built", 2),  # the initial build and the forced rebuild (the pattern path)
        # a served worker releases the full grid and its economy's held pattern/permutation after
        # every build; every command below then ran on the local grid, and the bitwise clause is
        # what proves that path
        ("full_grid_released", 2),
        ("installs", 3),
        ("solves", 3),
        ("adopts", 2),
        ("linear_solves", 3),
        ("dissipations", 1),
        # The sweep's environment travels once per context (the sequence's second context is built
        # after the last adjoint, so one is the floor) and the sweep itself once per adjoint — five
        # of them here. Both floors are coverage: the gradient comparison below is bitwise by
        # construction if the worker never ran the sweep at all, since it would then be comparing
        # rank 0's whole-domain answer with itself.
        ("sweep_setups", 1),
        ("sweeps", 5),
        # The tangent's jvp and the HVP's three stages are served commands too — `tangent_hit` and
        # the HVP's first stage go through `tangent`, its second and third through `hvp`; the cost
        # model's denominator through `sweep_primal`. Coverage, as above: the `t2`/`hv2` comparison
        # is bitwise by construction if the worker never ran them.
        ("tangents", 4),
        ("hvp_stages", 4),
        ("sweep_primals", 1),
        ("rebinds", 1),
        # The thermal outputs' pullback — the element dissipation's transpose over the owned
        # elements — is a served command too, and the `g3t_*` comparison below is bitwise by
        # construction if the worker never ran it. The u-part is the command (the θ-part rides the
        # sweep), and the fill it contracts over is asked for on every rank first.
        ("dissipation_u_vjps", 1),
        ("derivative_fills", 1),
        # The node arrays arrive as the worker's cover rows and the element seeds as its incident
        # elements. Coverage, as above: with no row sets every array goes whole and the comparison
        # below is bitwise by construction
        ("row_parts", 20),
        ("element_row_parts", 2),
    ):
        assert w1[key] >= floor, (key, w1)
    assert w1["exit_reason"] == "released", w1
    return w1


def _assert_the_shapes_agree_bar_timing(runs: types.SimpleNamespace) -> None:
    """Assert every output but the timing series agrees across the shapes.

    Args:
        runs: What :func:`_run_the_four_arms` hands on.
    """

    def _timing(k: str) -> bool:
        return k == "walls" or k.endswith("_s")

    # coverage, asserted: the rule must not swallow the outputs this row exists to
    # compare — a suffix rule that quietly excluded `u1` would make the whole
    # bitwise clause below vacuous while still passing.
    assert not any(
        _timing(k)
        for k in (
            "u1",
            "u2",
            "u3",
            "u4",
            "u5",
            "heat",
            "flux",
            "t2",
            "hv2",
            "t2w",
            "hv2w",
            "t3",
            "hv3",
        )
    ), (
        "the timing-suffix rule excludes an OUTPUT key — the bitwise clause would be "
        "comparing nothing"
    )
    for k in runs.a.files:
        if not _timing(k):
            assert np.array_equal(runs.a[k], runs.a2[k]), (k, "the served arm is not repeatable")


def _run_the_four_arms(suite_bundle: Callable[[str], str], tmp_path: Path) -> types.SimpleNamespace:
    """Run the probe served, replicated, serial and served warm, and load each.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``a``, ``a2``, ``b``, ``c``, ``census_dir``, ``rep``, ``root``, ``srv``, by name.
    """
    root = suite_bundle(_BUNDLE)
    srv, rep, ser, srv2 = (
        str(tmp_path / f"{k}.npz") for k in ("served", "replicated", "serial", "served_warm")
    )
    # Order is part of the measurement: the arm that runs first fills the persistent compilation
    # cache and every later arm hits it, so the served arm's compile-bearing phases read 8.02 s
    # against the replicated arm's 4.71 s for the same work. The bitwise comparison is order-free;
    # the walls printed below are served-warm against replicated-warm — both after the cache is
    # full.
    census_dir = str(tmp_path / "census")
    _run(root, srv, census=census_dir)
    _run(root, rep, "--replicated")
    _run(root, srv2)
    _run(root, ser, n=1)
    a, b, c, a2 = (np.load(p) for p in (srv, rep, ser, srv2))
    return types.SimpleNamespace(
        a=a, a2=a2, b=b, c=c, census_dir=census_dir, rep=rep, root=root, srv=srv
    )


#: The probe's step 7g on (the thermal adjoint returning to a state the per-state store serves) —
#: the two heating u-pullback rows below run the sequence under it
_SERVED_THERMAL_ENV = {
    "JAXMALI_FO_LINEARIZATION_RETENTION": "per_state",
    "JAXMALI_PROBE_SERVED_THERMAL": "1",
}
#: Step 7g's sequence with the forward export at two unrebound states
_UNREBOUND_ENV = {**_SERVED_THERMAL_ENV, "JAXMALI_PROBE_UNREBOUND_HEATING": "1"}


def _probe_outputs(path: str) -> dict:
    """A probe npz's outputs (its timing series dropped: `walls` and the `_s` suffix rule).

    Args:
        path: The npz.

    Returns:
        Its arrays, by name, the timing series dropped.
    """
    z = np.load(path)
    return {k: z[k] for k in z.files if not (k == "walls" or k.endswith("_s"))}


def test_the_HEATING_u_PULLBACK_at_a_SERVED_state_ships_the_DIRICHLET_values_alone_BITWISE_np2(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check a served state's heating u-pullback ships the Dirichlet values alone, bitwise.

    A per-state serve clears the install's identity, so at a served state the driving rank's verdict
    fails and `dissipation_u_pullback` takes its payload branch — at every served state of a
    transient Gauss–Newton product's adjoint half, ≈ 0.42 GB a worker at 4 km under `whole`, the
    surge that killed np 96 and np 128. `fo_heating_u_payload = dirichlet` sends the Dirichlet
    values alone and the worker passes its own grid: the same bytes into the same kernel. The
    probe's sequence with step 7g runs served under each value; every output is `array_equal`.
    Coverage, asserted off the worker's own ledger: the payload branch was reached in both (its
    count of verdict-failed commands), at a state its store served, and step 7g's adjoint is not the
    zeros a skipped step banks. What travels is gated in `tests/unit/test_runtime_served.py`.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    root = suite_bundle(_BUNDLE)
    out, led = {}, {}
    for v in ("whole", "dirichlet"):
        p = str(tmp_path / f"served_{v}.npz")
        _run(root, p, extra_env={**_SERVED_THERMAL_ENV, "JAXMALI_FO_HEATING_U_PAYLOAD": v})
        out[v], led[v] = _probe_outputs(p), json.load(open(p + ".rank1.json"))
        assert led[v]["role"] == "worker", led[v]
        assert led[v].get("dissipation_u_vjp_unheld", 0) >= 1, (
            f"{v}: the worker never received a verdict-failed heating u-pullback — the payload "
            f"branch was not reached and the comparison below is bitwise by construction: {led[v]}"
        )
        assert led[v].get("lin_serves", 0) >= 1, (v, led[v])
        assert np.any(out[v]["g3ts_thickness"] != 0.0), f"{v}: step 7g did not run"
    a, b = out["whole"], out["dirichlet"]
    assert set(a) == set(b), sorted(set(a) ^ set(b))
    moved = [k for k in a if not np.array_equal(a[k], b[k])]
    assert not moved, f"`dirichlet` moved {len(moved)} output(s) against `whole`: " + ", ".join(
        f"{k} max |d| {np.max(np.abs(a[k] - b[k])):.3e}" for k in moved[:6]
    )
    print(
        f"\nU-2: {len(a)} outputs bitwise; verdict-failed u-pullbacks on the worker "
        f"whole {led['whole']['dissipation_u_vjp_unheld']} / dirichlet "
        f"{led['dirichlet']['dissipation_u_vjp_unheld']}; serves {led['whole']['lin_serves']}"
    )


def test_the_FORWARD_HEATING_export_at_an_UNREBOUND_state_ships_COVER_rows_BITWISE_np2(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check an unrebound state's forward heating export ships cover rows, bitwise.

    The driving rank's heating verdict compares array memory against the context's grid object, and
    a state whose structure keys match the binding is not rebound (`head.construct`): after a
    construction (a walk's second state) or a per-state serve (the trial walk's first) the context
    holds another state's grid, the verdict fails and `dissipation_elements` takes its payload
    branch — ≈ 0.55 GB a worker at 4 km under `whole` with its walk, a fall that killed a run at np
    128. `fo_heating_payload = cover` sends the grid's per-state arrays and the fields at each
    worker's cover rows and incident elements, and the worker walks its local grid at them: the same
    values into the same walk. The probe runs served under each value with steps 2b (after the cold
    construction) and 7h (after 7g's serve); every output is `array_equal`. Coverage, asserted off
    the worker's own ledger: the payload branch was reached at both steps in both lanes (its count
    of verdict-failed exports), a state was served before 7h, and both exports are not the zeros a
    skipped step banks. What travels is gated in `tests/unit/test_runtime_served.py`.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    root = suite_bundle(_BUNDLE)
    out, led = {}, {}
    for v in ("whole", "cover"):
        p = str(tmp_path / f"served_{v}.npz")
        _run(root, p, extra_env={**_UNREBOUND_ENV, "JAXMALI_FO_HEATING_PAYLOAD": v})
        out[v], led[v] = _probe_outputs(p), json.load(open(p + ".rank1.json"))
        assert led[v]["role"] == "worker", led[v]
        assert led[v].get("dissipation_unheld", 0) >= 2, (
            f"{v}: the worker received fewer than two verdict-failed heating exports — steps 2b "
            f"and 7h did not reach the payload branch, and the comparison below is bitwise by "
            f"construction: {led[v]}"
        )
        assert led[v].get("lin_serves", 0) >= 1, (v, led[v])
        for k in ("heat_unrebound", "heat_unrebound_served"):
            assert out[v][k].size > 1 and np.any(out[v][k] != 0.0), f"{v}: {k} did not run"
    a, b = out["whole"], out["cover"]
    assert set(a) == set(b), sorted(set(a) ^ set(b))
    moved = [k for k in a if not np.array_equal(a[k], b[k])]
    assert not moved, f"`cover` moved {len(moved)} output(s) against `whole`: " + ", ".join(
        f"{k} max |d| {np.max(np.abs(a[k] - b[k])):.3e}" for k in moved[:6]
    )
    print(
        f"\nunrebound: {len(a)} outputs bitwise; verdict-failed exports on the worker "
        f"whole {led['whole']['dissipation_unheld']} / cover {led['cover']['dissipation_unheld']}; "
        f"serves {led['whole']['lin_serves']}"
    )


def test_the_SERVED_thermal_adjoint_on_NON_ZERO_Dirichlet_values_is_the_REPLICATED_one_np2(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check the served thermal adjoint on non-zero Dirichlet values is the replicated one.

    The inflow edge: `dissipation_u_pullback` reads its Dirichlet values from the fields it is
    handed, and a served worker at the installed state is handed `dissipation_fields()`, which
    carries none, so under `fo_heating_u_dirichlet = dropped` `apply_dirichlet` prescribes zero
    velocity at every Dirichlet node of its elements, where the driving rank, the replicated shape
    and the forward's installed walk read the case's. A behaviour change of the served adjoint on a
    case with non-zero Dirichlet velocities — an inflow edge, Gc's case — and none where they are
    all zero (the production case, at 4 km).

    Why this fixture: humboldt3km's grid carries non-zero Dirichlet velocities (asserted below; a
    zero-valued fixture cannot fail) and a thermal deck. The probe runs served and replicated under
    `per_state` with step 7g, so the thermal adjoint is read at a freshly installed state (`g3t_*`,
    the held branch) and at a state the store serves (`g3ts_*`, the payload branch). Under the
    default `installed` both are bitwise the replicated shape's; nc: under `dropped` the held
    branch's `g3t_*` move, and the payload branch's `g3ts_*` (which ships the values) do not.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    from netCDF4 import Dataset

    root = suite_bundle(_BUNDLE)
    with Dataset(os.path.join(root, "landice_grid.nc")) as g:
        g.set_auto_mask(False)
        on = np.asarray(g["dirichletVelocityMask"][0]) > 0
        ux, uy = (np.asarray(g[v][0]) for v in ("uReconstructX", "uReconstructY"))
    n_nonzero = int(((ux != 0.0) | (uy != 0.0))[on].sum())
    assert n_nonzero > 0, "the fixture's Dirichlet velocities are all zero — this row cannot fail"
    out, led = {}, {}
    for name, flags, v in (
        ("served", (), "installed"),
        ("replicated", ("--replicated",), "installed"),
        ("served_dropped", (), "dropped"),
    ):
        p = str(tmp_path / f"{name}.npz")
        _run(
            root, p, *flags, extra_env={**_SERVED_THERMAL_ENV, "JAXMALI_FO_HEATING_U_DIRICHLET": v}
        )
        out[name], led[name] = _probe_outputs(p), json.load(open(p + ".rank1.json"))
    held, served = ("g3t_thickness", "g3t_mu"), ("g3ts_thickness", "g3ts_mu")
    for k in held + served:
        assert np.any(out["served"][k] != 0.0), f"{k} is zeros — its step did not run"
    # Coverage off the worker's ledger: the held branch (fresh state) and the payload branch
    # (a served state) both ran on the worker, the second at a state its store served
    w = led["served"]
    assert w["role"] == "worker" and w.get("lin_serves", 0) >= 1, w
    assert w["dissipation_u_vjps"] >= w.get("dissipation_u_vjp_unheld", 0) + 1 >= 2, w
    for k in held + served:
        assert np.array_equal(out["served"][k], out["replicated"][k]), (
            f"{k}: the served thermal adjoint differs from the replicated shape's (max |d| "
            f"{np.max(np.abs(out['served'][k] - out['replicated'][k])):.3e}) under `installed`"
        )
    rel = {
        k: float(
            np.max(np.abs(out["served_dropped"][k] - out["replicated"][k]))
            / np.max(np.abs(out["replicated"][k]))
        )
        for k in held + served
    }
    print(
        f"\ninflow edge: {n_nonzero} non-zero Dirichlet cells-levels; "
        f"`dropped` against replicated {rel}"
    )
    assert all(rel[k] > 0.0 for k in held), f"NC: `dropped` did not move the held branch: {rel}"
    assert all(rel[k] == 0.0 for k in served), f"the payload branch moved under `dropped`: {rel}"


#: The inversions' front configuration, both declared variants on
_FRONT_VARIANTS = {"fed_tip_rule": "ceiling", "free_component_rule": "out_of_solve"}


def _front_case(run: str, dest: Path, record: int, modes: dict) -> str:
    """A case dir at MALI's own record ``record`` of a bundle.

    Its files linked, the grid a copy carrying that record's thickness, `namelist.jaxmali` = MALI's
    configuration plus ``modes``.

    Args:
        run: The bundle's run directory.
        dest: Where the case is written.
        record: MALI's record whose thickness the grid carries.
        modes: The modes `namelist.jaxmali` sets beside MALI's configuration.

    Returns:
        The case directory.
    """
    import shutil

    import netCDF4

    from jaxmali.reference import named_config_modes

    os.makedirs(dest)
    for f in os.listdir(run):
        if f != "landice_grid.nc":
            os.symlink(os.path.join(run, f), os.path.join(dest, f))
    shutil.copy(os.path.join(run, "landice_grid.nc"), os.path.join(dest, "landice_grid.nc"))
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as o:
        h = np.asarray(o["thickness"][record, :], float)
    with netCDF4.Dataset(os.path.join(dest, "landice_grid.nc"), "a") as g:
        g["thickness"][0, :] = h
    with open(os.path.join(dest, "namelist.jaxmali"), "w") as fh:
        fh.write(
            "".join(f"{k} = {v}\n" for k, v in dict(named_config_modes("mali"), **modes).items())
        )
    return str(dest)


def test_the_FRONT_VARIANTS_run_the_served_world_BITWISE_at_the_states_they_change_np2(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Check the front variants run the served world bitwise at the states they change.

    The configuration the inversions run: both front variants on, the served shape at np=2, at the
    two MALI-run states that reach them (`test_fo_front_variants.py`'s fixtures): the free-body
    bundle's record 1 (a 7-cell FE-free piece) and the fed-tip bundle's record 0 (a fed two-cell
    tongue of 1e36 sentinels). The whole probe sequence — forward, adjoint (memo hit and miss),
    tangent, HVP, the moved-state regime, a forced rebuild — runs served and replicated, every
    output compared bitwise. The grid is built on rank 0 (`fo_grid_at_state` raises on a served
    worker), so the rules reach the workers as the local grid; this row is where a variant that
    changed the grid but not its mirror would show.

    Coverage, asserted: at the fed-tip state the tongue's far cell T2 carries velocity on every edge
    in the cold solve (it is in the solve only through the fixed point); at the free-body state the
    negative control — the same case under MALI's rule, serially so a raise cannot strand a served
    worker — fails at the first transpose solve with the divergence the rule removes.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    import netCDF4

    from jaxmali.reference import REGISTRY

    for name, record in (
        ("mismipplus_8000m_freebody4y_gl", 1),
        ("mismipplus_8000m_fedtip4y_gl", 0),
    ):
        run = os.path.join(suite_bundle(name), *REGISTRY[name].run_subdir.split("/"))
        if not os.path.exists(os.path.join(run, "output.nc")):
            pytest.skip(f"{name} not staged: no output.nc at {run}")
        case = _front_case(run, tmp_path / name, record, _FRONT_VARIANTS)
        srv, rep = (str(tmp_path / f"{name}_{k}.npz") for k in ("served", "replicated"))
        _run(case, srv)
        _run(case, rep, "--replicated")
        a, b = np.load(srv), np.load(rep)
        compared = [k for k in _BITWISE_KEYS + _COUNT_KEYS if k in a.files]
        assert {"u1", "u2", "u3", "g3_thickness", "g3_mu", "t2", "hv2", "t3", "hv3"} <= set(
            compared
        ), compared
        for k in compared:
            assert np.array_equal(a[k], b[k]), (
                f"{name} {k}: the variants' served world differs from the replicated one (max "
                f"|d| {np.max(np.abs(a[k] - b[k])):.3e})"
            )
        assert json.load(open(srv + ".rank1.json"))["role"] == "worker"
        if name.endswith("fedtip4y_gl"):
            doc = json.load(open(os.path.join(run, "doctoring.json")))
            with netCDF4.Dataset(os.path.join(run, "landice_grid.nc")) as g:
                eoc = np.asarray(g["edgesOnCell"][doc["tongue"][1], :], int) - 1
            assert np.all(np.abs(a["u1"][eoc[eoc >= 0]]) > 0.0), "T2 is not in the served solve"

    # Negative control: the free-body state under MALI's rule -> the transpose diverges
    run = os.path.join(
        suite_bundle("mismipplus_8000m_freebody4y_gl"),
        *REGISTRY["mismipplus_8000m_freebody4y_gl"].run_subdir.split("/"),
    )
    nc_case = _front_case(run, tmp_path / "nc_freebody", 1, {})
    proc = subprocess.run(
        [sys.executable, _PROBE, nc_case, str(tmp_path / "nc.npz")],
        capture_output=True,
        text=True,
        timeout=1500,
        env=dict(os.environ, JAXMALI_ARTIFACTS_DIR=str(tmp_path)),
    )
    assert proc.returncode != 0 and "transpose solve diverged" in proc.stdout + proc.stderr, (
        proc.returncode,
        (proc.stdout + proc.stderr)[-2000:],
    )
