"""The bodies of the inversion rows that run whole driver arms on the twins."""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fo_inversion_runs import (
    the_rejected_steps_run,
)
from fo_inversion_twins import (
    BUNDLE,
    DRIVER,
    REPO,
    assert_the_rank_8_spectrum_and_its_descent,
    assert_the_trials_and_the_resumed_checkpoint,
    build_twin_case,
    run,
    the_banked_inversion_and_its_points,
    the_banked_points_geometry_and_masks,
    transient_twin_case,
    two_year_twin_case,
)

if TYPE_CHECKING:
    from typing import Any


def run_the_rank_0_and_rank_8_preconditioned_arms(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run the rank-0 and rank-8 preconditioned arms on the snapshot twin and assert them.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    truth = build_twin_case(bundle, case, mu_factor=0.6)
    common = (
        "--invert",
        "gauss-newton",
        "--iters",
        "6",
        "--prior",
        "case",
        "--node-kind",
        "primitive",
    )
    plain = run(case, str(tmp_path / "o_plain"), *common)
    zero = run(
        case,
        str(tmp_path / "o_zero"),
        *common,
        "--hessian-lowrank",
        "0",
        "--hessian-lowrank-oversample",
        "0",
    )
    rank8 = run(case, str(tmp_path / "o_rank8"), *common, "--hessian-lowrank", "8")
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_lowrank.npz"),
        **cast(
            "dict[str, Any]",
            {
                f"{n}_{k}": np.asarray(r[k])
                for n, r in (("plain", plain), ("zero", zero), ("rank8", rank8))
                for k in ("cost", "z", "history", "inner", "n_hvp", "newton", "ksp")
            },
        ),
        rank8_eigenvalues=np.asarray(rank8["lowrank_eigenvalues"]),
        rank8_products=np.asarray(rank8["lowrank_products"]),
        mu_true=np.asarray(truth["mu_true"]),
        mu_prior=np.asarray(truth["mu_prior"]),
        mu_plain=np.asarray(plain["mu"]),
        mu_rank8=np.asarray(rank8["mu"]),
    )
    # 1 — the rank-0 limit, bitwise through the driver
    assert int(zero["lowrank_products"]) == 0 and np.asarray(zero["lowrank_vectors"]).shape[1] == 0
    assert np.array_equal(np.asarray(zero["z"]), np.asarray(plain["z"])), "rank 0 moved z"
    assert np.array_equal(np.asarray(zero["history"])[:, 1], np.asarray(plain["history"])[:, 1]), (
        "rank 0 moved the J history"
    )
    for k in ("n_hvp", "newton", "ksp", "solves"):
        assert int(zero[k]) == int(plain[k]), (k, int(zero[k]), int(plain[k]))
    assert np.array_equal(np.asarray(zero["inner"])[:, :3], np.asarray(plain["inner"])[:, :3])
    # 2 — rank 8: the price, the spectrum, the descent. The straddle is read, not asserted: on this
    # data-dominated fixture (err 10 m/yr on a 0.6x field) every retained direction sits above the
    # prior's scale (905 .. 55 at rank 8), a property of the fixture, not of the construction, so
    # `lam[0] > 1 > lam[-1]` is not asserted. A production-sized inversion's spectrum is where the
    # straddle is scored; here it is banked and printed beside the descent.
    assert_the_rank_8_spectrum_and_its_descent(plain, rank8, truth)


def run_gauss_newton_on_the_transient_twin(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run Gauss-Newton on the transient twin through its epoch observables and assert it.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    truth = transient_twin_case(bundle, case)

    common = ("--invert", "gauss-newton", "--prior", "case", "--node-kind", "primitive")
    res = run(case, str(tmp_path / "o"), *common, "--iters", "3", "--step-capacity", "8")
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_transient_gauss_newton.npz"),
        **{k: v for k, v in res.items() if k != "stdout"},
    )
    # 1
    assert "operator: gauss-newton (0 second-order call(s)" in res["stdout"], res["stdout"][-2000:]
    assert res["epoch_offsets"].tolist() == [1]
    spi = np.asarray(res["steps_per_interval"])
    assert spi.size and (spi == 2).all(), spi
    # 2
    assert float(res["cost"]) < float(res["cost0"]), (res["cost0"], res["cost"])
    d0 = np.linalg.norm(np.log10(truth["mu_prior"]) - np.log10(truth["mu_true"]))
    d1 = np.linalg.norm(np.log10(np.asarray(res["mu"])) - np.log10(truth["mu_true"]))
    print(
        f"\n  transient GN: J {float(res['cost0']):.6e} -> {float(res['cost']):.6e}, "
        f"|log mu - truth| {d0:.4f} -> {d1:.4f}"
    )
    assert d1 < d0, (d0, d1)
    # 3 — negative control
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(REPO, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JAXMALI_FO_REPLICATED"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            DRIVER,
            case,
            "--out-dir",
            str(tmp_path / "o_cap1"),
            *common,
            "--iters",
            "1",
            "--step-capacity",
            "1",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=1200,
    )
    assert proc.returncode != 0, "a capacity that cannot close the interval ran"
    assert "the step capacity 1 is too small" in (proc.stdout + proc.stderr), (
        proc.stdout[-2000:] + proc.stderr[-2000:]
    )


def run_the_transient_inversion_and_read_its_banked_points(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run the transient inversion with its points banked and assert each point's record.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    import json as _json

    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

    banked = the_banked_inversion_and_its_points(suite_bundle, tmp_path)
    for i, p in enumerate(banked.points):
        with np.load(p, allow_pickle=True) as d:
            assert np.array_equal(np.asarray(d["z"]), banked.za[i]), p
            last_g = np.asarray(d["gradient"])
            assert np.isfinite(last_g).all() and float(np.abs(last_g).max()) > 0.0, p
    assert np.array_equal(np.asarray(banked.res["gradient_last"]), last_g)
    with np.load(banked.points[-1], allow_pickle=True) as d:
        pt = {k: d[k] for k in d.files}
    assert not any(k.startswith("lambda") for k in pt), sorted(pt)
    assert int(pt["n_live_steps"]) == 2
    # 2
    st_path = banked.points[-1].replace(".npz", "_state.npz")
    st = ModelState.load(st_path)
    assert np.array_equal(np.asarray(st.H), pt["state_H"])
    assert np.array_equal(np.asarray(st.u_edge), pt["state_u_edge"])
    with np.load(os.path.join(banked.out, "twin_invert_ckpt.npz"), allow_pickle=True) as ck:
        assert "state_H" in ck.files and "H_epochs" in ck.files and "gradient_last" in ck.files
    # 10 — the operator logs ride every point: `<tag>_oplog_ckpt.npz` holds the final bank's three
    # logs as of the last point, each a prefix of the final bank's (the logs are append-only), so an
    # arm stopped between points keeps every derivative solve's passes and true residual; nc — the
    # arm without --bank-state banks no point and writes no such file
    with np.load(os.path.join(banked.out, "twin_oplog_ckpt.npz"), allow_pickle=True) as ol:
        assert int(ol["point_evaluation"]) == int(pt["evaluation"]), (
            ol["point_evaluation"],
            pt["evaluation"],
        )
        for key in ("oplog_linear_solve_log", "walk_log", "product_log"):
            part, whole = _json.loads(str(ol[key])), _json.loads(str(banked.res[key]))
            assert 0 < len(part) <= len(whole) and whole[: len(part)] == part, (
                key,
                len(part),
                len(whole),
            )
    geometry = the_banked_points_geometry_and_masks(
        banked.case, banked.plain, pt, banked.res, tmp_path
    )
    with open(os.path.join(banked.out, "meta.txt")) as fh:
        assert "radius_floor=0.01" in fh.read()
    # 8 — the traced dynamic bit per state against the host's masks

    from jaxmali.inversion.walks import flicker_census

    shape = tuple(int(v) for v in pt["dynamic_states_shape"])
    rows = np.unpackbits(pt["dynamic_states_packed"], axis=1, count=shape[1]).astype(bool)
    assert rows.shape == shape == (int(pt["n_live_steps"]) + 1, geometry.h0.size), (
        rows.shape,
        shape,
    )
    closing = np.asarray(pt["dynamic_states_closing"])
    assert closing.tolist() == [int(pt["epoch_closing_live_step"][0]) + 1], closing
    assert np.array_equal(rows[closing[0]], geometry.dyn[0])
    at_t0 = mali_masks(
        geometry.adj,
        geometry.h0,
        geometry.bed,
        rho_ice=geometry.cfg.rho_ice,
        rho_ocean=geometry.cfg.rho_ocean,
        sea_level=geometry.cfg.sea_level,
        dynamic_thickness=geometry.cfg.dynamic_thickness,
        initial_extent=geometry.h0 > 0.0,
    )[0]
    assert np.array_equal(rows[0], (at_t0 & MASK_DYNAMIC_ICE) != 0)
    assert _json.loads(str(pt["flicker"])) == flicker_census(rows)
    assert_the_trials_and_the_resumed_checkpoint(
        banked.case, banked.common, banked.out, banked.res, tmp_path
    )


def run_the_forward_restart_from_a_saved_state(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run a cold forward, restart it from its saved state and assert the clock continues.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    c1, c2 = str(tmp_path / "case1"), str(tmp_path / "case2")
    transient_twin_case(bundle, c1)
    two_year_twin_case(c1, c2)
    common = ("--invert", "gauss-newton", "--prior", "case", "--node-kind", "primitive")
    walk = ("--iters", "0", "--step-capacity", "8", "--bank-state")
    # the twin has no muFriction field, and the primitive node refuses a mu-less case; the node kind
    # shapes derivatives only, so the forwards take the default node
    fwd = ("--step-capacity", "8")
    run(c1, str(tmp_path / "o_one"), *common, *walk)
    run(c2, str(tmp_path / "o_cold_walk"), *common, *walk)
    state1 = str(tmp_path / "o_one" / "twin_point_000_state.npz")
    cold_end = str(tmp_path / "o_cold_walk" / "twin_point_000_state.npz")
    run(c2, str(tmp_path / "f_cold"), *fwd, bank=False)
    run(
        c2, str(tmp_path / "f_restart"), *fwd, "--state0", state1, "--state0-years", "1", bank=False
    )
    run(
        c2, str(tmp_path / "f_wrong"), *fwd, "--state0", cold_end, "--state0-years", "1", bank=False
    )

    def traj(d: str) -> dict:
        with np.load(str(tmp_path / d / "twin_hist_trajectory.npz"), allow_pickle=True) as f:
            return {k: f[k] for k in ("thickness", "t_years", "dts_years")}

    tc, tr, tw = traj("f_cold"), traj("f_restart"), traj("f_wrong")

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(a)).max())

    got = {
        "H2": rel(tc["thickness"][2], tr["thickness"][1]),
        "wrong_H2": rel(tc["thickness"][2], tw["thickness"][1]),
    }
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_twin_forward_restart.json"), "w") as fh:
        json.dump(
            {**got, "t_cold": tc["t_years"].tolist(), "t_restart": tr["t_years"].tolist()}, fh
        )
    # 1
    assert got["H2"] <= 1e-9, got
    n1 = len(tc["dts_years"]) - len(tr["dts_years"])
    assert n1 > 0 and np.array_equal(tc["dts_years"][n1:], tr["dts_years"]), (
        tc["dts_years"],
        tr["dts_years"],
    )
    # 2
    assert np.allclose(tc["t_years"], [0.0, 1.0, 2.0], atol=1e-12), tc["t_years"]
    assert np.allclose(tr["t_years"], [1.0, 2.0], atol=1e-12), tr["t_years"]
    with open(str(tmp_path / "f_restart" / "meta.txt")) as fh:
        line = [x for x in fh if x.startswith("restart:")]
    assert len(line) == 1 and "t0_years=1 intervals=1" in line[0] and state1 in line[0], line
    # 3 — negative control
    assert got["wrong_H2"] > 1e-6, "the wrong state read as right"
    # 4
    with pytest.raises(AssertionError, match="state0-years"):
        run(c2, str(tmp_path / "f_bad"), *fwd, "--state0", state1)
    with pytest.raises(AssertionError, match="plain forward alone"):
        run(
            c2,
            str(tmp_path / "f_bad2"),
            *fwd,
            "--state0",
            state1,
            "--state0-years",
            "1",
            "--dt-fixed-n",
            "2",
            "--dt-opening",
            "mali",
        )


def run_every_arm_and_read_its_newton_and_ksp_counts(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run each method's arm on the snapshot twin and assert its Newton and KSP counts.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    build_twin_case(bundle, case, mu_factor=0.6)
    arms = {
        "lbfgs": run(
            case, str(tmp_path / "o_l"), "--invert", "lbfgs", "--iters", "4", "--prior", "case"
        ),
        "gauss-newton": run(
            case,
            str(tmp_path / "o_g"),
            "--invert",
            "gauss-newton",
            "--iters",
            "4",
            "--prior",
            "case",
            "--node-kind",
            "primitive",
        ),
    }
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_cost_units.npz"),
        **cast(
            "dict[str, Any]",
            {
                f"{a}_{k}": np.asarray(arms[a][k])
                for a in arms
                for k in ("solves", "newton", "ksp", "ksp_newton", "ksp_linear", "history")
            },
        ),
    )
    for name, res in arms.items():

        def g(k: str) -> int:
            return int(np.asarray(res[k]).ravel()[0])

        # 1 — the split adds up
        assert g("ksp") == g("ksp_newton") + g("ksp_linear"), (
            f"{name}: ksp {g('ksp')} != ksp_newton {g('ksp_newton')} + ksp_linear {g('ksp_linear')}"
        )
        assert g("newton") > 0 and g("ksp") > 0
        # 2 — the history carries the axes, with its columns named
        h = np.asarray(res["history"])
        cols = [str(c) for c in np.asarray(res["history_columns"])]
        assert h.shape[1] == len(cols) == 7, (name, h.shape, cols)
        assert cols[3:] == ["solves", "newton", "ksp_newton", "ksp_linear"], cols
        for c in range(3, 7):  # cumulative counters never decrease
            assert np.all(np.diff(h[:, c]) >= 0), f"{name}: column {cols[c]} is not cumulative"
        assert int(h[-1, 4]) == g("newton"), (
            f"{name}: the history's final Newton count {int(h[-1, 4])} disagrees with the "
            f"arm's {g('newton')}"
        )
    # 3 — a first-order arm's non-SNES Krylov is its adjoints', and it is real

    def fo(k: str) -> int:
        return int(np.asarray(arms["lbfgs"][k]).ravel()[0])

    assert fo("n_hvp") == 0, "the L-BFGS arm evaluated a Hessian-vector product"
    assert fo("ksp_linear") >= fo("n_grad") > 0, (
        f"the L-BFGS arm reports {fo('ksp_linear')} non-SNES Krylov iterations against "
        f"{fo('n_grad')} gradients — one transpose solve per gradient is issued BY THE "
        "VELOCITY NODE inside the jitted value_and_grad, so each owes at least one "
        "Krylov iteration. A count at or below zero means the counter is the driver's "
        "again and is blind to the node (the banked ase_m1_lbfgs log "
        "carries 924 where the driver-side accumulator read 0)"
    )
    # 4 — a Hessian arm spends both, and the linear half is what `solve_log`
    #     cannot see

    def gn(k: str) -> int:
        return int(np.asarray(arms["gauss-newton"][k]).ravel()[0])

    assert gn("ksp_linear") > 0, (
        "the Gauss-Newton arm reports zero tangent/transpose Krylov work, which is where "
        "every one of its Hessian-vector products spends its time — `solve_log` is blind "
        "to those solves and an arm scored from it alone prices the inner loop at zero"
    )
    assert gn("n_hvp") > 0 and gn("ksp_newton") > 0
    # 5 — the meta enumerates the resolved operator configuration: every FO spelling as the process
    # resolved it and the seam node kind, on both arms; the Hessian arm's inner solve too. The unit
    # row gates the formatter; this is the write site, on a real arm.

    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.runtime.records import (
        INNER_SOLVE_MARKER,
        OPERATOR_CONFIGURATION_MARKER,
        parse_configuration_line,
    )

    for name, sub, node in (("lbfgs", "o_l", "custom_vjp"), ("gauss-newton", "o_g", "primitive")):
        meta = open(os.path.join(str(tmp_path), sub, "meta.txt")).read()
        conf = parse_configuration_line(meta, OPERATOR_CONFIGURATION_MARKER)
        assert conf is not None, f"{name}: no `operator configuration:` line in meta.txt"
        # the two values the configuration carries beside the spellings: the derivative solves'
        # tolerance and the θ-kernels' element block, each at its default: the context's 1e-9 and
        # the block inherit walks
        from jaxmali.solver.fo.assembly import ELEM_BLOCK

        assert set(conf) == set(FO_SPELLINGS) | {
            "node_kind",
            "fo_adjoint_rtol",
            "fo_derivative_elem_block",
        }, (name, sorted(conf))
        assert conf["fo_adjoint_rtol"] == "1e-09", conf["fo_adjoint_rtol"]
        # the block the kernels walk: Inherit resolves to the banked 32, the forward's own block at
        # its default
        from jaxmali.solver.fo.solve import banked_block_kw

        walk = str(banked_block_kw().get("elem_block", ELEM_BLOCK))
        assert conf["fo_derivative_elem_block"] == walk, conf["fo_derivative_elem_block"]
        assert conf["node_kind"] == node, (name, conf["node_kind"])
        inner = parse_configuration_line(meta, INNER_SOLVE_MARKER)
        if name == "gauss-newton":
            from jaxmali.inversion.study import TrustRegionConfig

            assert inner is not None and inner["linearization"] == "held", inner
            # the study's default, never a literal: a literal count goes stale when the cap moves,
            # which is a stale count and not a defect
            assert inner["max_cg"] == str(TrustRegionConfig().max_cg), inner
        else:
            assert inner is None, "a first-order arm wrote an inner-solve line"


def read_the_rejected_steps_record_and_its_next_products(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Read the rejected-step run's record and assert its next products cost no solve.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    rejected_run = the_rejected_steps_run(suite_bundle, tmp_path)
    for k in ("history", "history_columns", "solves", "newton", "ksp_newton", "ksp_linear", "wall"):
        assert k in rejected_run.ck.files, (
            f"the checkpoint lacks {k!r}: {sorted(rejected_run.ck.files)}"
        )
    assert rejected_run.ck["history"].shape[1] == 7 and int(rejected_run.ck["newton"]) > 0, (
        rejected_run.ck["history"].shape,
        int(rejected_run.ck["newton"]),
    )
    # ...And the rungs it crossed, with their FIELDS: a rung is first crossed at a new minimum of J,
    # so every crossing is followed by a checkpoint write — the checkpoint's rung set is the final
    # bank's, and each rung's `z` (and `uv`, where the method banks one) rides with it. This is what
    # a killed arm keeps.
    fin = np.load(os.path.join(rejected_run.out_dir, "twin_invert.npz"), allow_pickle=True)
    hit_final = [float(w) for w in np.asarray(fin["waypoints_hit"]).ravel()]
    assert "waypoints_hit" in rejected_run.ck.files, sorted(rejected_run.ck.files)
    hit_ck = [float(w) for w in np.asarray(rejected_run.ck["waypoints_hit"]).ravel()]
    assert hit_ck == hit_final, (hit_ck, hit_final)

    # ---- the `scope = control` lane: the same arm with the per-state store on and its scope
    # narrowed to the two most recently used controls. This arm rejects (the clause above), so it is
    # where the scope's rule is tested: the ratio test solved at the rejected trial (its own key),
    # and the products the inner solve then issues at the control must find the control's entries —
    # a most-recently-seen rule would have dropped them at the second trial's arrival and re-filled.
    # Every product after a rejection is served (the store's hits ≥ the rejections), the rejected
    # trials' entries are dropped (evictions ≥ 1), the path (J, ρ) is bitwise the default arm's and
    # no product spends a Newton step.
    res_c = run(
        rejected_run.case,
        str(tmp_path / "out_rejected_scope"),
        "--invert",
        "newton-cg",
        "--iters",
        "3",
        "--prior",
        "case",
        "--tr-radius",
        "32",
        "--max-cg",
        "8",
        "--node-kind",
        "primitive",
        "--resolve-products",
        "recomputed",
        "--linearization-retention",
        "per_state",
        "--linearization-scope",
        "control",
    )
    log_c = res_c["stdout"]
    rhos_c = [float(m) for m in re.findall(r"^newton-cg iter \d+: .*?rho ([-+\d.e]+)", log_c, re.M)]
    hv_c = re.findall(r"^\s+hv (\d+)\.(\d+): ([\d.]+) s \((\d+) newton\)", log_c, re.M)
    print(
        f"  scope=control: rhos {['%+.3g' % r for r in rhos_c]}; store hits "
        f"{int(res_c['lin_store_hits'])} evictions {int(res_c['lin_store_evictions'])} of "
        f"{int(res_c['lin_store_inserts'])} inserts; Hv newton {[x[3] for x in hv_c]}"
    )
    assert str(res_c["stack_fo_linearization_scope"]) == "control"
    assert rhos_c == rejected_run.rhos, (rhos_c, rejected_run.rhos)
    assert np.array_equal(
        np.asarray(res_c["history"])[:, 1], np.asarray(rejected_run.res["history"])[:, 1]
    )
    assert int(res_c["lin_store_hits"]) >= len(rejected_run.rejected) >= 1, (
        int(res_c["lin_store_hits"]),
        rejected_run.rejected,
    )
    assert not [x for x in hv_c if int(x[3]) != 0], hv_c
    # Newton-CG's trial is a forward solve alone (the ratio test), so a rejected trial never
    # issues a derivative call, never enters the scope's key list and inserts nothing: the
    # store holds the accepted controls' entries only and the scope has nothing to drop
    # (read 3 hits / 2 inserts / 0 drops on its first run — the control's entries survive the
    # two rejections, which is the claim; a drop is the Gauss–Newton pair's, below)
    assert int(res_c["lin_store_evictions"]) == 0, int(res_c["lin_store_evictions"])
    assert int(res_c["lin_store_inserts"]) == len([r for r in rejected_run.rhos if r >= 0.1]) + 1

    # ---- the gauss–newton pair, where the rejected trial does enter the list: under `shared`
    # the trial walk's gradient is an adjoint at the trial's key (its entries inserted), so a
    # most-recently-seen rule would drop the control's entries when the second trial arrived and
    # the inner solve's next products at the control would re-fill. Under the most-recently-used
    # rule the products after the rejection promote the control, the next trial drops the
    # Rejected trial's entries (≥ 1 drop), and every product is served (≥ 1 hit). Scored against
    # the same arm under `scope = all` (J's path bitwise, the ratio sequence identical; `all`
    # drops nothing). Coverage: the pair must reject at least once, asserted.
    gn = {}
    for scope in ("all", "control", "current"):
        gn[scope] = run(
            rejected_run.case,
            str(tmp_path / f"out_rejected_gn_{scope}"),
            "--invert",
            "gauss-newton",
            "--gn-forward",
            "shared",
            "--iters",
            "3",
            "--prior",
            "case",
            "--tr-radius",
            "32",
            "--max-cg",
            "8",
            "--node-kind",
            "primitive",
            "--linearization-retention",
            "per_state",
            "--linearization-scope",
            scope,
        )
    rhos_gn = {
        k: [
            float(m)
            for m in re.findall(r"^newton-cg iter \d+: .*?rho ([-+\d.e]+)", v["stdout"], re.M)
        ]
        for k, v in gn.items()
    }
    for k, v in gn.items():
        print(
            f"  gauss-newton scope={k}: rhos {['%+.3g' % r for r in rhos_gn[k]]}; store hits "
            f"{int(v['lin_store_hits'])} evictions {int(v['lin_store_evictions'])} of "
            f"{int(v['lin_store_inserts'])} inserts"
        )
    assert [r for r in rhos_gn["all"] if r < 0.1], (
        f"the Gauss–Newton pair rejected no step (rhos {rhos_gn['all']}) — the lane cannot fail"
    )
    assert rhos_gn["control"] == rhos_gn["all"], rhos_gn
    assert np.array_equal(
        np.asarray(gn["control"]["history"])[:, 1], np.asarray(gn["all"]["history"])[:, 1]
    ), "the control scope moved the path"
    assert int(gn["all"]["lin_store_evictions"]) == 0, int(gn["all"]["lin_store_evictions"])
    assert int(gn["control"]["lin_store_evictions"]) >= 1, "the rejected trial's entries stayed"
    assert int(gn["control"]["lin_store_hits"]) >= 1, "no product after a rejection was served"
    assert int(gn["control"]["lin_store_hits"]) == int(gn["all"]["lin_store_hits"]), (
        "the control scope dropped an entry a product then needed",
        int(gn["control"]["lin_store_hits"]),
        int(gn["all"]["lin_store_hits"]),
    )
    # `current` keeps one control: the rejected trial's backward sweep (a derivative call at the
    # trial) drops the control's entries, so the products that resume at the control re-fill them —
    # The rejection's price, shown rather than hidden: the path and the ratio sequence are bitwise
    # `all`'s (a re-fill is bitwise a serve), and the store's own counters state the price exactly:
    # every serve `current` does not make is one re-fill (an insert), and on this snapshot twin — a
    # control is one state — the store ends holding one entry, every other insert dropped. Measured:
    # `all` 3 hits / 3 inserts, `current` 0 hits / 6 inserts / 5 drops (each return to the control
    # after a trial's sweep)
    h_all, h_cur = int(gn["all"]["lin_store_hits"]), int(gn["current"]["lin_store_hits"])
    i_all, i_cur = int(gn["all"]["lin_store_inserts"]), int(gn["current"]["lin_store_inserts"])
    assert rhos_gn["current"] == rhos_gn["all"], rhos_gn
    assert np.array_equal(
        np.asarray(gn["current"]["history"])[:, 1], np.asarray(gn["all"]["history"])[:, 1]
    ), "the current scope moved the path"
    assert int(gn["current"]["lin_store_evictions"]) > int(gn["control"]["lin_store_evictions"])
    assert h_cur < h_all, (h_cur, h_all)
    assert i_cur == i_all + (h_all - h_cur), (i_cur, i_all, h_all, h_cur)
    assert int(gn["current"]["lin_store_evictions"]) == i_cur - 1, (
        int(gn["current"]["lin_store_evictions"]),
        i_cur,
    )
    assert hit_final, "coverage: the twin crossed no rung, so the clause measured nothing"
    for w in hit_final:
        key = f"waypoint_{str(w).replace('.', 'p')}"
        assert (
            f"{key}_z" in rejected_run.ck.files
            and rejected_run.ck[f"{key}_z"].shape == rejected_run.ck["z"].shape
        ), (
            key,
            sorted(rejected_run.ck.files),
        )
        assert np.array_equal(rejected_run.ck[f"{key}_z"], fin[f"{key}_z"]), key
        assert f"{key}_J" in rejected_run.ck.files and float(rejected_run.ck[f"{key}_J"]) <= w
    assert (
        "uv_final" in rejected_run.ck.files
        and rejected_run.ck["uv_final"].shape == fin["uv_final"].shape
    )


def run_the_annual_mean_velocity_and_a_surface_term_together(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Run the annual-mean velocity and a surface term together and assert both act.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    from netCDF4 import Dataset

    from jaxmali.inversion.observations import SURFACE_EPOCHS_FILE, VELOCITY_EPOCHS_FILE

    bundle = suite_bundle(BUNDLE)
    c1, c2 = str(tmp_path / "case1"), str(tmp_path / "case2")
    transient_twin_case(bundle, c1)
    two_year_twin_case(c1, c2)
    vel = os.path.join(c2, VELOCITY_EPOCHS_FILE)
    with Dataset(vel) as a:
        keep = {n: np.asarray(a[n][:])[:1] for n in a.variables}
        attrs = {k: a.getncattr(k) for k in a.ncattrs()}
    os.remove(vel)
    with Dataset(vel, "w") as d:
        d.createDimension("nEpochs", 1)
        d.createDimension("nCells", keep["observedSurfaceVelocityX"].shape[1])
        for n, v in cast("Any", keep.items()):
            dims = ("nEpochs", "nCells") if v.ndim == 2 else ("nEpochs",)
            d.createVariable(n, "f8" if v.ndim == 2 else "i4", dims)[:] = v
        for k, v in attrs.items():
            d.setncattr(k, v)
    with Dataset(os.path.join(c2, "landice_grid.nc")) as g:
        iced = np.asarray(g["thickness"][0, :]) > 0.0
    n = iced.size
    with Dataset(os.path.join(c2, SURFACE_EPOCHS_FILE), "w") as d:
        d.createDimension("nEpochs", 1)
        d.createDimension("nCells", n)
        for name, arr in (
            ("observedSurfaceElevationChange", np.where(iced, -1.0, 0.0)[None]),
            ("observedSurfaceElevationChangeError", np.ones((1, n))),
            ("observedSurfaceElevationValid", iced[None].astype(float)),
        ):
            d.createVariable(name, "f8", ("nEpochs", "nCells"))[:] = arr
        d.createVariable("epochOffsetYears", "i4", ("nEpochs",))[:] = [2]
        d.createVariable("epochYear", "i4", ("nEpochs",))[:] = [3]
        d.case_start_year = int(attrs["case_start_year"])
        d.source_files = "twin"
        d.source_sha256 = "0"
    common = ("--invert", "gauss-newton", "--prior", "case", "--node-kind", "primitive")
    res = run(
        c2,
        str(tmp_path / "o"),
        *common,
        "--iters",
        "2",
        "--step-capacity",
        "8",
        "--objective",
        "velocity+surface",
        "--epoch-operator",
        "annual_mean",
    )
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_annual_mean_with_surface.npz"),
        **{k: v for k, v in res.items() if k != "stdout"},
    )
    with open(str(tmp_path / "o" / "meta.txt")) as fh:
        meta = fh.read()
    assert "operator: gauss-newton (0 second-order call(s)" in res["stdout"], res["stdout"][-2000:]
    assert "objective: terms=velocity+surface" in meta and "epoch_operator=annual_mean" in meta
    assert str(res["epoch_operator"]) == "annual_mean"
    np.testing.assert_allclose(res["epoch_windows"], [[181 / 365, 1 + 181 / 365]], rtol=1e-12)
    print(f"\n  annual mean + surface: J {float(res['cost0']):.6e} -> {float(res['cost']):.6e}")
    assert float(res["cost"]) < float(res["cost0"]), (res["cost0"], res["cost"])
