"""The inversion on the production PATH — a synthetic twin, end to end.

**Why a twin.** An inversion of a real case answers whether the science is right; this answers
whether the code works, on a fixture that runs in a minute instead of an hour of 16 ranks. Every
plumbing defect — the control binding, the surface-velocity channel, the objective's shapes, the
metric's factorization, whether `--invert` actually reaches `model.run` — shows up here.
`tests/unit/test_inversion_objective.py`'s own docstring states the precedent; this is that shape
with the solver in the loop and the case read through `Model.from_case`.

**It RUNS the DRIVER as a subprocess, not as an import** (`examples/run_case.py`): that is what
makes the row a test of the command rather than of a function the command happens to call, and an
import graph cannot see this edge.

**The case is built from a staged BUNDLE**, because no staged bundle is a production case: they
carry a grid and a namelist and no `streams.landice`, which is exactly the distinction
`case_config_from_template` draws. The builder below adds the data half — the four required streams,
with the three ISMIP6 files synthetic and inert (`config_basal_mass_bal_float = 'none'` on this
bundle, so nothing consumes them; they exist because `Model.from_case` reads a case's whole data
half before it knows which parts the physics will use).
"""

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
from fo_inversion_arms import (
    read_the_rejected_steps_record_and_its_next_products,
    run_every_arm_and_read_its_newton_and_ksp_counts,
    run_gauss_newton_on_the_transient_twin,
    run_the_annual_mean_velocity_and_a_surface_term_together,
    run_the_forward_restart_from_a_saved_state,
    run_the_rank_0_and_rank_8_preconditioned_arms,
    run_the_transient_inversion_and_read_its_banked_points,
)
from fo_inversion_checks import (
    TWIN_GATE_PIN,
    assert_the_resumed_legs_trust_region_state,
    assert_the_store_spellings_products,
    the_arms_walks_banked_and_asserted,
    the_held_arms_fill_log,
    twin_gate_band,
    twin_gate_boots,
    twin_gate_counts,
    twin_gate_verdict,
)
from fo_inversion_runs import (
    assert_the_annual_mean_gradient_against_fd,
    the_banked_ratchet_and_its_candidate,
    the_twin_gate_cases_on_a_pinned_host,
    twin_gate_pair,
    twin_gate_print,
)
from fo_inversion_twins import (
    BUNDLE,
    DRIVER,
    REPO,
    TWIN_GATE_CANDIDATE,
    assert_the_first_visit_store_kept_the_path,
    bank_and_assert_the_arm_moved_toward_the_truth,
    build_twin_case,
    record_a_products_visit,
    run,
    transient_twin_case,
    two_year_twin_case,
    walk_record,
)

if TYPE_CHECKING:
    from re import Match
    from typing import Any

pytestmark = [pytest.mark.petsc]
pytest.importorskip("petsc4py")

# `assemblytruth_humboldt3km`, not dome2km, and the reason is measured. dome2km is 1026 floating
# cells of 1027 dynamic ones — a shelf with a single grounded cell 5.2 m from flotation and a
# uniform `muFriction` of 1e8 — and under the MALI-pinned hard GLP kernel its transpose diverges for
# Every cotangent (the refinement's true residual grows 1.04 -> 7.28 over 8 passes at the
# 200-iteration KSP cap) while the forward converges in 7 Newton / 27 KSP. It is also a fixture
# known to be fragile for this mg recipe. humboldt3km is the bundle every adjoint row already uses,
# it has real basal sliding, and a sliding inversion on a domain with one grounded cell would be
# measuring nothing anyway.


@pytest.mark.parametrize("method", ["lbfgs", "lbfgs-precond", "gauss-newton", "newton-cg"])
def test_the_production_path_INVERTS_a_synthetic_twin(
    suite_bundle: Callable[[str], str], tmp_path: Path, method: str
) -> None:
    """Four methods, one entry, and the entry is `Model.from_case`.

    Each arm runs `examples/run_case.py <case> --invert <method>` as a subprocess on a case whose
    "observations" are the model's own surface velocity at ``mu_true = 0.6 mu_prior``. Three clauses
    per arm:

    1. **it descends** — the banked `cost` is materially below `cost0`. A run that raised would have
       failed at the subprocess; a run that returned `cost == cost0` would mean the control never
       reached the solve (an identically-zero gradient reads as "converged at iteration 1");
    2. **it moves toward the twin's own field**, not merely downhill — the relative L2 distance from
       `mu_true` decreases from the prior's. This is the clause a sign error in the new
       surface-velocity adjoint channel fails, and descent alone would not catch it;
    3. **the budget is recorded** — `n_grad`, `n_hvp`, `n_neg_curvature` and the solve count,
       because methods are scored in gradient-equivalents and a method arm that does not say what it
       spent cannot be compared.

    The Hessian arms additionally assert they spent Hessian-vector products (`n_hvp > 0`), which is
    what distinguishes them from a first-order run that silently fell back.

    **The hessian arms run on the primitive node**: their product is `problem.hessian_operator`'s
    composed `jax.jvp` / `jax.vjp` / `jax.jvp(jax.grad(.))` of the cost through the velocity node,
    which the default node's `custom_vjp` cannot serve (no JVP rule) — the driver refuses it, and
    `test_a_HESSIAN_method_on_the_DEFAULT_node_is_REFUSED` says so.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
        method: The inversion method the arm runs.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    truth = build_twin_case(bundle, case, mu_factor=0.6)
    out_dir = str(tmp_path / f"out_{method.replace('-', '_')}")
    node = ("--node-kind", "primitive") if method in ("gauss-newton", "newton-cg") else ()
    res = run(case, out_dir, "--invert", method, "--iters", "6", "--prior", "case", *node)

    bank_and_assert_the_arm_moved_toward_the_truth(method, res, truth)
    if method in ("gauss-newton", "newton-cg"):
        assert int(res["n_hvp"]) > 0, (
            f"{method} spent no Hessian-vector products — it ran as a first-order method"
        )
        # The operator that ran, read off the arm: only the Newton product reaches the backend's
        # second-order operator, so the driver's first-product line and the meta's `second_order=`
        # are the positive control that a Newton-CG label ran Newton curvature — on a real inversion
        # the negative-curvature count cannot be (measured 0 in 73 outer steps), here it happens to
        # be in 2 of 6 steps
        newton = method == "newton-cg"
        op = re.findall(r"^  operator: (\S+) \((\d+) second-order", res["stdout"], re.M)
        assert op == [("newton" if newton else "gauss-newton", "1" if newton else "0")], op
        meta = open(os.path.join(out_dir, "meta.txt")).read()
        second = int(
            cast("Match[str]", re.search(r"^invert: .*\bsecond_order=(\d+)", meta, re.M))[1]
        )
        assert second == (int(res["n_hvp"]) if newton else 0), (second, int(res["n_hvp"]))
        # **An Hv costs no newton step**, which is the whole reason a trust-region CG is affordable:
        # the composed product's forward at `z` is a store hit or a 0-Newton solve at the root the
        # gradient established (the u* store, the threaded seed), and its tangent / adjoint /
        # adjoint-jvp ride the retained (J, PC). An operator that recomputes the linearization point
        # inside every Hv costs a full `model.run` per Hv, which on a real inversion stalls after
        # one outer iteration. A composed product issues `solve` calls that solve nothing, so
        # `solves < n_grad + n_hvp` cannot see that; the instrument is the heartbeat's own Newton
        # count, one line per Hv.
        hv_newton = [
            int(m)
            for m in re.findall(r"^\s+hv \d+\.\d+: [\d.]+ s \((\d+) newton\)", res["stdout"], re.M)
        ]
        assert len(hv_newton) == int(res["n_hvp"]), (len(hv_newton), int(res["n_hvp"]))
        assert max(hv_newton) == 0, (
            f"{method}: an Hv spent Newton steps ({hv_newton}) — its forward re-solved "
            "instead of serving the root the gradient established"
        )


def test_the_LOW_RANK_preconditioner_at_rank_ZERO_is_T_inv_BITWISE_and_at_rank_8_BANKS_its_spectrum(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The low-rank misfit Hessian, wired: two readings at zero solves on the twin.

    The low-rank misfit Hessian (`inversion/hessian.py`) is wired at the problem
    (`SurfaceVelocityProblem.low_rank_preconditioner`, its ``hvp`` the composed misfit product from
    a held linearization), and the driver passes the result as `fit_newton_cg`'s `precondition` in
    place of `T^-1`. Two clauses, each the falsifier its own construction names:

    1. The rank-0 limit is `T^-1`, bitwise through the DRIVER: an explicit
       `--hessian-lowrank 0 --hessian-lowrank-oversample 0` reaches the factorisation's ``m == 0``
       short circuit (`n_products` 0, no vectors) and the arm's `z`, its J history and its counts
       are BYTE-IDENTICAL to the plain arm's. A preconditioner path that moved the bits at rank 0
       would be a behaviour change dressed as an option.
    2. At rank 8 (oversample 10) the factorisation costs exactly 36 composed products, banks its
       generalized spectrum, and that spectrum straddles 1 — the prior's own scale, the falsifier:
       retained eigenvalues that never fall below 1 say the rank is too small here. The arm still
       descends and still moves toward the twin's field; the CG iterations per outer step under the
       low-rank metric against `T^-1`'s are printed, the reading a production-sized inversion takes.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_the_rank_0_and_rank_8_preconditioned_arms(suite_bundle, tmp_path)


def test_the_inversion_arm_REFUSES_a_hessian_method_on_a_transient(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Newton-CG on a trajectory is REFUSED by name, with its reason.

    Gauss–Newton's product is `jax.jvp` then `jax.vjp` of the driver's forward
    through the primitive node and RUNS on a transient
    (`test_the_inversion_arm_runs_GAUSS_NEWTON_on_a_TRANSIENT_through_its_EPOCH_observables`).
    Newton-CG stays refused for a different reason: its outer-count line is capped as STRUCTURAL on
    the snapshot and its transient product — the fused backward step per slot through the scan — has
    no measured arm.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    build_twin_case(bundle, case, mu_factor=0.6)
    # make it a 2-year transient
    p = os.path.join(case, "namelist.landice")
    text = (
        open(p)
        .read()
        .replace(
            "config_stop_time = '0001-01-01_00:00:00'", "config_stop_time = '0003-01-01_00:00:00'"
        )
    )
    assert "0003-01-01" in text, "the transient patch did not land"
    open(p, "w").write(text)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(REPO, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JAXMALI_FO_REPLICATED"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            DRIVER,
            case,
            "--out-dir",
            str(tmp_path / "o"),
            "--invert",
            "newton-cg",
            "--prior",
            "case",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=1200,
    )
    assert proc.returncode != 0, "Newton-CG ran on a transient case"
    out = proc.stdout + proc.stderr
    assert "newton-cg is not run on a transient" in out and "STRUCTURAL" in out, (
        f"refused for the wrong reason:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )
    # the stale reason is gone from the driver, for both methods
    with open(DRIVER) as fh:
        assert "a trajectory's reduced Hessian is not that object" not in fh.read()


def test_the_inversion_arm_runs_GAUSS_NEWTON_on_a_TRANSIENT_through_its_EPOCH_observables(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The lifted refusal's firing row.

    A 1-year transient twin at two steps per year
    (``config_max_adaptive_timestep`` 0.5 yr), observed at one epoch — the year-1 velocity, the
    close of forcing interval 0, whose seed was solved at the geometry the first step evolved (the
    twin's t0 velocity is not observed at all). So:

    1. **Gauss–newton RUNS on a transient**, its operator proved (the first product made no
       second-order call), the epoch set and each forward's live steps per interval banked;
    2. **It descends and moves toward the twin's field through the evolved observable**: the only
       data is a velocity downstream of a prognostic step, so a tangent or an adjoint that did not
       flow through the per-epoch return could not move ``mu`` toward the truth. The coverage is
       asserted first: the observed year-1 velocity differs from the t0 one;
    3. **The interval closure is checked, not assumed** — negative control: a step capacity of 1
       cannot close an interval that needs 2, the model's own post-flight skips under a trace, and
       the driver refuses on the host with the closure message.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_gauss_newton_on_the_transient_twin(suite_bundle, tmp_path)


def test_a_transient_inversion_BANKS_each_accepted_point_with_its_STATE_its_GRADIENT_and_its_MASKS(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The inversion's outputs, banked by the arm, read at 0 solves.

    ``--bank-state`` on the
    1-year transient twin (`transient_twin_case`: S = 2 live steps, one epoch at the close of
    interval 0), Gauss–Newton through the trust region, two steps:

    1. **Every accepted point is a file with its gradient**: one ``<tag>_point_<evaluation>.npz``
       per gradient walk (the start and each accepted step), its ``z`` the final bank's
       ``z_accepted`` row, its gradient finite and nonzero, the last one's the final bank's
       ``gradient_last``. The adjoint field is not banked (no diagnostic hook in the solver): the
       gradient is what an inversion study plots;
    2. **The MODEL state**: the end-of-window state in `ModelState.save`'s layout loads with
       `ModelState.load` and equals the point file's ``state_*``; the checkpoint carries it;
    3. **The masks are MALI's on the banked thickness**: a dynamic cell is thicker than
       ``config_dynamic_thickness``; recomputed from ``H_epochs`` at 0 solves they agree bitwise;
    4. **The schedule**: the live steps' dt sum to the one-year window, no step is longer than its
       CFL bound times the fraction (to the whole second), and the limiting edge the DRIVER computes
       (the argmin of dcEdge/|u|) is where the law's bound (`advective_cfl_max_dt`) is attained:
       ``0.5 dcEdge / |u|`` there, from the case's own ``dcEdge``, is the banked bound;
    5. **The annual mean is masked by coverage**: the twin's one window, ``[0.496, 1.496)``, is half
       outside its one-year run, so the banked annual mean is NaN — never the truncated mean the
       arithmetic would give — while the instant is finite;
    6. **Negative control — the flag is what BANKS**: the same arm without it writes no point file
       and no bank key, and its ``J`` path is the banked arm's to 1e-12 — the banked arm carries
       ``--radius-floor 0.01`` too, recorded in its meta, inert at radii >= 0.0625;
    7. ``trpo``'s composition through the driver;
    8. **The dynamic bit per state, TWO implementations**: the traced bit the walk banks
       (`extent.dynamic_fraction`, packed, t0 and after every live step) equals, at t0 and at the
       epoch instant, the host's `mali_masks` on the case's thickness and on ``H_epochs`` — bitwise;
       the point's flicker census is `flicker_census` of those rows; every trial walk wrote its
       flips against its point (``<tag>_trials.json`` and the final bank's ``trial_log``, one row
       each);
    9. **``trpo_capped`` THROUGH THE DRIVER**: ``shared`` walks, every solve's ``|p|`` within its
       radius, points banked;
    10. **The operator logs ride every point**: ``<tag>_oplog_ckpt.npz`` carries the final bank's
        linear-solve, walk and product logs as of the last point, each a prefix of the final bank's;
        the arm without ``--bank-state`` writes none.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_the_transient_inversion_and_read_its_banked_points(suite_bundle, tmp_path)


def test_a_RESTART_from_a_saved_point_state_CONTINUES_the_walk_at_its_year(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """A forward is a restart from the inversion's saved state.

    `--state0 <point state> --state0-years k` rebinds the case's model to start from a
    `ModelState.save` file at whole year k: the remaining intervals, the clock at k (forcing,
    records), the epochs after k compared at the close of interval (offset − k), and the case's own
    processes (the restore's t0 front is the case grid's). On the transient twin run two years:

    1. **It continues the walk**: the 1-year walk's saved end state, restarted at year 1 on the
       2-year case, reproduces the cold 2-year walk's year-2 epoch velocity, its thickness at the
       year-2 instant and its end state to the FO solve's convergence — measured 4.2e-13 / 6.7e-15
       relative, asserted ≤ 1e-9. Not bitwise, and why: a restart re-solves the startup velocity at
       its year (MALI's restart, `mpas_li_core.F:819`), so the year's first solve starts from a
       different iterate than the continuous walk's carried one; the schedule is identical;
    2. **The RECORD**: the restarted point file holds one epoch (year 2) and the meta's ``restart:``
       line names the state, the year and the remaining intervals;
    3. **Negative control** — the wrong state (the cold walk's year-2 end, restarted as year 1)
       differs from the cold walk's year 2 by more than 1e-6 relative: the gate sees which state it
       was handed;
    4. refused without ``--state0-years``.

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
    run(c2, str(tmp_path / "o_cold"), *common, *walk)
    run(c1, str(tmp_path / "o_one"), *common, *walk)
    state1 = str(tmp_path / "o_one" / "twin_point_000_state.npz")
    run(c2, str(tmp_path / "o_restart"), *common, *walk, "--state0", state1, "--state0-years", "1")
    cold_end = str(tmp_path / "o_cold" / "twin_point_000_state.npz")
    run(c2, str(tmp_path / "o_wrong"), *common, *walk, "--state0", cold_end, "--state0-years", "1")

    def point(d: str) -> dict:
        with np.load(str(tmp_path / d / "twin_point_000.npz"), allow_pickle=True) as f:
            return {k: f[k] for k in f.files}

    pc, pr, pw = point("o_cold"), point("o_restart"), point("o_wrong")

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(a)).max())

    got = {
        "uv": rel(pc["uv_instant"][1], pr["uv_instant"][0]),
        "H": rel(pc["H_epochs"][1], pr["H_epochs"][0]),
        "end_H": rel(pc["state_H"], pr["state_H"]),
        "end_u": rel(pc["state_u_edge"], pr["state_u_edge"]),
    }
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_twin_restart.json"), "w") as fh:
        json.dump({**got, "wrong_uv": rel(pc["uv_instant"][1], pw["uv_instant"][0])}, fh)
    # 1
    assert all(v <= 1e-9 for v in got.values()), got
    assert np.array_equal(pc["dts_years"][2:], pr["dts_years"]), (pc["dts_years"], pr["dts_years"])
    # 2
    assert pr["uv_instant"].shape[0] == 1 and list(pr["epoch_years"]) == [int(pc["epoch_years"][1])]
    with open(str(tmp_path / "o_restart" / "meta.txt")) as fh:
        line = [x for x in fh if x.startswith("restart:")]
    assert len(line) == 1 and "t0_years=1 intervals=1" in line[0] and state1 in line[0], line
    # 3 — negative control
    assert rel(pc["uv_instant"][1], pw["uv_instant"][0]) > 1e-6, "the wrong state read as right"
    # 4
    with pytest.raises(AssertionError, match="state0-years"):
        run(c2, str(tmp_path / "o_bad"), *common, *walk, "--state0", state1)


def test_a_FORWARD_RESTART_from_a_saved_state_CONTINUES_the_cold_forward_on_the_physical_clock(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The plain forward restarts as the inversion's walk does (the row above).

    `--state0 <state> --state0-years k` on the case's own model, the clock at k (forcing, records,
    no cold start). On the transient twin run two years:

    1. **It continues the cold forward**: the 1-year walk's saved end state, restarted at year 1 as
       a plain forward on the 2-year case, reproduces the cold 2-year forward's year-2 thickness
       record and its schedule after year 1, to the FO solve's convergence (asserted ≤ 1e-9, the row
       above's bar and reason: the restart re-solves the startup velocity at its year);
    2. **One frame**: the restarted bank's record times are physical — record 0 at the restart's
       year, then its closes ([1.0, 2.0]), where the cold forward's are [0.0, 1.0, 2.0];
    3. **Negative control** — the wrong state (the cold walk's year-2 end, restarted as year 1)
       differs from the cold forward's year 2 by more than 1e-6 relative;
    4. refused without ``--state0-years``, and with an opening (a restart's first step is the held
       one).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_the_forward_restart_from_a_saved_state(suite_bundle, tmp_path)


def test_a_transient_GAUSS_NEWTON_step_makes_ONE_walk_and_its_f_g_and_H_are_THAT_walks(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """One walk per control, one trajectory per step, and the rebuilds localised.

    On the 1-year
    transient twin (`transient_twin_case`: S = 2 live steps per forward), three iterations of
    Gauss–Newton under each ``--gn-forward`` spelling, counts EXACT:

    1. **One walk per control** — under ``shared`` every forward walk makes exactly S solves, the
       walks are the start and one per trial and nothing else, so an accepted step makes S solves;
       Negative control ``separate``: a trial, a gradient and a held linearization per accepted
       step, 3S solves;
    2. **The step's MODEL is one trajectory's** — under ``shared`` (i) the ``f`` the loop reads at
       an accepted control is bitwise the trial walk's ``J`` there (the gradient is read from the
       trial's walk, the same walk key), (ii) every product applies the push of the walk its
       gradient was transposed from, (iii) one walk per accepted step (clause 1). Negative control
       ``separate``: the gradient walk's ``J`` differs from the trial walk's at the same control
       (different starting seeds, different trajectories — the driver's declared path dependence)
       and no product applies its gradient's walk;
    3. **Measured: Every product rebuilds 2S − 2 linearizations** — the backend's own `memo_hit` per
       derivative call: the FO backend holds one linearization (`solver/fo/head.py`,
       `linearization_at`), a product is a tangent sweep 0 → S−1 then an adjoint sweep S−1 → 0, and
       only the two turnaround calls find the state held. **And the one in-layer switch does not
       Change the count**: under ``hold_across_sweeps`` — whose 96 MB bound holds every state here,
       its best case — the count is the same and the path bitwise; the store restores J inside each
       rebuild (the construct and the preconditioner are rebuilt regardless, `solve.py`'s
       `_restore_jacobian`). A change that removes the rebuilds turns clause 3 red;
    4. **Re-fills of J, EXACT**: fills and restores per product, and the re-fills of a state already
       filled at its control counted off the context's `fill_log`, each against the count the
       directed insert predicts (the clause's own comment);
    5. **The retention direction**: under the declared `first_visit` (`JAXMALI_FO_JAC_RETAIN`) with
       `hold_across_sweeps`, every fill is kept whatever its direction — the gradient sweep's guard
       fill at the θ-memo hit included — so every product is (fills, restores) = (0, 2S − 2), each
       state is filled exactly once per control, and the path is bitwise `refill`'s. Clause 4's
       `shared_hold` arm is its negative control.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    walked = the_arms_walks_banked_and_asserted(suite_bundle, tmp_path)

    # 4 — re-fills: "no derivative call re-fills J after its state's first fill at a control",
    # counted off the context's own `fill_log` (a fill assembles J, a restore reads it back from the
    # store). Under `shared` the first fill of every state at a control is the gradient's adjoint
    # sweep, inside the trial walk — a backward sweep, which never retains (the directed insert) —
    # and a memo hit inserts nothing, so the turnaround state 0 is never stored. Hence, exactly, per
    # product under `hold_across_sweeps` (S = 2): a control's first product fills S and restores 0
    # (its tangent re-fills states 1..S-1 and retains them; its A0 re-fills state 0), each later
    # product fills 1 (A0) and restores 2S - 3; under `refill` every product fills 2S - 2 and
    # restores nothing. So the re-fills per control are S + (k - 1) under the store, 2S - 2 per
    # product without it — not zero, and localised to code outside the one admitted change (the
    # bound): the retain is a forward tangent's and only after a fill.
    for name, first, later in (
        ("shared_hold", (walked.s_live, 0), (1, 2 * walked.s_live - 3)),
        ("shared", (2 * walked.s_live - 2, 0), (2 * walked.s_live - 2, 0)),
    ):
        _, _, pr = walk_record(walked.gn_arms.arms[name])
        seen, got, want = cast("tuple[set[Any], list[Any], list[Any]]", (set(), [], []))
        for p in pr:
            is_first = record_a_products_visit(got, p, seen)
            want.append(first if is_first else later)
        assert got == want, (name, got, want)
    fills, first_seen, refills = the_held_arms_fill_log(walked.gn_arms.arms)
    for f in fills:
        k = (f["key"], f["u"])
        if f["caller"] != "restore":
            refills += int(k in first_seen)
            first_seen.add(k)
    assert_the_first_visit_store_kept_the_path(
        fills, walked.hist, walked.gn_arms, refills, walked.s_live
    )
    _, _, pr_f = walk_record(walked.gn_arms.arms["shared_first"])
    assert_the_store_spellings_products(walked, pr_f)


def test_a_RESUMED_leg_carries_the_trust_regions_WHOLE_state_and_continues_where_it_stopped(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """**The whole-state resume**, on the S = 2 transient twin under `shared`.

    A transient arm runs in legs, and a resume from the controls alone costs (measured): leg 2's
    first step exited `forcing` at 2 products where leg 1's last two had exited `hybrid` at 30, the
    region restarted at its initial radius and the hybrid budget at no length. `fit_newton_cg`'s
    `on_step` writes the loop's state beside the checkpoint at every outer iteration and `--resume`
    (default `--resume-state carry`) hands it back. Three arms, one case: A, three steps straight;
    B1, two steps; B2, B1's checkpoint resumed for the third. EXACT: B2 starts at step 3
    (`resumed_from_step` 2) from the state B1's own record ends in (the sidecar is B1's final
    `trust_region_state`), ends at `n_iters` 3, and its final radius equals A's; its final improving
    history has a length and agrees with a entry for entry within the twin's path-dependence
    class (declared 1e-5 relative) — as does its own step's `J`. Negative control, the replaced
    behaviour (`--resume-state controls`): B3 resumes the same checkpoint with the controls alone —
    `resumed_from_step` 0, an improving history that forgot B1's steps — and the row asserts it is
    not B2 on those two counts.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    transient_twin_case(bundle, case)
    common = (
        "--invert",
        "gauss-newton",
        "--prior",
        "case",
        "--node-kind",
        "primitive",
        "--step-capacity",
        "8",
        "--gn-forward",
        "shared",
    )
    a = run(case, str(tmp_path / "o_a"), *common, "--iters", "3")
    b1 = run(case, str(tmp_path / "o_b1"), *common, "--iters", "2")
    ckpt = str(tmp_path / "o_b1" / "twin_invert_ckpt.npz")
    side = ckpt + ".state.json"
    assert os.path.exists(side), "the leg wrote no trust-region state beside its checkpoint"
    state_b1 = json.load(open(side))
    final_b1 = json.loads(str(b1["trust_region_state"]))
    assert state_b1 == final_b1, (state_b1, final_b1)
    assert state_b1["k"] == 2 and int(b1["n_iters"]) == 2, (state_b1, int(b1["n_iters"]))
    b2 = run(case, str(tmp_path / "o_b2"), *common, "--iters", "3", "--resume", ckpt)
    b3 = run(
        case,
        str(tmp_path / "o_b3"),
        *common,
        "--iters",
        "3",
        "--resume",
        ckpt,
        "--resume-state",
        "controls",
    )
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    for name, res in (("a", a), ("b1", b1), ("b2", b2), ("b3", b3)):
        np.savez(
            os.path.join(art, f"fo_twin_resume_{name}.npz"),
            **{k: v for k, v in res.items() if k != "stdout"},
        )
    assert_the_resumed_legs_trust_region_state(a, b2, b3, final_b1)


# ---- The twin gate: the transient twin's performance gate ----------------------------------------
# The candidate — the transient Gauss–Newton configuration that ships, as the driver flags and the
# environment it adds to the shipped defaults. A change that ships another configuration edits this
# and re-BANKS (`JAXMALI_TWIN_GATE_BANK`), one reading per change in the bank: reading 0
# (`9c882dc`): one walk per control, `{}`; reading 1, the retention direction: the J store held and
# every fill kept on its first visit, whatever the sweep's direction — the declaration a multi-walk
# caller makes. reading 2: the per-state linearization store, the backend's ARGUMENT — one walk per
# control and every product serving its states (no fill, no restore, no construct, no PC setup; the
# geometry and S recomputed), the J store at its default, the shipped configuration; no environment,
# so the shipped defaults and the candidate are one thing once the composition's default flips to
# it. reading 5: the same flags, read on the tree where the composition resolves what the store
# holds and for which controls (`study.linearization_store_for`: `lean` / `current` for the
# transient arm, the table's `all` / `all` for the snapshot arm) — the change is the code's, so the
# candidate's declaration does not move and the reading carries the store's counts
#: The replaced PATH, the earlier defaults pinned so a later default flip cannot move the control:
#: three walks per accepted step, every derivative call re-filling J, one held linearization. It
#: must read red.


#: The pin: the twin gate's driver children run under `taskset -c` on one L3 domain, CPU 0's, read
#: from the kernel, so the scheduler's placement is not a term of the denominator. The arm's meta
#: records the mask the child saw (`xla pool: … mask K`) and the reading asserts K is the pin's
#: count; the pin is banked with each reading, and a host whose CPU 0 sits in another L3 domain is
#: another kind of host, where the row skips. `JAXMALI_TWIN_GATE_PIN` sets another pin, and a
#: ratchet banked under another pin then refuses the candidate. The ratchet spans boots: three
#: repeats on one boot set a 1.1 % band, and one box's own session spread on one boot read
#: 0.1340-0.1381 on the product per state — the banked ceiling 0.1375 sat inside it, so the twin
#: gate failed a fraction of sessions on any tree. A ratchet's repeats must come from at least this
#: many boots (`JAXMALI_TWIN_GATE_BANK_APPEND` merges a second session's), so its band carries the
#: boot term.


@pytest.mark.timing
def test_the_transient_twins_per_step_and_per_state_costs_hold_the_SHIPPED_ratchet(
    suite_bundle: Callable[[str], str], tmp_path: Path, same_host_kind: Callable[..., None]
) -> None:
    """The twin gate, the transient inversion's performance gate.

    At np=1, on the S = 2 transient twin (`transient_twin_case`), `timing` (run serially, on a
    settled host of the bank's kind).

    One session is the candidate configuration (`TWIN_GATE_CANDIDATE`) on the transient twin beside
    the same session's snapshot twin. Each arm is read off the driver's own record
    (`twin_gate_reading`): per accepted step (wall, forward solves, Newton, KSP, evaluations, walks,
    products, inner CG), per product (fills / restores / rebuilds, KSP) and per state (product,
    linearization and walk walls), with the op-log segments (the linearization's split) as
    diagnosis.

    1. **Counts are EXACT** against the banked ratchet, both arms; 2. **Walls sit inside the BAND of
    the banked repeats** (`twin_gate_band`: at least two warm repeats on
       one settled boot, the band their own spread, set before any candidate is read), each a ratio
       to the session's snapshot per-step cost, so the host's speed and the boot cancel;
    3. **Negative control** — today's replaced path (`TWIN_GATE_REPLACED`: `separate` + `refill`)
    reads
       Red against the same ratchet on a count axis and on a wall axis, so the wall band can fire.

    **Banking** (`JAXMALI_TWIN_GATE_BANK=<n>`, n >= 2): one cold pair (recorded, not banked), then n
    warm pairs whose counts must agree exactly; the reading is written to the artifacts directory
    with its tree and boot and transcribed into `twin_gate.json`'s ``["gauss-newton"]["readings"]``
    — one reading per change, the last is the ratchet. Nothing is scored in that mode.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
        same_host_kind: Skips unless the host is the kind the row's bank was read on.
    """
    twin_gate_cases = the_twin_gate_cases_on_a_pinned_host(suite_bundle, tmp_path)
    if twin_gate_cases.n_bank:
        assert twin_gate_cases.n_bank >= 2, "a band needs at least two repeats"
        cold = twin_gate_pair(
            twin_gate_cases.cases, twin_gate_cases.root, TWIN_GATE_CANDIDATE, "cold"
        )
        repeats = [
            twin_gate_pair(
                twin_gate_cases.cases, twin_gate_cases.root, TWIN_GATE_CANDIDATE, f"r{i}"
            )
            for i in range(twin_gate_cases.n_bank)
        ]
        prior = os.environ.get("JAXMALI_TWIN_GATE_BANK_APPEND")
        if prior:
            # A second boot's session: the prior session's warm repeats are kept and this session's
            # appended — same candidate, same pin, the counts EXACT across both
            before = json.load(open(prior))
            assert before["candidate"] == TWIN_GATE_CANDIDATE, (
                before["candidate"],
                TWIN_GATE_CANDIDATE,
            )
            for r in before["repeats"]:
                assert r["transient"]["config"].get("pin") == TWIN_GATE_PIN, "another pin"
                for arm in ("snapshot", "transient"):
                    assert twin_gate_counts(r[arm]) == twin_gate_counts(repeats[0][arm]), (
                        f"{arm}: the prior session's counts differ from this one's"
                    )
            repeats = list(before["repeats"]) + repeats
        reading = {
            "candidate": TWIN_GATE_CANDIDATE,
            "commit": repeats[-1]["transient"]["commit"],
            "boot": sorted(twin_gate_boots(repeats)),
            "cpu": next(
                (ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if "model name" in ln),
                None,
            ),
            "cpus": os.cpu_count(),
            "cold": cold,
            "repeats": repeats,
        }
        with open(os.path.join(twin_gate_cases.art, "twin_gate_bank_reading.json"), "w") as fh:
            json.dump(reading, fh, indent=1)
        for i, r in enumerate([cold, *repeats]):
            twin_gate_print("cold" if i == 0 else f"repeat {i}", r)
        for r in repeats[1:]:
            for arm in ("snapshot", "transient"):
                assert twin_gate_counts(r[arm]) == twin_gate_counts(repeats[0][arm]), (
                    f"{arm}: the repeats' counts differ — np=1 is not deterministic here, and an "
                    "exact-count ratchet cannot be banked"
                )
        for q in repeats[0]["ratios"]:
            lo, hi, band = twin_gate_band([r["ratios"][q] for r in repeats])
            print(f"    band {q}: [{lo:.4f}, {hi:.4f}] band {band:.4f}")
        return

    banked_ratchet = the_banked_ratchet_and_its_candidate(
        twin_gate_cases.art, twin_gate_cases.cases, twin_gate_cases.root, same_host_kind
    )
    for q in banked_ratchet.ratchet["repeats"][0]["ratios"]:
        lo, hi, band = twin_gate_band([r["ratios"][q] for r in banked_ratchet.ratchet["repeats"]])
        print(
            f"    band {q}: [{lo:.4f}, {hi:.4f}] band {band:.4f} "
            f"-> candidate {banked_ratchet.cand['ratios'][q]:.4f}"
        )
    got = twin_gate_verdict(banked_ratchet.ratchet["repeats"], banked_ratchet.cand)
    assert not got, (
        f"twin gate RED against the ratchet banked at {banked_ratchet.ratchet['commit']}: {got}"
    )
    # 3 — the negative control reads red, on a count and a wall axis
    red = twin_gate_verdict(banked_ratchet.ratchet["repeats"], banked_ratchet.nc)
    axes = {a for a, _ in red}
    print(f"    replaced path's defects: {red}")
    assert {"counts", "wall"} <= axes, (
        f"the REPLACED path did not read red on both a count and a wall axis: {red}"
    )


def test_every_arm_reports_NEWTON_and_KSP_and_not_just_solves(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """Every arm reports its Newton and KSP counts beside its solves.

    A solve's cost is the newton steps inside it, and a method can move along that axis: loosening
    the forward's stopping tolerance is a Newton-step reduction by construction (the twin reads 104
    → 92), and smoothing the control makes the momentum solve better conditioned. An arm that
    reports `solves` alone makes the first invisible and leaves the second as an inference from wall
    clock.

    **And a gauss-newton or newton-CG Hv spends KSP iterations and no newton steps** — two linear
    solves on the retained (J, PC) — so an arm scored on Newton alone prices a Hessian method's
    entire inner loop at zero. The pair is the unit, which is the ratchet's own convention
    (`scaling_report --ratchet` scores s/Newton and the iteration counts together).

    Four clauses, on two arms chosen because they exercise different sides:

    1. every arm banks `newton`, `ksp`, `ksp_newton` and `ksp_linear`, and the split adds up;
    2. the per-evaluation `history` carries the cumulative counts, so J can be scored against any
       axis rather than against iterations alone — with the column names banked beside it;
    3. a first-order arm's non-SNES Krylov is its adjoints' — strictly positive, at least one
       transpose per gradient, and no tangent;
    4. a hessian arm spends both, and its `ksp_linear` is strictly positive — which is the number
       that would read zero if the Hv accounting were taken from `solve_log`, where the tangent and
       the transpose are invisible.

    **Clause 3 is not zero.** A first-order arm's adjoint is issued by the velocity node inside the
    jitted `value_and_grad`, not at the two sites the driver itself issues a tangent or a transpose
    (which an L-BFGS arm never reaches), so a driver-side counter reads `ksp_linear == 0` while an
    inversion arm's log counts **924** non-SNES Krylov iterations (measured). An assertion that a
    real quantity is zero reads as coverage and is anti-coverage. The counter is
    `FOSolveContext.linear_solve`, the one place every non-SNES Krylov solve passes.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_every_arm_and_read_its_newton_and_ksp_counts(suite_bundle, tmp_path)


def test_a_REJECTED_trust_region_step_costs_the_next_Hv_NO_velocity_solve(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The newton-CG Hv tail, gated where it lives.

    After a rejected step (the ratio test solved at the trial point and `FOBackend.solve` cleared
    the head's linearization memo), an Hv seeded from `be.last_seed`, the rejected trial's own root,
    re-establishes u*(z) with a full SNES solve inside the heartbeat (measured: 36.8 s against a 9.0
    median, 18 Newton). The driver's derivative closures seed from the linearization point's own
    root (`_guess`), captured on the first derivative call after each `observation_of(z)`.

    The instrument is the heartbeat'S own newton column, which records `u_star_at`'s miss-path solve
    (one that does not reads `(0 newton)` around a 20-step SNES solve). The negative control is the
    `be.last_seed` seeding, `guess=be.last_seed` injected at all three sites, the injection
    verified: it reads `(20 newton)`, and this row reads 0 on every Hv.

    Coverage: the arm must reject at least one step, or the row cannot fail — `JAXMALI_TR_RADIUS=32`
    on the twin rejects its first two (ρ −4.2e+05, −17.1) and accepts the third (ρ +0.81); a radius
    of 1e3 makes the first trial unsolvable (SNES −6) and the run aborts, which is the cost of a
    guard this row does not test.

    And the checkpoint carries the cost columns: a killed arm exists only as
    `<tag>_invert_ckpt.npz`, and a checkpoint of `z, cost, a_ref, method` cannot say what its
    descent cost. The same arm's checkpoint is read here for the history and the four counters.

    **The row RUNS `--resolve-products recomputed`, the spelling it gates.** Newton-CG's loop serves
    the re-solve after a rejection the rejected solve's own products (`study.TRUST_REGION_LOOP`),
    and on this fixture every step ends at its first CG iteration, so under the default the Hv after
    each rejection is never formed: the heartbeat reads 1 product for 3 steps and the row could see
    nothing of what it gates (measured). The claim — a product formed after a rejection costs no
    velocity solve — is the replaced spelling's, and the served spelling is gated bitwise against it
    by
    `test_optimize_methods.py::test_the_RE_SOLVE_after_a_REJECTION_is_SERVED_the_rejected_products_and_moves_nothing`.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    read_the_rejected_steps_record_and_its_next_products(suite_bundle, tmp_path)


def test_a_HESSIAN_method_on_the_DEFAULT_node_is_REFUSED(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The composed operator needs the primitive node, and the driver says so.

    `problem.hessian_operator` is `jax.jvp` of the forward and `jax.jvp(jax.grad(.))` of the cost
    through the velocity node; the default node's `custom_vjp` has no JVP rule, so on it the product
    cannot be formed — and a hand-assembled copy on the backend object would be a second seam. A
    Hessian method without `--node-kind primitive` is refused by name before any solve.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    build_twin_case(bundle, case, mu_factor=0.6)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(REPO, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JAXMALI_FO_REPLICATED"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            DRIVER,
            case,
            "--out-dir",
            str(tmp_path / "o"),
            "--invert",
            "newton-cg",
            "--prior",
            "case",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=1200,
    )
    assert proc.returncode != 0, "a Hessian method ran on the default node"
    assert "needs --node-kind primitive" in (proc.stdout + proc.stderr), (
        f"refused for the wrong reason:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )


def test_the_ANNUAL_MEAN_epoch_operators_gradient_agrees_with_FD_on_the_transient_twin(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The annual-mean operator's gradient, against central FD.

    On the S = 2 transient twin
    (`transient_twin_case`: humboldt, two steps of 0.5 yr), in process at production's composition
    (`Model.from_case(..., node_kind="primitive")`, the per-step `observe` hook — `model.py`
    untouched). The window ``[0.25, 1.0)`` opens mid-step, so the gradient flows through both slots'
    velocities with weights 1/3 and 2/3. The misfit is eq. 6's form against the twin's own year-1
    field; the direction is a seeded random field on ``log10 mu``. Asserted: the operator's coverage
    is 1.0, the two slots' velocities differ (the mean is not the instant), and the directional
    derivative agrees with central FD at eps = 1e-3 to 1e-4 relative.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    from jaxmali.model import Model

    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    truth = transient_twin_case(bundle, case)
    model = Model.from_case(case, backend="fo", node_kind="primitive")
    assert_the_annual_mean_gradient_against_fd(model, truth)


def test_the_ANNUAL_MEAN_velocity_and_a_SURFACE_term_run_TOGETHER_through_the_driver(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """**The lifted refusal's row**.

    The driver once refused the velocity's annual mean beside a surface term, never having run the
    pair. On the 2-year transient twin (`two_year_twin_case`) with one velocity epoch, year 1,
    whose July–June window ``[181/365, 1 + 181/365)`` lies inside the run, and one surface epoch at
    the second interval's close (a 1 m thinning, 1 m error, every iced cell):
    `--objective velocity+surface --epoch-operator annual_mean` runs Gauss–Newton through the driver
    — its operator proved, both terms in the arm's record, the annual mean's windows banked — and
    descends. Can FAIL: a refusal left in place, an observable whose two terms do not compose (a
    shape or a support channel one term's operator does not read).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    run_the_annual_mean_velocity_and_a_surface_term_together(suite_bundle, tmp_path)
