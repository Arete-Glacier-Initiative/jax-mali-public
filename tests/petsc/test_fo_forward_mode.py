"""Forward mode through the seam on the FO solver.

The engine's primitive node (`solver/diagnostic.py`, `node_kind="primitive"`) over the real
`FOBackend`: the tangent and the HVP, which raise through the traced scan on the default node
(*"can't apply forward-mode autodiff (jvp) to a custom_vjp function"*, *"Pure callbacks do not
support JVP"*), compose on the primitive one. The rows hold three gates (their numbers key the
comments below):

* **gate 3, fidelity of the composed paths** — on humboldt3km with all five parameters live, the
  composed `jax.jvp` against `FOBackend.tangent` (1e-12), the composed `jax.jvp(jax.grad(<w, u>))`
  against `FOBackend.hvp` (1e-10), and a misfit's HVP against the backend's two linear pieces —
  `hvp` at the fixed cotangent plus `adjoint` at the cotangent's tangent — which is the
  Gauss–Newton half the standalone operator never computes;
* **gate 4, no duplicate forward** — the composed tangent spends zero forward solves at the
  established state (the backend's memo, hit by construction: the tangent follows the solve in the
  same program), PCSetUp is 1 per Newton solve and 0 for the tangent and the two transposes; the
  negative control evicts the memo and the standalone tangent re-converges;
* **gate 6, the capability** — on the mismipplus 8 km rig, 3 composed steps: the default node
  raises both banked strings (0 solves), the primitive node's `jax.jvp` runs and matches central FD
  of the objective, its `jax.jvp(jax.grad)` runs and matches central FD of the gradient, its
  `jax.grad` is bitwise the default node's, and the host is counted per composition.

Every measured number is banked to `$JAXMALI_ARTIFACTS_DIR` before the asserts.
"""

import os
import time
import types
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_forward_mode_checks import (
    DIRECTION_SEED,
    HUM,
    MISMIP_BUNDLE,
    RIG_DT_YEARS,
    RIG_STEPS,
    TRACED_NAMES,
    assert_the_composed_products_in_their_bands,
    assert_the_host_calls_and_the_eviction_control,
    bank_artifact,
    evict_the_memo_and_count_the_tangents_newton,
    lane_of,
    max_rel,
    norm_rel_of,
    objective_of,
    the_central_fd_of_the_objective,
    the_composed_and_direct_tangents_counted,
    the_hvps_at_a_fixed_seed_and_of_a_misfit,
    the_lanes_arms_and_their_central_fd,
    the_lanes_misses_and_schedule_motion,
    the_misfits_hvp_from_the_backends_two_pieces,
    the_retention_expectations_held_on_the_jvp,
    the_rigs_objectives_on_both_node_kinds,
)

from jaxmali.reference import pin_mali_config as _pin_mali_config
from jaxmali.reference import pin_mali_modes as _pin_mali_modes

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Any

    from jaxmali.model import Trajectory
    from jaxmali.solver.fo.head import FOBackend

pytestmark = pytest.mark.petsc


@pytest.fixture(scope="module")
def hum(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """humboldt3km.

    The FO backend at 1e-7 (the FD rows' tolerance, not the deck's), MALI's modes pinned, the mesh
    from the bundle's own grid, and one FOSolver of each node kind over the same backend.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Yields:
        ``be``, ``mesh``, ``theta`` and the ``primitive`` and ``default`` solvers, by name.
    """
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    root = suite_bundle(HUM)
    be = FOBackend(root, norm_f_scaled_tol=1.0e-7)
    be.static = _pin_mali_modes(be.static)
    mesh = load_mpas_mesh(os.path.join(root, "landice_grid.nc"))
    theta = be.theta(None)
    yield dict(
        be=be,
        mesh=mesh,
        theta=theta,
        primitive=FOSolver(be, node_kind="primitive"),
        default=FOSolver(be),
    )
    be.close()


def test_the_composed_tangent_and_hvp_ARE_the_backends_operators_and_cost_no_extra_forward(
    hum: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gates 3 and 4 on humboldt3km, five parameters live.

    Args:
        hum: The humboldt3km fixture (`hum`).
        monkeypatch: pytest's patcher, which installs the Newton-solve counter.
    """
    tangents_counted = the_composed_and_direct_tangents_counted(hum, monkeypatch)

    seeded_hvps = the_hvps_at_a_fixed_seed_and_of_a_misfit(
        tangents_counted.J_lin,
        tangents_counted.cold_primal,
        tangents_counted.hum_rig,
        tangents_counted.w_file,
    )
    Hv_mis_direct = the_misfits_hvp_from_the_backends_two_pieces(
        tangents_counted.du_direct,
        tangents_counted.cold_primal,
        tangents_counted.hum_rig,
        seeded_hvps.obs,
    )

    # ---- the negative control for gate 4: evict the memo and hand no guess — the
    # tangent must re-converge from zero (a converged guess would be adopted at 0
    # Newton by the premise check, which is the established-state path, not a control)
    newton_after_eviction, newton_steps_nc = evict_the_memo_and_count_the_tangents_newton(
        tangents_counted.hum_rig.be,
        tangents_counted.cold_primal.counts,
        tangents_counted.cold_primal.fields,
        tangents_counted.cold_primal.v_dict,
    )

    tan_rel = max_rel(tangents_counted.composed_jvp.du_edge, tangents_counted.du_direct)
    seed_rel = max_rel(tangents_counted.composed_jvp.dseed, tangents_counted.dseed_direct)
    g_rel = max(
        max_rel(g, seeded_hvps.g_direct[n])
        for g, n in zip(seeded_hvps.composed_hvp.g_lin, TRACED_NAMES)
    )
    hv_rel = max(
        max_rel(h, seeded_hvps.Hv_direct[n])
        for h, n in zip(seeded_hvps.composed_hvp.Hv_lin, TRACED_NAMES)
    )
    hv_mis_rel = max(max_rel(h, Hv_mis_direct[n]) for h, n in zip(seeded_hvps.Hv_mis, TRACED_NAMES))
    bank_artifact(
        f"fo_forward_mode_composed_vs_backend_{HUM}.npz",
        du_edge=np.asarray(tangents_counted.composed_jvp.du_edge),
        du_direct=tangents_counted.du_direct,
        dseed=np.asarray(tangents_counted.composed_jvp.dseed),
        dseed_direct=tangents_counted.dseed_direct,
        g_lin=np.concatenate([np.asarray(g).ravel() for g in seeded_hvps.composed_hvp.g_lin]),
        g_direct=np.concatenate(
            [np.asarray(seeded_hvps.g_direct[n]).ravel() for n in TRACED_NAMES]
        ),
        hv_lin=np.concatenate([np.asarray(h).ravel() for h in seeded_hvps.composed_hvp.Hv_lin]),
        hv_direct=np.concatenate(
            [np.asarray(seeded_hvps.Hv_direct[n]).ravel() for n in TRACED_NAMES]
        ),
        hv_misfit=np.concatenate([np.asarray(h).ravel() for h in seeded_hvps.Hv_mis]),
        hv_misfit_direct=np.concatenate(
            [np.asarray(Hv_mis_direct[n]).ravel() for n in TRACED_NAMES]
        ),
        tan_rel=tan_rel,
        seed_rel=seed_rel,
        g_rel=g_rel,
        hv_rel=hv_rel,
        hv_mis_rel=hv_mis_rel,
        newton_solves_primal=tangents_counted.cold_primal.n_solve_ref,
        newton_solves_in_jvp=tangents_counted.newton_in_jvp,
        newton_solves_in_direct_tangent=tangents_counted.direct_tangent.newton_in_direct,
        newton_solves_in_hvp=seeded_hvps.newton_in_hvp,
        newton_solves_in_misfit_hvp=seeded_hvps.newton_in_misfit,
        newton_solves_after_eviction=newton_after_eviction,
        newton_steps_after_eviction=newton_steps_nc,
        pcsetup_in_jvp=-1 if tangents_counted.pc_in_jvp is None else tangents_counted.pc_in_jvp,
        pcsetup_in_hvp=-1 if seeded_hvps.pc_in_hvp is None else seeded_hvps.pc_in_hvp,
        pcsetup_primal_solve=-1
        if tangents_counted.cold_primal.pc_primal is None
        else tangents_counted.cold_primal.pc_primal,
        pcsetup_first_derivative=-1
        if tangents_counted.pc_first_derivative is None
        else tangents_counted.pc_first_derivative,
        first_vs_repeat=tangents_counted.first_vs_repeat,
        pcsetup_direct_repeat=-1
        if tangents_counted.direct_tangent.pc_in_direct_repeat is None
        else tangents_counted.direct_tangent.pc_in_direct_repeat,
        calls_lin=np.array(seeded_hvps.calls_lin),
        calls_misfit=np.array(seeded_hvps.calls_mis),
        wall_jvp=tangents_counted.composed_jvp.wall_jvp,
        wall_direct_tangent=tangents_counted.direct_tangent.wall_direct,
        tan_segments=np.array(
            [
                tangents_counted.direct_tangent.tan_segments.get(k, np.nan)
                for k in ("jvp", "linear", "output_jvp")
            ]
        ),
        live=np.array(tangents_counted.hum_rig.live),
    )
    print(
        f"\ncomposed-vs-backend [{HUM}, live={len(tangents_counted.hum_rig.live)}]: tangent "
        f"{tan_rel:.3e} (seed channel {seed_rel:.3e}); grad {g_rel:.3e}; HVP(fixed seed) "
        f"{hv_rel:.3e}; HVP(misfit) {hv_mis_rel:.3e}; Newton solves — primal "
        f"{tangents_counted.cold_primal.n_solve_ref}, in jvp {tangents_counted.newton_in_jvp}, "
        f"direct tangent {tangents_counted.direct_tangent.newton_in_direct}, in jvp(grad) "
        f"{seeded_hvps.newton_in_hvp} / {seeded_hvps.newton_in_misfit}, after eviction "
        f"{newton_after_eviction} ({newton_steps_nc} steps); PCSetUp primal "
        f"{tangents_counted.cold_primal.pc_primal} + first derivative "
        f"{tangents_counted.pc_first_derivative}, in jvp {tangents_counted.pc_in_jvp}, in "
        f"jvp(grad) {seeded_hvps.pc_in_hvp}, direct repeat "
        f"{tangents_counted.direct_tangent.pc_in_direct_repeat}; host calls (tangent, adjoint, "
        f"hvp) fixed-seed {seeded_hvps.calls_lin} misfit {seeded_hvps.calls_mis}; jvp wall "
        f"{tangents_counted.composed_jvp.wall_jvp:.3f}s vs direct tangent "
        f"{tangents_counted.direct_tangent.wall_direct:.3f}s (segments "
        f"{tangents_counted.direct_tangent.tan_segments}); first-vs-repeat tangent "
        f"{tangents_counted.first_vs_repeat:.3e}"
    )

    # gate 3
    assert_the_composed_products_in_their_bands(g_rel, hv_mis_rel, hv_rel, seed_rel, tan_rel)
    # gate 4: the composed tangent spends no forward solve beyond the primal it follows. And that
    # primal is served: the standalone tangent above retained the root at this (state, start), so
    # each composed program's one forward call reads `where: "store"` at 0 Newton and its setups are
    # the first derivative's alone. Under `resolve` (the replaced spelling) it is exactly one cold
    # solve.
    from jaxmali.solver.fo.solve import store_install

    derivative_setups_inside, expect_where, primal = the_retention_expectations_held_on_the_jvp(
        tangents_counted.cold_primal.n_solve_ref,
        tangents_counted.direct_tangent.newton_in_direct,
        tangents_counted.newton_in_jvp,
        tangents_counted.pc_first_derivative,
        tangents_counted.where_jvp,
    )
    assert seeded_hvps.where_hvp == expect_where and seeded_hvps.where_mis == expect_where, (
        seeded_hvps.where_hvp,
        seeded_hvps.where_mis,
    )
    assert seeded_hvps.newton_in_hvp == primal and seeded_hvps.newton_in_misfit == primal, (
        seeded_hvps.newton_in_hvp,
        seeded_hvps.newton_in_misfit,
    )
    if tangents_counted.cold_primal.pc_primal is not None:
        # C3's criterion one composition up: the setups inside a composed program are
        # the primal'S own (identical cold solve, identical count — none when served)
        # plus the one the first derivative solve at a fresh state pays standalone —
        # none when the served hit leaves the linearization in place; the tangent, the
        # transposes and the HVP add nothing beyond it, and the direct repeat adds 0
        assert tangents_counted.pc_first_derivative == 1, tangents_counted.pc_first_derivative
        assert tangents_counted.newton_in_first_tangent == 0, (
            tangents_counted.newton_in_first_tangent
        )
        assert (
            tangents_counted.pc_in_jvp
            == primal * tangents_counted.cold_primal.pc_primal + derivative_setups_inside
        ), (
            tangents_counted.pc_in_jvp,
            tangents_counted.cold_primal.pc_primal,
            store_install(),
        )
        assert (
            seeded_hvps.pc_in_hvp
            == primal * tangents_counted.cold_primal.pc_primal + derivative_setups_inside
        ), (
            seeded_hvps.pc_in_hvp,
            tangents_counted.cold_primal.pc_primal,
            store_install(),
        )
        assert tangents_counted.direct_tangent.pc_in_direct_repeat == 0, (
            tangents_counted.direct_tangent.pc_in_direct_repeat
        )
    # the host calls (tangent, adjoint, hvp): at a fixed seed the forward tangent is dead code (the
    # cotangent's tangent is a symbolic zero) and JAX removes it, so the composed HVP costs exactly
    # the standalone operator — one fused call, counted as one adjoint and one hvp because it is
    # both halves; the misfit's cotangent moves, so its du is live (one tangent) and the cotangent's
    # tangent rides the same fused call's second transpose (the Gauss-Newton half)
    assert_the_host_calls_and_the_eviction_control(
        seeded_hvps.calls_lin, seeded_hvps.calls_mis, newton_after_eviction
    )


@pytest.fixture(scope="module")
def rig(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """The mismipplus 8 km rig: its mesh, pinned configuration, FO backend and both node kinds.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Yields:
        ``mesh``, ``cfg``, ``be`` and the ``primitive`` and ``default`` solvers, by name.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    root = suite_bundle(MISMIP_BUNDLE)
    run = os.path.join(root, *REGISTRY[MISMIP_BUNDLE].run_subdir.split("/"))
    if not os.path.exists(os.path.join(run, "landice_grid.nc")):
        pytest.skip(f"{MISMIP_BUNDLE} not staged: no landice_grid.nc at {run}")
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = _pin_mali_config(config_from_template(run))
    be = FOBackend(run, norm_f_scaled_tol=1.0e-7)
    be.static = _pin_mali_modes(be.static)
    yield dict(
        mesh=mesh,
        cfg=cfg,
        be=be,
        primitive=FOSolver(be, node_kind="primitive"),
        default=FOSolver(be),
    )
    be.close()


def test_jvp_and_jvp_of_grad_RUN_through_the_composed_transient_and_match_central_FD(
    rig: dict,
) -> None:
    """Gate 6 on the mismipplus 8 km rig, 3 composed steps.

    And the variant lanes, the fixed-dt lane and the through lane, both on a schedule the CFL sets
    (`lane_of`): the same three derivative routes through the adaptive scan with ``dt_fixed`` at the
    rule's n, and with ``dt_derivative="through"`` against central FD of the unfloored forward with
    its schedule free; what lets each fail, asserted.

    Args:
        rig: The mismipplus 8 km rig (`rig`).
    """
    plain_walks = _the_plain_walks_routes_asserted_and_the_held_lane(rig)
    for kind in ("fixed", "through"):
        lane_objective = _the_lane_objective_and_its_fd_context(
            kind, plain_walks.rig_objectives.mu0, rig, plain_walks.held_lane.unfloored
        )
        if kind == "fixed":
            base_l, eb, em, ep, mu_c, shift, tm, tp, w = _the_fixed_lanes_walks_and_limiting_edges(
                lane_objective.ctx,
                plain_walks.held_lane.edges_of,
                plain_walks.rig_objectives.mu0,
                lane_objective.obj_l,
                plain_walks.scan_refusals.v,
            )
        else:
            # 0.1 v: the HVP's central difference of the gradient truncates as the probe squared
            # — M 2.07e-4 / 5.29e-5 / 2.10e-7 at 0.3 / 0.1 / 0.03 of v, J's at 1.0e-7 / 1.6e-8 /
            # 5.3e-10 — so 0.1 v sits under the row's 1e-4
            w = 0.1 * plain_walks.scan_refusals.v
            found = False
            with lane_objective.ctx:
                for shift in (1, 2, 3):
                    mu_c = plain_walks.rig_objectives.mu0 + shift * plain_walks.scan_refusals.v
                    base_l = lane_objective.obj_l.walk(mu_c)
                    tp, tm = (
                        lane_objective.obj_l.walk(mu_c + w),
                        lane_objective.obj_l.walk(mu_c - w),
                    )
                    eb, ep, em = (
                        plain_walks.held_lane.edges_of(base_l),
                        plain_walks.held_lane.edges_of(tp),
                        plain_walks.held_lane.edges_of(tm),
                    )
                    same = (
                        ep.shape == eb.shape
                        and em.shape == eb.shape
                        and np.array_equal(ep, eb)
                        and np.array_equal(em, eb)
                        and len(set(eb.tolist())) == 1
                    )
                    print(
                        f"  through lane census at mu0 + {shift} v: base {eb.tolist()}, + "
                        f"{ep.tolist()}, - {em.tolist()} -> {'one edge' if same else 'a tie'}"
                    )
                    if same:
                        found = True
                        break
            assert found, "no control within 3 v of the rig's keeps one limiting edge under 0.3 v"
        _record_and_assert_the_lane(
            kind, lane_objective, plain_walks, (base_l, tp, tm, eb, ep, em), (mu_c, shift, w)
        )


def _record_and_assert_the_lane(
    kind: str,
    lane_objective: types.SimpleNamespace,
    plain_walks: types.SimpleNamespace,
    arms: tuple,
    at: tuple,
) -> None:
    """Bank, print and assert one variant lane's routes against its central differences.

    Args:
        kind: The lane: ``"fixed"`` or ``"through"``.
        lane_objective: What :func:`_the_lane_objective_and_its_fd_context` hands on.
        plain_walks: What :func:`_the_plain_walks_routes_asserted_and_the_held_lane` hands on.
        arms: ``(base_l, tp, tm, eb, ep, em)``: the lane's base walk and its plus and minus arms,
            and the limiting edges of each.
        at: ``(mu_c, shift, w)``: the control the lane differentiates at, its offset from mu0 in
            directions, and the FD step.
    """
    lane_arms = the_lanes_arms_and_their_central_fd(arms, at, lane_objective)
    lane_routes = _the_lanes_routes_counted_and_the_held_gradient(
        lane_arms.mu_c, lane_objective, plain_walks, lane_arms.shift, lane_arms.w
    )
    sp, sm, sb = (
        plain_walks.held_lane.sched_of(lane_arms.tp),
        plain_walks.held_lane.sched_of(lane_arms.tm),
        plain_walks.held_lane.sched_of(lane_arms.base_l),
    )
    switched = sorted(
        {
            int(x)
            for x in np.concatenate([lane_arms.ep, lane_arms.em])
            if x not in set(lane_arms.eb.tolist())
        }
    )
    lane_misses = the_lanes_misses_and_schedule_motion(
        lane_arms.lane_fd, lane_routes, sm, sp, lane_arms.w
    )
    m = int(np.asarray(lane_arms.base_l.live).sum())
    plain_walks.held_lane.out[kind] = dict(
        n=lane_objective.n_l,
        dt_s=lane_objective.dt_l,
        proposal_s=lane_objective.prop_l,
        steps=m,
        fd=lane_arms.lane_fd.fd_l,
        jvp=float(lane_routes.dJ_l),
        jvp_rel=lane_misses.jvp_rel_l,
        gv_rel=lane_misses.gv_rel_l,
        hvp_M=lane_misses.hvp_M_l,
        held_rel=lane_misses.held_rel_l,
        moved_s=lane_misses.moved_s,
        side=lane_misses.side,
        shift=lane_arms.shift,
        switched=switched,
        calls=(lane_routes.calls_grad_l, lane_routes.calls_jvp_l, lane_routes.calls_hvp_l),
    )
    bank_artifact(
        f"fo_forward_mode_transient_{MISMIP_BUNDLE}_{kind}_lane.npz",
        g=lane_routes.g_l,
        g_held=plain_walks.held_lane.g_held,
        dJ=float(lane_routes.dJ_l),
        fd=lane_arms.lane_fd.fd_l,
        J0=float(lane_routes.J0_l),
        jvp_rel=lane_misses.jvp_rel_l,
        gv_rel=lane_misses.gv_rel_l,
        Hv=np.asarray(lane_routes.Hv_l),
        Hv_fd=lane_arms.lane_fd.Hv_fd_l,
        hvp_M=lane_misses.hvp_M_l,
        held_rel=lane_misses.held_rel_l,
        n=lane_objective.n_l,
        dt_s=lane_objective.dt_l,
        proposal_s=lane_objective.prop_l,
        schedule_base_s=sb * 31536000.0,
        schedule_held_s=plain_walks.held_lane.sched_held * 31536000.0,
        schedule_plus_s=sp * 31536000.0,
        schedule_minus_s=sm * 31536000.0,
        edges_base=lane_arms.eb,
        edges_plus=lane_arms.ep,
        edges_minus=lane_arms.em,
        fd_side=np.array([lane_misses.side]),
        control_shift=np.array([lane_arms.shift]),
        w=np.asarray(lane_arms.w),
        calls_grad=np.array(lane_routes.calls_grad_l),
        calls_jvp=np.array(lane_routes.calls_jvp_l),
        calls_hvp=np.array(lane_routes.calls_hvp_l),
    )
    print(
        f"  {kind.upper()} lane (CFL-set: start proposal {lane_objective.prop_l:.0f} s, n "
        f"{lane_objective.n_l}, dt {lane_objective.dt_l:.0f} s; {m} live steps, held schedule "
        f"{[round(float(x) * 365, 2) for x in plain_walks.held_lane.sched_held]} d, lane base "
        f"{[round(float(x) * 365, 2) for x in sb]} d): jvp {float(lane_routes.dJ_l):.9e} vs FD "
        f"{lane_arms.lane_fd.fd_l:.9e} (rel {lane_misses.jvp_rel_l:.3e}; <g, v> rel "
        f"{lane_misses.gv_rel_l:.3e}); HVP M {lane_misses.hvp_M_l:.3e}; the HELD gradient against "
        f"the same FD rel {lane_misses.held_rel_l:.3e}; FD arms moved the schedule by "
        f"{lane_misses.moved_s:.0f} s; at mu0 + {lane_arms.shift} v with probe "
        f"{0.1 if lane_arms.shift else 1.0} v, limiting edge {sorted(set(lane_arms.eb.tolist()))}"
        f"{', an arm switches it to ' + str(switched) if switched else ''}; host grad "
        f"{lane_routes.calls_grad_l}, jvp {lane_routes.calls_jvp_l}, jvp(grad) "
        f"{lane_routes.calls_hvp_l}"
    )
    _assert_the_lanes_host_calls_per_live_step(
        lane_routes.calls_grad_l, lane_routes.calls_hvp_l, lane_routes.calls_jvp_l, kind, m
    )
    assert sp.shape == sm.shape, (kind, sp.shape, sm.shape)
    if kind == "fixed":
        # the fixed schedule: equal steps, the same on both arms, and not the CFL's
        assert m == RIG_STEPS * lane_objective.n_l and np.array_equal(sp, sm), (
            m,
            lane_objective.n_l,
        )
        assert sb.shape != plain_walks.held_lane.sched_held.shape or not np.allclose(
            sb, plain_walks.held_lane.sched_held, rtol=1e-6
        ), (
            sb,
            plain_walks.held_lane.sched_held,
        )
    else:
        # the through lane: one limiting edge on the base and both arms (asserted above), the
        # probe moves the unfloored schedule, and the held derivative at the same fraction
        # misses the free FD by more than 100x the through one does
        _assert_the_through_lane_can_fail(
            lane_arms.eb,
            lane_misses.held_rel_l,
            lane_misses.jvp_rel_l,
            lane_misses.moved_s,
            switched,
        )
    assert lane_misses.jvp_rel_l < 1e-5, (
        kind,
        float(lane_routes.dJ_l),
        lane_arms.lane_fd.fd_l,
        lane_misses.jvp_rel_l,
    )
    assert lane_misses.gv_rel_l < 1e-8, (kind, lane_misses.gv_rel_l)
    assert np.isfinite(lane_routes.Hv_l).all() and lane_misses.hvp_M_l < 1e-4, (
        kind,
        lane_misses.hvp_M_l,
    )


def _the_lanes_routes_counted_and_the_held_gradient(
    mu_c: jax.Array,
    lane_objective: types.SimpleNamespace,
    plain_walks: types.SimpleNamespace,
    shift: int,
    w: jax.Array,
) -> types.SimpleNamespace:
    """The lane's gradient, tangent and HVP with their host calls, and the held gradient.

    Args:
        mu_c: The control the lane differentiates at.
        lane_objective: What :func:`_the_lane_objective_and_its_fd_context` hands on.
        plain_walks: What :func:`_the_plain_walks_routes_asserted_and_the_held_lane` hands on.
        shift: The control's offset from mu0, in directions (0 on the fixed lane).
        w: The lane's FD step.

    Returns:
        ``Hv_l``, ``J0_l``, ``calls_grad_l``, ``calls_hvp_l``, ``calls_jvp_l``, ``dJ_l``,
        ``g_held_c``, ``g_l``, by name.
    """
    Hv_l, J0_l, c0, calls_grad_l, calls_jvp_l, dJ_l, g_l = (
        _the_lanes_gradient_tangent_and_hvp_counted(
            plain_walks.scan_refusals.census,
            plain_walks.scan_refusals.delta,
            mu_c,
            lane_objective.obj_l,
            w,
        )
    )
    calls_hvp_l = plain_walks.scan_refusals.delta(c0, plain_walks.scan_refusals.census())
    g_held_c = (
        plain_walks.held_lane.g_held
        if shift == 0
        else np.asarray(jax.grad(plain_walks.held_lane.obj_held)(mu_c))
    )
    return types.SimpleNamespace(
        Hv_l=Hv_l,
        J0_l=J0_l,
        calls_grad_l=calls_grad_l,
        calls_hvp_l=calls_hvp_l,
        calls_jvp_l=calls_jvp_l,
        dJ_l=dJ_l,
        g_held_c=g_held_c,
        g_l=g_l,
    )


def _the_plain_walks_routes_asserted_and_the_held_lane(rig: dict) -> types.SimpleNamespace:
    """The plain walk's three routes banked and asserted, and the held lane the lanes read.

    Args:
        rig: The mismipplus 8 km rig (`rig`).

    Returns:
        ``scan_refusals``, ``held_lane``, ``rig_objectives``, by name.
    """
    rig_objectives = the_rigs_objectives_on_both_node_kinds(rig)
    scan_refusals = _the_refusals_gradients_and_tangent_through_the_scan(
        rig_objectives.be,
        rig_objectives.mu0,
        rig_objectives.obj,
        rig_objectives.obj_default,
        rig_objectives.rng,
    )
    objective_fd = the_central_fd_of_the_objective(
        scan_refusals.dJ, scan_refusals.g, rig_objectives.mu0, rig_objectives.obj, scan_refusals.v
    )

    # ---- the HVP through the scan, against central FD of the gradient --------------
    scan_hvp = _the_hvp_through_the_scan_and_fd_of_the_gradient(
        scan_refusals.census,
        scan_refusals.delta,
        rig_objectives.mu0,
        rig_objectives.obj,
        scan_refusals.v,
    )
    grad_bitwise = bool(np.array_equal(scan_refusals.g, scan_refusals.g_default))
    grad_rel = max_rel(scan_refusals.g, scan_refusals.g_default)

    bank_artifact(
        f"fo_forward_mode_transient_{MISMIP_BUNDLE}.npz",
        mu0=np.asarray(rig_objectives.mu0),
        v=np.asarray(scan_refusals.v),
        g=scan_refusals.g,
        g_default=scan_refusals.g_default,
        g_default_first=scan_refusals.g_default_first,
        repeat_floor=scan_refusals.repeat_floor,
        g2=np.asarray(scan_hvp.g2),
        dJ=float(scan_refusals.dJ),
        fd=objective_fd.fd,
        J0=float(scan_refusals.J0),
        Jp=objective_fd.Jp,
        Jm=objective_fd.Jm,
        jvp_rel=objective_fd.jvp_rel,
        gv_rel=objective_fd.gv_rel,
        Hv=np.asarray(scan_hvp.Hv),
        Hv_fd=scan_hvp.Hv_fd,
        hvp_M=scan_hvp.hvp_M,
        grad_rel=grad_rel,
        calls_grad_default=np.array(scan_refusals.calls_grad_default),
        calls_grad=np.array(scan_refusals.calls_grad),
        calls_jvp=np.array(scan_refusals.calls_jvp),
        calls_hvp=np.array(scan_hvp.calls_hvp),
        wall_grad=scan_refusals.wall_grad,
        wall_jvp=scan_refusals.wall_jvp,
        wall_hvp=scan_hvp.wall_hvp,
        n_steps=RIG_STEPS,
        dt=RIG_DT_YEARS,
    )
    print(
        f"\ncomposed transient [{MISMIP_BUNDLE}, {RIG_STEPS} x {RIG_DT_YEARS} yr]: jvp "
        f"{float(scan_refusals.dJ):.9e} vs central FD {objective_fd.fd:.9e} (rel "
        f"{objective_fd.jvp_rel:.3e}; <g, v> rel {objective_fd.gv_rel:.3e}); HVP vs FD of the "
        f"gradient M {scan_hvp.hvp_M:.3e}; grad primitive vs default rel {grad_rel:.3e} (bitwise "
        f"{grad_bitwise}; the default's own first-vs-repeat floor "
        f"{scan_refusals.repeat_floor:.3e}); host (solves, tangents, adjoints, hvps): grad "
        f"default {scan_refusals.calls_grad_default} / primitive {scan_refusals.calls_grad}, jvp "
        f"{scan_refusals.calls_jvp}, jvp(grad) {scan_hvp.calls_hvp}; walls grad "
        f"{scan_refusals.wall_grad:.1f}s jvp {scan_refusals.wall_jvp:.1f}s jvp(grad) "
        f"{scan_hvp.wall_hvp:.1f}s"
    )

    _assert_the_host_calls_per_composition(
        scan_refusals.calls_grad,
        scan_refusals.calls_grad_default,
        scan_hvp.calls_hvp,
        scan_refusals.calls_jvp,
    )
    # the same host calls in the same order: at the default's own repeat floor
    assert grad_rel <= max(1e-13, 10.0 * scan_refusals.repeat_floor), (
        grad_rel,
        scan_refusals.repeat_floor,
    )
    assert objective_fd.jvp_rel < 1e-5, (
        float(scan_refusals.dJ),
        objective_fd.fd,
        objective_fd.jvp_rel,
    )
    assert objective_fd.gv_rel < 1e-8, objective_fd.gv_rel
    assert np.isfinite(scan_hvp.Hv).all() and scan_hvp.hvp_M < 1e-4, scan_hvp.hvp_M

    # ---- the variant lanes (fixed dt and through, on a CFL-set schedule) -----------------------
    # the same three routes — the tangent against central FD, <g, v>, the HVP against FD of the
    # gradient — through the adaptive scan at `lane_of`'s CFL fraction, on the primitive node, at
    # the same direction and bands. The fixed lane's FD arms are its own forward (nothing in its
    # step depends on the state); the through lane's are the unfloored forward with its schedule
    # free (a test-side patch of the module's two named roundings). What lets each lane fail,
    # asserted: the fixed schedule differs from the CFL's at the same fraction, and the through
    # lane's FD probe moves the schedule, at equal step counts. The control for the through lane is
    # the held derivative at the same fraction against the same free FD.
    held_lane = _the_held_lane_and_the_schedule_readers(rig_objectives.mu0, rig)
    return types.SimpleNamespace(
        scan_refusals=scan_refusals, held_lane=held_lane, rig_objectives=rig_objectives
    )


def _the_refusals_gradients_and_tangent_through_the_scan(
    be: "FOBackend",
    mu0: jax.Array,
    obj: Callable[[jax.Array], jax.Array],
    obj_default: Callable[[jax.Array], jax.Array],
    rng: np.random.Generator,
) -> types.SimpleNamespace:
    """The default node's refusals, both nodes' gradients and the tangent, with their host calls.

    Args:
        be: The FO backend the node runs on.
        mu0: The control: the rig's ``muFriction``.
        obj: The primitive node's objective (`objective_of`).
        obj_default: The default node's objective (`objective_of`).
        rng: The generator seeded with `DIRECTION_SEED`.

    Returns:
        ``J0``, ``calls_grad``, ``calls_grad_default``, ``calls_jvp``, ``census``, ``dJ``,
        ``delta``, ``g``, ``g_default``, ``g_default_first``, ``repeat_floor``, ``v``,
        ``wall_grad``, ``wall_jvp``, by name.
    """
    v = jnp.asarray(1e-3 * np.abs(np.asarray(mu0)) * rng.standard_normal(mu0.shape))

    # ---- today's node: both compositions raise, at 0 solves ------------------------
    n_log0 = len(be.solve_log)
    with pytest.raises(TypeError, match="can't apply forward-mode autodiff"):
        jax.jvp(obj_default, (mu0,), (v,))
    # the HVP composition: whichever of the two banked strings fires first on this
    # rig (the callback's on the production entry; the custom_vjp's is raised one frame
    # earlier here)
    with pytest.raises(
        (TypeError, ValueError),
        match="can't apply forward-mode autodiff|Pure callbacks do not support JVP",
    ):
        jax.jvp(jax.grad(obj_default), (mu0,), (v,))
    assert len(be.solve_log) == n_log0, "the refusal cost a solve"

    def census() -> tuple[int, int, int, int]:
        return (len(be.solve_log), be.n_tangents, be.n_adjoints, be.n_hvps)

    def delta(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(y - x for x, y in zip(a, b))

    # ---- the gradient, both node kinds (the default's is the control) --------------
    # twice on the default node: the first cold solve of a fresh context differs from
    # every later one by one ulp of u* (measured on humboldt3km: u* 5e-16, the tangent
    # and adjoint on it 3.2e-12 / 3.6e-12; repeats on one linearization bitwise), so
    # the primitive node's gradient is held to the default's repeat at the floor the
    # two default runs themselves set, never to the first run bitwise
    c0 = census()
    g_default_first = np.asarray(jax.grad(obj_default)(mu0))
    calls_grad_default = delta(c0, census())
    g_default = np.asarray(jax.grad(obj_default)(mu0))
    repeat_floor = max_rel(g_default, g_default_first)
    c0 = census()
    t0 = time.perf_counter()
    g = np.asarray(jax.grad(obj)(mu0))
    wall_grad = time.perf_counter() - t0
    calls_grad = delta(c0, census())

    # ---- the tangent through the scan, against central FD of the objective ---------
    c0 = census()
    t0 = time.perf_counter()
    J0, dJ = jax.jvp(obj, (mu0,), (v,))
    wall_jvp = time.perf_counter() - t0
    calls_jvp = delta(c0, census())
    return types.SimpleNamespace(
        J0=J0,
        calls_grad=calls_grad,
        calls_grad_default=calls_grad_default,
        calls_jvp=calls_jvp,
        census=census,
        dJ=dJ,
        delta=delta,
        g=g,
        g_default=g_default,
        g_default_first=g_default_first,
        repeat_floor=repeat_floor,
        v=v,
        wall_grad=wall_grad,
        wall_jvp=wall_jvp,
    )


def _the_hvp_through_the_scan_and_fd_of_the_gradient(
    census: Callable[[], tuple[int, int, int, int]],
    delta: Callable[[tuple[int, ...], tuple[int, ...]], tuple[int, ...]],
    mu0: jax.Array,
    obj: Callable[[jax.Array], jax.Array],
    v: jax.Array,
) -> types.SimpleNamespace:
    """The HVP through the scan, timed and counted, against central FD of the gradient.

    Args:
        census: Reads the host census (solves, tangents, adjoints, hvps).
        delta: The difference of two census reads.
        mu0: The control: the rig's ``muFriction``.
        obj: The primitive node's objective (`objective_of`).
        v: The direction in ``muFriction``.

    Returns:
        ``Hv``, ``Hv_fd``, ``calls_hvp``, ``g2``, ``hvp_M``, ``wall_hvp``, by name.
    """
    c0 = census()
    t0 = time.perf_counter()
    g2, Hv = jax.jvp(jax.grad(obj), (mu0,), (v,))
    wall_hvp = time.perf_counter() - t0
    calls_hvp = delta(c0, census())
    gp = np.asarray(jax.grad(obj)(mu0 + v))
    gm = np.asarray(jax.grad(obj)(mu0 - v))
    Hv_fd = (gp - gm) / 2.0
    hvp_M = norm_rel_of(Hv, Hv_fd)  # a vector norm, never a ratio (the staircase convention)
    return types.SimpleNamespace(
        Hv=Hv, Hv_fd=Hv_fd, calls_hvp=calls_hvp, g2=g2, hvp_M=hvp_M, wall_hvp=wall_hvp
    )


def _assert_the_host_calls_per_composition(
    calls_grad: tuple[int, ...],
    calls_grad_default: tuple[int, ...],
    calls_hvp: tuple[int, ...],
    calls_jvp: tuple[int, ...],
) -> None:
    """Assert the host calls of the gradient, the tangent and the HVP per composed step.

    Args:
        calls_grad: The primitive gradient's host calls.
        calls_grad_default: The default gradient's host calls.
        calls_hvp: The HVP's host calls.
        calls_jvp: The tangent's host calls.
    """
    n = RIG_STEPS
    assert calls_grad_default[0] == n and calls_grad[0] == n, (calls_grad_default, calls_grad)
    assert calls_grad == (n, 0, n, 0), calls_grad
    assert calls_jvp == (n, n, 0, 0), calls_jvp
    # One fused backward call per step (it counts as an adjoint and an hvp); separate calls would
    # read (n, n, 2n, n): the primal adjoint, the HVP with its root, and a second adjoint at the
    # cotangent's tangent
    assert calls_hvp == (n, n, n, n), calls_hvp


def _the_held_lane_and_the_schedule_readers(mu0: jax.Array, rig: dict) -> types.SimpleNamespace:
    """The unfloored patch, the schedule and edge readers, and the held lane's walk and gradient.

    Args:
        mu0: The control: the rig's ``muFriction``.
        rig: The mismipplus 8 km rig (`rig`).

    Returns:
        ``edges_of``, ``g_held``, ``obj_held``, ``out``, ``sched_held``, ``sched_of``,
        ``unfloored``, by name.
    """
    from unittest import mock as _mock

    import jaxmali.model as _M

    unfloored = _mock.patch.multiple(
        _M, _floor_s=lambda x, derivative="held": x, _round_s=lambda x, derivative="held": x
    )

    def sched_of(tr: "Trajectory") -> np.ndarray:
        return np.asarray(tr.dts)[np.asarray(tr.live).astype(bool)]

    def edges_of(tr: "Trajectory") -> np.ndarray:
        return np.asarray(tr.cfl_edge)[np.asarray(tr.live).astype(bool)]

    lane_held = lane_of(rig, rig["primitive"], mu0, "held")
    obj_held, _ = objective_of(rig, rig["primitive"], lane=lane_held, kind="held")
    base_held = cast("Any", obj_held).walk(mu0)
    sched_held = sched_of(base_held)
    g_held = np.asarray(jax.grad(obj_held)(mu0))
    out: dict[Any, Any] = {}
    return types.SimpleNamespace(
        edges_of=edges_of,
        g_held=g_held,
        obj_held=obj_held,
        out=out,
        sched_held=sched_held,
        sched_of=sched_of,
        unfloored=unfloored,
    )


def _the_lane_objective_and_its_fd_context(
    kind: str, mu0: jax.Array, rig: dict, unfloored: object
) -> types.SimpleNamespace:
    """The lane's schedule, objective and FD context: unfloored on the through lane.

    Args:
        kind: The lane: ``"fixed"`` or ``"through"``.
        mu0: The control: the rig's ``muFriction``.
        rig: The mismipplus 8 km rig (`rig`).
        unfloored: The patch that frees the schedule from the model's two roundings.

    Returns:
        ``ctx``, ``dt_l``, ``n_l``, ``obj_l``, ``prop_l``, by name.
    """
    import contextlib

    lane = lane_of(rig, rig["primitive"], mu0, kind)
    _cfg_l, n_l, dt_l, prop_l = lane
    obj_l, _ = objective_of(rig, rig["primitive"], lane=lane, kind=kind)
    # The control the lane differentiates at, and the limiting-edge census. MALI's step is a
    # `min` over edges and J's derivative through the CFL is one-sided at a tie of the argmin.
    # MISMIP+ is mirror-symmetric, so two front edges (949 and 1374 here) share one speed to
    # round-off: at the rig's own control the base walk itself hops between them, a 0.1 % probe
    # puts the two arms on different edges, and the central difference straddles a kink the
    # derivative cannot see (measured: the matching side's quotient converges on the tangent,
    # 5.6e-5 at the smallest probe; the other side's sits 4.5 % off at every size). So the
    # through lane differentiates at a generic control one probe step off the tie — mu0 + k v,
    # k = 1, 2, 3, the first at which the base and its +-0.1 v arms keep one limiting-edge
    # sequence (asserted) — with a central difference of 0.1 v there; the fixed lane needs no
    # census (nothing in its step depends on the state) and stays at mu0 with +-v. The through
    # lane's arms run the unfloored forward with the schedule free; the fixed lane's its own
    # forward.
    ctx = unfloored if kind == "through" else contextlib.nullcontext()
    return types.SimpleNamespace(ctx=ctx, dt_l=dt_l, n_l=n_l, obj_l=obj_l, prop_l=prop_l)


def _the_fixed_lanes_walks_and_limiting_edges(
    ctx: "AbstractContextManager[Any]",
    edges_of: "Callable[[Trajectory], np.ndarray]",
    mu0: jax.Array,
    obj_l: Callable[[jax.Array], jax.Array],
    v: jax.Array,
) -> tuple:
    """The fixed lane's base walk and its +-v arms at ``mu0``, with their limiting edges.

    Args:
        ctx: The FD context: the unfloored patch on the through lane, else a null one.
        edges_of: Reads a walk's limiting CFL edge per live step.
        mu0: The control: the rig's ``muFriction``.
        obj_l: The lane's objective (`objective_of`).
        v: The direction in ``muFriction``.

    Returns:
        ``(base_l, eb, em, ep, mu_c, shift, tm, tp, w)``.
    """
    mu_c, w, shift = mu0, v, 0
    with ctx:
        base_l = cast("Any", obj_l).walk(mu_c)
        tp, tm = cast("Any", obj_l).walk(mu_c + w), cast("Any", obj_l).walk(mu_c - w)
    eb, ep, em = edges_of(base_l), edges_of(tp), edges_of(tm)
    return base_l, eb, em, ep, mu_c, shift, tm, tp, w


def _the_lanes_gradient_tangent_and_hvp_counted(
    census: Callable[[], tuple[int, int, int, int]],
    delta: Callable[[tuple[int, ...], tuple[int, ...]], tuple[int, ...]],
    mu_c: jax.Array,
    obj_l: Callable[[jax.Array], jax.Array],
    w: jax.Array,
) -> tuple:
    """The lane's gradient, tangent and HVP at its control, with their host-call census.

    Args:
        census: Reads the host census (solves, tangents, adjoints, hvps).
        delta: The difference of two census reads.
        mu_c: The control the lane differentiates at.
        obj_l: The lane's objective (`objective_of`).
        w: The lane's probe direction.

    Returns:
        ``(Hv_l, J0_l, c0, calls_grad_l, calls_jvp_l, dJ_l, g_l)``.
    """
    c0 = census()
    g_l = np.asarray(jax.grad(obj_l)(mu_c))
    calls_grad_l = delta(c0, census())
    c0 = census()
    J0_l, dJ_l = jax.jvp(obj_l, (mu_c,), (w,))
    calls_jvp_l = delta(c0, census())
    c0 = census()
    _g2l, Hv_l = jax.jvp(jax.grad(obj_l), (mu_c,), (w,))
    return Hv_l, J0_l, c0, calls_grad_l, calls_jvp_l, dJ_l, g_l


def _assert_the_lanes_host_calls_per_live_step(
    calls_grad_l: tuple[int, ...],
    calls_hvp_l: tuple[int, ...],
    calls_jvp_l: tuple[int, ...],
    kind: str,
    m: int,
) -> None:
    """Assert the lane's gradient, tangent and HVP host calls per live step.

    Args:
        calls_grad_l: The lane gradient's host calls.
        calls_hvp_l: The lane HVP's host calls.
        calls_jvp_l: The lane tangent's host calls.
        kind: The lane: ``"fixed"`` or ``"through"``.
        m: The lane's live step count.
    """
    assert calls_grad_l == (m, 0, m, 0), (kind, calls_grad_l, m)
    assert calls_jvp_l == (m, m, 0, 0), (kind, calls_jvp_l, m)
    assert calls_hvp_l == (m, m, m, m), (kind, calls_hvp_l, m)


def _assert_the_through_lane_can_fail(
    eb: np.ndarray, held_rel_l: float, jvp_rel_l: float, moved_s: float, switched: list[int]
) -> None:
    """Assert the through lane's one limiting edge, moved schedule and the held derivative's miss.

    Args:
        eb: The base walk's limiting edge per live step.
        held_rel_l: The held gradient's ``<g, w>`` against the free FD.
        jvp_rel_l: The lane's tangent against the free FD.
        moved_s: The seconds the FD arms moved the schedule by.
        switched: The edges an arm's limiting sequence switches to.
    """
    assert not switched and len(set(eb.tolist())) == 1, (eb, switched)
    assert moved_s > 1.0, "the FD probe did not move the schedule — the lane cannot fail"
    assert held_rel_l > 100.0 * jvp_rel_l, (held_rel_l, jvp_rel_l)


def test_EVERY_HVP_SPELLING_gives_the_SAME_Hv_through_the_composed_transient(rig: dict) -> None:
    """The HVP spelling is a configuration, held here through the composition.

    test_fo_adjoint's
    `test_a_REPLACED_derivative_spelling_is_selectable_and_agrees_at_the_backends_ENTRY` holds the
    three spellings equal at a snapshot, and a transient is where a spelling first has to survive a
    per-step fill it did not do itself (`hvp_stage` 23 refuses without a retained linearization
    state on the context, so `retained` composing at all is not a given).

    `retained` is the default (`fo_hvp_spelling`), and this row is what says the trajectory's
    Hessian-vector product does not change with the spelling.

    The band is the add-reduce class, not a tolerance: the spellings partition the same sum over
    elements differently, so they agree to reassociation and no better. The control is each
    spelling's own warm repeat, asserted bitwise — without it a small cross-spelling number could be
    the run's noise rather than the spelling's.

    **And the control has to be the second repeat.** A spelling is read when the sweep kernels are
    built, so each arm follows a `close()` and its first call is on a fresh context — and a fresh
    context's first solve differs from every later one by ~1 ulp of u*, which reaches the second
    derivative at **2.0e-11** here (measured: 2.026 / 2.018 / 1.896e-11 on the three spellings, all
    of them). So call 1 is the cold one, calls 2 and 3 are the control pair and must be bitwise, and
    the cross comparison is made on call 2. The cold-vs-warm number is printed beside the verdict
    rather than dropped.

    Args:
        rig: The mismipplus 8 km rig (`rig`).
    """
    from jaxmali.solver.fo.solve import HVP_SPELLING_ENV, HVP_SPELLINGS

    obj = objective_of(rig, rig["primitive"])[0]
    mu0 = np.asarray(rig["be"].static.mu_file, dtype=np.float64)
    rng = np.random.default_rng(DIRECTION_SEED)
    v = jnp.asarray(1.0e-3 * mu0 * rng.standard_normal(mu0.size))
    mu_j = jnp.asarray(mu0)

    prev, out = os.environ.get(HVP_SPELLING_ENV), {}
    try:
        for spell in HVP_SPELLINGS:
            os.environ[HVP_SPELLING_ENV] = spell
            rig["be"].close()  # the spellings are read when the sweep kernels are built
            out[spell] = [np.asarray(jax.jvp(jax.grad(obj), (mu_j,), (v,))[1]) for _ in range(3)]
    finally:
        if prev is None:
            os.environ.pop(HVP_SPELLING_ENV, None)
        else:
            os.environ[HVP_SPELLING_ENV] = prev
        rig["be"].close()

    ref = HVP_SPELLINGS[0]
    repeats = {k: max_rel(a[2], a[1]) for k, a in out.items()}  # warm vs warm: the control
    cold = {k: max_rel(a[0], a[1]) for k, a in out.items()}  # the fresh-context class
    cross = {k: max_rel(out[k][1], out[ref][1]) for k in out if k != ref}
    bank_artifact(
        f"fo_hvp_spellings_transient_{MISMIP_BUNDLE}.npz",
        **{f"hv_{k}": out[k][1] for k in out},
        **{f"hv_cold_{k}": out[k][0] for k in out},
        v=np.asarray(v),
    )
    print(
        f"\nHVP spellings through the transient [{MISMIP_BUNDLE}, {RIG_STEPS} x {RIG_DT_YEARS} yr, "
        f"ref {ref}]: cross " + ", ".join(f"{k} {r:.3e}" for k, r in cross.items()) + "; warm "
        "repeats " + ", ".join(f"{k} {r:.3e}" for k, r in repeats.items()) + "; fresh-context "
        "first call " + ", ".join(f"{k} {r:.3e}" for k, r in cold.items())
    )
    assert set(out) == set(HVP_SPELLINGS), sorted(out)
    assert all(r == 0.0 for r in repeats.values()), repeats
    assert all(np.isfinite(out[k][1]).all() for k in out), sorted(out)
    assert all(r < 1e-9 for r in cross.values()), cross
    # the fresh-context class is reported and bounded, not asserted zero: it is a
    # property of the first solve after a `close()` and not of any spelling
    assert all(r < 1e-9 for r in cold.values()), cold
