"""forward mode through the **production thermal node**.

The engine's velocity node has a primitive triple. A case with
``config_thermal_solver = 'temperature'`` (the production case) does not compose that node: it
composes ``FOSolver.solve_thermal``'s, which is the same ``be.solve`` with the heating export
appended, and whose default is a ``custom_vjp``. This module gates its primitive twin:

* **gate 2, additivity** — the default builder is byte-identical and still produces a
  ``jax.custom_vjp``; the primitive family is a sibling reached only by ``node_kind="primitive"``
  (the source half is a unit row, ``tests/unit/test_forward_mode_node.py``);
* **gate 3, the forward and the transpose are motion** — the primitive node's four output channels,
  its threaded seed and its three θ-cotangents are bitwise the default node's, and the composed
  tangent's velocity channel is bitwise ``FOBackend.tangent``'s. Compared against a repeat, never a
  first solve (a fresh context's first cold solve is one ulp off its repeats);
* **gate 4, the new channels** — nothing exists to compare ``u_layer`` / ``heat`` / ``flux``
  against, so the oracles are (a) the EXACT transpose identity ``<w, J v> == <Jᵀ w, v>`` per
  channel, which holds at the transpose solve's own tolerance and needs no FD at all, and (b)
  central FD, on a support whose mask census is asserted at zero flips;
* **gate 5, no duplicate forward** — the composed tangent spends no Newton solve beyond the primal
  it follows, with a negative control that fires.

**The fixture'S own staircase, reported rather than tolerated.** Its 20 bare cells sit at
``thickness == 0.0`` EXACTLY, i.e. on the ``thickness > 0`` predicate ``mali_masks`` tests, so a
thickness perturbation of any size flips the cell mask at those cells and their neighbours
(measured: 28 cells move at ε = 0.1 and at ε = 1e-6 alike) and the gradient has a genuine jump
there. Central FD across it reads ``const / (2ε)`` — M = 21 / 70 / 210 at ε = 1.0 / 0.3 / 0.1,
exactly ∝ 1/ε — and the same reading appears on the velocity-only control, which reaches none of
this block's code. So it is a property of the fixture and not of the tangent, the FD support is
restricted to mask-stable cells, and the filtered set is asserted, banked and printed.
"""

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_thermal_forward_checks import (
    check_a_held_linearization_reaches_the_split_backward_step,
    check_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_BITWISE,
    check_the_composed_backward_step_is_ONE_callback_TWO_transposes_and_NO_tangent_solve,
    forward_rows,
    the_complete_keys_three_lookups,
    the_gradient_after_asserting_the_directed_retention,
    the_two_backward_shapes_warm_repeats,
)
from fo_thermal_forward_probes import (
    check_a_STORE_HIT_at_the_HELD_state_installs_NOTHING_and_one_after_the_context_MOVED_does,
    check_the_backward_steps_OUTPUT_MAP_TANGENT_is_COMPILED_and_is_the_eager_ZERO_bitwise,
    check_the_composed_thermal_HVP_IS_FOBackend_hvp_at_a_fixed_cotangent,
    check_the_fused_backward_step_SHARES_one_theta_state_pullback_and_it_is_two_fresh_ones_BITWISE,
    check_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal,
    check_the_thermal_head_second_order_DROPS_its_LINEAR_term_and_is_the_whole_Phi_head_BITWISE,
    check_the_thermal_tangent_and_second_order_REASSEMBLE_across_a_np2_partition,
)
from fo_thermal_forward_rigs import (
    NORM_F_TOL,
    THERMAL_BUNDLE,
    THERMAL_RUN_DIR,
    bank_thermal_artifact,
    check_a_STIFFNESS_control_REACHES_the_thermal_node_on_BOTH_node_kinds,
    check_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan,
    check_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_BITWISE,
    check_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support,
    check_the_thermal_TANGENT_is_the_exact_transpose_of_the_thermal_pullback,
    composed_cost,
    norm_rel,
)

from jaxmali.core.state import ModelState
from jaxmali.reference import pin_mali_modes as _pin_mali_modes

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.fo.head import FOSolver

pytestmark = pytest.mark.petsc
pytest.importorskip("petsc4py")

#: the forward's stopping rule is the floor on every FD comparison here
#: the transpose identity is EXACT algebra at one linearization: its floor is the
#: transpose solve's own tolerance, not an FD class
#: the Hessian of a scalar is symmetric — same floor, two transpose solves
#: central FD at the best decade of the sweep below, measured 2.8e-08 (tangent) and
#: 2.0e-07 (HVP) on the mask-stable support; the band leaves a decade


@pytest.fixture(scope="module")
def rig(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """One FO backend for the module and two heads over it: the default node and the primitive.

    The heads are the default ``custom_vjp`` thermal node and the primitive family, so a comparison
    of the two is a comparison of node kinds and not of two solvers.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The run directory, the backend, the mesh, the initial thickness, temperature and friction,
        the default and primitive heads, and the primitive's initial seed.
    """
    import xarray as xr

    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    run = os.path.join(suite_bundle(THERMAL_BUNDLE), *THERMAL_RUN_DIR.split("/"))
    be = FOBackend(run, norm_f_scaled_tol=NORM_F_TOL)
    be.static = _pin_mali_modes(be.static)
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        h0 = jnp.asarray(g["thickness"].values.squeeze().astype(np.float64))
        t0 = jnp.asarray(g["temperature"].values.squeeze().astype(np.float64).T)
    prim = FOSolver(be, run, node_kind="primitive")
    yield dict(
        run=run,
        be=be,
        mesh=mesh,
        h0=h0,
        t0=t0,
        mu0=jnp.asarray(np.asarray(be.static.mu_file, dtype=np.float64)),
        default=FOSolver(be, run),
        primitive=prim,
        seed0=prim.initial_seed(),
    )
    be.close()


def test_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_BITWISE(
    rig: dict,
) -> None:
    """Gate 3: the primitive thermal node's forward and transpose are the default's, bitwise.

    This is the motion half, and it is the whole claim that the primitive family computes the
    default's forward and adjoint: its ``host_solve`` and ``host_adjoint`` are
    ``_build_thermal_node``'s own ``host`` and ``host_pullback`` bodies, and that is measured here
    rather than argued from shared source.

    Both comparisons are against the default node's repeat, never its first run: a fresh context's
    first cold solve differs from every later one by one ulp of ``u*`` (measured 4.98e-16), which
    the derivative solves amplify to their own tolerance floor. The repeat-vs-first spread is
    printed beside the primitive's reading so the floor is visible rather than assumed.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
    """
    check_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_BITWISE(rig)


def test_a_STIFFNESS_control_REACHES_the_thermal_node_on_BOTH_node_kinds(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thermal node traces the stiffness control, on both node kinds.

    `FOSolver.solve_thermal` traces every field of `solver/base.CONTROL_TO_SOLVER_FIELD`: reading
    ``params["muFriction"]`` alone would drop a ``Controls.stiffness_factor`` that
    `params_from_controls` bound on every ``config_thermal_solver = 'temperature'`` case, so the
    forward would run the template's stiffness and the stiffness gradient would be exactly 0.
    Against the engine node (`FOSolver.solve`, whose stiffness path is gated) at a stiffness field
    ``s1 ≠ s0`` on this MALI-suite thermal fixture, on both node kinds:

    1. **The forward**: the thermal node's ``u_edge`` at ``s1`` is the engine's at ``s1``
       (``≤ 1e-10`` relative) and moved from ``s0``'s (``> 1e-3``): the control reaches the solve;
    2. **The gradient** of ``J = ½ Σ w u_edge²`` w.r.t. the stiffness through the thermal node is
       the engine node's (``≤ 1e-8`` relative, the transpose solve's floor) and non-zero;
    3. **The heating channel**: the gradient of ``Σ w₂ heat`` along a log-stiffness direction
       against central FD on the node's own forward (``≤`` `_FD_HVP_BAND`);
    4. **Forward mode**: the primitive node's ``jax.jvp`` of ``u_edge`` along the stiffness against
       central FD (``≤`` `_FD_TANGENT_BAND`).

    Negative control, the injection asserted: the control table patched to ``muFriction`` alone on
    a fresh head reads red on clause 1: the thermal forward at ``s1`` is ``s0``'s.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        monkeypatch: Patches the control table to ``muFriction`` alone, the negative control.
    """
    check_a_STIFFNESS_control_REACHES_the_thermal_node_on_BOTH_node_kinds(monkeypatch, rig)


def test_the_thermal_TANGENT_is_the_exact_transpose_of_the_thermal_pullback(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate 4's first oracle, and the strong one: ``<w, J v> == <Jᵀ w, v>`` per channel.

    Nothing exists to compare ``u_layer`` / ``heat`` / ``flux`` tangents against, so FD looks like
    the only oracle, and it is the weaker one. Both sides of this identity are exact linear algebra
    at one linearization point, so it holds to the transpose solve's tolerance rather than to an FD
    class, and its reverse arm is the ``_thermal_pullback`` that every banked coupled gradient
    already uses. A wrong tangent on any channel breaks it on that channel, which is why it is
    measured per channel and not only on the sum.

    Gate 5 rides here: the composed tangent's velocity channel is bitwise ``FOBackend.tangent``'s
    (the baseline this block starts from, not something it rewrites), and the composed jvp spends
    exactly the primal's own Newton solves.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        monkeypatch: Patches `FOSolveContext.solve` to count the Newton solves.
    """
    check_the_thermal_TANGENT_is_the_exact_transpose_of_the_thermal_pullback(monkeypatch, rig)


def test_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support(rig: dict) -> None:
    """Gate 4's independent oracle, with the fixture's own staircase filtered out and reported.

    The filtered set is the finding. This rig's 20 bare cells carry ``thickness == 0.0`` exactly,
    which is on ``mali_masks``' ``thickness > 0`` predicate, so any thickness perturbation flips the
    cell mask there and at its neighbours and the gradient jumps. Central FD across a jump reads
    ``const / (2ε)``: measured M = 21 / 70 / 210 at ε = 1.0 / 0.3 / 0.1, exactly ∝ 1/ε, the
    signature of a step and not of noise, and the same reading appears with the thermal cotangents
    zeroed, i.e. on the established velocity-only path that reaches none of this block's code. So
    the direction's H-support is restricted to mask-stable cells, the census is asserted at zero
    flips on both arms, and the filtered cells are banked and printed.

    The ε sweep is reported, the best decade asserted. Truncation falls as ε² and the solver's floor
    rises as 1/ε; printing the sweep is what shows the band was met on a converging arm rather than
    at a lucky point.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
    """
    check_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support(rig)


# =============================================================================
# gate 7 — the capability, through the production composition's traced `lax.scan`
# =============================================================================


@pytest.fixture(scope="module")
def composed(rig: dict) -> dict:
    """The production thermal composition over both node kinds.

    `fo_forward_thermal_velocity_process` sits in the head slot, the same tuple
    `test_fo_coupled_thermal.py` builds, so the comparison below is of node kinds and not of two
    models.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        The case's configuration (``cfg``), the process tuple of a head (``procs``) and the initial
        state (``state0``).
    """
    import xarray as xr

    from jaxmali.conservation.energy import temperature_process
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.config import config_from_template, namelist_value
    from jaxmali.parameterizations.extent import floating_cells
    from jaxmali.parameterizations.front import calving_mask_process
    from jaxmali.reference import pin_mali_config as _pin_mali_config
    from jaxmali.solver.fo.head import fo_forward_thermal_velocity_process

    run, mesh = rig["run"], rig["mesh"]
    cfg = _pin_mali_config(config_from_template(run))
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        bed = g["bedTopography"].values.squeeze().astype(np.float64)
        fractions = g["layerThicknessFractions"].values.squeeze()
        air_t = jnp.asarray(g["surfaceAirTemperature"].values.squeeze().astype(np.float64))
        geo = jnp.asarray(g["basalHeatFlux"].values.squeeze().astype(np.float64))
        calving_mask = g["calvingMask"].values.squeeze()
    with open(os.path.join(run, "namelist.landice")) as f:
        calc_bmb = namelist_value(f.read(), "config_thermal_calculate_bmb") is True
    bed_j = jnp.asarray(bed)
    n_l = int(np.asarray(fractions).size)

    def procs(slv: "FOSolver") -> tuple:
        return (
            fo_forward_thermal_velocity_process(slv, {}),
            temperature_process(
                surface_air_temperature=air_t,
                basal_heat_flux=geo,
                layer_fractions=fractions,
                layer_velocity_fn=cast(
                    "Callable[[Mesh, ModelState, Any, float], jax.Array]",
                    lambda m, s, c, t: s.u_layer,
                ),
                heat_dissipation_fn=cast(
                    "Callable[[Mesh, ModelState, Any], jax.Array] | None",
                    lambda m, s, c: s.heat_dissipation,
                ),
                basal_friction_flux_fn=cast(
                    "Callable[[Mesh, ModelState, Any], jax.Array] | None",
                    lambda m, s, c: s.basal_friction_flux,
                ),
                floating_mask_fn=cast(
                    "Callable[[Mesh, ModelState, Any], jax.Array] | None",
                    lambda m, s, c: floating_cells(
                        s.H,
                        bed_j,
                        rho_ice=cfg.rho_ice,
                        rho_ocean=cfg.rho_ocean,
                        sea_level=cfg.sea_level,
                    ),
                ),
                calculate_bmb=calc_bmb,
            ),
            continuity_process(
                bed_topography=bed, bmb_fn=(lambda t, s: s.thermal_bmb) if calc_bmb else None
            ),
            calving_mask_process(calving_mask, bed),
        )

    state0 = ModelState(
        H=rig["h0"],
        u_edge=jnp.zeros(mesh.n_edges),
        T=rig["t0"],
        u_layer=jnp.zeros((n_l, mesh.n_edges)),
        heat_dissipation=jnp.zeros((n_l, mesh.n_cells)),
        basal_friction_flux=jnp.zeros(mesh.n_cells),
        basal_T=jnp.full(mesh.n_cells, 273.15),
        basal_water=jnp.zeros(mesh.n_cells),
        thermal_bmb=jnp.zeros(mesh.n_cells) if calc_bmb else None,
        thermal_bmb_undrained=jnp.zeros(mesh.n_cells) if calc_bmb else None,
    ).with_(solver_seed=rig["primitive"].initial_seed())
    return dict(cfg=cfg, procs=procs, state0=state0)


def test_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan(
    rig: dict, composed: dict
) -> None:
    """Gate 7 — the capability, and the reason this module exists.

    `Model.from_case` composes `fo_forward_thermal_velocity_process` on a thermal deck, and its
    default node is forward-only: `jax.jvp` of the production trajectory raised *"can't apply
    forward-mode autodiff (jvp) to a custom_vjp function"*. This row runs `jax.jvp` and
    `jax.jvp(jax.grad(.))` through `model.forward`'s traced, checkpointed `lax.scan` over three
    composed steps, wrt the control the model threads (`Controls.mu_friction`, bound by
    `solver/base.params_from_controls` — the path `Model.run(controls=…)` differentiates, not a
    test-side re-wiring), against:

    * the default node, which still raises the banked string — the additivity half, measured on the
      same composition rather than asserted about the builder;
    * `jax.grad`, bitwise the default node's repeat — the trajectory gradient did not move, printed
      beside the default's own first-vs-repeat floor;
    * the adjoint's own `<g, v>` — an EXACT identity for a scalar objective, so it pins the jvp at
      the transpose solves' tolerance and not at an FD class;
    * central FD of the objective and of the gradient.

    Why mu and not thickness (the coupled module's own argument, and this block's measurement of
    it): perturbing H moves `mali_masks`' cell mask, and this rig's bare cells sit on the
    `thickness > 0` predicate, so an H-direction FD reads a staircase rather than a derivative. mu
    changes the velocity without moving a threshold.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
    """
    check_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan(composed, rig)


@pytest.fixture
def retained() -> Iterator[str]:
    """Select the Jacobian retention's held spelling for the row.

    The rows that test the held spelling (`hold_across_sweeps`) select it: the default is `refill`;
    the composed structure row and the gradient-only row read {ensure: n, restore: n-1} and a
    directed store under it.

    Yields:
        The spelling, ``hold_across_sweeps``.
    """
    from jaxmali.solver.fo.solve import JACOBIAN_RETENTION_ENV

    prev = os.environ.get(JACOBIAN_RETENTION_ENV)
    os.environ[JACOBIAN_RETENTION_ENV] = "hold_across_sweeps"
    try:
        yield "hold_across_sweeps"
    finally:
        if prev is None:
            os.environ.pop(JACOBIAN_RETENTION_ENV, None)
        else:
            os.environ[JACOBIAN_RETENTION_ENV] = prev


def test_the_composed_backward_step_is_ONE_callback_TWO_transposes_and_NO_tangent_solve(
    rig: dict, composed: dict, retained: str
) -> None:
    """The composed backward's structure, and the fused call's order independence.

    The structure is read off the context's own `linear_solve_log` (per solve: direction, state key,
    rhs and solution digests, Krylov count, memo verdict).

    Under the `separate` shape (this rig, 3 steps): 5 transpose solves per state on a memo miss and
    4 on the hit, the forward's tangent re-solved in the HVP's stage 1 at two of three steps, and
    three host callbacks per step with the HVP's root a full adjoint. Fused: per state exactly two
    transposes (lambda and dlam + lambda'), zero tangent solves in the backward (the forward's one
    per step, served from the stash), one fused callback per step and no root. The `separate`
    counts are the negative control, and the `separate` spelling below reproduces them.

    Order independence (the hazard that refuses a kept preconditioner): the fused call's theta_bar
    and Hv are bitwise the standalone `adjoint()` and `hvp()` at the same state and cotangents,
    whichever is called first: one core, the same kernels in the same order.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
        retained: The Jacobian retention's held spelling, selected for the row.
    """
    check_the_composed_backward_step_is_ONE_callback_TWO_transposes_and_NO_tangent_solve(
        composed, rig
    )


def test_a_GRADIENT_ONLY_composition_RETAINS_NOTHING_and_the_store_reads_ZERO(
    rig: dict, composed: dict, retained: str
) -> None:
    """A gradient-only composition retains nothing, and the Jacobian store reads zero bytes.

    The retention is directed: only a forward fill (the tangent operator's) retains, and a backward
    fill (the adjoint's, the HVP's, the fused step's adopt) only restores. In a composition with no
    forward tangent sweep (every plain `jax.grad`: the L-BFGS arms, the FD arms, the forward and
    gradient ratchet arms) each backward step is the first and only visit to its state, so an
    undirected store would retain at every fill and restore never: 96 MB/rank held for nothing,
    ~1.5 GB summed at np=16, +5 % of a 28.6 GiB arm against a 0.88 % band, on the very arms the
    retention arm is scored against. Asserted: after a plain gradient over the trajectory the store
    holds zero bytes and the fill log carries no restore, and the tangent path beside it still
    retains (the store is not merely off). A store that retains at every site reads one J per state
    here, which is what the zero-byte clause is red on.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
        retained: The Jacobian retention's held spelling, selected for the row.
    """
    from jaxmali.solver.fo.head import FOSolver

    be, run = rig["be"], rig["run"]
    mu0 = rig["mu0"]
    slv = FOSolver(be, run, node_kind="primitive")
    f = composed_cost(rig, composed, slv)
    if be.ctx is None:
        jax.block_until_ready(jax.jit(f)(mu0))  # a fresh context: past its cold first solve
    ctx = be.ctx
    g = the_gradient_after_asserting_the_directed_retention(ctx, f, mu0)
    # ...And the direction is A declaration: under `first_visit` (`JAXMALI_FO_JAC_RETAIN`) the same
    # gradient-only composition keeps every fill it makes — its caller declared a multi-walk
    # composition, so the store is spent knowingly — and its gradient is the directed run's bits (a
    # restore is its fill's)
    from jaxmali.core.variants import FO_SPELLINGS

    env = FO_SPELLINGS["fo_jacobian_retain"]["env"]
    prev = os.environ.get(env)
    os.environ[env] = "first_visit"
    try:
        ctx.jac_store.clear()
        f2 = len(ctx.fill_log)
        g2 = jax.jit(jax.grad(f))(mu0)
        jax.block_until_ready(g2)
    finally:
        if prev is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = prev
    kept = [r["caller"] for r in ctx.fill_log[f2:] if r["caller"] != "restore"]
    print(f"  first_visit, gradient-only: {len(kept)} fills {kept}, kept {len(ctx.jac_store)}")
    assert kept and len(ctx.jac_store) == len(kept), (kept, len(ctx.jac_store))
    assert np.array_equal(np.asarray(g2), np.asarray(g)), "the declaration moved the gradient"


def test_the_FUSED_backward_step_IS_the_separate_one_through_the_composed_scan(
    rig: dict, composed: dict
) -> None:
    """`fo_backward_fusion`'s `gated_by` row: the fused backward step against the separate one.

    The separate shape (three primitives per backward step, the HVP's eager chain, a one-slot
    stash) is selectable (`JAXMALI_FO_BACKWARD_FUSION=separate`), reproduces its host counts
    ((n, n, 2n, n) against the fused (n, n, n, n)), and its composed Hv agrees with the fused one at
    the transpose floor: the two chains differ by one ulp on the right-hand side (measured 1.7e-16
    relative at one state) and the transpose solve carries that to ~2e-10 on lambda, so bitwise
    does not exist here and is not claimed; the control is each shape's own warm repeat, bitwise.
    The gradient (the primal half) is bitwise across the two shapes: the same helpers in the same
    order.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
    """
    be, run = rig["be"], rig["run"]
    mu0 = rig["mu0"]
    counts, out = the_two_backward_shapes_warm_repeats(be, composed, mu0, rig, run)
    rep_g = {k: norm_rel(a[1][0], a[0][0]) for k, a in out.items()}
    rep_hv = {k: norm_rel(a[1][1], a[0][1]) for k, a in out.items()}
    cross_g = norm_rel(out["separate"][1][0], out["fused"][1][0])
    cross_hv = norm_rel(out["separate"][1][1], out["fused"][1][1])
    bank_thermal_artifact(
        "fo_backward_fusion_spellings.npz",
        **{f"g_{k}": out[k][1][0] for k in out},
        **{f"hv_{k}": out[k][1][1] for k in out},
        cross_g=cross_g,
        cross_hv=cross_hv,
    )
    print(
        f"\nbackward fusion [{THERMAL_BUNDLE}, 3 steps]: host (tangent, adjoint, hvp, fused) "
        f"fused {counts['fused']} separate {counts['separate']}; "
        f"warm repeats g {rep_g} hv {rep_hv}; "
        f"separate-vs-fused g {cross_g:.3e} hv {cross_hv:.3e}"
    )
    n = 3
    assert counts["fused"] == (n, n, n, n), counts
    # The separate shape'S adjoint count is not A CONSTANT: its primal chain (`adjoint_p`, states
    # n..1) and its tangent chain (`hvp_p`) are independent between states, XLA:CPU dispatches them
    # concurrently, the host lock serialises access and not order, and every time the two chains
    # alternate through the one-state memo the HVP pays a root adjoint on the miss — measured 6, 7
    # and 8 across three runs on this rig with bitwise-identical outputs, because a restore is
    # faster than the fill it replaced and the race resolves differently. That thrash is one of the
    # costs the fusion removed (one callback per state cannot race itself), and the shape's
    # guarantee is what is asserted: n tangents, n HVPs, no fused call, and at least the n primal
    # adjoints.
    assert counts["separate"][0] == n and counts["separate"][2] == n, counts
    assert counts["separate"][3] == 0 and n <= counts["separate"][1] <= 3 * n, counts
    assert all(r == 0.0 for r in rep_g.values()) and all(r == 0.0 for r in rep_hv.values()), (
        rep_g,
        rep_hv,
    )
    assert cross_g == 0.0, cross_g  # the primal half: the same helpers, bitwise
    assert cross_hv < 1e-9, cross_hv  # the transpose floor, from one ulp on the rhs
    assert float(np.max(np.abs(out["fused"][1][1]))) > 0.0


def test_a_HELD_linearization_of_the_gradient_REACHES_the_split_backward_step_by_PARTIAL_EVALUATION(
    rig: dict, composed: dict
) -> None:
    """A held linearization of the gradient reaches the split backward step by partial evaluation.

    This is the row above, run on a spelling that arrives at its subject by another route.
    `jax.linearize(jax.grad(f))` (a Hessian held across several products, the shape a trust-region
    inner solve wants) never binds the fused backward primitive: partial evaluation splits it
    (`diagnostic.py`'s `adjoint_jvp_partial_eval_jaxpr`), the primal by `adjoint_p` at the
    linearize and the linear part staged as `hvp_p`. That is the fused -> split transition this
    file's `fo_backward_fusion` row already gates, reached without the selector, so it is held to
    that row's protocol and that row's anchored numbers and to no new one.

    **This composition, `jax.linearize(jax.grad(f))` (Newton-CG's), is not motion.** Its gradient
    is not bitwise across the two shapes, as the row above's is for `separate` (measured 4.09e-12,
    300 of 1105 entries). So for Newton-CG `held` is a behaviour change, selectable and off, and no
    new band admits it. (Gauss–Newton's held product is a different object, `jax.linearize` of the
    forward, which never reaches the fused backward primitive, and is bitwise; it is gated in
    `test_forward_mode_node.py` and is not this row's subject.) Localised by digesting every
    backend host call in both programs: the forward is bitwise at all three steps, each shape is
    bitwise against its own warm repeat, and the first quantity that differs is an input, the seed
    cotangent of the last state's backward call, which is pure JAX arithmetic (the pullback of the
    objective through the final thickness update) compiled in a program partial evaluation split.
    The backend and the primitive rules are not where it enters. So both halves differ by an
    ulp-class right-hand side carried through a transpose solve, which is the mechanism the row
    above already names and anchors:

    * each shape's own warm repeat is the control, bitwise;
    * the gradient and the Hv agree at the transpose floor, the row above's `1e-9`, not a number
      chosen here; bitwise does not exist between these two program shapes and is not claimed for
      either half;
    * **the floor can fail, and the row shows it**: a linearization held from another control (1 %
      away) is applied at this one and must miss the same `1e-9` clause; the defect a held operator
      invites is never refreshing what it holds;
    * the host-count signature is declared, split by phase, as measured. The fused call reads
      (n, n, n, n). Held: the linearize runs the n primal adjoints and nothing else; each apply runs
      n tangents and n HVPs, no root adjoint (lambda is a memo hit at every state) and no fused
      call: (n, n, n, 0) in all.

    **Scope**: this rig is a transient (three steps) and its objective is linear in the final
    thickness, so the fold here enters in the thickness update. The snapshot inversion's fold is the
    objective's captured divide, and the Newton product there differentiates eq. 6 in its curvature
    form, under which held is bitwise the per-product Newton-CG twin and is Newton-CG's default.
    That does not reach this row's composition, which stays a behaviour change as stated.

    That signature is neither the fused one nor the registered `separate` (n, 2n, n, 0): there the
    cotangent's tangent costs a second `adjoint_p` per step, here it rides inside `hvp_p`
    (`with_dct`), the shape reverse-over-reverse already takes. It is a shape of its own, not
    `fo_backward_fusion` by another route. The second apply at one linearization is the point of
    holding it, so it is run and must equal the first bitwise.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
    """
    check_a_held_linearization_reaches_the_split_backward_step(composed, rig)


# =============================================================================
# the u* store — a repeat walk at a fixed control solves nothing
# =============================================================================


@pytest.fixture
def held() -> Iterator[str]:
    """Pin the u* store's spelling, ``hold_across_calls``, for the row.

    The rows that test the u* store pin it: `hold_across_calls` is the default, and a gate that
    inherits whatever ships is keyed to a configuration it does not name.

    Yields:
        The spelling, ``hold_across_calls``.
    """
    from jaxmali.solver.fo.solve import SOLUTION_RETENTION_ENV

    prev = os.environ.get(SOLUTION_RETENTION_ENV)
    os.environ[SOLUTION_RETENTION_ENV] = "hold_across_calls"
    try:
        yield "hold_across_calls"
    finally:
        if prev is None:
            os.environ.pop(SOLUTION_RETENTION_ENV, None)
        else:
            os.environ[SOLUTION_RETENTION_ENV] = prev


def test_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_BITWISE(
    rig: dict, composed: dict, held: str
) -> None:
    """`fo_solution_retention`'s `gated_by` row: a repeat composed call at one θ solves nothing.

    A Newton-CG or Gauss-Newton outer iteration issues one `jax.jvp(jax.grad(.))` per CG step at one
    control θ_k, and each re-walks a trajectory identical to the last: every step's state is
    computed from the previous step's root by the same program, and its seed is that root. So with
    the store, the second composed call's forward is served at every step (0 Newton, 0 KSP) and its
    outputs are the first call's, bitwise.

    Three calls and a control, one rig, past the fresh context's cold first solve:

    * call 1 at (θ, v1) solves and, its forward sweep carrying a tangent at every step, retains one
      root per state (the store reads exactly n roots);
    * call 2 at (θ, v2), a new CG direction: every forward row `where: "store"`, zero Newton and
      KSP; θ̄ bitwise call 1's (θ̄ does not depend on the direction);
    * call 3 at (θ, v1): θ̄ and Hv bitwise call 1's: the served walk is the solved one;
    * the control, call 2 again under `resolve` (a forward call's shape without the store): it
      re-solves at every step on this rig (the zero seed of state0 re-solves step 1 too, where the
      production case's startup-seeded state0 re-solves three of four), which is the red this row
      fires on without the store; and its Hv bitwise call 2's, so the served walk at a new
      direction is the solved one as well.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
        held: The u* store's spelling, pinned to ``hold_across_calls``.
    """
    check_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_BITWISE(
        composed, rig
    )


def test_the_u_star_store_KEY_is_the_STATE_and_the_STARTING_ITERATE_and_a_theta_only_key_fails(
    rig: dict, held: str
) -> None:
    """The u* store's key is the state and the starting iterate; a θ-only key fails.

    Key completeness: a θ-keyed J store restores the cold first call's J one ulp away (measured
    2.8e-14 on J, 8e-12 on θ̄), invisibly on a one-state fixture. A forward call's root is a
    function of the state and of where SNES started (tolerance-sized), so the key is the pair, and
    each component is moved alone here:

    * the same state from another starting iterate (half the root) misses and solves, and the root
      it converges to differs from the held one in the bits: the coverage clause, since the
      negative control below can only fire if these differ;
    * a moved state from the same seed misses;
    * the retained state from the retained seed hits and returns the held root bitwise;
    * the negative control, the origin replaced by a constant, i.e. a θ-only key: the other-start
      call is served and returns the held root, which is not what a solve from that start returns.
      Shown firing, then the complete key restored.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        held: The u* store's spelling, pinned to ``hold_across_calls``.
    """
    ckey = the_complete_keys_three_lookups(rig)
    u_same = np.asarray(ckey.be.last_u_nodes).copy()

    # The negative control: a theta-only key
    real_origin = ckey.be.solution_origin
    try:
        ckey.be.solution_origin = lambda seed: b"theta-only"
        u_nc_held, _ = ckey.retain_from(ckey.zero)
        ckey.be.solve(ckey.fields, seed=ckey.half)
        nc_served = ckey.served_last()
        u_nc = np.asarray(ckey.be.last_u_nodes).copy()
    finally:
        ckey.be.solution_origin = real_origin
        ckey.be.u_store.clear()

    differ = int(np.sum(ckey.u_half != ckey.u_zero))
    bank_thermal_artifact(
        "fo_u_star_store_key.npz",
        roots_differ_entries=differ,
        roots_rel=norm_rel(ckey.u_half, ckey.u_zero),
        other_start_served=ckey.other_start_served,
        moved_served=ckey.moved_served,
        same_served=ckey.same_served,
        nc_served=nc_served,
        nc_wrong=bool(not np.array_equal(u_nc, ckey.u_half)),
    )
    print(
        f"\nstore key [{THERMAL_BUNDLE}]: roots from zero vs from half the root differ at "
        f"{differ} entries (rel {norm_rel(ckey.u_half, ckey.u_zero):.2e}); served — other start "
        f"{ckey.other_start_served}, moved state {ckey.moved_served}, same (state, seed) "
        f"{ckey.same_served}; "
        f"theta-only key: other start served {nc_served}, returned the held root "
        f"{bool(np.array_equal(u_nc, u_nc_held))}"
    )
    assert differ > 0, "the two starts reach the same bits: the negative control cannot fire"
    assert not ckey.other_start_served and not ckey.moved_served, (
        ckey.other_start_served,
        ckey.moved_served,
    )
    assert ckey.same_served and np.array_equal(u_same, ckey.u_zero)
    # the nc fires: a theta-only key serves the wrong root for the other start
    assert nc_served and np.array_equal(u_nc, u_nc_held) and not np.array_equal(u_nc, ckey.u_half)


def test_a_STORE_HIT_at_the_HELD_state_installs_NOTHING_and_one_after_the_context_MOVED_does(
    rig: dict, held: str
) -> None:
    """`fo_store_install`'s `gated_by` row: a store hit at the held state installs nothing.

    Under `always`, which stays selectable, `solve` releases the theta-keyed linearization before it
    consults the u* store, so a hit at the state the context already holds reconstructs what it has
    just dropped and installs it, and the context's install skip is an identity key, so freshly
    built arrays for a held state re-install, which clears the retained derivative state: the
    tangent behind every served forward re-fills. Every Hessian-vector product of a composed
    Gauss–Newton or Newton-CG arm is that pair. Five clauses, each spelling run through one
    protocol:

    1. **A hit at the held state is served in place and the tangent behind it fills nothing**
       (`skip_when_held`); under `always` the same hit installs and the tangent re-fills. The
       counter therefore sees the defect: a row that read 0 fills under both spellings could not
       fail on it.
    2. **The negative direction, the context moved**: a solve at another state sits between, and
       the hit back at the first state is not in place, installs, and its tangent fills. (In an
       inversion this is the ratio test's trial solve, between two outer steps' products.)
    3. **Motion: every output is bitwise across the two spellings**: the served roots and all
       three tangents. The verdict at production's entry is the twin's (four arms, through the
       driver's jitted product); this is the backend's own entry, kept beside it.
    4. **The root is in the key, a natural injection.** The same state solved from another start
       leaves the linearization at a different root under the same theta key (asserted: the two
       roots differ in the bits, and the key matches, so the injection landed). A store hit for
       the first start must then be refused in place, install, and return the held root.
    5. **And the root clause is what refuses it, the second control.** With `context_holds`
       replaced by a theta-only predicate the same hit is served in place (asserted: the control
       applied), and the tangent behind it is not the correct one: it rides the other root's
       linearization.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        held: The u* store's spelling, pinned to ``hold_across_calls``.
    """
    check_a_STORE_HIT_at_the_HELD_state_installs_NOTHING_and_one_after_the_context_MOVED_does(rig)


def test_a_PLAIN_forward_and_a_GRADIENT_ONLY_composition_HOLD_NO_u_star(
    rig: dict, composed: dict, held: str
) -> None:
    """A plain forward and a gradient-only composition hold no u*: the store is directed.

    Directed, as the J store is (an undirected J store holds 96 MB/rank on arms that can never read
    it). A single forward pass (every production run) and a gradient-only composition (every
    L-BFGS arm, every FD arm, the forward and gradient ratchet arms) issue no tangent, so the store
    reads zero bytes after them; a forward tangent sweep retains one root per state; and a plain
    forward walk after it at the same control is served at every step (a lookup is not directed,
    only an insert is). Under `resolve` the tangent sweep retains nothing.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition over both node kinds.
        held: The u* store's spelling, pinned to ``hold_across_calls``.
    """
    from jaxmali.solver.fo.solve import SOLUTION_RETENTION_ENV

    be, mu0 = rig["be"], rig["mu0"]
    f = composed_cost(rig, composed, rig["primitive"])
    n = 3
    if be.ctx is None:
        jax.block_until_ready(jax.jit(f)(mu0))
    be.u_store.clear()
    jax.block_until_ready(jax.jit(f)(mu0))
    after_forward = be.u_store_bytes()
    jax.block_until_ready(jax.jit(jax.grad(f))(mu0))
    after_grad = be.u_store_bytes()
    v = jnp.asarray(np.random.default_rng(3).standard_normal(np.shape(mu0)) * 1e-3)
    jax.block_until_ready(jax.jit(lambda m, d: jax.jvp(f, (m,), (d,)))(mu0, v))
    after_tangent = be.u_store_bytes()
    root = int(np.asarray(be.last_u_nodes).nbytes)
    s = len(be.solve_log)
    jax.block_until_ready(jax.jit(f)(mu0))
    replay, _ = forward_rows(be, s)
    os.environ[SOLUTION_RETENTION_ENV] = "resolve"
    try:
        be.u_store.clear()
        jax.block_until_ready(jax.jit(lambda m, d: jax.jvp(f, (m,), (d,)))(mu0, v))
        resolve_bytes = be.u_store_bytes()
    finally:
        os.environ[SOLUTION_RETENTION_ENV] = "hold_across_calls"
    bank_thermal_artifact(
        "fo_u_star_store_directed.npz",
        after_forward=after_forward,
        after_grad=after_grad,
        after_tangent=after_tangent,
        resolve_bytes=resolve_bytes,
        replay_where=np.array([str(r.get("where")) for r in replay]),
    )
    print(
        f"\ndirected: store after a plain forward {after_forward} B, after a gradient "
        f"{after_grad} B, after a forward tangent {after_tangent / 1e6:.2f} MB "
        f"({after_tangent / max(root, 1):.1f} roots); the plain walk after it "
        f"{[r.get('where') for r in replay]}; under resolve {resolve_bytes} B"
    )
    assert after_forward == 0 and after_grad == 0, (after_forward, after_grad)
    assert after_tangent == n * root, (after_tangent, root)
    assert len(replay) == n and all(r.get("where") == "store" for r in replay), replay
    assert resolve_bytes == 0, resolve_bytes


# =============================================================================
# the partition — the two thermal served commands, at np=2
# =============================================================================
#
# `dissipation_tangent` and `dissipation_second_order` are this module's only new
# distributed work, and their reductions differ: the tangent's output is per element
# and each element is computed by exactly one rank, so it is insert-gathered
# (`dissipation_elements`' own reduction, which reassociates nothing and must be
# bitwise); the second order's outputs are gradients over a shared parameter space, so
# they are add-reduced (the sweep's, which is exact in exact arithmetic and carries the
# reassociation class every add reduction in this tree carries). Neither reduction is
# visible to a single-rank run, which is why this row spawns a real np=2 world.


def test_the_thermal_tangent_and_second_order_REASSEMBLE_across_a_np2_partition(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The served world against the replicated one at np=2, with the probe's four thermal arms on.

    This is the only place the two thermal served commands' reductions can fail.

    The two claims are different and are asserted differently. The tangent's element output is
    insert-gathered, so it is held bitwise: each element's tangent is computed by exactly one rank
    and copied into one slot, and no floating-point operation crosses a rank boundary. The second
    order's gradients are add-reduced over a parameter space several ranks reach, so they carry the
    reassociation class: banded, with the established thermal adjoint (`adjoint_thermal_hit`, whose
    own add-reduced θ-cotangent rides the same arm) as the in-row comparator rather than a picked
    number.

    Fixture `assemblytruth_humboldt3km`, which the served bitwise row already uses, so the world,
    the launcher and the probe are the ones `test_fo_served.py` exercises.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: A scratch directory for the two probes' outputs and the artifacts.
    """
    check_the_thermal_tangent_and_second_order_REASSEMBLE_across_a_np2_partition(
        suite_bundle, tmp_path
    )


# =============================================================================
# the superposition — the dissipation's second order rides the residual's pass
# =============================================================================


def test_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal(rig: dict) -> None:
    """The superposed dissipation second order against the standalone traversal, at round-off.

    The spelling gate: the element dissipation's second-order term, superposed onto the residual's
    own second-order traversal, against the standalone traversal, with each arm's warm wall beside
    it.

    Why it superposes at all, which is the claim being tested. At first order the dissipation's
    θ-pullback rides the adjoint's sweep (`parameter_sweep(diss_bar=)`, measured at +0.0 s): its
    cotangent lands on the per-QP slots (μ̄, ε̄², q̄meas) that the sweep already seeds from λ, and
    everything below those slots is the sweep's own chain. The second order is the same statement
    one derivative up, so the seed rides `hvp_stage(…, diss_bar=)` and the separate walk disappears
    rather than shrinking. The standalone spelling runs it as its own `jax.jvp(jax.grad(.))` over a
    θ-dissipation closure, and that is what this compares against, selected by
    `JAXMALI_FO_THERMAL_SO=standalone` (it stays selectable, and it is the reference the default is
    gated on).

    The arms are warm repeats, because each spelling compiles its own kernels on its first call and
    a first-call comparison prices XLA rather than the algebra. The superposed arm's own repeat is
    asserted bitwise, which is what makes the cross-spelling difference attributable to the
    spelling.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
    """
    check_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal(rig)


# =============================================================================
# the HVP against the backend'S own — the row the tangent has too
# =============================================================================


def test_the_composed_thermal_HVP_IS_FOBackend_hvp_at_a_fixed_cotangent(rig: dict) -> None:
    """The composed thermal HVP is `FOBackend.hvp` at a fixed cotangent, bitwise.

    The strongest available fidelity check on the thermal second-order path, and the cheapest: at a
    fixed cotangent the composed `jax.jvp(jax.grad(.))` through the thermal node is the backend's
    own `FOBackend.hvp` (the same operator reached two ways), so it is held bitwise, exactly as the
    tangent's velocity channel is held to `FOBackend.tangent`.

    It is the thermal twin of the engine node's row (*"HVP of <w, u> at the fixed seed vs hvp —
    0.0"*), beside the tangent's equivalent; FD resolves 1e-7, this resolves 0.

    The fixed-cotangent clause is what makes it exact. `FOBackend.hvp` computes the Hessian of the
    linear functional `<seed, y(theta)>` with the cotangent held constant; a composed
    `jax.jvp(jax.grad(J))` of a nonlinear objective adds the Gauss-Newton half (the cotangent's own
    tangent, which rides a second adjoint), so the two agree only when the objective is linear in
    the outputs. The row uses a linear objective for the bitwise clause and reports the misfit's
    extra half beside it, so the difference between the two is visible rather than tuned away.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
    """
    check_the_composed_thermal_HVP_IS_FOBackend_hvp_at_a_fixed_cotangent(rig)


def test_the_backward_steps_OUTPUT_MAP_TANGENT_is_COMPILED_and_is_the_eager_ZERO_bitwise(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backward step's output-map tangent is compiled, and is the eager zero bitwise.

    Stage 2's ``d/deps[(P A')^T seed]`` along ``du`` (`pull_out_of`'s tangent) is compiled once a
    pattern (`FOBackend.pull_out_tangent`); run eagerly it costs 0.68 s a backward step at np = 16
    for a term that is JAX's symbolic zero.

    1. The compiled term is +0.0 at every entry and bitwise the eager spelling, built once over two
       calls, and the fused backward step's default path takes it.
    2. The premise, which is why (1) holds whatever XLA:CPU contracts: the tangent's
       dead-code-eliminated jaxpr reads none of its inputs. The negative control makes the output
       map u-dependent (``u * u``), and the clause then reads its inputs, the injection asserted to
       have landed first. The in-composition twin is the fused-vs-separate row above, whose
       separate shape keeps the eager zero.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        monkeypatch: Makes the output map u-dependent, ``u * u``, for the negative control.
    """
    check_the_backward_steps_OUTPUT_MAP_TANGENT_is_COMPILED_and_is_the_eager_ZERO_bitwise(
        monkeypatch, rig
    )


def test_the_thermal_head_second_order_DROPS_its_LINEAR_term_and_is_the_whole_Phi_head_BITWISE(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thermal head's second order drops its linear term and is ``Phi_head``'s, bitwise.

    The HVP's thermal head differentiates ``<flux_bar, flux(u, fields(θ))>`` alone;
    ``<ulay_bar, u_layers(u)>`` is linear in u and θ-free, so its part of the jvp of the gradient is
    JAX's symbolic zero, and its eager evaluation costs 2.64 s of the call's 7.0 s (measured on an
    inversion arm).

    1. The default's outputs are bitwise the whole ``Phi_head``'s (``eager=True``, the eager
       spelling) on every output, and they are not all zero (coverage).
    2. The premise: the dropped term's own contribution, dead code eliminated, reads none of the
       jvp's inputs. The negative control makes ``u_layers`` nonlinear in u (``u * u``); the
       clause then reads its inputs, the injection asserted to have landed first.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        monkeypatch: Makes ``u_layers`` nonlinear in u, ``u * u``, for the negative control.
    """
    check_the_thermal_head_second_order_DROPS_its_LINEAR_term_and_is_the_whole_Phi_head_BITWISE(
        monkeypatch, rig
    )


def test_the_fused_backward_step_SHARES_one_theta_state_pullback_and_it_is_two_fresh_ones_BITWISE(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fused backward step shares one θ-state pullback, and it is two fresh ones bitwise.

    `_adjoint_jvp_core` runs `head_pullback` twice at one state (the primal chain, the cotangent's
    tangent), and each would re-linearize the θ-state map eagerly (step 5's
    ``jax.vjp(state_of, *prim)``): a dict local to the call carries the first pullback to the
    second.

    1. Values: two `head_pullback` calls on two cotangents through one shared dict are bitwise the
       same calls each linearizing afresh, on every output.
    2. Wiring: inside one fused call both chains receive the same dict, and it holds one entry. The
       negative control drops the argument at `cotangent_chain`; the clause then refuses, the
       injection asserted to have landed first.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        monkeypatch: Patches `FOBackend.head_pullback` with a spy, then drops the dict at
            `cotangent_chain`.
    """
    check_the_fused_backward_step_SHARES_one_theta_state_pullback_and_it_is_two_fresh_ones_BITWISE(
        monkeypatch, rig
    )
