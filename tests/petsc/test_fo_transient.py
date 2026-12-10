"""The owned solver inside the composed model.

Every gate before this one drives ``FOBackend`` directly at one or a few states. A solver can pass
every assembly and gradient gate and still fail the first time ice extent changes under it, which is
what this module exists to catch, and it is the step that moves the solver from "correct at a state"
to "usable in a run".

The backend emits the file edge set (3510 edges on mismip 8 km) while ``Mesh`` carries only interior
edges (3120), so an identity output convention is wrong, and the engine fails loudly on the shape
rather than silently mis-associating velocities. ``FOSolver`` carries that convention; see its
docstring.

What is here and what is not. The free-running pass — FO on its own trajectory — is here, because it
needs no container. A prescribed-state pass drives both solvers from the same state sequence and
therefore needs MALI, i.e. the container; it is not here, and a one-sided timing is not reported as
if it were the comparison.
"""

import json
import os
import time
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.reference import pin_mali_config as _pin_mali_config
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.reference import select_variant_modes as _select_variant_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    import types
    from collections.abc import Callable, Iterator

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.mesh.fem import FemGrid
    from jaxmali.model import Process, Trajectory
    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext, FOSolveResult

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_BUNDLE = "mismipplus_8000m_transient10y_gl"

#: The banked arms live under `$JAXMALI_RUNS_DIR`. "" when unset, so every `os.path.exists(bank)`
#: guard below turns an unset environment into the skip it already writes rather than a wrong path.
_RUNS_DIR = os.environ.get("JAXMALI_RUNS_DIR", "")


def _banked(name: str) -> str:
    return os.path.join(_RUNS_DIR, name) if _RUNS_DIR else ""


# The flip is pinned by a designed SMB. It has to be: this fixture's initial state is uniform ~100 m
# ice on 1085 cells with 20 bare, so nothing is near the 10 m dynamic threshold and a passive run
# flips nothing (measured: 4 steps x 0.25 yr -> 0 flips). -60 m/yr over 5 x 0.5 yr removes 150 m
# from a 6-cell margin band, which crosses with margin.
_DT, _N_STEPS, _SMB_RATE, _BAND = 0.5, 5, -60.0, 6
_EXPECT: dict = dict(
    min_flips=1,  # a flat trajectory gates nothing
    fd_rel=1.0e-6,  # the mask-flip class, on our grid
    # The step is chosen from a measured convergence sweep, not picked. The FD error
    # grows as eps shrinks — 1.23e-07, 2.54e-07, 1.90e-06, 8.37e-06 at eps/mu =
    # 1e-3, 3e-4, 1e-4, 3e-5 — which is cancellation, not truncation (truncation
    # falls as eps^2). Cause: the objective's baseline. Total ice volume is ~7e12 m3
    # while the perturbation moves it by ~3e2 m3, so differencing two nearly equal
    # huge numbers loses ~2.5e-6 relative in f64 before the solver's own 1e-5
    # convergence tolerance is even counted. Fixed both ways below: the objective is
    # the volume change (same gradient, H0 is constant — a ~700x smaller baseline)
    # and the step sits at the sweep's best decade.
    mu_eps=1.0e-3,
)


@pytest.fixture(scope="module")
def rig(suite_bundle: "Callable[[str], str]") -> "Iterator[tuple]":
    """The module's FO backend and solver at the bundle's state, in MALI's configuration.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Yields:
        ``(mesh, config, backend, solver)``.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    root = suite_bundle(_BUNDLE)
    from jaxmali.reference import REGISTRY

    run = os.path.join(root, *REGISTRY[_BUNDLE].run_subdir.split("/"))
    if not os.path.exists(os.path.join(run, "landice_grid.nc")):
        pytest.skip(f"{_BUNDLE} not staged: no landice_grid.nc at {run}")
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = _pin_mali_config(config_from_template(run))  # MALI's config, explicit
    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # MALI's config, explicit
    slv = FOSolver(be)
    yield mesh, cfg, be, slv
    be.close()


def _dynamic(
    be: "FOBackend", cfg: "Config", bed: "np.ndarray | jax.Array", h: "np.ndarray"
) -> "np.ndarray":
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

    cm, _, _ = mali_masks(
        be.static.adj,
        np.asarray(h),
        bed,
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )
    return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0


def _margin_band(be: "FOBackend", h0: "np.ndarray", k: int) -> "np.ndarray":
    coc = np.asarray(be.static.adj.cells_on_cell)
    bare = np.flatnonzero(h0 <= 0.0)
    nbrs: set = set()
    for c in bare:
        nbrs.update(int(x) for x in coc[c] if 0 <= x < h0.size and h0[x] > 0)
    return np.array(sorted(nbrs)[:k])


def test_fo_runs_the_composed_model_across_a_mask_flip(rig: dict) -> None:
    """The FO solver runs the composed model across a mask flip.

    The integration gate: trajectory stable, H >= 0, the mask actually flips, the FEM grid
    regenerates a counted number of times, and the adjoint is FD-correct through a trajectory that
    contains the flip.

    The FD arm differentiates ``muFriction``, deliberately, and this is the row's most important
    design choice. Perturbing thickness would move the flip itself, and the cell-mask staircase is a
    known 1.65x misprediction at a coherent crossing — an FD-vs-adjoint row across it would be
    re-measuring that staircase, not testing the transient adjoint. ``muFriction`` changes the
    velocity without moving the threshold, so the row asks the actual transient integration
    question: is the adjoint correct through a trajectory whose extent changed? The flip-set
    stability under the perturbation is asserted, so the row cannot silently degrade into a
    staircase measurement.

    The external element: the flip is driven by a designed SMB the solver has no part in choosing,
    and the flip set is recomputed from ``mali_masks`` — a model-side closure — rather than from
    anything the solver reports.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOBackend

    mesh, cfg, be, slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    bed = np.asarray(be.static.bed_file, dtype=np.float64)
    mu0 = np.asarray(be.static.mu_file, dtype=np.float64)

    band = _margin_band(be, h0, _BAND)
    assert band.size == _BAND, f"only {band.size} margin cells — the SMB band is short"
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE

    # Count the FEM-grid regenerations and the solver calls (a regen per step would mean the
    # structure is thrashing).
    counts = {"solves": 0, "regens": 0}
    orig = FOBackend.construct
    last: dict = {"key": None}

    def counting(self: "FOBackend", theta: dict) -> tuple:
        out = orig(self, theta)
        counts["solves"] += 1
        if self.ctx_key != last["key"]:
            counts["regens"] += 1
            last["key"] = self.ctx_key
        return out

    cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb_field), bed_topography=bed)

    def trajectory(mu: "jax.Array") -> "tuple[Trajectory, tuple[Process, ...]]":
        vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu}))
        procs = compose(solver=vel, conservation=(cont,))
        u0 = slv.solve(
            mesh,
            __import__("jaxmali.core.state", fromlist=["ModelState"]).ModelState(
                H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)
            ),
            {"muFriction": mu},
        )
        from jaxmali.core.state import ModelState

        # Warm-seeded. Unseeded, this row costs 28 solves / 224 Newton, every step cold at 8, and
        # `053df74` made the seed shape-stable across exactly the extent change this row forces.
        # Seeding carries the previous step's converged u*, so on this forced trajectory the Newton
        # sequence drops from [8, 8, 8, 8, 8] to [8, 5, 4, 3, 4] (measured).
        #
        # Safe for this row's assertions, and each was checked rather than assumed: step 0 is
        # bitwise (`initial_seed` is zeros, |d| = 0.0 at the solver); `du*/dseed = 0` at convergence
        # is the IFT's own statement and was measured bitwise across regimes, so `jax.grad` is
        # untouched; and both FD arms take the same seed so the secant stays symmetric. The one
        # thing that could move is the flip set, which the row already asserts — so if seeding moved
        # it, this row fails loudly rather than drifting.
        st0 = ModelState(H=jnp.asarray(h0), u_edge=u0, solver_seed=slv.initial_seed())
        return forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS), procs

    setattr(FOBackend, "construct", counting)
    try:
        d0 = _dynamic(be, cfg, bed, h0)
        t0 = time.perf_counter()
        traj, procs = trajectory(jnp.asarray(mu0))
        wall = time.perf_counter() - t0
        hN = np.asarray(traj.state.H)
        dN = _dynamic(be, cfg, bed, hN)
        flipped = np.flatnonzero(dN != d0)

        # the objective: total ice volume at the end — a scalar the whole trajectory
        # feeds, so its gradient exercises every step's adjoint
        area = np.asarray(mesh.area_cell)

        h0_j = jnp.asarray(h0)

        def _run(mu: "jax.Array") -> tuple:
            """The trajectory and its scalar objective from one forward run.

            One run, not two. A ``volume(mu)`` that ran ``trajectory(mu)`` and discarded the
            trajectory would make the flip-set check re-run the same two ``mu`` to recover the
            state: six forward trajectories for four arms' worth of information. Priced from this
            row's own banked artifact (``fo_transient_p24b_*.npz``: wall_forward 51.53 s,
            wall_adjoint 59.60 s of a 174.65 s row, so the four remaining trajectories are 15.88 s
            each), the recomputation costs **31.8 s, 18% of the row**, for zero coverage.

            Bitwise-identical by construction, not by tolerance: the FD scalar and the flip set come
            from the same trajectory object, so they cannot disagree even in principle.

            Args:
                mu: The friction coefficient.

            Returns:
                ``(trajectory, volume change)``.
            """
            t, _ = trajectory(mu)
            # The volume change, not the volume: H0 is a constant so the gradient is
            # identical, while the FD baseline drops from ~7e12 to ~1e10 m3 and the
            # cancellation noise with it. See _EXPECT["mu_eps"].
            return t, jnp.sum(jnp.asarray(area) * (t.state.H - h0_j))

        def volume(mu: "jax.Array") -> "jax.Array":
            return _run(mu)[1]

        tg = time.perf_counter()
        g = np.asarray(jax.grad(volume)(jnp.asarray(mu0)))
        wall_adj = time.perf_counter() - tg

        probe = int(np.argmax(np.abs(g)))
        eps = _EXPECT["mu_eps"] * max(abs(float(mu0[probe])), 1.0)
        mp = jnp.asarray(mu0).at[probe].add(eps)
        mm = jnp.asarray(mu0).at[probe].add(-eps)
        # One trajectory per FD arm, giving both the scalar and the state. Not merged with the
        # ``jax.grad`` arm above (which also evaluates the mu0 trajectory): ``has_aux=True`` would
        # recover the state from it, but ``wall_forward`` and ``wall_adjoint`` are separately banked
        # and cited (5.17 s/step and 46.1 s), and merging the arms destroys that split for ~16 s.
        tp, vp_j = _run(mp)
        tm, vm_j = _run(mm)
        vp, vm = float(vp_j), float(vm_j)
        fd = (vp - vm) / (2 * eps)
        # the perturbation must not move the flip set, or this is a staircase row
        flip_p = np.flatnonzero(_dynamic(be, cfg, bed, np.asarray(tp.state.H)) != d0)
        flip_m = np.flatnonzero(_dynamic(be, cfg, bed, np.asarray(tm.state.H)) != d0)
    finally:
        setattr(FOBackend, "construct", orig)

    rel = abs(float(g[probe]) - fd) / max(abs(fd), 1e-300)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_transient_p24b_{_BUNDLE}.npz"),
        h0=h0,
        hN=hN,
        flipped=flipped,
        band=band,
        gradient=g,
        probe=probe,
        analytic=float(g[probe]),
        fd=fd,
        rel=rel,
        wall_forward=wall,
        wall_adjoint=wall_adj,
        solves=counts["solves"],
        regens=counts["regens"],
        n_steps=_N_STEPS,
        dt=_DT,
    )
    print(
        f"\nFO transient [{_BUNDLE}]: {_N_STEPS} x {_DT} yr in {wall:.1f}s "
        f"({wall / _N_STEPS:.2f}s/step); H [{hN.min():.4f}, {hN.max():.2f}]; "
        f"mask flips {flipped.size}; grid regens {counts['regens']} over "
        f"{counts['solves']} constructs; adjoint {wall_adj:.1f}s; "
        f"d(volume)/dmu[{probe}] analytic {g[probe]:.9e} vs fd {fd:.9e} rel {rel:.3e}"
    )

    # ---- Coverage first: the flip must actually happen, or nothing is gated -------
    assert flipped.size >= _EXPECT["min_flips"], (
        f"only {flipped.size} dynamic-mask flips over the trajectory — a flat run "
        "gates nothing, which is exactly what the transient integration exists to avoid. Measured "
        "with "
        f"this SMB schedule: 6 flips; a passive run flips 0."
    )
    # and the FD arm must not be measuring the mask staircase
    assert np.array_equal(flip_p, flipped) and np.array_equal(flip_m, flipped), (
        f"the muFriction perturbation MOVED the flip set ({flip_p.size}/{flip_m.size} "
        f"vs {flipped.size}) — this row would then be re-measuring the cell-mask "
        "staircase (a known 1.65x misprediction), not the transient adjoint"
    )

    # ---- the integration gates ---------------------------------------------------
    assert np.isfinite(hN).all(), "the trajectory produced non-finite thickness"
    assert hN.min() >= 0.0, f"negative thickness {hN.min():.6e} — mass went negative"
    assert hN.max() < 10.0 * float(h0.max()), (
        f"H grew to {hN.max():.3f} from {h0.max():.3f} — the trajectory is unstable"
    )
    # the FEM grid must regenerate, and not once per solve
    assert 1 <= counts["regens"] < counts["solves"], (
        f"{counts['regens']} regens over {counts['solves']} constructs: 0 means the "
        "structure never followed the extent change, and one-per-construct means it "
        "is thrashing"
    )
    # compose order is the composer's, not the caller's
    assert len(procs) == 2, f"compose returned {len(procs)} processes, expected 2"

    # ---- the adjoint through the flip --------------------------------------------
    assert rel < _EXPECT["fd_rel"], (
        f"d(volume)/dmu disagrees with central FD by {rel:.3e} > {_EXPECT['fd_rel']:.0e} "
        "through a trajectory containing a mask flip. The gradient is correct at a "
        "state (every adjoint row) and this is the first row that runs it through a run."
    )
    assert abs(float(g[probe])) > 0.0, "the probe cell has no sensitivity — pick another"


# MALI's banked transient trajectory (run 1, in-container). Its own bank:
# p10_adjoint_attribution.json holds single solves (fwd_s1, fwd_s0, adj_s0_seeded) and no transient
# MALI timing.
#
# Same fixture, same designed SMB band, same dt, same NOX Test 0 at 1e-5, np=1.
_MALI_TRANSIENT: dict = dict(
    bank="mali_transient_trajectory.json",  # under $JAXMALI_RUNS_DIR
    n_cells=1105,
    per_step_wall=[5.6349, 6.4539, 5.6631, 5.6269, 6.4476],
    wall_mean=5.9653,
    wall_min=5.6269,
    newton_per_solve=8,  # NOX's own "Nonlinear Solver Step 8 -- (Converged!)"
    per_newton=0.7457,
    fem_regenerations=3,
    h_max_final=102.882,
    # The seeding regime is part of the BANK, because it is the condition the Newton count is only a
    # symptom of. Run 1 ran MALI cold (warm_start=False, its restart-bitwise mode): the resident
    # rolling guess is never written, so every solve starts from the file/Dirichlet values.
    warm_start=False,
    seeding="cold: file/Dirichlet values, no rolling guess",
)

# MALI warm on the same forced trajectory (run 1c, in-container, warm_start=True). The production
# regime: nobody runs MALI cold in anger — cold is its restart-bitwise mode — so a cold-only
# comparison is fair but not production. Banked at
# $JAXMALI_RUNS_DIR/mali_transient_trajectory_warm.json.
_MALI_TRANSIENT_WARM: dict = dict(
    warm_start=True,
    seeding="warm: resident rolling guess",
    per_step_wall=[0.6281, 6.2242, 4.4438, 3.4014, 5.2789],
    newton_per_solve=[0, 5, 4, 3, 4],  # NOX's own output; step 0 free from file values
    # Steps 1-4 are the like-for-like window: FO seeded reads Newton [5, 4, 3, 4] there
    # too — IDENTICAL counts, sum 16 on both sides — so those four steps compare exactly.
    # Step 0 is excluded because the two solvers get different free lunches there: MALI's
    # file values are already converged at h0 (0 Newton, 0.63 s) while FO's initial_seed
    # is zeros by design (8 Newton), which is a seeding-convention difference, not a
    # solver-speed one.
    steps_1_4_wall=19.3483,
    steps_1_4_newton=16,
)

# The four regimes, measured on a zero-SMB (regeneration-free) 5-step trajectory so the seed's shape
# is stable and nothing else moves. H_max 102.8818 in every row, so all four are the same problem.
#
#   regime                          s/step   Newton          per-Newton
#   MALI cold (warm_start=0)        6.0184   8               0.752
#   MALI warm (warm_start=1)        2.2667   ~0 then 2-3     —
#   FO cold (unseeded)              3.2429   [8,8,8,8,8]     0.405
#   FO warm (seed=zeros)            1.6922   [8,3,3,3,3]     0.423
#   FO warm (seed=converged u*)     1.1725   [0,3,3,3,3]     0.489
#
# cold-vs-cold 1.86x, warm-vs-warm 1.93x. Both regimes favour FO by ~1.9x, which is a far more
# robust statement than any single-regime ratio.
#
# And A STRUCTURAL asymmetry: a seed on the node space of the culled grid changes size when the FEM
# grid regenerates (measured: "Expected (12078, 2), Actual (12012, 2)" the moment a mask flip
# fires), while MALI's rolling guess is on the cell space (1105, always) and is shape-stable. FO's
# seed therefore crosses the graph on the cell space
# (`test_the_seed_is_shape_stable_and_survives_a_flip`). This gate runs FO unseeded, cold against
# MALI cold; warm against warm is `test_fo_warm_beats_mali_warm_on_the_production_regime`.


# Timing — gate A. It fails under -m petsc -n 4: it does not break, it correctly refuses a contended
# wall clock.
@pytest.mark.timing
def test_fo_transient_step_beats_mali_per_step_and_per_newton(
    rig: dict, same_host_kind: "Callable[..., None]"
) -> None:
    """Gate A — the transient wall-clock gate, against MALI's own banked transient.

    Modelled on ``test_forward_wall_clock_vs_mali``, which asserts ``wall <= _MALI_FWD_S1_WALL``
    with MALI's number banked, same mesh, warm against warm, same convergence class, np=1. This is
    the per-step analogue.

    The bar is run 1's number, not 1.825 s, and that is the whole point. The 1.825 s figure was
    measured at ``H x 1.002`` with no mask change, no regeneration and an immediate warm start —
    conditions a real transient step does not provide. Gating a transient step against it would
    compare a step to a benchmark taken under easier conditions. Receipt for how much easier: that
    solve took **2** Newton iterations; a real step here takes **8**.

    The divergence this gate closes, and it reconciles once normalised by Newton count — which is
    the localised cause:

      | measurement | s | Newton | s/Newton |
      |---|---|---|---|
      | FO, warm benchmark (H x 1.002) | 0.882 | 2 | 0.441 |
      | FO, transient step | 4.183 | 8 | **0.432** |
      | MALI, fwd_s1 | 1.825 | 3 | 0.608 |
      | MALI, transient (run 1) | 5.965 | 8 | **0.746** |

    FO's per-Newton cost is the same (0.432 vs 0.441, 2% apart) in the transient as at the
    benchmark, so nothing about FO got slower — a transient step simply needs 4x the Newton
    iterations. The "2.07x faster" claim is over-scoped read as a per-step figure: it is a
    2-versus-3-Newton wall ratio, not a per-step or per-unit-work statement, and it is cited with
    the per-Newton number.

    And the 4.5 s/solve and 3.2 s/solve figures are not comparable: they are the memory-parity case
    (``memory_parity_8km``, jax-mali+MALI and stock MALI respectively), a different case on the same
    8 km mesh. Normalised they give ~0.75 s/Newton, which agrees with run 1's 0.746 — so all four
    MALI numbers are one consistent picture, and none of them is a transient per-step figure.

    The decomposition that localised it (banked, ``fo_transient_decomposition.json``), summing to
    the measured step with the residual stated:

        mesh_construction        0.0959 s/step   2.3%   <- the prime suspect, exonerated
        context_rebuild (regen)  0.4913 s/step  11.7%
        snes_solve               3.4591 s/step  82.7%
          jacobian_blocks  38.4% (40 calls) | residual 28.1% (55) | ksp_pc_other 8.9%
        residual (prognostic+compose+jax)  3.3%

    Like-for-like, checked rather than assumed: same fixture, same 1105-cell mesh, same designed SMB
    band and rate, same dt, same NOX Test 0 at 1e-5, np=1, and the two trajectories agree on final
    H_max (102.88 vs 102.882) — which is the check that makes the wall comparison meaningful rather
    than two different problems. MALI regenerates its FEM grid too (3 times here, from its own
    instrumentation), so neither side is being charged for work the other skips.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        same_host_kind: Skips unless the host is the kind the row's bank was read on.
    """
    same_host_kind()
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process

    mesh, cfg, be, slv = rig
    if int(mesh.n_cells) != _MALI_TRANSIENT["n_cells"]:
        pytest.skip(
            f"mesh has {mesh.n_cells} cells, MALI's bank is {_MALI_TRANSIENT['n_cells']} — "
            "not the same case, so the wall comparison would not be like-for-like"
        )
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    bed = np.asarray(be.static.bed_file, dtype=np.float64)
    mu = jnp.asarray(np.asarray(be.static.mu_file, dtype=np.float64))
    band = _margin_band(be, h0, _BAND)
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE

    cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb_field), bed_topography=bed)
    vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu}))
    procs = compose(solver=vel, conservation=(cont,))
    u0 = slv.solve(
        mesh, ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)), {"muFriction": mu}
    )
    st0 = ModelState(H=jnp.asarray(h0), u_edge=u0)

    newtons = []
    from jaxmali.solver.fo.solve import FOSolveContext

    orig = FOSolveContext.solve

    def counting(self: "FOSolveContext", *a: object, **k: object) -> "FOSolveResult":
        r = orig(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        newtons.append(int(r.newton_iterations))
        return r

    setattr(FOSolveContext, "solve", counting)
    try:
        t0 = time.perf_counter()
        traj = forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS)
        wall = time.perf_counter() - t0
    finally:
        setattr(FOSolveContext, "solve", orig)

    hN = np.asarray(traj.state.H)
    per_step = wall / _N_STEPS
    n_mean = float(np.mean(newtons)) if newtons else float("nan")
    per_newton = per_step / n_mean if n_mean else float("nan")
    mali_step = _MALI_TRANSIENT["wall_mean"]
    mali_pn = _MALI_TRANSIENT["per_newton"]

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_vs_mali_transient_step.npz"),
        fo_wall_total=wall,
        fo_per_step=per_step,
        fo_newtons=np.array(newtons),
        fo_per_newton=per_newton,
        fo_h_max=float(hN.max()),
        mali_per_step=mali_step,
        mali_per_newton=mali_pn,
        mali_newton=_MALI_TRANSIENT["newton_per_solve"],
        mali_h_max=_MALI_TRANSIENT["h_max_final"],
        mali_per_step_wall=np.array(_MALI_TRANSIENT["per_step_wall"]),
    )
    print(
        f"\nGATE A [{_BUNDLE}, {mesh.n_cells} cells, np=1, NOX Test 0 @1e-5]:"
        f"\n  FO    {per_step:.4f} s/step, Newton {newtons} (mean {n_mean:.2f}), "
        f"{per_newton:.4f} s/Newton, H_max {hN.max():.3f}"
        f"\n  MALI  {mali_step:.4f} s/step (banked, min {_MALI_TRANSIENT['wall_min']:.4f}), "
        f"Newton {_MALI_TRANSIENT['newton_per_solve']}, {mali_pn:.4f} s/Newton, "
        f"H_max {_MALI_TRANSIENT['h_max_final']:.3f}"
        f"\n  ratio {mali_step / per_step:.3f}x per step, {mali_pn / per_newton:.3f}x per Newton"
    )

    # ---- Like-for-like first: the two runs must be the same problem -------------
    assert abs(float(hN.max()) - _MALI_TRANSIENT["h_max_final"]) < 0.05, (
        f"final H_max {hN.max():.4f} vs MALI's banked {_MALI_TRANSIENT['h_max_final']:.4f} — "
        "the two trajectories are not the same problem, so no wall comparison between "
        "them means anything"
    )
    # The regime is the condition; the Newton count is the symptom. Asserting only the symptom lets
    # two different regimes coincide on a count and read as like-for-like. FO takes the unseeded
    # branch iff state0 carries no solver_seed.
    assert getattr(st0, "solver_seed", None) is None, (
        "this gate's FO arm must run UNSEEDED, because MALI's bank is cold "
        f"({_MALI_TRANSIENT['seeding']}). A seeded FO arm against a cold MALI bank "
        "would compare two regimes: measured, seeding FO takes it from "
        "8 Newton/3.24 s to 3 Newton/1.17 s on a regeneration-free trajectory."
    )
    assert _MALI_TRANSIENT["warm_start"] is False, (
        "the banked MALI arm was authored with warm_start=True, so it carried a "
        "rolling guess while FO starts cold — re-bank or seed FO to match"
    )
    assert n_mean == float(_MALI_TRANSIENT["newton_per_solve"]), (
        f"FO takes {n_mean} Newton steps against MALI's banked "
        f"{_MALI_TRANSIENT['newton_per_solve']}. The comparison is still valid per "
        "STEP, but the per-NEWTON row below is then comparing different work — "
        "re-bank rather than reinterpret."
    )

    # ---- Gate A: the transient step, against MALI's banked transient step -------
    assert per_step <= mali_step, (
        f"FO's transient step is {per_step:.4f} s against MALI's banked "
        f"{mali_step:.4f} s/step at the SAME Newton count on the SAME fixture. The bar "
        "is run 1's number, deliberately, not fwd_s1's 1.825 s — that was 2 Newton at "
        "H x 1.002 with no regeneration."
    )
    # and per unit of work, which is the durable statement
    assert per_newton <= mali_pn, (
        f"FO is {per_newton:.4f} s/Newton against MALI's {mali_pn:.4f} — slower per unit "
        "of work, which no amount of Newton-count accounting would excuse"
    )
    # Coverage: the gate must be able to fail. A trivially small step count or a
    # collapsed trajectory would make the timing meaningless.
    assert len(newtons) >= _N_STEPS, f"only {len(newtons)} solves over {_N_STEPS} steps"
    assert per_step > 0.5, (
        f"{per_step:.4f} s/step is implausibly fast for an 8 km 8-Newton step — the "
        "trajectory probably collapsed or the solve is being skipped"
    )


def test_the_seed_is_shape_stable_and_survives_a_flip(rig: dict) -> None:
    """FO's warm SEED on a shape-stable space: the seeded scan traces across a regeneration.

    The hazard: a seed on the node space of the culled grid changes size when the FEM grid
    regenerates, so a seeded scan dies on ``pure_callback``'s fixed declared shape the moment a mask
    flips — measured as ``Expected (12078, 2), Actual (12012, 2)``. MALI never has this problem
    because its rolling guess is on the cell space, which is why it never has to null its guess
    across a regeneration.

    The space: the seed crosses the graph on ``(n_cells, n_if, 2)`` — MALI's own space, shape-stable
    by construction. The node→cell direction is the same index pair ``u_edge_from_nodes`` already
    scatters through (``seed_index``), reused rather than restated so the two directions cannot
    drift; cell→node is that pair as a gather. A node that entered the dynamic set this step reads a
    slot never written this run, which is zero — exactly what MALI's guess gives for a previously
    non-dynamic cell, since MALI zeroes velocities off the dynamic set. Same answer, not a new
    convention.

    Storage is priced, not guessed: ``2*nCells*nIfaces*8 B`` = 194 KB/step at 8 km and 9.4 MB/step
    on a continental mesh, ~1.2 GB at 130 steps — inside the carry's prediction (~1.6 GB).

    The five rows, each with its external element:

    1. **The seeded scan traces across a flip.** The external element is the designed SMB, which
       forces the flip regardless of what the seed machinery does, and the flip count is asserted —
       a flat trajectory gates nothing.
    2. **Newton counts drop.** Measured [8, 8, 8, 8, 8] → **[8, 5, 4, 3, 4]** on the forced
       trajectory. The sequence is reported, not a mean: step 0 is cold by construction
       (``initial_seed`` is zeros) and the forced state moves hard each step, so the benefit is
       smaller here than on a quiet trajectory, where the same change gives [8, 3, 3, 3, 3] and
       halves the wall.
    3. **The step-0 bitwise contract survives** (``head.py``'s ``initial_seed``). The external
       element is the zero seed: it must project to the same starting iterate the unseeded path
       builds. Asserted where the contract lives — at the solver, where seeded and unseeded step 0
       agree bitwise (measured |d| = 0.0). The composed step differs by ~1.4e-14 (rel ~1e-16, one
       ULP) because a seeded node returns extra outputs and XLA fuses the downstream continuity step
       differently; that is reassociation of an identical computation, so it is bounded rather than
       asserted bitwise, and the bound is stated in ULPs rather than fitted.
    4. **Gradients bitwise across regimes.** ``du*/dseed = 0`` at convergence is the IFT statement,
       so a seed change must not move any gradient. Strongest row and cheapest: measured **exactly
       0.0**. The external element is the IFT itself — the prediction is made by the mathematics,
       not by the implementation.
    5. Purity: the order-independence conformance row stays at exactly 0.0 and the seed remains a
       DECLARED node argument. Bound in ``test_fo_backend.py``, not restated here (that row owns the
       property; duplicating it would give two places to drift).

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.solve import FOSolveContext

    mesh, cfg, be, slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    bed = np.asarray(be.static.bed_file, dtype=np.float64)
    mu = jnp.asarray(np.asarray(be.static.mu_file, dtype=np.float64))
    band = _margin_band(be, h0, _BAND)
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE
    cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb_field), bed_topography=bed)
    vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu}))
    procs = compose(solver=vel, conservation=(cont,))
    u0 = slv.solve(
        mesh, ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)), {"muFriction": mu}
    )
    seed0 = slv.initial_seed()
    n_cells, n_if = int(be.static.h_file.size), int(be.static.n_if)
    assert np.asarray(seed0[0]).shape == (n_cells, n_if, 2), (
        f"initial_seed is {np.asarray(seed0[0]).shape}, not the shape-stable "
        f"({n_cells}, {n_if}, 2) — a node-space seed cannot trace across a flip"
    )

    d0 = _dynamic(be, cfg, bed, h0)
    newtons = []
    orig = FOSolveContext.solve

    def counting(self: "FOSolveContext", *a: object, **k: object) -> "FOSolveResult":
        r = orig(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        newtons.append(int(r.newton_iterations))
        return r

    out: dict = {}
    # Walls are kept separate from the asserted values, deliberately: a dict the asserts read that
    # also holds a `perf_counter` result reads as a timing gate, which this row is not (it asserts
    # on H and on gradients; the walls are reported). Mixing a timing into the structure the asserts
    # read is how a row's category becomes unreadable. Two dicts, no mark.
    walls = {}
    setattr(FOSolveContext, "solve", counting)
    try:
        for label, sd in (("unseeded", None), ("unseeded_again", None), ("seeded", seed0)):
            st0 = (
                ModelState(H=jnp.asarray(h0), u_edge=u0)
                if sd is None
                else ModelState(H=jnp.asarray(h0), u_edge=u0, solver_seed=sd)
            )
            newtons.clear()
            t0 = time.perf_counter()
            traj = forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS)
            wall = time.perf_counter() - t0
            hN = np.asarray(traj.state.H)
            n5 = list(newtons)  # snapshot before the extra one-step run appends to it
            one = np.asarray(forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=1).state.H)
            walls[label] = wall
            out[label] = dict(
                newtons=n5,
                h=hN.copy(),
                h1=one.copy(),
                flips=int((_dynamic(be, cfg, bed, hN) != d0).sum()),
            )
        # ---- The ladder is per SOLVE, not cumulative --
        # `PETSc.SNES.setConvergenceHistory`'s ``reset`` defaults to false in petsc4py, so
        # a reused SNES appends every solve's ladder to the previous one and
        # `f_history[0]` stays the first solve's initial residual forever —
        # measured here as lengths 9, 13, 17, 20, 24 with `f_norm_start` reporting
        # the cold 3.8954e+03 on all five. It is asserted on this row because this
        # is where consecutive solves share a context, which is the only path the
        # defect lives on; a row that rebuilds every solve cannot fail on it.
        #
        # Coverage asserted: at least three solves must have run on one context,
        # or the accumulation has nothing to accumulate.
        _log = [r for r in be.solve_log if len(r["f_ladder"])]
        assert len(_log) >= 3, f"only {len(_log)} solves logged a ladder"
        assert len({r["context_builds"] for r in _log}) < len(_log), (
            "every solve rebuilt its context — this row cannot see a cumulative history"
        )
        for _i, _r in enumerate(_log):
            assert len(_r["f_ladder"]) == _r["newton"] + 1, (
                f"solve {_i}: ladder {len(_r['f_ladder'])} entries for "
                f"{_r['newton']} Newton steps — the history is cumulative"
            )

        # Row 3 at the solver, where the contract lives
        u_un = np.asarray(
            slv.solve(mesh, ModelState(H=jnp.asarray(h0), u_edge=u0), {"muFriction": mu})
        )
        seeded_out = slv.solve(
            mesh,
            ModelState(H=jnp.asarray(h0), u_edge=u0, solver_seed=seed0),
            {"muFriction": mu},
        )
        u_sd = np.asarray(seeded_out[0] if isinstance(seeded_out, tuple) else seeded_out)
        # Row 4: gradients across regimes
        area = jnp.asarray(np.asarray(mesh.area_cell))
        h0j = jnp.asarray(h0)

        def volume(m: "jax.Array", sd: tuple | None) -> "jax.Array":
            v = velocity_process(lambda me, s, c: slv.solve(me, s, {"muFriction": m}))
            pr = compose(solver=v, conservation=(cont,))
            s0 = (
                ModelState(H=h0j, u_edge=u0)
                if sd is None
                else ModelState(H=h0j, u_edge=u0, solver_seed=sd)
            )
            return jnp.sum(
                area * (forward(mesh, cfg, s0, None, pr, dt=_DT, n_steps=3).state.H - h0j)
            )

        g_un = np.asarray(jax.grad(lambda m: volume(m, None))(mu))
        g_sd = np.asarray(jax.grad(lambda m: volume(m, seed0))(mu))
    finally:
        setattr(FOSolveContext, "solve", orig)

    h_gap = float(np.abs(out["unseeded"]["h"] - out["seeded"]["h"]).max())
    # The control: the solver's own run-to-run spread at the same regime. The forward is not
    # bitwise-reproducible across successive calls in a warm context — a warm PC reused from the
    # previous solve changes the Krylov path, measured at ~1e-15 relative on u* (the
    # order-independence row) — and over 5 continuity steps that compounds. So the bar for "the seed
    # changed nothing" is what the solver does when nothing changed, not a fitted tolerance.
    h_control = float(np.abs(out["unseeded"]["h"] - out["unseeded_again"]["h"]).max())
    # Step 0 is where initial_seed's contract lives, so that is where it is judged.
    step0_gap = float(np.abs(out["unseeded"]["h1"] - out["seeded"]["h1"]).max())
    step0_control = float(np.abs(out["unseeded"]["h1"] - out["unseeded_again"]["h1"]).max())
    ulp = float(np.spacing(np.abs(out["unseeded"]["h"]).max()))
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_seed_shape_stable.npz"),
        seed_shape=np.array(np.asarray(seed0[0]).shape),
        newtons_unseeded=np.array(out["unseeded"]["newtons"]),
        newtons_seeded=np.array(out["seeded"]["newtons"]),
        wall_unseeded=walls["unseeded"],
        wall_seeded=walls["seeded"],
        flips=out["seeded"]["flips"],
        h_gap=h_gap,
        ulp=ulp,
        u_step0_gap=float(np.abs(u_un - u_sd).max()),
        grad_gap=float(np.abs(g_un - g_sd).max()),
    )
    print(
        f"\nSEED SHAPE-STABILITY [{_BUNDLE}], seed {np.asarray(seed0[0]).shape}:"
        f"\n  unseeded {walls['unseeded'] / _N_STEPS:.4f} s/step  Newton "
        f"{out['unseeded']['newtons']}  flips {out['unseeded']['flips']}"
        f"\n  seeded   {walls['seeded'] / _N_STEPS:.4f} s/step  Newton "
        f"{out['seeded']['newtons']}  flips {out['seeded']['flips']}"
        f"\n  STEP 0: H seed-vs-none {step0_gap:.3e} against control {step0_control:.3e}"
        f"\n  5 STEPS (reported, not gated): seed-vs-none {h_gap:.3e} vs control "
        f"{h_control:.3e} — warm-starting lands elsewhere in the convergence ball"
        f"\n  gradient |d| {np.abs(g_un - g_sd).max():.3e}"
    )

    # Row 1 — it traces, and the flip is real
    assert out["seeded"]["flips"] >= _EXPECT["min_flips"], (
        f"the seeded run produced {out['seeded']['flips']} mask flips — a flat "
        "trajectory gates nothing, and this row exists because a flip is what broke "
        "the node-space seed"
    )
    assert out["seeded"]["flips"] == out["unseeded"]["flips"], (
        "the two regimes flipped different cell counts, so they are not the same "
        "trajectory and nothing below is a comparison"
    )
    # Row 2 — the counts drop, reported as a sequence
    assert len(out["seeded"]["newtons"]) == _N_STEPS
    assert out["seeded"]["newtons"][0] == out["unseeded"]["newtons"][0], (
        "step 0 must cost the SAME as unseeded — initial_seed is zeros by design"
    )
    assert sum(out["seeded"]["newtons"][1:]) < sum(out["unseeded"]["newtons"][1:]), (
        f"seeding did not reduce Newton work after step 0: "
        f"{out['seeded']['newtons']} vs {out['unseeded']['newtons']}"
    )
    # Row 3, in two halves, because only one of them is the seed's business.
    # (a) the starting iterate is provably IDENTICAL — structural, exact, and the
    #     actual content of initial_seed's contract: the zero seed must project to the
    #     same all-zero node iterate the unseeded path builds.
    theta0 = be.theta(None)
    _, _, fg0 = be.construct(theta0)
    projected = be.seed_to_nodes(np.asarray(seed0[0]), fg0)
    assert projected.shape == (be.construct(theta0)[0].coords.shape[0], 2)
    assert not projected.any(), (
        "initial_seed's zeros do not project to an all-zero node iterate, so a seeded "
        "step 0 starts somewhere the unseeded one does not"
    )
    # (b) the SOLVE is judged against the solver's own repeatability, not bitwise —
    #     because the forward is not bitwise across successive warm-context calls for
    #     reasons that have nothing to do with the seed. Asserting bitwise here would
    #     be asserting a property the solver does not have, and it would fail for the
    #     wrong reason.
    # The control selects the assertion rather than supplying a tolerance: the seed must not move
    # step 0 by more than the solver moves when nothing changes. When that control is 0.0 — as
    # measured here — this is a bitwise assertion, which is the strongest form available and the one
    # the contract deserves. Requiring the control to be nonzero to "bound" anything would have it
    # backwards: a bitwise-reproducible forward makes the row stronger, not unusable.
    assert step0_gap <= step0_control, (
        f"AT STEP 0, changing only the seed moved H by {step0_gap:.3e} against the "
        f"{step0_control:.3e} the solver moves when nothing changes (0.0 => bitwise is "
        f"required). Step 0 is where "
        "initial_seed's zeros are supposed to reproduce the unseeded iterate exactly, "
        "so this is the seed doing something beyond supplying a starting point."
    )
    # The 5-step divergence is reported, not gated, and the reason is not a tolerance:
    # a warm start converges to a different point inside the same convergence ball
    # (NOX stops at ||F||/sqrt(n) <= 1e-5), and that difference compounds. Measured
    # 4.4e-08 in H against a same-regime control of 1.4e-14. Gating it would be
    # asserting that warm-starting does not change the answer, which is false and is
    # not what initial_seed promises.
    assert h_gap > h_control, (
        f"the seeded and unseeded 5-step trajectories agree to {h_gap:.3e}, at or below "
        f"the {h_control:.3e} run-to-run control — then the seed is not being consumed "
        "at all and rows 1-2's Newton reduction has some other explanation"
    )
    # Row 4 — the IFT's own prediction
    assert np.array_equal(g_un.view(np.int64), g_sd.view(np.int64)), (
        f"the gradient moved by {np.abs(g_un - g_sd).max():.3e} when only the SEED "
        "changed. du*/dseed = 0 at convergence, so this is a defect in the adjoint's "
        "linearization point, not a tolerance"
    )


# Timing: it fails under -n 8, for the same reason.
@pytest.mark.timing
def test_fo_warm_beats_mali_warm_on_the_production_regime(
    rig: dict, suite_bundle: "Callable[[str], str]", same_host_kind: "Callable[..., None]"
) -> None:
    """Gate A's second row — the production regime, warm against warm.

    Gate A's first row is cold-against-cold, which is honest but is not how MALI is run: cold is its
    restart-bitwise mode. This row is the one a scientist's runtime actually depends on, and it
    settles whether the production ratio goes the other way.

    It does not. Steps 1-4, where both solvers take Newton [5, 4, 3, 4] (sum 16 — identical, so the
    window is exactly like-for-like):

      | | s/step | s/Newton |
      |---|---|---|
      | FO seeded | 3.0682 | 0.7670 |
      | MALI warm (banked) | 4.8371 | 1.2093 |
      | | **1.577x** | **1.577x** |

    Step 0 is excluded, deliberately and for a stated reason: the two solvers get different free
    lunches there. MALI's file values are already converged at h0 (0 Newton, 0.63 s) while FO's
    ``initial_seed`` is zeros by design, so its step 0 costs 8 Newton. That is a seeding-convention
    difference, not a solver-speed one, and including it would flatter MALI for a reason unrelated
    to either solver's speed. Seeding FO from the converged u* instead removes it (measured: Newton
    [0, 3, 3, 3, 3] on a quiet trajectory), but ``initial_seed`` must stay zeros to keep the step-0
    bitwise contract.

    The external element: MALI's per-step walls and Newton counts are banked from a container run
    this code cannot influence, and the Newton-count match is asserted — if the two solvers stop
    needing the same iterations, the window stops being like-for-like and the row says so rather
    than dividing anyway.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        suite_bundle: Resolves a MALI reference bundle by name.
        same_host_kind: Skips unless the host is the kind the row's bank was read on.
    """
    same_host_kind()
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOBackend as _FOBk
    from jaxmali.solver.fo.head import FOSolver as _FOSv
    from jaxmali.solver.fo.solve import FOSolveContext

    mesh, cfg, _shared, _ = rig
    assert _MALI_TRANSIENT_WARM["warm_start"] is True, "the banked MALI arm is not warm"
    # A fresh backend, not the module fixture. Measured: with the shared fixture this row's ratio
    # swung 1.15x / 1.58x / 2.09x across runs, because the backend carries context state from
    # whichever tests ran before and that decides where the FEM regeneration lands inside the timed
    # window. A timing row whose answer depends on test order is not measuring the solver.
    run_dir = os.path.join(suite_bundle(_BUNDLE), *REGISTRY[_BUNDLE].run_subdir.split("/"))
    be = _FOBk(run_dir)
    slv = _FOSv(be)
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    bed = np.asarray(be.static.bed_file, dtype=np.float64)
    mu = jnp.asarray(np.asarray(be.static.mu_file, dtype=np.float64))
    band = _margin_band(be, h0, _BAND)
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE
    cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb_field), bed_topography=bed)
    vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu}))
    procs = compose(solver=vel, conservation=(cont,))
    u0 = slv.solve(
        mesh, ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)), {"muFriction": mu}
    )
    st0 = ModelState(H=jnp.asarray(h0), u_edge=u0, solver_seed=slv.initial_seed())
    assert getattr(st0, "solver_seed", None) is not None, (
        "this row's FO arm must run SEEDED — MALI's bank is warm, and a cold FO arm "
        "against a warm MALI bank compares two regimes"
    )

    # Time the whole step — construction and solve. MALI's banked per-step wall includes its own FEM
    # regeneration, so summing only FO's SOLVE walls would omit the 2.469 s context rebuild and
    # understate FO's cost. Measured: the rebuild lands on one step of five and is the entire
    # explanation of that step's 2x per-Newton excess.
    from jaxmali.solver.fo.head import FOBackend as _FOB

    per, rebuilds = [], []
    orig = FOSolveContext.solve
    orig_init = FOSolveContext.__init__
    orig_con = _FOB.construct
    tally = {"n": 0, "wall": 0.0}

    def timed_init(self: "FOSolveContext", *a: object, **k: object) -> None:
        t0 = time.perf_counter()
        orig_init(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        tally["n"] += 1
        tally["wall"] += time.perf_counter() - t0

    def timed_con(self: "FOBackend", theta: dict) -> tuple:
        n0, w0 = tally["n"], tally["wall"]
        out = orig_con(self, theta)
        rebuilds.append((tally["n"] - n0, tally["wall"] - w0))
        return out

    def counting(self: "FOSolveContext", *a: object, **k: object) -> "FOSolveResult":
        t0 = time.perf_counter()
        r = orig(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        per.append((time.perf_counter() - t0, int(r.newton_iterations)))
        return r

    setattr(FOSolveContext, "solve", counting)
    setattr(FOSolveContext, "__init__", timed_init)
    setattr(_FOB, "construct", timed_con)
    try:
        forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS)
    finally:
        setattr(FOSolveContext, "solve", orig)
        setattr(FOSolveContext, "__init__", orig_init)
        setattr(_FOB, "construct", orig_con)
        be.close()

    fo_newton = [n for _, n in per]
    mali_newton = _MALI_TRANSIENT_WARM["newton_per_solve"]
    # per-step wall = solve + that step's construction (including any rebuild)
    rb = [w for _, w in rebuilds[: len(per)]] + [0.0] * max(0, len(per) - len(rebuilds))
    fo_wall_14 = sum(w for w, _ in per[1:]) + sum(rb[1 : len(per)])
    fo_n_14 = sum(n for _, n in per[1:])
    n_rebuilds = sum(n for n, _ in rebuilds[: len(per)])
    mali_wall_14 = _MALI_TRANSIENT_WARM["steps_1_4_wall"]
    mali_n_14 = _MALI_TRANSIENT_WARM["steps_1_4_newton"]

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_vs_mali_warm_forced.npz"),
        fo_walls=np.array([w for w, _ in per]),
        fo_newton=np.array(fo_newton),
        fo_wall_14=fo_wall_14,
        fo_newton_14=fo_n_14,
        mali_walls=np.array(_MALI_TRANSIENT_WARM["per_step_wall"]),
        mali_newton=np.array(mali_newton),
        mali_wall_14=mali_wall_14,
        mali_newton_14=mali_n_14,
    )
    print(
        f"\nGATE A row 2 — WARM vs WARM [{_BUNDLE}], steps 1-4 (identical Newton):"
        f"\nFO seeded   {fo_wall_14 / 4:.4f} s/step  Newton {fo_newton[1:]} (sum {fo_n_14})"
        f"  {fo_wall_14 / fo_n_14:.4f} s/Newton"
        f"\nMALI warm   {mali_wall_14 / 4:.4f} s/step  Newton {mali_newton[1:]} "
        f"(sum {mali_n_14})  {mali_wall_14 / mali_n_14:.4f} s/Newton"
        f"\nFO rebuilds in the window: {n_rebuilds}, costing "
        f"{sum(rb[1 : len(per)]):.4f}s — INCLUDED in FO wall above"
        f"\nratio {mali_wall_14 / fo_wall_14:.3f}x per step, "
        f"{(mali_wall_14 / mali_n_14) / (fo_wall_14 / fo_n_14):.3f}x per Newton"
    )

    # Like-for-like: the window is only comparable while the Newton counts agree
    assert fo_newton[1:] == list(mali_newton[1:]), (
        f"FO takes Newton {fo_newton[1:]} on steps 1-4 against MALI's banked "
        f"{list(mali_newton[1:])}. The window is no longer like-for-like — re-bank "
        "rather than dividing two different amounts of work."
    )
    assert fo_n_14 == mali_n_14 == 16
    # The gate
    assert fo_wall_14 <= mali_wall_14, (
        f"FO's warm steps 1-4 cost {fo_wall_14:.4f} s against MALI warm's banked "
        f"{mali_wall_14:.4f} s at IDENTICAL Newton counts. This is the PRODUCTION "
        "regime, so a regression here matters more than the cold row's."
    )


def test_the_composed_transient_runs_with_the_fo_variants_ON(rig: dict) -> None:
    """The composed transient runs with the FO variants on.

    The first measurement: the FO-path variants driven through `model.forward` for a real
    multi-step trajectory, forward and reverse.

    **The variant arm drives every solver-side mode, not a hand-picked subset.** A subset leaves a
    mode in no arm: with `marine_extension_smoothing='softmin'` in none, a transient adjoint at that
    mode raised `jax.errors.TracerArrayConversionError` at `extent.py`'s
    `marine_extension_softmin_fields` — `np.asarray(cell_mask)` and a host gather on
    `extension.target`, both of which `head._sweep` passes traced. The arm requests its modes and
    asserts every one is on, so a new FO mode cannot be silently omitted.

    **And this is the row the traced-loop row's callback-side exemption points at** for the FO-path
    variants. That exemption's premise — "every array the backend's Python sees is concrete" — is
    true of the forward seam (`pure_callback`) and false of the adjoint: `head._sweep` is a jitted
    `jax.vjp` whose `cell_m` and `sel` are traced arguments on purpose (one executable per
    structure). The reverse pass below is what actually discharges the exemption, which is why it
    asserts a finite nonzero gradient rather than only running.

    What this row gates (and what it deliberately does not): trace-time safety on the real solver
    loop (the traced-loop row's synthetic arm cannot reach the callback path), trajectory finiteness
    and engagement (the variant must actually be fractional somewhere, or the run proves nothing), a
    bounded divergence from the hard trajectory (the ceiling is derived from the momentum-law bound:
    the smooth forward drifts <= 0.0644 L2 per solve on humboldt's band, so 5 steps compound to <
    0.35 with headroom), and one finite reverse pass (the transient backward with the variant on).
    Full trajectory fidelity against compass's case list is not this row's.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import time

    import jax.numpy as jnp

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    mesh, cfg, be, slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    band = _margin_band(be, h0, _BAND)
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE
    cont = continuity_process(
        bed_topography=np.asarray(be.static.bed_file, dtype=np.float64),
        smb_fn=lambda t: jnp.asarray(smb_field),
    )

    def run_traj(backend: "FOBackend") -> "tuple[np.ndarray, np.ndarray]":
        """Returns (final H, the per-step H history).

        The history is what a lateral superset is built from — a fixed sideset must cover every
        state the run visits, and only the arms that have run know them.

        Args:
            backend: The FO backend.
        """
        s2 = FOSolver(backend)
        vel = velocity_process(lambda m, s, c: s2.solve(m, s, {}))
        procs = compose(solver=vel, conservation=(cont,))
        u0 = s2.solve(mesh, ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)), {})
        st0 = ModelState(H=jnp.asarray(h0), u_edge=u0, solver_seed=s2.initial_seed())
        traj = forward(
            mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS, observe=lambda m, s: s.H
        )
        return np.asarray(traj.state.H), np.asarray(traj.observed)

    # the hard arm on the rig's own backend (warm), then the variant arm on a fresh backend with the
    # FO-path variants selected.
    t0 = time.perf_counter()
    h_hard, hist_hard = run_traj(be)
    t_hard = time.perf_counter() - t0

    # the rig already resolved the bundle; reuse its template directory
    be2 = FOBackend(be.template_dir)
    try:
        # The FULL-variant arm requests its modes: two of them default to 'none' because they
        # enlarge and invert the jump they exist to remove, and this arm's purpose is to drive every
        # declared variant through a real trajectory, whichever of them ships by default.
        # `glp_smoothing` arrives from the default ('cut'), and the completeness assert below forces
        # a new mode to join this arm rather than be silently omitted.
        be2.static = _select_variant_modes(be2.static)
        from jaxmali.core.config import FO_MODES

        ship = dict(
            glp_smoothing=be2.static.params["glp_mode"],
            dynamic_extent_smoothing=be2.static.dyn_extent_width,
            marine_extension_smoothing=be2.static.marine_ext_softmin,
            # Driven in the third arm below, because it is the one mode that cannot ride this
            # backend — it requires a lateral superset and `fo_static` supplies none (the trajectory
            # union is refused as a production default). Recorded here so the completeness assert
            # counts it, and asserted engaged where it actually runs.
            lateral_front_smoothing=None,
            # Driven in the fourth arm. It is off by default on a measured
            # trade (it removes 97.5 % of the forward jump and costs ~9 % of every
            # gradient share), so the arm exists to keep the refusal resting on a
            # number that is still being computed rather than on a banked memory.
            margin_membership_smoothing=None,
            # The TWO FRONT VARIANTS cannot ride this arm — `apply_fo_modes` refuses either beside
            # `dynamic_extent_smoothing = inherit` (the smooth extent's element weight does not
            # carry them) — so they are driven through real trajectories by
            # `test_fo_front_variants.py`'s transient-gradient row on the MALI-run fixtures whose
            # states they change (the fed tongue, the free piece, the hinged piece), each red on its
            # control. Recorded here so the completeness assert counts them.
            fed_tip_rule=None,
            free_component_rule=None,
            # MALI's velocity cap is a process-side wrapper (`solver.base.limited_velocity_process`,
            # bound in `solver.factory`), not a static selector; driven by `test_limit_fast_ice.py`
            # on MALI's capped records (green under the default, red under the `none` departure)
            velocity_cap_rule=None,
            # The layered mass balance's rule on a layer at or below zero is a conservation-side
            # mode (`conservation/mass.py`, read by the continuity process), not a solver static,
            # and no state of this rig holds such a layer; driven by `test_continuity.py`'s two
            # NEGATIVE_LAYER rows (MALI's transcription; the default the pre-C program, the variant
            # reducing to it)
            negative_layer_rule=None,
            # The SSP-RK step's combination is the composition's (`model.ssp_rk_process`), no solver
            # static and no state; driven by test_ssp_rk.py
            rk_prev_rule=None,
            # The Dirichlet thickness rule and the three step rules are conservation- and
            # composition-side modes (`conservation/mass.py`, `Model.from_case`), no solver static;
            # driven by `test_continuity.py`, `test_forcing_streams.py` and the round-trip rows
            dirichlet_thickness_rule=None,
            # The budget closure rule is the stream writer's, no solver static
            budget_closure_rule=None,
            smb_step_rule=None,
            sat_step_rule=None,
            runoff_step_rule=None,
        )
        assert not (be2.static.fed_tip or be2.static.free_component_out), (
            "a front variant reached the full-variant arm, where apply_fo_modes refuses it"
        )
        assert ship["glp_smoothing"] == "cut", ship
        assert ship["dynamic_extent_smoothing"] is not None, ship
        assert ship["marine_extension_smoothing"] is True, ship
        # Every solver-side mode, not only the ones that default on — otherwise a revert of defaults
        # would silently shrink this arm's coverage to the modes still defaulting smooth, which is
        # the exact failure the assert below exists to prevent.
        solver_side = set(FO_MODES) - {
            "bmb_flotation_smoothing",
            "front_maintenance_smoothing",
        }
        assert solver_side == set(ship), (
            f"FO solver-side modes {sorted(solver_side)} but this arm drives "
            f"{sorted(ship)} — a new FO mode must join the shipping arm, which is "
            "exactly how `marine_extension_smoothing` sat outside every arm of this "
            "row while being a shipping default"
        )
        t0 = time.perf_counter()
        h_var, hist_var = run_traj(be2)
        t_var = time.perf_counter() - t0
        # Engagement, asserted: the variant's keep is fractional somewhere on
        # the final linearization (a run whose ramps never left 0/1 would pass
        # every other clause while proving nothing).
        keep = np.asarray(be2.current_linearization()["keep"])
        frac_keep = int(((keep > 0.0) & (keep < 1.0)).sum())

        # one reverse pass through the variant trajectory (the seam's traced parameter is
        # muFriction, as the sibling row's FD arm explains): d(volume)/d(muFriction) with the
        # variants on.
        mu0 = jnp.asarray(be2.static.mu_file, dtype=jnp.float64)

        def volume(mu: "jax.Array") -> "jax.Array":
            s2 = FOSolver(be2)
            vel = velocity_process(lambda m, s, c: s2.solve(m, s, {"muFriction": mu}))
            procs = compose(solver=vel, conservation=(cont,))
            st0 = ModelState(
                H=jnp.asarray(h0),
                u_edge=jnp.zeros(mesh.n_edges),
                solver_seed=s2.initial_seed(),
            )
            traj = forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=2)
            # Not total volume: continuity conserves it exactly regardless of u (the telescoping
            # tautology), so d(volume)/d(mu) is zero by construction (measured), and a finiteness
            # check alone would bless a severed chain. The quadratic functional sees the flux
            # redistribution.
            return jnp.sum(traj.state.H**2 * mesh.area_cell)

        import jax

        g = np.asarray(jax.grad(volume)(mu0))
    finally:
        be2.close()

    # ---- The third arm: `lateral_front_smoothing`, the smooth-config gate --------------------
    # the one solver-side mode that cannot ride the arm ABOVE. Its weight needs a fixed lateral pair
    # set, and that is a measured requirement rather than a scoping choice: on a per-state pair set
    # the sideset is rebuilt host-side at every state, so the membership carries no crossing
    # derivative however smooth the weight. `fo_static` supplies none (the trajectory union is
    # refused as a production default), so the superset comes from a caller that has a trajectory,
    # which is exactly what this row is.
    #
    # The union spans both arms' states, because a fixed superset must cover every state the run
    # visits and the variant trajectory is not the hard one. If the third arm wanders outside it,
    # `build_fem_grid` raises — loudly, by design.
    be3 = FOBackend(be.template_dir)
    try:
        from jaxmali.solver.fo.assembly import (
            apply_fo_modes,
            capacity_lateral_union,
            fo_grid_at_state,
        )

        states = [h0, *[np.asarray(x) for x in hist_hard], *[np.asarray(x) for x in hist_var]]
        cap_lat = capacity_lateral_union(be3.static, states)
        assert cap_lat.shape[0] > 0, "the union lateral superset is empty — no margin at any state"
        be3.static = apply_fo_modes(
            _select_variant_modes(be3.static)._replace(capacity_lateral=cap_lat),
            {"lateral_front_smoothing": "derived"},
        )
        assert be3.static.lateral_smoothing, "the third arm did not select the lateral variant"
        t0 = time.perf_counter()
        h_lat, _hist_lat = run_traj(be3)
        t_lat = time.perf_counter() - t0
        # Engagement, asserted on the weight itself: a fractional lateral weight is the fractional
        # hydrostatic pressure this mode turns on. A run whose lateral weights stayed 0/1 would pass
        # every other clause while proving the BC never engaged — the same trap the `frac_keep`
        # assert closes above.
        #
        # Over the whole trajectory, not at the final state: at the final H every one of the 180
        # weights reads 0 or 1 (the margin cells have left the band by then), so a final-state check
        # would call a working BC dead. `frac_keep` above escapes this only because it reads the
        # last linearization over 3510 file edges. `dyn_extent_width` is passed, and omitting it is
        # a trap: `fo_grid_at_state`'s parameter defaults to None, which means "ramp off" and not
        # "take the static's" — unlike `capacity_vertices`, whose unspecified default is the
        # static's. Without it the grid comes back with the 0/1 superset membership and the
        # engagement count reads 0 while every leaf fraction is fractional. That is an instrument
        # reporting a dead capability, not a dead capability.
        per_state_frac = []
        for _hh in [h0, *[np.asarray(x) for x in _hist_lat]]:
            _g3, _f3, _fg3 = fo_grid_at_state(
                be3.static, thickness=_hh, dyn_extent_width=be3.static.dyn_extent_width
            )
            _w = np.asarray(_g3.lateral_weight)
            per_state_frac.append(int(((_w > 0.0) & (_w < 1.0)).sum()))
        lat_w = np.asarray(_g3.lateral_weight)
        frac_lat = max(per_state_frac)
        l2_lat = float(np.linalg.norm(h_lat - h_var) / max(np.linalg.norm(h_var), 1e-300))
    finally:
        be3.close()

    # ---- The fourth arm: `margin_membership_smoothing`, the smooth-config gate --------------
    # off by default on a measured trade, so this arm is what keeps the refusal
    # honest: it drives the variant through the same trajectory and reports the
    # divergence it buys. Engagement is asserted on the fractional margin itself
    # — a run where every edge membership stayed 0/1 would prove nothing.
    be4 = FOBackend(be.template_dir)
    try:
        from jaxmali.parameterizations.extent import dynamic_margin_fraction
        from jaxmali.solver.fo.assembly import apply_fo_modes, fo_cell_fraction_of_state

        be4.static = apply_fo_modes(
            _select_variant_modes(be4.static), {"margin_membership_smoothing": "derived"}
        )
        assert be4.static.margin_smoothing, "the fourth arm did not select the margin variant"
        h_mrg, hist_mrg = run_traj(be4)
        st4 = be4.static
        frac_c = fo_cell_fraction_of_state(st4, h_mrg, np.asarray(st4.bed_file))
        mfrac = np.asarray(
            dynamic_margin_fraction(frac_c, st4.adj.cells_on_edge, int(np.asarray(st4.h_file).size))
        )
        frac_margin = int(((mfrac > 0.0) & (mfrac < 1.0)).sum())
        l2_mrg = float(np.linalg.norm(h_mrg - h_var) / max(np.linalg.norm(h_var), 1e-300))
    finally:
        be4.close()

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    l2 = float(np.linalg.norm(h_var - h_hard) / max(np.linalg.norm(h_hard), 1e-300))
    np.savez(
        os.path.join(art, "p217_variant_transient.npz"),
        h_hard=h_hard,
        h_var=h_var,
        grad=g,
        l2=np.array([l2]),
        frac_keep=np.array([frac_keep]),
        walls=np.array([t_hard, t_var, t_lat]),
        h_lat=h_lat,
        cap_lateral=cap_lat,
        frac_lat=np.array(per_state_frac),
        l2_lat=np.array([l2_lat]),
        h_mrg=h_mrg,
        frac_margin=np.array([frac_margin]),
        l2_mrg=np.array([l2_mrg]),
    )
    print(
        f"\njump invariant first measurement [{_BUNDLE}]: {_N_STEPS} x {_DT} yr, the SHIPPING "
        f"FO configuration (glp cut + dyn ramp + extension softmin): walls "
        f"{t_hard:.1f}/{t_var:.1f}s, fractional keep "
        f"{frac_keep}, trajectory L2 divergence {l2:.4f}, "
        f"|grad| finite {bool(np.isfinite(g).all())} max {np.abs(g).max():.3e}"
    )
    assert np.isfinite(h_var).all() and (h_var >= 0.0).all()
    assert frac_keep > 0, "the variant never engaged — every ramp stayed at 0/1"
    assert l2 < 0.35, (
        f"the variant trajectory diverged {l2:.4f} L2 from the hard one — beyond "
        "the momentum-law bound's compounding ceiling (5 x 0.0644 with headroom)"
    )
    assert np.isfinite(g).all(), "the transient backward with the variants ON is not finite"
    assert float(np.abs(g).max()) > 0.0, (
        "the transient backward's gradient is identically zero — a severed chain, "
        "not a conservation identity (the objective is quadratic on purpose)"
    )
    print(
        f"LATERAL ARM: union superset {cap_lat.shape[0]} (tri, side) pairs over "
        f"{len(states)} states; wall {t_lat:.1f}s; fractional lateral weights "
        f"{frac_lat} of {lat_w.size} (per state {per_state_frac}); "
        f"trajectory L2 vs the three-mode arm {l2_lat:.6f}"
    )
    assert np.isfinite(h_lat).all() and (h_lat >= 0.0).all()
    assert frac_lat > 0, (
        "the lateral variant never engaged — every sideset weight stayed 0/1, so "
        "the fractional front traction this mode exists to apply never applied"
    )
    print(
        f"MARGIN ARM (default OFF, a MEASURED trade): {frac_margin} fractional edge "
        f"memberships of {mfrac.size}; trajectory L2 vs the three-mode arm {l2_mrg:.6f}"
    )
    assert np.isfinite(h_mrg).all() and (h_mrg >= 0.0).all()
    assert frac_margin > 0, (
        "the margin-membership variant never engaged — every edge membership stayed "
        "0/1, so the refusal below would be resting on a run that did not exercise it"
    )


def test_the_transient_backward_adopts_each_steps_own_u_star(rig: dict) -> None:
    """The transient backward adopts each step's own u*.

    A checkpointing backward that hands each step its own stored u* pays ~0 Newton in the
    re-converge: the seeded node's residuals carry each call's own converged iterate
    (`diagnostic.py`'s fwd — 'the node's own converged iterate, not the incoming seed'), `lax.scan`
    banks them per step, and `FOBackend.u_star_at` adopts a root at zero forward solves. The
    HEAD-level miss instrument, at a moved theta with no threaded seed, reads 2.70-2.77 s/state (44
    % re-converge): a different regime.

    This row asserts the adoption: no backward step's forward stage re-converges (solved == 0) and
    all but at most one adopt their own u* (adopted >= n_steps - 1: the last step's stage is a memo
    hit), and the per-state backward wall is banked alongside the miss-regime number.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import time

    import jax
    import jax.numpy as jnp

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    mesh, cfg, be, slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    cont = continuity_process(
        bed_topography=np.asarray(be.static.bed_file, dtype=np.float64),
        smb_fn=lambda t: jnp.zeros(h0.size),
    )
    n_steps = 3
    mu0 = jnp.asarray(be.static.mu_file, dtype=np.float64)

    def volume(mu: "jax.Array") -> "jax.Array":
        s2 = FOSolver(be)
        vel = velocity_process(lambda m, s, c: s2.solve(m, s, {"muFriction": mu}))
        procs = compose(solver=vel, conservation=(cont,))
        st0 = ModelState(
            H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=s2.initial_seed()
        )
        traj = forward(mesh, cfg, st0, None, procs, dt=0.5, n_steps=n_steps)
        return jnp.sum(traj.state.H**2 * mesh.area_cell)

    counts = {"adopted": 0, "solved": 0}
    # The transpose's achieved residual against its request. `adjoint_rtol` is 1e-9 and the
    # transient regime reads 1.2-5.0e-08, i.e. the solve returns having missed its own request, and
    # without this assert nothing notices. It is ratcheted at the measured worst rather than
    # asserted at the request, because the request is not met and a band that admitted it would be a
    # fallback — the gap is an open defect carried with its number, not a tolerance.
    #
    # And the cause is not the transpose itself: at the file state with a random cotangent the same
    # solve reaches 1.54e-10 (mismip8km) / 6.16e-10 (humboldt3km), below the request, and the
    # operator's smallest eigenvalue is 4.35e-04 / 3.01e-03 — no near-null family in it at all. So
    # the excess is a property of the real cotangent or the moved state, not of the transpose.
    adjres = []
    orig_adj = FOBackend.adjoint

    def _spy_adj(self: "FOBackend", *a: object, **k: object) -> object:
        out = orig_adj(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        if self.last_adjoint_residual is not None:
            adjres.append(float(self.last_adjoint_residual))
        return out

    setattr(FOBackend, "adjoint", _spy_adj)
    orig = FOBackend.u_star_at

    def counting(
        self: "FOBackend",
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        guess: "tuple[np.ndarray, ...] | None",
        fg: "FemGrid | None" = None,
        **kw: bytes | bool | None,
    ) -> "np.ndarray":
        out = orig(self, theta, grid, ffields, guess, fg=fg, **cast("dict[str, Any]", kw))
        counts["adopted" if self.last_adopted else "solved"] += 1
        return out

    setattr(FOBackend, "u_star_at", counting)
    try:
        # forward first (compile + solves), then the timed backward alone
        val = float(volume(mu0))
        assert np.isfinite(val)
        t0 = time.perf_counter()
        g = np.asarray(jax.grad(volume)(mu0))
        t_bwd = time.perf_counter() - t0
    finally:
        setattr(FOBackend, "u_star_at", orig)
        setattr(FOBackend, "adjoint", orig_adj)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    _REQ, _CEIL = 1.0e-9, 5.0e-8
    print(
        f"\ntranspose convergence [{_BUNDLE}]: requested rtol {_REQ:.0e}, ACHIEVED "
        f"{['%.3e' % x for x in adjres]} (worst {max(adjres):.3e}, "
        f"{max(adjres) / _REQ:.0f}x the request) — ratcheted at {_CEIL:.0e}"
    )
    assert adjres, "no transpose residual was recorded — the instrument did not fire"
    assert max(adjres) <= _CEIL, (
        f"the transpose's achieved relative residual {max(adjres):.3e} exceeds the "
        f"ratcheted {_CEIL:.0e}. It already misses its own request ({_REQ:.0e}) in "
        "this regime and that gap is carried as an open defect; it may not "
        "grow"
    )
    np.savez(
        os.path.join(art, "transient_backward_adoption.npz"),
        adjoint_residuals=np.asarray(adjres),
        requested_rtol=np.array([_REQ]),
        grad=g,
        counts=np.array([counts["adopted"], counts["solved"]]),
        wall=np.array([t_bwd, t_bwd / n_steps]),
        n_steps=np.array([n_steps]),
    )
    print(
        f"\ntransient backward adoption [{_BUNDLE}]: {n_steps} steps — adopted "
        f"{counts['adopted']}, solved {counts['solved']}; grad+forward wall "
        f"{t_bwd:.2f}s ({t_bwd / n_steps:.2f} s/state incl. the fwd re-run under grad)"
    )
    assert np.isfinite(g).all() and float(np.abs(g).max()) > 0.0
    # The claim: zero re-converge solves in the reverse pass. Each backward step's forward stage
    # either adopts its own threaded u* or never calls `u_star_at` at all — the θ-memo retains (J,
    # PC) at the last step's linearization point from the forward pass under grad, so that one step
    # is a memo hit (measured: adopted 2 of 3, solved 0 — the 'missing' stage is the hit, not a
    # solve). A `solved > 0` means the threading broke (the node stopped saving its own iterate, or
    # adopt's premise check moved).
    assert counts["solved"] == 0, (
        f"{counts['solved']} backward forward-stages RE-SOLVED — the per-step "
        "u* checkpointing is not being consumed"
    )
    assert counts["adopted"] >= n_steps - 1, (
        f"only {counts['adopted']} of {n_steps} backward stages adopted; more "
        "than one bypassed u_star_at, which is more memo hits than the "
        "forward pass can explain"
    )


# ---------------------------------------------------------------------------
# The lateral sideset is data, not structure
#
# A context key of `conn + dirichlet_nodes + lateral_elems` regenerates the PETSc context on the
# third alone, since under the fixed capacity the first two never move — and the context's expensive
# half does not depend on it. `jacobian.py`'s module docstring says so outright ("the lateral term
# is u-independent and contributes nothing"), and the two rows below turn that sentence into a pair
# of assertions instead of leaving it as prose.
#
# Why it is worth gating, measured at 0 solves: the CSR pattern alone is **55-59 %** of a context
# rebuild (mismip8km 0.175 of 0.296 s, humboldt3km 0.285 of 0.519 s — `p29_rebuild_split.json`), it
# is the **16.5 s** pattern build on a continental mesh, and production pays it at essentially every
# step — the production case's margin set moves in **3 of 3** annual intervals (431 / 426 / 441
# pairs of ~3960) while globalStats records **8 timesteps over 3.75 yr**, i.e. ~2.1 steps/yr.
# ---------------------------------------------------------------------------


def _thin_the_margin(be: "FOBackend", h0: "np.ndarray", scale: float) -> "np.ndarray":
    """A thickness that retreats the front without moving the mesh structure.

    Args:
        be: The FO backend.
        h0: The thickness per cell [m].
        scale: The factor on the margin cells' thickness.

    Returns:
        The thickness.
    """
    coc = np.asarray(be.static.adj.cells_on_cell)
    bare = np.flatnonzero(h0 <= 0.0)
    nbrs = sorted({int(x) for c in bare for x in coc[c] if 0 <= x < h0.size and h0[x] > 0})
    h = h0.copy()
    h[nbrs] = h0[nbrs] * scale
    return h


def _pairs(grid: "FOGrid") -> set:
    return set(
        map(
            tuple,
            np.stack([np.asarray(grid.lateral_elems), np.asarray(grid.lateral_sides)], 1).tolist(),
        )
    )


def _grid_weights(grid: "FOGrid") -> dict | None:
    w = {}
    for k in ("elem_weight", "node_constraint", "lateral_weight"):
        v = getattr(grid, k, None)
        if v is not None:
            w[k] = np.asarray(v)
    return w or None


def test_a_rebound_context_is_BITWISE_a_fresh_one_and_the_blocks_ignore_the_sideset(
    rig: dict,
) -> None:
    """`FOSolveContext.rebind`'s whole premise, asserted both ways.

    Arm 1 — the residual, which does read the sideset: a context built at state 0 and rebound to
    state 1 must give, at a fixed iterate, exactly what a context built fresh at state 1 gives. This
    is the claim that lets the pattern, the permutation, the ownership and the PETSc Mat/SNES/KSP
    survive a calving-front event.

    Arm 2 — the Jacobian blocks, which do not: `rebind` deliberately does not rebuild `blocks_jit`,
    on the strength of `jacobian.py`'s module docstring ("the lateral term is u-independent and
    contributes nothing"). If that ever stops being true the reuse is silently wrong, so it is
    asserted rather than cited — and the arm is the one that would catch a lateral contribution
    being added to the Jacobian.

    Coverage is asserted, not reported: the two states must actually disagree on the sideset, and
    their structure must actually agree — a probe where the front did not move would pass both arms
    while measuring nothing.

    The STRUCTURAL negative control is in the row: rebinding to a grid whose `conn` moved must
    raise, or the invariant is documentation.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.solver.fo import solve as _solve
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    _mesh, _cfg, be, _slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    g0, _f0, _ = fo_grid_at_state(be.static, thickness=h0)
    p0 = _pairs(g0)

    chosen = None
    for scale in (0.90, 0.80, 0.70, 0.60, 0.50):
        h1 = _thin_the_margin(be, h0, scale)
        g1, f1, _ = fo_grid_at_state(be.static, thickness=h1)
        if _pairs(g1) != p0 and np.array_equal(g0.conn, g1.conn):
            chosen = (scale, g1, f1)
            break
    assert chosen is not None, (
        "no margin thinning moved the lateral sideset at a fixed structure — this "
        "fixture cannot exercise the rebind and the row would pass vacuously"
    )
    scale, g1, f1 = chosen
    moved = len(p0 ^ _pairs(g1))
    assert moved > 0
    assert np.array_equal(g0.dirichlet_nodes, g1.dirichlet_nodes), (
        "the Dirichlet set moved too — this is a STRUCTURE change and the probe "
        "is not isolating the sideset"
    )

    rng = np.random.default_rng(0)
    u_probe = rng.standard_normal((g1.coords.shape[0], 2)) * 10.0
    out: dict = {}
    ca = _solve.FOSolveContext(g0)
    ca.rebind(g1)
    cb = _solve.FOSolveContext(g1)
    try:
        for name, c in (("rebound", ca), ("fresh", cb)):
            c.install_weights(_grid_weights(g1))
            c.set_fields(f1)
            c.dv = None
            c.coords = jnp.asarray(g1.coords)
            r = np.asarray(
                c.residual_jit(
                    jnp.asarray(u_probe),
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
            )
            jv, jb = c.blocks_jit(
                jnp.asarray(u_probe),
                c.fields,
                c.dv,
                c.coords,
                c.ew,
                c.nc,
                c.geom if c.geom is not None else c.geom_jit(c.coords),
            )
            out[name] = (r, np.asarray(jv), np.asarray(jb))
        d_res = float(np.abs(out["rebound"][0] - out["fresh"][0]).max())
        d_vol = float(np.abs(out["rebound"][1] - out["fresh"][1]).max())
        d_bas = float(np.abs(out["rebound"][2] - out["fresh"][2]).max())

        art = artifacts_dir()
        os.makedirs(art, exist_ok=True)
        np.savez(
            os.path.join(art, "p29_rebind_bitwise.npz"),
            res_rebound=out["rebound"][0],
            res_fresh=out["fresh"][0],
            diffs=np.array([d_res, d_vol, d_bas]),
            moved=np.array([moved]),
            scale=np.array([scale]),
        )
        print(
            f"\nrebind bitwise [{_BUNDLE}]: {moved} lateral pairs moved at scale {scale} "
            f"(|set| {len(p0)} -> {len(_pairs(g1))}); rebound-vs-fresh max|Δ| — "
            f"residual {d_res:.3e}, J volume {d_vol:.3e}, J basal {d_bas:.3e}; "
            f"residual scale {np.abs(out['fresh'][0]).max():.3e}"
        )
        assert d_res == 0.0, (
            f"a rebound context's residual differs from a fresh one's by {d_res:.3e} — "
            "the rebind is not reproducing the construction, so reusing the pattern "
            "and the PETSc objects across a front event is not sound"
        )
        assert d_vol == 0.0 and d_bas == 0.0, (
            f"the Jacobian blocks moved with the lateral sideset (volume {d_vol:.3e}, "
            f"basal {d_bas:.3e}) — `jacobian.py:21`'s 'the lateral term is "
            "u-independent and contributes nothing' no longer holds, and "
            "`rebind`'s reuse of `blocks_jit` is therefore wrong"
        )
        # The STRUCTURAL NC: a moved `conn` must be refused, not absorbed.
        import dataclasses

        bad = dataclasses.replace(g1, conn=np.asarray(g1.conn)[:-1])
        with pytest.raises(ValueError, match="STRUCTURAL field 'conn'"):
            ca.rebind(bad)
    finally:
        ca.close()
        cb.close()


def test_the_padded_lateral_map_is_BITWISE_the_unpadded_residual_and_the_drop_is_load_bearing(
    rig: dict,
) -> None:
    """The lateral capacity.

    The sideset reaches the residual as a traced argument, but `jax.jit` keys its executable on the
    argument's shape, and the sideset's shape is its size — so on a continental mesh, where the
    margin moves on essentially every production step, an unpadded sideset re-traces the residual at
    every front event (~1.7 s inside `guard_adopt` on 23 of 31 solves, measured).
    `FOSolveContext.set_lateral` pads the map to the next power of two and marks the padding
    invalid; `fo_residual` sends an invalid row to segment `n_nodes`, which `segment_sum` drops.

    Three clauses. (1) coverage: the padding is non-empty on this fixture (the local sideset is not
    a power of two). (2) The context's residual — the padded map through its own jitted wrapper — is
    bitwise the unpadded map through the same wrapper, jit against jit (an eager `fo_residual` sits
    4.5e-13 from either, which is XLA's fusion and not the sideset). (3) negative control: the
    padding filled with copies of the first real row and marked valid double-counts that row's
    traction and differs; the same copies marked invalid are bitwise again — so the drop is what
    makes (2) hold, not the padding's values (an all-zero quadruple is a degenerate face the
    where-NaN guard already zeroes, which is why the padding is zeros in production and copies
    here).

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.solver.fo import solve as _solve
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_lateral_nodes, fo_residual

    _mesh, _cfg, be, _slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    g0, f0, _ = fo_grid_at_state(be.static, thickness=h0)
    c = _solve.FOSolveContext(g0)
    try:
        c.install_state(f0, f0.get("dirichlet_values"), np.asarray(g0.coords), _grid_weights(g0))
        lg = c.closure_grid
        n_lat = int(np.asarray(lg.lateral_elems).size)
        cap = int(c.lat_capacity)
        assert n_lat > 0 and cap > n_lat, (n_lat, cap)
        assert int(c.lat_nodes.shape[0]) == cap and int(np.asarray(c.lat_valid).sum()) == n_lat
        assert c.n_lateral_shapes == 1
        rng = np.random.default_rng(1)
        u = rng.standard_normal((g0.coords.shape[0], 2)) * 10.0
        r_ctx = c.residual(u)

        def _jit_residual(
            ln: "jax.Array", lv: "jax.Array | None", lw: "jax.Array | None"
        ) -> "np.ndarray":
            f = jax.jit(
                lambda uu, fields, dv, xyz, ew, nc, geom: fo_residual(
                    uu,
                    lg,
                    fields,
                    dirichlet_values=dv,
                    coords=xyz,
                    elem_weight=ew,
                    node_constraint=nc,
                    lateral_weight=lw,
                    lateral_nodes=ln,
                    lateral_valid=lv,
                    geometry=geom,
                )
            )
            return np.asarray(f(jnp.asarray(u), c.fields, c.dv, c.coords, c.ew, c.nc, c.geom))

        ln = np.asarray(fo_lateral_nodes(lg))
        lw_real = None if c.lw is None else np.asarray(c.lw)[:n_lat]
        r_ref = _jit_residual(
            jnp.asarray(ln), None, None if lw_real is None else jnp.asarray(lw_real)
        )
        copies = np.concatenate([ln, np.repeat(ln[:1], cap - n_lat, axis=0)])
        lw_copies = (
            None
            if lw_real is None
            else jnp.asarray(np.concatenate([lw_real, np.ones(cap - n_lat)]))
        )
        r_copies_valid = _jit_residual(jnp.asarray(copies), jnp.ones(cap, dtype=bool), lw_copies)
        r_copies_dropped = _jit_residual(jnp.asarray(copies), c.lat_valid, lw_copies)
        d = float(np.abs(r_ctx - r_ref).max())
        d_valid = float(np.abs(r_copies_valid - r_ref).max())
        d_dropped = float(np.abs(r_copies_dropped - r_ref).max())
        print(
            f"\nlateral capacity [{_BUNDLE}]: {n_lat} rows padded to {cap}; context (padded) vs "
            f"unpadded production path max|Δ| {d:.3e}; NC copies-valid {d_valid:.3e}, "
            f"copies-dropped {d_dropped:.3e}"
        )
        assert d_valid > 0.0, "the negative control did not fire — a valid padded row adds nothing"
        assert d_dropped == 0.0, "the drop does not remove a padded row's contribution"
        assert d == 0.0, f"the padded residual differs from the unpadded production path by {d:.3e}"
    finally:
        c.close()


def test_the_residual_reads_the_traced_sidesets_shape_not_the_closed_over_grids(rig: dict) -> None:
    """The residual reads the traced sidesets' shape, not the grid's.

    `fo_residual` branches on the traced map's leading dimension when one is passed, not in
    Python on `grid.lateral_elems.size` (the CLOSED-over grid): with a context re-entered at later
    states, a residual traced on a rank whose local margin was empty would otherwise skip the
    calving-front traction for good after that rank came to own a side.

    Arm 1: a grid with no lateral set, handed the full sideset as a traced map, is bitwise the
    closure path on the full grid. Negative control: the same empty grid without a traced map (the
    closure's reading) drops the traction and differs — which is also the coverage clause that the
    traction is non-trivial here.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import dataclasses

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_lateral_nodes, fo_residual

    _mesh, _cfg, be, _slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    g0, f0, _ = fo_grid_at_state(be.static, thickness=h0)
    assert int(np.asarray(g0.lateral_elems).size) > 0
    rng = np.random.default_rng(2)
    u = jnp.asarray(rng.standard_normal((g0.coords.shape[0], 2)) * 10.0)
    fields = {k: jnp.asarray(v) for k, v in f0.items() if k != "dirichlet_values"}
    kw = dict(
        dirichlet_values=f0.get("dirichlet_values"),
        coords=jnp.asarray(g0.coords),
        elem_weight=g0.elem_weight,
        node_constraint=g0.node_constraint,
        lateral_weight=g0.lateral_weight,
    )
    empty = dataclasses.replace(
        g0,
        lateral_elems=np.zeros(0, dtype=np.int64),
        lateral_sides=np.zeros(0, dtype=np.int64),
        lateral_weight=None,
    )
    ln = jnp.asarray(fo_lateral_nodes(g0))
    r_ref = np.asarray(fo_residual(u, g0, fields, **kw))
    r_traced = np.asarray(
        fo_residual(
            u, empty, fields, lateral_nodes=ln, lateral_valid=jnp.ones(ln.shape[0], bool), **kw
        )
    )
    r_prefix = np.asarray(fo_residual(u, empty, fields, **kw))
    print(
        f"\ntraced-shape branch [{_BUNDLE}]: {ln.shape[0]} sideset rows; empty-closure + "
        f"traced map vs full closure max|Δ| {np.abs(r_traced - r_ref).max():.3e}; the "
        f"pre-fix reading (closure decides) {np.abs(r_prefix - r_ref).max():.3e}"
    )
    assert not np.array_equal(r_prefix, r_ref), "the traction is trivial here — no coverage"
    assert np.array_equal(r_traced, r_ref)


def test_close_destroys_every_PETSc_object_the_context_created(rig: dict) -> None:
    """`close()` destroys every PETSc object the context holds.

    Left to petsc4py's deallocator, an object (the full-length `_x_all`, its scatter, the norm
    vector, the coarse near-null space, the PC wrapper) is freed when the cyclic collector reaches
    the context, not when it is closed: under one context per structure this is hygiene, and under a
    rebuild per move it is 29 undestroyed full-length vectors per 15-year run.

    The list is `PETSC_OBJECTS`, and this row makes it complete rather than curated: every
    top-level attribute of a solved context that is a `PETSc.Object` must be named there (a new
    object cannot be added silently), every named one must be LIVE before `close()` (the list names
    real objects), and none may survive it.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from petsc4py import PETSc

    from jaxmali.solver.fo import solve as _solve
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    _mesh, _cfg, be, _slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    g0, f0, _ = fo_grid_at_state(be.static, thickness=h0)
    c = _solve.FOSolveContext(g0)
    c.solve(
        f0,
        None,
        dirichlet_values=f0.get("dirichlet_values"),
        coords=np.asarray(g0.coords),
        weights=_grid_weights(g0),
    )  # the coarse operator is created lazily, inside the first Jacobian
    held = {k: v for k, v in vars(c).items() if isinstance(v, PETSc.Object)}
    listed = set(_solve.FOSolveContext.PETSC_OBJECTS)
    unlisted = sorted(set(held) - listed)
    print(f"\nPETSc objects held by a solved context: {sorted(held)}")
    assert not unlisted, f"PETSc objects held by the context and not in PETSC_OBJECTS: {unlisted}"
    assert len(held) >= 8, sorted(held)
    dead_before = sorted(k for k, v in held.items() if v.handle == 0)
    assert not dead_before, dead_before
    c.close()
    survivors = sorted(k for k, v in held.items() if v.handle != 0)
    assert not survivors, f"PETSc objects that survived close(): {survivors}"


def test_the_PATTERN_is_built_once_and_a_context_rebuild_reuses_it(rig: dict) -> None:
    """The regeneration economy: one context per structure.

    Under the fixed capacity `conn` and `dirichlet_nodes` do not move, so exactly one structure
    exists: **the CSR pattern is built once and the context is built once**
    (`n_context_builds == 1`); a constraint-set move rebinds it (`n_operator_moves`), as a front
    event does (`n_lateral_rebinds`). That holds because the Jacobian's input blend reads the LIVE
    constraint set: reading the closed-over grid's, a retained context stalls across a
    constraint-set move (which, read as a stale preconditioner, keys a context per move instead),
    and with it live the retained context converges with Newton/KSP identical to a fresh one on both
    8 km state pairs. On a continental run a rebuild per move costs 29 of 31 solves a context build
    and three kernel traces.

    Coverage asserted: the trajectory must move the constraint set (the operator-move counter, not
    the build counter, is the witness) — otherwise the row cannot distinguish a context that
    survived a move from one that never faced one.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOSolver

    mesh, cfg, be, _slv = rig
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    band = _margin_band(be, h0, _BAND)
    smb_field = np.zeros(h0.size)
    smb_field[band] = _SMB_RATE
    cont = continuity_process(
        bed_topography=np.asarray(be.static.bed_file, dtype=np.float64),
        smb_fn=lambda t: jnp.asarray(smb_field),
    )
    mu0 = jnp.asarray(be.static.mu_file, dtype=np.float64)

    def volume(mu: "jax.Array") -> "jax.Array":
        s2 = FOSolver(be)
        vel = velocity_process(lambda m, s, c: s2.solve(m, s, {"muFriction": mu}))
        procs = compose(solver=vel, conservation=(cont,))
        st0 = ModelState(
            H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=s2.initial_seed()
        )
        traj = forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS)
        return jnp.sum(traj.state.H**2 * jnp.asarray(mesh.area_cell))

    be.n_context_builds = 0
    be.n_lateral_rebinds = 0
    be.n_operator_moves = 0
    be.n_pattern_builds = 0
    be.pattern = None
    be.ctx_key = None
    be.struct_key = None
    be.pat_key = None
    be.op_key = None
    be.lat_key = None
    if be.ctx is not None:
        be.ctx.close()
        be.ctx = None
    val = float(volume(mu0))
    fwd = (be.n_context_builds, be.n_lateral_rebinds, be.n_pattern_builds, be.n_operator_moves)
    pattern_obj = be.pattern
    ctx_obj = be.ctx
    g = np.asarray(jax.grad(volume)(mu0))
    both = (be.n_context_builds, be.n_lateral_rebinds, be.n_pattern_builds, be.n_operator_moves)
    bwd = tuple(b - f for b, f in zip(both, fwd))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "p29_context_economy.npz"),
        grad=g,
        forward=np.array(fwd),
        backward=np.array(bwd),
        value=np.array([val]),
    )
    print(
        f"\npattern economy [{_BUNDLE}]: {_N_STEPS} x {_DT} yr forced retreat — "
        f"forward PATTERN builds {fwd[2]}, context builds {fwd[0]}, lateral rebinds "
        f"{fwd[1]}, operator moves {fwd[3]}; backward (grad, incl. its forward re-run) "
        f"pattern {bwd[2]} / context {bwd[0]} / rebinds {bwd[1]} / operator moves {bwd[3]}"
    )
    assert np.isfinite(g).all() and float(np.abs(g).max()) > 0.0
    # ---- Coverage: the trajectory must move the constraint set --------------
    assert fwd[3] >= 1, (
        f"{fwd[3]} operator moves in the forward pass, so this trajectory never "
        "moved the capacity constraint set — the row cannot distinguish a context "
        "that survived a move from one that never faced one. The fixture, not the "
        "code, is what failed"
    )
    # ---- The economy: one pattern and one context, however many moves ---------
    assert fwd[2] == 1, (
        f"{fwd[2]} CSR patterns built in the forward pass; `conn` and "
        "`dirichlet_nodes` do not move under the fixed capacity, so exactly one "
        "pattern exists and one build is owed — this is 62.8 % of an AIS context"
    )
    assert fwd[0] == 1, (
        f"{fwd[0]} context builds in the forward pass across {fwd[3]} constraint-set "
        "moves — the context is being REBUILT on a data move (a move "
        "rebinds; the pattern, PETSc objects and kernels all stand)"
    )
    assert pattern_obj is be.pattern and ctx_obj is be.ctx, (
        "the pattern or the context OBJECT was replaced during the pass"
    )
    assert bwd[2] == 0 and bwd[0] == 0, (
        f"{bwd[2]} patterns / {bwd[0]} contexts built in the reverse pass — the "
        "backward visits the same structures the forward did and must inherit both"
    )


# ---------------------------------------------------------------------------
# The sweep closure's captured set, DECLARED
#
# Narrowing `gkey` means one compiled sweep serves several states, so anything the closure captures
# that is per-state goes stale. Chasing those one at a time is guesswork: threading the sideset
# alone reads **6.1e-04** of the gradient, and threading four arrays looks right end-to-end at
# 5.97e-06 while wrong by **3.4 % of the pullback** at every call after the first (measured). The
# end-to-end number hides it by cancellation — which is why the instrument compares the sweep OUTPUT
# per call, not the gradient.
#
# The array the four missed: `node_constraint` has TWO read sites in `fo_residual` — its own
# `node_w(grid, node_constraint)` and `apply_dirichlet`'s `node_w(grid)`, which then took no
# override. An override that reaches one call site is not threaded.
#
# So the captured set is DECLARED and asserted. A new per-state array on the grid or the FemGrid
# fails this row until it is either threaded or declared structural, with the reason.
# ---------------------------------------------------------------------------

#: Arrays the sweep closure may capture because they do not move under a fixed
#: capacity — the structure the context is keyed on.
_SWEEP_STRUCTURAL = {
    "grid.conn",
    "grid.basal_elems",
    "grid.dirichlet_nodes",
    "grid.node_level",
    "grid.node_column",
    "fg.conn",
    "fg.node_cell",
    "fg.node_level",
    "fg.node_column",
    "fg.columns",
    "fg.tri_cells",
    "fg.tri_vertex",
    "fg.dirichlet_nodes",
    "fg.basal_elems",
    "fg.node_gid0",
    "fg.lnt",
}

#: Arrays that do move per state and are therefore threaded as traced arguments
#: (`lat_` in `residual_closure`), or are recomputed in-graph from theta.
_SWEEP_THREADED = {
    "grid.elem_weight": "lat_[2], and ALSO `apply_dirichlet`'s second read site",
    "grid.node_constraint": "lat_[3], both read sites",
    "grid.lateral_elems": "subsumed by lat_[0] (fo_lateral_nodes)",
    "grid.lateral_sides": "subsumed by lat_[0]",
    "grid.lateral_weight": "lat_[1]",
    "grid.coords": "recomputed in-graph by fo_state_fields from theta",
    "fg.elem_weight": "mirror; fo_state_fields does not read it",
    "fg.node_constraint": "mirror; fo_state_fields does not read it",
    "fg.lateral_elems": "mirror",
    "fg.lateral_sides": "mirror",
    "fg.lateral_weight": "mirror",
    "fg.node_real": "reaches the residual only through dirichlet_values, lat_[4]",
    "grid.node_real": "same",
    "grid.node_gid0": "adapter-side gid space; no residual consumer",
}


def _closure_arrays(obj: object, prefix: str, out: dict, depth: int = 0) -> None:
    if isinstance(obj, np.ndarray):
        out[prefix] = obj
        return
    if depth > 1 or obj is None or isinstance(obj, (str, int, float, bool, type)):
        return
    # A nested closure is walked through its cells: the residual closure captures the theta-state
    # map as a function, and what that function captures (`fg`, `static`, the selects) is part of
    # the sweep's captured set — the walker follows it so the declaration stays a coverage claim
    # rather than rotting into a stale list.
    if callable(obj) and getattr(obj, "__closure__", None):
        fn = cast("types.FunctionType", obj)
        for nm, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            _closure_arrays(v, nm, out, depth)
        return
    for name in dir(obj):
        if name.startswith("__"):
            continue
        try:
            v = getattr(obj, name)
        except Exception:  # a property whose getter raises is not a field
            continue
        if callable(v):
            continue
        if isinstance(v, np.ndarray):
            out[f"{prefix}.{name}"] = v
        elif hasattr(v, "__dataclass_fields__") or hasattr(v, "_fields"):
            _closure_arrays(v, f"{prefix}.{name}", out, depth + 1)


#: The forward residual callable (`FOSolveContext.residual_jit`) closes over the local grid. Same
#: question, same answer shape — and `rebind` does not rebuild it.
_FWD_STRUCTURAL = {
    "conn",
    "basal_elems",
    "dirichlet_nodes",
    "node_level",
    "node_column",
    "node_gid0",
    "coords",
}
_FWD_THREADED = {
    "elem_weight": "the `ew` argument, and `apply_dirichlet`'s override",
    "node_constraint": "the `nc` argument, both read sites",
    "lateral_elems": "subsumed by the `ln` argument (fo_lateral_nodes)",
    "lateral_sides": "subsumed by `ln`",
    "lateral_weight": "the `lw` argument",
    "node_real": "no consumer in fo_residual",
}


def test_the_FORWARD_residual_closure_captures_nothing_per_state_unthreaded(rig: dict) -> None:
    """`gkey`'s twin, on the forward.

    `FOSolveContext.residual_jit` closes over the local grid, so the same staleness question
    applies: `rebind` does not rebuild it, because the sideset reaches the residual as a traced
    argument. Every per-state field of that grid must therefore be threaded or declared structural,
    and the row asserts both directions.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import dataclasses

    from jaxmali.solver.fo.assembly import fo_grid_at_state

    _mesh, _cfg, be, _slv = rig
    st = be.static
    h0 = np.asarray(st.h_file, dtype=np.float64)
    gA, _fA, _ = fo_grid_at_state(st, thickness=h0)
    gB, _fB, _ = fo_grid_at_state(st, thickness=_thin_the_margin(be, h0, 0.85))

    moved = []
    for f in dataclasses.fields(gA):
        a, b = getattr(gA, f.name), getattr(gB, f.name)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a_, b_ = np.asarray(a), np.asarray(b)
            if a_.shape != b_.shape or not np.array_equal(a_, b_):
                moved.append(f.name)
    declared = set(_FWD_STRUCTURAL) | set(_FWD_THREADED)
    print(f"\nforward residual closure [{_BUNDLE}]: grid fields that MOVE = {sorted(moved)}")
    assert len(moved) >= 3, (
        f"only {len(moved)} grid fields move between these two states — the probe is "
        "not exercising the staleness this row exists for"
    )
    undeclared = sorted(set(moved) - declared)
    assert not undeclared, (
        f"grid fields that MOVE per state and are neither threaded into "
        f"`residual_jit` nor declared structural: {undeclared}. `rebind` "
        "no longer rebuilds that callable, so anything here would be served STALE "
        "to every state after the first"
    )
    stale = sorted(set(_FWD_THREADED) - set(f.name for f in dataclasses.fields(gA)))
    assert not stale, f"the threaded declaration names fields the grid no longer has: {stale}"


def test_the_sweep_closures_captured_set_is_DECLARED_and_nothing_moves_unthreaded(
    rig: dict,
) -> None:
    """Every array the adjoint sweep captures is DECLARED — structural, or threaded.

    The gate is completeness in both directions: an array that moves between two
    states and is neither threaded nor declared structural FAILS (that is the
    staleness a narrowed key turns live), and a declaration that no longer names a
    captured array FAILS too, so the list cannot rot.

    Coverage asserted: the two states must actually move some captured array, or
    the row passes while measuring nothing.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    _mesh, _cfg, be, _slv = rig
    st = be.static
    h0 = np.asarray(st.h_file, dtype=np.float64)
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")

    from jaxmali.solver.fo.assembly import fo_residual_cotangent_of_theta

    snaps = []
    for h in (h0, _thin_the_margin(be, h0, 0.85)):
        theta = be.theta({"thickness": h})
        grid, _ff, fg = be.construct(theta)
        live = tuple(i for i, n in enumerate(names) if theta[n] is not None)
        rot = be.residual_closure(grid, fg, live, names)
        caps: dict = {}
        _closure_arrays(rot, "rot", caps)
        # The cotangent kernel too: the adjoint compiles `fo_residual_cotangent_of_theta`, not the
        # closure the tangent and HVP use, so the walk covers both. Same declaration, same two
        # directions.
        lat_traced, _lat_arg, _gkey = be.sweep_lateral(grid, _ff, live)
        static = be.static._replace(wach_vertices=None, wach_weights=None)
        cot = fo_residual_cotangent_of_theta(
            static, grid, fg, live, names, lateral_traced=lat_traced
        )
        _closure_arrays(cot, "cot", caps)
        snaps.append(caps)

    a, b = snaps
    moved = sorted(
        k for k in set(a) & set(b) if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])
    )
    declared = set(_SWEEP_STRUCTURAL) | set(_SWEEP_THREADED)
    captured = sorted(set(a) | set(b))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "sweep_closure_declared_set.json"), "w") as f:
        json.dump(
            dict(
                captured=captured,
                moved=moved,
                undeclared_moved=sorted(set(moved) - declared),
                stale_declarations=sorted(declared - set(captured)),
            ),
            f,
            indent=2,
        )
    print(
        f"\nsweep closure [{_BUNDLE}]: {len(captured)} captured arrays, {len(moved)} MOVE "
        f"between the two states; declared {len(declared)}"
    )

    assert len(moved) >= 4, (
        f"only {len(moved)} captured arrays move between these two states — the probe "
        "is not exercising the staleness this row exists for"
    )
    undeclared = sorted(set(moved) - declared)
    assert not undeclared, (
        f"captured arrays that MOVE per state and are neither threaded nor declared "
        f"structural: {undeclared}. A narrowed sweep key would serve one compiled "
        "executable across states carrying these STALE — measured at 3.4 % of the "
        "pullback the last time one was missed. Thread it into `residual_closure`'s "
        "`lat_` tuple, or add it to _SWEEP_STRUCTURAL with the reason it cannot move"
    )
    stale = sorted(set(_SWEEP_THREADED) - set(captured))
    assert not stale, (
        f"the threaded declaration names arrays the closure no longer captures: "
        f"{stale} — the list has rotted and stopped being a coverage claim"
    )


def test_the_sweep_is_compiled_ONCE_across_states_whose_front_and_constraint_set_move(
    rig: dict,
) -> None:
    """The sweep compiles once across states whose front and constraint set move.

    One compiled sweep serves every state at a pattern, and the gradient it returns at a
    later state is bitwise a fresh compile's at that state.

    Why this row and not `test_the_jitted_sweep_carries_no_state_in_its_constants`. That row
    (test_fo_adjoint.py) asserts one executable across states — on states whose constraint set and
    sideset do not move (a uniform 3e-4 thickening of the perf bundle), so it passes on a key that
    carries `struct_key` (pattern + the capacity-constraint set) and the unpadded lateral count,
    both of which move at a front event, while every backward step of the production case re-traces
    the sweep. This row's states are `_thin_the_margin` retreats, and coverage is asserted: the
    constraint set and the lateral count must both move between them, or the row measures what the
    older one already measures.

    Three clauses: (1) one `sweep_fn` object and one trace of the sweep kernel across the three
    states on one backend — the key moved for none of them; (2) at each later state, θ̄ from the
    retained executable equals θ̄ from a forced re-trace at that state on the same context, at
    exactly 0.0 — the padded sideset (invalid rows dropped out of range and weighted by exactly
    zero) and the traced masks are inert to the bit; (3) the padding is exercised: the padded
    capacity exceeds the live lateral count on at least one state, so invalid rows are present in
    the compiled program.

    The selection's length, the third thing the states must move. Margin retreats alone never move
    the one argument whose length tracks the state: `FemGeometrySelection.extension.target/source`,
    the marine-extension index arrays (13 → 13 → 13 on this bundle under every margin edit tried;
    2910 → 2885 → 2903 → 2889 over the production case's four backward states). `jax.jit` keys on
    every argument's shape, so with the memo key hit the wrapper re-traces at every step anyway and
    keeps every trace: ~80 MB per backward step on every rank (+2.5 GiB summed at four steps,
    measured). So coverage is asserted a third way: the bed is raised above sea level at 0 / 2 / 5
    of state 0's target cells across the states, and the selection's length must move.
    `FOBackend.kernel_selection` pads the index arrays to a capacity with out-of-range targets
    (dropped by the scatter, zero cotangent), the pattern of `capacity_vertices` and `lat_capacity`
    — and clause (2) also holds the padded program to the unpadded one at exactly 0.0,
    `test_the_fixed_capacity_reproduces_the_culled_assembly`'s arm 1.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    from jaxmali.solver.fo.assembly import fo_lateral_nodes
    from jaxmali.solver.fo.head import FOBackend

    _mesh, _cfg, be, _slv = rig
    # The sideset must be per state, as the production case's is. This bundle's static carries a
    # lateral capacity superset (`capacity_lateral`), under which the sideset is the fixed superset
    # with 0/1 weights and its count reads 120 at every state — thinning (0.85, 0.7) and even a
    # two-ring retreat at zero leave it at 120 (measured). The production case has no lateral
    # capacity (`sweep_lateral`'s traced path, where the count moved 19945 → 19905 → 19790), which
    # is the configuration the row is about, so it runs the fixture without one; the fresh backends
    # below match.
    be.static = be.static._replace(capacity_lateral=None)
    st = be.static
    h0 = np.asarray(st.h_file, dtype=np.float64)
    # The FRONT must retreat, not thin: a ring at zero leaves the ice, so the sideset and
    # the constraint set both move, inside the one-ring capacity (no pattern change).
    h1 = _thin_the_margin(be, h0, 0.0)
    h2 = _thin_the_margin(be, h1, 0.0)
    # The selection's length must move too: this bundle's marine-extension target set reads 13 at
    # every margin edit (a retreat swaps the set, its count stays), so the bed is raised above sea
    # level at 0 / 2 / 5 of state 0's target cells — a target cell whose bed is dry is no longer a
    # marine-extension target.
    bed0 = np.asarray(st.bed_file, dtype=np.float64)
    states = []
    for h, k in zip([h0, h1, h2], (0, 2, 5)):
        # Each state's own targets: a retreat swaps the target set, so state 0's cells are no longer
        # targets at state 1 — raising the bed there moves nothing (the length stays at 13 and the
        # coverage clause fires)
        _kk, _cc, sel_h = be.edge_semantics(be.theta({"thickness": h}))
        tgt_h = np.asarray(sel_h.extension.target, dtype=np.int64)
        assert tgt_h.size >= 5, f"{tgt_h.size} marine-extension targets; the row needs 5"
        b = bed0.copy()
        b[tgt_h[:k]] = 10.0
        states.append({"thickness": h, "bedTopography": b})
    wrt = ("thickness", "muFriction")
    rng = np.random.default_rng(20260912)

    # Coverage: the two per-state structures the row is about must move between the states — the
    # capacity-constraint set (`op_key`) and the sideset. The sideset is compared as
    # the set of node quads, not its count: on this rectangular front a one-ring retreat replaces
    # all 24 sides per layer with the next ring's and the count stays 120 while every side moves.
    n_lat, lat_sets, op_keys, n_sel = [], [], [], []
    for f in states:
        theta = be.theta(f)
        grid, _ff, _fg = be.construct(theta)
        ln = np.asarray(fo_lateral_nodes(grid))
        n_lat.append(int(ln.shape[0]))
        lat_sets.append(ln.tobytes())
        op_keys.append(be.operator_key(grid))
        _keep, _cm, sel = be.edge_semantics(theta)
        n_sel.append(int(sel.extension.target.size))
    assert len(set(lat_sets)) >= 2, "the sideset does not move across the states"
    assert len(set(op_keys)) >= 2, "the capacity-constraint set does not move across the states"
    assert len(set(n_sel)) >= 2, (
        f"the marine-extension selection's length does not move across the states ({n_sel}) "
        "— the row would not see a selection that moves"
    )

    # the retained backend compiles the sweep at state 0; the seed is a cotangent on the
    # solver's OUTPUT (u_edge), the shape `solve` returns
    cot = np.asarray(rng.standard_normal(np.asarray(be.solve(states[0])).shape))

    # PASS A — identity: one adjoint per state on the one backend, the sweep executable recorded
    # after each; no re-trace may happen between them.
    #
    # The quantity is traces, not `_cache_size()`. `PjitFunction._cache_size()` counts JAX's C++
    # fast-PATH entries, which are keyed on argument container type and sharding as well as on the
    # aval, so it depends on the rows before this one (`rig` is `scope="module"`): `_cache_size() ==
    # 1` fails in the module while passing on this row alone. Measured on a reproducer
    # (`JAX_LOG_COMPILES=1`, 33 s, the pair
    # `test_the_transient_backward_adopts_each_steps_own_u_star` → this row): the three states
    # produce **one** `Finished tracing _vjp` and **one** `Compiling jit(_vjp)`, and the two compile
    # records carry BYTE-IDENTICAL 21-argument signatures (the selection `int64[16]` at every state
    # — the padding is doing its job). So a second cache entry costs no trace, no executable and no
    # memory, and is not the defect. The defect the row targets is a trace per state, each one kept
    # (~80 MB per backward step on every rank of the production case) — so count traces, with JAX's
    # own logger as the instrument, and report `_cache_size()` beside it rather than asserting on
    # it.
    import logging as _logging

    traced_msgs: list[str] = []

    class _TraceCounter(_logging.Handler):
        @staticmethod
        def emit(record: "_logging.LogRecord") -> None:
            msg = record.getMessage()
            if "Finished tracing" in msg and "_vjp" in msg:
                traced_msgs.append(msg)

    def _drive(fields_seq: list[dict]) -> tuple[list, int]:
        """One adjoint per state, counting the sweep kernel's traces.

        Args:
            fields_seq: The states' fields.

        Returns:
            ``(adjoints, traces)``.
        """
        handler = _TraceCounter()
        logger = _logging.getLogger("jax._src.dispatch")
        prev_level, prev_flag = logger.level, jax.config.jax_log_compiles
        logger.addHandler(handler)
        logger.setLevel(_logging.DEBUG)
        jax.config.update("jax_log_compiles", True)
        n0 = len(traced_msgs)
        out = []
        try:
            for f in fields_seq:
                be.adjoint(cot, wrt=wrt, fields=f)
                out.append(
                    (
                        be.ctx.sweep_fn,
                        int(be.ctx.lat_capacity),
                        int(getattr(be, "sel_capacity", 0)),
                    )
                )
        finally:
            jax.config.update("jax_log_compiles", prev_flag)
            logger.setLevel(prev_level)
            logger.removeHandler(handler)
        return out, len(traced_msgs) - n0

    driven, n_traces = _drive(states)
    fns = [d[0] for d in driven]
    caps = [d[1] for d in driven]
    sel_caps = [d[2] for d in driven]
    print(
        f"\n  sweep across {len(states)} states: {n_traces} trace(s), "
        f"{int(fns[0]._cache_size())} cpp cache entr(ies) (REPORTED, not asserted), "
        f"extension targets {n_sel}, lateral capacity {caps}, selection capacity {sel_caps}"
    )
    assert len({id(f) for f in fns}) == 1, (
        f"{len({id(f) for f in fns})} distinct sweep executables across {len(states)} states "
        "— the key moved with the state (a re-trace per state) or a rebind dropped the memo"
    )
    assert n_traces <= 1, (
        f"the sweep kernel was TRACED {n_traces} times across {len(states)} states "
        f"(extension targets {n_sel}) — an argument's shape tracks the state, so the retained "
        "wrapper re-traces at every state and KEEPS every trace (~80 MB per "
        "backward step on every hist_08 rank)"
    )
    # ---- NC: the instrument must fire on the unfixed state. Shadow the selection
    # padding with the identity and the index arrays move 13 / 11 / 8 again — three
    # signatures, three traces. `_cache_size()` could not supply this control: it
    # over-counts on a warm wrapper and so cannot distinguish "kept a trace" from
    # "added a free fast-path entry".
    be.kernel_selection = lambda s: s  # shadows the method on this instance only
    try:
        be.ctx.sweep_fn, be.ctx.sweep_key = None, None
        _nc_driven, nc_traces = _drive(states)
    finally:
        del be.kernel_selection
        be.ctx.sweep_fn, be.ctx.sweep_key = None, None
    print(f"  NC (selection padding shadowed away): {nc_traces} trace(s)")
    assert nc_traces >= len(states), (
        f"the negative control traced {nc_traces} times across {len(states)} states with the "
        "selection padding REMOVED — it must trace once per state, or this row cannot fail "
        "on the defect it exists to catch"
    )
    # the row's own states are driven again so PASS B below reads the padded program
    driven, _ = _drive(states)
    fns = [d[0] for d in driven]
    assert max(caps) > max(n_lat), (
        f"the padded capacity {caps} never exceeds the live lateral count {n_lat} — no "
        "invalid row is present, so the padding's inertness is not exercised"
    )
    assert max(sel_caps) > max(n_sel), (
        f"the selection capacity {sel_caps} never exceeds the live target count {n_sel} — no "
        "padded index is present, so the selection padding's inertness is not exercised"
    )

    # PASS B — bitwise. At each later state, the executable is isolated. θ̄ from the sweep compiled
    # at state 0 is compared with θ̄ from a forced re-trace at this state on the same context — same
    # u*, same operator, same preconditioner, same λ (a warm repeat recomputes the transpose on the
    # retained (J, PC), deterministic) — so the only thing that differs is the program. A fresh
    # backend is the wrong control here, measured: solving from a different seed moved θ̄ by
    # 3.2e-09, and with the root pinned (`guess=`) the fresh context's preconditioner hierarchy
    # still moved λ by the transpose's tolerance (3.8e-10) — the solve's floor class, not the
    # executable's. That difference is reported below as context.
    run = be.template_dir
    for k, f in enumerate(states[1:], start=1):
        g_kept = be.adjoint(cot, wrt=wrt, fields=f)
        kept_fn = be.ctx.sweep_fn
        be.ctx.sweep_fn, be.ctx.sweep_key = None, None  # force the re-trace here
        g_retraced = be.adjoint(cot, wrt=wrt, fields=f)
        assert be.ctx.sweep_fn is not kept_fn, "the re-trace did not happen"
        # The template's arm 1: the same context handed the raw selection — a program specialised on
        # this state's live target count, no padded index — must return the padded program's θ̄ to
        # the bit.
        be.kernel_selection = lambda s: s  # shadows the method on this instance only
        try:
            be.ctx.sweep_fn, be.ctx.sweep_key = None, None
            g_unpadded = be.adjoint(cot, wrt=wrt, fields=f)
        finally:
            del be.kernel_selection
        fresh = FOBackend(run)
        fresh.static = _pin_mali_modes(fresh.static)._replace(capacity_lateral=None)
        try:
            fresh.solve(f)
            be.lin, be.lin_key = None, None
            g_pinned = be.adjoint(cot, wrt=wrt, fields=f, guess=fresh.last_seed)
            g_fresh = fresh.adjoint(cot, wrt=wrt, fields=f)
        finally:
            fresh.close()
        for name in wrt:
            a = np.asarray(g_kept[name], dtype=np.float64)
            b = np.asarray(g_retraced[name], dtype=np.float64)
            c = np.asarray(g_unpadded[name], dtype=np.float64)
            d = float(np.abs(a - b).max())
            d_pad = float(np.abs(a - c).max())
            d_ctx = float(
                np.abs(
                    np.asarray(g_pinned[name], dtype=np.float64)
                    - np.asarray(g_fresh[name], dtype=np.float64)
                ).max()
            )
            print(
                f"\n  state {k} ({n_lat[k]} lateral sides, {n_sel[k]} extension targets): "
                f"{name} — sweep compiled at state 0 vs re-traced here max|Δ| {d:.3e}; padded vs "
                f"UNPADDED program {d_pad:.3e}; (context: retained vs fresh CONTEXT at a pinned "
                f"root {d_ctx:.3e}, the preconditioner-hierarchy floor)"
            )
            assert np.array_equal(a, b), (
                f"state {k}, {name}: the sweep compiled at state 0 and evaluated at state {k} "
                f"differs from a re-trace at {k} by {d:.3e} — the executable carries state, "
                "or the lateral padding is not inert to the bit"
            )
            assert np.array_equal(a, c), (
                f"state {k}, {name}: the padded selection's program differs from the unpadded "
                f"one by {d_pad:.3e} — a padded index is not inert"
            )


# ---------------------------------------------------------------------------
# The free-running transient against MALI'S own trajectory
#
# The prescribed-state contract is not needed. Its rationale — "free-running agreement confounds
# solver error with trajectory divergence" — is discharged: entry identity at 1e-10 on residual and
# Jacobian, the cross-adjoint at ~1e-10, and the per-term momentum budget at
# 0.998221/0.999933/0.999917. Because per-state agreement is 1e-10, a growing free-running
# divergence is trajectory amplification, and that attribution is what makes this interpretable.
#
# MALI's arm is banked (`mali_transient_trajectory.json`, thickness (6, 1105) at the 6-cell -60 m/yr
# margin band, dt 0.5, 5 steps) so this costs no container time. Both mode sets get their own row
# and their own numbers.
# ---------------------------------------------------------------------------

#: The arms, parameterized by named config. Each arm names the file it selects, or says it is not a
#: file: a run that inherits the resolver defaults silently compares a different model, and a
#: production gate selects a file.
#:
#: **`configs/smooth.jaxmali` is not the arm the 1.9779 belongs to**, and reading it that way would
#: make a real measurement look already-taken. `select_variant_modes` turns
#: `dynamic_extent_smoothing` and `marine_extension_smoothing` on; both shipped files hold them at
#: 'none' because they fail the jump invariant. So the banked 1.9779 m is the mutation's, and the
#: smooth file is a different model.
#:
#: **And `configs/smooth.jaxmali` resolves identically to the resolver defaults**, key for key
#: (`test_config_roundtrip.py`). They are not required to stay that way; the file is what makes a
#: divergence visible, which is exactly why the `defaults` arm below is an alias asserted equal
#: rather than a fourth run.
_FREE_RUN_ARMS = {
    "mali": "configs/mali.jaxmali",
    "smooth": "configs/smooth.jaxmali",
    "variants": None,  # `select_variant_modes` — a mutation, not a file
}

_FREE_RUN_BANDS: dict = dict(
    mali=dict(max_m=4.4149e-08, l2=7.2553e-11),
    # Prediction banked before the run. Only `glp_smoothing` separates this arm from `mali`:
    # `bmb_flotation_smoothing` and `front_maintenance_smoothing` are process-side and this
    # transient composes neither (its only process is `continuity_process`), so they are inert here.
    # `glp_mode='cut'` alone is banked at 0.3988 m against this same trajectory (quoted at the
    # width-sweep header below). Measured, it matches the prediction to four digits (3.987844e-01
    # against the 0.3988 m banked for `glp_mode='cut'` alone), which puts that number on a row and
    # confirms the inertness claim above from the other side: if `bmb`/`front` were live here, this
    # arm could not equal a glp-only number.
    smooth=dict(max_m=3.987844e-01, l2=4.836069e-04),
    # The measured values, not 1.9779e+00 / 1.8659e-03: the pre-pin bank
    # (`p24b_free_running_smooth.npz`) and this arm both read 1.972023e+00 / 1.865430e-03, bitwise.
    # A one-sided 1.10x band would let a 0.3 % gap between the constant and the measurement sit
    # unremarked — a ratchet with slack in it ratchets nothing.
    #
    # That comparison also proves the process-side pin is inert, at 0 solves and without assuming
    # it: the pre-pin run inherited bmb='inherit' and front='derived' from the resolver defaults,
    # the pinned run has both at 'none', and the two trajectories are identical to every digit. This
    # transient composes only `continuity_process`, and that is what it means.
    variants=dict(max_m=1.972023e00, l2=1.865430e-03),
    min_flips=1,
)


@pytest.mark.parametrize("mode", ["mali", "smooth", "variants"])
def test_the_free_running_transient_tracks_malis_own_trajectory(rig: dict, mode: str) -> None:
    """H(t) as a series against MALI's banked free-running trajectory.

    Coverage asserted: the mask must flip on this trajectory — a fixture whose margin cannot move
    cannot fail, which is why `mismipplus_8000m_transient10y_gl` (0 mask changes over 10
    intervals) is not used here. And the mode set is asserted equal to what the row drives, because
    pinning three modes and re-enabling two leaves a shipping default in no arm at all.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        mode: The arm.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.config import config_from_template
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    bank = _banked("mali_transient_trajectory.json")
    if not os.path.exists(bank):
        pytest.skip(
            "MALI's banked trajectory is unavailable; author it IN-CONTAINER: "
            "sudo docker exec -u runner -e JAXMALI_SERVICE_TEMPLATE=<run_model> "
            "mali-solver .../python tools/mali_reference/author_transient_trajectory.py"
        )
    with open(bank) as f:
        M = json.load(f)
    H_mali = np.asarray(M["thickness"], dtype=np.float64)
    band = np.asarray(M["smb_band"], dtype=np.int64)
    dt, nst, rate = float(M["dt_years"]), int(M["n_steps"]), float(M["smb_rate"])

    from jaxmali.core.config import FO_MODES, config_with_fo_modes, fo_modes_from_text
    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes

    mesh, _cfg_rig, _be_rig, _slv = rig
    root = _be_rig.template_dir
    be = FOBackend(root)
    cfg = config_from_template(root)
    arm = _FREE_RUN_ARMS[mode]
    if arm is None:
        # The mutation arm, and it is labelled one. `select_variant_modes` turns
        # `dynamic_extent_smoothing` and `marine_extension_smoothing` on — neither shipped file
        # does, because both fail the jump invariant — so this arm exists to keep those variants
        # driven through a real trajectory, not to describe a shipped configuration.
        #
        # The process side is pinned. Mutating the static only and leaving `cfg` as
        # `config_from_template(root)` resolves `bmb_flotation_smoothing` and
        # `front_maintenance_smoothing` from an absent `namelist.jaxmali` — i.e. to the resolver
        # defaults, 'inherit' and 'derived' — so the arm would run two process-side variants it
        # never declared; the mode-set assert below catches it. The banked numbers do not move with
        # the pin, and that is the point: this transient composes only `continuity_process`, so both
        # are inert here — reproducing the banked value with them pinned off is the proof of
        # inertness, not an assumption of it.
        cfg = _pin_mali_config(cfg)
        be.static = _select_variant_modes(be.static)
    else:
        # Selected from the file, resolved through the one resolver each half.
        modes = named_config_modes(arm.split("/")[-1].removesuffix(".jaxmali"))
        assert set(modes) == set(FO_MODES), (
            f"{_FREE_RUN_ARMS[mode]} does not state every declared mode — an arm that "
            "inherits a default is not a stated configuration"
        )
        if mode == "smooth":
            # The defaults arm is this arm, asserted rather than run again: the two resolve
            # identically key for key. If they ever diverge this fires, and the `defaults` arm
            # becomes a run this row owes.
            _dflt = fo_modes_from_text(None)
            _diff = {k: (modes[k], _dflt[k]) for k in modes if modes[k] != _dflt[k]}
            assert not _diff, (
                f"configs/smooth.jaxmali no longer resolves to the resolver DEFAULTS: "
                f"{_diff} — the defaults are now a THIRD model and owe their own arm"
            )
        be.static = apply_fo_modes(be.static, modes)
        cfg = config_with_fo_modes(cfg, modes)
    st = be.static
    # The mode set, asserted equal to what this row drives — every one, counted from `FO_MODES`
    # rather than trusting a number in a comment. Pinning three modes and re-enabling two leaves a
    # shipping default in no arm at all, and a hand-written list cannot see a mode added after it.
    on = {
        "glp_smoothing": st.params["glp_mode"] != "hard",
        "dynamic_extent_smoothing": st.dyn_extent_width is not None,
        "marine_extension_smoothing": bool(st.marine_ext_softmin),
        "lateral_front_smoothing": bool(st.lateral_smoothing),
        "margin_membership_smoothing": bool(st.margin_smoothing),
        "bmb_flotation_smoothing": cfg.bmb_flotation_smoothing != "none",
        "front_maintenance_smoothing": cfg.front_maintenance_smoothing != "none",
        # The two front variants (MALI's rule in every arm here; driven by
        # `test_fo_front_variants.py`) and MALI's velocity cap (MALI's in every arm here, the
        # default, so on reads the departure `none`, as for every mode above; driven by
        # `test_limit_fast_ice.py`)
        "fed_tip_rule": bool(st.fed_tip),
        "free_component_rule": bool(st.free_component_out),
        "velocity_cap_rule": cfg.velocity_cap_rule != "limit_fast_ice",
        # The negative-layer rule, the default in every arm here; driven by `test_continuity.py`'s
        # variant rows
        "negative_layer_rule": cfg.negative_layer_rule != "none",
        # The SSP-RK step's combination, MALI's in every arm here (forward Euler); driven by
        # test_ssp_rk.py
        "rk_prev_rule": cfg.rk_prev_rule != "before_face_melt",
        # The Dirichlet thickness rule and the three step rules, the default in every arm here
        "dirichlet_thickness_rule": cfg.dirichlet_thickness_rule != "none",
        # The budget closure rule, MALI's members in every arm here
        "budget_closure_rule": cfg.budget_closure_rule != "mali",
        "smb_step_rule": cfg.smb_step_rule != "read",
        "sat_step_rule": cfg.sat_step_rule != "read",
        "runoff_step_rule": cfg.runoff_step_rule != "read",
    }
    assert set(on) == set(FO_MODES), (
        f"this row drives {sorted(on)} against the {len(FO_MODES)} declared modes "
        f"{sorted(FO_MODES)} — a mode in no arm is a shipping default nobody runs"
    )
    _expect = {
        "mali": set(),
        "smooth": {"glp_smoothing", "bmb_flotation_smoothing", "front_maintenance_smoothing"},
        "variants": {"glp_smoothing", "dynamic_extent_smoothing", "marine_extension_smoothing"},
    }[mode]
    assert {k for k, v in on.items() if v} == _expect, (
        f"the {mode} arm turns on { {k for k, v in on.items() if v} }, expected {_expect}"
    )
    h0 = np.asarray(st.h_file, dtype=np.float64)
    assert np.allclose(h0, H_mali[0]), "H0 differs from MALI's — not the same start"
    bed = np.asarray(st.bed_file, dtype=np.float64)
    smb = np.zeros(h0.size)
    smb[band] = rate
    cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb), bed_topography=bed)

    def dyn(hh: "np.ndarray | jax.Array") -> "np.ndarray":
        cm, _, _ = mali_masks(
            st.adj,
            hh,
            bed,
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
        )
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    h_steps = [h0.copy()]
    try:
        slv = FOSolver(be)
        vel = velocity_process(lambda m, s, c: slv.solve(m, s, {}))
        procs = compose(solver=vel, conservation=(cont,))
        stt = ModelState(
            H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=slv.initial_seed()
        )
        for _ in range(nst):
            stt = forward(mesh, cfg, stt, None, procs, dt=dt, n_steps=1).state
            h_steps.append(np.asarray(stt.H).copy())
    finally:
        be.close()
    Hs = np.asarray(h_steps)
    flips = int((dyn(Hs[0]) != dyn(Hs[-1])).sum())
    dh = np.abs(Hs - H_mali)
    per_step = [
        (
            k,
            float(dh[k].max()),
            float(np.linalg.norm(dh[k]) / max(np.linalg.norm(H_mali[k]), 1e-300)),
        )
        for k in range(1, nst + 1)
    ]

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p24b_free_running_{mode}.npz"),
        H_fo=Hs,
        H_mali=H_mali,
        band=band,
        flips=np.array([flips]),
    )
    print(
        f"\nFREE-RUNNING [{mode}] vs MALI, {nst} x {dt} yr, {flips} mask flips: "
        + "  ".join(f"s{k} {m:.3e} m / {r2:.3e}" for k, m, r2 in per_step)
    )
    assert flips >= _FREE_RUN_BANDS["min_flips"], (
        f"only {flips} mask flips on this trajectory — a fixture whose margin cannot "
        "move cannot fail, and a transient comparison on a static margin tests the "
        "one regime this milestone is not about"
    )
    exp = _FREE_RUN_BANDS[mode]
    assert per_step[-1][1] <= 1.10 * exp["max_m"], (
        f"[{mode}] final-step max |dH| {per_step[-1][1]:.4e} m above the banked "
        f"{exp['max_m']:.4e}"
        + (
            ". This arm's target was a PREDICTION banked before the run — "
            "`glp_mode='cut'` alone against this same trajectory — so a miss here is "
            "either that number being about a different statistic or a real change"
            if mode == "smooth"
            else ""
        )
    )
    if exp["l2"] is not None:
        assert per_step[-1][2] <= 1.10 * exp["l2"], (
            f"[{mode}] final-step L2 {per_step[-1][2]:.4e} above the banked {exp['l2']:.4e}"
        )


# ---------------------------------------------------------------------------
# The width-convergence gate.
#
# The question. Every declared variant replaces a boolean with `compact_ramp`, whose docstring
# settles the per-element accuracy in closed form: `M0 = 0` exactly and `M1 = -w^2/56`, so a smooth
# default costs `O(w^2)` and — because the kernel has compact support — it is bitwise the boolean
# outside a band of measure `O(w)`. Bitwise agreement with MALI and a live derivative are therefore
# not in tension at the MODEL level, only at a point: what is required is that the band contain the
# crossing cells and nothing else. Narrowing a width finds out whether that happens.
#
# Why it must be this fixture. The sweep needs a trajectory whose margin actually moves, because a
# width can only be judged against the motion it has to resolve. `mali_transient_trajectory.json` is
# MALI's own free-running arm at the margin-motion forcing, banked, with six mask flips — so the
# reference costs no container time and the coverage question ("could this fixture fail?") is
# answered by the flip count, asserted.
#
# What the sweep holds fixed, which is the whole reason it is informative. `glp_mode` is pinned hard
# and the softmin off, so the only variable is the ramp width. Without that the sweep is
# uninterpretable: the shipping smooth arm's 1.9779 m divergence survives at width 0 down to
# 1.9118 m, because `glp_mode='cut'` alone costs 0.3988 m (a forward-discretization difference with
# no width in it) and because `projection_width` — the obvious knob — does not reach
# `uphill_margin_fraction`, which derives its own width inline.
#
# The sweep knob is the kernel, not a config field, and that is deliberate: the five modes are
# selectors and carry no numeric width on purpose. Scaling `compact_ramp`'s width argument is the
# only instrument that reaches every carrier at once, and its s = 1 arm is an EXACT identity —
# verified against the banked 1.977871 m before any conclusion was drawn from it.
# ---------------------------------------------------------------------------

#: The measured sweep. `w` is the domain bound at that scale (`2 * H_dyn * s`);
#: the per-cell derived width is the min of that and the thickness Jacobian.
#: `occ` is the count of cells carrying a fractional dynamic weight at the
#: pre-flip state — the state whose derivative carries the crossing.
_WIDTH_CONVERGENT = {
    # scale: (final max |dH| m, final L2, fractional cells at the pre-flip state) re-priced for the
    # zero-switching node constraint at s = 1 only — max|dH| by 4.2e-03 and L2 by 4.9e-02: the
    # constraint's switch point is inside the band at full width and outside it at every narrower
    # scale, all five of which reproduce to 1.7e-07 or better. Same shape as `_WIDTH_REFUSED`'s
    # move, same cause. The L2 moves further than the max because the constraint's effect is a
    # column of nodes rather than one extremum.
    1.0: (1.621074e-01, 1.379654e-04, 7),
    0.5: (3.967731e-02, 2.372501e-05, 6),
    0.25: (2.838185e-02, 1.715818e-05, 6),
    0.125: (1.217075e-02, 7.664081e-06, 6),
    0.0625: (1.684450e-03, 1.052513e-06, 2),
    0.0: (4.414890e-08, 7.255294e-11, 0),
}
#: The same sweep with `uphill_margin_fraction` left live — six points, not two.
#:
#: **TWO points do not settle convergence.** Local exponent 0.147 over one octave reads as "this
#: width cannot converge, |gap|/w is scale-invariant", and that conclusion refutes itself: a truly
#: scale-invariant band gives a flat error, and the error fell 10.7 % over that same octave. The
#: number that settles it is the occupancy. It falls 47 -> 10 -> 10 -> 10 -> 4 -> 0, so the band
#: does empty and the site does converge, at fitted order 0.713 with the local exponent rising 0.147
#: -> 0.189 -> 0.443 -> 1.240 -> 1.762. What survives is narrower: a subset of edges is
#: scale-invariant (25 of 382 below 1/64), so convergence here is occupancy-limited and slow. Its
#: width is `max|d upper|`, the step the ramp straddles, so without an injectable width there is no
#: knob, and "cannot converge" is really "cannot be swept". Re-priced **at s = 1 only, by
#: 2.90e-03**, and the shape of that is the point: the zero-switching node constraint moved 1.986452
#: -> 1.980687 at the FULL derived width and left every narrower scale unchanged to 1e-07 (0.5 /
#: 0.25 / 0.125 / 0.0625 / 0.03125 all reproduce to 1.7e-07 or better). That is exactly what the
#: change predicts: the old constraint switched where the crossing cell's fraction passed 1/2, which
#: is inside the band at full width and outside it once the band empties. A move at every scale
#: would have meant something else had shifted.
_WIDTH_REFUSED = {
    # scale: (final max |dH| m, keep-occupancy at the first evaluated state)
    1.0: (1.980687e00, 47),
    0.5: (1.794275e00, 10),
    0.25: (1.574050e00, 10),
    0.125: (1.157561e00, 10),
    0.0625: (4.899507e-01, 4),
    0.03125: (1.444272e-01, 0),
}
#: The banked hard arm — the floor every width must return to at w = 0.
_WIDTH_HARD_FLOOR = 4.414890e-08


def _width_arm(rig: dict, scale: float, *, uphill_hard: bool) -> tuple:
    """One sweep arm.

    Returns (H series, per-state fractional-cell counts, final max |dH| and L2 against MALI's banked
    trajectory).

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        scale: The factor on the dynamic-extent ramp's width.
        uphill_hard: Whether the uphill margin fraction is hard.

    Returns:
        ``(H series, MALI's H series, fractional cells per state, final max |dH|, final relative L2,
        fractional cells kept per state)``.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.config import config_from_template
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.parameterizations import extent as _extent
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.fo.assembly import fo_cell_fraction_of_state
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    bank = _banked("mali_transient_trajectory.json")
    with open(bank) as f:
        M = json.load(f)
    H_mali = np.asarray(M["thickness"], dtype=np.float64)
    band = np.asarray(M["smb_band"], dtype=np.int64)
    dt, nst, rate = float(M["dt_years"]), int(M["n_steps"]), float(M["smb_rate"])
    mesh, _c, be_rig, _s = rig
    root = be_rig.template_dir

    ramp0 = _extent.compact_ramp
    up0: "Callable[..., jax.Array]" = _extent.uphill_margin_fraction
    box = {"s": scale}

    def scaled(e: "jax.Array", w: "ArrayLike") -> "jax.Array":
        return ramp0(e, box["s"] * jnp.asarray(w))

    def up_at_zero(*a: object, **k: object) -> "jax.Array":
        # `uphill_margin_fraction` derives its width inline, so the only way to
        # pin it is to zero the kernel's width for the duration of its call.
        # compact_ramp's own width -> 0 limit is the strict boolean, bitwise.
        prev, box["s"] = box["s"], 0.0
        try:
            return up0(*a, **k)
        finally:
            box["s"] = prev

    setattr(_extent, "compact_ramp", scaled)
    if uphill_hard:
        setattr(_extent, "uphill_margin_fraction", up_at_zero)
    be = FOBackend(root)
    try:
        cfg = config_from_template(root)
        st = be.static
        st.params["glp_mode"] = "hard"  # the only variable is the width
        # Explicit (see the free-running arm's note): the dynamic-extent ramp is what this row
        # sweeps, so it must be requested, and the softmin is pinned off as before.
        be.static = _select_variant_modes(st, dyn_extent=True, softmin=False)
        st = be.static
        assert st.dyn_extent_width is not None, "the ramp selector must be ON to sweep it"
        h0 = np.asarray(st.h_file, dtype=np.float64)
        assert np.allclose(h0, H_mali[0]), "H0 differs from MALI's — not the same start"
        bed = np.asarray(st.bed_file, dtype=np.float64)
        smb = np.zeros(h0.size)
        smb[band] = rate
        cont = continuity_process(smb_fn=lambda t: jnp.asarray(smb), bed_topography=bed)
        slv = FOSolver(be)
        vel = velocity_process(lambda m, s, c: slv.solve(m, s, {}))
        procs = compose(solver=vel, conservation=(cont,))
        stt = ModelState(
            H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=slv.initial_seed()
        )
        h_steps = [h0.copy()]
        for _ in range(nst):
            stt = forward(mesh, cfg, stt, None, procs, dt=dt, n_steps=1).state
            h_steps.append(np.asarray(stt.H).copy())
        occ, occ_keep = [], []
        for H in h_steps:
            fr = np.asarray(fo_cell_fraction_of_state(st, jnp.asarray(H), jnp.asarray(bed)))
            occ.append(int(((fr > 0.0) & (fr < 1.0)).sum()))
            # The keep occupancy is the one the uphill ramp moves. Cell occupancy is blind to it —
            # `uphill_margin_fraction` is a terminal edge-space factor — and banking the wrong one
            # leaves a refusal unchecked.
            kp, _, _ = be.edge_semantics(
                {"thickness": jnp.asarray(H), "bedTopography": jnp.asarray(bed)}
            )
            kp = np.asarray(kp)
            occ_keep.append(int(((kp > 0.0) & (kp < 1.0)).sum()))
    finally:
        be.close()
        setattr(_extent, "compact_ramp", ramp0)
        setattr(_extent, "uphill_margin_fraction", up0)
    Hs = np.asarray(h_steps)
    dh = np.abs(Hs - H_mali)
    return (
        Hs,
        H_mali,
        occ,
        float(dh[-1].max()),
        float(np.linalg.norm(dh[-1]) / np.linalg.norm(H_mali[-1])),
        occ_keep,
    )


def test_the_ramp_width_converges_and_names_the_one_that_does_not(rig: dict) -> None:
    """The width-convergence gate — the sweep, the exponent, and the refusal.

    Coverage asserted three ways, because a width sweep on the wrong trajectory
    is the easiest vacuous gate to write:

    1. **the mask must flip** — a static margin has no crossing to resolve, so
       the gate could not fail on any width;
    2. **the band must be occupied at the shipped width** — if no evaluation
       point is fractional, every arm is the boolean and the sweep measures
       nothing. Asserted at the pre-flip state, which is the state whose
       derivative carries the crossing;
    3. **the s = 0 arm must return to the hard floor bitwise** — this is the
       control the whole sweep hangs on. It is not a tolerance: compact support
       makes `compact_ramp(e, 0)` the strict boolean by construction, so the
       variant path at zero width is MALI's kernel, and if it were not, every
       number above it would be measuring two changes at once.

    The refusal is a positive assertion, not an xfail: an xfail is satisfied by
    any exception, so it can pass without ever measuring the thing it claims.
    The uphill arm is asserted to converge slowly — first-octave local exponent
    below 0.5 against the convergent arm's 2.025 — which is a claim that can
    fail in both directions.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import math
    import os

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

    bank = _banked("mali_transient_trajectory.json")
    if not os.path.exists(bank):
        pytest.skip(
            "MALI's banked trajectory is unavailable; author it IN-CONTAINER: "
            "sudo docker exec -u runner -e JAXMALI_SERVICE_TEMPLATE=<run_model> "
            "mali-solver .../python tools/mali_reference/author_transient_trajectory.py"
        )

    scales = sorted(_WIDTH_CONVERGENT, reverse=True)
    arms = {}
    for s in scales:
        arms[s] = _width_arm(rig, s, uphill_hard=True)
    refused = {
        s: _width_arm(rig, s, uphill_hard=False) for s in sorted(_WIDTH_REFUSED, reverse=True)
    }

    _mesh, _cfg, be_rig, _slv = rig
    st = be_rig.static
    bed = np.asarray(st.bed_file, dtype=np.float64)

    def dyn(hh: "np.ndarray | jax.Array") -> "np.ndarray":
        cm, _, _ = mali_masks(
            st.adj,
            hh,
            bed,
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
        )
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    H1 = arms[1.0][0]
    flips = int((dyn(H1[0]) != dyn(H1[-1])).sum())
    # The pre-flip state is a property of the reference, not of an arm — the last
    # state before MALI's own dynamic set changes. Taking it from the arm's
    # occupancy instead picks the state with the most fractional cells, which on
    # this trajectory is the final one (the retreated margin) and not the one
    # whose derivative carries the crossing.
    H_ref = arms[1.0][1]
    ref_dyn = np.asarray([dyn(H_ref[k]) for k in range(H_ref.shape[0])])
    changed = [k for k in range(ref_dyn.shape[0] - 1) if (ref_dyn[k] != ref_dyn[k + 1]).any()]
    assert changed, "MALI's banked trajectory never changes its dynamic set"
    pre = changed[0]

    # ---- Artifacts before the asserts ------------------------------------
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "p213_width_convergence.npz"),
        scales=np.array(scales),
        H_mali=arms[1.0][1],
        **{f"H_s{s:g}": arms[s][0] for s in scales},
        **cast("dict[str, Any]", {f"occ_s{s:g}": np.array(arms[s][2]) for s in scales}),
        max_m=np.array([arms[s][3] for s in scales]),
        l2=np.array([arms[s][4] for s in scales]),
        refused_scales=np.array(sorted(_WIDTH_REFUSED, reverse=True)),
        refused_max_m=np.array([refused[s][3] for s in sorted(_WIDTH_REFUSED, reverse=True)]),
        flips=np.array([flips]),
    )

    def local_exp(hi: float, lo: float, table: dict) -> float:
        return math.log(table[hi] / table[lo]) / math.log(hi / lo)

    def _fit_order(table: dict) -> float:
        """Least-squares order over all points.

        The arm the two-point version lacked, and the reason its conclusion had to be withdrawn.

        Args:
            table: The error by width.

        Returns:
            The order.
        """
        xs = [math.log(k) for k in sorted(table) if k > 0]
        ys = [math.log(table[k]) for k in sorted(table) if k > 0]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)

    conv = {s: arms[s][3] for s in scales}
    ref = {s: refused[s][3] for s in refused}
    # Collected, then asserted: a loop that stops at the first scale that moves needs a re-price
    # once per point to see the rest. A sweep whose whole information is its shape must report every
    # point before it fails — the s=1-only move above is a fact a first-failure form cannot show.
    _moved = [
        f"s={sc:g}: {refused[sc][3]:.6e} m against banked {exp_max:.6e} "
        f"({abs(refused[sc][3] - exp_max) / abs(exp_max):.2e} rel)"
        for sc, (exp_max, _e) in _WIDTH_REFUSED.items()
        if refused[sc][3] != pytest.approx(exp_max, rel=2e-3)
    ]
    assert not _moved, "uphill-live arm moved at " + "; ".join(_moved)
    for sc, (exp_max, exp_occ) in _WIDTH_REFUSED.items():
        assert refused[sc][5][0] == exp_occ, (
            f"uphill-live s={sc:g}: keep occupancy {refused[sc][5][0]} at the first "
            f"state, banked {exp_occ} — the number that settles convergence"
        )
    e_conv = local_exp(1.0, 0.5, conv)
    e_ref = local_exp(1.0, 0.5, ref)
    print(
        f"\nWIDTH CONVERGENCE, {flips} mask flips, padded path, "
        f"glp=hard softmin=OFF so the WIDTH is the only variable:\n"
        + f"  {'w bound':>9} {'max|dH| (m)':>13} {'L2':>12} {'local exp':>10} {'frac cells':>11}\n"
        + "\n".join(
            f"  {20 * s:>9.4f} {arms[s][3]:>13.4e} {arms[s][4]:>12.4e} "
            f"{(local_exp(scales[i - 1], s, conv) if i and s > 0 else float('nan')):>10.3f} "
            f"{arms[s][2][pre]:>11d}"
            for i, s in enumerate(scales)
        )
        + f"\n  UPHILL RAMP LIVE (its width is the max of the same gaps it gates): "
        f"w=20 {ref[1.0]:.4e} m, w=10 {ref[0.5]:.4e} m, local exp {e_ref:.3f}"
        f"\n  the convergent closure's first-octave exponent: {e_conv:.3f} (predicted 2)"
        f"\n  the uphill ramp owns {ref[1.0] / conv[1.0]:.1f}x of the shipped-width error"
    )

    # ---- (1) Coverage: the margin must move ------------------------------
    assert flips >= _FREE_RUN_BANDS["min_flips"], (
        f"only {flips} mask flips — a width sweep on a static margin has no "
        "crossing to resolve and cannot fail on any width"
    )
    # ---- (2) Coverage: the band must be occupied at the shipped width ----
    assert arms[1.0][2][pre] >= 5, (
        f"only {arms[1.0][2][pre]} fractional cells at the pre-flip state, so the "
        "shipped width barely engages and every arm is nearly the boolean — the "
        "sweep would be measuring solver noise"
    )
    # ---- (3) The control: w = 0 returns to the hard floor, bitwise --------
    assert arms[0.0][3] == pytest.approx(_WIDTH_HARD_FLOOR, rel=1e-9), (
        f"the w = 0 arm reads {arms[0.0][3]:.6e} m against the banked hard arm's "
        f"{_WIDTH_HARD_FLOOR:.6e}. compact support makes `compact_ramp(e, 0)` the "
        "STRICT boolean by construction, so this arm IS MALI's kernel; a "
        "difference here means the variant path changes something that is not a "
        "width, and every number in the sweep would be measuring two things"
    )
    assert arms[0.0][2] == [0] * len(arms[0.0][2]), (
        f"the w = 0 arm still has fractional cells {arms[0.0][2]} — compact "
        "support is broken, or a ramp is not going through `compact_ramp`"
    )

    # ---- (4) The convergent closure converges ----------------------------
    assert e_conv >= 1.5, (
        f"the dynamic-extent width's first-octave local exponent is {e_conv:.3f}, "
        "below the 1.5 floor for the predicted 2. The O(w^2) claim rests on "
        "`M1 = -w^2/56` with `M0 = 0`; an exponent near 1 would mean the zeroth "
        "moment is NOT vanishing and the kernel is not centred"
    )
    # Collected, then asserted — see the uphill-live loop above for why.
    _cm = [
        f"s={s:g}: max |dH| {arms[s][3]:.6e} against banked {_WIDTH_CONVERGENT[s][0]:.6e} "
        f"({abs(arms[s][3] - _WIDTH_CONVERGENT[s][0]) / _WIDTH_CONVERGENT[s][0]:.2e} rel)"
        for s in scales
        if arms[s][3] != pytest.approx(_WIDTH_CONVERGENT[s][0], rel=2e-3)
    ] + [
        f"s={s:g}: L2 {arms[s][4]:.6e} against banked {_WIDTH_CONVERGENT[s][1]:.6e}"
        for s in scales
        if arms[s][4] != pytest.approx(_WIDTH_CONVERGENT[s][1], rel=2e-3)
    ]
    assert not _cm, "the convergent arm moved at " + "; ".join(_cm)
    for s in scales:
        exp_max, exp_l2, exp_occ = _WIDTH_CONVERGENT[s]
        assert arms[s][2][pre] == exp_occ, (
            f"s={s:g}: {arms[s][2][pre]} fractional cells at the pre-flip state, "
            f"banked {exp_occ} — the SAMPLING half of the sweep moved"
        )

    # ---- (5) The slow site — convergent, occupancy-limited, not REFUSED ---
    # "Cannot converge, structurally" would rest on two points and on an algebra that refutes
    # itself, since a scale-invariant band gives a flat error and this one falls. What is asserted
    # is what six points and the occupancy support.
    ref_occ = {sc: refused[sc][5][0] for sc in refused}
    ref_fit = _fit_order({sc: ref[sc] for sc in ref})
    assert ref_occ[1.0] > ref_occ[0.03125], (
        f"the uphill arm's band does not empty under narrowing ({ref_occ[1.0]} -> "
        f"{ref_occ[0.03125]}). If it genuinely did not, the withdrawn "
        "scale-invariance conclusion would be RIGHT and the register's correction "
        "would have to be withdrawn in turn"
    )
    assert all(
        ref_occ[a] >= ref_occ[b]
        for a, b in zip(sorted(ref_occ, reverse=True), sorted(ref_occ, reverse=True)[1:])
    ), f"the occupancy is not monotone under narrowing: {ref_occ}"
    assert 0.4 <= ref_fit <= 1.2, (
        f"the uphill site's fitted order is {ref_fit:.3f}, outside the [0.4, 1.2] band "
        "this row asserts. It is OCCUPANCY-LIMITED — the band empties like the number "
        "of edges inside it rather than like w^2 — so order ~1 is the prediction; a "
        "reading near 0 would restore the withdrawn refusal and a reading near 2 "
        "would mean the scale-invariant subset is gone"
    )
    assert ref_fit < e_conv, (
        f"the slow site's fitted order {ref_fit:.3f} is not below the separated "
        f"site's first-octave {e_conv:.3f} — the whole distinction would be gone"
    )
    assert ref[1.0] / conv[1.0] >= 10.0, (
        f"the uphill ramp accounts for only {ref[1.0] / conv[1.0]:.1f}x of the "
        "shipped-width error, against the 12.3x measured. THIS attribution STANDS "
        "— it is what makes the site worth fixing, and it never depended on the "
        "withdrawn convergence claim"
    )

    # ---- (6) The adoption verdict ----------------------------------------
    # the window is real and it is not where the sufficient condition puts it.
    # `w >~ 2 * max|d phi per step|` guarantees every crossing cell is sampled whatever its phase:
    # max |dH| per step on MALI's own trajectory is 30.01 m, so the guarantee demands w >~ 60 m —
    # INADMISSIBLE, since the domain bound caps w at 2*H_dyn = 20 m. Yet the six flipping cells are
    # all sampled down to w = 2.5 m, because they land 0.42-0.86 m above the threshold before
    # flipping. The guarantee is sufficient, not necessary, and the factor between it and the
    # realisation is 24x.
    narrow = 0.125  # w bound 2.5 m — the narrowest arm that keeps the whole flip set
    assert arms[narrow][2][pre] == arms[0.5][2][pre] == 6, (
        "the flip set is not fully sampled across the [2.5, 10] m window, so the "
        "window this verdict rests on does not exist on this trajectory"
    )
    assert arms[0.0625][2][pre] < 6, (
        "the sampling floor did not appear at w = 1.25 m, so the window has no "
        "measured lower edge and 'narrow enough' would be unbounded"
    )
    assert conv[1.0] / conv[narrow] >= 10.0, (
        f"narrowing to w = 2.5 m buys only {conv[1.0] / conv[narrow]:.1f}x of "
        "forward accuracy at unchanged gradient coverage, against the 13.3x "
        "measured — the adoption argument's whole content"
    )
    print(
        "\nADOPTION VERDICT, per closure:\n"
        "  dynamic extent      SMOOTH AT THE SHIPPED WIDTH CARRIES THE GRADIENT AND\n"
        "                      IS NOT BITWISE. Narrowing the domain bound 20 -> 2.5 m\n"
        f"                      buys {conv[1.0] / conv[narrow]:.1f}x forward accuracy "
        "with the flip set still\n"
        "                      6/6 sampled; bitwise needs the band EMPTY, which loses\n"
        "                      4 of 6 flipping cells at 1.25 m. ADOPTION OF 2.5 m IS\n"
        "                      REFUSED as a TUNED number: the narrowest admissible\n"
        "                      width is set by how close the trajectory lands to the\n"
        "                      threshold (0.42-0.86 m here), which is not derivable\n"
        "                      from config. The COST CURVE is now banked, which is\n"
        "                      what a derivation would need.\n"
        f"  uphill margin       CONVERGES, OCCUPANCY-LIMITED — fitted order "
        f"{ref_fit:.3f}, keep\n"
        f"                      occupancy {[ref_occ[k] for k in sorted(ref_occ, reverse=True)]}. "
        "It PLATEAUS for three\n"
        "                      octaves before clearing, which is the real feature the "
        "withdrawn\n"
        "                      'scale-invariant, cannot converge' claim mistook for "
        "permanent.\n"
        f"                      It owns {ref[1.0] / conv[1.0]:.1f}x of the shipped-width "
        "error — THAT stands.\n"
        "                      Its width IS max|d upper|, the STEP it straddles, so there\n"
        "                      was never a knob: 'cannot converge' was 'cannot be swept'.\n"
        "  marine extension    same construction, NEVER SWEPT — 4 of 5 staged bundles are\n"
        "                      degenerate on that axis, so the fixture is what it owes.\n"
        "  GLP                 NO WIDTH — 'cut' is the exact integral. Nothing to sweep.\n"
        "  BMB / front         SEPARATED by construction, sweep OWED on their own\n"
        "                      fixtures (not composed into this transient)."
    )


# ---------------------------------------------------------------------------
# The adjoint oracle: **parked, and the design is recorded because the reason it is
# parked is a probe-design finding, not a scheduling one.**
#
# Why it is not here. The grad arm guards against "narrowing killed the gradient", which is a
# conclusion drawn at the end of a sweep — so it gates adoption, not measurement, and the field arm
# does not wait on it. Four probe designs were paid for and each surfaced a flaw in the probe rather
# than a result; the honest move is to stop paying before the measurement it guards has started.
#
# What is established, and it is the hard part:
# * The identity is a theorem, by change of variables twice —
#       integral g_mem dh = integral J'(m) rho'(t)/w dh  [dh = w dt]
#                         = integral_0^1 J'(m) dm        [dm = rho' dt]
#                         = J(1) - J(0) = jump
#     with no linearity assumption, any w, any J. So it is asserted tight when it
#     lands, and a "bounded by 1" criterion is REFUSED: an assert satisfied by any
#     value below 1 cannot fail on the defect it exists to catch.
# * The difference form is necessary. `g_hard` is not zero — J depends on h through driving stress,
#   viscosity and thickness in every integrand, channels the boolean does not gate. Only the
#   membership channel is dead, and subtracting isolates it.
# * The premise is measurable and was made to hold: with the other flipping cells saturated,
#   J_smooth and J_hard agree at the band edges to **2e-13 … 1e-12**, i.e. Bitwise outside the band.
#   That is the isolation working.
# * The quadrature is ruled out, by the cheap discriminator first: K = 8 and K = 16 Gauss nodes give
#   **identical** integrals (9.426820 both, cell 82).
# * The residual: **ratio 1.5614 (cell 82) and 0.8487 (cell 168)** — +56 % and −15 % against a
#   theorem that admits no error, banked as its own quantity per cell and not folded into a
#   tolerance (hiding it in a band is the filtered-probes failure); its cause is the probe, below.
#
# The parked probe's remaining flaw, named so the next design does not repeat it: the isolation was
# bought by narrowing the BAND until the other five flipping cells saturate. That couples the
# isolation to `w` — clean at small w, dirty at large — so the arm could only ever validate the
# narrow end, which is not where the model sits. **Resume by probing one cell at a time**, with the
# other five held away from the threshold: clean at any w, and the identity then becomes a real
# convergence statement rather than one confined to w -> 0. N cheap sweeps beat one sweep confounded
# by the variable under study.
#
# The residual was the probe, at the wrong ARGUMENT, not a non-locality.
#
# Why it is not non-locality. `rho` is monotone, so it commutes with max:
#
#     max_c rho((h_c - H)/w) == rho((max_c h_c - H)/w)
#     any_c (h_c > H)       <=> (max_c h_c) > H
#
# so `OR -> max` introduces no non-locality whatever — the shipped construction already is a single
# ramp on the element's own scalar argument, and the two forms are the same function. What looked
# like masking is `d(max_c h_c)/dh_c`, which is **MALI'S own structure**: flipping a cell that is
# not its element's thickest does not change that element's dynamic status in either model, so the
# boolean carries the identical zero. It is not a blindness this variant introduced, and it must not
# be registered as one. `thinnest` is the same resolution rather than an exception: the argument
# `h_c - 0.95*thinnest` legitimately involves neighbours and is still one scalar, and it telescopes
# when the probe is taken on that scalar.
#
# So the +56 % / -15 % is a probe defect, precisely located. Sweeping `h_c` moves the element weight
# only while `h_c` is the max; where a sibling is thicker, `w_e` does not move at all. The traverse
# therefore covered a subset of `w_e` in [0, 1] while the oracle's jump captured all of it, and the
# sign is set by where the argmax switch fell inside the band — which is exactly why two cells
# disagreed in sign. The identity is untouched; the probe never traversed its domain.
#
# The corrected probe, and it is one attempt: sweep **the boolean's own argument**
# (`max_c h_c - H_dyn`, per element) with the jump measured as `J|_{w_e=1} - J|_{w_e=0}`, also per
# element. It should close exactly, not approximately. Park regardless of the outcome and bank the
# number.
#
# What stands, scoped correctly: a state-derived width puts `dw/dh` into the adjoint as a channel
# that is not membership at all, and an injected CONSTANT width removes it. That is a real property
# and an argument for constant-width injection — but it is not the cause of this residual, and the
# discriminator is already paid: the smooth arm above ran at an injected CONSTANT width, so `dw/dh`
# was exactly zero and the residual survived.
# ---------------------------------------------------------------------------


class _PreFixAssembly:
    """The pre-fix input blend.

    `jacobian.py`'s blocks-kernel blend without its live `node_constraint=` override, so a compiled
    blocks kernel reads the CLOSED-over grid's constraint set. Installed over `jacobian.assembly`
    with `monkeypatch`; everything else delegates.
    """

    def __init__(self, real: "types.ModuleType") -> None:
        """Wrap the assembly module.

        Args:
            real: The assembly module.
        """
        self._real = real

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)

    def apply_dirichlet(
        self,
        u: "jax.Array",
        grid: "FOGrid",
        dirichlet_values: "jax.Array | None",
        node_constraint: "jax.Array | None" = None,
    ) -> "jax.Array":
        return self._real.apply_dirichlet(u, grid, dirichlet_values)


def test_the_constraint_set_is_DATA_and_the_fallback_still_recovers(
    rig: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The constraint set is data, and the recovery path stays covered.

    On this state pair (one cell 10.0 -> 10.4 m; the capacity constraint set 88 -> 77 nodes) a
    retained context whose Jacobian input blend reads the CLOSED-over grid's constraint set stalls
    the warm solve at `max_newton` with the KSP converging in 2-3 iterations: a KSP that converges
    while Newton crawls is a wrong direction, and that is what a stale blend produces (read as a
    stale preconditioner, it keys a context rebuild per move instead). With the blend live
    (`jacobian.py`, `node_constraint=` passed) the retained context converges: at `65bf282` an arm
    with a retained context read 0 fallbacks where it asserted 1.

    So the constraint set is data: a move rebinds the context, and the pattern, permutation, PETSc
    objects and the three compiled kernels all stand. Three arms:

    * **arm 1 — the production path.** The set moves (asserted, with the symmetric difference), the
      context is not rebuilt (`n_context_builds` unchanged, the context object identical,
      `n_operator_moves` + 1), no fallback fires, and the ledger banks which component moved
      (`structure_moved`), measured rather than inferred from the count.
    * **arm B — the stall's own control**: a fresh context at the moved state from the same seed.
      Newton and KSP must be IDENTICAL to arm 1's (6 / 12 both ways, measured), and u* must agree to
      the solve's own tolerance — the PETSc path differs (a retained KSP/PC against a fresh one), so
      the agreement is 5.5e-09 on 185 m/yr rather than bitwise, and the band is 1e-6 relative.
    * **arm 2 — the fallback stays covered, by the defect it existed for.** The pre-fix blend is
      injected through a proxy over the assembly module, the retained context is shown to carry it
      (its re-entered blocks kernel differs from a fresh trace at an iterate nonzero on the freed
      nodes — the injection landed), and the warm solve then takes exactly one cold fallback and
      recovers to arm 1's answer. A patched key exercises nothing here; a patched blend is the stall
      itself.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.solver.fo import jacobian as _jac
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    _mesh, _cfg, be_rig, _slv = rig
    bank = _banked("p215_grad_arm.npz")
    if not os.path.exists(bank):
        pytest.skip(
            "environment: the grounding-line coverage probe state is not staged "
            "(the banked p215_grad_arm.npz)"
        )
    base = np.load(bank)["base"]
    probe = int(np.load(bank)["probe"][0])
    h1, h2 = base.copy(), base.copy()
    h1[probe], h2[probe] = 10.0, 10.4

    def cset(be: "FOBackend") -> "np.ndarray | None":
        assert be.ctx is not None and be.ctx.grid is not None
        nc = be.ctx.grid.node_constraint
        return None if nc is None else np.flatnonzero(np.asarray(nc) != 0.0)

    def counts(be: "FOBackend") -> tuple[int, int]:
        r = be.solve_log[-1]
        return int(r["newton"]), int(r["ksp"])

    # ---- Arm 1: the set moves, the context is rebound, nothing falls back -----
    be = FOBackend(be_rig.template_dir)
    try:
        be.static = _pin_mali_modes(be.static)
        assert be.cold_fallbacks == 0, "the counter does not start at zero"
        be.solve({"thickness": h1})
        seed, s1, builds1, ctx1 = be.last_seed, cset(be), be.n_context_builds, be.ctx
        assert be.cold_fallbacks == 0, "a clean cold solve took a fallback"
        u_retained = np.asarray(be.solve({"thickness": h2}, seed=seed))
        nk_retained = counts(be)
        s2 = cset(be)
        # Coverage asserted: the fixture must actually move the set.
        assert s1 is not None and s2 is not None, (
            "this bundle carries no capacity constraint set, so the state pair "
            "cannot exercise the key this row gates"
        )
        moved = np.setxor1d(s1, s2).size
        assert moved > 0, (
            f"the constraint set did not move ({s1.size} nodes both sides) — this "
            "state pair no longer exercises the retention question; find one that does"
        )
        assert be.n_context_builds == builds1 and be.ctx is ctx1, (
            f"the context was REBUILT ({builds1} -> {be.n_context_builds}) on a "
            f"constraint-set move of {moved} nodes — a move rebinds"
        )
        assert be.n_operator_moves == 1, be.n_operator_moves
        assert be.cold_fallbacks == 0, (
            f"{be.cold_fallbacks} cold fallback(s) on the retained context — the "
            "retained path is stalling again; the defect is back"
        )
        assert be.n_pattern_builds == 1, be.n_pattern_builds
        ledger = be.solve_log[-1]["structure_moved"]
        assert ledger["constraint_symdiff"] == moved and not ledger["pattern"], ledger
        assert np.isfinite(u_retained).all() and np.abs(u_retained).max() > 1.0
        # ---- Arm B: the stall's control — a fresh context at h2 from the same seed
        assert be.ctx is not None
        be.ctx.close()
        be.ctx = None
        u_fresh = np.asarray(be.solve({"thickness": h2}, seed=seed))
        nk_fresh = counts(be)
        assert be.n_context_builds == builds1 + 1 and be.cold_fallbacks == 0
        assert nk_fresh == nk_retained, (
            f"retained (newton, ksp) {nk_retained} != fresh {nk_fresh} on the same "
            "state and seed — the retained context's PETSc path is not the fresh one's"
        )
        scale = float(np.abs(u_fresh).max())
        d_u = float(np.abs(u_fresh - u_retained).max())
        assert d_u <= 1.0e-6 * scale, (
            f"retained and fresh u* differ by {d_u:.3e} on a scale of {scale:.3e}"
        )
    finally:
        be.close()

    # ---- Arm 2: the pre-fix blend, so the recovery path stays covered ---------
    monkeypatch.setattr(_jac, "assembly", _PreFixAssembly(_jac.assembly))
    be2 = FOBackend(be_rig.template_dir)
    try:
        be2.static = _pin_mali_modes(be2.static)
        be2.solve({"thickness": h1})  # traces the blocks kernel under the pre-fix blend
        seed2 = be2.last_seed
        ctx = be2.ctx
        assert ctx is not None
        # The injection must land: rebind to h2 by the production path (no solve) and show the
        # re-entered kernel reads the CLOSED-over set.
        theta2 = be2.theta({"thickness": h2})
        grid2, ff2, _fg2 = be2.construct(theta2)
        assert be2.ctx is ctx, "the rebind rebuilt the context"
        ctx.install_state(
            ff2, ff2.get("dirichlet_values"), be2.coords_host(grid2), be2.grid_weights(grid2)
        )
        nc_old = np.asarray(ctx.closure_grid.node_constraint)
        nc_new = np.asarray(ctx.nc)
        freed = np.flatnonzero((nc_old > 0.0) & (nc_new == 0.0))
        assert freed.size, "no node freed between the two states — the stale blend cannot bite"
        u_test = np.array(be2.last_u_nodes, copy=True)
        u_test[freed] = 100.0
        args = (jnp.asarray(u_test), ctx.fields, ctx.dv, ctx.coords, ctx.ew, ctx.nc, ctx.geom)
        stale_v, _ = ctx.blocks_jit(*args)
        lg = ctx.local_grid
        fresh = jax.jit(
            lambda uu, fields, dv, xyz, ew, nc, geom: fo_jacobian_blocks(
                uu,
                lg,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                elem_weight=ew,
                node_constraint=nc,
                geometry=geom,
            )
        )
        fresh_v, _ = fresh(*args)
        d_inj = float(np.abs(np.asarray(stale_v) - np.asarray(fresh_v)).max())
        assert d_inj > 0.0, "the pre-fix blend injection did not APPLY (re-entered == fresh)"
        u_recovered = np.asarray(be2.solve({"thickness": h2}, seed=seed2))
        assert be2.cold_fallbacks == 1, (
            f"with the PRE-FIX blend the warm solve took {be2.cold_fallbacks} "
            "fallbacks, expected exactly 1 — the recovery path is no longer "
            "exercised by this row and the production safety net is ungated"
        )
        d_rec = float(np.abs(u_recovered - u_retained).max())
        assert d_rec <= 1.0e-6 * scale, (
            f"fallback recovery and the retained path disagree: max |Δ| {d_rec:.3e}"
        )
    finally:
        be2.close()
    print(
        f"\nconstraint set moved {s1.size} -> {s2.size} nodes "
        f"(sym diff {moved}); retained context {nk_retained} vs fresh {nk_fresh} (newton, ksp), "
        f"u* to {d_u:.2e}; pre-fix blend -> stale blocks {d_inj:.2e}, 1 fallback, "
        f"recovered to {d_rec:.2e}"
    )


# ---------------------------------------------------------------------------
# The jump invariant. **A ramp may not enlarge or invert the discontinuity it exists to
# remove.**
#
# A coherent-step share — how much of a realised change the tangent recovers — is a gradient
# statistic and says nothing about what happens to the forward's jump. Measured here, the shipped
# marine-margin variant inverts the sign on 4 of 6 flipping cells and enlarges the magnitude on 4 of
# 6, ratio median -0.41 over [-4.16, +1.14].
#
# Why one cell misleads. Cell 168 reads -0.19, i.e. "the variant removes 84 % of the jump", and it
# is one of only TWO cells where the magnitude shrinks at all. The six-cell census costs 24 cold
# solves.
#
# The measurement is cheap and universal: 2 solves per arm per cell at delta = 1e-8 either side of
# the threshold. It needs no adjoint, no quadrature and no isolation argument — the two states
# differ in one cell by 2e-8, so everything else is common-mode.
# ---------------------------------------------------------------------------

#: (jump_hard, jump_smooth) per flipping cell, the FULL variant vs pinned hard, the other five cells
#: held at 15 m.
#:
#: **The zero-switching node constraint** (`mesh/fem.py`) moves the `jump_smooth` column: a
#: constraint asking "does a dynamic triangle touch this column" makes a whole column of nodes swap
#: a homogeneous Dirichlet row for a free one exactly where the crossing cell's fraction passes 1/2
#: — 11 entries moving by 1.0, in the middle of the ramp's support. It switches at max incident
#: element weight zero, which is this construction's own stated rule ("the constraint's only job is
#: to keep an exactly singular row from appearing") and is bitwise `1 - node_real` at 0/1 weights.
#:
#:   arm                              ENL  INV   |median ratio|
#:   the shipped variant              4/6  4/6      1.0883
#:   + zero-switching node constraint 3/6  2/6      0.0965   <- shipping, below
#:   + margin membership (selectable) 0/6  2/6      0.0386   <- the acceptance
#:
#: The third row is `margin_membership_smoothing = 'derived'`, which is not the default: it removes
#: the rest of the jump and costs ~9 % of every gradient share (the decomposition is in
#: `core/config.py`'s FO_MODES entry). It is what
#: `test_the_smooth_ramp_removes_the_jump` requests.
#:
#: `jump_hard` is unchanged to every printed digit — the hard arm is bitwise, which is what makes
#: the comparison a measurement of the variant rather than of the fixture.
RAMP_JUMPS = {
    82: (5.889720e00, -2.447948e01),
    168: (2.558121e02, 3.714631e01),
    252: (-1.740680e01, -1.983982e01),
    338: (6.087533e01, -1.868368e01),
    422: (8.058522e01, 8.355334e01),
    508: (3.448834e02, 1.647788e01),
}
_RAMP_HOLD = 15.0


def test_the_smooth_ramp_may_not_enlarge_or_invert_the_jump(rig: dict) -> None:
    """The jump invariant, per flipping cell. Currently a characterization.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import os

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE
    from jaxmali.solver.fo.head import FOBackend

    bank = _banked("mali_transient_trajectory.json")
    if not os.path.exists(bank):
        pytest.skip(
            "environment: MALI's banked trajectory is not staged. Author it IN-CONTAINER: "
            "sudo docker exec -u runner -e JAXMALI_SERVICE_TEMPLATE=<run_model> mali-solver "
            ".../python tools/mali_reference/author_transient_trajectory.py"
        )
    with open(bank) as f:
        H = np.asarray(json.load(f)["thickness"], dtype=np.float64)

    _mesh, _cfg, be_rig, _slv = rig
    root = be_rig.template_dir
    st = be_rig.static
    bed = np.asarray(st.bed_file, dtype=np.float64)

    def dyn(hh: "jax.Array") -> "np.ndarray":
        cm = be_rig.edge_semantics(
            {"thickness": jnp.asarray(hh), "bedTopography": jnp.asarray(bed)}
        )[1]
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    flip = np.flatnonzero(dyn(H[3]) != dyn(H[4]))
    cot = np.random.default_rng(2026).standard_normal(
        np.asarray(be_rig.solve({"thickness": H[3]})).shape
    )

    def J(hard: bool, hh: "np.ndarray") -> float:
        b = FOBackend(root)  # cold per point
        if hard:
            b.static = _pin_mali_modes(b.static)
        else:
            b.static = _select_variant_modes(b.static)
        try:
            return float(np.sum(cot * np.asarray(b.solve({"thickness": hh}))))
        finally:
            b.close()

    rows = {}
    for c in flip.tolist():
        base = H[3].copy()
        base[[int(x) for x in flip if int(x) != c]] = _RAMP_HOLD
        hi, lo = base.copy(), base.copy()
        hi[c], lo[c] = 10.0 + 1e-8, 10.0 - 1e-8
        rows[c] = (J(True, hi) - J(True, lo), J(False, hi) - J(False, lo))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "p217_jump_invariant.npz"),
        cells=np.array(sorted(rows)),
        jump_hard=np.array([rows[c][0] for c in sorted(rows)]),
        jump_smooth=np.array([rows[c][1] for c in sorted(rows)]),
    )
    enlarged = [c for c, (h, s) in rows.items() if abs(s) > abs(h)]
    inverted = [c for c, (h, s) in rows.items() if np.sign(s) != np.sign(h)]
    ratios = np.array([rows[c][1] / rows[c][0] for c in sorted(rows)])
    print(
        f"\nJUMP INVARIANT, {len(rows)} flipping cells, shipping variant vs pinned hard:\n"
        + f"  {'cell':>6} {'jump_hard':>14} {'jump_smooth':>14} {'ratio':>9}\n"
        + "\n".join(
            f"  {c:>6} {rows[c][0]:>14.6e} {rows[c][1]:>14.6e} {rows[c][1] / rows[c][0]:>9.4f}"
            for c in sorted(rows)
        )
        + f"\n  ENLARGED {len(enlarged)}/{len(rows)} {sorted(enlarged)}; "
        f"INVERTED {len(inverted)}/{len(rows)} {sorted(inverted)}; "
        f"ratio median {np.median(ratios):.4f} over [{ratios.min():.4f}, {ratios.max():.4f}]"
    )

    # ---- Coverage: the hard model must actually jump, or there is nothing to test
    assert set(rows) == set(RAMP_JUMPS), f"the flip set moved to {sorted(rows)}"
    for c, (h, s) in rows.items():
        assert abs(h) > 1.0, (
            f"cell {c}: the HARD model's jump is {h:.3e}, too small to be a mask flip — "
            "this probe has stopped measuring the event"
        )
        eh, es = RAMP_JUMPS[int(c)]
        assert h == pytest.approx(eh, rel=5e-3), f"cell {c}: jump_hard {h:.6e} vs banked {eh:.6e}"
        assert s == pytest.approx(es, rel=5e-3), f"cell {c}: jump_smooth {s:.6e} vs banked {es:.6e}"

    # ---- The invariant, asserted as a characterization of the shipping variant --
    # `test_the_smooth_ramp_removes_the_jump` below is the acceptance.
    assert len(enlarged) == 3 and len(inverted) == 2, (
        f"the SHIPPING variant now enlarges {len(enlarged)}/6 and inverts "
        f"{len(inverted)}/6, against the banked 3 and 2 (it was 4 and 4 before the "
        "zero-switching node constraint). If either FELL, a wiring step started "
        "working — move the number and check the acceptance twin, which is no longer "
        "a stub. If either ROSE, one regressed"
    )
    # And the acceptance is a separate row, not a skip: the magnitude clause is met by
    # `margin_membership_smoothing = 'derived'`, which this row does not select because it is not
    # the default (a measured ~9 % gradient-share cost).
    # `test_the_smooth_ramp_removes_the_jump` requests it and asserts 0/6 enlarged.


def test_the_smooth_ramp_removes_the_jump(rig: dict) -> None:
    """The forward acceptance.

    The lateral sideset and the extension softmin move the census by nothing at all; the margin
    membership (`extent.dynamic_margin_fraction`) and the zero-switching node constraint
    (`mesh/fem.py`) are what carry it, both found by a channel walk.

    **It selects the MODEL it measures.** `margin_membership_smoothing` is off by default on a
    measured trade (it costs ~9 % of every gradient share), so this row requests it — the standing
    rule that a gate measuring a variant asks for it rather than inheriting it.

    What passes, and it is half the invariant: **the magnitude clause on every flipping cell**,
    `|jump_variant| <= |jump_hard|`, with no tolerance. That is the clause the census failed 4
    of 6 times.

    What does not: the sign clause, on cells whose residual is a remainder rather than a rescaling.
    It is asserted here as a bounded characterization — the inverted set must be small and its
    residual must stay under 5 % — so that a return to rescaling (the failure the invariant exists
    to catch) fires, while a 1 % over-correction does not masquerade as one.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    import os

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE
    from jaxmali.solver.fo.assembly import apply_fo_modes
    from jaxmali.solver.fo.head import FOBackend

    bank = _banked("mali_transient_trajectory.json")
    if not os.path.exists(bank):
        pytest.skip(
            "environment: MALI's banked trajectory is not staged. Author it IN-CONTAINER: "
            "sudo docker exec -u runner -e JAXMALI_SERVICE_TEMPLATE=<run_model> mali-solver "
            ".../python tools/mali_reference/author_transient_trajectory.py"
        )
    with open(bank) as f:
        H = np.asarray(json.load(f)["thickness"], dtype=np.float64)

    _mesh, _cfg, be_rig, _slv = rig
    root = be_rig.template_dir
    bed = np.asarray(be_rig.static.bed_file, dtype=np.float64)

    def dyn(hh: "jax.Array") -> "np.ndarray":
        cm = be_rig.edge_semantics(
            {"thickness": jnp.asarray(hh), "bedTopography": jnp.asarray(bed)}
        )[1]
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    flip = np.flatnonzero(dyn(H[3]) != dyn(H[4]))
    cot = np.random.default_rng(2026).standard_normal(
        np.asarray(be_rig.solve({"thickness": H[3]})).shape
    )

    def J(hard: bool, hh: "np.ndarray") -> float:
        b = FOBackend(root)  # cold per point
        if hard:
            b.static = _pin_mali_modes(b.static)
        else:
            b.static = apply_fo_modes(
                _select_variant_modes(b.static), {"margin_membership_smoothing": "derived"}
            )
            assert b.static.margin_smoothing, "the acceptance did not select the variant"
        try:
            return float(np.sum(cot * np.asarray(b.solve({"thickness": hh}))))
        finally:
            b.close()

    rows = {}
    for c in flip.tolist():
        base = H[3].copy()
        base[[int(x) for x in flip if int(x) != c]] = _RAMP_HOLD
        hi, lo = base.copy(), base.copy()
        hi[c], lo[c] = 10.0 + 1e-8, 10.0 - 1e-8
        rows[c] = (J(True, hi) - J(True, lo), J(False, hi) - J(False, lo))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    ratios = np.array([rows[c][1] / rows[c][0] for c in sorted(rows)])
    np.savez(
        os.path.join(art, "p217_acceptance_jump.npz"),
        cells=np.array(sorted(rows)),
        jump_hard=np.array([rows[c][0] for c in sorted(rows)]),
        jump_variant=np.array([rows[c][1] for c in sorted(rows)]),
        ratios=ratios,
    )
    enlarged = [c for c, (h, s) in rows.items() if abs(s) > abs(h)]
    inverted = [c for c, (h, s) in rows.items() if np.sign(s) != np.sign(h)]
    print(
        f"\nFORWARD ACCEPTANCE (margin membership REQUESTED), {len(rows)} cells:\n"
        + "\n".join(
            f"  {c:>6} hard {rows[c][0]:>14.6e} variant {rows[c][1]:>14.6e} "
            f"ratio {rows[c][1] / rows[c][0]:>9.4f}"
            for c in sorted(rows)
        )
        + f"\n  ENLARGED {len(enlarged)}/{len(rows)}; INVERTED {len(inverted)}/{len(rows)} "
        f"{sorted(inverted)}; median |ratio| {np.median(np.abs(ratios)):.4f}"
    )

    # Coverage: the hard model must actually jump on every counted cell.
    for c, (h, _s) in rows.items():
        assert abs(h) > 1.0, f"cell {c}: hard jump {h:.3e} is too small to be a mask flip"

    # ---- The magnitude clause — the acceptance, no tolerance ---------------
    assert not enlarged, (
        f"the variant ENLARGES the jump on {enlarged}. This is the clause the "
        "census failed 4 of 6 times and it is what this row accepts"
    )
    # ---- The sign clause — a bounded characterization of what remains -------
    assert (
        len(inverted) <= 2
        and float(np.abs(ratios[[sorted(rows).index(c) for c in inverted]]).max(initial=0.0)) < 0.05
    ), (
        f"the sign clause now fails on {sorted(inverted)} with residuals up to "
        f"{np.abs(ratios).max():.4f} — a residual past 5 % is a RESCALING again, "
        "which is the failure the invariant exists to catch"
    )


def test_the_seed_is_kept_unconditionally_and_the_cold_fallback_is_the_net(rig: dict) -> None:
    """No A-priori SEED rejection: MALI's policy, and the posterior net.

    An a-priori guard (‖F(seed)‖ against ‖F(0)‖, the seed thrown away when it loses) fires only
    where something else destroys the seed: on a 15-year continental run, on **31 of 33** solves
    with an SMB residue destroying it and on **0 of 33** without.

    What it asserts is MALI's own policy, and the policy is what settles it rather than the 39.24 s:
    the source fixes the form. `Interface.cpp:236-238` writes `sol[0] = velocityOnVertices[j]` into
    the STK solution field with no test, and `:244`'s own comment names the array — MALI keeps its
    guess unconditionally. It can afford to: MALI's own warm ‖F(seed)‖ spans 1.06e+04–3.98e+04
    against a cold 2.26e+04, so it is often no better than nothing, NOX damps (25 of its 29
    prognostic solves halve their first step) and it converges 31 of 31 anyway.

    Three claims, each able to fail on its own:

      Arm 1 — the cold comparator is measured once. The first warm solve banks a
        finite ‖F(0)‖; every later one banks NaN. A stale comparator would read as
        a measurement, so an absent number has to look absent.
      Arm 2 — a good SEED is used. u* at its own state must beat the zero iterate,
        and SNES's own starting norm must be the seed's.
      Arm 3 — A SEED worse than nothing is *still* used, and the solve still
        returns converged: robustness comes from the posterior cold fallback,
        not from an a-priori test.

    Coverage asserted, and it is what stops arm 3 passing vacuously: the injected seed must actually
    be worse than nothing, measured against arm 2's banked ‖F(0)‖ at the same state — otherwise "the
    bad seed was used and it converged" is a statement about a seed that was never bad. And the
    seed's use is asserted on SNES's own starting norm rather than on a counter, because there is no
    guard counter to read: a silent downgrade to zeros would put `f0_bad` down at the zero iterate's
    value instead of far above it.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    _mesh, _cfg, be_rig, _slv = rig
    bank = _banked("p215_grad_arm.npz")
    if not os.path.exists(bank):
        pytest.skip(
            "environment: the grounding-line coverage probe state is not staged (see the "
            "constraint-set row above)"
        )
    base = np.load(bank)["base"]
    probe = int(np.load(bank)["probe"][0])
    h1 = base.copy()
    h1[probe] = 10.0

    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(be_rig.template_dir)
    try:
        be.static = _pin_mali_modes(be.static)
        be.solve({"thickness": h1})
        good = be.last_seed
        assert good is not None
        assert not be.seed_norms, "the COLD solve banked a seed entry — it has no seed"
        assert be.cold_fallbacks == 0, "the cold solve fell back, so the rig state is wrong"

        # ---- Arm 2: the best possible seed is used --------------------------
        be.solve({"thickness": h1}, seed=good)
        s_good, z_ref = be.seed_norms[-1]
        assert np.isfinite(z_ref), "ARM 1: the FIRST warm solve must bank a finite ‖F(0)‖"
        assert s_good < z_ref, (
            f"u* at its own state is not below the zero iterate: {s_good} vs {z_ref}"
        )
        f0_good = be.solve_log[-1]["f_norm_start"]

        # ---- Arm 1: the comparator is measured once -------------------------
        be.solve({"thickness": h1}, seed=good)
        _s2, z2 = be.seed_norms[-1]
        assert np.isnan(z2), (
            f"the zero iterate was evaluated a SECOND time ({z2}) — that is the "
            "39.24 s a fix removed, and a per-solve comparator IS the "
            "a-priori guard under another name"
        )

        # ---- Arm 3: a seed worse than nothing is used, and it still converges -
        bad = (np.asarray(good[0]) * -25.0,)
        fb0 = be.cold_fallbacks
        be.solve({"thickness": h1}, seed=bad)
        s_bad, _ = be.seed_norms[-1]
        assert s_bad > z_ref, (
            f"the -25x seed is NOT worse than the zero iterate ({s_bad:.3e} vs "
            f"{z_ref:.3e}) — arm 3 would pass while measuring nothing"
        )
        f0_bad = be.solve_log[-1]["f_norm_start"]
        assert f0_bad > 10.0 * f0_good, (
            f"SNES started at {f0_bad:.3e} with a -25x seed against {f0_good:.3e} "
            "with u* — the bad seed was NOT handed to the solver, so something is "
            "still rejecting it a priori"
        )
        assert be.solve_log[-1]["converged"], (
            "the solve did not converge even after the cold fallback — removing the "
            "a-priori guard has cost robustness, which is exactly what the fallback "
            "exists to prevent"
        )
        print(
            f"\nseed policy (MALI's): kept u* (‖F‖ {s_good:.3e} < ‖F(0)‖ {z_ref:.3e}) "
            f"AND kept the -25x seed (‖F‖ {s_bad:.3e} > {z_ref:.3e}); SNES started at "
            f"{f0_bad:.3e} vs {f0_good:.3e}; cold fallbacks {fb0} -> {be.cold_fallbacks}"
        )
    finally:
        be.close()


def test_the_stashed_residual_is_reused_when_the_constraint_set_MOVED(rig: dict) -> None:
    """**The stash fires when the constraint set moves, not only on a still one.**.

    `adopt` stashes `F(u0)` so SNES's first function evaluation is free (`residual_reused`). When
    the constraint set has moved — a node the capacity padding has just claimed still carries the
    seed's velocity — the stash must be at the raw seed `solve()` starts SNES from, not at the
    projected vector (`apply_dirichlet` blends those nodes to zero): the constraint rows read
    `F = u_raw` there (`assembly.fo_residual`), so a stash at the projected vector misses
    `_form_function`'s `array_equal`, SNES re-evaluates, and the two ledgers disagree by **208x** on
    the same solve (`n_seed` 0.0293 against `f_norm_start` 953.9, measured). On a continental run
    the constraint set moves on every production step, so such a miss is the rule: 104-149 s of
    `guard_adopt` on the banked 15-year runs paid for and never used.

    Why this fixture: two states whose margin differs by six cells, so the padded node set moves
    between them and the seed carries velocity at nodes the target state constrains. That is a
    continental run's geometry at 8 km. The arm is the B <- A direction (ice removed, so the seed is
    nonzero where B pads); A <- B reuses under either stash and is asserted too, so a regression in
    either direction fires.

    Three clauses, and the third is what makes this a gate rather than a counter read:
    1. `residual_reused` == 1 on both warm solves;
    2. `n_seed * sqrt(n_dofs)` == SNES's own `f_norm_start` on both — the two ledgers name one
       quantity;
    3. u* on the moved-constraint solve is bitwise the u* of a solve whose `adopt` stash is
       deliberately discarded — the stash changes what is reused, never what SNES computes. Negative
       control: with the stash keyed on the projected vector again — `ctx._f_at = (projected, r)`
       re-injected after `adopt` — clause 1 reads 0 on the B <- A solve and clause 2 fails by two
       orders; asserted below on the same fixture, so the row is known to be able to fail.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
    """
    _mesh, _cfg, be_rig, _slv = rig
    from jaxmali.solver.fo.assembly import apply_dirichlet
    from jaxmali.solver.fo.head import FOBackend

    h0 = np.asarray(be_rig.static.h_file, dtype=float)
    hB = h0.copy()
    hB[_margin_band(be_rig, h0, 6)] = 0.0
    assert int((hB == 0.0).sum()) - int((h0 == 0.0).sum()) == 6, "the margin band did not move"

    def _ticks(be: "FOBackend") -> dict:
        assert be.ctx is not None
        return {k: (float(v[0]), int(v[1])) for k, v in be.ctx.timings.items()}

    be = FOBackend(be_rig.template_dir)
    try:
        be.static = _pin_mali_modes(be.static)
        be.solve({"thickness": h0})  # cold, at A
        seed_a = be.last_seed
        assert seed_a is not None
        # ---- B <- A: the seed is nonzero at nodes B constrains ---------------
        be.solve({"thickness": hB}, seed=seed_a)
        tk_b = _ticks(be)
        n_seed_b, _ = be.seed_norms[-1]
        f0_b = be.solve_log[-1]["f_norm_start"]
        u_b = np.array(be.last_u_nodes, copy=True)
        # Coverage: the constraint set really moved and the seed really carries velocity there, or
        # this row measures the still case.
        assert be.ctx is not None and be.ctx.grid is not None
        nc_b = np.asarray(be.ctx.grid.node_constraint)
        u0_b = be.seed_to_nodes(np.asarray(seed_a[0]), be.current_linearization()["fg"])
        moved = np.flatnonzero(nc_b != 0.0)
        assert moved.size and float(np.abs(u0_b[moved]).max()) > 0.0, (
            "the seed is zero on every constrained node of B — the fixture cannot "
            "distinguish the projected vector from the raw one"
        )
        # ---- A <- B: the direction that already reused ------------------------
        be.solve({"thickness": h0}, seed=be.last_seed)
        tk_a = _ticks(be)
        n_seed_a, _ = be.seed_norms[-1]
        f0_a = be.solve_log[-1]["f_norm_start"]
        assert be.ctx is not None
        sqrt_n = np.sqrt(be.ctx.n_dofs)

        for label, tk, ns, f0 in (("B<-A", tk_b, n_seed_b, f0_b), ("A<-B", tk_a, n_seed_a, f0_a)):
            assert tk.get("residual_reused", (0.0, 0))[1] == 1, (
                f"{label}: SNES's first evaluation was NOT the stashed one — "
                f"ticks {tk}; adopt's residual was paid for and never used"
            )
            assert abs(ns * sqrt_n - f0) <= 1.0e-9 * max(abs(f0), 1.0), (
                f"{label}: adopt's norm x sqrt(n) = {ns * sqrt_n:.6e} is not SNES's own "
                f"starting norm {f0:.6e} — the two ledgers describe different vectors"
            )

        # ---- clause 3: the reuse changes nothing SNES computes ----------------
        be2 = FOBackend(be_rig.template_dir)
        try:
            be2.static = _pin_mali_modes(be2.static)
            be2.solve({"thickness": h0})
            seed2 = be2.last_seed
            assert seed2 is not None
            assert np.array_equal(np.asarray(seed2[0]), np.asarray(seed_a[0])), (
                "the two cold solves differ — the fixture is not deterministic"
            )
            # discard the stash the moment adopt has made it, so SNES evaluates
            # its first F itself; everything else is identical.
            from jaxmali.solver.fo import solve as _solve_mod

            _orig = _solve_mod.FOSolveContext.adopt

            def _adopt_no_stash(
                self: "FOSolveContext", *a: object, **k: object
            ) -> "tuple[np.ndarray, float]":
                out = _orig(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
                self._f_at = None
                return out

            setattr(_solve_mod.FOSolveContext, "adopt", _adopt_no_stash)
            try:
                be2.solve({"thickness": hB}, seed=seed2)
            finally:
                setattr(_solve_mod.FOSolveContext, "adopt", _orig)
            tk2 = _ticks(be2)
            assert "residual_reused" not in tk2, "the control still reused — it proves nothing"
            assert tk2["residual"][1] == tk_b["residual"][1] + 1, (
                f"the control evaluated {tk2['residual'][1]} residuals against "
                f"{tk_b['residual'][1]} with the stash — the saving is not ONE evaluation"
            )
            assert np.array_equal(np.asarray(be2.last_u_nodes), u_b), (
                "u* differs with and without the stash — the reuse changed what SNES "
                "computed, which the fix must never do"
            )
        finally:
            be2.close()

        # ---- Negative control: the pre-fix stash, re-injected -----------------
        be3 = FOBackend(be_rig.template_dir)
        try:
            be3.static = _pin_mali_modes(be3.static)
            be3.solve({"thickness": h0})
            seed3 = be3.last_seed

            def _adopt_projected(
                self: "FOSolveContext",
                fields: dict,
                u_star: "np.ndarray",
                *,
                dirichlet_values: "np.ndarray | None" = None,
                coords: "np.ndarray | None" = None,
                weights: dict | None = None,
            ) -> tuple:
                u, n = _orig(
                    self,
                    fields,
                    u_star,
                    dirichlet_values=dirichlet_values,
                    coords=coords,
                    weights=weights,
                )
                assert self.grid is not None and self._f_at is not None
                u_proj = np.asarray(
                    apply_dirichlet(
                        jnp.asarray(u_star), self.grid, self.dv, node_constraint=self.nc
                    )
                )
                self._f_at = (u_proj.copy(), self._f_at[1])
                return u, n

            setattr(_solve_mod.FOSolveContext, "adopt", _adopt_projected)
            try:
                be3.solve({"thickness": hB}, seed=seed3)
            finally:
                setattr(_solve_mod.FOSolveContext, "adopt", _orig)
            tk3 = _ticks(be3)
            assert tk3.get("residual_reused", (0.0, 0))[1] == 0, (
                "NEGATIVE CONTROL: the projected-vector stash was REUSED, so the row "
                "cannot fail on the defect it targets"
            )
            assert tk3["residual"][1] == tk_b["residual"][1] + 1
        finally:
            be3.close()
    finally:
        be.close()


def test_the_jacobian_blends_the_input_velocity_with_the_LIVE_constraint_set(
    rig: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The Jacobian's input blend takes the LIVE constraint set, on the production path.

    `jacobian.py` applies the input Dirichlet/capacity blend `u_eff = (1 - w) u` through
    `apply_dirichlet` with `node_constraint=`; without it `node_w` falls back to the CLOSED-over
    grid's weights, while the residual (`assembly.py`) passes the live ones. Identical on every
    fresh context (the closure is the current grid) and wrong the moment a compiled kernel is
    re-entered by a context whose constraint set moved: on a continental run the shared executable
    zeroed u at the nodes the donor had constrained and the new state had freed, J(x₁) became the
    exact Jacobian of a different function on 35 rim elements, and solve 4 crawled to
    DIVERGED_MAX_IT. Every production solve after the first re-enters the kernels — the context
    persists across constraint-set moves — so this is the row that keeps one context per structure
    sound.

    The fixture reproduces that direction. A is the bundle's state; B adds ice on six bare cells
    beside the margin, so nodes constrained in A are free in B and B's live elements read them. The
    context built at A is rebound to B by `construct` (the production path); this row evaluates its
    blocks kernel — whose closure is A's grid — and a fresh trace over B's own grid on B's inputs at
    an iterate that is nonzero on the freed nodes (A's converged velocity is zero there by the
    output convention, which is why the difference only appears after a Newton step on a continental
    run) and asserts the blocks bitwise. Two coverage asserts: nodes freed between A and B exist,
    and a LIVE element of B touches one. Negative control: the pre-fix blend re-created through a
    proxy over the assembly module (a kernel traced over A's grid without the live override) FAILS
    the same comparison, so the row is known to fire.

    Removing cells instead (66 nodes newly constrained, |u_A| up to 118 m/yr) is bitwise under the
    stale blend too: constraining a node kills every element that reads it, so no live block sees
    it.

    Args:
        rig: The module's mesh, configuration, FO backend and solver.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.solver.fo import jacobian as _jac
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    _mesh, _cfg, be_rig, _slv = rig
    h0 = np.asarray(be_rig.static.h_file, dtype=float)
    coc = np.asarray(be_rig.static.adj.cells_on_cell)
    iced = np.flatnonzero(h0 > 0.0)
    # six bare cells with the most iced neighbours, given the mean neighbour thickness
    bare_ring: dict = {}
    for c in iced:
        for x in coc[c]:
            if 0 <= x < h0.size and h0[x] <= 0.0:
                bare_ring.setdefault(int(x), []).append(float(h0[c]))
    added = np.array(sorted(bare_ring, key=lambda c: (-len(bare_ring[c]), c))[:6])
    hB = h0.copy()
    hB[added] = [float(np.mean(bare_ring[int(c)])) for c in added]
    assert (hB[added] > 50.0).all(), hB[added]

    def _blocks_over(grid_closure: "FOGrid") -> "Callable":
        return jax.jit(
            lambda uu, fields, dv, xyz, ew, nc, geom: fo_jacobian_blocks(
                uu,
                grid_closure,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                elem_weight=ew,
                node_constraint=nc,
                geometry=geom,
            )
        )

    be = FOBackend(be_rig.template_dir)
    try:
        be.static = _pin_mali_modes(be.static)
        be.solve({"thickness": h0})  # A: the context traces its kernels here
        u_a = np.array(be.last_u_nodes, copy=True)
        ctx = be.ctx
        assert ctx is not None
        theta_b = be.theta({"thickness": hB})
        grid_b, ff_b, _fg_b = be.construct(theta_b)  # B re-enters them
        assert be.ctx is ctx and be.n_context_builds == 1 and be.n_operator_moves == 1, (
            "B did not re-enter A's kernels through the production path — the row is vacuous"
        )
        ctx.install_state(
            ff_b, ff_b.get("dirichlet_values"), be.coords_host(grid_b), be.grid_weights(grid_b)
        )
        nc_b = np.asarray(ctx.nc)
        nc_a = np.asarray(ctx.closure_grid.node_constraint)
        freed = np.flatnonzero((nc_a > 0.0) & (nc_b == 0.0))
        conn = np.asarray(ctx.local_grid.conn)
        ew_b = np.asarray(ctx.ew)
        touched = np.flatnonzero((ew_b > 0.0) & np.isin(conn, freed).any(axis=1))
        assert freed.size and touched.size, (
            f"{freed.size} nodes freed between A and B, {touched.size} live elements of B "
            "touch one — the fixture does not reach the stale blend"
        )
        # The iterate: nonzero on the freed nodes (A's u* is zero there)
        u_test = u_a.copy()
        u_test[freed] = 100.0
        args = (
            jnp.asarray(u_test),
            ctx.fields,
            ctx.dv,
            ctx.coords,
            ctx.ew,
            ctx.nc,
            ctx.geom,
        )
        reentered_v, reentered_b = ctx.blocks_jit(*args)
        fresh_v, fresh_b = _blocks_over(ctx.local_grid)(*args)
        dv_ = np.abs(np.asarray(reentered_v) - np.asarray(fresh_v))
        n_el = int((dv_.reshape(dv_.shape[0], -1).max(1) > 0.0).sum())
        # The negative control: A's closure traced under the pre-fix blend
        monkeypatch.setattr(_jac, "assembly", _PreFixAssembly(_jac.assembly))
        stale_v, _stale_b = _blocks_over(ctx.closure_grid)(*args)
        monkeypatch.undo()
        d_nc = float(np.abs(np.asarray(stale_v) - np.asarray(fresh_v)).max())
        print(
            f"\nre-entered vs fresh Jacobian blocks on B's grid at a nonzero iterate: max |d| "
            f"{dv_.max():.3e} on {n_el} elements; {freed.size} nodes freed between A and B, "
            f"{touched.size} live elements touch one; pre-fix blend NC max |d| {d_nc:.3e}"
        )
        assert d_nc > 0.0, "the negative control did not fire — the row cannot see a stale blend"
        assert np.array_equal(np.asarray(reentered_v), np.asarray(fresh_v)), (
            f"the re-entered blocks kernel is not the fresh one: max |d| {dv_.max():.3e} "
            f"on {n_el} elements — the input blend is reading the CLOSED-OVER constraint set"
        )
        assert np.array_equal(np.asarray(reentered_b), np.asarray(fresh_b))
    finally:
        be.close()
