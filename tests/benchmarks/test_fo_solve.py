"""The owned FO solve against Albany's banked solves: zero container solves.

The solve is PETSc SNES with the element-block Jacobian and the semicoarsen, line-smoother and
GAMG-on-2D recipe of solve.py's docstring; the banked iterates are the comparison data.

Rows:

1. Convergence like for like: from Albany's own initial iterate (the banked ``sol-000``), SNES must
   converge to the deck's NOX Test 0 criterion (``‖F‖₂/√n ≤ 1e-5``): the same residual, the same
   measure, the same starting point.
2. u* against MALI within the declared tolerance: both solvers root the entry-identical residual to
   the same criterion, so the difference is bounded by the two convergence residuals through the
   local Jacobian, banded from measurement like the staircase gates, with the measured numbers in
   the artifact.
3. Newton count ≤ 3× Albany's same-fixture fill count (banked: the ``jac-*`` counter runs to the
   last fill); KSP iterations recorded and the 200-iteration deck cap asserted un-hit (the
   GAMG-defaults numerics wall fires here first if it fires).
4. The assembly gate holds at the solved point: ``‖F(u*)‖`` in the converged class, so the solve
   cannot pass by converging a different function.

Coverage: the iterate must move (‖u* − u0‖ > 0: echoing the input gates nothing), and convergence is
asserted via PETSc's reason code (the cheap discriminator), never inferred from the norm alone.
"""

import glob
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic
    from jaxmali.solver.fo.solve import FOSolveContext, FOSolveResult

pytestmark = pytest.mark.benchmark
pytest.importorskip("petsc4py")

# (bundle, Albany's banked Newton fill count, declared u* band, rigid-mode projection?): the count
# target is 3x. The u* bands are banded from measurement with stated headroom; grounded fixtures
# agree at solver precision.
#
# The shelf is different physics, not different solver quality: a floating disc pinned at one node
# has a rigid rotation about that pin with zero strain → zero viscous resistance, and no friction
# afloat, so the rotation is an exact null mode of J and two tight roots of the same residual differ
# by metres/yr along it. Its row therefore projects the 3 rigid modes out first.
#
# The family is 3-dimensional, measured (artifact fo_nullfamily_assemblytruth_dome2km.npz), not
# assumed: λ/λmax = 9e-18 (the rotation, exactly null), 6.786e-06 twice (the translations, weakly
# constrained by the one pin), then 9.8e-05, a 14.5× gap, and the spectrum matches Albany's own
# banked Jacobian to 5 digits. The idealized rigid basis used here meets that 3-space at principal
# cosines [1.000000, 0.997275, 0.997275]: the pin deforms the two translation modes by ~7%, which is
# why the band is 1e-6 and not machine precision.
_CASES = (
    ("assemblytruth_dome2km", 7, 1.0e-6, True),
    ("assemblytruth_mismip8km", 13, 1.0e-6, False),
    ("assemblytruth_humboldt3km", 13, 1.0e-4, False),
)


def _load(
    suite_bundle: Callable[[str], str], bundle: str
) -> tuple["FOGrid", dict, np.ndarray, np.ndarray]:
    """A bundle's grid and fields under MALI's configuration, and Albany's first and last iterates.

    Args:
        suite_bundle: The bundle resolver.
        bundle: The bundle.

    Returns:
        The grid, its fields, and Albany's initial and final velocities by node and component.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(bundle)
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])

    def u_of(it: str) -> np.ndarray:
        sol = np.asarray(dm.read_mm_array(os.path.join(root, f"sol-{it}.mm")))
        return np.stack([sol[idx0], sol[idx1]], 1)

    last = sorted(glob.glob(os.path.join(root, "sol-*.mm")))[-1]
    it_last = last.rsplit("-", 1)[1][:-3]
    return grid, fields, u_of("000"), u_of(it_last)


def _rigid_modes_out(grid: "FOGrid", dvec: np.ndarray) -> np.ndarray:
    """The difference with the three rigid modes projected out.

    The modes are the two translations and the rotation about the nodes' centre.

    Args:
        grid: The grid, whose nodes span the modes.
        dvec: The velocity difference, flattened by node and component.

    Returns:
        Its part orthogonal to the modes.
    """
    xy = np.asarray(grid.coords)[:, :2]
    basis = np.zeros((3, dvec.size))
    basis[0, 0::2] = 1.0
    basis[1, 1::2] = 1.0
    basis[2, 0::2] = -(xy[:, 1] - xy[:, 1].mean())
    basis[2, 1::2] = xy[:, 0] - xy[:, 0].mean()
    q, _ = np.linalg.qr(basis.T)
    dvec = dvec - q @ (q.T @ dvec)
    return dvec


@pytest.mark.parametrize("bundle,albany_newton,u_star_rel,project_rigid", _CASES)
def test_fo_solve_matches_albany(
    suite_bundle: Callable[[str], str],
    bundle: str,
    albany_newton: int,
    u_star_rel: float,
    project_rigid: bool,
) -> None:
    """Rows 1-4 on one bundle: convergence, the Dirichlet values held, Newton count, and u*.

    Args:
        suite_bundle: The bundle resolver.
        bundle: The bundle.
        albany_newton: Albany's banked Newton fill count on it.
        u_star_rel: The declared band on u*, relative to the velocity's scale.
        project_rigid: Whether the rigid modes leave the difference first.
    """
    from jaxmali.solver.fo.solve import fo_solve

    grid, fields, u0, u_albany = _load(suite_bundle, bundle)
    dv = fields.get("dirichlet_values")
    result = fo_solve(grid, fields, u0, dirichlet_values=dv)

    dvec = (result.u - u_albany).reshape(-1)
    du_raw = float(np.abs(dvec).max())
    if project_rigid:
        dvec = _rigid_modes_out(grid, dvec)
    du = float(np.abs(dvec).max())
    u_scale = np.abs(u_albany).max()
    n_diri = int(np.asarray(grid.dirichlet_nodes).size)
    # Only the constrained components: MISMIP's deck constrains U1 alone
    # (free-slip walls), so comparing both would report the free component's
    # legitimate velocity as a violation.
    diri_violation = max(
        (
            float(np.abs(result.u[grid.dirichlet_nodes, c] - np.asarray(dv)[:, c]).max())
            for c in grid.dirichlet_comps
        ),
        default=0.0,
    )
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_solve_{bundle}.npz"),
        u_star=result.u,
        u_albany=u_albany,
        du_max=du,
        du_raw=du_raw,
        u_scale=u_scale,
        n_dirichlet=n_diri,
        dirichlet_violation=diri_violation,
        reason=result.reason,
        newton=result.newton_iterations,
        ksp=result.ksp_iterations,
        f_norm_scaled=result.f_norm_scaled,
    )
    print(
        f"\nfo_solve [{bundle}]: reason={result.reason} newton={result.newton_iterations} "
        f"(albany {albany_newton}) ksp={result.ksp_iterations} "
        f"|F|/sqrt(n)={result.f_norm_scaled:.3e} max|du|={du:.3e} "
        f"(raw {du_raw:.3e}) of {u_scale:.1f} m/yr; "
        f"sdbc nodes={n_diri} violation={diri_violation:.3e}"
    )
    assert result.converged, f"SNES diverged: reason {result.reason}"
    assert np.abs(result.u - u0).max() > 0.0, "the iterate never moved — vacuous solve"
    # The strong Dirichlet condition is a constraint, so u* satisfies it exactly, not to a
    # tolerance. The Krylov iterate does not (its constrained rows are decoupled identity rows
    # solved only to rtol); the solve plants the prescribed values on output, and this is what
    # makes that a gate rather than a comment: a violated constraint on the shelf reads as a
    # disagreement with Albany.
    assert n_diri > 0, f"{bundle} has no SDBC node — this row is vacuous here"
    for c in grid.dirichlet_comps:
        assert np.array_equal(result.u[grid.dirichlet_nodes, c], np.asarray(dv)[:, c]), (
            f"u* violates the SDBC on component {c}: max |Δ| = {diri_violation:.3e}"
        )
    assert result.f_norm_scaled <= 1.0e-5, "the deck's own convergence test fails at u*"
    assert result.newton_iterations <= 3 * albany_newton, (
        f"{result.newton_iterations} Newton steps vs Albany's {albany_newton}"
    )
    assert result.ksp_iterations < 200 * max(result.newton_iterations, 1), (
        "the deck's 200-iteration GMRES cap class was hit — the numerics wall"
    )
    assert du / u_scale <= u_star_rel, (
        f"u* disagrees with Albany's banked solution: {du:.3e} vs {u_scale:.1f} m/yr"
    )


@pytest.mark.petsc
def test_the_reported_fnorm_is_snes_own_and_not_a_re_evaluation(
    suite_bundle: Callable[[str], str],
) -> None:
    """``FOSolveResult.f_norm_scaled`` is SNES's own, the same number a fresh residual gives.

    Why the row exists: `solve` reports PETSc's own norm rather than ending with a full element pass
    whose only consumer is this one scalar: `_form_function` writes exactly `res[n2o][rstart:rend]`
    into SNES's function vector ``vec_func``, the line search's last evaluation is at the accepted
    iterate, and `residual` applies the Dirichlet values internally and idempotently, so
    `residual(u_star)` and `residual(x_final)` are the same array.

    That is an argument, and the argument has two places to be wrong that no norm would reveal: the
    line search could leave ``vec_func`` at a rejected trial point, and `apply_dirichlet` on the
    output could move a row the kernel does not re-zero. So the row measures it: the re-evaluation
    is done here, once, in a test, and compared. Coverage is asserted rather than assumed: the
    residual must be non-trivial (a converged-to-zero comparison would pass against anything) and
    the solve must have taken more than one Newton step, because at one step there is no line-search
    history to get wrong.

    Args:
        suite_bundle: The bundle resolver.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    bundle = "assemblytruth_mismip8km"
    grid, fields, u0, _u_albany = _load(suite_bundle, bundle)
    dv = fields.get("dirichlet_values")
    # The context is held rather than using `fo_solve`, which closes it — the
    # re-evaluation has to happen on the same context, at the same installed
    # state, or it is not the comparison this row claims to make.
    ctx = FOSolveContext(grid)
    try:
        result = ctx.solve(fields, u0, dirichlet_values=dv)
        recomputed = ctx.f_norm_scaled(ctx.residual(result.u))
    finally:
        ctx.close()
    reported = float(result.f_norm_scaled)
    rel = abs(reported - recomputed) / max(recomputed, 1e-300)
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_fnorm_from_snes_{bundle}.npz"),
        reported=reported,
        recomputed=recomputed,
        rel=rel,
        newton=result.newton_iterations,
        reason=result.reason,
    )
    print(
        f"\nfnorm from SNES [{bundle}]: reported {reported:.12e}  "
        f"recomputed {recomputed:.12e}  rel {rel:.3e}  newton {result.newton_iterations}"
    )
    assert result.newton_iterations > 1, (
        "vacuous: a one-Newton solve has no line-search history, so this row "
        "cannot fail on the defect it targets"
    )
    assert recomputed > 0.0, "vacuous: an exactly-zero residual matches anything"
    assert rel <= 1.0e-14, (
        f"the reported ‖F‖ is not SNES's own: reported {reported:.12e} against a "
        f"re-evaluation of {recomputed:.12e} ({rel:.3e} relative)"
    )


def _warm_resolve(
    ctx: "FOSolveContext", st: "FOStatic", r0: "FOSolveResult"
) -> tuple["FOSolveResult", float]:
    """The timed re-solve on the warm context, the thickness moved by H×1.002.

    Args:
        ctx: The warm context.
        st: The bundle's statics.
        r0: The converged solve, whose velocity starts the re-solve.

    Returns:
        The re-solve, and its wall clock in seconds.
    """
    import time as _time

    from jaxmali.solver.fo.assembly import fo_grid_at_state

    g2, fields2, _ = cast("tuple", fo_grid_at_state(st, thickness=st.h_file * 1.002))
    f2 = {k: v for k, v in fields2.items() if k != "dirichlet_values"}
    t0 = _time.perf_counter()
    r2 = ctx.solve(
        f2,
        r0.u,
        dirichlet_values=fields2.get("dirichlet_values"),
        coords=np.asarray(g2.coords),
    )
    wall = _time.perf_counter() - t0
    return r2, wall


@pytest.mark.petsc
@pytest.mark.timing
def test_forward_wall_clock_vs_mali(
    suite_bundle: Callable[[str], str], same_host_kind: Callable[..., None]
) -> None:
    """The performance row: forward wall clock ≤ MALI's, same fixture, warm against warm, np=1.

    The same convergence class. The MALI side is the banked attribution
    (``p10_adjoint_attribution.json``, measured on this instance class): ``fwd_s1``, MALI's warm
    backend re-solving after the state moved (H×1.002), 3 Newton, 1.825 s. Ours reproduces those
    conditions: a warm ``FOSolveContext`` (compiled callables + Mat/KSP retained), the state moved
    by the same H×1.002, warm-started from the previous solution.

    The scope: this row's Newton count is a property of the H×1.002 perturbation, not of a real
    step, so its wall ratio is not a per-step statement; cite the per-Newton number alongside it.
    The per-step comparison, at equal Newton count against MALI's own banked transient, is
    ``tests/petsc/test_fo_transient.py``'s.

    Marked ``timing`` because a wall read in a parallel pass is not a measurement, whether or not
    the assert holds there; and ``petsc``, because the row runs in-process FO solves.

    Args:
        suite_bundle: The bundle resolver.
        same_host_kind: The check that skips the row on another kind of host.
    """
    same_host_kind()
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.solve import FOSolveContext

    _MALI_FWD_S1_WALL = 1.825  # p10_adjoint_attribution.json, same mesh, warm

    root = suite_bundle("assemblytruth_mismip8km")
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    grid, fields, _ = cast("tuple", fo_grid_at_state(st))
    dv = fields.get("dirichlet_values")
    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    ctx = FOSolveContext(grid)
    try:
        r0 = ctx.solve(f0, None, dirichlet_values=dv)  # compile + converge
        assert r0.converged
        r2, wall = _warm_resolve(ctx, st, r0)
    finally:
        ctx.close()
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_perf_forward_row.npz"),
        wall=wall,
        mali_wall=_MALI_FWD_S1_WALL,
        newton=r2.newton_iterations,
        timings_keys=np.array(sorted(r2.timings)),
        timings_vals=np.array([r2.timings[k][0] for k in sorted(r2.timings)]),
    )
    print(
        f"\nforward wall-clock row: ours {wall:.2f}s ({r2.newton_iterations} Newton) "
        f"vs MALI warm {_MALI_FWD_S1_WALL:.2f}s (3 Newton)"
    )
    assert r2.converged
    assert r2.newton_iterations >= 1, "the moved state must actually re-solve"
    assert wall <= _MALI_FWD_S1_WALL, (
        f"forward {wall:.2f}s exceeds MALI's warm {_MALI_FWD_S1_WALL}s"
    )


@pytest.mark.petsc  # runs in-process FO solves
# `petsc` marks the solve mechanism, orthogonal to `benchmark` which marks data availability, so a
# row can carry both. Marked at test granularity, not module: this file's other gates cost nothing
# and must stay in the default tier; a gate that no longer runs cannot fail.
def test_option_prefix_isolation(suite_bundle: Callable[[str], str]) -> None:
    """Two live contexts in one process each keep their own preconditioner.

    The PETSc options database is process-global, so 'remember to prefix' is a preference until this
    gate: two live contexts with deliberately conflicting numerics in one process, solves
    interleaved, each must keep its own preconditioner (LU's signature: ksp == newton count;
    ILU-GMRES's: ksp several times newton). Anything writing the bare database (or sharing a prefix)
    collapses the two and fails here: the negative-control shape, breaking the shared assumption
    deliberately. Persistent contexts make a leak persistent, and a session that runs two backends
    is the configuration that bites.

    Args:
        suite_bundle: The bundle resolver.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.jacobian import build_fo_jacobian
    from jaxmali.solver.fo.solve import FOSolveContext

    root = suite_bundle("assemblytruth_mismip8km")
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    dv = fields.get("dirichlet_values")
    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    jac = build_fo_jacobian(grid)
    ctx_lu = FOSolveContext(grid, jac=jac, pc_recipe="direct")
    ctx_mg = FOSolveContext(grid, jac=jac)  # the default semicoarsen-mg
    try:
        assert ctx_lu.snes.getOptionsPrefix() != ctx_mg.snes.getOptionsPrefix()
        r_mg_1 = ctx_mg.solve(f0, None, dirichlet_values=dv)
        r_lu = ctx_lu.solve(f0, None, dirichlet_values=dv)
        r_mg_2 = ctx_mg.solve(f0, None, dirichlet_values=dv)  # after the lu ctx ran
        for r in (r_mg_1, r_lu, r_mg_2):
            assert r.converged
        # Signatures: GMRES with an exact (LU) preconditioner needs ~1-2
        # iterations per solve; the multigrid recipe runs ~3/Newton here.
        assert r_lu.ksp_iterations <= 2 * r_lu.newton_iterations, (
            f"the 'direct' context did not run LU: {r_lu.ksp_iterations} ksp for "
            f"{r_lu.newton_iterations} newton"
        )
        assert r_mg_1.ksp_iterations > r_lu.ksp_iterations, (
            "the mg context shows the LU signature — options leaked in"
        )
        # The leak detector proper: the mg context must be unchanged by the
        # other context having run in between.
        assert r_mg_2.ksp_iterations == r_mg_1.ksp_iterations, (
            "the mg context changed behaviour after the lu context ran — leakage"
        )
    finally:
        ctx_lu.close()
        ctx_mg.close()
