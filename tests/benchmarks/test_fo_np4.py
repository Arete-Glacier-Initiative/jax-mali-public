"""np=1 vs np=4 forward on the owned solver: the same solve, distributed rows.

Bitwise is impossible here by mechanism, so the gate carries the derived bound with the reason
stated: np=1 and np=4 run different Krylov trajectories (the coarse GAMG hierarchy is built from a
rank-dependent aggregation), so the iterates differ; but both Newton the same residual to the same
‖F‖₂/√n ≤ 1e-5, so u* differs only by the two stopping residuals through the local Jacobian: the
same argument as the ours-vs-Albany rows, and the same measured-band treatment, banded at 1e-6 rel.

Coverage (asserted, not reported): the decomposition genuinely splits (owned rows > 0 on every
rank), every rank communicates (off-diagonal nnz > 0 on every rank: one rank holding everything
proves nothing), and the column-partitioning precondition holds: every vertical line wholly owned by
one rank, which is what makes the line smoother rank-independent rather than a block method wearing
its name. That row carries its own negative control: PETSc's default row split would straddle
columns on this fixture, so the modulo assert cannot pass vacuously. The np=4 side runs as a
separate process set under the pinned mpiexec (the external element: the comparison arrives from
outside the in-process code path).

KSP scalability: the line smoother's counts are flat in rank count once the partition precondition
holds, so the ≤ 4× bound here is headroom, not an expected degradation: a PC that silently stops
working in parallel fails here rather than at scale.

The assembly is partitioned: each rank evaluates the elements it owns and the ghosts its columns
touch. The worker records how many elements each rank actually assembled, measured from the Jacobian
block array rather than inferred from the grid, and the row asserts the owned elements are a
partition of unity (below).
"""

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

pytestmark = pytest.mark.benchmark
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _mpiexec() -> str:
    path = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(path):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    return path


@pytest.mark.petsc  # runs in-process FO solves
# `petsc` marks the solve mechanism, orthogonal to `benchmark` which marks data availability, so a
# row can carry both. Marked at test granularity, not module: this file's other gates cost nothing
# and must stay in the default tier; a gate that no longer runs cannot fail.
def test_np1_vs_np4_forward(suite_bundle: Callable[[str], str], tmp_path: Path) -> None:
    """Check np=4's forward, adjoint and tangent are np=1's within the derived bound.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.
    """
    d4, root = _run_np4(suite_bundle, tmp_path)

    np1 = _np1_solve_from_albanys_solution(d4, root)
    # The negative control for the column-partition row: PETSc's own default
    # row split (n/size, remainder to the low ranks) on this operator — how
    # many ranks it would have starting mid-column.
    default_straddle, line = _default_split_straddles(d4)
    _bank_the_forward_comparison(d4, default_straddle, np1)
    # ---- both linear directions at u*, the gradient's rank-sensitive half ---
    # The dJ/dtheta sweep after them is pure JAX and replicated, so it is
    # identical on every rank by construction; what the rank count can move is
    # the transpose and tangent solves, and they run on the partitioned Mat.
    r = _adjoint_and_tangent_misfits(d4, np1)

    print(
        f"\nnp1 vs np4: max|du| {np1.du:.3e} of {np1.scale:.1f} (rel {np1.du / np1.scale:.3e}); "
        f"adjoint lam rel {r.d_lam:.3e}, tangent rel {r.d_tan:.3e}; "
        f"ksp {np1.r1.ksp_iterations} -> {int(d4['ksp'])}; "
        f"rows {d4['rows_per_rank']}, offdiag {d4['offdiag_per_rank']}; "
        f"line {line} dofs, rstart {d4['rstart_per_rank']}, "
        f"default split would straddle {default_straddle} of 4 ranks; "
        f"assembly PARTITIONED owned {np.asarray(d4['owned_elems_per_rank']).astype(int)} "
        f"+ ghost {np.asarray(d4['ghost_elems_per_rank']).astype(int)} of "
        f"{int(d4['n_elems_grid'])} elements; RSS "
        f"{np.round(d4['rss_mb_per_rank'], 1)} MB/rank"
    )
    assert bool(d4["converged"]), f"np=4 diverged: reason {int(d4['reason'])}"
    assert np1.r1.converged
    # Coverage: the split is real and every rank communicates.
    assert int(d4["size"]) == 4
    assert (d4["rows_per_rank"] > 0).all(), "a rank owns no rows — fake decomposition"
    assert (d4["offdiag_per_rank"] > 0).all(), "a rank never communicates"
    # The precondition: every vertical line wholly owned by one rank. Its own coverage first — the
    # check must be capable of failing on this fixture: a line is more than one dof, and PETSc's
    # default split (the layout we override) would in fact straddle. Without that control the modulo
    # assert below could pass vacuously.
    assert line >= 4, f"line = {line} dofs — the partition assert is vacuous"
    assert default_straddle > 0, (
        "PETSc's default row split already respects column boundaries on this "
        "fixture — the precondition is untested here, pick another"
    )
    # ---- the partition of unity --------------------------------------------
    # The element partition's claim, stronger than a replicated assembly's:
    #
    #   Owned elements are a partition of unity — every element owned exactly
    #   once, per-rank counts summing to the mesh exactly (not >=, not ~).
    #   Ghost elements are the cover minus the partition: elements a rank also
    #   evaluates because they touch a column it owns. That redundancy is what
    #   buys a bitwise reduction with no exchange (`assembly.subset_elements`
    #   carries the argument), so it is asserted present and bounded, never
    #   assumed away — a zero ghost count would mean the interface vanished and
    #   the bitwise claim was never exercised.
    _assert_each_rank_assembles_its_owned_elements(d4, line)
    # ---- the end-to-end bound, and both of its causes are named -----------
    # It is a bound and not an identity, and the two reasons are separately evidenced rather than
    # lumped:
    #
    # 1. The element kernel's output depends on its vmap batch shape. XLA picks its tiling from the
    #    array shape, so the same element with identical inputs returns a value differing at ~1 ulp
    #    when the batch is a different length (2.79e-15 / 4.41e-15 at the kernel output), and a
    #    rank's batch is ~n/4, not n. This is why np=1-vs-np=4 bitwise is not available from a
    #    partitioned assembly alone, and it is a compiler property, not our arithmetic.
    # 2. Both arms are iterative solves with a stopping rule. u* stops at the deck's NormF test; lam
    #    and the tangent stop at `adjoint_rtol` on the true residual (both arms measured ~2.1e-10).
    #    Two independent solutions of the same system differ by that tolerance times the
    #    conditioning — measured ~5x here — whatever the assembly does.
    #
    # The partitioning itself is exact, and it is asserted separately and without MPI by
    # `test_partitioned_assembly_is_bitwise_given_identical_kernel_outputs` below: that row feeds
    # the same kernel outputs to both paths and reads 0.000e+00. Keeping the two apart is what makes
    # this bound interpretable.
    #
    # The band is solver precision, 1e-6, unchanged from the pre-partition row.
    assert np1.du / np1.scale <= 1.0e-6
    assert r.d_lam <= 1.0e-6, (
        f"adjoint lam differs by {r.d_lam:.3e} of scale between np=1 and np=4. Both "
        f"solves converged on the TRUE transpose residual ({r.lam_rel1:.3e} vs "
        f"{float(d4['lam_rel']):.3e}), so a difference this large is the OPERATOR "
        "differing, not the stopping rule"
    )
    assert r.d_tan <= 1.0e-6, (
        f"tangent-linear du differs by {r.d_tan:.3e} of scale between np=1 and np=4 "
        f"(true residuals {r.tan_rel1:.3e} vs {float(d4['tan_rel']):.3e})"
    )
    assert float(d4["lam_rel"]) <= 1.0e-8 and float(d4["tan_rel"]) <= 1.0e-8, (
        f"the np=4 linear solves did not converge on their true residual: "
        f"adjoint {float(d4['lam_rel']):.3e}, tangent {float(d4['tan_rel']):.3e}"
    )
    # PC scalability: the line smoother's counts are rank-independent by construction once the
    # precondition above holds (flat at np=1/4/8), so this is no longer a degradation bound.
    assert int(d4["ksp"]) <= 4 * np1.r1.ksp_iterations, (
        f"KSP grew {int(d4['ksp'])} vs np=1's {np1.r1.ksp_iterations} — the PC stopped scaling"
    )


def _assert_each_rank_assembles_its_owned_elements(d4: dict, line: int) -> None:
    """Assert each rank assembles its owned elements and a ghost layer, rows on column lines.

    Args:
        d4: The np=4 worker's outputs.
        line: The column line's dof count.
    """
    owned = np.asarray(d4["owned_elems_per_rank"]).astype(np.int64)
    ghost = np.asarray(d4["ghost_elems_per_rank"]).astype(np.int64)
    elems = np.asarray(d4["elems_assembled_per_rank"]).astype(np.int64)
    n_elems = int(d4["n_elems_grid"])
    assert n_elems > 0 and (elems > 0).all(), "no rank recorded an assembly"
    assert int(owned.sum()) == n_elems, (
        f"owned element counts {owned.tolist()} sum to {owned.sum()}, not the mesh's "
        f"{n_elems}. Ownership must be a PARTITION — an element owned twice is "
        "double-counted work and an element owned by nobody is missing physics"
    )
    assert (owned > 0).all(), f"a rank owns no elements: {owned.tolist()}"
    assert np.array_equal(elems, owned + ghost), (
        f"assembled {elems.tolist()} != owned {owned.tolist()} + ghost {ghost.tolist()}"
    )
    assert ghost.sum() > 0, (
        "the ghost set is EMPTY, so no rank ever evaluates a boundary element it "
        "does not own — then the bitwise-without-exchange construction is untested "
        "on this fixture and the interface has vanished; pick another"
    )
    assert int(elems.sum()) < 2 * n_elems, (
        f"total element evaluations {elems.sum()} against a {n_elems}-element mesh — "
        "the ghost overhead has grown past 100%, which is worse than the replicated "
        "assembly this replaced for anything but the smallest rank counts"
    )
    # RSS is recorded per rank (the milestone's memory half); the ceiling that
    # matters is the box's, which the petsc tier's run measures.
    assert (np.asarray(d4["rss_mb_per_rank"]) > 0).all(), "no rank recorded its RSS"

    assert (d4["rstart_per_rank"] % line == 0).all(), (
        f"a rank starts mid-column: rstart {d4['rstart_per_rank']} vs line {line}"
    )
    assert (d4["rows_per_rank"] % line == 0).all(), (
        f"a rank owns a partial column: rows {d4['rows_per_rank']} vs line {line}"
    )


def _adjoint_and_tangent_misfits(d4: dict, np1: types.SimpleNamespace) -> types.SimpleNamespace:
    """Our np=1 adjoint and tangent at u* against the np=4 worker's.

    Args:
        d4: The np=4 worker's outputs.
        np1: Our np=1 solve, its inputs and its misfit.

    Returns:
        ``d_lam``, ``d_tan``, ``lam_rel1``, ``tan_rel1``, by name.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    seed = np.random.default_rng(20260822).standard_normal(np1.r1.u.shape)
    ctx = FOSolveContext(np1.grid)
    res1 = ctx.solve(np1.f0, np1.u0, dirichlet_values=np1.dv)
    lam1, lam_rel1, _lr = ctx.adjoint_solve(seed, res1.u)
    tan1, tan_rel1, _tr = ctx.tangent_solve(seed, res1.u)
    ctx.close()
    d_lam = float(np.abs(lam1 - d4["lam"]).max()) / float(np.abs(lam1).max())
    d_tan = float(np.abs(tan1 - d4["tangent"]).max()) / float(np.abs(tan1).max())
    return types.SimpleNamespace(d_lam=d_lam, d_tan=d_tan, lam_rel1=lam_rel1, tan_rel1=tan_rel1)


def _bank_the_forward_comparison(
    d4: dict, default_straddle: int, np1: types.SimpleNamespace
) -> None:
    """Bank the np=1 and np=4 forward comparison in the run's artifacts.

    Args:
        d4: The np=4 worker's outputs.
        default_straddle: How many ranks the default split starts mid-column.
        np1: Our np=1 solve, its inputs and its misfit.
    """
    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_np4_forward.npz"),
        du_max=np1.du,
        scale=np1.scale,
        np1_newton=np1.r1.newton_iterations,
        np1_ksp=np1.r1.ksp_iterations,
        np4_newton=int(d4["newton"]),
        np4_ksp=int(d4["ksp"]),
        rows_per_rank=d4["rows_per_rank"],
        offdiag_per_rank=d4["offdiag_per_rank"],
        rstart_per_rank=d4["rstart_per_rank"],
        line_dofs=d4["line_dofs"],
        default_split_straddles=default_straddle,
    )


def _default_split_straddles(d4: dict) -> tuple:
    """The column line and how many ranks PETSc's default row split starts mid-column.

    Args:
        d4: The np=4 worker's outputs.

    Returns:
        ``(default_straddle, line)``.
    """
    line, n_dofs, size = int(d4["line_dofs"]), int(d4["n_dofs"]), int(d4["size"])
    base, rem = divmod(n_dofs, size)
    default_rstart = np.cumsum([0] + [base + (1 if r < rem else 0) for r in range(size - 1)])
    default_straddle = int((default_rstart % line != 0).sum())
    return default_straddle, line


def _np1_solve_from_albanys_solution(d4: dict, root: str) -> types.SimpleNamespace:
    """Our np=1 solve from Albany's banked solution, and its misfit to the np=4 one.

    Args:
        d4: The np=4 worker's outputs.
        root: The bundle's directory.

    Returns:
        ``du``, ``dv``, ``f0``, ``grid``, ``r1``, ``scale``, ``u0``, by name.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.solve import fo_solve
    from jaxmali.solver.mali import dofmap as dm

    grid, fields = fo_grid_from_bank(root)
    dv = fields.get("dirichlet_values")
    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
    sol0 = np.asarray(dm.read_mm_array(os.path.join(root, "sol-000.mm")))
    u0 = np.stack([sol0[idx0], sol0[idx1]], 1)
    r1 = fo_solve(grid, f0, u0, dirichlet_values=dv)

    du = float(np.abs(r1.u - d4["u_star"]).max())
    scale = float(np.abs(r1.u).max())
    return types.SimpleNamespace(du=du, dv=dv, f0=f0, grid=grid, r1=r1, scale=scale, u0=u0)


def _run_np4(suite_bundle: Callable[[str], str], tmp_path: Path) -> tuple:
    """Run the np=4 worker on the bundle and load its outputs.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``(d4, root)``.
    """
    root = suite_bundle("assemblytruth_mismip8km")
    out = tmp_path / "np4.npz"
    cmd = [
        _mpiexec(),
        "-n",
        "4",
        sys.executable,
        os.path.join(_REPO, "tests", "harness", "fo_np4_worker.py"),
        root,
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"np=4 worker failed:\n{proc.stderr[-2000:]}"
    d4 = np.load(out)
    return d4, root


# ---------------------------------------------------------------------------
# the exact arm. The np=1-vs-np=4 row above is a bound, for two reasons it names. This row removes
# both and asks the only question that is about our code: given identical element-kernel outputs,
# does a rank's restricted assembly reproduce the serial one bitwise on the rows it owns?
#
# It needs no MPI and no solve (the partition is a pure function of (conn, node_column, cols_per)
# and the assembly is a pure function of the element outputs), so it runs in a few seconds, and it
# is the row that would catch a wrong `subset_elements`, a mis-restricted `pos_basal`, or a
# reduction that reassociates.
#
# The two reductions are both order-faithful, and that is what makes 0.0 reachable rather than
# merely hoped for, measured on synthetic per-element data so the property is separated from the
# physics:
#
# * `np.add.at` accumulates in index order (documented, unbuffered);
# * `jax.ops.segment_sum` reads 0.000e+00 between the full scatter and every rank's restricted one
#   on identical inputs.
#
# Restricting the element set to an ascending subset therefore hands each owned row exactly the
# serial terms in exactly the serial order.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", ("assemblytruth_mismip8km", "assemblytruth_dome2km"))
@pytest.mark.parametrize("size", (2, 4))
def test_partitioned_assembly_is_bitwise_given_identical_kernel_outputs(
    suite_bundle: Callable[[str], str], size: int, bundle: str
) -> None:
    # Two fixtures, and the pair is the coverage: mismip 8 km's interface crosses
    # the grounding line (the halo's hard case — a boundary wedge whose three
    # columns straddle grounded and floating ice), while dome 2 km is all-grounded
    # and 6 levels rather than 11, so the column-major stride and the ghost set are
    # exercised at a different aspect ratio. A row on one alone could not tell a
    # stride bug from a physics-of-the-interface bug.
    """Check a rank's restricted assembly is bitwise the serial one on what it owns.

    Given identical kernel outputs, the restricted CSR and scatter equal the serial ones on owned
    rows and nodes; re-evaluating the kernels on the local elements moves the residual within the
    batch-shape band.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        size: The rank count.
        bundle: The bundle's name.
    """
    fo = _the_operator_and_its_columns(bundle, size, suite_bundle)
    full = _the_full_operator_at_a_random_state(fo)

    # the PETSc-side permuted frame, exactly as FOSolveContext builds it
    perm = _the_column_major_row_order(fo, full)

    # Synthetic per-element contributions for the reduction arm — the order
    # question is arithmetic, and this removes the element kernel from it.
    scat = _the_full_synthetic_scatter(fo, full)

    worst_j = worst_r = worst_phys = 0.0
    acc = _the_cover_and_ownership_books(fo)
    for r in range(size):
        loc = _the_ranks_local_operator(acc, fo, full, r)
        own_nodes, worst_j = _the_ranks_jacobian_misfit(full, loc, perm, r, worst_j)
        # The residual's reduction, on synthetic per-element data. `fo_residual` on
        # the local grid would re-evaluate the kernels at a different vmap batch
        # length and reintroduce the very effect this row exists to exclude
        # (measured: 2.274e-13 of a 5.132e+03 scale, which is the bounded arm's
        # business). Feeding the same synthetic contributions through the same
        # `subset_elements` output isolates the scatter and the element order,
        # which is what the construction claims.
        worst_r = _the_ranks_scatter_misfit(loc, own_nodes, scat, worst_r)
        worst_phys = _the_ranks_residual_misfit(fo, full, loc, own_nodes, worst_phys)
        acc.per_rank.append((int(loc.keep.size), int((fo.owner == r).sum())))

    art_dir = _the_artifacts_dir()
    np.savez(
        os.path.join(art_dir, f"fo_partition_exact_{bundle}_np{size}.npz"),
        worst_csr=worst_j,
        worst_residual=worst_r,
        worst_physical_residual=worst_phys,
        csr_scale=float(np.abs(full.data_full).max()),
        res_scale=float(np.abs(full.res_full).max()),
        scat_scale=float(np.abs(scat.scat_full).max()),
        incident=np.array([p[0] for p in acc.per_rank]),
        owned=np.array([p[1] for p in acc.per_rank]),
        cover_total=int(acc.cover.sum()),
        n_elems=int(acc.cover.size),
    )
    print(
        f"\nEXACT np={size} [{bundle}]: CSR own-rows {worst_j:.3e}, scatter own-nodes "
        f"{worst_r:.3e} (scales {np.abs(full.data_full).max():.3e} / "
        f"{np.abs(scat.scat_full).max():.3e}); PHYSICAL residual (batch-shape bound) "
        f"{worst_phys:.3e} of {np.abs(full.res_full).max():.3e} = "
        f"{worst_phys / np.abs(full.res_full).max():.2e}; incident {[p[0] for p in acc.per_rank]}, "
        f"owned {[p[1] for p in acc.per_rank]}, total evals {acc.cover.sum()} of "
        f"{acc.cover.size} -> ghost {acc.cover.sum() - acc.cover.size} "
        f"({100 * (acc.cover.sum() - acc.cover.size) / acc.cover.size:.2f}%)"
    )

    # Coverage first: a partition that gave every rank everything would pass the
    # identity trivially, and one that gave a rank nothing would too.
    assert (acc.cover >= 1).all(), "an element is evaluated by NO rank — missing physics"
    assert int(acc.cover.sum()) > int(acc.cover.size), (
        "no element is evaluated twice, so there is no interface on this fixture "
        "and the identity below is not testing the boundary case it exists for"
    )
    assert all(p[0] < int(acc.cover.size) for p in acc.per_rank), (
        f"a rank's incident set is the WHOLE mesh ({[p[0] for p in acc.per_rank]}) — that "
        "is the replicated assembly, and the identity would hold trivially"
    )
    assert sum(p[1] for p in acc.per_rank) == int(acc.cover.size), "ownership is not a partition"

    # The identity. Not a tolerance: both reductions are order-faithful and the
    # restricted element set is ascending, so an owned row receives exactly the
    # serial terms in exactly the serial order.
    assert worst_j == 0.0, (
        f"[{bundle}] np={size}: a rank's restricted CSR assembly differs from the serial one by "
        f"{worst_j:.3e} on rows it OWNS. Given identical element outputs this is a "
        "construction bug — a mis-restricted `pos_basal`, a non-ascending element "
        "list, or a reduction that reassociates"
    )
    assert worst_r == 0.0, (
        f"[{bundle}] np={size}: a rank's restricted SCATTER differs from the serial one by "
        f"{worst_r:.3e} on nodes in columns it OWNS, on identical per-element input. "
        "`subset_elements` produced the wrong conn, or the element order moved"
    )
    # And the physical residual, bounded with its cause: the 1e-13-of-scale class of the kernel's
    # batch-shape effect, because the local grid's vmap batch is ~n/size, not n, and XLA tiles from
    # the array shape.
    _assert_the_physical_residual_is_in_its_band(bundle, full, size, worst_phys)


def _assert_the_physical_residual_is_in_its_band(
    bundle: str, full: types.SimpleNamespace, size: int, worst_phys: float
) -> None:
    """Assert re-evaluating on a rank's elements moves the residual within its batch-shape band.

    Args:
        bundle: The bundle's name.
        full: The serial operator at the random state.
        size: The rank count.
        worst_phys: The worst residual misfit so far.
    """
    _res_scale = float(np.abs(full.res_full).max())
    assert worst_phys <= 1.0e-13 * _res_scale, (
        f"[{bundle}] np={size}: re-evaluating the kernels on the local element set moved the "
        f"residual by {worst_phys / _res_scale:.3e} of scale, above the machine-precision band. "
        "The known cause is XLA's batch-size-dependent vectorisation (~1 ulp, the "
        "culled-assembly row's arm 2); anything larger is the PARTITION dropping or duplicating "
        "physics, which the exact arm above would not see"
    )


def _the_artifacts_dir() -> str:
    """The run's artifacts directory, made.

    Returns:
        ``art_dir``.
    """
    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    return art_dir


def _the_ranks_residual_misfit(
    fo: types.SimpleNamespace,
    full: types.SimpleNamespace,
    loc: types.SimpleNamespace,
    own_nodes: np.ndarray,
    worst_phys: float,
) -> float:
    """Fold the rank's re-evaluated residual misfit on its owned nodes into the worst.

    Args:
        fo: The bundle's grid, fields, columns and ownership.
        full: The serial operator at the random state.
        loc: The rank's local operator.
        own_nodes: The rank's owned nodes.
        worst_phys: The worst residual misfit so far.

    Returns:
        ``worst_phys``.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_residual

    worst_phys = max(
        worst_phys,
        float(
            np.abs(
                full.res_full[own_nodes]
                - np.asarray(
                    fo_residual(jnp.asarray(full.u), loc.lgrid, loc.lf, dirichlet_values=fo.dv)
                )[own_nodes]
            ).max()
        ),
    )
    return worst_phys


def _the_ranks_scatter_misfit(
    loc: types.SimpleNamespace, own_nodes: np.ndarray, scat: types.SimpleNamespace, worst_r: float
) -> float:
    """Fold the rank's synthetic-scatter misfit on its owned nodes into the worst.

    Args:
        loc: The rank's local operator.
        own_nodes: The rank's owned nodes.
        scat: The synthetic data and its serial scatter.
        worst_r: The worst scatter misfit so far.

    Returns:
        ``worst_r``.
    """
    import jax
    import jax.numpy as jnp

    loc_scatter = np.asarray(
        jax.ops.segment_sum(
            jnp.asarray(scat.r_el[loc.keep].ravel()),
            jnp.asarray(np.asarray(loc.lgrid.conn).ravel()),
            scat.n_nodes,
        )
    )
    worst_r = max(worst_r, float(np.abs(scat.scat_full[own_nodes] - loc_scatter[own_nodes]).max()))
    return worst_r


def _the_ranks_jacobian_misfit(
    full: types.SimpleNamespace,
    loc: types.SimpleNamespace,
    perm: types.SimpleNamespace,
    r: int,
    worst_j: float,
) -> tuple:
    """Fold the rank's CSR misfit on its owned rows into the worst, and its owned nodes.

    Args:
        full: The serial operator at the random state.
        loc: The rank's local operator.
        perm: The column-major row order and each rank's rows.
        r: The rank.
        worst_j: The worst CSR misfit so far.

    Returns:
        ``(own_nodes, worst_j)``.
    """
    rstart = int(np.sum(perm.rows_per[:r]))
    rend = rstart + perm.rows_per[r]
    sl = slice(int(perm.indptr_new[rstart]), int(perm.indptr_new[rend]))
    worst_j = max(
        worst_j, float(np.abs(full.data_full[perm.order][sl] - loc.data_loc[perm.order][sl]).max())
    )
    own = np.zeros(perm.n, bool)
    own[rstart:rend] = True
    own_nodes = np.flatnonzero(own[perm.o2n].reshape(-1, 2)[:, 0])
    return own_nodes, worst_j


def _the_ranks_local_operator(
    acc: types.SimpleNamespace, fo: types.SimpleNamespace, full: types.SimpleNamespace, r: int
) -> types.SimpleNamespace:
    """The rank's incident elements, its local grid and fields, and its CSR values.

    Args:
        acc: The cover and ownership books.
        fo: The bundle's grid, fields, columns and ownership.
        full: The serial operator at the random state.
        r: The rank.

    Returns:
        ``data_loc``, ``keep``, ``lf``, ``lgrid``, by name.
    """
    from jaxmali.solver.fo.assembly import subset_elements
    from jaxmali.solver.fo.jacobian import scatter_blocks

    keep = fo.incident[r]
    acc.cover[keep] += 1
    lgrid, lf, keep_bas, _kl = subset_elements(fo.grid, fo.f0, keep)
    ljac = full.jac._replace(
        pos_volume=full.jac.pos_volume[keep], pos_basal=full.jac.pos_basal[keep_bas]
    )
    # The same kernel outputs, sliced — this is what isolates the reduction
    # from the compiler. Re-evaluating them on the local grid would reintroduce
    # the batch-shape effect and turn the identity back into a bound.
    data_loc = scatter_blocks(
        ljac,
        full.j_vol[keep],
        full.j_bas[keep_bas],
        solve_diagonal=1.0,
        node_constraint=fo.grid.node_constraint,
    )
    return types.SimpleNamespace(data_loc=data_loc, keep=keep, lf=lf, lgrid=lgrid)


def _the_cover_and_ownership_books(fo: types.SimpleNamespace) -> types.SimpleNamespace:
    """How often each element is evaluated, and each rank's incident and owned counts.

    Args:
        fo: The bundle's grid, fields, columns and ownership.

    Returns:
        ``cover``, ``per_rank``, by name.
    """
    cover = np.zeros(int(np.asarray(fo.grid.conn).shape[0]), np.int64)
    per_rank: list[Any] = []
    return types.SimpleNamespace(cover=cover, per_rank=per_rank)


def _the_full_synthetic_scatter(
    fo: types.SimpleNamespace, full: types.SimpleNamespace
) -> types.SimpleNamespace:
    """Synthetic per-element data and its serial scatter.

    Args:
        fo: The bundle's grid, fields, columns and ownership.
        full: The serial operator at the random state.

    Returns:
        ``n_nodes``, ``r_el``, ``scat_full``, by name.
    """
    import jax
    import jax.numpy as jnp

    n_nodes = int(np.asarray(fo.grid.coords).shape[0])
    conn_full = np.asarray(fo.grid.conn)
    r_el = full.rng.standard_normal(conn_full.shape) * 1.0e3
    scat_full = np.asarray(
        jax.ops.segment_sum(jnp.asarray(r_el.ravel()), jnp.asarray(conn_full.ravel()), n_nodes)
    )
    return types.SimpleNamespace(n_nodes=n_nodes, r_el=r_el, scat_full=scat_full)


def _the_column_major_row_order(
    fo: types.SimpleNamespace, full: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The serial CSR's row order on the column-major renumbering, and each rank's rows.

    Args:
        fo: The bundle's grid, fields, columns and ownership.
        full: The serial operator at the random state.

    Returns:
        ``indptr_new``, ``n``, ``o2n``, ``order``, ``rows_per``, by name.
    """
    new_node = fo.col_idx * fo.n_if + fo.lev
    n = 2 * new_node.size
    o2n = np.empty(n, np.int64)
    o2n[0::2], o2n[1::2] = 2 * new_node, 2 * new_node + 1
    r_new = o2n[np.repeat(np.arange(n), np.diff(full.jac.indptr))]
    order = np.lexsort((o2n[full.jac.indices], r_new))
    indptr_new = np.zeros(n + 1, np.int64)
    indptr_new[1:] = np.cumsum(np.bincount(r_new, minlength=n))
    rows_per = [c * 2 * fo.n_if for c in fo.cols_per]
    return types.SimpleNamespace(
        indptr_new=indptr_new, n=n, o2n=o2n, order=order, rows_per=rows_per
    )


def _the_full_operator_at_a_random_state(fo: types.SimpleNamespace) -> types.SimpleNamespace:
    """The serial Jacobian blocks, CSR values and residual at a random state.

    Args:
        fo: The bundle's grid, fields, columns and ownership.

    Returns:
        ``data_full``, ``j_bas``, ``j_vol``, ``jac``, ``res_full``, ``rng``, ``u``, by name.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.fo.jacobian import build_fo_jacobian, fo_jacobian_blocks, scatter_blocks

    jac = build_fo_jacobian(fo.grid)

    # An arbitrary iterate: the claim is about the reduction, so the state only
    # has to be one at which every element contributes something.
    rng = np.random.default_rng(7)
    u = 1.0e-2 * rng.standard_normal((np.asarray(fo.grid.coords).shape[0], 2))
    j_vol, j_bas = fo_jacobian_blocks(jnp.asarray(u), fo.grid, fo.f0, dirichlet_values=fo.dv)
    j_vol, j_bas = np.asarray(j_vol), np.asarray(j_bas)
    data_full = scatter_blocks(
        jac, j_vol, j_bas, solve_diagonal=1.0, node_constraint=fo.grid.node_constraint
    )
    res_full = np.asarray(fo_residual(jnp.asarray(u), fo.grid, fo.f0, dirichlet_values=fo.dv))
    return types.SimpleNamespace(
        data_full=data_full, j_bas=j_bas, j_vol=j_vol, jac=jac, res_full=res_full, rng=rng, u=u
    )


def _the_operator_and_its_columns(
    bundle: str, size: int, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The bundle's grid and fields, its columns and each rank's incident elements.

    Args:
        bundle: The bundle's name.
        size: The rank count.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``col_idx``, ``cols_per``, ``dv``, ``f0``, ``grid``, ``incident``, ``lev``, ``n_if``,
        ``owner``, by name.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.solve import column_structure, element_ownership

    root = suite_bundle(bundle)
    grid, fields = fo_grid_from_bank(root)
    dv = fields.get("dirichlet_values")
    f0 = {k: np.asarray(v) for k, v in fields.items() if k != "dirichlet_values"}
    n_if, n_cols, col_idx, lev = column_structure(grid)
    cols_per = [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)]
    owner, _perm, _starts, _halo, incident = element_ownership(
        grid.conn, col_idx, cast("np.ndarray", cols_per)
    )
    return types.SimpleNamespace(
        col_idx=col_idx,
        cols_per=cols_per,
        dv=dv,
        f0=f0,
        grid=grid,
        incident=incident,
        lev=lev,
        n_if=n_if,
        owner=owner,
    )


# ---------------------------------------------------------------------------
# the device-PATH scatter's form, gated rather than recorded.
#
# A device scatter must be `segment_sum` over a sorted static permutation (deterministic on CPU; GPU
# atomics are not), or rank invariance degrades from bitwise to tolerance. That form is a second
# form of `scatter_blocks`, and this row is what stops the two drifting: the moment the assembly
# moves to a device the sorted form becomes the only one, and a form that was never checked against
# the host's answer would take the bitwise standard with it.
#
# The row also carries the measurement that decides which is the host default, because "no
# performance claim" has to be a measured claim: `np.add.at` 5.61 ms, sorted `segment_sum` 21.58 ms
# (3.85x) on 2,957,904 scatter entries, and 3.85x on a phase that is 7.8% of the solve is +22% of
# the whole solve, past the 1.3x already refused.
# ---------------------------------------------------------------------------


def test_the_sorted_segment_scatter_is_bitwise_the_host_one(
    suite_bundle: Callable[[str], str],
) -> None:
    """Check the sorted-segment device scatter is bitwise the host scatter.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    blocks = _the_blocks_at_a_random_state(suite_bundle)

    dev, host, perm = _host_and_device_scatters(blocks)

    # Coverage first, both directions. The identity is only meaningful if the sort
    # actually reorders (otherwise the two forms are the same traversal), and if
    # slots really are touched more than once (otherwise there is no summation
    # order to get wrong).
    pos = np.concatenate([blocks.jac.pos_volume.ravel(), blocks.jac.pos_basal.ravel()])
    assert not np.array_equal(perm, np.arange(perm.size)), (
        "the scatter permutation is the identity — the targets were already sorted, "
        "so this row compares one traversal with itself"
    )
    counts = np.bincount(pos, minlength=blocks.jac.indices.size + 1)
    assert int((counts > 1).sum()) > 0 and int(counts.max()) > 2, (
        f"no CSR slot is written more than twice (max {counts.max()}) — there is no "
        "accumulation order for a reassociating reduction to break"
    )

    d = _bank_and_print_the_scatter_misfit(counts, dev, host, pos)
    assert d == 0.0, (
        f"the sorted-segment scatter differs from `np.add.at` by {d:.3e}. A STABLE "
        "sort groups by target while preserving the within-target order, so the two "
        "must agree to the last bit — a difference means the sort stopped being "
        "stable, or the volume/basal concatenation order was swapped, or the "
        "reduction reassociates (which is exactly how `np.add.reduceat` fails this: "
        "measured 2.794e-09, because it sums each segment PAIRWISE)"
    )


def _bank_and_print_the_scatter_misfit(
    counts: np.ndarray, dev: np.ndarray, host: np.ndarray, pos: np.ndarray
) -> object:
    """The host and device scatters' misfit, banked and printed.

    Args:
        counts: How many entries each CSR position receives.
        dev: The device scatter.
        host: The host scatter.
        pos: Every block entry's CSR position.

    Returns:
        ``d``.
    """
    d = float(np.abs(host - dev).max())
    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_scatter_forms.npz"),
        max_abs_diff=d,
        scale=float(np.abs(host).max()),
        n_entries=int(pos.size),
        n_targets=int((counts > 0).sum()),
        max_writes_per_slot=int(counts.max()),
    )
    print(
        f"\nP2.7(a) scatter forms: np.add.at vs sorted segment_sum max|d| {d:.3e} of "
        f"{np.abs(host).max():.3e}; {pos.size} entries into {(counts > 0).sum()} "
        f"targets, max {counts.max()} writes to one slot"
    )
    return d


def _host_and_device_scatters(blocks: types.SimpleNamespace) -> tuple:
    """The host scatter and the sorted-segment device scatter of the same blocks.

    Args:
        blocks: The grid, Jacobian structure and element blocks.

    Returns:
        ``(dev, host, perm)``.
    """
    from jaxmali.solver.fo.jacobian import scatter_blocks, scatter_perm

    host = scatter_blocks(
        blocks.jac,
        blocks.j_vol,
        blocks.j_bas,
        solve_diagonal=1.0,
        node_constraint=blocks.grid.node_constraint,
    )
    perm = scatter_perm(blocks.jac)
    dev = scatter_blocks(
        blocks.jac,
        blocks.j_vol,
        blocks.j_bas,
        solve_diagonal=1.0,
        sorted_segment=True,
        perm=perm,
        node_constraint=blocks.grid.node_constraint,
    )
    return dev, host, perm


def _the_blocks_at_a_random_state(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    """The bundle's grid, Jacobian structure and element blocks at a random state.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``grid``, ``j_bas``, ``j_vol``, ``jac``, by name.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.jacobian import build_fo_jacobian, fo_jacobian_blocks

    root = suite_bundle("assemblytruth_mismip8km")
    grid, fields = fo_grid_from_bank(root)
    dv = fields.get("dirichlet_values")
    f0 = {k: np.asarray(v) for k, v in fields.items() if k != "dirichlet_values"}
    jac = build_fo_jacobian(grid)
    rng = np.random.default_rng(3)
    u = 1.0e-2 * rng.standard_normal((np.asarray(grid.coords).shape[0], 2))
    j_vol, j_bas = fo_jacobian_blocks(jnp.asarray(u), grid, f0, dirichlet_values=dv)
    j_vol, j_bas = np.asarray(j_vol), np.asarray(j_bas)
    return types.SimpleNamespace(grid=grid, j_bas=j_bas, j_vol=j_vol, jac=jac)
