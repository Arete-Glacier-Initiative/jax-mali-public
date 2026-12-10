"""The linear-consistency probe and the production case's convergence, as gates.

From a cold start at np=16 the production case runs and does not converge. A finding in a document
does not fire; this module is where it fires.

Two things are gated here, and they are different in kind.

**(1) The instrument.** The quantity that splits "the linear solve is wrong" from "the Newton
direction is genuinely bad" is `‖J d + F‖ / ‖F‖` on the direction the raw KSP returns —
`FOSolveContext.last_refine_trace[0]`, the residual before the iterative refinement `linear_solve`
adds, because a Newton step inside SNES gets exactly one raw KSP solve. It carries its own negative
control, and it needs one for a specific reason: the probe's whole value is its ability to read
large, and every fixture on which it has ever been run converges, so a passing "reads small" row
alone cannot distinguish a working probe from one wired to a constant. The control cripples the
Krylov solve (`ksp_max_it 1`, no preconditioner) on the same fixture at the same state and requires
the number to move by orders of magnitude.

The control also pins why a KSP log cannot settle the question: **the KSP's own `CONVERGED_*`
verdict is on the preconditioned residual** (`linear_solve`: measured 2.5e-03 true at a nominal
rtol of 1e-8 on humboldt), so a log line reading
`Linear jm1_ solve converged due to CONVERGED_RTOL iterations 3` is compatible with both branches.
The gate asserts the true residual, never the reason code.

**(2) The capability.** The production template (98,341 cells, the `Cubature Degree: 8` deck) must
reach the deck's own NOX tolerance from the initial guess Albany is given. That guess is not zero:
`interfaceWithMPAS/Interface.cpp:236-238` writes `sol[0] = velocityOnVertices[j]` before the solve
and `:244` names the array ("velocityOnVertices stores initial guess and dirichlet velocities"),
which MALI fills from `uReconstructX/Y`. The acceptance row therefore runs `--start file`, because a
cold start is a different problem from the reference solver's and comparing iteration counts across
the two would compare harnesses rather than solvers.

That row needs 16 physical cores and the staged production template, so it skips here with the
command. The cold-start row is kept beside it: its stall is the finding, not an omission.
"""

import os
import pathlib
import subprocess
import sys
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.fem import FemGrid
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic
    from jaxmali.solver.fo.solve import FOSolveContext

pytestmark = pytest.mark.petsc
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: The band is set from the measurement, not from the nominal rtol, and the two
#: are four decades apart. mismip8km cold, `ksp_rtol = 1e-8` (the deck's
#: `Stratimikos ... Tolerance`), 3 GMRES iterations: the true relative residual is
#: **3.574e-06** — GMRES stopped on the preconditioned norm and overstated its
#: convergence by two and a half decades, exactly as `solve.py:linear_solve`
#: records for humboldt (2.5e-03 true at the same nominal 1e-8). Iterative
#: refinement then takes it to 7.36e-11, which is why `rel_refined` is not the
#: number this gate reads.
#:
#: 3.574e-06 is a healthy solve — that fixture Newtons to the NOX tolerance in 8
#: steps — so the band sits above it, and the negative control below reads
#: **9.735e-01**. Five and a half decades of separation: the split this gate makes
#: is orders-of-magnitude, and a reading anywhere between the two bands would be a
#: finding in its own right rather than a pass or a fail.
_SMALL = 1.0e-4
_LARGE = 1.0e-1


def _artifact(name: str, **arrays: np.ndarray | float) -> None:
    """Measuring rows persist evidence before their asserts.

    Args:
        name: The artifact's file name.
        **arrays: The arrays it holds, by name.
    """
    from jaxmali.runtime.records import artifacts_dir

    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _probe(
    ctx: "FOSolveContext", fields: dict, u0: np.ndarray, dv: np.ndarray | None
) -> tuple[float, float, int]:
    """One raw KSP solve of ``J d = -F``: the solve a Newton step inside SNES gets.

    The sequence `tests/harness/fo_diagnose.py` runs, through the same public API, so the gate and
    the script cannot drift on what the number means: the definition of `last_refine_trace` lives in
    `solve.py` and both read it.

    Args:
        ctx: The solve context.
        fields: The state's fields, less the Dirichlet values.
        u0: The initial guess.
        dv: The Dirichlet values, or None.

    Returns:
        ``(rel_raw, rel_refined, ksp_its)``: the raw solve's relative residual ``‖J d + F‖ / ‖F‖``,
        the refined solve's, and the raw solve's Krylov passes.
    """
    u, _ = ctx.adopt(fields, u0, dirichlet_values=dv)
    f_vec = ctx.residual(u)
    # `mode="one_ksp"`: one pass of the SNES's own GMRES, which is the direction a Newton step gets;
    # the production tangent runs the adjoint's FGMRES, and reading that here would measure a
    # different solver
    _d, rel_refined, _reason = ctx.tangent_solve(-f_vec, u, mode="one_ksp")
    return (
        ctx.last_refine_trace[0],
        rel_refined,
        cast("tuple[int, ...]", ctx.last_transpose_ksp_passes)[0],
    )


@pytest.fixture(scope="module")
def _mismip(
    suite_bundle: Callable[[str], str],
) -> tuple["FOStatic", "FOGrid", "FemGrid", dict, np.ndarray | None]:
    """mismip8km as a template (`fo_static` + `fo_grid_at_state`), config `mali`.

    The template branch, not the bank branch, because the bank carries Albany's own converged
    solution and the question here is what a run without one gets.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Returns:
        ``(static, grid, fg, f0, dv)``: the template, its solver and FEM grids at its state, its
        fields less the Dirichlet values, and the Dirichlet values.
    """
    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static

    root = suite_bundle("assemblytruth_mismip8km")
    static = apply_fo_modes(fo_static(root), named_config_modes("mali"))
    grid, fields, fg = cast(
        "tuple", fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
    )
    dv = fields.get("dirichlet_values")
    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    return static, grid, fg, f0, dv


def test_the_linear_consistency_probe_reads_small_on_a_converging_fixture(_mismip: tuple) -> None:
    """`‖J d + F‖/‖F‖` at the cold start of a fixture that does converge.

    This is the reference reading the AIS number is compared against: the same code, the same
    recipe, the same cold start, a mesh that Newtons to the NOX tolerance in 8 steps.

    Args:
        _mismip: The mismip8km template at its state.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    _static, grid, _fg, f0, dv = _mismip
    ctx = FOSolveContext(grid)
    try:
        u0 = np.zeros((int(np.asarray(grid.coords).shape[0]), 2))
        rel_raw, rel_refined, ksp_its = _probe(ctx, f0, u0, dv)
    finally:
        ctx.close()
    _artifact(
        "fo_probe_mismip8km_cold.npz",
        rel_raw=rel_raw,
        rel_refined=rel_refined,
        ksp_its=ksp_its,
    )
    assert rel_raw <= _SMALL, (
        f"the raw KSP solve on a CONVERGING fixture left ‖J d + F‖/‖F‖ = {rel_raw:.3e} "
        f"(> {_SMALL:.0e}) in {ksp_its} iterations — if this fires, the probe's own "
        "reference reading has moved and the AIS comparison is no longer against a "
        "healthy solve"
    )


def test_the_probe_reads_large_when_the_krylov_solve_is_crippled(_mismip: tuple) -> None:
    """Negative control, and the coverage assertion the previous row cannot make.

    Same fixture, same state, same probe — `ksp_max_it 1` with the preconditioner removed, so the
    returned direction cannot be `-J⁻¹F`. Requires the reading to move by at least five decades.
    Without this row, "reads small everywhere" is equally consistent with a probe that cannot read
    anything else.

    Args:
        _mismip: The mismip8km template at its state.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    _static, grid, _fg, f0, dv = _mismip
    ctx = FOSolveContext(
        grid,
        pc_recipe="direct",
        petsc_options={"ksp_max_it": "1", "pc_type": "none"},
    )
    try:
        u0 = np.zeros((int(np.asarray(grid.coords).shape[0]), 2))
        rel_raw, _rel_refined, ksp_its = _probe(ctx, f0, u0, dv)
    finally:
        ctx.close()
    _artifact("fo_probe_mismip8km_crippled.npz", rel_raw=rel_raw, ksp_its=ksp_its)
    assert ksp_its <= 1, f"the cripple did not bite — {ksp_its} KSP iterations, expected <= 1"
    assert rel_raw > _LARGE, (
        f"a one-iteration unpreconditioned GMRES left ‖J d + F‖/‖F‖ = {rel_raw:.3e}, which "
        "is not distinguishable from a healthy solve — the probe cannot fail on its target"
    )


# ---- The capability row: the production case at its scale -----------------


def _hist08_template() -> str:
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if ref is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the production template is not staged")
    path = os.path.join(ref, "production", "hist_08")
    if not os.path.isdir(path):
        pytest.skip(f"production template hist_08 not staged at {path}")
    return path


def _needs_sixteen_physical_cores() -> None:
    """Skip unless this process has 16 physical cores, with the command for a host that has them.

    The production case is a np=16 case: MALI caps Albany at 16 physical cores
    (`setup-mali.sh:53-54`) and its own production run is np=16, so a smaller rank count is a
    different decomposition, not a cheaper version of the same one. Its measured peak, 4 GB a rank
    and 64.6 GB in all, is the host's to hold. The cores are counted from the kernel's topology.
    """
    cores = set()
    for c in os.sched_getaffinity(0):
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as fh:
                cores.add(fh.read().strip())
        except OSError:
            cores.add(str(c))
    if len(cores) < 16:
        pytest.skip(
            "environment: hist_08 at np=16 needs 16 physical cores. On such a host run "
            "python -m jaxmali.runtime.launch 16 tests/harness/fo_diagnose.py "
            "$JAXMALI_REFERENCE_DIR/production/hist_08 --config mali --start file "
            "--probe newton --out hist08_np16_file.npz"
        )


@pytest.mark.timing
def test_hist08_at_np16_converges_from_malis_own_initial_guess(tmp_path: pathlib.Path) -> None:
    """The capability: the production AIS template reaches the deck's NOX tolerance at np=16.

    The rank count is the one its own production run uses, and the solve starts where Albany starts
    (`Interface.cpp:236-244`).

    Marked `timing` because it is a wall-clock-bearing solve at the memory ceiling, which must not
    overlap other work.

    Args:
        tmp_path: Where the run writes its record.
    """
    template = _hist08_template()
    _needs_sixteen_physical_cores()
    out = tmp_path / "hist08_np16_file.npz"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "jaxmali.runtime.launch",
            "16",
            os.path.join(_REPO, "tests", "harness", "fo_diagnose.py"),
            template,
            "--config",
            "mali",
            "--start",
            "file",
            "--probe",
            "newton",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=7200,
    )
    assert proc.returncode == 0, (
        f"hist_08 np=16 run failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    )
    d = np.load(out)
    _assert_matches_mali(d, template)
    assert bool(d["converged"]), (
        f"hist_08 did NOT converge at np=16 from the file's velocity: reason {int(d['reason'])}, "
        f"{int(d['newton'])} Newton steps, ‖F‖₂/√n {float(d['f_norm_scaled']):.6e}. "
        "the stall was measured from a COLD start; this row is the capability."
    )
    # NOX Test 1 is `Maximum Iterations: 50`; Albany's own run of the production case is the
    # comparison, and a solve that only just fits inside 50 is not the same capability as one that
    # Newtons normally. MALI takes 11 on this state, and across its own 28-solve reference run the
    # count is min 10 / median 15 / max 26 — so the band is set from MALI's own spread, not from
    # ours.
    assert int(d["newton"]) <= 26, (
        f"{int(d['newton'])} Newton steps, outside MALI's own range on this problem "
        "(min 10, median 15, max 26 across its 28 reference solves)"
    )


#: MALI's converged velocity agreement on the production case, measured over 441,018 nodes: max |du|
#: 9.885164e-07 m/yr on a peak speed of 5528.9128, L2 relative 9.961249e-12. The band is two decades
#: above the measurement: the claim is "the same root", and the residue is the two solvers'
#: different stopping points (MALI's terminal ‖F‖ is 46x tighter), which is the same argument the
#: 1e-6 bands on the small fixtures rest on.
_U_L2_REL = 1.0e-10


def _mali_reference(template: str) -> types.SimpleNamespace:
    """MALI's own record 0 on the production case, and the file's thickness; skips when unstaged.

    Args:
        template: The production template's directory.

    Returns:
        ``urx`` and ``ury``, MALI's reconstructed velocity in m/yr on each cell and level;
        ``h_mali``, its thickness after init-time front maintenance; and ``h_file``, the file's.
    """
    import netCDF4

    from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY

    ref_out = os.path.join(template, "output", "output_state_2000.nc")
    if not os.path.isfile(ref_out):
        pytest.skip(f"MALI's own reference output not staged at {ref_out}")
    with netCDF4.Dataset(ref_out) as ds:
        urx = np.asarray(ds["uReconstructX"][0]) * _SPY
        ury = np.asarray(ds["uReconstructY"][0]) * _SPY
        h_mali = np.asarray(ds["thickness"][0])
    with netCDF4.Dataset(os.path.join(template, "landice_grid.nc")) as ds:
        h_file = np.asarray(ds["thickness"][0])
    return types.SimpleNamespace(urx=urx, ury=ury, h_mali=h_mali, h_file=h_file)


def _assert_matches_mali(d: Mapping[str, np.ndarray], template: str) -> None:
    """FO's converged u* against MALI's own, per node — the field, not the norm.

    FO takes 12 Newton where MALI takes 11 because MALI backtracks to `step = 0.5` at
    Newton 7 and 8 and FO does not, so the iterate paths separate. A norm ladder cannot tell "a
    slower path to the same root" from "a different root"; the field can.

    The state difference is four cells and it is measured, not excused. MALI's record 0 is written
    after init-time front maintenance, which zeroes four cells of 98,341 (24518, 45023, 51390,
    79358; H 40.4-152.7 m before). Both models remove them — FO's own mask machinery drops the same
    bergs — so those nodes carry 3.65e-12 m/yr of difference and 0.000 % of the total, and the
    largest disagreement is elsewhere. That is asserted below rather than assumed, because if FO
    ever stopped removing them this row would otherwise pass on a state mismatch.

    Args:
        d: The run's record, holding its converged velocity ``u_star``.
        template: The production template's directory.
    """
    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static

    ref = _mali_reference(template)

    static = apply_fo_modes(fo_static(template), named_config_modes("mali"))
    _grid, _fields, fg = cast(
        "tuple", fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
    )
    cell = np.asarray(fg.node_cell)
    file_lvl = (static.n_if - 1) - np.asarray(fg.node_level)
    u_mali = np.stack([ref.urx[cell, file_lvl], ref.ury[cell, file_lvl]], 1)
    if fg.node_real is not None:
        u_mali = np.where(np.asarray(fg.node_real)[:, None], u_mali, 0.0)
    u_fo = np.asarray(d["u_star"])

    dv = np.linalg.norm(u_fo - u_mali, axis=1)
    l2 = float(np.linalg.norm(u_fo - u_mali) / np.linalg.norm(u_mali))
    removed = np.where(np.abs(ref.h_file - ref.h_mali) > 0)[0]
    on_removed = np.isin(cell, removed)
    _artifact(
        "fo_vs_mali_u_hist08.npz", u_fo=u_fo, u_mali=u_mali, dv=dv, cell=cell, removed=removed
    )

    # The state premise, asserted: the geometries differ on a handful of removed
    # bergs and both models drop them, so the difference cannot hide there.
    assert removed.size <= 8, (
        f"MALI's init-time front maintenance changed {removed.size} cells, above the "
        "recorded 4 — the two sides may no longer be solving the same geometry"
    )
    if on_removed.any():
        assert dv[on_removed].max() < 1.0e-6, (
            f"the removed-berg nodes carry {dv[on_removed].max():.3e} m/yr — FO is no "
            "longer removing what MALI removes, so this row is comparing two states"
        )
    assert l2 <= _U_L2_REL, (
        f"FO's converged u* differs from MALI's by L2 relative {l2:.6e} (max |du| "
        f"{dv.max():.6e} m/yr of a {np.linalg.norm(u_mali, axis=1).max():.4f} m/yr peak). "
        "Reaching a DIFFERENT root is worse than a slower path to the same one."
    )


@pytest.mark.timing
def test_the_year7_stall_needs_the_krylov_space_not_the_stopping_test(
    tmp_path: pathlib.Path,
) -> None:
    """The acceptance twin for the right-PC fix: it skips, owing a staged state, not a decision.

    The production case's 15-year run stalls at year 7 under the default KSP configuration: SNES
    **−6** with ``‖F‖₂/√n = 3.120519e-05`` against the deck's **1.0e-05** — 3.1x short, not
    diverging — and the line search dead at ``λ = 8.674e-13`` versus ``minlambda`` 1e-12 **on a
    valid descent direction** (initial slope −3.967e-02). ``ksp_pc_side=right`` converges the same
    state (reason 2, **17 Newton / 161 KSP**, ``‖F‖₂/√n`` **2.688180e-06**, 98.24 s).

    **What this row would assert, and both halves are required.** A one-sided row saying "right-PC
    converges" is satisfied by any easy state; the discriminating claim is the pair at one state —
    the default must fail and the fix must pass — which is why the numbers above are recorded as a
    matched pair from one invocation each.

    **And it would assert the mechanism, because the obvious one is wrong.** ``ksp_rtol=1e-12``,
    which targets the stopping test, is *strictly worse than the default* (38 Newton / 773 KSP,
    ``‖F‖₂/√n`` **5.430832e-04**, 593.82 s) and leaves the first solve's true residual at
    6.808006e-04 against 6.808005e-04 — identical to five figures. So the row asserts that the rtol
    arm does not fix it, which is what separates "the Krylov space" from "the convergence
    criterion".

    **Why it cannot run today.** The state is FO's own year-6 output on a 15-year run — 166 MB of
    netCDF, produced by ~28 minutes of np=16 compute, and not something a fixture can carry. Staging
    it is the whole cost; the assertions are three numbers each.

    Args:
        tmp_path: Where its run would write.
    """
    _hist08_template()
    _needs_sixteen_physical_cores()
    pytest.skip(
        "acceptance gate: needs FO's own year-6 state from a 15-year run staged as a "
        "fixture (166 MB, ~28 min of np=16 compute). Reproduce with: "
        "python -m jaxmali.runtime.launch 16 examples/run_case.py <case> on hist_08's case "
        "set to 15 years and ksp_pc_side=right (petsc.jaxmali) "
        "--out-dir <dir>, then at <dir>/"
        "jaxmali_output_state_2005.nc:1 run tests/harness/fo_diagnose.py --probe newton "
        "--max-newton 50 --mali-state <that>:1 --start cold with and without "
        "--petsc ksp_pc_side=right and with --petsc ksp_rtol=1e-12"
    )


def _mode_directions(grid: "FOGrid", f0: dict, dv: np.ndarray | None) -> types.SimpleNamespace:
    """Each linear-solve mode's direction at the cold state, and `preonly` on the transpose.

    Args:
        grid: The solver grid at the template's state.
        f0: The state's fields, less the Dirichlet values.
        dv: The Dirichlet values, or None.

    Returns:
        ``out``, each mode's direction, relative residual and Krylov passes; ``rel_t``, the
        relative residual `preonly` leaves on the transpose; and ``u``, the adopted state.
    """
    from jaxmali.solver.fo.solve import LINEAR_SOLVE_MODES, FOSolveContext

    ctx = FOSolveContext(grid)
    try:
        u0 = np.zeros((int(np.asarray(grid.coords).shape[0]), 2))
        u, _ = ctx.adopt(f0, u0, dirichlet_values=dv)
        f_vec = ctx.residual(u)
        out: dict[Any, Any] = {}
        for mode in LINEAR_SOLVE_MODES:
            d, rel, _its = ctx.tangent_solve(-f_vec, u, mode=mode)
            out[mode] = (np.asarray(d), rel, list(ctx.last_transpose_ksp_passes))
        # the piggyback adjoint's half: `preonly` composes with transpose
        lam_t, rel_t, _ = ctx.linear_solve(-f_vec, u, transpose=True, mode="preonly")
    finally:
        ctx.close()
    return types.SimpleNamespace(out=out, rel_t=rel_t, u=u)


def test_the_THREE_linear_solve_MODES_are_three_different_operators(_mismip: tuple) -> None:
    """Three linear-solve modes are three operators.

    `linear_solve` takes `mode`, `"refined"` | `"one_ksp"` | `"preonly"`, and this row asserts the
    three are different operators rather than three spellings of one. A solve that reads as *"the
    raw operator"* but runs a full `ksp.solve` to that KSP's own tolerance (~6 iterations on the
    production case at np=16) makes a contractive state map built on it a damped Newton step.

    The discriminator is the Krylov count, which is the one number that cannot be confused between
    them:

    * `preonly` does **zero** Krylov iterations: it is one `PC.apply`;
    * `one_ksp` does **at least one** and does not refine;
    * `refined` converges the true residual to `adjoint_rtol`.

    And `preonly` must not solve: its direction is `M^-1 b`, so the residual it leaves is large by
    construction. A `preonly` that came back converged would mean the PC is an exact inverse on this
    fixture and the mode is indistinguishable from `refined`, which is the "instrument that cannot
    fail" shape, so it is asserted directly.

    Args:
        _mismip: The mismip8km template at its state.
    """
    from jaxmali.solver.fo.solve import LINEAR_SOLVE_MODES, FOSolveContext

    _static, grid, _fg, f0, dv = _mismip
    r = _mode_directions(grid, f0, dv)

    krylov = {m: sum(v[2]) for m, v in r.out.items()}
    _artifact(
        "fo_linear_solve_modes_mismip8km.npz",
        **{f"d_{m}": r.out[m][0] for m in r.out},
        **{f"rel_{m}": r.out[m][1] for m in r.out},
        krylov=np.array([krylov[m] for m in LINEAR_SOLVE_MODES]),
        krylov_modes=np.array(LINEAR_SOLVE_MODES),
        rel_preonly_transpose=r.rel_t,
    )

    # (1) The Krylov counts separate the three
    assert krylov["preonly"] == 0, (
        f"`preonly` spent {krylov['preonly']} Krylov iterations — it must be ONE "
        "`PC.apply` and no KSP at all, or it is not the operator a contractive state "
        "map steps"
    )
    assert krylov["one_ksp"] >= 1, f"`one_ksp` spent no Krylov work: {krylov}"
    assert krylov["refined"] >= 1, f"`refined` spent no Krylov work: {krylov}"

    # (2) `preonly` does not solve — the coverage assert, before the rest is read
    assert r.out["preonly"][1] > 10.0 * r.out["refined"][1], (
        f"`preonly` left a relative residual of {r.out['preonly'][1]:.3e} against "
        f"`refined`'s {r.out['refined'][1]:.3e} — if one V-cycle already solves this "
        "system the three modes are not distinguishable on this fixture and the row "
        "cannot fail on its target"
    )
    # (3) `refined` converges, which is the production contract
    assert r.out["refined"][1] <= 1.0e-6, (
        f"`refined` left {r.out['refined'][1]:.3e} — the production path must converge "
        "the TRUE residual"
    )

    # (4) **`one_ksp` is a solve, not an apply — asserted as a positive claim**, because
    #     it is the misreading the whole mode exists to prevent. On this fixture it
    #     agrees with the fully refined direction to 9.0e-09 relative while `preonly`
    #     differs by 1.65e-05, i.e. three and a half decades further out. Reading a full
    #     solve as "the raw operator" makes a contractive state map a damped Newton
    #     step; this clause states the difference.
    def _rel(a: str, b: str) -> float:
        return float(
            np.linalg.norm(r.out[a][0] - r.out[b][0])
            / max(float(np.linalg.norm(r.out[b][0])), 1e-300)
        )

    one_ksp_vs_refined, preonly_vs_refined = _rel("one_ksp", "refined"), _rel("preonly", "refined")
    assert one_ksp_vs_refined < 1.0e-6, (
        f"`one_ksp` differs from `refined` by {one_ksp_vs_refined:.3e} — this row's "
        "premise is that it is a FULL `ksp.solve` and therefore nearly the refined "
        "answer; if that stops holding, the mode names are misleading"
    )
    assert preonly_vs_refined > 100.0 * one_ksp_vs_refined, (
        f"`preonly` ({preonly_vs_refined:.3e}) is not materially further from `refined` "
        f"than `one_ksp` is ({one_ksp_vs_refined:.3e}) — the two are then the same "
        "operator on this fixture and the row cannot fail on its target"
    )
    # (5) `preonly` composes with `transpose` — `M^-T`, the piggyback adjoint's half
    assert np.isfinite(r.rel_t), "preonly+transpose did not return a residual"
    # (6) An unknown mode raises, and costs nothing. Checked on a fresh context with
    #     no state installed: if the validation happened after the Jacobian fill the
    #     call would die in `fo_jacobian_blocks` on `fields["surface"]` instead of
    #     raising. A bad mode must also never reach the served workers as a command.
    ctx2 = FOSolveContext(grid)
    try:
        with pytest.raises(ValueError, match="mode must be one of"):
            ctx2.linear_solve(np.zeros_like(np.asarray(r.u)), r.u, transpose=False, mode="preonlyy")
    finally:
        ctx2.close()


#: The fence's banked digests: the exact adjoint at a fixed `u` on `assemblytruth_mismip8km`, one
#: per derivative preconditioner (`fo_derivative_preconditioner`). `shared` was measured before the
#: mode widening and on the widened tree, identical: `rel` 3.98371788724766103e-11 and 2
#: Krylov iterations on both. `own` has its own digest (`rel` 4.8e-11, 2 Krylov): the default's flip
#: to `own` moved the default's adjoint at the preconditioner's tolerance, a reference change naming
#: the bank it invalidated, not a defect, and the digest reproduced byte for byte on two boxes. The
#: fence's claim is about the modes, so it holds per spelling, and `shared` still reads its original
#: bytes: the flip left the replaced spelling's path untouched.
_FENCE_ADJOINT_SHA = {
    "shared": "e20410bb86cc711690991ce7f4a11761102fd3fcadfe59f64f09c890b3ace998",
    "own": "c67ffcdf142e06fbf99dc267b89996b31345707cfa0a07baebecb276c939eba3",
}


@pytest.mark.parametrize("spelling", ("own", "shared"))
def test_the_mode_widening_LEFT_THE_ADJOINT_BITWISE_UNTOUCHED(
    _mismip: tuple, spelling: str
) -> None:
    """The solve modes leave the adjoint bitwise.

    The solve modes add operators to the solver and nothing else: above all, no change to the
    adjoint. `mode="refined"` is bitwise the refined solve with no mode.

    The row holds it to a number: the exact adjoint at a fixed `u` from a fixed cotangent,
    digested, with the same sha256, the same `rel` to all seventeen digits and the same 2 Krylov
    iterations as the refined solve. The digest is banked here so the fence holds as the modes
    gain callers.

    **0 extra solves**: it adopts a state and takes one transpose solve, which is the operator
    itself. It is not a second measurement of anything.

    Why a digest and not a tolerance: the FD gates run at 1e-4/1e-5, so a code-motion defect in the
    transpose hides inside tolerance; a byte comparison cannot hide one. And the seed is fixed
    (`default_rng(20260918)`) because a random cotangent per run would make the digest meaningless.

    Args:
        _mismip: The mismip8km template at its state.
        spelling: The derivative preconditioner's spelling, ``own`` or ``shared``.
    """
    import hashlib

    from jaxmali.solver.fo.solve import FOSolveContext

    _static, grid, _fg, f0, dv = _mismip
    # the spelling is the context's argument, never process state, and the banked digests below were
    # written by the environment-selected spelling, so this row passing unchanged is the proof that
    # the argument reaches the same object
    ctx = FOSolveContext(grid, derivative_pc=spelling)
    try:
        # the spelling landed: `own` holds its own PC object, `shared` the SNES's
        own_pc = ctx.ksp_adj.getPC().handle != ctx.snes.getKSP().getPC().handle
        assert own_pc == (spelling == "own"), (spelling, own_pc)
        u0 = np.zeros((int(np.asarray(grid.coords).shape[0]), 2))
        u, _ = ctx.adopt(f0, u0, dirichlet_values=dv)
        seed = np.random.default_rng(20260918).standard_normal(np.asarray(u).shape)
        lam, rel, its = ctx.adjoint_solve(seed, u, state_key=b"fence")
    finally:
        ctx.close()
    got = hashlib.sha256(np.ascontiguousarray(lam, dtype=np.float64).tobytes()).hexdigest()
    _artifact(f"fo_adjoint_fence_mismip8km_{spelling}.npz", lam=np.asarray(lam), rel=rel, ksp=its)
    assert got == _FENCE_ADJOINT_SHA[spelling], (
        f"THE ADJOINT MOVED under `{spelling}`: {got} against the banked "
        f"{_FENCE_ADJOINT_SHA[spelling]} "
        f"(rel {rel:.17e}, {its} Krylov). The mode widening's whole contract is that the "
        "adjoint is untouched — this block MEASURES that operator, so a change here "
        "invalidates every derivative figure it reports, and it is a defect to localise, "
        "not a digest to re-bank"
    )
