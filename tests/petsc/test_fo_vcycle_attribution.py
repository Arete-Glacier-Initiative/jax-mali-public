"""The V-cycle attribution's gate.

`runtime.petsc`'s event meter splits a linear solve's wall by PETSc's own event log into the two
populations the solver serves (the forward's Newton solves and the derivative path's refined solves)
and, inside each, the outer Krylov against the V-cycle, the fine level against the coarse solve, and
`PCSetUp` against a V-cycle. A reading that nobody checked would be a number with no instrument
behind it, so this row holds the meter to structural identities the solver's own records fix
independently of the log (every figure the row compares against comes from something other than the
meter):

1. forward: one `PCSetUp` per Newton step (the SNES re-linearizes every step) and one `PCApply` per
   GMRES iteration plus one per Newton solve (the Krylov's extra apply, measured on this bundle,
   31 = 23 + 8, before it was written);
2. derivative: one `PCApply` per FGMRES iteration and no extra (FGMRES stores the preconditioned
   vectors), summed over the solve log's refinement passes;
3. inside every V-cycle one coarse solve and two fine smooths (pre and post), in the multigrid
   PC's own ``MG Apply`` stage, and the level split contained in the V-cycle;
4. one derivative `PCSetUp` per linearization.

Negative control: with the log reported inactive the context binds the shared no-op span, the
injection asserted to have landed, and a solve then moves no population total: the binding is what
meters, not an accident of the log.

The fixture is `assemblytruth_mismip8km` (1,105 cells) because the identities are structural and the
smallest staged bundle carries them; an np=16 run's reading is its own, never this row's.
"""

import json
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.petsc]

_BUNDLE = "assemblytruth_mismip8km"
_M, _A = "Main Stage", "MG Apply"


def _delta(after: dict, before: dict) -> dict:
    out: dict = {}
    for pop, stages in after.items():
        for stage, rows in stages.items():
            for ev, vals in rows.items():
                prev = before.get(pop, {}).get(stage, {}).get(ev, [0.0] * len(vals))
                out.setdefault(pop, {}).setdefault(stage, {})[ev] = [
                    a - b for a, b in zip(vals, prev)
                ]
    return out


def _count(rows: dict, pop: str, stage: str, ev: str) -> int:
    return int(round(rows.get(pop, {}).get(stage, {}).get(ev, [0.0])[0]))


def _time(rows: dict, pop: str, stage: str, ev: str) -> float:
    return float(rows.get(pop, {}).get(stage, {}).get(ev, [0.0, 0.0])[1])


def _metered_solves(
    root: str, cot: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> types.SimpleNamespace:
    """The forward, adjoint and tangent solves under the meter, then a solve with the log off.

    Args:
        root: The bundle's directory.
        cot: The adjoint's cotangent.
        monkeypatch: Reports the event log off for the negative control.

    Returns:
        ``newton`` and ``ksp_fwd``, the forward's Newton steps and Krylov iterations; ``ksp_der``
        and ``passes``, the derivative solves' Krylov iterations and refinement passes; ``d``, the
        meter's populations over the three solves; and ``moved``, theirs over the solve with the
        log off.
    """
    from jaxmali.runtime import petsc as rp
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)
    try:
        before = json.loads(json.dumps(rp.event_report()["populations"]))
        be.solve({})
        seed = be.last_seed
        newton = int(be.solve_log[-1]["newton"])
        ksp_fwd = int(be.solve_log[-1]["ksp"])
        ctx = cast("FOSolveContext", be.ctx)
        assert ctx.event_span is rp.EventSpan, "the log is running: the meter must be bound"
        n_lin0 = len(ctx.linear_solve_log)
        be.adjoint(cot, wrt=("thickness", "muFriction"), fields=None, guess=seed)
        be.tangent(
            {"thickness": np.ones_like(np.asarray(be.static.h_file))}, fields=None, guess=seed
        )
        lin = [r for r in ctx.linear_solve_log[n_lin0:] if not r["memo_hit"]]
        ksp_der = sum(int(r["ksp"]) for r in lin)
        passes = sum(len(r["passes"]) for r in lin)
        d = _delta(rp.event_report()["populations"], before)

        # Negative control: the log reported off at construction binds the no-op
        monkeypatch.setattr(rp, "event_log_active", lambda: False)
        be_nc = FOBackend(root)
        be_nc.static = _pin_mali_modes(be_nc.static)
        try:
            snap = json.loads(json.dumps(rp.event_report()["populations"]))
            be_nc.solve({})
            assert cast("FOSolveContext", be_nc.ctx).event_span is rp.no_event_span, (
                "the NC did not land"
            )
            moved = _delta(rp.event_report()["populations"], snap)
        finally:
            be_nc.close()
    finally:
        be.close()
    return types.SimpleNamespace(
        newton=newton, ksp_fwd=ksp_fwd, ksp_der=ksp_der, passes=passes, d=d, moved=moved
    )


def test_the_VCYCLE_ATTRIBUTION_splits_each_population_by_the_solvers_OWN_counts(
    suite_bundle: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The event meter's split of each population matches the solver's own counts.

    The identities, and the negative control with the log off, are the module docstring's.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        monkeypatch: Reports the event log off for the negative control.
    """
    from jaxmali.runtime import petsc as rp

    rp.ensure_initialized()
    rp.begin_event_log()  # np=1 in-process: no worker to deadlock

    root = suite_bundle(_BUNDLE)
    ref = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref):
        pytest.skip(f"no adjoint reference banked for {_BUNDLE}")
    cot = np.load(ref)["cotangent"]

    m = _metered_solves(root, cot, monkeypatch)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_vcycle_attribution_gate.json"), "w") as f:
        json.dump(
            dict(
                fixture=_BUNDLE,
                newton=m.newton,
                ksp_forward=m.ksp_fwd,
                ksp_derivative=m.ksp_der,
                derivative_passes=m.passes,
                deltas=m.d,
            ),
            f,
            indent=1,
        )

    # 1. forward: a setup per Newton step, an apply per iteration plus one per solve
    assert _count(m.d, "forward", _M, "PCSetUp") == m.newton
    assert _count(m.d, "forward", _M, "PCApply") == m.ksp_fwd + m.newton
    # 2. derivative: an apply per FGMRES iteration over every refinement pass, no extra
    v_der = _count(m.d, "derivative", _M, "PCApply")
    assert v_der == m.ksp_der, (v_der, m.ksp_der, m.passes)
    # 3. one coarse solve and two fine smooths per V-cycle, contained in the V-cycle
    for pop in ("forward", "derivative"):
        v = _count(m.d, pop, _M, "PCApply")
        assert v > 0, pop
        assert _count(m.d, pop, _A, "MGSmooth Level 0") == v, pop
        assert _count(m.d, pop, _A, "MGSmooth Level 1") == 2 * v, pop
        fine = _time(m.d, pop, _A, "MGSmooth Level 1") + _time(m.d, pop, _A, "MGResid Level 1")
        fine += _time(m.d, pop, _A, "MGInterp Level 1")
        coarse = _time(m.d, pop, _A, "MGSmooth Level 0")
        assert fine > 0 and coarse > 0, (pop, fine, coarse)
        assert fine + coarse <= _time(m.d, pop, _M, "PCApply"), pop
    # 4. one derivative setup per linearization: the adjoint and the tangent share u*
    assert _count(m.d, "derivative", _M, "PCSetUp") == 1
    # the negative control: the no-op span metered nothing
    assert all(
        v[0] == 0.0 for st in m.moved.values() for rows in st.values() for v in rows.values()
    ), m.moved


#: the bundle whose FGMRES reaches the true 1e-9 in one pass, so a difference between two spellings
#: is the preconditioner's and never a refinement floor
_OWN_BUNDLE = "assemblytruth_humboldt3km"
_OWN_SEED = 20260924


def _derivative_solves(
    be: "FOBackend",
    ctx: "FOSolveContext",
    v: dict[str, np.ndarray],
    cot: np.ndarray,
    names: tuple[str, ...],
) -> types.SimpleNamespace:
    """The tangent along ``v`` and the adjoint of ``cot``, with their residuals and Krylov counts.

    Args:
        be: The backend, solved at its state.
        ctx: Its solve context.
        v: The parameters' directions, by name.
        cot: The adjoint's cotangent.
        names: The differentiable parameters.

    Returns:
        ``du``, the tangent; ``t_res`` and ``t_ksp``, its true relative residual and Krylov
        iterations; ``g``, the gradient by name; and ``a_res`` and ``a_ksp``, the adjoint's.
    """
    du = np.asarray(be.tangent(v, fields=None, guess=be.last_seed))
    t_res, t_ksp = float(ctx.last_refine_trace[-1]), int(ctx.last_transpose_ksp)
    g = {
        k: np.asarray(x)
        for k, x in cast(
            "dict[str, np.ndarray]", be.adjoint(cot, wrt=names, fields=None, guess=be.last_seed)
        ).items()
    }
    a_res, a_ksp = float(ctx.last_refine_trace[-1]), int(ctx.last_transpose_ksp)
    return types.SimpleNamespace(du=du, t_res=t_res, t_ksp=t_ksp, g=g, a_res=a_res, a_ksp=a_ksp)


def _derivative_pc(ctx: "FOSolveContext", r2: np.random.Generator) -> types.SimpleNamespace:
    """The derivative PC's object and coarse tolerance, and `preonly` in the context's frame.

    Args:
        ctx: The solve context, after its derivative solves.
        r2: The generator the directions were drawn from, which draws the seed next.

    Returns:
        ``own_pc``, whether the adjoint's KSP holds a PC of its own; ``coarse_rtol``, its coarse
        KSP's relative tolerance, or None without a multigrid PC; and ``pre``, `preonly` applied
        to a seed at the context's ``u*``.
    """
    own_pc = ctx.ksp_adj.getPC().handle != ctx.snes.getKSP().getPC().handle
    coarse_rtol = (
        ctx.pc_mg_adj.getMGCoarseSolve().getTolerances()[0] if ctx.pc_mg_adj is not None else None
    )
    # in the context's frame: the u* its last derivative solve used, and a seed
    # of that shape drawn from the same generator in every backend
    u_ctx = np.asarray(cast("tuple[Any, ...]", ctx.lam_stash)[0])
    seed = r2.standard_normal(u_ctx.shape)
    pre, _, _ = ctx.linear_solve(cast("np.ndarray", seed), u_ctx, transpose=False, mode="preonly")
    return types.SimpleNamespace(own_pc=own_pc, coarse_rtol=coarse_rtol, pre=pre)


def _derivative_run(root: str, spelling: str, petsc_options: dict | None = None) -> dict:
    from jaxmali.solver.fo.head import FOBackend

    # the spelling is the backend's argument, never process state
    be = FOBackend(
        root, norm_f_scaled_tol=1.0e-7, petsc_options=petsc_options, derivative_pc=spelling
    )
    be.static = _pin_mali_modes(be.static)
    try:
        theta = be.theta(None)
        u0 = np.asarray(be.solve({}))
        log = be.solve_log[-1]
        names = tuple(sorted(be.capabilities.differentiable))
        r2 = np.random.default_rng(_OWN_SEED)  # the same directions in every backend
        v = {
            n: r2.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n]))
            for n in names
        }
        cot = r2.standard_normal(u0.shape)
        ctx = cast("FOSolveContext", be.ctx)
        sol = _derivative_solves(be, ctx, v, cot, names)
        pcs = _derivative_pc(ctx, r2)
        dual = (float(np.sum(cot * sol.du)), float(sum(np.sum(sol.g[n] * v[n]) for n in names)))
    finally:
        be.close()
    return dict(
        u0=u0,
        newton=int(log["newton"]),
        ksp=int(log["ksp"]),
        du=sol.du,
        g=sol.g,
        t_res=sol.t_res,
        a_res=sol.a_res,
        t_ksp=sol.t_ksp,
        a_ksp=sol.a_ksp,
        own_pc=pcs.own_pc,
        coarse_rtol=pcs.coarse_rtol,
        preonly=np.asarray(pcs.pre),
        dual=dual,
        names=names,
    )


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def test_the_OWN_derivative_preconditioner_leaves_the_FORWARD_bitwise_and_solves_the_SAME_systems(
    suite_bundle: Callable[[str], str],
) -> None:
    """The own derivative preconditioner leaves the forward bitwise and solves the same systems.

    **`fo_derivative_preconditioner`.** `own` gives the adjoint's FGMRES (`ksp_adj` — the tangent's,
    the adjoint's and the HVP's solves) its own two-level multigrid PC on the same operator;
    `shared` is the replaced shape, `ksp_adj` holding the SNES KSP's PC object. What the split must
    and must not do, each clause against something other than the code under test:

    1. The forward is bitwise — `u*`, Newton and KSP — because the SNES's KSP, PC and options are
       the same objects under both (the production case's banked counts rest on this);
    2. The mechanism, bitwise: `own` is the shared object given the derivative recipe. With the
       recipe's keys written unprefixed — so the SNES's PC carries them too — the two spellings are
       the same arithmetic, derivative outputs `array_equal`. Its first key is GAMG's
       `reuse_interpolation = false`: GAMG reuses its prolongator by default (`gamg.c:1970`), so the
       shipped shared PC carried the context's first Newton iterate's aggregation into every
       derivative solve; its second is the coarse axis's last free point;
    3. shipped `own` against shipped `shared` solves the same systems — each true residual at the
       tolerance it was solved to (1e-9), the tangent and gradient within an order of it — bands
       stated by the tolerance, never read off the difference. The duality identity is not
       re-asserted here, and that is a measurement: on these random directions its mismatch is the
       solve's actual residual amplified 35-95x on both spellings (`shared` 1.42e-9 at a tangent
       residual of 1.5e-11; `own` 3.06e-8 at 8.7e-10, one FGMRES iteration earlier and still inside
       1e-9), so a 1e-8 band here asserts overshoot, which the 1e-9 contract does not promise any
       spelling. Its owner, `test_fo_adjoint.py::test_tangent_linear_matches_fd_and_the_adjoint`,
       holds it at 1e-8 on its own fixture and directions and passes under `own` (3.65e-10); both
       spellings' mismatches are banked beside their residuals;
    4. the `preonly` mode (the contractive state map's `M`) applies the forward's PC under both,
       bitwise;
    5. a case's `adj_`-prefixed key reaches the derivative PC and nothing else (the span
       instrument): the coarse tolerance landed on its coarse KSP, the forward bitwise; and an
       `adj_` key naming the adjoint's own denied KSP options raises.

    Negative control: the derivative keys written for the forward (no prefix) move the forward, so
    the forward's bitwise assertion is false on it and can fire.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    root = suite_bundle(_OWN_BUNDLE)
    from jaxmali.solver.fo.solve import DERIVATIVE_MG_OPTIONS

    no_reuse = dict(DERIVATIVE_MG_OPTIONS)  # the recipe, written for both PCs
    assert "mg_coarse_pc_gamg_reuse_interpolation" in no_reuse
    sh = _derivative_run(root, "shared")
    ow = _derivative_run(root, "own")
    sh_nr = _derivative_run(root, "shared", petsc_options=no_reuse)
    ow_nr = _derivative_run(root, "own", petsc_options=no_reuse)
    adj = _derivative_run(root, "own", petsc_options={"adj_mg_coarse_ksp_rtol": 1e-2})
    leak = _derivative_run(root, "own", petsc_options={"mg_coarse_ksp_rtol": 1e-2})

    rel_du, rel_g = _rel(ow["du"], sh["du"]), max(_rel(ow["g"][n], sh["g"][n]) for n in sh["names"])
    rel_dual = abs(ow["dual"][0] - ow["dual"][1]) / max(abs(ow["dual"][1]), 1e-300)
    rel_dual_sh = abs(sh["dual"][0] - sh["dual"][1]) / max(abs(sh["dual"][1]), 1e-300)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_derivative_pc_gate.json"), "w") as f:
        json.dump(
            dict(
                fixture=_OWN_BUNDLE,
                forward=[sh["newton"], sh["ksp"], ow["newton"], ow["ksp"]],
                ksp_shared=[sh["t_ksp"], sh["a_ksp"]],
                ksp_own=[ow["t_ksp"], ow["a_ksp"]],
                residual_own=[ow["t_res"], ow["a_res"]],
                residual_shared=[sh["t_res"], sh["a_res"]],
                rel_dual_shared=rel_dual_sh,
                rel_du=rel_du,
                rel_g=rel_g,
                rel_dual_own=rel_dual,
                mechanism_rel_du=_rel(ow_nr["du"], sh_nr["du"]),
            ),
            f,
            indent=1,
        )
    print(
        f"\n  derivative PC own vs shared [{_OWN_BUNDLE}]: forward {ow['newton']} N / {ow['ksp']} "
        f"KSP both; KSP tangent {sh['t_ksp']} -> {ow['t_ksp']}, adjoint {sh['a_ksp']} -> "
        f"{ow['a_ksp']}; du rel {rel_du:.2e}, gradient rel {rel_g:.2e}, duality {rel_dual:.2e}"
    )
    # 1 — the forward is bitwise under both spellings
    for r in (ow, adj):
        assert np.array_equal(r["u0"], sh["u0"]), "the derivative PC moved the FORWARD"
        assert (r["newton"], r["ksp"]) == (sh["newton"], sh["ksp"])
    assert ow["own_pc"] and not sh["own_pc"], "the spelling did not select the PC object"
    # 2 — the mechanism: reuse off on both and the split is the same arithmetic
    assert np.array_equal(ow_nr["u0"], sh_nr["u0"])
    assert np.array_equal(ow_nr["du"], sh_nr["du"])
    assert all(np.array_equal(ow_nr["g"][n], sh_nr["g"][n]) for n in sh["names"])
    # 3 — the same systems, each solved to its own tolerance
    assert ow["t_res"] <= 1.0e-9 and ow["a_res"] <= 1.0e-9, (ow["t_res"], ow["a_res"])
    assert rel_du < 1.0e-8 and rel_g < 1.0e-8, (rel_du, rel_g)
    # 4 — the state map's M is the forward's PC under both
    assert np.array_equal(ow["preonly"], sh["preonly"])
    # 5 — the span instrument reaches the derivative PC alone, and the denied keys raise
    assert adj["coarse_rtol"] == pytest.approx(1e-2)
    assert ow["coarse_rtol"] == pytest.approx(float(DERIVATIVE_MG_OPTIONS["mg_coarse_ksp_rtol"]))
    from jaxmali.solver.fo.head import FOBackend

    bad = FOBackend(root, petsc_options={"adj_ksp_type": "gmres"})
    bad.static = _pin_mali_modes(bad.static)
    with pytest.raises(ValueError, match="adjoint's own KSP"):
        bad.solve({})
    # the negative control: the same keys written for the forward move it, so the forward's
    # bitwise assertion can fire
    assert not np.array_equal(leak["u0"], sh["u0"])


def test_a_CALLERs_derivative_pc_reaches_ITS_context_and_two_backends_DIFFER_in_ONE_process(
    suite_bundle: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each backend's derivative PC is its caller's spelling, and two in one process differ.

    A per-process derivative preconditioner (the case's `namelist.jaxmali` or an environment
    variable resolved inside `FOSolveContext`) would let one process hold one spelling.

    Three backends are built in one process through the factory, the production entry, with
    ``derivative_pc`` ``"own"``, ``"shared"`` and ``None`` (the case decides: this bundle states
    none, so the table default), and each backend's context holds the PC object it was asked for:
    ``own`` a PC of its own, ``shared`` the SNES KSP's. The landing is asserted on the PETSc
    objects, not on the attribute the argument was stored in (a negative control that did not apply
    looks like one that did not fire). **0 solves**: `construct` builds the grid and the context and
    solves nothing, and the solve logs are asserted empty. The override is unset for the row, so
    ``None`` cannot be decided by the environment it runs in.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        monkeypatch: Unsets the environment's override for the row.
    """
    root = suite_bundle(_OWN_BUNDLE)
    from jaxmali.solver.factory import solver_from_case

    monkeypatch.delenv("JAXMALI_FO_DERIVATIVE_PC", raising=False)
    built: dict = {}
    try:
        for spelling in ("own", "shared", None):
            be = solver_from_case("fo", template_dir=root, derivative_pc=spelling).solver.backend
            be.construct(be.theta(None))  # the context, 0 solves
            built[spelling] = be
        for spelling, be in built.items():
            want = spelling or "own"
            ctx = be.ctx
            own_pc = ctx.ksp_adj.getPC().handle != ctx.snes.getKSP().getPC().handle
            assert (be.derivative_pc, ctx.derivative_pc, own_pc) == (want, want, want == "own"), (
                spelling,
                be.derivative_pc,
                ctx.derivative_pc,
                own_pc,
            )
        assert built["own"].ctx is not built["shared"].ctx
        assert not any(be.solve_log for be in built.values()), "the row solved something"
    finally:
        for be in built.values():
            be.close()
