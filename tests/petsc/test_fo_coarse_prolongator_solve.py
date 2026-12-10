"""The declared variant ``fo_coarse_prolongator = per_solve``: one coarse prolongator a solve.

The forward's coarse GAMG builds its prolongator once a solve, and only the Galerkin products within
it.

Why. On the 4 km at np 64 the window's PC set-up read 1.95x MALI against the production case's
8.40x, and 29.22 s of its 30.19 s is the coarse level's GAMG, 165 set-ups at 0.177 s each against
the production case's 0.015. The lines' case runs R
(`mg_coarse_pc_gamg_reuse_interpolation = false`, a full GAMG set-up at every Newton step); the
production case runs P (PETSc's default, the prolongator built at the context's first set-up and
every later one Galerkin-only, `gamg.c:559-620`), which on the 4 km priced as 38.4 s of set-up under
R against 14.7 s under P, P's stale prolongator costing +43 s of PCApply. This variant is the point
between them: with reuse on, ``PCReset`` on the SNES's coarse PC at each solve's start (`precon.c`:
``setupcalled`` cleared, so the next `PCSetUp` takes ``DIFFERENT_NONZERO_PATTERN`` and GAMG builds
in full).

What is measured. PETSc's own event counts: ` PCGAMGCreateG` runs once per coarsening of a full
set-up and never on a Galerkin-only one; `PCSetUp_GAMG+` runs once per set-up of either kind
(`gamg.c:558`, `:2016`). The context's cold solve gives the graphs one full set-up builds (k). On a
warm solve the variant reads 1..k graphs over as many set-ups as Newton steps (>= 2, asserted, or
the row could not tell "once a solve" from "every set-up"), and the default reads zero graphs (the
negative control: a head that never resets reads the default's 0 under the variant, and fails here).
Both reach the same root from the same seed, to the solve's tolerance scale, and the reset is made
once per solve under the variant and never under the default (the reduction). Every rank of a served
world resets from the same `solve` command (the unit row's wiring).
"""

import os
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

pytestmark = [pytest.mark.petsc]
petsc4py = pytest.importorskip("petsc4py")

#: the smallest staged FO bundle the transient rows already use (1,085 cells)
_BUNDLE = "mismipplus_8000m_transient10y_gl"
_ENV = "JAXMALI_FO_COARSE_PROLONGATOR"


def _gamg() -> tuple[int, int]:
    """Count GAMG's graph builds and set-ups so far.

    PETSc finds an event by name (`logregistry.c:105`), so these are GAMG's own counters.

    Returns:
        The counts of the ` PCGAMGCreateG` and `PCSetUp_GAMG+` events.
    """
    from petsc4py import PETSc

    def ev(name: str) -> int:
        return int(PETSc.Log.Event(name).getPerfInfo().get("count", 0))

    return ev(" PCGAMGCreateG"), ev("PCSetUp_GAMG+")


@pytest.fixture(scope="module")
def backend(
    suite_bundle: Callable[[str], str],
) -> Iterator[tuple["FOBackend", tuple[int, int, int]]]:
    """A warm FO backend on the smallest staged FO bundle, under MALI's configuration.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The backend after one converged cold solve under the default, and that solve's graph builds,
        set-ups and Newton steps.
    """
    from petsc4py import PETSc

    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(_BUNDLE)
    run = os.path.join(root, *REGISTRY[_BUNDLE].run_subdir.split("/"))
    if not os.path.exists(os.path.join(run, "landice_grid.nc")):
        pytest.skip(f"{_BUNDLE} not staged: no landice_grid.nc at {run}")
    PETSc.Log.begin()
    prev = os.environ.pop(_ENV, None)
    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's configuration, explicit
    g0 = _gamg()
    be.solve({}, seed=None)  # a converged cold solve under the default, so the next is warm
    g1 = _gamg()
    cold = (g1[0] - g0[0], g1[1] - g0[1], be.solve_log[-1]["newton"])
    yield be, cold
    be.close()
    if prev is not None:
        os.environ[_ENV] = prev


def _moved(be: "FOBackend", k: float) -> dict[str, np.ndarray]:
    """The template's thickness, scaled where there is ice.

    Args:
        be: The backend.
        k: The factor.

    Returns:
        The fields to solve on.
    """
    h = np.array(be.static.h_file, dtype=float)
    h[h > 0.0] *= k
    return {"thickness": h}


def _solve_counted(
    be: "FOBackend",
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, np.ndarray],
    seed: tuple[np.ndarray, ...] | None,
) -> "dict[str, Any]":
    """Solve once, counting GAMG's graph builds and set-ups and the coarse PC's resets.

    Args:
        be: The backend.
        monkeypatch: Counts the resets on the solve context's method.
        fields: The fields to solve on.
        seed: The solve's warm start.

    Returns:
        The counts, the Newton steps and the solution's nodes.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    resets = [0]
    orig = FOSolveContext.reset_coarse_prolongator

    def counted(self: FOSolveContext) -> None:
        resets[0] += 1
        return orig(self)

    monkeypatch.setattr(FOSolveContext, "reset_coarse_prolongator", counted)
    g0 = _gamg()
    be.solve(fields, seed=seed)
    g1 = _gamg()
    monkeypatch.setattr(FOSolveContext, "reset_coarse_prolongator", orig)
    return {
        "graphs": g1[0] - g0[0],
        "setups": g1[1] - g0[1],
        "newton": be.solve_log[-1]["newton"],
        "resets": resets[0],
        "u": np.array(be.last_u_nodes),
    }


def test_PER_SOLVE_builds_the_coarse_prolongator_ONCE_A_SOLVE_and_reaches_the_root(
    backend: tuple["FOBackend", tuple[int, int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``per_solve`` builds the coarse prolongator once a solve and reaches the default's root.

    Args:
        backend: The warm backend and its cold solve's counts.
        monkeypatch: Sets the variant's environment spelling and counts the resets.
    """
    be, cold = backend
    k, cold_setups, cold_newton = cold
    # the instrument fires: the cold solve built the prolongator once (k graphs), then reused it
    assert k >= 1 and cold_setups == cold_newton, cold
    from petsc4py import PETSc

    coarse_pc = cast("Any", cast("FOSolveContext", be.ctx).pc_mg).getMGCoarseSolve().getPC()
    assert coarse_pc.getType() == PETSc.PC.Type.GAMG, coarse_pc.getType()
    # the variant needs reuse on (PETSc's default, which the staged bundle's options keep)
    opts = PETSc.Options(coarse_pc.getOptionsPrefix() or "")
    assert opts.getBool("pc_gamg_reuse_interpolation", True), "the bundle runs R: nothing to test"

    seed = be.last_seed
    fields = _moved(be, 1.01)
    monkeypatch.setenv(_ENV, "options")
    ref = _solve_counted(be, monkeypatch, fields, seed)
    monkeypatch.setenv(_ENV, "per_solve")
    got = _solve_counted(be, monkeypatch, fields, seed)
    nxt = _solve_counted(be, monkeypatch, _moved(be, 1.02), be.last_seed)
    rows = {
        k_: {x: v for x, v in r.items() if x != "u"}
        for k_, r in (("options", ref), ("per_solve", got), ("per_solve_next", nxt))
    }
    # the negative control: the default builds no prolongator after the context's first, and
    # never resets
    assert ref["graphs"] == 0 and ref["resets"] == 0, rows
    assert ref["setups"] == ref["newton"], rows
    # the variant: one reset a solve, one full set-up (1..k graphs), and Galerkin-only after it
    for r in (got, nxt):
        assert r["resets"] == 1, rows
        assert r["newton"] >= 2, (
            f"a one-step solve cannot tell once-a-solve from every set-up: {rows}"
        )
        assert r["setups"] == r["newton"], rows
        assert 1 <= r["graphs"] <= k, rows
    # both reach the same root from the same seed, to the solve's own tolerance scale
    du = np.abs(got["u"] - ref["u"]).max() / np.abs(ref["u"]).max()
    assert du < 1e-6, (du, rows)
    # the reduction: back to the default, nothing resets and nothing rebuilds
    monkeypatch.setenv(_ENV, "options")
    back = _solve_counted(be, monkeypatch, _moved(be, 1.03), be.last_seed)
    assert back["resets"] == 0 and back["graphs"] == 0, back
