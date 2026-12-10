"""The declared variant ``fo_failed_solve_krylov = fgmres``: a failed warm solve retries FGMRES.

Under the variant, a failed warm solve is retried under FGMRES on the same context, seed and
preconditioner before any cold fallback, and the deck's GMRES is restored after it. The reduction
(the variant owes it): where no warm solve fails, the variant makes the default's one call, under
the deck's GMRES, and nothing else; the head's only branch is on a failed result
(`FOBackend.solve`).

**Why an injected failure.** The stalled states the variant exists for live on np=16 cases, and
their walks gate whether the retry rescues them. This row gates the mechanism on a staged bundle:
the first attempt of one warm solve is reported failed (its result's ``converged`` cleared, nothing
else touched), so what follows is the head's real retry on the real context: the KSP type set for
that solve, FGMRES run, the type restored. The injection is asserted to land before any verdict is
read. The negative control is the default, ``JAXMALI_FO_FAILED_SOLVE_KRYLOV=gmres``: the same
injected failure goes straight to the cold fallback (a rebuilt context), so a head without the retry
fails the first row and passes the second. Every rank of a served world: `test_fo_served.py`'s step
7b.
"""

import os
import pathlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext, FOSolveResult

pytestmark = [pytest.mark.petsc]
petsc4py = pytest.importorskip("petsc4py")

#: the smallest staged FO bundle the transient rows already use (1,085 cells)
_BUNDLE = "mismipplus_8000m_transient10y_gl"
_ENV = "JAXMALI_FO_FAILED_SOLVE_KRYLOV"


@pytest.fixture(scope="module")
def backend(suite_bundle: Callable[[str], str]) -> Iterator["FOBackend"]:
    """The FO backend on the smallest staged FO bundle, under MALI's configuration.

    One converged cold solve makes the rows' next solve warm.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The backend, closed after the module's rows.
    """
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(_BUNDLE)
    run = os.path.join(root, *REGISTRY[_BUNDLE].run_subdir.split("/"))
    if not os.path.exists(os.path.join(run, "landice_grid.nc")):
        pytest.skip(f"{_BUNDLE} not staged: no landice_grid.nc at {run}")
    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's configuration, explicit
    be.solve({}, seed=None)  # a converged cold solve, so the next one is warm
    yield be
    be.close()


def _inject_one_failure(monkeypatch: pytest.MonkeyPatch) -> list:
    """Wrap `FOSolveContext.solve`, and report its first call failed.

    Every call is recorded: its ``krylov``, its outcome, the type the result says it ran under, and
    the KSP type after it. Only the first call's result changes: its ``converged`` is cleared.

    Args:
        monkeypatch: Installs the wrapper.

    Returns:
        The calls' records, filled as the solves run.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    orig = FOSolveContext.solve
    calls: list = []
    armed = [True]  # one injection, consumed by the first call

    def wrapped(self: FOSolveContext, *a: object, **k: object) -> "FOSolveResult":
        r = orig(self, *cast("Any", a), **cast("dict[str, Any]", k))
        calls.append(
            {
                "krylov": k.get("krylov"),
                "converged": bool(r.converged),
                "ran": str(getattr(r, "krylov", "")),
                "after": str(self.snes.getKSP().getType()),
                "u": np.array(r.u),
            }
        )
        if armed[0]:
            armed[0] = False
            return r._replace(converged=False)  # the injection
        return r

    monkeypatch.setattr(FOSolveContext, "solve", wrapped)
    return calls


def _moved(be: "FOBackend", k: float) -> dict:
    h = np.array(be.static.h_file, dtype=float)
    h[h > 0.0] *= k
    return {"thickness": h}


def test_a_FAILED_warm_solve_is_RETRIED_under_FGMRES_on_its_own_context_and_GMRES_is_restored(
    backend: "FOBackend", monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed warm solve is retried under FGMRES on its own context, and GMRES is restored.

    Then the reduction: the next solve, with nothing injected, is the default's one call.

    Args:
        backend: The FO backend, its next solve warm.
        monkeypatch: Selects the variant and installs the injection.
    """
    be = backend
    monkeypatch.setenv(_ENV, "fgmres")  # the declared variant (the table default is `gmres`)
    calls = _inject_one_failure(monkeypatch)
    before = (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues)
    builds = be.n_context_builds
    be.solve(_moved(be, 1.001), seed=be.last_seed)
    # the injection landed: the first attempt ran converged and was reported failed
    assert len(calls) >= 1 and calls[0]["converged"] and calls[0]["krylov"] is None, calls[:1]
    # the retry: one more call, on the same context, under FGMRES, converged
    assert len(calls) == 2, [(c["krylov"], c["converged"]) for c in calls]
    assert calls[1]["krylov"] == "fgmres" and calls[1]["ran"] == "fgmres", calls[1]
    assert calls[1]["converged"] and be.n_context_builds == builds, "a rebuild, not a retry"
    assert calls[0]["ran"] == "gmres", "the warm attempt must run the deck's GMRES"
    # and the deck's GMRES is restored after it
    assert (
        calls[1]["after"] == "gmres"
        and str(cast("FOSolveContext", be.ctx).snes.getKSP().getType()) == "gmres"
    )
    assert (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues) == (
        before[0],
        before[1] + 1,
        before[2] + 1,
    )
    # both attempts reach the same root, to the solve's own tolerance scale
    du = np.abs(calls[1]["u"] - calls[0]["u"]).max() / np.abs(calls[0]["u"]).max()
    assert du < 1e-6, du
    led = be.solve_log[-1]
    assert (led["krylov"], led["krylov_retries"], led["krylov_rescues"]) == (
        "fgmres",
        before[1] + 1,
        before[2] + 1,
    ), led
    # the reduction: the next solve, with nothing injected, is the default's one call — the deck's
    # GMRES, no type set, no retry, no rebuild
    calls.clear()
    retries, builds = be.krylov_retries, be.n_context_builds
    be.solve(_moved(be, 1.002), seed=be.last_seed)
    assert [(c["krylov"], c["ran"], c["converged"]) for c in calls] == [(None, "gmres", True)]
    assert (be.krylov_retries, be.n_context_builds) == (retries, builds)


def test_the_DEFAULT_goes_COLD_at_once_under_GMRES(
    backend: "FOBackend", monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default goes cold at once under GMRES: the negative control.

    `gmres`, the default: the injected failure goes straight to the cold fallback, a rebuilt
    context, under GMRES, and nothing is retried.

    Args:
        backend: The FO backend, its next solve warm.
        monkeypatch: Selects the default and installs the injection.
    """
    be = backend
    monkeypatch.setenv(_ENV, "gmres")
    calls = _inject_one_failure(monkeypatch)
    before = (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues)
    builds = be.n_context_builds
    be.solve(_moved(be, 1.003), seed=be.last_seed)
    assert len(calls) == 2 and calls[0]["converged"], [(c["krylov"], c["converged"]) for c in calls]
    assert calls[1]["krylov"] is None and calls[1]["ran"] == "gmres", calls[1]
    assert be.n_context_builds == builds + 1, "the replaced spelling rebuilds the context"
    assert (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues) == (
        before[0] + 1,
        before[1],
        before[2],
    )


def test_the_linear_KSP_count_and_the_per_solve_log_SURVIVE_a_cold_fallback(
    backend: "FOBackend", monkeypatch: pytest.MonkeyPatch
) -> None:
    """The linear KSP count and the per-solve log survive a cold fallback.

    The non-SNES Krylov total and the per-solve log live on the context, and the cold fallback
    replaces it, so a reading of `be.ctx` loses the retired context's count.
    `FOBackend.linear_ksp_total` / `.linear_solve_log` carry it across the rebuild. One transpose
    solve makes the count nonzero, then the replaced spelling's injected failure goes cold (asserted
    to land: a rebuilt context). The negative control is the per-context reading, which drops to
    zero.

    Args:
        backend: The FO backend, its next solve warm.
        monkeypatch: Selects the default and installs the injection.
    """
    be = backend
    u = np.asarray(be.solve(_moved(be, 1.004), seed=be.last_seed))
    be.adjoint(np.ones_like(u), fields=None, guess=be.last_seed)
    t0, n0 = be.linear_ksp_total, len(be.linear_solve_log)
    assert t0 > 0 and n0 > 0 and cast("FOSolveContext", be.ctx).linear_ksp_total > 0, (t0, n0)
    monkeypatch.setenv(_ENV, "gmres")  # the default: the injected failure goes cold
    calls = _inject_one_failure(monkeypatch)
    builds = be.n_context_builds
    be.solve(_moved(be, 1.005), seed=be.last_seed)
    assert calls and calls[0]["converged"] and be.n_context_builds == builds + 1, "no cold fallback"
    # the backend's readings survive the rebuild (a forward solve runs no linear solve)
    assert (be.linear_ksp_total, len(be.linear_solve_log)) == (t0, n0)
    # the negative control: the live context's own reading has lost the retired one's
    assert (
        cast("FOSolveContext", be.ctx).linear_ksp_total,
        len(cast("FOSolveContext", be.ctx).linear_solve_log),
    ) == (0, 0)


def test_the_FAILED_SOLVE_BANK_holds_the_input_and_BOTH_spellings_ROOTS_and_moves_NOTHING_live(
    backend: "FOBackend", monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The failed-solve bank holds the input and both spellings' roots, and moves nothing live.

    The instrument (`JAXMALI_FO_FAILED_SOLVE_BANK`): under the default `gmres`, a failed warm solve
    banks the call's input (its fields and warm seed) and the root of each spelling from that input
    — the variant's FGMRES retry on the same warm context, run by the instrument and not used, and
    the default's cold fallback on a rebuilt context, which is the root the walk takes. The
    injection is asserted to land. What it moves live: nothing — the returned root is the banked
    cold root, bitwise, and the walk's counters are the default's (one cold fallback, no retry, no
    rescue). Negative control: unset, the same injected failure makes the default's two calls (warm,
    cold) and banks no file.

    Args:
        backend: The FO backend, its next solve warm.
        monkeypatch: Sets and unsets the instrument, and installs the injection.
        tmp_path: The bank's directory.
    """
    be = backend
    monkeypatch.setenv(_ENV, "gmres")
    # negative control: the instrument unset
    monkeypatch.delenv("JAXMALI_FO_FAILED_SOLVE_BANK", raising=False)
    calls = _inject_one_failure(monkeypatch)
    be.solve(_moved(be, 1.006), seed=be.last_seed)
    assert [c["krylov"] for c in calls] == [None, None] and calls[0]["converged"], calls
    assert not list(tmp_path.glob("*.npz"))
    monkeypatch.undo()
    # the instrument set
    monkeypatch.setenv(_ENV, "gmres")
    monkeypatch.setenv("JAXMALI_FO_FAILED_SOLVE_BANK", str(tmp_path))
    calls = _inject_one_failure(monkeypatch)
    before = (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues)
    builds = be.n_context_builds
    fields, seed = _moved(be, 1.007), cast("tuple[np.ndarray, ...]", be.last_seed)
    u = np.asarray(be.solve(fields, seed=seed))
    # the injection landed, then the instrument's retry on the same context, then the cold fallback
    assert calls[0]["converged"] and calls[0]["krylov"] is None, calls[:1]
    assert [c["krylov"] for c in calls] == [None, "fgmres", None], [c["krylov"] for c in calls]
    assert calls[1]["ran"] == "fgmres" and calls[1]["converged"], calls[1]
    assert calls[2]["ran"] == "gmres" and be.n_context_builds == builds + 1, "no cold rebuild"
    assert (be.cold_fallbacks, be.krylov_retries, be.krylov_rescues) == (
        before[0] + 1,
        before[1],
        before[2],
    ), "the instrument moved the walk's counters"
    (path,) = sorted(tmp_path.glob("fo_failed_warm_*.npz"))
    with np.load(path) as z:
        # the call's complete input
        assert np.array_equal(z["field_thickness"], fields["thickness"])
        assert np.array_equal(z["seed_0"], np.asarray(seed[0]))
        assert int(z["solve_index"][0]) == len(be.solve_log)
        # each attempt, as it ran
        # the warm attempt as the head saw it (the injection reports it failed)
        assert not bool(z["warm_converged"][0]) and bool(z["retry_converged"][0])
        assert bool(z["cold_converged"][0]) and str(z["live_krylov"][0]) == "gmres"
        # what the walk took is the banked cold root, bitwise
        assert np.array_equal(z["cold_u_edge"], u)
        # the retry's root and the cold one are one state's two roots, to the solve's tolerance
        du = np.abs(z["retry_u_edge"] - z["cold_u_edge"]).max() / np.abs(z["cold_u_edge"]).max()
        assert du < 1e-6, du


def test_a_FATAL_state_banks_its_input_and_the_RETRYs_root_BEFORE_the_raise(
    backend: "FOBackend", monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A fatal state banks its input and the retry's root before the raise.

    The state where the default fails warm and cold is the one the bank exists for, and a bank
    written after the point a fatal solve raises would compute the instrument's converged FGMRES
    root there and lose it. The bank is written before the raise, under the fatal solve's own index
    (it is not yet in `solve_log`). Injected: the warm attempt and the cold fallback reported failed
    (calls 1 and 3), the instrument's retry left converged; asserted to land.

    Args:
        backend: The FO backend, its next solve warm.
        monkeypatch: Sets the instrument and installs the injection.
        tmp_path: The bank's directory.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    be = backend
    monkeypatch.setenv(_ENV, "gmres")
    monkeypatch.setenv("JAXMALI_FO_FAILED_SOLVE_BANK", str(tmp_path))
    orig = FOSolveContext.solve
    calls: list = []

    def wrapped(self: FOSolveContext, *a: object, **k: object) -> "FOSolveResult":
        r = orig(self, *cast("Any", a), **cast("dict[str, Any]", k))
        calls.append(k.get("krylov"))
        return r._replace(converged=False) if len(calls) in (1, 3) else r  # the injection

    monkeypatch.setattr(FOSolveContext, "solve", wrapped)
    logged = len(be.solve_log)
    with pytest.raises(RuntimeError, match="FO solve diverged"):
        be.solve(_moved(be, 1.008), seed=be.last_seed)
    assert calls == [None, "fgmres", None], calls  # warm, the instrument's retry, cold
    (path,) = sorted(tmp_path.glob("fo_failed_warm_*.npz"))
    with np.load(path) as z:
        assert int(z["solve_index"][0]) == logged + 1
        assert not bool(z["warm_converged"][0]) and not bool(z["cold_converged"][0])
        assert bool(z["retry_converged"][0]) and np.isfinite(z["retry_u_edge"]).all()
        assert "field_thickness" in z.files and "seed_0" in z.files
    # the backend is usable after the raise: a clean solve, nothing injected
    monkeypatch.undo()
    be.solve(_moved(be, 1.0), seed=None)
