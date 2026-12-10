"""Gate the inner solve's stop and forcing rules.

The model stop, the region norm, reorthogonalisation and inexact Newton.

References:
    Eisenstat, S. C. and Walker, H. F. (1996). Choosing the forcing terms in an inexact Newton
        method. SIAM Journal on Scientific Computing, 17(1), 16-32.
"""

import math
import types
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optimize_twins import rejecting_twin

from jaxmali.optimize import (
    CGSolve,
    FitResult,
    fit_newton_cg,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _FitPreconditioned = TypedDict(
        "_FitPreconditioned",
        {
            "cost_fn": "Callable[[Any], Any] | None",
            "max_cg": int,
            "max_iters": int,
            "precondition": "Callable[[Any], Any] | None",
            "radius": float,
        },
    )
    _CgStops = TypedDict("_CgStops", {"delta": float | None, "forcing": float, "max_cg": int})


def test_the_MODEL_stop_reads_what_CG_makes_MONOTONE_and_the_forcing_spelling_is_UNCHANGED() -> (
    None
):
    """The model stop reads what CG makes monotone, and the forcing spelling is unchanged.

    **The inner solve's stopping test reads the model.** The forcing test's quantity, the Euclidean
    residual, is not monotone in CG: it can rise on many iterations and never reach its tolerance,
    and there the test is dead code and only the cap or the boundary ends a solve. `cg_stop="model"`
    is Nash's relative-decrease test on the quadratic model, the one quantity CG reduces
    monotonically, selectable and off.

    Five clauses, on a searched fixture whose Euclidean residual rises (coverage asserted: a fixture
    on which it is monotone is refused, because on it the two tests could not be told apart):

    1. the model column of the trace is non-increasing where the residual is not;
    2. the `model` exit fires at the first iteration Nash's inequality holds and at no earlier one,
       and needs a second iteration before it can fire;
    3. Nested — the short solve's trace, `p` and `H p` are the long solve's prefix;
    4. the forcing spelling is bitwise the call that names no stop (the default path carries no new
       arithmetic — the model value is read, not formed);
    5. the loop takes it (`fit_newton_cg(cg_stop="model")` records the exit in its inner record),
       and an unknown spelling is refused at build by the loop and by `study.TrustRegionConfig`
       alike.
    """
    from jaxmali.optimize import steihaug_cg

    model_stop = _model_stop_columns()

    found = None
    for seed in range(80):
        g, h = _wide_spectrum_draw(model_stop.n, seed)
        m = np.diag(1.0 / np.geomspace(1.0, 50.0, model_stop.n))  # a metric that is not H^-1
        cg = steihaug_cg(
            g, model_stop.ap(h), model_stop.ap(m), max_cg=model_stop.n, delta=1e9, forcing=1e-14
        )
        tr = np.asarray(cg.trace)
        rn = tr[1:, model_stop.r_col]
        if np.any(np.diff(rn[np.isfinite(rn)]) > 0):
            found = (h, g, m, cg, tr)
            break
    cg_long, eta, g, h, k, m = _assert_the_model_exit_and_its_prefix(
        model_stop.ap, found, model_stop.m_col, model_stop.n, model_stop.r_col
    )
    # 4 — the forcing spelling is bitwise the unnamed default
    gnorm = float(jnp.sqrt(g @ g))
    a = steihaug_cg(
        g, model_stop.ap(h), model_stop.ap(m), max_cg=model_stop.n, delta=1e9, forcing=0.5 * gnorm
    )
    b = steihaug_cg(
        g,
        model_stop.ap(h),
        model_stop.ap(m),
        max_cg=model_stop.n,
        delta=1e9,
        forcing=0.5 * gnorm,
        stop="forcing",
    )
    assert a.exit == b.exit and np.array_equal(np.asarray(a.p), np.asarray(b.p))
    assert np.array_equal(np.asarray(a.trace), np.asarray(b.trace), equal_nan=True)
    print(
        f"\n  fixture seed {seed}: forcing exit '{a.exit}' at {a.n_applied}, "
        f"model exit at {k} (eta {eta}), full solve {cg_long.n_applied}"
    )
    # 5 — the loop, and the refusals
    _assert_the_loop_takes_the_model_stop(model_stop.ap, h, m, model_stop.n)


def _model_stop_columns() -> types.SimpleNamespace:
    """Assert the stop spellings and name the trace's residual and model columns.

    Returns:
        ``ap``, ``m_col``, ``n``, ``r_col``, by name.
    """
    from jaxmali.optimize import CG_EXITS, CG_STOPS, CG_TRACE_COLUMNS

    assert CG_STOPS == ("forcing", "model") and "model" in CG_EXITS
    n = 30
    r_col, m_col = CG_TRACE_COLUMNS.index("r_norm"), CG_TRACE_COLUMNS.index("model")

    def ap(a: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        return lambda v: jnp.asarray(a @ np.asarray(v))

    return types.SimpleNamespace(ap=ap, m_col=m_col, n=n, r_col=r_col)


def _wide_spectrum_draw(n: int, seed: int) -> tuple:
    """Draw a cond-3000 Hessian and a gradient from a seed.

    Args:
        n: The dimension.
        seed: The draw's seed.

    Returns:
        ``(g, h)``.
    """
    rs = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rs.standard_normal((n, n)))
    h = (q * np.geomspace(1.0, 3000.0, n)) @ q.T
    g = jnp.asarray(rs.standard_normal(n))
    return g, h


def _assert_the_model_exit_and_its_prefix(
    ap: Callable[[np.ndarray], Callable[[jax.Array], jax.Array]],
    found: tuple | None,
    m_col: int,
    n: int,
    r_col: int,
) -> tuple:
    """Assert the model descends, the model exit fires where Nash's test first holds, nested.

    Args:
        ap: Builds the product of a dense matrix.
        found: The searched fixture ``(h, g, m, cg, tr)``, or None.
        m_col: The trace's model column.
        n: The dimension.
        r_col: The trace's residual column.

    Returns:
        ``(cg_long, eta, g, h, k, m)``.
    """
    from jaxmali.optimize import steihaug_cg

    assert found is not None, "no searched fixture has a RISING Euclidean residual"
    h, g, m, cg_long, tr = found
    model = tr[1:, m_col]
    # 1 — monotone model, non-monotone residual, on the same solve
    assert np.all(np.diff(model) <= 1e-12 * abs(model[0])), "the model ROSE"
    rn = tr[1:, r_col]
    assert np.any(np.diff(rn[np.isfinite(rn)]) > 0), "coverage: the residual did not rise"
    # 2 — the exit fires at the first k Nash's inequality holds
    eta = 0.5
    cg_m = steihaug_cg(
        g, ap(h), ap(m), max_cg=n, delta=1e9, forcing=1e-14, stop="model", model_eta=eta
    )
    k = cg_m.n_applied
    qs = model  # the long solve's model values, one per iteration
    fires = [i + 1 for i in range(1, len(qs)) if (i + 1) * (qs[i - 1] - qs[i]) <= eta * (-qs[i])]
    assert cg_m.exit == "model" and fires and k == fires[0] and k >= 2, (cg_m.exit, k, fires[:3])
    assert k < cg_long.n_applied, "the model test fired no earlier than the full solve"
    # 3 — nested: the prefix of the long solve (row 0's `curv` is NaN on both)
    assert np.array_equal(np.asarray(cg_m.trace), tr[: k + 1], equal_nan=True)
    long_p_at_k = None  # rebuild the long solve to k by running the cap there
    cg_k = steihaug_cg(g, ap(h), ap(m), max_cg=k, delta=1e9, forcing=1e-14)
    long_p_at_k = cg_k
    assert np.array_equal(np.asarray(cg_m.p), np.asarray(long_p_at_k.p))
    assert np.array_equal(np.asarray(cg_m.hp), np.asarray(long_p_at_k.hp))
    return cg_long, eta, g, h, k, m


def _assert_the_loop_takes_the_model_stop(
    ap: Callable[[np.ndarray], Callable[[jax.Array], jax.Array]],
    h: np.ndarray,
    m: np.ndarray,
    n: int,
) -> None:
    """Assert the loop takes the model stop, and the loop and the config refuse unknown stops.

    Args:
        ap: Builds the product of a dense matrix.
        h: The searched fixture's Hessian.
        m: Its metric.
        n: The dimension.
    """
    from jaxmali.inversion.study import TrustRegionConfig
    from jaxmali.optimize import CG_EXITS, NEWTON_CG_INNER_COLUMNS, fit_newton_cg

    target = jnp.asarray(np.random.default_rng(3).standard_normal(n))

    def cost(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (jnp.asarray(h) @ r) + 0.05 * jnp.sum(jnp.cosh(0.3 * r))

    vg = jax.jit(jax.value_and_grad(cost))
    hv = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])
    kw: _FitPreconditioned = dict(
        cost_fn=jax.jit(cost), precondition=ap(m), max_iters=8, max_cg=40, radius=1e6
    )
    res = fit_newton_cg(vg, hv, jnp.zeros(n), cg_stop="model", stall_window=0, **kw)
    exits = {int(e) for e in np.asarray(res.inner)[:, NEWTON_CG_INNER_COLUMNS.index("exit")]}
    assert CG_EXITS.index("model") in exits, exits
    with pytest.raises(ValueError, match="cg_stop"):
        fit_newton_cg(vg, hv, jnp.zeros(n), cg_stop="residual", **kw)
    assert TrustRegionConfig().cg_stop == "forcing" and TrustRegionConfig().cg_model_eta == 0.5
    with pytest.raises(ValueError, match="cg_stop"):
        TrustRegionConfig(cg_stop="residual")
    with pytest.raises(ValueError, match="cg_model_eta"):
        TrustRegionConfig(cg_model_eta=1.5)
    assert TrustRegionConfig().lowrank_rank == 0
    with pytest.raises(ValueError, match="lowrank"):
        TrustRegionConfig(lowrank_rank=-1)


def test_the_REGION_norm_is_the_one_STEIHAUGs_MONOTONICITY_holds_in_and_the_recurrence_IS_it() -> (
    None
):
    """The region's norm is the one Steihaug's monotonicity holds in, and the recurrence is it.

    The trust region's norm. The region belongs in the ``M^-1`` norm, not the euclidean norm of the
    control: preconditioned CG is CG in ``p_hat = M^-1/2 p``, so Steihaug's theorem — ``||p_k||``
    increasing, hence "the first crossing is the only crossing", the premise the redirect-and-stop
    logic rests on — holds for ``||p||_{M^-1}`` and not for ``||p||_2``. Four clauses:

    1. **The recurrence is the norm.** ``w = M^-1 d`` is tracked by ``w <- r + beta w`` from
       ``w_0 = r_0`` and never applies ``M^-1``; the traced ``p_m_inv`` equals ``sqrt(p^T M^-1 p)``
       computed directly from a dense ``M^-1``, at every iteration and on every exit — including the
       boundary step, whose ``tau`` the accumulation has to pick up (the one term it can silently
       drop).
    2. **Coverage, and it is the whole point**: on this fixture ``||p||_2`` is not monotone
       (asserted to rise at least once, with the count printed) while ``||p||_{M^-1}`` is. A fixture
       where both were monotone would make the change invisible, so the row would prove nothing —
       that is asserted, not hoped for.
    3. **The two regions pick different steps**: at a radius that binds, the euclidean and M^-1
       spellings stop at different iterations and return different steps, each on its own boundary
       and inside the other's — so this is a behaviour change, and the row says so rather than a
       band saying it quietly.
    4. **And the euclidean spelling is untouched, bitwise** — the step, ``H p``, the exit and the
       count, against the same call made with the norm argument omitted.
    """
    import numpy as _np

    from jaxmali.optimize import TRUST_REGION_NORMS, steihaug_cg

    # The fixture is searched over seeds, not guessed: clause 2 below refuses a draw whose
    # ||p||_2 is monotone. H's spectrum spans three decades and M's spans three downward in
    # an unrelated basis — a poor, strongly anisotropic preconditioner, which is what makes
    # ||p||_2 wander. The property is not fixture-specific: 4 of 60 searched seeds show it,
    # and none shows a non-monotone ||p||_(M^-1).
    anisotropic = _anisotropic_metric_fixture()
    norms = _assert_the_m_inverse_recurrence_and_its_monotonicity(
        anisotropic.h, anisotropic.m, anisotropic.n, anisotropic.rng
    )

    # ---- 3: each region binds in its own norm, and one delta cannot bind in both ------
    # delta's units are the norm's, which is the practical content: at one calibration's
    # depth ``delta`` = 16 sits 53x above the step it limits, and this fixture's two
    # norms read the same final step 0.68 against 5.99 — a factor of 9 apart.
    d_eu, d_mi = 0.5 * float(norms.p2[-1]), 0.5 * float(norms.pm[-1])
    eu = steihaug_cg(norms.g, norms.ap, norms.m_apply, max_cg=16, delta=d_eu, forcing=1e-14)
    mi = steihaug_cg(
        norms.g, norms.ap, norms.m_apply, max_cg=16, delta=d_mi, forcing=1e-14, norm="m_inverse"
    )
    p_eu, p_mi = np.asarray(eu.p), np.asarray(mi.p)
    n_eu = float(_np.sqrt(p_eu @ (norms.m_inv @ p_eu)))
    n_mi = float(_np.sqrt(p_mi @ (norms.m_inv @ p_mi)))
    print(
        f"  euclidean at delta {d_eu:.4f}: {eu.exit} at {eu.n_applied} (||p||_2 "
        f"{_np.linalg.norm(p_eu):.4f}, ||p||_(M^-1) {n_eu:.4f}); m_inverse at delta "
        f"{d_mi:.4f}: {mi.exit} at {mi.n_applied} (||p||_2 "
        f"{_np.linalg.norm(p_mi):.4f}, ||p||_(M^-1) {n_mi:.4f}); final step reads "
        f"{norms.p2[-1]:.4f} / {norms.pm[-1]:.4f} in the two norms"
    )
    assert eu.hit_boundary and mi.hit_boundary, (eu.exit, mi.exit)
    assert abs(n_mi - d_mi) <= 1e-9 * d_mi, "the M^-1 step is not ON the M^-1 boundary"
    assert abs(float(_np.linalg.norm(p_eu)) - d_eu) <= 1e-9 * d_eu, "nor the euclidean one"
    assert not np.array_equal(p_eu, p_mi), "the two regions returned the same step"
    # ...and one radius does not bind in both: at the M^-1 radius the euclidean region
    # never crosses, which is the shape of that calibration's inert delta
    cross = steihaug_cg(norms.g, norms.ap, norms.m_apply, max_cg=16, delta=d_mi, forcing=1e-14)
    assert not cross.hit_boundary and cross.exit == "max_cg", (
        f"delta {d_mi:.4f} binds in BOTH norms on this fixture — it cannot show that the "
        "radius's units are the norm's"
    )

    # ---- 4: the euclidean spelling is bitwise the call that names no norm -------------
    for kw in (
        dict(max_cg=16, delta=1e9, forcing=1e-14),
        dict(max_cg=16, delta=d_eu, forcing=1e-14),
        dict(max_cg=16, delta=None, forcing=1e-14),
    ):
        a = steihaug_cg(norms.g, norms.ap, norms.m_apply, **kw)
        b = steihaug_cg(norms.g, norms.ap, norms.m_apply, **kw, norm="euclidean")
        assert np.array_equal(np.asarray(a.p), np.asarray(b.p)), kw
        assert np.array_equal(np.asarray(a.hp), np.asarray(b.hp)), kw
        assert (a.exit, a.n_applied, a.hit_boundary) == (b.exit, b.n_applied, b.hit_boundary), kw
    with pytest.raises(ValueError, match="norm must be one of"):
        steihaug_cg(norms.g, norms.ap, norms.m_apply, max_cg=2, delta=1.0, forcing=0.0, norm="T")
    assert set(TRUST_REGION_NORMS) == {"euclidean", "m_inverse"}
    assert int(norms.tr[0, norms.i_k]) == 0 and norms.tr[0, norms.i_pm] == 0.0


def _anisotropic_metric_fixture() -> types.SimpleNamespace:
    """Draw the region-norm fixture: a three-decade ``H`` and a poor, anisotropic ``M``.

    Returns:
        ``h``, ``m``, ``n``, ``rng``, by name.
    """
    rng = np.random.default_rng(59)
    n = 24
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * np.geomspace(1.0, 1.0e3, n)) @ q.T
    m = (q2 * np.geomspace(1.0, 1.0e-3, n)) @ q2.T
    return types.SimpleNamespace(h=h, m=m, n=n, rng=rng)


def _assert_the_m_inverse_recurrence_and_its_monotonicity(
    h: np.ndarray, m: np.ndarray, n: int, rng: np.random.Generator
) -> types.SimpleNamespace:
    """Assert the ``M^-1`` length recurrence against a dense ``M^-1``, and both norms' monotonicity.

    Args:
        h: The fixture's Hessian.
        m: Its metric.
        n: The dimension.
        rng: The fixture's random generator.

    Returns:
        ``ap``, ``g``, ``i_k``, ``i_pm``, ``m_apply``, ``m_inv``, ``p2``, ``pm``, ``tr``, by name.
    """
    import numpy as _np

    from jaxmali.optimize import CG_TRACE_COLUMNS, steihaug_cg

    m_inv = np.linalg.inv(m)
    g = jnp.asarray(rng.standard_normal(n))

    def m_apply(v: jax.Array) -> jax.Array:
        return jnp.asarray(m @ np.asarray(v))

    def ap(v: jax.Array) -> jax.Array:
        return jnp.asarray(h @ np.asarray(v))

    i_p2, i_pm, i_k = (CG_TRACE_COLUMNS.index(c) for c in ("p_norm", "p_m_inv", "n_cg"))

    # ---- 1 & 2: the recurrence against a dense M^-1, and the two norms' monotonicity
    long = steihaug_cg(g, ap, m_apply, max_cg=16, delta=1e9, forcing=1e-14)
    tr = np.asarray(long.trace)
    assert long.exit == "max_cg", long.exit
    for k in range(1, 17):
        short = steihaug_cg(g, ap, m_apply, max_cg=k, delta=1e9, forcing=1e-14)
        p = np.asarray(short.p)
        exact = float(_np.sqrt(p @ (m_inv @ p)))
        got = tr[k, i_pm]
        assert abs(got - exact) <= 1e-9 * exact, (k, got, exact)
    p2, pm = tr[:, i_p2], tr[:, i_pm]
    falls_2 = int((np.diff(p2) < 0).sum())
    falls_m = int((np.diff(pm) < 0).sum())
    print(
        f"\n  ||p||_2 FALLS on {falls_2} of {len(p2) - 1} steps (worst ratio "
        f"{float(np.min(p2[1:] / p2[:-1])):.4f}); ||p||_(M^-1) on {falls_m}"
    )
    assert falls_2 > 0, (
        "||p||_2 is monotone on this fixture — the row cannot show what the norm change "
        "is FOR; make M a worse preconditioner or H wider"
    )
    assert falls_m == 0, f"||p||_(M^-1) is not monotone: {pm.tolist()}"
    return types.SimpleNamespace(
        ap=ap, g=g, i_k=i_k, i_pm=i_pm, m_apply=m_apply, m_inv=m_inv, p2=p2, pm=pm, tr=tr
    )


def _lanczos_ritz(trace: Sequence) -> np.ndarray:
    """The Ritz values of the CG-Lanczos tridiagonal a trace carries, descending.

    Args:
        trace: A solve's trace, rows of `CG_TRACE_COLUMNS`.

    Returns:
        The tridiagonal's eigenvalues, largest first.
    """
    from jaxmali.optimize import CG_TRACE_COLUMNS

    tr = np.asarray(trace)
    rz, curv = tr[:, CG_TRACE_COLUMNS.index("rz")], tr[:, CG_TRACE_COLUMNS.index("curv")]
    m = int(np.sum(np.isfinite(curv[1:]) & np.isfinite(rz[:-1])))
    alpha = rz[:m] / curv[1 : m + 1]
    beta = rz[1 : m + 1] / rz[:m]
    t = np.diag(1.0 / alpha + np.concatenate([[0.0], beta[:-1] / alpha[:-1]]))
    off = np.sqrt(beta[:-1]) / alpha[:-1]
    t += np.diag(off, 1) + np.diag(off, -1)
    return np.sort(np.linalg.eigvalsh(t))[::-1]


#: per banked spectrum: the iteration by which plain CG must have lost orthogonality
#: (measured 17 prior / 11 late on seed 0) and the one by which re-orthogonalised CG must
#: reach plain's 25-iteration model decrease (measured 23 / 21)
_REORTH_CASES = {"prior": (20, 24), "late": (12, 22)}


@pytest.mark.parametrize("which", sorted(_REORTH_CASES))
def test_REORTHOGONALISED_CG_keeps_the_basis_ORTHOGONAL_and_none_is_UNCHANGED(which: str) -> None:
    """Re-orthogonalised CG keeps the basis orthogonal, and ``none`` is unchanged.

    **The loss of orthogonality's remedy.** A real inner solve loses global orthogonality early (the
    recorded Gram): the Lanczos tridiagonals carry the simple top eigenvalue more than once (Paige's
    ghosts), each copy CG iterations spent re-finding a direction it already had.
    ``cg_reorth="full"`` re-orthogonalises every new residual against the stored basis in the ``M``
    inner product. The pattern is the model stop's (a new spelling, the old one proven unchanged,
    the new one selectable). **The fixture is the banked spectrum, in both regimes**
    (`banked_spectra`; a hand-shaped leading gap is what makes ghosts form early): the prior's,
    smooth at 1.24x per rank, and the late field's, whose ~5.8x leading gap the descent passes
    through. Five clauses, under a non-identity ``M``:

    1. **Coverage, then the claim**: the plain recursion's Gram crosses 1e-3 by the case's iteration
       (asserted — a fixture that keeps its orthogonality could not show the remedy), and the
       re-orthogonalised basis stays at round-off through 30;
    2. **The ghost is gone**: the plain tridiagonal carries the (simple) top eigenvalue more than
       once; the re-orthogonalised one carries it once;
    3. **It buys iterations**: re-orthogonalised CG reaches the plain recursion's 25-iteration model
       decrease by the case's iteration (the product is what it saves);
    4. **The model column is still exact** against the dense ``H`` — ``H p`` is accumulated from
       ``H d``, which re-orthogonalising ``r`` does not touch;
    5. **``none`` is the default recursion, bitwise** — `steihaug_cg` with ``reorth=False`` and
       `fit_newton_cg(cg_reorth="none")` against the calls that name nothing; ``full`` reaches the
       loop; unknown spellings are refused by the loop and by `study.TrustRegionConfig`.

    Args:
        which: The banked spectrum, ``prior`` or ``late``.
    """
    from jaxmali.optimize import CG_TRACE_COLUMNS, steihaug_cg

    cg_runs = _run_plain_and_reorthogonalised_cg(which)
    copies_r = int(
        np.sum(np.abs(_lanczos_ritz(cg_runs.re.trace) - cg_runs.top) <= 1e-6 * cg_runs.top)
    )
    print(
        f"  copies of the top eigenvalue at 30 iterations: plain {cg_runs.copies_p}, re-orth "
        f"{copies_r}"
    )
    assert cg_runs.copies_p >= 2, f"no ghost in the plain tridiagonal ({cg_runs.copies_p})"
    assert copies_r == 1, f"the re-orthogonalised tridiagonal carries {copies_r} copies"
    # 3
    im = CG_TRACE_COLUMNS.index("model")
    qp, qr = np.asarray(cg_runs.plain.trace)[:, im], np.asarray(cg_runs.re.trace)[:, im]
    k_re = next(j for j in range(len(qr)) if qr[j] <= qp[25])
    print(f"  plain CG's 25-iteration model decrease: re-orthogonalised reaches it at {k_re}")
    assert k_re <= cg_runs.reach_by, k_re
    # 4
    for k in (10, 20, 30):
        short = steihaug_cg(
            cg_runs.g,
            cg_runs.ap,
            cg_runs.m_apply,
            max_cg=k,
            delta=1e12,
            forcing=1e-300,
            reorth=True,
        )
        p = np.asarray(short.p)
        exact = float(np.asarray(cg_runs.g) @ p + 0.5 * p @ (cg_runs.h @ p))
        assert abs(qr[k] - exact) <= 1e-10 * abs(exact), (k, qr[k], exact)
    # 5
    a = steihaug_cg(cg_runs.g, cg_runs.ap, cg_runs.m_apply, **cg_runs.kw)
    b = steihaug_cg(cg_runs.g, cg_runs.ap, cg_runs.m_apply, reorth=False, **cg_runs.kw)
    assert np.array_equal(np.asarray(a.p), np.asarray(b.p))
    assert np.array_equal(np.asarray(a.trace), np.asarray(b.trace), equal_nan=True)
    assert np.array_equal(np.asarray(a.p), np.asarray(cg_runs.plain.p)), (
        "recording moved the recursion"
    )
    _assert_the_loop_takes_cg_reorth(cg_runs.h, cg_runs.m_apply)


def _run_plain_and_reorthogonalised_cg(which: str) -> types.SimpleNamespace:
    """Run plain and re-orthogonalised CG on a banked spectrum; assert the loss and the remedy.

    Args:
        which: The banked spectrum, ``prior`` or ``late``.

    Returns:
        ``ap``, ``copies_p``, ``g``, ``h``, ``kw``, ``m_apply``, ``plain``, ``re``, ``reach_by``,
        ``top``, by name.
    """
    import banked_spectra as bs

    from jaxmali.optimize import CG_REORTHS, cg_gram, steihaug_cg

    assert CG_REORTHS == ("none", "full")
    h, mdiag, g = cast("tuple[Any, Any, Any]", bs.calibration_operator(which))
    g = jnp.asarray(g)
    top = float(bs.calibration_spectrum(which)[0])
    lost_by, reach_by = _REORTH_CASES[which]

    def ap(v: jax.Array) -> jax.Array:
        return jnp.asarray(h @ np.asarray(v))

    def m_apply(v: jax.Array) -> jax.Array:
        return jnp.asarray(mdiag * np.asarray(v))

    kw: _CgStops = dict(max_cg=30, delta=1e12, forcing=1e-300)
    b_plain: list = []
    b_re: list = []
    plain = steihaug_cg(g, ap, m_apply, basis=b_plain, **kw)
    re = steihaug_cg(g, ap, m_apply, basis=b_re, reorth=True, **kw)
    # 1
    off_p = np.abs(cg_gram(b_plain) - np.eye(len(b_plain)))
    off_r = np.abs(cg_gram(b_re) - np.eye(len(b_re)))
    lost = next(j for j in range(len(b_plain)) if off_p[:j, j].max(initial=0.0) > 1e-3)
    print(
        f"\n  [{which}] plain: orthogonality past 1e-3 at iteration {lost}; "
        f"re-orthogonalised: max {off_r.max():.1e} over {len(b_re)}"
    )
    assert lost <= lost_by, lost
    assert off_r.max() <= 1e-12, off_r.max()
    # 2 — copies of the simple top eigenvalue in each tridiagonal
    copies_p = int(np.sum(np.abs(_lanczos_ritz(plain.trace) - top) <= 1e-6 * top))
    return types.SimpleNamespace(
        ap=ap,
        copies_p=copies_p,
        g=g,
        h=h,
        kw=kw,
        m_apply=m_apply,
        plain=plain,
        re=re,
        reach_by=reach_by,
        top=top,
    )


def _assert_the_loop_takes_cg_reorth(
    h: np.ndarray, m_apply: Callable[[jax.Array], jax.Array]
) -> None:
    """Assert the loop takes ``cg_reorth``, and the loop and the config refuse unknown values.

    Args:
        h: The banked spectrum's Hessian.
        m_apply: Its preconditioner.
    """
    from jaxmali.inversion.study import TrustRegionConfig

    target = jnp.asarray(np.random.default_rng(3).standard_normal(h.shape[0])) * 1e-3

    def cost(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (jnp.asarray(h) @ r) + 0.05 * jnp.sum(jnp.cosh(0.3 * r))

    vg = jax.jit(jax.value_and_grad(cost))
    hv = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])
    lkw: _FitPreconditioned = dict(
        cost_fn=jax.jit(cost), precondition=m_apply, max_iters=3, max_cg=24, radius=1e6
    )
    z0 = jnp.zeros(h.shape[0])
    base = fit_newton_cg(vg, hv, z0, stall_window=0, **lkw)
    none = fit_newton_cg(vg, hv, z0, stall_window=0, cg_reorth="none", **lkw)
    full = fit_newton_cg(vg, hv, z0, stall_window=0, cg_reorth="full", **lkw)
    assert np.array_equal(np.asarray(base.controls), np.asarray(none.controls))
    assert np.array_equal(
        np.asarray(base.inner_trace), np.asarray(none.inner_trace), equal_nan=True
    )
    assert not np.array_equal(np.asarray(base.inner_trace), np.asarray(full.inner_trace)), (
        "`full` did not reach the loop"
    )
    with pytest.raises(ValueError, match="cg_reorth"):
        fit_newton_cg(vg, hv, z0, cg_reorth="partial", **lkw)
    assert TrustRegionConfig().cg_reorth == "none"
    with pytest.raises(ValueError, match="cg_reorth"):
        TrustRegionConfig(cg_reorth="partial")


def _inexact_newton_holds(res: FitResult, trials: list, sequence: str) -> list:
    """Read what ``inexact_newton`` must satisfy off a run's record and its trial costs.

    What `globalization="inexact_newton"` must satisfy on a run, read off its own record and the
    trial costs a wrapper saw, as defects: Armijo on every accepted step; each accepted ``alpha``
    the product of `inb_theta` over its failed trials; the forcing row the `ew_forcing` recurrence
    of the previous row's own columns; ``carried = 1 - alpha (1 - eta)``; and every forcing exit at
    the first CG iteration whose preconditioned relative residual is at most ``eta`` (the trace's
    ``rz``).

    Args:
        res: The run.
        trials: The trial costs a wrapper saw, in order.
        sequence: The run's Eisenstat–Walker sequence.

    Returns:
        The defects, one string each; empty where every clause holds.
    """
    from jaxmali.optimize import CG_EXITS, LINE_SEARCH_C1, ew_forcing, inb_theta

    cols = _inexact_newton_columns(res)
    cursor = 0
    prev = (None, None, None)
    for j, (row, frow) in enumerate(zip(cols.ls, cols.fo)):
        # the step's trials, in the order the wrapper saw them: the gradient's value after
        # each accepted step is not a trial (it comes through `value_and_grad`)
        n = int(row[cols.it])
        tv, cursor = trials[cursor : cursor + n], cursor + n
        alpha = 1.0
        for f_try in tv[:-1]:
            alpha *= inb_theta(cols.before[j], alpha * row[cols.isl], f_try)
        if alpha != row[cols.ia]:
            cols.out.append(
                f"step {j + 1}: alpha {row[cols.ia]!r} is not the INB product {alpha!r}"
            )
        if not tv[-1] < cols.before[j] + LINE_SEARCH_C1 * row[cols.ia] * row[cols.isl]:
            cols.out.append(f"step {j + 1}: Armijo fails at the accepted alpha")
        eta = ew_forcing(sequence, frow[cols.ig], *prev)[0]
        if eta != frow[cols.ie]:
            cols.out.append(
                f"step {j + 1}: eta {frow[cols.ie]!r} is not the EW recurrence's {eta!r}"
            )
        if frow[cols.ic] != 1.0 - row[cols.ia] * (1.0 - frow[cols.ie]):
            cols.out.append(f"step {j + 1}: carried {frow[cols.ic]!r} is not INB's update")
        prev = (frow[cols.ig], frow[cols.im], frow[cols.ic])
        # the preconditioned forcing test: the exit row is the first at or below eta
        k = j + 1
        rows = cols.tr[cols.tr[:, 0] == k]
        rz = rows[:, 1 + 2]
        rel = np.sqrt(rz / rz[0])
        forcing_tol = cols.inner[j][4]
        if abs(forcing_tol - frow[cols.ie] * frow[cols.ig]) > 1e-12 * forcing_tol:
            cols.out.append(f"step {k}: the solve ran at {forcing_tol!r}, not eta |g|_M")
        if CG_EXITS[int(cols.inner[j][2])] == "forcing":
            below = [i for i in range(1, len(rel)) if rel[i] <= frow[cols.ie]]
            if not below or below[0] != len(rel) - 1:
                cols.out.append(
                    f"step {k}: the forcing exit is not the first preconditioned crossing"
                )
    return cols.out


def _inexact_newton_columns(res: FitResult) -> types.SimpleNamespace:
    """Read an inexact Newton run's line-search, forcing, inner and trace records and columns.

    Args:
        res: The inexact Newton run.

    Returns:
        ``before``, ``fo``, ``ia``, ``ic``, ``ie``, ``ig``, ``im``, ``inner``, ``isl``, ``it``,
        ``ls``, ``out``, ``tr``, by name.
    """
    from jaxmali.optimize import FORCING_COLUMNS, LINE_SEARCH_COLUMNS

    out: list[Any] = []
    ls, fo = np.asarray(res.line_search), np.asarray(res.forcing)
    inner, tr = np.asarray(res.inner), np.asarray(res.inner_trace)
    ia, it, isl = (LINE_SEARCH_COLUMNS.index(c) for c in ("alpha", "trials", "slope"))
    ie, ig, im, ic = (FORCING_COLUMNS.index(c) for c in ("eta", "g_m", "model_m", "carried"))
    before = [c for _g, c in res.history]
    return types.SimpleNamespace(
        before=before,
        fo=fo,
        ia=ia,
        ic=ic,
        ie=ie,
        ig=ig,
        im=im,
        inner=inner,
        isl=isl,
        it=it,
        ls=ls,
        out=out,
        tr=tr,
    )


def test_INEXACT_NEWTON_is_EW_forcing_in_the_PRECONDITIONED_norm_with_INB_backtracking() -> None:
    """Inexact Newton is Eisenstat–Walker forcing in the preconditioned norm, EW96's backtracking.

    **The line-search inexact Newton method, as the literature states it.**
    ``globalization="inexact_newton"`` with an Eisenstat–Walker ``forcing`` (`FORCING_SEQUENCES`):
    the backtracking loop with the inner solve's forcing test in the preconditioned norm at EW96's
    term, and each failed trial cut by the safeguarded interpolation of EW96, Sec. 3.1. Seven
    clauses:

    1. **`ew_forcing` is EW96**, on literal inputs: η₀ = 1/2; Choice 1 (2.2) and Choice 2 (2.6) at
       both parameterizations; each safeguard of EW96, Sec. 2.1, applied above 0.1 and not below;
       η_max 0.9;
    2. **`inb_theta` is EW96's, Sec. 3.1**: the quadratic's minimiser inside ``[1/10, 1/2]``,
       clipped at either end, and an unevaluable trial (``+inf``, NaN) at the lower safeguard;
    3. **The loop runs both, on a twin with a diagonal preconditioner** (a scalar one makes the two
       norms proportional and the norm clause blind), for all three sequences: every accepted
       ``alpha`` is the inb product over the trials the loop evaluated, Armijo holds, every forcing
       row is the ew recurrence of the previous row's own columns, the carried term is inb's update,
       and every forcing exit is the first preconditioned crossing of ``eta``
       (`_inexact_newton_holds`) — with a backtrack interpolated strictly inside the safeguards, an
       active safeguard floor and the η_max cap each seen at least once;
    4. **The norm is live**: at least one forcing exit comes where the euclidean relative residual
       still exceeds ``eta``. Negative control: the solve forced to the Euclidean test (injection
       asserted to have landed) moves the path and breaks clause 3's crossing predicate;
    5. **The region's cells are inert** — ``radius``, ``region_norm``, ``hybrid_length``,
       ``resolve_products``, ``cg_forcing`` and ``cg_forcing_ref`` changed together: bitwise;
    6. **A refused trial takes the lower safeguard**, and negative curvature at the first CG
       iteration bails to the preconditioned steepest-descent step (N&W Alg. 7.1);
    7. the pairing is refused both ways and ``column`` is the loop's default.
    """
    import inspect

    from jaxmali.optimize import CG_EXITS, FORCING_SEQUENCES, GLOBALIZATIONS, INB_THETA_MIN

    # 1 — literal inputs, EW96's formulas written out here (an independent transcription)
    _assert_ew_forcing_and_inb_theta_on_literal_inputs()

    # 3 — the twin, preconditioned by a diagonal spread over a decade, from four units out: the
    # setting where all three sequences backtrack with an interior theta and take a forcing exit
    # the Euclidean test would not (probed over spreads 1/3-1/100 and starts 2-4)
    vg, hv, kw, z0 = rejecting_twin()
    z0 = jnp.zeros(z0.size) + 4.0
    m_diag = jnp.asarray(np.geomspace(0.1, 1.0, z0.size))
    kw = {**kw, "precondition": lambda v, d=m_diag: v * d}

    inexact = _run_inexact_newton_under_each_sequence(hv, kw, vg, z0)

    # 5
    res1 = inexact.runs["ew1"][0]
    moved = fit_newton_cg(
        vg,
        hv,
        z0,
        globalization="inexact_newton",
        forcing="ew1",
        **{
            **kw,
            "radius": 0.01,
            "hybrid_length": "tiers",
            "cg_forcing": 0.1,
            "cg_forcing_ref": "predicted",
        },
        region_norm="m_inverse",
        resolve_products="recorded",
    )
    assert moved.history == res1.history
    assert np.array_equal(np.asarray(moved.controls), np.asarray(res1.controls))

    # 6 — every point more than 0.5 from the start is refused, so the first trial is
    refused = [0]

    def refusing(z: jax.Array, _c: Callable = kw["cost_fn"]) -> float | jax.Array:
        if float(jnp.linalg.norm(z - z0)) > 0.5:
            refused[0] += 1
            return float("inf")
        return _c(z)

    cut = fit_newton_cg(
        vg,
        hv,
        z0,
        globalization="inexact_newton",
        forcing="ew2",
        **{**kw, "cost_fn": refusing, "max_iters": 1},
    )
    assert refused[0] >= 1 and cut.line_search[0][inexact.ia] <= INB_THETA_MIN ** refused[0]
    assert float(jnp.linalg.norm(cut.controls - z0)) <= 0.5 and cut.cost < float(vg(z0)[0])
    n = 6
    h = jnp.asarray(np.diag([-1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    b = jnp.asarray(np.array([1.0, 0.1, 0.1, 0.1, 0.1, 0.1]))

    def quad(z: jax.Array) -> jax.Array:
        return 0.5 * z @ (h @ z) - b @ z + 0.25 * jnp.sum(z**4)

    nc = fit_newton_cg(
        jax.jit(jax.value_and_grad(quad)),
        jax.jit(lambda z, v: jax.jvp(jax.grad(quad), (z,), (v,))[1]),
        jnp.zeros(n),
        cost_fn=jax.jit(quad),
        globalization="inexact_newton",
        forcing="ew1",
        max_iters=1,
        max_cg=5,
        stall_window=0,
    )
    assert nc.n_neg_curvature == 1 and CG_EXITS[int(nc.inner[0][2])] == "negative_curvature"
    assert np.allclose(np.asarray(nc.controls), np.asarray(b) * nc.line_search[0][inexact.ia])

    # 7
    assert GLOBALIZATIONS == (
        "trust_region",
        "line_search",
        "inexact_newton",
        "trpo",
        "trpo_capped",
    )
    assert FORCING_SEQUENCES == ("column", "ew1", "ew2", "ew2_square")
    assert inspect.signature(fit_newton_cg).parameters["forcing"].default == "column"
    for bad in (
        dict(globalization="inexact_newton"),
        dict(globalization="line_search", forcing="ew1"),
        dict(forcing="ew2"),
        dict(forcing="choice3"),
    ):
        with pytest.raises(ValueError, match="forcing"):
            fit_newton_cg(vg, hv, z0, max_iters=1, **cast("dict[str, Any]", bad))


def _assert_ew_forcing_and_inb_theta_on_literal_inputs() -> None:
    """Assert `ew_forcing` and `inb_theta` against EW96's formulas on literal inputs."""
    from jaxmali.optimize import EW_ETA_MAX, INB_THETA_MAX, INB_THETA_MIN, ew_forcing, inb_theta

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    for seq in ("ew1", "ew2", "ew2_square"):
        assert ew_forcing(seq, 3.0, None, None, None) == (0.5, 0.5, 0.0)
    assert ew_forcing("ew1", 3.0, 4.0, 2.5, 0.2) == (0.125, 0.125, 0.0)  # 0.2^phi = 0.074 < .1
    eta, raw, floor = ew_forcing("ew1", 3.0, 4.0, 2.5, 0.8)
    assert (raw, floor) == (0.125, 0.8**phi) and eta == 0.8**phi  # the safeguard wins
    eta, raw, floor = ew_forcing("ew2", 3.0, 4.0, None, 0.2)
    assert raw == 0.75**phi and floor == 0.0 and eta == raw
    eta, raw, floor = ew_forcing("ew2_square", 3.0, 4.0, None, 0.8)
    assert raw == 0.9 * 0.75**2 and floor == 0.9 * 0.8**2 and eta == floor
    assert ew_forcing("ew2", 5.0, 4.0, None, 0.1)[0] == EW_ETA_MAX == 0.9  # a rising gradient
    # 2
    assert inb_theta(0.0, -1.0, 1.0 / 0.6 - 1.0) == pytest.approx(0.3, rel=1e-15)
    assert inb_theta(0.0, -1.0, 9.0) == INB_THETA_MIN == 0.1  # minimiser 0.05
    assert inb_theta(0.0, -1.0, -0.3) == INB_THETA_MAX == 0.5  # minimiser 0.71
    assert inb_theta(0.0, -1.0, math.inf) == inb_theta(0.0, -1.0, math.nan) == INB_THETA_MIN


def _run_inexact_newton_under_each_sequence(
    hv: Callable, kw: dict, vg: Callable, z0: jax.Array
) -> types.SimpleNamespace:
    """Run inexact Newton under each sequence; assert its record and that the norm is live.

    Args:
        hv: The rejecting twin's Newton product.
        kw: The loop's options, a diagonal preconditioner among them.
        vg: The rejecting twin's value and gradient.
        z0: The start, four units out.

    Returns:
        ``ia``, ``runs``, by name.
    """
    import jaxmali.optimize as opt
    from jaxmali.optimize import (
        CG_EXITS,
        EW_ETA_MAX,
        FORCING_COLUMNS,
        INB_THETA_MAX,
        INB_THETA_MIN,
        LINE_SEARCH_COLUMNS,
    )

    def recorded(cost: Callable) -> tuple[Callable, list]:
        seen: list = []

        def f(z: jax.Array) -> float:
            v = float(cost(z))
            seen.append(v)
            return v

        return f, seen

    runs = {}
    for seq in ("ew1", "ew2", "ew2_square"):
        cost, seen = recorded(kw["cost_fn"])
        res = fit_newton_cg(
            vg, hv, z0, globalization="inexact_newton", forcing=seq, **{**kw, "cost_fn": cost}
        )
        assert _inexact_newton_holds(res, seen, seq) == [], seq
        assert np.asarray(res.forcing).shape == (len(res.line_search), len(FORCING_COLUMNS))
        runs[seq] = (res, seen)
    fo = np.vstack([np.asarray(r.forcing) for r, _ in runs.values()])
    ls = np.vstack([np.asarray(r.line_search) for r, _ in runs.values()])
    ie, iraw, ifl = (FORCING_COLUMNS.index(c) for c in ("eta", "raw", "floor"))
    assert np.any((fo[:, ifl] > 0.0) & (fo[:, ie] > fo[:, iraw])), "no safeguard ever fired"
    assert np.any(fo[:, ie] == EW_ETA_MAX), "the eta_max cap never bound"
    # a backtrack whose single interpolation landed strictly inside the safeguards
    ia, it = LINE_SEARCH_COLUMNS.index("alpha"), LINE_SEARCH_COLUMNS.index("trials")
    two = ls[ls[:, it] == 2]
    assert np.any((two[:, ia] > INB_THETA_MIN) & (two[:, ia] < INB_THETA_MAX)), ls[:, [ia, it]]
    print(
        "\n  inexact Newton: "
        + "; ".join(
            f"{s} {r.n_grad} gradients / {r.n_hvp} products / {len(seen)} costs, "
            f"stopped {r.stopped}"
            for s, (r, seen) in runs.items()
        )
    )

    # 4 — the norm is live: a forcing exit the Euclidean test would not have taken there
    def euclidean_misses(res: FitResult) -> int:
        inner, tr, fr = np.asarray(res.inner), np.asarray(res.inner_trace), np.asarray(res.forcing)
        n = 0
        for j, row in enumerate(inner[: len(fr)]):
            if CG_EXITS[int(row[2])] == "forcing":
                rows = tr[tr[:, 0] == j + 1]
                n += rows[-1, 2] / rows[0, 2] > fr[j][ie]  # r_norm / |g| at the exit
        return n

    assert sum(euclidean_misses(r) for r, _ in runs.values()) >= 1
    real = opt.steihaug_cg
    landed = [0]

    def euclidean_only(*a: object, **k: object) -> CGSolve:
        landed[0] += k.get("forcing_norm") == "preconditioned"
        return real(*cast("Any", a), **cast("dict[str, Any]", {**k, "forcing_norm": "euclidean"}))

    try:
        opt.steihaug_cg = euclidean_only
        cost, seen = recorded(kw["cost_fn"])
        blind = fit_newton_cg(
            vg, hv, z0, globalization="inexact_newton", forcing="ew1", **{**kw, "cost_fn": cost}
        )
    finally:
        opt.steihaug_cg = real
    assert landed[0] > 0, "the injection did not land"
    assert blind.history != runs["ew1"][0].history, "NC did not FIRE: the norm moved nothing"
    assert _inexact_newton_holds(blind, seen, "ew1") != [], "NC: the clause is blind"
    return types.SimpleNamespace(ia=ia, runs=runs)
