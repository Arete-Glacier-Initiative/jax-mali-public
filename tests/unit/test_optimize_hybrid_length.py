"""Gate the hybrid budget's fallback and the continuous length rule on analytic problems."""

import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.optimize import (
    CGSolve,
    FitResult,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _FitHybrid = TypedDict(
        "_FitHybrid",
        {
            "cg_budget": str,
            "cg_forcing": float,
            "hybrid_length": str,
            "max_cg": int,
            "max_iters": int,
        },
    )
    _FitForced = TypedDict(
        "_FitForced", {"cg_forcing": float, "max_cg": int, "max_iters": int, "radius": float}
    )
    _CgStops = TypedDict("_CgStops", {"delta": float | None, "forcing": float, "max_cg": int})
    _CgRegion = TypedDict("_CgRegion", {"delta": float | None, "forcing": float})


def _source_at(sha: str, path: str) -> str:
    """Read a file at a commit, as banked for the pre-fix arms.

    Args:
        sha: The commit.
        path: The file's path in the repository.

    Returns:
        The file's text at ``sha``.
    """
    return (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / sha
        / f"{path}.txt"
    ).read_text()


def _optimizer_at(sha: str) -> types.ModuleType:
    """Load `src/jaxmali/optimize.py` at a commit, as banked, into a fresh module.

    It imports only the standard library, jax, numpy and optax.

    Args:
        sha: The commit.

    Returns:
        The module.
    """
    import sys
    import types

    src = _source_at(sha, "src/jaxmali/optimize.py")
    name = f"_jaxmali_optimize_at_{sha}"
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(src, f"{sha}:src/jaxmali/optimize.py", "exec"), mod.__dict__)
    return mod


def test_the_HYBRID_budget_FALLS_BACK_to_the_cap_iterate_where_INDEFINITENESS_shows_past_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the cap the hybrid budget falls back to the cap iterate where indefiniteness shows.

    The hybrid budget's fallback, `fast`, 0 solves. Past the cap the ``hybrid`` solve forms
    directions the ``fixed`` solve never did, so an indefinite model can show there; the step there
    is the cap iterate (``fixed``'s, bitwise), exit ``fallback``, counted. The reference for every
    "unchanged" clause is the pre-fix `optimize.py`, loaded from git (`_optimizer_at`: the pre-fix
    code, not a transcription).

    1. The hard limit: positive-definite operators (the `fast` fixture's spectrum and 24
       non-symmetric operators the hybrid step solves, an inexact product's shape) give ``p``,
       ``H p``, the exit, the product count and the trace bitwise the pre-fix solve's under both
       budgets, and `fit_newton_cg(cg_budget="hybrid")` on a convex problem its whole history and
       inner record. No Gauss–Newton step moves.
    2. Curvature past the cap: `h_neg2`'s negative curvature arrives at iteration 11; with the cap
       at 8, 9 or 10 the solve returns ``fallback`` with ``p`` and ``H p`` bitwise the ``fixed``
       solve's at that cap. The pre-fix solve walks the negative direction to the boundary from the
       post-cap iterate instead: a different step.
    3. A projected refusal: a non-symmetric operator whose every recorded curvature is positive and
       whose symmetrised projection is indefinite (found by search) returns ``fallback`` with no
       negative curvature counted, bitwise ``fixed``'s cap step. The pre-fix solve raises the
       refusal out of the solve.
    4. The loop: `fit_newton_cg` under ``hybrid`` meets (2) on its first step, records exit
       ``fallback`` and scores the step ``fixed`` scores: the same predicted decrease and the same
       ratio, bitwise.
    5. Negative control: `krylov_hybrid_step`'s refusal re-raised as a plain `ValueError` (so the
       catch no longer matches it): clause 3 raises.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import jaxmali.optimize as opt

    fallback = _hybrid_fallback_fixture()
    for seed in range(40):
        r = np.random.default_rng(seed)
        qq, _ = np.linalg.qr(r.standard_normal((10, 10)))
        s = (qq * np.geomspace(1.0, 50.0, 10)) @ qq.T
        kk = r.standard_normal((10, 10))
        fallback.pd_cases.append(
            (s + 0.15 * (kk - kk.T), jnp.asarray(r.standard_normal(10)), lambda v: v, {})
        )
    n_hybrid = 0
    for h, gg, ma, kw in fallback.pd_cases:
        kw = {"max_cg": 4, "delta": 1e6, "forcing": 1e-14, **kw}
        for budget in ("fixed", "hybrid"):
            a = opt.steihaug_cg(gg, fallback.ap(h), ma, budget=budget, **kw)
            b = fallback.old._steihaug_cg(gg, fallback.ap(h), ma, budget=budget, **kw)
            assert fallback.same(a, b)
            assert np.array_equal(np.asarray(a.trace), np.asarray(b.trace), equal_nan=True)
            n_hybrid += a.exit == "hybrid"
    assert n_hybrid >= 24, f"coverage: only {n_hybrid} hybrid subspace steps compared"

    _assert_the_hybrid_loop_is_the_pre_fix_loop(fallback.g, fallback.h_pd, fallback.n, fallback.old)

    # 2 — curvature past the cap
    h_neg2 = (
        fallback.h_pd
        - 2.0 * np.outer(fallback.q[:, 0], fallback.q[:, 0])
        - 3.0 * np.outer(fallback.q[:, 1], fallback.q[:, 1])
    )
    h_ns, r = _assert_curvature_past_the_cap_falls_back(
        fallback.ap, fallback.g, h_neg2, fallback.m_apply, fallback.old
    )
    g_ns = jnp.asarray(r.standard_normal(10))
    kw3 = _assert_a_projected_refusal_falls_back(fallback.ap, g_ns, h_ns)
    with pytest.raises(ValueError, match="not positive"):
        fallback.old._steihaug_cg(g_ns, fallback.ap(h_ns), lambda v: v, budget="hybrid", **kw3)

    # 4 — the loop
    _score_the_fallback_then_unmatch_the_refusal(fallback.g, h_neg2, monkeypatch, fallback.n)
    with pytest.raises(ValueError, match="not positive"):
        opt.steihaug_cg(g_ns, fallback.ap(h_ns), lambda v: v, budget="hybrid", **kw3)


def _hybrid_fallback_fixture() -> types.SimpleNamespace:
    """Build the fallback row's fixture: the pre-fix optimizer, the operators, the comparison.

    Returns:
        ``ap``, ``g``, ``h_pd``, ``m_apply``, ``n``, ``old``, ``pd_cases``, ``q``, ``same``, by
        name.
    """
    old = _optimizer_at("b04d120")
    rng = np.random.default_rng(5)
    n = 24
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h_pd = (q * np.geomspace(1.0, 400.0, n)) @ q.T
    g = jnp.asarray(rng.standard_normal(n))

    def m_apply(v: jax.Array) -> jax.Array:
        return v / 3.0

    def ap(h: np.ndarray) -> Callable[[jax.Array], jax.Array]:
        return lambda v: jnp.asarray(h @ np.asarray(v))

    def same(a: CGSolve, b: CGSolve) -> bool:
        return (
            np.array_equal(np.asarray(a.p), np.asarray(b.p))
            and np.array_equal(np.asarray(a.hp), np.asarray(b.hp))
            and (a.exit, a.n_applied, a.n_negative_curvature, a.hit_boundary)
            == (b.exit, b.n_applied, b.n_negative_curvature, b.hit_boundary)
        )

    # 1 — the hard limit
    pd_cases = [
        (h_pd, g, m_apply, dict(max_cg=5, delta=1e9, forcing=1e-14)),
        (h_pd, g, m_apply, dict(max_cg=5, delta=0.3, forcing=1e-14)),
        (h_pd, g, m_apply, dict(max_cg=8, delta=1e9, forcing=1e-3, norm="m_inverse")),
    ]
    return types.SimpleNamespace(
        ap=ap, g=g, h_pd=h_pd, m_apply=m_apply, n=n, old=old, pd_cases=pd_cases, q=q, same=same
    )


def _assert_the_hybrid_loop_is_the_pre_fix_loop(
    g: jax.Array, h_pd: np.ndarray, n: int, old: types.ModuleType
) -> None:
    """Assert the loop under ``hybrid`` is the pre-fix loop on a convex problem.

    Args:
        g: The quadratic's linear term.
        h_pd: Its positive-definite Hessian.
        n: The dimension.
        old: The pre-fix optimizer module.
    """
    import jaxmali.optimize as opt

    def vg(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        return 0.5 * z @ jnp.asarray(h_pd) @ z + g @ z, jnp.asarray(h_pd) @ z + g

    def hv(z: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.asarray(h_pd) @ v

    lkw: _FitHybrid = dict(
        max_iters=6, max_cg=4, cg_forcing=1e-9, cg_budget="hybrid", hybrid_length="growth"
    )
    ra = opt.fit_newton_cg(vg, hv, jnp.zeros(n), **lkw)
    rb = old.fit_newton_cg(vg, hv, jnp.zeros(n), **lkw)
    assert (
        np.array_equal(np.asarray(ra.controls), np.asarray(rb.controls))
        and ra.history == rb.history
    )
    # every column but the last, the inner solve's wall
    assert np.array_equal(np.asarray(ra.inner)[:, :-1], np.asarray(rb.inner)[:, :-1])
    assert CG_EXITS_HYBRID in {int(r[2]) for r in ra.inner}, "coverage: no hybrid step in the loop"


def _assert_curvature_past_the_cap_falls_back(
    ap: Callable[[np.ndarray], Callable[[jax.Array], jax.Array]],
    g: jax.Array,
    h_neg2: np.ndarray,
    m_apply: Callable[[jax.Array], jax.Array],
    old: types.ModuleType,
) -> tuple:
    """Assert curvature past the cap falls back to the cap iterate; build a non-symmetric one.

    Args:
        ap: Builds the product of a dense operator.
        g: The gradient.
        h_neg2: The operator whose negative curvature arrives at iteration 11.
        m_apply: The preconditioner.
        old: The pre-fix optimizer module.

    Returns:
        ``(h_ns, r)``.
    """
    import jaxmali.optimize as opt

    kw: _CgRegion = dict(delta=1e3, forcing=1e-14)
    first = opt.steihaug_cg(g, ap(h_neg2), m_apply, max_cg=50, **kw)
    assert (first.exit, first.n_applied) == ("negative_curvature", 11), (
        first.exit,
        first.n_applied,
    )
    for cap in (8, 9, 10):
        hyb = opt.steihaug_cg(g, ap(h_neg2), m_apply, max_cg=cap, budget="hybrid", **kw)
        fix = opt.steihaug_cg(g, ap(h_neg2), m_apply, max_cg=cap, budget="fixed", **kw)
        assert (hyb.exit, hyb.n_applied, hyb.n_negative_curvature) == ("fallback", 11, 1)
        assert not hyb.hit_boundary and fix.exit == "max_cg"
        assert np.array_equal(np.asarray(hyb.p), np.asarray(fix.p))
        assert np.array_equal(np.asarray(hyb.hp), np.asarray(fix.hp))
        pre = old._steihaug_cg(g, ap(h_neg2), m_apply, max_cg=cap, budget="hybrid", **kw)
        assert pre.exit == "negative_curvature" and not np.array_equal(
            np.asarray(pre.p), np.asarray(fix.p)
        ), "RED ON b04d120: the pre-fix solve walked from the post-cap iterate"

    # 3 — a projected refusal
    r = np.random.default_rng(6)
    qq, _ = np.linalg.qr(r.standard_normal((10, 10)))
    ev = np.geomspace(1.0, 50.0, 10)
    ev[0] = -0.3
    h_ns = (qq * ev) @ qq.T
    kk = r.standard_normal((10, 10))
    h_ns = h_ns + 0.3 * (kk - kk.T) / 2.0
    return h_ns, r


def _assert_a_projected_refusal_falls_back(
    ap: Callable[[np.ndarray], Callable[[jax.Array], jax.Array]], g_ns: jax.Array, h_ns: np.ndarray
) -> "_CgStops":
    """Assert a projected refusal falls back to the cap step with no negative curvature counted.

    Args:
        ap: Builds the product of a dense operator.
        g_ns: The gradient.
        h_ns: The non-symmetric operator with an indefinite projection.

    Returns:
        The solve's options, which the pre-fix solve's control reuses.
    """
    import jaxmali.optimize as opt

    kw3: _CgStops = dict(max_cg=4, delta=1e6, forcing=1e-14)
    hyb = opt.steihaug_cg(g_ns, ap(h_ns), lambda v: v, budget="hybrid", **kw3)
    fix = opt.steihaug_cg(g_ns, ap(h_ns), lambda v: v, budget="fixed", **kw3)
    assert (hyb.exit, hyb.n_negative_curvature) == ("fallback", 0), (
        hyb.exit,
        hyb.n_negative_curvature,
    )
    assert hyb.n_applied == int(np.floor(opt.CG_BUDGET_CEILING * 4))
    assert np.array_equal(np.asarray(hyb.p), np.asarray(fix.p))
    assert np.array_equal(np.asarray(hyb.hp), np.asarray(fix.hp))
    return kw3


def _score_the_fallback_then_unmatch_the_refusal(
    g: jax.Array, h_neg2: np.ndarray, monkeypatch: pytest.MonkeyPatch, n: int
) -> None:
    """Assert the loop scores the fallback as ``fixed`` does; then unmatch the refusal's type.

    Args:
        g: The quadratic's linear term.
        h_neg2: The operator whose negative curvature arrives at iteration 11.
        monkeypatch: Installs the negative control's refusal.
        n: The dimension.
    """
    import jaxmali.optimize as opt

    def vg2(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        return 0.5 * z @ jnp.asarray(h_neg2) @ z + g @ z, jnp.asarray(h_neg2) @ z + g

    def hv2(z: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.asarray(h_neg2) @ v

    lkw2: _FitForced = dict(max_iters=1, max_cg=8, cg_forcing=1e-14, radius=1e3)
    rh = opt.fit_newton_cg(vg2, hv2, jnp.zeros(n), cg_budget="hybrid", **lkw2)
    rf = opt.fit_newton_cg(vg2, hv2, jnp.zeros(n), cg_budget="fixed", **lkw2)
    ic = list(opt.NEWTON_CG_INNER_COLUMNS)
    (row_h,), (row_f,) = np.asarray(rh.inner), np.asarray(rf.inner)
    assert opt.CG_EXITS[int(row_h[ic.index("exit")])] == "fallback"
    for col in ("predicted", "rho", "accepted"):
        assert row_h[ic.index(col)] == row_f[ic.index(col)], col
    assert np.array_equal(np.asarray(rh.controls), np.asarray(rf.controls))

    # 5 — negative control: the refusal no longer the type the catch matches
    real = opt.krylov_hybrid_step

    def plain(*a: object, **k: object) -> object:
        try:
            return real(*cast("Any", a), **cast("dict[str, Any]", k))
        except opt.IndefiniteSubspace as e:
            raise ValueError(str(e)) from None

    monkeypatch.setattr(opt, "krylov_hybrid_step", plain)


#: the ``hybrid`` exit's index in `optimize.CG_EXITS` (the loop's inner record stores the index)
CG_EXITS_HYBRID = 5


def test_the_CONTINUOUS_length_rule_REDUCES_to_the_four_tiers_and_removes_their_cliff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The continuous length rule reduces to the four tiers and removes their cliff.

    **The hybrid length without a cliff.** `HYBRID_LENGTH_UPDATE`'s table jumps at its thresholds:
    two solves whose ρ straddle 0.9 by a ~1e-9 product difference double one length and keep the
    other, a factor of two from rounding. `HYBRID_LENGTH_RULES` ramps the table's jumps. Five
    clauses:

    1. **``tiers`` is the table, bitwise** — the default, the explicit spelling and every ramp
       fraction 0 give the table's factor at every ρ, thresholds included;
    2. **The limit** — as every ramp fraction goes to 0 each rule goes to the table at every ρ off
       the three thresholds, and at the thresholds themselves it takes the band below (the ramp
       starts there: that is the form the gate's contract fixes, (4));
    3. **Continuity** — ``continuous`` and ``growth`` move by at most 10 x delta ρ (the steepest
       ramp: 1.0 over 0.1) on a dense grid, where the table jumps by 1.0; the checker is shown to
       fire on the table (negative control, in the row). ``continuous`` is monotone, never above the
       table, and equal to it on both flat ends; ``growth`` is the table below 0.9;
    4. **The gate's contract** — just above the growth threshold the factor is the band below's plus
       O(delta ρ): at ρ = 0.9 + 6e-3 it is 1.06; a ramp centred on 0.9 would read ~1.5 there, which
       is why the ramps start at their thresholds;
    5. **The loop takes it** — a spy on `hybrid_next_length` sees the selected rule on every hybrid
       exit; on the banked late spectrum with a sextic the product drops (cap 4), ``growth`` is
       ``tiers`` bitwise until the first step whose target binds after a ρ in (0.9, 1), and
       ``continuous`` departs at the first binding step after a ρ in a shrink band — each target the
       rule's factor x the achieved length; unknown spellings are refused by the loop, the rule and
       `study.TrustRegionConfig`.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import banked_spectra as bs

    from jaxmali.inversion.study import TrustRegionConfig
    from jaxmali.optimize import (
        CG_EXITS,
        HYBRID_LENGTH_EXACT,
        HYBRID_LENGTH_RULES,
        fit_newton_cg,
        hybrid_length_factor,
        hybrid_next_length,
    )

    length_table = _hybrid_length_table()
    for r in length_table.grid:
        _assert_tiers_is_the_table_at(r, length_table.tab)
    # 2 — the limit, off the thresholds and on them
    for name, ramp in HYBRID_LENGTH_RULES.items():
        eps = 1e-9
        small = tuple(eps * w for w in ramp)
        for r in length_table.grid:
            r = float(r)
            if min(abs(r - t) for t in length_table.table) > 1e-6:
                assert hybrid_length_factor(
                    r, cast("tuple[float, float, float]", small)
                ) == length_table.tab(r), (name, r)
        for t in length_table.table:
            below = length_table.tab(float(np.nextafter(t, -np.inf)))
            w = ramp[length_table.table.index(t)]
            assert hybrid_length_factor(t, cast("tuple[float, float, float]", small)) == (
                below if w else length_table.tab(t)
            ), (
                name,
                t,
            )

    # 3 — continuity, with the checker fired on the table first
    _assert_the_ramps_are_continuous(length_table.grid, length_table.tab)
    c = np.array(
        [
            hybrid_length_factor(float(r), HYBRID_LENGTH_RULES["continuous"])
            for r in length_table.grid
        ]
    )
    t_all = np.array([length_table.tab(float(r)) for r in length_table.grid])
    order = np.argsort(length_table.grid)
    assert np.all(np.diff(c[order]) >= 0.0), "continuous is not monotone"
    assert np.all(c <= t_all), "continuous grows a length the table would not"
    assert np.all(c[length_table.grid <= 0.25] == 0.25) and np.all(
        c[length_table.grid >= HYBRID_LENGTH_EXACT] == 2.0
    )
    for r in length_table.grid[length_table.grid < 0.9]:
        assert hybrid_length_factor(float(r), HYBRID_LENGTH_RULES["growth"]) == length_table.tab(
            float(r)
        )
    # 4 — the contract, 6e-3 above the growth threshold
    for name in ("continuous", "growth"):
        f = hybrid_length_factor(0.906, HYBRID_LENGTH_RULES[name])
        assert abs(f - 1.06) <= 1e-12 and f < 1.37, (name, f)
    assert length_table.tab(0.906) == 2.0 > 1.37
    # 5 — the loop
    h, md, g = bs.calibration_operator("late", 0)
    sextic = _run_the_sextic_loop_under_each_rule(g, h, md, monkeypatch)
    for n, (res, calls) in sextic.runs.items():
        assert calls and {c[2] for c in calls} == {n}, (n, calls)
        exits = [CG_EXITS[int(r[sextic.ic.index("exit")])] for r in np.asarray(res.inner)]
        assert exits.count("hybrid") == len(calls) == 5, (n, exits)
    # where each rule parts from the table: the first update whose factor differs
    _assert_where_each_rule_parts_from_the_table(
        sextic.calls_t, sextic.runs, length_table.tab, sextic.tiers
    )
    with pytest.raises(ValueError, match="hybrid_length"):
        fit_newton_cg(
            sextic.vg, sextic.hv, jnp.zeros(h.shape[0]), hybrid_length="smooth", max_iters=1
        )
    with pytest.raises(ValueError, match="hybrid_length"):
        hybrid_next_length(1.0, 0.5, "smooth")
    # The default: `growth` for the configured inner solve; `tiers` (the replaced spelling, clause
    # 1's bitwise table) stays selectable, and the loop's own default stays `tiers` (its bitwise
    # spelling, as `cg_budget` stays `fixed`)
    assert TrustRegionConfig().hybrid_length == "growth"
    assert TrustRegionConfig(hybrid_length="tiers").hybrid_length == "tiers"
    with pytest.raises(ValueError, match="hybrid_length"):
        TrustRegionConfig(hybrid_length="smooth")


def _hybrid_length_table() -> types.SimpleNamespace:
    """Build the length table's thresholds, a dense grid over them and the table's factor.

    Returns:
        ``grid``, ``tab``, ``table``, by name.
    """
    from jaxmali.optimize import (
        HYBRID_LENGTH_EXACT,
        HYBRID_LENGTH_RULES,
        HYBRID_LENGTH_UPDATE,
        fit_newton_cg,
        hybrid_next_length,
    )

    assert tuple(HYBRID_LENGTH_RULES) == ("tiers", "continuous", "growth")
    assert HYBRID_LENGTH_EXACT == 1.0
    table = sorted(t for t, _f in HYBRID_LENGTH_UPDATE if t > -np.inf)  # ascending, as ramps are
    grid = np.concatenate([np.linspace(-2.0, 2.0, 40001), table, np.nextafter(table, -np.inf)])

    def tab(r: float) -> float:
        return next(f for t, f in HYBRID_LENGTH_UPDATE if r >= t)

    # 1
    import inspect

    assert inspect.signature(fit_newton_cg).parameters["hybrid_length"].default == "tiers"
    assert inspect.signature(hybrid_next_length).parameters["rule"].default == "tiers"
    return types.SimpleNamespace(grid=grid, tab=tab, table=table)


def _assert_tiers_is_the_table_at(r: float, tab: Callable[[float], float]) -> None:
    """Assert ``tiers`` and every zero ramp give the table's factor at one ratio.

    Args:
        r: The ratio ρ.
        tab: The table's factor at a ratio.
    """
    from jaxmali.optimize import hybrid_length_factor, hybrid_next_length

    want = tab(float(r))
    assert hybrid_next_length(1.0, float(r)) == want
    assert hybrid_next_length(1.0, float(r), "tiers") == want
    assert hybrid_length_factor(float(r), (0.0, 0.0, 0.0)) == want


def _assert_the_ramps_are_continuous(grid: np.ndarray, tab: Callable[[float], float]) -> None:
    """Assert the ramped rules are continuous, the checker first fired on the table's jumps.

    Args:
        grid: The dense grid of ratios, its first 40,001 evenly spaced.
        tab: The table's factor at a ratio.
    """
    from jaxmali.optimize import HYBRID_LENGTH_RULES, hybrid_length_factor

    def max_slope(f: Callable[[float], float], lo: float = -np.inf) -> float:
        x = grid[:40001][grid[:40001] >= lo]
        vals = np.array([f(float(r)) for r in x])
        return float(np.max(np.abs(np.diff(vals)) / np.diff(x)))

    assert max_slope(tab) > 1e3 and max_slope(tab, 0.8) > 1e3, "the checker cannot see a jump"
    # `continuous` everywhere; `growth` ramps the growth jump only, so it is continuous from the
    # top shrink threshold's band upward and is the table (jumps and all) below 0.9
    for name, lo in (("continuous", -np.inf), ("growth", 0.8)):
        s = max_slope(
            cast(
                "Callable[[float], float]",
                lambda r, n=name: hybrid_length_factor(r, HYBRID_LENGTH_RULES[n]),
            ),
            lo,
        )
        assert s <= 10.0 * (1 + 1e-9), (name, s)


def _run_the_sextic_loop_under_each_rule(
    g: np.ndarray, h: np.ndarray, md: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> types.SimpleNamespace:
    """Run the sextic loop under each length rule with a spy on `hybrid_next_length`.

    Args:
        g: The banked late spectrum's gradient.
        h: Its Hessian.
        md: Its preconditioner's diagonal.
        monkeypatch: Installs the spy.

    Returns:
        ``calls_t``, ``hv``, ``ic``, ``runs``, ``tiers``, ``vg``, by name.
    """
    import jaxmali.optimize as opt
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS, fit_newton_cg

    hj, gj, mdj = jnp.asarray(h), jnp.asarray(g), jnp.asarray(md)
    # the sextic's strength, chosen so the loop's ratios reach both ramps, a shrink band first,
    # on the banked late spectrum: its window there is 1e15 to 2e15 (7e14 and 3e15 miss)
    kappa = 1.5e15

    def cost(z: jax.Array) -> jax.Array:
        return 0.5 * z @ (hj @ z) + gj @ z + kappa * jnp.sum(z**6)

    vg, cf = jax.jit(jax.value_and_grad(cost)), jax.jit(cost)
    hv = jax.jit(lambda z, v: hj @ v)  # the sextic's curvature dropped, as Gauss–Newton does
    ic = NEWTON_CG_INNER_COLUMNS
    real = opt.hybrid_next_length

    def run(**extra: str) -> tuple[FitResult, list]:
        calls = []

        def spy(achieved: float, rho: float, rule: str = "tiers") -> float:
            out = real(achieved, rho, rule)
            calls.append((float(achieved), float(rho), rule, out))
            return out

        monkeypatch.setattr(opt, "hybrid_next_length", spy)
        res = fit_newton_cg(
            vg,
            hv,
            jnp.zeros(h.shape[0]),
            cost_fn=cf,
            precondition=lambda v: mdj * v,
            max_iters=5,
            max_cg=4,
            radius=1e12,
            cg_forcing=1e-9,
            stall_window=0,
            cg_budget="hybrid",
            **cast("dict[str, Any]", extra),
        )
        monkeypatch.setattr(opt, "hybrid_next_length", real)
        return res, calls

    base, calls_base = run()
    tiers, calls_t = run(hybrid_length="tiers")
    assert np.array_equal(np.asarray(base.inner)[:, :-1], np.asarray(tiers.inner)[:, :-1])
    assert np.array_equal(np.asarray(base.controls), np.asarray(tiers.controls))
    assert {c[2] for c in calls_base} == {"tiers"}
    runs = {n: run(hybrid_length=n) for n in ("continuous", "growth")}
    return types.SimpleNamespace(calls_t=calls_t, hv=hv, ic=ic, runs=runs, tiers=tiers, vg=vg)


def _assert_where_each_rule_parts_from_the_table(
    calls_t: list, runs: dict, tab: Callable[[float], float], tiers: FitResult
) -> None:
    """Assert where ``growth`` and ``continuous`` part from the table, in the iterates too.

    Args:
        calls_t: The spy's calls under ``tiers``.
        runs: Each ramped rule's result and calls.
        tab: The table's factor at a ratio.
        tiers: The loop's result under ``tiers``.
    """
    from jaxmali.optimize import HYBRID_LENGTH_RULES, hybrid_length_factor

    rho_t = [c[1] for c in calls_t]
    print(f"\n  the sextic loop's rho at each hybrid exit (tiers): {[round(r, 4) for r in rho_t]}")
    in_growth = [k for k, r in enumerate(rho_t) if 0.9 < r < 1.0]
    in_shrink = [
        k
        for k, r in enumerate(rho_t)
        if 0.25 < r < 0.9 and tab(r) != hybrid_length_factor(r, HYBRID_LENGTH_RULES["continuous"])
    ]
    assert in_growth and in_shrink, "coverage: the fixture's ratios reach neither ramp"
    rg, cg = runs["growth"][1], runs["continuous"][1]
    kg, kc = in_growth[0], in_shrink[0]
    assert kc < kg, "coverage: continuous should part first, in a shrink band"
    # growth is the table until its first ramp-band update, then takes the rule's factor
    assert [c[:2] for c in rg[: kg + 1]] == [c[:2] for c in calls_t[: kg + 1]]
    gi, ti = np.asarray(runs["growth"][0].inner), np.asarray(tiers.inner)
    assert np.array_equal(gi[: kg + 1, :-1], ti[: kg + 1, :-1])
    assert rg[kg][3] != calls_t[kg][3]
    assert abs(rg[kg][3] - rg[kg][0] * (1.0 + (rg[kg][1] - 0.9) / 0.1)) <= 1e-15
    assert [c[:2] for c in cg[: kc + 1]] == [c[:2] for c in calls_t[: kc + 1]]
    assert cg[kc][3] == cg[kc][0] * hybrid_length_factor(
        cg[kc][1], HYBRID_LENGTH_RULES["continuous"]
    )
    assert cg[kc][3] < calls_t[kc][3], "the continuous target is not below the table's"
    # and the next step's target binds, so the part is in the iterates, not only the bookkeeping
    assert not np.array_equal(np.asarray(runs["growth"][0].controls), np.asarray(tiers.controls))
    assert not np.array_equal(
        np.asarray(runs["continuous"][0].controls), np.asarray(tiers.controls)
    )
