"""Gate the misfit's curvature and the preconditioners built from it.

The curvature cached under a trace, the observation operator's domain, the problem's low-rank
preconditioner and the recycled set a descent carries.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from inversion_rigs import LN10, analytic_problem, velocity_observable

from jaxmali.inversion.problem import SurfaceVelocityProblem

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.inversion.hessian import LowRankHessian
    from jaxmali.optimize import CGSolve


def test_the_cached_curvature_is_CONCRETE_when_first_reached_inside_a_jit_trace() -> None:
    """The cached curvature is concrete when first reached inside a `jax.jit` trace.

    The composed Gauss–Newton product reads `problem.curvature` inside a `jax.jit` trace; under
    omnistaging a `jnp` diagonal built there is a tracer, and a cache that keeps it kills the next
    trace with `jax.errors.UnexpectedTracerError` (the Newton path never reads the diagonal, so
    only Gauss–Newton trips it). The row: touch the curvature first under a trace, then use it
    eagerly and under a second, different trace — both must work and the cache must hold numpy.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    # the operator is constructed inside the trace, as the driver constructs it inside
    # its jitted product — that is where the cache is first filled
    hv1 = jax.jit(lambda zz, vv: problem.hessian_operator(observation_of, newton=False)(zz, vv))(
        jnp.asarray(z), jnp.asarray(v)
    )
    assert all(isinstance(c, np.ndarray) for c in problem.curvature), type(problem.curvature[0])
    op = problem.hessian_operator(observation_of, newton=False)
    hv_eager = np.asarray(op(z, v))
    hv2 = jax.jit(lambda zz, vv: op(zz, 2.0 * vv))(jnp.asarray(z), jnp.asarray(v))
    assert np.allclose(np.asarray(hv1), hv_eager, rtol=1e-12, atol=1e-12)
    assert np.allclose(np.asarray(hv2), 2.0 * hv_eager, rtol=1e-12, atol=1e-12)


def test_the_PROBLEM_BUILDS_the_low_rank_preconditioner_over_its_own_misfit_product_and_prior() -> (
    None
):
    """The problem builds the low-rank preconditioner over its own misfit product and prior.

    The wiring at the problem. `misfit_hessian_product` is the Gauss–Newton product without `T v`
    — `hessian_product` is it plus `T v`, so the two cannot drift — and `low_rank_preconditioner`
    factorises `H_mis v = λ T v` over that product with this problem's `T` and `T^-1`. On the
    analytic problem, at a rank covering the misfit's, the Woodbury apply is the Newton system's
    inverse (`(T + H_mis)^-1 g` against a dense solve of `jax.hessian` of the affine-model cost);
    at rank 0 / oversample 0 it is `T^-1` bitwise; and `low_rank_from_bank` re-arms a banked
    factorisation to the same apply, refusing vectors of the wrong length.
    """
    wired = _the_split_products_and_the_dense_gn_system()
    g = np.random.default_rng(4).standard_normal(wired.z.shape)
    exact = np.linalg.solve(wired.h_gn, g.reshape(-1)).reshape(wired.z.shape)
    count = {"n": 0}

    def misfit_hvp(vv: np.ndarray) -> np.ndarray:
        count["n"] += 1
        return np.asarray(
            wired.problem.misfit_hessian_product(wired.push, wired.z_j, jnp.asarray(vv))
        )

    # H_mis has rank <= 2 n_obs = 16 here; rank 16 + oversample 4 = 20 = n covers it
    lr = wired.problem.low_rank_preconditioner(misfit_hvp, rank=16, oversample=4, seed=1)
    assert count["n"] == lr.n_products == 40
    got = np.asarray(lr(g))
    assert np.allclose(got, exact, rtol=1e-8, atol=1e-10), np.abs(got - exact).max()
    # rank 0: T^-1, bitwise
    zero = wired.problem.low_rank_preconditioner(misfit_hvp, rank=0, oversample=0)
    t_inv = np.asarray(wired.problem.preconditioner(n_fields=2)(jnp.asarray(g)))
    assert zero.n_products == 0 and np.array_equal(np.asarray(zero(g)), t_inv)
    # re-armed from the bank: the same apply, and the wrong length refused
    again = wired.problem.low_rank_from_bank(lr.eigenvalues, lr.vectors)
    assert again.n_products == 0 and np.array_equal(np.asarray(again(g)), got)
    with pytest.raises(ValueError, match="long"):
        wired.problem.low_rank_from_bank(lr.eigenvalues, lr.vectors[:-1])
    # the spectrum reads against the prior's scale
    print(
        f"\n  analytic problem: generalized eigenvalues {lr.eigenvalues[:4]} .. "
        f"{lr.eigenvalues[-1]:.3g}"
    )


def _the_split_products_and_the_dense_gn_system() -> types.SimpleNamespace:
    """The held push, its products asserted to split as misfit plus T v, and the dense GN matrix.

    Returns:
        ``h_gn``, ``problem``, ``push``, ``z``, ``z_j``, by name.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    z_j = jnp.asarray(z)
    push = jax.jit(lambda zz: problem.hessian_linearize(observation_of, zz, newton=False))(z_j)
    full = np.asarray(problem.hessian_product(push, z_j, jnp.asarray(v), newton=False))
    mis = np.asarray(problem.misfit_hessian_product(push, z_j, jnp.asarray(v)))
    tv = np.asarray(jax.jvp(jax.grad(problem.regularization), (z_j,), (jnp.asarray(v),))[1])
    assert np.allclose(mis + tv, full, rtol=1e-12, atol=1e-12)
    # the dense Newton system of the affine-model cost, the oracle
    theta0 = 10.0**z_j
    uv0 = forward(theta0)

    def gn_cost(zz: jax.Array) -> jax.Array:
        dtheta = theta0 * LN10 * (zz - z_j)
        uv = uv0 + jax.jvp(forward, (theta0,), (dtheta,))[1]
        return problem.misfit(velocity_observable(uv)) + problem.regularization(zz)

    n2 = int(np.prod(z.shape))
    h_gn = np.asarray(jax.hessian(gn_cost)(z_j)).reshape(n2, n2)
    return types.SimpleNamespace(h_gn=h_gn, problem=problem, push=push, z=z, z_j=z_j)


def test_the_OBSERVATION_OPERATOR_compares_ONLY_where_the_MODEL_HAS_A_VELOCITY() -> None:
    """The observation operator compares only where the model has a velocity.

    A cell outside the dynamic ice at an epoch instant is not a cell; the 0 the solver writes there
    is a fill value, not a zero velocity. `fast`, analytic: three epochs of the rig's observations,
    the forward writing the fill (`problem.MODEL_FILL`) at a different observed cell per epoch, the
    shape in which a fill compared to an observation scores at a thousand σ. Five clauses:

    1. **The misfit is eq. 6 over the per-epoch domain** — observed and the model has a velocity at
       that epoch — against an independent numpy sum, the divisor the total area × epochs;
    2. **The gradient's source term and D carry it**: ``∂I/∂u`` is zero at each epoch's fill cell,
       `d_misfit_du` is too, and ``D`` at the point (`curvature_at`) is the tabulated diagonal on
       the domain;
    3. **The held linearization carries its point's domain** (`HeldPush`), and the Gauss–Newton
       product from it equals the per-product operator's (the fill's tangent is zero, so the product
       is the observed-domain one's to round-off);
    4. **The fill is left alone**: the value and gradient are finite (no NaN poisons them);
    5. **Negative control — the observed-only operator** (`domain` = `observed`) reads the misfit
       an exact fill term higher, and fails clause 1.
    """
    from jaxmali.inversion.problem import HeldPush

    base, forward, *_ = analytic_problem(velocity_support="unmasked")
    fr = _the_epoch_fill_rig_and_its_numpy_eq6(base, forward)

    want = fr.eq6(fr.dom)
    got = float(fr.problem.misfit(fr.uv))
    assert np.array_equal(np.asarray(fr.problem.domain(fr.uv)), fr.dom)
    assert abs(got - want) <= 1e-13 * want, (got, want)
    # 2
    g = np.asarray(jax.grad(fr.problem.misfit)(fr.uv))
    assert np.all(g[fr.fill] == 0.0) and np.any(g[~fr.fill & fr.stacked["observed"]] != 0.0)
    for c, dd in enumerate(fr.problem.d_misfit_du(fr.uv)):
        assert np.all(np.asarray(dd)[fr.fill] == 0.0)
        assert np.allclose(np.asarray(dd), g[..., c], rtol=1e-12, atol=1e-15)
    for c, dd in enumerate(fr.problem.curvature_at(fr.uv)):
        assert np.array_equal(
            np.asarray(dd), np.where(fr.dom, np.asarray(fr.problem.curvature[c]), 0.0)
        )
    # 3
    push = jax.jit(lambda zz: fr.problem.hessian_linearize(fr.observation_of, zz, newton=False))(
        fr.z
    )
    assert isinstance(push, HeldPush) and np.array_equal(np.asarray(push.domain), fr.dom)
    held = np.asarray(
        jax.jit(lambda p, zz, vv: fr.problem.hessian_product(p, zz, vv, newton=False))(
            push, fr.z, fr.v
        )
    )
    per = np.asarray(
        jax.jit(fr.problem.hessian_operator(fr.observation_of, newton=False))(fr.z, fr.v)
    )
    assert np.allclose(held, per, rtol=1e-12, atol=0.0), float(np.abs(held - per).max())
    # 4
    assert np.isfinite(got) and np.all(np.isfinite(g))
    # 5 — negative control: the observed-only operator compares the fill to the observation
    current = type(
        "Current", (SurfaceVelocityProblem,), {"domain": lambda self, u: jnp.asarray(self.observed)}
    )(**{**fr.fields, **fr.stacked})
    old = float(current.misfit(fr.uv))
    assert abs(old - fr.eq6(fr.stacked["observed"])) <= 1e-13 * old, (
        "the control's injection did not land"
    )
    assert abs(old - want) > 1e-6 * want, "the current operator is not refused by clause 1"
    print(
        f"\n  domain: misfit {got:.6e} on {int(fr.dom.sum())} pairs; the current operator "
        f"{old:.6e} on {int(fr.stacked['observed'].sum())} ({old / got:.3f}x)"
    )


def _the_epoch_fill_rig_and_its_numpy_eq6(
    base: SurfaceVelocityProblem, forward: Callable[[jax.Array], jax.Array]
) -> types.SimpleNamespace:
    """Three epochs with a fill at a different observed cell each, and an independent numpy eq. 6.

    Args:
        base: The unmasked snapshot problem.
        forward: The rig's map from ``theta`` to the velocity.

    Returns:
        ``dom``, ``eq6``, ``fields``, ``fill``, ``observation_of``, ``problem``, ``stacked``,
        ``uv``, ``v``, ``z``, by name.
    """
    from jaxmali.inversion.problem import MODEL_FILL

    n = np.asarray(base.u_obs).shape[0]
    fields = {f: getattr(base, f) for f in base.__dataclass_fields__ if f != "cache"}
    obs_keys = ("u_obs", "v_obs", "err_u", "err_v", "observed")
    stacked = {k: np.repeat(np.asarray(fields[k])[None], 3, axis=0) for k in obs_keys}
    problem = SurfaceVelocityProblem(**{**fields, **stacked})
    fill_cell = (0, 4, 8)  # one observed cell per epoch
    assert all(stacked["observed"][e, c] for e, c in enumerate(fill_cell))
    fill = np.zeros((3, n), bool)
    for e, c in enumerate(fill_cell):
        fill[e, c] = True
    fill_j = jnp.asarray(fill)

    def observation_of(z: jax.Array) -> jax.Array:
        uv = forward(10.0 ** jnp.asarray(z))
        uv3 = jnp.stack([uv * (1.0 + 0.1 * k) for k in range(3)])
        return jnp.where(fill_j[..., None], MODEL_FILL, uv3)

    rng = np.random.default_rng(13)
    z = jnp.asarray(np.asarray(fields["prior"]) + 0.2 * rng.standard_normal((2, n)))
    v = jnp.asarray(rng.standard_normal((2, n)))
    uv = observation_of(z)
    # 1 — an independent numpy eq. 6 on the domain
    uvn = np.asarray(uv)
    dom = stacked["observed"] & ~fill
    area = np.asarray(fields["cell_area"])

    def eq6(on: np.ndarray) -> float:
        acc = 0.0
        for c, (o, e) in enumerate((("u_obs", "err_u"), ("v_obs", "err_v"))):
            r = (uvn[..., c] - stacked[o]) / stacked[e]
            acc += float(np.sum(np.where(on, r * r, 0.0) * area))
        return acc / (2.0 * area.sum() * 3)

    return types.SimpleNamespace(
        dom=dom,
        eq6=eq6,
        fields=fields,
        fill=fill,
        observation_of=observation_of,
        problem=problem,
        stacked=stacked,
        uv=uv,
        v=v,
        z=z,
    )


def test_the_RECYCLED_set_carries_the_CGs_own_pairs_step_to_step_in_the_prior_metric() -> None:
    """The recycled set carries the CG's own pairs step to step, in the prior's metric.

    The CG's own Ritz pairs, carried. Recycling one step's pairs from a cold CG is not enough; a
    descent carries them: each step's CG runs preconditioned by the carried set, so its new pairs
    are pairs of ``M_P H`` and `LowRankHessian.recycled` merges them in the prior's metric through
    ``M_P^-1 = T + T V Λ Vᵀ T`` with no Hessian product. On banked spectra (`banked_spectra`, a
    late field's and the prior's), over five steps of fresh gradients at one operator:

    1. **From rank 0 it is the one-step bank**: the same apply as ``LowRankHessian(theta − 1, U)``
       built directly;
    2. **Carried, each step is faster**: CG under the carried set reaches the cold 20-iteration
       model decrease in 20, then in at most the second step's and the later steps' counts each
       banked spectrum measured (`_CARRIED`);
    3. **The carried set stays true**: T-orthonormal to 1e-10, every value its operator's Rayleigh
       quotient to 1e-4, and the apply SPD;
    4. **Negative control — without the ``M_P^-1`` term** (the new pairs taken as base pairs) the
       carried values are wrong by orders of magnitude and the iterations regress: the term is what
       makes carrying work.
    """
    import banked_spectra as bs

    import jaxmali.inversion.hessian as hs
    from jaxmali.optimize import CG_TRACE_COLUMNS, steihaug_cg

    im, ic = CG_TRACE_COLUMNS.index("model"), CG_TRACE_COLUMNS.index("curv")

    def run(
        which: str, merge: "Callable[[LowRankHessian, np.ndarray, np.ndarray], LowRankHessian]"
    ) -> tuple:
        h, md, _ = bs.calibration_operator(which, 0)
        n = h.shape[0]
        minv = np.diag(1.0 / md)
        lr = hs.LowRankHessian(
            np.zeros(0),
            np.zeros((n, 0)),
            (n,),
            t_apply=lambda x: minv @ np.asarray(x).reshape(-1),
            t_inv_apply=lambda x: md * np.asarray(x).reshape(-1),
            n_products=0,
        )

        def ap(v: jax.Array) -> jax.Array:
            return jnp.asarray(h @ np.asarray(v))

        rs = np.random.default_rng(5)
        ks, first = cast("tuple[list[Any], tuple | None]", ([], None))
        for _ in range(5):
            g = jnp.asarray(rs.standard_normal(n))
            cold = np.asarray(
                steihaug_cg(
                    g,
                    ap,
                    lambda v: jnp.asarray(md * np.asarray(v)),
                    max_cg=20,
                    delta=1e12,
                    forcing=1e-300,
                ).trace
            )[:, im]
            basis: list = []
            cg = steihaug_cg(
                g,
                ap,
                cast(
                    "Callable[[jax.Array], jax.Array]",
                    lambda v, lr=lr: jnp.asarray(lr(np.asarray(v))),
                ),
                max_cg=20,
                delta=1e12,
                forcing=1e-300,
                basis=basis,
            )
            _append_the_iterations(ks, cold, cg, im)
            theta, u = _the_carried_ritz_pairs(basis, cg, ic)
            if first is None:
                first = (theta, u, lr)
            lr = merge(lr, theta, u)
        return h, minv, lr, ks, first

    def merge(lr: "LowRankHessian", theta: np.ndarray, u: np.ndarray) -> "LowRankHessian":
        return lr.recycled(theta, u, max_rank=20)

    def merge_nc(lr: "LowRankHessian", theta: np.ndarray, u: np.ndarray) -> "LowRankHessian":
        base = hs.LowRankHessian(
            np.zeros_like(lr.eigenvalues),
            lr.vectors,
            lr.shape,
            t_apply=lr.t,
            t_inv_apply=lr.t_inv,
            n_products=0,
        )
        out = base.recycled(theta, u, max_rank=20)  # the M_P^-1 term drops with Λ = 0
        return out

    for which in ("late", "prior"):
        h, minv, lr, ks, (theta0, u0, lr0) = run(which, merge)
        # 1
        _assert_rank_zero_recycling_is_the_bank(h, lr0, theta0, u0)
        # 2
        print(f"\n  [{which}] iterations to the cold k=20 decrease per step: {ks}")
        assert ks[0] == 20 and np.all(np.asarray([ks[1], max(ks[2:])]) <= _CARRIED[which]), ks
        # 3
        v, lam = lr.vectors, lr.eigenvalues
        _assert_the_carried_set_stays_true(h, lam, lr, minv, v)
        # 4
        h_nc, _, lr_nc, ks_nc, _ = run(which, merge_nc)
        _assert_dropping_the_mp_inverse_term_regresses(h_nc, ks, ks_nc, lr_nc, which)


#: The carried CG's iterations to the cold 20-iteration decrease, as each banked spectrum measured
#: them: at the second step, and the most at any later one (the prior's run 20, 12, 8, 6, 6; the
#: late field's 20, 11, 5, 5, 4)
_CARRIED = {"prior": (12, 8), "late": (11, 5)}


def test_the_BANKED_spectra_are_their_twin_arms_own() -> None:
    """The banked spectra are their twin arms' own, each transcription held to its arm's record.

    `banked_spectra.SPECTRA` transcribes ``1 + λ`` at 5 significant digits from two arms on the
    humboldt twin, whose record `banked_spectra.SPECTRA_BANK` keeps: each factorisation's values as
    its output wrote them, the line its run printed when it built them, and each arm's meta
    (`_spectra_bank_defects`). Held: each transcription is its arm's values rounded; the
    printed range is the values' own; each meta is the one its arm wrote, ran at np 1 and, for a
    factorisation, the rank-20 one (``lowrank_rank=20``); the late one resumed from its descent's
    output, whose meta records five steps. Negative controls: a transcribed value, a banked value
    and a meta's rank each moved, each named.
    """
    import copy
    import json

    import banked_spectra as bs

    bank = json.loads(bs.SPECTRA_BANK.read_text())
    assert set(bank["spectra"]) == set(bs.SPECTRA) == {"prior", "late"}
    assert _spectra_bank_defects(bank, bs.SPECTRA) == []
    arm, values = bs.SPECTRA["late"]
    (d,) = _spectra_bank_defects(
        bank, {**bs.SPECTRA, "late": (arm, (values[0] * 1.001, *values[1:]))}
    )
    assert d == "late: the transcription is not its arm's values", d
    moved = copy.deepcopy(bank)
    moved["spectra"]["prior"]["lowrank_eigenvalues"][-1] *= 1.01
    d2 = _spectra_bank_defects(moved, bs.SPECTRA)
    assert d2 == [
        "prior: the transcription is not its arm's values",
        "prior: the printed range is not the values'",
    ], d2
    late = bank["spectra"]["late"]["arm"]
    moved = copy.deepcopy(bank)
    moved["metas"][late] = moved["metas"][late].replace("lowrank_rank=20", "lowrank_rank=10")
    d3 = _spectra_bank_defects(moved, bs.SPECTRA)
    assert any(x.endswith("not the one the arm wrote") for x in d3), d3
    assert any(x.endswith("not the rank-20 factorisation") for x in d3), d3


def _spectra_bank_defects(bank: dict, spectra: dict) -> list:
    """Each transcription against its arm's banked record.

    Args:
        bank: The arms' record, `banked_spectra.SPECTRA_BANK`'s.
        spectra: The transcription, in `banked_spectra.SPECTRA`'s form.

    Returns:
        The defects, one string each, led by the regime.
    """
    import hashlib
    import re

    out = []
    for role, e in bank["spectra"].items():
        lam = np.asarray(e["lowrank_eigenvalues"], float)
        if tuple(spectra[role]) != (e["arm"], tuple(float(f"{1.0 + x:.5g}") for x in lam)):
            out.append(f"{role}: the transcription is not its arm's values")
        if f"generalized eigenvalues {lam[0]:.4g} .. {lam[-1]:.4g} " not in e["built_line"]:
            out.append(f"{role}: the printed range is not the values'")
        for a in filter(None, (e["arm"], e["descent"])):
            meta = bank["metas"].get(a, "")
            if hashlib.sha256(meta.encode()).hexdigest() != bank["meta_sha256"][a]:
                out.append(f"{role}: {a}'s meta is not the one the arm wrote")
            if not re.search(r"^run config: np=1 ", meta, re.M):
                out.append(f"{role}: {a} did not run at np 1")
        if " lowrank_rank=20 " not in bank["metas"].get(e["arm"], ""):
            out.append(f"{role}: {e['arm']} is not the rank-20 factorisation")
    late = bank["spectra"]["late"]
    descent = bank["metas"].get(late["descent"], "")
    if not re.search(r"^invert: .* iters=5 ", descent, re.M) or (
        f"{late['descent'].removeprefix('twin_')}/twin_invert.npz"
        not in bank["metas"].get(late["arm"], "")
    ):
        out.append("late: not the factorisation at its descent's fifth step")
    return out


def _append_the_iterations(ks: list, cold: np.ndarray, cg: "CGSolve", im: int) -> None:
    """Append the iterations the carried CG took to reach the cold CG's 20-iteration decrease.

    Args:
        ks: The iterations per step, appended to (99 where the carried CG never reached it).
        cold: The cold CG's model decrease per iteration.
        cg: The carried CG's result.
        im: The trace's model column.
    """
    q = np.asarray(cg.trace)[:, im]
    ks.append(next((j for j in range(len(q)) if q[j] <= cold[20]), 99))


def _the_carried_ritz_pairs(basis: list, cg: "CGSolve", ic: int) -> tuple:
    """The carried CG's own Ritz pairs, from its recorded basis and its trace's curvatures.

    Args:
        basis: The CG's recorded basis.
        cg: The CG's result.
        ic: The trace's curvature column.

    Returns:
        ``(theta, u)``: the Ritz values and vectors.
    """
    from jaxmali.optimize import cg_basis_arrays, cg_lanczos, cg_ritz_pairs

    r, y, rz = cg_basis_arrays(basis)
    alpha, beta, m = cg_lanczos(np.asarray(cg.trace)[:, ic], rz)
    theta, u, _ = cg_ritz_pairs(r, y, rz, alpha, beta, m, max_pairs=20)
    return theta, u


def _assert_rank_zero_recycling_is_the_bank(
    h: np.ndarray, lr0: "LowRankHessian", theta0: np.ndarray, u0: np.ndarray
) -> None:
    """Assert recycling from rank 0 is the one-step bank: the same apply as one built directly.

    Args:
        h: The operator, dense.
        lr0: The rank-0 set the first step ran under.
        theta0: The first step's Ritz values.
        u0: The first step's Ritz vectors.
    """
    import jaxmali.inversion.hessian as hs

    direct = hs.LowRankHessian(
        theta0 - 1.0, u0, lr0.shape, t_apply=lr0.t, t_inv_apply=lr0.t_inv, n_products=0
    )
    once = lr0.recycled(theta0, u0, max_rank=20)
    probe = np.random.default_rng(1).standard_normal(h.shape[0])
    assert np.allclose(once(probe), direct(probe), rtol=1e-9, atol=1e-12)


def _assert_the_carried_set_stays_true(
    h: np.ndarray, lam: np.ndarray, lr: "LowRankHessian", minv: np.ndarray, v: np.ndarray
) -> None:
    """Assert the carried set is T-orthonormal, its values Rayleigh quotients, and its apply SPD.

    Args:
        h: The operator, dense.
        lam: The carried set's values.
        lr: The carried set.
        minv: The prior ``T``, dense.
        v: The carried set's vectors.
    """
    assert np.abs(v.T @ minv @ v - np.eye(lr.rank)).max() <= 1e-10
    rq = np.array([v[:, i] @ h @ v[:, i] for i in range(lr.rank)])
    assert np.max(np.abs(rq - (1.0 + lam)) / (1.0 + lam)) <= 1e-4
    dense = np.diag(1.0 / np.diag(minv)) - v @ np.diag(lam / (1.0 + lam)) @ v.T
    assert np.linalg.eigvalsh(0.5 * (dense + dense.T)).min() > 0.0


def _assert_dropping_the_mp_inverse_term_regresses(
    h_nc: np.ndarray, ks: list, ks_nc: list, lr_nc: "LowRankHessian", which: str
) -> None:
    """Assert that without the ``M_P^-1`` term the values are wrong and the iterations regress.

    Args:
        h_nc: The control arm's operator, dense.
        ks: The carried arm's iterations, per step.
        ks_nc: The control arm's iterations, per step.
        lr_nc: The control arm's carried set.
        which: The banked spectrum's name.
    """
    rq_nc = np.array([lr_nc.vectors[:, i] @ h_nc @ lr_nc.vectors[:, i] for i in range(lr_nc.rank)])
    err_nc = float(np.max(np.abs(rq_nc - (1.0 + lr_nc.eigenvalues)) / (1.0 + lr_nc.eigenvalues)))
    print(f"  [{which}] without the M_P^-1 term: {ks_nc}, values off by {err_nc:.1e}")
    assert err_nc > 1.0 and max(ks_nc[2:]) > max(ks[2:]), (ks_nc, err_nc)
