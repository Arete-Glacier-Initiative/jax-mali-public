"""The `inversion/` layer'S synthetic twin.

**Why A synthetic twin, and why it outranks the external comparison in practice.** An external
comparison tells whether the comparison is meaningful; this tells whether the code works. Every
plumbing defect (shapes, units, the gradient path through the cost, whether `optimize.fit` actually
consumes it) surfaces here on a fixture that runs in a second, not deep into a calibration run.
`tests/gradient/test_twin_recovery.py` is the precedent and the harness shape; this is the same
shape with the objective substituted, and it deliberately uses no solver so it can live in the
`fast` tier and run per commit.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.inversion import (
    tikhonov_terms,
    velocity_misfit,
    voronoi_slope_energy,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _TikhonovOperatorOptions = TypedDict(
        "_TikhonovOperatorOptions",
        {
            "cells_on_edge": np.ndarray,
            "dc_edge": Any,
            "dv_edge": Any,
            "gamma_a": float,
            "gamma_s": float,
        },
    )


def _mesh(n: int = 64, seed: int = 0) -> tuple[jax.Array, Callable]:
    """Build a 1-D chain with deliberately non-uniform cell areas.

    Uniform areas would make the area-normalised misfit numerically identical to a count-normalised
    one, so the fixture could not tell them apart — and that distinction is the whole point of eq.
    6's `1/(2A)` (the gate needs one element the implementation does not supply).

    Args:
        n: The cell count.
        seed: The areas' seed.

    Returns:
        The areas and the chain's gradient.
    """
    rng = np.random.default_rng(seed)
    area = jnp.asarray(1.0 + 3.0 * rng.random(n))

    def gradient(f: jax.Array) -> tuple[jax.Array]:
        return (jnp.diff(f, append=f[-1]),)

    return area, gradient


def test_the_misfit_is_area_normalised_and_not_count_normalised() -> None:
    """Eq. 6's `1/(2A)`, asserted against the thing it is easily confused with."""
    area, _ = _mesh()
    n = area.size
    r = jnp.asarray(np.random.default_rng(1).normal(size=n))
    err = jnp.ones(n)
    got = velocity_misfit([(r, jnp.zeros(n), err)], cell_area=area)
    area_norm = jnp.sum(r**2 * area) / (2 * jnp.sum(area))
    count_norm = jnp.sum(r**2) / (2 * n)
    assert jnp.allclose(got, area_norm)
    # Coverage asserted: the fixture must actually separate the two forms, or the
    # equality above is satisfied by both and the row proves nothing.
    assert abs(float(area_norm - count_norm)) > 1e-3 * float(area_norm), (
        "this fixture's cell areas do not separate area- from count-normalisation"
    )


def test_the_misfit_weights_by_the_observational_error_per_component() -> None:
    """Doubling one component's error must quarter only that component's term."""
    area, _ = _mesh()
    n = area.size
    u = jnp.asarray(np.random.default_rng(2).normal(size=n))
    v = jnp.asarray(np.random.default_rng(3).normal(size=n))
    z, one = jnp.zeros(n), jnp.ones(n)
    base = velocity_misfit([(u, z, one), (v, z, one)], cell_area=area)
    half = velocity_misfit([(u, z, 2 * one), (v, z, one)], cell_area=area)
    only_u = velocity_misfit([(u, z, one)], cell_area=area)
    only_v = velocity_misfit([(v, z, one)], cell_area=area)
    assert jnp.allclose(base, only_u + only_v)
    assert jnp.allclose(half, only_u / 4 + only_v)


def test_the_log_base_is_load_bearing_in_the_regularization() -> None:
    """log10 vs ln rescales the amplitude term by `(ln 10)^2 = 5.30`.

    Not a style point: Barnes' published `gamma_a = 1` is defined against log10,
    so an implementation in natural log applies 5.3x the regularization while
    every array still looks plausible. Asserted so the convention cannot drift.
    """
    area, grad = _mesh()
    x = jnp.asarray(np.abs(np.random.default_rng(4).normal(size=area.size)) + 0.5)
    p10, pln = jnp.log10(x), jnp.log(x)
    prior10, priorln = jnp.zeros_like(p10), jnp.zeros_like(pln)
    _, a10 = tikhonov_terms(p10, prior10, cell_area=area, gradient=grad)
    _, aln = tikhonov_terms(pln, priorln, cell_area=area, gradient=grad)
    assert jnp.allclose(aln / a10, jnp.log(10.0) ** 2, rtol=1e-6)


def test_the_regularization_penalises_deviation_from_the_PRIOR_not_from_zero() -> None:
    """Eq. 7 is `p - p_prior`. At `p == p_prior` the whole term is exactly zero."""
    area, grad = _mesh()
    p = jnp.asarray(np.random.default_rng(5).normal(size=area.size))
    s, a = tikhonov_terms(p, p, cell_area=area, gradient=grad)
    assert float(s) == 0.0 and float(a) == 0.0
    s2, a2 = tikhonov_terms(p, jnp.zeros_like(p), cell_area=area, gradient=grad)
    assert float(a2) > 0.0, "a zero prior must NOT reproduce the p == p_prior case"


# --------------------------------------------------------------------------
# The pieces the inversion's arms need, each an exact identity rather than a tolerance.
# --------------------------------------------------------------------------


def test_the_voronoi_slope_energy_is_exact_on_a_linear_field() -> None:
    """``INT |GRAD q|^2 dA`` for ``q = a x + b y`` must read ``(a^2+b^2) * Area``.

    A linear field is the discriminating case: the edge-sum identity is exact for
    it, and any reconstruction-based gradient is not. Interior-only, because the
    identity assumes no-flux boundaries and a periodic-free synthetic mesh has an
    open rim — so the check is made on a field whose deviation vanishes outside a
    central patch, which is what the regularization sees anyway (the prior and the
    control agree at the domain edge).
    """
    import numpy as np

    from jaxmali.inversion import voronoi_slope_energy
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    m = synthetic_planar_mesh(24, 24, dx=1000.0)
    coe = np.asarray(m.cells_on_edge)
    xc, yc = np.asarray(m.x_cell), np.asarray(m.y_cell)
    a, b = 3.0e-4, -1.7e-4
    q = a * xc + b * yc

    # Only edges whose both cells sit inside the rim: the identity is a
    # divergence-theorem statement and the rim carries the boundary flux.
    inside = (
        (xc > xc.min() + 1500.0)
        & (xc < xc.max() - 1500.0)
        & (yc > yc.min() + 1500.0)
        & (yc < yc.max() - 1500.0)
    )
    keep = inside[coe[:, 0]] & inside[coe[:, 1]]
    energy = float(
        voronoi_slope_energy(
            q,
            cells_on_edge=coe[keep],
            dc_edge=np.asarray(m.dc_edge)[keep],
            dv_edge=np.asarray(m.dv_edge)[keep],
        )
    )
    # The area the kept edges tile: each contributes dcEdge*dvEdge/2.
    area = 0.5 * float(np.sum(np.asarray(m.dc_edge)[keep] * np.asarray(m.dv_edge)[keep]))
    expected = (a**2 + b**2) * area
    assert abs(energy - expected) / expected < 1e-12, (energy, expected)

    # Coverage asserted: a unit-amplitude alternating roughness on top of the same
    # linear field reads 437.18 against the smooth 45.18 — a 9.67x response, which
    # is the number saying the energy sees slope and not merely amplitude.
    rough = q + 1.0 * ((np.arange(q.size) % 2) - 0.5)
    noisy = float(
        voronoi_slope_energy(
            rough,
            cells_on_edge=coe[keep],
            dc_edge=np.asarray(m.dc_edge)[keep],
            dv_edge=np.asarray(m.dv_edge)[keep],
        )
    )
    assert noisy > 5.0 * energy, (noisy, energy)


def test_the_misfit_normalises_by_TOTAL_area_not_by_the_OBSERVED_area() -> None:
    """Masking an observation must remove its contribution, not reweight the rest.

    The distinction is invisible when coverage is complete and decisive when it is
    not: renormalising by the observed area would make the misfit's balance
    against eq. 7 depend on coverage, and the paper's published gammas are calibrated
    against `A = INT dA` over the whole domain.
    """
    import numpy as np

    from jaxmali.inversion import velocity_misfit

    rng = np.random.default_rng(3)
    n = 200
    area = jnp.asarray(rng.uniform(1.0, 5.0, n))
    u = jnp.asarray(rng.normal(size=n))
    obs = jnp.zeros(n)
    err = jnp.ones(n)
    full = float(velocity_misfit([(u, obs, err)], cell_area=area))

    keep = jnp.asarray(np.arange(n) % 2 == 0)
    masked = float(velocity_misfit([(u, obs, err)], cell_area=area, observed=keep))
    direct = float(jnp.sum(jnp.where(keep, jnp.square(u), 0.0) * area) / (2.0 * jnp.sum(area)))
    assert abs(masked - direct) < 1e-12 * max(1.0, abs(direct))
    assert masked < full
    # A NaN outside the observed set must not poison the cost — the reason the
    # mask exists rather than a NaN-to-number substitution, which would silently score it as 0.
    poisoned = u.at[1].set(jnp.nan)
    keep_even = jnp.asarray(np.arange(n) % 2 == 0)
    assert jnp.isfinite(velocity_misfit([(poisoned, obs, err)], cell_area=area, observed=keep_even))


def test_the_masked_misfit_has_a_FINITE_GRADIENT_where_the_error_is_zero() -> None:
    """A zero ERROR outside the observed set must not REACH the gradient.

    **The value-only check cannot FAIL on this**, which is why it is a separate
    row rather than another assert in the one above: masking the result gives a
    finite cost and a NaN derivative, because reverse mode still evaluates the
    unselected branch and multiplies `0 * inf`. The gate that only looked at the
    value passed while the adjoint carried 5,490 non-finite entries into PETSc,
    which surfaced two layers away as `KSP reason -11` on the transpose solve.

    Grad, not value. And with the error exactly zero off the set, which is what
    an unobserved cell actually carries.
    """
    import numpy as np

    from jaxmali.inversion import velocity_misfit

    n = 64
    area = jnp.asarray(np.full(n, 2.0))
    obs = jnp.zeros(n)
    err = jnp.asarray(np.where(np.arange(n) % 2 == 0, 3.0, 0.0))  # 0 where unobserved
    keep = jnp.asarray(np.arange(n) % 2 == 0)
    u = jnp.asarray(np.linspace(-1.0, 1.0, n))

    g = jax.grad(lambda z: velocity_misfit([(z, obs, err)], cell_area=area, observed=keep))(u)
    assert jnp.all(jnp.isfinite(g)), f"{int(jnp.sum(~jnp.isfinite(g)))} non-finite gradient entries"
    # And it is the RIGHT gradient on the observed half, zero on the other.
    want = jnp.where(keep, 2.0 * u / 9.0 * area / (2.0 * jnp.sum(area)), 0.0)
    assert jnp.allclose(g, want), (g[:4], want[:4])

    # Negative control: the result-only mask this replaced does produce NaNs, so the row is known to
    # be able to fail.
    def result_only(z: jax.Array) -> jax.Array:
        r = jnp.square((z - obs) / err)
        return jnp.sum(jnp.where(keep, r, 0.0) * area) / (2.0 * jnp.sum(area))

    assert not jnp.all(jnp.isfinite(jax.grad(result_only)(u))), (
        "the negative control no longer reproduces the defect"
    )


def test_the_tikhonov_operator_IS_the_quadratic_form_it_regularizes() -> None:
    """Check the Tikhonov operator is the quadratic form it regularizes.

    **The prior preconditioner'S one correctness claim**: the sparse ``T`` returned by
    :func:`~jaxmali.inversion.tikhonov_operator` is the hessian of eq. 7, so ``(1/2) d^T T d`` must
    equal :func:`tikhonov` at the same deviation, for every deviation, not for a convenient one.

    It is a matrix standing in for a functional the rest of the layer computes by reduction, and
    that is exactly the shape a second copy of a law takes (a law written twice): the two are
    asserted against each other rather than read as obviously the same. If they ever disagree, the
    preconditioner is preconditioning a different problem from the one being solved, which degrades
    silently into slow convergence rather than into a wrong answer, so nothing downstream would
    catch it.

    Three clauses:

    1. the quadratic form matches `tikhonov` on random deviations, both gammas live, to the f64
       floor;
    2. ``T`` is symmetric and positive definite: the preconditioner takes its inverse, and an
       indefinite metric makes L-BFGS's two-loop recursion meaningless;
    3. ``prior_preconditioner`` inverts it, on one field and on the stacked two-field control the
       joint inversion actually optimizes.

    Negative control, asserted to have landed: halving `gamma_s` in the operator alone must break
    clause 1; otherwise the slope term is not reaching the matrix and clause 1 is testing the
    amplitude term twice.
    """
    import numpy as np
    import scipy.sparse as sp

    from jaxmali.inversion import prior_preconditioner, tikhonov, tikhonov_operator

    r = _ring_operator()
    for seed in (0, 1, 2):
        d = np.asarray(np.random.default_rng(seed).standard_normal(r.n))
        form = 0.5 * float(d @ (r.t_op @ d))
        func = float(
            tikhonov(
                [jnp.asarray(d)],
                [r.prior],
                cell_area=jnp.asarray(r.area),
                slope_energy=r.energy,
                gamma_s=r.gs,
                gamma_a=r.ga,
            )
        )
        rel = abs(form - func) / max(abs(func), 1e-300)
        assert rel < 1e-12, f"seed {seed}: 1/2 d^T T d = {form:.12e} vs tikhonov {func:.12e}"

    # 2 — symmetric and positive definite
    assert abs(r.t_op - r.t_op.T).max() == 0.0
    lo = float(sp.linalg.eigsh(r.t_op, k=1, which="SA", return_eigenvectors=False)[0])
    assert lo > 0.0, f"T is not positive definite: lambda_min = {lo:.3e}"

    # 3 — the preconditioner inverts it, on one field and on the stacked pair
    m = prior_preconditioner(r.t_op, n_fields=2)
    v = np.asarray(np.random.default_rng(7).standard_normal(r.n))
    x = np.asarray(m(jnp.asarray(v)))
    assert np.abs(r.t_op @ x - v).max() / np.abs(v).max() < 1e-10
    stacked = np.stack([v, 2.0 * v])
    xs = np.asarray(m(jnp.asarray(stacked)))
    assert xs.shape == stacked.shape
    np.testing.assert_allclose(xs[1], 2.0 * xs[0], rtol=1e-10)

    # Negative control — the slope term must be reaching the matrix
    half = tikhonov_operator(
        cells_on_edge=r.coe,
        dc_edge=r.dc,
        dv_edge=r.dv,
        cell_area=r.area,
        gamma_s=r.gs / 2,
        gamma_a=r.ga,
    )
    assert abs(half - r.t_op).max() > 0.0, "the NC did not change the operator"
    d = np.asarray(np.random.default_rng(0).standard_normal(r.n))
    nc_form = 0.5 * float(d @ (half @ d))
    nc_func = float(
        tikhonov(
            [jnp.asarray(d)],
            [r.prior],
            cell_area=jnp.asarray(r.area),
            slope_energy=r.energy,
            gamma_s=r.gs,
            gamma_a=r.ga,
        )
    )
    assert abs(nc_form - nc_func) / abs(nc_func) > 0.1, (
        "halving gamma_s in the OPERATOR alone barely moved the quadratic form — "
        "the slope term is not carrying the weight clause 1 credits it with"
    )


def _ring_operator() -> types.SimpleNamespace:
    """Build a ring of cells with non-uniform areas and edge weights, and its operator.

    Returns:
        The cell count, the edges, their lengths, the areas, the gammas, the operator, the slope
        energy and a zero prior.
    """
    import numpy as np

    from jaxmali.inversion import tikhonov_operator

    # A 2-D-ish ring of cells with deliberately non-uniform areas and edge
    # weights: a uniform mesh makes the area normalisation invisible and the
    # Laplacian a circulant, which is the one case where a wrong weighting still
    # gives a symmetric answer.
    rng = np.random.default_rng(4)
    n = 48
    coe = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)
    coe = np.concatenate([coe, np.stack([np.arange(n), (np.arange(n) + 5) % n], axis=1)])
    dc = 300.0 + 900.0 * rng.random(len(coe))
    dv = 200.0 + 800.0 * rng.random(len(coe))
    area = 1.0e5 * (1.0 + 30.0 * rng.random(n))
    gs, ga = 3.0e4, 3.0

    t_op = tikhonov_operator(
        cells_on_edge=coe, dc_edge=dc, dv_edge=dv, cell_area=area, gamma_s=gs, gamma_a=ga
    )

    def energy(q: jax.Array) -> jax.Array:
        return voronoi_slope_energy(q, cells_on_edge=coe, dc_edge=dc, dv_edge=dv)

    prior = jnp.zeros(n)
    return types.SimpleNamespace(
        n=n, coe=coe, dc=dc, dv=dv, area=area, gs=gs, ga=ga, t_op=t_op, energy=energy, prior=prior
    )


def test_the_area_balanced_metric_RESTORES_the_weighting_T_inverse_REMOVES() -> None:
    """Check the area-balanced metric restores the area weighting that ``T^-1`` removes.

    **The area-balanced metric, and its one STRUCTURAL claim.** The row's names: A1 is
    `area_balanced_preconditioner`, M1p `prior_preconditioner` (``T^-1``) and M1 the Euclidean
    metric.

    The step's length ``|r|`` is not a function of ``J``: an area-normalised cost puts ``area_i``
    into `dJ/dz_i` and `T^-1` divides it out, so the metric decides which cell sizes move. A1's
    claim is that the conditioning fix and the redistribution are separable, and
    `M = D^(1/2) T^-1 D^(1/2)` is that claim as an operator.

    Four clauses, and the third is the one that can fail on the target:

    1. **SPD.** A congruence of an SPD matrix, so the two-loop recursion stays meaningful. Asserted
       as symmetry and positive definiteness of the dense realisation, not inferred from the
       algebra.
    2. **It reduces to `prior_preconditioner` on A uniform MESH**: `D = I` there, so A1 is a
       departure from M1p that vanishes where M1p and M1 already agree, rather than a third
       unrelated metric.
    3. **It restores the area weighting, measured against both neighbours.** On a gradient carrying
       the cost's own ``area_i`` factor, the step A1 takes must lean toward large cells relative
       to M1p's: the direction M1's Euclidean step is biased and M1p's is not.
    4. **The non-symmetric spelling is REFUSED**, as a control: `T^-1 D` applies the same weighting
       and is not symmetric, so it would make the recursion meaningless while looking right. The row
       asserts the shipped metric differs from it.
    """
    import numpy as np

    from jaxmali.inversion import (
        area_balanced_preconditioner,
        prior_preconditioner,
        tikhonov_operator,
    )

    rng = np.random.default_rng(11)
    n = 40
    coe = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)
    coe = np.concatenate([coe, np.stack([np.arange(n), (np.arange(n) + 7) % n], axis=1)])
    dc = 300.0 + 900.0 * rng.random(len(coe))
    dv = 200.0 + 800.0 * rng.random(len(coe))
    area = 1.0e5 * (1.0 + 30.0 * rng.random(n))  # a 31x span, a continental mesh's is 1495x
    gs, ga = 3.0e4, 3.0
    kw: _TikhonovOperatorOptions = dict(
        cells_on_edge=coe, dc_edge=dc, dv_edge=dv, gamma_s=gs, gamma_a=ga
    )

    t_op = tikhonov_operator(cell_area=area, **kw)
    m_bal = area_balanced_preconditioner(t_op, cell_area=area)
    m_pre = prior_preconditioner(t_op)

    # the dense realisation, column by column — the only way to assert symmetry
    eye = np.eye(n)
    dense = np.stack([np.asarray(m_bal(jnp.asarray(eye[i]))) for i in range(n)], axis=1)

    _assert_the_metric_is_spd(dense)

    _assert_it_is_the_prior_preconditioner_on_a_uniform_mesh(n, kw, rng)

    _assert_the_step_leans_to_large_cells(area, n, rng, m_bal, m_pre)

    _assert_the_non_symmetric_spelling_differs(area, n, eye, m_pre)


def _assert_the_metric_is_spd(dense: np.ndarray) -> None:
    """Check the metric's dense realisation is symmetric and positive definite.

    Args:
        dense: The metric's dense realisation.
    """
    import numpy as np

    # (1) SPD
    asym = float(np.abs(dense - dense.T).max() / max(np.abs(dense).max(), 1e-300))
    assert asym < 1e-10, (
        f"the metric is NOT symmetric ({asym:.3e}) — the two-loop recursion is meaningless"
    )
    assert float(np.linalg.eigvalsh(0.5 * (dense + dense.T)).min()) > 0.0, (
        "the metric is not positive definite"
    )


def _assert_it_is_the_prior_preconditioner_on_a_uniform_mesh(
    n: int, kw: "_TikhonovOperatorOptions", rng: np.random.Generator
) -> None:
    """Check the metric is `prior_preconditioner` on a uniform mesh.

    Args:
        n: The cell count.
        kw: The operator's mesh and gammas.
        rng: The generator the vector is drawn from.
    """
    import numpy as np

    from jaxmali.inversion import (
        area_balanced_preconditioner,
        prior_preconditioner,
        tikhonov_operator,
    )

    # (2) it is `prior_preconditioner` on A uniform MESH
    uni = np.full(n, 3.7e5)
    t_uni = tikhonov_operator(cell_area=uni, **kw)
    v = np.asarray(rng.standard_normal(n))
    got = np.asarray(area_balanced_preconditioner(t_uni, cell_area=uni)(jnp.asarray(v)))
    want = np.asarray(prior_preconditioner(t_uni)(jnp.asarray(v)))
    rel = float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-300))
    assert rel < 1e-12, f"on a UNIFORM mesh A1 must BE M1p's metric; differs by {rel:.3e}"


def _assert_the_step_leans_to_large_cells(
    area: np.ndarray, n: int, rng: np.random.Generator, m_bal: Callable, m_pre: Callable
) -> None:
    """Check the metric's step on an area-weighted gradient leans to large cells, vs M1p's.

    Args:
        area: The cells' areas.
        n: The cell count.
        rng: The generator the gradient is drawn from.
        m_bal: The metric.
        m_pre: ``T^-1``.
    """
    import numpy as np

    # (3) on the real cost'S gradient it is biased toward large cells, vs M1p
    #     ``dJ/dz`` carries ``area_i`` (the cost is area-normalised), so that is the
    #     gradient the comparison has to be made on — a unit gradient would be
    #     testing a different problem.
    g = (area / area.mean()) * np.asarray(rng.standard_normal(n))
    step_bal = np.abs(np.asarray(m_bal(jnp.asarray(g))))
    step_pre = np.abs(np.asarray(m_pre(jnp.asarray(g))))
    big, small = area >= np.median(area), area < np.median(area)

    def ratio(s: np.ndarray) -> float:
        return float(s[small].mean() / max(s[big].mean(), 1e-300))

    r_bal, r_pre = ratio(step_bal), ratio(step_pre)
    assert r_bal < r_pre, (
        f"A1's small/large step ratio is {r_bal:.4f} against M1p's {r_pre:.4f} — it did "
        "NOT move the descent back toward the large cells, so the conditioning fix and "
        "the cell-size redistribution were not separated and the falsifier 1 fires"
    )


def _assert_the_non_symmetric_spelling_differs(
    area: np.ndarray, n: int, eye: np.ndarray, m_pre: Callable
) -> None:
    """Check ``T^-1 D`` is not symmetric on this fixture, so the control can tell them apart.

    Args:
        area: The cells' areas.
        n: The cell count.
        eye: The identity.
        m_pre: ``T^-1``.
    """
    import numpy as np

    # (4) the non-symmetric spelling is A different operator — the control
    d_vec = area / area.mean()
    t_inv_d = np.stack([np.asarray(m_pre(jnp.asarray(d_vec * eye[i]))) for i in range(n)], axis=1)
    assert float(np.abs(t_inv_d - t_inv_d.T).max()) > 1e-8 * float(np.abs(t_inv_d).max()), (
        "`T^-1 D` came out symmetric on this fixture, so clause 4's control asserts "
        "nothing — the mesh is too uniform to tell the two spellings apart"
    )


def test_the_ANNUAL_MEAN_epoch_operator_is_the_EXACT_time_weighted_mean_over_each_window() -> None:
    """Check the annual-mean epoch operator is the exact time-weighted mean over each window.

    **The annual-mean operator on known FIELDS** (`window_mean`). An epoch's observation is an
    annual mosaic; the operator averages the per-step modelled velocity over the window, slot k's
    velocity (solved at step k's START) in force over ``[t_k − dt_k, t_k]``. Five clauses:

    1. **The windows** are 1 July Y to 1 July Y+1 in model years from the case start, the convention
       an annual velocity mosaic's metadata states (``time_coverage_start`` on 1 July of its first
       year);
    2. **EXACT on piecewise-constant fields under an adaptive schedule**: unequal steps, a window
       that opens and closes mid-step, dead slots (weight 0) and the interval boundaries — the mean
       is the analytic integral over the window divided by its length, to round-off;
    3. **Coverage**: 1.0 for a window inside the run, the covered fraction for one hanging past its
       end — which the driver refuses rather than averaging over the covered part;
    4. **The instant is not the mean**: a field that steps mid-window gives the instant's value at
       one end and the weighted mean in between;
    5. **Differentiable in the velocities**: its derivative along a per-slot tangent is the weighted
       mean of the tangent (the operator is linear in what it averages).
    """
    from jaxmali.inversion import observations as obs

    # 1
    w = obs.epoch_windows(cast("np.ndarray", [2005, 2012]), 2004)
    assert np.allclose(w[:, 0], [1.0 + 181 / 365, 8.0 + 181 / 365]) and np.allclose(
        w[:, 1] - w[:, 0], 1.0
    )
    # 2 — an adaptive schedule over three model years: dts in years, a dead slot per interval
    dts = np.array([0.3, 0.45, 0.25, 0.0, 0.6, 0.4, 0.0, 0.2, 0.5, 0.3, 0.0])
    live = dts > 0
    t_ends = np.cumsum(dts)
    assert abs(t_ends[-1] - 3.0) < 1e-12
    u = np.array([1.0, 2.0, 3.0, 99.0, 4.0, 5.0, 99.0, 6.0, 7.0, 8.0, 99.0])  # dead slots read junk
    windows = np.array([[0.2, 1.2], [1.5, 2.5], [0.0, 3.0]])

    def integral(a: float, b: float) -> float:
        tot = 0.0
        for k in range(len(dts)):
            if not live[k]:
                continue
            lo, hi = t_ends[k] - dts[k], t_ends[k]
            tot += u[k] * max(0.0, min(hi, b) - max(lo, a))
        return tot

    want = np.array([integral(a, b) / (b - a) for a, b in windows])
    got = np.asarray(obs.window_mean(cast("jax.Array", u), t_ends, dts, live, windows))
    assert np.allclose(got, want, rtol=0, atol=1e-13), (got, want)
    # the per-slot axis carries any trailing shape (cells x components)
    u3 = np.stack([u, 2 * u], axis=1)[:, None, :] * np.ones((1, 4, 1))
    got3 = np.asarray(obs.window_mean(cast("jax.Array", u3), t_ends, dts, live, windows))
    assert got3.shape == (3, 4, 2) and np.allclose(got3[:, 2, 1], 2 * want, atol=1e-12)
    # 3
    cov = obs.window_coverage(t_ends, dts, live, np.vstack([windows, [[2.5, 3.5]]]))
    assert np.allclose(cov, [1.0, 1.0, 1.0, 0.5]), cov
    # 4
    step_field = np.where(np.arange(len(u)) < 4, 10.0, 20.0)
    m = float(
        np.asarray(obs.window_mean(cast("jax.Array", step_field), t_ends, dts, live, windows[:1]))[
            0
        ]
    )
    assert 10.0 < m < 20.0, m
    _assert_the_mean_is_linear_in_what_it_averages(u, t_ends, dts, live, windows)


def _assert_the_mean_is_linear_in_what_it_averages(
    u: np.ndarray, t_ends: np.ndarray, dts: np.ndarray, live: np.ndarray, windows: np.ndarray
) -> None:
    """Check the mean's derivative along a per-slot tangent is the tangent's mean.

    Args:
        u: The per-slot velocities.
        t_ends: The slots' end times.
        dts: The slots' steps.
        live: Whether each slot is live.
        windows: The windows.
    """
    from jaxmali.inversion import observations as obs

    # 5
    v = np.linspace(-1.0, 1.0, len(u))
    _, dm = jax.jvp(
        lambda x: obs.window_mean(x, t_ends, dts, live, windows),
        (jnp.asarray(u),),
        (jnp.asarray(v),),
    )
    assert np.allclose(
        np.asarray(dm),
        np.asarray(obs.window_mean(cast("jax.Array", v), t_ends, dts, live, windows)),
    )
