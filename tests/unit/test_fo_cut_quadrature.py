"""Cut-element quadrature, gated at the kernel level.

The threshold declaration (`thresholds.py: glp_cut_element_quadrature`) banks the retrodiction:
Albany's pointwise beta-zeroing converges to the cut integral (1.46e-01 -> 4.47e-04 over 16x
refinement) and the area fraction is zeroth-moment exact / first-moment wrong (0.518519 vs the cut's
0.283951 at a beta varying 1 -> 9). This file gates the build against the same oracles:

* Coverage = hard limit: the area induced by the cut weights equals
  `extent.grounded_area_fraction`'s closed form on every sign pattern, and the uncut cases are
  bitwise.
* The exact integral (rung 1): the cut rule integrates a P1 integrand over the sub-region exactly
  (the rule is degree-8 per sub-triangle), where the area fraction (rung 2) errs by precisely the
  first moment.
* Continuity at the topology switch (the declared second-order kink): the value is continuous as a
  nodal phi crosses zero: the vanishing sub-triangle carries vanishing weight.
* Gradient finiteness: the crossing denominators are guarded, so d(integral)/d(phi) is finite
  everywhere including uniform-sign elements where the crossings are unused.

Every fixture straddles by construction and the straddle is asserted (a uniform fixture can certify
broken code).
"""

from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike
from test_fct import module_with
from test_fo_depth_integrated import assembly_case, residual_misses, residual_on_bank

from jaxmali.parameterizations.extent import grounded_area_fraction
from jaxmali.parameterizations.friction import power_law_beta
from jaxmali.solver.fo import assembly as A
from jaxmali.solver.fo.assembly import (
    TRI8_BF,
    TRI8_P,
    TRI8_W,
    basal_kernel,
    cut_triangle_quadrature,
)

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid

_TB = jnp.asarray(TRI8_BF)
_TW = jnp.asarray(TRI8_W)


def _cut_integral(phi: ArrayLike, f_nodes: ArrayLike) -> jax.Array:
    """int_{phi>0} f over the reference triangle (area 1/2), f P1 nodal.

    Args:
        phi: The nodal flotation.
        f_nodes: The integrand at the nodes.

    Returns:
        The integral, by the cut rule.
    """
    tb, tw = cut_triangle_quadrature(jnp.asarray(phi), _TB, _TW)
    return jnp.sum(tw * (tb @ jnp.asarray(f_nodes)))


def _exact_sub_integral(phi: ArrayLike, f: ArrayLike) -> float:
    """The closed-form oracle from `test_item8...` (geometry, not quadrature).

    Args:
        phi: The nodal flotation.
        f: The integrand at the nodes.

    Returns:
        The integral, from the geometry.
    """
    verts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    phi = np.asarray(phi, dtype=float)
    f = np.asarray(f, dtype=float)
    pos = phi > 0.0
    if pos.all():
        return float(0.5 * np.mean(f))
    if not pos.any():
        return 0.0
    one_pos = pos.sum() == 1
    k = int(np.flatnonzero(pos)[0]) if one_pos else int(np.flatnonzero(~pos)[0])
    others = [j for j in range(3) if j != k]
    cuts, fcuts = [], []
    for j in others:
        t = phi[k] / (phi[k] - phi[j])
        cuts.append(verts[k] + t * (verts[j] - verts[k]))
        fcuts.append(f[k] + t * (f[j] - f[k]))
    tri = np.array([verts[k], cuts[0], cuts[1]])
    area = 0.5 * abs(
        (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
        - (tri[2, 0] - tri[0, 0]) * (tri[1, 1] - tri[0, 1])
    )
    sub = area * float(np.mean([f[k], fcuts[0], fcuts[1]]))
    return sub if one_pos else float(0.5 * np.mean(f)) - sub


# Every sign pattern, asserted below to cover counts {0, 1, 2, 3}.
_PATTERNS = [
    np.array([2.0, 1.0, 3.0]),  # 3 grounded
    np.array([-2.0, -1.0, -3.0]),  # 0
    np.array([1.0, -0.5, -2.0]),  # 1, at vertex 0
    np.array([-0.5, 1.0, -2.0]),  # 1, at vertex 1
    np.array([-0.5, -2.0, 1.0]),  # 1, at vertex 2
    np.array([1.0, 0.5, -2.0]),  # 2, floating vertex 2
    np.array([1.0, -2.0, 0.5]),  # 2, floating vertex 1
    np.array([-2.0, 1.0, 0.5]),  # 2, floating vertex 0
]


def test_the_cut_area_equals_the_closed_form_on_every_sign_pattern() -> None:
    """The cut area equals the closed form on every sign pattern.

    Coverage = hard limit, computed: sum of the cut weights / reference area is
    `grounded_area_fraction` on all 8 patterns — the falsification condition on the construction
    itself.
    """
    counts = set()
    for phi in _PATTERNS:
        counts.add(int((phi > 0).sum()))
        tb, tw = cut_triangle_quadrature(jnp.asarray(phi), _TB, _TW)
        frac = float(jnp.sum(tw) / jnp.sum(_TW))
        want = float(grounded_area_fraction(jnp.asarray(phi)))
        assert abs(frac - want) < 1e-14, f"phi={phi}: cut area {frac} vs closed form {want}"
        # every mapped point stays inside the parent (barycentric in [0, 1]).
        assert float(jnp.min(tb)) >= -1e-15 and float(jnp.max(tb)) <= 1.0 + 1e-15
        # and inside the sub-region: wherever a point carries weight, phi >= 0.
        phi_q = np.asarray(tb @ jnp.asarray(phi))
        w = np.asarray(tw)
        assert (phi_q[w > 1e-30] >= -1e-12).all(), "a weighted point sits in the floating region"
    assert counts == {0, 1, 2, 3}, f"the fixture does not straddle: {sorted(counts)}"


def test_the_uncut_cases_are_bitwise_the_reference_rule() -> None:
    """The uncut cases are bitwise the reference rule.

    A wholly-grounded element maps the rule onto itself (case 7 is the identity); a wholly-floating
    one carries weight exactly 0 — the states where Albany's 16 pointwise tests are unanimous, i.e.
    the hard limit.
    """
    tb, tw = cut_triangle_quadrature(jnp.asarray(_PATTERNS[0]), _TB, _TW)
    np.testing.assert_array_equal(np.asarray(tb[:16]), np.asarray(_TB))
    np.testing.assert_array_equal(np.asarray(tw[:16]), np.asarray(_TW))
    np.testing.assert_array_equal(np.asarray(tw[16:]), 0.0)
    tb0, tw0 = cut_triangle_quadrature(jnp.asarray(_PATTERNS[1]), _TB, _TW)
    np.testing.assert_array_equal(np.asarray(tw0), 0.0)


def test_the_cut_rule_is_exact_where_the_area_fraction_is_first_moment_wrong() -> None:
    """The cut rule is exact where the area fraction is first-moment wrong.

    Rung 1 vs rung 2, on the banked fixture: beta varies 1 -> 9 across a cut element. The cut rule
    reproduces the exact sub-integral to quadrature precision; the area fraction reads the banked
    0.518519 against the exact 0.283951: an 83 % overprediction that is the first moment, and the
    whole reason for the cut rule.
    """
    phi = np.array([1.0, -0.5, -2.0])
    beta = np.array([1.0, 4.0, 9.0])
    exact = _exact_sub_integral(phi, beta)
    got = float(_cut_integral(phi, beta))
    assert abs(got - exact) < 1e-14, f"cut integral {got} vs exact {exact}"
    # the banked numbers, reproduced rather than transcribed (a transcription is
    # not a citation): the exact cut integral is 23/81 and the area-fraction
    # substitute (2/9) * int_e beta = 14/27 — the threshold declaration's
    # 0.283951 / 0.518519 pair, recomputed from the geometry here.
    area_frac = float(grounded_area_fraction(jnp.asarray(phi)))
    rung2 = area_frac * 0.5 * float(np.mean(beta))
    np.testing.assert_allclose(exact, 23.0 / 81.0, rtol=1e-12)
    np.testing.assert_allclose(rung2, 14.0 / 27.0, rtol=1e-12)
    np.testing.assert_allclose(exact, 0.283951, rtol=1e-5)
    np.testing.assert_allclose(rung2, 0.518519, rtol=1e-5)
    # at constant beta the two rungs agree exactly — zeroth-moment exactness.
    exact_const = _exact_sub_integral(phi, np.ones(3))
    rung2_const = area_frac * 0.5
    assert abs(exact_const - rung2_const) < 1e-14
    got_const = float(_cut_integral(phi, np.ones(3)))
    assert abs(got_const - exact_const) < 1e-14


def test_value_and_first_derivative_are_continuous_at_the_topology_switch() -> None:
    """The value and its first derivative are continuous at the topology switch.

    The declared kink is second order: as phi_2 crosses 0 (sub-triangle <-> quadrilateral) the
    integral and its gradient are continuous, because the appearing sub-triangle carries vanishing
    area.
    """
    beta = jnp.array([1.0, 4.0, 9.0])

    def integral(p2: ArrayLike) -> jax.Array:
        return _cut_integral(jnp.array([1.0, -0.5, p2]), beta)

    eps = 1e-7
    below, above = float(integral(-eps)), float(integral(eps))
    assert abs(above - below) < 1e-6, f"value jumps at the switch: {below} vs {above}"
    g_below = float(jax.grad(integral)(-eps))
    g_above = float(jax.grad(integral)(eps))
    # d(value)/d(phi_2) is continuous (the kink is in the second derivative).
    assert abs(g_above - g_below) < 1e-5, f"gradient jumps: {g_below} vs {g_above}"
    assert np.isfinite(g_below) and np.isfinite(g_above)


def test_gradients_are_finite_on_every_sign_pattern_including_uniform() -> None:
    """Gradients are finite on every sign pattern, uniform ones included.

    The where-NaN register's convention, verified: the unused crossing parameters are
    denominator-guarded, so uniform-sign elements — where every crossing is unused — carry a finite
    gradient, and so does every straddle.
    """
    beta = jnp.array([1.0, 4.0, 9.0])
    for phi in _PATTERNS:
        g = jax.grad(lambda p: _cut_integral(p, beta))(jnp.asarray(phi))
        assert bool(jnp.all(jnp.isfinite(g))), f"non-finite d(integral)/d(phi) at phi={phi}"
    # and the gradient is nonzero on a straddle (a severed path could pass the
    # finiteness row) — the boundary term of a moving cut is real physics.
    g = jax.grad(lambda p: _cut_integral(p, beta))(jnp.asarray(_PATTERNS[2]))
    assert float(jnp.max(jnp.abs(g))) > 1e-3


def test_fd_agreement_through_the_cut_on_a_straddle() -> None:
    """AD agrees with FD through the cut on a straddle.

    AD == FD through the moving cut, away from the topology switch — the derivative includes the
    boundary-motion term and it is the correct one.
    """
    beta = jnp.array([1.0, 4.0, 9.0])
    phi0 = jnp.array([1.0, -0.5, -2.0])
    d = jnp.array([0.3, 0.2, -0.1])

    def f(t: ArrayLike) -> jax.Array:
        return _cut_integral(phi0 + t * d, beta)

    eps = 1e-6
    fd = (float(f(eps)) - float(f(-eps))) / (2 * eps)
    ad = float(jax.grad(f)(0.0))
    assert abs(ad - fd) < 1e-8 * max(1.0, abs(fd)), f"AD {ad} vs FD {fd}"


# ---------------------------------------------------------------------------
# The mode inside the real kernel — `basal_kernel` is the single physics
# source both `fo_residual` and `fo_jacobian_blocks` consume (jacfwd over it),
# so driving it here drives the shipped path, vmap/jacfwd shape included.
# ---------------------------------------------------------------------------

_RHO_I, _RHO_O = 910.0, 1028.0


def _mini_grid(mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        rho_ice=_RHO_I,
        rho_ocean=_RHO_O,
        use_glp=True,
        glp_mode=mode,
        glp_width=None,
        basal_power=3.0,
        u_norm_reg=1.0e-6,
        n_eff_type="field",
        zero_n_floating_nodes=False,
        zero_beta_floating=None,  # the FOGrid default: GLP decides
    )


# One basal triangle in physical coords; nodal fields chosen so beta varies
# materially across the element (the acceptance fixture's whole point).
_BC = jnp.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0]])
_UB = jnp.array([[10.0, 1.0], [40.0, -2.0], [90.0, 3.0]])
_MU = jnp.array([1.0, 4.0, 9.0])
_NE = jnp.array([2.0, 3.0, 5.0])


def _phi_to_hb(phi: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """The thickness and bed that give a nodal phi.

    Choose (h, b) reproducing a given nodal phi = rho_i*h + rho_o*b, with bed fixed at -500 m so
    flotation is genuinely in play.

    Args:
        phi: The nodal flotation.

    Returns:
        The thickness and the bed at the nodes.
    """
    b = jnp.full(3, -500.0)
    h = (jnp.asarray(phi) - _RHO_O * b) / _RHO_I
    return h, b


def _kernel(mode: str, phi: ArrayLike) -> jax.Array:
    h_b, b_b = _phi_to_hb(phi)
    return basal_kernel(_UB, _BC, h_b, b_b, _MU, _NE, _TW, _TB, cast("FOGrid", _mini_grid(mode)))


def test_cut_mode_is_bitwise_hard_on_uniform_sign_elements() -> None:
    """Cut mode is bitwise hard mode on uniform-sign elements.

    The hard limit, at the kernel: where Albany's 16 pointwise tests are unanimous the cut rule is
    the identity map (grounded) or zero weight (floating), so the two modes agree bitwise.
    """
    grounded = jnp.array([500.0, 800.0, 1200.0])
    np.testing.assert_array_equal(
        np.asarray(_kernel("cut", grounded)), np.asarray(_kernel("hard", grounded))
    )
    floating = jnp.array([-500.0, -800.0, -1200.0])
    r_cut = np.asarray(_kernel("cut", floating))
    np.testing.assert_array_equal(r_cut, np.asarray(_kernel("hard", floating)))
    np.testing.assert_array_equal(r_cut, 0.0)


def _grounded_polygon(phi: jax.Array) -> np.ndarray:
    """The grounded sub-triangle of the straddled element, in the barycentric plane.

    Args:
        phi: The nodal flotation, vertex 0 grounded.

    Returns:
        Vertex 0, then the crossings on edges 0-1 and 0-2.
    """
    h_b, b_b = _phi_to_hb(phi)
    h_b, b_b = cast("tuple[Any, Any]", (np.asarray(h_b), np.asarray(b_b)))
    verts2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # barycentric plane
    pn = np.asarray(phi)
    # crossings on edges 0-1 and 0-2 (vertex 0 grounded)
    t01 = pn[0] / (pn[0] - pn[1])
    t02 = pn[0] / (pn[0] - pn[2])
    poly = np.array(
        [
            verts2[0],
            verts2[0] + t01 * (verts2[1] - verts2[0]),
            verts2[0] + t02 * (verts2[2] - verts2[0]),
        ]
    )
    return poly


def _micro_triangle(poly: np.ndarray, i: int, j: int, k: int, up: int) -> np.ndarray:
    """One micro-triangle of the polygon's refinement, mapped into the polygon.

    Args:
        poly: The grounded polygon.
        i: The micro-cell's first index.
        j: The micro-cell's second index.
        k: The refinement.
        up: Whether the micro-cell is the upper of its pair.

    Returns:
        Its three vertices.
    """
    a = np.array([i, j]) / k
    b = np.array([i + 1, j]) / k
    c = np.array([i, j + 1]) / k
    if up:
        a, b, c = (
            np.array([i + 1, j]) / k,
            np.array([i + 1, j + 1]) / k,
            np.array([i, j + 1]) / k,
        )
    # map the unit-triangle micro-cell into the grounded polygon
    sub = np.stack(
        [poly[0] + p[0] * (poly[1] - poly[0]) + p[1] * (poly[2] - poly[0]) for p in (a, b, c)]
    )
    return sub


def _accumulate_micro_triangle(
    acc: np.ndarray,
    sub: np.ndarray,
    tri_p: np.ndarray,
    tri_w: np.ndarray,
    area_cross: float,
) -> None:
    # quadrature points of this micro-triangle, in (lam1, lam2)
    """Add one micro-triangle's friction to the oracle, by the degree-8 rule on it.

    Args:
        acc: The oracle's friction at the three nodes, added to in place.
        sub: The micro-triangle.
        tri_p: The rule's points.
        tri_w: The rule's weights.
        area_cross: The element's area, doubled.
    """
    pts = tri_p @ np.array([sub[1] - sub[0], sub[2] - sub[0]]) + sub[0]
    e1, e2 = sub[1] - sub[0], sub[2] - sub[0]
    ratio = abs(e1[0] * e2[1] - e1[1] * e2[0])
    lam = np.stack([1 - pts[:, 0] - pts[:, 1], pts[:, 0], pts[:, 1]], 1)
    w = tri_w * ratio * area_cross
    u0 = lam @ np.asarray(_UB)[:, 0]
    u1 = lam @ np.asarray(_UB)[:, 1]
    beta = np.asarray(
        power_law_beta(
            jnp.asarray(lam @ np.asarray(_MU)),
            jnp.asarray(lam @ np.asarray(_NE)),
            jnp.asarray(u0**2 + u1**2),
            power=3.0,
            u_norm_reg=1.0e-6,
        )
    )
    acc[:, 0] += (beta * u0 * w) @ lam
    acc[:, 1] += (beta * u1 * w) @ lam


def test_cut_mode_matches_an_independent_refined_oracle_on_a_straddle() -> None:
    """Cut mode matches an independent refined oracle on a straddle.

    Rung 1 at the kernel: on a straddled element the cut kernel equals an independent numpy
    quadrature — the exact grounded polygon triangulated and refined 32x, sharing no code with
    `cut_triangle_quadrature` — to smooth- integrand quadrature precision. Albany's own 16-point
    staircase (hard mode) is meanwhile far away, which is asserted so the row cannot pass vacuously.
    """
    phi = jnp.array([600.0, -300.0, -1200.0])  # one grounded vertex
    got = np.asarray(_kernel("cut", phi))

    # ---- the oracle: refined quadrature over the exact polygon, in numpy ----
    poly = _grounded_polygon(phi)
    # refine the grounded sub-triangle into k^2 congruent triangles
    k = 32
    tri_p, tri_w = np.asarray(TRI8_P), np.asarray(TRI8_W)
    bc_np = np.asarray(_BC)
    area_cross = np.linalg.norm(np.cross(bc_np[1] - bc_np[0], bc_np[2] - bc_np[0]))
    acc = np.zeros((3, 2))
    for i in range(k):
        for j in range(k - i):
            for up in (0, 1):
                if up and (i + j == k - 1):
                    continue
                sub = _micro_triangle(poly, i, j, k, up)
                _accumulate_micro_triangle(acc, sub, tri_p, tri_w, area_cross)

    denom = max(np.abs(acc).max(), 1e-300)
    rel = np.abs(got - acc).max() / denom
    hard = np.asarray(_kernel("hard", phi))
    rel_hard = np.abs(hard - acc).max() / denom
    print(f"\ncut vs refined oracle: {rel:.3e}; hard (staircase) vs oracle: {rel_hard:.3e}")
    assert rel < 5e-9, f"cut kernel disagrees with the independent refined oracle: {rel:.3e}"
    # the discriminator is real: Albany's 16-point staircase is orders away on
    # this straddle, so agreement above is not something any mode would show.
    assert rel_hard > 1e3 * rel


def test_cut_mode_survives_jacfwd_and_matches_fd() -> None:
    """Cut mode survives jacfwd and matches FD.

    The Jacobian path (`fo_jacobian_blocks` jacfwds this kernel): finite, and equal to FD through
    the same kernel.
    """
    phi = jnp.array([600.0, -300.0, -1200.0])

    def f(ub: jax.Array) -> jax.Array:
        h_b, b_b = _phi_to_hb(phi)
        return basal_kernel(
            ub, _BC, h_b, b_b, _MU, _NE, _TW, _TB, cast("FOGrid", _mini_grid("cut"))
        )

    jac = jax.jacfwd(f)(_UB)
    assert bool(jnp.all(jnp.isfinite(jac)))
    d = jnp.asarray(np.random.default_rng(3).standard_normal(_UB.shape))
    eps = 1e-5
    fd = (f(_UB + eps * d) - f(_UB - eps * d)) / (2 * eps)
    ad = jnp.einsum("nkml,ml->nk", jac, d)
    np.testing.assert_allclose(np.asarray(ad), np.asarray(fd), rtol=1e-6, atol=1e-9)


def test_the_cut_mode_is_selected_from_the_fo_mode_file_end_to_end() -> None:
    """The cut mode is selected from the FO mode file, end to end.

    A value that reaches the model only through a test's back door has never run as a configuration.
    `glp_smoothing = 'cut'` is parsed by the real reader path: the FO-owned `namelist.jaxmali`,
    never MALI's namelist.
    """
    import pytest as _pt

    from jaxmali.core.config import fo_modes_from_text

    assert fo_modes_from_text("glp_smoothing = 'cut'")["glp_smoothing"] == "cut"
    # an unknown value still raises (the no-silent-default clause)...
    with _pt.raises(NotImplementedError, match="glp_smoothing"):
        fo_modes_from_text("glp_smoothing = 'chop'")
    # ... and so does an unknown key — the file carries the five modes only
    with _pt.raises(NotImplementedError, match="unknown key"):
        fo_modes_from_text("glp_smothing = 'cut'")


def test_every_banked_volume_rule_is_EXACT_to_its_declared_degree() -> None:
    """Every banked volume rule is exact to its declared degree.

    The wedge volume rules, against an independent oracle: a rule that integrates monomials up to
    its declared degree exactly on the reference wedge, checked with
    `numpy.polynomial.legendre.leggauss` and a closed-form triangle moment, neither of which the
    implementation supplies.

    Why it exists. The production deck declares `Cubature Degree: 8` (its `albany_input.yaml:20`),
    and a wedge rule's triangle half must follow the declared scalar: Intrepid2 builds a wedge rule
    as `CubatureDirectTriDefault(d)` ⊗ `CubatureDirectLineGauss(d)`, so a declared scalar sets both.
    A construction that always used TRI4 is right for the interface's anisotropic [4, 3] default and
    for a declared scalar 4, where the triangle degree is 4 either way, and silently wrong for any
    other scalar.

    The oracle is the element the code does not supply: exact monomial integrals over the reference
    wedge (tri x line), from the Dirichlet formula `int_T x^a y^b = a! b! / (a+b+2)!` and
    `int_{-1}^{1} z^c = 2/(c+1)` for even `c`. No quadrature is used to compute the target.
    """
    import math

    import numpy as np

    from jaxmali.solver.fo.assembly import LINE_RULES, VOLUME_RULES

    def exact(a: int, b: int, c: int) -> float:
        """Exact integral of x^a y^b z^c over {tri} x [-1, 1].

        Args:
            a: The power of x.
            b: The power of y.
            c: The power of z.

        Returns:
            The integral.
        """
        tri = math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)
        line = 0.0 if c % 2 else 2.0 / (c + 1)
        return tri * line

    checked = 0
    for deg, ((tp, tw), (lp, lw)) in sorted(LINE_RULES.items()):
        qp = np.array([[px, py, pz] for (px, py) in tp for pz in lp])
        qw = np.array([wt * wl for wt in tw for wl in lw])
        assert qw.size == VOLUME_RULES[deg][0].size, f"deg {deg}: rule size disagrees"
        # The line half is Gauss-Legendre, verified against numpy's own nodes —
        # `leggauss(n)` is exact to 2n-1, and Intrepid2 takes ceil((deg+1)/2).
        n = math.ceil((deg + 1) / 2)
        gp, gw = np.polynomial.legendre.leggauss(n)
        assert lp.size == n, f"deg {deg}: {lp.size} line points, Intrepid2 takes {n}"
        np.testing.assert_allclose(np.sort(lp), np.sort(gp), atol=1e-15)
        np.testing.assert_allclose(lw[np.argsort(lp)], gw[np.argsort(gp)], atol=1e-15)

        # Exactness, the claim itself: every monomial of total degree <= deg.
        worst = 0.0
        for a in range(deg + 1):
            for b in range(deg + 1 - a):
                for c in range(deg + 1 - a - b):
                    got = float((qw * qp[:, 0] ** a * qp[:, 1] ** b * qp[:, 2] ** c).sum())
                    want = exact(a, b, c)
                    worst = max(worst, abs(got - want) / max(abs(want), 1.0))
                    checked += 1
        assert worst < 1e-14, (
            f"deg {deg}: worst monomial error {worst:.3e} — the rule is not exact to "
            "its own declared degree, so a deck asking for it gets a wrong integral"
        )
        print(f"  volume rule deg {deg}: {qw.size:>3} qp, exact to degree {deg}, worst {worst:.2e}")

    # Coverage, asserted: the check must be able to fail. A degree-4 triangle rule paired with a
    # degree-8 line (the pairing a triangle half fixed at 4 gives the production deck) must not be
    # exact to 8.
    (tp4, tw4), _ = LINE_RULES[4]
    _, (lp8, lw8) = LINE_RULES[8]
    qp = np.array([[px, py, pz] for (px, py) in tp4 for pz in lp8])
    qw = np.array([wt * wl for wt in tw4 for wl in lw8])
    bad = max(
        abs(float((qw * qp[:, 0] ** a * qp[:, 1] ** b).sum()) - exact(a, b, 0))
        for a in range(9)
        for b in range(9 - a)
    )
    assert bad > 1e-6, (
        f"TRI4 x LINE8 integrates degree-8 monomials to {bad:.3e} — if that is exact, "
        "this row cannot fail on the hard-coded-triangle defect it exists to catch"
    )
    print(
        f"\nVOLUME RULES: {len(LINE_RULES)} banked, {checked} monomials checked against a "
        f"closed-form oracle; the TRI4 x LINE8 pairing the old construction would have "
        f"built for hist_08 is off by {bad:.3e}"
    )


def test_the_basal_rule_is_the_decks_degree() -> None:
    """The basal side's rule is the deck's degree, 4 or 8.

    Intrepid2's TRI4 at 4, the volume rules' own, and TRI8 at 8, the only degrees a deck reaches.
    """
    from types import SimpleNamespace

    from jaxmali.solver.fo.assembly import BASAL_RULES, TRI4_W, basal_rule

    assert basal_rule(cast("FOGrid", SimpleNamespace(basal_cub_deg=4)))[0] is TRI4_W
    assert basal_rule(cast("FOGrid", SimpleNamespace(basal_cub_deg=8)))[1] is TRI8_BF
    assert set(BASAL_RULES) == {4, 8}


#: the grounded-node bank's passes: the deck's effective pressure, 1 and 1.7 under a constant
#: (where Albany sums the grounded nodes' basis functions and the value is not multiplied in, so
#: only the second can tell the two apart) and the grid's field
_NODAL_PASSES = ("constant_1", "constant_1p7", "field")


@pytest.fixture(scope="module")
def nodal_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict[str, str]]:
    """The grounded-node effective pressure's bank: its arrays and each pass's case directory.

    Args:
        mali_bank: The bank reader.
        tmp_path_factory: The session's directories.

    Returns:
        The arrays, and each pass's case.
    """
    leaves, a = mali_bank("mali_grounded_node_pressure")
    cases = {
        label: assembly_case(leaves, a, label, tmp_path_factory.mktemp(f"nodal_{label}"))
        for label in _NODAL_PASSES
    }
    return a, cases


def test_the_GROUNDED_NODE_effective_pressure_is_Albanys_on_its_bank(
    nodal_bank: tuple[dict, dict[str, str]],
) -> None:
    """Under ``Zero Effective Pressure On Floating Ice At Nodes`` the model's residual is Albany's.

    The bank holds Albany's residual at the first two Newton iterates of three assembly-truth
    passes on the 8 km MISMIP+ case at ``fab1754df3``, with GLP off and the option on: a constant
    effective pressure of 1, one of 1.7, and the grid's field. Albany starts from zero velocity, so
    the rule acts at the second iterate, on the basal nodes of sides with grounded and floating
    nodes. At each, N at a basal quadrature point is Albany's sum over the side's grounded nodes
    (``LandIce_BasalFrictionCoefficient_Def.hpp:523-549``). The model's residual is Albany's within
    the assembly-truth band at every node.

    Args:
        nodal_bank: The bank and its cases.
    """
    a, cases = nodal_bank
    for label in _NODAL_PASSES:
        misses = residual_misses(residual_on_bank(a, label, cases[label]).residuals)
        print(f"\n{label}: nodes beyond the band {misses}")
        assert not any(misses.values()), (label, misses)


#: each defect of the rule, as the assembly's source changed, and the passes it must fail
_NODAL_DEFECTS = {
    # N interpolated over every node of the side, the floating ones too
    "floating_nodes_too": (
        (
            "    elif grid.zero_n_floating_nodes:\n        # Albany's `Zero Effective Pressure On",
            "    elif False:\n        # Albany's `Zero Effective Pressure On",
        ),
        _NODAL_PASSES,
    ),
    # the constant's value multiplied in, which only a constant other than 1 tells apart
    "constant_multiplied_in": (
        (
            '        on = grounded if grid.n_eff_type == "constant" else grounded * ne_b\n',
            "        on = grounded * ne_b\n",
        ),
        ("constant_1p7",),
    ),
}


@pytest.mark.parametrize("defect", sorted(_NODAL_DEFECTS))
def test_the_grounded_node_row_is_red_on_a_defect(
    nodal_bank: tuple[dict, dict[str, str]], defect: str
) -> None:
    """The bank row is red on each defect of the rule, on every pass the defect acts on.

    Args:
        nodal_bank: The bank and its cases.
        defect: The defect, a key of `_NODAL_DEFECTS`.
    """
    (old, new), passes = _NODAL_DEFECTS[defect]
    changed = module_with(A, old, new)
    a, cases = nodal_bank
    for label in passes:
        misses = residual_misses(residual_on_bank(a, label, cases[label], changed).residuals)
        print(f"\n{defect} on {label}: nodes beyond the band {misses}")
        assert any(misses.values()), (defect, label, misses)


def test_the_NODAL_friction_export_takes_the_grounded_node_effective_pressure() -> None:
    """The nodal friction export takes the grounded-node effective pressure.

    Under the same option the heating export's beta at a basal node is Albany's nodal branch (the
    ``betaSolve`` MALI reads, ``:525-529``): N = 1 on a grounded node (``rho_i H + rho_w b > 0``)
    and 0 elsewhere, so a grounded node's flux is ``mu |u|^(p+1)`` in MALI's units and every other
    node's is zero — the ice-free ocean node included, which MALI's flotation mask (the export's own
    gate) does not zero. Can fail: N left at the deck's constant on an ice-free node, or the
    grounded test taken against sea level.
    """
    from jaxmali.core.constants import SECONDS_PER_YEAR as SPY
    from jaxmali.solver.fo.assembly import (
        ALBANY_STRESS_UNIT_PA,
        FOGrid,
        fo_basal_friction_flux_nodes,
    )

    p, reg = 1.0 / 3.0, 1.0e-4
    grid = FOGrid(
        coords=np.zeros((4, 3)),
        conn=np.zeros((0, 6), dtype=np.int64),
        node_gid0=np.arange(4, dtype=np.int64),
        basal_elems=np.zeros(0, dtype=np.int64),
        lateral_elems=np.zeros(0, dtype=np.int64),
        lateral_sides=np.zeros(0, dtype=np.int64),
        dirichlet_nodes=np.zeros(0, dtype=np.int64),
        dirichlet_comps=(0, 1),
        basal_power=p,
        u_norm_reg=reg,
        rho_ice=_RHO_I,
        rho_ocean=_RHO_O,
        n_glen=4.0,
        a_si=1e-24,
        homotopy=0.3,
        use_glp=False,
        n_eff_type="constant",
        n_eff_const=1.0,
        zero_n_floating_nodes=True,
        zero_beta_floating=None,  # the FOGrid default: GLP decides
    )
    # grounded, floating, ice-free ocean, ice-free land
    fields = dict(
        thickness=jnp.asarray([700.0, 400.0, 0.0, 0.0]),
        bed=jnp.asarray([-500.0, -500.0, -500.0, 300.0]),
        mu=jnp.asarray([2.0, 2.0, 2.0, 2.0]),
        n_eff=jnp.ones(4),
    )
    u = jnp.asarray([[30.0, 4.0], [50.0, 0.0], [20.0, 1.0], [5.0, 5.0]])
    flux = np.asarray(fo_basal_friction_flux_nodes(u, grid, fields, np.arange(4), sea_level=0.0))
    u_sq = np.asarray(u[:, 0] ** 2 + u[:, 1] ** 2)
    beta = 2.0 * np.sqrt(u_sq + reg) ** (p - 1.0) * ALBANY_STRESS_UNIT_PA
    want = beta * (np.sqrt(u_sq) / SPY) ** 2 * SPY
    np.testing.assert_allclose(flux[[0, 3]], want[[0, 3]], rtol=1e-13)
    assert flux[1] == 0.0 and flux[2] == 0.0, flux
