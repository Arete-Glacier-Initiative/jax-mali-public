"""The closed-form geometry pullback is the transpose of `qp_geometry`.

The adjoint's sweep consumes the retained QP geometry table ``(grad, qmeas)`` and pulls
``(grad_bar, qmeas_bar)`` back to the wedge's coordinates with ``assembly.geometry_pullback``
(``−G (Ḡᵀ G) + (q̄meas·qmeas) G`` per quadrature point, derived in that function's docstring)
instead of differentiating through ``jac / det / inv / grad``. The derivation is the claim; this row
is what makes it a gate: on random (non-degenerate) wedges, the closed form must equal ``jax.vjp``
of ``qp_geometry`` itself for random cotangents, and dropping either of its two terms must be
visible.

Unit: synthetic wedges, no reference data, no solver.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.solver.fo import assembly as _asm


def _random_wedges(n: int, seed: int) -> np.ndarray:
    """``n`` wedges, each a reference prism randomly sheared, scaled and translated.

    Every one has ``det != 0`` (the shear keeps the triangle's orientation), so the guard-free
    geometry is the one under test.

    Args:
        n: How many.
        seed: The generator's seed.

    Returns:
        The wedges' six corners each, ``(n, 6, 3)``.
    """
    rng = np.random.default_rng(seed)
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    out = np.empty((n, 6, 3))
    for e in range(n):
        a = np.eye(2) + 0.3 * rng.standard_normal((2, 2))
        if np.linalg.det(a) < 0.2:
            a = np.eye(2)
        xy = tri @ a.T * (0.5 + rng.random()) + rng.standard_normal(2)
        z0 = rng.standard_normal(3) * 0.1
        h = 0.2 + rng.random(3)
        out[e, :3, :2] = xy
        out[e, 3:, :2] = xy
        out[e, :3, 2] = z0
        out[e, 3:, 2] = z0 + h
    return out


def _reference_pullback() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Random wedges' QP geometry, random cotangents on it, and ``jax.vjp``'s pullback of them.

    Returns:
        The gradients and measures at the production rule's points, a random cotangent on each, and
        ``jax.vjp`` of `qp_geometry` applied to the two.
    """
    qw, _nb, dnb = _asm.VOLUME_RULES[8]  # the production rule (80 QPs)
    xcs = jnp.asarray(_random_wedges(64, 20260911))
    qwj, dnbj = jnp.asarray(qw), jnp.asarray(dnb)
    rng = np.random.default_rng(7)

    def geom(xc: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _asm.qp_geometry(xc, qwj, dnbj)

    grad, qmeas = jax.vmap(geom)(xcs)
    gbar = jnp.asarray(rng.standard_normal(grad.shape))
    qbar = jnp.asarray(rng.standard_normal(qmeas.shape))
    # coverage: the wedges are non-degenerate and both cotangents are live
    assert bool((qmeas > 0.0).all()), "a degenerate wedge would make the row vacuous"
    ref = jax.vmap(lambda xc, gb, qb: jax.vjp(geom, xc)[1]((gb, qb))[0])(xcs, gbar, qbar)
    return grad, qmeas, gbar, qbar, ref


def test_the_geometry_pullback_IS_the_transpose_of_qp_geometry_and_each_term_is_visible() -> None:
    """On random wedges the closed form is ``jax.vjp`` of `qp_geometry`, and each term shows."""
    grad, qmeas, gbar, qbar, ref = _reference_pullback()
    got = jax.vmap(_asm.geometry_pullback)(grad, qmeas, gbar, qbar)
    scale = float(jnp.abs(ref).max())
    err = float(jnp.abs(got - ref).max() / scale)
    # negative control: each term dropped in turn, the gradient term and the measure term
    only_g = jax.vmap(_asm.geometry_pullback)(grad, qmeas, gbar, jnp.zeros_like(qbar))
    only_q = jax.vmap(_asm.geometry_pullback)(grad, qmeas, jnp.zeros_like(gbar), qbar)
    nc_g = float(jnp.abs(only_g - ref).max() / scale)
    nc_q = float(jnp.abs(only_q - ref).max() / scale)
    print(
        f"\n  closed-form pullback vs jax.vjp(qp_geometry): max rel {err:.2e}; "
        f"NC drop the measure term {nc_g:.2e}, drop the gradient term {nc_q:.2e}"
    )
    assert err < 1e-12, (
        f"the closed-form geometry pullback disagrees with jax.vjp of qp_geometry "
        f"({err:.2e}): the derivation in `geometry_pullback` is wrong, not the band"
    )
    # the measure term is the smaller of the two on unit-scale wedges (~1e-3 of the
    # whole under random cotangents); a control fires when it moves the answer by
    # decades more than the two spellings differ, not by an absolute amount
    assert nc_g > 1e6 * err and nc_q > 1e6 * err, (
        nc_g,
        nc_q,
        err,
        "a negative control did not fire",
    )
    # and it is linear in the cotangent, as a transpose must be
    two = jax.vmap(_asm.geometry_pullback)(grad, qmeas, 2.0 * gbar, 2.0 * qbar)
    assert float(jnp.abs(two - 2.0 * got).max() / scale) < 1e-14


def _law_partials() -> tuple[float, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """The viscosity law's value, first partials and Hessian at random states.

    The states ``(A, ε², k)`` span ten decades.

    Returns:
        The law's exponent ``p``; ``S = (μ, ∂μ/∂A, ∂μ/∂ε², ∂μ/∂k)`` by the fill's own recipe; and
        `jax.hessian` of the law in ``(A, ε², k)``.
    """
    n, ff = 3.0, 1e-10
    p = 0.5 * (1.0 / n - 1.0)
    rng = np.random.default_rng(20260914)
    a = jnp.asarray(10.0 ** rng.uniform(-8, 2, 96))
    e = jnp.asarray(10.0 ** rng.uniform(-12, 2, 96))
    k = jnp.asarray(rng.uniform(-3, 3, 96))

    def law(x: jax.Array) -> jax.Array:
        return _asm.viscosity_qp(x[0], x[1], x[2], n, ff)

    # the fill's own recipe: one ``jax.linearize``, three unit tangents
    def s_of(
        a_: jax.Array, e_: jax.Array, k_: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        mu0, lin = jax.linearize(
            lambda a1, e1, k1: _asm.viscosity_qp(a1, e1, k1, n, ff), a_, e_, k_
        )
        z = jnp.zeros_like(a_)
        return (
            mu0,
            lin(jnp.ones_like(a_), z, z),
            lin(z, jnp.ones_like(a_), z),
            lin(z, z, jnp.ones_like(a_)),
        )

    mu, la, le, lk = jax.vmap(s_of)(a, e, k)
    h = jax.vmap(lambda a_, e_, k_: jax.hessian(law)(jnp.stack([a_, e_, k_])))(a, e, k)
    return p, mu, la, le, lk, h


def _closed_form_columns(
    p: float, mu: jax.Array, la: jax.Array, le: jax.Array, lk: jax.Array
) -> tuple[jax.Array, dict]:
    """The Hessian's columns from ``S`` alone, by the one function the kernel calls.

    A unit direction on each of ``(A, ε², k)`` in turn recovers a column.

    Args:
        p: The law's exponent.
        mu: The law's value.
        la: Its partial in ``A``.
        le: Its partial in ``ε²``.
        lk: Its partial in ``k``.

    Returns:
        A unit direction, and each column's three entries by column.
    """
    one, zero = jnp.ones_like(mu), jnp.zeros_like(mu)
    got = {}
    for col, (a_d, e_d, k_d) in enumerate(
        ((one, zero, zero), (zero, one, zero), (zero, zero, one))
    ):
        _mu_d, la_d, le_d, lk_d = _asm.state_tangent(
            mu[:, None],
            la[:, None],
            le[:, None],
            lk[:, None],
            p,
            a_d if col == 0 else None,
            e_d[:, None],
            k_d[:, None] if col == 2 else None,
        )
        got[col] = (la_d[:, 0], le_d[:, 0], lk_d[:, 0])
    return one, got


def _worst_column(got: dict, h: jax.Array) -> float:
    """The worst difference of the closed-form columns from `jax.hessian`'s.

    Args:
        got: The closed form's columns.
        h: The law's Hessian.

    Returns:
        The largest difference, relative to each entry's scale (absolute where the entry is zero).
    """
    worst = 0.0
    for col in range(3):
        for row, val in enumerate(got[col]):
            ref = h[:, row, col]
            scale = max(float(jnp.abs(ref).max()), 1e-300)
            worst = max(
                worst,
                float(jnp.abs(val - ref).max()) / scale
                if scale > 1e-300
                else float(jnp.abs(val).max()),
            )
    return worst


def _no_jax_hessian_under_src() -> None:
    """Clause 2: no `jax.hessian` call under ``src/``, read from the syntax tree.

    The tree, not the text: prose that names the construct it forbids is not a use of it.
    """
    import ast
    import os
    import pathlib

    src = pathlib.Path(_asm.__file__).resolve().parents[2]
    hits = []
    for f in src.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "hessian"
                and isinstance(node.value, ast.Name)
                and node.value.id == "jax"
            ):
                hits.append(f"{f.relative_to(src.parent)}:{node.lineno}")
    assert not hits, f"`jax.hessian` under src/: {hits} — a second-order table is being re-derived"
    assert os.path.exists(src / "solver" / "fo" / "assembly.py")


def test_the_laws_second_partials_are_CLOSED_FORM_from_S_and_jax_hessian_is_nowhere_under_src() -> (
    None
):
    """The law's second partials are closed-form from ``S``, with no `jax.hessian` under ``src/``.

    The geometry pullback's treatment, one order up on the law. The retained HVP spelling needs
    ``dS`` along a direction, i.e. the viscosity law's second partials; retaining them as a
    `jax.hessian` table costs memory per rank, rebuilt at every moved state. For
    ``μ = A (ε² + ff)^p e^k`` every second partial is a product of values already in
    ``S = (μ, ∂μ/∂A, ∂μ/∂ε², ∂μ/∂k)``, so `assembly.state_tangent` forms ``dS`` in about eight
    multiplies per QP with no transcendental and no table. Two clauses, 0 solves:

    1. the closed form against `jax.hessian` of the law itself at random ``(A, ε², k)`` spanning ten
       decades: every identity at round-off, and the identities the derivation rests on asserted as
       written: ``∂²μ/∂A² ≡ 0``, ``∂μ/∂k == μ``, ``∂²μ/∂A∂k = ∂μ/∂A``, ``∂²μ/∂ε²∂k = ∂μ/∂ε²``, so
       the row fires if `viscosity_qp`'s shape ever changes;
    2. `jax.hessian` appears nowhere under ``src/``: a derivative is evaluated once at the state and
       passed in, never re-derived inside the kernel being differentiated; a higher order extends
       that, it does not add a construct.
    """
    p, mu, la, le, lk, h = _law_partials()
    # the identities, as written
    assert float(jnp.abs(h[:, 0, 0]).max()) == 0.0, "∂²μ/∂A² is not identically zero"
    assert bool(jnp.array_equal(lk, mu)), "∂μ/∂k != μ — the stiffening is no longer exp(k)"
    assert float(jnp.abs(h[:, 0, 2] - la).max() / jnp.abs(la).max()) < 1e-14
    assert float(jnp.abs(h[:, 1, 2] - le).max() / jnp.abs(le).max()) < 1e-14
    one, got = _closed_form_columns(p, mu, la, le, lk)
    worst = _worst_column(got, h)
    print(f"\n  closed-form dS columns vs jax.hessian of the law: worst max-rel {worst:.2e}")
    assert worst < 1e-13, f"the closed-form second partials disagree with jax.hessian: {worst:.2e}"
    # negative control: the derivation is not the identity; drop the εε term and the column moves
    _, _, le_d0, _ = _asm.state_tangent(
        mu[:, None], la[:, None], le[:, None], lk[:, None], p, None, one[:, None], None
    )
    assert float(jnp.abs(le_d0[:, 0] - h[:, 1, 1]).max() / jnp.abs(h[:, 1, 1]).max()) < 1e-13
    only_first = le[:, None] * one[:, None]  # what a first-order-only spelling would hand back
    assert float(jnp.abs(only_first[:, 0] - h[:, 1, 1]).max() / jnp.abs(h[:, 1, 1]).max()) > 1e-1
    _no_jax_hessian_under_src()
