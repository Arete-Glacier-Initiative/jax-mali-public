"""Mesh operator identities on the synthetic mesh — exact by construction."""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import pytest

from jaxmali.mesh.operators import cell_to_edge, divergence, grad_edge
from jaxmali.mesh.synthetic import uniform_flow_on_edges

if TYPE_CHECKING:
    import jax
    import numpy as np

    from jaxmali.mesh.mesh import Mesh


def test_divergence_of_uniform_flow_is_zero_interior(mesh: "Mesh") -> None:
    """Uniform flow through constant thickness has zero divergence away from the boundary.

    Args:
        mesh: The synthetic mesh.
    """
    u = uniform_flow_on_edges(mesh, vx=100.0, vy=-40.0)
    flux = u * mesh.dv_edge  # constant "thickness" of 1
    div = divergence(mesh, flux)
    assert jnp.allclose(jnp.where(mesh.interior_cell_mask, div, 0.0), 0.0, atol=1e-12)


def test_total_divergence_is_zero(mesh: "Mesh") -> None:
    """No boundary edges exist -> every edge cancels in pairs: sum(div * area) == 0.

    Args:
        mesh: The synthetic mesh.
    """
    u = uniform_flow_on_edges(mesh, vx=37.0, vy=91.0)
    flux = u * mesh.dv_edge * (1.0 + 0.1 * jnp.arange(mesh.n_edges))  # arbitrary field
    total = jnp.sum(divergence(mesh, flux) * mesh.area_cell)
    assert jnp.abs(total) < 1e-6


def test_grad_edge_exact_for_linear_field(mesh: "Mesh") -> None:
    """Edge-normal gradient of f = a*x + b*y is exactly (a, b) projected on edge normals.

    Args:
        mesh: The synthetic mesh.
    """
    a, b = 3.0e-3, -7.0e-3
    f = a * mesh.x_cell + b * mesh.y_cell
    expected = uniform_flow_on_edges(mesh, vx=a, vy=b)  # same normal projection
    assert jnp.allclose(grad_edge(mesh, cast("jax.Array", f)), expected, atol=1e-12)


def test_cell_to_edge_preserves_constant(mesh: "Mesh") -> None:
    """Cell-to-edge averaging preserves a constant field.

    Args:
        mesh: The synthetic mesh.
    """
    assert jnp.allclose(cell_to_edge(mesh, jnp.full(mesh.n_cells, 5.0)), 5.0)


# ---------------------------------------------------------------------------
# Wachspress vertex -> cell
# ---------------------------------------------------------------------------
def _irregular_ring() -> "tuple[np.ndarray, ...]":
    """One irregular pentagon and a hexagon, hand-built.

    One irregular pentagon plus a hexagon, hand-built so this row needs no reference data and no
    mesh construction. The pentagon is deliberately non-cyclic and its "cell center" is deliberately
    not the vertex centroid — both are what make `1/k` wrong here (see the control below).

    Returns:
        The two cell centres' x and y, the vertices' x and y, each cell's vertices on its ring, and
        its vertex count.
    """
    import numpy as np

    xv = np.array([0.0, 2.0, 2.6, 1.1, -0.7, 3.5, 4.5, 5.0, 4.2, 3.1, 2.7])
    yv = np.array([0.0, -0.3, 1.4, 2.5, 1.6, -1.0, -0.8, 0.3, 1.4, 1.3, 0.4])
    voc = np.array(
        [
            [0, 1, 2, 3, 4, 0],  # pentagon: slot 5 is beyond k and must be ignored
            [5, 6, 7, 8, 9, 10],  # hexagon
        ],
        dtype=np.int64,
    )
    neoc = np.array([5, 6], dtype=np.int64)
    # Centers: a point strictly inside each ring, not the centroid.
    xc = np.array([1.05, 4.05])
    yc = np.array([1.30, 0.10])
    return xc, yc, xv, yv, voc, neoc


def _wachspress_on_the_ring() -> types.SimpleNamespace:
    """The irregular ring and its Wachspress weights.

    Returns:
        The ring's centres, vertices and vertex counts, and each cell's vertices, weights and valid
        slots.
    """
    from jaxmali.mesh.operators import wachspress_cell_weights

    xc, yc, xv, yv, voc, neoc = _irregular_ring()
    verts, w, valid = wachspress_cell_weights(xc, yc, xv, yv, voc, neoc)
    return types.SimpleNamespace(
        xc=xc, yc=yc, xv=xv, yv=yv, neoc=neoc, verts=verts, w=w, valid=valid
    )


def test_wachspress_weights_reproduce_linear_fields_on_an_irregular_ring() -> None:
    """Wachspress weights reproduce affine fields on an irregular ring.

    The defining property, used as the oracle: generalized barycentric coordinates reproduce affine
    fields exactly: ``sum_v lambda_v f(x_v, y_v) == f(x_c, y_c)`` for every ``f = a + b x + c y``.

    Why this oracle and not MALI's array. The MALI reference is stored on exactly one bundle and
    that mesh is a uniform hex grid, where every cell's weights are identical and equal to ``1/k``,
    so matching MALI there cannot distinguish a correct Wachspress implementation from ``1/k``: the
    uniform mesh has one distinct weight row over all its cells. Linear reproduction is an external
    mathematical characterization the implementation does not supply, and the ``1/k`` control below
    proves this ring discriminates.

    Partition of unity is asserted too, but it is the weak half: ``1/k`` satisfies it everywhere.
    """
    import numpy as np

    ring = _wachspress_on_the_ring()

    # Slots beyond k carry no weight, or the ring length means nothing.
    assert not ring.valid[0, 5], "the pentagon's 6th slot is inside k — the fixture is wrong"
    assert ring.w[0, 5] == 0.0, f"weight leaked into an out-of-ring slot: {ring.w[0, 5]}"
    assert np.allclose(ring.w.sum(axis=1), 1.0, atol=1e-13), (
        f"not a partition of unity: {ring.w.sum(axis=1)}"
    )

    rng = np.random.default_rng(2026)
    worst = 0.0
    for _ in range(8):
        a, b, c = rng.standard_normal(3)

        def f(
            x: np.ndarray,
            y: np.ndarray,
            a: float = a,
            b: float = b,
            c: float = c,
        ) -> np.ndarray:
            return a + b * x + c * y

        got = np.where(ring.valid, ring.w * f(ring.xv[ring.verts], ring.yv[ring.verts]), 0.0).sum(
            axis=1
        )
        worst = max(worst, float(np.abs(got - f(ring.xc, ring.yc)).max()))
    assert worst <= 1.0e-12, (
        f"Wachspress weights do NOT reproduce affine fields (worst {worst:.3e}) — they are "
        "not generalized barycentric coordinates of the cell center, whatever they agree with"
    )

    # Negative control, and it is what makes the fixture load-bearing: uniform
    # 1/k weights satisfy partition of unity and fail linear reproduction here.
    # Asserted to land (the weights really are uniform) before its verdict.
    uni = np.where(ring.valid, 1.0 / ring.neoc[:, None], 0.0)
    assert np.allclose(uni.sum(axis=1), 1.0), "NC did not APPLY: 1/k is not a partition of unity"
    nc_err = 0.0
    for _ in range(4):
        a, b, c = rng.standard_normal(3)
        got = np.where(
            ring.valid, uni * (a + b * ring.xv[ring.verts] + c * ring.yv[ring.verts]), 0.0
        ).sum(axis=1)
        nc_err = max(nc_err, float(np.abs(got - (a + b * ring.xc + c * ring.yc)).max()))
    assert nc_err > 1.0e-3, (
        f"NC did not FIRE: 1/k reproduces affine fields here to {nc_err:.3e}, so this ring "
        "is (near-)regular with its center at the vertex centroid and the row proves nothing "
        "— exactly the blindness the uniform MISMIP+ mesh has"
    )
    print(f"\nwachspress: linear reproduction {worst:.2e}; 1/k control {nc_err:.2e}")


def _assert_the_layer_axis_rides_through(
    rng: "np.random.Generator",
    xc: "np.ndarray",
    xv: "np.ndarray",
    verts: "np.ndarray",
    w: "np.ndarray",
) -> None:
    """A trailing layer axis rides through the gather, each layer the 1-D form's.

    Args:
        rng: The row's generator, which draws on from where the 1-D check left it.
        xc: The cell centres' x.
        xv: The vertices' x.
        verts: Each cell's vertices.
        w: Each cell's weights.
    """
    import numpy as np

    from jaxmali.mesh.operators import vertices_to_cells_wachspress

    n_lay = 4
    f2 = rng.standard_normal((xv.size, n_lay))
    got2 = np.asarray(vertices_to_cells_wachspress(jnp.asarray(f2), verts, w))
    assert got2.shape == (xc.size, n_lay), f"layer axis lost: {got2.shape}"
    for lay in range(n_lay):
        one = np.asarray(vertices_to_cells_wachspress(jnp.asarray(f2[:, lay]), verts, w))
        assert np.allclose(got2[:, lay], one, atol=1e-14), (
            f"layer {lay} of the 2-D form differs from the 1-D form on the same data — the "
            "trailing axis is being mixed into the weighted sum"
        )


def test_vertices_to_cells_wachspress_carries_a_layer_axis_and_matches_the_1d_form() -> None:
    """The Wachspress gather carries a layer axis, and matches the 1-D form.

    The traced gather: ``f(c) = sum_v w_cv f(v)``, and a trailing layer axis rides through untouched
    — MALI has the same routine twice (``_1d`` at ``mpas_li_setup.F:474-481``, ``_2d`` at
    ``:536-543``) and the dissipation consumer is the 2-D one, so a layer axis that silently
    broadcast the wrong way would corrupt every level but the first.
    """
    import numpy as np

    from jaxmali.mesh.operators import vertices_to_cells_wachspress, wachspress_cell_weights

    xc, yc, xv, yv, voc, neoc = _irregular_ring()
    verts, w, _ = wachspress_cell_weights(xc, yc, xv, yv, voc, neoc)
    rng = np.random.default_rng(7)
    f1 = rng.standard_normal(xv.size)
    got1 = np.asarray(vertices_to_cells_wachspress(jnp.asarray(f1), verts, w))
    assert np.allclose(got1, (w * f1[verts]).sum(axis=1), atol=1e-14)

    _assert_the_layer_axis_rides_through(rng, xc, xv, verts, w)


def test_neighbor_at_least_two_is_exact_at_boolean_input_and_smooth_between() -> None:
    """`neighbor_at_least_two` is exact at boolean input, and smooth between.

    The islands' combinator (`operators.neighbor_at_least_two`): `count(neighbours) > 1` as
    `max_{i<j}(f_i f_j)` = product of the two largest fractions, exact at boolean input, no scale
    introduced, finite gradients (including at ties, the max function's own kink).

    The boolean oracle is `neighbor_count(...) > 1`, an implementation this combinator shares
    nothing with (the row's external element).
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.mesh.operators import neighbor_at_least_two, neighbor_count
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(5, 4)
    rng = np.random.default_rng(7)
    # boolean sweeps, straddling asserted: patterns with 0, 1 and >= 2 true
    # neighbours must all occur, or exactness is asserted on nothing.
    seen = set()
    for _ in range(20):
        m = rng.random(mesh.n_cells) < 0.4
        want = np.asarray(neighbor_count(mesh, jnp.asarray(m)) > 1)
        got = np.asarray(neighbor_at_least_two(mesh, jnp.asarray(m, dtype=jnp.float64)))
        np.testing.assert_array_equal(got, want.astype(float))
        seen |= set(np.asarray(neighbor_count(mesh, jnp.asarray(m))).tolist())
    assert {0, 1} <= seen and max(seen) >= 2, f"neighbour counts seen: {sorted(seen)}"

    # fractional input: values in (0, 1), gradient finite and correct vs FD.
    f0 = jnp.asarray(rng.random(mesh.n_cells))

    def total(f: jax.Array) -> jax.Array:
        return jnp.sum(neighbor_at_least_two(mesh, f))

    g = jax.grad(total)(f0)
    assert bool(jnp.all(jnp.isfinite(g)))
    d = jnp.asarray(rng.standard_normal(mesh.n_cells))
    eps = 1e-6
    fd = (float(total(f0 + eps * d)) - float(total(f0 - eps * d))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.vdot(g, d)), fd, rtol=1e-6)
    # ties: two neighbours sharing the max — value must be m1*m2 == m1^2 there,
    # and the gradient stays finite.
    f_tie = jnp.zeros(mesh.n_cells).at[jnp.asarray([0, 2])].set(0.7)
    v = np.asarray(neighbor_at_least_two(mesh, f_tie))
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    g_tie = jax.grad(lambda f: jnp.sum(neighbor_at_least_two(mesh, f)))(f_tie)
    assert bool(jnp.all(jnp.isfinite(g_tie)))


def _assert_a_short_table_changes_the_counts(
    monkeypatch: pytest.MonkeyPatch,
    mesh: "Mesh",
    masks: dict[str, jnp.ndarray],
    traced_count: Callable[["Mesh", jnp.ndarray], jnp.ndarray],
) -> None:
    """A gather table short of its first column changes the counts, so the comparison can fail.

    Args:
        monkeypatch: Narrows the table for the call.
        mesh: The concrete mesh.
        masks: The row's masks, by name.
        traced_count: The scatter spelling.
    """
    import numpy as np

    from jaxmali.mesh import operators as ops

    orig = ops.neighbor_table
    landed = []

    def narrowed(m: "Mesh") -> jnp.ndarray | None:
        t = orig(m)
        landed.append(t is not None)
        return None if t is None else t[:, 1:]

    monkeypatch.setattr(ops, "neighbor_table", narrowed)
    short = ops.neighbor_count(mesh, masks["bool"])
    assert landed and all(landed), "the injection never reached the table"
    assert not np.array_equal(np.asarray(short), np.asarray(traced_count(mesh, masks["bool"])))


def test_the_NEIGHBOUR_reductions_GATHER_on_a_concrete_mesh_and_are_the_SCATTER_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The neighbour reductions gather on a concrete mesh, bit for bit the scatter.

    `neighbor_count` / `neighbor_any` read each cell's row of a gather table built from
    `cells_on_edge` on a concrete mesh, and the scatter over every edge on a traced one. Integer
    sums and booleans are exact in any order, so the two spellings must agree bit for bit, and so
    must `flood_fill`, whose hop is `neighbor_any`.

    The scatter arm is the same functions with the mesh traced (a `jax.jit` argument), so the oracle
    is the replaced spelling itself. Coverage, asserted: the concrete call lowers no scatter-add
    (the gather path ran) and the traced one does, and a table short of one column changes the
    counts (the injection asserted to have landed), so the comparison can fail. A mesh with an index
    outside ``[0, n_cells)`` takes the scatter, whose index rules decide it.

    Args:
        monkeypatch: Narrows the table for the control.
    """
    import dataclasses

    import jax
    import numpy as np

    from jaxmali.mesh import operators as ops
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(9, 7)
    rng = np.random.default_rng(20261031)
    n = mesh.n_cells
    traced_count = jax.jit(lambda m, x: ops.neighbor_count(m, x))
    traced_any = jax.jit(lambda m, x: ops.neighbor_any(m, x))
    traced_fill = jax.jit(lambda m, s, g: ops.flood_fill(m, s, g))
    masks = {
        "bool": jnp.asarray(rng.random(n) < 0.35),
        "int32, signed": jnp.asarray(rng.integers(-2, 3, n), dtype=jnp.int32),
        "float": jnp.asarray(rng.random(n) * 2.0 - 0.5),
    }
    assert ops.neighbor_table(mesh) is not None, "a concrete in-range mesh builds its table"
    for name, x in masks.items():
        for got, ref in (
            (ops.neighbor_count(mesh, x), traced_count(mesh, x)),
            (ops.neighbor_any(mesh, x), traced_any(mesh, x)),
        ):
            assert got.dtype == ref.dtype and got.shape == ref.shape, name
            assert np.array_equal(np.asarray(got), np.asarray(ref)), name
    for _ in range(4):
        seed = jnp.asarray(rng.random(n) < 0.05)
        grow = jnp.asarray(rng.random(n) < 0.6)
        got, ref = ops.flood_fill(mesh, seed, grow), traced_fill(mesh, seed, grow)
        assert np.array_equal(np.asarray(got), np.asarray(ref))
        assert int(got.sum()) > int(seed.sum()), "the fill grew nothing: it cannot fail"
    # the concrete call gathers; the traced one scatters
    x = masks["int32, signed"]
    assert "scatter-add" not in str(jax.make_jaxpr(lambda v: ops.neighbor_count(mesh, v))(x))
    assert "scatter-add" in str(jax.make_jaxpr(lambda m, v: ops.neighbor_count(m, v))(mesh, x))
    # an index out of range: no table, so the scatter decides
    coe = jnp.asarray(mesh.cells_on_edge).at[0, 1].set(n)
    assert ops.neighbor_table(dataclasses.replace(mesh, cells_on_edge=coe)) is None
    # Negative control: a table short of its first column must change the counts
    _assert_a_short_table_changes_the_counts(monkeypatch, mesh, masks, traced_count)
