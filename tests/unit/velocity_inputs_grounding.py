"""The grounding-side arms of the solver-input rows (`test_velocity_inputs`).

The Dirichlet and marine-extension fixtures and their masks, and the wrapped rows' bodies:
the MISMIP melt gates as multiplications, the shared ramp kernel, the persistent compilation
cache, and the flood-fill, grounded-area and dynamic fractions against their hard rules.
"""

import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.parameterizations import extent

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, TypedDict

    _Densities = TypedDict("_Densities", {"rho_ice": float, "rho_ocean": float})

RHO = dict(rho_ice=910.0, rho_ocean=1028.0)


_DIRI_H = jnp.array([1000.0, 0.0, 0.0, 1000.0])


_DIRI_BED = jnp.array([100.0, 100.0, 100.0, 100.0])


_DIRI_ADJ = extent.MaskAdjacency(
    n_cells=4,
    n_edges_on_cell=np.array([3, 3, 3, 3]),
    cells_on_cell=np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]),
    cells_on_vertex=np.array([[0, 1, 2], [0, 2, 3]]),
    cells_on_edge=np.array([[0, 1], [0, 2], [0, 3]]),
)


N_IFACES = 3


def diri_masks(dirichlet_mask: np.ndarray | None) -> tuple:
    """MALI's masks on the Dirichlet fixture, with the Dirichlet mask given.

    Args:
        dirichlet_mask: The Dirichlet cells' mask, or None for none.

    Returns:
        ``extent.mali_masks``'s cell, edge and vertex masks.
    """
    return extent.mali_masks(
        _DIRI_ADJ,
        _DIRI_H,
        _DIRI_BED,
        sea_level=0.0,
        dynamic_thickness=10.0,
        dirichlet_mask=dirichlet_mask,
        **cast("dict[str, Any]", RHO),
    )


EXT_ADJ = extent.MaskAdjacency(
    n_cells=5,
    n_edges_on_cell=np.array([2, 2, 2, 2, 2]),
    cells_on_cell=np.array([[1, 5], [0, 2], [1, 3], [2, 4], [3, 5]]),
    cells_on_vertex=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
    cells_on_edge=np.array([[0, 1], [1, 2], [2, 3], [3, 4]]),
)


EXT_RHO: "_Densities" = dict(rho_ice=910.0, rho_ocean=1028.0)


def masks_and_marine_extension(h: jax.Array, bed: jax.Array) -> tuple:
    """MALI's cell mask on the extension fixture and its marine-extension map.

    Args:
        h: The thickness, in metres.
        bed: The bed elevation, in metres.

    Returns:
        ``(cell_mask, extension_map)``.
    """
    cell, _, _ = extent.mali_masks(
        EXT_ADJ, h, bed, sea_level=0.0, dynamic_thickness=10.0, **EXT_RHO
    )
    return cell, extent.marine_extension_map(EXT_ADJ, h, cast("np.ndarray", bed), cell, **EXT_RHO)


EXT_H = jnp.array([0.0, 500.0, 500.0, 500.0, 0.0])


EXT_BED = jnp.array([-900.0, -900.0, -900.0, 100.0, 100.0])


def check_the_mismip_melt_gates_are_multiplications_and_not_branches() -> None:
    """The other two gate sites in ``melt.py`` multiply, so a fractional gate survives."""
    from jaxmali.parameterizations.melt import MISMIP_H0, MISMIP_OMEGA, MISMIP_Z0

    rho_i, rho_o, sl = 910.0, 1028.0, 0.0
    bed = jnp.asarray([-50.0, -500.0, -50.0, -500.0, -500.0])
    h = jnp.asarray([100.0, 150.0, 100.0, 150.0, 0.0])

    def melt_of(hh: jax.Array) -> jax.Array:
        lower = jnp.maximum(bed, sl - hh * (rho_i / rho_o))
        return (
            -MISMIP_OMEGA
            * jnp.tanh((lower - bed) / MISMIP_H0)
            * jnp.maximum(MISMIP_Z0 - (lower - sl), 0.0)
        )

    # A fractional gate — what neither site produces in the default, and what both
    # resolutions of the BMB variant would produce.
    frac = jnp.asarray([0.0, 0.4, 0.0, 0.7, 0.0])

    def via_multiply(g: jax.Array) -> jax.Array:
        return jnp.sum(melt_of(h) * g)

    def via_select(g: jax.Array) -> jax.Array:
        return jnp.sum(jnp.where(g, melt_of(h), 0.0))

    # the derivative with respect to the gate is the term a branch discards
    d_mul = np.asarray(jax.grad(via_multiply)(frac))
    d_sel = np.asarray(jax.grad(via_select)(frac))
    active = np.asarray(frac) > 0
    assert np.all(d_mul[active] != 0.0), d_mul
    assert np.all(d_sel[active] == 0.0), (
        "the select is supposed to discard the gate's derivative — if it does not, "
        "this control has stopped being able to fire"
    )
    # and the value differs too, so the loss is not confined to the gradient
    assert not np.isclose(float(via_multiply(frac)), float(via_select(frac)))

    # The multiply's delta from the select: only the sign bit of gated-off zeros.
    bool_gate = jnp.asarray([False, True, False, True, False])
    mul = np.asarray(melt_of(h) * bool_gate.astype(h.dtype))
    sel = np.asarray(jnp.where(bool_gate, melt_of(h), 0.0))
    assert np.all(mul == sel) and np.abs(mul - sel).max() == 0.0
    differing = np.nonzero(mul.view(np.int64) != sel.view(np.int64))[0]
    assert differing.size > 0, (
        "the negative-zero delta is gone — either the law stopped "
        "producing negative melt or a normalization crept in; re-measure before "
        "citing 'bitwise by construction'"
    )
    assert np.all(mul[differing] == 0.0) and np.all(np.signbit(mul[differing]))
    assert np.all(sel[differing] == 0.0) and not np.any(np.signbit(sel[differing]))
    # and the gradient is bitwise identical at a boolean gate, which is why the
    # multiply is safe in the default, ahead of the variant that needs it
    gm = np.asarray(jax.grad(lambda hh: jnp.sum(melt_of(hh) * bool_gate.astype(hh.dtype)))(h))
    gs = np.asarray(jax.grad(lambda hh: jnp.sum(jnp.where(bool_gate, melt_of(hh), 0.0)))(h))
    assert np.array_equal(gm.view(np.int64), gs.view(np.int64))


def assert_the_ramp_closed_form_and_one_shared_kernel(
    R: dict, bed: jax.Array, h: jax.Array
) -> None:
    """Assert the ramp's closed-form slope, AD against FD, and one kernel for both fractions.

    Args:
        R: The ice and ocean densities.
        bed: The bed, per cell.
        h: The thickness sweep through flotation, flotation at index 4.
    """
    from jaxmali.parameterizations import extent

    for w in (2.0, 10.0, 50.0):
        frac = np.asarray(extent.albany_grounded_fraction(h, bed, width=w, **R))
        assert np.isclose(frac[4], 0.5, atol=1e-12), f"w={w}: not 1/2 at flotation"
        # Non-strict outside the transition: the compact kernel is exactly 0/1
        # beyond |excess| > w/2 (its defining property), so ties there are
        # correct; strictness is asserted across the centre.
        assert np.all(np.diff(frac) >= 0.0), f"w={w}: not monotone in H"
        assert frac[3] < frac[4] < frac[5], f"w={w}: not strictly increasing at the centre"
        assert frac.min() >= 0.0 and frac.max() <= 1.0, f"w={w}: out of [0,1]"
        g = np.asarray(
            jax.grad(
                lambda hh, w=w: jnp.sum(extent.albany_grounded_fraction(hh, bed, width=w, **R))
            )(h)
        )
        assert np.isclose(g[4], 15.0 / (8.0 * w), rtol=1e-10), (
            f"w={w}: slope at flotation {g[4]:.12g} != 15/(8w) = {15.0 / (8.0 * w):.12g} "
            "— the quintic's centre slope; a sigmoid reads 1/(4w), 7.5x shallower"
        )
        # AD vs central FD, away from and at the threshold
        for i in (2, 4, 6):
            eps = 1.0e-4 * w
            hp = h.at[i].add(eps)
            hm = h.at[i].add(-eps)
            fd = float(
                (
                    jnp.sum(extent.albany_grounded_fraction(hp, bed, width=w, **R))
                    - jnp.sum(extent.albany_grounded_fraction(hm, bed, width=w, **R))
                )
                / (2 * eps)
            )
            assert np.isclose(g[i], fd, rtol=1e-6), f"w={w} i={i}: AD {g[i]} vs FD {fd}"

    # (3) one kernel: the two fractions are complementary at the same width
    for w in (2.0, 10.0, 50.0):
        gr = np.asarray(extent.albany_grounded_fraction(h, bed, width=w, **R))
        fl = np.asarray(extent.floating_fraction(h, bed, sea_level=0.0, width=w, **R))
        assert np.allclose(gr + fl, 1.0, atol=1e-12), (
            f"w={w}: grounded + floating = {gr + fl} != 1 — the two fractions have "
            "drifted onto different smoothing kernels, which is exactly what "
            "_flotation_ramp exists to prevent"
        )


def check_the_persistent_compilation_cache_is_actually_configured() -> None:
    """The persistent cache's guard."""
    import os

    import jax

    cache_dir = jax.config.jax_compilation_cache_dir
    assert cache_dir, (
        "jax_compilation_cache_dir is unset, so nothing is cached ACROSS runs even "
        "though tests/conftest.py appears to configure a cache: its directory line is "
        "missing while its threshold line is set."
    )
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0, (
        "the threshold is not 0.0 — measured, ~133 of 136 entries each "
        "compile in under 50 ms and together carry most of the 24% saving, so any "
        "positive threshold filters out exactly the entries that matter"
    )
    # And the directory must carry the XLA:CPU parallelism. FO's adjoint is bitwise-different
    # between a 4-thread and a 1-thread compile (the forward is not), and JAX's cache key does not
    # cover it: identical keys, different results. So an entry compiled under one parallelism would
    # be silently reused under another, a contamination channel for the bitwise instruments. The tag
    # is the whole fix. A caller who overrides JAXMALI_JAX_CACHE_DIR owns the keying themselves.
    #
    # The parallelism is `runtime.xla_parallelism()` (the observed pool) and not a second reading of
    # the affinity here. The two are the same number in this process and differ in one that ran
    # `form_xla_pool`, and a gate that restated the affinity rule would go red on the production
    # path for being right about the pool. Whether the key follows the pool is
    # `tests/unit/test_xla_pool.py`'s question; this row only asks that the directory carries it.
    if "JAXMALI_JAX_CACHE_DIR" not in os.environ:
        from jaxmali.runtime import xla_parallelism

        parallelism = xla_parallelism()
        assert cache_dir.endswith(f"-p{parallelism}"), (
            f"the cache dir {cache_dir!r} does not carry the XLA:CPU parallelism "
            f"(-p{parallelism}), so a cache populated at a different pool width can "
            "be reused here and silently change the ADJOINT's reduction order"
        )


def check_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates() -> None:
    """The smooth flood fill: EXACT at the boolean limit, differentiable off it."""
    from jaxmali.mesh import operators as ops
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(7, 1)
    seed = jnp.asarray([False, False, False, False, False, False, True])
    grow = jnp.asarray([False, True, True, True, True, True, True])

    hard = np.asarray(ops.flood_fill(mesh, seed, grow)).astype(np.float64)
    hops = ops.flood_fill_hops(mesh, seed, grow)
    # a real chain, or the hard-limit claim is about a one-hop fill and proves little
    assert hops >= 4, f"only {hops} hops — this fixture does not exercise propagation"

    smooth_at_bool = np.asarray(
        ops.flood_fill_fraction(mesh, seed, grow.astype(jnp.float64), hops=hops)
    )
    assert np.array_equal(smooth_at_bool.view(np.int64), hard.view(np.int64)), (
        f"the fraction is not BITWISE the boolean fill at boolean input: {smooth_at_bool} vs {hard}"
    )
    # cell 0 is not growable, so the fill must not reach it — otherwise the oracle
    # itself is saturated and equality is trivial
    assert hard[0] == 0.0 and hard[1:].min() == 1.0, f"degenerate oracle: {hard}"

    # Off the boolean limit: monotone in the graph distance, and differentiable
    gf = jnp.asarray([0.0, 0.4, 0.9, 0.9, 0.9, 0.9, 1.0])
    frac = np.asarray(ops.flood_fill_fraction(mesh, seed, gf, hops=hops))
    assert frac[0] == 0.0, "a zero-growth cell must stay disconnected"
    assert frac[6] == 1.0, "the seed must stay fully connected"
    assert np.all(np.diff(frac[1:]) > 0.0), f"not monotone away from the seed: {frac}"
    assert frac.min() >= 0.0 and frac.max() <= 1.0, f"out of [0,1]: {frac}"

    g = np.asarray(
        jax.grad(lambda q: jnp.sum(ops.flood_fill_fraction(mesh, seed, q, hops=hops)))(gf)
    )
    assert np.all(g[1:6] > 0.0), (
        f"connectivity carries no derivative on the partial cells: {g} — this is the "
        "term the boolean fill withholds, and the whole reason for this function"
    )
    # AD vs central FD on the fraction itself
    for i in (2, 4):
        eps = 1.0e-6
        fd = float(
            (
                jnp.sum(ops.flood_fill_fraction(mesh, seed, gf.at[i].add(eps), hops=hops))
                - jnp.sum(ops.flood_fill_fraction(mesh, seed, gf.at[i].add(-eps), hops=hops))
            )
            / (2 * eps)
        )
        assert np.isclose(g[i], fd, rtol=1e-6), f"i={i}: AD {g[i]} vs FD {fd}"

    with pytest.raises(ValueError, match="non-negative"):
        ops.flood_fill_fraction(mesh, seed, gf, hops=-1)


def check_grounded_area_fraction_is_the_closed_form_cut_with_no_parameter() -> None:
    """The "smooth area fraction" construction: a closed-form cut, not a thickness ramp."""
    from jaxmali.parameterizations.extent import grounded_area_fraction as gaf

    # (1) the closed form, against independently-derived geometry
    table = [
        ("all grounded", [3.0, 2.0, 1.0], 1.0),
        ("all floating", [-3.0, -2.0, -1.0], 0.0),
        ("one positive, symmetric", [-1.0, -1.0, 1.0], 0.25),
        ("TWO positive (the bug)", [-1.0, 1.0, 1.0], 0.75),
        ("cut through a vertex", [-1.0, 0.0, 1.0], 0.5),
        ("one positive, skewed", [-3.0, -1.0, 1.0], 0.125),
    ]
    for name, phi, want in table:
        got = float(gaf(jnp.asarray(phi)))
        assert np.isclose(got, want, atol=1e-12), f"{name}: phi={phi} gave {got}, want {want}"

    # (2) the hard limit, bitwise — the requirement satisfied exactly, not approximately
    for phi, want in (([3.0, 2.0, 1.0], 1.0), ([-3.0, -2.0, -1.0], 0.0)):
        got = cast("Any", np.asarray(gaf(jnp.asarray(phi))))
        assert got.view(np.int64) == np.float64(want).view(np.int64), (
            f"phi={phi} is not BITWISE {want} — the boolean limit must be exact"
        )

    # (3) bounded, and monotone as one node rises through the cut
    rising = [float(gaf(jnp.asarray([-1.0, -1.0, t]))) for t in (-0.5, 0.0, 0.5, 1.0, 2.0)]
    assert all(0.0 <= v <= 1.0 for v in rising), rising
    assert all(b >= a for a, b in zip(rising, rising[1:])), f"not monotone: {rising}"

    # (4) differentiable, AD vs FD on every node, and no NaN in the saturated cases
    def total(phi: jax.Array) -> jax.Array:
        return jnp.sum(gaf(phi))

    for phi in ([-1.0, 0.3, 1.0], [-1.0, -0.2, 1.0], [-2.0, 0.5, 3.0]):
        p = jnp.asarray(phi)
        g = np.asarray(jax.grad(total)(p))
        assert np.all(g != 0.0), (
            f"phi={phi} has a zero gradient component {g} — the `den > 0` guard bug "
            "produced exactly this"
        )
        for i in range(3):
            eps = 1.0e-7
            fd = float((total(p.at[i].add(eps)) - total(p.at[i].add(-eps))) / (2 * eps))
            assert np.isclose(g[i], fd, rtol=1e-6, atol=1e-12), (
                f"phi={phi} node {i}: AD {g[i]} vs FD {fd}"
            )
    for phi in ([3.0, 2.0, 1.0], [-3.0, -2.0, -1.0]):
        g = np.asarray(jax.grad(total)(jnp.asarray(phi)))
        assert np.isfinite(g).all(), f"phi={phi} gave a non-finite gradient {g} (where-NaN)"

    # (5) vmapped over elements, as the assembly uses it
    batch = jnp.asarray([[3.0, 2.0, 1.0], [-1.0, 1.0, 1.0], [-3.0, -2.0, -1.0]])
    vals = np.asarray(jax.vmap(gaf)(batch))
    assert np.allclose(vals, [1.0, 0.75, 0.0], atol=1e-12), vals


def _straddle_chain() -> tuple:
    """The straddle chain: the dynamic-fraction rows' fixture, and its four axes are the point.

    A bare thickness vector **cannot see either of the ramp's two blockers**: no cell is demoted and
    none is bare, so a row on it passes with both channels missing. The straddle has four axes, and
    each is asserted to be occupied before any verdict is read:

        h  = [300, 12, 300, 50, 0, 0, 0, 0]     bed = -1000 throughout
                                     cells 4-7: bare (h = 0)
                                     cell 3:    demoted — h > H_dyn but the
                                                mask says not dynamic
                                     cell 1:    fractional — inside the compact
                                                support (5, 15)
                                     cells 0,2: saturated (well above)

    why cell 3 demotes, term for term against ``mali_masks``: it is a margin cell (neighbour 4 is
    ice-free), floating ((910/1028)*50 = 44.3 <= 1000), it has an open-ocean neighbour (cell 4,
    bed < 0, no ice), and ``h < 0.95 * thinnest`` where the thinnest non-margin iced neighbour is
    cell 2 at 300 m (50 < 285). Cell 2 is genuinely non-margin — both its neighbours carry ice —
    which is the load-bearing detail: get that wrong and ``thinnest`` falls back to the 1e36
    sentinel, the test becomes vacuously true, and everything demotes.

    Returns:
        ``(adj, h, bed, rho)``: the 8-cell chain's mask adjacency, the thickness, the bed, and the
        densities with the sea level.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import MaskAdjacency

    n = 8
    coc = _np.array(
        [[1, n], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7], [6, n]], dtype=_np.int32
    )
    adj = MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=_np.full(n, 2, dtype=_np.int32),
        cells_on_cell=coc,
        cells_on_vertex=_np.zeros((1, 3), dtype=_np.int32),
        cells_on_edge=_np.zeros((1, 2), dtype=_np.int32),
    )
    h = _np.array([300.0, 12.0, 300.0, 50.0, 0.0, 0.0, 0.0, 0.0])
    bed = _np.full(n, -1000.0)
    return adj, h, bed, dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)


def check_dynamic_fraction_is_the_hard_mask_at_width_none_and_live_across_the_threshold() -> None:
    """The dynamic-extent variant: the law, on a fixture that can see both channels."""
    from jaxmali.parameterizations.extent import dynamic_fraction, dynamic_fraction_edges

    sc = _the_straddle_and_its_two_stage_dynamic_bit()
    at_thr = jnp.asarray([300.0, sc.h_dyn, 300.0, 50.0, 0.0, 0.0, 0.0, 0.0])
    assert float(dynamic_fraction(at_thr, dynamic_thickness=sc.h_dyn, **sc.kw)[1]) == 0.0, (
        "h == dynamic_thickness must be NON-dynamic (MALI's strict >)"
    )

    # ---- (2) the hard limit is `mali_masks`, not `h > H_dyn` -----------------
    tiny = np.asarray(dynamic_fraction(sc.h, dynamic_thickness=sc.h_dyn, width=1e-9, **sc.kw))
    assert np.array_equal(tiny, sc.mask_dyn), (
        f"the hard limit reads {tiny} against mali_masks' {sc.mask_dyn} — a variant that "
        "does not reduce to the DEFAULT is a different model, not a smooth version of "
        "this one. This is the assertion that was 1.0 off on 14 humboldt cells"
    )
    assert not np.array_equal(sc.stage1, sc.mask_dyn), (
        "stage 1 and the mask agree on this fixture, so property (2) cannot fail — "
        "the demotion axis is not doing any work"
    )

    # ---- (3) the derivative: LIVE under the ramp, exactly zero under the mask -
    def _soft_sum(x: jax.Array) -> jax.Array:
        return jnp.sum(dynamic_fraction(x, dynamic_thickness=sc.h_dyn, width=sc.h_dyn, **sc.kw))

    d_soft = np.asarray(jax.grad(_soft_sum)(sc.h))
    d_hard = np.asarray(
        jax.grad(lambda x: jnp.sum(dynamic_fraction(x, dynamic_thickness=sc.h_dyn, **sc.kw)))(sc.h)
    )
    assert (d_hard == 0.0).all(), (
        f"the HARD mask has a nonzero derivative somewhere ({d_hard}) — it is a "
        "boolean staircase and its gradient is zero by construction"
    )
    assert d_soft[1] > 0.0, f"the ramp's derivative is dead at the fractional cell: {d_soft}"
    assert np.isfinite(d_soft).all(), f"a non-finite gradient entry: {d_soft}"
    # the peak slope is the quintic's, `rho'(1/2) = 1.875` per unit width, and
    # pinning it is what makes a silent kernel swap visible here.
    d_at_thr = jax.grad(
        lambda x: jnp.sum(dynamic_fraction(x, dynamic_thickness=sc.h_dyn, width=sc.h_dyn, **sc.kw))
    )(at_thr)
    assert abs(float(d_at_thr[1]) - 1.875 / sc.h_dyn) < 1e-12, float(d_at_thr[1])

    # ---- (4) A bare cell reads exactly 0.0 ----------------------------------
    bare = np.asarray(sc.h_np) <= 0.0
    assert (sc.frac_all[bare] == 0.0).all(), (
        f"bare cells read {sc.frac_all[bare]}, not exactly 0. A sigmoid reads 0.268941 "
        "here — 813/818/20/801 cells on the four staged bundles, and the ENTIRE "
        "padding on the padded FEM mesh. The `ring & ice` argument "
        "depends on this being exactly 0"
    )
    print(
        f"\ndynamic_fraction (compact quintic, width = dynamic_thickness): bare -> "
        f"{sc.frac_all[bare][0]:.6f}, fractional cell -> {sc.frac_all[1]:.6f}, "
        f"demoted cell -> {sc.frac_all[3]:.6f}, hard-limit max|d| -> "
        f"{np.max(np.abs(tiny - sc.mask_dyn)):.3e}; peak slope {float(d_at_thr[1]):.6f} "
        f"= 1.875/width"
    )

    # ---- (5) or -> max, bitwise at boolean input ----------------------------
    coe = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [1, -1]])
    e_hard = np.asarray(dynamic_fraction_edges(sc.mask_dyn, coe, sc.h.size))
    ref = np.array(
        [max(sc.mask_dyn[a], sc.mask_dyn[b] if 0 <= b < sc.h.size else 0.0) for a, b in coe],
        dtype=float,
    )
    assert np.array_equal(e_hard, ref), f"OR -> max is not bitwise the OR: {e_hard} vs {ref}"
    assert e_hard[-1] == sc.mask_dyn[1], "the pad slot changed an edge's value"


def _the_straddle_and_its_two_stage_dynamic_bit() -> types.SimpleNamespace:
    """The straddle chain, its axes asserted occupied, and the default held to `mali_masks`' bit.

    Returns:
        ``frac_all``, ``h``, ``h_dyn``, ``h_np``, ``kw``, ``mask_dyn``, ``stage1``, by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, dynamic_fraction, mali_masks

    h_dyn = 10.0
    adj, h_np, bed, rho = _straddle_chain()
    h = jnp.asarray(h_np)
    kw = dict(adj=adj, bed_topography=bed, **rho)
    cell_m, _, _ = mali_masks(adj, h_np, bed, dynamic_thickness=h_dyn, **rho)
    mask_dyn = ((np.asarray(cell_m).astype(np.int64) & MASK_DYNAMIC_ICE) != 0).astype(float)
    stage1 = (h_np > h_dyn).astype(float)

    # ---- the straddle, asserted before any verdict ---------------------------
    demoted = np.flatnonzero((stage1 > 0.5) & (mask_dyn < 0.5))
    assert demoted.size == 1 and demoted[0] == 3, (
        f"the fixture has {demoted.size} DEMOTED cells at {demoted.tolist()}, expected "
        "exactly cell 3. Without one, the demotion channel is untested and this row "
        "passes with it missing — which is what happened for two days"
    )
    assert int(np.sum(h_np <= 0.0)) == 4, "the fixture has no BARE cells"
    frac_all = np.asarray(dynamic_fraction(h, dynamic_thickness=h_dyn, width=h_dyn, **kw))
    interior = (frac_all > 1e-12) & (frac_all < 1.0 - 1e-12)
    assert int(interior.sum()) == 1 and interior[1], (
        f"the fixture has no FRACTIONAL cell (weights {frac_all}) — nothing straddles "
        "the ramp's support and the derivative arm is vacuous"
    )

    # ---- (1) width=None is `mali_masks`' TWO-stage bit, strict `>` included ----
    hard = np.asarray(dynamic_fraction(h, dynamic_thickness=h_dyn, **kw))
    assert np.array_equal(hard, mask_dyn), (
        f"the DEFAULT reads {hard} against mali_masks' {mask_dyn} — the declaration in "
        "`VARIANTS` says these are the same function"
    )
    assert not np.array_equal(hard, stage1), (
        "the default equals stage 1 on this fixture, so the demotion axis is idle"
    )
    return types.SimpleNamespace(
        frac_all=frac_all, h=h, h_dyn=h_dyn, h_np=h_np, kw=kw, mask_dyn=mask_dyn, stage1=stage1
    )


def check_dynamic_fraction_vertices_is_OR_to_max_and_is_the_FEM_ramps_settled_form() -> None:
    """The element weight, and the form is determined, not chosen."""
    from jaxmali.parameterizations.extent import (
        dynamic_fraction,
        dynamic_fraction_edges,
        dynamic_fraction_vertices,
    )

    h_dyn = 10.0
    adj, h_np, bed, rho = _straddle_chain()
    h = jnp.asarray(h_np)
    kw = dict(adj=adj, bed_topography=bed, **rho)
    hard = np.asarray(dynamic_fraction(h, dynamic_thickness=h_dyn, **kw))
    soft = np.asarray(dynamic_fraction(h, dynamic_thickness=h_dyn, width=h_dyn, **kw))
    # vertexDegree 3, with a pad slot in the last row. Row 1 is the mixed triangle
    # the area cut would disagree on: cells (1, 2, 3) read 12 / 300 / 50 m, so one
    # is fractional, one saturated and one demoted — the marine-margin band's own
    # shape rather than a synthetic mix.
    cov = np.array([[0, 1, 2], [1, 2, 3], [3, 4, 5], [0, 0, 0], [6, 7, -1]])

    # (1) or -> max, bitwise at boolean input — the hard-limit requirement.
    v_hard = np.asarray(dynamic_fraction_vertices(cast("jax.Array", hard), cov, h.size))
    ref = np.array(
        [max(hard[c] if 0 <= c < h.size else 0.0 for c in row) for row in cov], dtype=float
    )
    assert np.array_equal(v_hard, ref), f"OR -> max is not bitwise the ANY: {v_hard} vs {ref}"
    assert v_hard[1] == 1.0, (
        "a vertex with ONE dynamic cell out of three reads "
        f"{v_hard[1]}, not 1 — MALI's rule is ANY, and this is exactly where an AREA "
        "fraction would disagree with it"
    )
    assert hard[3] == 0.0 and soft[3] == 0.0, (
        f"cell 3 reads hard={hard[3]} soft={soft[3]}: it is the DEMOTED cell, so BOTH "
        "must be 0 — the default carries the demotion stage too, and if the two differ "
        "one of the paths has lost it"
    )
    # (2) the area-CUT alternative disagrees on that vertex, which is why it is not
    #     the form. Row 1 has cells (9.999, 10.001, 20.0): one below, two above.
    #     Any area-weighted rule returns < 1 there; any returns 1.
    assert (
        float(np.mean([hard[c] for c in cov[1]])) < 1.0
        or float(np.mean([soft[c] for c in cov[1]])) < 1.0
    ), "the mixed-triangle fixture is not mixed — the discriminator is vacuous"
    assert (
        float(np.mean([soft[c] for c in cov[1]]))
        < 1.0
        < float(max(soft[c] for c in cov[1])) + 1e-12
    ), "row 1 is not a MIXED triangle under the ramp"
    v_soft_row1 = float(
        np.asarray(dynamic_fraction_vertices(cast("jax.Array", soft), cov, h.size))[1]
    )
    assert v_soft_row1 == 1.0, (
        f"the MIXED triangle reads {v_soft_row1} under the ramp, not 1 — `max` must "
        "still return the saturated cell's value, which is exactly where an AREA cut "
        "would return a fraction and disagree with MALI's ANY (8d84494)"
    )
    # (3) the pad slot cannot promote a vertex.
    assert v_hard[4] == max(hard[4], hard[5]), "the pad slot changed a vertex's value"
    # (4) LIVE under the ramp, and it is the same function as the edge sibling on a
    #     two-cell row, which is what "one convention" means operationally.
    v_soft = np.asarray(dynamic_fraction_vertices(cast("jax.Array", soft), cov, h.size))
    assert np.isfinite(v_soft).all() and (v_soft <= 1.0).all(), v_soft
    two = np.array([[0, 1], [1, 3]])
    assert np.array_equal(
        np.asarray(dynamic_fraction_vertices(cast("jax.Array", soft), two, h.size)),
        np.asarray(dynamic_fraction_edges(cast("jax.Array", soft), two, h.size)),
    ), "the vertex and edge rules disagree on a two-cell row — they are one rule"


def conservation_residual(
    kernel: "Callable[..., jax.Array]", width: float, *, n: int = 400
) -> float:
    """The conservation residual of a flotation-gated melt source on cells across the contour.

    ``|applied_smooth - applied_boolean| / applied_boolean``. The fixture is the point: a column of
    cells whose flotation excess sweeps a fixed physical range, with a smooth melt field and smooth
    cell areas along it. A uniform melt field would make the residual identically zero for any
    antisymmetric kernel and the row would pass on a broken one — the uniform-fixture trap the
    Wachspress case shows at 5.5e-15.

    Args:
        kernel: The smoothing kernel, of the flotation excess and the width.
        width: The ramp width (m).
        n: The cell count.

    Returns:
        The relative residual.
    """
    import numpy as np

    # excess in metres, spanning +-200 m so a 10-40 m ramp is fully interior
    excess = jnp.asarray(np.linspace(-200.0, 200.0, n))
    # melt and area both vary along the contour normal, so the first moment is
    # genuinely exercised and the second-order term is the leading error
    melt = jnp.asarray(1.0 + 0.004 * np.asarray(excess) + 1e-5 * np.asarray(excess) ** 2)
    area = jnp.asarray(1.0 + 0.002 * np.asarray(excess))
    w_cell = np.full(n, float(width))
    hard = jnp.asarray((np.asarray(excess) > 0.0).astype(float))
    soft = kernel(excess, jnp.asarray(w_cell))
    applied_hard = float(jnp.sum(area * melt * hard))
    applied_soft = float(jnp.sum(area * melt * soft))
    return abs(applied_soft - applied_hard) / applied_hard
