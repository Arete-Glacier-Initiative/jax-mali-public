"""Solver-input closures: formula checks on hand-built states (pure functions)."""

from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from velocity_inputs_grounding import (
    EXT_ADJ,
    EXT_BED,
    EXT_H,
    EXT_RHO,
    N_IFACES,
    RHO,
    assert_the_ramp_closed_form_and_one_shared_kernel,
    check_dynamic_fraction_is_the_hard_mask_at_width_none_and_live_across_the_threshold,
    check_dynamic_fraction_vertices_is_OR_to_max_and_is_the_FEM_ramps_settled_form,
    check_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates,
    check_grounded_area_fraction_is_the_closed_form_cut_with_no_parameter,
    check_the_mismip_melt_gates_are_multiplications_and_not_branches,
    check_the_persistent_compilation_cache_is_actually_configured,
    diri_masks,
    masks_and_marine_extension,
)
from velocity_inputs_margins import (
    assert_the_uphill_fraction_limit_and_liveness,
    check_lateral_margin_fraction_is_the_hard_rules_composition_and_is_live,
    check_marine_extension_fraction_rides_the_ramp_and_the_bed_half_is_characterized,
    check_marine_extension_softmin_predicts_the_selection_flip_the_argmin_cannot,
    check_the_compact_kernel_CONSERVES_and_the_sigmoid_does_not,
)

from jaxmali.parameterizations import extent, hydrology
from jaxmali.solver.mali import marshal

if TYPE_CHECKING:
    from typing import Any


def test_flotation_criterion_splits_grounded_and_floating() -> None:
    """Flotation splits ice-free, floating and grounded columns by thickness against depth."""
    h = jnp.array([0.0, 100.0, 100.0, 1000.0])
    bed = jnp.array([-500.0, -500.0, -50.0, -500.0])
    # no ice; thin over deep bed floats; thick relative to depth grounds
    np.testing.assert_array_equal(
        np.asarray(extent.floating_cells(h, bed, **RHO)), [False, True, False, False]
    )


def test_lower_surface_flotation_and_bed_branches() -> None:
    """The lower surface is the draft for floating ice and the bed for grounded ice."""
    h = jnp.array([100.0, 1000.0])
    bed = jnp.array([-500.0, -200.0])
    ls = np.asarray(extent.lower_surface(h, bed, **cast("dict[str, Any]", RHO)))
    np.testing.assert_allclose(ls[0], -100.0 * 910.0 / 1028.0, rtol=1e-15)  # floating
    assert ls[1] == -200.0  # grounded: the bed


def test_effective_pressure_overburden_minus_ocean_connection() -> None:
    """Effective pressure is overburden less ocean-connected water pressure, clamped at 0."""
    h = jnp.array([1000.0, 1000.0, 10.0])
    bed = jnp.array([100.0, -500.0, -500.0])
    n = np.asarray(hydrology.effective_pressure_ocean_connection(h, bed, **RHO))
    g = hydrology.GRAVITY
    np.testing.assert_allclose(n[0], 910.0 * g * 1000.0, rtol=1e-15)  # bed above sea level
    np.testing.assert_allclose(n[1], 910.0 * g * 1000.0 - 1028.0 * g * 500.0, rtol=1e-15)
    assert n[2] == 0.0  # clamped: water pressure exceeds thin overburden


def _diri(*cells: int, level: int = 0) -> np.ndarray:
    m = np.zeros((4, N_IFACES), dtype=np.int32)
    for c in cells:
        m[c, level] = 1
    return m


def test_mismip_dirichlet_vertex_case_fires_on_the_three_way_match() -> None:
    """The three-way match forces a vertex active, and the branch alone sets its margin bit.

    A vertex with exactly one Dirichlet-dynamic, one Dirichlet-nondynamic and one extended cell is
    forced active. On a vertex, ALBANY_MARGIN_NEIGHBOR is set by this branch and nothing else, so it
    is the branch's signature.
    """
    cell, vertex, _ = diri_masks(_diri(0, 1))
    # Preconditions: the setup really does present the three roles, and cell 1
    # is an extended cell that must not be counted as one (it is Dirichlet).
    assert cell[0] & extent.MASK_DYNAMIC_ICE and not cell[1] & extent.MASK_DYNAMIC_ICE
    assert cell[1] & extent.MASK_ALBANY_MARGIN_NEIGHBOR
    assert cell[2] & extent.MASK_ALBANY_MARGIN_NEIGHBOR
    assert vertex[0] & extent.MASK_ALBANY_MARGIN_NEIGHBOR
    assert vertex[0] & extent.MASK_ALBANY_ACTIVE
    # Control vertex (0, 2, 3): one Dirichlet-dynamic, no Dirichlet-nondynamic.
    assert not vertex[1] & extent.MASK_ALBANY_MARGIN_NEIGHBOR


@pytest.mark.parametrize(
    "dirichlet_mask, why",
    [
        (None, "no Dirichlet conditions at all"),
        (_diri(0, 1, level=N_IFACES - 1), "basal-level-only conditions are ignored"),
        (_diri(0), "no Dirichlet-nondynamic cell on the vertex"),
        (_diri(0, 1, 2), "the extended cell is Dirichlet too, so none are extended"),
    ],
)
def test_mismip_dirichlet_vertex_case_stays_shut(
    dirichlet_mask: np.ndarray | None, why: str
) -> None:
    """Each near miss of the three-way match leaves the vertex's margin bit unset.

    Args:
        dirichlet_mask: The Dirichlet mask per cell and level, or None.
        why: The near miss, as the failure message.
    """
    _, vertex, _ = diri_masks(dirichlet_mask)
    assert not vertex[0] & extent.MASK_ALBANY_MARGIN_NEIGHBOR, why


def test_dirichlet_mask_never_changes_cell_or_edge_masks() -> None:
    """The branch is vertex-only: cellMask and edgeMask are Dirichlet-blind."""
    base_cell, _, base_edge = diri_masks(None)
    cell, _, edge = diri_masks(_diri(0, 1))
    np.testing.assert_array_equal(cell, base_cell)
    np.testing.assert_array_equal(edge, base_edge)


# ---- marine margin extension (calving-front closure) -------------------------
#
# Five cells in a row at x = 0..4. Cells 1-3 carry ice; cell 0 and cell 4 are
# bare, with cell 0 over a marine bed and cell 4 over land, so cell 0 is the
# extended calving-front cell and cell 4 is the non-marine one that extends to a
# constant. Cell 1 and cell 2 are both dynamic neighbours of nothing but each
# other, so the source choice is exercised through cell 0's single neighbour.


# Deep on the ocean side so cell 1 floats (and is not demoted by the
# floating-margin rule: 500 > 0.95 * 500), land on the far side so cell 4 is the
# non-marine extension that carries no gradient.


def test_marine_extension_selects_marine_targets_only() -> None:
    """Only the marine extended cell is a target; the land-side one extends to a constant.

    Extended cells are non-dynamic FEM cells with bed < 0; the land-side one extends to a constant
    instead and must not appear.
    """
    h, bed = EXT_H, EXT_BED
    cell, ext = masks_and_marine_extension(h, bed)
    assert cell[0] & extent.MASK_ALBANY_MARGIN_NEIGHBOR  # in the FEM mesh, no ice
    assert cell[4] & extent.MASK_ALBANY_MARGIN_NEIGHBOR  # likewise, but on land
    np.testing.assert_array_equal(ext.target, [0])  # only the marine one routes
    np.testing.assert_array_equal(ext.source, [1])


def test_marine_extension_picks_lowest_surface_neighbour() -> None:
    """Of two eligible dynamic neighbours, the source is the one with the lower surface.

    The surface elevation is lowerSurface + H; the source is not the thicker or the nearer one.
    """
    # Cell 2 is the bare marine cell; cells 1 and 3 are both dynamic neighbours.
    adj = extent.MaskAdjacency(
        n_cells=5,
        n_edges_on_cell=np.array([2, 2, 2, 2, 2]),
        cells_on_cell=np.array([[1, 5], [0, 2], [1, 3], [2, 4], [3, 5]]),
        cells_on_vertex=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
        cells_on_edge=np.array([[0, 1], [1, 2], [2, 3], [3, 4]]),
    )
    # Shallow marine bed so every column is grounded: floating margin cells can be
    # demoted out of the dynamic mask (0.95x-thinnest-neighbour rule), which would
    # make them ineligible as sources and test the wrong thing.
    bed = jnp.array([-100.0, -100.0, -100.0, -100.0, -100.0])
    # Grounded surface = bed + H, so the thinner neighbour is the lower one.
    h = jnp.array([300.0, 900.0, 0.0, 300.0, 400.0])
    cell, _, _ = extent.mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **EXT_RHO)
    ext = extent.marine_extension_map(adj, h, cast("np.ndarray", bed), cell, **EXT_RHO)
    assert 2 in list(ext.target)
    assert ext.source[list(ext.target).index(2)] == 3  # H=300 < H=900


def test_extended_fields_copy_the_source_column() -> None:
    """With no clamp active the extended cell takes the source's own H and surface."""
    h, bed = EXT_H, EXT_BED
    _, ext = masks_and_marine_extension(h, bed)
    thick, elev = extent.extended_margin_fields(h, bed, ext, **EXT_RHO)
    ratio = 1.0 - EXT_RHO["rho_ice"] / EXT_RHO["rho_ocean"]
    # Source cell 1 floats, so its surface is H*(1 - rho_i/rho_o) and both clamps
    # sit exactly at H: rho_o/(rho_o - rho_i) * H*(1 - rho_i/rho_o) == H identically
    # for a floating source, so a floating calving front is never clamped.
    np.testing.assert_allclose(np.asarray(elev), [500.0 * ratio], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(thick), [500.0], rtol=1e-12)


def test_extended_thickness_gradient_matches_fd() -> None:
    """The reason this closure is traced.

    Its H-derivative is the term the fixed-field adjoint drops, so autodiff must reproduce central
    differences.
    """
    h0, bed = EXT_H, EXT_BED
    _, ext = masks_and_marine_extension(h0, bed)

    def total(h: jax.Array) -> jax.Array:
        thick, elev = extent.extended_margin_fields(h, bed, ext, **EXT_RHO)
        return jnp.sum(thick) + jnp.sum(elev)

    grad = np.asarray(jax.grad(total)(h0))
    step = 1e-3
    for c in range(h0.size):
        d = jnp.zeros_like(h0).at[c].set(step)
        fd = (float(total(h0 + d)) - float(total(h0 - d))) / (2 * step)
        np.testing.assert_allclose(grad[c], fd, rtol=1e-7, atol=1e-9)
    # Sensitivity routes through the source cell, not the extended cell itself.
    assert grad[1] != 0.0
    assert grad[0] == 0.0


def test_extension_clamp_is_one_metre_and_kills_the_gradient() -> None:
    """The interface's thin-extension clamp is 1 m, and a clamped extension routes no gradient.

    The clamp is ``minThickness = 1e-3`` km — 1 m (``Interface_velocity_solver.cpp:49``), not 1e-8:
    for clamped thickness in [1e-8, 1) m Albany receives constants (thick = 1 m, elev floored)
    while a 1e-8 clamp keeps tracing the source, a wrong routed gradient on exactly the cells no FD
    gate probes. Reachability (derived, and the reason no solver-tier gate sees it): a grounded
    dynamic source's surface clears sea level by at least ``0.1148 * dynamic_thickness`` m
    (grounding needs H > 1.1297|bed| and dynamic needs H > H_dyn; the minimum over |bed| is at their
    crossing), and floating sources satisfy both clamps identically — so at MALI's
    ``config_dynamic_thickness = 10`` the sub-1 m band is empty and a wrong eps is latent; it goes
    live for any config with dynamic thickness below ~8.7 m. This fixture uses 5 m.
    """
    # Cell 1: grounded (910*5.3 > 1028*4.6), dynamic at H_dyn = 5, surface at
    # bed + H = 0.7 m; target cell 0 is bare marine (bed -0.2), so the first
    # clamp gives 0.9 m — inside [1e-8, 1).
    h = jnp.array([0.0, 5.3, 500.0, 500.0, 0.0])
    bed = jnp.array([-0.2, -4.6, -900.0, 100.0, 100.0])
    cell, _, _ = extent.mali_masks(EXT_ADJ, h, bed, sea_level=0.0, dynamic_thickness=5.0, **EXT_RHO)
    ext = extent.marine_extension_map(EXT_ADJ, h, cast("np.ndarray", bed), cell, **EXT_RHO)
    np.testing.assert_array_equal(ext.target, [0])
    np.testing.assert_array_equal(ext.source, [1])
    thick, elev = extent.extended_margin_fields(h, bed, ext, **EXT_RHO)
    assert float(thick[0]) == 1.0, "thin extension must clamp to the 1 m floor"
    assert float(elev[0]) == -0.2 + 1.0, "elev floor is max(bed + eps, ratio*eps)"
    # The constant branch carries no gradient back to the source.
    g = np.zeros(h.size)
    g[ext.target] = 1.0
    routed = extent.route_marine_extension_gradient(cast("jax.Array", g), h, bed, ext, **EXT_RHO)
    assert routed[1] == 0.0, "clamped extension must not route sensitivity"


def test_extension_gradient_routing_is_f64_without_ambient_x64() -> None:
    """The extension's gradient routing runs in f64 without conftest's global x64.

    The routing runs on the adjoint's return path for every backend caller, not just under
    conftest's global x64. jax silently truncates to f32 otherwise, so the guard has to defeat the
    ambient config the rest of the suite relies on.
    """
    _, ext = masks_and_marine_extension(EXT_H, EXT_BED)
    g = np.zeros(EXT_H.size)
    g[ext.target] = 1.0
    with jax.enable_x64(False):
        routed = extent.route_marine_extension_gradient(
            cast("jax.Array", g), EXT_H, EXT_BED, ext, **EXT_RHO
        )
    assert routed.dtype == np.float64
    # Floating source, neither clamp active: d thick / dH is exactly 1.
    np.testing.assert_array_equal(routed[ext.source], 1.0)


# ---- MovingTop-consistent volume bed (the mesh-updater fidelity shim) ---------


def test_movingtop_bed_unchanged_when_reconstruction_consistent() -> None:
    """A floating source is reconstruction-consistent, so the shim returns the true bed untouched.

    MALI's own clamps guarantee it: the flotation clamp sits exactly at H_src when the source
    floats, and the elev-bed clamp covers a shallower local bed.
    """
    _, ext = masks_and_marine_extension(EXT_H, EXT_BED)
    out = marshal.movingtop_consistent_bed(cast("Any", (EXT_H, EXT_BED, ext)), **EXT_RHO)
    np.testing.assert_array_equal(out, np.asarray(EXT_BED))


@pytest.mark.parametrize(
    "bed_target, why",
    [
        (-400.0, "reconstruction stays grounded but on the wrong (deeper) bed"),
        (-600.0, "reconstruction flips the node floating and drops the surface"),
    ],
)
def test_movingtop_bed_substitutes_source_bed_for_grounded_sources(
    bed_target: float, why: str
) -> None:
    """A grounded source that binds the clamp over a deeper bed gets the source's own bed.

    The inconsistent case is a grounded source whose H binds the extension clamp over a locally
    deeper bed; the shim substitutes the source's own bed, which reproduces MALI's surface
    (bed_src + H_src) exactly and pins the node's bottom at the constant the true forward map has.

    Args:
        bed_target: The bare target cell's bed (m), deeper than the source's.
        why: What the true bed does to the reconstruction, as the failure message.
    """
    h = jnp.array([0.0, 500.0, 500.0, 500.0, 0.0])
    bed = jnp.array([bed_target, -100.0, -100.0, -100.0, 100.0])
    cell, _, _ = extent.mali_masks(
        EXT_ADJ, h, bed, sea_level=0.0, dynamic_thickness=10.0, **EXT_RHO
    )
    ext = extent.marine_extension_map(EXT_ADJ, h, cast("np.ndarray", bed), cell, **EXT_RHO)
    np.testing.assert_array_equal(ext.target, [0])
    out = marshal.movingtop_consistent_bed(cast("Any", (h, bed, ext)), **EXT_RHO)
    assert out[0] == bed[1], why
    np.testing.assert_array_equal(out[1:], np.asarray(bed)[1:])
    # The substituted bed makes the evaluator's grounded branch reproduce the
    # marshaled surface exactly: bed_src + H_src == elev.
    thick, elev = extent.extended_margin_fields(h, bed, ext, **EXT_RHO, eps=1.0)
    ri, ro = EXT_RHO["rho_ice"], EXT_RHO["rho_ocean"]
    assert ri * float(thick[0]) + ro * out[0] > 0.0
    assert out[0] + float(thick[0]) == float(elev[0])
    # And the input bed is not mutated.
    assert bed[0] == bed_target


def test_floating_fraction_default_is_bitwise_the_hard_boolean() -> None:
    """The DECLARED variant's default must be the fidelity path, bitwise.

    ``extent.floating_fraction(width=None)`` is the only thing standing between a declared variant
    and a changed model (fidelity is the default). Asserted over a sweep that straddles flotation in
    both directions, plus the ice-free case, because a variant that agreed only away from the
    threshold would pass a laxer check while being wrong exactly where it matters.
    """
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    bed = np.array([-500.0, -500.0, -500.0, -500.0, -100.0, -500.0])
    h_flot = (rho["rho_ocean"] / rho["rho_ice"]) * (0.0 - bed)
    h = np.array([h_flot[0] - 50.0, h_flot[1] - 1e-9, h_flot[2], h_flot[3] + 1e-9, 50.0, 0.0])
    hard = np.asarray(extent.floating_cells(h, bed, **rho))
    frac = np.asarray(
        extent.floating_fraction(cast("jax.Array", h), cast("jax.Array", bed), width=None, **rho)
    )
    assert frac.dtype == np.float64, "the default must still be a float, for one code path"
    assert np.array_equal(frac, hard.astype(np.float64)), (
        f"default floating_fraction {frac} != floating_cells {hard.astype(float)} — the "
        "variant has leaked into the fidelity path"
    )


def test_floating_fraction_slope_matches_the_kernels_closed_form() -> None:
    """Unit + FD, per the Conventions: every physics op lands with both.

    At flotation the C2 quintic in the thickness excess has value 1/2 and slope -15/(8w) by
    construction (rho'(1/2)/w), so the analytic value is known in closed form — this row does not
    merely compare AD to FD, it pins both to an exact expression. That is the external element:
    neither arm supplies 15/(8w).
    """
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    bed = np.array([-500.0])
    h_flot = float((rho["rho_ocean"] / rho["rho_ice"]) * (0.0 - bed[0]))

    for width in (2.0, 10.0, 50.0):
        f = extent.floating_fraction(
            jnp.asarray([h_flot]), cast("jax.Array", bed), width=width, **rho
        )
        assert abs(float(f[0]) - 0.5) < 1e-12, f"width {width}: fraction at flotation != 1/2"

        def total(x: jax.Array, w: float = width) -> jax.Array:
            return jnp.sum(extent.floating_fraction(x, cast("jax.Array", bed), width=w, **rho))

        ad = float(jax.grad(total)(jnp.asarray([h_flot]))[0])
        expected = -15.0 / (8.0 * width)
        assert abs(ad - expected) < 1e-10 * abs(expected) + 1e-14, (
            f"width {width}: d(fraction)/dH = {ad:.6e}, closed form {expected:.6e}"
        )
        eps = 1e-4 * width
        fd = float(
            (total(jnp.asarray([h_flot + eps])) - total(jnp.asarray([h_flot - eps]))) / (2 * eps)
        )
        assert abs(ad - fd) / abs(fd) < 1e-6, f"width {width}: AD {ad:.6e} vs FD {fd:.6e}"

    # Monotone and bounded: thick ice is grounded, thin ice floats.
    h = jnp.asarray([h_flot - 200.0, h_flot, h_flot + 200.0])
    v = np.asarray(
        extent.floating_fraction(h, cast("jax.Array", np.full(3, bed[0])), width=10.0, **rho)
    )
    assert v[0] > 0.99 > 0.01 > v[2], f"fraction not monotone in thickness: {v}"
    assert ((v >= 0.0) & (v <= 1.0)).all(), f"fraction outside [0, 1]: {v}"
    # ICE-free is not A threshold: H = 0 is the domain boundary, not a crossing.
    assert (
        float(extent.floating_fraction(jnp.zeros(1), cast("jax.Array", bed), width=10.0, **rho)[0])
        == 0.0
    )
    assert (
        extent.floating_fraction(jnp.zeros(1), cast("jax.Array", bed), width=10.0, **rho).dtype
        == jnp.float64
    )
    with pytest.raises(ValueError, match="width must be positive"):
        extent.floating_fraction(jnp.asarray([100.0]), cast("jax.Array", bed), width=0.0, **rho)


def test_a_fraction_used_as_a_boolean_predicate_discards_the_derivative() -> None:
    """The firing control for a real bug, and it is a whole family.

    ``jnp.where(active, x, 0.0)`` treats any nonzero ``active`` as True, so with a fraction as
    ``active`` the select silently drops ``d/dH`` through it — a melt gating that computes a smooth
    fraction and selects with it throws its derivative away. Same family as the where-NaN trap:
    ``jnp.where`` looks like a mask and is a branch.

    This row is the control: it asserts that the wrong form (select) loses the derivative and the
    right form (multiply) keeps it, on the same inputs. Without it, "multiply, don't select" is a
    preference — nothing in the tree would fail on a select.
    """
    frac = jnp.asarray([0.25, 0.5, 0.75])
    field = jnp.asarray([2.0, 4.0, 8.0])

    def via_select(a: jax.Array) -> jax.Array:
        return jnp.sum(jnp.where(a, field, 0.0))

    def via_multiply(a: jax.Array) -> jax.Array:
        return jnp.sum(field * a)

    # Values differ, which is why this is only ever correct for a 0/1 mask.
    assert float(via_select(frac)) == float(jnp.sum(field))
    assert float(via_multiply(frac)) == float(jnp.sum(field * frac))
    # And the derivative: select returns exactly zero, multiply returns the field.
    g_sel = np.asarray(jax.grad(via_select)(frac))
    g_mul = np.asarray(jax.grad(via_multiply)(frac))
    assert np.array_equal(g_sel, np.zeros(3)), (
        f"the select form returned {g_sel} — if this is ever non-zero, jnp.where has "
        "changed semantics and the melt gating's multiply is no longer load-bearing"
    )
    assert np.array_equal(g_mul, np.asarray(field)), (
        f"the multiply form lost the derivative: {g_mul}"
    )

    # And the equivalence that makes the multiply safe: for a boolean mask the
    # two forms agree bitwise, so a melt gating by multiply leaves the default
    # kernel unperturbed.
    mask = jnp.asarray([True, False, True])
    assert float(via_select(mask)) == float(via_multiply(mask.astype(field.dtype)))
    assert np.array_equal(
        np.asarray(jnp.where(mask, field, 0.0)),
        np.asarray(field * mask.astype(field.dtype)),
    )


def test_the_mismip_melt_gates_are_multiplications_and_not_branches() -> None:
    """The other two gate sites in ``melt.py`` are multiplications, so a fractional gate survives.

    ``mismip_basal_melt`` gates on ``floating | ice_free_ocean`` and ``mismip_bmb_provider`` gates
    on ``connected_ocean_mask``. Both gates are boolean in the default, where ``jnp.where`` is
    bitwise-correct in value and no value row can catch it — and both lose the derivative the moment
    either gate turns fractional. A BMB smooth-gating variant (proportional connectivity) makes
    ``connected_ocean_mask`` fractional and lands on exactly the provider's line.

    The external element: the row does not ask what the code computes at a boolean gate — it feeds
    a fractional gate, an input the default never produces, and asserts the derivative survives. A
    ``where`` passes every boolean row and fails this one.

    Also asserts the multiplication's delta from the select, because it is not bitwise and a reader
    would otherwise assume it is: ``x * False`` is ``-0.0`` where ``jnp.where`` gives ``+0.0``
    whenever ``x`` is negative, and melt is negative by construction. Values compare equal,
    ``max|diff| == 0``, gradients are bitwise identical; only a byte hash can see it.
    """
    check_the_mismip_melt_gates_are_multiplications_and_not_branches()


def test_albany_grounded_fraction_default_is_bitwise_and_shares_one_kernel() -> None:
    """The smooth-GLP variant's law: default bitwise, one kernel.

    Three claims, and the third is the one a second implementation would break.

    1. ``width=None`` is BITWISE ``albany_grounded`` as a float, swept across flotation in both
       directions. Fidelity is the default and a variant is never inferred.
    2. The closed-form slope is the external element: at flotation the ramp must read exactly 1/2
       with derivative ``15/(8w)`` in the excess, the C2 quintic's centre slope,
       ``rho'(1/2)/w = 30*(1/4)^2/w``. The number comes from the quintic's algebra, not from the
       implementation, so a wrong width convention, a wrong normalization or a leftover sigmoid all
       fail it. Checked at three widths, AD against the closed form.
    3. Both FRACTIONS share one smoothing kernel. ``floating_fraction`` and
       ``albany_grounded_fraction`` describe complementary sides of the same threshold, so at the
       same width and the same state their ramps must be reflections:
       ``grounded(x) + floating(x) == 1`` wherever ice is present. Two independently written ramps
       would drift (a different form, width convention or normalization in one of them) and both
       would still be called "smooth". This is the assertion that makes ``_flotation_ramp`` a shared
       law rather than a coincidence, and the reason the scalar law lives in ``parameterizations/``
       rather than in either caller.

    The recorded differences are preserved, not reconciled: Albany's test is multiplicative, has no
    sea-level argument and no ``H > 0`` gate. So claim 3 is asserted at ``sea_level = 0`` and
    ``H > 0``, which is exactly the regime where the two laws are supposed to agree; asserting it
    everywhere would be asserting that the documented differences do not exist.
    """
    from jaxmali.parameterizations import extent

    rho_i, rho_o = 910.0, 1028.0
    R = dict(rho_ice=rho_i, rho_ocean=rho_o)
    bed = jnp.asarray([-500.0] * 9)
    h_flot = (rho_o / rho_i) * 500.0
    # a two-directional sweep through flotation, not a one-sided approach
    offs = jnp.asarray([-40.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0, 40.0])
    h = h_flot + offs

    # (1) bitwise default
    hard = np.asarray(extent.albany_grounded(h, bed, **R)).astype(np.float64)
    dflt = np.asarray(extent.albany_grounded_fraction(h, bed, **R))
    assert np.array_equal(dflt.view(np.int64), hard.view(np.int64)), (
        f"width=None is not bitwise albany_grounded: {dflt} vs {hard}"
    )
    # and it must be a genuine sweep — both states present, or (1) is vacuous
    assert 0.0 < hard.mean() < 1.0, f"the sweep does not cross flotation: {hard}"

    # (2) the closed form, AD vs 1/(4w) in the excess (metres of ice)
    assert_the_ramp_closed_form_and_one_shared_kernel(R, bed, h)

    # a non-positive width is a config failure: raise at build time, never gate
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            extent.albany_grounded_fraction(h, bed, width=bad, **R)


def test_the_persistent_compilation_cache_is_actually_configured() -> None:
    """The persistent cache's guard.

    ``tests/conftest.py`` sets two JAX options: the cache directory and the min-compile-time
    threshold. With the directory line deleted and the threshold left, the configuration reads as
    present, every test passes, and nothing is cached.

    That is the "an nc that did not apply looks like one that did not fire" shape applied to a
    config change rather than a control: a half-applied setting is indistinguishable from a working
    one unless something asserts the effect. So this row asserts the effect — the option is set to a
    real path — rather than that the file mentions it.

    Deliberately not asserted: that entries exist on disk. Cache population depends on what else has
    run in the process, and a row that fails when it happens to be the first test executed would be
    a false alarm. The configuration is the part that can silently vanish.
    """
    check_the_persistent_compilation_cache_is_actually_configured()


def test_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates() -> None:
    """The smooth flood fill: EXACT at the boolean limit, differentiable off it.

    ``flood_fill``'s recursion is ``reached | (grow & neighbor_any(reached))``. Substituting or ->
    max and and -> multiply gives ``max(reached, grow_fraction * neighbor_max(reached))`` — the same
    substitution as the three ``jnp.where`` -> multiply gates in ``melt.py`` — and at
    boolean input the two are identical, because ``neighbor_max`` of a 0/1 field is
    ``neighbor_any``, multiplying by a 0/1 grow IS the conjunction, and ``max`` is the disjunction.
    So the hard-limit requirement fixes the form; it does not merely permit one.

    The external element: the boolean ``flood_fill`` is the oracle, and it is a different
    implementation — a ``lax.while_loop`` over boolean masks — not a reformulation of the code under
    test. And the trip count comes from ``flood_fill_hops``, which measures the fixed point rather
    than assuming a bound; a truncated fill would silently under-report connectivity far from open
    water, which the multi-hop chain here would expose.

    Why A bounded loop at all: ``lax.while_loop`` is not reverse-mode differentiable (data-dependent
    trip count), and a differentiable connectivity is the whole point.
    """
    check_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates()


def test_grounded_area_fraction_is_the_closed_form_cut_with_no_parameter() -> None:
    """The "smooth area fraction" construction: a closed-form cut, not a thickness ramp.

    ``phi = rho_i*H + rho_o*b`` is linear over an element because H and b are P1, so the grounded
    region ``{phi > 0}`` is a half-plane cut through a triangle and its area fraction is closed-form
    in the three nodal values. **No sigmoid, no width, no tuned parameter** — which is the whole
    argument for it over a ramp.

    The external element: the expected values are analytic geometry worked out independently of the
    implementation — a sub-triangle at a single positive vertex has area fraction ``t_i t_j`` in the
    edge parameters, and the two-positive case is the complement of the floating sub-triangle.
    Nothing in ``extent.py`` produces those numbers.

    The two-positive row holds the guard's sign. In the two-positive branch the denominator
    ``phi_0 - phi_i`` (with ``phi_0 <= 0 < phi_i``) is negative, so a ``_safe`` guard testing
    ``den > 0`` zeroes the branch, returns 1.0 for a partially-floating element, and makes the whole
    gradient identically zero. A table without a two-positive case passes it.
    """
    check_grounded_area_fraction_is_the_closed_form_cut_with_no_parameter()


def test_dynamic_fraction_is_the_hard_mask_at_width_none_and_live_across_the_threshold() -> None:
    """The dynamic-extent variant: the law, on a fixture that can see both channels.

    The mask'S dynamic bit is TWO stages and this row gates both: a variant smoothing ``h > H_dyn``
    alone misses the hard limit by 1.0 on demoted cells, because ``mali_masks`` follows it with a
    four-way demotion test, and a uniform fixture cannot see that.

    Five properties, and the oracle for the first two is ``mali_masks`` itself rather than
    ``h > H_dyn`` — that substitution is the defect a uniform fixture misses:

    1. ``width is None`` IS the hard mask (stage 1, MALI's strict ``>``);
    2. the hard limit reproduces **``mali_masks``' dynamic bit**, bitwise, demoted cell included;
    3. the derivative is LIVE across the threshold under the ramp and exactly zero under the hard
       mask: the hard mask's blindness stated as a number;
    4. a bare cell reads **exactly 0.0**, not 0.2689. See below;
    5. the edge and vertex rules are or -> max, bitwise the boolean at boolean input.

    **And property 4 is what the padding ARGUMENT needs.** The ``ring & ice`` padding argument ("a
    cell at H = 0 has ramp weight exactly 0") holds under :func:`compact_ramp`: the ramp is exactly
    0 for ``h <= H_dyn - w/2``. A sigmoid reads 0.268941 at H = 0 and 0.289050 at the extension's
    1 m eps-ice, which would leave the conservative one-ring, several times more elements, as the
    set to pad.
    """
    check_dynamic_fraction_is_the_hard_mask_at_width_none_and_live_across_the_threshold()


def test_dynamic_fraction_vertices_is_OR_to_max_and_is_the_FEM_ramps_settled_form() -> None:
    """The element weight, and the form is determined, not chosen.

    GLP's closed-form half-plane area cut (`phi = h - H_dyn` at the three cell centres) is the other
    candidate, and the hard-limit requirement decides between them: MALI's vertexMask rule is a
    boolean **any** over `cellsOnVertex` (`extent._mali_vertex_mask`'s `has_dyn`), so the
    smooth form must reduce to any — which
    `max` does exactly and an area cut does not. On a triangle with one dynamic cell and two below
    threshold the area cut returns a fraction while MALI returns 1, and those mixed triangles are
    the marine-margin band. Asserted here in both directions so a later "simplification" to an area
    cut fails rather than silently changing the model.

    The sibling relationship is the point: this is `dynamic_fraction_edges` with `cellsOnVertex`
    instead of `cellsOnEdge`, because MALI's edge rule and vertex rule are the same boolean any. One
    convention, one width, two consumers.
    """
    check_dynamic_fraction_vertices_is_OR_to_max_and_is_the_FEM_ramps_settled_form()


# ---------------------------------------------------------------------------
# M0 = 0 **is** mass conservation: the variant's instrument on the forward-fidelity axis.
#
# `M0 = -mean(rho')` = 0 reads "the ramp is centred". Read the other way, `int (rho - H) = 0` says
# **the total gated quantity applied across a transition equals what the boolean applies** — and for
# a source in a conservation law that is mass conservation across the transition. Same statement,
# two vocabularies, and the second one is empirically testable against an external oracle where the
# first is algebra.
#
# Why it matters: every other target this variant carries measures gradient recovery, and the
# default-bitwise row bounds only the default. **This bounds how far the variant's forward may
# drift from MALI's**: a variant that recovers the gradient by making the forward wrong (as a
# sigmoid kernel does) is precisely the failure the declared-variant discipline exists to prevent.
#
# The TWO assertions are different and both are needed:
#
#   (1) the scaling, not a tolerance. With M0 = 0 and a smooth Jacobian
#       the residual is second order in the width, so TWO widths must show a ~4x
#       ratio. A one-width magnitude test can pass by luck; a w^2 law can only hold
#       if the mechanism is right, and it varies an input along an axis the code
#       treats as fixed.
#   (2) the magnitude at the operating width, because the sigmoid's scaling is
#       fine — `sigma(-d/w)` vanishes faster than any power of w — and its failure
#       is that at the width actually used it reads **0.2689** on a cell a full
#       width from the contour. Asserting only the scaling would clear it, which is
#       the trap this comment exists to name.
#
# Law-to-law on raw per-cell FIELDS: globalStats books the applied value, post-cap
# (`mpas_li_global_stats.F:408`), and a ramp spreading melt over more cells changes how much is
# capped. Comparing totals of a capped quantity would attribute the cap's behaviour to the kernel.
# ---------------------------------------------------------------------------


def test_the_compact_kernel_CONSERVES_and_the_sigmoid_does_not() -> None:
    """The forward-fidelity row (the block comment above).

    The coverage classification follows from the projection condition rather than being chosen:

    * **GLP is subsumed**: the area cut is the exact integral, so conservation is exact by
      construction and this row states that rather than measuring it;
    * **BMB and the dynamic extent are set-membership / conservation**, so this is not an addition
      to a coverage test, it is the projection condition available to them.
    """
    check_the_compact_kernel_CONSERVES_and_the_sigmoid_does_not()


def test_uphill_margin_fraction_reduces_to_the_boolean_and_is_live_across_the_gap() -> None:
    """The uphill-margin rule's smooth analogue (`extent.uphill_margin_fraction`).

    The hard limit is bitwise `uphill_margin_edges`, the fraction is live across the elevation gap,
    and the gradient is finite — including on the pad slot (the unguarded-Fortran mirror).

    The fixture straddles by construction and the straddle is asserted: a grounded chain whose bare
    neighbour sits higher (uphill fires), one whose bare neighbour sits lower (does not), and a
    dynamic-dynamic interior edge (margin factor gates it out).
    """
    import numpy as np

    from jaxmali.parameterizations.extent import MaskAdjacency

    # a 6-cell chain: MaskAdjacency built directly
    n = 6
    max_nb = 2
    cells_on_cell = np.full((n, max_nb), n, dtype=np.int64)
    for i in range(n):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < n]
        cells_on_cell[i, : len(nb)] = nb
    n_edges_on_cell = np.array([len([j for j in (i - 1, i + 1) if 0 <= j < n]) for i in range(n)])
    cells_on_edge = np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64)
    adj = MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=n_edges_on_cell,
        cells_on_cell=cells_on_cell,
        cells_on_vertex=np.zeros((1, 3), np.int64),
        cells_on_edge=cells_on_edge,
    )

    assert_the_uphill_fraction_limit_and_liveness(adj, cells_on_edge)


def test_marine_extension_fraction_rides_the_ramp_and_the_bed_half_is_characterized() -> None:
    """The marine extension's membership, both halves in one row, each with its own claim.

    Dynamic half (closes by assertion: it rides the dynamic-fraction ramp): at boolean cell
    fractions `marine_extension_fraction` is exactly `marine_extension_map`'s membership on a
    straddling fixture, it is live (fractional, finite nonzero gradient) when the fraction is, and
    the pad slot cannot promote.

    Bed half (characterized, not smoothed): `bed < 0` is a bed-space threshold nothing else
    characterizes. The blindness instrument: a coherent bed step across bed = 0 flips the membership
    while the derivative through the factor is exactly zero — asserted, with the realised flip
    asserted to have landed.
    """
    check_marine_extension_fraction_rides_the_ramp_and_the_bed_half_is_characterized()


def test_marine_extension_softmin_predicts_the_selection_flip_the_argmin_cannot() -> None:
    """The marine extension's softmin kernel gate and its membership-level acceptance.

    On a fixture asserted multi-eligible (most staged cases are fully degenerate on this axis, so
    the degeneracy is the thing to avoid, not to inherit).

    The variant is `extent.marine_extension_softmin_fields`, selected in production by
    `config_marine_extension_smoothing = 'softmin'` (the round-trip rows drive that parse; here the
    kernel is driven directly). The width is derived — the eligible neighbours' elevation spread,
    the score's own units — so there is nothing to sweep and no knob to hold fixed.

    The admissible instrument (blindness form): a coherent step in the runner-up neighbour's
    thickness that flips the argmin, the realised (thick, elev) change as the oracle:

    * hard arm: the realised change includes the selection jump; the argmin's tangent carries only
      the smooth within-source part — the misprediction is the jump (asserted).
    * Softmin arm: the same probe; the weights shift smoothly, and its tangent must predict more of
      the realised change than the hard one — with M falling (asserted with the numbers banked).
    """
    check_marine_extension_softmin_predicts_the_selection_flip_the_argmin_cannot()


def test_lateral_margin_fraction_is_the_hard_rules_composition_and_is_live() -> None:
    """The smooth lateral membership.

    `w = f_v[own]·(1−f_v[across])·max_c((1−f_c)·not_diri)·valid` — the hard margin rule's own
    composition (`mesh/fem.build_fem_grid`'s `margin_edge`), so at boolean input it must reproduce
    the membership exactly on every factor combination, and at fractional input it must carry a live
    derivative. Hand-built indices: the law is algebra over supplied fractions, so no mesh is needed
    to drive every branch.
    """
    check_lateral_margin_fraction_is_the_hard_rules_composition_and_is_live()
