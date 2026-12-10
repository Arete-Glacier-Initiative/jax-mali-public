"""The margin-side arms of the solver-input rows (`test_velocity_inputs`).

The wrapped rows' bodies for the compact kernel's conservation, and the uphill-margin,
marine-extension and lateral-margin fractions against their hard rules, with the softmin's
prediction of a selection flip.
"""

import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from velocity_inputs_grounding import (
    conservation_residual,
)

from jaxmali.parameterizations import extent

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, TypedDict

    _Densities = TypedDict("_Densities", {"rho_ice": float, "rho_ocean": float})


def check_the_compact_kernel_CONSERVES_and_the_sigmoid_does_not() -> None:
    """The forward-fidelity row (the block comment above)."""
    from jaxmali.parameterizations import extent as ex
    from jaxmali.parameterizations import thresholds as th

    def sigmoid_kernel(excess: jax.Array, width: jax.Array | float) -> jax.Array:
        e = jnp.asarray(excess)
        w = jnp.asarray(width, dtype=e.dtype)
        live = w > 0.0
        return jnp.where(
            live, jax.nn.sigmoid(e / jnp.where(live, w, 1.0)), (e > 0.0).astype(e.dtype)
        )

    # ---- (1) the scaling: two widths, ~4x, for the compact kernel ------------
    r10 = conservation_residual(ex.compact_ramp, 10.0)
    r20 = conservation_residual(ex.compact_ramp, 20.0)
    r40 = conservation_residual(ex.compact_ramp, 40.0)
    ratio_a, ratio_b = r20 / max(r10, 1e-300), r40 / max(r20, 1e-300)
    # The coverage half: the residual must be non-zero at all, or the ratio is 0/0
    # and the scaling assertion is vacuous. A uniform melt field would do exactly
    # that, which is why the fixture varies both melt and area.
    assert r10 > 1e-12, (
        f"the conservation residual is {r10:.3e} at w = 10 — indistinguishable from "
        "zero, so the fixture is not exercising the second-order term and the "
        "scaling below cannot fail"
    )
    for label, ratio in (("10->20", ratio_a), ("20->40", ratio_b)):
        assert 2.5 < ratio < 6.5, (
            f"the compact kernel's conservation residual scales {ratio:.2f}x over a "
            f"2x width change ({label}), not the ~4x an O(w^2) law predicts. With "
            "M0 = 0 the leading error is second order; a different exponent means "
            "the mechanism is not what the projection method claims, and that is "
            "a bigger finding than the number"
        )

    # ---- (2) the magnitude at the operating width, and the nc ----------------
    # the sigmoid'S scaling is fine and its magnitude is not: this is why (1) alone
    # would clear it. Asserted in both directions so the control is shown able to
    # fail before its verdict is read.
    s10 = conservation_residual(sigmoid_kernel, 10.0)
    s20 = conservation_residual(sigmoid_kernel, 20.0)
    assert 2.0 < s20 / max(s10, 1e-300) < 8.0, (
        f"the SIGMOID's residual scales {s20 / max(s10, 1e-300):.2f}x, so the scaling "
        "assertion in (1) does NOT discriminate between the kernels — which is the "
        "premise of asserting the magnitude separately. If this stops holding, "
        "re-derive which assertion carries the discrimination"
    )
    assert s10 > 3.0 * r10, (
        f"the sigmoid's conservation residual ({s10:.3e}) is not materially worse "
        f"than the compact kernel's ({r10:.3e}) at the operating width, so the NC "
        "cannot fire and this row asserts nothing about the kernel choice"
    )
    # the arithmetic behind the measured 0.2689, cross-checked against the number
    # rather than restated: a cell one full width below the threshold.
    assert float(sigmoid_kernel(jnp.asarray([-10.0]), 10.0)[0]) == pytest.approx(0.2689, abs=5e-5)
    assert float(ex.compact_ramp(jnp.asarray([-10.0]), 10.0)[0]) == 0.0

    # ---- (3) the principle classification, from the declarations -------------
    principles = {v.principle for v in th.VARIANTS}
    assert "conservation" in principles and "set-membership" in principles, principles
    cov = [v for v in th.VARIANTS if v.principle == "coverage"]
    assert cov and all(v.exact_form for v in cov), (
        "a coverage variant with no exact form: this row's SUBSUMPTION claim (GLP's "
        "area cut IS the exact integral, so conservation is exact by construction) "
        "depends on the exact form existing"
    )
    print(
        f"\nITEM 1b — conservation residual |applied_smooth - applied_hard| / applied_hard:\n"
        f"  compact quintic: w=10 {r10:.4e}  w=20 {r20:.4e}  w=40 {r40:.4e}  "
        f"ratios {ratio_a:.2f}x / {ratio_b:.2f}x (O(w^2) predicts ~4x)\n"
        f"  sigmoid (NC):    w=10 {s10:.4e}  w=20 {s20:.4e}  "
        f"ratio {s20 / max(s10, 1e-300):.2f}x — SCALING FINE, "
        f"MAGNITUDE {s10 / max(r10, 1e-300):.1f}x WORSE\n"
        f"  and sigma(-w) = {float(sigmoid_kernel(jnp.asarray([-10.0]), 10.0)[0]):.6f} "
        f"against the compact kernel's exact 0"
    )


def assert_the_uphill_fraction_limit_and_liveness(
    adj: extent.MaskAdjacency, cells_on_edge: np.ndarray
) -> None:
    """Assert the uphill fraction's boolean limit, its live gap derivative and a finite gradient.

    Args:
        adj: The 6-cell chain's mask adjacency.
        cells_on_edge: The chain's two cells on each edge.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations.extent import (
        mali_masks,
        uphill_margin_edges,
        uphill_margin_fraction,
    )

    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    # cells: 0,1 thick grounded; 2 bare high bed (uphill neighbour of 1);
    # 3 thin dynamic; 4 bare low bed (not uphill); 5 bare
    h = np.array([100.0, 100.0, 0.0, 60.0, 0.0, 0.0])
    bed = np.array([50.0, 50.0, 300.0, 20.0, -10.0, -10.0])
    cm, _vm, em = mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
    hard = np.asarray(
        uphill_margin_edges(
            adj, h, bed, cast("jax.Array", cm), cast("jax.Array", em), sea_level=0.0, **rho
        )
    )
    assert hard.any() and not hard.all(), "the fixture does not straddle the uphill rule"

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_MARGIN

    margin = (np.asarray(em, dtype=np.int64) & MASK_DYNAMIC_MARGIN) != 0
    frac_bool = (h > 10.0).astype(np.float64)

    # Hard limit: boolean fractions + a locally uniform `upper` is unavailable
    # here (real topography), so drive the limit the way the ramp defines it —
    # the fraction must equal the boolean wherever the gap is at least the
    # derived width (all edges on this fixture sit far from the contour except
    # by construction none are within +-w/2 of zero gap... assert directly):
    up = np.asarray(
        uphill_margin_fraction(
            adj, h, bed, cast("jax.Array", frac_bool), margin, sea_level=0.0, **rho
        )
    )
    assert up.shape == hard.shape
    # every hard-True edge reads a fraction near 1 wherever its gap saturates
    # the ramp, and every hard-False margin edge reads < 1; non-margin edges 0.
    np.testing.assert_array_equal(up[~margin], 0.0)
    assert (up >= 0).all() and (up <= 1).all()
    # the fixture's uphill edge (1-2: bare bed 300 above ice surface 150) is
    # saturated -> exactly 1, matching the boolean.
    e12 = int(np.flatnonzero((cells_on_edge[:, 0] == 1) & (cells_on_edge[:, 1] == 2))[0])
    assert hard[e12] and up[e12] == 1.0

    # LIVE across the gap: perturbing the bare cell's bed toward the ice
    # surface moves the fraction smoothly, with a finite nonzero gradient.
    def up_of_bed(b2: float) -> jax.Array:
        bb = jnp.asarray(bed).at[2].set(b2)
        return uphill_margin_fraction(
            adj, h, bb, cast("jax.Array", frac_bool), margin, sea_level=0.0, **rho
        )[e12]

    g = jax.grad(up_of_bed)(160.0)  # gap near zero: upper_2 = 160 vs upper_1 = 150
    assert bool(jnp.isfinite(g)) and float(jnp.abs(g)) > 0.0
    val = float(up_of_bed(160.0))
    assert 0.0 < val < 1.0, f"fraction not live at a near-zero gap: {val}"
    # and the gradient through thickness is finite everywhere
    gh = jax.grad(
        lambda hh: jnp.sum(
            uphill_margin_fraction(
                adj, hh, bed, cast("jax.Array", frac_bool), margin, sea_level=0.0, **rho
            )
        )
    )(jnp.asarray(h))
    assert bool(jnp.all(jnp.isfinite(gh)))


def check_marine_extension_fraction_rides_the_ramp_and_the_bed_half_is_characterized() -> None:
    """The marine extension's membership, both halves in one row, each with its own claim."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations.extent import MaskAdjacency, marine_extension_fraction

    n = 7
    cells_on_cell = np.full((n, 2), n, dtype=np.int64)
    for i in range(n):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < n]
        cells_on_cell[i, : len(nb)] = nb
    adj = MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=np.array(
            [len([j for j in (i - 1, i + 1) if 0 <= j < n]) for i in range(n)]
        ),
        cells_on_cell=cells_on_cell,
        cells_on_vertex=np.zeros((1, 3), np.int64),
        cells_on_edge=np.array([[i, i + 1] for i in range(n - 1)], dtype=np.int64),
    )
    bed, dyn_bool = _the_straddle_bed_and_dynamic_fractions(adj)

    # ---- BED half's ramp (pattern (c) in BED space) --------
    # `bed_smoothing=True`: compact_ramp(-bed, |grad bed|*Dx) — the width in bed's own units, no
    # domain clip (bed has no admissibility wall). The blindness the arm above characterizes is LIVE
    # under the ramp:
    def member_of_bed_s(b2: float) -> jax.Array:
        return marine_extension_fraction(
            adj, jnp.asarray(dyn_bool), jnp.asarray(bed).at[2].set(b2), bed_smoothing=True
        )[2]

    g_bed_s = float(jax.grad(member_of_bed_s)(-1e-6))
    assert np.isfinite(g_bed_s) and g_bed_s != 0.0, (
        "the bed ramp's derivative is severed at the contour it exists for"
    )
    # and it is a genuine fraction inside the derived support (cell 2's bed
    # Jacobian is max(|-100 - -50|, |25 - -50|) = 75, so bed = -1e-6 sits
    # essentially at the contour -> ~rho(1/2) times the dynamic factors)
    v_s = float(member_of_bed_s(-1e-6))
    assert 0.0 < v_s < 1.0

    # The hard limit, two ways (the kernel's reduction claim, asserted so the
    # reduction cannot rot before a selector registers it):
    # (a) flag off is byte-for-byte the default path (same call, same values);
    # (b) a locally uniform bed makes the derived width 0 and the ramp is the
    #     strict `bed < 0` — ties read 0, matching the boolean's strictness.
    got_s_flat = np.asarray(
        marine_extension_fraction(
            adj, dyn_bool, np.where(bed < 0.0, -50.0, 30.0), bed_smoothing=True
        )
    )
    got_h_flat = np.asarray(
        marine_extension_fraction(adj, dyn_bool, np.where(bed < 0.0, -50.0, 30.0))
    )
    np.testing.assert_array_equal(got_s_flat, got_h_flat)
    # ... but a mixed-sign uniform plateau is not constructible on this chain
    # (neighbours differ across the sign change), so also assert the exact-0
    # tie: a uniform zero bed reads membership exactly 0 under the ramp.
    got_tie = np.asarray(
        marine_extension_fraction(adj, dyn_bool, np.zeros_like(bed), bed_smoothing=True)
    )
    np.testing.assert_array_equal(got_tie, np.zeros_like(got_tie))


def _the_straddle_bed_and_dynamic_fractions(adj: extent.MaskAdjacency) -> tuple:
    """The straddle's bed and dynamic fractions, its dynamic half and bed blindness asserted.

    Args:
        adj: The 7-cell chain's mask adjacency.

    Returns:
        ``(bed, dyn_bool)``.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations.extent import (
        MASK_ALBANY_MARGIN_NEIGHBOR,
        mali_masks,
        marine_extension_fraction,
    )

    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    # 0,1 thick dynamic | 2 thin non-dynamic marine (extended) | 3 thin
    # non-dynamic land (margin neighbour but bed >= 0 -> not extended) | 4-6 bare
    h = np.array([400.0, 400.0, 5.0, 5.0, 0.0, 0.0, 0.0])
    bed = np.array([-100.0, -100.0, -50.0, 25.0, -50.0, -50.0, 30.0])
    cm, _vm, _em = mali_masks(adj, h, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
    member = ((np.asarray(cm, dtype=np.int64) & MASK_ALBANY_MARGIN_NEIGHBOR) != 0) & (bed < 0.0)
    assert member.any() and not member.all(), "the fixture does not straddle the membership"
    assert member[2] and not member[3], "the bed sign axis is not exercised"

    # ---- dynamic half: exact at boolean input --------------------------------
    dyn_bool = (h > 10.0).astype(np.float64)
    got = np.asarray(marine_extension_fraction(adj, dyn_bool, bed))
    np.testing.assert_array_equal(got, member.astype(float))

    # live at a fractional membership, with a real gradient through dyn_frac
    def member_2(f1: float) -> jax.Array:
        return marine_extension_fraction(adj, jnp.asarray(dyn_bool).at[1].set(f1), bed)[2]

    v = float(member_2(0.6))
    assert 0.0 < v < 1.0
    g = float(jax.grad(member_2)(0.6))
    assert np.isfinite(g) and g != 0.0
    # pad slots cannot promote: an isolated marine bare cell (6's neighbour 5 is
    # bare, and the chain end pads) reads exactly 0.
    assert got[5] == 0.0

    # ---- BED half: the blindness, characterized ------------------------------
    def member_of_bed(b2: float) -> jax.Array:
        return marine_extension_fraction(
            adj, jnp.asarray(dyn_bool), jnp.asarray(bed).at[2].set(b2)
        )[2]

    # the coherent step: bed 2 rises across 0 -> membership flips 1 -> 0
    assert float(member_of_bed(-1e-6)) == 1.0 and float(member_of_bed(+1e-6)) == 0.0, (
        "the bed step did not land — the fixture no longer straddles bed = 0"
    )
    g_bed = float(jax.grad(member_of_bed)(-1e-6))
    assert g_bed == 0.0, (
        f"d(membership)/d(bed) reads {g_bed} — the bed factor is no longer the hard "
        "threshold this row characterizes; update the marine-extension inversion declaration"
    )
    return bed, dyn_bool


def check_marine_extension_softmin_predicts_the_selection_flip_the_argmin_cannot() -> None:
    """The marine extension's softmin kernel gate and its membership-level acceptance."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations.extent import extended_margin_fields

    # star fixture: target 0 (thin marine margin cell) with TWO eligible dynamic
    # neighbours 1 and 2 at close elevations, plus a bare far cell 3.
    st = _the_multi_eligible_star_and_its_flipping_step()

    results = {}
    for tag, soft in (("hard", False), ("softmin", True)):

        def f(hh: "np.ndarray | jax.Array", s: bool = soft) -> "jax.Array":
            return st.fields_of(hh, s)

        v_fd = (np.asarray(f(st.h0 + st.eps * st.d)) - np.asarray(f(st.h0))) / st.eps
        _, v_an = jax.jvp(f, (jnp.asarray(st.h0, dtype=jnp.float64),), (jnp.asarray(st.d),))
        v_an = np.asarray(v_an)
        denom = float(v_fd @ v_fd)
        results[tag] = dict(
            share=float(v_an @ v_fd) / denom,
            M=float(np.linalg.norm(v_fd - v_an) / np.sqrt(denom)),
        )
    # Note: the hard arm's v_fd must use the hard forward with the stepped
    # selection to realise the jump — extended_margin_fields closes over ext
    # (the base selection), so recompute its stepped value with ext_stepped:
    f_base = np.asarray(st.fields_of(st.h0, False))
    t2, e2 = extended_margin_fields(
        jnp.asarray(st.h0 + st.eps * st.d, dtype=jnp.float64),
        st.bed,
        st.ext_stepped,
        **st.rho,
    )
    v_fd_hard = (np.concatenate([np.asarray(t2), np.asarray(e2)]) - f_base) / st.eps
    _assert_the_softmin_tangent_predicts_the_flip(st.d, st.fields_of, st.h0, v_fd_hard)


def _the_multi_eligible_star_and_its_flipping_step() -> types.SimpleNamespace:
    """The star fixture, asserted multi-eligible, and a thickness step that flips its selection.

    Returns:
        ``bed``, ``d``, ``eps``, ``ext_stepped``, ``fields_of``, ``h0``, ``rho``, by name.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations.extent import (
        MaskAdjacency,
        extended_margin_fields,
        mali_masks,
        marine_extension_map,
        marine_extension_softmin_fields,
    )

    n = 4
    adj = MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=np.array([3, 1, 1, 1]),
        cells_on_cell=np.array([[1, 2, 3], [0, n, n], [0, n, n], [0, n, n]]),
        cells_on_vertex=np.zeros((1, 3), np.int64),
        cells_on_edge=np.array([[0, 1], [0, 2], [0, 3]]),
    )
    rho: _Densities = dict(rho_ice=910.0, rho_ocean=1028.0)
    h0 = np.array([5.0, 300.0, 306.0, 0.0])  # grounded: bed -100, 300*0.885 > 100
    bed = np.array([-500.0, -100.0, -100.0, -50.0])
    cm, _v, _e = mali_masks(adj, h0, bed, sea_level=0.0, dynamic_thickness=10.0, **rho)
    ext = marine_extension_map(adj, h0, bed, cm, **rho)
    assert 0 in np.asarray(ext.target), "cell 0 is not extended — the fixture broke"

    # Multi-eligible, asserted (the load-bearing clause): both 1 and 2 are
    # eligible sources and their elevation gap is inside the derived width.
    dyn = np.array([(int(c) & 2) != 0 for c in np.asarray(cm)])  # MASK_DYNAMIC_ICE bit
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    dyn = (np.asarray(cm, dtype=np.int64) & MASK_DYNAMIC_ICE) != 0
    assert dyn[1] and dyn[2], "the fixture is DEGENERATE — fewer than two eligible sources"

    def fields_of(h: "np.ndarray | jax.Array", soft: bool) -> "jax.Array":
        hh = jnp.asarray(h, dtype=jnp.float64)
        if soft:
            t, e = marine_extension_softmin_fields(adj, hh, cast("jax.Array", bed), ext, cm, **rho)
        else:
            t, e = extended_margin_fields(hh, bed, ext, **rho)
        return jnp.concatenate([t, e])

    # the coherent step: thicken cell 1 (the argmin source: lower elevation)
    # until its surface passes cell 2's — the selection flips 1 -> 2.
    d = np.zeros(n)
    d[1] = 1.0
    eps = 12.0  # bed -100 grounded: elev = bed + h; 1 at 200, 2 at 206 -> flip at +6
    src0 = int(np.asarray(ext.source)[list(np.asarray(ext.target)).index(0)])
    ext_stepped = marine_extension_map(adj, h0 + eps * d, bed, cm, **rho)
    src1 = int(np.asarray(ext_stepped.source)[list(np.asarray(ext_stepped.target)).index(0)])
    assert src0 == 1 and src1 == 2, (
        f"the step did not flip the selection ({src0} -> {src1}) — the probe is blind"
    )
    return types.SimpleNamespace(
        bed=bed, d=d, eps=eps, ext_stepped=ext_stepped, fields_of=fields_of, h0=h0, rho=rho
    )


def _assert_the_softmin_tangent_predicts_the_flip(
    d: np.ndarray, fields_of: "Callable[..., Any]", h0: np.ndarray, v_fd_hard: np.ndarray
) -> None:
    """Assert the softmin tangent predicts the flip's secant where the argmin's tangent cannot.

    Args:
        d: The step's direction (cell 1).
        fields_of: The extended fields of a thickness, argmin (False) or softmin (True).
        h0: The starting thickness.
        v_fd_hard: The hard forward's realised change over the step, per unit step.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    _, v_an_hard = jax.jvp(
        lambda hh: fields_of(hh, False), (jnp.asarray(h0, dtype=jnp.float64),), (jnp.asarray(d),)
    )
    v_an_hard = np.asarray(v_an_hard)
    denom = float(v_fd_hard @ v_fd_hard)
    share_hard = float(v_an_hard @ v_fd_hard) / denom
    m_hard = float(np.linalg.norm(v_fd_hard - v_an_hard) / np.sqrt(denom))
    # the softmin arm judged against the same hard realised change (the model a
    # projection runs), per the admissible instrument.
    _, v_an_soft = jax.jvp(
        lambda hh: fields_of(hh, True), (jnp.asarray(h0, dtype=jnp.float64),), (jnp.asarray(d),)
    )
    v_an_soft = np.asarray(v_an_soft)
    share_soft = float(v_an_soft @ v_fd_hard) / denom
    m_soft = float(np.linalg.norm(v_fd_hard - v_an_soft) / np.sqrt(denom))
    print(
        f"\nargmin softmin acceptance: hard share {share_hard:.4f} M {m_hard:.4f}  "
        f"softmin share {share_soft:.4f} M {m_soft:.4f}"
    )
    assert np.isfinite(v_an_soft).all()
    # on this fixture: hard share 2.0000 / M 1.0000 (the argmin's tangent keeps growing source 1's
    # fields where the realised change caps at the flip — an OVERprediction, so share-monotone is
    # the wrong claim); softmin share 1.0005 / M 0.0005 — the tangent predicts the flip's secant
    # essentially exactly, because the derived width (the score's one-spacing variation, ~199 m
    # here) puts the whole probe inside the linear regime.
    assert abs(share_soft - 1.0) < 0.1 * abs(share_hard - 1.0), (
        f"the softmin's share {share_soft:.4f} is not decisively closer to 1 than "
        f"the argmin's {share_hard:.4f}"
    )
    assert m_soft < 0.1 * m_hard, f"M did not collapse: {m_soft:.4f} vs {m_hard:.4f}"
    # and the hard arm's blindness is real on this fixture, or the comparison
    # is vacuous.
    assert m_hard > 0.5, f"the argmin own M is only {m_hard:.4f} - no blindness here"


def check_lateral_margin_fraction_is_the_hard_rules_composition_and_is_live() -> None:
    """The smooth lateral membership."""
    import itertools

    import jax
    import jax.numpy as jnp

    from jaxmali.parameterizations.extent import lateral_margin_fraction

    # one pair per factor combination: own ∈ {0,1} × across ∈ {0,1} ×
    # edge-cell condition ∈ {0,1} × diri ∈ {0,1} × valid ∈ {0,1}
    combos = list(itertools.product([0.0, 1.0], repeat=5))
    P = len(combos)
    own_v = np.arange(P)
    across_v = np.arange(P) + P
    edge_cells = np.stack([np.arange(P), np.arange(P) + P], axis=1)
    fv = np.empty(2 * P)
    fc = np.empty(2 * P)
    not_diri = np.empty((P, 2))
    valid = np.empty(P)
    want = np.empty(P)
    for k, (own, across, celldyn, diri, vld) in enumerate(combos):
        fv[k] = own
        fv[k + P] = across
        # first edge cell carries the condition; second is dynamic+diri (inert)
        fc[k] = celldyn  # 1 = dynamic -> (1-fc)=0
        fc[k + P] = 1.0
        not_diri[k] = (1.0 - diri, 0.0)
        valid[k] = vld
        want[k] = own * (1.0 - across) * (1.0 - celldyn) * (1.0 - diri) * vld
    got = np.asarray(lateral_margin_fraction(fc, fv, own_v, across_v, edge_cells, not_diri, valid))
    np.testing.assert_array_equal(got, want)
    # the boolean sweep must straddle — both outcomes represented
    assert set(np.unique(want)) == {0.0, 1.0}

    # LIVE at fractional input: the derivative through each traced factor is
    # nonzero on a genuinely mixed pair (a severed factor would read exactly 0)
    def w_of(fc_t: jax.Array, fv_t: jax.Array) -> jax.Array:
        return lateral_margin_fraction(
            fc_t,
            fv_t,
            np.array([0]),
            np.array([1]),
            np.array([[0, 1]]),
            np.ones((1, 2)),
            np.ones(1),
        )[0]

    # cell 0 is the max's argmax (smaller fraction -> larger (1-f)), so its
    # derivative is the live one; cell 1's is the max's inactive branch (0).
    fc_t = jnp.array([0.2, 0.4])
    fv_t = jnp.array([0.7, 0.3])
    g_fc, g_fv = jax.grad(w_of, argnums=(0, 1))(fc_t, fv_t)
    assert (
        float(jnp.abs(g_fc[0])) > 0.0
        and float(jnp.abs(g_fv[0])) > 0.0
        and (float(jnp.abs(g_fv[1])) > 0.0)
    ), "a factor's derivative is severed"
    assert float(g_fc[1]) == 0.0  # the max's inactive branch, by construction
