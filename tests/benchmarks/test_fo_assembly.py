"""The JAX FO assembly against Albany's banked truth, entry by entry.

Oracle: ``assemblytruth_dome2km``, which is the circular-shelf smoke case, not a dome: 1,147 columns
× 6 interfaces, one grounded Dirichlet-pinned center cell, all-floating elsewhere. That content
makes it a rich fixture: with H uniform, ∇s ≠ 0 only at the grounded pin's element fan, and u ≠ 0
from iterate 1 exercises viscosity/basal/lateral everywhere, so the single bank entry-validates the
bulk weak form, the lateral floating BC, the GLP zeroing, and the SDBC rows together, through eight
real Newton iterates.

Rows (tolerances derived, not fitted):

1. entry identity on every banked (sol, rhs) pair, normalized to the problem scale (iterate-0
   |F|max, not each iterate's own max: |F| → 0 under Newton, so own-max normalization would fail
   converged iterates on pure fp noise; measured class ≤ 1.4e-14);
2. the localizing negative control: one perturbed node coordinate must fail the gate, and the
   failing entries must be exactly rows of that node's adjacent elements (the fan/transpose bug
   class);
3. Jacobian: sparsity-set equality against the banked jac (element pattern + SDBC row structure),
   then values by J·v actions (jvp) and exact column slices;
4. the residual capability: ‖F(sol_last)‖ at the solver-converged class; ∂‖F‖²/∂u against central
   FD; vmap over candidate u; gradient with respect to a field (mu) finite and FD-checked: the
   physics-loss contract.
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fo_assembly_blocks import (
    check_the_dissipations_capacity_weight_FOLLOWS_the_argument_not_the_grid,
)
from fo_assembly_checks import (
    ASSEMBLY_BUNDLE,
    ASSEMBLY_BUNDLES,
    assert_the_failures_lie_in_the_nodes_elements,
    basal_path_is_live,
    check_entry_identity_all_iterates,
    check_every_shared_parameter_is_live_on_some_cross_fixture,
    check_humboldt_temperature_marshaling,
    check_jacobian_sparsity_and_values,
    check_jacobian_values_vs_banked,
    check_residual_capability,
    check_residual_capability_humboldt,
    grad_of_residual_norm,
)
from fo_assembly_grids import (
    check_every_ELEMENT_BLOCK_is_BITWISE_block_32s_where_32_does_not_divide_the_elements,
    check_marine_extension_defect_footprint_is_computed_not_narrated,
    check_the_hoisted_qp_geometry_is_bitwise_and_the_residual_cannot_gate_it,
    check_the_rank_restricted_pattern_is_the_full_pattern_restricted_to_owned_rows,
    check_the_three_glp_modes_are_wired_and_the_ste_forward_is_bitwise,
    check_vectorised_jacobian_pattern_is_exactly_the_loop_reference,
)

from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.benchmark

# The mismip bank rides the same gate: Weertman friction (Power Law 1/3 + the regularized norm),
# per-component SDBC with nonzero prescribed walls, GLP at GL-crossing basal sides, the N/1000
# units, the deck's A override. Measured floor there: ~2.1e-11, the u_norm^(-2/3) fp amplification
# at near-zero sliding, still 5x under the gate; the shelf floor is 1.4e-14.
#
# The humboldt bank adds what only a real, irregular, land-terminating fixture exercises:
# temperature-based PB1982 viscosity through the pressure-corrected temperature (both Arrhenius
# branches live), hydrostatic effective pressure (N in-graph from H/bed), both-component SDBC with
# nonzero prescribed values (858 nodes), 1-m marine-extension columns, and the deck-declared scalar
# Cubature Degree (tri4×line4, 18 QPs; a rule not read from the deck leaves a u-dependent 1.3e-9
# floor; assembly.py module docstring). Measured floor: 2.9e-11 across 19 iterates, basal Weertman
# rows at the 1-m extension columns (extreme-aspect wedges, eps_sq ~ 1e9, row-sum cancellation +
# u_norm^(-2/3)), the same derived fp class as the mismip floor. assemblytruth_stiffness8km is the
# same mismip 8 km mesh and deck with stiffnessFactor painted 0.5 -> 2.0 on all 1105 cells (the
# fixture's own manifest: "no fixture ever exercised non-unit values"). It is here because an
# entry-identity gate proves F matches on what the fixture exercises: the stiffening term is inert
# on every other bank, so there it is untested, not verified. Production is non-unit on 98,197 of
# 98,341 cells.


@pytest.fixture(scope="module")
def bank(suite_bundle: Callable[[str], str]) -> tuple:
    """The shelf bank: its pinned grid and fields, dof maps, readers and problem scale.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``(root, grid, fields, gids, read, u_of, vec_of, scale)``; scale is iterate 0's max |F|.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(ASSEMBLY_BUNDLE)
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])

    def read(kind: str, it: str) -> np.ndarray:
        return np.asarray(dm.read_mm_array(os.path.join(root, f"{kind}-{it}.mm")))

    def u_of(sol: np.ndarray) -> np.ndarray:
        return np.stack([sol[idx0], sol[idx1]], 1)

    def vec_of(res: np.ndarray) -> np.ndarray:
        out = np.zeros(gids.size)
        out[idx0] = res[:, 0]
        out[idx1] = res[:, 1]
        return out

    scale = np.abs(read("rhs", "000")).max()  # the problem scale
    return root, grid, fields, gids, read, u_of, vec_of, scale


@pytest.mark.parametrize("bundle", ASSEMBLY_BUNDLES)
@pytest.mark.petsc  # 15.77s of the 1058.27s suite (--durations=15,
# measured): this row runs in-process FO solves. `petsc` marks the solve mechanism, orthogonal to
# `benchmark` which marks data availability, so a row can carry both. Marked at test granularity,
# not module: this file's other gates cost nothing and must stay in the default tier: a gate that
# does not run cannot fail.
def test_entry_identity_all_iterates(suite_bundle: Callable[[str], str], bundle: str) -> None:
    """Our residual against Albany's banked rhs, entry by entry, on every banked iterate.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_entry_identity_all_iterates(bundle, suite_bundle)


def test_negative_control_localizes(bank: tuple) -> None:
    """A node coordinate moved 1 m fails the gate, and only on rows of that node's elements.

    The failing entries must be confined to rows of the perturbed node's adjacent elements: the gate
    diagnoses, not just detects (a transpose bug of this class is invisible outside one element
    fan).

    Args:
        bank: The shelf bank: its root, grid, fields, dof gids, readers and problem scale.
    """
    from dataclasses import replace

    from jaxmali.solver.fo import fo_residual

    root, grid, fields, gids, read, u_of, vec_of, scale = bank
    node = int(grid.conn[len(grid.conn) // 2, 0])  # an interior node
    coords = grid.coords.copy()
    coords[node, 0] += 1.0e-3  # 1 m in km units
    bad_grid = replace(grid, coords=coords)
    u = u_of(read("sol", "003"))
    ours = vec_of(np.asarray(fo_residual(u, bad_grid, fields)))
    rel = np.abs(ours - read("rhs", "003")) / scale
    assert_the_failures_lie_in_the_nodes_elements(gids, grid, node, rel)


def test_jacobian_sparsity_and_values(bank: tuple) -> None:
    """The banked Jacobian's sparsity set against our pattern, then its values by J·v actions.

    Args:
        bank: The shelf bank: its root, grid, fields, dof gids, readers and problem scale.
    """
    check_jacobian_sparsity_and_values(bank)


def test_residual_capability(bank: tuple) -> None:
    """The residual's capability: F without a solve, its gradients and its batching.

    F is evaluable without a solve (this whole module is that), ‖F(sol_last)‖ sits at the converged
    class, ∂‖F‖²/∂u by plain grad agrees with FD, vmap runs over candidate u, and a field gradient
    (mu) exists: the physics loss trains through all of these.

    Args:
        bank: The shelf bank: its root, grid, fields, dof gids, readers and problem scale.
    """
    check_residual_capability(bank)


def test_humboldt_temperature_marshaling(suite_bundle: Callable[[str], str]) -> None:
    """The reader's per-element temperature against the banked ``temperature.ascii``.

    The reader derives it from the grid file by the interface's iced-vertex averaging; the ascii
    holds the values Albany consumes, dumped by the solve-free ``--ascii`` authoring pass. Tolerance
    2e-12: the ascii prints 15 significant digits (quantum ~1e-12 at 272 K; measured worst 5.1e-13).
    The row fails loudly on a fixture whose solve-time temperature diverges from the grid file's
    (enthalpy re-diagnosis, init-time projections) instead of silently mis-banking.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_humboldt_temperature_marshaling(suite_bundle)


def test_residual_capability_humboldt(suite_bundle: Callable[[str], str]) -> None:
    """The live gradient rows the shelf cannot host, on grounded humboldt.

    The shelf's mu gradient is structurally zero; grounded content exists only here and on mismip.
    ∂‖F‖²/∂mu is nonzero and FD-checked; ∂‖F‖²/∂H carries the hydrostatic-N friction path (nonzero
    at grounded basal nodes); and ∂‖F‖²/∂T is live through PB1982 and FD-checked: the machinery the
    thermomechanics rides on.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_residual_capability_humboldt(suite_bundle)


# Banked jac-K fills pair with sol-M where M skips line-search residual evaluations (the two Debug
# Output counters diverge after 000; the naive K==M pairing reads 0.77 on mismip's last fill). The
# pairings are identified by scanning every banked sol for the unique fp-class match: shelf
# 006<->006 (2.6e-15; no trials), mismip 007<->011 (2.0e-13), humboldt 012<->017 (1.27e-10, the
# converged-state u_norm^(p-1) amplification, one decade above its jac-000 floor, hence the per-bank
# band). A re-authored bank that breaks a pairing fails this row; re-identification is the same
# scan.


@pytest.mark.parametrize("bundle", ASSEMBLY_BUNDLES)
def test_jacobian_values_vs_banked(suite_bundle: Callable[[str], str], bundle: str) -> None:
    """Every banked entry of the first and last Newton fills against our Jacobian.

    Our colored-jvp assembly (jacobian.py) is AD over the entry-identical kernel; Albany's fill is
    hand-coded. Measured floors: shelf 1.9e-15/2.6e-15, mismip 3.1e-14/2.0e-13, humboldt
    1.5e-11/1.27e-10 of |J|max, the residual floors' fp classes. Only constrained-component rows are
    skipped (Albany's scaled diagonal and stored zeros against our unit diagonal): skipping whole
    Dirichlet nodes would hide a structurally missing wall-U0 coupling, which stalls Newton on
    mismip, so the per-component skip is that coupling's standing instrument.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_jacobian_values_vs_banked(bundle, suite_bundle)


# The inert-field invariant, as a gate rather than a lesson. An entry-identity gate proves F matches
# on what the fixture exercises, so a term that vanishes on every staged bank is untested, not
# verified, and it then survives indefinitely, because no gate can see it. That shape lies behind
# several findings (the marine-extension routing, a hardcoded parameter set, the GLP and cell-mask
# staircases, and 'Use Stiffening Factor', which `solver/mali/capabilities.py` names "the
# inert-field artifact"): stiffening is non-unit in production (98,197/98,341 AIS cells), and a
# bank set running s = 1 cannot see it.
#
# So the coverage question is asked of the bank set: each term below must be live on at least one
# bundle. Adding a term here without a bundle that exercises it fails, which is the point.
_INERTABLE = {
    # name -> (predicate on (grid, fields), what being inert would hide)
    "stiffening": (
        lambda g, f: bool(np.any(np.asarray(f["stiffness_log"]) != 0.0)),
        "mu *= exp(log s) vanishes at s = 1",
    ),
    "temperature-based viscosity": (
        lambda g, f: "temperature_el" in f,
        "a constant-A deck never routes T into the viscosity",
    ),
    "lateral (calving-front) traction": (
        lambda g, f: g.lateral_elems.size > 0,
        "no ice-margin sideset means the lateral BC is never assembled",
    ),
    "SDBC": (
        lambda g, f: g.dirichlet_nodes.size > 0,
        "no constrained rows means the Dirichlet path is never taken",
    ),
    "GLP": (
        lambda g, f: bool(g.use_glp),
        "config_use_glp=.false. makes the whole per-QP flotation test inert",
    ),
}


# ==================================================================================================
# The gradient-liveness sibling.
#
# _INERTABLE above asks a value question: does this term have a nonzero value on some bundle. That
# is not the question a differentiable model needs, and the connectivity case is the receipt:
# `connected_ocean_mask`, value-gated on a purpose-built synthetic isolated shelf whose value row
# passes, is the binding staircase: the smooth flotation half reaches cells whose `active` a second
# boolean gate has already zeroed, so the whole smoothing does nothing, and only a derivative probe
# sees it. It is another instance of the inert-field artifact (stiffening, the marine-extension
# routing, connectivity) and the first in the gradient.
#
# So the sibling predicate is: does a cotangent produce nonzero sensitivity to this term anywhere in
# the bank set? It costs no solves: the objective is ||F(u, theta)||^2 on the banked grid and
# fields, evaluated away from the root for the reason the residual-capability row states (at u* both
# F and its gradient are ~0, which would make every predicate below read "inert" for a reason that
# has nothing to do with the term).
#
# The two dispositions are different claims and are asserted differently:
# * _GRAD_LIVE      — a cotangent must reach this term somewhere. Zero means a
#                       gate probing it cannot fail.
# * _GRAD_INERT     — the term is a discrete threshold, so d/d(anything) through
#                       it is zero by construction. Each entry cites the staircase
#                       register and names the variant that would make it live.
# And the structural tripwire that makes this an instrument rather than a table: every _INERTABLE
# term must appear in exactly one of the two. A term added to the value dict without a gradient
# disposition fails, which closes the hole the connectivity case shows.
#
# Value-inert is not gradient-inert, and stiffening is the demonstration: `s = 1` on every banked
# bundle (stiffness_log absmax 0.0), so the value row records it as inert everywhere, while
# d(mu)/d(log s) = mu is alive. A gate keyed to the value question would skip a live parameter.
_GRAD_LIVE = {
    # name -> (fields-key or callable(grid, fields) -> arg, what inertness hides)
    "stiffening": (
        "stiffness_log",
        "d(mu)/d(log s) = mu is live even where s == 1 — a value-keyed gate skips "
        "a LIVE parameter, and stiffening reached production non-unit on "
        "98,197/98,341 AIS cells",
    ),
    "temperature-based viscosity": (
        "temperature_el",
        "no dA/dT path means a thermomechanical inversion's gradient is silently "
        "zero in T (the whole premise)",
    ),
    "thickness (the geometry chain)": (
        "thickness",
        "H is the control every inversion in this repo optimizes; a severed "
        "H-chain is the one defect that would invalidate every FD gate at once",
    ),
    "bed (the flotation/geometry chain)": (
        "bed",
        "bedTopography is a registered control, and its MALI-side gradient is "
        "already the one REFUSED parameter — our own path must at least be live",
    ),
    "effective pressure": (
        "n_eff",
        "N enters basal drag; a dead dN path is a deferred term, and it is recoverable by tracing",
    ),
    "SDBC": (
        "dirichlet_values",
        "constrained-row values feed the residual at every interior neighbour; a "
        "dead path means a Dirichlet-driven inversion cannot see its own BC",
    ),
}

_GRAD_INERT = {
    # name -> (probe, register receipt, the variant that would make it live)
    "GLP": (
        "the per-QP flotation boolean isGrounded = rho_i*h > -rho_w*bed",
        "the solver-limits record — MODELLING BLINDNESS, sign reversal measured "
        "on TWO fixtures (mismip8km, stiffness8km)",
        "a smooth grounded fraction in extent.py, FO-only (MALI declares a refusal). "
        "Declared: parameterizations/thresholds.py:glp_sub_element_grounded_fraction",
    ),
    "cell-level dynamic mask": (
        "config_dynamic_thickness entry/exit, host ints",
        "the solver-limits record — 1.65x underprediction on a coherent crossing",
        "a smooth cell-mask variant — DESIGNED as ITEM 3 step 2 (allocation priced in "
        "the record); 'not scoped' was stale. Declared: "
        "parameterizations/thresholds.py:cell_dynamic_thickness_mask",
    ),
    "lateral (calving-front) traction": (
        "the ice-margin sideset MEMBERSHIP is a host-side integer set",
        # The third element is a physics threshold, not a discretization choice: the sideset is
        # selected by the 10 m dynamic-thickness threshold, on both of its conditions (`fem`'s
        # `is_boundary` needs a missing adjacent triangle, and triangles are culled on the dynamic
        # bit; its `on_margin_c` needs a non-dynamic cell neighbour). So it is a fifth consumer of
        # that threshold, with its own `thresholds.py` row, so the parsing gate compares the two
        # records.
        "the sideset is selected by the 10 m dynamic-thickness threshold, so d/d(membership) "
        "does not exist; the traction's dependence on H WITHIN the selected set "
        "is live and is covered by the thickness entry above",
        "NO VARIANT OF ITS OWN — it RIDES rank 2's (ITEM 3 step 2, where it is "
        "the third weighted object). Declared: "
        "parameterizations/thresholds.py:lateral_front_traction_sideset",
    ),
}


def test_every_assembly_term_declares_a_GRADIENT_liveness_disposition(
    suite_bundle: Callable[[str], str],
) -> None:
    """The gradient-liveness sweep, and the tripwire that keeps it honest.

    The external element: the predicate is evaluated at a random candidate velocity field away from
    the root, an input the solver never produces and the assembly treats as arbitrary, so nothing
    distinguishing live from inert is computed by the code path under test at its own operating
    point. And the disposition table is a hand-written claim checked against measurement, which is
    the second independent element: a term can be moved between the dicts only by changing the
    claim, and the sweep then contradicts it.

    What it catches that `test_every_shared_parameter_is_live_on_some_cross_fixture` does not: that
    row asks about registered parameters using MALI's banked dgdp. This one asks about terms inside
    our own assembly, including ones no parameter is registered for (n_eff, dirichlet_values,
    temperature_el), which is where connectivity hid.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    _check_every_assembly_term_declares_a_GRADIENT_liveness_disposition(suite_bundle)


def _check_every_assembly_term_declares_a_GRADIENT_liveness_disposition(
    suite_bundle: Callable[[str], str],
) -> None:
    """The gradient-liveness sweep, and the tripwire that keeps it honest.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    magnitudes, ran = _the_gradient_liveness_sweep_with_its_tripwires_asserted(suite_bundle)

    # (3) Coverage asserted: the number proving the sweep can fail. An empty
    # _GRAD_LIVE, or a bank where every key is absent, passes (2) vacuously.
    assert len(magnitudes) >= 12, (
        f"only {len(magnitudes)} (bundle, term) probes actually evaluated — the "
        "sweep is too thin to see a severed path"
    )
    # (4) and the inert set is not empty, because if it were, the taxonomy would be
    # doing no work and every threshold would be silently claimed live.
    assert _GRAD_INERT, "no term declared gradient-inert — the taxonomy is vacuous"

    # (5) The mechanism, asserted rather than explained in prose (an explanation of why a gate
    # passes is a coverage claim and belongs in the gate). `bed` is live on 1 of 4 bundles and
    # `n_eff` on 2 of 4, and the two patterns are complementary, which is not a defect but the
    # deck's `Effective Pressure Type`, source-read at `assembly.n_eff_type`:
    #
    #   Hydrostatic -> N is computed in-graph from (h_q, b_q), so fields["n_eff"]
    #                  is never read (d/dn_eff == 0) and bed enters through N.
    #   Field       -> N comes from the marshaled array (d/dn_eff != 0) and bed's
    #                  only remaining residual path is the GLP flotation boolean.
    #
    # That second line is the consequential one and it is about our solver, not MALI's: on a
    # Field-type deck, bedTopography reaches the residual only through a discrete threshold, which
    # is why it is the hard parameter on both sides.
    for bundle in ran:
        from jaxmali.solver.fo import fo_grid_from_bank

        grid, fields = fo_grid_from_bank(suite_bundle(bundle))
        grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
        bed_live = magnitudes.get(f"{bundle}:bed (the flotation/geometry chain)", 0.0) > 0.0
        ne_live = magnitudes.get(f"{bundle}:effective pressure", 0.0) > 0.0
        hydro = grid.n_eff_type == "hydrostatic"
        assert ne_live == (not hydro) or not basal_path_is_live(grid, fields), (
            f"{bundle}: n_eff liveness {ne_live} contradicts n_eff_type "
            f"{grid.n_eff_type!r} — the marshaled array is read iff the deck is "
            "Field-type (assembly.py:916-921)"
        )
        if hydro:
            assert bed_live, (
                f"{bundle}: n_eff_type is hydrostatic, so bed MUST reach the "
                "residual through the in-graph N — a dead bed path here means the "
                "hydrostatic branch has been severed"
            )
        elif basal_path_is_live(grid, fields):
            assert not bed_live, (
                f"{bundle}: n_eff_type is Field, so bed's only residual path is the "
                "GLP boolean and d/dbed must be exactly zero. A nonzero reading "
                "means bed acquired a NEW path — which would be good news for "
                "bedTopography, and must be traced and re-banked, not absorbed."
            )
            # ---- The area fraction creates bed's derivative. The assert above is the control: it
            # establishes that on a Field deck bed's only path is a discrete threshold, hence
            # structurally zero. `extent.grounded_area_fraction` makes that path live under `area`,
            # and this is the capability's firing row.
            #
            # Why this is a creation and not an improvement: in `hard` the factor is
            # `albany_grounded(h_q, b_q).astype(...)`, a cast boolean, whose derivative with respect
            # to bed is exactly zero everywhere it is defined. In `area` it is
            # `grounded_area_fraction(rho_i*h_b + rho_w*b_b)`, an algebraic function of the nodal
            # bed. So the two arms differ in whether the term has a derivative at all, not in how
            # good one is.
            #
            # The pair is the instrument: 0.0 -> nonzero on the same bundle, the same probe and the
            # same candidate velocity, with only the declared config option moved. Neither arm alone
            # says anything: a nonzero area reading could be any path, and a zero hard reading could
            # be a broken probe.
            import dataclasses as _dc

            area_grid = _dc.replace(grid, glp_mode="area")
            area_mag = grad_of_residual_norm(area_grid, fields, "bed")
            _bed_key = f"{bundle}:bed (the flotation/geometry chain)"
            print(
                f"  {bundle}: d||F||^2/dbed  hard "
                f"{magnitudes.get(_bed_key, 0.0):.6e}  ->  area {area_mag:.6e}"
            )
            assert area_mag > 0.0, (
                f"{bundle}: under config_glp_smoothing='area' bed STILL reads exactly "
                "zero. The area fraction is a closed-form function of the nodal "
                "flotation value rho_i*h + rho_w*bed (extent.grounded_area_fraction), "
                "so bed MUST become gradient-live — a zero here means the variant is "
                "not reaching the basal factor and the record's "
                "capability argument is false as implemented, not merely unproven"
            )
            # And the control must still read zero in the same run, or the
            # comparison is between two runs rather than two modes.
            hard_mag = grad_of_residual_norm(_dc.replace(grid, glp_mode="hard"), fields, "bed")
            assert hard_mag == 0.0, (
                f"{bundle}: the hard-mode control read {hard_mag:.6e} rather than "
                "exactly 0.0 in the same run as the area arm, so the pair does not "
                "isolate the variant"
            )


def _the_gradient_liveness_sweep_with_its_tripwires_asserted(
    suite_bundle: Callable[[str], str],
) -> tuple:
    """Each declared-live term's ‖F‖² gradient on every bundle, banked, its tripwires asserted.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``(magnitudes, ran)``.
    """
    live_on: dict[str, list] = {name: [] for name in _GRAD_LIVE}
    absent: dict[str, list] = {name: [] for name in _GRAD_LIVE}
    magnitudes: dict[str, float] = {}
    ran = []
    for bundle in ASSEMBLY_BUNDLES:
        from jaxmali.solver.fo import fo_grid_from_bank

        grid, fields = fo_grid_from_bank(suite_bundle(bundle))
        grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
        ran.append(bundle)
        for name, (key, _hides) in _GRAD_LIVE.items():
            if key not in fields:
                absent[name].append(bundle)
                continue
            m = grad_of_residual_norm(grid, fields, key)
            magnitudes[f"{bundle}:{name}"] = m
            if m > 0.0:
                live_on[name].append(bundle)

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_gradient_liveness.npz"),
        terms=np.array(sorted(_GRAD_LIVE), dtype=object),
        live_counts=np.array([len(live_on[t]) for t in sorted(_GRAD_LIVE)]),
        probe_keys=np.array(sorted(magnitudes), dtype=object),
        probe_values=np.array([magnitudes[k] for k in sorted(magnitudes)]),
        inert_by_declaration=np.array(sorted(_GRAD_INERT), dtype=object),
        bundles=np.array(ran, dtype=object),
    )
    print("\nGRADIENT liveness over the bank set (zero solves):")
    for t in sorted(_GRAD_LIVE):
        best = max((v for k, v in magnitudes.items() if k.endswith(f":{t}")), default=0.0)
        print(
            f"  {t:34s} live on {len(live_on[t])}/{len(ran)} "
            f"(absent {len(absent[t])}), max |d||F||^2/dq| = {best:.4g}"
        )
    for t in sorted(_GRAD_INERT):
        print(f"  {t:34s} INERT BY DECLARATION — {_GRAD_INERT[t][1].split(' — ')[0]}")

    if not ran:
        pytest.skip("no assemblytruth bundle staged")

    # (1) The structural tripwire, and the point of the whole row: every
    # value-liveness term must carry a gradient disposition. A term added to
    # _INERTABLE without one is the hole the connectivity case shows.
    undisposed = sorted(set(_INERTABLE) - set(_GRAD_LIVE) - set(_GRAD_INERT))
    assert not undisposed, (
        f"{undisposed} appear in _INERTABLE (value liveness) with NO gradient "
        "disposition. Every term is either _GRAD_LIVE (a cotangent must reach it) "
        "or _GRAD_INERT (a discrete threshold, cited in the staircase register). "
        "Declaring neither is how connectivity stayed unprobed for months."
    )
    overlap = sorted(set(_GRAD_LIVE) & set(_GRAD_INERT))
    assert not overlap, f"{overlap} claim both dispositions"

    # (2) every declared-live term is live somewhere, or a gate on it cannot fail
    dead = sorted(n for n, bs in live_on.items() if not bs)
    assert not dead, "; ".join(
        f"{n}: d||F||^2/d({_GRAD_LIVE[n][0]}) is ZERO on every staged bundle "
        f"(absent on {absent[n]}) — {_GRAD_LIVE[n][1]}"
        for n in dead
    )
    return magnitudes, ran


# The same question one layer up: which parameters are non-vacuous where. A minimum fixture count
# ("dome + MISMIP+ 8 km, one GL fixture mandatory") is not a coverage argument, and this fixture set
# shows it: dome's muFriction gradient is identically zero (friction acts only on grounded ice under
# GLP, and the carved shelf's single grounded cell is Dirichlet-pinned), so a friction row there
# passes while measuring nothing. Where no harvested case exercises the mechanism, the gate needs a
# harvested case that does (the restore_calving_front case is patched for this), never a vacuous
# run.
#
# Free, because the adjoint reference bank already holds Albany's dgdp per parameter per fixture:
# liveness is |dgdp|max > 0, read off disk. No solve.


def test_every_shared_parameter_is_live_on_some_cross_fixture(
    suite_bundle: Callable[[str], str],
) -> None:
    """Coverage of the cross set, derived rather than named.

    Every parameter in the computed shared set must be non-vacuous on at least one banked fixture,
    or a cross row on it would compare zeros and pass.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_every_shared_parameter_is_live_on_some_cross_fixture(suite_bundle)


def test_every_inertable_term_is_live_on_some_bank(suite_bundle: Callable[[str], str]) -> None:
    """Coverage of the bank set: each inertable term is live on at least one staged bank.

    The rule that a gate that cannot fail is not evidence, applied to the fixtures rather than the
    assertion.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    _check_every_inertable_term_is_live_on_some_bank(suite_bundle)


def _check_every_inertable_term_is_live_on_some_bank(suite_bundle: Callable[[str], str]) -> None:
    """Coverage of the bank set: each inertable term is live on at least one staged bank.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import fo_grid_from_bank

    live: dict[str, list] = {k: [] for k in _INERTABLE}
    for bundle in ASSEMBLY_BUNDLES:
        grid, fields = fo_grid_from_bank(suite_bundle(bundle))
        grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
        for name, (pred, _why) in _INERTABLE.items():
            if pred(grid, fields):
                live[name].append(bundle)
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_inertable_term_coverage.npz"),
        **cast("dict[str, Any]", {k.replace(" ", "_"): np.array(v) for k, v in live.items()}),
    )
    print("\ninert-field coverage: " + "; ".join(f"{k}: {v}" for k, v in live.items()))
    dead = {k: _INERTABLE[k][1] for k, v in live.items() if not v}
    assert not dead, (
        "these terms are INERT on every staged bank, so entry identity says nothing "
        f"about them: {dead}. Stage a fixture that exercises each, or the term is "
        "untested rather than verified."
    )


# The marine-extension defect's footprint, computed: a prose record of it goes stale, and this is
# the predicate that keeps it current, in the same shape as _INERTABLE above: ask every staged
# bundle the question, bank the answer, and assert the thing that would make the record wrong.
#
# What the defect is, in one line: MALI's marine extension copies a source cell's thickness and
# surface elevation into a non-dynamic margin cell, but Albany's mesh updater ("MovingTop") rebuilds
# elevation from that node's own (h, bed). Where the two disagree, jax-mali substitutes the source's
# bed into the volume bed copy so the reconstruction lands on the marshaled value
# (marshal.movingtop_consistent_bed) -- and Albany's gradient at those nodes is then taken against a
# deliberately substituted bed.
#
# Derived, then measured (36 of 36 on humboldt): a target is MovingTop-inconsistent exactly when the
# H_src arm of MALI's clamp binds and the source cell is grounded. Work the three arms of
# ``thick = min(H_src, elev - bed_tgt, rho_o/(rho_o-rho_i) * elev)``:
# * ``elev - bed_tgt`` binds => bed_tgt + thick == elev, so MovingTop's grounded branch returns elev
#   exactly -- consistent;
# * the flotation arm binds => elev == thick*(1 - rho_i/rho_o), so its floating branch returns elev
#   exactly -- consistent;
# * ``H_src`` binds => thick == H_src and elev == elev_src, which neither branch reproduces unless
#   the source itself floats (then elev_src == H_src*(1 - rho_i/rho_o) and the floating branch
#   matches). The grounded-source condition is not decoration: target 973 binds H_src with a 15.5 m
#   margin and is consistent because its source floats. That single cell is why the predicate is
#   asserted rather than assumed.
#
# The consequence: those nodes are exactly where d(thick_tgt)/dH_src == 1, the maximum routing
# weight -- the cells that route the most are the cells that fail.


def test_marine_extension_defect_footprint_is_computed_not_narrated(
    suite_bundle: Callable[[str], str],
) -> None:
    """The marine-extension defect's footprint, recomputed per fixture and asserted.

    Three things would each silently retire the defect's record: a fixture set where no bundle
    carries an inconsistent target (the defect becomes unobservable), a change in the counts (the
    record's numbers go stale), or a break in the derived predicate (our understanding of which
    nodes are affected is wrong). All three fail here.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_marine_extension_defect_footprint_is_computed_not_narrated(suite_bundle)


@pytest.mark.parametrize("bundle", ["assemblytruth_mismip8km"])
def test_the_three_glp_modes_are_wired_and_the_ste_forward_is_bitwise(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The three GLP kernels, asserted at the assembly: zero solves.

    The full acceptance criterion (the staircase probe collapsing to ``|ratio - 1| <= 0.05``) is
    solver-tier and lives in ``tests/petsc/test_fo_glp_staircase.py``. This row asserts the
    properties that make that criterion meaningful, and it runs for free:

    1. ``hard`` is bitwise the ``jnp.where`` form. beta is ``mu*N*|u|^(p-1) >= 0``, so
       ``beta * 0.0`` is ``+0.0`` and there is no negative-zero caveat (unlike the melt conversion,
       where melt is negative and the sign bit moves). Measured on this bank: ``beta_min = 0.7368``.
    2. ``smooth`` changes the residual. A smooth kernel that agreed with the boolean to round-off
       would be a variant that does nothing, which is the BMB variant's exact failure mode: there a
       smooth flotation half reached cells a second boolean gate had already zeroed.
    3. ``ste``'s forward is bitwise ``hard`` while its gradient differs. This is the point of the
       arm: the same forward means the same u*, the same entry gates and Albany's own solution, so
       the two gradients are compared at one state rather than across two models.
    4. an unrecognised mode raises, and ``smooth``/``ste`` without a width raise. Config failures
       are build-time raises, never gated.

    The external element: the ``jnp.where`` reference form in clause 1 is written out here
    independently rather than imported, so the bitwise claim is against a second statement of the
    same maths. And clause 3's gradient check is what a value-only row cannot see: the ``ste``
    forward is designed to be indistinguishable, so only a derivative probe can tell it from
    ``hard``.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_the_three_glp_modes_are_wired_and_the_ste_forward_is_bitwise(bundle, suite_bundle)


# `petsc` because it constructs FOGrid via `fo_grid_at_state` (~5.6 s for six
# parametrisations); no solve, no PETSc call, and no wall-clock assert, so no
# `timing`. This decorator is its own, not the row below's: that row's `timing`
# mark would put this row, which asserts no wall clock, in the serialised lane.
@pytest.mark.petsc
@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("bundle", ["assemblytruth_mismip8km", "assemblytruth_dome2km"])
def test_the_rank_restricted_pattern_is_the_full_pattern_restricted_to_owned_rows(
    suite_bundle: Callable[[str], str], bundle: str, size: int
) -> None:
    """The restricted pattern build's correctness, at 0 solves and with no MPI.

    For every rank of a ``size``-way cut, the restricted CSR pattern is exactly the full build's
    rows for the nodes that rank owns.

    Why it is exact rather than close: a node's adjacency comes only from elements containing it,
    and every element containing an owned node is in ``incident`` by that set's own definition, so
    the owned rows' column lists are the same entries the full build produces, in the same ascending
    order. The gate asserts that instead of trusting it.

    The external element is the full build: the unrestricted ``build_fo_jacobian``, which the
    restriction does not touch, and which ``test_fo_scaling.py``'s memory law also uses as its
    negative control. Nothing separating pass from fail is computed by the restricted path.

    No MPI and no PETSc: the partition is pure host arithmetic (``column_structure`` -> Morton ->
    the column cut -> ``element_ownership_for_rank``), so every rank of every size is reachable in
    one process. The rank counts go to 8 on a 2-core box for that reason, and 8 is where the ghost
    fraction is large enough that a restriction that quietly dropped ghost columns would show.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
        size: The rank count of the cut.
    """
    check_the_rank_restricted_pattern_is_the_full_pattern_restricted_to_owned_rows(
        bundle, size, suite_bundle
    )


# Timing: the 4x speedup assert below is a wall clock, so this row runs in the serial pass. Its
# exactness assert (five arrays, integer equality) is the row's real gate and is unaffected: it just
# runs serially with the ratio.
#
# The `petsc` mark sits on the decorator line, below this comment: a row inserted by anchoring on
# this comment would otherwise take the mark and leave this row without it, dropping both
# parametrisations out of `-m petsc` and the timing row out of the lane that serialises it, with
# nothing going red.
@pytest.mark.petsc  # constructs FOGrid via fo_grid_at_state; ~4 s, no solve
@pytest.mark.timing
@pytest.mark.parametrize("bundle", ["assemblytruth_mismip8km", "assemblytruth_humboldt3km"])
def test_vectorised_jacobian_pattern_is_exactly_the_loop_reference(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The CSR pattern build is exact integer equality against the retained loop reference.

    A stronger instrument than output hashes, because nothing here is floating point.

    Why it is vectorised: `build_fo_jacobian` is the whole cost of a FEM regeneration, and in its
    loop form it takes **2.299 s** at 20,040 elements, **3.647 s** at 26,110 and **125.076 s at AIS
    8 km's 683,035** (exponent 1.13). That cost is CPython, not PETSc Mat allocation:
    `_node_adjacency`'s `ne * 36` set operations (24.6M at AIS), `nnz` dict inserts (31M at AIS),
    and `ne * 144` dict lookups.

    The mechanism rests on a property the loop form also has: each row's column slice is ascending
    and rows ascend, so the keys `r * n_dofs + c` are sorted by construction and every lookup
    collapses to one `np.searchsorted`.

    Measured, vectorised: 0.171 s / 0.247 s / **16.523 s**: 13.3x, 14.8x, **7.5x**. The speedup
    degrades with scale because what remains is memory bandwidth, not Python: `pos_volume` at AIS is
    683,035 x 144 entries (**787 MB** at int64; the live path holds it at int32).

    The external element: the loop implementation, `build_fo_jacobian_loops`, an independent
    construction rather than a reformulation of the vectorised one. At AIS the five arrays are exact
    too (max key 7.105e11 against int64's 9.2e18), the scale where an overflow or dtype error would
    appear; that check is not in this row because the reference costs 124 s.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_vectorised_jacobian_pattern_is_exactly_the_loop_reference(bundle, suite_bundle)


# ---------------------------------------------------------------------------
# The once-per-state QP geometry: bitwise, and the coverage clause that says why the residual alone
# cannot gate it.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bundle", ASSEMBLY_BUNDLES)
def test_the_hoisted_qp_geometry_is_bitwise_and_the_residual_cannot_gate_it(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """``geometry=`` reproduces the in-kernel geometry exactly, on both outputs.

    The hoist is a pure relocation of u-independent arithmetic out of a kernel that runs ~2.33 times
    per Newton step, for a quantity that changes once per state. The claim is therefore bitwise and
    the instrument is output hashes (jaxpr identity cannot fail on a relocation).

    **Arm 2 is the coverage assertion, and it exists because the residual is blind to exactly the
    defect a hoist can introduce.** The hoist feeds the same cached arrays to the residual and to
    `jacfwd`, so a defect that reaches only one of them is the live risk, and the class is not
    hypothetical: with `fo_jacobian_blocks` carrying the padded elements' full contribution against
    a residual that excludes them, J is not dF/du, the padded solve fails its line search at fnorm
    2.01e+01 with direct LU, and a gate whose two arms both measure the residual passes. So this row
    asserts that a single perturbed Jacobian entry moves the J·v action and does not move the
    residual: the residual arm is proven unable to see it, which is what makes the Jacobian arm
    necessary rather than decorative.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_the_hoisted_qp_geometry_is_bitwise_and_the_residual_cannot_gate_it(bundle, suite_bundle)


# ---------------------------------------------------------------------------
# The heating export's per-state capacity weight: the sibling of the row above.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bundle", ["assemblytruth_dome2km"])
def test_the_dissipations_capacity_weight_FOLLOWS_the_argument_not_the_grid(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """``elem_weight=`` overrides ``grid.elem_weight``, bitwise.

    **The defect this row exists for is visible to a 2-year production arm and to no digest.**
    Handing `fo_dissipation_elements` the context's `closure_grid` (the grid the compiled kernels
    close over, frozen at construction so a rebind cannot retrace them), to reuse the hoisted QP
    geometry, freezes the capacity weight with it: at every later state the padded elements carry
    the construction state's weight, so elements that have since left the ice contribute their
    un-zeroed dissipation to the thermal solve.

    The arm reads the production case's r2 thickness **2.811e-01 m against a 1.867e-04 band,
    1506x**, with `max_dH_m` at 1.5e+03 bands and `tb:n_dTb_switch` at **inf**, while every digest
    harness reads green, as it structurally must: a digest of the real kernels on staged bundles,
    or of the production case with its backend stubbed, covers no real solve on the production
    deck.

    This is the frozen-closure class one consumer over (*"a closed-over array freezes at the first
    state under a fixed capacity"*), which is why `ew`/`nc`/`lw`/`ln` and the geometry are all
    traced arguments to the residual and the Jacobian.

    The oracle is a second grid, not a re-implementation: the answer with ``elem_weight=w`` must be
    bitwise the answer from a grid built with ``w``. Coverage is asserted in both directions (the
    two weights must disagree on real elements, and the two answers must therefore differ), so the
    row cannot pass on a fixture where the weight does not bind.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_the_dissipations_capacity_weight_FOLLOWS_the_argument_not_the_grid(bundle, suite_bundle)


@pytest.mark.parametrize("bundle", ASSEMBLY_BUNDLES)
def test_every_ELEMENT_BLOCK_is_BITWISE_block_32s_where_32_does_not_divide_the_elements(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The shipping block's remainder is every block's.

    XLA:CPU lowers a `vmap` of an odd width differently, so without the pin block 8 against block 32
    moves the elements of block 32's trailing batch (humboldt3km: 24 of its 30) and, through them,
    the production case's trajectory at round-off at np = 181. Under `map_elements_pinned` every
    element runs in a full block or in block 32's own remainder batch, so every block that divides
    32 or is a multiple of it is bitwise block 32 on the QP-geometry table, the residual and the
    Jacobian blocks. Red on the tree without the pin: blocks 8 / 16 / 64 / 128 move 2,785 / 1,893 /
    3,706 / 10,791 geometry entries on humboldt3km. The grids are real and 32 does not divide their
    element counts: a grid of NE = 4,560 leaves remainders that are multiples of 8, which is why a
    sweep on it cannot see this.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle's name.
    """
    check_every_ELEMENT_BLOCK_is_BITWISE_block_32s_where_32_does_not_divide_the_elements(
        bundle, suite_bundle
    )
