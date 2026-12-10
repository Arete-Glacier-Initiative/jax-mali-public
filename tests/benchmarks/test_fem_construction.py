"""The constructed FEM grid against Albany's own.

The construction is `mesh/fem.py`, `extent.fem_geometry_columns` and `fo_grid_from_construction`.

Rows:

1. structural identity vs ``IceSheet.exo`` on every bank: node gid sets, coordinates (x/y bitwise —
   they are the same division of the same xCell/yCell; z within 1e-11 km, the derived tolerance: the
   extension clamps run in metres here and in km in the interface, so min/max selections agree but
   the divided values differ by division ulps — measured 4.4e-16 km worst), wedge connectivity as
   ordered gid 6-tuples (orientation included), the ice-margin sideset as quad node-gid sets, the
   dirichlet nodeset, and the basal bottom-triples;
2. the mask flip between the two shelf states (the carve): the carved bank's construction must lose
   the carved cells' columns and triangles — a construction that ignores the mask cannot pass both
   states (flip count asserted ≥ 1: a flat pair gates nothing);
3. the entry gates pass again on our built mesh: every banked (sol, rhs) pair, F entry-identical at
   the same 1e-10 problem-scale tolerance — no IceSheet.exo anywhere in the path.

Messages name the capacity's allocation as item 3 step 2 and C, and the extension argmin's
fixture choice as item 4.
"""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fem_construction_capacity import (
    FRONT_PLACEMENT,
    check_the_CAPACITY_is_the_CALLERs_ARGUMENT_one_ring_is_BITWISE_and_mesh_holds_every_vertex,
    check_the_extension_argmin_is_degenerate_everywhere_but_humboldt,
    check_the_fixed_capacity_reproduces_the_culled_assembly,
)
from fem_construction_census import (
    ARGMIN_CENSUS,
    FEM_BUNDLES,
    PADDED_SOLVE_CASES,
    TRAJECTORIES,
    check_construction_matches_icesheet_exo,
    check_entry_identity_on_our_constructed_mesh,
    check_margin_band_padding_is_cheaper_than_full_capacity,
    check_mask_flip_between_the_shelf_states,
    check_the_padding_question_is_live_on_at_least_one_mesh_and_bites_at_AIS,
    check_the_trajectory_union_cost_scales_with_extent_migration,
    check_the_trajectory_union_is_nearly_free_at_AIS_and_decides_the_allocation,
    the_carved_pair_and_a_culled_builder,
)
from fem_construction_padded import (
    check_column_structure_negative_control_the_divisor_trial_still_gets_it_wrong,
    check_culled_assembly_negative_control_padding_that_contributes_is_caught,
    check_jacobian_weight_negative_control_an_unweighted_jacobian_is_caught,
    check_the_column_structure_is_declared_and_matches_the_grid_file,
    check_the_fixed_capacity_mesh_solves,
    check_the_jacobian_applies_the_capacity_weight,
    check_two_states_through_one_padded_context_use_the_current_weights,
)
from fem_construction_ramps import (
    check_no_output_carries_a_nonfinite_gradient_on_the_padded_grid,
    check_stage2_regeneration_is_decomposed_and_conn_alone_is_fixed,
    check_stage3_the_lateral_set_is_fixed_and_bitwise_at_the_hard_limit,
    check_the_boolean_front_traction_is_MISPLACED_against_the_true_contour,
    check_the_fem_ramp_is_inactive_without_a_capacity_and_fractional_with_one,
    check_the_smooth_lateral_weight_reduces_to_the_boolean_membership,
)

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_construction_matches_icesheet_exo(suite_bundle: Callable[[str], str], bundle: str) -> None:
    """The shipping construction's real subset is ``IceSheet.exo``'s mesh, entity for entity.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_construction_matches_icesheet_exo(bundle, suite_bundle)


def test_mask_flip_between_the_shelf_states(suite_bundle: Callable[[str], str]) -> None:
    """The carved bank exists so culling is exercised.

    The two states' constructed grids must differ in exactly the carved region, and the flip count
    is asserted (a shared mask proves nothing).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_mask_flip_between_the_shelf_states(suite_bundle)


def test_an_RK_stages_held_masks_build_the_start_states_mesh_on_the_stages_geometry(
    suite_bundle: Callable[[str], str],
) -> None:
    """An SSP-RK stage's solve: masks from the step's start, geometry from the stage.

    MALI's stages do not update the masks (``fe_rk.F:557-560``, ``updateMask = .false.``;
    ``mpas_li_velocity.F:337-340``). On the carved pair (0 solves, the culled build so the masks are
    visible as connectivity):

    * held masks equal to the thickness are the plain build bitwise (the default's limit);
    * the carved thickness on the base state's masks culls nothing — the FEM keeps every base
      column, which the carved state's own build loses — and carries the carved geometry, which
      moves on every carved column;
    * the backend's cell mask follows the held thickness, and its state key separates a held stage
      from the same thickness's own solve.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    from jaxmali.solver.fo.head import FOBackend

    cpair = the_carved_pair_and_a_culled_builder(suite_bundle)

    def leaves(x: object) -> list:
        if dataclasses.is_dataclass(x):
            return [v for f in dataclasses.fields(x) for v in leaves(getattr(x, f.name))]
        if isinstance(x, dict):
            return [v for k in sorted(x) for v in leaves(x[k])]
        if isinstance(x, (tuple, list)):
            return [v for y in x for v in leaves(y)]
        return [x]

    plain, same = (
        cpair.build(thickness=cpair.h0),
        cpair.build(thickness=cpair.h0, mask_thickness=cpair.h0),
    )
    pl, sl = leaves(plain), leaves(same)
    assert len(pl) == len(sl) > 20
    for a, b in zip(pl, sl):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    carved, held = (
        cpair.build(thickness=cpair.h1),
        cpair.build(thickness=cpair.h1, mask_thickness=cpair.h0),
    )
    assert carved[0].conn.shape[0] < plain[0].conn.shape[0], "the carve culled nothing"
    np.testing.assert_array_equal(held[0].conn, plain[0].conn)
    np.testing.assert_array_equal(held[0].node_gid0, plain[0].node_gid0)
    moved = np.unique(cpair.cells_of(plain[0])[np.any(held[0].coords != plain[0].coords, axis=1)])
    in_fem = np.intersect1d(cpair.carved_cells, cpair.cells_of(plain[0]))
    assert in_fem.size >= 1 and np.isin(in_fem, moved).all(), (in_fem, moved)

    be = FOBackend(cpair.root)  # no solver context is built until construct
    be.static = cpair.st
    th_plain = be.theta({"thickness": cpair.h0})
    th_held = be.theta({"thickness": cpair.h1, "maskThickness": cpair.h0})
    th_own = be.theta({"thickness": cpair.h1})
    np.testing.assert_array_equal(be.edge_semantics(th_held)[1], be.edge_semantics(th_plain)[1])
    assert not np.array_equal(be.edge_semantics(th_own)[1], be.edge_semantics(th_plain)[1])
    assert be.theta_key(th_held) != be.theta_key(th_own)
    assert be.theta_key(
        be.theta({"thickness": cpair.h0, "maskThickness": cast("Any", None)})
    ) == be.theta_key(th_plain)


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
@pytest.mark.petsc  # 18.59s of the 1058.27s suite (--durations=15,
# measured): this row runs in-process FO solves. `petsc` marks the SOLVE mechanism, orthogonal to
# `benchmark` which marks data availability, so a row can carry both. Marked at test granularity,
# not module: this file's other gates cost nothing and must stay in the default tier: a gate that no
# longer runs cannot fail.
def test_entry_identity_on_our_constructed_mesh(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The entry gate re-run with no IceSheet.exo in the path.

    The residual assembled on our constructed grid must match every banked Albany (sol, rhs) pair at
    the standing 1e-10 problem-scale tolerance.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_entry_identity_on_our_constructed_mesh(bundle, suite_bundle)


# ---------------------------------------------------------------------------
# margin-BAND padding priced against FULL capacity
# ---------------------------------------------------------------------------
# MALI's AIS 8 km input grid, staged under the data root's `inputs/`, which the reference tree's
# own variable does not cover, so it hangs off `$JAXMALI_DATA`. Empty when unset: the two rows below
# guard on `os.path.exists`, which is False for "".
# Derived from the measurement, and stated as the claim rather than fitted to it:
# where full capacity is expensive at all, the conservative padding must cost at
# most a third of it. Measured ratios: humboldt 0.230, dome 0.184, AIS 0.126.


@pytest.mark.parametrize("bundle", FEM_BUNDLES + ("assemblytruth_stiffness8km",))
def test_margin_band_padding_is_cheaper_than_full_capacity(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Price the padding that buys shape stability, in elements.

    The question, and why the performance refutation does not answer it. Full-mesh capacity is
    refuted as a performance measure: ``(1/fill - 1)`` is a 48.8 % per-step tax at AIS against a
    saving on 14 % of intervals, and that trade closes at no event rate. **The refutation does not
    reach differentiability**, because the benefit sides are disjoint: performance wants to skip a
    rebuild across the trajectory, while a correct gradient wants shape stability across the
    perturbation. The cost, however, carries over, so the only open question is how big it is, and
    it is answerable in element counts with no solve.

    The answer is that the perturbation needs far less than the trajectory. Cells that can cross the
    threshold under a perturbation are the margin band, not the whole non-dynamic complement, and
    the band's own composition matters more than its size: most non-dynamic ring cells carry no ICE,
    and a cell at H = 0 has ramp weight exactly 0, so it cannot promote however the perturbation is
    chosen.

      | mesh | current tri | one-ring | ring & ice | ring & band | FULL capacity |
      |---|---|---|---|---|---|
      | mismip8km | 2004 | 0.60 % | 0.00 % | 0.00 % | 0.60 % |
      | stiffness8km | 2004 | 0.60 % | 0.00 % | 0.00 % | 0.60 % |
      | dome2km | 2172 | 11.33 % | 0.00 % | 0.00 % | 61.60 % |
      | shelf_carved | 2159 | 11.30 % | 0.14 % | 0.00 % | 62.58 % |
      | humboldt3km | 2611 | 11.99 % | 2.57 % | 1.53 % | 52.16 % |
      | **AIS 8-30 km** | 136607 | **5.30 %** | **0.61 %** | 0.03 % | **42.06 %** |

    **and the conclusion does not depend on the ramp's H -> 0 behaviour.** Even the fully
    conservative one-ring, correct for any finite step whatever the ramp does at zero, costs 5.30 %
    at AIS against full capacity's 42.06 %, an **8x** reduction; the differentiability-relevant
    `ring & ice` costs 0.61 %, a **69x** reduction. So the question is settled either way.

    The second finding, which is a fixture result rather than a cost one: on three of the five
    staged bundles the tax is exactly zero (dome2km, mismip8km, stiffness8km), because the
    non-dynamic one-ring carries no ice at all: no cell can promote under any perturbation, and the
    grid is already shape-stable there. **humboldt is the only staged bundle where the padding
    question is materially live**: 33 promotable cells, 20 inside the inherited band; shelf_carved
    has exactly one (0.14 %), which is a tripwire rather than a measurement. AIS is the only other
    mesh that exercises it (452 / 18). A shape-stability row written on mismip or dome would measure
    nothing and PASS: the blind-fixture failure, stated here before the variant is built rather than
    after it passes.

    Why the counts are triangles: elements are ``triangles x n_layers``, so every ratio here is
    layer-independent and the dome's 5 layers do not distort the comparison. `n_dynamic` at AIS
    reads 66,073, which reproduces an independently measured dynamic-margin table digit-for-digit:
    an external check that this row computes the same active set the performance measurement did.

    What this row does not claim. The padded set is fixed across a perturbation, not across a
    trajectory: the ring gains ice as the front advances, so the set is recomputed when the
    trajectory moves, exactly as the grid is. That is the whole difference from capacity, which is
    fixed once at the full price.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_margin_band_padding_is_cheaper_than_full_capacity(bundle, suite_bundle)


def test_the_padding_question_is_live_on_at_least_one_mesh_and_bites_at_AIS(
    suite_bundle: Callable[[str], str],
) -> None:
    """The padding row's coverage, asserted rather than reported.

    Two things have to be true for the row above to be evidence, and neither is implied by it
    passing per-bundle:

    1. **at least one staged bundle has a non-empty promotable set** — otherwise every tax is
       0.00 %, every ratio is trivially under the bound, and the comparison never happened.
       Measured: humboldt alone, 33 cells.
    2. **the mesh where full capacity actually bites is priced** — AIS, whose 42.06 % is the figure
       that refutes full capacity as a performance measure. Pricing padding only on 2,000-element
       idealised meshes would leave the production claim unmeasured: a fixture gap.

    AIS is a 154 MB grid read (the same file ``test_ingestion.py`` and ``test_adaptive_dt.py``
    already consume) and it skips cleanly when absent — but the skip is reported, not silent,
    because a skipped production row leaves claim 2 unbacked.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_the_padding_question_is_live_on_at_least_one_mesh_and_bites_at_AIS(suite_bundle)


# ---------------------------------------------------------------------------
# the trajectory union: does one construction buy both?
# ---------------------------------------------------------------------------
# Banked multi-record MALI outputs, by (bundle-relative run dir). Records are read as (h, bed) pairs
# per Time index; bed is read per RECORD where the output carries it and falls back to the static
# grid where it does not (no gia in these runs).
# The AIS production trajectory: 4 output records + 3 annual restarts = 7 states on
# the same 98,341-cell mesh `_PAD_AIS_GRID` prices, so the union is directly
# comparable to that row's 42.06 % / 5.30 % / 0.61 %.


def test_the_trajectory_union_is_nearly_free_at_AIS_and_decides_the_allocation() -> None:
    """The trajectory union, measured on the mesh the 42.06 % is from.

    The question, and why it decides the capacity's allocation. Margin-band padding at 0.61 % (the
    padding row) buys shape stability across a perturbation. The fixed capacity's performance
    benefit, eliminating FEM regeneration, needs stability across the trajectory, which a per-step
    ring does not give. FULL capacity is refuted as a performance measure (a 48.8 % per-step tax
    against a saving on 14 % of intervals: the trade closes at no event rate). So the open question
    is the middle option: a fixed allocation holding every state a run visits,
    which is far smaller than the whole mesh. If it is a few percent, one construction delivers both
    and the allocation should be fixed; if it is tens of percent, the ring must be recomputed per
    step.

    The answer at AIS, 4 distinct banked production states over 3 years (the three annual restarts
    are bitwise copies of output records 1-3 and are deduplicated -- see :func:`_records`):

        allocation                              tax vs record 0
        trajectory union                                 0.11 %
        union + ring & ice  (differentiability)          0.62 %
        union + one-ring    (any finite step)            5.38 %
        FULL capacity                                   42.08 %

    **0.62 % against the per-step ring & ice's banked 0.61 %.** Composing the two allocations costs
    one hundredth of a percentage point more than the perturbation ring alone, so at AIS a single
    fixed construction serves the gradient and removes regeneration. The allocation should be fixed.

    The three external CHECKS, and they are the reason this is not a self-confirming measurement:
    full capacity reads **42.08 %** against the padding row's independently-measured **42.06 %**,
    one-ring **5.38 %** against **5.30 %**, and ring & ice **0.62 %** against **0.61 %**. The small
    offsets are expected and have a stated cause — that row prices the grid file's state (n_dynamic
    66,073) while this prices the production run's own records (66,065-66,080) — so agreement to two
    significant figures across a different state is the check, not a coincidence.

    Coverage, asserted not reported, because a trajectory that does not move would make the union
    trivially equal to one state's set and this row would read 0.00 % while measuring nothing — the
    exact blind-fixture failure the padding row names (three of five staged bundles price at zero).
    The active set here changes on **6 of 6** consecutive pairs, **705** cell-changes, and the union
    exceeds the intersection by **222** cells. So it moves, and the 0.11 % is a measurement.

    The limit of this conclusion is itself measured, in the sibling row below: dome's 50-year growth
    trajectory reads a union tax of **17.65 %** and union + ring & ice of **31.37 %** — not a few
    percent. The discriminator is how far the extent migrates over the window, and it is reported
    here as `migration_frac_pct`: AIS moves 222 cells of ~66,000 (0.34 %) in 3 years while dome
    moves 78 of ~460 (17 %) in 50. So "fixed is nearly free" is a claim about the production regime
    — short windows at near-steady extent, which is what an inversion actually runs — and not a
    claim about arbitrary window length. A 50-year AIS window is an extrapolation this row does not
    make.
    """
    check_the_trajectory_union_is_nearly_free_at_AIS_and_decides_the_allocation()


@pytest.mark.parametrize("traj", sorted(TRAJECTORIES))
def test_the_trajectory_union_cost_scales_with_extent_migration(
    suite_bundle: Callable[[str], str], traj: str
) -> None:
    """The trajectory union's limit, measured rather than asserted.

    Two of the three trajectories measure nothing, which is the finding, pinned.

    The AIS row concludes that a fixed allocation is nearly free. That conclusion is scoped to a
    short window at near-steady extent, and this row is where the scope is quantified instead of
    hedged:

        trajectory        states  events  migration   union tax   union+ring&ice
        mismip8km 10 y        11       0     0 cells      0.00 %          0.00 %
        mismip2km 10 y        11       0     0 cells      0.00 %          0.00 %
        dome2km   50 y        51       7    78 cells     17.65 %         31.37 %
        (AIS prod  3 y          4       3   222 cells      0.11 %          0.62 %)

    TWO things this pins, both of which would otherwise be re-derived:

    1. **The TWO MISMIP trajectories have zero events** — their active set is constant to the cell
       across 10 years, so any trajectory-stability row written on them passes while measuring
       nothing. This asserts the 0 events, so the premise is pinned by a test rather than carried as
       prose (and a fixture change that makes them move will surface here rather than silently
       strengthening a claim).
    2. **Dome is the counterexample and it is not small** — 17.65 % / 31.37 %, an order above AIS.
       Dome's ice sheet grows over 50 years (dynamic cells 421 -> 499, +18 %), so the union
       approaches the final state's set: the tax measured against ``max_k`` rather than record 0 is
       exactly 0.00 %, which is the structural statement that the union is the largest state here.
       The discriminator is therefore extent migration over the window, not mesh size and not the
       event rate on its own.

    The event rate reproduces an independent census's figure as an external check on the active set:
    dome reads **7 events over 50 intervals (14 %), 78 cell-changes**, digit-for-digit. That is a
    deliberate re-derivation of an independent value used as a control, in the same role
    `n_dynamic == 66073` plays for the padding row.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        traj: The trajectory, a key of `TRAJECTORIES`.
    """
    check_the_trajectory_union_cost_scales_with_extent_migration(suite_bundle, traj)


# The marine-extension source argmin's degeneracy census, measured. (targets, multi-eligible,
# degenerate) per bundle; degenerate means the second-best score minus the best is exactly 0, so no
# perturbation can cross the selection.


@pytest.mark.parametrize("bundle", sorted(ARGMIN_CENSUS))
def test_the_extension_argmin_is_degenerate_everywhere_but_humboldt(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The argmin's fixture choice.

    The marine-extension source argmin: an extended (scaffold) cell takes its geometry from the
    neighbouring dynamic cell with the lowest surface elevation ``lowerSurface + H``, ties to the
    lowest local slot (``Interface_velocity_solver.cpp:1189-1234``, reproduced term for term). The
    selection is an integer, so ``d(selection)/dH`` does not exist and the routing weights jump: a
    staircase.

    Characterizing it needs A fixture where the selection can actually move, and that is a stronger
    requirement than "has extension targets". This row measures the per-target gap — second-best
    score minus best — and finds:

        bundle                     targets  multi-eligible  degenerate (gap == 0)
        assemblytruth_mismip8km         13               7               7
        assemblytruth_stiffness8km      13               7               7
        assemblytruth_dome2km          120              84              84
        assemblytruth_shelf_carved     119              85              85
        assemblytruth_humboldt3km       36              26               0

    **On four of five staged bundles every multi-eligible target is an exact tie.** The argmin there
    cannot be crossed by any perturbation, so a characterization row written on them would pass
    while measuring nothing: the blind-fixture failure.

    humboldt3km is the only viable fixture: gaps median **18.94 m**, minimum **0.1316 m** — and that
    minimum is the flip scale a coherent probe must exceed, which is what the instrument needs
    before it can be built.

    Why the ties, physically rather than as a curiosity: the idealised bundles are uniform-thickness
    slabs, so neighbouring dynamic cells carry IDENTICAL ``lowerSurface + H`` to the bit. It is a
    property of the geometry, not of the scoring — which is why no tolerance change would rescue
    them.

    Zero solves: masks, the extension map and the scores are all host-side.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank, a key of `ARGMIN_CENSUS`.
    """
    check_the_extension_argmin_is_degenerate_everywhere_but_humboldt(bundle, suite_bundle)


# ---------------------------------------------------------------------------
# The culled-assembly row: the fixed-capacity MESH reproduces the culled PATH
#
# The FEM construction is fixed capacity plus a weighted assembly, not cull-and-regenerate; with
# every weight pinned to 0/1 the answer cannot change. It is the gate that makes every gate after it
# interpretable: a defect here is unambiguous, and a defect found under the ramp is not.
#
# The instrument is OUTPUT hashes downstream of the moved call, not jaxpr identity: jaxpr identity
# cannot FAIL on a relocation, so passing it would carry no information.
#
# TWO arms, because measuring them together would have hidden the answer:
#
#   Arm 1: the architecture, and it is EXACT. Build over the capacity set, then
#     remove the padded elements from the assembly entirely. The numbering, the
#     gid stride, the geometry, the Dirichlet handling and the lateral remap all
#     change; the assembled residual must be bitwise the culled one. Measured
#     **0.000e+00 on all four staged bundles**: not a tolerance, an identity.
#
#   Arm 2: the padding'S arithmetic footprint, bounded with its cause named.
#     Keeping the padded elements in the assembly at weight 0 moves the answer by
#     ≤ 3.5e-16 of problem scale. **The cause is not the reduction and not our
#     code**: the same real element, with identical inputs, produces a different
#     value at ~1 ulp when the vmap batch is larger, because XLA vectorises the
#     batch axis and the tiling is chosen from the array shape. Measured directly
#     at the element kernel's output, before any scatter: 2.79e-15 / 4.41e-15.
#
# And the finding that reframes the cost, because it inverts the objection: **the culled path
# already has this property.** Its element count changes at every active-set event, so a culled
# trajectory is not bitwise across events either: arm 2 is that effect, measured once between two
# meshes instead of repeatedly along a run. Fixed capacity makes the assembly more arithmetically
# stable, not less: the batch size never moves.
#
# ---- the band under `ELEM_BLOCK` ---------------------------------------------
# `assembly.ELEM_BLOCK` maps the element axis in chunks instead of one wide `vmap`. **Arm 1 is
# exactly 0.000e+00 on all four bundles under it too**, and arm 2 differs from the unblocked
# lowering's, in both directions:
#
#   | bundle | pad % | arm 2, unblocked | arm 2, ELEM_BLOCK=32 |
#   |---|---|---|---|
#   | dome2km | 10.2 | 3.72e-15 | **8.88e-16** (4.2x better) |
#   | shelf_carved | 10.2 | 3.94e-15 | **1.11e-15** (3.5x better) |
#   | humboldt3km | 10.7 | 5.58e-16 | 2.18e-15 |
#   | mismip8km | **0.6** | **0.00e+00** | **2.37e-13** |
#
# The cause, measured (0 solves, mismip8km, 20040 elements): blocking moves the element kernel's own
# output by **1.4 ulp** (2.728e-12 on an element scale of 8.884e+03, 19822 of 20040 elements), the
# same ~1 ulp this row's docstring names as arm 2's cause, and it reaches the assembled residual
# through the `segment_sum` over two different element counts. The element's lane within its chunk
# is irrelevant: shifting every later element by a lane moves the kernel output by **0.000e+00 over
# 20038 shared elements**, remainder width included. mismip8km is where it shows because its padding
# is only 0.6 %, so the unblocked tilings coincide exactly and its 0.00e+00 is luck rather than a
# law.
#
# So the band is derived from the measured maximum (2.37e-13) with headroom, not widened to admit an
# unexplained number. **The discrimination is checked, which is the only thing a band is for**: the
# negative control (un-weighted padding, i.e. padded elements contributing real physics) reads
# **1.330e+01 of scale**, thirteen decades above the band, and
# `test_culled_assembly_negative_control_...` asserts it clears `1e3 * CULLED_ASSEMBLY_REL` = 1e-9.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_the_fixed_capacity_reproduces_the_culled_assembly(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The fixed capacity's gate.

    Two arms, both asserted, plus three coverage assertions and a negative control.

    Coverage asserted, not reported: the capacity set must actually pad: a row on a bundle whose
    one-ring adds nothing would pass while measuring nothing, which is the uniform-fixture lesson.
    The padded element count, the padded node count and the padded elements' EXACT-zero contribution
    are all asserted.

    The bound on arm 2 is derived, not fitted. The element kernel sums 12 quadrature contributions;
    a change in simd tiling perturbs each by ≤ 1 ulp of the largest intermediate, so the assembled
    node value moves by ~1e-16 of problem scale, and by up to 2.37e-13 under `ELEM_BLOCK` (the block
    above). `CULLED_ASSEMBLY_REL` = 1e-12 holds that with headroom and sits two orders BELOW the
    entry gate's own 1e-10, and the defect this row exists to catch (padding that contributes real
    physics) is orders larger again, which the negative control demonstrates.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_the_fixed_capacity_reproduces_the_culled_assembly(bundle, suite_bundle)


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_the_CAPACITY_is_the_CALLERs_ARGUMENT_one_ring_is_BITWISE_and_mesh_holds_every_vertex(
    suite_bundle: Callable[[str], str], bundle: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`fo_capacity`'s `gated_by` row.

    The fixed capacity's vertex set is the backend's argument, read by `fo_static`:

    1. **`one_ring` is the default, bitwise**: `fo_static(root)` and `fo_static(root, "one_ring")`
       carry the same `capacity_vertices` array, equal to `capacity_one_ring` recomputed from the
       static's own masks — naming the default moves nothing;
    2. **`mesh` holds every vertex** — a strict superset of the one-ring — and the culled-assembly
    row's arms hold under
       it: the padded build's real node set is the culled one, the stripped padded residual is
       exactly the culled residual (arm 1 = 0.0) and the padded one within `CULLED_ASSEMBLY_REL` of
       scale (arm 2); the padding share is printed (at AIS it is 42.06 %, which is why `mesh` is a
       case's declaration and not the default);
    3. **The resolver's order**, exercised: the case file (`namelist.jaxmali` saying `mesh`), the
       declared override `JAXMALI_FO_CAPACITY` over it, the caller over both, a caller disagreeing
       with a set override raises, an unknown value raises at `fo_static` and at the resolver, and
       `set_active_spellings` refuses the key (an argument, never process state).

    Why `mesh` exists: a margin can advance inside a window onto cells the one-ring does not hold. A
    restaged case's first start walk stops ~89 steps in at
    `capacity_vertices omits 1 DYNAMIC vertices`: three ice-free land cells two rings from the
    file's dynamic set, onto which the margin advances inside the window (restore removes advance on
    marine cells only). A count of rings is a count of cells, and the one-ring is validated on 8-30
    km cells. `mesh` is the superset no evolution can leave.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
        tmp_path: A temporary directory.
        monkeypatch: Sets and clears ``JAXMALI_FO_CAPACITY``.
    """
    check_the_CAPACITY_is_the_CALLERs_ARGUMENT_one_ring_is_BITWISE_and_mesh_holds_every_vertex(
        bundle, monkeypatch, suite_bundle, tmp_path
    )


def test_culled_assembly_negative_control_padding_that_contributes_is_caught(
    suite_bundle: Callable[[str], str],
) -> None:
    """The nc, and it is what makes the culled-assembly row evidence rather than a formality.

    Give the padded elements weight 1 instead of 0 and the row must fail loudly.

    A padded element is not a small perturbation — it is a wedge of non-dynamic
    ice assembled as if it were dynamic — so the injection is asserted to have
    landed and the resulting error is asserted to be orders above the band, not
    merely above it. An nc that cleared the band by 2x would say the band is
    fitted.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_culled_assembly_negative_control_padding_that_contributes_is_caught(suite_bundle)


# ---------------------------------------------------------------------------
# The column-structure row: the column structure is DECLARED, not inferred
#
# `FOSolveContext` needs (level, column) per node: it permutes the dofs column-major so each
# vertical line is one contiguous 2·n_if block (the line smoother's unit) and cuts rank ownership at
# column boundaries. An inference that recovers that structure from `node_gid0`, by trying divisors
# of `gid.max() + 1` and keeping the first that gives a bijection, fails two ways:
#
# * No answer under fixed capacity: padded nodes carry gid -1, so the search raises and the
#   fixed-capacity mesh cannot enter the solver at all.
# * A wrong answer when one exists, silently. The trial takes the smallest divisor, so a stride that
#   itself factorizes yields a different bijective, level-complete structure. Measured here, on the
#   culled grids: dome2km recovers 2 levels x 3441 columns against the file's 6 x 1147, shelf_carved
#   2 x 3420 against 6 x 1140. Nothing is wrong with the answer (any bijection permutes validly) and
#   everything is wrong with the preconditioner: `line_dofs` reads 4 instead of 12, so on two of
#   four staged bundles the line smoother does not smooth a vertical line.
#
# The external element is the grid file. `FOStatic.n_if` is `nVertLevels + 1`, which `fo_static`
# reads from the netCDF: the construction does not compute it and the gid space does not contain it,
# which is why an inference can disagree with it unnoticed.
#
# The negative control is the divisor trial, run live rather than transcribed: it must disagree
# with the file on the two bundles where its smallest divisor is wrong. A defect this cheap to write
# needs a fixture that names it.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_the_column_structure_is_declared_and_matches_the_grid_file(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The declared (level, column) structure agrees with the file on all three construction paths.

    The paths are the culled state, the padded state and the exo bank.

    Coverage asserted, not reported: the padded grid must actually carry negative gids (otherwise
    the fixed-capacity half of the row is vacuous), and the recovered column index must reproduce
    the FEM construction's own `columns` map rather than merely being *a* bijection.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_the_column_structure_is_declared_and_matches_the_grid_file(bundle, suite_bundle)


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_column_structure_negative_control_the_divisor_trial_still_gets_it_wrong(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The nc: the divisor trial cannot factorize the padded grid and is wrong on two culled ones.

    The divisor trial, run on the same grids, must fail to factorize the padded one and disagree
    with the file on dome2km/shelf_carved — otherwise the column-structure row is asserting a
    property that is not at risk.

    Both directions are asserted, so the row is informative on all four bundles: where the trial is
    right (mismip8km, humboldt3km — 11 interfaces, no small divisor) that is stated too, because it
    is how the defect goes unnoticed. A gate that only checked the broken bundles would read as "the
    trial is broken" when the truth is "the trial is unsound and happens to be right twice".

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_column_structure_negative_control_the_divisor_trial_still_gets_it_wrong(
        bundle, suite_bundle
    )


# ---------------------------------------------------------------------------
# The Jacobian-weight row: the jacobian carries the capacity weight
#
# The culled-assembly row's two arms both measure the residual, so neither can see a
# `fo_jacobian_blocks` that does not apply `elem_weight`. On a fixed-capacity grid that makes J the
# Jacobian of a different function than F: the padded elements absent from the residual and fully
# present in the Jacobian. The Newton direction is then not a descent direction for ‖F‖: without the
# weight the padded dome2km solve fails its line search at fnorm 2.01e+01 after 28 iterations **with
# pc_recipe='direct'**, which excludes the preconditioner and names the assembly. With the weight
# applied, culled and padded agree at equal Newton counts: real-node max|Δu| 2.36e-05 on dome2km
# after the rigid projection (1.7e-9 relative), 5.29e-12 on humboldt3km (1.06e-14 relative).
#
# The value gate, and why it cannot fire here:
# `test_fo_assembly.py::test_jacobian_values_vs_banked` is the Jacobian's value gate and it runs on
# `fo_grid_from_bank`, the exo path, which has no padding and no `elem_weight`. It is the right gate
# for the entries and structurally blind to the capacity weight.
#
# Two arms, cheap discriminator first:
#   Arm A: padded elements' blocks are exactly zero (1.9e+04 without the weight).
#   Arm B: the general property, the one an unweighted Jacobian breaks: J·v
#     equals the residual's own jvp, on the padded grid. Arm A alone would pass
#     a change that weighted the volume blocks and forgot the basal ones.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_the_jacobian_applies_the_capacity_weight(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Padded elements contribute exactly zero to J, and J is dF/du.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_the_jacobian_applies_the_capacity_weight(bundle, suite_bundle)


def test_jacobian_weight_negative_control_an_unweighted_jacobian_is_caught(
    suite_bundle: Callable[[str], str],
) -> None:
    """The nc, and it is the defect itself, reconstructed: weight the residual and not the Jacobian.

    The culled-assembly row's nc (weight-1 padding) cannot serve here — it moves both the residual
    and the Jacobian, so J stays dF/du and arm B passes. The injection is asserted to have landed on
    the Jacobian side alone, and the resulting mismatch is asserted to be orders above the band.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_jacobian_weight_negative_control_an_unweighted_jacobian_is_caught(suite_bundle)


# ---------------------------------------------------------------------------
# The padded-solve row: the fixed-capacity MESH solves
#
# The column-structure, culled-assembly and Jacobian-weight rows are assembly-side. This is the
# capability claim itself: the padded mesh enters `FOSolveContext`, converges, and lands on the
# culled mesh's answer. Without the column-structure row it cannot be constructed (a column
# structure inferred from a gid space containing -1) and without the Jacobian-weight row it cannot
# converge (a Jacobian that ignores the capacity weight). Both are gated above; this row is what
# those two exist for, and it would catch either of them on its own.
#
# And it answers the objection to padding drawn from 2.75 at 98 % fill against 4.62 at 60 % fill,
# which is confounded: those are two different meshes. Here it is the same mesh with and without
# its padding, at one rank. The claim is derived rather than fitted: padded nodes are homogeneous
# Dirichlet and belong to no real element, so the padded system is the culled one direct-summed with
# an identity block. It adds no nonlinear work (hence equal Newton counts, asserted) and no Krylov
# work at a matched iterate (hence equal per-step KSP counts before the final step, asserted). A
# failure there is not a tolerance to widen: it says the coarse operator degraded when the padded
# columns joined it, and wants measuring.
#
# Coverage: dome2km is the singular fixture (one pin, an exact rigid-rotation null mode:
# `test_fo_solve_matches_albany`'s), so its comparison projects the 3 rigid modes out exactly as
# that row does; its band is that row's own 1e-6. humboldt is the padding coverage bundle (humboldt
# only: three of five staged bundles carry no ice on their non-dynamic ring and price padding at
# exactly zero) and is non-singular, so it is banded at same-solver precision.
# ---------------------------------------------------------------------------


@pytest.mark.petsc
def test_two_states_through_one_padded_context_use_the_current_weights(
    suite_bundle: Callable[[str], str],
) -> None:
    """Two states through one padded context assemble with the current state's weights.

    The context memoizes on `ctx_key` (conn + dirichlet_nodes + lateral_elems); under the padded
    production default two states can share all three keys while their weights differ (a thickness
    move inside the ramp band flips nothing boolean), so weights left on the construction grid
    freeze at the build state (on frozen weights the edge-ramp row's variant arm reads share 0.0486
    against the blind 0.0495).

    The claim: a second state driven through a retained context, with the current state's weights
    handed over exactly as `coords` are, assembles the same residual as a fresh context built at
    that state — bitwise. The nc withholds the second state's weights and must move the residual, or
    the row cannot fail on the defect it targets.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_two_states_through_one_padded_context_use_the_current_weights(suite_bundle)


@pytest.mark.parametrize("bundle,rel_band,project_rigid", PADDED_SOLVE_CASES)
def test_the_fixed_capacity_mesh_solves(
    suite_bundle: Callable[[str], str], bundle: str, rel_band: float, project_rigid: bool
) -> None:
    """The fixed-capacity mesh solves to the culled answer at equal Newton and per-step KSP counts.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank, from `PADDED_SOLVE_CASES`.
        rel_band: The real-node velocity band, relative to the velocity scale.
        project_rigid: Whether the three rigid modes are projected out (the singular fixture).
    """
    check_the_fixed_capacity_mesh_solves(bundle, project_rigid, rel_band, suite_bundle)


# ---------------------------------------------------------------------------
# stage 2: the regeneration count, decomposed
#
# Fixed capacity alone does not deliver "regeneration count -> 0", and the row measures why rather
# than assuming it: `ctx_key` is `conn + dirichlet_nodes + lateral_elems`, and the capacity fixes
# only `conn`. The other two take the remedy the capacity applies to elements, a fixed set carrying
# a weight:
# * `dirichlet_nodes`: the set is all capacity nodes with a per-node constraint weight (1 padded, 0
#   real), so the row is `w*(u - u_prescribed) + (1-w)*F(u)`: the hard semantics exactly at w in
#   {0,1}, with the shape fixed.
# * `lateral_elems`: the set is derived from the capacity (a trajectory-union superset) and
#   `lateral_weight` carries the physics.
#
# The row asserts each component per path: the culled `conn` moves, the padded `conn` and element
# count do not, the padded `dirichlet_nodes` takes one value, and the fixed-capacity mesh with the
# fixed lateral superset regenerates 0 times.
#
# The passive banked trajectory cannot measure this: over `output.nc`'s 11 records the active set
# never moves and both paths read 0 regenerations. A designed SMB schedule makes the row able to
# fail, applied directly to the thickness (0 solves: `ctx_key` is a property of the construction).
# ---------------------------------------------------------------------------


def test_stage2_regeneration_is_decomposed_and_conn_alone_is_fixed(
    suite_bundle: Callable[[str], str],
) -> None:
    """The regeneration count per path, decomposed into `ctx_key`'s three components.

    On the designed thinning the culled path regenerates; the fixed capacity fixes `conn` alone, the
    constraint weight fixes `dirichlet_nodes`, and the fixed lateral superset brings the count to 0.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_stage2_regeneration_is_decomposed_and_conn_alone_is_fixed(suite_bundle)


# ---------------------------------------------------------------------------
# stage 3: the lateral sideset as A fixed set carrying A weight
#
# `lateral_elems` is the last of `ctx_key`'s components to fix. The remedy is the one the capacity
# uses for elements and the constraint weight for the Dirichlet rows: the caller supplies a fixed
# superset (`capacity_lateral`) and `lateral_weight` carries the physics.
#
# The superset is the trajectory union, the allocation the stage-2 row prices for the vertices
# (`padded_union`). Measured, and the alternative is what settles it:
#
#   | superset                              | size | vs per-state |
#   |---------------------------------------|------|--------------|
#   | trajectory union of margin sides      |  180 |  **1.50x**   |
#   | every side of every capacity triangle | 60480|      504x    |
#
# 180 is 0.9 % of the volume element count; 60,480 is three times it, for a term that is
# u-independent and would roughly double the forward assembly. So the union is not merely cheaper:
# it is the only affordable fixed set.
#
# The superset is asserted to be one, not trusted: `build_fem_grid` raises if a side that is margin
# at this state is missing from it. A lateral superset that is not a superset drops the
# calving-front traction silently, and silence is the one failure this construction must not have:
# the same guard `capacity_vertices` carries for dynamic triangles.
# ---------------------------------------------------------------------------


def test_stage3_the_lateral_set_is_fixed_and_bitwise_at_the_hard_limit(
    suite_bundle: Callable[[str], str],
) -> None:
    """The lateral set stops moving and its weight selects exactly the margin.

    The assembled traction is the culled one to machine precision.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_stage3_the_lateral_set_is_fixed_and_bitwise_at_the_hard_limit(suite_bundle)


# ---------------------------------------------------------------------------
# gradient finiteness on `solver/fo/`, at a straddling state
#
# The where-NaN trap has two sites in `solver/fo/`: `_inv3`'s determinant and `flow_factor_el`'s
# `z_bar = Sum(w z)/Sum(w)`. This is the standing sweep for that module, and it is here rather than
# in the fast tier for one reason: the trap needs a wedge grid, and the fast tier may not build one.
#
# The straddle is free and EXACT. A fixed-capacity grid contains real elements and zero-height
# padded ones by construction, which is precisely the geometry that makes `det == 0` and
# `Sum(w) == 0`. No fixture has to be designed to straddle: the padding is the straddle, and it is
# asserted.
#
# And it is A gradient check, not A value check. The culled-assembly row already asserts the padded
# assembly's values are finite. A `where`-poisoned denominator is value-clean and gradient-NaN by
# construction, so the value assert cannot see it: that is the whole shape of the trap.
#
# The temperature branch is why this sweeps every field. `flow_factor_el`'s divide only exists on
# the temperature-based branch, so three of four staged bundles are uniform-A and blind to it: the
# uniform-fixture lesson, and the reason the per-bundle coverage below reports which branch each one
# exercised.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_no_output_carries_a_nonfinite_gradient_on_the_padded_grid(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """No differentiable input's gradient is non-finite on the padded grid, natural or injected.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_no_output_carries_a_nonfinite_gradient_on_the_padded_grid(bundle, suite_bundle)


# ---------------------------------------------------------------------------
# The FEM-ramp row: the FEM ramp is gated on the fixed capacity, and the gate is measured.
#
# The element weight modulates elements that exist. It does not touch the cull: `tri_vertex`
# comes from the boolean vertex mask, so on the culled path elements appear and disappear discretely
# as cells cross the threshold, and the ramp cannot see the event that carries the misprediction.
#
# Measured on humboldt, sweeping a scale `alpha` on the derived width — the admissible share (the
# variant's gradient against the hard model's realised change) against the forward drift it costs:
#
#   alpha   d(share)     max|du|/||u||   L2 rel    min w_e   fractional elems
#   1.00    -0.000884       0.4004       0.1127     0.5093        520
#   0.50    -0.000465       0.3987       0.0898     0.5187        420
#   0.25    +0.000022       0.3863       0.0717     0.5373        320
#   0.10    +0.000000       0.3438       0.0606     0.5923        220
#   0.01    +0.000000       0.0202       0.0035     0.9767         40
#   0.001   -0.000000       0.0000       0.0000     1.0000          0
#
# The hard limit is bitwise (alpha <= 0.001: drift exactly 0, every weight exactly 1, zero
# fractional elements), so the construction is correct and the trade is not: at any width where the
# weight is fractional the forward moves 2-40 % of the velocity scale while the share moves by less
# than 0.001 in either direction. On the culled path the FEM half is therefore pure cost, and the
# reason is structural rather than a width to tune.
#
# Under a fixed capacity no element appears or disappears, the weight going smoothly to zero is the
# cull, and the event becomes differentiable. So the ramp is gated on the capacity being present — a
# derived condition, not a second knob — and this row keeps that gate from being silently removed.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", FEM_BUNDLES)
def test_the_fem_ramp_is_inactive_without_a_capacity_and_fractional_with_one(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The FEM ramp is inactive without a capacity and fractional with one.

    The block comment above states the gate.

    0 solves: it inspects the constructed weights, which is where the gate lives.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly bank.
    """
    check_the_fem_ramp_is_inactive_without_a_capacity_and_fractional_with_one(bundle, suite_bundle)


# --------------------------------------------------------------------------- The lateral-weight
# row: the smooth lateral weight. `extent.lateral_margin_fraction` over the pair set, wired in
# `build_fem_grid` (forward) and `fo_lateral_weight_of_thickness` (the theta-sweep): one
# composition, two callers, and this gate is what keeps them one: (a) the hard limit is bitwise the
# boolean membership on the trajectory-union superset; (b) the sweep map at the construction state
# is bitwise the constructed weight; (c) humboldt carries genuinely fractional pairs (the straddle
# assert: three of four bundles are degenerate here, the padding census above).
# ---------------------------------------------------------------------------


def test_the_smooth_lateral_weight_reduces_to_the_boolean_membership(
    suite_bundle: Callable[[str], str],
) -> None:
    """The smooth lateral weight is bitwise the boolean membership at the hard limit and when off.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_the_smooth_lateral_weight_reduces_to_the_boolean_membership(suite_bundle)


# ---------------------------------------------------------------------------
# the FRONT traction is A shape-derivative problem
#
# Ocean back-pressure is hydrostatic and EXACT — 1/2 rho_i g H^2 - 1/2 rho_o g d^2 — so there is no
# modelling freedom in what is applied, only in where the boundary is. That makes the term coverage
# class, like the GLP cut, and not membership class: `lateral_margin_fraction` smooths a predicate
# where the physics is a shape derivative.
#
# This row is the 0-SOLVE precursor that decides whether a cut is worth building. The FE mesh is the
# dual, so a triangle's vertices are three cell centres and `h` is P1-linear on them: the contour
# `h = H_dyn` is an exact straight segment inside each triangle. The boolean puts the entire
# traction on the margin face (the segment between two cell centres). The placement error is the
# distance between the two, in units of the face's own length.
#
# Measured (0 solves): humboldt3km 160 front faces, 153 with a contour inside, error median 0.0815 /
# mean 0.1624 / p90 0.4915 / worst 0.7186 of a face length; mismip8km 12 faces, all crossed, a
# uniform 0.0866 (H is constant there, so every face is geometrically identical). So the contour is
# not at the cell boundary and a cut has something to relocate — on humboldt a tenth of the front is
# misplaced by half a cell spacing or more.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bundle", sorted(FRONT_PLACEMENT))
def test_the_boolean_front_traction_is_MISPLACED_against_the_true_contour(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Where the boolean puts the front traction vs where `h = H_dyn` is.

    Coverage asserted both ways, because this row's whole job is to decide whether
    a cut construction is worth building: the front-face set must be non-empty and
    a contour must actually pass through the triangles (a front that sat exactly on
    the cell boundary would make the measurement zero and the cut pointless), and
    the measured error must be nonzero or the row is reporting that there is
    nothing to fix.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle, a key of `FRONT_PLACEMENT`.
    """
    check_the_boolean_front_traction_is_MISPLACED_against_the_true_contour(bundle, suite_bundle)
