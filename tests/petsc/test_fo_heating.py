"""The return edge: FO's heating exports, computed in-graph.

The forward edge T → u is in the residual: T is a traced field of it, ∂F/∂T is FD-checked at 1.9e-8
(``test_fo_assembly.py``), and dJ/dT through the SOLVE is gated per-probe at ε = 1e-2 K
(``test_fo_backend.py``'s conformance row, which gives every DECLARED capability an FD case). This
module is the return edge, **u → heating → T**: the dissipation is ordinary traced JAX over the
``u*`` the momentum residual converged, so ``jax.vjp`` carries the edge and no cotangent is dropped.

The chain is albany'S and MALI'S, read from the source:

* ``LandIce_Dissipation_Def.hpp:44`` — ``(1/scyr)·4·mu·eps_sq`` at each QP. Both factors already
  existed at FO's quadrature points, so this added no physics.
* ``LandIce_StokesFOBase.hpp:1331`` -> ``PHAL_P0Interpolation_Def.hpp:188-210`` — the
  weight-normalised cell average ``sum_q w_q f_q / sum_q w_q``.
* ``Interface.cpp:524-541`` — the element value exported per prism, and a prism sits on an MPAS
  vertex column.
* ``mpas_li_setup.F:536-543`` — Wachspress vertex -> cell.
* ``mpas_li_velocity_external.F:626-628`` — ``/(rho_ice·cp_ice)``, which is what makes MALI's banked
  ``heatDissipation`` ``deg s^-1``.

And the fidelity arm costs no container: this bundle's ``output.nc`` banks MALI's own
``heatDissipation``, so the comparison is against MALI's numbers at a banked state, one FO solve.
"""

import os
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dissipation_arms import (
    arithmetic_twin,
    dissipation_at_a_wide_and_a_narrow_block,
    four_ranks_owned_elements,
    jit_reassociation_floor,
    partitions_jit_reassociation_floor,
    ranks_reassembled_dissipation,
    replicated_dissipation,
    root_and_its_operator,
    root_and_the_weighted_average,
)

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

pytestmark = [pytest.mark.petsc, pytest.mark.benchmark]

_BUNDLE = "mismipplus_8000m_coupledtherm10y_gl"
_RUN_DIR = "landice/mismipplus/spin_up/8000m/run_model"
_RECORD = 0  # MALI writes record 0 at the initial state, which is the grid file's
_EXPECT = dict(
    # The BAND, derived from the control'S separation rather than fitted to the
    # measurement. What this row tests is the chain — coefficient, averaging,
    # layer order, vertex->cell map, units — and the smallest structural error
    # available on this fixture (the layer reversal) reads 3.8e-01. A band at
    # 1e-6 sits five orders below that control and three above the solve-class
    # floor, so it can fail on any structural defect without tripping on u*
    # agreeing with MALI only to solver tolerance. Dissipation is
    # 4·mu·eps_sq ∝ eps^(4/3) at n = 3, so its relative error is ~4/3 of the
    # strain rate's; the floor is inherited, not chosen.
    rel_band=1.0e-6,
    # Coverage: the field must be live nearly everywhere, or a tolerance check
    # on a mostly-zero array passes for free.
    min_live_cells=1000,
    # The layer-order control must separate by at least this much, or it is not
    # a control and the band above has no justification.
    min_layer_order_gap=1.0e-2,
)


@pytest.fixture(scope="module")
def heat_case(suite_bundle: Callable[[str], str]) -> tuple:
    """One FO solve at the bundle's own state, plus MALI's banked heating.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``(backend, its heating export, MALI's dissipation, MALI's basal friction flux)``.
    """
    import netCDF4

    from jaxmali.solver.fo.head import FOBackend

    run = os.path.join(suite_bundle(_BUNDLE), *_RUN_DIR.split("/"))
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as d:
        ref = np.asarray(d["heatDissipation"][_RECORD])  # (nCells, nVertLevels) deg/s
        ref_fric = np.asarray(d["basalFrictionFlux"][_RECORD])  # (nCells,) W/m^2
    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    assert be.static.params["flow_rate_type"] == "temperature", (
        "this bundle is not a Temperature-Based deck, so the dissipation would not carry "
        "the T -> mu dependence the coupled loop is about"
    )
    be.solve({})
    return be, be.heating(), ref, ref_fric


def test_basal_friction_flux_gradient_is_finite_at_an_exactly_zero_basal_velocity(
    heat_case: tuple,
) -> None:
    """Where-NaN site #10's gate.

    The fixture cannot fail on its own, so the degeneracy is INJECTED and the injection asserted to
    have landed.

    Where basal wall nodes reach exactly-zero velocity (7 of them at the mid-trajectory state where
    the coupled-thermal transpose diverged, KSP -11), `fo_basal_friction_flux_nodes`' `sqrt(u_sq)`
    has d(sqrt)/du_sq = inf, and reverse mode forms inf x 0 = NaN: value-clean, gradient-NaN (site
    #8's shape one level up). No staged state at the file record has an exactly-zero basal node; the
    failing state is banked as `fo_transpose_divergence.npz`.

    The gate differentiates (the where-NaN register: value checks do not count): the vjp of the flux
    at a u with one basal node forced exactly to zero must be finite everywhere. The positive
    control asserts the unperturbed gradient is finite and nonzero, so a fix that silently severed
    the whole path could not pass.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.solver.fo.assembly import fo_basal_friction_flux_nodes

    be, _hh, _ref, _rf = heat_case
    grid, ff = be.lin["grid"], be.lin["ffields"]
    fg = be.lin["fg"]
    b_nodes = np.flatnonzero(np.asarray(fg.node_level) == 0)
    u0 = np.array(be.last_u_nodes, dtype=np.float64)
    # Inject: one basal node's velocity exactly zero — and assert it landed.
    u0[b_nodes[0], :] = 0.0
    assert (u0[b_nodes[0]] == 0.0).all(), "injection did not land"

    def f(un: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(
            fo_basal_friction_flux_nodes(
                un,
                grid,
                ff,
                b_nodes,
                sea_level=be.static.sea_level,
                dirichlet_values=ff.get("dirichlet_values"),
            )
        )

    g = np.asarray(jax.grad(f)(jnp.asarray(u0)))
    n_bad = int((~np.isfinite(g)).sum())
    print(
        f"\nflux gradient at an exactly-zero basal node: {n_bad} non-finite entries, "
        f"|g|max {np.abs(g[np.isfinite(g)]).max():.3e}"
    )
    assert n_bad == 0, (
        f"{n_bad} non-finite gradient entries at an exactly-zero basal velocity — "
        "where-NaN site #10 is back (sqrt(u_sq) unguarded at u_sq = 0)"
    )
    assert float(np.abs(g).max()) > 0.0, (
        "the flux gradient is identically zero — the guard severed the path instead "
        "of guarding the argument"
    )


def test_the_dissipation_is_invariant_to_the_block_size_at_reassociation_scale(
    heat_case: tuple,
) -> None:
    """`fo_dissipation_elements` always batches.

    There is no threshold and no second branch, so the question is whether the block size changes
    the answer.

    Why one branch. No threshold value can separate the bundles from production (bundles sit at
    20,160 elements and production walks 23,620 at np=32), so there is no un-batched branch. Priced
    same-process at fixed element count, blocking buys **2.1-6.9x less memory for 1.35-1.63x more
    wall**.

    The property that still needs A gate is the one blocking can break: `one` is independent per
    element and no reduction crosses a block boundary, so a different block changes no element's
    inputs — but `lax.map`'s scanned block makes XLA fuse the per-element reduction
    `sum(w.f)/sum(w)` differently at different widths. That is reassociation, and it must stay
    reassociation-sized.

    The BAND is derived from A control run in this row, not fitted: the same kernel is evaluated
    eagerly and under `jax.jit`, which is the machine's own compilation-order noise for this
    expression, and the block-to-block difference must sit inside 100x it. That can still fail on
    anything real — a normalisation moved outside the per-element function, a block boundary
    crossing a reduction — because those are >= 1e-3, eight decades above.

    Coverage asserted: the two block sizes must give different block counts (or the row compares a
    configuration with itself), one of them must give more than one block, and the control must be
    nonzero.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    op = root_and_its_operator(heat_case)

    blk = dissipation_at_a_wide_and_a_narrow_block(op)

    jit_rel, nrm = jit_reassociation_floor(blk, op)
    band = 100.0 * jit_rel
    route = float(np.linalg.norm(blk.b - blk.a)) / nrm
    n_diff = int((blk.b != blk.a).sum())
    print(
        f"\n  DISSIPATION BLOCK INVARIANCE: {blk.n_elems} elements, {blk.nb_wide} block(s) vs "
        f"{blk.nb_narrow} — {n_diff} of {blk.a.size} elements differ, L2-relative {route:.3e} "
        f"against a band {band:.3e} = 100x the eager-vs-jit control {jit_rel:.3e} "
        f"(shipped block {blk.orig})"
    )
    assert route <= band, (
        f"block-to-block L2-relative {route:.6e} exceeds {band:.6e} = 100x the measured "
        f"eager-vs-jit control {jit_rel:.6e} ({n_diff} of {blk.a.size} elements, max |diff| "
        f"{np.abs(blk.b - blk.a).max():.6e}) — this is no longer reassociation"
    )


def test_the_owned_element_partition_reassembles_the_replicated_dissipation(
    heat_case: tuple,
) -> None:
    """Check the per-rank dissipation pieces reassemble the replicated array.

    `FOSolveContext.dissipation_elements` walks the elements a rank owns and gathers; the P
    per-rank pieces must reassemble the replicated array.

    Why it exists. A replicated walk visits all 719,265 of the production case's elements on every
    rank, 16.0x the 44,954 that rank owns at np=16, and the partition that removes it is only
    correct if two separate things hold:

    1. the owner map is a partition of unity over elements, so the gathered array has exactly one
       contributor per slot and no element is dropped or double-counted; and
    2. the per-element value does not depend on how many elements the kernel was handed.

    (1) is exact arithmetic and is asserted exactly: every slot written once. (2) is not EXACT and
    the row says so rather than assuming it. XLA fuses `one`'s reduction `sum(w·f)/sum(w)`
    differently at a different element count, which is the same mechanism the batched branch already
    carries (the row above measures 8273 of 20160 elements moving by one ulp). So the band is
    derived in-row from the same control that row uses — the eager-vs-jit difference of this very
    kernel — and the partition's difference must sit inside 100x it.

    It RUNS at 0 solves and without MPI, and it drives the shipping function rather than a copy of
    it: `dissipation_elements` branches on whether the owned set is the whole mesh, so handing it
    one rank's set exercises the real subsetting and the real gather indexing on a one-process
    communicator. The collective half — insert into disjoint slots across real ranks — is covered by
    `test_fo_scaling.py::test_strong_scaling_memory_division_and_ghost_law`, which calls this same
    method under mpiexec at np = 1/2/4/8.

    Coverage asserted, both directions: the fixture must produce more than one owner and every rank
    must own something (or the partition is not exercised), the control must be nonzero (or the band
    is a picked number), and the partition must actually change the kernel's element count on at
    least one rank (or the row compares the replicated branch with itself).

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    op = root_and_its_operator(heat_case)

    n_elems, plain = replicated_dissipation(op)

    counts, owned, size = four_ranks_owned_elements(n_elems, op)

    # Drive the shipping method once per rank on a one-process communicator: each
    # call returns the full-length array with only that rank's slots filled, so
    # the sum below is the insert the collective performs across real ranks.
    joined = ranks_reassembled_dissipation(n_elems, op, owned, size)

    ctrl, jit_rel, nrm = partitions_jit_reassociation_floor(op, plain)
    band = 100.0 * jit_rel
    route = float(np.linalg.norm(joined - plain)) / nrm
    n_diff = int((joined != plain).sum())
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_dissipation_partition.npz"),
        plain=plain,
        joined=joined,
        owned_counts=counts,
        jit_control=np.asarray(ctrl),
        n_elems=n_elems,
        size=size,
    )
    print(
        f"\n  DISSIPATION PARTITION: {n_elems} elements over {size} owners "
        f"(min/max owned {counts.min()}/{counts.max()}) — {n_diff} of {n_elems} differ, "
        f"L2-relative {route:.3e} against a band {band:.3e} = 100x the eager-vs-jit "
        f"control {jit_rel:.3e}"
    )
    assert route <= band, (
        f"owned-partition-vs-replicated L2-relative {route:.6e} exceeds {band:.6e} = 100x "
        f"the measured eager-vs-jit control {jit_rel:.6e} ({n_diff} of {n_elems} elements, "
        f"max |diff| {np.abs(joined - plain).max():.6e}) — this is no longer reassociation, "
        "so the partition is changing the physics rather than only the fusion width"
    )


def test_fo_in_graph_dissipation_matches_malis_own_heat_dissipation(heat_case: tuple) -> None:
    """The fidelity row: FO's in-graph ``heatDissipation`` vs MALI's own output.

    Reproduce MALI first, then close the gap in FO — this is step 1, and it is the step that makes
    the coupled-loop gate meaningful. Measured **7.61e-09** relative on the first firing, over all
    1105 cells x 10 layers.

    The layer-order control is the element this row does not compute itself. The FEM levels are
    bottom-first and the seam's buffer is surface-first, so the chain contains a reversal that no
    fidelity number can justify on its own — a tolerance check cannot tell "the reversal is right"
    from "the field happens to be nearly symmetric". Reversing the layer axis reads **3.81e-01**,
    seven orders above the band, which is what earns it.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    be, hh, ref, _ref_fric = heat_case
    ours = np.asarray(hh["heat_dissipation"]).T  # (nCells, nLayers)
    scale = max(float(np.abs(ref).max()), 1e-300)
    rel = float(np.abs(ours - ref).max() / scale)
    rel_rev = float(np.abs(ours[:, ::-1] - ref).max() / scale)
    live = int((np.abs(ref).max(axis=1) > 0).sum())

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_heating_vs_mali_{_BUNDLE}.npz"),
        ours=ours,
        mali=ref,
        dissipation_vertex=np.asarray(hh["dissipation_vertex"]),
        rel=np.array([rel]),
        rel_layer_reversed=np.array([rel_rev]),
        live_cells=np.array([live]),
    )
    print(
        f"\nFO in-graph dissipation [{_BUNDLE}]: rel {rel:.6e} over {ref.shape[0]} cells x "
        f"{ref.shape[1]} layers; layer-reversed control {rel_rev:.6e}; {live} live cells; "
        f"max ours {ours.max():.6e} vs mali {ref.max():.6e}"
    )

    # The padded-contribution arm: the shipping construction pads, and a padded prism must export
    # exactly 0 — MALI's own convention (an absent prism never writes dissipationHeatOnPrisms). This
    # is the cheap discriminator that fires on the defect this row caught at 6.7e-2: real physics
    # computed on padded elements. Asserted on the per-element export, before the vertex scatter
    # dilutes it.
    import jax.numpy as _jnp

    from jaxmali.solver.fo.assembly import fo_dissipation_elements as _fde

    _grid, _ff = be.lin["grid"], be.lin["ffields"]
    if _grid.elem_weight is not None:
        _w = np.asarray(_grid.elem_weight)
        assert (_w == 0.0).any(), (
            "the shipping construction carries no zero-weight elements here — the "
            "padded-zero arm would pass vacuously; drop it only with a reason"
        )
        _de = np.asarray(
            _fde(
                _jnp.asarray(be.last_u_nodes),
                _grid,
                _ff,
                dirichlet_values=_ff.get("dirichlet_values"),
            )
        )
        assert (np.abs(_de[_w == 0.0]) == 0.0).all(), (
            f"padded elements export nonzero dissipation (max "
            f"{np.abs(_de[_w == 0.0]).max():.3e}) — real physics on padding, the "
            "6.7e-2 class"
        )

    # Coverage first — a dead field passes any band.
    assert live >= _EXPECT["min_live_cells"], (
        f"MALI's own dissipation is live on only {live} cells — this bundle cannot exercise "
        "the chain, so the agreement below would be agreement about zeros"
    )
    assert ours.max() > 0.0, "OUR dissipation is identically zero — machinery, not physics"
    # The control, before the verdict it justifies.
    assert rel_rev >= _EXPECT["min_layer_order_gap"], (
        f"reversing the layer axis changes the comparison by only {rel_rev:.3e} — the field is "
        "near-symmetric in depth on this fixture, so this row cannot tell a correct reversal "
        "from a wrong one and its band is unjustified. Find a fixture with depth structure"
    )
    # The verdict.
    assert rel <= _EXPECT["rel_band"], (
        f"FO's in-graph dissipation differs from MALI's own by {rel:.6e} (> "
        f"{_EXPECT['rel_band']:.0e}). This is the CHAIN, not a tolerance: check the 4/scyr "
        "coefficient (LandIce_Dissipation_Def.hpp:44), the weight-NORMALISED cell average "
        "(PHAL_P0Interpolation_Def.hpp:188-210), the surface-first layer reversal, the "
        "Wachspress vertex->cell map, and the /(rho_ice*cp_ice) conversion"
    )


def test_the_weighted_cell_average_is_reported_against_its_arithmetic_twin(
    heat_case: tuple,
) -> None:
    """A second control, measured and reported rather than claimed.

    Albany's ``CellAverage`` is weight-normalised, ``sum_q w_q f_q / sum_q w_q``. An arithmetic mean
    over quadrature points is the natural wrong version, so the honest question is whether this
    fixture can tell them apart — and the answer is a finding either way, which is why it is
    reported as a number instead of asserted as a discriminator it may not be.

    A wedge's quadrature weights differ only through ``|det J|``, so on a mesh of near-prismatic
    columns the two averages can coincide to many digits. Where they do, this row records that the
    weighted form is unverified on this fixture rather than letting the fidelity row's pass imply
    otherwise (a recorded explanation of why a gate passes is a coverage claim).

    Measured: the separation is **3.14e-04**, so this fixture is discriminating and the weighted
    form is verified here — an arithmetic mean would have failed the fidelity row above (3.14e-04
    against its 1e-6 band) by two orders. The wedges are not prismatic enough to hide it, which is a
    property of MISMIP+'s sloping surface rather than luck; a flat-slab fixture would need this
    stated the other way.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    w = root_and_the_weighted_average(heat_case)

    # The arithmetic twin: same QP dissipation, unweighted mean.
    arithmetic = arithmetic_twin(w)
    scale = max(float(np.abs(w.weighted).max()), 1e-300)
    sep = float(np.abs(w.weighted - arithmetic).max() / scale)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_heating_average_control_{_BUNDLE}.npz"),
        weighted=w.weighted,
        arithmetic=arithmetic,
        separation=np.array([sep]),
    )
    verdict = "DISCRIMINATING" if sep > 1.0e-6 else "NOT discriminating on this fixture"
    print(
        f"\nweighted-vs-arithmetic cell average: relative separation {sep:.6e} — {verdict}. "
        f"({w.weighted.size} elements)"
    )
    # The only assertion is that both forms are live and finite: the separation is
    # the finding, and asserting a floor on it would be asserting a property of
    # the fixture's geometry rather than of the code.
    assert np.isfinite(w.weighted).all() and np.isfinite(arithmetic).all()
    assert float(np.abs(w.weighted).max()) > 0.0 and float(np.abs(arithmetic).max()) > 0.0


def test_fo_basal_friction_flux_matches_malis_own(heat_case: tuple) -> None:
    """The second export.

    ``basalFrictionFlux``, and it took three conventions that a physics reading alone would not have
    produced. All three were settled by measurement against MALI's own banked field, which is why
    they are recorded as numbers rather than as an account of the units.

    | convention | wrong version reads | right version | |---|---|---| | beta at the basal node
    (``Interface.cpp:516-521`` exports a nodal field) | — | — | | the gate is the nodal flotation
    boolean | **1098** cells | **218** = MALI's | | beta is kPa-based; MALI's ``betaSolve`` is Pa |
    2.647558e-05 | 2.647558e-02 |

    the 1000 is the one that matters methodologically. It presented as a perfect factor of 1000 with
    an IDENTICAL mantissa, which is the signature of a unit error and not of a physics error — and
    the source confirms it rather than the arithmetic: ``Interface.cpp:812-816`` converts MPAS's
    ``A`` "from [k^-1 kPa^-n yr^-1] to [Pa^-n s^-1]" and ``ViscosityFO_Def.hpp:69`` scales back
    internally, so every stress-dimensioned quantity in the kernel carries kPa. FO reproduces
    Albany's residual entry-by-entry, so it inherits kPa by construction. This is the same class as
    the recorded stiffness m/s-vs-m/yr and SECONDS_PER_YEAR finds, and the third instance in this
    module.

    Measured after all three: **2.837904e-08** relative over the full field, with the support
    IDENTICAL (218/218).

    Both controls are real discriminators and both are asserted, because a single agreement number
    cannot distinguish "three conventions right" from "two wrong ones cancelling".

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    be, hh, _ref, ref_fric = heat_case
    ours = np.asarray(hh["basal_friction_flux"])
    scale = max(float(np.abs(ref_fric).max()), 1e-300)
    rel = float(np.abs(ours - ref_fric).max() / scale)
    supp_ours, supp_mali = ours != 0.0, ref_fric != 0.0

    # Control A: drop the flotation gate -> the support blows out.
    ug = _the_ungated_friction_flux(be)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_friction_flux_vs_mali_{_BUNDLE}.npz"),
        ours=ours,
        mali=ref_fric,
        ungated=ug.ungated_cells,
        rel=np.array([rel]),
        n_support_ours=np.array([int(supp_ours.sum())]),
        n_support_mali=np.array([int(supp_mali.sum())]),
        n_support_ungated=np.array([ug.n_ungated]),
    )
    print(
        f"\nFO basal friction flux [{_BUNDLE}]: rel {rel:.6e}; support ours "
        f"{int(supp_ours.sum())} / mali {int(supp_mali.sum())} / UNGATED control {ug.n_ungated}; "
        f"max ours {ours.max():.6e} vs mali {ref_fric.max():.6e}"
    )

    # Coverage: MALI's own field must be live, or this compares zeros.
    assert int(supp_mali.sum()) >= 100, (
        f"MALI's basalFrictionFlux is live on only {int(supp_mali.sum())} cells — too few to "
        "exercise the traction law, so agreement would be agreement about zeros"
    )
    # Control A, before the verdict it justifies.
    assert ug.n_ungated > 3 * int(supp_mali.sum()), (
        f"removing the flotation gate changes the support from {int(supp_mali.sum())} to only "
        f"{ug.n_ungated} cells — the gate is doing nothing measurable on this fixture, so this "
        "row cannot tell a correct grounded set from an absent one"
    )
    # Control B: the kPa->Pa factor. Its absence is a clean 1000x, so assert the
    # separation rather than trusting that a units slip would show up in `rel`.
    assert abs(float(np.abs(ours / 1000.0 - ref_fric).max() / scale) - 1.0) < 1.0e-2, (
        "dividing our flux by 1000 does NOT read as a ~100% error against MALI, so the "
        "kPa->Pa factor is not what makes these agree and the docstring's account is wrong"
    )
    # The verdict: support first (a structural claim), then values.
    assert np.array_equal(supp_ours, supp_mali), (
        f"support differs: ours {int(supp_ours.sum())} cells, MALI {int(supp_mali.sum())}, "
        f"{int((supp_ours != supp_mali).sum())} disagreeing. The grounded set is a STRUCTURAL "
        "claim and a tolerance cannot excuse it"
    )
    assert rel <= _EXPECT["rel_band"], (
        f"FO's basal friction flux differs from MALI's own by {rel:.6e} (> "
        f"{_EXPECT['rel_band']:.0e}) on identical support — check the nodal-vs-QP beta "
        "evaluation, the kPa->Pa factor, and the power-law exponent/regularization"
    )


def _the_ungated_friction_flux(be: "FOBackend") -> types.SimpleNamespace:
    """The basal friction flux without its gate, summed onto cells.

    Args:
        be: The solved backend.

    Returns:
        ``n_ungated``, ``ungated_cells``, by name.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo.assembly import fo_basal_friction_flux_nodes

    lin = be.lin
    grid, ffields, fg, u_star = (
        cast("dict[Any, Any]", lin)["grid"],
        cast("dict[Any, Any]", lin)["ffields"],
        cast("dict[Any, Any]", lin)["fg"],
        cast("dict[Any, Any]", lin)["u"],
    )
    b_nodes = np.flatnonzero(np.asarray(fg.node_level) == 0)
    ungated = np.asarray(
        fo_basal_friction_flux_nodes(
            jnp.asarray(u_star),
            grid,
            ffields,
            b_nodes,
            # Nothing floats: flotation is `(rho_i/rho_o) H <= sea_level - bed`, so a
            # very negative sea level fails it everywhere. (+1e12 was the first
            # attempt and does the opposite — everything floats and the support goes
            # to 0, which the control caught as 'the gate does nothing' rather than
            # silently reading as a pass.)
            sea_level=-1.0e12,
            dirichlet_values=ffields.get("dirichlet_values"),
        )
    )
    n_cells = int(be.static.h_file.size)
    ungated_cells = np.zeros(n_cells)
    ungated_cells[np.asarray(fg.node_cell)[b_nodes]] = ungated
    n_ungated = int((ungated_cells != 0.0).sum())
    return types.SimpleNamespace(n_ungated=n_ungated, ungated_cells=ungated_cells)


def test_the_installed_state_is_recognised_by_MEMORY_and_the_served_verdict_is_ONE(
    heat_case: tuple,
) -> None:
    """The served heating commands' frame, gated where it bit.

    The served `dissipation` and `dissipation_u_vjp` commands decide whether a worker resolves the
    grid and the fields from what it holds or from the payload. The production head hands the export
    the linearization's grid, not the context's `self.grid` object (a wrapper replaced along the
    way, the same arrays), and a `MappingProxyType` over read-only views of the installed field
    arrays; identity is false on both, so unrecognised, every production export ships a 34.5 MB grid
    and ~27 MB of fields to fifteen workers. A worker that takes the fields from what it holds
    (`fields_installed`) and the grid from the payload mixes two frames in one call: a released
    worker's cover-sized `temperature_el` is indexed by global ids,
    `IndexError: index 47282 is out of bounds for axis 0 with size 47265` at np=16, which an np=2
    served gate does not see because its head path keeps grid identity.

    Three clauses. (1) A `dataclasses.replace`d grid (same arrays, new wrapper) and a proxy of
    read-only views of the installed fields are recognised as installed; (2) the negative controls:
    a grid whose coordinates are a copy (same values, other memory) and a field dict with one copied
    array are not; the recognition is by memory, never by value; (3) the verdict the served command
    carries is one flag for both (`same_grid == same_fields`), so a worker can never mix its frames.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    import dataclasses
    import types

    be, _heat, _ref, _ref_fric = heat_case
    ctx, lin = be.ctx, be.lin
    grid, ff = lin["grid"], lin["ffields"]
    # (1) recognised
    assert ctx.grid_installed(grid), "the linearization's grid is not recognised as installed"
    twin = dataclasses.replace(grid)
    assert twin is not ctx.grid and ctx.grid_installed(twin), "a replaced wrapper is not recognised"
    proxy = types.MappingProxyType(
        {k: (v.view() if isinstance(v, np.ndarray) else v) for k, v in dict(ff).items()}
    )
    assert ctx.fields_installed(proxy), "a proxy of views of the installed fields is not recognised"
    assert isinstance(ff, types.MappingProxyType), (
        "fixture: the linearization no longer hands a proxy"
    )
    # (2) the negative controls — same values, other memory
    other = _assert_a_copied_array_breaks_recognition(ctx, ff, grid)
    # (3) one verdict: the flags the command carries are computed together
    held_yes = bool(ctx.grid_installed(twin) and ctx.fields_installed(proxy))
    held_no = bool(ctx.grid_installed(other) and ctx.fields_installed(proxy))
    assert held_yes and not held_no
    src = open(cast("str", __import__("jaxmali.solver.fo.solve", fromlist=["x"]).__file__)).read()
    # each flag bound to the one `held`, in both commands (the heating u-pullback's meta carries a
    # third key, `7f097af2`, so it is not a one-line dict)
    assert src.count('"same_grid": held') == 2 and src.count('"same_fields": held') == 2, (
        "the two served commands must carry ONE verdict for the grid and the fields"
    )


def _assert_a_copied_array_breaks_recognition(
    ctx: "FOSolveContext", ff: Mapping, grid: "FOGrid"
) -> "FOGrid":
    """Assert a grid or a field copied in memory is not recognised as installed.

    Args:
        ctx: The solve context.
        ff: The installed fields.
        grid: The installed grid.

    Returns:
        ``other``.
    """
    import dataclasses

    other = dataclasses.replace(grid, coords=np.array(grid.coords, copy=True))
    assert np.array_equal(other.coords, grid.coords), "the control did not preserve the values"
    assert not ctx.grid_installed(cast("FOGrid | None", other)), (
        "a grid with copied coordinates was recognised as installed"
    )
    d = dict(ff)
    k0 = sorted(k for k in d if isinstance(d[k], np.ndarray) and k != "dirichlet_values")[0]
    d[k0] = np.array(d[k0], copy=True)
    assert np.array_equal(d[k0], ff[k0])
    assert not ctx.fields_installed(d), (
        f"a field dict with a copied {k0!r} was recognised as installed"
    )
    return other


def test_the_production_heating_export_is_the_installed_states_compiled_cover_walk(
    heat_case: tuple,
) -> None:
    """Check the installed state's heating export is its compiled cover walk.

    `FOSolveContext.dissipation_elements` on the installed state runs one compiled program per
    structure over this rank's cover, reading the install's QP geometry table in place, and selects
    the owned rows after.

    Why it exists. Called eagerly on the owned subgrid, `fo_dissipation_elements` is a fresh closure
    traced and re-dispatched per call, the geometry rebuilt in every block while `geom` holds the
    same table resident: 2.83 s per call on a production arm against 0.78 s for the same kernel
    jitted, and at rank 0's shape on one core 1.93 s eager against 1.14 s jitted. Every other
    heating row drives the kernel function directly, so this row gates the call.

    Four clauses, each with the count that makes it falsifiable:

    1. the production call (installed objects, recognised by identity, exactly what `heating()`
       passes) takes the compiled path, and a second call is a memo hit (the same executable
       object);
    2. its output equals the general eager owned walk (`installed=False`, the graph every banked
       heating digest was made with) inside 100x the eager-vs-jit control measured in-row on the
       plain kernel, the fusion class the partition row is gated with; the control is asserted
       nonzero so the band is derived, not picked;
    3. the compiled program's declared scratch (`temp_size_in_bytes`) is under half the table it
       reads: the instrument that proves this spelling does not materialise the table (a whole-table
       copy can hide in a construct that looks blocked);
    4. the two counts the partition rows read: walked is the cover and owned the contribution, equal
       at np=1, where this row runs, and the scaling row holds the partition of unity on owned at
       np = 1/2/4/8.

    Args:
        heat_case: The FO solve and MALI's banked heating.
    """
    st = _the_installed_state(heat_case)
    cw = _the_compiled_cover_walk(st)

    # (2) the general eager owned walk, and the in-row control
    rf = _the_uninstalled_export_and_the_jit_floor(cw, st)
    band = 100.0 * rf.jit_rel
    rel = float(np.linalg.norm(cw.fast - rf.slow)) / rf.nrm
    n_diff = int((cw.fast != rf.slow).sum())
    # (3) the declared scratch against the table
    table_b = int(st.ctx.geom[0].size + st.ctx.geom[1].size) * 8
    temp_b = int(cw.memo[2])
    print(
        f"\n  INSTALLED HEATING EXPORT [{_BUNDLE}]: {cw.n_elems} elements, walked {cw.walked} / "
        f"owned "
        f"{cw.owned}; compiled vs eager owned walk: {n_diff} elements differ, L2-relative "
        f"{rel:.3e} against a band {band:.3e} = 100x the eager-vs-jit control {rf.jit_rel:.3e}; "
        f"XLA scratch {temp_b / 1e6:.1f} MB (the table is {table_b / 1e6:.1f} MB; the same "
        f"kernel with the geometry rebuilt per block declares {rf.plain_temp_b / 1e6:.1f} MB)"
    )
    assert rel <= band, (
        f"the compiled cover walk differs from the eager owned walk by {rel:.6e} "
        f"(> {band:.6e}, {n_diff} of {cw.n_elems} elements, max |diff| "
        f"{np.abs(cw.fast - rf.slow).max():.6e}) — this is no longer the fusion class"
    )
    # (3) the scratch is one block'S slice of the table plus the block'S quadrature temporaries,
    # never the table. `map_elements` reads each block's operands with a `dynamic_slice`, which
    # XLA:CPU materialises for that block — so the compiled program is allowed one block's rows of
    # the table over the rebuild-per-block program, and a whole-table copy (a prefix-slice shape)
    # sits above that by the rest of the table. At this deck the shipped clamp admits the whole mesh
    # in one block (20,000 of 20,160), which makes "one block" and "the whole table" the same number
    # — an instrument that could not fail — so the clause is taken at a block of n_elems // 8, where
    # the two differ by 8x, and the shipped block is restored with the memo cleared. Measured at
    # production shape (68,375-element cover, n_qp 80, one core): with the table the program
    # declares 150.6 MB against 209.4 MB rebuilding the geometry, and 33.7 against 38.2 at block
    # 512.
    _assert_the_temporaries_scale_with_the_block(cw, rf, st, table_b)
    # (4) the counts at np=1: the cover is the owned set is the mesh
    assert cw.walked == cw.owned == cw.n_elems, (cw.walked, cw.owned, cw.n_elems)


def _assert_the_temporaries_scale_with_the_block(
    cw: types.SimpleNamespace, rf: types.SimpleNamespace, st: types.SimpleNamespace, table_b: int
) -> None:
    """Assert the compiled walk's temporaries scale with the block, not with the mesh.

    Args:
        cw: The compiled walk.
        rf: The uninstalled export and the jit floor.
        st: The installed state.
        table_b: The QP geometry table's bytes.
    """
    from jaxmali.solver.fo import assembly as _asm

    n_qp = int(np.asarray(_asm.VOLUME_RULES[st.grid.cub_vert_deg][0]).shape[0])
    orig_block = _asm.DISSIPATION_BLOCK
    try:
        _asm.DISSIPATION_BLOCK = max(1, cw.n_elems // 8)
        blk = _asm.dissipation_block(n_qp)
        assert -(-cw.n_elems // blk) >= 4, f"block {blk} leaves too few blocks to discriminate"
        slice_b = min(blk, cw.n_elems) * n_qp * (18 + 1) * 8
        assert table_b >= 4 * slice_b, (
            f"one block's slice ({slice_b / 1e6:.1f} MB) is not separable from the table "
            f"({table_b / 1e6:.1f} MB) — the clause cannot fail"
        )
        st.ctx.diss_fwd = None
        _ = np.asarray(st.ctx.dissipation_elements(st.u, st.grid, st.ff))
        temp_small_b = int(st.ctx.diss_fwd[2])
        plain_small_b = int(
            cast(
                "Any",
                jax.jit(lambda uu: _asm.fo_dissipation_elements(uu, st.grid, st.ff, **rf.kw))
                .lower(jnp.asarray(st.u))
                .compile()
                .memory_analysis(),
            ).temp_size_in_bytes
        )
    finally:
        _asm.DISSIPATION_BLOCK = orig_block
        st.ctx.diss_fwd = None
    print(
        f"  at block {blk} ({-(-cw.n_elems // blk)} blocks): scratch {temp_small_b / 1e6:.1f} MB "
        f"against {plain_small_b / 1e6:.1f} MB rebuilding the geometry, one block's table "
        f"slice {slice_b / 1e6:.1f} MB, the table {table_b / 1e6:.1f} MB"
    )
    if temp_small_b >= 0:
        assert temp_small_b <= plain_small_b + int(1.5 * slice_b), (
            f"the compiled export declares {temp_small_b / 1e6:.1f} MB of scratch against "
            f"{plain_small_b / 1e6:.1f} MB for the same kernel rebuilding its geometry plus "
            f"one block's slice {slice_b / 1e6:.1f} MB — the {table_b / 1e6:.1f} MB table is "
            "being materialised rather than read one block at a time (the "
            "prefix-slice copy, the +1.1 GiB)"
        )


def _the_uninstalled_export_and_the_jit_floor(
    cw: types.SimpleNamespace, st: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The payload walk's export, the plain kernel's and the jit control's floor.

    Args:
        cw: The compiled walk.
        st: The installed state.

    Returns:
        ``jit_rel``, ``kw``, ``nrm``, ``plain_temp_b``, ``slow``, by name.
    """
    from jaxmali.solver.fo import assembly as _asm

    slow = np.asarray(st.ctx.dissipation_elements(st.u, st.grid, st.ff, installed=False))
    assert slow.shape == cw.fast.shape == (cw.n_elems,), (cw.fast.shape, slow.shape)
    assert np.any(slow != 0.0), "the dissipation is all zeros — the row cannot fail"
    kw = dict(dirichlet_values=st.ff.get("dirichlet_values"), coords=jnp.asarray(st.grid.coords))
    plain = np.asarray(_asm.fo_dissipation_elements(jnp.asarray(st.u), st.grid, st.ff, **kw))
    ctrl_jit = jax.jit(lambda uu: _asm.fo_dissipation_elements(uu, st.grid, st.ff, **kw))
    ctrl = np.asarray(ctrl_jit(jnp.asarray(st.u)))
    # the same kernel compiled without the table (the geometry rebuilt per block): its
    # declared scratch is the yardstick for clause 3 — a program that materialised the
    # table would carry the table on top of what this one carries
    plain_temp_b = int(
        cast(
            "Any", ctrl_jit.lower(jnp.asarray(st.u)).compile().memory_analysis()
        ).temp_size_in_bytes
    )
    nrm = float(np.linalg.norm(plain))
    jit_rel = float(np.linalg.norm(ctrl - plain)) / nrm
    assert jit_rel > 0.0, (
        "the eager-vs-jit control is EXACTLY zero — it demonstrates nothing, so the band "
        "below would be a picked number wearing a derivation"
    )
    return types.SimpleNamespace(
        jit_rel=jit_rel, kw=kw, nrm=nrm, plain_temp_b=plain_temp_b, slow=slow
    )


def _the_compiled_cover_walk(st: types.SimpleNamespace) -> types.SimpleNamespace:
    """The installed state's compiled cover walk, called twice, and its census.

    Args:
        st: The installed state.

    Returns:
        ``fast``, ``memo``, ``n_elems``, ``owned``, ``walked``, by name.
    """
    n_elems = int(np.asarray(st.grid.conn).shape[0])

    # (1) the production call, then the hit
    fast = np.asarray(st.ctx.dissipation_elements(st.u, st.grid, st.ff))
    memo = getattr(st.ctx, "diss_fwd", None)
    assert memo is not None, "the installed call did not take the compiled path"
    walked, owned = int(st.ctx.diss_elems_walked), int(st.ctx.diss_elems_owned)
    fast2 = np.asarray(st.ctx.dissipation_elements(st.u, st.grid, st.ff))
    assert st.ctx.diss_fwd[1] is memo[1], "a second call at the same structure recompiled"
    assert np.array_equal(fast, fast2), "the compiled export is not deterministic call to call"
    return types.SimpleNamespace(fast=fast, memo=memo, n_elems=n_elems, owned=owned, walked=walked)


def _the_installed_state(heat_case: tuple) -> types.SimpleNamespace:
    """The installed state's context, grid, fields and velocity, asserted installed.

    Args:
        heat_case: The FO solve and MALI's banked heating.

    Returns:
        ``ctx``, ``ff``, ``grid``, ``u``, by name.
    """
    be, _heat, _ref, _ref_fric = heat_case
    ctx, lin = be.ctx, be.lin
    grid, ff = lin["grid"], lin["ffields"]
    u = np.asarray(lin["u"], dtype=np.float64)
    # `lin["ffields"]` is a MappingProxyType over the installed dict — the container
    # is never the installed object, its values are; that is exactly the production
    # call's shape, and the recognition is by value identity (`fields_installed`)
    assert grid is ctx.grid and ctx.fields_installed(ff), (
        "fixture: the linearization's grid/fields are not the installed objects, so the "
        "production call's identity recognition cannot be exercised here"
    )
    assert ff is not ctx.install_refs[0], (
        "fixture: the fields ARE the installed container — the production shape (a proxy "
        "over it) is not being exercised"
    )
    assert ctx.geom is not None, "fixture: no QP geometry table is installed"
    return types.SimpleNamespace(ctx=ctx, ff=ff, grid=grid, u=u)


def test_the_HEATING_EXPORT_at_a_RE_SOLVED_state_is_the_first_solves_under_the_DECLARED_verdict(
    heat_case: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The heating export as A function of (state, ROOT).

    `dissipation_elements` recognises the installed state by array memory against the context's grid
    object, and a construct at an unchanged structure returns a fresh grid while the context keeps
    the previous one (no rebind, `FOBackend.construct`). So a state re-solved there fails the grid's
    half and the export takes the payload walk, whose fusion rounds differently from the installed
    cover walk: on the production case at np = 16 a tangent walk's re-solve of the startup state
    moved `heat_dissipation` at one root.

    Last in the file: it re-solves the module's backend. Four clauses:

    1. the re-solve is the fixture's state with no context build or rebind, and its root is the
       first solve's bitwise;
    2. the control: the linearization's grid is not the context's object and fails the memory test,
       and under the default verdict (`identity`) the export moves against the first solve's — the
       row can fail;
    3. under `declared` (`FOBackend.heating()` declares its state installed, by the head's own
       invariant) the export is the first solve's, bitwise, on all three outputs;
    4. the basal flux, computed on the head and not by the export, is equal under both.

    Args:
        heat_case: The FO solve and MALI's banked heating.
        monkeypatch: Sets the heating verdict.
    """
    be, heat0, _ref, _ref_fric = heat_case
    u0 = np.array(be.lin["u"], dtype=np.float64)
    builds = be.n_context_builds
    rebinds = be.n_lateral_rebinds + be.n_operator_moves
    # seeded with the first solve's own root, so SNES takes no step and the root is the first's
    # bit for bit, while the head constructs the state afresh, exactly the re-solve's path
    be.solve({}, seed=be.last_seed)
    # clause 1: no build or rebind, and the first solve's root
    assert be.n_context_builds == builds and be.n_lateral_rebinds + be.n_operator_moves == rebinds
    assert int(be.solve_log[-1].get("newton", -1)) == 0, be.solve_log[-1].get("newton")
    assert np.array_equal(np.asarray(be.lin["u"]), u0), "the re-solve's root moved"
    # clause 2: the control
    grid = be.lin["grid"]
    assert grid is not be.ctx.grid and not be.ctx.grid_installed(grid), (
        "fixture: the re-solved state's grid is still recognised by memory, so the row cannot "
        "show the verdict's history"
    )
    monkeypatch.setenv("JAXMALI_FO_HEATING_VERDICT", "identity")
    h_default = be.heating()
    moved = sorted(k for k in heat0 if not np.array_equal(h_default[k], heat0[k]))
    assert "heat_dissipation" in moved, (
        f"the control: the default verdict did not move the export at the re-solved state ({moved})"
    )
    # clause 3: the declared verdict
    monkeypatch.setenv("JAXMALI_FO_HEATING_VERDICT", "declared")
    h_declared = be.heating()
    for k in heat0:
        assert np.array_equal(h_declared[k], heat0[k]), f"{k} moved under the declared verdict"
    # clause 4: the basal flux is equal under both verdicts
    assert np.array_equal(h_default["basal_friction_flux"], heat0["basal_friction_flux"])
    print(f"\n  re-solved state: default verdict moved {moved}; declared bitwise the first solve's")
