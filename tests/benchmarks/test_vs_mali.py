"""Benchmarks against real MALI runs: MALI is the reference.

Data-gated: requires MALI reference data staged locally; set JAXMALI_REFERENCE_DIR to enable. The
suite's bundles are read through the ``suite_bundle`` fixture, beside the original
``mali-smoke-test`` bundle.

The machinery check uses ``dome_2000m_fo_smoke_test_longrun``: a 51-record annual trajectory of the
grounded flat-bed dome (fixed dt = 1 yr, sfcMassBal = 0, 'fo' upwind advection: our scheme). MALI
advects layer-by-layer then sums; our step transports the sigma-weighted column. Wherever a column's
layer velocities share sign the two are algebraically identical, so step errors start at machine
precision and grow only from mixed-sign columns near the margin. Measured: first step 2.3e-13 m;
worst single step 5.9e-4 m on ~700 m ice; 50-year rollout 8.1e-4 m with volume matching globalStats
to 8e-15 relative. Velocity-node fidelity itself is covered in tests/integration (solver-gated);
here the solver is MALI's own recorded output, isolating transport.

Each row holds one comparison and calls its check, which the modules beside this one hold by
subject: global statistics and the transport machinery (`vs_mali_global`), the mass-balance fluxes
(`vs_mali_fluxes`), the ISMIP6 melt law (`vs_mali_melt_law`), thickness transport
(`vs_mali_transport`), the thermal step's events (`vs_mali_thermal`), the composed temperature
step (`vs_mali_temperature`) and the cold start's drained melt (`vs_mali_cold_start`); what several
share is in `vs_mali_common`.
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import pytest
import xarray as xr
from vs_mali_cold_start import check_drained
from vs_mali_common import ISMIP6_LAW_FIXTURES, REFERENCE_DIR
from vs_mali_fluxes import check_applied_smb, check_gbmb, check_ismip6_flux, check_mismip
from vs_mali_global import (
    check_budget,
    check_restore,
    check_rollout,
    check_single_steps,
    check_trajectory,
)
from vs_mali_melt_law import check_law_applied, law_fixture
from vs_mali_temperature import check_first
from vs_mali_thermal import check_film, check_sliver
from vs_mali_transport import check_book, check_layered, check_thermal_off, check_upwind

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map, load_mpas_mesh

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.mesh.mesh import Mesh

pytestmark = pytest.mark.benchmark


LONGRUN_BUNDLE = "dome_2000m_fo_smoke_test_longrun"


LONGRUN_RUN_DIR = "landice/dome/2000m/fo_smoke_test/run_step"


@pytest.mark.skipif(REFERENCE_DIR is None, reason="JAXMALI_REFERENCE_DIR not set")
def test_reference_data_present() -> None:
    """The reference directory the rows read exists."""
    assert os.path.isdir(cast("str", REFERENCE_DIR))


@pytest.fixture(scope="module")
def longrun(suite_bundle: Callable[[str], str]) -> "tuple[str, Mesh, jax.Array, jax.Array]":
    """MALI's dome longrun, read once for the module's rows.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.

    Returns:
        The run directory, the mesh, MALI's per-step depth-averaged velocity (m/yr, per edge) and
        MALI's thickness records.
    """
    run = os.path.join(suite_bundle(LONGRUN_BUNDLE), *LONGRUN_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as grid:
        fractions = grid["layerThicknessFractions"].values.squeeze()
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        thickness = jnp.asarray(ds["thickness"].values)  # (T, nCells)
        u_iface = cast(
            "Any",
            edge_field_on_mesh(
                ds["normalVelocity"], file_edge_map(os.path.join(run, "landice_grid.nc"))
            ),
        ).values
    u_layer = 0.5 * (u_iface[:, :, :-1] + u_iface[:, :, 1:])
    u_bar = jnp.asarray((u_layer @ fractions) * SECONDS_PER_YEAR)  # (T, n_edges) m/yr
    return run, mesh, u_bar, thickness


def test_machinery_single_steps_vs_mali(longrun: "tuple[str, Mesh, jax.Array, jax.Array]") -> None:
    """A single transport step from each MALI thickness record lands on MALI's next record.

    H_{k+1} = our_step(H_k, u_k^MALI): record k's velocity is the one MALI's lagged scheme
    advects with in step k+1.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    check_single_steps(longrun)


def test_machinery_rollout_and_global_stats(
    longrun: "tuple[str, Mesh, jax.Array, jax.Array]",
) -> None:
    """A 50-year rollout on MALI's velocities reproduces MALI's thickness and volume series.

    50-year rollout from H_0, MALI velocities in the loop's velocity slot; final
    thickness vs MALI's and volume series vs MALI's own globalStats.nc.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    check_rollout(longrun)


def test_trajectory_observable_reproduces_global_stats(
    longrun: "tuple[str, Mesh, jax.Array, jax.Array]",
) -> None:
    """The trajectory observable of `forward` reproduces MALI's ``globalStats`` series.

    ``forward()``'s caller-supplied trajectory observable reproduces MALI's own globalStats
    series on the longrun bundle. The recorded MALI velocity enters as a t-indexed process:
    composing it needs no edit to ``forward()``, which is the composability this row gates.

    Args:
        longrun: MALI's dome longrun: its run directory, mesh, per-step depth-averaged velocity and
            thickness records.
    """
    check_trajectory(longrun)


def test_restore_flux_reproduces_total_calving_flux(suite_bundle: Callable[[str], str]) -> None:
    """The restore process's removed volume reproduces MALI's ``totalCalvingFlux`` series.

    The trajectory gate's flux half: our per-step
    removed volume (continuity + restore driven by MALI's own recorded state
    and velocities, machinery-check style) against MALI's totalCalvingFlux
    series — pure restoration under calving='none'. Includes
    the zero/non-zero pattern's non-zero side for the amplitude: the removal
    is differentiable in the forcing-class amplitude with a positive gradient.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    check_restore(suite_bundle)


def test_mismip_bmb_flux_reproduces_global_stats(suite_bundle: Callable[[str], str]) -> None:
    """The 'mismip' melt law's flux reproduces MALI's ``totalFloatingBasalMassBal`` series.

    Machinery gate for the 'mismip' law (the Ice1r protocol melt, not production physics: green
    here validates the closure shape and the autodiff path; the 'ismip6' rows below gate the
    production law). Our melt field at MALI's own recorded states, integrated, against MALI's
    totalFloatingBasalMassBal series.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    check_mismip(suite_bundle)


def test_applied_smb_flux_reproduces_global_stats(suite_bundle: Callable[[str], str]) -> None:
    """Our applied SMB, capped as MALI caps it, reproduces MALI's ``totalSfcMassBal`` series.

    The ablation cap's flux gate: our applied SMB (the application mask plus ablation capping,
    evaluated machinery-style at MALI's own states) against MALI's totalSfcMassBal series on the
    2 km bundle whose sentinel boundary cells (-100 kg/m2/s on 195 bare cells) make capping
    load-bearing. The positive 12.9 Gt/yr total is itself evidence MALI clips them; uncapped
    application read -3.5e6 m thickness in the coverage probe.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    check_applied_smb(suite_bundle)


@pytest.mark.parametrize("fixture", sorted(ISMIP6_LAW_FIXTURES))
def test_ismip6_bmb_law_matches_mali_at_the_production_configuration(fixture: str) -> None:
    """Our ISMIP6 melt law is MALI's per cell at the production configuration.

    Our ISMIP6 quadratic-TF melt against MALI's own ``floatingBasalMassBalApplied``, per cell, at
    the production case's configuration: 16 basins, a per-cell ``deltaT``, real bathymetry, and
    MALI's own 30-record flux stream. 0 solves.

    Why it exists beside :func:`test_ismip6_bmb_flux_reproduces_global_stats`, which gates the same
    law against the same field. That row runs on an authored single-basin mismipplus fixture with a
    scalar ``deltaT`` and ``gamma0``. A gate's configuration is part of its coverage, and a
    one-basin fixture **cannot fail** on a per-basin coefficient indexing defect: the basin-mean TF
    is then the global mean and ``deltaT[basin]`` is a constant, so a wrong gather returns the right
    number. The production case carries 16 distinct ``deltaT`` values, which is the axis this row
    adds.

    The comparison on the production case is law-to-applied and that is stated, not glossed: its raw
    ``floatingBasalMassBal`` is not in its authored output stream, so the reference is the applied
    field and the melt-out cells where the two differ by design are excluded by thickness and
    reported.

    Coverage, asserted before any comparison: enough basins that the per-basin path can fail, enough
    active cells that the row is not measuring a corner, and the excluded (melt-out) set bounded so
    the exclusion cannot become the gate.

    The fixture is the row's ARGUMENT: the law and its coefficients from the case's own streams,
    MALI's per-step applied melt and the state each step started from (the previous record's
    thickness; MALI's start state for the first), and the RECORD in force at each step from the
    forcing-stream rule (`test_forcing_streams_vs_mali.rule_records`: the initial read for step 1,
    the record the scan leaves after step k for step k+1). Its negative controls, each shown red
    with the injection asserted to have landed: a recurring TF held at its first record.

    Args:
        fixture: The law fixture's name, a key of `ISMIP6_LAW_FIXTURES`.
    """
    paths, case = law_fixture(fixture)
    check_law_applied(case, paths, fixture)


def test_ismip6_bmb_flux_reproduces_global_stats(suite_bundle: Callable[[str], str]) -> None:
    """The ISMIP6 melt law's flux reproduces MALI's series on the single-basin fixture.

    Production-law gate: the ismip6 quadratic-TF melt (the production case's -1288 Gt/yr term) on
    the authored single-basin gradient-TF fixture. Consumption is proven analytically: the t0 record
    must match the law evaluated on the authored fields (Registry-conformant names can be present
    and ignored; agreement cannot). The basin-mean-vs-local margin is asserted so the nonlocal path
    can actually fail here.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    check_ismip6_flux(suite_bundle)


def test_the_upwind_flux_operator_is_malis_own_per_edge_at_the_production_configuration() -> None:
    """Our upwind edge flux is MALI's per-layer sum on every edge of the production run.

    Our depth-averaged upwind edge flux against MALI's own per-layer sum, **per edge**, on MALI's
    own thickness and its own ``normalVelocity``, at every annual instant of the production case's
    15-year run. 0 solves, no container.

    Why it exists. Neither a source read nor a domain aggregate is the statement "our upwind flux
    matches MALI's": a source read cannot see a units or indexing slip, and a domain aggregate (the
    per-layer-vs-depth-averaged gap is 0.003 % of total advective traffic) cannot see an error
    concentrated on the few dozen cells that decide grounded area. This row is the per-edge
    measurement, and it is what licenses reading a thickness divergence as source rather than
    transport.

    The comparison is EXACT by construction, and that is the point. MALI's flux is
    ``layerNormalVelocity(k) * dvEdge * layerThicknessEdge(k)`` summed over layers
    (``mpas_li_advection.F:1728``), with ``layerNormalVelocity(k) = 0.5*(normalVelocity(k) +
    normalVelocity(k+1))`` (``:1930``) and ``layerThicknessEdge(k) = max(s*h1(k), -s*h2(k))``,
    ``s = sign(1, layerNormalVelocity(k))`` (``mpas_li_time_integration_fe_rk.F:1546-1550``). Layer
    thickness is ``layerThicknessFractions(k) * thickness`` — the fractions are global constants, so
    on a column whose layer velocities share A sign the upwind donor is the same for every layer and
    the per-layer sum collapses algebraically onto ``u_bar * upwind(H) * dvEdge`` with
    ``u_bar = sum_k frac_k * u_k`` — which is ``continuity_step``'s flux verbatim. So same-sign
    edges must agree to roundoff, and any disagreement there is a real defect rather than a
    modelling difference.

    What it measures (all 16 annual instants):
    * same-sign edges — max |dflux| **2.8e-16 .. 4.3e-16 relative** to the largest edge flux, i.e.
      the identity holds;
    * mixed-sign edges — **0.177 % .. 0.190 %** of the 292,405 interior edges, carrying **0.0030 %
      .. 0.0041 %** of total |flux|, worst 8.6e-04 relative. Total |dflux| / total |flux| =
      **8e-7**.

    The mixed-sign residue is the same term this module's docstring measures on the dome (worst
    single step 5.9e-4 m); this row prices it at production scale, on a real grounding line, where
    the dome has none.

    Coverage, asserted (an instrument that cannot fail on its target is not evidence). Three ways
    this row could pass without measuring anything, all closed: (1) if no edge carried flux, (2) if
    no column were mixed-sign the identity would be trivial and the row could not distinguish "we
    reproduce MALI's per-layer rule" from "we reproduce it only where it cannot differ", and (3) if
    the upwind direction never flipped, a downwind implementation would pass. The negative control
    takes the downwind cell instead and asserts the same-sign row goes red — value-preserving in
    every other factor, so it isolates the donor choice alone.
    """
    check_upwind()


def test_malis_own_mass_budget_closes_and_names_every_nonzero_term() -> None:
    """MALI's mass budget closes, and its non-zero terms are the ones the model composes.

    The premise a source/sink sweep rests on: that MALI's own ``globalStats`` books a CLOSED
    budget at the production case, and that the set of terms it books non-zero is exactly the set
    our model composes. 0 solves, ~1 s.

    Why it is A gate and not A note. A sweep can say "no other term is dropped" only because MALI's
    seventeen mass-flux fields reduce to four non-zero ones whose sum reproduces its own volume
    change. That is a property of the staged reference run, not of our code, so it can go stale
    silently the day the reference is re-run at a different configuration, and every conclusion
    resting on it would go with it. Written as an assertion, a re-staged reference that turns on
    face melting or subglacial hydrology fails here, naming the field, instead of quietly widening
    what "complete" means.

    The terms are enumerated from the file, never from a hard-coded list: the candidate set is every
    variable whose ``units`` attribute is a mass flux, so a new budget field in a future MALI
    appears in the census rather than being skipped by a name that predates it. What is hard-coded
    is only the expectation — which four must be live and which must be dead — because that is the
    claim under test.

    Measured: closure residual **22.03 m3** over 15 years against terms of 1e13 (**3.3e-12**
    relative). Live: SMB +3.80728e+13, floating BMB −2.03583e+13, grounded BMB −5.11452e+11, calving
    +2.37800e+13. Dead, exactly zero: face melting, the four SGH water fluxes, channel melt,
    basal-melt input and external water input.

    Coverage asserted: the census must actually find the fields (a units-attribute rename would
    otherwise empty it and pass vacuously), every term expected live must be non-trivial against the
    volume change, and the closure is checked against the sum of terms rather than against zero — a
    budget of all-zero terms closes trivially and would say nothing.
    """
    check_budget()


def test_grounded_bmb_flux_reproduces_global_stats() -> None:
    """Our grounded basal melt is MALI's per record, per cell and by ice speed.

    The grounded basal melt against MALI's own ``groundedBasalMassBalApplied``, per record and
    per cell, at the production case's configuration.

    The module's other flux rows gate calving (``test_restore_flux_reproduces_total_calving_flux``),
    the mismip BMB, the applied SMB, the ISMIP6 BMB and the upwind operator; this row gates the
    grounded basal melt, MALI's ``config_thermal_calculate_bmb`` term (**-29.6 to -35.4 Gt/yr on the
    production case**).

    What it asserts, the third the clause a speed-dependent defect cannot pass:

    1. **The applied set**: our nonzero fraction of grounded cells against MALI's own **46.3 %**.
       MALI applies grounded melt to less than half its grounded cells; a missing PMP/flux switch
       shows up here as ~100 %.
    2. **The per-record domain total**, ours against MALI's.
    3. **The same comparison binned by ICE SPEED.** Both live terms in the basal energy budget —
       frictional heating (``beta |u_b|^2``) and the strain heating that drives the internal PMP
       capping — scale with speed, so any defect in either is speed-dependent. The domain total is
       dominated by the ~98 % of grounded cells slower than 100 m/yr: a booking defect (the drained
       internal melt scaled by ``rho_ice``) read 1.17x on it while the fast tail read **2.34x**, so
       a gate that only checked the total would have passed it at 6 % over and called it noise.

    What it cannot catch: it consumes a banked trajectory, so it measures our melt on our states
    rather than law-to-law on MALI's — a divergence in the trajectory itself reaches it as a melt
    difference. The law-to-law arm is ``test_temperature_evolution.py`` (7.2e-14 on
    ``groundedBasalMassBal``) and the booking arm is
    ``test_composable_step.py::test_the_drained_internal_melt_is_booked_the_way_MALI_books_it``.
    """
    check_gbmb()


def test_the_per_layer_vs_depth_averaged_thickness_step_is_bounded_over_the_whole_run() -> None:
    """The per-layer against the depth-averaged thickness step stays bounded over the run.

    The per-layer transport difference, priced in metres of thickness over 15 years: 0 solves,
    MALI's own states on both sides.

    MALI advects ``layerThickness(k)`` per layer and sums (``mpas_li_advection.F``,
    ``thickness = sum(layerThickness, 1)``); the depth-averaged form advects one column
    (``conservation/mass.continuity_step``). The sibling row above prices the difference per edge
    and finds it confined to the 0.177-0.190 % of edges whose layer velocities reverse sign with
    depth. That is the right measurement of the operator and the wrong unit for deciding whether the
    term matters: the acceptance is metres of thickness, and a relative flux residue of 8e-7 says
    nothing about how many metres it becomes when divergence is taken and fifteen steps are added
    up.

    So this row takes MALI's own annual state and MALI's own realised ``deltat``, runs both schemes
    for one step, and reports the per-cell difference — then adds the fifteen differences, which is
    the worst case a coherent bias could reach (the real trajectory re-linearises each step, so this
    over-states it).

    Measured on all 15 steps: per-step max **0.093 - 0.154 m**, 15-29 cells above 0.01 m, **zero
    cells above 1 m in any step**; coherently accumulated **1.93 m** worst cell (97878), 4 cells
    above 1 m, 28 above 0.1 m.

    It is ~2 m, three orders below the production case's 50 m acceptance band. The bands below are
    ratchets at ~3x the measurement, not targets: if this term ever grows, the assumption that H and
    T advect consistently (``energy.temperature_process``'s docstring) has stopped holding.

    Coverage, asserted, because the difference is identically zero on a same-sign domain: the row
    requires mixed-sign columns to exist and the measured difference to be nonzero. On a domain with
    no depth reversal this row would pass while measuring nothing, and it says so instead.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    check_layered()


def test_our_transport_step_reproduces_malis_own_per_cell_mass_book() -> None:
    """Our transport step reproduces MALI's own per-cell mass book over 15 steps.

    The transport step against MALI'S own books, per cell, 15 steps, 0 solves —
    and it is an external oracle rather than a re-implementation of MALI's rule.

    MALI's per-timestep stream carries everything needed to isolate the transport
    increment from its own arithmetic:

        dH_transport = H(t+dt) - H(t)
                       - (sfcMassBalApplied + groundedBasalMassBalApplied
                          + floatingBasalMassBalApplied) * dt / rho_i
                       + calvingThickness

    Every term on the right is MALI's own field, and the applied values are what
    survived its ablation capping, so the identity closes only if our reading of
    the whole mass step — sources, caps, units, and the calving/restore booking —
    is right. Nothing here is computed from our model except the left-hand side.

    The `ours` arm is the shipping process. `continuity_process` is composed the
    way `compose_from_config` composes it, with a zero source so that only
    transport moves, and driven by MALI's own `normalVelocity` at that record.
    A gate that called `advect_layers` inline would test this file's reading of
    MALI twice and the composed step zero times.

    Measured on all 15 annual steps (max |dH_transport| 171-322 m, so the
    agreement is not trivial):

    | form | worst error over 15 steps | cells > 0.01 m |
    |---|---|---|
    | **per-layer (MALI's, armed)** | **1.4e-12 m** | **0** |
    | depth-averaged | **1.5e-01 m** | 15-29 |

    eleven orders. The depth-averaged arm is kept in the row as the negative
    control: it is the same call with `layer_fractions` omitted, so it isolates
    the transport form alone and proves the row can fail.

    Coverage, asserted: mixed-sign columns must exist (without them the two forms
    are algebraically identical and the control cannot fire), the source must be
    inert (no cell may be clipped by the ablation cap, or the comparison is not a
    transport comparison), and `dH_transport` must be large somewhere (a domain
    at rest would pass for free).
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    check_book()


def test_the_THERMAL_OFF_composition_reproduces_malis_mass_book_on_MISMIP_plus_2km(
    suite_bundle: Callable[[str], str],
) -> None:
    """The composition without the thermal step against MALI's mass book on MISMIP+ 2 km.

    **The thermal-off divergence, DECLARED: an acceptance twin** (`fidelity`, 0 solves). MALI
    advects thickness per layer in every configuration (``fe_rk.F:1538-1556``, the upwind donor on
    ``sign(layerNormalVelocity(k))``; no option branches it); our composer arms the per-layer form
    only from the thermal dict (``model.py``'s composer), so a ``config_thermal_solver = 'none'``
    composition advects depth-AVERAGED. The production case's mass-book row above, on the MISMIP+
    2 km transient (thermal off, 10 levels, 1-year dt, 11 records): per step, on every cell iced at
    either end, MALI's own book ``H(k+1) − H(k) − sfcMassBal·dt/ρ`` against the composer's
    continuity (`compose_from_config` on the bundle's own config, zero source, MALI's state and
    layer velocities) at the bar **1e-9 m**.

    Measured: the explicit per-layer step **≤ 6.9e-13 m** on all 10 steps (the bar is met where the
    form is MALI's); the composed thermal-off step **1.23e-5 … 1.66e-5 m on 33-60 iced cells** above
    the bar (MALI's increment 5.4-8.8 m, 17-33 mixed-sign edges per step) — below the MISMIP+
    trajectory gates' 0.05-0.5 m bands, which is why no MISMIP+ gate saw it. The twin skips as
    ``acceptance`` while the composer advects depth-averaged (after asserting it fires), and passes
    once a thermal-off composition advects per layer — the fix owed when a configuration we run uses
    thermal off.

    Coverage, asserted: mixed-sign columns on every step (else the two forms are identical), MALI's
    own transport increment non-trivial. Negative control, the injection asserted: the composer's
    mass resolver wrapped to arm the per-layer form from ``state.u_layer`` — what a fix does — and
    the same measurement then meets the bar: the twin turns green on the fix.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    check_thermal_off(suite_bundle)


def test_the_thermal_step_reproduces_malis_own_SLIVER_column_at_the_event_instant() -> None:
    """Our thermal step reproduces MALI's sliver column at the event instant.

    The mechanism of A year-end thickness dipole, on MALI'S own arrays, 0 solves.

    MALI restarted from its own ``rst.2008-01-01.nc`` for one year with a per-step FULL-state stream
    (``output/mali_r2008/``, the reference's own binary in the container) carries what no banked
    stream did: its temperature at the event instant 3196.78 d. At the one cell of the domain that
    melted from 5.39 m to 0.93 m during the mid-year step (16947, floating, inside the FEM mesh as
    an Albany margin neighbour) MALI's column is uniform at 261.521 K — the old top layer remapped
    onto five sigma layers after the basal melt ate the other four. Our composed thermal step from
    the same restart, driven by MALI's own 2008 velocity, dissipation, friction flux and the step's
    own shelf melt, read **260.885 K** there under the old ``apply_mass_balance_layers`` order (both
    ablations before both accumulations) and **261.521 K** under MALI's (surface term, then basal —
    ``mpas_li_advection.F:984-1070``); every other cell matched to 1e-4 K either way. That 0.636 K
    entered the prism temperature of six triangles at 1/3 weight, stiffened them, and slowed the
    surrounding 650-1200 m/yr ice by 0.2-0.3 % — our transport on MALI's own velocity reproduces
    MALI's year-end step to 1.1e-12 m, so the velocity was the whole dipole.

    Three clauses. (1) coverage: MALI's record carries at least one sliver cell (uniform column,
    0 < H < 20 m) that lost more than two thirds of its thickness in the step — the configuration
    the order decides — and the old order, kept in the row as the negative control, misses MALI
    there by more than 0.3 K. (2) the verdict: our step matches MALI's temperature to 1e-3 K on
    every iced cell, the slivers included. (3) attribution on the 15-year stream: every step at
    which the banked free run injects a thickness difference against MALI begins with a sliver
    formed in the preceding step, and the census is printed in full (the slivers that did not inject
    are a finding, not a filter).

    **(3) reads the run it describes, by provenance.** The claim is about a free run that carried
    the old order: the ``7b773cb`` bank, parked in ``superseded_11250_20260912/`` when the staged
    name was re-banked onto a post-fix run (``5607abe``). In the post-fix run the sliver steps no
    longer inject (2008's 6.79e-03 m reads 2.25e-08), so its two largest step changes are the
    residual at thick grounded cells (54200, 79165), which begin with no sliver: a selection on it
    picks a step the mechanism does not touch. The sliver steps are MALI's and never moved. So the
    selection reads the pre-fix bank, its commit asserted from the meta beside it; every selected
    step must begin with a sliver, asserted as coverage; and the staged run is read at the same
    steps: at each the fix removed the injection (strictly below the pre-fix run's change).
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    check_sliver()


def test_the_film_exhaustion_follows_malis_own_arithmetic_at_the_event_instant() -> None:
    """The film's exhaustion follows MALI's arithmetic at the event instant.

    The second mechanism of the dipole, on MALI'S own arrays, 0 solves.

    One vertical column solve from MALI's ``rst.2008-01-01.nc`` — MALI's own 2008 dissipation,
    friction flux, bed temperature and film — against the film and bed temperature MALI itself wrote
    at 3196.78 d (``output/mali_r2008/``, its restart run's full-state stream). The film is touched
    by nothing but this solve within a step, so the two must agree to the bit on every grounded
    cell: MALI rounds ``w - deltat*gbmb`` unfused, lands on exactly 0 on 5 of this step's 8
    exhaustions and on a +-1e-19 residue on the other 3, and backs the bed off 0.01 K on the `== 0`
    five only. An exact-zero exhaustion rule backs off all eight: three beds 0.01 K colder than
    MALI's, one of them (74107) then melting exactly nothing in the year-end step against MALI's
    -6.83e-09 kg/m2/s.

    Three clauses. Coverage: MALI's record carries at least one exhaustion left as a residue and at
    least one landed on exactly zero (both classes, or the arithmetic cannot be told from the rule),
    and the fused expression kept in the row as the negative control misses at least one residue
    cell. The verdict: the film bitwise equal to MALI's on every grounded iced cell; the bed
    temperature within 1e-4 K everywhere (no 0.01 K back-off mismatch), the grounded melt rate
    within 1e-15 kg/m2/s.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    check_film()


def test_the_composed_thermal_step_reproduces_malis_own_FIRST_step_from_the_initial_condition() -> (
    None
):
    """Our composed thermal step reproduces MALI's first step from the initial condition.

    The third mechanism of the dipole, on MALI'S own arrays, 0 solves.

    MALI run cold from the production case's initial condition for one year with its startup record
    extended (``output_state_2000.nc`` of ``output/mali_2000/``, record 0: the startup solve's
    ``normalVelocity``, ``heatDissipation`` and ``basalFrictionFlux``, the Registry-default bed
    temperature and film) and a per-step full-state stream (``output_fullstep_2000.nc``: the
    temperature at 260.40 d, after MALI's first step). Our composed thermal step from the same
    initial condition, driven by exactly those startup fields and the step's own shelf melt, must
    reproduce that temperature on every iced cell.

    New basal ice under floating shelves enters at the bed temperature the solve just produced, the
    ocean freezing point at the draft: MALI's ``tracer_setup`` (``mpas_li_advection.F:1263``, run
    after the column solve at ``fe_rk.F:291``) blends it there, not at the carried bed temperature
    (273.15 K, the Registry default a cold start carries). The carried value reads 0.0044 K at
    66679, 0.0017 K at 50763 and 0.0005 K at 86618, the free run's three largest temperature
    differences against MALI's 2001 restart; this step's bed temperature reads 0.00000 K.

    Coverage: the record carries floating cells with basal accretion (the configuration the tracer
    decides), and the carried-value tracer, kept in the row as the negative control, misses MALI by
    more than 1e-3 K on one of them. The verdict: within 1e-4 K on every iced cell.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    check_first()


def test_the_drained_melt_mask_is_MALIs_on_its_fixture() -> None:
    """The drained internal melt's mask is MALI's at every recorded step.

    The drained internal melt's mask (`mass.basal_mass_balance_after_advection`) on
    every recorded step of its MALI fixture, 0 solves. Each step starts from MALI's own state (the
    t0 state for step 1, the previous record after it) and advects it by MALI's own step velocity
    (the record's ``layerNormalVelocity``); that column is the one the test reads
    (``mpas_li_advection.F:559``). At every cell of every step:

    * the drained term is dropped exactly where MALI's ``basalMassBal`` carries none of a nonzero
      ``drainedInternalMeltRate`` (``:593-602``), and where MALI's own post-advection thickness (its
      budget) sits at or below ``config_thermal_thickness`` and its start above it;
    * the selected term is MALI's ``basalMassBal`` in our conversion (``/ rho_ice * scyr``), bitwise
      where it is dropped and to 1e-12 relative where it is carried;
    * our continuity stage leaves MALI's thickness after the mass balance
      (``thickness + calvingThickness``) at the excluded columns, bitwise.

    The pre-fix arm is the parent's own continuity stage (``_DRAINED_PRE_FIX``, read by
    ``git show``), the drained form applied everywhere: it misses MALI's thickness at every excluded
    column.
    """
    check_drained()
