"""MALI's analysis members on MALI's own states against MALI's own stats files.

The members (`solver/mali/analysis.py`) against MALI's ``globalStats.nc`` / ``regionalStats.nc``:
every record, every quantity whose inputs the fixture holds. 0 solves; MALI is not run.

The fixtures, all MALI's (the production configuration, np 16, ``graph.info.part.16``):

* ``m1_mali_r2008`` — MALI restarted from ``rst.2008-01-01.nc``, two steps; its
  ``output_fullstep_*`` stream holds 50 fields after every step (2 records);
* ``m2_mali_2000`` — MALI's cold start at 2000, one year (3 records, the startup one first); the
  startup state is ``output_state_2000.nc``'s first record;
* ``mali_full`` — MALI's 15-year production run (31 records): ``output_flux_all_timesteps_*`` (17
  fields, every step) and ``output_state_*`` (20 fields, annual).

The derived inputs — what MALI does not store, formed by MALI's own definitions:

=============================  =================================================================
input                          how, and the source line
=============================  =================================================================
groundedSfcMassBalApplied      ``where(grounded(cellMask) .or. bedTopography > config_sea_level)
                               sfcMassBalApplied`` (``mpas_li_advection.F:1077-1081``) with the
                               mask ``apply_mass_balance`` reads: the pre-step mask (the masks are
                               not updated before it, ``:556-559``, and are saved at ``:385``).
                               Both are banked per record: on m1 the pre-step mask reads 0.5 / 0
                               kg/yr from MALI (band 4.4e4), the post-step one 2.1e11 / 7.1e10
fluxAcrossGroundingLine        per edge, ``GLfluxSign * sum_k layerNormalVelocity *
                               layerThicknessEdge`` (``mpas_li_advection.F:653-685``, ``'fo'``)
                               on the GL edges of the mask computed after advection + mass
                               balance (``:648``), on the rank that owns the edge — see below.
                               ``layerNormalVelocity`` from the step's starting normalVelocity
                               (``:1923-1946``; bitwise the stored one wherever it is stored),
                               ``layerThicknessEdge`` the FO upwind layer of the starting
                               thickness (``mpas_li_time_integration_fe_rk.F:1540-1556``)
basalSpeed                     ``sqrt(uReconstructX(nVertInterfaces)**2 + uReconstructY(...)**2)``
                               (``mpas_li_velocity.F:655``)
faceMeltingThickness           0 everywhere: ``config_front_mass_bal_grounded = 'none'``
                               (``mpas_li_iceshelf_melt.F:176``)
basalMassBalApplied            ``mali_full`` only: grounded + floating applied (the split,
                               ``mpas_li_advection.F:1083-1095``, puts the whole value in one of
                               them); asserted bitwise against the stored field where it is stored
groundedToFloatingThickness    ``mali_full`` only: ``li_grounded_to_floating(cellMaskPrev,
                               mask(H_adv), H_adv)`` (``mpas_li_advection.F:2157-2169``,
                               ``mpas_li_time_integration_fe_rk.F:571``), ``H_adv = thickness +
                               calvingThickness`` (``restoreThickness`` is 0 on every fullstep
                               record, asserted); asserted bitwise against the stored field where
                               it is stored
=============================  =================================================================

Every derivation reads MALI's masks through our transcription of ``li_calculate_mask``
(``extent.mali_masks``), whose ice / floating / dynamic cell bits and GL edge bit are asserted equal
to MALI's stored masks on every record first.

The grounding-line flux is a function of MALI's decomposition, and this row reproduces that rather
than widening its band. ``fluxAcrossGroundingLine`` is formed inside
``li_advection_thickness_tracers`` after a ``li_calculate_mask`` (``mpas_li_advection.F:648``) whose
halo cells still carry the starting thickness plus the surface mass balance alone: the advection
writes owned cells only (``advect_thickness_tracers_upwind``, ``:1693``), ``apply_mass_balance``
runs over every cell (``:958``) but every basal source is zero on halo cells (set on owned cells
only, never exchanged: ``mpas_li_iceshelf_melt.F:1368-1372``, ``mpas_li_thermal.F:2805-2808``), and
the thickness halo exchange comes after the routine returns
(``mpas_li_time_integration_fe_rk.F:1275``). The global member reads each edge's value on the rank
that owns the edge — MPAS gives an edge to the owner of its first cell
(``mpas_block_decomp.F:329-342``) — so an edge on a partition boundary is decided on a mask that can
disagree with the cell owner's. Reproduced on all 18 steps that hold the inputs: the
decomposition-free flux misses MALI's ``groundingLineFlux`` by up to 1.9e12 kg/yr (1.2e-3 relative,
~1e7 times the band) on 0-3 edges a step, the edge owner's view is inside the band on every one, and
the same model reproduces MALI's stored ``fluxAcrossGroundingLineOnCells`` (each GL edge's flux
accumulated on the grounded cell's owner, ``:683``) to 1.3e-16 on every cell. The decomposition-free
value is the model's; both are banked per record.

The band: per summed quantity ``|ours - MALI| <= n * eps * sum(|terms|)`` (``n`` terms; MALI's
per-rank partial sums are another order of the same terms); a quotient by the first-order
propagation of its operands' bounds plus its own rounding; maxima and minima bitwise; the hydrology
members (``config_SGH`` off) MALI's Registry default, bitwise.

The negative controls (each injection asserted to have landed): a wrong mask bit (the floating test
reading the margin bit), a dropped ``scyr`` on the surface mass balance, and the regional
grounding-line flux's upwind cell swapped — each turns its quantities red on m1.
"""

import importlib.util
import json
import os
import re
import sys
import types
from typing import TYPE_CHECKING, cast

import pytest
from analysis_member_comparisons import (
    ALL_GLOBAL,
    ALL_REGIONAL,
    INJECTIONS,
    bound_excess,
    fixture_records,
    global_compare,
    members_artifacts_dir,
    regional_compare,
    run_fixture,
)
from analysis_member_records import (
    FIXTURES,
    REFERENCE_DIR,
    RUNS_DIR,
)

from jaxmali.solver.mali import analysis

if TYPE_CHECKING:
    from importlib.machinery import ModuleSpec
    from typing import Any

pytestmark = pytest.mark.benchmark


#: The case's region masks and partition (``regionsInput``; ``graph.info.part.16``).

#: Each fixture: its root, its stream file globs, and the instant before its first record —
#: ``None`` when the first record is the startup write (a cold start), else the restart file.

#: The time-varying fields read from a stream, where present (MALI's names).
#: The stats files' variables that are MODEL variables, not members of the struct.


# ---- the derived inputs (MALI's own definitions; the table in the module docstring) -------


# ---- the fixture's records ----------------------------------------------------------------


# ---- the BAND -----------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_analysis_members_reproduce_malis_stats_files(fixture: str) -> None:
    """Every record, every member the fixture's inputs form, inside its band.

    The unformed members are listed and banked. Evidence (per record and member: ours, MALI's, the
    bound, the derived inputs' checks) is written before any assert.

    Args:
        fixture: The fixture, a key of `FIXTURES`.
    """
    if REFERENCE_DIR is None or RUNS_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR / JAXMALI_RUNS_DIR not set")
    run = run_fixture(fixture)
    report, misses = run["report"], run["misses"]
    worst: dict = {}
    for e in report:
        for m, x in e["excess"].items():
            worst[m] = max(worst.get(m, 0.0), x)
    top = max(worst, key=cast("Any", worst.get))
    print(
        f"\n{fixture}: {len(report)} records; members compared per record "
        f"{[len(e['excess']) for e in report]}; largest |diff|/bound {worst[top]:.3g} ({top})"
    )
    for e in report:
        print(
            f"  {e['xtime']}: unformed global {e['unformed_global']}; regional "
            f"{e['unformed_regional']}; checks {e['checks']}"
        )
        if "groundingLineFlux_decomposition_free" in e:
            d = e["groundingLineFlux_decomposition_free"]
            print(
                f"    groundingLineFlux decomposition-free: |diff| {abs(d['ours'] - d['mali']):.4g}"
                f" against bound {d['bound']:.4g}; edges the decomposition decides "
                f"{e['gl_edges_the_decomposition_decides']}"
            )
    # every member MALI writes is one the transcription declares, and no other
    for e in report:
        assert set(e["mali_global_members"]) == ALL_GLOBAL, e["xtime"]
        assert set(e["mali_regional_members"]) == ALL_REGIONAL, e["xtime"]
    # the derived inputs' premises, each against MALI's stored field where it is stored
    for e in report:
        c = e["checks"]
        assert c["cellMask bits differing (recomputed vs MALI)"] == 0, (e["xtime"], c)
        assert c.get("edgeMask GL bits differing (recomputed vs MALI)", 0) == 0, (e["xtime"], c)
        assert c.get("basalMassBalApplied == grounded + floating", 0) == 0, (e["xtime"], c)
        assert c.get("groundedToFloatingThickness derived != stored cells", 0) == 0, (e["xtime"], c)
        assert c.get("layerNormalVelocity derived != stored entries", 0) == 0, (e["xtime"], c)
        assert c.get("restoreThickness nonzero cells", 0) == 0, (e["xtime"], c)
        assert c.get("fluxAcrossGroundingLineOnCells max rel diff", 0.0) < 1e-12, (e["xtime"], c)
        assert c.get("fluxAcrossGroundingLineOnCells nonzero cells differing", 0) == 0, (
            e["xtime"],
            c,
        )
    assert not misses, f"{fixture}: outside the band (xtime, member, |diff|/bound): {misses}"


def test_every_member_is_formed_on_some_fixture() -> None:
    """Coverage of the members and the records.

    Every member of both structs is compared on at least one fixture record, and every record of
    every fixture is compared.
    """
    if REFERENCE_DIR is None or RUNS_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR / JAXMALI_RUNS_DIR not set")
    formed: set = set()
    for fixture, spec in FIXTURES.items():
        report = run_fixture(fixture)["report"]
        assert len(report) == spec["records"], fixture
        for e in report:
            formed |= set(e["excess"])
    every = ALL_GLOBAL | ALL_REGIONAL
    assert every <= formed, f"members formed on no fixture: {sorted(every - formed)}"


# ---- the negative controls ----------------------------------------------------------------

#: (name, the text replaced, its replacement, the members that must go red)


def _seeded(old: str, new: str, tag: str) -> types.ModuleType:
    src = open(analysis.__file__).read()
    assert src.count(old) == 1, f"the injection site is not unique or absent: {old!r}"
    seeded = src.replace(old, new)
    assert new in seeded and old not in seeded, "the injection did not land"
    name = f"_analysis_seeded_{re.sub(r'[^a-z]', '_', tag.lower())[:40]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    mod.__file__ = analysis.__file__
    sys.modules[name] = mod
    exec(compile(seeded, analysis.__file__, "exec"), mod.__dict__)
    return mod


def test_the_row_can_fail_negative_controls() -> None:
    """Each seeded defect turns its members red on m1's first record.

    The shipping module is inside the band there.
    """
    if REFERENCE_DIR is None or RUNS_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR / JAXMALI_RUNS_DIR not set")
    fx = fixture_records("m1_mali_r2008")
    rec, cfg = fx["records"][0], fx["cfg"]
    shipping = {**global_compare(analysis, rec, cfg), **regional_compare(analysis, rec, cfg)}
    verdicts: list[dict[str, Any]] = []
    for name, old, new, red in INJECTIONS:
        mod = _seeded(old, new, name)
        seeded = {**global_compare(mod, rec, cfg), **regional_compare(mod, rec, cfg)}
        for member in red:
            verdicts.append(
                dict(
                    control=name,
                    member=member,
                    shipping_excess=bound_excess(shipping[member]),
                    seeded_excess=bound_excess(seeded[member]),
                )
            )
    with open(os.path.join(members_artifacts_dir(), "negative_controls.json"), "w") as fh:
        json.dump(verdicts, fh, indent=1)
    for v in verdicts:
        print(
            f"  {v['control']}: {v['member']} shipping {v['shipping_excess']:.3g} -> seeded "
            f"{v['seeded_excess']:.3g}"
        )
    for v in verdicts:
        assert v["shipping_excess"] <= 1.0, v
        assert v["seeded_excess"] > 1.0, f"the control did not fire: {v}"
