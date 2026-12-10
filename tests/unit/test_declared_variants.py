"""The declared variants and the register they vary.

These rows hold a declared variant (each default bitwise the model without the variant;
each survives the traced prognostic loop; its principle; every ramp site registered and
the jump classification decided numerically; the front-maintenance init row; no derivative spelling
read from the environment) or bind `parameterizations/thresholds.py`'s register (every
threshold's form and instrument, the grad-inert dispositions, the register scan, the dynamic-ice
mask's consumers), with the in-file definitions they reach.
"""

import pathlib
from typing import TYPE_CHECKING, cast

import pytest
from ramp_checks import (
    assert_the_jump_classes_and_their_witnesses,
    check_every_ramp_site_is_registered,
)
from register_checks import (
    GATE_SITES,
    GATE_TREES,
    check_every_grad_inert_disposition,
    check_every_threshold_declares_a_form,
    check_no_physics_module_reads_the_dynamic_mask,
    closed_row_check,
    gate_check,
    gate_walk,
)
from variant_checks import (
    check_every_variant_names_its_principle,
    check_every_variant_survives_the_traced_loop,
    check_no_spelling_is_read_from_the_environment,
)
from variant_identities import (
    assert_an_empty_exclusion_is_malis_mask,
    assert_dynamic_margin_fraction_is_the_edge_bit,
    assert_each_rule_variant_is_declared,
    assert_flood_fill_fraction_is_the_boolean_fill,
    assert_front_fractions_saturate_to_the_masks,
    assert_lateral_margin_fraction_is_the_membership,
    assert_the_budget_closure_rule,
    assert_the_fed_tip_rule_bites,
    assert_the_fed_tip_rule_is_malis_mask,
    assert_the_negative_layer_rule,
    assert_the_rk_prev_rule,
    assert_the_selectors_are_fo_modes,
    assert_the_softmin_degenerates_to_the_argmin,
    count_the_rules_and_malis_velocity_caps,
    count_the_step_rules,
    declared_threshold_names,
    straddling_column,
    sweep_the_column_kernels,
    the_dirichlet_thickness_rule_and_its_config,
    the_smb_step_rule_and_its_clock,
)

if TYPE_CHECKING:
    from jaxmali.parameterizations.damage import CrevasseGrid
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.parameterizations.front_geometry import FrontGeometry


def test_front_maintenance_processes_declare_init_behavior() -> None:
    """Every front-maintenance factory's process declares `applies_at_init`, True or False.

    MALI provenance: li_calve_ice runs at cold init with dt forced to 0
    (mpas_li_core.F:820-843), so threshold projections fire at state0 and rate laws are inert;
    restore lives in the integrator, not li_calve_ice, and declares False. A term that declares
    neither fails here, loudly, instead of being silently skipped at state0. A new factory must be
    added to this registry — the list-match makes forgetting it a failure too.
    """
    import numpy as np

    from jaxmali.parameterizations import damage, front

    factories = sorted(
        name
        for module in (front, damage)
        for name, value in vars(module).items()
        if name.endswith("_process")
        and not name.startswith("_")
        and getattr(value, "__module__", None) == module.__name__
    )
    assert factories == [
        "calving_mask_process",
        "crevasse_depth_calving_process",
        "face_melt_process",
        "remove_icebergs_process",
        "remove_small_islands_process",
        "restore_calving_front_process",
    ], f"new front-maintenance factory {factories} — add it here WITH its declaration"

    bed = np.array([-100.0, -100.0])
    built = {
        "calving_mask_process": front.calving_mask_process(np.array([1, 0]), bed),
        "crevasse_depth_calving_process": damage.crevasse_depth_calving_process(
            cast("FrontGeometry", None),
            cast("MaskAdjacency", None),
            cast("CrevasseGrid", None),
            bed_topography=bed,
        ),
        "face_melt_process": front.face_melt_process(
            cast("FrontGeometry", None), cast("MaskAdjacency", None), bed_topography=bed
        ),
        "remove_icebergs_process": front.remove_icebergs_process(bed),
        "remove_small_islands_process": front.remove_small_islands_process(bed),
        "restore_calving_front_process": front.restore_calving_front_process(
            np.array([1.0, 0.0]), bed
        ),
    }
    expected = {
        "calving_mask_process": True,  # in li_calve_ice
        # the calving law, first in li_calve_ice, which MALI runs at a cold start
        "crevasse_depth_calving_process": True,
        # a rate process at the step's start (fe_rk.F:288), not in li_calve_ice
        "face_melt_process": False,
        "remove_icebergs_process": True,  # in li_calve_ice
        "remove_small_islands_process": True,  # in li_calve_ice
        "restore_calving_front_process": False,  # integrator-only
    }
    # Sequence-position contract (mpas_li_calving.F:254-266): mask ->
    # islands -> icebergs; restore is integrator-side and declares None.
    expected_position = {
        "calving_mask_process": 0,
        "crevasse_depth_calving_process": -1,  # the law, before mask calving (:304-307)
        "face_melt_process": None,
        "remove_small_islands_process": 1,
        "remove_icebergs_process": 2,
        "restore_calving_front_process": None,
    }
    for name, proc in built.items():
        assert hasattr(proc, "applies_at_init"), f"{name} does not declare applies_at_init"
        assert proc.applies_at_init is expected[name], name
        assert hasattr(proc, "li_calve_ice_position"), (
            f"{name} does not declare its li_calve_ice sequence position"
        )
        assert proc.li_calve_ice_position == expected_position[name], name


def test_the_dynamic_ice_mask_has_no_physics_consumer() -> None:
    """The dynamic-ICE mask's consumer audit as A tripwire, and it costs no solves.

    Every consumer of ``MASK_DYNAMIC_ICE`` is the velocity solve or its edge-output convention (the
    solver and the adapter), or one DECLARED below; nothing else in ``conservation/``,
    ``parameterizations/``, ``forcing/`` or ``model.py`` reads it. That is what licenses two things:
    the decision that ``MASK_DYNAMIC_ICE`` needs no declared position in ``model.py``, and the
    framing that FO's dynamic set reaches the rest of the model only through the zeroed velocity.

    A recorded explanation of why something is safe is a coverage claim, and it belongs in a test.
    So: if a physics module ever starts reading the mask, the timing question reopens (MALI
    recomputes it twice per step) and this row is what says so, rather than the next reader trusting
    a doc.

    ``extent.py`` is the definition site and is excluded by name, not by pattern, so a rename cannot
    silently widen the exclusion. ``thresholds.py`` — the threshold declaration table, which
    necessarily names the mask in its ``where=`` strings — is excluded the same way, and its
    exclusion is earned rather than asserted: an AST check requires it to import nothing from
    jaxmali and to mention the scanned tokens only inside string constants.
    """
    check_no_physics_module_reads_the_dynamic_mask()


def test_every_threshold_declares_a_form_and_its_instrument() -> None:
    """The classification, codified, with this as its firing test.

    Proving FO reproduces MALI and then closing the gap in FO is a general shape; the instrument is
    not, and picking the wrong one is silent: a consistency bug and a blindness defect present
    identically in a status table and differ in every step of their remedy.

    A register in prose is insufficient: its footprints must be computed. So this row enforces the
    register's structure the way `applies_at_init` enforces the front-maintenance contract, a
    convention that holds because it has a test.

    What is asserted, and each clause is a way a fresh session gets it wrong:

    1. every declared form is one the table defines (no invented forms);
    2. the instrument is not declared per row — it is a property derived from the form, so a row
       cannot claim an instrument that does not follow from its class. This is the whole point of
       the module;
    3. "must FO reproduce it" is entailed by the form, never declared independently: reproducing a
       consistency bug would reproduce a bug, and failing to reproduce a blindness defect would mean
       our kernel is not Albany-faithful;
    4. every threshold-survey rank (`survey_rank`) carries at least one declaration, so a threshold
       added to the model without one FAILS loudly instead of being silently unclassified — and a
       declaration claiming a rank outside the survey fails too;
    5. a blindness row with no gate must carry a trigger. "Deferred" is not an end state; "absent by
       decision with the premise pinned" is;
    6. an UNCLASSIFIED row owes no instrument (the instrument follows from the form) but must name
       the classification as its first deliverable;
    7. every named gate file exists, so renaming a test cannot silently orphan a declaration;
    8. the discriminator is code, and the blindness rows must actually pass it — a row asserting
       blindness whose three diagnostic answers do not screen as blindness is a mis-declaration, not
       a judgement call.

    Negative controls (two), each with its injection asserted to have landed before its verdict is
    read — an nc that did not apply looks exactly like an nc that did not fire.
    """
    check_every_threshold_declares_a_form()


# ---------------------------------------------------------------------------
# every gradient-inert disposition must name its declaration
# ---------------------------------------------------------------------------
def test_every_grad_inert_disposition_names_a_declared_threshold() -> None:
    """A gradient-inert disposition must name its declaration.

    Closed structurally rather than by fixing the prose.

    `test_fo_assembly.py`'s `_GRAD_INERT` is the working footprint pattern: every `_INERTABLE` term
    must appear in exactly one of `_GRAD_LIVE` / `_GRAD_INERT`, so a term added with no gradient
    disposition FAILS. **What it does not check is whether the disposition is TRUE.** A disposition
    calling the lateral (calving-front) traction's sideset "a discretization choice, not a physics
    threshold" is false: the sideset is selected by the 10 m `config_dynamic_thickness` threshold,
    on both of its conditions (`mesh/fem.build_fem_grid`'s `margin_edge`: a MISSING adjacent
    triangle, triangles culled on the dynamic bit, and a non-dynamic cell neighbour), so it is
    precisely a physics threshold.

    A threshold absent from both sides of the register's two-way comparison
    (`test_every_threshold_declares_a_form_and_its_instrument`, `thresholds.py` against its form
    table) is invisible to it: the disposition and the register are two records with no third
    thing binding them.

    So every `_GRAD_INERT` entry must name the declaration it is a disposition of, and that name
    must resolve in `thresholds.py`. A new inert term either cites a declared threshold or fails
    here.

    The oracle is the file on disk, scanned as text: the fast tier must not import
    `tests/benchmarks/`, and a text scan also means this row cannot inherit an assumption from the
    code it guards. `thresholds.py` is imported (it is `src/`, carries no reference data and
    constructs no solver), so the resolution half is real name resolution, not a second regex.

    Negative controls (two), each asserted to have landed before its verdict is read: an nc that did
    not apply looks exactly like an nc that did not fire.
    """
    check_every_grad_inert_disposition()


# ---------------------------------------------------------------------------
# The closing-gate, default-identity and consistency rows: the register's thesis, made
# enforceable.
#
# The thesis is: **FO reproduces MALI's forward exactly, and MALI's adjoint wherever MALI's adjoint
# is the derivative of that forward. Wherever it is not, FO carries the correct differentiable
# physics instead, shipped as a DECLARED variant so MALI's configuration stays reproducible — and
# the form of the defect decides which gate is admissible as proof.**
#
# The last clause was a convention. These three rows make it fire, and they are deliberately
# fast-tier and solve-free, because every capability closure after them is judged by them.
# ---------------------------------------------------------------------------


def test_the_register_SCAN_sees_a_row_that_merely_omits_its_closing_gate() -> None:
    """The scan, not the assert.

    The closing-gate row requires a CLOSED row to name a closing gate or state an exemption, and
    `open_rows`, the function every census calls, must not read the status string alone: a row that
    says "CLOSED" and names nothing would leave every open-row listing while the closing-gate row
    was the only thing that would ever object, at commit time, once.

    And the other half: `closing` defaults to None, so a row that never mentions the field is open
    in exactly the same way as one that writes `closing=None` — and a `git grep closing=None` finds
    only the second kind. `pressure_melting_point_basal_switch` has never carried the field.
    `rows_without_a_closing_gate()` is a function over the dataclass precisely so the default is
    visible; the assert below is that the omitting row is in it.

    Coverage asserted: both kinds must be present in the register, or this row proves nothing about
    either.
    """
    import dataclasses

    from jaxmali.parameterizations import thresholds as th

    no_gate = th.rows_without_a_closing_gate()
    # Which rows omit the field, read from the AST rather than by grep — the
    # distinction this row exists for is invisible to a text search, so finding it
    # by text search would inherit the same blindness.
    import ast

    tree = ast.parse(pathlib.Path(th.__file__).read_text())
    omitting = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Threshold"):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        if "closing" in kw:
            continue
        name = kw.get("name")
        if isinstance(name, ast.Constant):
            omitting.add(name.value)
    omits = [t for t in no_gate if t.name in omitting]
    explicit = [t for t in no_gate if t.name not in omitting]
    assert omits and explicit, (
        f"the register carries only one kind of gateless row ({len(omits)} omitting, "
        f"{len(explicit)} explicit), so this row cannot show the scan sees both"
    )
    assert any(t.name == "pressure_melting_point_basal_switch" for t in omits), (
        "PMP no longer OMITS `closing` — if it was given one, move the receipt; if it "
        "was given an explicit None, this row's own example is stale"
    )

    # Negative control 1: a row that says CLOSED and names nothing must still be reported open by
    # the scan.
    victim = next(t for t in th.THRESHOLDS if t.closing is not None)
    nc = dataclasses.replace(victim, closing=None, status="CLOSED — it looked fine")
    assert nc.closing is None and nc.status.startswith("CLOSED"), "the injection did not land"
    assert not th.is_closed(nc), (
        "a row saying CLOSED with no gate and no exemption reads as CLOSED to the "
        "scan — which is exactly how a capability stops being tracked"
    )
    # Negative control 2: the two stated exemptions must still close a row, or the
    # predicate has become a blanket refusal and says nothing.
    for exemption in ("CLOSED by deprecation — batch is gone", "CLOSED — a DECLARED REFUSAL"):
        ok = dataclasses.replace(victim, closing=None, status=exemption)
        assert th.is_closed(ok), f"the stated exemption {exemption!r} no longer closes a row"

    print(
        f"\nREGISTER SCAN: {len(no_gate)} of {len(th.THRESHOLDS)} rows name no closing "
        f"gate ({len(omits)} by OMISSION — invisible to a `closing=None` grep — and "
        f"{len(explicit)} explicitly); {len(th.open_rows())} open; "
        f"{len(th.jump_sites())} owe a jump measurement"
    )


def test_a_closed_row_names_an_ADMISSIBLE_gate_for_its_form() -> None:
    """The closing gate must match the DECLARED form.

    Using the wrong instrument is silent: a consistency bug closed by the cross gate and a blindness
    defect closed by an AD-vs-FD row both read as "CLOSED, gate green". So the admissible kinds are
    data (`FORM_ADMISSIBLE_GATE_KINDS`), the inadmissible ones carry their reason
    (`FORM_INADMISSIBLE_GATE_KINDS`), and every declaration names the gate that closed it.

    What is asserted:
    1. every `closing` kind is a defined kind, admissible for the row's form, and not on that form's
       inadmissible list;
    2. the closing gate file exists and is among the row's declared `gates` — a closing gate absent
       from the gate list is a citation nobody can follow;
    3. a `materiality_bound` closing (the only kind that bounds a consequence instead of reproducing
       a forward) carries a pre-registered band, checked in the status text. A band chosen after the
       number is a description;
    4. a row whose status says CLOSED either names a closing gate or states the exemption — closed
       by deprecation, or a DECLARED refusal. Silence is not an exemption;
    5. a row owning no milestone carries either a trigger or a CLOSED status;
    6. **The status string is read too.** The `closing` tuple is not what a reader sees: a row can
       declare an admissible kind while its status advertises AD/FD ratios, the one kind that cannot
       see a blindness defect. So the status must cite a number of the closing kind and must not
       cite one of an inadmissible kind, by the markers in `GATE_KIND_STATUS_MARKERS`. It is a lint
       on the words the record uses, not a parser: its job is to fire on the exact shape that got
       through.

    Negative controls, all with the injection asserted to have landed: a blindness row closed by an
    AD-vs-FD gate must FAIL; a consistency row closed by the cross gate must FAIL; a CLOSED status
    with no gate and no exemption must FAIL; and (6) a correctly-declared blindness row whose status
    cites AD/FD must FAIL, as must one whose status cites no admissible number at all.
    """
    import dataclasses

    import pytest

    from jaxmali.parameterizations import thresholds as th

    check = closed_row_check()

    # ---- nc 1: a blindness row closed by an AD-vs-FD gate --------------------
    victim = next(t for t in th.THRESHOLDS if t.form == "blindness" and t.closing)
    nc1 = dataclasses.replace(
        victim, closing=("ad_vs_fd", cast("tuple[str, str]", victim.closing)[1])
    )
    assert cast("tuple[str, str]", nc1.closing)[0] == "ad_vs_fd", "the injection did not land"
    with pytest.raises(AssertionError, match="INADMISSIBLE"):
        check((nc1,))

    # ---- nc 2: a consistency row closed by the cross gate --------------------
    victim2 = next(t for t in th.THRESHOLDS if t.form == "consistency" and t.closing)
    nc2 = dataclasses.replace(
        victim2, closing=("cross_solver", "tests/petsc/test_fo_cross_adjoint.py")
    )
    assert cast("tuple[str, str]", nc2.closing)[0] == "cross_solver", "the injection did not land"
    with pytest.raises(AssertionError, match="CIRCULAR"):
        check((nc2,))

    # ---- nc 3: a CLOSED status with no gate and no exemption ----------------
    nc3 = dataclasses.replace(victim, closing=None, status="CLOSED — it looked fine")
    assert nc3.closing is None and nc3.status.startswith("CLOSED"), "the injection did not land"
    with pytest.raises(AssertionError, match="no exemption is stated"):
        check((nc3,))

    # ---- nc 4: the closing tuple is right and the status cites AD/FD ---------
    # The shape the row refuses: a closing gate of a kind the form does not admit.
    nc4 = dataclasses.replace(
        victim, status=victim.status + " — coherent-step arm confirmed, AD/FD 1.000000"
    )
    assert "AD/FD" in nc4.status and nc4.closing == victim.closing, "the injection did not land"
    with pytest.raises(AssertionError, match="advertises a"):
        check((nc4,))

    # ---- nc 5: a status that cites no admissible number at all ---------------
    nc5 = dataclasses.replace(victim, status="CLOSED — it works now")
    assert not any(
        m.lower() in nc5.status.lower()
        for m in th.GATE_KIND_STATUS_MARKERS[cast("tuple[str, str]", victim.closing)[0]]
    ), "the injection did not land"
    with pytest.raises(AssertionError, match="cites no"):
        check((nc5,))

    print(
        f"\nT1: {sum(1 for t in th.THRESHOLDS if t.closing)} of {len(th.THRESHOLDS)} "
        "declarations name a closing gate; kinds "
        + ", ".join(sorted({t.closing[0] for t in th.THRESHOLDS if t.closing}))
    )


def test_every_declared_variants_default_is_BITWISE_the_pre_variant_model() -> None:
    """The sweep that keeps MALI's configuration reproducible.

    Every blindness fix ships behind a selector with a hard default. If a default
    ever stopped being bitwise, every entry-identity and cross-solver bank in the
    repo would silently be measuring a different model and nothing would say so.
    This existed per variant and was therefore only ever as complete as the last
    person to remember.

    The identity is computed here, not cited: each kernel is evaluated in its
    default mode and compared bitwise to the boolean kernel it must reduce to, on
    a fixture built to straddle the threshold (a state where nothing is near the
    switch cannot fire — the uniform-fixture lesson).

    Completeness oracle: every MALI typed refusal naming a variant must appear in
    `VARIANTS`. The refusal table is the map.
    """
    from jaxmali.parameterizations import thresholds as th

    repo = pathlib.Path(__file__).resolve().parents[2]

    # ---- (a) the declarations are well-formed and their gates exist ---------
    names = declared_threshold_names(repo)

    # ---- (b) completeness, from the refusal table ---------------------------
    fx = straddling_column()

    swept = sweep_the_column_kernels(fx.hard_of, fx.variant_of)

    # flood_fill_fraction at boolean input is the boolean fill (or->max, and->x).
    assert_flood_fill_fraction_is_the_boolean_fill()
    swept += 1

    # front_fractions at a saturated state is the boolean mask trio, bitwise
    # (compact support: every cell at least half a derived width from both
    # thresholds), while the state straddles both thresholds in the boolean
    # sense — the reduction claim on the front-maintenance variant's kernel.
    assert_front_fractions_saturate_to_the_masks()
    swept += 1

    # the softmin's hard limit: on a degenerate target (one eligible neighbour —
    # the derived width is 0 and the kernel returns the argmin one-hot) the
    # weighted fields are bitwise `extended_margin_fields`' — which is 4 of 5
    # staged bundles' entire population, so this is the shipping default's own
    # regime, not a corner.
    assert_the_softmin_degenerates_to_the_argmin(fx)
    swept += 1

    # The lateral membership's hard limit (split from the dynamic-extent selector). Its hard kernel
    # is `build_fem_grid`'s `margin_edge` membership, not a field, so it is driven on the rule's own
    # truth table rather than on the thickness column above: `w =
    # f_v[own]*(1-f_v[across])*max_c((1-f_c)*not_diri)*valid` must equal the boolean conjunction on
    # every factor combination. Same construction as `test_velocity_inputs.py`'s composition row,
    # kept short here — the default-identity row's obligation is the identity, not a second full
    # sweep.
    assert_lateral_margin_fraction_is_the_membership()
    swept += 1

    # The edge dynamic-margin membership's hard limit (the second split): at boolean cell fractions
    # `max_c f * max_c(1-f)` must be `mali_masks`' own MASK_DYNAMIC_MARGIN edge bit, entry for
    # entry. Driven on the same 7-cell column as the field variants above, whose edge list straddles
    # the bit.
    assert_dynamic_margin_fraction_is_the_edge_bit(fx)
    swept += 1
    # The TWO FRONT rules. Their default is MALI's mask by construction (the kwargs are off); what
    # is computed here is the hard limit each claims — with no fed sentinel the fed-tip rule
    # promotes nothing, and with no free FE component the solve's masks are MALI's — on the column
    # above, which demotes cell 1 by the 0.95 rule against a non-margin neighbour (not a sentinel)
    # and whose grounded dynamic cells 5-6 support its one component. Non-vacuous both ways: the
    # mask bites (the demotion axis asserted above) and each rule acts on a fixture that has its
    # feature (the second column: cell 3 a fed sentinel beside dynamic cell 2).

    assert swept == len(th.VARIANTS), f"only {swept} of {len(th.VARIANTS)} variants were driven"
    assert_each_rule_variant_is_declared(names, repo)
    rules_swept = 0
    _mk = dict(rho_ice=fx.rho_i, rho_ocean=fx.rho_o, sea_level=0.0, dynamic_thickness=fx.h_dyn)
    assert_the_fed_tip_rule_is_malis_mask(_mk, fx)
    rules_swept += 1
    assert_an_empty_exclusion_is_malis_mask(_mk, fx)
    rules_swept += 1
    # the rules act where their feature is present (or the two identities above prove nothing): a
    # floating shelf 0-1-2, the feeder 2 a dynamic margin (ocean 5 beside it, 300 >= 0.95 x 300
    # against the non-margin 1), and the tip 3, whose only iced neighbour is that margin (the 1e36
    # sentinel), beside ocean 4 — MALI demotes it, the rule promotes it (290 >= 0.95 x 300)
    assert_the_fed_tip_rule_bites(_mk)
    # The negative-layer rule's hard limit — where every layer is positive `mali_loop` is the
    # default bitwise, and on a column holding a negative layer it acts (C10: a negative top layer
    # at zero mass balance, whose deficit the default takes from the layer below)
    assert_the_negative_layer_rule()
    rules_swept += 1
    # The dirichlet thickness rule's hard limit — with no held cell the composed mass step is the
    # default bitwise, and with the inflow column held it keeps that column where the default moves
    # it (or the identity could not have failed)
    _cfg = the_dirichlet_thickness_rule_and_its_config()
    rules_swept += 1
    # The SMB step rule. Its default is the record in force (the forcing clock's); its hard limit: a
    # step holding no grid point strictly inside it applies that record bitwise; and it acts on a
    # step spanning grid points (a 73-day step from day 0 takes days 0-31, 31-59 and 59-73 of three
    # records), or the identity could not have failed
    _D, _st = the_smb_step_rule_and_its_clock()
    rules_swept = count_the_step_rules(_D, _st, rules_swept)
    # The RK step's prev rule (the SSP-RK step's combination). Its hard limit: with no face melt the
    # face-melted column is the step's start, and both rules combine with it bitwise; it acts where
    # a face melt lowered a column (the default keeps the start, the variant the melted column), or
    # the identity could not have failed; and the step reads it from the config
    assert_the_rk_prev_rule(_cfg, fx.thickness)
    rules_swept += 1
    # The budget closure rule (the stream writer's; output only, no state moves). Its hard limit:
    # under the default the analysis is MALI's members alone (no stage input reaches it, so no
    # member is formed and the rest are unchanged); it acts where the stage inputs are given (six
    # members, which change no other); and the writer reads the rule from the case's config
    assert_the_budget_closure_rule(_cfg)
    rules_swept = count_the_rules_and_malis_velocity_caps(names, repo, fx.resolve, rules_swept)
    assert rules_swept == len(th.RULE_VARIANTS) + len(th.MALI_RULE_VARIANTS)

    # ---- (d) the config-selected variants default to the pre-variant value --
    assert_the_selectors_are_fo_modes()


def test_no_config_option_selects_a_CONSISTENCY_defects_wrong_derivative() -> None:
    """A consistency-class defect has no reproducing mode.

    The blindness fixes ship as variants because the hard behaviour is the model
    and MALI's configuration must stay reproducible. **The consistency class is
    the exact opposite, and the symmetry is the trap**: a "reproduce MALI
    exactly" switch for a consistency defect ships a mode that computes a wrong
    derivative, and it looks like the same good practice.

    The live temptation is `movingtop_fabricated_bathymetry`: MALI's shim is
    required for forward fidelity, our forward reproduces it, and it is one step
    from there to differentiating against it too.

    The list is empty today, which is exactly why the negative control is the
    whole value of the row — a tripwire that cannot fire is not a tripwire.
    """
    from jaxmali.core import coverage as reader
    from jaxmali.parameterizations import thresholds as th

    supported = reader.CONSTRAINED
    assert supported, "the constrained-value table is empty, so the consistency row sees nothing"

    consistency = {t.name for t in th.THRESHOLDS if t.form == "consistency"}
    assert consistency, "no consistency-form threshold is declared — the row proves nothing"
    assert set(th.CONSISTENCY_REPRODUCING_MODE_FORBIDDEN) == consistency, (
        "every consistency-form threshold must name the modes that would reproduce "
        f"its wrong derivative: "
        f"{sorted(consistency ^ set(th.CONSISTENCY_REPRODUCING_MODE_FORBIDDEN))}"
    )

    def check(table: dict) -> None:
        """Assert no supported option value selects a forbidden consistency mode.

        Args:
            table: The supported values, by option.
        """
        for name, forbidden in th.CONSISTENCY_REPRODUCING_MODE_FORBIDDEN.items():
            for option, values in table.items():
                for value in values:
                    text = str(value).strip("'\"").lower()
                    for token in forbidden:
                        assert token not in text and token not in option.lower(), (
                            f"{option}={value!r} selects MALI's WRONG DERIVATIVE for "
                            f"{name}. A consistency defect has no reproducing mode: "
                            "reproducing it would reproduce a bug, and the variant "
                            "mechanism exists for BLINDNESS, where the hard behaviour "
                            "IS the model"
                        )

    check(supported)

    # Negative control — the row's entire value while the list is empty.
    nc = dict(supported)
    injected = {"consistent", "reproduce_mali_bed_adjoint"}
    nc["config_bed_adjoint_mode"] = injected
    assert nc["config_bed_adjoint_mode"] is injected, "injection did not land"
    with pytest.raises(AssertionError, match="no reproducing mode"):
        check(nc)
    print(
        f"\nT3: {len(consistency)} consistency rows, 0 reproducing modes "
        f"across {len(supported)} constrained options"
    )


# --------------------------------------------------------------------------- The traced-loop sweep,
# the default-identity row's sibling: that row asserts every declared variant's default is bitwise,
# and this one asserts every declared variant, turned on, survives `model.forward`'s `lax.scan` for
# more than one step.
#
# A single-state gate cannot see a trace-time defect, however many fixtures it runs on: a law that
# calls `np.asarray` on a seed that is a function of `state.H` (as `flood_fill_hops` can) passes at
# one concrete state, where the seed is concrete, and raises JAX's tracer-array conversion error
# the first time it runs inside a prognostic loop.
#
# Why 2 steps and not 1: `lax.scan` traces its body once, so one step is enough to raise a tracer
# error, but a variant that carries state across steps (a cached host value, a shape that moves with
# the active set) needs the carry to be exercised. Two is the cheapest number that does both.
#
# The completeness oracle is `th.VARIANTS`, the same list the default-identity row walks. A variant
# with no entry here FAILS.
# ---------------------------------------------------------------------------

#: Variants reached from inside the traced step, driven for real below.

#: Variants reached only through the solver seam.
#:
#: **The exemption owes A reverse PASS.** The seam is a `pure_callback` (`solver/diagnostic.py`), so
#: every array the backend's Python sees on the forward is concrete and the trace-time hazard cannot
#: arise there. It is not so of the adjoint: `head._sweep` (`solver/fo/head.py`) is a jitted
#: `jax.vjp` whose `cell_m` and `sel` are traced arguments on purpose (one executable per structure,
#: not per state), so behind the very same callback the backend's Python sees tracers, and a law
#: that calls `np.asarray` on a mask there raises JAX's tracer-array conversion error the first
#: time a transient adjoint runs.
#:
#: So each entry names a gate that must exist, mention the selector, and take a `jax.grad`/`jax.vjp`
#: through the traced loop, checked below: a citation nobody can follow is not an exemption, and a
#: citation that only runs forwards is not this one.
#:
#: The forward half of the structural claim is demonstrated rather than argued: `toy.py`'s
#: backend calls `float()` on its iterate and `np.asarray` on its seed, and
#: `test_toy_solver.py::test_toy_drives_the_prognostic_loop` drives it through `model.forward`.

#: The row inside `_CALLBACK_SIDE`'s gates that supplies the reverse pass.


def test_every_declared_variant_survives_the_TRACED_prognostic_loop() -> None:
    """Every declared variant is accounted for, and the trace-exposed ones run."""
    check_every_variant_survives_the_traced_loop()


# ---------------------------------------------------------------------------
# A replaced spelling stays selectable. When a performance change replaces a spelling rather than
# adding one, the replaced spelling stays selectable at run time, or the commit states its revert
# cost: a bar whose control cannot be run on the same tree has to be withdrawn. A correctness arm
# surviving in a test row is not the same thing: it proves the spellings agree and says nothing
# about which is faster, which is the only question a performance replacement leaves open.
#
# This is the DECLARED set. Each entry names the selector, where it is interpreted, the values it
# accepts and the row that gates the spellings against each other. The row below fires when a
# selector stops being read, an accepted value disappears from the interpreter, or the gate row is
# renamed or deleted. What it cannot see is a replacement that was never registered: the judgment
# half, stated rather than pretended away.
# ---------------------------------------------------------------------------


# The where-NaN register, walked: its completeness half.
#
# Where-NaN sites found by accident (a failing transpose solve, a NaN bisection, a coupled-thermal
# run, a padded assembly) leave guards that nothing connects, so the next would be found the same
# way.
#
# This row is the connection. It is a walk, not a new check: every site is declared with the guard
# that fixes it and the gate that would catch it coming back, and both are verified to exist and to
# mention the site. A guard whose gate vanishes fails here rather than silently becoming decoration.
#
# The completeness oracle is the refusal table, reused rather than rebuilt (the same instruction the
# default-identity row and the traced-loop row follow). Every edge MALI refuses that FO does not is
# a candidate denominator site, because that is exactly an edge a cotangent now traverses which
# never did before. FO refuses nothing, so the whole table is in scope, and each entry must be
# either covered by a site below or declared not-a-denominator with a reason.
#
# Why value CHECKS do not count, and it is the register's sharpest lesson: site #8 is
# `jnp.linalg.norm` itself, whose value at zero is a clean 0.0 and whose derivative is 0/0. Guarding
# site #7 alone left 0 non-finite values and 12 non-finite gradient entries. Every gate named below
# must differentiate.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Every DECLARED variant names the principle that determined it.
#
# The projection method is prose until this row exists. It replaces four different ways of settling
# one question (MALI's source, a hard-limit requirement, a borrowed config width, and a measurement)
# with one.
#
# What this row asserts, and it is deliberately four separable things:
# 1. every variant names a principle, and the obligations follow from it rather than being declared
#    per row (same invariant as `FORM_INSTRUMENT`);
# 2. The falsification check — wherever coverage and the hard limit both apply, they must agree.
#    This is the one assertion that can bring the whole document down, and GLP is the passing row;
# 3. the kernel's four closed-form properties, computed here, not transcribed;
# 4. The impossibility, computed rather than argued: the unique first-moment-exact quintic is
#    non-monotone and leaves [0, 1].
#
# Completeness oracle is `th.VARIANTS`, the same refusal-table walk the default-identity row, the
# traced-loop row and the where-NaN register use. That is deliberate — four traversals of one list,
# not five lists. ---------------------------------------------------------------------------


def test_every_declared_variant_names_its_PRINCIPLE_and_coverage_agrees() -> None:
    """Every declared variant names the principle that determined it (the comment above)."""
    check_every_variant_names_its_principle()


# ---------------------------------------------------------------------------
# A derivative spelling is configuration, not environment.
#
# `JAXMALI_FO_TANGENT_SPELLING`, `JAXMALI_FO_HVP_SPELLING` and `JAXMALI_FO_THERMAL_SO` read from
# `os.environ` at kernel-build time would make a run's behaviour depend on a runtime flag nothing in
# the tree records, and configuration is never read at its point of use. The home is
# `namelist.jaxmali`, with `FO_MODES` in `core/config.py` and `apply_fo_modes` as the one resolver.
#
# TWO clauses:
#   A. the three env names appear in `src/` only inside `solve.py`'s resolver, which is
#      where a run-level override is interpreted: one reader, not N call sites;
#   B. no module under `src/` reads them from `os.environ` except that resolver.
# `JAXMALI_FO_DERIVATIVE_PC` is not in this set: the derivative preconditioner is a per-backend
# argument, and its override is read by one other resolver, `solver/factory.derivative_pc_for_case`,
# declared and fired by
# `test_a_CALLERs_derivative_pc_reaches_ITS_context_and_two_backends_DIFFER_in_ONE_process`.


def test_no_derivative_SPELLING_is_read_from_the_ENVIRONMENT_at_point_of_use() -> None:
    """The shipping configuration is the case's `namelist.jaxmali`.

    The environment variable is the run-level override and has exactly one reader.
    """
    check_no_spelling_is_read_from_the_environment()


# ---------------------------------------------------------------------------
# The gate survey: the threshold survey, walked mechanically.
#
# The threshold survey is seven hand-authored ranks, and `thresholds.py`'s completeness check
# asserts only that each of those seven carries a declaration. That is a check against a list, and a
# list cannot contain what its author was not thinking about: the seven ranks are an
# extent-and-geometry survey (flotation, dynamic extent, the front, the argmin, the flood fill), and
# the walk is what reaches the thermal path, where the pressure-melting-point basal switch and the
# Paterson-Budd switch temperature are registered as UNCLASSIFIED with triggers.
#
# What is walked, and why this shape. Every value-producing ordered comparison in the physics
# modules. "Value-producing" excludes `if`/`assert`/`while` tests, which is not a convenience: a
# host `if` on a traced array raises, so a guard-position comparison is a scalar by construction and
# cannot be a field gate. That leaves exactly the comparisons that build masks.
#
# The granularity is per function, with the site count asserted. Per site would key on expression
# text that legitimately changes; per module would let a new gate hide inside `mali_masks`. Per
# function plus a count fails on both — a new gate anywhere, and a whole new gating function.
#
# Every row names its owner, and the owner classes are obligations rather than labels: a
# `threshold:<name>` row must resolve to a `thresholds.THRESHOLDS` declaration, a `ramp:<func>` row
# to a `RAMP_SITES` call site. `domain` is the one class that owes nothing, and it owes nothing for
# a reason stated at three separate laws: `h > 0` is the domain boundary, not a threshold with a far
# side, so there is no sub-cell contour position to represent and smoothing it would assign ice
# physics to cells with no ice.
# ---------------------------------------------------------------------------

#: The module trees the survey covers: the physics layers plus the two
#: model-defining files. `solver/`, `mesh/fem.py`, `mesh/io.py` and `validation/`
#: are out of scope and that is a scoped claim, not an omission — their
#: comparisons are topology (index ranges, pad slots), numerics (KSP reasons,
#: iteration counts) or fixture assertions, none of which gate a physical field.
#: `mesh/operators.py` is in scope: it holds the smooth combining algebra.

#: The owner classes and what each one owes. Mirrors `FORM_INSTRUMENT`'s
#: invariant: the obligation follows from the class, never declared per row.

#: (module, enclosing function) -> (site count, owner). The count is the half that
#: makes this fail on a new gate inside an already-registered function.


def test_every_boolean_gate_on_a_physical_field_is_registered() -> None:
    """The survey, walked — found vs registered, both directions, per function.

    Raises:
        AssertionError: A negative control does not fire.
    """
    from jaxmali.parameterizations import thresholds as th

    found = gate_walk()
    gate_check(GATE_SITES, found)

    # ---- coverage asserted by negative control (the closing-gate row's pattern) --------------
    # Drop a registered row and the walk must FAIL. Without this the survey
    # could be an empty register over an empty walk and read green.
    victim = ("parameterizations/extent.py", "_mali_cell_mask")
    nc = {k: v for k, v in GATE_SITES.items() if k != victim}
    assert len(nc) == len(GATE_SITES) - 1, "the NC did not remove its victim"
    try:
        gate_check(nc, found)
    except AssertionError as e:
        assert "UNREGISTERED" in str(e) and "_mali_cell_mask" in str(e), (
            f"the NC fired on the wrong assertion: {e}"
        )
    else:
        raise AssertionError(
            "NEGATIVE CONTROL FAILED: dropping _mali_cell_mask from the register left "
            "the survey green, so it cannot see an unregistered gate at all"
        )
    # ...and the count half needs its own control, because the two clauses fail
    # on different defects and a register that catches only new functions would
    # miss a new gate inside `_mali_cell_mask`.
    nc2 = dict(GATE_SITES)
    nc2[victim] = (nc2[victim][0] - 1, nc2[victim][1])
    try:
        gate_check(nc2, found)
    except AssertionError as e:
        assert "boolean gates, registered" in str(e), f"the count NC fired wrongly: {e}"
    else:
        raise AssertionError(
            "NEGATIVE CONTROL FAILED: an undercounted row read green, so a gate "
            "added inside an existing function would never be seen"
        )

    n_sites = sum(len(v) for v in found.values())
    by_class: dict = {}
    for _k, (_c, owner) in GATE_SITES.items():
        by_class[owner.split(":", 1)[0]] = by_class.get(owner.split(":", 1)[0], 0) + 1
    unclassified = [t.name for t in th.THRESHOLDS if t.form == th.UNCLASSIFIED]
    print(
        f"\nW1 SURVEY: {n_sites} value-producing boolean gates on physical fields "
        f"across {len(found)} functions in {len(GATE_TREES)} trees, all registered. "
        f"owners by class: {dict(sorted(by_class.items()))}. "
        f"THRESHOLDS {len(th.THRESHOLDS)} rows, {len(unclassified)} UNCLASSIFIED "
        f"({unclassified}) — both found by this walk, neither by a gate"
    )


# ---------------------------------------------------------------------------
# The ramp census: can this width converge at all?
#
# The kernel's `M1 = -w^2/56` settles the per-element accuracy question and does not settle the
# model's: the error is a sum over the evaluation points inside the band, so it depends on the
# width's own construction. Where a width is built from the same neighbour difference the ramp
# gates, `|gated| / width` is scale-invariant and no narrowing empties the band.
#
# Why it must be A row rather than A note — the failure is invisible to every other gate we have. A
# scale-invariant ramp passes its bitwise hard-limit gate (at width exactly 0 compact support makes
# every ramp its own boolean), passes its coherent-step acceptance (fractional everywhere means a
# derivative everywhere), and reads CLOSED in the status table. Only a narrowing sweep tells the two
# apart.
# ---------------------------------------------------------------------------


def test_every_ramp_call_site_in_src_is_registered_with_its_width() -> None:
    """The ramp register, walked against `src/`, plus the convergence criterion."""
    check_every_ramp_site_is_registered()


# ---------------------------------------------------------------------------
# The value-jump row: the classification. **This RUNS before any sweep**, and getting it wrong is
# expensive in the direction nobody checks.
#
# The question is not "is this a threshold". It is **does the gated value jump at the switch, or
# only its derivative**, and the three answers owe three different things:
#
#   jumps           -> a ramp is owed. The boolean destroys a real term.
#   c0_kink         -> **leave it alone.** AD is already correct on a C0 kink:
#                      right almost everywhere, one-sided on a measure-zero set,
#                      no delta, nothing destroyed. The model already relies on
#                      this everywhere a `max`/`min` appears.
#   off_value_path  -> nothing owed; the comparison gates no physical value.
#
# Why the middle one is the point. A uniform "ramp every threshold" pass would smooth the
# Paterson-Budd flow law — whose two branches are fitted to meet (measured: 0.2174 % apart at the
# switch, and A0_warm would need to be 1736.7755 for an exact meet against the published 1733.0,
# i.e. rounding at four significant figures). Smoothing it perturbs fitted empirical PHYSICS and
# breaks bitwise agreement with both MALI and Albany, which share the literals, **for zero gradient
# gain**. That is a degradation dressed as a fix, and only a value-jump classification refuses it.
#
# Decided numerically, not by reading. Where both branches are closed-form this row evaluates them
# at the switch; where the branch is a whole solve the witness cites the banked measurement. A
# classification with no witness is an opinion.
# ---------------------------------------------------------------------------

#: (module, function) -> {class: count}. The counts must sum to the site count in
#: `GATE_SITES`, which is what makes this a per-gate split rather than a
#: per-function label — several functions are genuinely mixed
#: (`vertical_temperature_solve` carries two C0 caps, one numerics deadband and
#: two real jumps), and a uniform label would hide exactly the rows that matter.


def test_the_value_jump_classification_is_decided_numerically() -> None:
    """Classify by value jump before sweeping, with witnesses."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from jaxmali.parameterizations import rheology as rh

    # ---- (a) the CLOSED-form witnesses, recomputed here -------------------
    # Not transcribed: a constant copied out of an inspection is a second copy
    # of a measured array, and this repo has been bitten by that twice.
    T = rh.PB1982_SWITCH_T
    R = rh.IDEAL_GAS_CONSTANT
    cold = rh.PB1982_A0_COLD * float(jnp.exp(-rh.PB1982_Q_COLD / R / T))
    warm = rh.PB1982_A0_WARM * float(jnp.exp(-rh.PB1982_Q_WARM / R / T))
    pb_jump = abs(warm - cold) / max(abs(warm), abs(cold))
    assert pb_jump < 5e-3, (
        f"Paterson-Budd's branches are {pb_jump:.4%} apart at the switch — if this "
        "grew, the two literals are no longer fitted to meet and the law is NOT C0"
    )
    # the derivative jump is the activation-energy ratio, which is what makes the
    # C0-ness structural rather than coincidental
    dratio = (warm * rh.PB1982_Q_WARM) / (cold * rh.PB1982_Q_COLD)
    assert_the_jump_classes_and_their_witnesses(dratio, pb_jump)
