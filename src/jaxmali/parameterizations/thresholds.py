"""The threshold declaration table: the computed half of the defect register.

A consistency bug and a blindness defect present identically in a status table and differ in every
step of their remedy, so the instrument a threshold owes is decided by its form, and the
classification lives here as data with a firing test
(`tests/unit/test_declared_variants.py::test_every_threshold_declares_a_form_and_its_instrument`).
It sits in ``parameterizations/`` because that is where the model-side thresholds are: a register
spanning the layer (``extent.py``, ``melt.py``, ``mesh/operators.py``, ``model.py``) plus the two
seam-side entries, which no single existing module could hold.

The four forms do not flatten. Applied to ``bedTopography``, "reproduce it first" would mean
reproducing a fabricated bathymetry's derivative. Applied to GLP, "MALI's adjoint is wrong" is
false: it is exactly right, for a forward that had already destroyed the term.

Passing FD gates carry no information about staircases. ``selection_stable`` and per-cell step
capping are correct for FD gates, and they hide a staircase, whose misprediction lives inside the
filtered region: "the FD rows are green" never means "no staircase here".
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------
# The four forms, and the instrument each one owes. A row cannot claim an instrument that does not
# follow from its form, because the test checks this dict rather than the prose.
# --------------------------------------------------------------------------
FORMS: tuple[str, ...] = (
    "consistency",
    "blindness",
    "unreachable",
    "forward-discretization",
)

#: A form may be withheld, but only by naming the classification as the first deliverable. An
#: unclassified row owes no instrument (the instrument follows from the form) and must carry a
#: trigger.
UNCLASSIFIED = "unclassified"


#: Entailed by the form, never declared independently: must FO reproduce it? Reproducing a
#: consistency bug would reproduce a bug; failing to reproduce a blindness defect would mean our
#: kernel is not Albany-faithful.
FORM_FO_MUST_REPRODUCE: dict[str, bool | None] = {
    "consistency": False,
    "blindness": True,
    "unreachable": None,
    "forward-discretization": None,
}

FORM_INSTRUMENT: dict[str, str] = {
    "consistency": (
        "MALI-side FD of MALI's OWN forward — never the cross gate, which is "
        "circular — then FD on the FO side"
    ),
    "blindness": (
        "a COHERENT FINITE STEP above the flip scale, realised objective as the "
        "oracle, distribution not one draw"
    ),
    "unreachable": (
        "a window-length sweep: the gap at N in {1, 5, 10}, MONOTONE GROWTH "
        "asserted GONE, with an N=1 control"
    ),
    "forward-discretization": (
        "reproduce Albany's FORWARD first (entry identity / per-term vacuity "
        "guard), THEN take the derivative"
    ),
}


# --------------------------------------------------------------------------
# Which gate is admissible as proof, decided by the form.
#
# `FORM_INSTRUMENT` above says what each form owes in prose; this says it as data, with what is
# inadmissible and why. FO reproduces MALI's forward exactly and MALI's adjoint wherever MALI's
# adjoint is the derivative of that forward, so wherever it is not, the form decides which gate may
# be cited as proof. Using the wrong instrument is silent: a consistency bug closed by the cross
# gate and a blindness defect closed by an AD-vs-FD row both read as "closed, gate green" in a
# status table.
# --------------------------------------------------------------------------
GATE_KINDS: tuple[str, ...] = (
    "fd_own_forward",  # FD against the solver's own forward
    "fd_reference_side",  # FD of MALI's own forward, MALI side alone
    "coherent_finite_step",  # a coherent step above the flip scale, realised objective
    "axis_sweep",  # N in {1,5,10}, the growth structure asserted gone
    "entry_identity",  # entry-by-entry / per-term vacuity against Albany's forward
    "cross_solver",  # two solvers' gradients compared
    "ad_vs_fd",  # AD against FD on the same forward
    "single_point",  # one comparison at one window length
    # A declared variant's own forward deliberately differs from Albany's, so "reproduce Albany's
    # forward first" is not the obligation there; bounding the consequence is. Admissible for
    # `forward-discretization` only, and only with a pre-registered band, which the gate checks in
    # the status text: a band chosen after the number is a description, not a bound.
    "materiality_bound",
)

FORM_ADMISSIBLE_GATE_KINDS: dict[str, tuple[str, ...]] = {
    "consistency": ("fd_own_forward", "fd_reference_side"),
    "blindness": ("coherent_finite_step",),
    "unreachable": ("axis_sweep",),
    "forward-discretization": ("entry_identity", "materiality_bound"),
}

#: Textual markers that identify a number's gate kind in prose.
#:
#: The closing-gate row checks the `closing` tuple, and a tuple is not what a reader sees: a row can
#: declare an admissible closing kind while its status string advertises an AD/FD ratio, the kind
#: that cannot see a blindness defect. A declaration whose prose cites an inadmissible number will
#: be quoted wrongly.
#:
#: So the status string is checked too: it must cite a number of the closing kind and must not cite
#: one of an inadmissible kind. Markers, not parsing: a lint on the words the record uses.
GATE_KIND_STATUS_MARKERS: dict[str, tuple[str, ...]] = {
    "ad_vs_fd": ("AD/FD", "AD-vs-FD", "AD vs FD", "ad_vs_fd", "adjoint/FD", "AD-FD"),
    "cross_solver": ("cross gate", "cross-solver", "cross_solver", "cross-gate"),
    "coherent_finite_step": ("coherent-step", "coherent step", "coherent_finite_step"),
    "fd_own_forward": ("FO-side FD", "FD on our", "own-forward FD", "fd_own_forward"),
    "fd_reference_side": ("MALI-side FD", "fd_reference_side"),
    "axis_sweep": ("sweep", "axis_sweep", "N in {"),
    "entry_identity": ("entry-identical", "entry identity", "entry_identity", "vacuity"),
    "single_point": ("single point", "single_point"),
    "materiality_bound": ("materiality bound", "materiality_bound"),
}

#: The named failure, per form. Each entry is a receipt, not a caution.
FORM_INADMISSIBLE_GATE_KINDS: dict[str, dict[str, str]] = {
    "consistency": {
        "cross_solver": (
            "CIRCULAR. The cross gate compares our adjoint to MALI's, and the claim "
            "under test is that MALI's is not the derivative of MALI's own forward. "
            "What settles it is MALI-side FD ALONE (which read 0.31-0.53 of MALI's "
            "own banked dgdp and matched OURS to 5e-08), then FD on the FO side"
        ),
    },
    "blindness": {
        "ad_vs_fd": (
            "BOTH ARMS MOVE TOGETHER. FD of a staircase reproduces the staircase, so "
            "the two arms agree on a derivative that is physically wrong — which IS "
            "the defect. Step capping and `selection_stable` are CORRECT for an FD "
            "gate and are exactly what hid the GLP staircase for months"
        ),
        "cross_solver": (
            "AGREEMENT IS EXPECTED HERE AND PROVES NOTHING: FO is REQUIRED to "
            "reproduce the blindness (that is what Albany-faithfulness means), so "
            "the two kernels agreeing is the precondition, not the proof"
        ),
    },
    "unreachable": {
        "single_point": (
            "A SMALLER GAP WITH THE SAME SHAPE must not pass. What the form owes is "
            "the STRUCTURE: the gap at N in {1,5,10} with monotone growth asserted "
            "GONE and an N=1 control — MALI's own reads 2.161e-07 -> 4.284e-02, "
            "x1.982e+05, and any single point of that curve looks fine on its own"
        ),
    },
    "forward-discretization": {
        "ad_vs_fd": (
            "AN AD-vs-FD ROW CANNOT CATCH A WRONG FORWARD — both arms evaluate the "
            "same forward, so a corrupted one moves them together and the row still "
            "passes. Measured on the z(H) geometry row: scaling the "
            "elevation chain by 1.0000001 PASSED; only severing the derivative path "
            "fired it, at 8.5e-02. This form's defect IS in the forward"
        ),
    },
}


# --------------------------------------------------------------------------
# The discriminator: three questions, answerable by reading the discretization, before any solve. It
# is code rather than prose so a new threshold is screened the same way.
# --------------------------------------------------------------------------
GRAD_PATH = ("zero", "branch-only", "live", "n/a")
CROSSING = ("coherent", "event-sparse", "n/a")


def screen(grad_path: str, a_live_gate_can_cross: bool, crossing: str) -> str:
    """The blindness screen: (a) + (b) + (c), before a single solve.

    (a) is there a gradient path through the term? GLP: branch terms only, the migration term
    exactly zero. ISMIP6 BMB: dM/dH exactly zero at grounded cells. Cell mask: zero by construction
    (host ints, the piecewise-constant convention).

    (b) can any live gate cross it? GLP: no, step-capped. Cell mask: no, ``selection_stable`` plus
    capping.

    (c) is the crossing coherent, or event-sparse? GLP and the cell mask: coherent. Flood fill:
    coherent by construction but event-sparse, which makes it a trigger rather than a gate.

    A destroyed path + no live gate able to cross + a coherent crossing is the blindness signature.

    This is a screen, not the verdict. The confirmation is whether MALI-side FD of MALI's own
    forward disagrees with MALI's adjoint: disagrees -> consistency; agrees while both are
    physically wrong -> blindness. "Does FO reproduce it" is not the assigner: that is entailed by
    the class, and it is unanswerable for a term not yet built.

    Args:
        grad_path: The gradient path through the term, one of `GRAD_PATH`.
        a_live_gate_can_cross: Whether any live gate can cross the threshold.
        crossing: The crossing, one of `CROSSING`.

    Returns:
        ``"blindness"``, ``"blindness/trigger-only"`` (the event-sparse case) or
        ``"not-blindness"``.

    Raises:
        ValueError: ``grad_path`` or ``crossing`` is not one of its values.
    """
    if grad_path not in GRAD_PATH:
        raise ValueError(f"grad_path must be one of {GRAD_PATH}, got {grad_path!r}")
    if crossing not in CROSSING:
        raise ValueError(f"crossing must be one of {CROSSING}, got {crossing!r}")
    if grad_path not in ("zero", "branch-only") or a_live_gate_can_cross:
        return "not-blindness"
    if crossing == "coherent":
        return "blindness"
    if crossing == "event-sparse":
        return "blindness/trigger-only"
    return "not-blindness"


@dataclass(frozen=True)
class Threshold:
    """One declared threshold. Every field is load-bearing; see the module test."""

    name: str
    where: str  # module:symbol the threshold lives at
    form: str  # one of `FORMS`, or `UNCLASSIFIED`
    grad_path: str  # diagnostic (a)
    a_live_gate_can_cross: bool  # diagnostic (b)
    crossing: str  # diagnostic (c)
    fd_confirmation: str  # what MALI-side FD of MALI's forward showed
    gates: tuple[str, ...]  # test files carrying the instrument; () => needs a trigger
    trigger: str | None  # required when gates is empty, or when `UNCLASSIFIED`
    survey_rank: int | None  # the threshold survey's rank, None when not in the survey
    status: str
    #: The first question, before any sweep: does the gated value jump at the switch, or only its
    #: derivative? Decided numerically by evaluating both branches at the switch. See
    #: VALUE_JUMP_KINDS.
    value_jump: str
    #: The number that decided it, and where it came from. A classification with
    #: no witness is an opinion.
    jump_witness: str
    #: The capability that owns this threshold, or None when it belongs to none by
    #: decision, which then requires either a trigger or a closed status: "owned by nobody, no
    #: trigger, not closed" is the shape of a carried list that only grows.
    milestone: str | None = None
    #: ``(gate_kind, gate_file)`` for the instrument that closed this row, or None while it is
    #: not closed by a gate. The kind is checked against FORM_ADMISSIBLE_GATE_KINDS: a blindness row
    #: closed by an AD-vs-FD gate fails, a consistency row closed by the cross gate fails.
    closing: tuple[str, str] | None = None

    @property
    def instrument(self) -> str:
        """Owed by the form, not declared per row: that is the invariant."""
        if self.form == UNCLASSIFIED:
            return "none owed until classified; the classification IS the deliverable"
        return FORM_INSTRUMENT[self.form]

    @property
    def fo_must_reproduce(self) -> bool | None:
        """Entailed by the form. See FORM_FO_MUST_REPRODUCE."""
        if self.form == UNCLASSIFIED:
            return None
        return FORM_FO_MUST_REPRODUCE[self.form]


# --------------------------------------------------------------------------
# The declarations. The survey's ranks 1-7 must all appear (asserted); the consistency, unreachable
# and forward-discretization entries are here too, because a table carrying only the blindness ranks
# would not exercise the taxonomy it enforces.
# --------------------------------------------------------------------------
THRESHOLDS: tuple[Threshold, ...] = (
    Threshold(
        name="glp_sub_element_grounded_fraction",
        where=(
            "parameterizations/extent.py:albany_grounded"
            " -> solver/fo/assembly.py:_glp_grounded_factor"
        ),
        form="blindness",
        grad_path="branch-only",  # the migration term is exactly zero
        a_live_gate_can_cross=False,  # step-capped
        crossing="coherent",
        fd_confirmation="agree — both sides reproduce the staircase",
        gates=("tests/petsc/test_fo_glp_staircase.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "the gated VALUE is Albany's basal friction coefficient: grounded keeps "
            "beta, floating sets it to 0. beta is O(1e8) Pa s/m on the staged decks, so "
            "the jump IS the whole term"
        ),
        survey_rank=1,
        status=(
            "CLOSED — declared variant extent.grounded_area_fraction accepted on the "
            "COHERENT-STEP arm at the physical 1 m grounding-line step, "
            "|r-1| = 2.24e-05; the class changed staircase -> KINK. Faithfulness "
            "ASSERTED: the two kernels agree on `fd` to 3.11e-07"
        ),
        milestone="the grounding-line parameterization's coverage",
        closing=("coherent_finite_step", "tests/petsc/test_fo_glp_staircase.py"),
    ),
    # ---- survey rank 2 -------------------------------------------------------
    Threshold(
        name="cell_dynamic_thickness_mask",
        where="parameterizations/extent.py:mali_masks (MASK_DYNAMIC_ICE)",
        # Five consumers, the fifth declared in its own row below
        # (`lateral_front_traction_sideset`), because a consumer with no declaration is one the
        # parsing test cannot see:
        # 1. the FEM cull (mesh/fem.py, `fem_triangle_vertices`)
        # 2. edge-velocity zeroing (solver/fo/head.py's `keep`, solver/mali/fields.py's
        #      `_normal_velocity`)
        # 3. extension re-selection (extent.py:marine_extension_map)
        # 4. front maintenance (front.py seeds iceberg removal on `grounded & dynamic`, gates both
        #      grow sets and every island phase on the threshold)
        # 5. the lateral / front-traction sideset (mesh/fem.py: both selection conditions key on the
        #      dynamic bit)
        #
        # The velocity-objective decomposition below is structurally blind to the fourth: front.py
        # acts on state.H in the prognostic loop.
        form="blindness",
        grad_path="zero",  # host ints, the piecewise-constant convention
        a_live_gate_can_cross=False,  # selection_stable + capping
        crossing="coherent",
        fd_confirmation="agree",
        gates=("tests/petsc/test_fo_mask_staircase.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "u_edge is KEPT or ZEROED - the jump is the edge velocity itself. Banked: "
            "the zeroing carries 53.7 % of the -1.040950e+02 objective jump"
        ),
        survey_rank=2,
        status=(
            "CLOSED — the variant's COHERENT-STEP acceptance "
            "PASSES on the CORRECTED (derived) criterion, "
            "test_fo_mask_staircase.py::"
            "test_the_velocity_variant_meets_its_derived_capacity: "
            "the admissible saturated arm reads share 0.756 = 0.886x the "
            "DERIVED positional capacity 0.8547 (E-weighted tangent/secant "
            "over the 11 flipping cells at the derived widths; the original "
            "|ratio-1| <= 0.05 was a RATIO statistic at a probe whose "
            "capacity is 0.855 — unachievable by any tangent, the same "
            "criterion correction BMB's row took), and the linear-regime arm "
            "meets the ORIGINAL 0.05 where nothing saturates (M(0.5) = "
            "0.0352, converging). The lateral channel is measured at ~0 on "
            "this probe (share -0.0002 under the union superset). "
            "History — characterization (adjoint underpredicted the coherent "
            "11-cell crossing 1.65x, ratio 0.6065), DECOMPOSED "
            "(zeroing 53.7%, cull 47.8%, cross -1.6% OF THE VELOCITY OBJECTIVE — "
            "extension re-selection is not separated from the cull arm and front "
            "maintenance cannot appear in it at all), so neither half meets the "
            "acceptance contract alone. STEP 2's EDGE HALF IS BUILT "
            "(extent.dynamic_fraction + dynamic_fraction_edges, config "
            "`dynamic_extent_smoothing='inherit'`): M falls 2.641857 -> "
            "1.833076, removing 51.9% of the misprediction ENERGY against the "
            "attributed 53.7%, with NO shape change (element counts identical). The "
            "row ASSERTS it is not sufficient — the element weights + Dirichlet rows "
            "and the lateral sideset are still open. FO's REPRODUCTION of Albany's "
            "now ASSERTED rather than claimed: at MALI's own probe "
            "(band identical cell-for-cell), M = ||v_fd - v_an||/||v_an|| reads "
            "2.641857e+00 against a 5.275657e-04 no-flip floor, 5008x separation, "
            "with 77.17% of the misprediction energy on the newly-zeroed edges. "
            "Variant step 2 landed (the FEM ramp + fixed capacity + traced "
            "weights + the smooth lateral weight); the MALI backend declares "
            "smooth_dynamic_extent REFUSED, so the acceptance's home is FO-side"
        ),
        milestone="the marine-margin retreat gradient",
        closing=("coherent_finite_step", "tests/petsc/test_fo_mask_staircase.py"),
    ),
    # ---- survey rank 2, second consumer ------------------------------------
    # Not an independent threshold, and it owes no variant of its own: it is rank 2's threshold read
    # at a different object, so it rides rank 2's variant. It is declared so the parsing row can see
    # it. Both selection conditions in `mesh/fem.py` key on `config_dynamic_thickness`:
    # * `is_boundary` requires a missing adjacent triangle, and triangles are culled by
    #     `fem_triangle_vertices(..., dynamic_bit=)`;
    # * `on_margin_c` requires a non-dynamic cell neighbour, `~dyn_c`, which is
    #     `cell_mask & dynamic_bit`.
    #
    # So the dynamic-thickness threshold selects where the calving-front traction is applied.
    Threshold(
        name="lateral_front_traction_sideset",
        where="mesh/fem.py:197-213 (margin_edge -> lateral_elems / lateral_sides)",
        form="blindness",
        # (a) the membership is a host-side integer set (`lateral_elems` is numpy int64 and part of
        # `ctx_key` in head.py), so d/d(membership) does not exist. The traction's dependence on H
        # within the selected set is live and is covered by the thickness entry of
        # test_fo_assembly's _GRAD_LIVE.
        grad_path="zero",
        a_live_gate_can_cross=False,  # the same selection_stable + capping as rank 2
        crossing="coherent",  # the front moves coherently; it is rank 2's crossing
        fd_confirmation=(
            "agree — it is rank 2's threshold, and rank 2's MALI-side FD agrees "
            "while both sides are physically wrong"
        ),
        gates=(
            "tests/unit/test_velocity_inputs.py",
            "tests/benchmarks/test_fem_construction.py",
            "tests/petsc/test_fo_mask_staircase.py",
        ),
        trigger=(
            "HAS ITS OWN SELECTOR — `lateral_front_smoothing`, split out of rank 2's because "
            "riding it made the smooth weight engage on `capacity_lateral is not None` alone, so "
            "populating the lateral SUPERSET (structural, bitwise) would have switched on "
            "fractional hydrostatic pressure at the front. THE SMOOTH WEIGHT IS BUILT (the last "
            "kernel consumer): `extent.lateral_margin_fraction` — the hard rule's own "
            "composition (own triangle dynamic AND across not AND some edge cell non-dynamic "
            "non-Dirichlet, OR->max/AND->x/NOT->1-x), wired in `build_fem_grid` (forward) and "
            "`fo_lateral_weight_of_thickness` (the theta-sweep), gated bitwise at the hard limit "
            "and sweep-vs-construction (the lateral-weight row) with the law's own composition "
            "row in test_velocity_inputs. It engages exactly where the FEM ramp does (padded + "
            "selector); its isolated share rides the acceptance row. History (what this "
            "replaced): WHAT IS ALREADY GATED, so this is not read as a hole: the MEMBERSHIP "
            "RULE is compared SET-FOR-SET against Albany's own icesheet.exo sidesets on every "
            "staged bundle (test_fem_construction.py:100-101,117 `margin_equal`, asserted not "
            "reported), and the assembled traction is entry-identical against the banked MISMIP+ "
            "8 km residual with a per-term vacuity guard (test_fo_assembly.py:606-608). What is "
            "NOT gated is the STAIRCASE: the 47.8 % cull arm of the decomposition regenerates "
            "`lateral_elems` along with `conn`, so the sideset moves inside that arm without "
            "being separated from it"
        ),
        value_jump="jumps",
        jump_witness=(
            "the calving-front traction is APPLIED or NOT on the selected sideset; the "
            "jump is the whole lateral term, measured at 0.09 % of the momentum budget"
        ),
        survey_rank=2,
        status=(
            "SPLIT, because ONE word was covering two states. "
            "(i) AS AN INSTRUMENT: CLOSED with rank 2's "
            "COHERENT-STEP acceptance — the "
            "smooth membership is built (extent.lateral_margin_fraction), "
            "gated bitwise at the hard limit (the lateral-weight row) with the law's "
            "composition row, and its isolated channel is MEASURED at ~0 on "
            "the acceptance probe (share -0.0002 under the union superset, "
            "pinned in the full-variant row). Forward FIDELITY "
            "closed (membership set-for-set vs icesheet.exo; traction "
            "entry-identical; hard limit bitwise). "
            "(ii) AS SHIPPED PHYSICS: NOT LIVE ON ANY DEFAULT PATH. The weight "
            "needs a LATERAL SUPERSET and `fo_static` supplies none, and the design "
            "refuses the trajectory union as a production default (bitwise "
            "precedent, a full adjoint re-bank, and the win available without "
            "it), keeping it to callers that HAVE a trajectory. So the ramp is "
            "reachable and measured, and a production run does not run it. The "
            "selector that says so is `lateral_front_smoothing`, default 'none', "
            "which RAISES rather than degrading when asked for without a superset"
        ),
        milestone="the marine-margin retreat gradient",
        closing=("coherent_finite_step", "tests/petsc/test_fo_mask_staircase.py"),
    ),
    # ---- survey rank 3 -------------------------------------------------------
    Threshold(
        name="ismip6_bmb_active_set",
        where="parameterizations/melt.py:connected_ocean_mask (flotation AND connected ocean)",
        form="blindness",
        grad_path="zero",  # dM/dH exactly zero at grounded cells
        a_live_gate_can_cross=False,  # the FD rows only ever probed active cells
        crossing="coherent",
        fd_confirmation="n/a — JAX-side, so the variant is ours to declare",
        gates=(
            "tests/benchmarks/test_bmb_staircase.py",
            "tests/petsc/test_fo_bmb_variant.py",
        ),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "melt M or exactly 0. Banked: a coherent 5-cell grounding-line crossing "
            "switches 2.8e7 m3/yr of melt on and the boolean gradient predicts 0.00 % "
            "of it"
        ),
        survey_rank=3,
        status=(
            "CLOSED — proportional connectivity (operators.flood_fill_fraction) "
            "accepted, on the COHERENT-STEP arm against the REALISED (hard) "
            "objective: the coherent-step share of a 2.8e7 m3/yr melt switch-on "
            "goes 0.000000 (default, total blindness, asserted) -> +0.810843 "
            "(variant, the C2 quintic since the kernel migration; the "
            "sigmoid-era pair was +0.219358 against 0.217985), against a kernel "
            "capacity of 0.814939 DERIVED at 0 solves from the sigmoid-era "
            "artifact's positions BEFORE the kernel changed and matched to six "
            "digits — agreement 0.5 %, so the variant delivers the ramp's own "
            "slope. |g| on the crossing band 0.0 -> 1.0e7 (was 1.38e6). "
            "RE-CLOSED after the coherent-step arm found the variant's "
            "gradient WRONG-SIGNED at -0.010926: ismip6_tf_at_draft applied the "
            "membership fraction twice, idempotently on booleans and not on "
            "fractions, and the NONLOCAL basin mean turned five cells into a "
            "basin-wide melt change of the opposite sign. The previous closure "
            "cited numbers of the kind FORM_INADMISSIBLE_GATE_KINDS rules out for "
            "blindness, which cannot see this defect at all"
        ),
        milestone="the floating basal melt at flotation",
        closing=("coherent_finite_step", "tests/benchmarks/test_bmb_staircase.py"),
    ),
    # ---- survey rank 4, classified by source read ---------------------------
    Threshold(
        name="marine_extension_source_argmin",
        where="parameterizations/extent.py:marine_extension_map (the argmin source selection)",
        # Blindness, and the three alternatives are each excluded by a read:
        #
        # * not forward-side discretization: that form is "our discretization differs from Albany's,
        #     with no adjoint defect on either side", and ours does not differ:
        #     `marine_extension_map` implements Albany's own rule from
        #     `Interface_velocity_solver.cpp:1189-1234` term for term, including the `bed < 0` test
        #     against zero rather than sea_level, the `lowerSurface + H` score, and ties going to
        #     the lowest local slot as the source's strict `<` does while scanning edges in order.
        # * not consistency: our adjoint is the derivative of our forward (FO-side FD reads 1.000000
        #     on both bedTopography and thickness). MALI's extension defects are MALI-side cotangent
        #     routing, a different mechanism.
        # * not unreachable: the sensitivity exists and is exported; `extended_margin_fields`
        #     computes the extended geometry inside the traced graph.
        #
        # So the adjoint is exact for a forward that makes a hard integer choice of which neighbour
        # supplies the scaffold column, and the physical dependence of that column on its
        # surroundings is what the discretization destroyed. That is the blindness form, and the
        # remedy is a declared variant (a weighted source rather than an argmin), not a fix.
        form="blindness",
        grad_path="zero",  # the routing weights jump; the argmin returns an index
        a_live_gate_can_cross=False,  # selection_stable freezes the selection explicitly
        crossing="coherent",
        fd_confirmation=(
            "agree — both sides reproduce the hard pick, which is the blindness "
            "signature rather than a disagreement to diagnose"
        ),
        gates=(
            "tests/petsc/test_fo_adjoint.py",
            "tests/benchmarks/test_fem_construction.py",
            "tests/unit/test_velocity_inputs.py",
        ),
        trigger=(
            "CHARACTERIZED — THE REMAINING WORK IS THE VARIANT, a WEIGHTED "
            "SOURCE (a softmin over eligible neighbours) rather than an argmin, and it "
            "is NOT built. Measured on humboldt3km, one-sided +d on 19 of 20 source "
            "cells (cell 950 excluded: it grounds when thickened, flipping flotation on "
            "its own): a coherent 5-target source switch mispredicts by "
            "M = 3.111e-01 at eps +10 m and 2.881e-01 at +20 m against a blind floor of "
            "2.114e-02 — 14.7x and 13.6x separation — with the median realised fraction "
            "0.849 and 0.797, i.e. 15.1 % and 20.3 % of the predicted change DID NOT "
            "HAPPEN. The probe crosses ONLY rank 4: 0 dynamic-mask flips, 0 flotation "
            "flips, 0 target-set change, all asserted. FILTERED PROBES REPORTED: the "
            "NEGATIVE direction is contaminated at every amplitude (thinning marginal "
            "ice crosses ranks 1 and 2 first — at -10 m, 6 argmin flips but also 3 mask "
            "and 5 flotation), and eps >= 50 m buys more flips at the cost of 1 mask "
            "flip and a 2-cell target-set change. "
            "AND IT IS THE ONLY STAGED FIXTURE THAT CAN CARRY IT "
            "— measured at zero cost, which is also the provenance of the "
            "withdrawn numbers. Per bundle, targets / multi-eligible / DEGENERATE "
            "(second-best minus best == 0 exactly): mismip8km 13/7/7, "
            "stiffness8km 13/7/7, dome2km 120/84/84, shelf_carved 119/85/85, "
            "humboldt3km 36/26/**0**. So on FOUR of five bundles every "
            "multi-eligible target is an exact TIE and the argmin cannot be crossed "
            "by any perturbation — a characterization row written there would pass "
            "while measuring nothing, which is exactly how the uniform-100 m MISMIP+ "
            "figures (1.17-1.66, post-routing 1.265, 17/26 probes) came to be "
            "WITHDRAWN. humboldt's gaps are median **18.94 m** with a minimum of "
            "**0.1316 m**, and that minimum IS the flip scale the coherent probe must "
            "exceed. The instrument is the standing blindness pattern: a coherent "
            "finite step above the flip scale, realised objective as the oracle, the "
            "DISTRIBUTION rather than one draw — and the ASSERTED statistic is a "
            "VECTOR NORM, because realised/predicted is a quotient of two linear "
            "functionals of the cotangent and its max over draws is unbounded (the "
            "blind probe reads median 0.999827 with p05/p95 [0.813, 1.124])"
        ),
        value_jump="jumps",
        jump_witness=(
            "the extended cell takes a DIFFERENT source cell's fields; the jump is the "
            "difference between two candidates' values. Characterized at 15.1-20.3 % of "
            "the predicted change"
        ),
        survey_rank=4,
        status=(
            "VARIANT BUILT (`extent.marine_extension_softmin_fields`, "
            "selected by marine_extension_smoothing = 'softmin'): the "
            "compact softmin over eligible neighbours at the DERIVED width (the "
            "score's one-mesh-spacing variation — NOT the eligible spread, which "
            "puts a two-candidate runner-up exactly at the support edge and was "
            "caught degenerate by the gate's first run). Kernel + membership-level "
            "acceptance on an ASSERTED multi-eligible fixture: coherent-step share "
            "2.0000 -> 1.0005 and M 1.0000 -> 0.0005 against the hard realised "
            "selection flip (test_marine_extension_softmin_predicts_the_selection_"
            "flip_the_argmin_cannot). Degenerate targets are BITWISE the argmin "
            "(the default-identity row's driver). Remains OPEN at milestone level: the solve-path "
            "acceptance on a real multi-eligible fixture, and the bed half of the "
            "marine-extension inversion"
        ),
        milestone="inverting for bed or thickness where the marine extension is active",
        closing=None,
    ),
    # ---- survey rank 5, split -----------------------------------------------
    Threshold(
        name="flood_fill_connected_ocean",
        where="mesh/operators.py:flood_fill (connected-ocean gating)",
        form="blindness",
        grad_path="zero",
        a_live_gate_can_cross=False,
        crossing="coherent",
        fd_confirmation="n/a — JAX-side",
        gates=(
            "tests/benchmarks/test_bmb_staircase.py",
            "tests/petsc/test_fo_bmb_variant.py",
        ),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "melt on or off by connectivity - the same jump as ismip6_bmb_active_set, "
            "which it gates"
        ),
        survey_rank=5,
        status=(
            "CLOSED — operators.flood_fill_fraction is the remedy (OR->max, "
            "AND->multiply, bitwise the boolean fill at boolean input) and it is "
            "BUILT on both BMB providers. Closed on the SAME COHERENT-STEP arm as "
            "ismip6_bmb_active_set, and connectivity is the half that carries it: the "
            "boolean mask reads exactly 0 on the crossing band, so the coherent-step "
            "share of the realised switch-on is 0.000000 without this remedy and "
            "+0.810843 with it, against a capacity of 0.814939 (agreement 0.5 %). "
            "CORRECTED: this row carried the SIGMOID-ERA +0.219358 for "
            "a day after the kernel migration re-measured it, "
            "understating a CLOSED capability by 3.7x while its sibling row "
            "(ismip6_bmb_active_set, the same measurement) had been updated -- the "
            "two are the same coherent-step arm and are now written from the same "
            "pair"
        ),
        milestone="the floating basal melt at flotation",
        closing=("coherent_finite_step", "tests/benchmarks/test_bmb_staircase.py"),
    ),
    Threshold(
        name="flood_fill_berg_island_removal",
        where="parameterizations/front.py:remove_icebergs_process, remove_small_islands_process",
        form="blindness",
        grad_path="zero",
        a_live_gate_can_cross=False,
        crossing="event-sparse",  # whole-component events; production calving='none'
        fd_confirmation="n/a — JAX-side",
        gates=(
            "tests/unit/test_front.py",
            "tests/unit/test_front_mass_contract.py",
        ),
        trigger=(
            "HISTORY, superseded (the row read 'BLOCKED BY RANK 2 / "
            "OPEN by dependency / closing=None' while BOTH halves' acceptances "
            "were passing — the two-states-in-one-row staleness the readiness "
            "prompt named): the premise was that the fraction "
            "supplies the recursion but not the inputs. The smooth front path "
            "(`front_fractions`, 04e393e) smooths the mask trio itself, so the "
            "seed and both grow sets are fractions — the dependency dissolved "
            "in the build. The VELOCITY-side 10 m threshold remains the marine-margin retreat's "
            "own "
            "row; this one's mass physics closed on its own instruments"
        ),
        value_jump="jumps",
        jump_witness=(
            "ice is REMOVED; the jump is the removed mass. Banked: the berg gate moves "
            "0.0099 -> 0.9515"
        ),
        survey_rank=5,
        status=(
            "CLOSED — BOTH halves' coherent-step MASS acceptances PASS against "
            "the REALISED (hard) objective with DERIVED criteria, never bands: "
            "bergs share 0.0099 -> 0.9515 with the shelf tangent equal to an "
            "independent closed-form chain oracle at 1e-12, bitwise at "
            "boolean-equivalent states and on the default path; islands share "
            "0.0347 -> 0.3580 == the DERIVED chain capacity to 1e-9 (pattern "
            "(e): every leaf but the escape cell's fraction saturates by the "
            "fixture's design, so out_4 = 50f, out_5 = 15(1-f+f^2), out_6 "
            "structurally CONSTANT — phase 3's channel saturates through the "
            "still-present core, the capacity's named complement at ~37 % of "
            "the realised energy, a second-order composite event no first-order "
            "tangent can carry). The traced-loop row drives both through model.forward's scan "
            "traced/jitted/reverse; hop bound state-free by the triangle "
            "inequality"
        ),
        milestone="inversion with calving enabled",
        closing=("coherent_finite_step", "tests/unit/test_front_mass_contract.py"),
    ),
    # ---- survey rank 6 -------------------------------------------------------
    Threshold(
        name="uphill_margin_edge_zeroing",
        where="parameterizations/extent.py:uphill_margin_edges",
        form="blindness",
        grad_path="zero",  # the cotangent is zeroed consistently (exact-for-implemented)
        a_live_gate_can_cross=False,
        crossing="event-sparse",  # margin-coherent but tiny support
        fd_confirmation="not taken",
        gates=("tests/petsc/test_fo_mask_staircase.py",),
        trigger=(
            "THE ORIGINAL PREMISE IS REFUTED ON THE ACCEPTANCE PROBE: "
            "'support is 29 of 6513 humboldt edges — too small to carry a coherent "
            "gate' measured the SUPPORT, and the acceptance probe measures the "
            "ENERGY — the 4 uphill edges the coherent step ACTIVATES (the probe's "
            "thickening side de-classifies them) carry 13.9 % of the realised "
            "velocity change, and the full variant's derivative on them is EXACTLY "
            "zero (severed == uphill AND zeroed, asserted in "
            "test_the_full_variant_matches_its_positional_prediction_...). So the "
            "factor is now the largest single named remainder of the marine-margin retreat's "
            "velocity "
            "acceptance, and smoothing it (the same Level-1 algebra: the uphill "
            "test is an AND of comparisons over the edge's two cells) is the marine-margin "
            "retreat's work"
        ),
        value_jump="jumps",
        jump_witness=(
            "u_edge -> 0 on the selected edges; banked at 13.9 % of the acceptance "
            "probe's realised energy"
        ),
        survey_rank=6,
        status=(
            "CLOSED (with the marine-margin retreat's COHERENT-STEP acceptance) — smooth form "
            "built "
            "(`extent.uphill_margin_fraction`: gap "
            "ramp at the derived elevation width, dyn riding the shared cell "
            "fraction, margin HARD by stated decision) and wired into the "
            "variant's keep chain (`head.edge_semantics` + `_keep_of_theta`). "
            "Measured on the acceptance probe: the severed set 4 -> 0 (every "
            "previously-zero edge now carries the correct SIGN), full-variant M "
            "0.8035 -> 0.7699, and the culled edge chain's recovery 0.0525 -> "
            "0.7595 — the 2x2's 'upstream-of-output' arm had contained the "
            "uphill energy. The kernel comparison now separates on RECOVERY too: "
            "compact 0.7595 vs sigmoid 0.1454 (5.2x). CLOSED with "
            "the marine-margin retreat's acceptance: the derived-expectation criterion absorbed "
            "the "
            "tangent-vs-saturated-secant magnitude class exactly as predicted "
            "(share 0.886x the derived capacity; linear-regime M(0.5) = 0.0352 "
            "under the original 0.05), and the severed-set-0 assert stands in "
            "the full-variant row"
        ),
        milestone="the marine-margin retreat gradient",
        closing=("coherent_finite_step", "tests/petsc/test_fo_mask_staircase.py"),
    ),
    # ---- survey rank 7 -------------------------------------------------------
    Threshold(
        name="adaptive_dt_whole_second_floor",
        where="model.py:46-66 (the adaptive step's whole-second floor)",
        form="blindness",
        grad_path="zero",  # a staircase in dt
        a_live_gate_can_cross=False,
        crossing="event-sparse",
        fd_confirmation="not taken",
        gates=(),
        trigger=(
            "MEASURED BENIGN at ~5e-8 relative. Trigger: a dt-sensitive "
            "deliverable, or a fixture where the floor binds more than once per run"
        ),
        value_jump="off_value_path",
        jump_witness=(
            "the gated value is the TIMESTEP, a solver control, not a field on the "
            "value path. A ramp on it would smooth a scheduling decision, which is not "
            "physics"
        ),
        survey_rank=7,
        status="footnote — measured benign",
        milestone=None,
        closing=None,
    ),
    # ---- the flotation-crossing step limit (a declared variant) -------------
    Threshold(
        name="flotation_crossing_step_limit",
        where="conservation/mass.py:continuity_process.step_limit_s",
        # `dt_limit = 'flotation_crossing'` (model.adaptive_head asks the continuity process). The
        # step ends where an iced dynamic cell's explicit update would carry it across flotation
        # (the explicit step's swing at the switch, gone at dt/2). Its gates decide a step length,
        # the object the whole-second floor gates, so under the held derivative the limit, like the
        # CFL, carries no gradient; under `through` its crossing time is carried. Off by default:
        # MALI's step wherever no cell crosses.
        form="blindness",
        grad_path="zero",  # a staircase in dt, as the floor's; carried under `through`
        a_live_gate_can_cross=False,
        crossing="event-sparse",
        fd_confirmation=(
            "the through derivative of the limited walk against central FD of the unfloored "
            "limited forward, one binding cell (tests/unit/test_dt_derivative.py)"
        ),
        gates=("tests/unit/test_dt_derivative.py",),
        trigger=(
            "a transient inversion run with dt_limit = 'flotation_crossing' whose walk's step "
            "count or gradient norm jumps on a near-flotation patch (the SO-shaped swing); "
            "until then the limit is off and MALI's step binds everywhere"
        ),
        value_jump="off_value_path",
        jump_witness=(
            "the gated value is the TIMESTEP, a solver control, not a field on the value "
            "path — the whole-second floor's own witness; the limit is MALI's step bitwise "
            "wherever no cell is predicted to cross (asserted on a land bed and on a "
            "thickening marine column)"
        ),
        survey_rank=None,
        status=(
            "BUILT as the declared variant dt_limit = "
            "'flotation_crossing', off by default; the step ends at the predicted crossing "
            "(rule 3b's one form), MALI's step elsewhere. Under the held derivative it is a "
            "staircase in dt like the floor (blindness, not closed — the limit is a step "
            "control, measured benign where it does not bind); under dt_derivative = "
            "'through' its crossing time is carried and the row names the reading"
        ),
        milestone=None,
        closing=None,
    ),
    # ---- consistency ------------------------------------------------------
    Threshold(
        name="movingtop_fabricated_bathymetry",
        where="solver/mali/marshal.py:movingtop_consistent_bed (the shim's volume bed copy)",
        form="consistency",
        grad_path="n/a",
        a_live_gate_can_cross=True,  # MALI-side FD does catch it — that is the form's signature
        crossing="n/a",
        fd_confirmation=(
            "DISAGREES — MALI's own FD reads 0.31-0.53 of MALI's own banked dgdp "
            "and matches OUR adjoint to 5e-08"
        ),
        gates=(
            # The closing gate is first, and it is the FD row, not the cross gate: for a consistency
            # defect the cross gate is circular. The other two characterise MALI's side.
            "tests/petsc/test_fo_adjoint.py",
            "tests/petsc/test_fo_cross_adjoint.py",
            "tests/benchmarks/test_fo_assembly.py",
        ),
        trigger=None,
        value_jump="off_value_path",
        jump_witness=(
            "a consistency defect in the ADJOINT of a shim, not a switch on the value path"
        ),
        survey_rank=None,
        status=(
            "OPEN for the MALI backend, CLOSED for FO. FO-side FD reads 1.000000 on "
            "both bedTopography and thickness. MALI's 0.6756 is DECOMPOSED "
            "and refused FIXTURE-scoped by a computed predicate: a per-CELL "
            "refusal is REFUTED by counterfactual, because zeroing all 56 extension "
            "cells still leaves rel 0.0978 — J^-T is global"
        ),
        milestone="adjoint, tangent-linear and Hessian-vector products",
        closing=("fd_own_forward", "tests/petsc/test_fo_adjoint.py"),
    ),
    # ---- unreachable ------------------------------------------------------
    Threshold(
        name="du_dt_registration_ceiling",
        where="solver/fo/head.py:104-113 records it; the ceiling is MALI's own",
        form="unreachable",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="n/a — there is nothing to compare",
        gates=("tests/petsc/test_fo_coupled_thermal.py",),
        trigger=None,
        value_jump="off_value_path",
        jump_witness=(
            "an export ceiling - the sensitivity cannot be reached at all, so there is "
            "no branch to evaluate on either side"
        ),
        survey_rank=None,
        status=(
            "CLOSED — the ceiling STANDS as a MALI limit and the OWNED "
            "solver has none, which is what the instrument now shows. temperature is "
            "an ELEMENT-RANK field with no nodal parameter space, so the seam cannot "
            "register it and MALI's adjoint severs the thermal feedback in BOTH "
            "directions (the `temperature` refusal forward, "
            "`thermal_output_cotangents` on the return). Measured cost on MALI: "
            "2.161e-07 at N=1 growing to 4.284e-02 at N=10, MONOTONE over ~5 decades. "
            "FO's own FD-vs-adjoint gap on the SAME fixture and composition, over "
            "the AXIS SWEEP the form owes (any one point of either curve looks fine "
            "in isolation): 1.209e-07 / 5.161e-07 / 8.330e-07 at N = 1 / 5 / 10 — every "
            "point inside solver class, and the GROWTH is x6.89 against MALI's "
            "x1.982e+05, so the structure the sweep had to assert gone IS gone"
        ),
        milestone="differentiable thermomechanics",
        closing=("axis_sweep", "tests/petsc/test_fo_coupled_thermal.py"),
    ),
    Threshold(
        name="surface_height_unregistered",
        where="solver/mali/capabilities.py (typed refusal); the registration ceiling",
        form="unreachable",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="n/a",
        gates=("tests/petsc/test_fo_cross_adjoint.py",),
        trigger=None,
        value_jump="off_value_path",
        jump_witness=(
            "a typed refusal, not a branch: `surfaceHeight` is never registered as a "
            "differentiable input, so no cotangent reaches a switch here and there is "
            "no pair of branches to evaluate"
        ),
        survey_rank=None,
        status=(
            "DECLARED REFUSAL. Note the correction: this blocks "
            "registering ELEVATION AS ITS OWN CONTROL. It does NOT explain any share "
            "of bed's gap — MovingTop exports bed's elevation path whenever "
            "ice_thickness is registered, and the measured 10.5%/9.1% is a share of "
            "||g||, not of the gap"
        ),
        milestone="differentiable thermomechanics",
        closing=None,
    ),
    # ---- forward-side discretization --------------------------------------
    Threshold(
        name="glp_cut_element_quadrature",
        where="solver/fo/assembly.py:cut_triangle_quadrature (glp_mode='cut')",
        form="forward-discretization",
        grad_path="live",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="n/a — no adjoint defect on either side",
        gates=(
            "tests/unit/test_fo_cut_quadrature.py",
            "tests/petsc/test_fo_glp_staircase.py",
        ),
        trigger=(
            "THE CONSTRUCTION IS DETERMINED AND NEEDS NO BAND (item 8, "
            "0 solves). Albany zeroes beta at QUADRATURE POINTS, so its assembled "
            "basal term is sum_q w_q beta(x_q) 1[grounded(x_q)] and its refinement "
            "limit IS int_grounded beta — cut-element quadrature, exactly. At "
            "UNIFORM phi sign the indicator is constant over the element and the two "
            "agree to <1e-13 at every quadrature order. So coverage and the "
            "hard limit AGREE (the projection method's falsification condition), "
            "the construction is unique and parameter-free, and the earlier offer of "
            "a materiality band over 'beta varying MATERIALLY across a cut element' "
            "is WITHDRAWN as unnecessary. Measured: mixed-sign error 1.46e-01 -> "
            "4.47e-04 over 16x refinement (ratio 31.1 over the last 8x, consistent "
            "with a DISCONTINUOUS integrand rather than exponential convergence), "
            "and the area fraction reads 0.518519 against the cut integral's "
            "0.283951 on a beta varying 1 -> 9 while being EXACT at constant beta — "
            "zeroth-moment exact, first-moment not, which IS the gap. Reproduce "
            "Albany's pointwise behaviour in the FORWARD first (test_fo_assembly.py's "
            "per-term vacuity guard), THEN take the derivative"
        ),
        value_jump="off_value_path",
        jump_witness=(
            "a QUADRATURE RULE, not a switch: `cut` integrates the exact sub-element "
            "geometry, so there is no branch whose value could jump"
        ),
        survey_rank=None,
        status=(
            "CLOSED — glp_mode='cut' BUILT: `cut_triangle_quadrature` "
            "restricts the basal rule to the grounded sub-region (two mapped "
            "sub-triangles, fixed shape under vmap/jit), inside `basal_kernel`, so "
            "the residual AND the jacfwd Jacobian share it. Entry-identical at the "
            "hard limit: uniform-sign elements are BITWISE the uncut rule (the "
            "identity map / weight exactly 0 — the states where Albany's 16 "
            "pointwise tests are unanimous), so the vacuity direction cannot pass "
            "silently. On a straddle the kernel matches an INDEPENDENT refined "
            "numpy oracle at 1.19e-13 where Albany's 16-point staircase reads "
            "4.40e-01 off, with beta varying 1 -> 9 across the element — the named "
            "use case. Induced area equals grounded_area_fraction on all 8 sign "
            "patterns (coverage = hard limit, the falsification condition). Solve "
            "level: |realised - 1| = 1.2e-06 (mismip8km) / 2.2e-06 (stiffness8km) "
            "on the coherent 1 m GL step where the hard kernel is sign-reversed at "
            "1.213/1.356 (test_cut_element_quadrature_collapses_the_glp_staircase). "
            "Parameter-free; the config value routes end-to-end "
            "(glp_smoothing = 'cut')"
        ),
        milestone="grounding-line friction that varies within an element",
        closing=("entry_identity", "tests/unit/test_fo_cut_quadrature.py"),
    ),
    Threshold(
        name="area_fraction_second_order_kink",
        where="parameterizations/extent.py:grounded_area_fraction (the branch switch)",
        form="forward-discretization",
        grad_path="live",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="n/a",
        gates=("tests/petsc/test_fo_adjoint.py",),
        trigger=None,
        value_jump="c0_kink",
        jump_witness=(
            "COMPUTED: the branch switch at phi = 0 moves the area fraction "
            "by 5.0e-15 - floating-point noise, i.e. EXACTLY CONTINUOUS - and the row's "
            "own name records that even the FIRST derivative is continuous and the "
            "SECOND jumps. A closed-form area is C1 across its own branch boundaries by "
            "construction; ramping it would perturb an exact integral"
        ),
        survey_rank=None,
        status=(
            "CLOSED under a materiality bound — premise PINNED, NOT material: the "
            "HVP's jump across a topology "
            "switch is 2.875x the no-switch control against a 10.0 band written "
            "BEFORE the measurement, and the kink's own contribution (area minus the "
            "BLIND hard kernel) is 0.336x ordinary state variation. "
            "'ratio 9.117' is WITHDRAWN — that probe flipped the dynamic mask"
        ),
        milestone="grounding-line friction that varies within an element",
        # What closed it is a bounded consequence (an HVP jump against a band written before the
        # measurement), i.e. a `materiality_bound`, admissible for forward-discretization, whose
        # pre-registered-band requirement this status satisfies; not `entry_identity`, which the
        # status does not claim.
        closing=("materiality_bound", "tests/petsc/test_fo_adjoint.py"),
    ),
    # ---- the thermal axis --------------------------------------------------
    # Both rows were found by the mechanical walk over every boolean gate on a physical field in
    # `parameterizations/`, `conservation/`, `forcing/`, `mesh/operators.py` and `model.py`: the
    # survey's seven ranks are an extent-and-geometry survey (flotation, dynamic extent, the front,
    # the argmin, the flood fill), and a hand-authored rank set cannot find a threshold on an axis
    # its author was not thinking about; an AST walk over `src/` does not know what axis it is on.
    #
    # Neither is classified, and an unclassified row owes no instrument and must carry a trigger.
    # Classifying them is the first deliverable: the discriminator is three reads (is there a
    # gradient path through the term; can a live gate cross it; is the crossing coherent or
    # event-sparse).
    Threshold(
        name="pressure_melting_point_basal_switch",
        where=(
            "conservation/energy.py:vertical_temperature_solve"
            " (tb_new >= pmp_bed; the freeze-on EXHAUSTION free >= supply that arms it,"
            " column: |tb_c - pmp_b| < 0.001)"
        ),
        form=UNCLASSIFIED,
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="NOT MEASURED — no MALI-side FD has ever been taken on this axis",
        gates=(),
        trigger=(
            "CLASSIFY IT FIRST — the screen is three reads and no solve, and "
            "the form decides the instrument. Then: a coherent basal-temperature "
            "step across the pressure-melting point "
            "on a THERMALLY ACTIVE fixture — `enthalpybenchA_1000m_temp100k_warm` "
            "or `eismint2f_25km_thermaladv200y`, both staged. The switch selects "
            "the basal boundary condition in the vertical solve AND gates the "
            "basal melt term, so a cell crossing it changes both the temperature "
            "profile and a mass source; the 0.001 K tolerance on the `column` "
            "comparison is a SECOND threshold inside the first and is registered "
            "with it deliberately"
        ),
        value_jump="jumps",
        jump_witness=(
            "COMPUTED AND IT SPLIT THE ROW. The two PMP CAPS "
            "(`minimum(t_new, pmp_col)`, `minimum(tb_new, pmp_bed)`) are EXACTLY C0 - a "
            "min is continuous by construction, measured value jump 0.0 with the "
            "derivative going 1 -> 0 - and they are LEFT ALONE. What remains and JUMPS "
            "is the BASAL BC-TYPE switch `at_pmp = |tb_c - pmp_b| < 0.001`, which swaps "
            "a Dirichlet row for a flux row in the tridiagonal system: different "
            "equations, so the solved profile is discontinuous across it. The 0.01 K "
            "`backoff` is a second, explicit value jump in the same function"
        ),
        survey_rank=None,
        status=(
            "OPEN. Found by the gate survey's walk, not by a "
            "failing gate. It is on the differentiable path — the thermal solve "
            "feeds the rate factor feeds viscosity feeds the FO residual — and "
            "`FO_CAPABILITIES` registers `temperature`, so a cotangent does reach "
            "it. What is NOT known: whether the branch carries a gradient path at "
            "all (the screen's question (a)), which is one read of the solve, and "
            "it has not been done"
        ),
        milestone=None,
    ),
    Threshold(
        name="paterson_budd_switch_temperature",
        where=(
            "parameterizations/rheology.py:paterson_budd_flow_param (t_corr > "
            "PB1982_SWITCH_T), :paterson_budd_flow_rate_albany (t < PB1982_SWITCH_T)"
        ),
        form=UNCLASSIFIED,
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="NOT MEASURED",
        gates=(),
        trigger=(
            "CLASSIFY IT FIRST (the same three reads; a kink and a staircase owe "
            "different instruments and the wrong one is silent). Then: "
            "the same thermally-active fixtures. This one is sharper than the row "
            "above in one respect and softer in another. SHARPER: it is a "
            "CONSTITUTIVE law on the FO momentum path with two different "
            "Arrhenius branches, so it is exactly the shape `glenExponent`'s "
            "refusal reasons about, and the two branches' activation energies "
            "differ by a factor ~3 — the derivative of the rate factor JUMPS "
            "across it. SOFTER: `paterson_budd_flow_rate_albany` is C0 by "
            "construction (the two branches meet in VALUE at the switch), so the "
            "defect class is a KINK rather than a staircase, which is the class "
            "`area_fraction_second_order_kink` already carries and which that row "
            "shows is materially different from a jump"
        ),
        value_jump="c0_kink",
        jump_witness=(
            "COMPUTED: cold 4.442041e-25 vs warm 4.432385e-25 at T = 263.15 "
            "K, a 0.2174 % value jump that is ROUNDING IN THE PUBLISHED 1982 LITERALS - "
            "A0_warm would have to be 1736.7755 for an exact meet against the published "
            "1733.0, i.e. 4 significant figures. The constants are FITTED TO MEET, so "
            "the law is C0 BY INTENT; the derivative jumps 2.3116x, which IS the "
            "activation-energy ratio 139/60 = 2.3167x to the same rounding"
        ),
        survey_rank=None,
        status=(
            "OPEN. The C0-ness is what makes it a "
            "lower priority than the PMP row and it is also what makes the "
            "classification non-obvious: a kink has a gradient path (question (a) "
            "is YES) so the blindness screen returns not-blindness, and the "
            "question becomes whether OUR branch point agrees with Albany's — a "
            "forward-discretization question, answerable by entry identity, at the "
            "cost of a fixture that straddles 263.15 K"
        ),
        milestone=None,
    ),
    # ---- crevasse-depth calving's damage threshold (MALI 175ca1c47) ----
    Threshold(
        name="crevasse_damage_threshold",
        where=(
            "parameterizations/damage.py:damage_threshold_calving (the marine bed < 0 and "
            "damage >= config_damage_calving_threshold, apply_calving_damage_threshold)"
        ),
        form=UNCLASSIFIED,
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation="NOT MEASURED",
        gates=(),
        trigger=(
            "CLASSIFY IT WITH THE DERIVATIVE PATH THAT WOULD CROSS IT: the law reaches the model "
            "only through the calved set's boolean, so dH/dtheta through the calving is zero by "
            "construction and the threshold's blindness is the open question. TRIGGER: an "
            "Antarctic inversion's derivative path (the depth-integrated element refuses one); "
            "the forward was measured MALI's, its set bitwise on five forward-Euler steps of a "
            "MALI run on a regional cut at n = 3"
        ),
        value_jump="jumps",
        jump_witness=(
            "a marine-margin cell at damage >= 0.95 calves WHOLE with its floating non-dynamic "
            "neighbours: on that MALI run 69-382 cells a step (calvingThicknessFromThreshold), "
            "each its full column, against nothing below the threshold"
        ),
        survey_rank=None,
        status=(
            "OPEN. The forward is MALI's "
            "(mpas_li_calving.F:4279-4446): the calved set on MALI's own pre-calving state was "
            "MALI's at every cell of that run's five steps; the derivative path is not built"
        ),
        # a calving law: an inversion with calving enabled crosses it
        milestone="inversion with calving enabled",
    ),
    # ---- what an SSP-RK step combines its stages with (MALI keeps 1/6 of a face melt) ----
    Threshold(
        name="rk_prev_face_melt",
        where="model.py:rk_combination_start (model.ssp_rk_process, the case's rk_prev_rule)",
        # a rule of the integrator, not of the state: MALI's combination reads the layers taken
        # before the face melt; the variant's the face-melted column
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a case's declared rule, fixed for the run: no state crosses it. MALI's form is "
            "its source (175ca1c47 mpas_li_time_integration_fe_rk.F:323, :448, "
            "mpas_li_iceshelf_melt.F:156, mpas_li_advection.F:382), the combination keeping "
            "(1 - 3/4)(1 - 1/3) = 1/6 of stage 1's face melt"
        ),
        gates=("tests/unit/test_ssp_rk.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "on test_ssp_rk.py's linear-transport rig the default's step keeps S^3 m / 6 of a "
            "face melt m and the variant's (1/3 + S/2 + S^3/6) m, which sums to m where S "
            "conserves; a continental 4 km MALI run's whole budget over its booked face melt "
            "read 0.8335 a month (MALI's RK3)"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: rk_prev_rule = after_face_melt "
            "combines the stages with the face-melted column, so an RK step removes the face "
            "melt it books. The default before_face_melt is MALI's and the step before it (the "
            "default-identity row; test_ssp_rk.py's two rows: the default keeps 1/6, the variant "
            "the whole, and the two are entry-identical, one array, with no face melt or a zero "
            "one)"
        ),
        milestone=None,
        closing=("entry_identity", "tests/unit/test_ssp_rk.py"),
    ),
    # ---- what the budget books that no member of MALI's does (the halves' closure) ----
    Threshold(
        name="budget_closure_members",
        where=(
            "solver/mali/analysis.py:closure_members (fields.closure_budget, the case's "
            "budget_closure_rule)"
        ),
        # a rule of the stream writer, not of the state: MALI books a column's change of class
        # only as the migration member; the variant books each stage's class change. Output only
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a case's declared rule, fixed for the run, and the stream writer's: no state "
            "crosses it. MALI's members are its source (fab1754df31 / 175ca1c47 "
            "mpas_li_global_stats.F, mpas_li_regional_stats.F), which book no face-melt, "
            "continuity or calving class change beyond the migration member"
        ),
        gates=(
            "tests/unit/test_mali_fields.py",
            "tests/unit/test_mali_registry.py",
            "tests/benchmarks/test_budget_closure_vs_mali.py",
        ),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "on test_mali_fields.py's literal step MALI's members miss the grounded half by -1,103 "
            "k a (the floated column's 1,100, hist_08's unbooked grounded calving's 3) and the "
            "floating by +1,103 k a; the variant's six members close both to 1e-12 and read the "
            "face melt's -1,100 / +1,100 and calving's -3 / +3"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: budget_closure_rule = per_step adds "
            "each half's unbooked flux at the face melt, the continuity and the calving stage to "
            "globalStats and regionalStats, MALI's members unchanged. The default mali is the "
            "writer before it (the default-identity row, test_mali_fields.py: no stage input, no "
            "member; the Registry refuses one); under the variant each half closes per step on "
            "the writer's own books and on MALI's own run (test_budget_closure_vs_mali.py), "
            "MALI's members entry-identical beside them"
        ),
        milestone=None,
        closing=("entry_identity", "tests/benchmarks/test_budget_closure_vs_mali.py"),
    ),
    # ---- a regional domain's lateral Dirichlet set, the edge the held rule keeps ----
    Threshold(
        name="cell_lateral_dirichlet",
        where="conservation/mass.py:dirichlet_cells_from_grid",
        # the boundary condition of the mass step at a regional domain's edge: MALI advects a
        # Dirichlet cell like any cell, and the held rule keeps its thickness, a different discrete
        # boundary on the same equation
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a static set read off the grid (`dirichletVelocityMask` above the bed, MALI's "
            "lateral set, mpas_li_mask.F:426-429); no state crosses it, so there is no switch to "
            "difference. The rule's own derivative is gated against central FD (test_continuity.py)"
        ),
        gates=("tests/unit/test_continuity.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "a held cell keeps its starting thickness where the default's step moves it: on "
            "test_continuity.py's 6 x 3 lattice under +x flow the inflow column drains and the "
            "outflow column fills under the default, and both read their start bitwise when held"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: dirichlet_thickness_rule = held, the "
            "thickness condition an inflow edge needs with the observed velocity prescribed "
            "there. The default's program is the pre-variant one (its jaxpr text-equal to "
            "312c0a94's) and an empty held set is the default bitwise (the default-identity row, "
            "test_continuity.py): the entry identity a declared variant's default owes"
        ),
        milestone=None,
        # the closing the status claims, named: the default's entry identity with the pre-variant
        # model, the row that asserts it
        closing=("entry_identity", "tests/unit/test_continuity.py"),
    ),
    # ---- a step's window across a recurring stream's alarm grid ----
    Threshold(
        name="smb_step_window",
        where="forcing/streams.py:ClockedField.window_mean",
        # how a step longer than the force interval applies a recurring stream's records: MALI's
        # read rule takes the record read at the step's start, its month-long steps take each record
        # for its month
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a case's declared rule fixed for the run; the forcing carries no derivative "
            "(the clock is stop_gradient'ed, model.forcing_read) and no state crosses it"
        ),
        gates=("tests/unit/test_forcing_streams.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "at a 0.2 a step the read rule applies 5 of 12 monthly SMB records (Jan, Mar, May, "
            "Aug, Oct) and at 1/3 a 3 (Jan, May, Sep); the window mean applies each for its share "
            "of the step, which over a year is the month-weighted mean MALI's month-long steps "
            "apply (test_forcing_streams.py's reduction row; against a continental 4 km MALI "
            "run the default departed by up to 23.8 % in a region, the variant by 0.78 %)"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: smb_step_rule = window_mean. The "
            "default's program is the pre-variant one (the step's dt reaches forcing_at, which "
            "no default provider reads; the default-identity row) and the variant is the default "
            "bitwise on every step sequence with no grid point strictly inside a step, MALI's "
            "own schedule (test_forcing_streams.py): the entry identity a declared variant's "
            "default owes. Measured against a continental 4 km MALI run under a band written "
            "before the measurement (1 % in every region): at n 5 and n 3 the variant applied "
            "MALI's booked grounded SMB to 0.78 % at worst (I-Ipp), the default departed by up "
            "to 23.8 % (C-Cp). On the lapse-corrected SMB each record takes the step start's "
            "correction (test_forcing_streams.py's lapsed row); with that run's own lapse rule, "
            "objects and calendar it applied MALI's booked grounded SMB to 0.16 % in every "
            "region. A public MALI fixture where the rule acts is owed"
        ),
        milestone=None,
        closing=("entry_identity", "tests/unit/test_forcing_streams.py"),
    ),
    # ---- the same window for the air temperature and the runoff, on the law ----
    Threshold(
        name="sat_step_window",
        where="forcing/streams.py:StepMeanField.step_mean",
        # the air temperature's step under a step longer than a month: MALI's month-long steps
        # apply each record's boundary min(T_air, 0 °C) (mpas_li_thermal.F:945) for its month, and
        # its accumulation's tracer at it (mpas_li_advection.F:991-998, :1262)
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a case's declared rule fixed for the run; the forcing carries no derivative "
            "(the clock is stop_gradient'ed, model.forcing_read) and no state crosses it"
        ),
        gates=("tests/unit/test_forcing_streams.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "on six monthly steps of a continental 4 km MALI run the read rule's boundary "
            "departed from each month's at the window start's state by 5.6-24.8 K over 2-6 month "
            "windows, the rule's by 1.4e-13 K; the mean of the record instead of the boundary's "
            "misses where a month is above the melting point (test_forcing_streams.py)"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by "
            "default: sat_step_rule = window_mean. The default's program is the pre-variant one "
            "(the default-identity row) and the variant is the default bitwise on MALI's schedule "
            "(test_forcing_streams.py), the entry identity a declared variant's default owes. "
            "Measured against MALI on six monthly steps of a continental 4 km run: each record's "
            "boundary was MALI's surfaceTemperature bitwise on every thermally active cell "
            "(345,710-346,288 cells), the step's mean each month's at the window start's state "
            "to 1.4e-13 K, and its departure from MALI's day-weighted boundary (0.06-0.20 K) "
            "within the lapse rate times the surface's movement over the window, the hold MALI "
            "makes at a step's start (fe_rk.F:265); the new ice's tracer was each month's "
            "boundary for its share of the accumulation to 1.7e-13 K. A public MALI fixture "
            "where the rule acts is owed"
        ),
        milestone=None,
        closing=("entry_identity", "tests/unit/test_forcing_streams.py"),
    ),
    Threshold(
        name="runoff_step_window",
        where="forcing/streams.py:StepMeanField.step_mean",
        # the runoff's step under a step longer than a month: MALI's month-long steps apply each
        # record's face-melt law (A d q^α + B) TF^β (mpas_li_iceshelf_melt.F:1641-1643) for its
        # month, and the law is nonlinear in q, so the mean is of its runoff factor q^α
        form="forward-discretization",
        grad_path="n/a",
        a_live_gate_can_cross=False,
        crossing="n/a",
        fd_confirmation=(
            "n/a — a case's declared rule fixed for the run; the forcing carries no derivative "
            "(the clock is stop_gradient'ed, model.forcing_read) and no state crosses it"
        ),
        gates=("tests/unit/test_forcing_streams.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "on six monthly steps of a continental 4 km MALI run the read rule's face-melt speed "
            "departed from MALI's day-weighted faceMeltSpeed by 0.4-8.2 % of the largest over 2-6 "
            "month windows, the step mean of the runoff itself by 0.2-2.8 %, the rule's by "
            "2.5e-16"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: runoff_step_rule = window_mean. The "
            "default's program is the pre-variant one (the default-identity row) and the variant "
            "is the default bitwise on MALI's schedule (test_forcing_streams.py), the entry "
            "identity a declared variant's default owes. Measured against MALI on six monthly "
            "steps of a continental 4 km run: each record's speed was MALI's faceMeltSpeed "
            "bitwise on every cell, and the step's speed MALI's day-weighted faceMeltSpeed to "
            "2.5e-16 of the largest. A public MALI fixture where the rule acts is owed"
        ),
        milestone=None,
        closing=("entry_identity", "tests/unit/test_forcing_streams.py"),
    ),
    # ---- a layer an over-bound upwind step left at or below zero ----
    Threshold(
        name="layer_at_or_below_zero",
        where="conservation/mass.py:apply_mass_balance_layers",
        # our forward against MALI's arithmetic on the same state, at a state MALI's own
        # configuration never reaches: its fixed-dt mode refuses the over-bound step that produces
        # such a layer
        form="forward-discretization",
        grad_path="live",
        a_live_gate_can_cross=False,
        crossing="event-sparse",
        fd_confirmation=(
            "n/a — MALI computes no such state (fe_rk.F:988-994 refuses the step), so there is no "
            "MALI-side forward to difference; ours against a loop transcription of "
            "mpas_li_advection.F:984-1069 on the probe columns"
        ),
        gates=("tests/unit/test_continuity.py",),
        trigger=None,
        value_jump="jumps",
        jump_witness=(
            "at zero ablation the default takes a negative layer's deficit from the layers beyond "
            "it (149.8 -> 149.6 m, s307_neg_layer_check) where MALI enters no loop; the default's "
            "accumulation floor reads prod / 1e-300 at new <= 0"
        ),
        survey_rank=None,
        status=(
            "CLOSED as a declared variant, off by default: negative_layer_rule = mali_loop, "
            "MALI's arithmetic on the layer (F1 / F2), selected as a departure by a run past "
            "MALI's fixed-dt CFL refusal (--dt-cfl record). C had made it the default and was "
            "REVERTED: the default is the pre-C program (its jaxpr text-equal to fe5fa20's) and, "
            "where every layer is positive, the variant reduces to it bitwise at the kernel "
            "boundary (the default-identity row, test_continuity.py) and to the np=16 floor plus "
            "the draw class at production's entry (s309_close_warm against s309_close2_warm); "
            "its derivative is finite on the banked NaN state. Its entry identity against a loop "
            "transcription of MALI's apply_mass_balance, remap and reset on the eleven probe "
            "columns: layers to 1e-12 m, the tracer to 1e-9 K"
        ),
        milestone=None,
        closing=("entry_identity", "tests/unit/test_continuity.py"),
    ),
    # ---- MALI's post-solve velocity cap ------------------------
    Threshold(
        name="limit_fast_ice_velocity_cap",
        where="parameterizations/velocity_cap.py:limit_fast_ice",
        # MALI's adjoint (Albany's, behind the seam) never sees the Fortran cap that follows the
        # solve, so on a state where it binds MALI's derivative is not the derivative of MALI's own
        # forward. FO differentiates the cap: it must not reproduce the omission, which is what the
        # form entails.
        form="consistency",
        grad_path="live",
        a_live_gate_can_cross=True,
        crossing="event-sparse",
        fd_confirmation=(
            "FO-side: AD of a scalar functional of the capped outputs against central FD "
            "at a state with capped cells (tests/unit/test_limit_fast_ice.py); "
            "MALI-side not taken (its adjoint carries no term to compare)"
        ),
        gates=("tests/unit/test_limit_fast_ice.py",),
        trigger=None,
        value_jump="c0_kink",
        jump_witness=(
            "the cell factor cap / max|u| is exactly 1 at the switch, so the capped "
            "velocity is CONTINUOUS and only its derivative turns; the edge factor "
            "(s1 v1 + s2 v2)/(v1 + v2) is 1 there likewise"
        ),
        survey_rank=None,
        status=(
            "CLOSED as MALI's default, velocity_cap_rule = limit_fast_ice, with none a declared "
            "departure and MALI's solver declaration refusing it "
            "(velocity_cap_limit_fast_ice). The law equals a transcription of "
            "mpas_li_velocity.F:1083-1132 at round-off "
            "and is bitwise where it does not bind. FO-side FD: AD of a scalar functional of the "
            "capped outputs against central FD at 1.6e-7 relative, at a state with two "
            "capped cells"
        ),
        milestone=None,
        closing=("fd_own_forward", "tests/unit/test_limit_fast_ice.py"),
    ),
)


# --------------------------------------------------------------------------
# The declared variants, whose defaults must be bitwise.
#
# This keeps MALI's configuration reproducible and the fidelity gates permanent. Every blindness fix
# ships as a declared variant with a hard default; if a default stopped being bitwise, every
# entry-identity and cross-solver bank would be measuring a different model, and nothing would say
# so. This is the sweep over all of them.
#
# Completeness oracle, so the list cannot under-declare: every typed refusal on the MALI backend
# that names a variant must appear here, and the gate checks that against
# `solver/mali/capabilities.py` directly.
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Which principle determines a variant's construction.
#
# `FORMS` above says what is wrong with a threshold and therefore which gate may close it. This says
# what determines the fix's construction, a different question with a different answer set.
#
# The projection condition `int (chi~ - chi) psi_i dOmega = 0` does not always bite, and pretending
# it does is how a knob gets invented for a gate that needs none. There are three cases. GLP is
# sub-element, so there is geometry to cut; BMB's flotation gate is cell-level, with no contour to
# cut and no area fraction to compute, so a ramp is the only available construction there.
# --------------------------------------------------------------------------
PRINCIPLES: tuple[str, ...] = ("coverage", "conservation", "set-membership")


#: Does the principle leave a scalar kernel to specify? Coverage does not: a coverage-principle
#: variant that ships a ramp width has substituted a smoothing for an exact construction, and on GLP
#: the ramp closes a small fraction of the gap the exact area closes.
PRINCIPLE_OWES_A_KERNEL: dict[str, bool] = {
    "coverage": False,
    "conservation": True,
    "set-membership": True,
}

#: The falsification condition, as data. Coverage is the only principle where the exact form and the
#: hard-limit form are both available, so it is the only one that can carry the framework's own
#: refutation test, and it must: wherever coverage and the hard limit both apply, they must agree. A
#: disagreement breaks the framework or forces a third principle.
PRINCIPLE_OWES_EXACT_FORM: dict[str, bool] = {
    "coverage": True,
    "conservation": False,
    "set-membership": False,
}

#: The one kernel every non-coverage variant's leaf ramp must be, a constant rather than a choice:
#: compact support, monotone, C2, minimal degree at that smoothness -> the C2 quintic, uniquely. Its
#: projection moments are closed-form: `M0 = 0` exactly (antisymmetry) and `M1 = -w^2/56`, which is
#: `-Var(rho')/2` with `Var = 1/28`.
PROJECTION_KERNEL = "parameterizations/extent.py:compact_ramp"
PROJECTION_KERNEL_M1_COEFF = -1.0 / 56.0
PROJECTION_KERNEL_VARIANCE = 1.0 / 28.0


@dataclass(frozen=True)
class DeclaredVariant:
    """One blindness fix, shipped behind a selector with a hard default."""

    name: str
    #: The `config_<option>` that selects the variant from a namelist. Every variant is
    #: deck-selectable, and the default-identity row's part (d) asserts both directions: every
    #: selector is a constrained reader option, and every `config_*_smoothing` option has a variant
    #: row. The factories' kwargs remain the gates' back door, not the selector.
    selector: str
    #: The selector value (or `None`) that must reproduce the pre-variant model.
    default: str
    #: `module:callable` whose default-mode output is bitwise the hard kernel's.
    kernel: str
    #: `module:callable` it must reduce to at the default. Declared, not inferred:
    #: `floating_fraction` reduces to `floating_cells` (which carries the ice-present condition),
    #: not to `~albany_grounded`.
    hard_kernel: str
    #: The test that asserts the bitwise identity: a firing row, not a citation.
    bitwise_gate: str
    #: The Threshold declaration this variant varies.
    threshold: str
    #: The MALI-side typed refusal, when the backend cannot express the variant. `None` means the
    #: variant needs no refusal from anyone: the BMB case, which reaches either backend as a
    #: source-term value.
    mali_refusal: str | None
    #: Which of `PRINCIPLES` determines this variant's construction. Declared, never inferred:
    #: the discriminator is whether there is sub-element geometry to cut, and getting it wrong is
    #: the area-cut error the hard limit refutes for the dynamic-extent element weight.
    principle: str = UNCLASSIFIED
    #: `module:callable` giving the exact construction, required iff the principle is `coverage` and
    #: forbidden otherwise. This is what the falsification check evaluates against the hard-limit
    #: form.
    exact_form: str | None = None


VARIANTS: tuple[DeclaredVariant, ...] = (
    DeclaredVariant(
        name="smooth grounded fraction (GLP)",
        selector="glp_smoothing",
        default="none",
        kernel="parameterizations/extent.py:albany_grounded_fraction",
        hard_kernel="parameterizations/extent.py:albany_grounded",
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="glp_sub_element_grounded_fraction",
        mali_refusal="smooth_grounded_fraction",
        # Coverage: the grounded fraction of an element is the area on the grounded side of the
        # flotation contour, and `phi = rho_i H + rho_o b` is linear over the element (H and b are
        # P1), so the region is a half-plane cut through a triangle with a closed-form area in the
        # three nodal values: no sigmoid, no width. The `ste` mode is retained and dominated (on the
        # shared objective it closes a small fraction of the gap `area` closes); under this
        # principle `ste` is a construction the coverage case forbids rather than a weaker option.
        principle="coverage",
        exact_form="parameterizations/extent.py:grounded_area_fraction",
    ),
    DeclaredVariant(
        name="smooth dynamic extent (the marine-margin mask)",
        selector="dynamic_extent_smoothing",
        default="none",
        kernel="parameterizations/extent.py:dynamic_fraction",
        hard_kernel="parameterizations/extent.py:mali_masks",  # MASK_DYNAMIC_ICE
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="cell_dynamic_thickness_mask",
        mali_refusal="smooth_dynamic_extent",
        # Set membership: MALI's `vertexMask` is a boolean any, so a mixed triangle must read 1 and
        # an area cut reads a fraction; the hard limit refutes the area cut. H and H_dyn are
        # cell-centred, with no contour inside a cell to cut, so no coverage is available and
        # projection is silent.
        principle="set-membership",
    ),
    DeclaredVariant(
        name="smooth melt gating (proportional connectivity)",
        # The deck reaches it: 'inherit' resolves the width to config_dynamic_thickness
        # (melt.bmb_flotation_width_from_config); the kwarg `melt.py:smooth_flotation_width` remains
        # the gates' back door.
        selector="bmb_flotation_smoothing",
        default="none",
        kernel="parameterizations/extent.py:floating_fraction",
        hard_kernel="parameterizations/extent.py:floating_cells",
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="ismip6_bmb_active_set",
        # Conservation: the smoothed fraction multiplies a basal mass balance, a source in the
        # thickness equation, so its zeroth moment is the conserved quantity and MALI books the
        # comparable total itself (`floatingBasalMassBalApplied`). One condition; shape and width
        # are supplied by compact support plus the smoothness order.
        principle="conservation",
        # No refusal is owed, by the discriminator itself: this variant is evaluated in JAX on the
        # shared prognostic path and reaches either backend as a source-term value, so nothing
        # crosses the seam that a backend could fail to express.
        mali_refusal=None,
    ),
    DeclaredVariant(
        name="proportional connectivity (the flood fill)",
        # Shares its selector with the row above by construction (one option, two thresholds):
        # connectivity inherits the flotation width rather than adding a second knob.
        selector="bmb_flotation_smoothing",
        default="none",
        kernel="mesh/operators.py:flood_fill_fraction",
        hard_kernel="mesh/operators.py:flood_fill",
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="flood_fill_connected_ocean",
        # Set membership, one level down from the row above and not conservation: the smoothed
        # quantity is a membership fraction over a fixed neighbour stencil (is this cell
        # ocean-connected), and the mass lives in the melt law it gates, not in the fill. Naming the
        # principle after the downstream consumer would import a moment condition the fill cannot
        # satisfy or violate.
        principle="set-membership",
        mali_refusal=None,
    ),
    DeclaredVariant(
        name="softmin marine-extension source (the argmin)",
        selector="marine_extension_smoothing",
        default="none",
        kernel="parameterizations/extent.py:marine_extension_softmin_fields",
        hard_kernel="parameterizations/extent.py:extended_margin_fields",
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="marine_extension_source_argmin",
        # Set membership: the smoothed quantity is which neighbour sources the extended cell, pure
        # selection over a fixed stencil, no sub-element geometry, no mass. Projection is silent;
        # the hard limit fixes the algebra (one-hot at the argmin, ties to the lowest slot) and the
        # leaf takes the standard kernel at the derived width (the score's change across one mesh
        # spacing at the candidate sources, in the score's units by construction).
        principle="set-membership",
        mali_refusal="smooth_marine_extension_source",
    ),
    DeclaredVariant(
        name="smooth lateral/calving-front sideset membership",
        # Its own selector, not `dynamic_extent_smoothing`: engaging on
        # `capacity_lateral is not None` would let a purely structural change (populating the
        # lateral superset, bitwise at 0/1 weights) switch on fractional hydrostatic pressure at the
        # calving front. Two decisions, one condition.
        selector="lateral_front_smoothing",
        default="none",
        kernel="parameterizations/extent.py:lateral_margin_fraction",
        hard_kernel="mesh/fem.py:build_fem_grid (margin_edge)",
        bitwise_gate="tests/benchmarks/test_fem_construction.py",
        threshold="lateral_front_traction_sideset",
        # Set membership: the smoothed quantity is which (element, side) pairs carry the front
        # traction, a membership over a fixed pair set, no sub-element geometry and no mass. The
        # hard limit fixes the algebra exactly (the rule's own composition, ``or -> max``,
        # ``and -> x``, ``not -> 1 - x``) and the leaves are rank 2's fractions, so it introduces
        # no width of its own.
        principle="set-membership",
        # A refusal is owed, and it is rank 2's: the sideset is Albany's, and a fractional sideset
        # weight is not expressible through the MALI seam, the reason `smooth_dynamic_extent`
        # carries one.
        mali_refusal="smooth_lateral_front_membership",
    ),
    DeclaredVariant(
        name="smooth edge dynamic-margin membership (the uphill gate)",
        # Its own selector, because it is a measured trade and a trade needs two settings: on, it
        # collapses the forward jump and costs a share of every gradient, which turns two closed
        # gates red. Default 'none' until the acceptance's capacity is derived for a two-ramp
        # composition.
        selector="margin_membership_smoothing",
        default="none",
        kernel="parameterizations/extent.py:dynamic_margin_fraction",
        hard_kernel="parameterizations/extent.py:mali_masks",  # MASK_DYNAMIC_MARGIN, edges
        bitwise_gate="tests/unit/test_velocity_inputs.py",
        threshold="uphill_margin_edge_zeroing",
        # Set membership: which edges the uphill cleanup is applied on, a membership over a fixed
        # edge set, no sub-element geometry and no mass. The hard limit fixes the algebra exactly
        # (the rule's own composition, ``or -> max``, ``and -> x``, ``not -> 1 - x``) and the
        # leaves are rank 2's own cell fraction, so it introduces no width.
        principle="set-membership",
        # Rank 2's refusal covers it: the membership is derived from the active cell set, which
        # crosses the seam as an int32 array the interface uses to build the mesh. A fractional edge
        # membership has nowhere to go there.
        mali_refusal="smooth_dynamic_extent",
    ),
    DeclaredVariant(
        name="smooth berg removal (front maintenance)",
        # The deck reaches it: 'derived' turns the selector on; the widths themselves are derived
        # inside `front.front_fractions`, so the option carries a mode and no number
        # (front.front_smoothing_from_config). Covers bergs and islands: both factories take the
        # same selector.
        selector="front_maintenance_smoothing",
        default="none",
        kernel="parameterizations/front.py:front_fractions",
        hard_kernel="parameterizations/front.py:front_masks",
        bitwise_gate="tests/unit/test_front_mass_contract.py",
        threshold="flood_fill_berg_island_removal",
        # Set membership, the same discriminator as the fill above: the smoothed quantities are the
        # mask trio gating a graph-reachability rule over a fixed stencil, no sub-element geometry,
        # no mass in the gates themselves (the mass lives in H, which the berg fraction multiplies
        # linearly: `H * (1 - amplitude * berg_fraction)`). The conservation clause it owes is the
        # twin's clause 4, bitwise at boolean-equivalent states, which is asserted, not banded.
        principle="set-membership",
        # JAX-side prognostic path; nothing crosses the seam (the melt variant's
        # own justification, verbatim applicable).
        mali_refusal=None,
    ),
)


@dataclass(frozen=True)
class DeclaredRule:
    """A front-rule variant, not a blindness fix.

    `VARIANTS` declares smoothings: a hard switch replaced by a ramp on the projection kernel,
    reducing to the switch as the width vanishes, each owing the traced-loop, where-NaN and
    principle rows' obligations a ramp owes. A rule variant is a different rule where MALI's is
    non-physical (the tip ratchet and the detached block): no ramp, no width, no derivative it adds.
    What it owes is a default that is MALI's bitwise, a hard limit (where its feature is absent it
    is MALI's bitwise), and a MALI-side refusal. The default-identity row drives both identities;
    the rule's own claims (the fixed point, the invariant) are `bitwise_gate`'s rows.

    ``mali_refusal`` is ``None`` for a rule that lives on our side of every seam (the negative-layer
    rule: the layered mass balance is `conservation/`'s under every backend, so none has anything to
    refuse); the default-identity row then asserts the kernel is under `conservation/`.
    """

    name: str
    selector: str
    default: str
    kernel: str
    hard_kernel: str
    bitwise_gate: str
    threshold: str
    mali_refusal: str | None


RULE_VARIANTS: tuple[DeclaredRule, ...] = (
    DeclaredRule(
        name="the fed-tip rule (the 1e36 sentinel's demotion reference)",
        selector="fed_tip_rule",
        default="none",
        kernel="parameterizations/extent.py:fed_tip_promoted",
        hard_kernel="parameterizations/extent.py:mali_masks",  # MASK_DYNAMIC_ICE
        bitwise_gate="tests/unit/test_front_variants.py",
        threshold="cell_dynamic_thickness_mask",
        mali_refusal="front_fed_tip_ceiling",
    ),
    DeclaredRule(
        name="the free-component rule (a free FE component leaves the solve)",
        selector="free_component_rule",
        default="none",
        kernel="parameterizations/free_components.py:free_fe_components",
        hard_kernel="parameterizations/extent.py:mali_masks",  # MASK_DYNAMIC_ICE
        bitwise_gate="tests/unit/test_front_variants.py",
        threshold="cell_dynamic_thickness_mask",
        mali_refusal="front_free_component_out_of_solve",
    ),
    DeclaredRule(
        name="the negative-layer rule (MALI's apply_mass_balance on a layer at or below zero)",
        selector="negative_layer_rule",
        default="none",
        kernel="conservation/mass.py:apply_mass_balance_layers",
        hard_kernel="conservation/mass.py:apply_mass_balance_layers",  # at the default
        bitwise_gate="tests/unit/test_continuity.py",
        threshold="layer_at_or_below_zero",
        mali_refusal=None,
    ),
    DeclaredRule(
        name="the Dirichlet thickness rule (a regional domain's inflow edge holds its thickness)",
        selector="dirichlet_thickness_rule",
        default="none",
        kernel="conservation/mass.py:continuity_process",
        hard_kernel="conservation/mass.py:continuity_process",  # at the default
        bitwise_gate="tests/unit/test_continuity.py",
        threshold="cell_lateral_dirichlet",
        # the mass step is `conservation/`'s under every backend
        mali_refusal=None,
    ),
    DeclaredRule(
        name="the SMB step rule (a step applies its window's mean of the SMB records)",
        selector="smb_step_rule",
        default="read",
        kernel="conservation/mass.py:continuity_process",
        hard_kernel="conservation/mass.py:continuity_process",  # at the default
        bitwise_gate="tests/unit/test_forcing_streams.py",
        threshold="smb_step_window",
        # the SMB's consumers are `conservation/`'s under every backend
        mali_refusal=None,
    ),
    DeclaredRule(
        name="the air temperature's step rule (a step applies its window's mean of the boundary)",
        selector="sat_step_rule",
        default="read",
        kernel="conservation/energy.py:temperature_process",
        hard_kernel="conservation/energy.py:temperature_process",  # at the default
        bitwise_gate="tests/unit/test_forcing_streams.py",
        threshold="sat_step_window",
        # the thermal solve is `conservation/`'s under every backend
        mali_refusal=None,
    ),
    DeclaredRule(
        name="the runoff's step rule (a step applies its window's mean of the face-melt law)",
        selector="runoff_step_rule",
        default="read",
        # the rule is the composition's (`Model.from_case`'s surface forcing hands the face melt the
        # runoff's step mean); the face melt (`front.face_melt_process`) applies whatever runoff it
        # is handed
        kernel="model.py:_surface_forcing",
        hard_kernel="model.py:_surface_forcing",  # at the default
        bitwise_gate="tests/unit/test_forcing_streams.py",
        threshold="runoff_step_window",
        # the face melt is the model's under every backend
        mali_refusal=None,
    ),
    DeclaredRule(
        name=(
            "the RK step's Prev rule (an SSP-RK step combines its stages with the face-melted "
            "column, removing the face melt it books)"
        ),
        selector="rk_prev_rule",
        default="before_face_melt",
        kernel="model.py:rk_combination_start",
        hard_kernel="model.py:rk_combination_start",  # at the default
        bitwise_gate="tests/unit/test_ssp_rk.py",
        threshold="rk_prev_face_melt",
        # the SSP-RK step is the model's composition under every backend: no backend sees the
        # combination
        mali_refusal=None,
    ),
    DeclaredRule(
        name=(
            "the budget closure rule (each half's unbooked flux at the face melt, the continuity "
            "and the calving stage, so both halves close per step)"
        ),
        selector="budget_closure_rule",
        default="mali",
        # the writer's stage inputs, which the rule gates (analysis.closure_members forms them)
        kernel="solver/mali/fields.py:closure_inputs",
        hard_kernel="solver/mali/fields.py:analysis_fields",  # at the default: no stage input
        bitwise_gate="tests/unit/test_mali_fields.py",
        threshold="budget_closure_members",
        # the stream writer is the model's under every backend: no backend writes MALI's streams, so
        # none has anything to refuse
        mali_refusal=None,
    ),
)


@dataclass(frozen=True)
class CarriedMaliRule:
    """A MALI behaviour the model once carried as a declared variant, now the default.

    ``default`` is MALI's rule and ``variant`` the model without it, a declared departure. MALI's
    model applies it, but Albany's interface library has no `limit_fast_ice`, so a backend over it
    refuses it (``mali_refusal``). What it owes: the rule is the model without it bitwise wherever
    it does not act (the default-identity row drives it), it is MALI's on a MALI-run fixture where
    it acts (``mali_run_gate``, red under the variant and green under the default), and its law is
    gated (``bitwise_gate``).
    """

    name: str
    selector: str
    default: str
    variant: str
    kernel: str
    bitwise_gate: str
    mali_run_gate: str
    threshold: str
    mali_refusal: str


MALI_RULE_VARIANTS: tuple[CarriedMaliRule, ...] = (
    CarriedMaliRule(
        name="MALI's post-solve velocity cap (limit_fast_ice, config_unrealistic_velocity)",
        selector="velocity_cap_rule",
        default="limit_fast_ice",
        variant="none",
        kernel="parameterizations/velocity_cap.py:limit_fast_ice",
        bitwise_gate="tests/unit/test_limit_fast_ice.py",
        mali_run_gate="tests/unit/test_limit_fast_ice.py",
        threshold="limit_fast_ice_velocity_cap",
        mali_refusal="velocity_cap_limit_fast_ice",
    ),
)

# --------------------------------------------------------------------------
# A consistency-class defect has no reproducing mode.
#
# The blindness fixes ship as variants because the hard behaviour is the model and MALI's
# configuration must stay reproducible. The consistency class is the opposite: a "reproduce MALI
# exactly" switch for a consistency defect would ship a mode that computes a wrong derivative, and
# it would look like the same good practice. The live temptation is
# `movingtop_fabricated_bathymetry`: MALI's shim is required for forward fidelity, our forward
# reproduces it, and a config option to differentiate against it too is one small step away. That
# step is forbidden here.
#
# The tripwire has to be able to fire, so the gate injects a synthetic option and asserts it is
# caught (the negative control is the whole value while the list is empty).
CONSISTENCY_REPRODUCING_MODE_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "movingtop_fabricated_bathymetry": (
        "movingtop_adjoint",
        "fabricated_bed_gradient",
        "reproduce_mali_bed_adjoint",
    ),
    # MALI's Albany adjoint never sees the Fortran cap that follows the solve; FO differentiates it,
    # and no mode may select the derivative without it
    "limit_fast_ice_velocity_cap": (
        "uncapped_adjoint",
        "reproduce_mali_cap_derivative",
    ),
}


#: The survey ranks that must each carry at least one declaration. A threshold added to the model
#: without a declaration fails loudly rather than being silently unclassified.
SURVEY_RANKS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 7})


def by_name(name: str) -> Threshold:
    """The declaration named ``name``.

    Args:
        name: The threshold's name.

    Returns:
        The declaration.

    Raises:
        KeyError: No declaration has that name.
    """
    for t in THRESHOLDS:
        if t.name == name:
            return t
    raise KeyError(name)


def is_closed(t: Threshold) -> bool:
    """Closed means both halves.

    A row is closed when its status says so and it names the gate that closed it, or states the
    closing-gate row's exemption (closed by deprecation, or a declared refusal). Reading the status
    string alone, a row that says the word and names nothing would leave every open-row listing.

    Args:
        t: The declaration.

    Returns:
        Whether the row is closed.
    """
    if not t.status.startswith("CLOSED"):
        return False
    if t.closing is not None:
        return True
    return "by deprecation" in t.status or "DECLARED REFUSAL" in t.status


def open_rows() -> tuple[Threshold, ...]:
    """The declarations that are not closed.

    Returns:
        The open declarations, in the register's order.
    """
    return tuple(t for t in THRESHOLDS if not is_closed(t))


def rows_without_a_closing_gate() -> tuple[Threshold, ...]:
    """Rows naming no closing gate, including the ones that never mention `closing` at all.

    `closing` defaults to None, so a row that omits the field is open in exactly the same way as one
    that writes `closing=None`, and a search for the literal finds only the second kind
    (`pressure_melting_point_basal_switch` has never carried the field).

    Returns:
        The declarations, in the register's order.
    """
    return tuple(t for t in THRESHOLDS if t.closing is None)


def jump_sites() -> tuple[Threshold, ...]:
    """The rows a jump invariant is owed on, derived.

    A ramp may not enlarge or invert the discontinuity it exists to remove, so the rows that owe the
    measurement are exactly:

    * every row whose gated value jumps (`value_jump == 'jumps'`), with or without a ramp. A row
        with no ramp owes the number that is left on the table: for any site that stays hard, the
        number that refused it;
    * every row a declared variant varies, whatever its value-jump class, because a selector a
        configuration can set is a decision the gate must cover.

    Derived, never hand-listed: a new open row enters the gate's scope by being declared, and the
    gate fails until it is covered (see :func:`rows_without_a_closing_gate` for what a hand-kept
    census misses).

    Out of scope by the register's own classification, and self-correcting:
    `glp_cut_element_quadrature` is `off_value_path` (a quadrature rule, not a switch), so it has no
    jump to bound. The gate prints its forward jump anyway; if the number were ever large the
    classification is what is wrong, `value_jump` moves to 'jumps', and this function puts the row
    in scope without anyone editing a list.

    Returns:
        The declarations, in the register's order.
    """
    varied = {v.threshold for v in VARIANTS}
    return tuple(t for t in THRESHOLDS if t.value_jump == "jumps" or t.name in varied)


# --------------------------------------------------------------------------
# W: the width register.
#
# Every declared variant replaces a boolean with `compact_ramp`, and the kernel's own docstring
# settles the accuracy question in closed form: `M0 = 0` exactly, `M1 = -w^2/56`, so a smooth
# default costs `O(w^2)` and a narrower width is strictly better in the forward. That argument is
# about one element at a fixed position relative to the threshold. What the model pays is a sum over
# the evaluation points that land inside the band, and how many land there is decided by the width's
# own construction.
#
# A width built from the quantity it gates is not a resolution scale: `uphill_margin_fraction`'s
# width is `max|d upper|`, the step the ramp straddles, so there is no independent knob, and part of
# its band (the edges where `|gated|/width` is scale-invariant) stays fractional at every scale. The
# rest of the band empties as the width narrows, so the site converges, slowly, limited by
# occupancy. With a width injected at every site every ramp gets one construction and one verdict,
# from three asserts:
#   the set: exact at every width, structurally (an invariant, never swept);
#   the field: the sweep; its order is the per-site result, not a pass criterion;
#   the gradient: against the hard model's own per-cell jump oracle, the only arm that can fail
#     on gradient death.
#
# `OR -> max` introduces no non-locality: `rho` is monotone, so it commutes with max
# (`max_c rho((h_c-H)/w) == rho((max_c h_c - H)/w)`, and `any_c(h_c > H)` is `max_c h_c > H`). The
# composition is a single ramp on one scalar. What looks like masking is `d(max_c h_c)/dh_c`, MALI's
# own structure, carried identically by the boolean.
#
# The fields below carry the width's construction, MALI's predicate verbatim (wrapper included,
# because the wrapper changes the argument), the scalar argument that predicate reduces to, and that
# argument's units, which are asserted equal to the width's. Without this row the failure is silent:
# a scale-invariant ramp passes its bitwise hard-limit gate (at width exactly 0 every compact ramp
# is its own boolean, by construction), passes its coherent-step acceptance (it is fractional
# everywhere, so it carries a derivative everywhere), and reads as a closed capability in every
# table. Only a narrowing sweep separates it from a convergent one.
# --------------------------------------------------------------------------

#: What a ramp gates, and what its width is built from, named as kinds so the criterion below is
#: decidable. A level is a field value measured against a threshold; a difference is a
#: neighbour-to-neighbour change in a field; config is a constant that does not move with the state.
#: `(level of f, difference of f)` is separated: the two are independent.
#: `(difference of f, difference of f)` is not.
RAMP_QUANTITY_KINDS: tuple[str, ...] = ("level", "difference", "config")


def scale_separated(gated_kind: str, gated_field: str, width_kind: str, width_field: str) -> bool:
    """A diagnostic, not a verdict.

    It answers "is any part of this ramp's band scale-invariant", a real property with a real
    consequence: a subset of evaluation points stays fractional at every scale, so convergence is
    occupancy-limited and slow. It does not answer "can this width converge": a non-separated site
    still converges, because the rest of the band empties normally. Only the sweep answers that, and
    the sweep exists at every site.

    A config width is separated by construction: it does not move with the state at all. A width
    built from a difference of the same field whose difference is gated is not separated: the
    occupancy ratio `|gated| / width` is invariant under `width -> s * width`, so the same
    evaluation points remain inside the band at every `s > 0`, and that part of the forward error
    collapses only discontinuously at `s = 0`.

    A level gated with a difference-derived width is separated: `|f - threshold|` and `max|df|` are
    independent quantities, so narrowing empties the band. That is the dynamic-extent construction.

    Args:
        gated_kind: The gated quantity's kind, one of `RAMP_QUANTITY_KINDS`.
        gated_field: The physical field the gated quantity is built from.
        width_kind: The width's kind, one of `RAMP_QUANTITY_KINDS`.
        width_field: The field the width is built from.

    Returns:
        Whether the ramp's band is scale-separated.

    Raises:
        ValueError: A kind is not one of `RAMP_QUANTITY_KINDS`.
    """
    for kind in (gated_kind, width_kind):
        if kind not in RAMP_QUANTITY_KINDS:
            raise ValueError(
                f"ramp quantity kind must be one of {RAMP_QUANTITY_KINDS}, got {kind!r}"
            )
    if width_kind == "config":
        return True
    return not (gated_kind == width_kind == "difference" and gated_field == width_field)


@dataclass(frozen=True)
class RampSite:
    """One compact-kernel call site in ``src/``.

    Keyed on call sites rather than on variants, because a variant can carry several ramps with
    different widths (the dynamic-extent variant carries four across three functions) and the
    criterion is per ramp. The key is
    ``(module, enclosing function, the gated expression as written)``, which an AST walk can recover
    and therefore what completeness can be asserted against.
    """

    module: str  #: path under src/jaxmali/
    func: str  # the enclosing function of the call
    gated: str  #: the expression passed as `excess`, verbatim
    gated_kind: str  #: one of RAMP_QUANTITY_KINDS
    gated_field: str  #: the physical field the gated quantity is built from
    width: str  #: the expression passed as `width`, verbatim
    width_kind: str
    width_field: str
    width_units: str  #: the units the width is a length in — never dimensionless
    domain_clip: str | None  #: the admissibility bound applied, or None
    variant: str | None  #: the DeclaredVariant this ramp belongs to
    #: MALI's own predicate at this site: the boolean the ramp must reproduce exactly at m > 1/2,
    #: and the thing the ramp must be centred on. Verbatim, including any any/all/count wrapper: the
    #: wrapper changes the argument, so a predicate recorded without it names the wrong scalar.
    mali_predicate: str
    #: The scalar argument that predicate reduces to, with the reduction written out. `rho` is
    #: monotone, so it commutes with max: `any_c(h_c > H)` is `max_c h_c > H`, one scalar, and the
    #: ramp is a single ramp on it.
    argument: str
    #: That argument's units, asserted equal to `width_units`: a width is a length in the argument's
    #: own units or it is not a width at all. This check catches a thickness-scaled width on a
    #: flotation argument and the use of the step as a width.
    argument_units: str
    #: The value jump this ramp straddles: what changes discontinuously when the predicate flips. A
    #: ramp must span this jump.
    jump: str
    #: Where the width comes from: `derived` (the change-of-variables Jacobian on the argument's own
    #: field), `config` (a config length native to this argument), or `borrowed` (a config length
    #: taken from another boolean's threshold). A borrowed width is dimensionally fine and
    #: physically arbitrary for the argument it is applied to, which makes it a sweepable condition
    #: rather than a refusal: the quantity the field arm puts a number on. A `borrowed` row must
    #: name what it borrowed from.
    width_provenance: str
    status: str

    @property
    def key(self) -> tuple[str, str, str]:
        """The site's key: ``(module, enclosing function, the gated expression)``."""
        return (self.module, self.func, self.gated)

    @property
    def separated(self) -> bool:
        """Entailed by the four kind/field fields, never declared per row."""
        return scale_separated(self.gated_kind, self.gated_field, self.width_kind, self.width_field)


#: Every compact-kernel call site in ``src/``, its width, and whether that width can converge.
#: Completeness is asserted by an AST walk over ``src/``:
#: `test_declared_variants.py::test_every_ramp_call_site_in_src_is_registered_with_its_width`.
RAMP_SITES: tuple[RampSite, ...] = (
    RampSite(
        module="parameterizations/extent.py",
        func="dynamic_fraction",
        gated="h - dynamic_thickness",
        gated_kind="level",
        gated_field="thickness",
        width="width",  # <- extent.projection_width at both call sites
        width_kind="difference",
        width_field="thickness",
        width_units="m of ice thickness",
        domain_clip="w <= 2 * (H_dyn - 0), so the support cannot reach h < 0",
        variant="smooth dynamic extent (the marine-margin mask)",
        mali_predicate=(
            "h > config_dynamic_thickness, wrapped by MALI's vertex/edge `any` over "
            "incident cells (mali_masks' MASK_DYNAMIC_ICE stage, then `has_dyn = "
            "or_last(...)`)"
        ),
        argument=(
            "max_c h_c - config_dynamic_thickness (the `any` wrapper is a MAX over the "
            "incident cells, and rho commutes with it, so this is ONE scalar)"
        ),
        argument_units="m of ice thickness",
        jump=(
            "the edge velocity is KEPT or ZEROED, and the cell enters or leaves the FEM "
            "mesh — 53.7 % of the -1.040950e+02 objective jump"
        ),
        width_provenance="derived",
        status=(
            "CONVERGES, and it is the only row MEASURED on a trajectory. The "
            "width-only narrowing sweep against MALI's banked free-running "
            "trajectory (6 arms, padded path, glp pinned hard and softmin off so "
            "the width is the ONLY variable) reads local exponent 2.025 over the "
            "first octave — the PREDICTED 2 — and the band empties at four of six "
            "evaluated states by w = 10 m. Its SAMPLING FLOOR is measured too: "
            "the six flipping cells are all retained at w >= 2.5 m and four of "
            "the six are lost at 1.25 m, so the admissible window on this "
            "trajectory is w in [2.5, 20] m and the shipped bound 2*H_dyn = 20 m "
            "sits at the wide end of it"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="demotion_fraction",
        gated="0.95 * thinnest - hh",
        gated_kind="level",
        gated_field="thickness",
        width="width",
        width_kind="difference",
        width_field="thickness",
        width_units="m of ice thickness",
        domain_clip="inherited from dynamic_fraction's derived width",
        variant="smooth dynamic extent (the marine-margin mask)",
        mali_predicate=(
            "h < 0.95 * thinnest_non_margin_nb (the four-way demotion test's thin "
            "clause; `thinnest` is a MIN over neighbours)"
        ),
        argument=(
            "0.95 * min_nb(h) - h_c — the neighbour reduction is a MIN and the "
            "difference is still ONE scalar, so it telescopes when probed on that "
            "scalar"
        ),
        argument_units="m of ice thickness",
        jump=("the same dynamic-bit jump as the row above, reached by the demotion path"),
        width_provenance="derived",
        status=(
            "CONVERGES — rides the row above (a LEVEL against a "
            "DIFFERENCE-derived width) and is swept with it. It is the reason "
            "the shipped arm shows 13 fractional cells at state 0 where the "
            "|h - H_dyn| band is empty: the DEMOTION half is a separate gated "
            "quantity on the same width, which a sweep that watched only the "
            "thickness threshold would have mis-attributed"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="floating_fraction",
        gated="h_flot - h",
        gated_kind="level",
        gated_field="thickness",
        width="width",  # caller-supplied: config 10 m (BMB) or the raw Jacobian (front)
        width_kind="difference",  # the worst case across callers; config is the other
        width_field="thickness",
        width_units="m of ice thickness",
        domain_clip="the h > 0 ice test stays BOOLEAN — the domain boundary, not a threshold",
        variant="smooth melt gating (proportional connectivity)",
        mali_predicate=("rho_i/rho_o * H <= sea_level - bed (floating_cells; no wrapper)"),
        argument=("(rho_o/rho_i)(sea_level - bed) - H, a per-cell scalar"),
        argument_units="m of ice thickness",
        jump=(
            "sub-shelf melt switches on or off: a banked 2.8e7 m3/yr at a coherent "
            "5-cell grounding-line crossing, of which the boolean predicts 0.00 %"
        ),
        width_provenance=(
            "borrowed: config_dynamic_thickness — MALI's DYNAMIC-EXTENT threshold, "
            "applied here to a FLOTATION argument. Dimensionally fine (both metres of "
            "ice); physically arbitrary for this switch, and the relative scale is the "
            "trap: 10 m against a flotation height of ~900 m for 1000 m ice is 1.1 %. "
            "UNDERIVED FOR THIS ARGUMENT, hence sweepable"
        ),
        status=(
            "SEPARATED for both callers (a LEVEL either way), NOT SWEPT on a "
            "trajectory, and the sweep is OWED rather than skipped: the BMB laws "
            "are not composed into the composed transient, so its fixture is "
            "`test_fo_bmb_variant.py`'s. TWO things a sweep here must not get "
            "wrong. (1) The relative width: 10 m of THICKNESS against a flotation "
            "height of ~900 m for 1000 m ice is 1.1 %, so 'oversized' cannot be "
            "read off the 10 m. (2) The width is CALLER-SUPPLIED and the two "
            "callers disagree in kind — config for BMB, the raw thickness "
            "Jacobian from `front.front_fractions`, UNCLIPPED there where the "
            "dynamic leaf beside it clips at 2*H_dyn"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="albany_grounded_fraction",
        gated="excess",  # rho_i*H + rho_o*bed — Albany's own grounded test
        gated_kind="level",
        gated_field="flotation_excess",
        width="width",  # <- glp_width, assembly.py:597 <- config_dynamic_thickness
        width_kind="config",
        width_field="config_dynamic_thickness",
        width_units="m of ice thickness",
        domain_clip=None,
        variant="smooth grounded fraction (GLP)",
        mali_predicate=(
            "rho_i*H > -rho_o*bed (Albany's BasalFrictionCoefficient_Def.hpp:528), "
            "evaluated PER QUADRATURE POINT; no wrapper"
        ),
        argument=("rho_i*H + rho_o*bed at the quadrature point"),
        argument_units="m of ice thickness",
        jump=(
            "the basal friction coefficient beta, O(1e8) Pa s/m on the staged decks, "
            "goes to exactly 0 — the jump is the whole friction term"
        ),
        width_provenance=(
            "borrowed: config_dynamic_thickness, via `glp_width` — the docstring says "
            "it outright ('as floating_fraction, config_dynamic_thickness — the same "
            "physical, config-derived length'). Units are COMMENSURATE — "
            "extent.py:326 normalises the excess by rho_i, so what reaches the "
            "kernel is in METRES OF ICE and the mismatch check clears here "
            "legitimately. What remains is a width taken from a DIFFERENT "
            "boolean's threshold and never derived for this one. UNDERIVED FOR "
            "THIS ARGUMENT, hence sweepable"
        ),
        status=(
            "**IT GETS THE SAME THREE ASSERTS AS EVERY OTHER SITE — no carve-out** "
            "(corrected; this row previously read 'nothing to sweep', which "
            "confused the SHIPPING MODE with the site). TWO SPECIFICS. (1) THE ARGUMENT "
            "is `(rho_i*h + rho_o*bed)/rho_i` in METRES OF ICE, per quadrature point, 16 "
            "QPs on the basal triangle — so the width sweeps in those units and the "
            "borrowed `config_dynamic_thickness` is the sweepable condition. (2) **THE "
            "BITWISE REFERENCE IS `hard`, NOT `cut`.** `cut` is a DIFFERENT INTEGRAL — "
            "the exact sub-element geometry — so it can never be a bitwise target for a "
            "ramp; it is the 'more correct than MALI' mode, it is what SHIPS, and its "
            "0.3988 m against MALI's trajectory is therefore a CHOSEN deviation nobody "
            "has tried to remove rather than an error to converge away. The row compares "
            "FO-`smooth` against FO-`hard`, and `hard` is already entry-identical to the "
            "assembly bank. The coverage principle still DOMINATES `ste` (`area` closes "
            "33.70 % of the gap where `ste` closes 0.17 %), which is a statement about "
            "WHICH VARIANT to prefer, not about whether this width can be measured"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="marine_extension_fraction",
        gated="-bed",
        gated_kind="level",
        gated_field="bed_topography",
        width="w_bed",
        width_kind="difference",
        width_field="bed_topography",
        width_units="m of bed elevation",
        domain_clip=None,  # bed has no admissibility wall — stated at the law
        variant="softmin marine-extension source (the argmin)",
        mali_predicate=(
            "bed < 0 (marine_extension_map's marine test), multiplied by an OR over "
            "neighbours which is a MAX on the dynamic FRACTION, not on this argument"
        ),
        argument=(
            "-bed — the `1[bed < 0]` factor exactly as passed to the kernel. The OR "
            "over neighbours is a MAX taken on the dynamic FRACTION, a separate "
            "multiplicand, so it does not enter this argument"
        ),
        argument_units="m of bed elevation",
        jump=("the cell joins or leaves the extension set, taking a neighbour's fields"),
        width_provenance="derived",
        status=(
            "SEPARATED (a LEVEL against a DIFFERENCE-derived width) and NOT "
            "REACHABLE: the bed half has no production consumer, so there is no "
            "trajectory to sweep it on and its own row says so. "
            "Registered because an unregistered ramp is exactly what this walk "
            "exists to catch — it was built and its width had never "
            "been examined"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="marine_extension_softmin_fields",
        gated="gap",  # m + w/2 - s_i, a difference of neighbour surface elevations
        gated_kind="difference",
        gated_field="upper_surface",
        width="jnp.broadcast_to(w[:, None], gap.shape)",
        width_kind="difference",
        width_field="upper_surface",
        width_units="m of surface elevation",
        domain_clip=None,
        variant="softmin marine-extension source (the argmin)",
        mali_predicate=(
            "argmin over eligible neighbours' surface elevation "
            "(extended_margin_fields) — the wrapper IS the reduction here"
        ),
        argument=("s_i - min_j s_j, the candidate's score above the winner"),
        argument_units="m of surface elevation",
        jump=(
            "the extended cell takes a DIFFERENT source cell's fields — characterized "
            "at 15.1-20.3 % of the predicted change"
        ),
        width_provenance="derived",
        status=(
            "**'REFUSED BY THE SAME ALGEBRA' IS WITHDRAWN with its sibling.** The "
            "scale-invariant SUBSET is real; the conclusion drawn from it was not. What "
            "is true and unchanged is that this site has never been swept on any "
            "trajectory: its measured cost on the composed transient is 8.5e-04 m because 4 of 5 "
            "staged bundles are DEGENERATE on this axis, so no staged fixture engages "
            "it. That is a fixture-coverage statement (rule 4b's shape), and the sweep "
            "it owes needs the multi-eligible fixture the softmin's own gate "
            "constructs. The record settled this width's FORM by a change of variables and "
            "the form is right; what was never asked is whether it can be NARROWED, and "
            "the whole-step NaN injection now makes that answerable rather than assumed"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="uphill_margin_fraction",
        gated="gap",
        gated_kind="difference",
        gated_field="upper_surface",
        width="w_e",
        width_kind="difference",
        width_field="upper_surface",
        width_units="m of surface elevation",
        domain_clip=None,  # "no domain clip" — stated in the source itself
        variant="smooth dynamic extent (the marine-margin mask)",
        mali_predicate=(
            "upper[c1] > upper[c0] on a dynamic-margin edge (uphill_margin_edges); no "
            "wrapper on the argument — the max over the edge's two cells is taken on "
            "the FRACTION"
        ),
        argument=("upper[c1] - upper[c0], the neighbour gap in surface elevation"),
        argument_units="m of surface elevation",
        jump=(
            "u_edge -> 0 on the selected edges; 13.9 % of the acceptance probe's "
            "realised energy sits on 4 such edges"
        ),
        width_provenance="derived",
        status=(
            "**'CANNOT CONVERGE' IS WITHDRAWN.** It DOES converge — fitted "
            "order 0.713 over five octaves with the local exponent rising 0.147 -> "
            "0.189 -> 0.443 -> 1.240 -> 1.762, and the keep occupancy falling 47 -> 10 "
            "-> 10 -> 10 -> 4 -> 0. The withdrawn claim rested on TWO points reading "
            "0.147 and on an algebra that refutes itself: if |gap|/w were "
            "scale-invariant EVERYWHERE the error would be FLAT, and it fell 10.7 % "
            "over that octave. The occupancy is the number that settles it and it was "
            "measured and not banked. What survives is narrower and still real: the "
            "occupancy PLATEAUS at 10 for three octaves — the scale-invariant SUBSET "
            "(25 of 382 margin edges below 1/64) showing through — so convergence here "
            "is OCCUPANCY-LIMITED and slower than the O(w^2) the kernel's moments "
            "promise. **THE ACTUAL DEFECT: the width IS `max|d upper|`, the STEP the "
            "ramp straddles rather than a scale at which to resolve it** — the units "
            "check passes only because a step and a width share units — so until "
            "the whole-step NaN injection there was no knob and 'cannot converge' was 'cannot be "
            "swept'. It still owns 12.3x of the shipped-width forward error (1.9865 -> "
            "0.1614 m when pinned), which is what makes it worth fixing; the fix is a "
            "width that is not the jump, it is a BEHAVIOUR change, and it re-prices "
            "the edge-half numbers"
        ),
    ),
    RampSite(
        module="parameterizations/extent.py",
        func="uphill_margin_fraction",
        gated="-gap",
        gated_kind="difference",
        gated_field="upper_surface",
        width="w_e",
        width_kind="difference",
        width_field="upper_surface",
        width_units="m of surface elevation",
        domain_clip=None,
        variant="smooth dynamic extent (the marine-margin mask)",
        mali_predicate=("upper[c0] > upper[c1] — the same edge read from its other cell"),
        argument=("upper[c0] - upper[c1], the same gap with the opposite sign"),
        argument_units="m of surface elevation",
        jump=("the antisymmetric half of the same u_edge -> 0 jump"),
        width_provenance="derived",
        status=(
            "The antisymmetric twin, and the same claim is WITHDRAWN here: this site "
            "converges at fitted order 0.713, not at 0 — keep occupancy 47 -> 10 -> 10 "
            "-> 10 -> 4 -> 0 across five octaves, so the band does empty. Registered "
            "separately because the register is keyed on call sites: a width fix "
            "applied to one direction and not the other would leave the variant "
            "non-antisymmetric, and only a per-site key can see that"
        ),
    ),
    RampSite(
        module="parameterizations/front_geometry.py",
        func="dynamic_bit",
        gated="s1",
        gated_kind="level",
        gated_field="thickness",
        width="w_dyn",
        width_kind="difference",
        width_field="thickness",
        width_units="m of ice thickness",
        domain_clip="w <= 2 * config.dynamic_thickness",
        variant="smooth berg removal (front maintenance)",
        mali_predicate=(
            "MASK_DYNAMIC_ICE inside front_masks' mask trio (per cell) — "
            "the FULL two-stage bit, `h > config_dynamic_thickness` "
            "AND NOT the floating-margin demotion, routed through "
            "`extent.dynamic_fraction` so the front path and the FEM path cannot "
            "spell the same mask two ways; the berg/island `count <= 1` wrappers gate "
            "a DIFFERENT threshold, registered with rank 5. THIS SITE IS THE TOY "
            "(adj=None) PATH's stage-1-only ramp — with adjacency the ramp is "
            "`dynamic_fraction`'s own and is registered with rank 2"
        ),
        argument=("h_c - config_dynamic_thickness"),
        argument_units="m of ice thickness",
        jump=(
            "an iceberg or island is REMOVED and its mass leaves the domain — the berg "
            "gate moves 0.0099 -> 0.9515"
        ),
        width_provenance="derived",
        status=(
            "SEPARATED — the twin of the dynamic-extent row, and it inherits that "
            "row's convergence ARGUMENT but not its MEASUREMENT: front maintenance "
            "is not composed into the composed transient, so its own trajectory sweep "
            "is OWED on `mismipplus_8000m_removalberg10y_gl`. Stated as owed, "
            "because 'the twin converges' is an argument from construction and "
            "this gate exists because such arguments were not being checked"
        ),
    ),
)


#: Sites where the width is not in the argument's units, each with its refusal. Checked both ways: a
#: new mis-united width fails until it is declared and refused, and a declaration with no mismatch
#: fails as stale.
#:
#: Empty. `albany_grounded_fraction`'s width is `config_dynamic_thickness`, an ice thickness, and
#: its argument is normalised to it: `excess = (rho_i*h + rho_o*bed) / rho_i`, so the expression
#: reaching the kernel is in metres of ice and the width is commensurate. The rule: `argument_units`
#: is the unit of the expression passed to the kernel, post-normalisation, never as conceptually
#: formed. GLP is the only call site that normalises.
RAMP_UNIT_REFUSALS: dict[str, str] = {}


def ramp_sites_that_cannot_converge() -> tuple[RampSite, ...]:
    """The rows the criterion refuses, computed from the fields, never listed.

    Returns:
        The call sites, in the register's order.
    """
    return tuple(r for r in RAMP_SITES if not r.separated)
