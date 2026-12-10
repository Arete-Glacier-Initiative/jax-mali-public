"""The FO solver's options as data: the declared variants, the derivative spellings and operators.

`FO_MODES` holds each declared variant and MALI build a case's ``namelist.jaxmali`` selects,
keyed to the MALI option it refines, with its default, its values and the rows that gate it.
`FO_SPELLINGS` holds the derivative spellings, which change no physics and each name the row that
proves it; `FO_OPERATORS` the FO backend's derivative operators with the rows that hold and price
them; and `PRODUCTION_GATES` the test modules that hold the production configuration against
MALI's own output, with the MALI test case each one's fixtures come from. `core.config` reads a
case's ``namelist.jaxmali`` against these tables.
"""

FO_MODES: dict = {
    # the kernel family. 'cut' is the exact integral (its kernel error against the refined oracle is
    # ~1e-13, Albany's ~0.4): the default, because for this coverage-class threshold defaulting to
    # hard would default to a known quadrature error. Albany's boolean is the explicit 'none' the
    # pinned gates select. The cut kernel's batched lowering reassociates its reductions at ~1 ulp,
    # confined to basal rows (test_fo_structural).
    "glp_smoothing": {
        "values": {"none", "area", "area_ste", "cut", "smooth", "ste"},
        "default": "cut",
        "refines": ("config_use_glp",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "a cut element's basal friction is integrated over its grounded part, where Albany's "
            "boolean takes a node grounded or not"
        ),
        "reduces": "Albany's boolean, bitwise, on every element of uniform sign",
        "mali_gate": (
            (
                "tests/petsc/test_fo_glp_staircase.py",
                "test_our_kernel_reproduces_albany_glp_staircase",
            ),
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_fo_cut_quadrature.py",
                "test_cut_mode_is_bitwise_hard_on_uniform_sign_elements",
            ),
            (
                "tests/unit/test_velocity_inputs.py",
                "test_albany_grounded_fraction_default_is_bitwise_and_shares_one_kernel",
            ),
        ),
    },
    # the marine-margin ramp. No numeric width on purpose: the width is derived (projection_width)
    # and 'inherit' names the config-derived scale.
    "dynamic_extent_smoothing": {
        "values": {"none", "inherit"},
        # the default is 'none' by the jump invariant: a ramp may not enlarge or invert the
        # discontinuity it exists to remove, and across a flip set this variant inverts the sign at
        # most cells and enlarges the magnitude at most: it does not smooth the event, it rescales
        # it. `scale_separated` flags its uphill half too, and the flag is asserted.
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "the marine margin's dynamic mask is a fraction across config_dynamic_thickness, "
            "where MALI's dynamic bit is 0 or 1"
        ),
        "reduces": "MALI's mask, bitwise, at width none",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_velocity_inputs.py",
                "test_dynamic_fraction_is_the_hard_mask_at_width_none_and_live_across_the_"
                "threshold",
            ),
        ),
    },
    # the softmin source selection; the membership keys on the dynamic mask, hence the same parent.
    "marine_extension_smoothing": {
        "values": {"none", "softmin"},
        # 'none' because `scale_separated` flags it (a score difference gated by a width built from
        # the max of the same differences), and a flagged site may not be a default. Its jump
        # invariant is unmeasured (the staged bundles are degenerate on this axis), so it stays off,
        # the conservative direction: refuse rather than widen. It returns when it has a fixture and
        # passes the invariant.
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "the marine extension's source cell is chosen by a softmin, where MALI's takes the "
            "argmin"
        ),
        "reduces": "the hard argmin, bitwise, on a degenerate target (one eligible neighbour)",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_declared_variants.py",
                "test_every_declared_variants_default_is_BITWISE_the_pre_variant_model",
            ),
        ),
    },
    # the flotation/connectivity gating on the BMB laws.
    "bmb_flotation_smoothing": {
        "values": {"none", "inherit"},
        "default": "inherit",
        "refines": ("config_basal_mass_bal_float",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "the basal melt's flotation and ocean-connectivity gates are fractions (a smooth "
            "flood fill), where MALI's are booleans"
        ),
        "reduces": "MALI's floating cells and flood fill, bitwise, at boolean input",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_velocity_inputs.py",
                "test_floating_fraction_default_is_bitwise_the_hard_boolean",
            ),
            (
                "tests/unit/test_velocity_inputs.py",
                "test_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates",
            ),
        ),
    },
    # The lateral / calving-FRONT sideset's smooth membership, split out of
    # `dynamic_extent_smoothing`, and the split is the point: a smooth lateral weight engaging on
    # `capacity_lateral is not None` alone (`mesh/fem.py`'s own gate) would make populating the
    # lateral superset (a purely STRUCTURAL, bitwise-inert change) silently switch on fractional
    # HYDROSTATIC pressure at the calving front. Two decisions wearing one condition; turning a
    # boundary condition on is something a configuration says.
    #
    # 'derived' raises without a lateral superset rather than degrading: on a per-state pair set the
    # set itself is host-rebuilt at every state, so the membership's crossing derivative cannot
    # exist however smooth the weight. The superset is the caller's (not a production default,
    # available to callers that have a trajectory), so the mode is a request the caller must be able
    # to honour.
    "lateral_front_smoothing": {
        "values": {"none", "derived"},
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "the calving-front sideset's membership is a weight on a fixed superset, where MALI's "
            "mesh takes the margin edges"
        ),
        "reduces": "the boolean membership, bitwise, at the hard limit",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/benchmarks/test_fem_construction.py",
                "test_the_smooth_lateral_weight_reduces_to_the_boolean_membership",
            ),
            (
                "tests/unit/test_velocity_inputs.py",
                "test_lateral_margin_fraction_is_the_hard_rules_composition_and_is_live",
            ),
        ),
    },
    # The edge dynamic-margin membership inside the uphill factor, split out of
    # `dynamic_extent_smoothing` for the opposite reason to `lateral_front_smoothing`'s split: this
    # one is a measured trade, and a trade needs two settings.
    #
    # What it fixes. `uphill_margin_fraction` takes `MASK_DYNAMIC_MARGIN` as a precomputed boolean,
    # so under the variant `keep` still jumps by a FULL 1.0 on edges at a crossing: a boolean
    # multiplying a smooth factor is still a boolean. The mask is not ice-presence derived:
    # `MASK_MARGIN` is ice-presence, and `MASK_DYNAMIC_MARGIN` keys on the dynamic bit, the very
    # threshold the variant exists to smooth. `extent.dynamic_margin_fraction` is the rule's own
    # composition (max_c f * max_c(1-f)), bitwise the boolean at boolean input.
    #
    # Why it is off, and it is a number not a scruple. With it on, the marine-margin variant's
    # forward jump nearly vanishes, but every gradient statistic falls (the edge-ramp recovery
    # share, the full-variant share and the derived-capacity acceptance), and the last two turn
    # CLOSED gates red: it removes most of the forward discontinuity and costs about a tenth of the
    # gradient share, the two effects isolated.
    #
    # The cost is a tangent change, concentrated, and irreducible on this axis. The share's
    # normalizer is the hard model's realised change, which this mode cannot touch (bitwise in both
    # settings), so the numerator alone falls; the three statistics use different bands and
    # epsilons, so they corroborate rather than repeat; the change sits on the edges with a
    # fractional margin, most of them where the boolean says not-margin at all (the fraction turns
    # the uphill zeroing weakly on there). Narrowing the membership's band does not close it: both
    # settings collapse together.
    #
    # Trigger: the acceptance's capacity is derived for one ramp and the keep chain carries TWO;
    # extending it by the composition law is what this default waits on.
    "margin_membership_smoothing": {
        "values": {"none", "derived"},
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "the edge dynamic-margin membership inside the uphill factor is a fraction, where "
            "MALI's mask is a boolean"
        ),
        "reduces": "MALI's MASK_DYNAMIC_MARGIN edge bit, bitwise, at boolean input",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_declared_variants.py",
                "test_every_declared_variants_default_is_BITWISE_the_pre_variant_model",
            ),
        ),
    },
    # the berg/island removal (widths derived inside front_fractions).
    "front_maintenance_smoothing": {
        "values": {"none", "derived"},
        "default": "derived",
        "refines": ("config_remove_icebergs", "config_remove_small_islands"),
        "kind": "variant",
        "mali": "none",
        "experimental": True,
        "departs": (
            "berg and island removal are fractions of the masks, where MALI removes whole cells"
        ),
        "reduces": "MALI's removal, bitwise, on a boolean-equivalent state",
        "mali_gate": (
            (
                "tests/benchmarks/test_ingestion.py",
                "test_the_init_time_removal_matches_MALIs_OWN_record_0",
            ),
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_front_mass_contract.py",
                "test_the_smooth_front_maintenance_recovers_the_berg_mass_jump",
            ),
        ),
    },
    # The fed-tip rule (the tip ratchet). MALI demotes a floating margin cell beside open ocean
    # unless it is >= 0.95x its thinnest non-margin iced neighbour, and with none the reference is
    # the 1e36 sentinel (`mpas_li_mask.F:401`): the cell is demoted at any thickness while it
    # floats, fed by a dynamic neighbour and never drained. `ceiling`: such a cell takes its
    # thinnest dynamic ice neighbour as the reference, to a fixed point (`extent.fed_tip_promoted`);
    # with no dynamic neighbour MALI's demotion stands. `none` is MALI's, the default: unlike the
    # smooth modes above this is a FRONT rule, and a case selects it as a declared departure
    # (`case_departures` reads the FO modes too).
    "fed_tip_rule": {
        "values": {"none", "ceiling"},
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "departs": (
            "`ceiling`: a floating margin cell fed by a dynamic neighbour takes its thinnest "
            "dynamic neighbour as its demotion reference, where MALI's is the 1e36 sentinel"
        ),
        "reduces": "MALI's demotion wherever the cell has no dynamic neighbour",
        "mali_gate": (
            (
                "tests/petsc/test_fo_front_variants.py",
                "test_the_FED_TIP_rule_holds_its_invariant_at_every_solve_where_MALIs_rule_"
                "breaks_it",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_front_variants.py",
                "test_an_UNFED_sentinel_keeps_MALIs_demotion_and_a_thin_one_stays_below_its_"
                "ceiling",
            ),
            (
                "tests/unit/test_front_variants.py",
                "test_the_FED_TIP_rule_promotes_a_fed_sentinel_to_its_FIXED_POINT_and_leaves_"
                "MALIs_mask",
            ),
        ),
    },
    # The free-component rule (the detached block): a component of the velocity solve's FE graph
    # with no grounded dynamic node and no Dirichlet node leaves the dynamic set for the SOLVE with
    # its mass kept (`free_components.free_fe_components`, `fo_grid_at_state`), not `cellMask`:
    # MALI's fill removes it on MALI's schedule. `none` is MALI's (the component is solved; Albany
    # fails there and MALI advects the failed iterate).
    "free_component_rule": {
        "values": {"none", "out_of_solve"},
        "default": "none",
        "refines": ("config_dynamic_thickness",),
        "kind": "variant",
        "mali": "none",
        "departs": (
            "`out_of_solve`: an FE component with no grounded and no Dirichlet node leaves the "
            "velocity solve with its mass kept, where MALI solves it"
        ),
        "reduces": "MALI's solve wherever every component is supported",
        "mali_gate": (
            (
                "tests/petsc/test_fo_front_variants.py",
                "test_a_FREE_COMPONENT_keeps_its_mass_until_MALIs_fill_removes_it",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_front_variants.py",
                "test_a_free_component_leaves_the_SOLVE_mask_and_ONLY_it",
            ),
            (
                "tests/unit/test_front_variants.py",
                "test_a_GROUNDED_node_or_a_DIRICHLET_node_SUPPORTS_the_block",
            ),
        ),
    },
    # MALI's post-SOLVE velocity cap, `limit_fast_ice` (mpas_li_velocity.F:646, :1027-1144): every
    # cell whose largest interface speed exceeds `config_unrealistic_velocity` is scaled to it after
    # every velocity solve, and the edges touching it per interface, before the CFL is read. The
    # default: MALI applies it on every run (`mpas_li_velocity.F:648`), so the model without it is a
    # departure. `none` leaves the velocity as the solve returned it; a case selects it as a
    # declared departure.
    "velocity_cap_rule": {
        "values": {"none", "limit_fast_ice"},
        "default": "limit_fast_ice",
        "refines": ("config_unrealistic_velocity",),
        "kind": "variant",
        "mali": "limit_fast_ice",
        "departs": (
            "`none` leaves the velocity as the solve returns it, where MALI scales a cell above "
            "config_unrealistic_velocity down to it"
        ),
        "reduces": "MALI's cap wherever no cell exceeds config_unrealistic_velocity",
        "mali_gate": (
            (
                "tests/unit/test_limit_fast_ice.py",
                "test_the_cap_is_MALIs_limit_fast_ice_on_its_bank",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_limit_fast_ice.py",
                "test_the_cap_is_BITWISE_where_it_does_not_bind_in_value_and_in_cotangent",
            ),
        ),
    },
    # The negative-layer rule. An upwind step over its own raw advective bound can leave a layer at
    # or below zero, and MALI never computes that state: its fixed-dt mode refuses the step
    # (`fe_rk.F:988-994`), as our default does (`--dt-cfl abort`). `none`, the default, is the
    # layered mass balance every MALI-run fixture has compared (`clip(cumsum - ablat, 0, col)`, the
    # blend over `maximum(new, 1e-300)`). `mali_loop` is MALI's arithmetic on such a layer,
    # transcribed (`mpas_li_advection.F:984-1069`): (F1) on a column holding a negative layer the
    # ablation loop in closed form, nothing at zero ablation; (F2) the accumulation blend only where
    # the new layer is positive. Where every layer is positive it reduces to the default bitwise at
    # the kernel boundary (test_continuity.py), and a run that steps past the refusal selects it as
    # a declared departure (a fixed-dt run under the `record` CFL rule refuses without it,
    # `model.py`).
    "negative_layer_rule": {
        "values": {"none", "mali_loop"},
        "default": "none",
        "refines": ("config_thickness_advection",),
        "kind": "variant",
        "mali": "none",
        "departs": (
            "`mali_loop` applies MALI's apply_mass_balance arithmetic to a layer the upwind step "
            "left at or below zero, a state MALI's fixed-dt mode refuses to step into"
        ),
        "reduces": "the default, bitwise, wherever every layer is positive",
        "mali_gate": (
            (
                "tests/benchmarks/test_vs_mali.py",
                "test_the_thermal_step_reproduces_malis_own_SLIVER_column_at_the_event_instant",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_continuity.py",
                "test_the_NEGATIVE_LAYER_DEFAULT_is_the_pre_fix_program_and_the_variant_REDUCES_to_"
                "it",
            ),
        ),
    },
    # The Dirichlet thickness rule. Where a regional domain stops inside grounded ice, its lateral
    # Dirichlet cells (`dirichletVelocityMask` on an interface above the bed, MALI's own lateral
    # set, `mpas_li_mask.F:426-429`) carry a prescribed velocity, and MALI advects their thickness
    # like any cell's: with no cell beyond them nothing replaces what they export, so a rim cell
    # drains and an inflow edge admits a flux that decays. `none` is MALI's, the default. `held`
    # keeps each such cell's thickness at its value before the step (the start's, for the whole
    # run): the edge then admits u_D · H₀ into the domain and removes what reaches it, a
    # flux face. MALI has no such condition (its only thickness hold is the global
    # `config_restore_thickness_after_advection`), so a case selects it as a declared departure;
    # with no Dirichlet cell it is the default bitwise
    "dirichlet_thickness_rule": {
        "values": {"none", "held"},
        "default": "none",
        "refines": ("config_thickness_advection",),
        "kind": "variant",
        "mali": "none",
        "departs": (
            "`held` keeps a regional domain's lateral Dirichlet cells at their step-start "
            "thickness, where MALI advects them"
        ),
        "reduces": "the default, bitwise, with no Dirichlet cell",
        "mali_gate": (
            (
                "tests/petsc/test_fo_transient.py",
                "test_the_free_running_transient_tracks_malis_own_trajectory",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_continuity.py",
                "test_the_DIRICHLET_THICKNESS_rule_holds_the_edge_passes_its_flux_and_REDUCES_to_"
                "the_default",
            ),
        ),
    },
    # The SMB step rule. MALI reads a recurring stream at the end of each step that crosses its
    # alarm grid (`mpas_li_core.F:489-502`, the forcing clock), so a fixed step longer than the
    # force interval applies only the records read at its ends (5 of 12 monthly SMB records at 0.2
    # a, 3 at 1/3 a). `read`, the default, is MALI's rule at the run's step. `window_mean` applies,
    # for each step, the mean over the step of the records MALI holds over each force interval when
    # its steps end on the grid (`forcing.streams.ClockedField.window_mean`): every record enters
    # for its share of the step. It reduces to `read` bitwise on every step sequence that puts no
    # grid point strictly inside a step, MALI's own schedule, a month or less ending on the grid
    # (the reduction row, `test_forcing_streams.py`); a case selects it as a declared departure
    "smb_step_rule": {
        "values": {"read", "window_mean"},
        "default": "read",
        "refines": ("config_smb_source",),
        "kind": "variant",
        "mali": "read",
        "departs": (
            "`window_mean` applies the mean of the SMB records over a fixed step, where MALI "
            "applies the record read at the step's end"
        ),
        "reduces": "`read`, bitwise, on MALI's schedule (no record boundary inside a step)",
        "mali_gate_owed": (
            "a public MALI fixture where the rule acts: its MALI rows compared on a case that "
            "is not public"
        ),
        "reduction_row": (
            (
                "tests/unit/test_forcing_streams.py",
                "test_the_SMB_STEP_RULE_default_READS_and_window_mean_REDUCES_to_it_on_MALIs_"
                "schedule",
            ),
        ),
    },
    # The air temperature's and the runoff's step rules, the SMB's for the two other monthly streams
    # MALI applies record by record. Their consumers are nonlinear in the record, so the mean is of
    # what each applies linearly: the thermal solve's surface boundary min(T_air, 0 °C)
    # (mpas_li_thermal.F:945, the new ice's tracer too) and the face melt's runoff factor
    # (q/ρw·86400)^α (mpas_li_iceshelf_melt.F:1643). Each reduces to `read` bitwise on a step
    # sequence with no grid point strictly inside a step, MALI's own schedule
    # (`test_forcing_streams.py`); a case selects them as declared departures
    "sat_step_rule": {
        "values": {"read", "window_mean"},
        "default": "read",
        "refines": ("config_surface_air_temperature_source",),
        "kind": "variant",
        "mali": "read",
        "departs": (
            "`window_mean` applies the mean over a fixed step of the thermal solve's surface "
            "boundary min(T_air, 0 C), where MALI applies the record read at the step's end"
        ),
        "reduces": "`read`, bitwise, on MALI's schedule (no record boundary inside a step)",
        "mali_gate_owed": (
            "a public MALI fixture where the rule acts: its MALI rows compared on a case that "
            "is not public"
        ),
        "reduction_row": (
            (
                "tests/unit/test_forcing_streams.py",
                "test_the_AIR_TEMPERATURE_STEP_RULE_REDUCES_to_the_read_and_averages_the_BOUNDARY",
            ),
        ),
    },
    "runoff_step_rule": {
        "values": {"read", "window_mean"},
        "default": "read",
        "refines": ("config_front_mass_bal_grounded",),
        "kind": "variant",
        "mali": "read",
        "departs": (
            "`window_mean` applies the mean over a fixed step of the face melt's runoff factor, "
            "where MALI applies the record read at the step's end"
        ),
        "reduces": "`read`, bitwise, on MALI's schedule (no record boundary inside a step)",
        "mali_gate_owed": (
            "a public MALI fixture where the rule acts: its MALI rows compared on a case that "
            "is not public"
        ),
        "reduction_row": (
            (
                "tests/unit/test_forcing_streams.py",
                "test_the_RUNOFF_STEP_RULE_REDUCES_to_the_read_and_averages_the_FACE_MELT_LAW",
            ),
        ),
    },
    # What an SSP-RK step combines its stages with. MALI takes ``Prev``'s layers before the face
    # melt (`fe_rk.F:323`, the face melt lowering `thickness` alone, `mpas_li_iceshelf_melt.F:156`),
    # and each stage rebuilds the layers from `thickness` (`mpas_li_advection.F:382`), so the
    # combination (`fe_rk.F:448`) undoes 5/6 of what `faceMeltingThickness` books under RK3. MALI is
    # wrong here, so it is a declared variant: `before_face_melt` is MALI's, the default;
    # `after_face_melt` takes ``Prev`` at the face-melted column, so the step removes what it books.
    # Reduces to the default with no face melt and under forward Euler, which has no combination
    "rk_prev_rule": {
        "values": {"before_face_melt", "after_face_melt"},
        "default": "before_face_melt",
        "refines": ("config_time_integration", "config_front_mass_bal_grounded"),
        "kind": "variant",
        "mali": "before_face_melt",
        "departs": (
            "`after_face_melt` combines an SSP-RK step's stages with the face-melted column, so "
            "the step removes the face melt it books, where MALI's undoes 5/6 of it under RK3"
        ),
        "reduces": "MALI's with no face melt, and under forward Euler",
        "mali_gate_owed": (
            "a public MALI fixture where the rule acts: its MALI rows compared on a case that "
            "is not public"
        ),
        "reduction_row": (
            (
                "tests/unit/test_ssp_rk.py",
                "test_the_RK_PREV_RULE_after_face_melt_REMOVES_what_it_books_and_is_MALIs_"
                "without_one",
            ),
        ),
    },
    # What the budget books that no member of MALI's does. A column that changes class inside a step
    # moves its volume between the halves, and MALI books that move only as the migration member, on
    # the post-continuity masks. The face melt's class changes, the continuity's beyond the
    # grounding-line flux and the migration, and calving's are booked by no member of either MALI,
    # so neither MALI's halves close per step (by hundreds of Gt/a on the grounded half). MALI is
    # wrong here, so it is a declared variant: `mali` writes MALI's members, the default; `per_step`
    # adds six members per stream, each half's unbooked flux at the face melt, the continuity and
    # the calving stage (`analysis.closure_members`), MALI's members unchanged. Output only: no
    # prognostic state reads it
    "budget_closure_rule": {
        "values": {"mali", "per_step"},
        "default": "mali",
        # the stages whose class changes it books: the face melt's and calving's
        "refines": ("config_front_mass_bal_grounded", "config_calving"),
        "kind": "variant",
        "mali": "mali",
        "departs": (
            "`per_step` adds six members per stream, each half's unbooked flux at the face melt, "
            "the continuity and the calving stage; output only"
        ),
        "reduces": "MALI's members, which it leaves unchanged",
        "mali_gate": (
            (
                "tests/benchmarks/test_budget_closure_vs_mali.py",
                "test_MALIs_members_alone_MISS_each_half_per_step",
            ),
            (
                "tests/benchmarks/test_budget_closure_vs_mali.py",
                "test_the_CLOSURE_members_close_each_half_per_step_on_MALIs_own_run",
            ),
        ),
        "reduction_row": (
            (
                "tests/unit/test_mali_fields.py",
                "test_the_BUDGET_CLOSURE_RULE_per_step_CLOSES_each_half_and_each_stage_is_its_"
                "CLASS_CHANGE",
            ),
        ),
    },
}


# ---------------------------------------------------------------------------
# The derivative spellings: a sibling table in the same file, and the sibling-ness is the decision
# rather than a filing convenience.
#
# `JAXMALI_FO_TANGENT_SPELLING`, `JAXMALI_FO_HVP_SPELLING` and `JAXMALI_FO_THERMAL_SO` were
# environment variables read at kernel-build time: configuration read at point of use, which the
# Config layer forbids, and not reproducible (a run's behaviour depended on a runtime flag nothing
# in the tree recorded).
#
# Why not A FO_MODES entry with an empty `refines`, which is the obvious move. Three reasons, and
# the first is the one that matters:
#
# 1. **A FO_MODES entry changes which MODEL this is.** Every mode is a declared-variant selector and
#    flipping it moves the trajectory; `refines` names the MALI namelist option it is a sub-option
#    of. A derivative spelling refines nothing physical because it changes no PHYSICS: all spellings
#    compute the same mathematical object, and that is asserted rather than assumed (agreement near
#    1e-12 at the backend's entry and on the second-order kernel). An empty `refines` would say
#    "this refines nothing" where the truth is "this is not that kind of thing".
# 2. **`Model.from_case` requires a case to resolve every declared mode** (`model.py`'s
#    `set(modes) != set(FO_MODES)` refusal). That is right for physics and wrong here: it would make
#    every existing `namelist.jaxmali` raise until edited, and would demand that a fidelity case
#    state its HVP spelling, which has nothing to do with fidelity.
# 3. **The refusals mean different things.** An unsupported mode value is "this model is not
#    implemented"; an unknown spelling is "this implementation does not exist". Same shape,
#    different sentence.
#
# So `refines` is replaced by `gated_by`, which carries the same burden of proof one level over: a
# mode names the physics option it refines; a spelling names the row that proves it is not a physics
# option, that it reproduces the shipped one.
#
# This table is a declaration, not a menu. Every default is the fast spelling and the alternatives
# exist solely because a replaced spelling stays selectable: they are controls for the gates, not
# options a user chooses. A key in a case's `namelist.jaxmali` that is not the default therefore
# means either a measurement moved or someone left a lever flipped, and both belong in a diff.
#
# The environment variable is demoted, not removed: it stays as the run-level override a same-boot
# comparison needs (one boot, two spellings), and it wins over the file, because an override that
# the configuration could veto is not an override. `solver/fo/solve.py` resolves env -> the active
# configuration -> the default below, and raises on an unknown value at every rung.
#
# One key is a per-backend ARGUMENT instead: `fo_derivative_preconditioner`. It is resolved from a
# case once, by `solver/factory.derivative_pc_for_case` (the caller's value, then this entry's
# `env`, the same run-level override, read there and nowhere else, then the case's file, then the
# default) and handed to `FOBackend` / `FOSolveContext` as `derivative_pc=`, so two backends in one
# process may differ. `solve.py` never resolves it, and `set_active_spellings` refuses it.
FO_SPELLINGS: dict = {
    "fo_tangent_spelling": {
        # forward mode over the retained state, no closure rebuild. `closure` is the jvp it
        # replaced, much slower at production scale.
        "values": ("retained", "closure"),
        "default": "retained",
        "env": "JAXMALI_FO_TANGENT_SPELLING",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_REPLACED_derivative_spelling_is_selectable_and_agrees_at_the_backends_ENTRY",
        ),
    },
    "fo_hvp_spelling": {
        # the fused second-order kernel, the default. `recompute` and `taped` (the jvp-of-vjp) are
        # the spellings before it; both stay selectable and `recompute` is the cross-implementation
        # reference.
        "values": ("retained", "recompute", "taped"),
        "default": "retained",
        "env": "JAXMALI_FO_HVP_SPELLING",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_REPLACED_derivative_spelling_is_selectable_and_agrees_at_the_backends_ENTRY",
        ),
    },
    "fo_thermal_second_order": {
        # the element dissipation's second-order term rides the residual's own traversal.
        # `standalone` is the walk it deleted.
        "values": ("superposed", "standalone"),
        "default": "superposed",
        "env": "JAXMALI_FO_THERMAL_SO",
        "gated_by": (
            "tests/petsc/test_fo_thermal_forward_mode.py",
            "test_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal",
        ),
    },
    "fo_jacobian_retention": {
        # the derivative fill's J values are retained per state across the forward->backward gap (a
        # byte-bounded store on each rank) and a backward step at a state the forward tangent
        # already filled restores J and recomputes only S. `refill` is the shape it replaced: every
        # backward miss re-assembles J at the same (u*, theta) the forward filled. The default is
        # `refill`: at production scale the held variant's saving on the composed call sits inside
        # the spread between two runs of the same shape while it costs summed peak memory, so the
        # replaced shape stays default until the variant is green on both halves;
        # `hold_across_sweeps` is selectable, bitwise-gated, and directed (only a forward sweep
        # retains, so it costs nothing where it cannot pay). Not `retained`:
        # `fo_hvp_spelling = retained` is a shipped value in this table, and the two must not be
        # confused. Kept as a selectable variant: a costlier fill or a longer walk can flip the
        # verdict, and the store, the S-only kernel and the root digests are its instruments.
        "values": ("refill", "hold_across_sweeps"),
        "default": "refill",
        "env": "JAXMALI_FO_JACOBIAN_RETENTION",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_RETAINED_jacobian_restores_BITWISE_and_the_S_only_kernel_IS_the_fills",
        ),
        # Shelved, not replaced: a built variant that lost on one workload. The declaration is data
        # because the verdict below is a number taken at one derivative walk per control, and the
        # workload that flips it (a trajectory Hessian run, many walks per control) is named beside
        # it.
        "shelved": {
            "value": "hold_across_sweeps",
            "measured_on": (
                "hist_08 at np=16, the composed jvp(grad(.)) over T = 4 states — ONE "
                "forward->backward derivative walk per control (arms tq3r / tq5r)"
            ),
            "verdict": (
                "-1.3 s of a 328.2 s composed call (-0.40 %, inside a ~2 s arm-to-arm "
                "spread) for +1,167 MB of summed peak (+2.6 % against a 0.88 % band)"
            ),
            "becomes_default_when": (
                "a TRANSIENT arm issues MORE THAN ONE derivative walk per control — a "
                "trajectory Gauss-Newton / Newton-CG inner solve, ~18 walks per outer step — "
                "where every walk after the first re-fills BOTH sweeps, 2T-1 fills of J's "
                "already computed; re-read on THAT arm, never projected into a default"
            ),
            # The same condition as data, so a banked bar that meets it is found rather than
            # remembered: a bar of the bank `section` names (`transient`, the transient twin's
            # bars in `trust_region_bars_transient_twin.json`), whose derivative walks per control
            # (products per evaluation: a Gauss–Newton product is one tangent sweep and one adjoint
            # sweep) exceed the floor owes a re-read on that run.
            # Nothing in the tree reads it at present.
            "flip_workload": {"section": "transient", "derivative_walks_per_control_gt": 1},
            "removed_when": (
                "the composed wall over THREE warm arms of each spelling on one boot, the "
                "store bounded at T-1 states, still shows it under 1 % of wall for over 1 % "
                "of memory ON A MULTI-WALK WORKLOAD — a one-walk reading no longer removes it"
            ),
        },
    },
    "fo_backward_fusion": {
        # the composed jvp(grad)'s backward step is one host call: the adjoint and its directional
        # derivative from one linearization, one cotangent chain (compiled), lambda once, the
        # forward's tangent from a multi-slot stash, and the cotangent-tangent's transpose riding
        # the second solve. `separate` is the shape it replaced (three primitives per step, the
        # HVP's chain by the eager spelling, a one-slot stash), kept selectable so a same-boot
        # control runs on the tree the bar is written against.
        "values": ("fused", "separate"),
        "default": "fused",
        "env": "JAXMALI_FO_BACKWARD_FUSION",
        "gated_by": (
            "tests/petsc/test_fo_thermal_forward_mode.py",
            "test_the_FUSED_backward_step_IS_the_separate_one_through_the_composed_scan",
        ),
    },
    "fo_solution_retention": {
        # the converged u* is held per (state, starting iterate) across composed calls, so a repeat
        # forward walk at a fixed control iterate (every CG step of a Newton-CG or Gauss-Newton
        # outer iteration after the first) adopts each step's root instead of re-running SNES.
        # Directed: only a forward tangent sweep retains (a plain forward or a gradient-only
        # composition holds nothing); a lookup is consulted by every forward call. `resolve` is the
        # shape every forward call had: SNES at every step, whatever was solved before. The default:
        # a repeat walk at one control makes 0 Newton / 0 KSP steps at under half the wall, summed
        # peak within 0.2 %, theta_bar and Hv at the run-to-run class. A walk by another compiled
        # program (a plain `model.run` after a forward-mode walk) misses from the step its state
        # differs by one ulp and re-solves: the safe outcome of a complete key.
        "values": ("hold_across_calls", "resolve"),
        "default": "hold_across_calls",
        "env": "JAXMALI_FO_SOLUTION_RETENTION",
        "gated_by": (
            "tests/petsc/test_fo_thermal_forward_mode.py",
            "test_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_BITWISE",
        ),
    },
    "fo_store_install": {
        # A store hit at the state the context already holds is served in place. A served forward
        # constructs the state afresh and installs it, and the context's install skip is an identity
        # key (exact for adjacent calls with the same objects, conservative otherwise), so freshly
        # built arrays for a state it already held would re-install, which clears the retained
        # derivative state, and the tangent behind the forward re-fills: every Hessian-vector
        # product of a composed Gauss-Newton or Newton-CG run is that pair, about half the tangent's
        # cost. The hit's own content key decides instead: the state key equals the live
        # linearization's and the held root is that linearization's root (the root is part of any
        # memo keyed on theta). Anything else (the context moved, the root is another start's) takes
        # the full serve: a miss is the safe outcome. No arithmetic moves and nothing is linearized
        # differently, so it is motion for every run. `always` is the replaced behaviour: construct
        # and install on every hit.
        "values": ("skip_when_held", "always"),
        "default": "skip_when_held",
        "env": "JAXMALI_FO_STORE_INSTALL",
        "gated_by": (
            "tests/petsc/test_fo_thermal_forward_mode.py",
            "test_a_STORE_HIT_at_the_HELD_state_installs_NOTHING_and_one_after_the_context_MOVED_does",
        ),
    },
    "fo_heating_verdict": {
        # Who decides that the heating export's state is the installed one. `identity` (the
        # default): `dissipation_elements` compares the grid's and the fields' array memory against
        # what the context holds. A construct at an unchanged structure returns a fresh grid while
        # the context keeps the previous object (no rebind), so a state re-solved there fails the
        # grid's half and the export takes the payload walk instead of the installed cover walk,
        # whose fusion rounds differently: the heating then depends on the solve's history at one
        # (state, root) (the tangent walk's re-solve of the startup state moves `heat_dissipation`).
        # `declared`: `FOBackend.heating()` declares it, by the head's own invariant (it raises
        # unless `lin` is the last construct-and-install), so the export is the installed walk at
        # every (state, root). Arithmetic-changing on the default path (the plain forward's
        # re-solved startup state took the payload walk), so a DECLARED variant, off by default.
        "values": ("identity", "declared"),
        "default": "identity",
        # the value every run had before this key existed, so a reading banked without the key reads
        # as this setting rather than as a moved configuration
        "before": "identity",
        "env": "JAXMALI_FO_HEATING_VERDICT",
        "gated_by": (
            "tests/petsc/test_fo_heating.py",
            "test_the_HEATING_EXPORT_at_a_RE_SOLVED_state_is_the_first_solves_under_the_DECLARED_verdict",
        ),
    },
    "fo_derivative_preconditioner": {
        # Which preconditioner the derivative path's linear solves use (the adjoint's FGMRES on
        # `ksp_adj`: the tangent's, the adjoint's and the HVP's, most of a trust-region run's Krylov
        # count). `own`, the default: a second two-level PCMG set up once per linearization on the
        # same J, prolongation, coarse operator and rigid family, with the recipe's options plus
        # `solve.DERIVATIVE_MG_OPTIONS` (its GAMG prolongator rebuilt per linearization, where the
        # shared PC's is the context's first Newton iterate's, `gamg.c:1970`, and its coarse GMRES
        # stopped at the axis's last free point, 3e-2). It prices a derivative FGMRES iteration at
        # 0.69x. `shared`, the replaced spelling, `ksp_adj` holding the SNES KSP's PC object, stays
        # selectable. The forward is untouched under both: the SNES's KSP and PC are the same
        # objects with the same options, and a case's `adj_`-prefixed keys reach `own` alone.
        "values": ("own", "shared"),
        "default": "own",
        "env": "JAXMALI_FO_DERIVATIVE_PC",
        "gated_by": (
            "tests/petsc/test_fo_vcycle_attribution.py",
            "test_the_OWN_derivative_preconditioner_leaves_the_FORWARD_bitwise_and_solves_the_SAME_systems",
        ),
    },
    "fo_kernel_placement": {
        # Where the backend's re-entrant kernels execute. JAX runs a `pure_callback`'s host function
        # under `default_device(<cpu 0>)`, and the SNES loop re-enters JAX from inside that callback
        # with uncommitted arguments, so on a box with an accelerator every FO kernel called through
        # the node would run on the host while the scan around it ran on the device, silently, with
        # the right answer. `ambient` enters the device the backend was built on at every public
        # operator (`head._serialised`); `callback` is what JAX does on its own. On a box with one
        # device the TWO are the same device, so the default is the CPU form there by construction;
        # they differ only where an accelerator exists.
        "values": ("ambient", "callback"),
        "default": "ambient",
        "env": "JAXMALI_FO_KERNEL_PLACEMENT",
        "gated_by": (
            "tests/unit/test_gpu_readiness.py",
            "test_the_FO_backends_kernels_run_where_the_MODEL_runs_not_where_the_CALLBACK_puts_them",
        ),
    },
    "fo_linearization_retention": {
        # How many of the forward's linearizations the FO backend holds. `single`: one θ-keyed
        # linearization on the head and one installed state on every rank
        # (`head.linearization_at`), so a derivative sweep over a trajectory's S states misses at
        # every state but the turnaround and rebuilds the construct, the install, the J fill (or
        # restore), the preconditioner and S: about half of a derivative call. `per_state`: a store
        # per (state key, root digest) on every rank of the installed fields, J as its own Mat and
        # its own derivative KSP/PC (set up once, at the first derivative solve at that state), and
        # on the head the construct with its edge rules per key; a revisit at a control serves the
        # state and recomputes only the QP geometry and S. Bounded by `fo_linearization_store_mb`,
        # oldest out by a count decided on rank 0 and carried to the workers, so every rank holds
        # the same keys (a rank that fills while the others serve is the served-world deadlock
        # class). A per-backend ARGUMENT, never process state: the default that ships it is the
        # composition's (`inversion.study.linearization_retention_for`: Gauss–Newton under the trust
        # region with a held linearization, the only composition that walks a control more than
        # once), so a single-walk operator row builds `single`. Refused with
        # `fo_derivative_preconditioner = shared` (no own PC object to hold per state) and with the
        # `direct` recipe.
        "values": ("single", "per_state"),
        "default": "single",
        "env": "JAXMALI_FO_LINEARIZATION_RETENTION",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_PER_STATE_linearization_is_SERVED_bitwise_and_rebuilds_only_the_geometry_and_S",
        ),
        # a run whose recorded configuration lacks this key ran `single`, the only shape there was
        # (`operator_configuration_ran` reads it)
        "before": "single",
    },
    "fo_output_pushforward": {
        # the tangent pushes `du` through the output map by applying the map (it is linear in `u` on
        # the default path, where `keep` is MALI's boolean mask, so its jvp is itself); `jvp` is the
        # spelling it replaced, `jax.jvp(y_of, (u*,), (du,))`, which computes the primal `y_of(u*)`
        # and discards it (about a tenth of a product). Bitwise on the twin runs and on the composed
        # thermal scan; the traced-`keep` variant takes the jvp under either spelling (there the map
        # is jointly nonlinear). Kept selectable, as a replaced spelling is: the control runs on
        # this tree.
        "values": ("apply", "jvp"),
        "default": "apply",
        "env": "JAXMALI_FO_OUTPUT_PUSHFORWARD",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_the_output_map_is_LINEAR_on_the_default_path_so_its_jvp_IS_itself_and_the_VARIANT_is_not",
        ),
    },
    # What a per-state entry holds: the third ARGUMENT spelling, refining
    # `fo_linearization_retention` (which it is inert without). Each value names a held set over
    # seven components, each sized and timed on one transient at production's rank count: `fields`
    # the installed state (the largest per-rank share), `binding` the rebind's products, `jacobian`
    # J's own Mat, `coarse` its PtAP copy, `pc` the derivative PC with its set-up, `krylov` the
    # KSP's FGMRES workspace, `construct` the head's grid/fields/edge rules on rank 0 (the costliest
    # to rebuild):
    #
    #   all                 every component: the original store, bitwise
    #   no_fields           all but the installed fields (re-installed per serve)
    #   no_fields_construct all but the fields and the head's construct (both rebuilt)
    #   operator            jacobian, coarse, pc, krylov only
    #   jacobian            J only (its PC/KSP rebuilt per serve)
    #   none                nothing held (every serve rebuilds as a miss does)
    #   no_krylov           all but the FGMRES workspace: the entry keeps J, the coarse copy and
    #                       the PC with its set-up; the KSP is made on the held PC at the serve (no
    #                       set-up: PETSc's own matstate test) and destroyed when the entry is left
    #                       (a workspace is one solve's, held idle otherwise)
    #   lean                `no_krylov`'s set, held smaller: on a served worker the node-length
    #                       installed arrays its kernels gather (the six nodal fields and the
    #                       coordinates, full-mesh length on every rank, most of `fields`) are kept
    #                       as the rows at this rank's cover (the nodes of its incident elements and
    #                       its owned nodes) and rebuilt on the serve, NaN outside the cover; the
    #                       constraint weight, which blends every node's row, and rank 0's arrays
    #                       stay whole. A row modifier on `no_krylov`'s set
    #                       (`solve.HELD_COVER_ROWS`), not an eighth component
    #
    # A component not held is rebuilt on the serve exactly as a miss builds it; the serve's
    # collective commands are identical on every rank. An enumerated set, each value a lane in the
    # gated row and the np=2 served-world row. `before`: a run banked before the key existed ran
    # `all`, the only set there was.
    #
    # **The shipped transient store is the composition's, not this table's**:
    # `inversion.study.linearization_store_for` resolves `lean` and the scope `current` for the
    # composition the store ships in (Gauss–Newton under the trust region with a held linearization,
    # on a transient), as `linearization_retention_for` resolves `per_state` there, and the table
    # default stays `all` / `all`: what a caller building a store by hand gets, and every lane's
    # reference.
    "fo_linearization_held": {
        "values": (
            "all",
            "no_fields",
            "no_fields_construct",
            "operator",
            "jacobian",
            "none",
            "no_krylov",
            "lean",
        ),
        "default": "all",
        "env": "JAXMALI_FO_LIN_HELD",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_PER_STATE_linearization_is_SERVED_bitwise_and_rebuilds_only_the_geometry_and_S",
        ),
        "before": "all",
    },
    # ...And which controls' entries the store keeps (the fourth ARGUMENT spelling): `all`, every
    # control up to the bound, oldest out; `control`, the current control and its pending trial only
    # (the two most recently used distinct controls: a derivative call at a control the head holds
    # promotes it, so a rejected trial's entries go before the control's), every other control's
    # entries dropped on every rank at one command (`lin_drop`); `current`, the one control the
    # derivative calls are at: a call at another control drops every other control's entries, so the
    # store holds one walk's T states where `control` holds two walks' (a rejected trial re-fills
    # the control's T states when the products resume: the first-visit price, once). **A control is
    # θ without the MODEL's prognostic leaves** (`head.control_key`): the thickness and the
    # temperature move along one walk and the θ key digests them, so a control keyed on θ would keep
    # two states of a transient, not two controls.
    "fo_linearization_scope": {
        "values": ("all", "control", "current"),
        "default": "all",
        "env": "JAXMALI_FO_LIN_SCOPE",
        "gated_by": (
            "tests/petsc/test_fo_adjoint.py",
            "test_a_PER_STATE_linearization_is_SERVED_bitwise_and_rebuilds_only_the_geometry_and_S",
        ),
        "before": "all",
    },
    # The fixed capacity's vertex set, the fifth ARGUMENT spelling. The padded build
    # (`mesh/fem.build_fem_grid`, `capacity_vertices`) establishes one superset of the dynamic
    # triangles per run so every state has the same shapes; `one_ring` is the file state's dynamic
    # vertices plus their one-ring (`capacity_one_ring`). It is a count of rings, so its allowance
    # is a count of cells: on a fine mesh a land-terminating margin can advance onto two rings of
    # bare land (which restore leaves alone: MALI removes advance on marine cells only) inside one
    # walk, and `build_fem_grid` then refuses, loudly, as designed. `mesh`: every vertex with three
    # valid cells, the superset no evolution can leave, i.e. what MALI solves on (the dynamic set
    # each step, unbounded), priced at the continent as a ~42 % element tax
    # (`test_fem_construction.py`), which is why it is a case's declaration and not the default.
    # Resolved per backend from the case (`solver.factory.capacity_for_case`: the caller, the
    # declared `JAXMALI_FO_CAPACITY`, the case's `namelist.jaxmali`, the table default); read by
    # `fo_static`, so the served workers see it through the grid rank 0 constructs and nothing is
    # broadcast. At `one_ring` the static's capacity array is bitwise the padded build's (the gate
    # row); a superset is inert where it pads (0/1 weights).
    #
    # `state`: no fixed capacity: the static's `capacity_vertices` is None, so each solve's grid is
    # the culled build at its own state (MALI's construction, the bitwise reference instrument). A
    # moved structure rebuilds the context and with it the compiled kernels and the per-state
    # linearization store, so it is a forward spelling, measurably slower than a one-ring padding,
    # and the A/B that prices `mesh`.
    #
    # `restore`: a fixed capacity that is EXACT under the calving-front restore: the vertices with a
    # cell in the restore's initial extent or on bed at or above sea level (`build_fem_grid` drops
    # the invalid rows, as under `mesh`). `restore_calving_front_process` zeroes (~initial ice) &
    # (bed < sea level) after every step, so no solve sees dynamic ice outside it whatever the walk
    # does. About 0.71 of the mesh against `mesh`'s 1.0 (MALI's system ~0.69), held once per run
    # like `one_ring`, so the stores survive. `fo_static` refuses it where the namelist does not
    # restore or the step is not forward Euler (a stage solve between restores is not established).
    "fo_capacity": {
        "values": ("one_ring", "mesh", "state", "restore"),
        "default": "one_ring",
        "env": "JAXMALI_FO_CAPACITY",
        "gated_by": (
            "tests/benchmarks/test_fem_construction.py",
            "test_the_CAPACITY_is_the_CALLERs_ARGUMENT_one_ring_is_BITWISE_and_mesh_holds_every_vertex",
        ),
        # a run whose recorded configuration lacks this key ran `one_ring`, the only shape there was
        "before": "one_ring",
    },
    # Which derivative fills the J store keeps under `hold_across_sweeps`: `directed` (the default):
    # only a forward tangent's fill is retained; `first_visit`: every fill (`adopt`'s,
    # `ensure_derivative_fill`'s and `linear_solve`'s guard), whatever the sweep's direction. A
    # spelling by this module's own division (it chooses which implementation the store runs, an
    # enumerated value set; the settings registry holds values). A process spelling (every rank
    # reads the environment it was launched with: `solve.jacobian_retain`), so it enters
    # `operator_configuration` through `active_spellings` and a record without the key ran
    # `directed` (`before`).
    "fo_jacobian_retain": {
        "values": ("directed", "first_visit"),
        "default": "directed",
        "env": "JAXMALI_FO_JAC_RETAIN",
        "gated_by": (
            "tests/petsc/test_fo_thermal_forward_mode.py",
            "test_a_GRADIENT_ONLY_composition_RETAINS_NOTHING_and_the_store_reads_ZERO",
        ),
        "before": "directed",
    },
    # What the forward SNES's outer Krylov method is after a warm solve FAILS, a declared variant.
    # The forward KSP is plain GMRES on a PCMG with GMRES smoothers and a GMRES coarse solve, a
    # nonlinear preconditioner, and "GMRES requires that the preconditioner used is a linear
    # operator" (`fgmres.c:511`; a Krylov smoother needs FGMRES outside, `mg.c:1972`): it can report
    # convergence on ascent directions. `gmres` (the default): the cold fallback straight away,
    # under GMRES. `fgmres`: the failed warm solve is solved again on the same context, seed and PC
    # with the outer KSP set to FGMRES, and only if that fails does the cold fallback run, also
    # under FGMRES. A warm solve that converges is untouched either way, so every walk with no
    # failed warm solve is bitwise the same. The default stays `gmres` by the forward-default rule:
    # at a failed warm solve with no free FE component in MALI's configuration, Albany's root is
    # reached by both (to ~1e-12), so no MALI fixture goes red on the default. A process spelling,
    # read on rank 0 alone: the KSP type travels with the `solve` command, so every rank of a served
    # world switches together. A record without the key ran `gmres`.
    "fo_failed_solve_krylov": {
        "values": ("gmres", "fgmres"),
        "default": "gmres",
        "env": "JAXMALI_FO_FAILED_SOLVE_KRYLOV",
        "gated_by": (
            "tests/petsc/test_fo_solve_krylov_retry.py",
            "test_a_FAILED_warm_solve_is_RETRIED_under_FGMRES_on_its_own_context_and_GMRES_is_restored",
        ),
        "before": "gmres",
    },
    # When the forward's coarse GAMG builds its prolongator. `options` (the default) leaves it to
    # PETSc's options: with `mg_coarse_pc_gamg_reuse_interpolation` on (PETSc's default) the first
    # set-up builds it and every later set-up does only the Galerkin products (`gamg.c:559-620`);
    # with it off every set-up is a full one. `per_solve`: the SNES's coarse PC is reset at the
    # start of each velocity solve (``PCReset``, ``precon.c``), so the solve's first set-up builds
    # the prolongator at its own state, and the later ones reuse it within that solve. It acts only
    # with reuse on. A process spelling, read on rank 0: it travels with the `solve` command
    # (`FOSolveContext.solve`), so every rank resets together. The derivative path's own PC (`adj_`,
    # reuse off) is not touched. A record without the key ran `options`.
    "fo_coarse_prolongator": {
        "values": ("options", "per_solve"),
        "default": "options",
        "env": "JAXMALI_FO_COARSE_PROLONGATOR",
        "gated_by": (
            "tests/petsc/test_fo_coarse_prolongator_solve.py",
            "test_PER_SOLVE_builds_the_coarse_prolongator_ONCE_A_SOLVE_and_reaches_the_root",
        ),
        "before": "options",
    },
    # The forward SOLVE's preconditioner. `krylov` (the default, the recipe in `solve.py`) has a
    # Krylov method inside it at both levels: GMRES(4) on the column blocks at the fine level, and
    # GMRES <= 50 at 1e-5 on GAMG at the 2D coarse. So it is not a linear map, and GMRES over it can
    # report convergence on directions it has not solved. `linear`: Chebyshev(4) on the same column
    # blocks, and one GAMG cycle in MueLu's form (SOR(4) Richardson on its levels and at its
    # coarsest, <= 2,000 rows), so the PC has no Krylov method inside it. MALI's is Belos GMRES over
    # MueLu, a fixed linear map (`albany_input.yaml:78-229`). Under it our Newton solve at a state
    # where `krylov` fails reaches MALI's root to ~3e-12. It is a declared variant: the default
    # solver path stays `krylov`, and `linear` reduces to it where it is not selected, the backend's
    # options being the caller's unchanged (`solve.forward_petsc_options`). A process spelling
    # resolved once on rank 0 in `FOBackend.__init__`: the nine options ride the backend's
    # `petsc_options` to every rank in the build, as a case's `petsc.jaxmali` does. It never reaches
    # the derivative path, whose own PCMG is under the `adj_` prefix, and it raises under
    # `fo_derivative_preconditioner = shared`. A record without the key ran `krylov`.
    "fo_forward_preconditioner": {
        "values": ("krylov", "linear"),
        "default": "krylov",
        "env": "JAXMALI_FO_FORWARD_PRECONDITIONER",
        "gated_by": (
            "tests/unit/test_forward_preconditioner.py",
            "test_linear_appends_its_nine_options_and_krylov_keeps_the_callers",
        ),
        "before": "krylov",
    },
    # How Albany's TWO-branch Paterson–Budd rate factor is spelled under a traced `where`
    # (`rheology.paterson_budd_flow_rate_albany`; Albany's is a ternary,
    # `ViscosityFO_Def.hpp:178-181`). `shared`, the default, evaluates both branches at the
    # pressure-corrected temperature: its value is the ternary's at every T, and the unselected warm
    # branch's derivative is inf × 0 = NaN at T = 0 K (a prism whose admitted cells are all at the
    # ice-free 0 K). `own_domain`, the declared variant, reads the switch temperature in the warm
    # branch below the switch: the value is the default's at every T and its first and second
    # derivatives are the default's bitwise wherever those are finite, and finite at 0 K. `before`
    # is `shared`: every banked bar ran it, apart from records made while `own_domain` was briefly
    # the default, whose sections say so. A process spelling read on rank 0 alone (`FOBackend`): the
    # value rides the static's params into every `FOGrid`, which the served workers receive in the
    # payload.
    "fo_flow_rate_branches": {
        "values": ("shared", "own_domain"),
        "default": "shared",
        "env": "JAXMALI_FO_FLOW_RATE_BRANCHES",
        "gated_by": (
            "tests/unit/test_rheology_laws.py",
            "test_the_albany_flow_rate_is_differentiable_at_zero_kelvin_and_bitwise_above_it",
        ),
        "before": "shared",
    },
    # What a failed-verdict heating u-pullback sends the served workers. A per-state serve clears
    # the install's identity (`serve_lin_installed`), so at every served state of a transient
    # Gauss–Newton product's adjoint half the driving rank's verdict fails and
    # `dissipation_u_pullback` broadcasts the whole grid and fields: `whole`, about 0.4 GB a worker
    # on a 4 km mesh, a surge that can kill a high-rank run in its first product. Of all of it a
    # worker's kernel reads the Dirichlet values (`grid` is read on the driving rank alone), so
    # `dirichlet` sends those alone and the worker passes its own grid: the same bytes into the same
    # kernel, motion. A process spelling read on the driving rank, its choice riding the command's
    # meta. A record without the key ran `whole`.
    "fo_heating_u_payload": {
        "values": ("whole", "dirichlet"),
        "default": "whole",
        "env": "JAXMALI_FO_HEATING_U_PAYLOAD",
        "gated_by": (
            "tests/petsc/test_fo_served.py",
            "test_the_HEATING_u_PULLBACK_at_a_SERVED_state_ships_the_DIRICHLET_values_alone_BITWISE_np2",
        ),
        "before": "whole",
    },
    # Which Dirichlet values a served worker's heating u-pullback reads on the held branch.
    # `dissipation_u_pullback` takes them from the fields it is handed, and a worker at the
    # installed state is handed `dissipation_fields()`, which carries none (`set_fields` installs
    # them apart, as `dv`): `apply_dirichlet` then prescribes zero velocity at every Dirichlet
    # node of the worker's elements (`dropped`), where the driving rank, the replicated shape, the
    # payload branch and the forward's installed walk all read the case's values. `installed` hands
    # the worker its installed `dv`. A behaviour change of the served adjoint on a case with
    # non-zero Dirichlet velocities (an inflow edge), bitwise wherever they are all zero; the
    # forward is untouched. A process spelling read on the driving rank, its choice riding the
    # command's meta. A record without the key ran `dropped`.
    "fo_heating_u_dirichlet": {
        "values": ("installed", "dropped"),
        "default": "installed",
        "env": "JAXMALI_FO_HEATING_U_DIRICHLET",
        "gated_by": (
            "tests/petsc/test_fo_served.py",
            "test_the_SERVED_thermal_adjoint_on_NON_ZERO_Dirichlet_values_is_the_REPLICATED_one_np2",
        ),
        "before": "dropped",
    },
    # What a failed-verdict forward heating export sends the served workers. The verdict is array
    # memory against the context's grid object, and a state whose structure keys match the binding
    # is not rebound (`head.construct`), so after a per-state serve (the trial walk's first state)
    # or a construction (a walk's second state) the context holds another state's grid and
    # `dissipation_elements` broadcasts the whole grid and fields: `whole`, about 0.55 GB a worker
    # on a 4 km mesh with its walk, a surge that can kill a high-rank run at its trial walk. Of them
    # a worker's walk reads the per-state arrays and the fields at its own elements' nodes, so
    # `cover` sends those as each worker's cover rows and incident elements and the worker walks its
    # local grid at them: the same values into the same walk. A process spelling read on the driving
    # rank, its choice riding the command's meta. A record without the key ran `whole`.
    "fo_heating_payload": {
        "values": ("whole", "cover"),
        "default": "whole",
        "env": "JAXMALI_FO_HEATING_PAYLOAD",
        "gated_by": (
            "tests/petsc/test_fo_served.py",
            "test_the_FORWARD_HEATING_export_at_an_UNREBOUND_state_ships_COVER_rows_BITWISE_np2",
        ),
        "before": "whole",
    },
}


#: The derivative OPERATORS: `FOBackend`'s five methods (`solver/fo/head.py`), keyed by
#: name, each with the rows that hold it (``gated_by``), the rows that price it (``ratchet``), and
#: the operators built on it (``consumers``). The tangent is the HVP's first stage and the fused
#: backward step's ``du``, so a change to an operator owes its consumers' rows too.
FO_OPERATORS: dict = {
    "solve": {
        "consumers": ("adjoint", "tangent", "hvp", "adjoint_jvp"),
        "gated_by": (
            (
                "tests/benchmarks/test_fo_solve.py",
                "test_fo_solve_matches_albany",
            ),
            (
                "tests/benchmarks/test_fo_solve.py",
                "test_the_reported_fnorm_is_snes_own_and_not_a_re_evaluation",
            ),
            (
                "tests/petsc/test_fo_transient.py",
                "test_fo_runs_the_composed_model_across_a_mask_flip",
            ),
            (
                "tests/benchmarks/test_adaptive_dt.py",
                "test_full_series_staged_for_large_instance",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_"
                "BITWISE",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_"
                "BITWISE",
            ),
        ),
        "ratchet": (),
    },
    "adjoint": {
        "consumers": ("hvp", "adjoint_jvp"),
        "gated_by": (
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_jacobian_symmetry_backs_the_transpose",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_adjoint_transpose_solve_is_converged",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_fo_adjoint_matches_fd_per_cell",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_adjoint_matches_the_banked_reference",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_adjoint_is_order_independent",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_a_LOOSER_adjoint_tolerance_is_a_DIFFERENT_operator_PRICED_and_BOUNDED_by_"
                "the_tight_one",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_"
                "BITWISE",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_a_GRADIENT_ONLY_composition_RETAINS_NOTHING_and_the_store_reads_ZERO",
            ),
        ),
        "ratchet": (
            (
                "tests/petsc/test_fo_perf_ratchet.py",
                "test_the_adjoint_ratchet_a1_a2_a3",
            ),
        ),
    },
    "tangent": {
        "consumers": ("hvp", "adjoint_jvp"),
        "gated_by": (
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_tangent_linear_matches_fd_and_the_adjoint",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_retained_state_tangent_IS_the_closure_jvp_and_a_severed_pushforward_is_"
                "visible",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_output_map_is_LINEAR_on_the_default_path_so_its_jvp_IS_itself_and_the_"
                "VARIANT_is_not",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_tangent_and_hvp_kernels_partition_and_the_reduction_is_ADD",
            ),
            (
                "tests/petsc/test_fo_forward_mode.py",
                "test_the_composed_tangent_and_hvp_ARE_the_backends_operators_and_cost_no_extra_"
                "forward",
            ),
            (
                "tests/petsc/test_fo_forward_mode.py",
                "test_jvp_and_jvp_of_grad_RUN_through_the_composed_transient_and_match_central_FD",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_thermal_TANGENT_is_the_exact_transpose_of_the_thermal_pullback",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_thermal_tangent_and_second_order_REASSEMBLE_across_a_np2_partition",
            ),
            (
                "tests/unit/test_forward_mode_node.py",
                "test_the_primitive_node_carries_every_mode_through_a_checkpointed_scan_at_round_"
                "off",
            ),
        ),
        "ratchet": (
            (
                "tests/petsc/test_fo_perf_ratchet.py",
                "test_the_tangent_and_hvp_ratchet_t1_t2_t3_h1_h2_h3",
            ),
        ),
    },
    "hvp": {
        "consumers": (),
        "gated_by": (
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_hvp_matches_fd_of_gradient_and_is_indefinite_at_the_grounding_line",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_hvp_stages_over_the_recomputed_state_ARE_the_closures_jvp_of_vjp",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_hvp_REUSES_the_tangent_it_was_just_handed_and_recomputes_on_a_new_"
                "direction",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_tangent_and_hvp_kernels_partition_and_the_reduction_is_ADD",
            ),
            (
                "tests/petsc/test_fo_forward_mode.py",
                "test_the_composed_tangent_and_hvp_ARE_the_backends_operators_and_cost_no_extra_"
                "forward",
            ),
            (
                "tests/petsc/test_fo_forward_mode.py",
                "test_jvp_and_jvp_of_grad_RUN_through_the_composed_transient_and_match_central_FD",
            ),
            (
                "tests/petsc/test_fo_forward_mode.py",
                "test_EVERY_HVP_SPELLING_gives_the_SAME_Hv_through_the_composed_transient",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_composed_thermal_HVP_IS_FOBackend_hvp_at_a_fixed_cotangent",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal",
            ),
            (
                "tests/unit/test_forward_mode_node.py",
                "test_the_primitive_node_carries_every_mode_through_a_checkpointed_scan_at_round_"
                "off",
            ),
        ),
        "ratchet": (
            (
                "tests/petsc/test_fo_perf_ratchet.py",
                "test_the_tangent_and_hvp_ratchet_t1_t2_t3_h1_h2_h3",
            ),
        ),
    },
    "adjoint_jvp": {
        "consumers": (),
        "gated_by": (
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_composed_backward_step_is_ONE_callback_TWO_transposes_and_NO_tangent_"
                "solve",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_the_FUSED_backward_step_IS_the_separate_one_through_the_composed_scan",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_a_HELD_linearization_of_the_gradient_REACHES_the_split_backward_step_by_"
                "PARTIAL_EVALUATION",
            ),
            (
                "tests/petsc/test_fo_thermal_forward_mode.py",
                "test_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan",
            ),
            (
                "tests/petsc/test_fo_adjoint.py",
                "test_the_backend_SERIALISES_concurrent_host_callbacks_and_the_lock_is_what_does_"
                "it",
            ),
            (
                "tests/unit/test_forward_mode_node.py",
                "test_the_fused_backward_steps_JAX_couplings_are_DECLARED_and_present",
            ),
            (
                "tests/unit/test_forward_mode_node.py",
                "test_the_primitive_node_carries_every_mode_through_a_checkpointed_scan_at_round_"
                "off",
            ),
        ),
        "ratchet": (
            (
                "tests/petsc/test_fo_perf_ratchet.py",
                "test_the_adjoint_ratchet_a1_a2_a3",
            ),
            (
                "tests/petsc/test_fo_perf_ratchet.py",
                "test_the_tangent_and_hvp_ratchet_t1_t2_t3_h1_h2_h3",
            ),
        ),
    },
}


_HIST_08 = "landice/ismip6_run/ismip6_ais_proj2300, hist, 8 km (the production case)"


_MISMIP = "landice/mismipplus, spin-up at 2 or 8 km and fixtures authored from it"


_ALBANY = (
    "MALI's circular-shelf smoke test, landice/mismipplus 8 km and landice/humboldt 3 km, "
    "each with Albany's Debug Output"
)


#: The production gates: each test module that holds the production configuration's
#: forward or gradient against MALI's own output, with the MALI test case its fixtures come from.
PRODUCTION_GATES: dict = {
    "tests/benchmarks/test_adaptive_dt.py": f"{_HIST_08}; {_MISMIP}",
    "tests/benchmarks/test_transient_adjoint_hist08.py": _HIST_08,
    "tests/benchmarks/test_mali_fields_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_analysis_members_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_forcing_streams_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_budget_closure_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_vs_mali.py": f"landice/dome/2000m; {_MISMIP}",
    "tests/benchmarks/test_basal_friction_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_damage_vs_mali.py": _HIST_08,
    "tests/benchmarks/test_fo_solve.py": _ALBANY,
    "tests/benchmarks/test_fo_assembly.py": _ALBANY,
    "tests/benchmarks/test_assembly_truth.py": _ALBANY,
    "tests/benchmarks/test_fem_construction.py": _ALBANY,
    "tests/benchmarks/test_temperature_evolution.py": (
        "landice/dome/variable_resolution; landice/humboldt 3 km; landice/eismint2; "
        f"landice/enthalpy_benchmark; {_MISMIP}"
    ),
    "tests/benchmarks/test_sia_solver.py": "landice/eismint2",
}
