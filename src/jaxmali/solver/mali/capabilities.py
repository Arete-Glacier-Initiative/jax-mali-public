"""The MALI/Albany solver's capability declaration, as typed data.

What the Albany-native adjoint differentiates, in what units and under what constraints, and the
measured ceilings it refuses. No backend in this tree runs that solver: the table is MALI's side of
the comparison, which the conformance, front-variant and declared-variant gates read beside the FO
backend's.
"""

from jaxmali.solver.capabilities import FieldSpec, ParamSpec, Refusal, SolverCapabilities

MALI_CAPABILITIES = SolverCapabilities(
    differentiable={
        "muFriction": ParamSpec(
            space="cell",
            units="per friction unit (J in m yr^-1)",
        ),
        "thickness": ParamSpec(
            space="cell",
            units="per m (J in m yr^-1)",
            constraints="marine-extension routing applies at margin sources",
        ),
        "bedTopography": ParamSpec(
            space="cell",
            units="per m (J in m yr^-1)",
            constraints=(
                "joint-with:thickness — alone it is a DIFFERENT DERIVATIVE, not "
                "merely a different number: MovingTop is constructed only when "
                "ice_thickness is a parameter (LandIce_StokesFO.cpp:224, "
                "StokesFO.hpp:128-166), so bed-alone carries no geometry path — "
                "measured 464 non-zeros vs 1421 with thickness present "
                "(the bed-alone probe). "
                "UNVALIDATED at MovingTop-inconsistent marine-extension targets: "
                "marshal.movingtop_consistent_bed substitutes the SOURCE cell's "
                "bed there, so Albany differentiates against a fabricated "
                "bathymetry — 15 of 36 targets on humboldt 3 km, 0 on every "
                "other staged fixture. Measured 0.676 of our adjoint (0.310 with "
                "the shim off); routing and disjoint-half summing are both "
                "REFUTED. MUST NOT share an "
                "adjoint call with another parameter — it corrupts THEM, not "
                "only itself"
            ),
        ),
        "stiffnessFactor": ParamSpec(
            space="cell",
            units="per unit stiffness (J in m yr^-1)",
            constraints=(
                "log-registered (stiffening_factor_log); registration REQUIRED "
                "for adjoints at non-unit stiffness (the inert-field artifact)"
            ),
        ),
    },
    refused={
        "forward_mode": Refusal(
            cause=(
                "reverse-only: the seam is a custom_vjp with no jvp rule, and "
                "Albany's DistParamDeriv path exports dgdp rather than a "
                "directional derivative — a tangent-linear or HVP through this "
                "backend is FORK work (Piro/Sacado), not a deck option"
            ),
            receipt="the cause's reading of Albany's DistParamDeriv path",
        ),
        "smooth_grounded_fraction": Refusal(
            cause=(
                "the GLP flotation test is evaluated INSIDE Albany's own evaluator "
                "(LandIce_BasalFrictionCoefficient_Def.hpp:713-728, degree-8 basal "
                "cubature) as a hard per-QP boolean, and no deck option selects a "
                "fraction instead — the field never crosses the seam, so there is "
                "nothing to trace and nothing to substitute. Contrast the SMOOTH "
                "MELT GATING variant, which needs no refusal from anyone: it is "
                "evaluated in JAX on the shared prognostic path and reaches this "
                "backend as a source-term VALUE. The discriminator is whether the "
                "variant's code is reached THROUGH the seam (two mechanisms: "
                "config carries the choice, this table carries the inability)"
            ),
            receipt=(
                "extent.albany_grounded is a MIRROR "
                "of Albany's test consumed at exactly one site "
                "(solver/fo/assembly.py:932), never an input to Albany"
            ),
        ),
        "smooth_marine_extension_source": Refusal(
            cause=(
                "the marine-extension SOURCE is selected by an argmin INSIDE the "
                "Albany interface (Interface_velocity_solver.cpp:1189-1234), which "
                "then CONSTRUCTS the extended cells' geometry from the single "
                "selected neighbour before the mesh is built. A softmin has "
                "nothing to be on that side: the interface carries one integer "
                "source per extended cell, not a weight vector, and no deck "
                "option reaches the selection. Same mechanism class as "
                "smooth_dynamic_extent (the quantity crossing the seam is mesh "
                "construction input, not a coefficient)."
            ),
            receipt=(
                "the FO-side softmin "
                "(extent.marine_extension_softmin_fields, "
                "marine_extension_smoothing) is the acceptance path"
            ),
        ),
        "smooth_lateral_front_membership": Refusal(
            cause=(
                "the lateral (calving-front) SIDESET is built inside the Albany "
                "interface from the same active-cell mesh construction "
                "(Interface_velocity_solver.cpp:492-530,577-587: boundary edges "
                "whose adjacent cell is neither dynamic nor level-0 "
                "Dirichlet-masked), and it crosses the seam as a SIDESET — a list "
                "of (element, side) pairs on the generated Exodus mesh. A "
                "FRACTIONAL membership has nothing to be on that side: a sideset "
                "entry exists or it does not, and no deck option carries a weight "
                "per side. Same mechanism as smooth_dynamic_extent — the quantity "
                "crossing the seam is mesh construction input, not a coefficient "
                "— and it is a SEPARATE refusal because it now has a separate "
                "selector (`lateral_front_smoothing`, split so that "
                "populating the lateral superset cannot switch a boundary "
                "condition on by itself)"
            ),
            receipt=(
                "mesh/fem.py's margin_edge is a MIRROR of the interface rule, "
                "asserted set-for-set against icesheet.exo's own sidesets on "
                "every staged bundle (test_fem_construction.py `margin_equal`); "
                "the FO-side smooth weight (extent.lateral_margin_fraction) is "
                "the acceptance path"
            ),
        ),
        # The two front variants. MALI's velocity solve is built from the cell mask MALI's own
        # Fortran rule writes (`mpas_li_mask.F:397-418`, `:529-548`; the marshal hands Albany that
        # rule's mask), so neither the fed-tip reference nor a free component left out of the solve
        # exists on that side; `solver.factory.solver_from_case` raises these by name.
        "front_fed_tip_ceiling": Refusal(
            cause=(
                "the fed-tip rule (fed_tip_rule = ceiling) changes WHICH cells are dynamic; "
                "MALI's demotion stage is Fortran (mpas_li_mask.F:397-418, the 1e36 sentinel at "
                ":401) and no deck option reaches its reference"
            ),
            receipt="mpas_li_mask.F:397-418 (the cause's reading)",
        ),
        "front_free_component_out_of_solve": Refusal(
            cause=(
                "the free-component rule (free_component_rule = out_of_solve) removes a free FE "
                "component from Albany's mesh; the interface builds that mesh from every vertex "
                "with a dynamic cell (Interface_velocity_solver.cpp:390, :439) and no deck option "
                "excludes one"
            ),
            receipt="Interface_velocity_solver.cpp:390, :439 (the cause's reading)",
        ),
        # MALI's post-solve velocity cap, the default. Albany's interface library exports the FO
        # solve and no `limit_fast_ice`
        # (`nm -D libmali_velocity_interface.so`, 0 matches): the cap is `li_velocity_solve`'s
        # Fortran step (`mpas_li_velocity.F:648`, `:1027-1144`), which a backend over that library
        # never runs, so its velocity is the uncapped solve's. Raised by name in
        # `solver.factory.solver_from_case` (the SIA arm).
        "velocity_cap_limit_fast_ice": Refusal(
            cause=(
                "MALI's post-solve velocity cap (velocity_cap_rule = limit_fast_ice) is "
                "li_velocity_solve's Fortran step (mpas_li_velocity.F:648); a backend over "
                "Albany's interface (velocity_solver_solve_fo_) returns the uncapped solve, so it "
                "runs only on a case declaring velocity_cap_rule = none"
            ),
            receipt="mpas_li_velocity.F:648, :1027-1144; `nm -D libmali_velocity_interface.so`",
            options=("config_unrealistic_velocity",),
        ),
        "smooth_dynamic_extent": Refusal(
            cause=(
                "the dynamic-extent threshold (config_dynamic_thickness) selects "
                "Albany's ACTIVE CELL SET, and that set crosses the seam as an "
                "INT32 MEMBERSHIP ARRAY which the interface uses to CONSTRUCT the "
                "FEM mesh (the interface takes cell_mask/vertex_mask as integer "
                "arrays; mesh_gen keys on them). A fraction has nothing to "
                "be: there is no weight the interface can carry, because the "
                "quantity it carries is a mesh, not a coefficient. Contrast "
                "smooth_grounded_fraction, refused for the OPPOSITE reason — that "
                "field never crosses the seam at all. Both are inabilities; the "
                "mechanisms differ and the distinction is what tells you whether a "
                "deck option could ever help (here it could not: no deck sees the "
                "mask). The post-solve non-dynamic edge zeroing "
                "(mpas_li_velocity.F:662,674) is downstream of a "
                "solve that already used the hard cull, so weighting it would "
                "scale MALI's velocity rather than define a different model"
            ),
            receipt=(
                "Albany's adjoint underpredicts a coherent 11-cell crossing by 1.65x "
                "(ratio 0.6065, MALI_BANK in tests/petsc/fo_mask_staircase_rigs.py); "
                "the FO-side row, tests/petsc/test_fo_mask_staircase.py, is the "
                "acceptance gate, as for smooth_grounded_fraction"
            ),
        ),
        "temperature": Refusal(
            cause=(
                "element-rank field (temperatureDataOnPrisms); distributed "
                "parameters gather nodally — Albany's ModelEvaluator refuses the name"
            ),
            receipt="a probe; the _ADJOINT_DECKS record",
        ),
        # The seeded node's second output. Declared here because
        # `capabilities.seed_output_cotangent` defaults to False, and a False that carries no
        # refusal is an unstated difference.
        "seed_output_cotangent": Refusal(
            cause=(
                "`MALIBackend.adjoint` takes no `seed_cotangent`: the Albany "
                "adjoint is seeded on the EDGE field alone, so the seeded node's "
                "second output — the converged native iterate the next step warm "
                "starts from — has its cotangent DROPPED by "
                "`solver/diagnostic.py`. That is exact while the channel's only "
                "consumer is the next step's own zero-VJP seed input, which is "
                "true of a forward trajectory and FALSE of a velocity inversion: "
                "eq. 6's misfit is per component on surface (u, v) AT CELLS, "
                "which IS this channel. So a joint (u, v) inversion is not "
                "available on this backend, and the FO backend is where it runs "
                "(`FO_CAPABILITIES.seed_output_cotangent = True`)"
            ),
            receipt=(
                "solver/diagnostic.py::DiagnosticSolver._build_node's SEEDED "
                "variant; the same callback-boundary "
                "mechanism as `thermal_output_cotangents` below"
            ),
        ),
        "thermal_output_cotangents": Refusal(
            cause=(
                "THE RETURN EDGE OF THE THERMOMECHANICAL LOOP, severed — declared "
                "because it was an UNSTATED DIFFERENCE rather than a "
                "typed one. `solve_thermal`'s detached adjoint "
                "(params['thermal_detached_vjp_ok'] = True) pulls the `u_edge` "
                "cotangent back through the Albany adjoint at the (H, T) "
                "linearization point and DROPS the output cotangents of "
                "`u_layer`, `heat_dissipation` and `basal_friction_flux` — the "
                "u -> T edges through the seam exports, which have no adjoint "
                "response. Combined with the `temperature` refusal above, BOTH "
                "edges of the coupled loop are cut on this backend: T cannot be "
                "registered (forward edge) and the heating cotangents are dropped "
                "(return edge). The FO backend severs NEITHER — its heating is "
                "ordinary traced JAX over the same u* the momentum residual "
                "converged, so jax.vjp carries the edge for free; see "
                "solver/fo/head.py's `aux_outputs`, which is why these three "
                "names are declared as outputs on BOTH backends and refused only "
                "here. Not a deck option: the drop is a property of the callback "
                "boundary"
            ),
            receipt=(
                "solver/mali/head.py:solve_thermal's docstring records the "
                "mechanism; the COST is measured by "
                "the coupled thermal gradient gate's N in {1,5,10} gap "
                "(2e-7 at N=1 growing to 4.3e-2 at N=10 — the growth WITH WINDOW "
                "LENGTH is the structure an instrument must assert gone). FO's "
                "own return edge is gated against MALI's banked arrays at "
                "7.610209e-09 (dissipation) and 2.837904e-08 "
                "(basalFrictionFlux, support 218/218)"
            ),
        ),
        "surfaceHeight": Refusal(
            cause=(
                "derived by 'Update Z Coordinate Moving Top' from thickness; "
                "registering it asserts s independent of H and the PHX DAG "
                "refuses two evaluators for one field"
            ),
            receipt="_ADJOINT_DECKS record",
        ),
        "glenExponent": Refusal(
            cause=(
                "not in the LandIce scalar-parameter registry; a construction-time "
                "double in every consumer — Sacado ParamLib refuses the name "
                "(du/dn stays available by central FD at 2 solves/derivative)"
            ),
            receipt="a probe; the _ADJOINT_DECKS record",
        ),
    },
    output=FieldSpec(
        # The adapter already returns m/yr on the file's edge dimension; MALI's
        # own internal m/s appears only inside `solve_thermal`'s friction chain,
        # which is why the `basal_friction_flux` aux row carries SECONDS_PER_YEAR
        # and this one carries nothing.
        units="m yr^-1 [no conversion]",
        space="edge-normal",
        vertical="depth-averaged (sigma-weighted layer means)",
        # Warm repeat at an identical state re-enters NOX already converged;
        # declared at the measured warm-path class, verified by the
        # conformance determinism row.
        determinism_atol=1e-10,
    ),
    adjoint_style="native",
    # Reverse only, and the refusal below is the reason rather than an omission.
    derivative_modes=("reverse",),
    # `solve_thermal`'s same-step heating exports: the coupled-thermal forward returns these
    # alongside u_edge. They are declared so the two backends' second output is comparable name for
    # name; what differs is the adjoint, and that difference is the `thermal_output_cotangents`
    # refusal above rather than a silence.
    aux_outputs={
        "u_layer": FieldSpec(
            units="m yr^-1 [no conversion]",
            space="layer-edge (n_layers, n_edges)",
            vertical="per layer",
            determinism_atol=1e-10,
            conversion=(),
        ),
        "heat_dissipation": FieldSpec(
            units="deg s^-1",
            space="cell-layer (n_layers, n_cells)",
            vertical="layer",
            determinism_atol=1e-10,
            # MALI's own Wachspress map then /(rho_i * cp_ice)
            # (mpas_li_velocity_external.F:622-623).
            conversion=("CP_ICE",),
        ),
        "basal_friction_flux": FieldSpec(
            units="W m^-2",
            space="cell",
            vertical="basal",
            determinism_atol=1e-10,
            # betaSolve * basalSpeed^2 * scyr with the bed speed in m/s
            # (li_basal_friction). betaSolve is Pa-based on this side, which is
            # exactly the difference the FO export has to carry a 1000 for.
            conversion=("SECONDS_PER_YEAR",),
        ),
    },
)
