"""The coverage contract: every MALI option a case sets is supported, constrained, or ignored.

Every option present in ``namelist.landice`` must be ``SUPPORTED`` (parsed into ``Config``),
value-``CONSTRAINED`` (present, but only with values the model has been gated on), or explicitly
``IGNORED`` with a reason; anything else raises, and there is no silent fourth category.
``check_coverage`` refuses an option outside the contract, and ``core.config.config_from_namelist``
runs it on every namelist it reads; ``option_census`` classifies a case's own namelist against the
tables, with the counts, for ``validation.conformance``.
"""

import re
from typing import cast

SUPPORTED = {
    # The run length: `Config.run_years` is the difference, and the model's schedule reads it, so a
    # run's length is its case's and never a flag beside it.
    "config_start_time",
    "config_stop_time",
    # LIVE (it was ignored as run control): the forcing-stream rule reads it. A restart's
    # `initial_only` forcing comes from the restart file (MALI reads no other stream at a restart's
    # init), so `forcing.streams` takes a single-record stream's record as the restart carries it
    # and refuses a multi-record one, whose record the restart file holds and the stream does not
    # say
    "config_do_restart",
    # LIVE: the FO backend reads it (`FOStatic.nonconvergence_error`) and under `.false.` steps on
    # past a failed solve with its guess, as MALI does; a derivative walk still passes the IFT guard
    # (`inversion.study.model_options`)
    "config_nonconvergence_error",
    # MALI's post-SOLVE velocity cap: `velocity_cap_rule = limit_fast_ice`, the default, reads it
    # into `Config.unrealistic_velocity`
    "config_unrealistic_velocity",
    "config_ice_density",
    "config_ocean_density",
    "config_dynamic_thickness",
    # MALI's limit on the effective pressure it hands Albany: it acts on what the FO path installs
    # only below 1 Pa, which `config._guard_effective_pressure_max` refuses
    "config_effective_pressure_max",
    "config_default_flowParamA",
    "config_flowLawExponent",
    "config_thermal_thickness",
    # LIVE: compose_from_config passes it to temperature_process's calculate_bmb (it was ignored as
    # "MALI-side thermal model", stale the moment the composer read it).
    "config_thermal_calculate_bmb",
    # LIVE: temperature_process_from_config consumes them (the boundary fields' provenance is
    # configuration): 'file' requires the supplied field, 'constant' builds it from the value,
    # 'lapse' is refused by name.
    "config_surface_air_temperature_source",
    "config_surface_air_temperature_value",
    "config_basal_heat_flux_source",
    "config_basal_heat_flux_value",
    "config_use_glp",
    # restore_calving_front drives `parameterizations/front.py`; the prevent_retreat variant is
    # parsed so composition sites can refuse .true. (retreat restoration creates mass:
    # unimplemented, never approximated).
    "config_restore_calving_front",
    "config_restore_calving_front_prevent_retreat",
    # positive SMB application is masked in MALI (mpas_li_advection.F:969-981): unconditionally over
    # ice-free ocean, and over bare land iff this option; continuity_process reproduces it.
    "config_zero_sfcMassBalApplied_over_bare_land",
    # the lapse-rate corrections to the SMB and the air temperature (`li_apply_atm_lapse_rate`, MALI
    # 175ca1c47 mpas_li_advection.F:1119-1178), `parameterizations.surface`; the rates and the
    # reference surface are read by the forcing-stream rule
    "config_apply_smb_sat_lapse_rate",
    # the FCT's third-order blend (`li_tracer_advection_fct_init`,
    # `mpas_li_advection_fct.F:576-588`)
    "config_advection_coef_3rd_order",
    # iceberg / small-island removal drive
    # parameterizations/front.remove_{icebergs,small_islands}_process (semantics from
    # mpas_li_calving.F, li_calve_ice order: mask_calving -> islands -> bergs).
    "config_remove_icebergs",
    "config_remove_small_islands",
    # set_timestep's consumed options (fe_rk.F:1326-1484) parse into Config and drive
    # model.adaptive_dt; include_calving is parsed for the combination guard below (its CFL term is
    # unimplemented and refuses when a configuration would activate it); include_face_melting drives
    # the face-melt term.
    "config_adaptive_timestep",
    "config_adaptive_timestep_CFL_fraction",
    "config_adaptive_timestep_force_interval",
    "config_adaptive_timestep_include_calving",
    "config_adaptive_timestep_include_face_melting",
    "config_max_adaptive_timestep",
    "config_min_adaptive_timestep",
    # the grounded face melt (`parameterizations.front.face_melt_process`) reads them, and
    # set_timestep's face-melt term (`model.adaptive_dt_unaligned`) the fraction
    "config_adaptive_timestep_faceMeltingCFL_fraction",
    "config_use_3d_thermal_forcing_for_face_melt",
    "config_beta_ocean_thermal_forcing",
    "config_add_ocean_thermal_forcing",
    "config_alpha_subglacial_discharge",
    "config_subglacial_discharge_coefficient",
    "config_subglacial_discharge_intercept",
    "config_uniform_face_melt_rate",
    # the front ablation's unablated-volume rule (`mpas_li_calving.F:3122-3148`)
    "config_distribute_unablatedVolumeDynCell",
    # the damage threshold crevasse-depth calving calves at (`mpas_li_calving.F:4345-4348`)
    "config_damage_calving_threshold",
    # MALI's damage evolution, read by the case's output streams
    # (`parameterizations.damage.DamageRule`)
    "config_calculate_damage",
    "config_finalize_damage_after_advection",
    "config_preserve_damage",
    "config_damage_preserve_threshold",
}


# Options whose value decides support. Sets hold the gated values; anything else raises with the
# option named. The values below are what every fixture and production run, except where noted.
CONSTRAINED = {
    # 'sia' is a value the model implements (`solver/sia.py` has a binding) rather than one it
    # refuses, though not yet one a case can run end to end: see the
    # `config_adaptive_timestep_include_DCFL` entry below. `{"FO"}` alone refused every staged SIA
    # namelist, including `eismint2_25km_siadiag`, the one case family with a MALI SIA reference.
    # 'none' stays refused: the four `enthalpy_benchmark_A` bundles pair it with
    # `config_thickness_advection = 'none'` and are a thermal-only benchmark, not a momentum
    # configuration this model composes.
    "config_velocity_solver": {"FO", "sia"},
    # the grounding line's damage rule; MALI errors on any other (`mpas_li_calving.F:3728-3731`)
    "config_damage_gl_setting": {"nye", "extrapolate"},
    # Both are equivalent for the velocity: the deck's viscosity sublist (or the interface's
    # Temperature-Based default) decides the Albany rheology; this option only steers MALI-internal
    # consumers (calving, SGH). The set is what `parameterizations/rheology.flow_param_a` implements
    # (anything else raises there by name), and it reaches that dispatch from the namelist through
    # `Config.flow_param_a_calculation`.
    "config_flowParamA_calculation": {"constant", "PB1982"},
    # `solver/sia.py` implements exactly one tangent-slope rule, the barycentric cell->vertex
    # surface (`mpas_li_sia.F:317-328`), so the option is value-constrained to it rather than read:
    # there is no branch for a Config field to select. Every staged namelist sets this value.
    "config_sia_tangent_slope_calculation": {"from_vertex_barycentric"},
    # True would reroute betaSolve through MALI's frozen-bed override
    # (`mpas_li_velocity.F:846-853`), which the FO path does not apply.
    "config_beta_thawed_only": {False},
    # True engages effective_pressure_ocean_connection, implemented but never
    # fidelity-gated (awaits the hydro_radial bundle). False = N passthrough,
    # bitwise-gated on every fixture.
    "config_ocean_connection_N": {False},
    # 'temperature' is the thermal solve the prognostic loop steps (`conservation/energy.py`);
    # 'enthalpy' is admitted here and refused by name at composition (unbuilt); 'none' steps none.
    "config_thermal_solver": {"none", "enthalpy", "temperature"},
    # JAX-MALI'S own DECLARED-variant modes are not in this table: as config_* keys in MALI's
    # namelist namespace they would make namelist.landice the carrier of FO's default configuration,
    # a deck MALI's Registry rejects. They live in FO_MODES and parse from the FO-owned
    # `namelist.jaxmali` beside the deck: namelist.landice stays MALI's, untouched and valid to both
    # parsers. Transport/time-integration contract: a reference case running a scheme the loop does
    # not step must refuse, not silently compare. 'fo' is what every bundle and production run;
    # 'fct' is MALI's flux-corrected transport, `conservation.transport.fct_advect`, the pairs
    # MALI's advection_solver accepts and the model builds held by `_guard_transport`.
    "config_thickness_advection": {"fo", "fct"},
    # 'none' on every bundle; 'fo' in production: tracers only feed back on (H, u) through the
    # thermal solve; 'fct' with 'fct' thickness.
    "config_tracer_advection": {"none", "fo", "fct"},
    # `li_tracer_advection_fct_init`'s orders (`mpas_li_advection_fct.F:576-588`; any other value
    # warns and runs order 2, which is refused rather than reproduced)
    "config_horiz_tracer_adv_order": {2, 3, 4},
    # 'runge_kutta' is MALI's SSP-RK (`fe_rk.F:355-413`, `model.ssp_rk_process`), its order and
    # stage count MALI's own possible values (Registry.xml)
    "config_time_integration": {"forward_euler", "runge_kutta"},
    "config_rk_order": {2, 3},
    "config_rk3_stages": {3, 4},
    # .true. solves the velocity after the last stage too and lets `li_calve_ice` decide a re-solve
    # after calving (`fe_rk.F:538-539`, `:621-626`): not built. .false. on every staged case, so the
    # stage solves are those after stages 1 .. n - 1
    "config_update_velocity_before_calving": {False},
    # .true. Resets thickness to its pre-advection value after transport
    # (mpas_li_time_integration_fe_rk.F:1292-1299): a different prognostic semantics (tracer-only
    # advection), refused.
    "config_restore_thickness_after_advection": {False},
    # the family masters are constrained to the values the staged fixtures carry rather than
    # prefix-ignored: a production config running other physics raises with the option named; the
    # family's tuning knobs are explicit inert-under-master entries below, so a new family option
    # surfaces untriaged instead of being swallowed by a prefix. 'none' on most cases;
    # 'von_Mises_stress' on the humboldt templates (the law itself is not built, and the composer
    # refuses it); 'crevasse_depth' is `parameterizations.damage.crevasse_depth_calving_process`
    # (MALI 175ca1c47's ``crevasse_depth_calving``, `mpas_li_calving.F:4082-4267`)
    "config_calving": {"none", "von_Mises_stress", "crevasse_depth"},
    # method 'threshold' appears on a fixture; coupling would change the SOLVE (damage -> stiffness)
    # and is False everywhere. Under 'crevasse_depth' MALI admits 'none' only
    # (`mpas_li_calving.F:4168-4172`, `_guard_crevasse_depth`).
    "config_damage_calving_method": {"none", "threshold"},
    "config_damage_rheology_coupling": {False},
    # crevasse-depth calving's water term, `crevasseWaterDepth·ρ_w/ρ_i` where the applied SMB is
    # negative (`mpas_li_calving.F:4191-4233`): 0 at depth 0 whatever the SMB. Another depth or
    # source reads the applied SMB, which the state does not carry: not built.
    "config_crevasse_water_depth": {0.0},
    "config_crevasse_water_depth_source": {"scalar"},
    # the grounded face melt's law (`li_face_melt_grounded_ice`, `mpas_li_iceshelf_melt.F:81-186`),
    # 'ismip6' and 'uniform' built (`parameterizations.front.face_melt_process_from_config`); the
    # strain-rate enhancement it feeds the calving (`mpas_li_calving.F:207`, `:5060-5100`) is not:
    # under .false. the crevasse law's enhancement is 1
    "config_front_mass_bal_grounded": {"none", "ismip6", "uniform"},
    "config_apply_facemelt_strainrate_enhancement": {False},
    # the ocean-forcing extrapolation switches: off/shared everywhere.
    "config_ocean_data_extrapolation": {False},
    "config_ocean_data_extrap_ncells_extra": {3.0},
    "config_TF_iceberg_melt": {"off"},
    "config_TF_iceberg_depth": {-175.0},
    "config_TF_vertical_calc": {"seafloor"},
    # these are LIVE through forcing/smb.smb_from_file and
    # forcing/thermal.ismip6_forcing_from_files: an option that goes live and stays ignored is the
    # exact failure the survey exists to prevent. Values = the gated set. 'file' is a passthrough by
    # MALI's definition (Registry.xml:134); 'coupler' behaves identically standalone but is ungated:
    # refuse it.
    "config_smb_source": {"file"},
    # The melt laws exist (parameterizations/melt.py: mismip and ismip6). 'file' is MALI's
    # passthrough: `floatingBasalMassBal` read from the case's stream unmodified
    # (`mpas_li_iceshelf_melt.F:339-341` returns before any law) and applied on floating cells
    # (`mpas_li_advection.F:574-582`); `melt.bmb_fn_from_config` over `forcing.streams.case_forcing`
    # (by MALI's stream rule).
    "config_basal_mass_bal_float": {"none", "mismip", "ismip6", "file"},
    # LIVE (the composer consumes it): True composes `calving_mask_process` and requires the mask to
    # be supplied; the MISMIP+ fixtures set it, production runs False.
    "config_apply_calving_mask": {True, False},
    # The layer count comes from the forcing file's dimension; the option is inert on the gated path
    # (a case can run 0 with a 30-layer file).
    "config_nISMIP6OceanLayers": {0.0, 2.0},
    # The extrapolation sentinel and sill blocking are consumed only by
    # mpas_li_ocean_extrap.F — inert under config_ocean_data_extrapolation
    # = False (value-constrained above); single staged values.
    "config_invalid_value_TF": {1.0e36},
    "config_extrap_sill_blocking": {True},
    # LIVE since the time-varying forcing reader: SECONDS_PER_YEAR (core/constants) and the
    # xtime->years conversion (forcing/smb._xtime_to_years) are noleap, so on a gregorian case they
    # would shift every record time by accumulated leap days and the piecewise-constant lookup would
    # silently select the wrong record near boundaries (a wrong answer, not a loud one). The staged
    # namelists and production run 'noleap'. 'gregorian' is admitted because the stream rule's
    # stamps and alarms and the force interval's grid are on the case's calendar (`core.calendar`,
    # `forcing.streams`, `Config.adaptive_force_boundaries_s`); `forcing/smb._xtime_to_years`, still
    # noleap, has no caller in the model.
    "config_calendar_type": {"noleap", "gregorian"},
    # BED uplift. It was ignored as "sea-level model coupling: out of scope", which let a case
    # running bed uplift compose without it. Bed uplift changes the geometry and is not implemented;
    # every staged namelist runs 'none'.
    "config_uplift_method": {"none"},
    # the damage threshold's source (apply_calving_damage_threshold): 'data'
    # reads `damageCalvingThreshold` from the input, unimplemented
    "config_damage_calving_threshold_source": {"scalar"},
    # the FEM grid's margin extension (Interface_velocity_solver.cpp:1207-1416),
    # `extent.fem_geometry_columns`: 'ismip6-era' alone; 'ismip7-era' and 'auto' (MALI's choice by
    # its own version) are refused
    "config_fem_extension_method": {"ismip6-era"},
    # The diffusive-CFL term is unimplemented, and .true. refuses until it exists (MALI applies it
    # without a fraction, fe_rk.F:1380-1387). The refusal is correct in the strong sense: a schedule
    # term we do not compute is a wrong answer, not a loud one.
    #
    # It is a property of the SIA configuration: over the staged namelists every SIA case sets it
    # .true. and every FO and 'none' case .false.. SIA is a diffusive balance, so the diffusive CFL
    # is its binding step limit rather than decoration, which makes this the reason no SIA case can
    # be read as a `Config` at all, and therefore the reason no SIA transient runs end to end.
    # Implementing it is a behaviour item with its own fidelity gate.
    "config_adaptive_timestep_include_DCFL": {False},
    # Albany's per-QP grounded test is structurally blind to sea level (the raw bed is what reaches
    # it), while MALI's flotation criterion sees it: a nonzero value gives the two sides different
    # grounding lines, a wrong answer not a loud one. 0.0 everywhere; refuse until someone needs it
    # and reconciles the two definitions.
    "config_sea_level": {0.0},
}


_IGNORED_PREFIXES = {
    "config_AM_": "analysis members: output-side diagnostics",
    "config_SGH": "subglacial hydrology: off everywhere incl. production; N crosses as\n"
    "the effectivePressure passthrough",
    "config_temperature_profile_": "init-time temperature construction: MALI builds the\n"
    "state, the seam passes the field",
    "config_surface_air_temperature_lapse_rate": "consumed only under\n"
    "config_surface_air_temperature_source = 'lapse' (mpas_li_thermal.F:263-264);\n"
    "the composer's thermal resolver REFUSES 'lapse' by name, so the rate is inert\n"
    "on every composable configuration",
    "config_pio_": "IO layout of MALI's parallel IO library, which jax-mali's writer does not use",
    "config_print_": "logging",
    "config_stats_": "logging",
}


IGNORED = {
    # explicit family entries. The adaptive family is implemented (model.adaptive_dt): the master
    # and its consumed knobs are SUPPORTED above; include_DCFL is value-constrained; only the
    # calving term's fraction remains ignored, inert until its law exists and REFUSED by the
    # combination guard if a configuration would activate the term.
    "config_adaptive_timestep_calvingCFL_fraction": "consumed only when the calving-CFL "
    "term is active (rate-based calving under adaptive stepping) — the combination guard "
    "refuses that configuration until the term is built",
    # seroussi-law tuning: inert; the law itself is refused by config_basal_mass_bal_float's
    # constraint until implemented.
    "config_basal_mass_bal_seroussi_amplitude": "seroussi BMB tuning, law refused",
    "config_basal_mass_bal_seroussi_period": "seroussi BMB tuning, law refused",
    "config_basal_mass_bal_seroussi_phase": "seroussi BMB tuning, law refused",
    # calving-law tuning: inert under config_calving in the constrained set (the laws it tunes are
    # not built).
    "config_calving_eigencalving_parameter_scalar_value": "calving-law tuning, inert",
    "config_calving_eigencalving_parameter_source": "calving-law tuning, inert",
    # the front ablation's abort (`mpas_li_calving.F:3255-3261`): MALI stops its run where a step's
    # unablated volume exceeds this fraction of its ablated volume (with more than 1e6 m^3 ablated);
    # it changes no field of a step MALI completes, and it is not built (a run MALI would stop
    # continues here)
    "config_calving_error_threshold": "the front ablation's abort: no field of a completed step",
    "config_calving_specified_source": "calving-law tuning, inert",
    "config_calving_speed_limit": "calving-law tuning, inert",
    # the scaling enters only the face melt's strain-rate enhancement
    # (`mpas_li_calving.F:5085-5103`), off under
    # config_apply_facemelt_strainrate_enhancement = .false. (constrained)
    "config_calving_strainrate_scaling": "the enhancement's scaling: inert under its switch",
    "config_calving_strainrate_scaling_source": "the enhancement's scaling: inert under its switch",
    "config_calving_thickness": "calving-law tuning, inert",
    "config_calving_timescale": "calving-law tuning, inert",
    "config_calving_topography": "calving-law tuning, inert",
    "config_calving_velocity_const": "calving-law tuning, inert",
    # damage tuning: solve-inert under rheology_coupling=False (constrained)
    "config_damage_stiffness_min": "damage tuning, solve-inert (coupling False)",
    "config_damagecalvingParameter": "damage tuning, solve-inert (coupling False)",
    # run control: the model's loop owns the clock
    "config_dt": "time control: the JAX loop owns dt",
    "config_run_duration": (
        "run control: backends force zero duration, and hist_08 sets 'none'. NOT "
        "promoted with start/stop because MALI lets it OVERRIDE "
        "config_stop_time — supporting it means implementing that precedence, and "
        "no case we run sets it. A case that does will be REFUSED by the value "
        "constraint below rather than silently ignored"
    ),
    "config_restart_timestamp_name": "run control",
    "config_write_output_on_startup": "run control: backends force it on",
    "config_write_stats_on_startup": "logging",
    "config_year_digits": "IO formatting",
    # decomposition / plumbing
    "config_block_decomp_file_prefix": "decomposition plumbing",
    "config_proc_decomp_file_prefix": "decomposition plumbing",
    "config_explicit_proc_decomp": "decomposition plumbing",
    "config_num_halos": "decomposition plumbing",
    "config_number_of_blocks": "decomposition plumbing",
    "config_weight_value_cell": "decomposition weighting",
    "config_create_all_logs_in_e3sm": "logging",
    "config_output_external_velocity_solver_data": "debug output",
    "config_write_albany_ascii_mesh": "debug output",
    # the FEM grid and the output side: built by the model, or inert
    "config_always_compute_fem_grid": "the FO solver builds its FEM grid from each solve's\n"
    "ice mask, the grid MALI computes under either value",
    # inert under both 'FO' and 'sia': this option belongs to config_velocity_solver = 'simple',
    # which the model does not implement.
    "config_simple_velocity_type": "belongs to config_velocity_solver='simple',\n"
    "which is refused by name; inert under both 'FO' and 'sia'",
    "config_do_velocity_reconstruction_for_external_dycore": "output-side reconstruction ownership",
    "config_use_Albany_flowA_eqn_for_vM": "von Mises calving detail",
    # transport and thermal diagnostics and enthalpy-only options: inert on every composable
    # configuration
    "config_check_tracer_monotonicity": "FCT diagnostics: a log warning per out-of-bounds\n"
    "tracer (mpas_li_advection_fct.F:486-507), no value changes",
    "config_temp_diffusive_factor": "ENTHALPY-ONLY: sets the temperate-ice\n"
    "diffusivity inside enthalpy_matrix_elements (mpas_li_thermal.F:2496-2506);\n"
    "the 'temperature' path uses the cold diffusivity k/(rho c) alone, and the\n"
    "composer refuses config_thermal_solver = 'enthalpy' — inert on every\n"
    "composable configuration (source read)",
    "config_max_water_fraction": "ENTHALPY-ONLY: the waterFrac drainage branch\n"
    "is guarded by config_thermal_solver == 'enthalpy'\n"
    "(mpas_li_thermal.F:2868-2885); same inertness as the row above",
    "config_temperature_init": "init-time: MALI builds the state",
    "config_data_calving": "calving family",
    "config_floating_von_Mises_threshold_stress": "calving family",
    "config_floating_von_Mises_threshold_stress_source": "calving family",
    "config_grounded_von_Mises_threshold_stress": "calving family",
    "config_grounded_von_Mises_threshold_stress_source": "calving family",
    # forcing sources not built
    "config_smb_fraction_to_water_depth": "forcing",
    "config_bmlt_float_flux": "floating BMB forcing",
    "config_bmlt_float_xlimit": "floating BMB forcing",
    "config_ismip6_retreat_k": "ISMIP6 retreat parameterization",
    "config_calculate_thermal_forcing": "ocean thermal forcing",
    # sea-level model coupling
    "config_MALI_to_SLM_weights_file": "sea-level model coupling: out of scope",
    "config_SLM_to_MALI_weights_file": "sea-level model coupling: out of scope",
    "config_slm_coupling_interval": "sea-level model coupling: out of scope",
    # MALI 175ca1c47 read: FastIsostasy's files, grid and coupling interval are read only under
    # config_uplift_method = 'fastisostasy' (mpas_li_bedtopo.F), constrained above to 'none'.
    "config_FASTISOSTASY_to_MALI_weights_file": "FastIsostasy: inert under uplift 'none'",
    "config_MALI_to_FASTISOSTASY_weights_file": "FastIsostasy: inert under uplift 'none'",
    "config_fastisostasy_bsl_restart_file": "FastIsostasy: inert under uplift 'none'",
    "config_fastisostasy_coupling_interval": "FastIsostasy: inert under uplift 'none'",
    "config_fastisostasy_grid_resolution": "FastIsostasy: inert under uplift 'none'",
    "config_fastisostasy_parameter_file": "FastIsostasy: inert under uplift 'none'",
    "config_fastisostasy_restart_file": "FastIsostasy: inert under uplift 'none'",
    # time-averaged output fields: written, never read back by the model
    "config_enable_timeAvgRestarts": "time-averaged output (removed at MALI b755ff22)",
    # read by the writer's timeAveraging accumulator (`solver/mali/output.TimeAveraging`) as the
    # reset alarm's interval; it moves no trajectory
    "config_timeaveraging_interval": "time-averaged output: the writer's accumulator reset",
    # read only by config_basal_mass_bal_float = 'ismip7', constrained above to
    # exclude it (mpas_li_iceshelf_melt.F)
    "config_ismip7_melt_coriolis": "ismip7 floating melt: inert under the law constrained above",
    "config_ismip7_melt_salinity": "ismip7 floating melt: inert under the law constrained above",
    "config_ismip7_melt_salinity_source": "ismip7 floating melt: inert under the law above",
    "config_ismip7_melt_sin_slope": "ismip7 floating melt: inert under the law constrained above",
    # read only by mask_calving's hydrofracture-vulnerability condition
    # (mpas_li_calving.F:4492-4508, :4520-4600), which runs only under
    # config_apply_calving_mask (:341-343); `_guard_mask_calving` refuses the
    # condition with the mask on, where it would act and is not implemented
    "config_require_extensional_stresses_for_mask_calving": "mask calving's condition: guarded",
    "config_calving_fracture_toughness": "mask calving's vulnerability threshold: guarded",
}


def _normalize(raw: str) -> bool | float | str:
    v = raw.strip("'\"")
    if v == ".true.":
        return True
    if v == ".false.":
        return False
    # Numbers compare as floats (numeric constraint values; matches namelist_value's parse
    # semantics).
    try:
        return float(v)
    except ValueError:
        return v


def option_census(text: str) -> dict:
    """**Link 2 of the chain.

    `config -> capability`**: every ``config_`` line a case sets, classified against this module's
    own tables, with the counts.

    :func:`check_coverage` refuses an untriaged option; this is the caller that runs the
    classification against **the case's own namelist** and states how many it accounted for. A
    contract nobody ran on the production case is a contract about a case nobody ran.

    It lives here because this module owns ``SUPPORTED`` / ``CONSTRAINED`` / ``IGNORED`` /
    ``_IGNORED_PREFIXES``. ``validation/conformance`` consumes the result rather than importing
    them, which is what keeps the import direction.

    **The prefix bucket is reported separately, and that is the finding.** A prefix rule is a weaker
    claim than an exact entry: it also covers options that do not exist yet and were never read. On
    a production namelist one prefix (``config_SGH``) alone absorbs dozens of lines.

    Args:
        text: A namelist's text.

    Returns:
        Each option's class, with the counts.
    """
    keys = [m.group(1) for m in re.finditer(r"^\s*(config_\w+)\s*=", text, re.MULTILINE)]
    census: dict = {
        "total": len(keys),
        "supported": [k for k in keys if k in SUPPORTED],
        "constrained": [k for k in keys if k in CONSTRAINED],
    }
    known = set(census["supported"]) | set(census["constrained"])
    census["ignored_exact"] = [k for k in keys if k not in known and k in IGNORED]
    known |= set(census["ignored_exact"])
    census["ignored_prefix"] = [
        k for k in keys if k not in known and any(k.startswith(p) for p in _IGNORED_PREFIXES)
    ]
    known |= set(census["ignored_prefix"])
    census["unaccounted"] = [k for k in keys if k not in known]
    census["by_prefix"] = {
        p: sum(1 for k in census["ignored_prefix"] if k.startswith(p)) for p in _IGNORED_PREFIXES
    }
    return census


def check_coverage(text: str) -> None:
    """Refuse any namelist option outside the contract.

    Raising here is the survey doing its job: a new option forces a branch or an explicit refusal,
    never a silent default.

    Args:
        text: The namelist's text.
    """
    unknown, refused = [], []
    for m in re.finditer(r"^\s*(config_\w+)\s*=\s*(\S+)", text, re.MULTILINE):
        key, raw = m.group(1), m.group(2)
        if key in SUPPORTED:
            continue
        if key in CONSTRAINED:
            if _normalize(raw) not in cast("set", CONSTRAINED[key]):
                refused.append(f"{key} = {raw}")
            continue
        if key in IGNORED or any(key.startswith(p) for p in _IGNORED_PREFIXES):
            continue
        unknown.append(key)
    if refused or unknown:
        raise NotImplementedError(
            "namelist options outside the coverage contract "
            f"(refused values: {refused or 'none'}; untriaged options: {unknown or 'none'}). "
            "Support the option, constrain its value, or add it to the ignore "
            "list WITH a reason — there is no silent fourth category."
        )
