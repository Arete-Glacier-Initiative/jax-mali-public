"""Physical configuration as data: the Config layer.

Config is what a scientist sets: which physics is on, thresholds, densities, exponents. It is built
from MALI's ``namelist.landice`` and owned here so the model can be built without a solver attached;
config values are never regex-read at point of use. The adapter renders Config into a solver's deck;
closures take it as an argument. The compass ``.cfg`` files are fixture provenance, not
configuration, and the Albany deck is the adapter's.

**The parsing and the coverage contract are here**, beside the dataclass they fill: every backend
reads the same function, and ``config_from_namelist`` takes FO's OWN mode dict, whose ``FO_MODES``
table lives in this module. The layer's own definition makes the three one obligation: a ``Config``
built from ``namelist.landice``, config values never regex-read at point of use, and an unsupported
physics option raising (an option is supported, explicitly ignored with a reason, or refused; no
silent defaults). So the reader and the census are one module and not two.

Nothing MALI-specific in the adapter's sense lives here: no deck, no dofmap, no ctypes, no field
naming and no units transpose. Reading an option name is not translating one.
"""

import os
import re
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from jaxmali.core.coverage import check_coverage
from jaxmali.core.streams import (
    FORCING_FIELDS,
    InputStream,
    forcing_stream_for,
    streams_from_template,
)
from jaxmali.core.variants import FO_MODES, FO_SPELLINGS

if TYPE_CHECKING:
    from typing import TypeVar

    import numpy as np

    _T = TypeVar("_T")


@dataclass(frozen=True)
class Config:
    """The physical options the model currently consumes, in SI (MALI's units)."""

    rho_ice: float
    rho_ocean: float
    sea_level: float
    dynamic_thickness: float
    effective_pressure_max: float
    default_flow_param_a: float
    flow_law_exponent: float
    thermal_thickness: float
    use_glp: bool
    restore_calving_front: bool
    restore_prevent_retreat: bool
    zero_smb_over_bare_land: bool
    remove_icebergs: bool
    remove_small_islands: bool
    # ---- process-side declared-variant modes ------------------------------
    #
    # The solver-side selectors (glp_smoothing & co.) reach the model through `fo_static`'s own
    # parse; these two are the process-side analogues, carried here because the processes consume
    # Config at call time. Each is a mode, never a numeric width (the no-knob rule): 'inherit'
    # resolves the width to `dynamic_thickness` (floating_fraction's width is
    # config_dynamic_thickness, config-derived, never tuned: connectivity inherits it); 'derived'
    # selects front.py's derived-Jacobian widths. Smooth is the default here: an absent option
    # resolves to the variant ('inherit'), because for these thresholds the smooth form is the
    # differentiable physics and the hard kernel is the reference, selected explicitly ('none')
    # wherever MALI agreement is the claim: "selecting 'none' reproduces MALI bitwise" is the
    # standing assert.
    bmb_flotation_smoothing: str = "inherit"
    front_maintenance_smoothing: str = "derived"
    # the fed-tip rule reaches the front processes' dynamic bit (`front_geometry.dynamic_bit`)
    # here, as the solver's masks get it through `apply_fo_modes`: one parsed mode, both halves.
    # MALI's ('none') is the default, unlike the smooth modes above: it is a front rule, not a
    # smoothing, and a case selects it as a declared departure.
    fed_tip_rule: str = "none"
    # MALI's post-SOLVE velocity cap (`velocity_cap_rule`, FO_MODES): `limit_fast_ice`, the default,
    # honours `config_unrealistic_velocity` [m/s], read here for it; `none` leaves the velocity
    # uncapped, a declared departure from MALI
    velocity_cap_rule: str = "limit_fast_ice"
    unrealistic_velocity: float = 0.01592356685
    # The negative-layer rule (`negative_layer_rule`, FO_MODES) reaches the layered mass balance
    # (`mass.apply_mass_balance_layers`) through the thermal process, as the fed-tip rule reaches
    # the front processes. `none` is the default; `mali_loop` is the declared departure a run past
    # MALI's fixed-dt CFL refusal selects
    negative_layer_rule: str = "none"
    # The Dirichlet thickness rule (`dirichlet_thickness_rule`, FO_MODES) reaches the mass process
    # (`mass.continuity_process`) through `model.compose_from_config`, the held cells read off the
    # grid when it is `held`. `none` is MALI's, the default
    dirichlet_thickness_rule: str = "none"
    # The SMB step rule (`smb_step_rule`, FO_MODES) reaches the SMB's two consumers
    # (`mass.continuity_process`, `energy.temperature_process`) through `model.Model.from_case`.
    # `read` is MALI's step-end read, the default; `window_mean` the declared variant
    smb_step_rule: str = "read"
    # the air temperature's (the thermal solve, `energy.temperature_process`) and the runoff's (the
    # grounded face melt, `front.face_melt_process`), through `Model.from_case`
    sat_step_rule: str = "read"
    runoff_step_rule: str = "read"
    # The RK step's prev rule (`rk_prev_rule`, FO_MODES) reaches the SSP-RK step
    # (`model.ssp_rk_process`): `before_face_melt` is MALI's, the default (its combination keeps 1/6
    # of the face melt it books under RK3); `after_face_melt` the declared variant, which removes it
    rk_prev_rule: str = "before_face_melt"
    # The budget closure rule (`budget_closure_rule`, FO_MODES) reaches the stream writer
    # (`solver/mali/fields.py`, `analysis.closure_members`): `mali` is MALI's members, the default;
    # `per_step` adds each half's unbooked class changes, stage by stage, so both close
    budget_closure_rule: str = "mali"
    # ---- the composer's selectors ------------------------------------------
    #
    # What `model.compose_from_config` consumes to build the Process tuple: which physics is on is
    # configuration, and the composed model is defined by it. Defaults are MALI's own Registry
    # defaults (Registry.xml), never invented; values are vetted by the reader's coverage contract
    # before they reach here.
    smb_source: str = "file"
    calving: str = "none"
    apply_calving_mask: bool = False
    thermal_solver: str = "none"
    thermal_calculate_bmb: bool = True
    # The thermal boundary FIELDS' provenance is configuration (config never arrives by hand through
    # a data dict when the namelist owns it): 'file' requires the field to be supplied, 'constant'
    # builds it from the value here, 'lapse' is refused by name (unbuilt). Consumed by
    # `conservation.energy.temperature_process_from_config`.
    surface_air_temperature_source: str = "file"
    surface_air_temperature_value: float = 273.15
    basal_heat_flux_source: str = "file"
    basal_heat_flux_value: float = 0.0
    # MALI's elevation corrections to the SMB and the air temperature (`li_apply_atm_lapse_rate`),
    # built by `parameterizations.surface.lapsed_forcing`
    apply_smb_sat_lapse_rate: bool = False
    basal_mass_bal_float: str = "none"
    # the transport schemes, 'fo' MALI's upwind and 'fct' its flux-corrected transport
    # (`conservation.transport.fct_advect`), and the FCT's high-order order and third-order blend
    # (`li_tracer_advection_fct_init`); Registry defaults
    thickness_advection: str = "fo"
    tracer_advection: str = "none"
    horiz_tracer_adv_order: int = 3
    advection_coef_3rd_order: float = 0.25
    # MALI's time integrator (`fe_rk.F:355-413`), 'forward_euler' or the SSP Runge-Kutta of
    # `config_rk_order` (2, or 3 in `config_rk3_stages` 3 or 4 stages), stepped by
    # `model.ssp_rk_process`; Registry defaults
    time_integration: str = "forward_euler"
    rk_order: int = 2
    rk3_stages: int = 3
    # MALI's grounded face melt (`li_face_melt_grounded_ice`,
    # `parameterizations.front.face_melt_process`): its speed law, the ISMIP6 law's constants
    # (`mpas_li_iceshelf_melt.F:1941-1958`), the uniform rate, the front ablation's unablated-volume
    # rule (`mpas_li_calving.F:3122-3148`) and set_timestep's face-melt CFL term
    # (`fe_rk.F:1419-1425`); Registry defaults
    front_mass_bal_grounded: str = "none"
    use_3d_thermal_forcing_for_face_melt: bool = False
    beta_ocean_thermal_forcing: float = 1.18
    add_ocean_thermal_forcing: float = 0.0
    alpha_subglacial_discharge: float = 0.39
    subglacial_discharge_coefficient: float = 3.0e-4
    subglacial_discharge_intercept: float = 0.15
    uniform_face_melt_rate: float = 0.0
    distribute_unablated_volume_dyn_cell: bool = False
    adaptive_include_face_melting: bool = True
    adaptive_face_melting_cfl_fraction: float = 1.0
    # crevasse-depth calving's damage threshold (``apply_calving_damage_threshold``,
    # `mpas_li_calving.F:4345-4348`, the 'scalar' source); Registry default
    damage_calving_threshold: float = 1.0
    # MALI's damage evolution (`li_calculate_damage`, `mpas_li_calving.F:3514-3774`, the tracer of
    # the step's advection, `li_finalize_damage_after_advection` after it); Registry defaults
    calculate_damage: bool = False
    finalize_damage_after_advection: bool = False
    preserve_damage: bool = False
    damage_preserve_threshold: float = 0.0
    damage_gl_setting: str = "nye"
    # ---- adaptive timestep ------------------------------------------------
    #
    # Defaults are MALI's own Registry defaults (Registry.xml): the values MALI uses when a namelist
    # omits the option, not invented ones. Time units follow MALI: the CFL law works in seconds (dt
    # is floored to whole seconds, fe_rk.F:1435); the force interval is parsed to years (the loop's
    # time axis; pure-year intervals only: the reader refuses mixed).
    adaptive_timestep: bool = False
    adaptive_cfl_fraction: float = 0.25
    adaptive_force_interval: float | None = 1000.0  # years; None on a calendar grid (below)
    adaptive_max_dt: float = 3.15e9  # seconds
    adaptive_min_dt: float = 0.0  # seconds
    # ---- The run length, from the case ---------------------------------------
    #
    # `config_start_time` / `config_stop_time`, in whole years between them. A run length is a thing
    # the model has (the run's entry takes one), so the two options are read rather than ignored as
    # "run control".
    #
    # `None` = the case states no run length (a case that never runs a transient, e.g. a diagnostic
    # bundle). A driver that needs one then raises rather than inventing one: no silent defaults.
    run_years: int | None = None
    # the case's START as a whole year (`config_start_time` at YYYY-01-01_00:00:00), the origin a
    # time-varying forcing stream's `xtime` is placed against: the scan's `t` is model years since
    # it. `None` as `run_years` is: a case that states no whole-year start
    start_year: int | None = None
    # `config_start_time` as MALI's clock reads it (the stamp, "" when the namelist sets none): the
    # instant a forcing stream's alarm grid and its records are placed against (`forcing.streams`);
    # and `config_do_restart`, LIVE with the forcing-stream rule: a restart reads its `initial_only`
    # forcing from the restart file, not from the stream
    start_time: str = ""
    do_restart: bool = False
    # ---- The calendar and a calendar force grid -----------------------------
    #
    # `config_calendar_type` ('noleap' or 'gregorian', MPAS's two) and, for a force interval whose
    # length the calendar sets (months on either calendar, or years on 'gregorian', e.g.
    # '0000-01-00_00:00:00'), the alarm's instants as MALI's clock rings them
    # (`core.calendar.month_grid_s`): whole seconds since the start, from the first boundary through
    # the first at or after the stop, with `adaptive_force_interval` then `None` so a reader of the
    # year interval cannot run on a calendar grid. 'noleap' with a year interval keeps
    # `adaptive_force_interval` and this `None`: the default path's arithmetic is the one it was.
    # `run_end_s` is the stop in seconds since the start on the calendar, when the case states both
    # instants.
    calendar: str = "noleap"
    adaptive_force_boundaries_s: "tuple[int, ...] | None" = None
    run_end_s: int | None = None
    # ---- The momentum balance, read --------------------------------------------
    #
    # LIVE because `solver/sia.py` has a binding (`solver_from_case("sia")`). Both options decide
    # which solver a case even means, so both are read; the constraint on `config_velocity_solver`
    # admits the SIA cases.
    #
    # Empty means "the namelist did not say", not a default. A staged case sets both explicitly, so
    # `""` is reached only by synthetic test text, and a consumer that needs one refuses by option
    # name rather than picking a physics value nobody wrote.
    velocity_solver: str = ""
    flow_param_a_calculation: str = ""

    # ---- The data half of the case ---------------------------------------------
    #
    # A case is a definition, of its files as of its namelist: which SMB field a run integrates is
    # as much part of "which model is this" as `config_ice_density` is. These are
    # `streams.landice`'s four REQUIRED_STREAMS, resolved against the case directory, plus the
    # output file span.
    #
    # Optional, and that is the staged-BUNDLE distinction rather than a default:
    # `streams_from_template` refuses a case with no `streams.landice` because *"cases without one
    # are staged diagnostic bundles, not production runs"*, and such bundles are legitimately
    # configurations without a data half. So these stay empty there, and a constructor that needs
    # one refuses by name rather than reading `""`.
    #
    # Scalars, not the `streams` dict: `Config` is frozen and hashable. A dict field would make
    # `hash(config)` raise, and naming each stream is the same contract `REQUIRED_STREAMS` already
    # states.
    grid_path: str = ""
    smb_path: str = ""
    # the file `config_basal_mass_bal_float = 'file'` reads `floatingBasalMassBal` from: the stream
    # that lists the variable (MALI reads a field from whichever stream declares it), or the grid
    # when none does; "" when the case does not select 'file'
    basal_melt_path: str = ""
    ocean_thermal_forcing_path: str = ""
    ocean_thermal_params_path: str = ""
    output_file_span_years: int = 5
    # The forcing STREAMS: for each field the model consumes from a stream, the input stream MALI
    # reads it from, as `streams.landice` declares it (`InputStream`: file, variables,
    # `input_interval`, `reference_time`), in the order the file lists them. A tuple of frozen
    # records, so `Config` stays hashable; `()` on a Config built any other way
    forcing_streams: tuple = ()


FO_MODES_FILENAME = "namelist.jaxmali"


#: The FO derivative PATH's registered settings: values, not spellings: not `FO_SPELLINGS` (whose
#: cells are enumerated value sets) and not read from `namelist.jaxmali`. A run-level override
#: through ``env`` (the convention the spellings' own resolver states: one boot, two settings),
#: absent = ``default``, and an unparseable or non-positive value raises (no nearest match).
#: ``fo_jacobian_store_mb``: `hold_across_sweeps`' J store, MB per rank, oldest out. The shelved
#: verdict's own removal condition reads the store "bounded at T-1 states" (above), and the constant
#: 96 MB holds a few of a transient's states per control, so the transient sawtooth (1 → T forward,
#: T → 1 back) evicts oldest-first what the backward sweep asks for next. At ``default`` the store
#: is bitwise the store it was (the same constant, the same comparison).
FO_SETTINGS: dict = {
    "fo_jacobian_store_mb": {
        "default": 96,
        "env": "JAXMALI_FO_JAC_STORE_MB",
        "unit": "MB per rank, oldest out",
        "reader": "src/jaxmali/solver/fo/solve.py",
        "gated_by": (
            "tests/unit/test_forward_mode_node.py",
            "test_the_jacobian_store_BOUND_is_a_REGISTERED_setting_whose_DEFAULT_is_the_constant",
        ),
    },
    # the per-state linearization store's bound (`fo_linearization_retention = per_state`), MB per
    # rank of what the context holds: J's values and structure, the coarse operator, the derivative
    # PC's matrices once set up, the installed fields; the head's construct on rank 0 is bounded by
    # the same count and reported beside. 4096 MB holds two controls of a short transient's states;
    # a trajectory the bound cannot hold falls back to the rebuild, the safe outcome, and the run
    # reports its hits and evictions.
    "fo_linearization_store_mb": {
        "default": 4096,
        "env": "JAXMALI_FO_LIN_STORE_MB",
        "unit": "MB per rank, oldest out by count",
        "reader": "src/jaxmali/solver/fo/solve.py",
        "gated_by": (
            "tests/unit/test_forward_mode_node.py",
            "test_the_linearization_store_BOUND_is_a_REGISTERED_setting_and_the_store_EVICTS_"
            "by_a_COUNT",
        ),
    },
}


def operator_configuration_ran(recorded: "dict | None") -> dict:
    """The operator configuration A run ran, from what it recorded.

    The operator configuration A run ran, from what it recorded (a bar entry's
    ``operator_configuration``, a meta line's parse): a key the record does not carry and whose
    spelling declares ``before`` ran that value, the only shape there was when the run was banked
    (`outer_loop_ran`'s rule, one table over). A key with no ``before`` is not filled in: an older
    run's record is compared as written.

    Args:
        recorded: The operator configuration a run recorded, or None.

    Returns:
        The operator configuration the run ran, by key.
    """
    out = {k: spec["before"] for k, spec in FO_SPELLINGS.items() if "before" in spec}
    out.update(recorded or {})
    return out


def _fo_file_from_text(text: "str | None") -> tuple:
    """``(modes, spellings)`` from one ``namelist.jaxmali``'s text.

    One parse against the union of the TWO tables, so a key in neither still raises: the property
    that makes the mode file trustworthy, and the reason the spellings share the file rather than
    getting one of their own (a second file would mean a second reader, and a key assembled in two
    places). ``None`` = absent file = every default.

    Args:
        text: ``namelist.jaxmali``'s text, or None where it is absent.

    Returns:
        The declared-variant modes and the derivative spellings.
    """
    modes = {k: spec["default"] for k, spec in FO_MODES.items()}
    spellings = {k: spec["default"] for k, spec in FO_SPELLINGS.items()}
    if text is None:
        return modes, spellings
    for m in re.finditer(r"^\s*(\w+)\s*=\s*(\S+)", text, re.MULTILINE):
        key, raw = m.group(1), m.group(2).strip().strip("'\"")
        table, out = (
            (FO_MODES, modes)
            if key in FO_MODES
            else ((FO_SPELLINGS, spellings) if key in FO_SPELLINGS else (None, None))
        )
        if table is None:
            raise NotImplementedError(
                f"{FO_MODES_FILENAME}: unknown key {key!r} — the FO file carries "
                f"exactly {sorted(FO_MODES)} (declared-variant modes) and "
                f"{sorted(FO_SPELLINGS)} (derivative spellings) and nothing else"
            )
        if raw not in table[key]["values"]:
            raise NotImplementedError(
                f"{FO_MODES_FILENAME}: {key} = {raw!r} is not supported "
                f"({sorted(table[key]['values'])}) — no silent defaults"
            )
        cast("dict", out)[key] = raw
    return modes, spellings


def fo_spellings_from_text(text: "str | None") -> dict:
    """The derivative spellings half of the FO file; every default when absent.

    Args:
        text: ``namelist.jaxmali``'s text, or None where it is absent.

    Returns:
        The derivative spellings, by key.
    """
    return _fo_file_from_text(text)[1]


def fo_spellings_from_template(template_dir: str) -> dict:
    """The derivative spellings for a case directory.

    ``namelist.jaxmali`` beside the deck when present, the shipping (fast) spellings when not.

    Args:
        template_dir: The case directory.

    Returns:
        The derivative spellings, by key.
    """
    path = os.path.join(template_dir, FO_MODES_FILENAME)
    if not os.path.exists(path):
        return fo_spellings_from_text(None)
    with open(path) as f:
        return fo_spellings_from_text(f.read())


#: The case-local linear-solver configuration. `ksp_pc_side=right` is MODEL-affecting: GMRES with
#: left preconditioning tests the preconditioned residual, and the raw KSP can deliver a small
#: fraction of the Newton direction where ``CONVERGED_RTOL`` fires, so a long run stalls without it.
#: A run that converges only when a flag is remembered is not reproducible from its case.
#:
#: **A separate file, and the precedent is MALI'S own.** MALI keeps its solver configuration in a
#: case-local `albany_input.yaml`, not in `namelist.landice`. Putting PETSc keys in
#: `namelist.jaxmali` would mean relaxing `fo_modes_from_text`'s refusal of unknown keys, which is
#: the property that makes the mode file trustworthy, so the shapes are kept apart.
FO_PETSC_FILENAME = "petsc.jaxmali"


def fo_petsc_options_from_template(template_dir: str) -> dict:
    """Case-local PETSc options (``petsc.jaxmali``); ``{}`` when absent.

    Deliberately not validated against a closed key set, unlike
    :data:`FO_MODES`: PETSc's option space is PETSc's, it changes with the build,
    and an unknown key there is reported by PETSc itself ("option left unused").
    A closed list here would be a second, always-stale copy of someone else's
    surface. The refusal that matters — that these are solver options and never
    model options — is structural: nothing here reaches ``Config``.

    Args:
        template_dir: The case directory.

    Returns:
        The PETSc options, by name.
    """
    import os
    import re

    path = os.path.join(template_dir, FO_PETSC_FILENAME)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        text = f.read()
    out: dict = {}
    for m in re.finditer(r"^\s*([A-Za-z_][\w]*)\s*=\s*(\S*)", text, re.MULTILINE):
        out[m.group(1)] = m.group(2).strip().strip("'\"")
    return out


def fo_modes_from_text(text: str | None) -> dict:
    """Parse the FO mode file's DECLARED-variant half (``None`` = absent = all defaults).

    Unknown keys and unsupported values raise: the coverage contract's shape, pointed at the second
    source.

    Delegates to :func:`_fo_file_from_text`: the file carries a sibling table of derivative
    spellings, and one parser against the union of the two key sets is what keeps *"an unknown key
    raises"* true without either half having to know the other's keys.

    Args:
        text: ``namelist.jaxmali``'s text, or None where it is absent.

    Returns:
        The declared-variant modes, by key.
    """
    return _fo_file_from_text(text)[0]


def config_with_fo_modes(config: "Config", modes: dict) -> "Config":
    """Resolve the process-side FO modes.

    The process-side resolver: the twin of ``solver/fo/assembly.apply_fo_modes``, which does the
    solver-side three.

    ``Config`` carries the two process-side modes as fields rather than deriving anything from them
    (`melt.bmb_flotation_width_from_config` and `front._front_smoothing_from_config` do the deriving
    at call time), so this is a projection of a parsed mode dict onto those fields and nothing more.
    It exists so a config file the gate loads drives both halves of the model from one parsed dict:
    without it, the only path from `namelist.jaxmali` to `Config` runs through
    `config_from_template`, i.e. through a directory, and every caller wanting a different
    configuration restates the field names.

    ``modes`` may be partial; unknown keys raise (the coverage contract's shape).

    Args:
        config: The case's configuration.
        modes: The parsed FO modes.

    Returns:
        ``config`` with the process-side modes set.
    """
    import dataclasses

    unknown = set(modes) - set(FO_MODES)
    if unknown:
        raise NotImplementedError(
            f"config_with_fo_modes: unknown mode key(s) {sorted(unknown)} — the FO "
            f"mode file carries exactly {sorted(FO_MODES)}"
        )
    # The solver-side modes in the same file are `apply_fo_modes`' half; they are
    # accepted and passed over so one dict drives both.
    return dataclasses.replace(
        config,
        **{
            k: modes[k]
            for k in (
                "bmb_flotation_smoothing",
                "front_maintenance_smoothing",
                "fed_tip_rule",
                "velocity_cap_rule",
                "negative_layer_rule",
                "dirichlet_thickness_rule",
                "smb_step_rule",
                "sat_step_rule",
                "runoff_step_rule",
                "rk_prev_rule",
                "budget_closure_rule",
            )
            if k in modes
        },
    )


def fo_modes_from_template(template_dir: str) -> dict:
    """The FO modes for a case directory.

    ``namelist.jaxmali`` beside the deck when present, the smooth defaults when not.

    Args:
        template_dir: The case directory.

    Returns:
        The declared-variant modes, by key.
    """
    path = os.path.join(template_dir, FO_MODES_FILENAME)
    if not os.path.exists(path):
        return fo_modes_from_text(None)
    with open(path) as f:
        return fo_modes_from_text(f.read())


# ===================== The config obligation table ======================
#
# The reader's contract has three states and needs a fourth.
#
# Every option is SUPPORTED, explicitly IGNORED with a reason, or REFUSED, and a fourth state exists
# that none of the three can express: **silently partial**. `config_thermal_solver = 'temperature'`
# was marked SUPPORTED while MALI's code path under it performs four operations on the layered
# tracer and ours performed three: the option was read, the process was built, the order was right,
# and one operation was simply absent, at a cost of interior warming, a velocity bias and a
# grounded->floating mass transfer.
#
# Supporting an option is therefore a claim about a set of operations, and this table states that
# set. Each row names one operation MALI performs under the option, cites it to `file:line` in
# MALI's own source, and names the callable on our side that must be reachable, not merely
# implemented, from the module that serves the option.
#
# Enforced at build time: the resolvers refuse when the data an obligation needs is absent
# (`temperature_process_from_config` on `smb_fn`), so a composition that cannot meet an obligation
# raises exactly as an unsupported option does rather than running a quietly smaller model.
# `validation.conformance.check_obligations_total` counts the table against a case's census. No row
# walks each named callable's call site in its serving module at present.
#
# `applies_at_init` is the precedent: declared explicitly and held by a declared-variants row.
def refuse_config_delta(delta: dict, because: "str | None", *, census_dir: str) -> None:
    """The `case -> config` link, REFUSED.

    The missing half of the obligation contract, and it lives here rather than in a driver because
    it is a rule about what a production run is, not about how one is invoked.

    **The TWO links, and the contracts only covered one.**

      ==================  =====================================================
      case -> config      this. Nothing rewrote what the case declared.
      config -> model     ``CONFIG_OBLIGATIONS``: every operation a chosen option
                          obligates is reachable from the module serving it.
      ==================  =====================================================

    **A contract that validates its input cannot defend against something that rewrites its input.**
    The obligation check is handed the config the composer receives; if a driver rewrote
    `config_thermal_solver` to `'none'` first, the composer correctly composes nothing and the check
    correctly passes, while the run is a model the case never described. A driver flag defaulting
    thermal "off" over a case's own `'temperature'` did exactly that, printing a non-empty delta and
    running anyway.

    ``delta`` maps a changed thing to ``(case_value, run_value)``; empty means the run is the case's
    model and this is a no-op. Non-empty raises unless ``because`` states why, in which case the run
    proceeds and the reason is appended to ``config_delta_census.json``. **A reason nobody can read
    is not a reason**, so a census that cannot be written is itself a refusal.

    Why it is a new function rather than an existing piece made authoritative: the delta was already
    computed and already printed; what did not exist anywhere was a consumer. That absence is the
    finding, and adding the consumer is the fix.

    Args:
        delta: The options on which the config departs from the case's, with both values.
        because: The declared reason for the departure, or None.
        census_dir: The directory the run's census is written to.

    Raises:
        ValueError: If ``delta`` is not empty and no reason is given, or the declared delta cannot
            be recorded.
    """
    import json
    import os

    if not delta:
        return
    if not because:
        raise ValueError(
            "CONFIG DELTA REFUSED: the model would be composed from a config that "
            f"differs from the case's on {sorted(delta)}.\n"
            f"  {delta}\n"
            "The case is authoritative. Either fix the case, or declare the variant "
            "with a reason — which runs AND records it in config_delta_census.json. "
            "A delta that only prints is what let every hist_08 arm run a model the "
            "namelist does not describe for weeks."
        )
    path = os.path.join(census_dir, "config_delta_census.json")
    try:
        import fcntl

        os.makedirs(census_dir, exist_ok=True)
        # Serialised and atomic. Two starts in the same second on one box can read this file
        # truncated mid-write, and one then dies at startup with a JSONDecodeError. The
        # read-modify-write runs under an exclusive lock on a sibling lock file, and the write lands
        # by rename, so a reader never sees a partial file and no declared reason is lost to a
        # concurrent writer.
        with open(path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            runs = []
            if os.path.exists(path):
                with open(path) as fh:
                    runs = json.load(fh).get("runs", [])
            runs.append({"delta": {k: list(v) for k, v in delta.items()}, "because": because})
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                json.dump({"runs": runs[-200:]}, fh, indent=1, sort_keys=True)
            os.replace(tmp, path)
    except OSError as exc:
        raise ValueError(
            f"a declared config delta could not be recorded at {path}: {exc}. "
            "A reason nobody can read is not a reason, so this refuses rather than "
            "running with the declaration lost"
        ) from exc


# ---- A case derived from production RUNS production's configuration ----------------
#
# A case staged from another case's namelist and deck inherits that case's choices (a thermal solver
# off and a uniform rate factor, say, where production runs thermal on with a temperature-based rate
# factor), and behaviour that comes from one inherited line is then chased as if it were the
# model's. So a derived case declares its production parent (`derivation.jaxmali`), the staging
# builds it from the parent's `namelist.landice` and `albany_input.yaml` replacing only the case's
# data, and an undeclared departure from the parent's namelist or deck refuses, at staging and at
# `Model.from_case`, exactly as `refuse_config_delta` refuses a run's rewrite of its case, with the
# same census. A declared departure is reasoned, recorded and gated.
#
# The data half, named: the run length and the restart bookkeeping (`&time_management`'s
# start/stop/duration, `config_do_restart`, the restart stamp), `&io`, `&decomposition`, `&debug`
# and every analysis member (`&AM_*`: output, and a region mask is a file on the parent's mesh); the
# streams, the grid, the forcing files and the partition are not namelist options. Everything else
# is the MODEL.
DERIVATION_FILENAME = "derivation.jaxmali"


_DERIVATION_DATA_SECTIONS = ("io", "decomposition", "debug")


_DERIVATION_DATA_KEYS = (
    "config_start_time",
    "config_stop_time",
    "config_run_duration",
    "config_do_restart",
    "config_restart_timestamp_name",
)


def namelist_options(text: str) -> dict:
    """A MALI namelist's options, as text, by section and key.

    ``{(section, key): value}`` of a MALI namelist's ``key = value`` lines, values as
    the stripped text (the comparison is textual — a derived case is a copy).

    Args:
        text: A MALI namelist's text.

    Returns:
        Each option's value as stripped text, by section and key.
    """
    out: dict = {}
    section = ""
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line or line == "/":
            continue
        if line.startswith("&"):
            section = line[1:].strip()
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            out[(section, key.strip())] = value.strip()
    return out


def deck_leaves(path: str) -> dict:
    """``{dotted path: value}`` of an Albany deck's leaves.

    ``{dotted path: value}`` of an Albany deck's leaves (YAML), so a departure is named by the key
    it sits under (``Problem.LandIce Viscosity.Flow Rate Type``).

    Args:
        path: The Albany deck's file.

    Returns:
        Each leaf's value, by its dotted path.
    """
    import yaml

    with open(path) as fh:
        doc = yaml.safe_load(fh) or {}
    out: dict = {}

    def walk(node: dict, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        else:
            out[prefix] = node

    walk(doc.get("ANONYMOUS", doc), "")
    return out


def namelist_text(case_dir: str) -> str:
    """A case's ``namelist.landice``, as text.

    Args:
        case_dir: The case's directory.

    Returns:
        The namelist's text.
    """
    with open(os.path.join(case_dir, "namelist.landice")) as fh:
        return fh.read()


def deck_text(case_dir: str) -> str:
    """A case's Albany deck (``albany_input.yaml``), as text.

    Args:
        case_dir: The case's directory.

    Returns:
        The deck's text.
    """
    with open(os.path.join(case_dir, "albany_input.yaml")) as fh:
        return fh.read()


def fo_namelist_value(nml: str, name: str, default: str) -> str:
    """One option's raw value as the FO readers take it.

    The text after ``=`` up to a blank or MALI's comment marker ``!``, quotes stripped; ``default``
    when the option is absent.

    Args:
        nml: A namelist's text.
        name: The option's name.
        default: The value where the option is absent.

    Returns:
        The option's raw value.
    """
    m = re.search(rf"{name}\s*=\s*([^\s!]+)", nml)
    return m.group(1).strip("'\"") if m else default


def deck_value(deck: str, name: str, default: float) -> float:
    """The first ``<name>: <number>`` in an Albany deck's text; ``default`` when absent.

    The deck overrides the interface's defaults (MISMIP+ declares the protocol A = 6.338e-25 in its
    Viscosity sublist).

    Args:
        deck: An Albany deck's text.
        name: The leaf's name.
        default: The value where it is absent.

    Returns:
        The leaf's number.
    """
    m = re.search(rf"{re.escape(name)}:\s*([-+0-9.eE]+)", deck)
    return float(m.group(1)) if m else default


def deck_value_str(deck: str, name: str, default: str) -> str:
    """The first ``<name>: <words>`` in an Albany deck's text; ``default`` when absent.

    Args:
        deck: An Albany deck's text.
        name: The leaf's name.
        default: The value where it is absent.

    Returns:
        The leaf's words.
    """
    m = re.search(rf"{re.escape(name)}:\s*'?([A-Za-z][A-Za-z ]*[A-Za-z])'?", deck)
    return m.group(1) if m else default


def derivation_from_template(template_dir: str) -> "dict | None":
    """A case's derivation from its production parent, or None.

    ``derivation.jaxmali`` -> ``{"production_parent": <abs path>, "departures":
    {key: reason}}``, or ``None`` when the case declares no parent. A departure key is
    a namelist option name or ``deck:<dotted path>``; its value is the reason. A parent the
    data tree has moved from is found beside the case (`_moved_parent`).

    Args:
        template_dir: The case directory.

    Returns:
        The production parent's path and the declared departures, or None.

    Raises:
        ValueError: If ``derivation.jaxmali`` names no production parent or carries an unknown key.
    """
    path = os.path.join(template_dir, DERIVATION_FILENAME)
    if not os.path.exists(path):
        return None
    parent = None
    departures: dict = {}
    for raw in open(path).read().splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = (s.strip() for s in line.split("=", 1))
        if key == "production_parent":
            parent = value
        elif key.startswith("departure."):
            departures[key[len("departure.") :]] = value
        else:
            raise ValueError(
                f"{path}: unknown key {key!r} — the derivation file carries "
                "`production_parent = <case dir>` and `departure.<option> = <reason>` lines"
            )
    if parent is None:
        raise ValueError(f"{path}: no `production_parent = <case dir>` line")
    parent = parent if os.path.isabs(parent) else os.path.join(template_dir, parent)
    if not os.path.isdir(parent):
        parent = _moved_parent(parent, template_dir, path)
    return {"production_parent": os.path.abspath(parent), "departures": departures}


def _beside_the_case(
    recorded: str, case_dir: str, kind: Callable[[str], bool]
) -> tuple[str, list[str]]:
    """Find a path recorded at staging where the data tree no longer sits where it did.

    Read at another data root, the path is the one that holds the same trailing components under
    one of the case's own ancestors: the longest such tail, of at least two components.

    Args:
        recorded: The path as it was recorded when the case was staged.
        case_dir: The case's directory.
        kind: What the path must be, `os.path.isdir` or `os.path.isfile`.

    Returns:
        The longest tail that names a path of the kind, and the paths it names (one per real
        path); an empty tail and no path when none does.
    """
    parts = [p for p in os.path.normpath(recorded).split(os.sep) if p]
    ancestors = [os.path.abspath(case_dir)]
    while os.path.dirname(ancestors[-1]) != ancestors[-1]:
        ancestors.append(os.path.dirname(ancestors[-1]))
    for k in range(len(parts), 1, -1):
        tail = os.path.join(*parts[-k:])
        found: dict = {}
        for here in ancestors:
            candidate = os.path.join(here, tail)
            if kind(candidate):
                found.setdefault(os.path.realpath(candidate), candidate)
        if found:
            return tail, list(found.values())
    return "", []


def _moved_parent(parent: str, case_dir: str, path: str) -> str:
    """Find a derivation's parent where the data tree no longer sits at the path it names.

    A derivation names its parent by the path the tree had when the case was staged. Read at
    another data root, the parent is the directory `_beside_the_case` finds, and the longest tail
    must name one directory.

    Args:
        parent: The parent's path as the derivation names it, which is not a directory.
        case_dir: The case's directory.
        path: The derivation file, for the refusals.

    Returns:
        The parent's directory.

    Raises:
        ValueError: When no tail names a directory, or the longest names more than one.
    """
    tail, found = _beside_the_case(parent, case_dir, os.path.isdir)
    if len(found) > 1:
        raise ValueError(
            f"{path}: production_parent {parent!r} is not a directory, and its tail {tail!r} "
            f"names more than one under the case's ancestors: {sorted(found)}"
        )
    if found:
        return found[0]
    raise ValueError(f"{path}: production_parent {parent!r} is not a directory")


def _identity_as_moved(recorded: dict | None, case_dir: str) -> dict | None:
    """Read a file identity recorded at staging where the data tree now sits.

    A recorded path that exists is compared as it stands. One that does not is the file
    `_beside_the_case` finds at its tail, when the longest tail names one; its size and record
    times are still compared as recorded.

    Args:
        recorded: The identity a lineage recorded (``path`` and the rest), or None.
        case_dir: The case's directory.

    Returns:
        The identity to compare with the file's own: as recorded, or with the path found.
    """
    if not recorded or os.path.exists(recorded["path"]):
        return recorded
    _, found = _beside_the_case(recorded["path"], case_dir, os.path.isfile)
    if len(found) != 1:
        return recorded
    return {**recorded, "path": os.path.realpath(found[0])}


def case_departures(
    case_dir: str, parent_dir: str, digests: "ForcingDigests | None" = None
) -> dict:
    """Every MODEL option on which ``case_dir`` departs from ``parent_dir``.

    The namelist outside the data half (``{option: (parent_value, case_value)}``, a value absent on
    one side reads ``None``) and the deck's leaves (``{"deck:<path>": (parent, case)}``).
    ``digests``: the forcing digests :func:`_forcing_departures` reads, computed beside the caller
    (:func:`forcing_digests_beside`); None computes them here.

    Args:
        case_dir: The case's directory.
        parent_dir: The parent case's directory.
        digests: The forcing digests computed beside the caller (``forcing_digests_beside``), or
            None to compute them here.

    Returns:
        Each departing option or deck leaf, with the parent's value and the case's.
    """
    nml_c = namelist_options(open(os.path.join(case_dir, "namelist.landice")).read())
    nml_p = namelist_options(open(os.path.join(parent_dir, "namelist.landice")).read())
    out: dict = {}
    for section, key in sorted(set(nml_c) | set(nml_p)):
        if section in _DERIVATION_DATA_SECTIONS or section.startswith("AM_"):
            continue
        if key in _DERIVATION_DATA_KEYS:
            continue
        a, b = nml_p.get((section, key)), nml_c.get((section, key))
        if a != b:
            out[key] = (a, b)
    deck_c = deck_leaves(os.path.join(case_dir, "albany_input.yaml"))
    deck_p = deck_leaves(os.path.join(parent_dir, "albany_input.yaml"))
    for leaf in sorted(set(deck_c) | set(deck_p)):
        a, b = deck_p.get(leaf), deck_c.get(leaf)
        if a != b:
            out[f"deck:{leaf}"] = (a, b)
    # The FO modes are MODEL options too: each is a declared variant that changes which model this
    # is (`FO_MODES`' own note), so a case that selects one where its parent does not departs from
    # production and must say so: keyed `jaxmali:<mode>`, absent keys at their defaults on both
    # sides. The derivative spellings change no physics and are not compared. A reference parent's
    # side carries its MALI build's modes (`reference_build`): a case of a reference at another
    # build's value departs from it.
    _mode_and_level_departures(case_dir, out, parent_dir)
    # The forcing is configuration too: a case derived from a parent that records its forcing
    # (`FORCING_LINEAGE_FILENAME`) departs on every forcing field read on another record grid, read
    # on one side only, or whose content is not the parent's at the case's cells and records. A
    # parent that records nothing keeps the comparison it had: its cases' forcing is another mesh's,
    # and their departures were declared against its namelist and deck alone.
    if os.path.exists(os.path.join(parent_dir, FORCING_LINEAGE_FILENAME)):
        out.update(_forcing_departures(case_dir, parent_dir, digests))
    return out


def _mode_and_level_departures(case_dir: str, out: dict, parent_dir: str) -> None:
    """Record where a derived case's FO modes and vertical levels depart from its parent's.

    The modes as each case's ``namelist.jaxmali`` reads them (the parent's as its reference ran),
    and the grid's ``layerThicknessFractions`` where both grids are readable: a source case's choice
    of levels rides into a derived case like any other departure.

    Args:
        case_dir: The derived case.
        out: The departures, ``{key: (the parent's, the case's)}``, added to.
        parent_dir: Its parent.
    """
    mc = fo_modes_from_template(case_dir)
    mp = fo_modes_from_template(parent_dir)
    for key in sorted(FO_MODES):
        if mc[key] != mp[key]:
            out[f"jaxmali:{key}"] = (mp[key], mc[key])
    # The vertical structure is configuration too: it lives in the grid's `layerThicknessFractions`,
    # and a source case's choice of levels rides into a derived case like any other departure.
    # Compared when both grids are readable.
    gc, gp = (os.path.join(d, "landice_grid.nc") for d in (case_dir, parent_dir))
    if os.path.exists(gc) and os.path.exists(gp):
        import numpy as np
        from netCDF4 import Dataset

        with Dataset(gc) as c, Dataset(gp) as p:
            fc = [round(float(x), 6) for x in np.asarray(c["layerThicknessFractions"][:]).ravel()]
            fp = [round(float(x), 6) for x in np.asarray(p["layerThicknessFractions"][:]).ravel()]
        if fc != fp:
            out["grid:layerThicknessFractions"] = (fp, fc)


# ---- The forcing half of a derivation ------------------------------------------------------------
# a reference's record of its forcing, and a derived case's lineage against its parent's
FORCING_LINEAGE_FILENAME = "forcing.jaxmali.json"


#: a directory that is a MALI reference configuration carries this file: its name (``name =``) and
#: the MALI build its outputs are MALI's at (``mali_build =``, the abbreviated commit its outputs'
#: `git_version` names, ``v...-g<sha>``)
REFERENCE_MARKER_FILENAME = "reference.jaxmali"


#: a case staged with a reference's forcing carries this file, the staging's record of that forcing
FORCING_MANIFEST_FILENAME = "forcing_manifest.json"


#: the input streams that are the data half: the grid and the restart are the state, and
#: `regionsInput` is the regional analysis member's region mask (an `&AM_*` file)
_DERIVATION_DATA_STREAMS = ("input", "restart", "regionsInput")


def _reference_mark(directory: str) -> "dict | None":
    """The name and MALI build a directory's `REFERENCE_MARKER_FILENAME` declares.

    Args:
        directory: A directory on a case's chain of parents.

    Returns:
        ``{"name", "mali_build"}``, each None where the marker does not declare it, or None where
        the directory carries no marker.
    """
    mark = os.path.join(directory, REFERENCE_MARKER_FILENAME)
    if not os.path.exists(mark):
        return None
    with open(mark) as fh:
        text = fh.read()
    found = {k: re.search(rf"^{k}\s*=\s*(\S+)", text, re.M) for k in ("name", "mali_build")}
    return {k: m.group(1) if m else None for k, m in found.items()}


def reference_build(case_dir: str) -> "dict | None":
    """The reference build a case's chain of declared parents reaches.

    ``{"reference", "dir", "mali_build"}`` for the first directory on the chain whose marker
    declares a MALI build (the case itself included), or None where the chain reaches none (a case
    whose MALI is the container's). The build is what a MALI run's output is held to.

    Args:
        case_dir: The case's directory.

    Returns:
        The reference's name, its directory and its build, or None.
    """
    seen, here = [], cast("str | None", case_dir)
    while here is not None and here not in seen:
        seen.append(here)
        mark = _reference_mark(here)
        if mark is not None and mark["mali_build"] is not None:
            return {"reference": mark["name"], "dir": here, "mali_build": mark["mali_build"]}
        d = derivation_from_template(here)
        here = None if d is None else d["production_parent"]
    return None


def resolution_report(modes: dict, performance: "dict | None" = None) -> str:
    """A case's resolved configuration under the registry's three headings.

    1. MALI's configuration: the case's own MALI files, read as MALI reads them.
    2. The declared variants: each value, with MALI's beside it where it departs, the experimental
       ones marked.
    3. The performance options as the process resolved them: ``performance`` is the operator
       configuration (`solver.factory.operator_configuration`), None off the FO backend.

    Output only: the run prints it, and nothing reads it back.

    Args:
        modes: The resolved FO modes.
        performance: The resolved performance options, or None.

    Returns:
        The report's text.
    """
    out = ["  RESOLUTION  1. MALI's configuration"]
    out.append("    namelist.landice, streams.landice and albany_input.yaml, as MALI reads them")
    out.append("  RESOLUTION  2. declared variants")
    for k, e in FO_MODES.items():
        if e["kind"] != "variant":
            continue
        departs = "" if modes[k] == e["mali"] else f"  departs; MALI's is {e['mali']}"
        marked = "  [experimental]" if e.get("experimental") else ""
        out.append(f"    {k} = {modes[k]}{departs}{marked}")
    out.append("  RESOLUTION  3. performance options")
    if performance is None:
        out.append("    none: the backend is not FO")
    else:
        out += [f"    {k} = {v}" for k, v in performance.items()]
    return "\n".join(out)


def _record_grid(stream: "InputStream", start_time: str) -> str:
    """A forcing stream's RECORD grid.

    ``initial_only``, or its interval with the phase of its reference time modulo the interval (MPAS
    anchors an absent reference at the start, `xml_stream_parser.c:1323-1328`). A monthly grid's
    phase is the day and time, a yearly one's the month, day and time; any other interval keeps the
    whole reference.

    Args:
        stream: The input stream.
        start_time: The run's ``config_start_time``.

    Returns:
        The stream's interval and phase, ``initial_only``, or ``absent``.
    """
    iv = stream.input_interval
    if iv in ("initial_only", "none", "final_only", ""):
        return iv or "absent"
    ref = (stream.reference_time or start_time).strip("'\"")
    m = re.fullmatch(r"(\d+)-(\d+)-(\d+)_(\d+):(\d+):(\d+)", iv)
    if m and ref and re.fullmatch(r"\d+-\d+-\d+_\d+:\d+:\d+", ref):
        y, mo, d = (int(x) for x in m.groups()[:3])
        clock = tuple(int(x) for x in m.groups()[3:])
        if not any(clock):
            if y > 0 and mo == 0 and d == 0:
                return f"{iv}@{ref.split('-', 1)[1]}"
            if y == 0 and mo > 0 and d == 0:
                return f"{iv}@{ref.split('-', 2)[2]}"
    return f"{iv}@{ref}"


def _forcing_reads(case_dir: str) -> dict:
    """The stream and record grid MALI reads each forcing field from.

    ``{field: (InputStream | None, record grid)}`` over :data:`FORCING_FIELDS`: the stream MALI
    reads each field from and its record grid, ``None`` / ``"grid"`` for a field read from the
    grid's state (the data half).

    Args:
        case_dir: The case's directory.

    Returns:
        Each forcing field's stream and record grid, by field.
    """
    nml = namelist_options(open(os.path.join(case_dir, "namelist.landice")).read())
    start = nml.get(("time_management", "config_start_time"), "")
    streams = streams_from_template(case_dir)["__forcing_streams__"]
    out: dict = {}
    for var in FORCING_FIELDS:
        st = forcing_stream_for(streams, var)
        if st is None or st.name in _DERIVATION_DATA_STREAMS:
            out[var] = (None, "grid")
        else:
            out[var] = (st, _record_grid(st, start))
    return out


def forcing_digest(path: str, var: str) -> str:
    """sha256 of one forcing field as a model reads it.

    Its name, dimensions and shape, its record times (``xtime``, when the file has them) and its
    values as little-endian float64, record by record.

    Args:
        path: A forcing file.
        var: The forcing field's variable name.

    Returns:
        The field's sha256, as hex.
    """
    import hashlib

    import numpy as np
    from netCDF4 import Dataset

    h = hashlib.sha256()
    with Dataset(path) as d:
        d.set_auto_mask(False)
        v = d[var]
        h.update(f"{var}|{v.dimensions}|{v.shape}".encode())
        if "xtime" in d.variables and v.dimensions and v.dimensions[0] == "Time":
            for row in np.asarray(d["xtime"][:]):
                h.update(row.tobytes().rstrip(b"\x00 "))
        if v.ndim and v.dimensions[0] == "Time":
            for k in range(v.shape[0]):
                h.update(np.ascontiguousarray(v[k], dtype="<f8").tobytes())
        else:
            h.update(np.ascontiguousarray(v[...], dtype="<f8").tobytes())
    return h.hexdigest()


def forcing_identity(path: str) -> dict:
    """A forcing file identified by file.

    Its real path, its size and its record times (``xtime``: their count, first and last, and their
    sha256). No field's value is read.

    Args:
        path: A forcing file.

    Returns:
        The file's real path, size and record-time digest.
    """
    import hashlib

    import numpy as np
    from netCDF4 import Dataset

    real = os.path.realpath(path)
    out = {"path": real, "size": os.path.getsize(real)}
    with Dataset(real) as d:
        if "xtime" in d.variables:
            rows = [r.tobytes().rstrip(b"\x00 ") for r in np.asarray(d["xtime"][:])]
            out["records"] = len(rows)
            out["first"] = rows[0].decode() if rows else None
            out["last"] = rows[-1].decode() if rows else None
            out["xtime sha256"] = hashlib.sha256(b"\n".join(rows)).hexdigest()
    return out


def _grid_identity(case_dir: str) -> dict:
    g = os.path.realpath(streams_from_template(case_dir)["input"])
    return {"path": g, "size": os.path.getsize(g)}


def _lineage(case_dir: str) -> dict:
    path = os.path.join(case_dir, FORCING_LINEAGE_FILENAME)
    if not os.path.exists(path):
        return {}
    import json

    with open(path) as fh:
        return json.load(fh)


def _forcing_checks(case_dir: str, parent_dir: str) -> list:
    """The forcing departure checks, one per forcing field.

    :func:`_forcing_departures`' decisions in its order, one
    ``(var, (parent grid, case grid), check)`` per field of :data:`FORCING_FIELDS`. ``check`` is
    None for a field not read from a forcing stream on both sides, the reason for a content
    departure the lineage decides, or ``(path, sha256)`` where the content stands on the case's file
    still being the one its lineage verified, which only its digest can say.

    A lineage identified by file (``by = file``) is decided here, with no digest and no value read:
    a field read from another file than the parent's is a content departure; one read from the
    parent's own file, on the parent's cells in order, is not; and a case or parent file, or a grid,
    that is not the one the lineage identified is a ``forcing:<field>:identity`` departure, which no
    case declares (``check`` a dict: its ``identity`` reason and its ``content`` decision). A path
    the data tree has moved from is read where it now sits (`_identity_as_moved`).

    Args:
        case_dir: The case's directory.
        parent_dir: The parent case's directory.

    Returns:
        Each forcing field's grids and check, in order.
    """
    lineage_reads = _lineage_reads(case_dir, parent_dir)
    if lineage_reads.by_file:
        cells = lineage_reads.doc.get("cells", {})
        same_cells = bool(cells.get("the parent's, in order"))
        grids_now = [_grid_identity(case_dir), _grid_identity(parent_dir)]
        grids_moved = grids_now != [
            _identity_as_moved(cells.get(g), case_dir) for g in ("grid", "parent grid")
        ]
    rows = []
    for var in sorted(FORCING_FIELDS):
        (sc, gc), (sp, gp) = lineage_reads.rc[var], lineage_reads.rp[var]
        check: "str | dict | tuple | None" = None
        if sc is not None and sp is not None and lineage_reads.by_file:
            e = lineage_reads.lin.get(var)
            if e is None:
                check = "no lineage: the case's file was never identified against the parent's"
            else:
                moved = [
                    who
                    for who, p, want in (
                        ("the case's", sc.path, e.get("identity")),
                        ("the parent's", sp.path, e.get("parent identity")),
                    )
                    if forcing_identity(p) != _identity_as_moved(want, case_dir)
                ]
                if grids_moved:
                    moved.append("a grid")
                if not e.get("same file"):
                    check = (
                        f"read from {e.get('file')}, not the parent's file (the lineage "
                        "identifies forcing by file)"
                    )
                elif not same_cells:
                    check = "the parent's file, on cells that are not the parent's in order"
                if moved:
                    check = {
                        "identity": f"{' and '.join(moved)} file is not the one the lineage "
                        "identified",
                        "content": check,
                    }
        elif sc is not None and sp is not None:
            e, pe = lineage_reads.lin.get(var), lineage_reads.plin.get(var)
            check = _lineage_check(e, pe, sc)
        rows.append((var, (gp, gc), check))
    return rows


def _lineage_reads(case_dir: str, parent_dir: str) -> types.SimpleNamespace:
    """Read a derived case's and its parent's forcing reads and lineages.

    Args:
        case_dir: The derived case.
        parent_dir: Its parent.

    Returns:
        ``rc`` and ``rp``, the two cases' forcing reads; ``doc``, the case's lineage; ``lin`` and
        ``plin``, the case's and the parent's lineage entries by field; ``by_file``, whether the
        case's lineage is by the files' identities.
    """
    rc, rp = _forcing_reads(case_dir), _forcing_reads(parent_dir)
    doc = _lineage(case_dir)
    lin = doc.get("variables", {})
    plin = _lineage(parent_dir).get("variables", {})
    by_file = doc.get("by") == "file"
    return types.SimpleNamespace(by_file=by_file, doc=doc, lin=lin, plin=plin, rc=rc, rp=rp)


def _lineage_check(e: "dict | None", pe: "dict | None", sc: InputStream) -> "str | tuple":
    """A forcing field's lineage check: why it does not hold, or the file and digest where it does.

    Args:
        e: The case's lineage entry for the field, or None.
        pe: The parent's, or None.
        sc: The case's stream of the field.

    Returns:
        The reason the field's content is not the parent's as recorded, or ``(file, sha256)``.
    """
    if e is None:
        check: "str | tuple" = "no lineage: the case's content was never compared with the parent's"
    elif pe is None:
        check = "the parent records no digest of it"
    elif int(e.get("differ", -1)) != 0:
        check = f"{e.get('differ')} of {e.get('compared')} values differ from the parent's"
    elif e.get("parent_sha256") != pe.get("sha256"):
        check = "compared with another parent file than the parent records"
    else:
        check = (sc.path, e.get("sha256"))
    return check


def _forcing_departures(
    case_dir: str, parent_dir: str, digests: "ForcingDigests | None" = None
) -> dict:
    """The forcing keys of :func:`case_departures`.

    ``forcing:<field>`` where the record grid differs or one side does not read it from a forcing
    stream, and ``forcing:<field>:content`` where the case's file is not the parent's content: the
    lineage (`verify_forcing_lineage`, at staging) absent, its values differing from the parent's,
    its parent digest not the one the parent records, or the case's file changed since (its digest
    recomputed here, or by ``digests``' child beside the caller: :func:`forcing_digests_beside`). A
    lineage identified by file reads no digest: ``forcing:<field>:content`` where the case reads
    another file than the parent's, and ``forcing:<field>:identity`` where a file or grid is not the
    one it identified (:func:`_forcing_checks`).

    Args:
        case_dir: The case's directory.
        parent_dir: The parent case's directory.
        digests: The forcing digests computed beside the caller (``forcing_digests_beside``), or
            None to compute them here.

    Returns:
        Each forcing departure, with the parent's and the case's.
    """
    out: dict = {}
    for var, (gp, gc), check in _forcing_checks(case_dir, parent_dir):
        if gc != gp:
            out[f"forcing:{var}"] = (gp, gc)
        if isinstance(check, dict):
            out[f"forcing:{var}:identity"] = ("the lineage's", check["identity"])
            check = check["content"]
        if check is None:
            continue
        if isinstance(check, tuple):
            path, sha = check
            got = forcing_digest(path, var) if digests is None else digests.digest(path, var)
            if got == sha:
                continue
            check = "the case's file changed since its lineage was verified"
        out[f"forcing:{var}:content"] = ("the parent's", check)
    return out


#: what a launcher hands an MPI rank; the digests' child is no rank and reads none of it
_RANK_ENVIRONMENT = (
    "PMI_",
    "PMIX_",
    "HYDRA_",
    "MPIR_",
    "OMPI_",
    "MPI_LOCALNRANKS",
    "MPI_LOCALRANKID",
)


#: the child: :func:`forcing_digest` on each ``[path, var]`` of argv[1], at nice 19, one JSON line
_DIGEST_CHILD = (
    "import json, os, sys\n"
    "os.setpriority(os.PRIO_PROCESS, 0, 19)\n"
    "from jaxmali.core.config import forcing_digest\n"
    "print(json.dumps([forcing_digest(p, v) for p, v in json.loads(sys.argv[1])]))\n"
)


class ForcingDigests:
    """The forcing digests a derived case's departure check reads.

    The forcing digests a derived case's departure check reads, computed in a child process
    beside the caller. On a 4 km case the check digests GBs of forcing (the 3-D thermal forcing the
    largest), seconds of ``Model.from_case`` on rank 0 at every rank count, mostly netCDF reads.
    ``Model.from_case`` starts them where its refusal stood and reads them in the refusal at its
    end, so the reads run beside the geometry builds.

    The child runs :func:`forcing_digest` itself, from the parent's own ``jaxmali`` (its ``src`` put
    first on ``PYTHONPATH``), with no MPI rank's environment and at nice 19. A field it was not
    handed is digested in the caller, never matched to another, and a child that fails raises: a
    digest that cannot be computed is never assumed.
    """

    def __init__(self, items: list) -> None:
        """Start the child process that digests ``items``.

        Args:
            items: The ``(path, var)`` pairs to digest.
        """
        import json
        import subprocess
        import sys

        import jaxmali

        self.items = [(str(p), str(v)) for p, v in items]
        self._values: dict | None = None
        src = os.path.dirname(os.path.dirname(os.path.abspath(jaxmali.__file__)))
        env = {k: v for k, v in os.environ.items() if not k.startswith(_RANK_ENVIRONMENT)}
        env["PYTHONPATH"] = os.pathsep.join([src, *filter(None, [env.get("PYTHONPATH")])])
        self._proc = subprocess.Popen(
            [sys.executable, "-P", "-c", _DIGEST_CHILD, json.dumps(self.items)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
        )

    def digest(self, path: str, var: str) -> str:
        """``forcing_digest(path, var)``: the child's, waited for on the first call.

        Args:
            path: A forcing file.
            var: The forcing field's variable name.

        Returns:
            The field's sha256, as hex.

        Raises:
            RuntimeError: If the child process failed.
        """
        if (path, var) not in self.items:
            return forcing_digest(path, var)
        if self._values is None:
            import json

            out, err = self._proc.communicate()
            if self._proc.returncode != 0:
                raise RuntimeError(
                    f"the forcing digests' child failed (rc {self._proc.returncode}) on "
                    f"{self.items}:\n{err.strip()[-4000:]}"
                )
            self._values = dict(zip(self.items, json.loads(out.strip().splitlines()[-1])))
        return self._values[(path, var)]


def forcing_digests_beside(case_dir: str) -> ForcingDigests | None:
    """Starts the forcing digests :func:`refuse_undeclared_departures` will read for ``case_dir``.

    Starts the forcing digests :func:`refuse_undeclared_departures` will read for ``case_dir``
    (:class:`ForcingDigests`), or None where it reads none: a case with no production parent, a
    parent that records no forcing, no field whose content stands on its digest.

    Args:
        case_dir: The case's directory.

    Returns:
        The started digests, or None where none is read.
    """
    d = derivation_from_template(case_dir)
    if d is None:
        return None
    parent = d["production_parent"]
    if not os.path.exists(os.path.join(parent, FORCING_LINEAGE_FILENAME)):
        return None
    items = [
        (check[0], var)
        for var, _grids, check in _forcing_checks(case_dir, parent)
        if isinstance(check, tuple)
    ]
    return ForcingDigests(items) if items else None


def record_forcing_digests(reference_dir: str) -> dict:
    """A reference's own record.

    Every forcing field it reads from a forcing stream, with its file's digest, written to its
    `FORCING_LINEAGE_FILENAME`. Returns the record.

    Args:
        reference_dir: The reference case's directory.

    Returns:
        The record written.
    """
    import json

    rec = {}
    for var, (st, grid) in sorted(_forcing_reads(reference_dir).items()):
        if st is None:
            continue
        rec[var] = {
            "file": os.path.basename(st.path),
            "grid": grid,
            "sha256": forcing_digest(st.path, var),
        }
    doc = {"parent": None, "variables": rec}
    path = os.path.join(reference_dir, FORCING_LINEAGE_FILENAME)
    with open(path + ".new", "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(path + ".new", path)
    return doc


def verify_forcing_lineage(case_dir: str, by: str = "content") -> dict:
    """Compare a derived case's forcing fields with its parent's, value for value.

    At staging: every forcing field the case and its parent both read from a forcing stream,
    compared value for value with the parent's file at the case's cells (matched by ``xCell`` /
    ``yCell`` between the two grids, bitwise) and records (matched by ``xtime``), and the result
    written as the case's lineage with the case file's digest and the parent file's. A record at a
    time the parent has none counts every value of it as differing (an experiment's forcing can run
    past its parent's years). It refuses nothing itself: a field that differs carries its count, and
    :func:`refuse_undeclared_departures` refuses it unless the case declares it. Returns the
    lineage.

    ``by = "file"`` identifies the forcing by file and reads no forcing value: each field's file and
    the parent's, by :func:`forcing_identity` (real path, size, record times), whether they are the
    same file, and whether the case's cells are the parent's in order (the two grids' ``xCell`` /
    ``yCell``, bitwise). A field read from the parent's own file on the parent's cells is the
    parent's content by construction; one read from another file is a content departure, its values
    never compared. :func:`_forcing_checks` decides from it, again reading no value.

    Args:
        case_dir: The case's directory.
        by: ``'content'`` (value for value) or ``'file'`` (by the file's identity).

    Returns:
        The lineage written.

    Raises:
        ValueError: If ``by`` is neither, the case declares no parent, or a field's dimensions,
            shape or cells do not match the parent's.
    """
    lineage_pair = _lineage_pair(by, case_dir)
    if by == "file":
        doc = _lineage_by_file(
            case_dir, lineage_pair.parent, lineage_pair.rc, lineage_pair.rp, lineage_pair.xy
        )
        return doc
    cells = _parent_cells(case_dir, lineage_pair.xy)
    rec: dict = {}
    for var in sorted(FORCING_FIELDS):
        (sc, _), (sp, _) = lineage_pair.rc[var], lineage_pair.rp[var]
        if sc is None or sp is None:
            continue
        _compare_field(case_dir, cells, lineage_pair, rec, sc, sp, var)
    doc = {"parent": lineage_pair.parent, "variables": rec}
    _write_lineage(case_dir, doc)
    return doc


def _compare_field(
    case_dir: str,
    cells: "np.ndarray",
    lineage_pair: types.SimpleNamespace,
    rec: dict,
    sc: InputStream,
    sp: InputStream,
    var: str,
) -> None:
    """Compare one forcing field's values with the parent's, record by record, at the case's cells.

    Records are matched by ``xtime``; a record at a time the parent has none counts every value of
    it as differing.

    Args:
        case_dir: The derived case.
        cells: The parent's cell of each of the case's cells.
        lineage_pair: The two cases' reads, the parent's lineage entries among them.
        rec: The lineage's entries by field, the field's written here.
        sc: The case's stream of the field.
        sp: The parent's.
        var: The field.

    Raises:
        ValueError: Where the field's dimensions or a record's shape differ from the parent's.
    """
    import numpy as np
    from netCDF4 import Dataset

    differ = compared = 0
    with Dataset(sc.path) as fc, Dataset(sp.path) as fp:
        fc.set_auto_mask(False)
        fp.set_auto_mask(False)
        vc, vp = fc[var], fp[var]
        if vc.dimensions != vp.dimensions:
            raise ValueError(
                f"{case_dir}: {var} is {vc.dimensions} here, {vp.dimensions} on the parent"
            )
        ax = vc.dimensions.index("nCells") if "nCells" in vc.dimensions else None
        timed = bool(vc.dimensions) and vc.dimensions[0] == "Time"
        if timed:
            tc = [r.tobytes().rstrip(b"\x00 ").decode() for r in np.asarray(fc["xtime"][:])]
            tp = [r.tobytes().rstrip(b"\x00 ").decode() for r in np.asarray(fp["xtime"][:])]
            pairs: list = [(k, tp.index(t)) for k, t in enumerate(tc) if t in tp]
            # a record at a time the parent has none (an experiment's forcing past the parent's
            # years): its every value differs from the parent's content
            absent = [k for k, t in enumerate(tc) if t not in tp]
            n_rec = int(np.prod(vc.shape[1:], dtype=np.int64))
            differ += n_rec * len(absent)
            compared += n_rec * len(absent)
        else:
            pairs = [(None, None)]
            absent = []
        for k, j in pairs:
            a = np.asarray(vc[k] if timed else vc[...], dtype="<f8")
            b = np.asarray(vp[j] if timed else vp[...], dtype="<f8")
            if ax is not None:
                b = np.take(b, cells, axis=ax - (1 if timed else 0))
            if a.shape != b.shape:
                raise ValueError(
                    f"{case_dir}: {var} has shape {a.shape} against the parent's {b.shape}"
                )
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            differ += int(a.size - same.sum())
            compared += int(a.size)
    rec[var] = {
        "file": os.path.basename(sc.path),
        "sha256": forcing_digest(sc.path, var),
        "parent_file": os.path.realpath(sp.path),
        "parent_sha256": (lineage_pair.plin.get(var) or {}).get("sha256"),
        "differ": differ,
        "compared": compared,
        **({"records the parent lacks": len(absent)} if absent else {}),
    }


def _lineage_pair(by: str, case_dir: str) -> types.SimpleNamespace:
    """Read a derived case's parent, both cases' forcing reads and both grids' cell coordinates.

    Args:
        by: ``'content'`` or ``'file'``.
        case_dir: The derived case.

    Returns:
        ``parent``; ``plin``, the parent's lineage entries by field; ``rc`` and ``rp``, the two
        cases' forcing reads; ``xy``, each grid's ``(xCell, yCell)``, the case's first.

    Raises:
        ValueError: Where ``by`` is neither, or the case declares no parent.
    """
    import numpy as np
    from netCDF4 import Dataset

    if by not in ("content", "file"):
        raise ValueError(f"a lineage is by content or by file, not {by!r}")
    d = derivation_from_template(case_dir)
    if d is None:
        raise ValueError(f"{case_dir} declares no parent: a lineage is against one")
    parent = d["production_parent"]
    rc, rp = _forcing_reads(case_dir), _forcing_reads(parent)
    plin = _lineage(parent).get("variables", {})
    grids = [streams_from_template(x)["input"] for x in (case_dir, parent)]
    xy = []
    for g in grids:
        with Dataset(g) as ds:
            xy.append((np.asarray(ds["xCell"][:]), np.asarray(ds["yCell"][:])))
    return types.SimpleNamespace(parent=parent, plin=plin, rc=rc, rp=rp, xy=xy)


def _lineage_by_file(case_dir: str, parent: str, rc: dict, rp: dict, xy: list) -> dict:
    """Write a derived case's lineage by the files' identities rather than their values.

    Each forcing field's file and its parent's, by identity, and whether the case's grid holds the
    parent's cells in order.

    Args:
        case_dir: The derived case.
        parent: Its parent.
        rc: The case's forcing reads.
        rp: The parent's.
        xy: Each grid's ``(xCell, yCell)``, the case's first.

    Returns:
        The lineage.
    """
    import json

    import numpy as np

    rec = {}
    for var in sorted(FORCING_FIELDS):
        (sc, _), (sp, _) = rc[var], rp[var]
        if sc is None or sp is None:
            continue
        ic, ip = forcing_identity(sc.path), forcing_identity(sp.path)
        rec[var] = {
            "file": os.path.basename(sc.path),
            "identity": ic,
            "parent_file": ip["path"],
            "parent identity": ip,
            "same file": ic["path"] == ip["path"],
        }
    same = all(a.shape == b.shape and np.array_equal(a, b) for a, b in zip(*xy))
    doc = {
        "parent": parent,
        "by": "file",
        "cells": {
            "grid": _grid_identity(case_dir),
            "parent grid": _grid_identity(parent),
            "the parent's, in order": bool(same),
        },
        "variables": rec,
    }
    path = os.path.join(case_dir, FORCING_LINEAGE_FILENAME)
    with open(path + ".new", "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(path + ".new", path)
    return doc


def _parent_cells(case_dir: str, xy: list) -> "np.ndarray":
    """Map a derived case's cells to its parent's by their coordinates.

    Args:
        case_dir: The derived case.
        xy: Each grid's ``(xCell, yCell)``, the case's first.

    Returns:
        The parent's cell of each of the case's cells.

    Raises:
        ValueError: Where a cell of the case is not on the parent's mesh.
    """
    import numpy as np

    index = {(a, b): i for i, (a, b) in enumerate(zip(*xy[1]))}
    missing = [i for i, ab in enumerate(zip(*xy[0])) if ab not in index]
    if missing:
        raise ValueError(
            f"{case_dir}: {len(missing)} of its cells are not on its parent's mesh — a forcing "
            "lineage maps cells by their coordinates"
        )
    cells = np.array([index[ab] for ab in zip(*xy[0])])
    return cells


def _write_lineage(case_dir: str, doc: dict) -> None:
    """Write a case's lineage file, through a temporary file beside it.

    Args:
        case_dir: The case.
        doc: The lineage.
    """
    import json

    path = os.path.join(case_dir, FORCING_LINEAGE_FILENAME)
    with open(path + ".new", "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(path + ".new", path)


def refuse_unreferenced_case(case_dir: str) -> "str | None":
    """A case staged with a reference's forcing derives from a reference configuration.

    A case carrying `FORCING_MANIFEST_FILENAME` is refused unless its chain of declared parents
    reaches a directory whose `REFERENCE_MARKER_FILENAME` declares a MALI build. Returns that
    directory (``None`` for a case without the manifest).

    Args:
        case_dir: The case's directory.

    Returns:
        The reference's directory, or None for a case without the manifest.

    Raises:
        ValueError: If the case carries the manifest and its parents never reach a reference.
    """
    if not os.path.exists(os.path.join(case_dir, FORCING_MANIFEST_FILENAME)):
        return None
    found = reference_build(case_dir)
    if found is not None:
        return found["dir"]
    raise ValueError(
        f"CASE REFUSED: {case_dir} carries a reference's forcing ({FORCING_MANIFEST_FILENAME}) "
        "and its parents never reach a reference configuration (a "
        f"`{REFERENCE_MARKER_FILENAME}` declaring a MALI build). A case derives from its "
        "reference, so an option of the reference it does not run, or a forcing convention it "
        "changes, is a declared departure."
    )


def refuse_undeclared_departures(
    case_dir: str, *, census_dir: str, digests: ForcingDigests | None = None
) -> dict:
    """Refuse a derived case whose options depart from its parent's undeclared.

    The case-level `refuse_config_delta`: a case that declares a production parent must match the
    parent's namelist and deck on every model option, or declare each departure with a reason, which
    is then recorded in the census and the case proceeds. A departure declared that is not there is
    refused too (a stale reason is not a reason). A case with no derivation file is its own
    configuration (a MALI-suite case, a bundle) and this is a no-op. Returns the departures.
    ``digests``: the forcing digests started beside the caller (:func:`forcing_digests_beside`).

    Args:
        case_dir: The case's directory.
        census_dir: The directory the run's census is written to.
        digests: The forcing digests computed beside the caller (``forcing_digests_beside``), or
            None to compute them here.

    Returns:
        The declared departures, or an empty dict.

    Raises:
        ValueError: If a departure is undeclared, or a declared one is not there.
    """
    d = derivation_from_template(case_dir)
    if d is None:
        return {}
    dep = case_departures(case_dir, d["production_parent"], digests)
    undeclared = sorted(k for k in dep if k not in d["departures"])
    stale = sorted(k for k in d["departures"] if k not in dep)
    if undeclared or stale:
        lines = [f"    {k}: parent {dep[k][0]!r} -> case {dep[k][1]!r}" for k in undeclared]
        raise ValueError(
            f"DERIVED CASE REFUSED: {case_dir} declares production parent "
            f"{d['production_parent']} and departs from its configuration without a "
            f"reason on {undeclared}"
            + (f"; declares departures that are not there: {stale}" if stale else "")
            + ".\n"
            + "\n".join(lines)
            + "\nA case derived from production runs production's configuration; a "
            "departure is declared in derivation.jaxmali (`departure.<option> = <reason>`), "
            "reasoned and gated — never inherited."
        )
    if dep:
        refuse_config_delta(
            dep,
            "; ".join(f"{k}: {d['departures'][k]}" for k in sorted(dep)),
            census_dir=census_dir,
        )
    return dep


# Fields: option -> value -> tuple of (operation, MALI citation, our callable,
# the module that must call it).
CONFIG_OBLIGATIONS: dict = {
    "config_thermal_solver": {
        "temperature": (
            (
                "the implicit vertical column solve (surface Dirichlet, "
                "floating-Dirichlet / PMP-Dirichlet / grounded-flux basal switch)",
                "mpas_li_thermal.F:1152-1172, matrix elements :2333-2368",
                "vertical_temperature_solve",
                "conservation/energy.py",
            ),
            (
                "per-layer horizontal advection of temperature as a tracer",
                "mpas_li_advection.F:421 (tracer_setup :1114), advection :560",
                "advect_layers",
                "conservation/energy.py",
            ),
            (
                "the mass balance applied to the LAYERED TRACER — new ice enters at "
                "surfaceTracers = min(surfaceAirTemperature, 0 degC) at the top and "
                "basalTracers = basalTemperature at the bottom; ablation eats layers "
                "and zeroes a fully melted layer's tracer. THE ONE THAT WAS MISSING",
                "mpas_li_advection.F:617, body :960-1092, tracers :991-998/:1041/:1262-1263",
                "apply_mass_balance_layers",
                "conservation/energy.py",
            ),
            (
                "the sigma remap back onto layerThicknessFractions, conserving h*T",
                "mpas_li_advection.F:698, body :1976-2125",
                "vertical_remap",
                "conservation/energy.py",
            ),
        ),
    },
    "config_thermal_calculate_bmb": {
        True: (
            (
                "the thermal solve's grounded melt reaching the MASS SOURCE — the "
                "resolver is composed and the composer's BMB closure sums its "
                "`thermal_bmb` with the floating law. (The grounded and drained terms "
                "are themselves combined in kg m^-2 s^-1 BEFORE the division by "
                "rho_ice, a defect gated separately by "
                "`test_the_drained_internal_melt_is_booked_the_way_MALI_books_it`.)",
                "mpas_li_thermal.F:2827-2853/:2942, combined "
                "mpas_li_advection.F:596, applied :1064",
                "temperature_process_from_config",
                "model.py",
            ),
        ),
    },
    "config_smb_source": {
        "file": (
            (
                "the SMB application mask — positive SMB zeroed over ice-free ocean, "
                "and over bare land under config_zero_sfcMassBalApplied_over_bare_land",
                "mpas_li_advection.F:969-981",
                "masked_surface_source",
                "conservation/mass.py",
            ),
        ),
    },
}


def namelist_value(text: str, key: str, default: "float | None" = None) -> float:
    """One option's value with the model's namelist semantics.

    Numbers parse as floats and Fortran logicals as bools (anything non-numeric compares against
    ``.true.``).

    Args:
        text: A namelist's text.
        key: The option's name.
        default: The value where the option is absent.

    Returns:
        The option's value: a float, a bool, or ``default``.
    """
    m = re.search(rf"{key}\s*=\s*(\S+)", text)
    if not m:
        return cast("float", default)
    v = m.group(1).strip("'\"")
    try:
        return float(v)
    except ValueError:
        return v == ".true."


def _raw_value(text: str, key: str, default: "_T") -> "str | _T":
    """The option's raw string.

    The option's raw string (quotes stripped): for values that are neither numbers nor logicals
    (interval strings, law names).

    Args:
        text: A namelist's text.
        key: The option's name.
        default: The value where the option is absent.

    Returns:
        The option's raw string.
    """
    m = re.search(rf"{key}\s*=\s*(\S+)", text)
    return m.group(1).strip("'\"") if m else default


_ABSOLUTE_STAMP = r"^\d{4,}-\d{2}-\d{2}_\d{2}:\d{2}:\d{2}$"


def _force_schedule(
    raw: str, start: str, stop: str, calendar: str
) -> "tuple[float | None, tuple[int, ...] | None, int | None]":
    """The force interval, its boundaries and the run's end on the case's calendar.

    ``(adaptive_force_interval [yr], adaptive_force_boundaries_s, run_end_s)`` from the force
    interval, the run's two instants and the calendar. On 'noleap' a pure-year interval is
    :func:`_parse_force_interval`'s, unchanged, with no grid. Otherwise the interval's length is the
    calendar's, so the alarm's instants are the grid (`core.calendar.month_grid_s`, from the start
    through the first at or after the stop) and the year interval is ``None``; a calendar interval
    with no stated stop has no grid, and a run that needs one refuses at the model. ``run_end_s`` is
    the stop on the calendar, or ``None`` when either instant is not an absolute stamp.

    Args:
        raw: ``config_adaptive_timestep_force_interval``'s raw value.
        start: ``config_start_time``.
        stop: ``config_stop_time``.
        calendar: ``config_calendar_type``.

    Returns:
        The year interval [yr] or None, the interval boundaries [s] or None, and the run's end [s]
        or None.
    """
    from jaxmali.core.calendar import month_grid_s, parse_interval, stamp_seconds

    absolute = bool(re.match(_ABSOLUTE_STAMP, start)) and bool(re.match(_ABSOLUTE_STAMP, stop))
    run_end = stamp_seconds(stop, calendar) - stamp_seconds(start, calendar) if absolute else None
    if calendar == "noleap":
        try:
            return _parse_force_interval(raw), None, run_end
        except NotImplementedError:
            months, seconds = parse_interval(raw)
            if seconds or not months:
                raise
    else:
        months, seconds = parse_interval(raw)
    if seconds:
        raise NotImplementedError(
            f"adaptive force interval {raw!r}: an interval in days or seconds is not supported"
        )
    if run_end is None:
        return None, None, None
    return None, month_grid_s(start, months, run_end, calendar), run_end


def _parse_force_interval(raw: str) -> float:
    """MPAS interval ``YYYY-MM-DD_hh:mm:ss`` -> years.

    Pure-year intervals only: months/days are calendar-dependent, and every staged fixture and
    production case runs pure years ('0001', '0050', '1000', '900000'); anything else refuses rather
    than approximating (no silent defaults).

    Args:
        raw: An MPAS interval, ``YYYY-MM-DD_hh:mm:ss``.

    Returns:
        Its length [yr].
    """
    m = re.match(r"^(\d+)-(\d+)-(\d+)(?:_(\d+):(\d+):(\d+))?$", raw)
    if not m:
        raise NotImplementedError(f"unparseable adaptive force interval {raw!r}")
    yr, mo, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh, mi, ss = (int(g) if g else 0 for g in (m.group(4), m.group(5), m.group(6)))
    not_pure_years = mo or dd or hh or mi or ss or yr == 0
    if not_pure_years:
        raise NotImplementedError(
            f"adaptive force interval {raw!r}: only pure-year intervals are supported"
        )
    return float(yr)


# The calving options whose rate-based laws make set_timestep's calving-CFL
# term active (fe_rk.F:1389-1400, the source's own list).
_RATE_BASED_CALVING = {
    "specified_calving_velocity",
    "specified_retreat_velocity",
    "eigencalving",
    "von_Mises_stress",
    "ismip6_retreat",
    "damagecalving",
}


def _guard_adaptive_combinations(text: str) -> None:
    """Refuse the adaptive-step option combinations the model does not implement.

    The combination guard: value constraints are per-option, but set_timestep's calving term
    activates on an option combination we have not implemented, so the configuration is refused
    loudly (fe_rk.F:1389-1409). Its face-melt term is built (`model.adaptive_dt_unaligned`).

    Args:
        text: The namelist's text.
    """
    if not bool(namelist_value(text, "config_adaptive_timestep", False)):
        return
    calving = _raw_value(text, "config_calving", "none")
    if (
        bool(namelist_value(text, "config_adaptive_timestep_include_calving", True))
        and calving in _RATE_BASED_CALVING
    ):
        raise NotImplementedError(
            "config_adaptive_timestep with an active rate-based calving law "
            f"(config_calving = {calving!r}) activates the calving-CFL term, "
            "which is unimplemented — set "
            "config_adaptive_timestep_include_calving = .false. or implement the term"
        )


def _guard_mask_calving(text: str) -> None:
    """Refuse the mask-calving settings the model does not reproduce.

    MALI's mask calving (MALI 175ca1c47) calves a masked floating margin only where its resistive
    stress exceeds the hydrofracture threshold when
    ``config_require_extensional_stresses_for_mask_calving`` is set
    (``mpas_li_calving.F:4520-4600``); `calving_mask_process` has no such condition, so the pair is
    refused where it acts (the mask on), and inert otherwise.

    Args:
        text: The namelist's text.
    """
    if bool(namelist_value(text, "config_apply_calving_mask", False)) and bool(
        namelist_value(text, "config_require_extensional_stresses_for_mask_calving", False)
    ):
        raise NotImplementedError(
            "config_require_extensional_stresses_for_mask_calving with config_apply_calving_mask: "
            "mask calving's hydrofracture-vulnerability condition (mpas_li_calving.F:4520-4600) "
            "is not implemented"
        )


def _guard_crevasse_depth(text: str) -> None:
    """MALI's own refusals for ``config_calving = 'crevasse_depth'``.

    MALI's own refusals for ``config_calving = 'crevasse_depth'`` (``crevasse_depth_calving``,
    ``mpas_li_calving.F:4168-4185``): ``config_damage_calving_method`` other than 'none',
    ``config_calculate_damage = .true.``, and a flow law other than PB1982 or Fan2025 (the latter
    not in this model). Inert under another calving law.

    Args:
        text: The namelist's text.
    """
    if _raw_value(text, "config_calving", "none") != "crevasse_depth":
        return
    if _raw_value(text, "config_damage_calving_method", "none") != "none":
        raise NotImplementedError(
            "config_calving = 'crevasse_depth' with config_damage_calving_method other than "
            "'none': MALI refuses it (mpas_li_calving.F:4168-4172)"
        )
    if bool(namelist_value(text, "config_calculate_damage", False)):
        raise NotImplementedError(
            "config_calving = 'crevasse_depth' with config_calculate_damage = .true.: MALI "
            "refuses it (mpas_li_calving.F:4174-4178)"
        )
    if _raw_value(text, "config_flowParamA_calculation", "") != "PB1982":
        raise NotImplementedError(
            "config_calving = 'crevasse_depth' reads MALI's flowParamA, which it computes under "
            "PB1982 or Fan2025 only (mpas_li_calving.F:4180-4185); this model builds PB1982"
        )


def _guard_effective_pressure_max(text: str) -> None:
    """Refuse a ``config_effective_pressure_max`` below 1 Pa, the one range where it acts.

    MALI limits the effective pressure it hands Albany to ``[0, config_effective_pressure_max]``
    (``mpas_li_velocity_external.F:537-538``). The FO path installs that field's uniform value,
    1 Pa (`jaxmali.solver.fo.assembly.n_eff_constant`), and Albany's hydrostatic effective pressure
    is its own, which MALI does not limit; so the limit changes what the solve reads only below
    1 Pa, where it is refused.

    Args:
        text: The namelist's text.

    Raises:
        NotImplementedError: If the limit is below 1 Pa.
    """
    n_max = float(namelist_value(text, "config_effective_pressure_max", 1.0e12))
    if n_max < 1.0:
        raise NotImplementedError(
            f"config_effective_pressure_max = {n_max!r} limits the 1 Pa effective pressure MALI "
            "hands Albany (mpas_li_velocity_external.F:537-538), which the FO path installs "
            "unlimited; it is supported at 1 Pa and above"
        )


def _guard_transport(text: str) -> None:
    """Refuse thickness and tracer advection pairs MALI does not accept.

    The (thickness, tracer) advection pairs: MALI's ``advection_solver`` accepts 'fo' with
    any tracer scheme and 'fct' with 'fct' or 'none' (``fe_rk.F:1195-1238``,
    ``mpas_li_advection.F:467-540``); the model builds ('fo', 'none' | 'fo') and ('fct', 'fct'),
    so ('fct', 'none') and ('fo', 'fct') are refused, and ('fct', 'fo') is MALI's own error.

    Args:
        text: The namelist's text.
    """
    pair = (
        _raw_value(text, "config_thickness_advection", "fo"),
        _raw_value(text, "config_tracer_advection", "none"),
    )
    if pair[0] == "fct" and pair[1] != "fct":
        raise NotImplementedError(
            f"config_thickness_advection = 'fct' with config_tracer_advection = {pair[1]!r}: "
            "FCT thickness advects the tracers by FCT here ('fo' is MALI's own error, "
            "mpas_li_advection.F:530-533; 'none' is not built)"
        )
    if pair[1] == "fct" and pair[0] != "fct":
        raise NotImplementedError(
            "config_tracer_advection = 'fct' with upwind thickness advection: FCT tracers on the "
            "upwind thickness flux (mpas_li_advection.F:482-504) are not built"
        )


def config_from_namelist(text: str, fo_modes: dict | None = None) -> Config:
    """The model's configuration from a vetted namelist.

    The options and defaults the model reads, after the coverage contract has vetted every option
    present. Absent adaptive options take MALI's own Registry defaults (Registry.xml), not invented
    ones. ``fo_modes`` is the FO-OWNED mode dict (`fo_modes_from_template` / `fo_modes_from_text`):
    ``None`` means the smooth defaults, exactly as an absent ``namelist.jaxmali`` does.

    Args:
        text: A namelist's text.
        fo_modes: The FO-owned modes, or None for the defaults.

    Returns:
        The configuration.
    """
    check_coverage(text)
    _guard_adaptive_combinations(text)
    _guard_mask_calving(text)
    _guard_crevasse_depth(text)
    _guard_transport(text)
    _guard_effective_pressure_max(text)
    calendar = _raw_value(text, "config_calendar_type", "noleap")
    force_years, force_grid, run_end = _force_schedule(
        _raw_value(text, "config_adaptive_timestep_force_interval", "1000-00-00_00:00:00"),
        _raw_value(text, "config_start_time", ""),
        _raw_value(text, "config_stop_time", ""),
        calendar,
    )
    _fo = fo_modes_from_text(None)
    if fo_modes is not None:
        unknown = set(fo_modes) - set(FO_MODES)
        if unknown:
            raise NotImplementedError(f"unknown FO mode key(s): {sorted(unknown)}")
        for k, v in fo_modes.items():
            if v not in FO_MODES[k]["values"]:
                raise NotImplementedError(f"FO mode {k} = {v!r} is not supported")
            _fo[k] = v
    return Config(
        rho_ice=namelist_value(text, "config_ice_density"),
        rho_ocean=namelist_value(text, "config_ocean_density"),
        sea_level=namelist_value(text, "config_sea_level", 0.0),
        dynamic_thickness=namelist_value(text, "config_dynamic_thickness"),
        effective_pressure_max=namelist_value(text, "config_effective_pressure_max", 1.0e12),
        velocity_solver=_raw_value(text, "config_velocity_solver", ""),
        flow_param_a_calculation=_raw_value(text, "config_flowParamA_calculation", ""),
        default_flow_param_a=namelist_value(text, "config_default_flowParamA"),
        flow_law_exponent=namelist_value(text, "config_flowLawExponent"),
        thermal_thickness=namelist_value(text, "config_thermal_thickness", 0.0),
        use_glp=bool(namelist_value(text, "config_use_glp", True)),
        restore_calving_front=bool(namelist_value(text, "config_restore_calving_front", False)),
        restore_prevent_retreat=bool(
            namelist_value(text, "config_restore_calving_front_prevent_retreat", False)
        ),
        zero_smb_over_bare_land=bool(
            namelist_value(text, "config_zero_sfcMassBalApplied_over_bare_land", False)
        ),
        remove_icebergs=bool(namelist_value(text, "config_remove_icebergs", False)),
        remove_small_islands=bool(namelist_value(text, "config_remove_small_islands", False)),
        bmb_flotation_smoothing=_fo["bmb_flotation_smoothing"],
        front_maintenance_smoothing=_fo["front_maintenance_smoothing"],
        fed_tip_rule=_fo["fed_tip_rule"],
        velocity_cap_rule=_fo["velocity_cap_rule"],
        negative_layer_rule=_fo["negative_layer_rule"],
        dirichlet_thickness_rule=_fo["dirichlet_thickness_rule"],
        smb_step_rule=_fo["smb_step_rule"],
        sat_step_rule=_fo["sat_step_rule"],
        runoff_step_rule=_fo["runoff_step_rule"],
        rk_prev_rule=_fo["rk_prev_rule"],
        budget_closure_rule=_fo["budget_closure_rule"],
        unrealistic_velocity=float(
            namelist_value(text, "config_unrealistic_velocity", 0.01592356685)
        ),
        # the composer's selectors: Registry defaults, never invented (Registry.xml)
        smb_source=_raw_value(text, "config_smb_source", "file"),
        calving=_raw_value(text, "config_calving", "none"),
        apply_calving_mask=bool(namelist_value(text, "config_apply_calving_mask", False)),
        thermal_solver=_raw_value(text, "config_thermal_solver", "none"),
        thermal_calculate_bmb=bool(namelist_value(text, "config_thermal_calculate_bmb", True)),
        basal_mass_bal_float=_raw_value(text, "config_basal_mass_bal_float", "none"),
        surface_air_temperature_source=_raw_value(
            text, "config_surface_air_temperature_source", "file"
        ),
        surface_air_temperature_value=float(
            namelist_value(text, "config_surface_air_temperature_value", 273.15)
        ),
        basal_heat_flux_source=_raw_value(text, "config_basal_heat_flux_source", "file"),
        basal_heat_flux_value=float(namelist_value(text, "config_basal_heat_flux_value", 0.0)),
        apply_smb_sat_lapse_rate=bool(
            namelist_value(text, "config_apply_smb_sat_lapse_rate", False)
        ),
        thickness_advection=_raw_value(text, "config_thickness_advection", "fo"),
        tracer_advection=_raw_value(text, "config_tracer_advection", "none"),
        horiz_tracer_adv_order=int(namelist_value(text, "config_horiz_tracer_adv_order", 3)),
        time_integration=_raw_value(text, "config_time_integration", "forward_euler"),
        rk_order=int(namelist_value(text, "config_rk_order", 2)),
        rk3_stages=int(namelist_value(text, "config_rk3_stages", 3)),
        front_mass_bal_grounded=_raw_value(text, "config_front_mass_bal_grounded", "none"),
        use_3d_thermal_forcing_for_face_melt=bool(
            namelist_value(text, "config_use_3d_thermal_forcing_for_face_melt", False)
        ),
        beta_ocean_thermal_forcing=float(
            namelist_value(text, "config_beta_ocean_thermal_forcing", 1.18)
        ),
        add_ocean_thermal_forcing=float(
            namelist_value(text, "config_add_ocean_thermal_forcing", 0.0)
        ),
        alpha_subglacial_discharge=float(
            namelist_value(text, "config_alpha_subglacial_discharge", 0.39)
        ),
        subglacial_discharge_coefficient=float(
            namelist_value(text, "config_subglacial_discharge_coefficient", 3.0e-4)
        ),
        subglacial_discharge_intercept=float(
            namelist_value(text, "config_subglacial_discharge_intercept", 0.15)
        ),
        uniform_face_melt_rate=float(namelist_value(text, "config_uniform_face_melt_rate", 0.0)),
        distribute_unablated_volume_dyn_cell=bool(
            namelist_value(text, "config_distribute_unablatedVolumeDynCell", False)
        ),
        adaptive_include_face_melting=bool(
            namelist_value(text, "config_adaptive_timestep_include_face_melting", True)
        ),
        adaptive_face_melting_cfl_fraction=float(
            namelist_value(text, "config_adaptive_timestep_faceMeltingCFL_fraction", 1.0)
        ),
        damage_calving_threshold=float(
            namelist_value(text, "config_damage_calving_threshold", 1.0)
        ),
        calculate_damage=bool(namelist_value(text, "config_calculate_damage", False)),
        finalize_damage_after_advection=bool(
            namelist_value(text, "config_finalize_damage_after_advection", False)
        ),
        preserve_damage=bool(namelist_value(text, "config_preserve_damage", False)),
        damage_preserve_threshold=float(
            namelist_value(text, "config_damage_preserve_threshold", 0.0)
        ),
        damage_gl_setting=_raw_value(text, "config_damage_gl_setting", "nye"),
        advection_coef_3rd_order=float(
            namelist_value(text, "config_advection_coef_3rd_order", 0.25)
        ),
        adaptive_timestep=bool(namelist_value(text, "config_adaptive_timestep", False)),
        adaptive_cfl_fraction=float(
            namelist_value(text, "config_adaptive_timestep_CFL_fraction", 0.25)
        ),
        adaptive_force_interval=force_years,
        adaptive_max_dt=float(namelist_value(text, "config_max_adaptive_timestep", 3.15e9)),
        adaptive_min_dt=float(namelist_value(text, "config_min_adaptive_timestep", 0.0)),
        run_years=run_years(text),
        start_year=_start_year(text),
        start_time=_raw_value(text, "config_start_time", ""),
        do_restart=bool(namelist_value(text, "config_do_restart", False)),
        calendar=calendar,
        adaptive_force_boundaries_s=force_grid,
        run_end_s=run_end,
    )


def _start_year(text: str) -> int | None:
    """``config_start_time`` as a whole year, when it is one.

    ``config_start_time`` as a whole year, when it is one (YYYY-01-01_00:00:00); else ``None``: the
    origin `Model.from_case` places a time-varying forcing stream's records against. Read by the
    same pattern as :func:`run_years`, which has the full contract.

    Args:
        text: A namelist's text.

    Returns:
        The start year, or None.
    """
    raw = _raw_value(text, "config_start_time", None)
    if raw is None:
        return None
    m = re.match(r"^'?(\d{4,})-01-01_00:00:00'?$", str(raw).strip())
    return int(m.group(1)) if m else None


def run_years(text: str) -> int | None:
    """The run length in whole years from ``config_start_time`` / ``config_stop_time``.

    The case's own statement of how long it runs.

    **Why the case rather than a flag.** A run length supplied beside the case is a channel through
    which the model can be changed, and a run length that can disagree with the case. MALI's results
    are reproducible because a case is a definition.

    **Whole years, REFUSED otherwise, and that is MALI's own granularity here**:
    ``config_adaptive_timestep_force_interval`` is parsed by ``_parse_force_interval`` under the
    same rule (pure-year intervals only, mixed refused), and the forcing intervals this length is
    counted in are years. A partial year would mean a final interval the schedule cannot close.

    ``None`` when the case states neither instant, or states them at a granularity finer than a
    year: a diagnostic bundle that never runs a transient, or one whose instants are mid-year
    (several staged bundles are). A driver that needs a length then raises rather than inventing
    one.

    Args:
        text: A namelist's text.

    Returns:
        The run's length in whole years, or None where it declares none.
    """
    start = _raw_value(text, "config_start_time", None)
    stop = _raw_value(text, "config_stop_time", None)
    if start is None or stop is None:
        return None
    # Five-digit years are valid MALI and the corpus uses them. A staged bundle sets
    # `config_stop_time = '20001-01-01_00:00:00'` (the "run effectively forever" convention), which
    # a `\d{4}` anchor would refuse. The reader reports what the case says, the DRIVER refuses a
    # length it cannot use. A reader that refuses is a reader no bundle can be opened with.
    pat = r"^'?(\d{4,})-(\d{2})-(\d{2})_(\d{2}):(\d{2}):(\d{2})'?$"
    got = {}
    for name, raw in (("config_start_time", start), ("config_stop_time", stop)):
        m = re.match(pat, str(raw).strip())
        if m is None:
            raise NotImplementedError(
                f"{name} = {raw!r} is not an absolute YYYY-MM-DD_hh:mm:ss instant. "
                "MALI also accepts a relative form; supporting it means implementing "
                "the calendar arithmetic, and refusing is the contract's shape "
                "(options are supported, ignored with a reason, or refused)"
            )
        y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
        if (mo, d, hh, mm, ss) != (1, 1, 0, 0, 0):
            # Not a refusal: `None`, meaning "this case states no whole-year run length". A mid-year
            # instant is perfectly valid MALI and several staged bundles carry one (a Humboldt
            # bundle starts 2007-07-01); computing a year count from it needs calendar arithmetic
            # this reader does not do. Refusing here would make a bundle unreadable over a question
            # it has no stake in.
            #
            # The split is the point, and it is the same one zero gets below: the reader reports
            # what the case says; the DRIVER refuses a length it cannot use. A guard in the reader
            # would be a guard in the wrong layer.
            return None
        got[name] = y
    years = got["config_stop_time"] - got["config_start_time"]
    if years < 0:
        raise NotImplementedError(
            f"config_stop_time is BEFORE config_start_time ({start!r} -> {stop!r})"
        )
    # Zero is a legitimate run length and must not raise. The staged diagnostic bundles set start ==
    # stop == '0001-01-01_00:00:00': they run a single velocity solve, not a transient. Refusing
    # zero here would make the reader refuse every diagnostic bundle in the corpus. A DRIVER that
    # needs a positive length refuses zero; the reader reports what the case says.
    return years


def config_from_template(template_dir: str) -> Config:
    """The configuration of a case template's namelist and its FO modes.

    From a case template's ``namelist.landice``, with the FO modes from ``namelist.jaxmali``
    beside it (absent = the smooth defaults).

    The PHYSICS half only. The data half (which grid, which SMB field, which ocean forcing) is
    :func:`case_config_from_template`'s, because a staged diagnostic bundle legitimately has none
    and this function has to work on all of them (some staged namelists declare no streams at all,
    and others an incomplete set).

    Args:
        template_dir: The case directory.

    Returns:
        The configuration.
    """
    with open(os.path.join(template_dir, "namelist.landice")) as f:
        return config_from_namelist(f.read(), fo_modes=fo_modes_from_template(template_dir))


def case_config_from_template(template_dir: str) -> Config:
    """**A production case'S whole configuration: physics and data.**.

    :func:`config_from_template` plus the four ``REQUIRED_STREAMS`` and the output file span,
    resolved against the case directory and set on the returned ``Config``. **Which SMB field a run
    integrates is as much "which model is this" as ``config_ice_density`` is**, and *a case is a
    definition* applies to its files as to its namelist: the data half travels on the ``Config``,
    not beside it in a separate object every consumer would have to carry.

    **It refuses where :func:`config_from_template` accepts, and that is the
    staged-bundle/production-case distinction** rather than a stricter mood:
    :func:`streams_from_template` raises for a case with no ``streams.landice`` (*"cases without one
    are staged diagnostic bundles, not production runs"*) and for one whose stream set is
    incomplete, and both refusals are wanted here, unchanged, from the same place.

    The fields default to ``""`` on a ``Config`` built any other way, so a consumer reaching for a
    path it was never given gets an empty string rather than a wrong one, and the only constructor
    that fills them is this one.

    Args:
        template_dir: The case directory.

    Returns:
        The configuration with its data half set.
    """
    import dataclasses

    s = streams_from_template(template_dir)
    cfg = config_from_template(template_dir)
    return dataclasses.replace(
        cfg,
        forcing_streams=s["__forcing_streams__"],
        grid_path=s["input"],
        smb_path=s["ismip6_smb"],
        # 'file' reads the stream that lists floatingBasalMassBal, else the grid
        basal_melt_path=(
            s.get("__floatingBasalMassBal__", s["input"])
            if cfg.basal_mass_bal_float == "file"
            else ""
        ),
        ocean_thermal_forcing_path=s["ismip6_TF"],
        ocean_thermal_params_path=s["ismip6_params"],
        output_file_span_years=int(s["__output_filename_interval_years__"]),
    )
