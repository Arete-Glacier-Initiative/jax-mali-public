"""The ramp register's checks: each ramp call site registered, and each threshold's jump class.

The bodies of `test_declared_variants`'s ramp rows: every `compact_ramp` call site in `src` is a
register row with its width and units, no flagged site's variant is on by default, and each
threshold's value-jump class (`_VALUE_JUMP`) is the one its witness computes.
"""

import ast
from collections.abc import Callable
from typing import TYPE_CHECKING

from register_checks import (
    GATE_SITES,
    PACKAGE_SRC,
    gate_walk,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


def check_every_ramp_site_is_registered() -> None:
    """Check each ramp call site in `src` is registered with its width, and the controls."""
    from jaxmali.parameterizations import thresholds as th

    _ramp_completeness, registered, victim = _ramp_sites_and_their_check()
    _assert_the_ramp_site_controls_fire(_ramp_completeness, registered, victim)

    # ---- A borrowed width is A sweepable condition, not A refusal ---------
    # Dimensionally fine, physically arbitrary for the argument it is applied to:
    # a config length lifted from a different boolean's threshold. That is exactly
    # what the field arm exists to put a number on, so it must be named and not
    # excused.
    for r in th.RAMP_SITES:
        assert r.width_provenance.split(":")[0] in ("derived", "config", "borrowed"), (
            f"{r.func}: unknown width provenance {r.width_provenance!r}"
        )
        if r.width_provenance.startswith("borrowed"):
            assert "config_dynamic_thickness" in r.width_provenance, (
                f"{r.func}: declared BORROWED without naming what it borrowed from"
            )
            assert "REFUS" not in r.width_provenance.upper(), (
                f"{r.func}: a borrowed width is UNDERIVED FOR THIS ARGUMENT, which is "
                "a condition the sweep measures — refusing it skips the measurement"
            )
    borrowed = {r.func for r in th.RAMP_SITES if r.width_provenance.startswith("borrowed")}
    assert borrowed == {"floating_fraction", "albany_grounded_fraction"}, (
        f"the borrowed-width set moved to {sorted(borrowed)}; both known cases lift "
        "`config_dynamic_thickness` onto an argument it was not derived for"
    )

    for r in th.RAMP_SITES:
        assert len(r.mali_predicate) > 20, f"{r.func}: names no MALI predicate to reproduce"
        assert len(r.argument) > 15, (
            f"{r.func}: names no SCALAR ARGUMENT. The predicate's any/all wrapper "
            "CHANGES the argument — `any_c(h_c > H)` is `max_c h_c > H` — and a width "
            "must be commensurate with the reduced scalar, not with the raw field"
        )
        assert len(r.jump) > 30, (
            f"{r.func}: names no VALUE JUMP. A ramp with no jump to span is a ramp "
            "on a C0 kink, which the value-jump row forbids"
        )
        assert r.width_units and "dimensionless" not in r.width_units, (
            f"{r.func}: a width is a LENGTH IN THE GATED QUANTITY'S OWN UNITS; "
            f"{r.width_units!r} does not say which"
        )
        assert r.gated_kind in th.RAMP_QUANTITY_KINDS
        assert r.width_kind in th.RAMP_QUANTITY_KINDS
        assert len(r.status) > 80, f"{r.func}: status too short to carry a disposition"

    # ---- (1)'s set arm: EXACT at every width, structurally, never swept ----
    # The quintic is centred and monotone, so `m > 1/2` is MALI's own predicate at any width: rho(0)
    # = 1/2 exactly, and `0.5 > 0.5` is False just as MALI's `0 > 0` is False. This is an invariant
    # of the kernel, so it is asserted once here rather than measured per width in the sweep — and
    # it is what lets "bitwise" and "within tolerance" be stated separately without contradiction:
    # The set is EXACT, the field is A tolerance.
    import jax.numpy as _jnp

    from jaxmali.parameterizations.extent import compact_ramp as _ramp

    _phi = _jnp.asarray([-3.0, -1e-12, 0.0, 1e-12, 1.0, 7.5])
    for _w in (1e-6, 1e-3, 0.1, 1.0, 20.0, 1e4):
        _m = _ramp(_phi, _w)
        assert bool(_jnp.all((_m > 0.5) == (_phi > 0.0))), (
            f"at width {_w:g} the ramp's `m > 1/2` set differs from MALI's `phi > 0`. "
            "The SET arm is an invariant of a centred monotone kernel; if it can "
            "fail at some width the kernel is no longer centred and every "
            "'bitwise set' claim in the sweep is void"
        )
    assert float(_ramp(_jnp.asarray(0.0), 1.0)) == 0.5, "rho(0) must be exactly 1/2"

    # ---- the diagnostic, demoted from verdict ----------------
    # `scale_separated` answers "is part of this band scale-invariant", not "can this width
    # converge" — measured, the non-separated site converges at fitted order 0.713. A row it flags
    # owes the occupancy evidence, which is the number that actually settles convergence, not a
    # refusal verdict.
    flagged = th.ramp_sites_that_cannot_converge()
    assert flagged, (
        "the diagnostic flags NOTHING, so either every width is separated or the "
        "predicate is broken; three sites are known non-separated"
    )
    for r in flagged:
        assert r.width_kind == "difference" and r.gated_kind == "difference", (
            f"{r.func}: flagged for a reason the fields do not state"
        )
        assert "WITHDRAWN" in r.status or "occupancy" in r.status.lower(), (
            f"{r.func}: flagged by the diagnostic and its status cites no occupancy "
            "evidence. The scale-invariant SUBSET is real; the conclusion that the "
            "site cannot converge is not, and was withdrawn"
        )
    # ---- (2) the criterion is linked to adoption, not merely annotated ----
    # A flag that is only a register annotation enforces nothing: a flagged selector can be made a
    # default. A convention without a firing test is a preference. **A flagged site may not be A
    # default.**
    _assert_the_flagged_variants_default_off(flagged)


def _ramp_sites_and_their_check() -> tuple:
    """The ramp call sites in `src`, their register rows and the completeness check.

    Returns:
        ``(_ramp_completeness, registered, victim)``.
    """
    from jaxmali.parameterizations import thresholds as th

    kernels = {"compact_ramp", "_flotation_ramp"}
    found = set()
    for path in sorted(PACKAGE_SRC.rglob("*.py")):
        rel = path.relative_to(PACKAGE_SRC).as_posix()
        tree = ast.parse(path.read_text())
        owner: dict[Any, Any] = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and (id(n) not in owner or fn.lineno > owner[id(n)][1]):
                    owner[id(n)] = (fn.name, fn.lineno)
        for n in ast.walk(tree):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            nm = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            if nm in kernels and n.args:
                found.add((rel, owner.get(id(n), ("<module>", 0))[0], ast.unparse(n.args[0])))

    def _ramp_completeness(register_keys: set) -> None:
        """Pure over the register, so the negative control can mutate it.

        Args:
            register_keys: The register's ramp sites.
        """
        assert found == register_keys, (
            f"the ramp register and src/ disagree.\n  UNREGISTERED call sites: "
            f"{sorted(found - register_keys)}\n  register rows with no call site: "
            f"{sorted(register_keys - found)}\nAn unregistered ramp is a width nobody "
            "has examined, which is how `uphill_margin_fraction` shipped a width equal "
            "to the STEP it gates and owning 92 % of the forward divergence"
        )

    registered = {r.key for r in th.RAMP_SITES}
    _ramp_completeness(registered)

    # ---- coverage asserted by negative control ----------------------------
    # A gate whose clauses were edited until they passed has unmeasured discriminating power until
    # its nc is fired again: the edit is legitimate, the unmeasured strength is not.
    victim = next(iter(registered))
    return _ramp_completeness, registered, victim


def _assert_the_ramp_site_controls_fire(
    _ramp_completeness: Callable[[set], None], registered: set, victim: tuple
) -> None:
    """Assert the ramp register's negative controls fire: a dropped, invented or mis-scaled row.

    Args:
        _ramp_completeness: The completeness check over a set of register keys.
        registered: The register's ramp sites.
        victim: The register row the first control drops.

    Raises:
        AssertionError: A negative control does not fire.
    """
    from jaxmali.parameterizations import thresholds as th

    try:
        _ramp_completeness(registered - {victim})
    except AssertionError as e:
        assert "register rows with no call site" in str(e), f"NC fired wrongly: {e}"
    else:
        raise AssertionError(
            "NEGATIVE CONTROL FAILED: dropping a registered ramp site left the ramp census green, "
            "so it cannot see an unregistered ramp at all"
        )
    try:
        _ramp_completeness(registered | {("parameterizations/extent.py", "invented", "phi")})
    except AssertionError as e:
        assert "UNREGISTERED call sites" in str(e) or "no call site" in str(e), (
            f"NC fired wrongly: {e}"
        )
    else:
        raise AssertionError(
            "NEGATIVE CONTROL FAILED: a register row with no call site in src/ read "
            "green, so a stale row would report coverage the walk does not have"
        )

    # ---- every site names MALI'S predicate and the jump it straddles ------
    # A ramp must be centred on MALI's own threshold and span the value jump.
    # `uphill_margin_fraction` is centred correctly and its width is the jump's
    # own magnitude, which is how a site can look well-formed and still have no
    # width to turn — the reason these two fields exist.
    # ---- the units check — one line, and it catches the whole class ------
    # A width is a length in the ARGUMENT'S own units or it is not a width. The
    # exception set is declared and checked both ways, so a new mis-united width
    # fails until it is refused and a stale refusal fails as well. On its first
    # run this caught GLP: `glp_width` is `config_dynamic_thickness`, a 10 m ICE
    # thickness, applied to Albany's flotation excess `rho_i*H + rho_o*bed` — a
    # density x length, three orders away in the argument's own units.
    mismatched = {r.func for r in th.RAMP_SITES if r.width_units != r.argument_units}
    assert mismatched == set(th.RAMP_UNIT_REFUSALS), (
        "the unit-mismatch set and its refusals disagree.\n  mis-united with no "
        f"refusal: {sorted(mismatched - set(th.RAMP_UNIT_REFUSALS))}\n  refusal with "
        f"no mismatch: {sorted(set(th.RAMP_UNIT_REFUSALS) - mismatched)}\nA width in "
        "the wrong units is not a width, and sweeping one measures nothing — rule 1: "
        "refuse, do not widen"
    )
    for func, why in th.RAMP_UNIT_REFUSALS.items():
        assert "REFUSED" in why and len(why) > 120, (
            f"{func}: a unit mismatch is declared with no stated refusal"
        )
    # Negative control — the registry is empty, so nothing above proves this check can fire at all.
    # It must, and its first real run is a cautionary tale: it flagged GLP, a refusal was drafted,
    # and the code said otherwise (`extent.py` normalises by rho_i, so the argument is metres of
    # ice). The assert was right; the register field was wrong.
    import dataclasses as _dc

    _victim = _dc.replace(th.RAMP_SITES[0], argument_units="furlongs")
    _mis = {r.func for r in (_victim,) + th.RAMP_SITES[1:] if r.width_units != r.argument_units}
    assert _mis == {th.RAMP_SITES[0].func}, (
        "NEGATIVE CONTROL FAILED: a width declared in the wrong units did not "
        "register as a mismatch, so this check cannot fire on the class it exists for"
    )


def _assert_the_flagged_variants_default_off(flagged: "Sequence[Any]") -> None:
    """Assert no flagged ramp site's variant is on by default, with its control.

    Args:
        flagged: The register's flagged ramp sites.

    Raises:
        AssertionError: The negative control does not fire.
    """
    from jaxmali.core.variants import FO_MODES
    from jaxmali.parameterizations import thresholds as th

    #: selector -> the value that turns the variant on. A flagged site's selector
    #: must not default to it.
    _ON = {
        "dynamic_extent_smoothing": "inherit",
        "marine_extension_smoothing": "softmin",
        "bmb_flotation_smoothing": "inherit",
        "front_maintenance_smoothing": "derived",
        "lateral_front_smoothing": "derived",
        "margin_membership_smoothing": "derived",
    }
    flagged_variants = {r.variant for r in flagged if r.variant}

    def _adoption(defaults: dict) -> None:
        """Pure over the defaults, so the negative control can restore one.

        Args:
            defaults: The selectors' defaults, by selector.
        """
        bad = [
            v.selector
            for v in th.VARIANTS
            if v.name in flagged_variants and defaults[v.selector] == _ON[v.selector]
        ]
        assert not bad, f"flagged variants adopted by default: {bad}"

    _live = {k: FO_MODES[k]["default"] for k in _ON}
    _adoption(_live)
    # Nc: restore the default the criterion refuses and the check must fire. Without
    # this the assert is the same annotation it exists to replace.
    _nc = dict(_live, dynamic_extent_smoothing="inherit")
    try:
        _adoption(_nc)
    except AssertionError as e:
        assert "dynamic_extent_smoothing" in str(e), f"the NC fired wrongly: {e}"
    else:
        raise AssertionError(
            "NEGATIVE CONTROL FAILED: restoring `dynamic_extent_smoothing = inherit` — the "
            "exact default the jump invariant reverted — left this check green, so it cannot see a "
            "flagged variant being adopted, which is how the first one shipped"
        )

    for v in th.VARIANTS:
        if v.name not in flagged_variants:
            continue
        assert v.selector in _ON, f"{v.selector}: no ON value declared for the adoption check"
        assert FO_MODES[v.selector]["default"] != _ON[v.selector], (
            f"{v.selector} DEFAULTS to {_ON[v.selector]!r} while `scale_separated` flags "
            f"a ramp site of its variant ({v.name!r}). A site whose width is built from "
            "the same difference it gates is not adoptable by default — the criterion "
            "existed since the change and was annotation only, which is how this shipped. "
            "Revert the default to 'none' or refute the flag"
        )

    # Negative control: the predicate must still be able to say no, and YES.
    dyn = next(r for r in th.RAMP_SITES if r.func == "dynamic_fraction")
    assert dyn.separated, "the shipped dynamic-extent width must be SEPARATED"
    assert not th.scale_separated("difference", dyn.gated_field, "difference", dyn.width_field)
    assert th.scale_separated("difference", "upper_surface", "config", "config_dynamic_thickness")

    print(
        f"\nW2 RAMP REGISTER: {len(th.RAMP_SITES)} compact-kernel call sites in src/, "
        "all registered with MALI's predicate and the jump they straddle; SET arm "
        "EXACT at every width tested (1e-6 .. 1e4). "
        f"{len(flagged)} flagged scale-invariant-in-part "
        f"({sorted({r.func for r in flagged})}) — a DIAGNOSTIC, not a refusal. "
        "Widths by kind: "
        + ", ".join(
            f"{k}={sum(1 for r in th.RAMP_SITES if r.width_kind == k)}"
            for k in th.RAMP_QUANTITY_KINDS
        )
    )


_VALUE_JUMP = {
    ("conservation/energy.py", "column"): {"jumps": 1},
    # where no interval accumulates the tracer takes the column's value — a value no source reads
    # there (nothing accumulates, so no new ice enters at it)
    ("conservation/energy.py", "accumulation_weighted_air_temperature"): {"off_value_path": 2},
    # the thermal-activity gate
    ("conservation/energy.py", "vertical_temperature_solve"): {"jumps": 1},
    # the |net| < 1e-11 deadband
    ("conservation/energy.py", "_basal_free_melt"): {"off_value_path": 1},
    # the freeze-on sign feeds a `minimum`/`where` whose value is continuous across the switch
    ("conservation/energy.py", "_basal_melt_and_film"): {"c0_kink": 1},
    # the 0.01 K PMP backoff; the freeze-on sign: the film is MALI's own arithmetic
    # (mpas_li_thermal.F:2852-2857), and the `== 0` back-off reads it
    ("conservation/energy.py", "_limit_basal_temperature"): {"jumps": 1, "c0_kink": 1},
    ("conservation/mass.py", "apply_mass_balance_layers"): {"jumps": 1},
    # the held set selects which cells keep their start: a held cell's value jumps
    ("conservation/mass.py", "dirichlet_cells_from_grid"): {"jumps": 1},
    # `new > 0` switches the tracer between the blend and the advected value, and the blend
    # `prod / new` is unbounded as new -> 0+, so it jumps; the default's `acc > 0` (MALI's
    # `if (sfcMassBalApplied > 0)`) jumps too
    ("conservation/mass.py", "accrete"): {"jumps": 3},
    # the layer's sign is C0 (on a column with no negative layer the loop is the clip, and a layer
    # at exactly zero is both); melted-whole is C0 (0 and `c - ablat` meet at ablat = c); the
    # demand's sign and the reached test jump: MALI's loop zeroes a negative layer at any positive
    # demand, and zeroes one beyond a layer it melts whole. The default's negative-layer selector is
    # C0: at a layer of exactly zero the closed form and MALI's loop (`max(layer - demand, 0)`) give
    # the same layer
    ("conservation/mass.py", "eat"): {"jumps": 2, "c0_kink": 3},
    ("conservation/mass.py", "masked_surface_source"): {"jumps": 3},
    ("conservation/mass.py", "stage"): {"c0_kink": 2},  # moved from `process`
    # the step limit's six gates select a step length (the limit's binding set), never a field on
    # the value path — the dt-floor form's own witness
    ("conservation/mass.py", "step_limit_s"): {"off_value_path": 6},
    ("conservation/transport.py", "advect_layers"): {"jumps": 1},
    # as the combined layer empties the temperature is the layers' weighted mean, and the stage's at
    # zero
    ("conservation/transport.py", "ssp_combine"): {"jumps": 1},
    ("conservation/transport.py", "advective_cfl_max_dt"): {"off_value_path": 1},
    ("conservation/transport.py", "advective_cfl_limiting_edge"): {"off_value_path": 1},
    ("conservation/transport.py", "vertical_remap"): {"jumps": 3},
    ("conservation/transport.py", "_remap_input_interfaces"): {"jumps": 1},
    ("conservation/transport.py", "_fct_edge_flux"): {"off_value_path": 1},
    ("conservation/transport.py", "_fct_inverse_provisional_thickness"): {"jumps": 1},
    ("conservation/transport.py", "fct_geometry"): {"off_value_path": 2},
    ("conservation/transport.py", "_fct_edge_frames"): {"off_value_path": 1},
    ("conservation/transport.py", "_fct_index_arrays"): {"off_value_path": 1},
    ("conservation/transport.py", "_fct_mesh_edges"): {"off_value_path": 2},
    ("conservation/transport.py", "_fct_stencil_cells"): {"off_value_path": 1},
    ("conservation/transport.py", "_fct_stencil_coefficients"): {"off_value_path": 2},
    ("conservation/transport.py", "_fct_stencil_sums"): {"off_value_path": 1},
    ("conservation/transport.py", "_elgs"): {"off_value_path": 1},
    ("core/controls.py", "surface_anchored_thickness"): {"jumps": 1},
    # the span filter gates no value; `crossed` decides when the record in force changes — MALI's
    # piecewise-constant forcing (`mpas_li_core.F:497`), a jump by the reference's own rule, a
    # function of the step ends alone and carried with no derivative (`forcing_read`)
    ("forcing/streams.py", "alarm_grid"): {"off_value_path": 2},
    ("forcing/streams.py", "crossed"): {"jumps": 1},
    # the select is continuous in value (a window inside one interval has that interval's record as
    # its mean); the grid's instants and the span's guard decide no value. The grid's instants are
    # `intervals`', the select and the span's guard `interval_shares`'
    ("forcing/streams.py", "_intervals"): {"off_value_path": 1},
    ("forcing/streams.py", "block_parts"): {"off_value_path": 1},
    ("forcing/streams.py", "interval_shares"): {"c0_kink": 1, "off_value_path": 1},
    ("mesh/operators.py", "barycentric_vertex_weights"): {"off_value_path": 2},
    ("mesh/operators.py", "_vertex_cells"): {"off_value_path": 1},
    ("mesh/operators.py", "flood_fill_hop_bound"): {"off_value_path": 4},
    # the halo derivation's trace-time axis arithmetic and the stencil's static ghost-row set select
    # no physical value
    ("mesh/operators.py", "halo_stencil"): {"off_value_path": 1},
    ("mesh/operators.py", "_axis_moved"): {"off_value_path": 1},
    ("mesh/operators.py", "_axis_rule"): {"off_value_path": 1},
    ("mesh/operators.py", "neighbor_any"): {"c0_kink": 1},
    ("mesh/operators.py", "neighbor_at_least_two"): {"c0_kink": 2},
    # Upwinding is C0 at zero velocity, and it is worth stating because it looks
    # like a switch: the flux is `u * H_upwind`, so at `u = 0` it is 0 whichever
    # cell is selected. The branch changes which H is read and the value does not
    # move. Nothing owed.
    ("mesh/operators.py", "upwind_to_edge"): {"c0_kink": 1},
    # the same sign, the same C0 (the flux is u times the edge value)
    ("mesh/operators.py", "sign_trick_to_edge"): {"c0_kink": 1},
    # and MALI's damage: nothing on the value path reads it (tests/unit/test_damage.py's row)
    ("parameterizations/damage.py", "calculate_damage"): {"off_value_path": 4},
    ("parameterizations/damage.py", "finalize_damage"): {"off_value_path": 5},
    ("parameterizations/damage.py", "_gl_damage_rule"): {"off_value_path": 2},
    ("mesh/operators.py", "wachspress_cell_weights"): {"off_value_path": 1},
    ("model.py", "_preflight_adaptive"): {"off_value_path": 1},
    ("model.py", "_preflight_prescribed"): {"off_value_path": 3},
    ("model.py", "cfl_violations"): {"off_value_path": 1},
    ("model.py", "unclosed_intervals"): {"off_value_path": 1},
    # the abort's stop, on a walk the gate refuses — off the value path too
    ("model.py", "slot"): {"off_value_path": 2},
    # the chunk loop's open test and its halt, which decide only whether another chunk of (then
    # dead) slots runs, or end a walk the post-flight refuses
    ("model.py", "chunk_open"): {"off_value_path": 1},
    ("model.py", "chunk"): {"off_value_path": 2},
    ("parameterizations/extent.py", "_demotion_test"): {"jumps": 4, "off_value_path": 1},
    ("parameterizations/extent.py", "demotion_fraction"): {"off_value_path": 1},
    ("parameterizations/extent.py", "_margin_reductions"): {"jumps": 3},
    ("parameterizations/extent.py", "slots"): {"off_value_path": 1},
    # the fed-tip rule's demotion test jumps (a cell enters or leaves the solve), as `mali_masks`'
    # does
    ("parameterizations/extent.py", "_promote"): {"jumps": 1},
    ("parameterizations/extent.py", "_flotation_ramp"): {"off_value_path": 2},
    # the candidate set prunes where the search looks and moves no piece (the dfs's bitwise), so it
    # gates no value
    ("parameterizations/free_components.py", "cut_candidates"): {"off_value_path": 1},
    ("parameterizations/extent.py", "albany_grounded"): {"jumps": 1},
    ("parameterizations/extent.py", "compact_ramp"): {"off_value_path": 2},
    ("parameterizations/extent.py", "dynamic_fraction"): {"jumps": 1},
    ("parameterizations/extent.py", "_fraction_on"): {"off_value_path": 2},
    ("parameterizations/extent.py", "_front_columns"): {"jumps": 1},
    ("parameterizations/extent.py", "_full_length_extension"): {"off_value_path": 1},
    ("parameterizations/extent.py", "fed_tip_promoted"): {"jumps": 1},
    ("parameterizations/extent.py", "fem_geometry_selection"): {"jumps": 1},
    ("parameterizations/extent.py", "floating_cells"): {"jumps": 2},
    ("parameterizations/extent.py", "floating_fraction"): {"jumps": 1},
    ("parameterizations/friction.py", "grounded_ice_friction_flux"): {"jumps": 1},
    ("parameterizations/extent.py", "grounded_area_fraction"): {"c0_kink": 3},
    ("parameterizations/extent.py", "immersed_ratio"): {"off_value_path": 2},
    ("parameterizations/extent.py", "_mali_cell_mask"): {"jumps": 3, "off_value_path": 2},
    ("parameterizations/extent.py", "_mali_demotion"): {"jumps": 3},
    ("parameterizations/extent.py", "_mali_vertex_mask"): {"off_value_path": 1},
    ("parameterizations/extent.py", "_mismip_vertices"): {"off_value_path": 1},
    ("parameterizations/extent.py", "marine_extension_fraction"): {
        "jumps": 1,
        "off_value_path": 2,
    },
    ("parameterizations/extent.py", "marine_extension_map"): {"jumps": 1, "off_value_path": 2},
    ("parameterizations/extent.py", "_softmin_eligible"): {"off_value_path": 2},
    ("parameterizations/extent.py", "_softmin_width"): {"off_value_path": 1},
    ("parameterizations/extent.py", "_normalised_weights"): {"off_value_path": 1},
    ("parameterizations/extent.py", "pad"): {"off_value_path": 1},
    # the cap's factor is exactly 1 at the switch and a zero speed's guarded norm is 0 either way
    # (C0); the denominator guard selects only where both cells are still, where the edge velocity
    # it scales is 0
    ("parameterizations/velocity_cap.py", "_capped_cells"): {"c0_kink": 1},
    ("parameterizations/velocity_cap.py", "_speed"): {"c0_kink": 1},
    ("parameterizations/velocity_cap.py", "_touched_ratios"): {"off_value_path": 1},
    ("parameterizations/velocity_cap.py", "_edge_factor"): {"off_value_path": 1},
    ("parameterizations/velocity_cap.py", "_chunk"): {"off_value_path": 1},
    ("parameterizations/velocity_cap.py", "_run"): {"off_value_path": 2},
    ("parameterizations/extent.py", "uphill_margin_edges"): {"jumps": 2},
    ("parameterizations/extent.py", "uphill_margin_fraction"): {"off_value_path": 1},
    ("parameterizations/front.py", "front_fractions"): {"jumps": 1},
    # the drained melt is booked or not: the basal term jumps by it
    ("conservation/mass.py", "basal_mass_balance_after_advection"): {"jumps": 1},
    # the coefficients' gates select a static mesh's boundary and an elimination order, not a
    # state's value; the law's floors cut a damage that is non-zero beside them (at
    # Sum(layerThickness A) -> 0+ the stress diverges and damage caps at 1); a calved column is
    # removed whole
    ("mesh/operators.py", "_edge_normals"): {"off_value_path": 2},
    ("mesh/operators.py", "_pivot_order"): {"off_value_path": 1},
    ("mesh/operators.py", "cell_gradient"): {"off_value_path": 1},
    ("parameterizations/damage.py", "crevasse_grid_from_grid"): {"off_value_path": 2},
    ("parameterizations/damage.py", "_crevasse_inputs"): {"jumps": 3},
    ("parameterizations/damage.py", "damage_threshold_calving"): {"jumps": 2},
    ("parameterizations/front_geometry.py", "dynamic_bit"): {"jumps": 2},
    ("parameterizations/front.py", "front_masks"): {"jumps": 1},
    ("parameterizations/front.py", "_islands_smooth"): {"jumps": 1},
    # the phase-2 loop's counter selects no value the model uses
    ("parameterizations/front.py", "_phase2"): {"off_value_path": 1},
    ("parameterizations/front.py", "calving_mask_process"): {"off_value_path": 1},
    # the restore's `state.H > 0.0` selects MALI's calvingVelocity, a diagnostic the step books and
    # no process reads
    ("parameterizations/front.py", "process"): {"jumps": 3, "off_value_path": 1},
    ("parameterizations/front.py", "_stranded_cleanup"): {"jumps": 1},
    # the face melt's base — below sea level, C0 (the average speed |lower| / H is 0 at lower = 0),
    # and the ice it averages over, a guard (no ice, nothing to ablate)
    ("parameterizations/front.py", "face_melt"): {"c0_kink": 1, "off_value_path": 1},
    ("parameterizations/front.py", "restore_calving_front_process"): {"jumps": 1},
    # the front ablation's 21, by the step that holds each — the marine test, the mask family's and
    # the grounded neighbours' tests, the dynamic edges' two, the clean-ups' three and the volume
    # tests' two jump (a cell is in or out, a residue snapped); a leftover's and a cascade's sign
    # are C0 (passing nothing is passing zero); the counts', the lengths' and the index orders' are
    # off the value path
    ("parameterizations/front.py", "_ablation_neighbours"): {"jumps": 1},
    ("parameterizations/front.py", "_ablation_velocity"): {"jumps": 3},
    ("parameterizations/front.py", "_fill_stranded_cells"): {"jumps": 1, "off_value_path": 3},
    ("parameterizations/front.py", "_margin_thickness_from_behind"): {"off_value_path": 1},
    ("parameterizations/front.py", "_dynamic_edge_requirement"): {
        "c0_kink": 1,
        "off_value_path": 2,
    },
    ("parameterizations/front.py", "_take_distributed"): {"jumps": 2, "c0_kink": 1},
    ("parameterizations/front.py", "_distribute_leftover"): {"jumps": 1, "off_value_path": 3},
    ("parameterizations/front.py", "_remove_stranded_floating"): {"jumps": 1},
    ("parameterizations/front.py", "front_ablation"): {"jumps": 1},
    ("parameterizations/front.py", "shares"): {"c0_kink": 1, "off_value_path": 1},
    ("parameterizations/front_geometry.py", "open_ocean"): {"jumps": 1},
    ("parameterizations/front_geometry.py", "front_geometry"): {"off_value_path": 4},
    ("parameterizations/melt.py", "bmb"): {"jumps": 2},
    ("parameterizations/melt.py", "connected_ocean_mask"): {"jumps": 4},
    # `ismip6_tf_at_draft`'s gates, split by its two stages
    ("parameterizations/melt.py", "_ismip6_tf_draft_and_weight"): {"jumps": 4},
    # the interpolation's two, moved with it
    ("parameterizations/melt.py", "tf_at_draft"): {
        "c0_kink": 2,  # the vertical interpolation selection and the z_inf clamp
    },
    ("parameterizations/melt.py", "_ismip6_basin_mean_table"): {
        "off_value_path": 1,  # the sum_a > 0 weight guard
    },
    ("parameterizations/melt.py", "mismip_basal_melt"): {"jumps": 4},
    # the water depth and the two powers are 0 at their switches (C0, at sea level 0); the seafloor
    # layer and the marine test select a different value (jumps)
    ("parameterizations/melt.py", "ismip6_face_melt_speed"): {"c0_kink": 2},
    # the runoff power's zero base and its inverse's, both 0 at the switch
    ("parameterizations/melt.py", "runoff_factor"): {"c0_kink": 1},
    ("parameterizations/melt.py", "runoff_of_factor"): {"c0_kink": 1},
    ("parameterizations/melt.py", "ismip6_tf_at_seafloor"): {"jumps": 2},
    # the fringe's selection zeroes a nonzero melt (a jump at its mask switch)
    ("parameterizations/melt.py", "grounded_fringe_excluded"): {"jumps": 1},
    ("parameterizations/rheology.py", "paterson_budd_flow_param"): {"c0_kink": 1, "jumps": 1},
    ("parameterizations/rheology.py", "paterson_budd_flow_rate_albany"): {"c0_kink": 1},
}


def assert_the_jump_classes_and_their_witnesses(dratio: float, pb_jump: float) -> None:
    """Assert each threshold's jump class, its witness, and the two recomputed jumps.

    Args:
        dratio: The flow factor's derivative jump across the melting point.
        pb_jump: The flow factor's value jump across the melting point.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.parameterizations import rheology as rh
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.parameterizations.extent import grounded_area_fraction

    q_ratio = rh.PB1982_Q_WARM / rh.PB1982_Q_COLD
    assert abs(dratio / q_ratio - 1.0) < 5e-3, (
        f"the derivative jump {dratio:.4f}x is not the Q ratio {q_ratio:.4f}x"
    )
    assert dratio > 2.0, (
        "the derivative does NOT jump appreciably, so this is not a kink at all "
        "and the row's classification is wrong in the other direction"
    )
    # the area fraction: value continuous across its own branch switch
    e = 1e-7
    lo = float(grounded_area_fraction(jnp.asarray([-e, -1.0, -2.0])[None, :])[0])
    hi = float(grounded_area_fraction(jnp.asarray([+e, -1.0, -2.0])[None, :])[0])
    assert abs(hi - lo) < 1e-12, (
        f"grounded_area_fraction jumps by {abs(hi - lo):.3e} across its branch "
        "switch — a closed-form area is continuous by construction, so either the "
        "formula or this classification is wrong"
    )
    # a `minimum` cap is exactly C0 — the PMP caps' whole classification
    cap = jnp.minimum(jnp.asarray(273.15 + 1e-9), 273.15) - jnp.minimum(
        jnp.asarray(273.15 - 1e-9), 273.15
    )
    assert abs(float(cap)) <= 1e-9, "a minimum is not continuous, which cannot be"
    g = jax.grad(lambda t: jnp.minimum(t, 273.15))
    assert float(g(jnp.asarray(273.15 - 1e-9))) == 1.0
    assert float(g(jnp.asarray(273.15 + 1e-9))) == 0.0

    # ---- (b) every row declares A class and A witness ---------------------
    kinds = {"jumps", "c0_kink", "off_value_path"}
    for t in th.THRESHOLDS:
        assert t.value_jump in kinds, f"{t.name}: value_jump {t.value_jump!r} not in {kinds}"
        assert len(t.jump_witness) > 40, (
            f"{t.name}: no witness. A classification with no number is an opinion, "
            "and this one decides whether a ramp is owed or forbidden"
        )
    # the two rows whose witness this test just recomputed must cite the number
    pb = th.by_name("paterson_budd_switch_temperature")
    assert pb.value_jump == "c0_kink" and f"{pb_jump:.4%}"[:5] in pb.jump_witness, (
        f"Paterson-Budd's witness does not carry the recomputed {pb_jump:.4%}"
    )

    # ---- (c) the obligation, and the forbidding ---------------------------
    # `c0_kink` does not merely owe nothing — a ramp on it is FORBIDDEN, because
    # it would perturb a law that is already correct under AD.
    ramped = {r.func for r in th.RAMP_SITES}
    c0_funcs = {
        f for (_m, f), br in _VALUE_JUMP.items() if br.get("c0_kink") and not br.get("jumps")
    }
    overlap = ramped & c0_funcs
    assert not overlap, (
        f"a compact ramp has been installed on a C0-kink site: {sorted(overlap)}. AD "
        "is already exact there (right a.e., one-sided on a measure-zero set); a "
        "ramp buys no gradient and perturbs the law. This is the assertion that "
        "refuses a uniform 'smooth every threshold' pass"
    )

    # ---- (d) the split, per gate, across every registered site ------------
    found = gate_walk()
    assert set(_VALUE_JUMP) == set(GATE_SITES), (
        "the value-jump breakdown and the site register disagree on which "
        f"functions exist: {sorted(set(_VALUE_JUMP) ^ set(GATE_SITES))}"
    )
    split: dict = {}
    for key, br in _VALUE_JUMP.items():
        assert set(br) <= kinds, f"{key}: unknown class in {sorted(br)}"
        assert sum(br.values()) == GATE_SITES[key][0] == len(found[key]), (
            f"{key}: the value-jump breakdown sums to {sum(br.values())}, the "
            f"register says {GATE_SITES[key][0]}, the walk found {len(found[key])}. "
            "A breakdown that does not sum is a per-function LABEL pretending to "
            "be a per-gate split"
        )
        for k, v in br.items():
            split[k] = split.get(k, 0) + v
    total = sum(split.values())
    # The walk's total: every gate the walk finds is classified, so the split covers all of them. A
    # gate added or moved changes the count here and in the register in the same commit.
    assert total == sum(len(v) for v in found.values()) == 242, (
        f"the split covers {total} gates, the walk found {sum(len(v) for v in found.values())}"
    )
    assert split["c0_kink"] >= 10, (
        f"only {split['c0_kink']} gates classified C0 — the class that FORBIDS a "
        "ramp is the one a uniform pass would trample, and a survey that finds "
        "almost none of them is not discriminating"
    )
    print(
        f"\nW3 VALUE-JUMP SPLIT across all {total} boolean gates on physical fields:\n"
        f"  jumps          {split['jumps']:>4}  ({split['jumps'] / total:.1%})  a ramp is OWED "
        "(or discharged by the domain-boundary reason)\n"
        f"  c0_kink        {split['c0_kink']:>4}  ({split['c0_kink'] / total:.1%})  LEAVE ALONE — "
        "AD is already exact; a ramp would perturb the law\n"
        f"  off_value_path {split['off_value_path']:>4}  "
        f"({split['off_value_path'] / total:.1%})  gates no physical value\n"
        f"  RECOMPUTED WITNESSES: Paterson-Budd {pb_jump:.4%} value / {dratio:.4f}x "
        f"derivative (Q ratio {q_ratio:.4f}x); grounded_area_fraction "
        f"{abs(hi - lo):.1e}; a `minimum` cap exactly 0.0 with d/dx going 1 -> 0\n"
        f"  THRESHOLDS rows: "
        + ", ".join(
            f"{k}={sum(1 for t in th.THRESHOLDS if t.value_jump == k)}" for k in sorted(kinds)
        )
    )
