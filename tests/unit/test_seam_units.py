"""Every scalar crossing the Albany seam declares its unit: a tripwire for 1000x in beta.

The ramp sites' `argument_units == width_units` check cannot see `n_eff_const`, and the reason
defines this file's scope: that tripwire checks the units of a threshold's argument against its
width, and `n_eff` is neither. It is a constant marshaled across the seam, an expression
(`1.0 / 1000.0`) rather than a literal, and a unit conversion rather than a physical constant, and
it carried no unit anywhere in the tree.

What it costs: a deck declaring `Effective Pressure Type: Constant` / `Effective Pressure: 1.0` is
read by Albany literally in its own kPa (`LandIce_BasalFrictionCoefficient_Def.hpp:64` declares the
unit, `:211` assigns ``N_val``), FO's kernel is kPa-based (`ALBANY_STRESS_UNIT_PA`), and an FO
installing `1.0/1000` = 1.0 Pa makes beta 1000x too small at every cell.

The mechanism, the ramp sites' shape rather than a list:

1. The scope is derived, never hand-kept: it is the keys of the `params` dict `grid_params`
   actually builds, read off a real template. A new scalar entering the seam fails this file until
   it declares a unit, which is the only way a registry stays true, and the reason
   `thresholds.jump_sites()` is derived too.
2. Each entry declares both sides: the unit the value is in, and the unit the consumer expects.
   They must match. A conversion is legal only where it is named, and `ALBANY_STRESS_UNIT_PA` is
   the only named one.
3. The dimensionless and non-numeric entries are declared too, as `None` and `mode`, because "it
   has no unit" and "nobody thought about it" look identical in an omission, and only one of them is
   a decision.
"""

import os

import pytest

#: (unit the value carries, unit the consumer expects, what consumes it).
#: `unit is None` means genuinely dimensionless; "mode" means a selector string.
#: A conversion between the two columns is a defect unless a named factor does it,
#: which is why the two columns must be equal for every row.
_SEAM_UNITS = {
    "a_si": ("Pa^-n s^-1", "Pa^-n s^-1", "rheology.glen_flow_factor via rate_scaling"),
    "basal_power": (None, None, "friction.power_law_beta exponent p"),
    "clausius": ("K Pa^-1", "K Pa^-1", "rheology.pressure_melting_point"),
    "cub_vert_deg": (None, None, "the volume quadrature rule key"),
    # Albany's depth-integrated deck
    "basal_cub_deg": (None, None, "the basal quadrature rule key"),
    "depth_integrated": ("mode", "mode", "the one-layer I4 wedge (assembly.DI_RULE)"),
    "zero_n_floating_nodes": ("mode", "mode", "basal_kernel's grounded-node effective pressure"),
    "zero_beta_floating": ("mode", "mode", "floating_beta_zeroed: beta zeroed where a QP floats"),
    "dirichlet_comps": ("mode", "mode", "which SDBC components are constrained"),
    "flow_rate_type": ("mode", "mode", "uniform vs temperature-based viscosity"),
    "glp_mode": ("mode", "mode", "_glp_grounded_factor's kernel selector"),
    "glp_width": ("m ice", "m ice", "extent.albany_grounded_fraction width"),
    "homotopy": (None, None, "the Glen regularization exponent, ff = 10^(-10 gamma)"),
    "melting_t": ("K", "K", "rheology.pressure_melting_point"),
    # the one that cost 1000x. Albany's own unit is declared at
    # LandIce_BasalFrictionCoefficient_Def.hpp:64 and FO's kernel is kPa-based
    # (ALBANY_STRESS_UNIT_PA), so both columns are kPa and no conversion is legal
    # here. The 'field' branch's 1.0/1000 is not a conversion of the deck's value:
    # it is the marshaled field's own value, which MALI already divided by
    # unit_length (Interface_velocity_solver.cpp:1153).
    "n_eff_const": ("kPa", "kPa", "friction.power_law_beta effective pressure N"),
    "n_eff_type": ("mode", "mode", "which effective-pressure branch FO takes"),
    "n_glen": (None, None, "Glen's exponent n"),
    "rho_ice": ("kg m^-3", "kg m^-3", "flotation and the driving stress"),
    "rho_ocean": ("kg m^-3", "kg m^-3", "flotation"),
    # Albany's LandIce Field Norm regularization is added to u^2, so it carries
    # the square of the velocity unit — the shape of error this file exists for.
    "u_norm_reg": ("(m/yr)^2", "(m/yr)^2", "friction.power_law_beta |u| = sqrt(u^2 + reg)"),
    "use_glp": (None, None, "config_use_glp, boolean"),
}


#: scalars the seam carries only where a deck declares them, so the reference deck read below may
#: not: each with the condition. Their units are still declared above.
_CONDITIONAL = {
    "zero_beta_floating": "set only where BC 0's `Zero Beta On Floating Ice` departs from "
    "`Use GLP` (`1e8b1202`; `grid_params`), absent on hist_08's deck",
}


def _params() -> dict:
    """Read the seam's scalars off a staged deck, or skip the row.

    Returns:
        The ``params`` the FO statics carry for the template, with MALI's named modes applied.
    """
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    for cand in (
        ref and os.path.join(ref, "production", "hist_08"),
        ref and os.path.join(ref, "humboldt-3km-staged"),
    ):
        if cand and os.path.isfile(os.path.join(cand, "albany_input.yaml")):
            from jaxmali.reference import named_config_modes
            from jaxmali.solver.fo.assembly import apply_fo_modes, fo_static

            return apply_fo_modes(fo_static(cand), named_config_modes("mali")).params
    pytest.skip("no staged template — the seam's scalar surface is read off a real deck")


def test_every_scalar_crossing_the_seam_declares_a_unit() -> None:
    """The scope is derived from the code, so a new seam scalar fails here."""
    params = _params()
    undeclared = sorted(set(params) - set(_SEAM_UNITS))
    assert not undeclared, (
        f"these scalars cross the Albany seam and declare no unit: {undeclared}. "
        "Declare (value unit, consumer unit, consumer) in _SEAM_UNITS — 'no unit' "
        "is a decision and is written as None; an omission is not."
    )
    stale = sorted(set(_SEAM_UNITS) - set(params) - set(_CONDITIONAL))
    assert not stale, f"_SEAM_UNITS declares scalars the seam no longer carries: {stale}"
    assert set(_CONDITIONAL) <= set(_SEAM_UNITS), "a conditional scalar declares no unit"


def test_the_declared_unit_matches_the_unit_the_consumer_expects() -> None:
    """A conversion is legal only where it is named.

    Every row's two columns must agree; the single named conversion in the kernel is
    `ALBANY_STRESS_UNIT_PA`, and it converts on export to an SI consumer, never on the way in.
    """
    for name, (value_unit, consumer_unit, consumer) in sorted(_SEAM_UNITS.items()):
        assert value_unit == consumer_unit, (
            f"{name}: carried in {value_unit!r} and consumed as {consumer_unit!r} by "
            f"{consumer} — an unnamed conversion. This is exactly the shape of the "
            f"n_eff 1000x: 1.0/1000 in a kPa kernel is 1.0 Pa where the deck asked "
            f"for 1.0 kPa."
        )


def test_the_effective_pressure_row_is_the_one_that_fired() -> None:
    """The negative control is the defect itself, not a proxy.

    `n_eff_const` must be declared in Albany's own unit and resolve to the deck's literal value on a
    Constant deck: the two halves that were separately reasonable and jointly wrong.
    """
    from jaxmali.solver.fo.assembly import ALBANY_STRESS_UNIT_PA, n_eff_constant

    assert _SEAM_UNITS["n_eff_const"][0] == "kPa"
    assert n_eff_constant("Constant", 1.0) == 1.0
    # and the named conversion is the only route from the kernel's unit to SI
    assert ALBANY_STRESS_UNIT_PA == 1000.0
    assert n_eff_constant("Constant", 1.0) * ALBANY_STRESS_UNIT_PA == 1000.0  # 1 kPa in Pa
