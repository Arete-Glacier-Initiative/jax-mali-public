"""Flow-law rate factor A and Glen viscosity: state-derived rheology laws.

Two Paterson–Budd implementations live side by side here, because the coupled model runs both at
once:

- :func:`paterson_budd_flow_param` is MALI's ``li_calculate_flowParamA``
  (``mpas_li_diagnostic_vars.F:381-503``): per (cell, layer), pressure correction ``slope·σ·H·ρg``
  with slope 9.7456e-8 K/Pa, corrected T clamped to [223.15, 273.15], warm branch strictly above the
  switch, zero on ice-free cells. Consumed by MALI's own physics (the SIA solver, von-Mises calving
  with ``config_use_Albany_flowA_eqn_for_vM=.false.``).
- :func:`paterson_budd_flow_rate_albany` is Albany's ``ViscosityFO`` ``flowRate``
  (``ViscosityFO_Def.hpp:27-32,178-181``): per element on the pressure-corrected temperature
  (:func:`pressure_corrected_temperature_albany`, slope = the 7.9e-8 K/Pa
  ``iceMeltingPointPressureDependence`` MALI itself marshals, a pressure-melting slope 23% different
  from MALI's own branch), cold-branch floor at 150 K, no upper-side clamp beyond the melting cap,
  warm branch at the switch (``T < 263.15 ? cold : warm``).

On a temperature-based deck Albany ignores the marshaled scalar A and recomputes from temperature
with the second law, so MALI's velocity solve and MALI's calving run on two different rate factors.
The Arrhenius constants are shared (module level); the enumerated differences are asserted by
``tests/unit/test_rheology_laws.py``.

Computed from state (T, H), hence ``parameterizations/``. ``core/coverage.py`` constrains
``config_flowParamA_calculation`` to {'constant', 'PB1982'}, and the 'constant' branch makes the
closure total over the two.

References:
    Paterson, W. S. B. and Budd, W. F. (1982). Flow parameters for ice sheet modeling. Cold
        Regions Science and Technology, 6(2), 175-177.
"""

import jax
import jax.numpy as jnp

# The pressure-melting slope MALI marshals to Albany, not the PMP_SLOPE_PB1982 its own diagnostic
# branch uses; the 23% disagreement is MALI's. Defined once in core/constants, re-exported here.
from jaxmali.core.constants import (
    ICE_MELTING_POINT_PRESSURE_DEPENDENCE as ICE_MELTING_POINT_PRESSURE_DEPENDENCE,
)
from jaxmali.parameterizations.hydrology import GRAVITY

PMP_SLOPE_PB1982 = 9.7456e-8  # K/Pa, mpas_li_diagnostic_vars.F PB1982 branch
IDEAL_GAS_CONSTANT = 8.314  # J mol^-1 K^-1 (mpas_li_constants.F)

# The Paterson–Budd (1982) two-branch Arrhenius constants, identical literals in MALI
# (mpas_li_diagnostic_vars.F) and Albany (ViscosityFO_Def.hpp:27-32); both implementations below
# read these.
PB1982_A0_COLD = 3.613e-13  # [Pa^-3 s^-1]
PB1982_A0_WARM = 1.733e3
PB1982_Q_COLD = 60.0e3  # [J mol^-1]
PB1982_Q_WARM = 139.0e3
PB1982_SWITCH_T = 263.15  # [K]


def paterson_budd_flow_rate_albany(
    temperature: jax.Array, *, own_domain: bool = False
) -> jax.Array:
    """Albany's flow rate of temperature.

    Albany's ``flowRate(T)`` exactly (``ViscosityFO_Def.hpp:178-181``): cold branch below the switch
    with the 150 K floor, warm branch at and above it. ``temperature`` is Albany's
    (pressure-corrected, P0) value; SI output. Both branches are finite with finite gradients for T
    > 0, so the ``where`` is NaN-safe there.

    ``own_domain``, a declared spelling, off (`core/config.FO_SPELLINGS`'s
    ``fo_flow_rate_branches``). Albany's ternary evaluates one branch; a ``where`` evaluates both
    and its transpose multiplies the unselected branch's derivative by zero, so that derivative must
    be finite. The warm branch's ``(Q/R t²)·exp(−Q/(R t))`` is inf × 0 = NaN at t = 0 K (a prism
    whose admitted cells are all at the ice-free 0 K), so under ``own_domain`` the warm branch reads
    the switch temperature below the switch, its value discarded. The value is the default's at
    every T; the first and second derivatives are the default's bitwise wherever the default's are
    finite (`test_rheology_laws.py`), and finite at 0 K.

    Args:
        temperature: Albany's pressure-corrected temperature [K].
        own_domain: The declared spelling ``fo_flow_rate_branches``: the warm branch reads the
            switch temperature below the switch.

    Returns:
        The flow rate factor ``A`` [Pa^-3 s^-1].
    """
    t = jnp.asarray(temperature)
    cold = t < PB1982_SWITCH_T
    t_warm = jnp.where(cold, PB1982_SWITCH_T, t) if own_domain else t
    return jnp.where(
        cold,
        PB1982_A0_COLD * jnp.exp(-PB1982_Q_COLD / IDEAL_GAS_CONSTANT / jnp.maximum(t, 150.0)),
        PB1982_A0_WARM * jnp.exp(-PB1982_Q_WARM / IDEAL_GAS_CONSTANT / t_warm),
    )


def pressure_corrected_temperature_albany(
    temperature: jax.Array,
    depth_km: jax.Array,
    *,
    clausius: float,
    rho_ice: float,
    gravity: float,
    melting_t: float = 273.15,
) -> jax.Array:
    """Albany's pressure-corrected temperature.

    Albany's pressure-corrected temperature
    (``PressureCorrectedTemperature_Def.hpp:52-56,78``):
    ``T* = min(T + β·1000·ρᵢ·g·depth, T_melt)`` with depth in km. β is
    whatever the deck/physical-parameters carry — MALI marshals
    ``iceMeltingPointPressureDependence = 7.9e-8`` (``mpas_li_constants.F:67``),
    not the 9.7456e-8 its own PB1982 branch uses.

    Args:
        temperature: The temperature [K].
        depth_km: The depth below the upper surface [km].
        clausius: The pressure-melting slope ``β`` [K Pa^-1].
        rho_ice: The ice density [kg m^-3].
        gravity: The gravitational acceleration [m s^-2].
        melting_t: The melting temperature [K].

    Returns:
        The pressure-corrected temperature [K].
    """
    coeff = clausius * 1000.0 * rho_ice * gravity
    return jnp.minimum(jnp.asarray(temperature) + coeff * jnp.asarray(depth_km), melting_t)


def glen_flow_factor(a: "float | jax.Array", *, n: float, rate_scaling: float) -> jax.Array:
    """Glen's-law viscosity prefactor ``½(rate_scaling·A)^{-1/n}``.

    Glen's-law viscosity prefactor ``½(rate_scaling·A)^{-1/n}`` (``ViscosityFO_Def.hpp:298,309``);
    ``rate_scaling`` converts A's units into the solver's internal system (Albany:
    ``scyr·1000^{n+1}``).

    Args:
        a: The flow rate factor ``A``.
        n: Glen's exponent.
        rate_scaling: The factor converting ``A``'s units into the solver's.

    Returns:
        The viscosity prefactor.
    """
    return 0.5 * (rate_scaling * a) ** (-1.0 / n)


def glen_effective_viscosity(
    flow_factor: jax.Array, strain_rate_sq: jax.Array, *, n: float, regularization: float
) -> jax.Array:
    """Glen's-law effective viscosity ``μ = flow_factor · (ε̇² + ff)^{(1/n − 1)/2}``.

    Glen's-law effective viscosity ``μ = flow_factor · (ε̇² + ff)^{(1/n − 1)/2}``
    (``ViscosityFO_Def.hpp:203,262-263``); ``regularization`` is the homotopy fudge factor
    ``ff = 10^{-10γ}``. Albany's kernel form; a smooth form would be a declared variant, not this
    function.

    Args:
        flow_factor: The prefactor (:func:`glen_flow_factor`).
        strain_rate_sq: The effective strain rate squared ``ε̇²`` at the QPs.
        n: Glen's exponent.
        regularization: The homotopy fudge factor ``ff``.

    Returns:
        The effective viscosity ``μ``.
    """
    return flow_factor * (strain_rate_sq + regularization) ** (0.5 * (1.0 / n - 1.0))


def stiffened_viscosity(mu: jax.Array, stiffening_factor_log: jax.Array) -> jax.Array:
    """Albany's stiffening modifier ``μ ← μ · exp(log s)``.

    Albany's stiffening modifier ``μ ← μ · exp(log s)`` (``LandIce_ViscosityFO_Def.hpp:289``),
    evaluated on the QP-interpolated log field.

    Separate from :func:`glen_effective_viscosity` because Albany applies it at ``:289``, after and
    apart from the base viscosity at ``:203,262-263``; one function per evaluator step keeps every
    line citable against its source.

    It takes the log, and the signature matters: the nodal field Albany consumes is ``log s``
    (``interfaceWithMPAS/Interface.cpp:217``) and it is interpolated to quadrature points before the
    exponential (``StokesFOBase.cpp:592-593``, a plain ``QP_VAL`` P1 interpolation, not the P0 path
    temperature takes), so the factor seen at a QP is ``Π_a s_a^{N_a(qp)}``, a basis-weighted
    geometric mean of the element's nodal stiffnesses. Interpolating ``s`` and exponentiating
    afterwards is a different, smoother field, and would not reproduce Albany.

    ``Use Stiffening Factor`` defaults false in the evaluator (``ViscosityFO_Def.hpp:45``) and the
    MPAS interface overrides it true (``interfaceWithMPAS/Interface.cpp:818``), so it is live on
    every deck that does not declare it.

    The control variable: ``d/ds log s = 1/s``, so inverting for ``s`` directly stiffens without
    limit as ``s → 0``. Albany registers ``stiffening_factor_log`` rather than ``s``, which removes
    the positivity constraint and the blow-up together; log space is the control transform for any
    inversion over stiffness. The interface speaks linear ``s`` in both backends, so both declare
    the same units. Non-positive ``s`` is refused at field construction rather than returning a
    silent NaN under ``jax.grad``.

    Args:
        mu: The effective viscosity at the QPs.
        stiffening_factor_log: The stiffening factor's log ``log s`` at the QPs.

    Returns:
        The stiffened viscosity.
    """
    return mu * jnp.exp(stiffening_factor_log)


def paterson_budd_flow_param(
    temperature: jax.Array,
    thickness: jax.Array,
    layer_center_sigma: jax.Array,
    *,
    rho_ice: float,
) -> jax.Array:
    """PB1982 rate factor per cell and layer, in SI units.

    PB1982 rate factor per (cell, layer), SI units, MALI's branch in MALI's order
    (``mpas_li_diagnostic_vars.F:473-494``): ``T' = max(223.15, min(273.15, T + slope·H·ρ·g·σ))``
    with the product taken left to right, the warm pair strictly above 263.15 K,
    ``A = A0 exp(−1·Q / (R T'))``, and zero on ice-free cells (``thickness <= 0``).

    ``temperature``: (n_cells, n_levels) [K] (file layout, layer centers); ``layer_center_sigma``:
    (n_levels,). Returns (n_cells, n_levels).

    Every partial product is materialised: unheld, XLA:CPU reassociates the chain of multiplications
    by literal constants and contracts ``T + c·σ`` into a fused multiply-add, where MALI's build
    rounds each apart. Held, the correction, ``T'`` and the exponent are MALI's bitwise; the one
    difference left from MALI's ``flowParamA`` is the exponential's library (MALI's vectorised loop
    calls glibc libmvec's ``exp``, ours is XLA's), each within a few ulp. Crevasse-depth calving
    reads this A.

    Args:
        temperature: The temperature per cell and layer center [K].
        thickness: The ice thickness per cell [m].
        layer_center_sigma: The layer centers' sigma.
        rho_ice: The ice density [kg m^-3].

    Returns:
        The rate factor per cell and layer [Pa^-3 s^-1].
    """
    t = jnp.asarray(temperature, dtype=jnp.float64)
    h = jnp.asarray(thickness, dtype=jnp.float64)
    sigma = jnp.asarray(layer_center_sigma, dtype=jnp.float64)

    def held(x: jax.Array) -> jax.Array:
        return jnp.where(x == x, x, 0.0)  # # materialised: no reassociation or contraction

    c = held(held(held(PMP_SLOPE_PB1982 * h) * rho_ice) * GRAVITY)
    corr = held(c[:, None] * sigma[None, :])
    t_corr = jnp.minimum(273.15, t + corr)
    t_corr = jnp.maximum(223.15, t_corr)
    warm = t_corr > PB1982_SWITCH_T
    a0 = jnp.where(warm, PB1982_A0_WARM, PB1982_A0_COLD)
    q = jnp.where(warm, PB1982_Q_WARM, PB1982_Q_COLD)
    a = a0 * jnp.exp(-1.0 * q / (IDEAL_GAS_CONSTANT * t_corr))
    return jnp.where(h[:, None] > 0.0, a, 0.0)


def flow_param_a(
    temperature: jax.Array,
    thickness: jax.Array,
    layer_center_sigma: jax.Array,
    *,
    calculation: str,
    default_a: float,
    rho_ice: float,
) -> jax.Array:
    """MALI's flow-parameter calculation dispatch.

    MALI's ``config_flowParamA_calculation`` dispatch — 'constant' or
    'PB1982'; any other value raises (options are supported or refused,
    never silently defaulted). Returns (n_cells, n_levels) SI rate factor.

    Args:
        temperature: The temperature per cell and layer center [K].
        thickness: The ice thickness per cell [m].
        layer_center_sigma: The layer centers' sigma.
        calculation: ``config_flowParamA_calculation``: ``'constant'`` or ``'PB1982'``.
        default_a: The constant rate factor [Pa^-3 s^-1].
        rho_ice: The ice density [kg m^-3].

    Returns:
        The rate factor per cell and layer [Pa^-3 s^-1].

    Raises:
        ValueError: If ``calculation`` is another value.
    """
    if calculation == "constant":
        n_cells = jnp.shape(thickness)[0]
        n_levels = jnp.shape(layer_center_sigma)[0]
        return jnp.full((n_cells, n_levels), float(default_a), dtype=jnp.float64)
    if calculation == "PB1982":
        return paterson_budd_flow_param(temperature, thickness, layer_center_sigma, rho_ice=rho_ice)
    raise ValueError(
        f"config_flowParamA_calculation={calculation!r} is not implemented here "
        "(supported: 'constant', 'PB1982'; 'CP2010' is an implementation item "
        "the first consuming fixture promotes)"
    )


def viscous_dissipation(
    mu: jax.Array, strain_rate_sq: jax.Array, *, seconds_per_year: float
) -> jax.Array:
    """Albany's viscous heating ``Phi = (1/scyr) · 4 · mu · eps_sq``.

    Albany's viscous heating ``Phi = (1/scyr) · 4 · mu · eps_sq``
    (``LandIce_Dissipation_Def.hpp:44``), the QP dissipation the thermal equation's heating term
    consumes.

    The form is Albany's exactly, including the ``1/scyr``. Both arguments are the solver's own
    per-QP quantities in Albany's units (``mu`` from :func:`glen_effective_viscosity` after
    :func:`stiffened_viscosity`, ``eps_sq`` the same effective-strain invariant the viscosity was
    evaluated at), so the factor converts the per-year rate the residual works in to the per-second
    rate MALI's column solve expects. The ``4`` is Albany's own coefficient for its ``eps_sq``
    convention, not to be re-derived from a textbook ``2 mu e:e``: the two conventions differ by how
    ``eps_sq`` is defined, and Albany's definition is the one the viscosity uses.

    It is a constitutive relation between viscosity, strain rate and heat, so it is a law:
    ``solver/fo`` may evaluate it on interpolated QP fields but may not define it
    (``tests/unit/test_architecture.py`` enforces the direction). The MALI backend reaches the same
    number through Albany instead, so it has no call site here.

    Args:
        mu: The effective viscosity at the QPs.
        strain_rate_sq: The effective strain rate squared ``ε̇²`` at the QPs.
        seconds_per_year: Albany's seconds per year ``scyr``.

    Returns:
        The dissipation per QP.
    """
    return (4.0 / seconds_per_year) * jnp.asarray(mu) * jnp.asarray(strain_rate_sq)
