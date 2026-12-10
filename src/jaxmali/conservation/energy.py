"""MALI's 'temperature' vertical thermal solver.

Built line for line from ``mpas_li_thermal.F`` (the 'temperature' branch of ``li_thermal_solver``,
``config_thermal_solver='temperature'``): per-column implicit backward-Euler vertical diffusion on
the sigma grid with a Dirichlet surface row, a floating-base Dirichlet at the seawater freezing
point or a grounded-base flux/PMP-switching row, interior strain heating as a source, then
post-solve internal PMP capping (excess heat drained to the bed) and the grounded basal energy
budget (geothermal + friction + conduction -> basal melt, freeze-on limited by the basal water
layer). All temperatures in the API are Kelvin, matching MALI's state; the solve works in Celsius
internally, as the source does.

Constants are MALI's standalone-build values (``mpas_li_constants.F``): cp_ice 2009, k_ice 2.1, L
335e3, g 9.80616, PMP slope 7.9e-8, ocean freezing -1.92 - 7.53e-4*depth. Layer ordering is
(n_levels, n_cells) with level 0 at the surface, matching the file layout of ``temperature``
transposed.

Horizontal advection is not here: MALI advects temperature as a per-layer tracer inside
``li_advection`` (``conservation/transport.advect_layers`` + ``apply_mass_balance_layers`` +
``vertical_remap``). The thermal column solve runs before advection in MALI's step
(``mpas_li_time_integration_fe_rk.F:291`` precedes the advection call at ``:1193``), and within
advection the order is advect -> mass-balance application -> sigma remap.

The whole solve is smooth by branches (jnp.where selections), so temperature gradients (T ->
viscosity -> u) flow through it.
"""

import types
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.conservation.mass import (
    DrainedBasalMassBalance,
    apply_mass_balance_layers,
    basal_mass_balance_after_advection,
    masked_surface_source,
)
from jaxmali.conservation.transport import (
    advect_layers,
    column_sum,
    fct_advect,
    fct_layer_step,
    held,
    mali_sigma_grid,
    quotient,
    vertical_remap,
)

# CP_ICE lives in core/constants.py; re-exported because this module's name for it is public API
# (the thermal consumers import it).
from jaxmali.core.constants import CP_ICE, GRAVITY, SECONDS_PER_YEAR
from jaxmali.core.constants import (
    ICE_MELTING_POINT_PRESSURE_DEPENDENCE as PMP_PRESSURE_DEPENDENCE,
)
from jaxmali.core.state import ModelState, forcing_at, forcing_parts
from jaxmali.mesh.mesh import Mesh

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from jaxmali.conservation.transport import FCTScheme
    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import Provider
    from jaxmali.forcing.streams import StepMeanField
    from jaxmali.model import Process
    from jaxmali.parameterizations.damage import DamageRule
    from jaxmali.parameterizations.surface import LapsedField

# mpas_li_constants.F (standalone, non-ESM branch)
ICE_CONDUCTIVITY = 2.1  # W/m/K
LATENT_HEAT_ICE = 335.0e3  # J/kg
KELVIN_TO_CELSIUS = 273.15
#: MALI's Registry default for `temperature` (`Registry.xml:1929`), the value MPAS allocates the
#: field with and therefore what its pad cell (index nCells + 1) holds, which no stream writes: the
#: FCT bounds read it at a domain-boundary cell (`transport.fct_advect`'s pad)
REGISTRY_TEMPERATURE_K = 273.15
OCEAN_FREEZING_SURFACE = -1.92  # deg C
OCEAN_FREEZING_DEPTH_DEPENDENCE = -7.53e-4  # deg C / m


def dsigma_terms(layer_center_sigma: "jax.Array", layer_interface_sigma: "jax.Array") -> tuple:
    """The precomputed vertical-grid factors of ``li_thermal_init``.

    The precomputed vertical-grid factors of ``li_thermal_init`` (mpas_li_thermal.F:279-300):
    dsigmaTerm(k,1) couples layer k to the temperature point above (surface for k=0),
    dsigmaTerm(k,2) to the point below (bed for the last layer).

    Args:
        layer_center_sigma: The layers' midpoint sigma coordinates, top down.
        layer_interface_sigma: The layer interfaces' sigma coordinates, top down.

    Returns:
        The reciprocals of each layer's width times its distance to the midpoint above and to the
        one below.
    """
    sc = jnp.asarray(layer_center_sigma)
    si = jnp.asarray(layer_interface_sigma)
    width = si[1:] - si[:-1]  # layer widths
    above = jnp.concatenate([sc[:1] - si[:1], sc[1:] - sc[:-1]])
    below = jnp.concatenate([sc[1:] - sc[:-1], si[-1:] - sc[-1:]])
    return 1.0 / (width * above), 1.0 / (width * below)


def _tridiag_solve(
    sub: "jax.Array", diag: "jax.Array", sup: "jax.Array", rhs: "jax.Array"
) -> "jax.Array":
    """Thomas algorithm via lax.scan.

    Thomas algorithm via lax.scan (differentiable; the system is diagonally dominant by
    construction, as MALI's tridiag_solver assumes). MALI's ``tridiag_solver``
    (``mpas_li_thermal.F:3110-3124``) in its operation order, each product held against XLA's
    contraction under jit.

    Args:
        sub: The subdiagonal, per row.
        diag: The diagonal, per row.
        sup: The superdiagonal, per row.
        rhs: The right-hand side, per row.

    Returns:
        The solution, per row.
    """

    def fwd(carry: "tuple[jax.Array, jax.Array]", row: tuple) -> tuple[tuple, tuple]:
        c_prev, d_prev = carry
        a, b, c, d = row
        denom = b - held(a * c_prev)
        c_new = c / denom
        d_new = (d - held(a * d_prev)) / denom
        return (c_new, d_new), (c_new, d_new)

    _, (c_p, d_p) = jax.lax.scan(fwd, (jnp.zeros(()), jnp.zeros(())), (sub, diag, sup, rhs))

    def bwd(x_next: "jax.Array", row: tuple) -> tuple:
        c, d = row
        x = d - held(c * x_next)
        return x, x

    _, xs = cast(
        "tuple[Any, jax.Array]", jax.lax.scan(bwd, jnp.zeros(()), (c_p, d_p), reverse=True)
    )
    return xs


def _has_step_parts(provider: object) -> bool:
    """Whether a forcing provider takes a step rule.

    Whether a forcing provider takes a step rule (`forcing.streams.StepMeanField`, or a corrected
    forcing whose record does).

    Args:
        provider: A forcing provider, or a corrected forcing over one.

    Returns:
        Whether the provider, or the one it corrects, has ``step_parts``.
    """
    base = getattr(provider, "base", provider) if hasattr(provider, "at_state") else provider
    return hasattr(base, "step_parts")


def accumulation_weighted_air_temperature(
    sat_parts: "tuple[jax.Array, jax.Array, jax.Array, jax.Array]",
    smb_parts: "tuple[jax.Array, jax.Array, jax.Array, jax.Array]",
    air: "jax.Array | None",
) -> "jax.Array":
    """The new ice's tracer temperature [K] over a step under the step rules.

    Each alarm-grid interval's boundary ``min(T_air, 0 °C)`` for its share of the step's
    accumulation, ``Σ w a⁺ T / Σ w a⁺``; MALI's month-long steps add each month's accumulation at
    that month's temperature (``mpas_li_advection.F:991-998``, ``:1262``). ``sat_parts`` /
    ``smb_parts`` are the two providers' `core.state.forcing_parts` on one alarm grid (the
    boundary's law applied, the SMB's records corrected); ``air`` is returned inside one interval
    (the record in force, the default's) and where no interval accumulates (the step's boundary
    mean).

    Args:
        sat_parts: The air temperature's step parts (``StepMeanField.step_parts``).
        smb_parts: The surface mass balance's step parts.
        air: The air temperature in force [K], where the step lies in one interval.

    Returns:
        The air temperature weighted by each interval's accumulation over the step [K]; ``air``
        where the step lies in one interval or nothing accumulates.
    """
    inside, _, shares, temp = sat_parts
    acc = jnp.maximum(smb_parts[3], 0.0)
    den = jnp.tensordot(shares, acc, axes=1)
    num = jnp.tensordot(shares, acc * temp, axes=1)
    weighted = jnp.where(den > 0.0, num / jnp.where(den > 0.0, den, 1.0), cast("jax.Array", air))
    return jnp.where(inside, cast("jax.Array", air), weighted)


def surface_boundary_air_temperature(air_temperature: "ArrayLike") -> "jax.Array":
    """The air temperature at the column's surface and for the new ice's tracer.

    The air temperature [K] the column solve's surface row and the new ice's tracer apply,
    ``min(T_air, 0 °C)`` (``mpas_li_thermal.F:945``, ``mpas_li_advection.F:1262``): the solve's own
    ``min(0, T_air - 273.15)`` of it is that of ``T_air`` bitwise (equal below the melting point, 0
    above it). ``sat_step_rule = window_mean`` takes the step's mean of this, as MALI's month-long
    steps apply it, not of the air temperature.

    Args:
        air_temperature: The air temperature per cell [K].

    Returns:
        The air temperature capped at the melting point [K].
    """
    return jnp.minimum(jnp.asarray(air_temperature), KELVIN_TO_CELSIUS)


@partial(jax.jit, static_argnames=())
def vertical_temperature_solve(
    temperature: "ArrayLike",
    thickness: "ArrayLike",
    surface_air_temperature: "jax.Array | None",
    heat_dissipation: "ArrayLike",
    basal_heat_flux: "jax.Array",
    basal_friction_flux: "jax.Array",
    basal_temperature: "ArrayLike",
    basal_water_thickness: "jax.Array | None",
    floating_mask: "ArrayLike",
    *,
    layer_center_sigma: "jax.Array",
    layer_interface_sigma: "ArrayLike",
    dt_seconds: "float | jax.Array",
    rho_ice: float,
    rho_ocean: float,
    thermal_thickness: float,
) -> "dict[str, jax.Array]":
    """One implicit vertical step of MALI's 'temperature' solver, all columns.

    Args (shapes: (L, C) layered, (C,) per-cell; Kelvin; W/m^2 fluxes;
    heat_dissipation in deg/s as MALI carries it):
      temperature, thickness, surface_air_temperature, heat_dissipation,
      basal_heat_flux (geothermal, positive up), basal_friction_flux (>= 0),
      basal_temperature (previous, for the PMP/flux switch),
      basal_water_thickness (m), floating_mask (bool).

    Returns a dict: temperature, surface_temperature, basal_temperature (K), grounded_basal_mass_bal
    (kg/m^2/s, < 0 melting — MALI books m/s * rhoi), drained_internal_melt_rate (m/s per layer),
    basal_water_thickness (m), basal_conductive_flux / surface_conductive_flux (W/m^2, positive
    down).

    Args:
        temperature: Each layer's temperature per cell, ``(L, C)`` [K].
        thickness: The ice thickness per cell [m].
        surface_air_temperature: The surface air temperature per cell [K].
        heat_dissipation: Each layer's heat dissipation per cell [deg s^-1].
        basal_heat_flux: The geothermal flux per cell, positive up [W m^-2].
        basal_friction_flux: The basal friction heating per cell, at least zero [W m^-2].
        basal_temperature: The previous basal temperature per cell [K], for the melting-point or
            flux switch.
        basal_water_thickness: The basal water thickness per cell [m].
        floating_mask: Whether each cell floats.
        layer_center_sigma: The layers' midpoint sigma coordinates, top down.
        layer_interface_sigma: The layer interfaces' sigma coordinates, top down.
        dt_seconds: The step's length [s].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        thermal_thickness: The least thickness the column solve acts on [m]
            (``config_thermal_thickness``).

    Returns:
        The fields the paragraph above names, by name.
    """
    column_inputs = _column_inputs(
        basal_temperature,
        floating_mask,
        heat_dissipation,
        layer_center_sigma,
        layer_interface_sigma,
        surface_air_temperature,
        temperature,
        thickness,
    )
    active = column_inputs.h > thermal_thickness

    # Surface row: Dirichlet at min(0, air temperature) [:948].
    t_sfc = jnp.minimum(0.0, column_inputs.airt)

    # Basal boundary values. The draft is MALI's `thickness * rhoi/rhoo`, left to right
    # (`mpas_li_thermal.F:923`), its product held from the freezing point's add (`:924`, no FMA in
    # MALI's build). Every division by a scalar in this solve is a `quotient`: XLA divides by a
    # broadcast as a reciprocal multiply, which is not MALI's quotient.
    bed_cond, pmp_bed, sfc_cond, t_new, t_sfc_new, tb_new = _column_solve(
        active,
        basal_friction_flux,
        basal_heat_flux,
        column_inputs.d1,
        column_inputs.d2,
        dt_seconds,
        column_inputs.floating,
        column_inputs.h,
        column_inputs.q,
        rho_ice,
        rho_ocean,
        column_inputs.sc,
        column_inputs.t,
        t_sfc,
        column_inputs.tb_prev,
    )

    # Internal PMP capping, temperature branch (basal_melt_grounded_ice): excess heat above the
    # layer PMP drains to the bed as melt. MALI's own arithmetic:
    # `pmpTemperature = -dependence*rhoi*gravity*thickness*layerCenterSigma` (`:2971`, the column's
    # product held from the sigma's so XLA cannot reassociate the chain of constants),
    # `meltEnergy = rhoi*cp_ice * (T
    # - Tpmp) * layerThickness` and its quotient by `rhoi * latent_heat_ice *
    #   deltat` (`:2875-2877`), not the form with rhoi cancelled
    drained, t_new = _drained_internal_melt(
        active, dt_seconds, column_inputs.h, rho_ice, column_inputs.sc, column_inputs.si, t_new
    )
    free = _basal_free_melt(basal_friction_flux, basal_heat_flux, bed_cond, rho_ice)
    # The divisor is hidden from the algebraic simplifier, which keeps the film MALI's inside the
    # compiled scan. XLA rewrites `A / c` for a broadcast constant `c` into `A * (1/c)`, and a
    # reciprocal multiply is not the correctly rounded quotient: on an exhausting film it can be 1
    # ulp low, `dt * supply` then no longer rounds back to `w`, and the film keeps a residue MALI
    # does not have, so the `== 0` predicate at `:2933-2936` reads false and the bed stays pinned at
    # the pressure-melting point where MALI backs it off by 0.01 K. At
    # `vertical_temperature_solve`'s own jit boundary XLA emits a true `divide`; inlined into a
    # larger program (an outer `jit`, and `model.forward`'s single traced `lax.scan`) the constant
    # folds and the rewrite fires. `optimization_barrier` on the divisor is the fix, and the divisor
    # is the only place it works: on the quotient, on `prod`, or on `(prod, w)` it does not, since
    # the simplifier has already rewritten the divide by then. `jnp.full_like` makes the divisor an
    # array so the barrier has something to hold; the value is unchanged. The `prod == prod` select
    # below is the second guard.
    supply = basal_water_thickness / jax.lax.optimization_barrier(
        jnp.full_like(cast("jax.Array", basal_water_thickness), dt_seconds)
    )  # what one step can freeze on
    gbmb, grounded, water = _basal_melt_and_film(
        active, basal_water_thickness, dt_seconds, column_inputs.floating, free, supply
    )

    # Grounded basal temperature clamped at PMP (:2925); freeze-on with no
    # water backs Tb off the PMP by 0.01 so the flux row re-engages next step
    # (:2933-2936, the predicate verbatim).
    tb_new = _limit_basal_temperature(gbmb, grounded, pmp_bed, tb_new, water)

    # Thermally inactive columns: everything reset to 0 C (:1249-1257).
    t_new = jnp.where(active[None, :], t_new, 0.0)
    t_sfc_new = jnp.where(active, t_sfc_new, 0.0)
    tb_new = jnp.where(active, tb_new, 0.0)
    drained = jnp.where(active[None, :], drained, 0.0)

    return {
        "temperature": t_new + KELVIN_TO_CELSIUS,
        "surface_temperature": t_sfc_new + KELVIN_TO_CELSIUS,
        "basal_temperature": tb_new + KELVIN_TO_CELSIUS,
        "grounded_basal_mass_bal": gbmb * rho_ice,  # kg/m^2/s, MALI's booking
        "drained_internal_melt_rate": drained,
        "basal_water_thickness": water,
        "surface_conductive_flux": jnp.where(active, sfc_cond, 0.0),
        "basal_conductive_flux": jnp.where(active, bed_cond, 0.0),
    }


def _column_inputs(
    basal_temperature: "ArrayLike",
    floating_mask: "ArrayLike",
    heat_dissipation: "ArrayLike",
    layer_center_sigma: "jax.Array",
    layer_interface_sigma: "ArrayLike",
    surface_air_temperature: "jax.Array | None",
    temperature: "ArrayLike",
    thickness: "ArrayLike",
) -> "types.SimpleNamespace":
    """The column solve's inputs: the vertical grid's factors and the state's fields.

    Args:
        basal_temperature: The previous basal temperature per cell [K], for the melting-point or
            flux switch.
        floating_mask: Whether each cell floats.
        heat_dissipation: Each layer's heat dissipation per cell [deg s^-1].
        layer_center_sigma: The layers' midpoint sigma coordinates, top down.
        layer_interface_sigma: The layer interfaces' sigma coordinates, top down.
        surface_air_temperature: The surface air temperature per cell [K].
        temperature: Each layer's temperature per cell, ``(L, C)`` [K].
        thickness: The ice thickness per cell [m].

    Returns:
        A namespace: ``airt``, the surface air temperature [deg C]; ``d1``, the layers' coupling
        factors to the point above; ``d2``, the layers' coupling factors to the point below;
        ``floating``, the floating columns; ``h``, the ice thickness [m]; ``q``, the heat
        dissipation [deg s^-1]; ``sc``, the layer midpoints' sigma coordinates; ``si``, the layer
        interfaces' sigma coordinates; ``t``, the layer temperatures [deg C]; ``tb_prev``, the
        step's starting basal temperature [deg C].
    """
    sc = jnp.asarray(layer_center_sigma)
    si = jnp.asarray(layer_interface_sigma)
    d1, d2 = dsigma_terms(sc, si)

    t = jnp.asarray(temperature) - KELVIN_TO_CELSIUS  # (L, C), Celsius
    airt = jnp.asarray(surface_air_temperature) - KELVIN_TO_CELSIUS
    tb_prev = jnp.asarray(basal_temperature) - KELVIN_TO_CELSIUS
    h = jnp.asarray(thickness)
    q = jnp.asarray(heat_dissipation)
    floating = jnp.asarray(floating_mask)
    return types.SimpleNamespace(
        airt=airt, d1=d1, d2=d2, floating=floating, h=h, q=q, sc=sc, si=si, t=t, tb_prev=tb_prev
    )


def _column_solve(
    active: "jax.Array",
    basal_friction_flux: "jax.Array",
    basal_heat_flux: "jax.Array",
    d1: "jax.Array",
    d2: "jax.Array",
    dt_seconds: "float | jax.Array",
    floating: "jax.Array",
    h: "jax.Array",
    q: "jax.Array",
    rho_ice: "float",
    rho_ocean: "float",
    sc: "jax.Array",
    t: "jax.Array",
    t_sfc: "jax.Array",
    tb_prev: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]":
    """The implicit vertical solve: the new temperatures and the boundary conditions.

    Args:
        active: The columns thicker than the thermal thickness, which the solve updates.
        basal_friction_flux: The basal friction heating per cell, at least zero [W m^-2].
        basal_heat_flux: The geothermal flux per cell, positive up [W m^-2].
        d1: The layers' coupling factors to the point above.
        d2: The layers' coupling factors to the point below.
        dt_seconds: The step's length [s].
        floating: The floating columns.
        h: The ice thickness [m].
        q: The heat dissipation per layer.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sc: The layer midpoints' sigma coordinates.
        t: The layer temperatures [deg C].
        t_sfc: The surface temperature [deg C], the air's capped at 0.
        tb_prev: The step's starting basal temperature [deg C].

    Returns:
        ``bed_cond``, the conductive flux at the bed, from the base into the lowest layer;
        ``pmp_bed``, the pressure-melting point at the bed [deg C]; ``sfc_cond``, the conductive
        flux at the surface; ``t_new``, the solved layer temperatures [deg C]; ``t_sfc_new``, the
        solved surface temperature [deg C]; ``tb_new``, the solved basal temperature [deg C].
    """
    draft_depth = quotient(h * rho_ice, rho_ocean)
    tb_floating = OCEAN_FREEZING_SURFACE + held(OCEAN_FREEZING_DEPTH_DEPENDENCE * draft_depth)
    pmp_bed = -PMP_PRESSURE_DEPENDENCE * rho_ice * GRAVITY * h
    tb_bc = jnp.where(floating, tb_floating, tb_prev)  # the value the switch inspects

    # `deltat * iceConductivity / (rhoi*cp_ice) / thickness**2` (`:2292`), left to right
    factor = quotient(dt_seconds * ICE_CONDUCTIVITY, rho_ice * CP_ICE) / jnp.maximum(h, 1e-30) ** 2
    # the flux row's `(basalFrictionFlux + basalHeatFlux) * dsigmaBot*thickness / iceConductivity`
    # (`:2334-2340`), formed on every column before the map: a mapped division by the constant
    # would be broadcast after any barrier (`quotient`)
    dsigma_bot = 1.0 - sc[-1]
    flux_rhs_all = quotient(
        (basal_friction_flux + basal_heat_flux) * dsigma_bot * h, ICE_CONDUCTIVITY
    )

    def column(
        t_col: "jax.Array",
        q_col: "jax.Array",
        t_sfc_c: "jax.Array",
        tb_c: "jax.Array",
        pmp_b: "jax.Array",
        fac: "jax.Array",
        is_floating: "np.ndarray | jax.Array",
        flux_rhs: "jax.Array",
    ) -> "jax.Array":
        # Rows 0..n_levels+1: surface, interior layers, base. held: compiled, `1 - (-fac*d1)` folds
        # to `1 + fac*d1` and contracts into a fused multiply-add, off MALI's diagonal
        # (`:2294-2296`)
        sub_i = held(-fac * d1)
        sup_i = held(-fac * d2)
        diag_i = 1.0 - sub_i - sup_i
        # `temperature + heatDissipation*deltat` (`:2297`), the product held from the add
        rhs_i = t_col + held(q_col * dt_seconds)

        # Basal row, three cases (temperature_matrix_elements:2333-2368):
        # floating -> Dirichlet; grounded at PMP (|Tb - Tpmp| < 0.001) ->
        # Dirichlet at Tpmp; else flux BC.
        at_pmp = jnp.abs(tb_c - pmp_b) < 0.001
        dirichlet = is_floating | at_pmp
        bed_value = jnp.where(is_floating, tb_c, pmp_b)
        sub_b = jnp.where(dirichlet, 0.0, -1.0)
        rhs_b = jnp.where(dirichlet, bed_value, flux_rhs)

        sub = jnp.concatenate([jnp.zeros(1), sub_i, sub_b[None]])
        diag = jnp.concatenate([jnp.ones(1), diag_i, jnp.ones(1)])
        sup = jnp.concatenate([jnp.zeros(1), sup_i, jnp.zeros(1)])
        rhs = jnp.concatenate([t_sfc_c[None], rhs_i, rhs_b[None]])
        return _tridiag_solve(sub, diag, sup, rhs)

    solution = jax.vmap(column, in_axes=(1, 1, 0, 0, 0, 0, 0, 0), out_axes=1)(
        t, q, t_sfc, tb_bc, pmp_bed, factor, floating, flux_rhs_all
    )  # (L+2, C)
    t_sfc_new = solution[0]
    t_new = solution[1:-1]
    tb_new = solution[-1]

    # Conductive fluxes, positive down (:1167-1173). The denominator is guarded for the gradient,
    # not the value. Both fluxes are returned through `jnp.where(active, ..., 0.0)` below, and
    # `gbmb` (hence `basal_water_thickness`) rides `bed_cond` through `net` under the same mask. So
    # at a thermally inactive column the value is masked and finite while an unguarded derivative
    # would be `0 * NaN = NaN` in every output downstream of this division. MALI's `solve_thermal`
    # drops the heating cotangents (`thermal_output_cotangents`, a declared refusal); the FO coupled
    # process carries them. Bitwise on every selected value by construction: `active` is exactly the
    # mask both consumers apply, so wherever the result is used `h_cond is h`.
    h_cond = jnp.where(active, h, 1.0)
    k_over_h = held(-ICE_CONDUCTIVITY / h_cond)  # `(-iceConductivity/thickness)` (`:1144-1146`)
    sfc_cond = quotient(k_over_h * (t_new[0] - t_sfc_new), sc[0])
    bed_cond = quotient(k_over_h * (tb_new - t_new[-1]), dsigma_bot)
    return bed_cond, pmp_bed, sfc_cond, t_new, t_sfc_new, tb_new


def _drained_internal_melt(
    active: "jax.Array",
    dt_seconds: "float | jax.Array",
    h: "jax.Array",
    rho_ice: "float",
    sc: "jax.Array",
    si: "jax.Array",
    t_new: "jax.Array",
) -> "tuple[jax.Array, jax.Array]":
    """The heat above each layer's pressure-melting point, drained to the bed as melt.

    Args:
        active: The columns thicker than the thermal thickness, which the solve updates.
        dt_seconds: The step's length [s].
        h: The ice thickness [m].
        rho_ice: The ice density [kg m^-3].
        sc: The layer midpoints' sigma coordinates.
        si: The layer interfaces' sigma coordinates.
        t_new: The solved layer temperatures [deg C].

    Returns:
        ``drained``, the melt each layer drains per second [m s^-1]; ``t_new``, the layer
        temperatures capped at their pressure-melting point [deg C].
    """
    pmp_col = held(held(-PMP_PRESSURE_DEPENDENCE * rho_ice * GRAVITY * h)[None, :] * sc[:, None])
    layer_h = held((si[1:] - si[:-1])[:, None] * h[None, :])
    excess = jnp.maximum(t_new - pmp_col, 0.0)
    melt_energy = held(held((rho_ice * CP_ICE) * excess) * layer_h)
    drained = jnp.where(
        active[None, :], quotient(melt_energy, rho_ice * LATENT_HEAT_ICE * dt_seconds), 0.0
    )
    t_new = jnp.minimum(t_new, pmp_col)
    return drained, t_new


def _basal_free_melt(
    basal_friction_flux: "jax.Array",
    basal_heat_flux: "jax.Array",
    bed_cond: "jax.Array",
    rho_ice: "float",
) -> "jax.Array":
    """The grounded columns' unlimited basal melt (below zero) or freeze-on (above) rate.

    Args:
        basal_friction_flux: The basal friction heating per cell, at least zero [W m^-2].
        basal_heat_flux: The geothermal flux per cell, positive up [W m^-2].
        bed_cond: The conductive flux at the bed, from the base into the lowest layer.
        rho_ice: The ice density [kg m^-3].

    Returns:
        The rate the basal energy budget gives, before freeze-on is limited [m s^-1].
    """
    # Grounded basal energy budget -> melt (< 0) or freeze-on (> 0, limited
    # by available basal water); eps11 zeroing as in the source
    # (``basal_melt_grounded_ice``, mpas_li_thermal.F:2829-2853).
    net = basal_friction_flux + basal_heat_flux + bed_cond
    net = jnp.where(jnp.abs(net) < 1.0e-11, 0.0, net)
    free = quotient(-net, LATENT_HEAT_ICE * rho_ice)  # # m/s, the unlimited rate (`:2819`)
    return free


def _basal_melt_and_film(
    active: "jax.Array",
    basal_water_thickness: "jax.Array | None",
    dt_seconds: "float | jax.Array",
    floating: "jax.Array",
    free: "jax.Array",
    supply: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The grounded basal mass balance, freeze-on limited to the water present, and the film left.

    Args:
        active: The columns thicker than the thermal thickness, which the solve updates.
        basal_water_thickness: The basal water thickness per cell [m].
        dt_seconds: The step's length [s].
        floating: The floating columns.
        free: The unlimited basal melt or freeze-on rate [m s^-1].
        supply: The freeze-on one step's film can supply [m s^-1].

    Returns:
        ``gbmb``, the grounded basal mass balance: melt below zero, freeze-on above; ``grounded``,
        the active grounded columns; ``water``, the basal water film after the step [m].
    """
    # The film update is MALI's own arithmetic, digit for digit. MALI limits freeze-on to the water
    # present (:2848-2851), updates the film as `basalWaterThickness - deltat*groundedBasalMassBal`
    # (:2852), clamps a negative result to 0 (:2855-2857) and, at :2933-2936, backs the bed off the
    # pressure-melting point by 0.01 K when
    # `groundedBasalMassBal > 0 .and. basalWaterThickness == 0`. That `== 0` is decided by MALI's
    # rounding: its compiled code rounds the product and the difference separately, so
    # `w - dt*(w/dt)` lands on exactly 0 on most draws and on a +-1e-19 residue on the rest, and a
    # film set to 0.0 exactly would miss every residue. Plain IEEE double arithmetic reproduces
    # MALI's residue. The select below is one of two guards that hold XLA to it (removing it breaks
    # the film even at this function's own jit boundary); the other is the barrier on `supply`'s
    # divisor above. The gates hold the compiler to both: a unit row against numpy's unfused result,
    # a fidelity row against MALI's own film field, and a row that drives this function inside a
    # traced `lax.scan`. Derivative-consistent: `where(p == p, p, 0)` has VJP `where(p == p, g, 0)`,
    # the identity wherever `p` is finite, and `jnp.maximum(w - prod, 0)`'s subgradient tie is inert
    # because its argument's derivative is exactly 0 on the supply-limited branch
    # (`d(w - dt*(w/dt))/dw = 1 - 1`), whichever side the tie is broken on.
    gbmb = jnp.where(free > 0.0, jnp.minimum(free, supply), free)
    grounded = active & ~floating
    gbmb = jnp.where(grounded, gbmb, 0.0)
    prod = dt_seconds * gbmb
    prod = jnp.where(prod == prod, prod, 0.0)  # # materialised: no fused multiply-add across it
    water_next = jnp.maximum(cast("jax.Array", basal_water_thickness) - prod, 0.0)
    water = jnp.where(grounded, water_next, cast("jax.Array", basal_water_thickness))
    return gbmb, grounded, water


def _limit_basal_temperature(
    gbmb: "jax.Array",
    grounded: "jax.Array",
    pmp_bed: "jax.Array",
    tb_new: "jax.Array",
    water: "jax.Array",
) -> "jax.Array":
    """The basal temperature capped at the pressure-melting point, backed off under freeze-on.

    Args:
        gbmb: The grounded basal mass balance: melt below zero, freeze-on above.
        grounded: The active grounded columns.
        pmp_bed: The pressure-melting point at the bed [deg C].
        tb_new: The solved basal temperature [deg C].
        water: The basal water film after the step [m].

    Returns:
        The solved basal temperature [deg C].
    """
    tb_new = jnp.where(grounded, jnp.minimum(tb_new, pmp_bed), tb_new)
    backoff = grounded & (gbmb > 0.0) & (water == 0.0) & (tb_new >= pmp_bed)
    tb_new = jnp.where(backoff, pmp_bed - 0.01, tb_new)
    return tb_new


def temperature_process(
    *,
    surface_air_temperature: "ArrayLike | Callable",
    basal_heat_flux: "ArrayLike",
    layer_fractions: "np.ndarray | jax.Array",
    layer_velocity_fn: "Callable[[Mesh, ModelState, Any, float], jax.Array | None]",
    basal_friction_flux_fn: "Callable[[Mesh, ModelState, Any], jax.Array | None] | None" = None,
    heat_dissipation_fn: "Callable[[Mesh, ModelState, Any], jax.Array | None] | None" = None,
    floating_mask_fn: Callable[[Mesh, ModelState, Any], jax.Array] | None = None,
    calculate_bmb: bool = False,
    smb_fn: Callable[[Any], jax.Array] | None = None,
    shelf_bmb_fn: Callable[[Any, ModelState], jax.Array] | None = None,
    bed_topography: "np.ndarray | jax.Array | None" = None,
    dt_seconds_per_year: float = SECONDS_PER_YEAR,
    fct: "FCTScheme | None" = None,
    damage: "DamageRule | None" = None,
) -> "Process":
    """Prognostic temperature, in MALI's order.

    The thermal column solve first (``mpas_li_time_integration_fe_rk.F:291``), then per-layer
    advection with sigma remap. Only composed when ``config_thermal_solver`` is prognostic, MALI's
    own switch; the static configuration ('none') leaves ``state.T`` None and never builds this
    process.

    ``layer_velocity_fn(mesh, state, controls, t) -> (n_levels, n_edges)`` supplies layer-midpoint
    normal velocities in m/yr (the solver's layered output, or recorded fields in machinery gates).
    Thickness stays with ``continuity_process``: depth-averaged upwind is algebraically per-layer
    'fo' on same-sign columns (the pinned identity), so H and T advect consistently to that
    identity. Dissipation and friction default to zero (cold interior); the solver's heating wires
    in through the ``*_fn`` hooks.

    ``fct`` (``config_tracer_advection = 'fct'``): a `transport.FCTScheme`, under which the
    temperature is advected as MALI's FCT advects it (``mpas_li_advection.F:505-527``): the
    thickness pass first, at the step's masks, then the tracer pass on the old layers with the
    thickness pass's edge flux; the mass balance and the remap act on the thickness pass's layers.
    ``None`` is the upwind program unchanged.

    ``damage`` (``config_calculate_damage``): a `damage.DamageRule`, under which a state whose
    ``damage`` a writer opened carries MALI's damage through this stage (``damage_stage``); a state
    without it, and ``None``, run the program unchanged.

    Args:
        surface_air_temperature: The surface air temperature per cell [K], or a provider read
            through ``forcing_at``.
        basal_heat_flux: The geothermal flux per cell, positive up [W m^-2].
        layer_fractions: MALI's layer thickness fractions, top down.
        layer_velocity_fn: The layer-midpoint normal velocities at a state [m yr^-1].
        basal_friction_flux_fn: The basal friction heating at a state, or None for none.
        heat_dissipation_fn: The heat dissipation at a state, or None for none.
        floating_mask_fn: Each cell's floating bit at a state, or None for the flotation law's.
        calculate_bmb: Whether the column solve's basal melt is booked
            (``config_thermal_calculate_bmb``).
        smb_fn: The surface mass balance provider, for the layered mass balance and the new ice's
            tracer, or None.
        shelf_bmb_fn: The floating basal mass balance at a time and state, or None.
        bed_topography: The bed elevation per cell [m], or None.
        dt_seconds_per_year: The seconds in a year, converting the step's length.
        fct: The FCT scheme of ``config_tracer_advection = 'fct'``, or None for upwind.
        damage: MALI's damage rule (``config_calculate_damage``), or None.

    Returns:
        The temperature process, with its stages (``column``, ``layered_stage``, ``finish``,
        ``damage_stage``) as attributes.
    """
    temperature_inputs = _temperature_inputs(
        basal_heat_flux, layer_fractions, surface_air_temperature
    )

    def column(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: "ArrayLike",
        t: "ArrayLike",
    ) -> tuple:
        """The column solve at ``state``.

        The column solve at ``state`` (``fe_rk.F:300``, once a step): ``(out, air)``, ``air`` the
        temperature the new ice enters with (:func:`new_ice_air_temperature`).

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            dt: The step's length [yr].
            t: The step's start [yr].

        Returns:
            The column solve's fields and the new ice's air temperature.

        Raises:
            ValueError: If ``state`` carries no temperature.
        """
        if state.T is None:
            raise ValueError(
                "temperature_process composed without T in the state — build state0 "
                "with T when config_thermal_solver is prognostic"
            )
        air = (
            temperature_inputs.air_t
            if temperature_inputs.sat_provider is None
            else forcing_at(state, temperature_inputs.sat_provider, t, dt)
        )
        zeros_l = jnp.zeros((temperature_inputs.n_levels, mesh.n_cells))
        zeros_c = jnp.zeros(mesh.n_cells)
        dissip = heat_dissipation_fn(mesh, state, controls) if heat_dissipation_fn else zeros_l
        fric = basal_friction_flux_fn(mesh, state, controls) if basal_friction_flux_fn else zeros_c
        floating = (
            floating_mask_fn(mesh, state, controls)
            if floating_mask_fn
            else jnp.zeros(mesh.n_cells, dtype=bool)
        )
        # basalTemperature and basalWaterThickness are carried MALI state (restart variables); a
        # T[-1] surrogate would be kelvins off at the bed. The fallbacks keep the machinery
        # compositions (which drive recorded values) valid.
        basal_t = state.basal_T if state.basal_T is not None else state.T[-1]
        basal_w = state.basal_water if state.basal_water is not None else zeros_c
        out = vertical_temperature_solve(
            temperature=state.T,
            thickness=state.H,
            surface_air_temperature=air,
            heat_dissipation=dissip,
            basal_heat_flux=temperature_inputs.geo,
            basal_friction_flux=fric,
            basal_temperature=basal_t,
            basal_water_thickness=basal_w,
            floating_mask=floating,
            layer_center_sigma=temperature_inputs.sc,
            layer_interface_sigma=temperature_inputs.si,
            dt_seconds=dt * dt_seconds_per_year,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            thermal_thickness=config.thermal_thickness,
        )
        return out, new_ice_air_temperature(config, state, dt, t, cast("jax.Array", air))

    def new_ice_air_temperature(
        config: "Config", state: "ModelState", dt: "ArrayLike", t: "ArrayLike", air: "jax.Array"
    ) -> "jax.Array":
        """The air temperature the new ice's tracer enters with.

        The column's own, unless the air temperature and the SMB take the step rule. MALI's
        month-long steps add each month's accumulation at that month's ``min(T_air, 0 °C)``
        (``mpas_li_advection.F:991-998``, ``:1262``), so the step's tracer is each interval's
        boundary for its share of the step's accumulation, ``Σ w a⁺ T / Σ w a⁺`` (``a`` the SMB's
        record, corrected); where nothing accumulates, or inside one interval, the column's (the
        default's, there).

        Args:
            config: The case's configuration.
            state: The model state.
            dt: The step's length [yr].
            t: The step's start [yr].
            air: The air temperature in force [K].

        Returns:
            The step's accumulation-weighted air temperature [K] under the window-mean step rules,
            else ``air``.
        """
        if not (
            config.sat_step_rule == "window_mean"
            and config.smb_step_rule == "window_mean"
            and _has_step_parts(temperature_inputs.sat_provider)
            and _has_step_parts(smb_fn)
        ):
            return air
        return accumulation_weighted_air_temperature(
            forcing_parts(
                state, cast("StepMeanField | LapsedField", temperature_inputs.sat_provider), t, dt
            ),
            forcing_parts(state, cast("StepMeanField | LapsedField", smb_fn), t, dt),
            air,
        )

    surface_sources = _surface_sources_fn(
        bed_topography, calculate_bmb, dt_seconds_per_year, shelf_bmb_fn, smb_fn
    )

    layered_stage_fns = _layered_stage_fns(
        calculate_bmb,
        dt_seconds_per_year,
        fct,
        temperature_inputs.frac,
        layer_velocity_fn,
        shelf_bmb_fn,
        temperature_inputs.si,
        smb_fn,
        surface_sources,
    )

    def damage_stage(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
        col: tuple,
        new: "ModelState",
    ) -> "ModelState":
        """MALI's damage at the step, where a writer opened it.

        MALI's damage at the step, where a writer opened it (``state.damage``):
        ``li_calculate_damage`` at the stage's start (``fe_rk.F:412-417``, ``damage.DamageRule``),
        then the damage advected as a 3-D tracer on the stage's layers with the temperature's
        fluxes, its mass balance (new surface and basal ice at damage 0,
        ``mpas_li_advection.F:1285-1300``) and remap, averaged back by ``layerThicknessFractions``
        (``:1472-1478``); the finalize (``fe_rk.F:490-496``) follows continuity. The temperature's
        arithmetic is untouched: the tracer's own calls.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            dt: The step's length [yr].
            t: The step's start [yr].
            col: The column solve's fields and the new ice's air temperature (``column``).
            new: The step's state after ``finish``.

        Returns:
            ``new`` with MALI's damage at the step.
        """
        out, _air = col
        shelf = jnp.zeros(mesh.n_cells) if shelf_bmb_fn is None else shelf_bmb_fn(t, state)
        step = cast("DamageRule", damage).source(
            mesh,
            config,
            state,
            controls,
            dt * dt_seconds_per_year,
            shelf * config.rho_ice / dt_seconds_per_year,  # MALI's kg m^-2 s^-1
        )
        sg = jax.lax.stop_gradient
        d3 = jnp.broadcast_to(step.damage[None, :], (temperature_inputs.n_levels, mesh.n_cells))
        u_layers = sg(layer_velocity_fn(mesh, state, controls, cast("float", t)))
        h_layers = sg(temperature_inputs.frac[:, None] * state.H[None, :])
        h_adv, d_adv = _damage_transported(
            mesh,
            config,
            state,
            controls,
            dt,
            t,
            out,
            d3,
            h_layers,
            u_layers,
            sg,
            fct,
            smb_fn,
            surface_sources,
        )
        _, d_new = vertical_remap(
            h_adv,
            d_adv,
            layer_fractions=temperature_inputs.frac,
            layer_interface_sigma=temperature_inputs.si,
        )
        d2 = jnp.zeros(mesh.n_cells)
        for k, f_k in enumerate(float(v) for v in np.asarray(layer_fractions)):
            d2 = d2 + held(d_new[0][k] * f_k)
        # the finalize follows continuity (`damage.DamageRule.finalize_process`): its masks are at
        # the thickness the step's advection and mass balance left (`fe_rk.F:1300`), continuity's
        return new.with_(damage=d2, damage_max=step.damage_max, damage_nye=step.damage_nye)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        col = column(mesh, config, state, controls, dt, t)
        t_new = layered_stage_fns.layered_stage(
            mesh, config, state, controls, dt, t, col[0]["temperature"], col
        )
        new = layered_stage_fns.finish(mesh, config, state, controls, dt, t, col, t_new)
        if damage is None or state.damage is None:
            return new
        return damage_stage(mesh, config, state, controls, dt, t, col, new)

    # the halves the RK integrator calls (`model._rk_step`)
    _tag_temperature_process(
        column, layered_stage_fns.finish, layered_stage_fns.layered_stage, process, surface_sources
    )
    # MALI's step: the thermal column solve runs before advection (fe_rk.F:291 precedes :1193),
    # consumed by model.compose.
    cast("Any", process).conservation_position = 0
    return process


def _damage_transported(
    mesh: "Mesh",
    config: "Config",
    state: "ModelState",
    controls: "Controls",
    dt: "float",
    t: "jax.Array",
    out: "dict",
    d3: "jax.Array",
    h_layers: "jax.Array",
    u_layers: "jax.Array | None",
    sg: "Callable[[jax.Array], jax.Array]",
    fct: "FCTScheme | None",
    smb_fn: "Callable[[Any], jax.Array] | None",
    surface_sources: "Callable[..., tuple | None]",
) -> "tuple[jax.Array, jax.Array | None]":
    """The damage's layers advected with the stage's fluxes and given their mass balance.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The model state.
        controls: The controls.
        dt: The step's length [yr].
        t: The step's start [yr].
        out: The column solve's fields.
        d3: The damage on each layer.
        h_layers: The layers' thickness [m].
        u_layers: The layer-midpoint velocities.
        sg: The gradient stop the stage applies.
        fct: The FCT scheme, or None for upwind.
        smb_fn: The surface mass balance provider, or None for no layered mass balance.
        surface_sources: The layered mass balance's two sources at a state.

    Returns:
        The layers' thickness and damage after the advection and the mass balance.
    """
    if fct is None:
        h_adv, d_adv = advect_layers(
            mesh, h_layers, cast("jax.Array", u_layers), d3[None], dt, sign_trick=True
        )
    else:
        h_adv, edge_flux, (high, second) = fct_layer_step(
            mesh, fct, state, h_layers, cast("jax.Array", u_layers), dt
        )
        d_fct, _, _ = fct_advect(
            mesh,
            fct.geometry,
            d3,
            h_layers,
            edge_flux,
            dt,
            high=high,
            second=second,
            coef_3rd_order=fct.coef_3rd_order,
            pad=0.0,  # MALI's pad cell holds the field's default: damage's Registry 0
            fluxes=fct.fluxes,
        )
        d_adv = d_fct[None]
    if smb_fn is not None:
        sfc, bas = cast("tuple", surface_sources(mesh, config, state, controls, t, out, dt))
        bas = basal_mass_balance_after_advection(bas, column_sum(h_adv), config)
        zero = jnp.zeros((1, mesh.n_cells))
        h_adv, d_adv = apply_mass_balance_layers(
            h_adv,
            d_adv,
            sg(sfc),
            jax.tree.map(sg, bas),
            zero,
            zero,
            dt,
            negative_layer_rule=config.negative_layer_rule,
        )
    return h_adv, d_adv


def _temperature_inputs(
    basal_heat_flux: "ArrayLike",
    layer_fractions: "np.ndarray | jax.Array",
    surface_air_temperature: "ArrayLike | Callable",
) -> "types.SimpleNamespace":
    """The temperature process's fixed inputs: the layers, the air temperature and the grid.

    Args:
        basal_heat_flux: The geothermal flux per cell, positive up [W m^-2].
        layer_fractions: MALI's layer thickness fractions, top down.
        surface_air_temperature: The surface air temperature per cell [K], or a provider read
            through ``forcing_at``.

    Returns:
        A namespace: ``air_t``, the static air temperature [deg C], or None where a provider gives
        it; ``frac``, the layers' thickness fractions; ``geo``, the static basal heat flux [W m^-2];
        ``n_levels``, the vertical levels, the layers; ``sat_provider``, the air temperature's
        provider, or None where it is a static field; ``sc``, the layer midpoints' sigma
        coordinates; ``si``, the layer interfaces' sigma coordinates.
    """
    frac = jnp.asarray(layer_fractions)
    # The air temperature may be a provider (a clocked stream, or the lapse rule's corrected field,
    # `parameterizations.surface`), read through `forcing_at` at the step's state; a static field is
    # closed over.
    sat_provider: Provider | None = (
        cast("Provider", surface_air_temperature)
        if callable(surface_air_temperature)
        or hasattr(surface_air_temperature, "clock_slot")
        or hasattr(surface_air_temperature, "at_state")
        else None
    )
    air_t = None if sat_provider is not None else jnp.asarray(surface_air_temperature)
    geo = jnp.asarray(basal_heat_flux)
    n_levels = frac.shape[0]
    # MALI's grid by its recursion (`mali_sigma_grid`, `mpas_li_setup.F:231-238`)
    sc_np, si_np = mali_sigma_grid(layer_fractions)
    si, sc = jnp.asarray(si_np), jnp.asarray(sc_np)
    return types.SimpleNamespace(
        air_t=air_t, frac=frac, geo=geo, n_levels=n_levels, sat_provider=sat_provider, sc=sc, si=si
    )


def _surface_sources_fn(
    bed_topography: "np.ndarray | jax.Array | None",
    calculate_bmb: "bool",
    dt_seconds_per_year: "float",
    shelf_bmb_fn: "Callable[[Any, ModelState], jax.Array] | None",
    smb_fn: "Callable[[Any], jax.Array] | None",
) -> "Callable[..., tuple[Any, ...] | None]":
    """The function giving a step's surface and basal sources.

    Args:
        bed_topography: The bed elevation per cell [m], or None.
        calculate_bmb: Whether the column solve's basal melt is booked
            (``config_thermal_calculate_bmb``).
        dt_seconds_per_year: The seconds in a year, converting the step's length.
        shelf_bmb_fn: The floating basal mass balance at a time and state, or None.
        smb_fn: The surface mass balance provider, for the layered mass balance and the new ice's
            tracer, or None.

    Returns:
        The function giving a step's surface and basal sources.
    """

    def surface_sources(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        t: "ArrayLike",
        out: dict,
        dt: "ArrayLike | None" = None,
    ) -> tuple | None:
        """The layered mass balance's two sources at ``state``.

        ``(sfc, bas)``, formed once a step and applied at every RK stage; None without an SMB, where
        the tracers take no mass balance. ``dt`` is the step's, as `mass.continuity_process`'s
        sources take it: the tracers are placed by the SMB the thickness takes.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            t: The step's start [yr].
            out: The column solve's fields.
            dt: The step's length [yr].

        Returns:
            The surface and basal sources of the layered mass balance, the basal one drained where
            the column solve books melt; None without ``smb_fn``.
        """
        if smb_fn is None:
            return None
        sfc = forcing_at(state, smb_fn, t, dt)  # # the record in force
        if bed_topography is not None:
            sfc = masked_surface_source(sfc, state.H, bed_topography, config)
        # This step's grounded melt, not the previous one's: MALI forms `basalMassBal` from the
        # value ``basal_melt_grounded_ice`` just produced (`mpas_li_advection.F:573-575`), which is
        # `out`'s.
        bas = jnp.zeros(mesh.n_cells)
        if calculate_bmb:
            # both forms: the stage applies the drained one only where its own advection leaves
            # the column thicker than config_thermal_thickness (`mass.DrainedBasalMassBalance`)
            undrained = bas + out["grounded_basal_mass_bal"] / config.rho_ice * dt_seconds_per_year
            bas = (
                bas
                + (
                    out["grounded_basal_mass_bal"]
                    - jnp.sum(out["drained_internal_melt_rate"], axis=0)
                )
                / config.rho_ice
                * dt_seconds_per_year
            )
        if shelf_bmb_fn is not None:
            shelf = shelf_bmb_fn(t, state)
            bas = bas + shelf
            if calculate_bmb:
                undrained = undrained + shelf
        if calculate_bmb:
            return sfc, DrainedBasalMassBalance(drained=bas, undrained=undrained)
        return sfc, bas

    return surface_sources


def _layered_stage_fns(
    calculate_bmb: "bool",
    dt_seconds_per_year: "float",
    fct: "FCTScheme | None",
    frac: "jax.Array",
    layer_velocity_fn: "Callable[..., jax.Array | None]",
    shelf_bmb_fn: "Callable[[Any, ModelState], jax.Array] | None",
    si: "jax.Array",
    smb_fn: "Callable[[Any], jax.Array] | None",
    surface_sources: "Callable[..., tuple[Any, ...] | None]",
) -> "types.SimpleNamespace":
    """The layered tracer stage and the step's finish.

    Args:
        calculate_bmb: Whether the column solve's basal melt is booked
            (``config_thermal_calculate_bmb``).
        dt_seconds_per_year: The seconds in a year, converting the step's length.
        fct: The FCT scheme of ``config_tracer_advection = 'fct'``, or None for upwind.
        frac: The layers' thickness fractions.
        layer_velocity_fn: The layer-midpoint normal velocities at a state [m yr^-1].
        shelf_bmb_fn: The floating basal mass balance at a time and state, or None.
        si: The layer interfaces' sigma coordinates.
        smb_fn: The surface mass balance provider, for the layered mass balance and the new ice's
            tracer, or None.
        surface_sources: The function giving a step's surface and basal sources.

    Returns:
        A namespace: ``finish``, the step's finish: the layered tracer back to the state's
        temperature; ``layered_stage``, the layered tracer stage: setup, advection, mass balance and
        remap.
    """

    def layered_stage(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
        temperature: "jax.Array",
        col: tuple,
        step_sources: tuple | None = None,
    ) -> "jax.Array":
        """One layered stage of the temperature: transport, layer mass balance and remap.

        One transport, layered mass balance and remap of ``temperature`` on ``state``'s
        layers by ``dt`` (one RK stage, or the forward-Euler step), the column solve's ``col``
        supplying the tracers new ice enters with; the sources are ``step_sources``, or formed
        here at ``state``.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            dt: The stage's length [yr].
            t: The step's start [yr].
            temperature: Each layer's temperature per cell [K] at the stage's start.
            col: The column solve's fields and the new ice's air temperature (``column``).
            step_sources: The step's surface and basal sources (``surface_sources``), or None.

        Returns:
            Each layer's temperature per cell after the stage [K].
        """
        out, air = col
        u_layers = layer_velocity_fn(mesh, state, controls, cast("float", t))
        h_layers = frac[:, None] * state.H[None, :]
        if fct is None:
            h_adv, t_adv = advect_layers(
                mesh, h_layers, cast("jax.Array", u_layers), temperature[None], dt
            )
        else:
            h_adv, edge_flux, (high, second) = fct_layer_step(
                mesh, fct, state, h_layers, cast("jax.Array", u_layers), dt
            )
            t_fct, _, _ = fct_advect(
                mesh,
                fct.geometry,
                temperature,
                h_layers,
                edge_flux,
                dt,
                high=high,
                second=second,
                coef_3rd_order=fct.coef_3rd_order,
                pad=REGISTRY_TEMPERATURE_K,  # # MALI's pad cell holds the field's default
                fluxes=fct.fluxes,
            )
            t_adv = t_fct[None]
        # MALI's third step. `li_advection` runs four operations on the layered tracer: tracer_setup
        # -> advection -> apply_mass_balance -> vertical_remap (`mpas_li_advection.F:617`, body
        # `:960-1092`, then `:698`). New ice does not arrive at the temperature of the ice already
        # there: accumulation enters the top layer with
        # `surfaceTracers = min(surfaceAirTemperature, 0 degC)` blended into the h*T product
        # (`:991-998`, `:1262`), basal accretion mirrors at the bottom with
        # `basalTracers = basalTemperature` (`:1041`, `:1263`), and ablation eats layers from the
        # top down (basal from the bottom up), zeroing a fully melted layer's tracer.
        # `mass.apply_mass_balance_layers` is that operation. Omitting it leaves the interior warm
        # by a steady drift (a cold source missing), which reaches the rate factor and the velocity.
        # The thickness is not touched here: `continuity_process` owns H; this uses the mass balance
        # only to place the tracer, MALI's split of labour within one routine.
        if smb_fn is not None:
            sfc, bas = cast(
                "tuple",
                surface_sources(mesh, config, state, controls, t, out, dt)
                if step_sources is None
                else step_sources,
            )
            # The basal tracer is this step's bed temperature, not the carried one. MALI's
            # ``tracer_setup`` runs inside the advection (`fe_rk.F:421`, after `li_thermal_solver`
            # at `:291`) and sets `basalTracers = basalTemperature` (`mpas_li_advection.F:1263`),
            # the value the column solve just produced: the ocean freezing point at this step's
            # draft under floating ice, the (clamped) bed temperature under grounded ice. The
            # carried value would be the previous step's, on a cold start the Registry default
            # 273.15 K, about 2 K warm for accretion under floating ice. MALI's drained-melt test on
            # the column this stage's advection left (`mpas_li_advection.F:593-602`), the thickness
            # equation's own
            bas = basal_mass_balance_after_advection(bas, column_sum(h_adv), config)
            h_adv, t_adv = apply_mass_balance_layers(
                h_adv,
                t_adv,
                sfc,
                bas,
                jnp.minimum(air, KELVIN_TO_CELSIUS + 0.0)[None, :],
                out["basal_temperature"][None, :],
                dt,
                negative_layer_rule=config.negative_layer_rule,  # # a declared variant
            )
        _, t_new = vertical_remap(h_adv, t_adv, layer_fractions=frac, layer_interface_sigma=si)
        return t_new[0]

    def finish(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
        col: tuple,
        t_new: "np.ndarray | jax.Array",
    ) -> "ModelState":
        """The step's state: the new temperature and the column solve's companions.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            dt: The step's length [yr].
            t: The step's start [yr].
            col: The column solve's fields and the new ice's air temperature (``column``).
            t_new: Each layer's new temperature per cell [K].

        Returns:
            The state with the new temperature and the column solve's companions.
        """
        out, _air = col
        updates = dict(T=t_new)
        if state.basal_T is not None:
            updates["basal_T"] = out["basal_temperature"]
        if state.basal_water is not None:
            updates["basal_water"] = out["basal_water_thickness"]
        if calculate_bmb:
            # MALI's config_thermal_calculate_bmb mass feedback: grounded basal melt plus drained
            # internal melt, booked into continuity (mpas_li_advection.F:560-575, :688, set from
            # this step's thermal solve). [m/yr ice], <= 0 melting. The two terms are combined in kg
            # m^-2 s^-1 and the sum is divided by rho_ice. That ordering is MALI's, it is not
            # dimensionally consistent, and reproducing it is the point. ``basal_melt_grounded_ice``
            # computes `drainedInternalMeltRate` in m/s (`mpas_li_thermal.F:2903`, its own trailing
            # comment says so) and converts only the grounded term to a mass flux (`:2942`,
            # `* rhoi`). `mpas_li_advection.F:596` then subtracts the m/s number straight from the
            # kg m^-2 s^-1 field, and `:1064` applies the total as
            # `-basalMassBalApplied * dt / rhoi`. MALI's own `Registry.xml:1760` declares the
            # variable `kg m^-2 s^-1`, so the registry and the computation disagree and the consumer
            # follows the registry: the drained term reaches the thickness equation `rho_ice` times
            # smaller than its physical value. It is nonzero where interior ice reaches the
            # pressure-melting point, where strain heating is largest, in fast-flowing ice. Gated by
            # `test_the_drained_internal_melt_is_booked_the_way_MALI_books_it`. A departure from
            # MALI here would be a declared variant with its own gate, never a silent correction.
            melt = (
                out["grounded_basal_mass_bal"] - jnp.sum(out["drained_internal_melt_rate"], axis=0)
            ) / config.rho_ice
            updates["thermal_bmb"] = melt * dt_seconds_per_year
            # without the drained term: what MALI applies where the stage's advection leaves the
            # column at or below config_thermal_thickness (`mpas_li_advection.F:593-602`,
            # `mass.DrainedBasalMassBalance`)
            updates["thermal_bmb_undrained"] = (
                out["grounded_basal_mass_bal"] / config.rho_ice * dt_seconds_per_year
            )
        # MALI's surfaceTemperature is the column's upper boundary, 0 C on an inactive column
        # (`mpas_li_thermal.F:941-945`, `:1249-1257`), booked for a stream to read
        new = state.with_(**updates).with_diagnostics(surfaceTemperature=out["surface_temperature"])
        if shelf_bmb_fn is None or "floatingBasalMassBal" not in (state.diagnostics or {}):
            return new
        # and MALI's floatingBasalMassBal [kg m^-2 s^-1], the shelf law at the step's start
        # (`fe_rk.F:284`), the same evaluation `surface_sources` applies
        return new.with_diagnostics(
            floatingBasalMassBal=shelf_bmb_fn(t, state) * config.rho_ice / dt_seconds_per_year
        )

    return types.SimpleNamespace(finish=finish, layered_stage=layered_stage)


def _tag_temperature_process(
    column: "Callable[..., tuple[Any, ...]]",
    finish: "Callable[..., ModelState]",
    layered_stage: "Callable[..., jax.Array]",
    process: "Callable[..., ModelState]",
    surface_sources: "Callable[..., tuple[Any, ...] | None]",
) -> "None":
    """Attach the process's parts, which the model and the checks read.

    Args:
        column: The column solve, a process's vertical step at the step's state.
        finish: The step's finish: the layered tracer back to the state's temperature.
        layered_stage: The layered tracer stage: setup, advection, mass balance and remap.
        process: The temperature process.
        surface_sources: The function giving a step's surface and basal sources.
    """
    cast("Any", process).column = column
    cast("Any", process).surface_sources = surface_sources
    cast("Any", process).layered_stage = layered_stage
    cast("Any", process).finish = finish

    cast("Any", process).applies_at_init = False  # thermal is a rate process, inert at dt=0


def thermal_fields_from_grid(grid_path: str, *, do_restart: bool) -> dict:
    """The grid-file fields the thermal solve reads.

    The four grid-file fields the thermal solve needs, read beside the process that consumes them
    (:func:`temperature_process_from_config`).

    ``layer_fractions`` (the sigma layering the column solve discretises on),
    ``surface_air_temperature`` and ``basal_heat_flux`` (its two boundary conditions) and
    ``temperature`` (the initial 3-D field, returned in the state's own ``(layer, cell)`` order; the
    file stores ``(cell, layer)``).

    ``config_temperature_init = 'file'`` reads ``temperature`` and sets nothing else
    (``mpas_li_thermal.F:376-382``, *"nothing to do"*). The companions a first thermal solve needs
    come from MALI's streams, and the two streams read different sets
    (``Registry.xml:912-984, 1001-1102``): the immutable ``input`` stream a cold start reads holds
    ``basalWaterThickness`` (``:920``) and not ``basalTemperature``; the ``restart`` stream, read
    when ``config_do_restart`` (``mpas_li_core.F:896-905``), holds both (``:1019``, ``:1023``). So
    ``basal_water`` is the file's wherever the file carries it, and ``basal_T`` only on a restart
    (``do_restart``); a cold start's bed starts at the Registry default 273.15 K (``:1953``)
    whatever the file holds. That default sits more than 0.001 K from the melting point, so MALI's
    first column solve takes the frozen-bed balance and melts nothing
    (``mpas_li_thermal.F:2318-2340``).

    ``layer_fractions`` may be absent; ``None`` is returned rather than raising, because the
    depth-averaged path is legitimate where there is no layering (its difference from MALI's
    per-layer transport is bounded and gated).

    Args:
        grid_path: The case's MPAS grid file.
        do_restart: Whether the run restarts, reading the restart's thermal fields.

    Returns:
        The thermal fields by ``temperature_process``'s keyword names.
    """
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(grid_path) as ds:
        return dict(
            layer_fractions=(
                np.asarray(ds["layerThicknessFractions"][:]).squeeze().astype(np.float64)
                if "layerThicknessFractions" in ds.variables
                else None
            ),
            surface_air_temperature=np.asarray(ds["surfaceAirTemperature"][:])
            .squeeze()
            .astype(np.float64),
            basal_heat_flux=np.asarray(ds["basalHeatFlux"][:]).squeeze().astype(np.float64),
            # (layer, cell) — the state's order and MALI's own output stream's;
            # the grid file stores (cell, layer).
            temperature=np.asarray(ds["temperature"][:]).squeeze().astype(np.float64).T,
            # The carried thermal companions, by stream (the docstring above). Stepping a MALI
            # restart without them is not a restart: a zero film under a grounded outlet melting
            # metres a year moves the first step's thickness by metres. `None` where MALI's stream
            # does not read it.
            basal_water=(
                np.asarray(ds["basalWaterThickness"][:]).squeeze().astype(np.float64)
                if "basalWaterThickness" in ds.variables
                else None
            ),
            basal_T=(
                np.asarray(ds["basalTemperature"][:]).squeeze().astype(np.float64)
                if do_restart and "basalTemperature" in ds.variables
                else None
            ),
        )


def temperature_process_from_config(
    mesh: Mesh,
    config: "Config",
    *,
    thermal: "dict[str, Any] | None",
    smb_fn: "Callable[[jax.Array], jax.Array] | None" = None,
    shelf_bmb_fn: "Callable[[float | jax.Array, ModelState], jax.Array] | None" = None,
    bed_topography: "np.ndarray | jax.Array | None" = None,
    damage: "DamageRule | None" = None,
) -> "Process | None":
    """The energy equation's own config resolver.

    The energy equation's own config resolver (every ``*_from_config`` lives with its factory;
    ``model.compose_from_config`` only dispatches). Returns the composed
    :func:`temperature_process`, or ``None`` when ``config_thermal_solver = 'none'``; every option
    it cannot serve raises naming the option, so a composed model never silently holds T fixed while
    MALI steps it.

    ``thermal`` carries the data the config's choices require: ``layer_fractions``,
    ``layer_velocity_fn`` and the optional ``*_fn`` hooks always; the two boundary fields only where
    their ``*_source`` option says 'file'. Under 'constant' the config's own value builds them, and
    supplying the field too raises (the config owns it, and a dict override could silently disagree
    with the namelist). The same rule holds for ``calculate_bmb``: it is
    ``config_thermal_calculate_bmb``'s, never the dict's.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        thermal: The thermal fields and providers ``temperature_process`` takes, or None when the
            configuration has no thermal solve.
        smb_fn: The surface mass balance provider, or None.
        shelf_bmb_fn: The floating basal mass balance at a time and state, or None.
        bed_topography: The bed elevation per cell [m], or None.
        damage: MALI's damage rule (``config_calculate_damage``), or None.

    Returns:
        The temperature process the configuration selects; None under
        ``config_thermal_solver = 'none'``.

    Raises:
        NotImplementedError: If the configuration selects a thermal solver or boundary source that
            is not served, or a source, FCT advection or surface mass balance without what it reads
            (``thermal``, its field, ``fct``, ``smb_fn``).
        ValueError: If ``thermal`` carries a field the configuration owns (a constant source's
            field, ``calculate_bmb``) or ``fct`` under another tracer advection.
    """
    if config.thermal_solver == "none":
        return None
    if config.thermal_solver != "temperature":
        raise NotImplementedError(
            f"config_thermal_solver = {config.thermal_solver!r} is not served "
            "(the prognostic loop steps 'temperature'; 'enthalpy' is unbuilt)"
        )
    if thermal is None:
        raise NotImplementedError(
            "config_thermal_solver = 'temperature': supply the thermal "
            "field/provider kwargs — composing without them would silently "
            "hold T fixed while MALI steps it"
        )
    # The obligation is refused when its data is absent, as an unsupported option is.
    # `config_thermal_solver = 'temperature'` obligates MALI's four-operation tracer path
    # (`core/config.CONFIG_OBLIGATIONS`), and its third operation, the mass balance applied to the
    # layered tracer (`mpas_li_advection.F:617`), cannot run without the surface source. Composing
    # without it would silently run a three-operation model, so this raises.
    if config.smb_source == "file" and smb_fn is None:
        raise NotImplementedError(
            "config_thermal_solver = 'temperature' with config_smb_source = 'file': "
            "supply smb_fn. MALI applies the mass balance to the LAYERED TRACER "
            "between advection and the sigma remap (mpas_li_advection.F:617, body "
            ":960-1092), so new ice enters at min(surfaceAirTemperature, 0 degC) "
            "rather than at the temperature of the ice already there. Composing "
            "without the source would silently skip it — measured cost on hist_08: "
            "+0.004 K/yr of interior warming, +1.82 % on velocity by year 11"
        )
    if "calculate_bmb" in thermal:
        raise ValueError(
            "thermal must not carry calculate_bmb — the CONFIG owns it "
            "(config_thermal_calculate_bmb), and a dict override could "
            "silently disagree with the namelist"
        )
    th = dict(thermal)
    # the tracer scheme is the namelist's; its data is required under 'fct' and refused otherwise
    # (the mass equation's resolver holds the thickness half)
    _resolve_thermal_fields(config, mesh, th)
    # The mass balance reaches the tracer, and the composer owns the coupling. MALI applies one
    # masked surface source to the layered thickness and its tracers in a single call, so the same
    # providers `continuity_process` gets are handed here.
    return temperature_process(
        calculate_bmb=bool(config.thermal_calculate_bmb),
        smb_fn=smb_fn,
        shelf_bmb_fn=shelf_bmb_fn,
        bed_topography=bed_topography,
        # MALI's damage, a tracer of the same layered stage (None: not built)
        **(cast("dict[str, Any]", {} if damage is None else {"damage": damage})),
        **th,
    )


def _resolve_thermal_fields(
    config: "Config",
    mesh: "Mesh",
    th: "dict[str, Any]",
) -> "None":
    """Check the thermal inputs against the configuration, and fill the constant ones.

    Args:
        config: The case's configuration.
        mesh: The MPAS mesh.
        th: The thermal inputs, a copy the constant fields are written into.

    Raises:
        NotImplementedError: If FCT or a file-sourced field is configured and not supplied, or a
            field's source is not served.
        ValueError: If FCT or a constant-sourced field is supplied that the configuration does not
            select.
    """
    if getattr(config, "tracer_advection", "none") == "fct":
        if th.get("fct") is None:
            raise NotImplementedError(
                "config_tracer_advection = 'fct': supply fct in thermal "
                "(transport.fct_scheme_from_config)"
            )
    elif th.get("fct") is not None:
        raise ValueError(
            f"thermal carries fct under config_tracer_advection = {config.tracer_advection!r}"
        )
    for field, option, source, value in (
        (
            "surface_air_temperature",
            "config_surface_air_temperature_source",
            config.surface_air_temperature_source,
            config.surface_air_temperature_value,
        ),
        (
            "basal_heat_flux",
            "config_basal_heat_flux_source",
            config.basal_heat_flux_source,
            config.basal_heat_flux_value,
        ),
    ):
        if source == "file":
            if field not in th:
                raise NotImplementedError(
                    f"{option} = 'file': supply {field} in thermal — composing "
                    "without the field would silently run a boundary condition "
                    "the namelist says comes from a file"
                )
        elif source == "constant":
            if field in th:
                raise ValueError(
                    f"thermal must not carry {field} while {option} = 'constant' "
                    "— the config's value owns the field there"
                )
            th[field] = jnp.full(mesh.n_cells, value)
        else:
            raise NotImplementedError(
                f"{option} = {source!r} is not served ('lapse' is unbuilt; "
                "'file' and 'constant' are)"
            )
