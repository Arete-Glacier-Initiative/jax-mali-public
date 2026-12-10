"""Basal friction parameterizations: the solve-time friction field.

Reimplemented from MALI's Fortran (provenance in each docstring). Grounding-line handling is the
solver's own GLP, by MALI's design.
"""

from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    import jax
    import numpy as np
    from jax.typing import ArrayLike


def power_law_beta(
    mu: "jax.Array", n_eff: "jax.Array", u_sq: "jax.Array", *, power: float, u_norm_reg: float
) -> "jax.Array":
    """Albany's POWER_LAW basal traction coefficient.

    Albany's POWER_LAW basal traction coefficient (``BasalFrictionCoefficient_Def.hpp:614-617``):
    ``β = mu·N·|u|^{p−1}`` with the regularized sliding norm ``|u| = sqrt(u² + reg)``
    (``PHAL_FieldFrobeniusNorm``, 'Given Value' regularization — the deck's
    ``Regularization Value``). ``p == 1`` skips the norm entirely, as Albany's non-power branch
    does, so the linear law carries no dependence on ``u_sq`` or the regularization. Units-agnostic
    scalars; the FO kernel evaluates it at basal QPs on side-interpolated fields.

    Args:
        mu: The friction coefficient ``mu``.
        n_eff: The effective pressure ``N``.
        u_sq: The squared sliding speed ``u²``.
        power: The power ``p``.
        u_norm_reg: The sliding norm's regularization ``reg``.

    Returns:
        The traction coefficient ``β``.
    """
    beta = jnp.asarray(mu) * jnp.asarray(n_eff)
    if power != 1.0:
        u_norm = jnp.sqrt(jnp.asarray(u_sq) + u_norm_reg)
        beta = beta * u_norm ** (power - 1.0)
    return beta


def basal_friction_heat_flux(
    beta: "ArrayLike", speed_m_per_yr: "jax.Array", *, seconds_per_year: float
) -> "jax.Array":
    """MALI's basal frictional heating ``q_b = beta · u_b^2``.

    MALI's basal frictional heating ``q_b = beta · u_b^2`` (``li_basal_friction``; the unit chain as
    MALI writes it is ``betaSolve · basalSpeed_m_s^2 · scyr``, the speed converted to m/s and the
    product converted back), returning ``W m^-2``, the units of MALI's own ``basalFrictionFlux``
    output.

    ``beta`` is the traction coefficient from :func:`power_law_beta`, evaluated at the same place
    the momentum residual evaluates it, and ``speed_m_per_yr`` is the basal sliding speed in the
    solver's m/yr. Written as ``beta · speed^2 / scyr``: MALI's chain with the two ``scyr`` factors
    collected, which does not lose a digit to a round trip through m/s.

    Not grounded-only: ``betaSolve`` can be nonzero where ``basalFrictionFlux`` is 0 (Albany's
    margin neighbours on bare land, cells Albany grounds and MALI's cell mask floats). MALI masks
    the product by the cell mask, and that mask is :func:`grounded_ice_friction_flux`.

    Args:
        beta: The traction coefficient (:func:`power_law_beta`).
        speed_m_per_yr: The basal sliding speed [m/yr].
        seconds_per_year: MALI's seconds per year ``scyr``.

    Returns:
        The frictional heating [W m^-2].
    """
    speed = jnp.asarray(speed_m_per_yr)
    return jnp.asarray(beta) * speed * speed / seconds_per_year


def grounded_ice_friction_flux(
    flux: "jax.Array",
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """The basal friction flux on grounded ice only, MALI's li_basal_friction mask.

    MALI's ``li_basal_friction`` mask (``mpas_li_thermal.F:1754-1759``): the basal friction flux
    heats grounded ice only, ``li_mask_is_grounded_ice(cellMask)``, ice (``H > 0``) that does not
    float (:func:`extent.floating_cells`, ``mpas_li_mask.F:365-374``), and is 0 elsewhere.
    ``thickness`` is the state the velocity solve ran on: MALI calls it at the end of
    ``li_velocity_solve`` (``mpas_li_velocity.F:677``), after the velocity cap, on the mask that
    solve updated (``:338``).

    Args:
        flux: The basal friction flux [W m^-2].
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The flux on grounded ice, 0 elsewhere [W m^-2].
    """
    from jaxmali.parameterizations.extent import floating_cells

    h = jnp.asarray(thickness)
    floating = floating_cells(
        h, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
    )
    return jnp.where((h > 0.0) & ~floating, flux, 0.0)
