"""Subglacial hydrology parameterizations: effective pressure N.

Standard closures feeding the Budd/Schoof/Coulomb friction-law families, reimplemented from MALI's
Fortran with per-field fidelity gates against MALI's own outputs (provenance in each docstring).
Written in JAX so dN/dH is traced by autodiff, which Albany's fixed-field adjoint does not carry.
The flotation geometry lives in :mod:`jaxmali.parameterizations.extent`, friction in
:mod:`jaxmali.parameterizations.friction`.
"""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from jaxmali.core.constants import GRAVITY  # re-export: established public name


def effective_pressure_ocean_connection(
    thickness: ArrayLike, bed_topography: ArrayLike, *, rho_ice: float, rho_ocean: float
) -> jax.Array:
    """Effective pressure N from the ``config_ocean_connection_N`` parameterization.

    Overburden minus ocean connection, clamped at zero: ``mpas_li_subglacial_hydro.F:2373-2374``
    (``ocean_connection_N``), reproduced exactly (the bed enters relative to sea level 0, as in the
    source): ``N = rho_i g H - rho_i g max(0, -(rho_o/rho_i) bed)``, then ``max(N, 0)``.
    ``dN/dH = rho_i g`` where N > 0 — the term Albany's fixed-field H-gradient omits until this
    closure is traced.

    Applies only when ``config_ocean_connection_N`` is on. With it on and the subglacial hydrology
    model off (both reference bundles), N is a plain *input field*: MALI passes the grid file's
    ``effectivePressure`` through untouched (the bundles carry a uniform 1.0 Pa) — a backend
    passthrough, not a closure; gated as such in the fidelity tests.

    Args:
        thickness: Ice thickness H [m].
        bed_topography: Bed elevation [m], relative to sea level 0.
        rho_ice: Ice density [kg m-3].
        rho_ocean: Ocean water density [kg m-3].

    Returns:
        N [Pa], clamped at zero.
    """
    n = rho_ice * GRAVITY * thickness - rho_ice * GRAVITY * jnp.maximum(
        0.0, -(rho_ocean / rho_ice) * bed_topography
    )
    return jnp.maximum(n, 0.0)


def hydrostatic_effective_pressure(
    thickness: ArrayLike,
    bed_topography: ArrayLike,
    *,
    rho_ice: float,
    rho_ocean: float,
    gravity: float,
) -> jax.Array:
    """Albany's hydrostatic effective pressure at the friction evaluation points.

    ``BasalFrictionCoefficient_Def.hpp:551-571``, the ``Use Pressurized Bed Above Sea Level: False``
    form, f_p = 0: ``N = g·max(ρᵢH − max(−ρ_w·bed, 0), 0)``.

    A units-agnostic scalar law (the FO kernel calls it in km/kPa on side-interpolated QP fields).
    Algebraically the same law as :func:`effective_pressure_ocean_connection` at sea level 0; the
    two differ only in floating-point form (this one multiplicative; MALI's factors ρᵢg through a
    division) and evaluation frame, which ``tests/unit/test_rheology_laws.py`` asserts.

    Args:
        thickness: Ice thickness H, in the caller's length unit.
        bed_topography: Bed elevation, in the same unit, relative to sea level 0.
        rho_ice: Ice density, in the caller's unit.
        rho_ocean: Ocean water density, in the same unit.
        gravity: Gravitational acceleration, in the caller's unit.

    Returns:
        N in the units the arguments imply, clamped at zero.
    """
    return gravity * jnp.maximum(
        rho_ice * jnp.asarray(thickness)
        - jnp.maximum(-rho_ocean * jnp.asarray(bed_topography), 0.0),
        0.0,
    )
