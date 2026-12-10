"""MALI's damage and crevasse calving, and the strain and stress principal values they read.

Damage's source and its finalize, the crevasse depths, and the calving each drives: MALI's
``li_calculate_damage`` and ``li_finalize_damage_after_advection`` (``mpas_li_calving.F``), the
crevasse depths of the crevasse-depth calving law and the damage-threshold calving.
"""

import types
from typing import TYPE_CHECKING, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.mesh import operators
from jaxmali.parameterizations.front_geometry import (
    DYN_MARGIN_BIT,
    DYNAMIC_BIT,
    FLOATING_BIT,
    GL_BIT,
    ICE_BIT,
    FrontGeometry,
    declares_dynamic_bit,
    held_materialised,
    open_ocean,
)

if TYPE_CHECKING:
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process
    from jaxmali.parameterizations.extent import MaskAdjacency


# ---- MALI 175ca1c47's crevasse-depth calving ('crevasse_depth') ----------------
# the law's activity floors (``mpas_li_calving.F:4215-4217``): thickness [m], strain rate [s^-1]
CREVASSE_MIN_THICKNESS = 1.0e-6


CREVASSE_MIN_STRAIN_RATE = 1.0e-12


class CrevasseGrid(NamedTuple):
    """What crevasse-depth calving reads from the mesh and the grid file, MALI's way.

    ``coeffs`` (C, M, 2), ``coeffs_reconstruct``'s x and y halves
    (:func:`mesh.operators. reconstruction_coefficients`); the vertical grid of
    ``li_setup_vertical_grid`` (:func:`mali_vertical_grid`): ``fractions`` (L,), ``center_sigma``
    (L,), ``interface_fractions`` (L + 1,); and ``stiffness`` (C,), the input's ``stiffnessFactor``,
    which a ``Controls.stiffness_factor`` overrides as it does the solve's.
    """

    coeffs: np.ndarray
    fractions: np.ndarray
    center_sigma: np.ndarray
    interface_fractions: np.ndarray
    stiffness: np.ndarray


def mali_vertical_grid(fractions: "np.ndarray", *, do_restart: bool = False) -> tuple:
    """MALI's vertical grid setup, in Python floats.

    ``li_setup_vertical_grid`` (``shared/mpas_li_setup.F:205-245``) in Python floats, MALI's
    sequence: on a cold start the fractions' sum is moved onto layer 1 when it is not exactly 1
    (refused past 0.001, MALI's error), then ``layerCenterSigma`` by MALI's recursion and
    ``layerInterfaceFractions`` (half of each adjacent layer). Returns
    ``(fractions, center_sigma, interface_fractions)`` as numpy arrays.

    Args:
        fractions: MALI's ``layerThicknessFractions``.
        do_restart: Whether the run is a restart (``config_do_restart``).

    Returns:
        The fractions, ``layerCenterSigma`` and ``layerInterfaceFractions``.

    Raises:
        ValueError: On a cold start whose fractions' sum is more than 0.001 from 1.
    """
    f = [float(v) for v in np.asarray(fractions).reshape(-1)]
    if not do_restart:
        total = 0.0
        for v in f:
            total += v
        if total != 1.0:
            if abs(total - 1.0) > 0.001:
                raise ValueError(
                    f"layerThicknessFractions sum to {total!r}, more than 0.001 from 1 "
                    "(MALI's error)"
                )
            f[0] = f[0] - (total - 1.0)
    centre = [0.5 * f[0]]
    for k in range(1, len(f)):
        centre.append(centre[k - 1] + 0.5 * f[k - 1] + 0.5 * f[k])
    iface = [0.5 * f[0]] + [0.5 * (f[k - 1] + f[k]) for k in range(1, len(f))] + [0.5 * f[-1]]
    return np.asarray(f), np.asarray(centre), np.asarray(iface)


def crevasse_grid_from_grid(grid_path: str, *, do_restart: bool = False) -> CrevasseGrid:
    """:class:`CrevasseGrid` from an MPAS grid file (the reader beside its consumer).

    The mesh must be planar and non-periodic, the branch
    :func:`mesh.operators.reconstruction_coefficients` transcribes; another is refused by name.

    Args:
        grid_path: The case's MPAS grid file.
        do_restart: Whether the run is a restart (``config_do_restart``).

    Returns:
        The crevasse grid.

    Raises:
        NotImplementedError: If the mesh is on a sphere or periodic.
    """
    import netCDF4

    with netCDF4.Dataset(grid_path) as ds:
        for att in ("on_a_sphere", "is_periodic"):
            if str(getattr(ds, att, "NO")).strip().upper() != "NO":
                raise NotImplementedError(
                    f"crevasse-depth calving on a mesh with {att} = {getattr(ds, att)!r}: MPAS's "
                    "reconstruction coefficients are transcribed for a planar, non-periodic mesh"
                )

        def var(name: str) -> np.ndarray:
            return np.asarray(ds[name][:]).squeeze()

        def idx(name: str) -> np.ndarray:
            return ds[name][:].filled(0).astype(np.int64) - 1

        n_cells = ds.dimensions["nCells"].size
        eoc, coe = idx("edgesOnCell"), idx("cellsOnEdge")
        coeffs = operators.reconstruction_coefficients(
            var("xCell"),
            var("yCell"),
            var("zCell"),
            var("xEdge"),
            var("yEdge"),
            var("zEdge"),
            ds["nEdgesOnCell"][:].filled(0),
            np.where(eoc >= 0, eoc, 0),
            np.where(coe >= 0, coe, n_cells),
        )
        f, centre, iface = mali_vertical_grid(var("layerThicknessFractions"), do_restart=do_restart)
        stiff = (
            var("stiffnessFactor").astype(np.float64)
            if "stiffnessFactor" in ds.variables
            else np.ones(n_cells)
        )
    return CrevasseGrid(
        coeffs=coeffs[..., :2].copy(),
        fractions=f,
        center_sigma=centre,
        interface_fractions=iface,
        stiffness=stiff,
    )


def principal_strain_rates(
    geom: FrontGeometry,
    coeffs: "ArrayLike",
    u_x: "ArrayLike",
    u_y: "ArrayLike",
    interface_fractions: "ArrayLike",
) -> "tuple[jax.Array, jax.Array]":
    """MALI's principal strain rates from the cell velocity.

    MALI's ``eMax`` / ``eMin`` (``calculate_strain_rates_and_stresses``,
    ``mpas_li_velocity.F:960-979``) from the cell velocity ``u_x`` / ``u_y`` (C, K), MALI's
    ``uReconstructX/Y`` [m s^-1] surface first: ``xvelmean`` / ``yvelmean`` are the interface
    fractions' sums (``:659-662``), their gradients :func:`mesh.operators.cell_gradient`, and
    ``eMax/eMin = ½(exx + eyy) ± sqrt((½(exx − eyy))² + exy²)`` with ``exy = ½(dudy + dvdx)``.
    Each product held against XLA's contraction.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        coeffs: The reconstruction coefficients' x and y halves, (C, M, 2).
        u_x: MALI's ``uReconstructX`` per cell and level [m s^-1], surface first.
        u_y: MALI's ``uReconstructY`` per cell and level [m s^-1], surface first.
        interface_fractions: MALI's ``layerInterfaceFractions``.

    Returns:
        ``eMax`` and ``eMin`` per cell [s^-1].
    """
    exx, eyy, exy = _strain_rate_components(geom, coeffs, u_x, u_y, interface_fractions)
    half = held_materialised(0.5 * (exx - eyy))
    root = jnp.sqrt(held_materialised(half * half) + held_materialised(exy * exy))
    mean = held_materialised(0.5 * (exx + eyy))
    return mean + root, mean - root


def _strain_rate_components(
    geom: FrontGeometry,
    coeffs: "ArrayLike",
    u_x: "ArrayLike",
    u_y: "ArrayLike",
    interface_fractions: "ArrayLike",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The strain-rate components the principal rates and stresses read.

    ``(exx, eyy, exy)`` of :func:`principal_strain_rates` (``mpas_li_velocity.F:960-975``), the
    front half both its consumers read: the eigenvalues there, the stresses in
    :func:`principal_stresses`.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        coeffs: The reconstruction coefficients' x and y halves, (C, M, 2).
        u_x: MALI's ``uReconstructX`` per cell and level [m s^-1], surface first.
        u_y: MALI's ``uReconstructY`` per cell and level [m s^-1], surface first.
        interface_fractions: MALI's ``layerInterfaceFractions``.

    Returns:
        ``exx``, ``eyy`` and ``exy`` per cell [s^-1].
    """
    ux, uy = jnp.asarray(u_x, jnp.float64), jnp.asarray(u_y, jnp.float64)
    xm = jnp.zeros(ux.shape[0], jnp.float64)
    ym = jnp.zeros(uy.shape[0], jnp.float64)
    for k, w in enumerate(float(v) for v in np.asarray(interface_fractions)):
        xm = xm + held_materialised(ux[:, k] * w)
        ym = ym + held_materialised(uy[:, k] * w)
    args = (geom.cells_on_cell, geom.edges_on_cell, geom.valid, geom.cells_on_edge, geom.dc_edge)
    exx, dudy = operators.cell_gradient(xm, *args, coeffs)
    dvdx, eyy = operators.cell_gradient(ym, *args, coeffs)
    exy = held_materialised(0.5 * (dudy + dvdx))
    return exx, eyy, exy


def principal_stresses(
    geom: FrontGeometry,
    coeffs: "ArrayLike",
    u_x: "ArrayLike",
    u_y: "ArrayLike",
    interface_fractions: "ArrayLike",
    flow_a: "jax.Array",
    fractions: "np.ndarray",
    stiffness: "ArrayLike",
    *,
    flow_law_exponent: float,
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """MALI's principal strain rates and stresses after a velocity solve.

    MALI's ``calculate_strain_rates_and_stresses`` (``mpas_li_velocity.F:871-1013``, run after
    every velocity solve, ``:665``) in MALI's order: ``(eMax [s^-1], tauMax, tauMin [Pa])``. The
    strain rates are :func:`principal_strain_rates`'; ``meanFlowParamA = Σ_k flowParamA·f_k``
    (``:984-986``, ``flow_a`` (C, K)); ``eEff = sqrt(½(eMax² + eMin²))``; the effective viscosity
    ``½·stiffnessFactor·meanA^(−1/n)·eEff^((1−n)/n)``, 0 where ``eEff`` or ``meanA`` is 0
    (``:988-997``); ``τ_ij = 2·η·e_ij`` and the principal stresses
    ``(τxx + τyy)/2 ± sqrt(((τxx − τyy)/2)² + τxy²)`` (``:999-1009``).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        coeffs: The reconstruction coefficients' x and y halves, (C, M, 2).
        u_x: MALI's ``uReconstructX`` per cell and level [m s^-1], surface first.
        u_y: MALI's ``uReconstructY`` per cell and level [m s^-1], surface first.
        interface_fractions: MALI's ``layerInterfaceFractions``.
        flow_a: MALI's ``flowParamA`` per cell and layer [Pa^-3 s^-1].
        fractions: MALI's layer thickness fractions.
        stiffness: The stiffness factor per cell.
        flow_law_exponent: Glen's exponent ``n``.

    Returns:
        ``eMax`` [s^-1], ``tauMax`` and ``tauMin`` [Pa] per cell.
    """
    exx, eyy, exy = _strain_rate_components(geom, coeffs, u_x, u_y, interface_fractions)
    half = held_materialised(0.5 * (exx - eyy))
    root = jnp.sqrt(held_materialised(half * half) + held_materialised(exy * exy))
    mean = held_materialised(0.5 * (exx + eyy))
    e_max, e_min = mean + root, mean - root
    two_visc = _layer_mean_viscosity(e_max, e_min, flow_a, flow_law_exponent, fractions, stiffness)
    txx, tyy, txy = (
        held_materialised(two_visc * exx),
        held_materialised(two_visc * eyy),
        held_materialised(two_visc * exy),
    )
    t_mean = held_materialised(txx + tyy) / 2.0
    t_half = held_materialised(txx - tyy) / 2.0
    t_root = jnp.sqrt(held_materialised(t_half * t_half) + held_materialised(txy * txy))
    return e_max, t_mean + t_root, t_mean - t_root


def _layer_mean_viscosity(
    e_max: "jax.Array",
    e_min: "jax.Array",
    flow_a: "jax.Array",
    flow_law_exponent: "float",
    fractions: "np.ndarray",
    stiffness: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
) -> "jax.Array":
    """Twice the effective viscosity from the layer-mean flow factor.

    Args:
        e_max: The largest principal strain rate.
        e_min: The smallest principal strain rate.
        flow_a: MALI's ``flowParamA`` per cell and layer [Pa^-3 s^-1].
        flow_law_exponent: Glen's exponent ``n``.
        fractions: MALI's layer thickness fractions.
        stiffness: The stiffness factor per cell.

    Returns:
        Twice the effective viscosity.
    """
    a = jnp.asarray(flow_a, jnp.float64)
    mean_a = jnp.zeros(a.shape[0], jnp.float64)
    for k, f_k in enumerate(float(v) for v in np.asarray(fractions)):
        mean_a = mean_a + held_materialised(a[:, k] * f_k)
    n = float(flow_law_exponent)
    e_eff = jnp.sqrt(0.5 * (held_materialised(e_max * e_max) + held_materialised(e_min * e_min)))
    ok = (e_eff != 0.0) & (mean_a != 0.0)
    p1 = jnp.power(jnp.where(ok, mean_a, 1.0), -1.0 / n)
    p2 = jnp.power(jnp.where(ok, e_eff, 1.0), (1.0 - n) / n)
    visc = jnp.where(
        ok,
        held_materialised(
            held_materialised(held_materialised(0.5 * jnp.asarray(stiffness, jnp.float64)) * p1)
            * p2
        ),
        0.0,
    )
    two_visc = held_materialised(2.0 * visc)
    return two_visc


class DamageStep(NamedTuple):
    """``li_calculate_damage``'s outputs at a step.

    ``li_calculate_damage``'s outputs at a step (MALI's names): ``damage`` after its source and
    bounds, ``damage_max``, ``damage_nye`` (the zero-stress floor the finalize reads) and
    ``cell_mask``, MALI's word at the step's masks (``fe_rk.F:304``, held through the RK loop).
    """

    damage: jax.Array
    damage_max: jax.Array
    damage_nye: jax.Array
    cell_mask: jax.Array


def _neighbour_any(geom: FrontGeometry, flag: jax.Array) -> jax.Array:
    # whether any of a cell's neighbours (its valid cellsOnCell slots) carries ``flag``
    pad = jnp.concatenate([flag, jnp.zeros(1, dtype=flag.dtype)])
    nb = pad[jnp.asarray(geom.cells_on_cell)]
    return jnp.any(nb & jnp.asarray(geom.valid), axis=1)


def _gl_damage_rule(
    geom: FrontGeometry, damage: jax.Array, nye: jax.Array, cm: jax.Array, gl_setting: str
) -> jax.Array:
    """The grounding line's damage.

    The grounding line's damage (``mpas_li_calving.F:3700-3727`` and ``:3892-3924``): ``nye`` sets
    every floating neighbour of a grounding-line cell to its Nye damage; ``extrapolate`` sets a
    grounding-line cell to the mean of its floating neighbours' (0 where it has none).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        damage: The damage per cell.
        nye: The Nye damage per cell.
        cm: MALI's cell mask words.
        gl_setting: ``config_damage_gl_setting``: ``'nye'`` or ``'extrapolate'``.

    Returns:
        The damage after the grounding line's rule.

    Raises:
        NotImplementedError: If ``gl_setting`` is another value.
    """
    floating = ((cm & ICE_BIT) != 0) & ((cm & FLOATING_BIT) != 0)
    gl = (cm & GL_BIT) != 0
    if gl_setting == "nye":
        return jnp.where(floating & _neighbour_any(geom, gl), nye, damage)
    if gl_setting == "extrapolate":
        pad_d = jnp.concatenate([damage, jnp.zeros(1)])
        pad_f = jnp.concatenate([floating, jnp.zeros(1, dtype=bool)])
        coc, valid = jnp.asarray(geom.cells_on_cell), jnp.asarray(geom.valid)
        take = pad_f[coc] & valid
        total = jnp.zeros_like(damage)
        count = jnp.zeros_like(damage)
        for s in range(coc.shape[1]):  # MALI's slot order
            total = total + jnp.where(take[:, s], pad_d[coc[:, s]], 0.0)
            count = count + take[:, s].astype(damage.dtype)
        mean = total / jnp.where(count > 0, count, 1.0)
        return jnp.where(gl, jnp.where(count > 0, mean, 0.0), damage)
    raise NotImplementedError(
        f"config_damage_gl_setting = {gl_setting!r}: MALI writes an error for it "
        "(mpas_li_calving.F:3728-3731)"
    )


def calculate_damage(
    geom: FrontGeometry,
    damage: "ArrayLike",
    damage_max: "ArrayLike",
    thickness: "ArrayLike",
    cell_mask: "ArrayLike",
    e_max: "ArrayLike",
    tau_max: "ArrayLike",
    tau_min: "ArrayLike",
    floating_basal_mass_bal: "ArrayLike",
    deltat_s: "float | jax.Array",
    *,
    flow_law_exponent: float,
    rho_ice: float,
    rho_ocean: float,
    preserve_threshold: float,
    gl_setting: str,
) -> DamageStep:
    """MALI's damage at each stage, before the advection.

    MALI's ``li_calculate_damage`` (``mpas_li_calving.F:3514-3774``, at each RK stage before the
    advection, ``fe_rk.F:412-417``) in MALI's order, per cell: the principal stress ratio
    ``τmin/τmax``, ``s0 = ρi(ρo − ρi)gH/(2τmax ρo)`` and ``n* = 4n(1+r+r²)/(4(1+r+r²) + 3(n−1)r²)``
    (0 where ``H`` or ``τmax`` is 0); the source ``n*(1 − s0)·eMax − floatingBasalMassBal/ρi/H`` (0
    at ``H = 0``); ``damage += source·damage·deltat``; the Nye damage ``(2 + r)τmax/(g(ρo − ρi)H)``;
    ``damageMax = damage`` where it exceeds ``config_damage_preserve_threshold``; then damage
    floored at 0 and at Nye, capped at 1, zeroed on grounded ice and at ``H = 0``, and the
    grounding line's rule. ``floating_basal_mass_bal`` is MALI's kg m^-2 s^-1.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        damage: The damage per cell.
        damage_max: MALI's ``damageMax`` per cell.
        thickness: The ice thickness per cell [m].
        cell_mask: MALI's cell mask words.
        e_max: The largest principal strain rate per cell [s^-1].
        tau_max: ``tauMax`` per cell [Pa].
        tau_min: ``tauMin`` per cell [Pa].
        floating_basal_mass_bal: MALI's ``floatingBasalMassBal`` per cell [kg m^-2 s^-1].
        deltat_s: The stage's step [s].
        flow_law_exponent: Glen's exponent ``n``.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        preserve_threshold: ``config_damage_preserve_threshold``.
        gl_setting: ``config_damage_gl_setting``: ``'nye'`` or ``'extrapolate'``.

    Returns:
        The damage step's outputs.
    """
    from jaxmali.core.constants import GRAVITY

    h = jnp.asarray(thickness, jnp.float64)
    d = jnp.asarray(damage, jnp.float64)
    tmax, tmin = jnp.asarray(tau_max, jnp.float64), jnp.asarray(tau_min, jnp.float64)
    cm = jnp.asarray(cell_mask)
    guarded = _damage_inputs(flow_law_exponent, h, tmax)
    r = jnp.where(guarded.live, tmin / guarded.tmax_s, 0.0)
    s0 = jnp.where(
        guarded.live,
        held_materialised(
            held_materialised(held_materialised(rho_ice * (rho_ocean - rho_ice)) * GRAVITY) * h
        )
        / held_materialised(held_materialised(2.0 * guarded.tmax_s) * rho_ocean),
        0.0,
    )
    q = held_materialised(held_materialised(1.0 + r) + held_materialised(r * r))
    nstar = jnp.where(
        guarded.live,
        held_materialised(held_materialised(4.0 * guarded.n) * q)
        / (
            held_materialised(4.0 * q)
            + held_materialised(
                held_materialised(3.0 * (guarded.n - 1.0)) * held_materialised(r * r)
            )
        ),
        0.0,
    )
    melt = (
        held_materialised(jnp.asarray(floating_basal_mass_bal, jnp.float64) / rho_ice) / guarded.h_s
    )
    source = jnp.where(
        h == 0.0,
        0.0,
        held_materialised(held_materialised(nstar * (1.0 - s0)) * jnp.asarray(e_max)) - melt,
    )
    d = d + held_materialised(held_materialised(source * d) * deltat_s)
    nye = jnp.where(
        h == 0.0,
        0.0,
        held_materialised(held_materialised(2.0 + r) * tmax)
        / held_materialised(held_materialised(GRAVITY * (rho_ocean - rho_ice)) * guarded.h_s),
    )
    d_max = jnp.where(d > preserve_threshold, d, jnp.asarray(damage_max, jnp.float64))
    d = jnp.where(d < 0.0, 0.0, d)
    d = jnp.where(d < nye, nye, d)
    d = jnp.where(d > 1.0, 1.0, d)
    grounded = ((cm & ICE_BIT) != 0) & ((cm & FLOATING_BIT) == 0)
    d = jnp.where(grounded | (h == 0.0), 0.0, d)
    d = _gl_damage_rule(geom, d, nye, cm, gl_setting)
    return DamageStep(damage=d, damage_max=d_max, damage_nye=nye, cell_mask=cm)


def _damage_inputs(
    flow_law_exponent: "float",
    h: "jax.Array",
    tmax: "jax.Array",
) -> "types.SimpleNamespace":
    """The damage law's exponent and its guarded thickness and stress.

    Args:
        flow_law_exponent: Glen's exponent ``n``.
        h: The ice thickness [m].
        tmax: The largest principal stress [Pa].

    Returns:
        A namespace: ``h_s``, the thickness, 1 where the cell is not live; ``live``, the cells with
        ice and a nonzero largest principal stress; ``n``, the flow-law exponent; ``tmax_s``, the
        largest principal stress, 1 where the cell is not live.
    """
    n = float(flow_law_exponent)
    live = (h != 0.0) & (tmax != 0.0)
    tmax_s = jnp.where(live, tmax, 1.0)
    h_s = jnp.where(h != 0.0, h, 1.0)
    return types.SimpleNamespace(h_s=h_s, live=live, n=n, tmax_s=tmax_s)


def finalize_damage(
    geom: FrontGeometry,
    damage: "ArrayLike",
    damage_max: "ArrayLike",
    damage_nye: "jax.Array",
    cell_mask: "ArrayLike",
    *,
    preserve: bool,
    gl_setting: str,
) -> jax.Array:
    """MALI's damage finalized after the stage's advection.

    MALI's ``li_finalize_damage_after_advection`` (``mpas_li_calving.F:3791-3955``, after the
    stage's advection, ``fe_rk.F:490-496``) on ``cell_mask``, the masks ``advection_solver`` forms
    from the thickness its advection and mass balance left (``fe_rk.F:1300``, not the step's
    start: ice advected into a cell keeps its damage, and the step's calving later removes the ice
    and not the damage): damage raised to ``damageMax`` under ``config_preserve_damage``, clipped to
    [0, 1], zeroed on grounded and ice-free cells, the grounding line's rule with the step's Nye
    damage, and clipped again. The rheology coupling it ends with is constrained off
    (``core/config.py``).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        damage: The damage per cell.
        damage_max: MALI's ``damageMax`` per cell.
        damage_nye: The step's Nye damage per cell.
        cell_mask: MALI's cell mask words after the stage's advection.
        preserve: ``config_preserve_damage``.
        gl_setting: ``config_damage_gl_setting``: ``'nye'`` or ``'extrapolate'``.

    Returns:
        The finalized damage per cell.
    """
    d = jnp.asarray(damage, jnp.float64)
    cm = jnp.asarray(cell_mask)
    if preserve:
        d = jnp.where(d < damage_max, damage_max, d)
    d = jnp.where(d < 0.0, 0.0, d)
    d = jnp.where(d > 1.0, 1.0, d)
    ice = (cm & ICE_BIT) != 0
    grounded = ice & ((cm & FLOATING_BIT) == 0)
    d = jnp.where(grounded | ~ice, 0.0, d)
    d = _gl_damage_rule(geom, d, damage_nye, cm, gl_setting)
    d = jnp.where(d < 0.0, 0.0, d)
    return jnp.where(d > 1.0, 1.0, d)


class DamageRule(NamedTuple):
    """MALI's damage evolution, advected as a tracer.

    MALI's damage evolution under ``config_calculate_damage`` for the step that advects it as a
    tracer (``conservation.energy``'s layered stage): ``source(mesh, config, state, controls,
    deltat_s, floating_bmb) -> DamageStep`` at the stage's start and
    ``finalize(damage, damage_max, damage_nye, thickness) -> damage`` after continuity
    (:meth:`finalize_process`), on the masks at the thickness the advection and mass balance left
    (the identity when ``config_finalize_damage_after_advection`` is off). Its inputs are cut from
    every derivative: damage feeds nothing back under the constraints that admit it (the rheology
    coupling off, no damage calving), so no cotangent enters it.
    """

    source: Callable
    finalize: Callable

    def finalize_process(self) -> "Process":
        """The finalize as a process right after continuity.

        The finalize as a process right after continuity (``conservation_position`` 2): MALI's masks
        there are ``advection_solver``'s at the thickness its advection and mass balance left
        (``fe_rk.F:1300``), which in this model is continuity's, ``state.H`` — with its exact zeros
        (``mass.py``'s cap), which the damage stage's own layered sum does not hold. A state whose
        damage is not open passes through unchanged.

        Returns:
            The process.
        """
        finalize = self.finalize

        def process(
            mesh: "Mesh",
            config: "Config",
            state: "ModelState",
            controls: "Controls",
            dt: float,
            t: "jax.Array",
        ) -> "ModelState":
            if state.damage is None:
                return state
            return state.with_(
                damage=finalize(state.damage, state.damage_max, state.damage_nye, state.H)
            )

        cast(
            "Any", process
        ).applies_at_init = False  # a step's bound on its own advection, inert at dt=0
        cast("Any", process).conservation_position = 2  # after continuity (1), before li_calve_ice
        return process


def _mesh_fields(
    geom: "FrontGeometry | None",
    grid: "CrevasseGrid | None",
    mask_adjacency: "MaskAdjacency | None",
) -> "tuple[FrontGeometry, CrevasseGrid, MaskAdjacency]":
    """The mesh fields the damage rule reads when it runs.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it, or None.
        grid: What crevasse-depth calving reads from the mesh and the grid file, or None.
        mask_adjacency: The mesh's mask adjacency, or None.

    Returns:
        The three fields.

    Raises:
        NotImplementedError: If one of them is None.
    """
    if geom is None or grid is None or mask_adjacency is None:
        raise NotImplementedError(
            "config_calculate_damage reads the front geometry, the crevasse grid and the mask "
            "adjacency: compose with all three, as Model.from_case does"
        )
    return geom, grid, mask_adjacency


def damage_rule_from_config(
    config: "Config",
    *,
    geom: "FrontGeometry | None",
    grid: "CrevasseGrid | None",
    mask_adjacency: "MaskAdjacency | None",
    bed_topography: "np.ndarray",
) -> "DamageRule | None":
    """:class:`DamageRule` for a case, or None under ``config_calculate_damage = .false.``.

    The stresses are those of the last velocity solve (the threaded seed, m/a made m/s, and the
    temperature it was solved at: the step's start under forward Euler), MALI's flow-rate factor by
    ``config_flowParamA_calculation`` (``constant`` or PB1982, ``mpas_li_diagnostic_vars.F:381``;
    another is refused by name), the stiffness the run's control or the case's field.

    Args:
        config: The case's configuration.
        geom: The mesh's connectivity as MALI's front loops read it, or None.
        grid: What crevasse-depth calving reads from the mesh and the grid file, or None.
        mask_adjacency: The mesh's mask adjacency (``extent.load_mask_adjacency``), or None.
        bed_topography: The bed elevation per cell [m].

    Returns:
        The rule, or None under ``config_calculate_damage = .false.``.

    Raises:
        NotImplementedError: If the flow-rate law is not ``'constant'`` or ``'PB1982'``, or the
            integrator is Runge-Kutta; and when the rule runs, if ``geom``, ``grid`` or
            ``mask_adjacency`` is None.
    """
    if not getattr(config, "calculate_damage", False):
        return None
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.parameterizations.extent import mali_masks_traced
    from jaxmali.parameterizations.rheology import paterson_budd_flow_param

    law = config.flow_param_a_calculation
    if law not in ("constant", "PB1982"):
        raise NotImplementedError(
            f"config_calculate_damage with config_flowParamA_calculation = {law!r}: the damage "
            "source's stresses read MALI's flow-rate factor, built here for 'constant' and 'PB1982'"
        )
    if config.time_integration == "runge_kutta":
        raise NotImplementedError(
            "config_calculate_damage under config_time_integration = 'runge_kutta': MALI weights "
            "the stages' damage (fe_rk.F:460-472), which is not built"
        )
    bed = jnp.asarray(bed_topography, jnp.float64)
    sg = jax.lax.stop_gradient

    def source(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        deltat_s: "float | jax.Array",
        floating_bmb: "jax.Array",
    ) -> DamageStep:
        if state.solver_seed is None or state.T is None:
            raise NotImplementedError(
                "the damage source reads the last solve's cell velocity (the threaded seed) and "
                "the temperature: thread both, as Model.from_case does"
            )
        fg, cg, adj = _mesh_fields(geom, grid, mask_adjacency)
        seed = sg(state.solver_seed[0])
        u = seed / jax.lax.optimization_barrier(jnp.full_like(seed, SECONDS_PER_YEAR))
        h = sg(state.H)
        if law == "constant":
            a = jnp.full((h.shape[0], len(cg.fractions)), float(config.default_flow_param_a))
        else:
            a = paterson_budd_flow_param(
                sg(jnp.asarray(state.T)).T,
                h,
                jnp.asarray(cg.center_sigma),
                rho_ice=config.rho_ice,
            )
        stiff = getattr(controls, "stiffness_factor", None)
        e_max, t_max, t_min = principal_stresses(
            fg,
            cg.coeffs,
            u[..., 0],
            u[..., 1],
            cg.interface_fractions,
            a,
            cg.fractions,
            cg.stiffness if stiff is None else sg(stiff),
            flow_law_exponent=config.flow_law_exponent,
        )
        cm, _em = mali_masks_traced(
            adj,
            h,
            bed,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            sea_level=config.sea_level,
            dynamic_thickness=config.dynamic_thickness,
            fed_tip=config.fed_tip_rule == "ceiling",
        )
        return calculate_damage(
            fg,
            cast("jax.Array", sg(state.damage)),
            cast("jax.Array", sg(state.damage_max)),
            h,
            cm,
            e_max,
            t_max,
            t_min,
            sg(floating_bmb),
            deltat_s,
            flow_law_exponent=config.flow_law_exponent,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            preserve_threshold=config.damage_preserve_threshold,
            gl_setting=config.damage_gl_setting,
        )

    def finalize(
        damage: "jax.Array",
        damage_max: "jax.Array",
        damage_nye: "jax.Array",
        thickness: "jax.Array",
    ) -> "jax.Array":
        if not config.finalize_damage_after_advection:
            return damage
        fg, _cg, adj = _mesh_fields(geom, grid, mask_adjacency)
        cm, _em = mali_masks_traced(
            adj,
            sg(thickness),
            bed,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            sea_level=config.sea_level,
            dynamic_thickness=config.dynamic_thickness,
            fed_tip=config.fed_tip_rule == "ceiling",
        )
        return finalize_damage(
            fg,
            damage,
            damage_max,
            damage_nye,
            cm,
            preserve=config.preserve_damage,
            gl_setting=config.damage_gl_setting,
        )

    return DamageRule(source=source, finalize=finalize)


class CrevasseDepths(NamedTuple):
    """The law's outputs under MALI's names.

    ``surface`` ``surfaceCrevasseDepth`` [m], ``basal`` ``basalCrevasseDepth`` [m], ``damage`` [1].
    """

    surface: jax.Array
    basal: jax.Array
    damage: jax.Array


def crevasse_depths(
    thickness: "ArrayLike",
    flow_a: "jax.Array",
    fractions: "np.ndarray",
    stiffness: "ArrayLike",
    e_max: "ArrayLike",
    e_min: "ArrayLike",
    bed_topography: "jax.Array",
    dynamic: "jax.Array",
    *,
    flow_law_exponent: float,
    rho_ice: float,
    rho_ocean: float,
) -> CrevasseDepths:
    """MALI 175ca1c47's crevasse-depth law.

    MALI 175ca1c47's crevasse-depth law (``crevasse_depth_calving``,
    ``mpas_li_calving.F:4189-4252``) in MALI's order, per cell:

    - ``eEff = sqrt(½((e·eMax)² + eMin²))``, with the strain-rate enhancement ``e`` 1
      (``config_apply_facemelt_strainrate_enhancement = .false.``, the census's constraint);
    - where ``H > 1e-6``, ``eEff > 1e-12`` and ``Σ layerThickness·A > 0`` (``layerThickness = H·f``,
      MALI's ``li_calculate_layerThickness``): ``meanA = Σ layerThickness·A / H`` and the first
      principal deviatoric stress ``τ = s·meanA^(−1/n)·eEff^((1−n)/n)·e·eMax``;
    - the dry depth ``max(0, τ)/(ρ_i g)``, the surface depth the dry one (the water term
      ``crevasseWaterDepth·ρ_w/ρ_i`` is 0 at ``config_crevasse_water_depth`` 0, the census's
      constraint), the basal depth ``max(0, dry − max(0, H + ρ_o/ρ_i·bed))·ρ_i/(ρ_o − ρ_i)``;
    - ``damage = min(1, (surface + basal)/H)`` on dynamic cells only (``2325c869``), else 0.

    Every product held and every scalar divisor behind a barrier, so XLA neither contracts nor
    rewrites a division into a reciprocal multiply. The two powers are XLA's; MALI's vectorised
    loop may call glibc libmvec's ``pow``, each within a few ulp.

    Args:
        thickness: The ice thickness per cell [m].
        flow_a: MALI's ``flowParamA`` per cell and layer [Pa^-3 s^-1].
        fractions: MALI's layer thickness fractions.
        stiffness: The stiffness factor per cell.
        e_max: The largest principal strain rate per cell [s^-1].
        e_min: The smallest principal strain rate per cell [s^-1].
        bed_topography: The bed elevation per cell [m].
        dynamic: The dynamic bit per cell.
        flow_law_exponent: Glen's exponent ``n``.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].

    Returns:
        The surface and basal crevasse depths [m] and the damage.
    """
    from jaxmali.core.constants import GRAVITY

    h = jnp.asarray(thickness, jnp.float64)
    a = jnp.asarray(flow_a, jnp.float64)
    bed = jnp.asarray(bed_topography, jnp.float64)
    hs, ok, tau = _crevasse_inputs(a, e_max, e_min, flow_law_exponent, fractions, h, stiffness)

    def over(x: jax.Array, c: float) -> jax.Array:
        return x / jax.lax.optimization_barrier(jnp.full_like(x, c))

    dry = over(jnp.maximum(0.0, tau), rho_ice * GRAVITY)
    surface = dry
    afloat = jnp.maximum(0.0, h + held_materialised((rho_ocean / rho_ice) * bed))
    basal = over(held_materialised(jnp.maximum(0.0, dry - afloat) * rho_ice), rho_ocean - rho_ice)
    damage = jnp.where(
        jnp.asarray(dynamic), jnp.minimum(1.0, held_materialised(surface + basal) / hs), 0.0
    )
    zero = jnp.zeros_like(h)
    return CrevasseDepths(
        surface=jnp.where(ok, surface, zero),
        basal=jnp.where(ok, basal, zero),
        damage=jnp.where(ok, damage, zero),
    )


def _crevasse_inputs(
    a: "jax.Array",
    e_max: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    e_min: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    flow_law_exponent: "float",
    fractions: "np.ndarray",
    h: "jax.Array",
    stiffness: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The crevasse law's guarded thickness, its live cells and the stress.

    Args:
        a: The flow factor per layer.
        e_max: The largest principal strain rate per cell [s^-1].
        e_min: The smallest principal strain rate per cell [s^-1].
        flow_law_exponent: Glen's exponent ``n``.
        fractions: MALI's layer thickness fractions.
        h: The ice thickness [m].
        stiffness: The stiffness factor per cell.

    Returns:
        ``hs``, the thickness, 1 where the cell is not live; ``ok``, the cells with ice and a
        nonzero stress; ``tau``, the tensile stress the depths are read from [Pa].
    """
    e_max = jnp.asarray(e_max, jnp.float64)
    e_min = jnp.asarray(e_min, jnp.float64)
    n = float(flow_law_exponent)
    e_eff = jnp.sqrt(0.5 * (held_materialised(e_max * e_max) + held_materialised(e_min * e_min)))
    s = jnp.zeros_like(h)
    for k, f_k in enumerate(float(v) for v in np.asarray(fractions)):
        s = s + held_materialised(held_materialised(h * f_k) * a[:, k])
    ok = (h > CREVASSE_MIN_THICKNESS) & (e_eff > CREVASSE_MIN_STRAIN_RATE) & (s > 0.0)
    hs = jnp.where(ok, h, 1.0)
    mean_a = s / hs
    p1 = jnp.power(jnp.where(ok, mean_a, 1.0), -1.0 / n)
    p2 = jnp.power(jnp.where(ok, e_eff, 1.0), (1.0 - n) / n)
    tau = held_materialised(
        held_materialised(held_materialised(jnp.asarray(stiffness, jnp.float64) * p1) * p2) * e_max
    )
    return hs, ok, tau


def damage_threshold_calving(
    mesh: "Mesh",
    geom: FrontGeometry,
    thickness: "ArrayLike",
    bed_topography: "jax.Array",
    damage: "ArrayLike",
    cell_mask: "ArrayLike",
    *,
    threshold: float,
    sea_level: float,
) -> jax.Array:
    """MALI's damage-threshold calving thickness.

    MALI's ``apply_calving_damage_threshold`` (``mpas_li_calving.F:4279-4446``): the calving
    thickness. The open ocean is ``find_open_ocean``'s (:func:`open_ocean`); a dynamic margin cell
    is on the marine margin when a neighbour is open ocean or a floating non-dynamic cell touching
    open ocean; the seeds are marine-margin cells with ``bed < 0`` and ``damage ≥ threshold``, the
    grow set every other such cell; ``li_flood_fill`` (:func:`mesh.operators.flood_fill`); each
    reached cell calves whole, with each of its floating non-dynamic neighbours. ``cell_mask`` is
    MALI's word at the calving's state (``li_calve_ice``'s ``li_calculate_mask``, ``:221``).

    Args:
        mesh: The MPAS mesh.
        geom: The mesh's connectivity as MALI's front loops read it.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        damage: The damage per cell.
        cell_mask: MALI's cell mask words at the calving's state.
        threshold: The damage threshold.
        sea_level: The sea level [m].

    Returns:
        The calving thickness per cell [m].
    """
    h = jnp.asarray(thickness, jnp.float64)
    bed = jnp.asarray(bed_topography, jnp.float64)
    cm = jnp.asarray(cell_mask)
    dynamic = (cm & DYNAMIC_BIT) != 0
    floating = (cm & FLOATING_BIT) != 0
    dyn_margin = (cm & DYN_MARGIN_BIT) != 0
    coc = jnp.asarray(geom.cells_on_cell)
    valid = jnp.asarray(geom.valid)

    def any_neighbour(cells: jax.Array) -> jax.Array:
        return jnp.any(valid & jnp.concatenate([cells, jnp.zeros(1, bool)])[coc], axis=1)

    ocean = open_ocean(geom, bed, dynamic, sea_level)
    thin = floating & ~dynamic
    marine = dyn_margin & (any_neighbour(ocean) | any_neighbour(thin & any_neighbour(ocean)))
    at = (bed < 0.0) & (jnp.asarray(damage) >= threshold)
    seed = marine & at
    reached = operators.flood_fill(mesh, seed, ~seed & at)
    calved = reached | (thin & any_neighbour(reached))
    return jnp.where(calved, h, 0.0)


def crevasse_depth_calving_process(
    geom: FrontGeometry,
    mask_adjacency: "MaskAdjacency",
    grid: CrevasseGrid,
    *,
    bed_topography: "np.ndarray",
) -> "Process":
    """MALI's crevasse-depth calving as a process.

    MALI 175ca1c47's ``crevasse_depth_calving`` (``mpas_li_calving.F:4082-4267``,
    ``config_calving = 'crevasse_depth'``) as a process, first in ``li_calve_ice`` (``:304-307``,
    before mask calving, the islands and the icebergs): the strain rates of the last velocity solve
    (the threaded seed's capped velocity, m/a made m/s; under forward Euler the step start's, under
    SSP-RK3 its last stage's, ``fe_rk.F:538-562``), PB1982's A at the state (``:4186``), MALI's
    masks at the state, :func:`crevasse_depths`, then :func:`damage_threshold_calving` and
    ``H −= calvingThickness`` (``:4262``). Requires ``config_flowParamA_calculation = 'PB1982'``
    (MALI's other admitted law, Fan2025, is not in this model) and a threaded seed and temperature.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        mask_adjacency: The mesh's mask adjacency (``extent.load_mask_adjacency``).
        grid: What crevasse-depth calving reads from the mesh and the grid file.
        bed_topography: The bed elevation per cell [m].

    Returns:
        The process.
    """
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.parameterizations.extent import mali_masks_traced
    from jaxmali.parameterizations.rheology import paterson_budd_flow_param

    bed = jnp.asarray(bed_topography, jnp.float64)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        if state.solver_seed is None or state.T is None:
            raise NotImplementedError(
                "crevasse-depth calving reads the last solve's cell velocity (the threaded seed) "
                "and the temperature: thread both, as Model.from_case does"
            )
        if config.flow_param_a_calculation != "PB1982":
            raise NotImplementedError(
                f"crevasse-depth calving with config_flowParamA_calculation = "
                f"{config.flow_param_a_calculation!r}: MALI admits PB1982 or Fan2025 "
                "(mpas_li_calving.F:4180-4185), and this model builds PB1982"
            )
        seed = state.solver_seed[0]
        u = seed / jax.lax.optimization_barrier(jnp.full_like(seed, SECONDS_PER_YEAR))
        e_max, e_min = principal_strain_rates(
            geom, grid.coeffs, u[..., 0], u[..., 1], grid.interface_fractions
        )
        h = state.H
        cm, _em = mali_masks_traced(
            mask_adjacency,
            h,
            bed,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            sea_level=config.sea_level,
            dynamic_thickness=config.dynamic_thickness,
            fed_tip=config.fed_tip_rule == "ceiling",
        )
        a = paterson_budd_flow_param(
            jnp.asarray(state.T).T, h, jnp.asarray(grid.center_sigma), rho_ice=config.rho_ice
        )
        stiff = getattr(controls, "stiffness_factor", None)
        dep = crevasse_depths(
            h,
            a,
            grid.fractions,
            grid.stiffness if stiff is None else stiff,
            e_max,
            e_min,
            bed,
            (cm & DYNAMIC_BIT) != 0,
            flow_law_exponent=config.flow_law_exponent,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
        )
        calv = damage_threshold_calving(
            mesh,
            geom,
            h,
            bed,
            dep.damage,
            cm,
            threshold=config.damage_calving_threshold,
            sea_level=config.sea_level,
        )
        # MALI's damage is the crevasse fraction it calves on, and the threshold's removal is booked
        # in calvingThicknessFromThreshold too (`mpas_li_calving.F:4121-4126`,
        # ``apply_calving_damage_threshold``)
        return state.with_(H=h - calv).with_diagnostics(
            damage=dep.damage, calvingThicknessFromThreshold=calv, add=True
        )

    cast("Any", process).applies_at_init = True  # in li_calve_ice, which MALI runs at a cold start
    cast("Any", process).li_calve_ice_position = -1  # the calving law, before mask calving (0)
    cast("Any", process).books_as = "calving"  # its removal is booked into calvingThickness
    return declares_dynamic_bit(process, bed, mask_adjacency)
