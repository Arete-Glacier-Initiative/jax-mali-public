"""Basal mass balance under floating ice, computed from state, not supplied.

The supplied forcing is the ocean data (thermal forcing for 'ismip6'; nothing for the analytic
laws), and BMB is derived from it plus the state: melt is evaluated at the shelf base, whose depth
is the draft. Everything here is JAX-side prognostic physics, so dBMB/dH comes from autodiff with no
registration and no Albany. The invertible quantities are the law's coefficients and the forcing
field.

'mismip' (``config_basal_mass_bal_float = 'mismip'``), from ``mpas_li_iceshelf_melt.F:479-510`` with
its hardcoded constants (lines 298-302; Fortran parameters, not namelist options)::

    bmb = -omega * tanh(H_cavity / H0) * max(z0 - z_draft, 0)      [m ice/yr]
    H_cavity = lowerSurface - bed;  z_draft = lowerSurface - sea_level
    omega = 0.2 / yr,  H0 = 75 m,  z0 = -100 m

Applicability, from source (lines 497-499), is not "floating only": melt applies where the cell is
floating ice or ice-free ocean ("in case ice is advected to those cells by the transport scheme");
on bare cells ``lowerSurface = bed`` makes the cavity zero and the melt vanishes, so the
ice-free-ocean branch matters for advected thin ice. Grounded cells get zero from this law: the
grounded basal melt is a separate term (geothermal + frictional + conductive) emitted by the thermal
column solve under ``config_thermal_calculate_bmb`` and applied through
``model.compose_from_config``'s BMB closure (``conservation/energy.py``'s ``temperature_process``),
gated by ``test_grounded_bmb_flux_reproduces_global_stats``. A source with a state-dependent
applicability set must carry that set from the source, or the extent guards absorb the error at H
level and only a flux comparison sees it.

'mismip' is the MISMIP protocol melt; 'ismip6' is the quadratic-TF law with its TF ingestion.
"""

from typing import TYPE_CHECKING, Callable, cast

import jax
import jax.numpy as jnp

from jaxmali.core.constants import SECONDS_PER_YEAR as _SCYR
from jaxmali.core.state import forcing_at
from jaxmali.mesh import operators

if TYPE_CHECKING:
    import types
    from typing import Any

    import numpy as np
    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState, Provider
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.parameterizations.extent import MaskAdjacency

# Standalone-build constants (mpas_li_constants.F, non-ESM branch): the melt coefficient's
# ingredients and the freezing-point depth correction used by the TF-at-draft interpolation.
LATENT_HEAT_ICE = 335.0e3  # J/kg
CP_SEAWATER = 3.974e3  # J/kg/K
DTFREEZE_DZ = -7.53e-4  # K/m (oceanFreezingTempDepthDependence)

MISMIP_OMEGA = 0.2  # yr^-1   (mpas_li_iceshelf_melt.F:298)
MISMIP_H0 = 75.0  # m         (line 300)
MISMIP_Z0 = -100.0  # m       (line 302)


def bmb_flotation_width_from_config(config: "Config") -> "float | None":
    """Resolve the basal-melt flotation smoothing mode to its width.

    Resolve ``bmb_flotation_smoothing``, a mode and never a number, to the declared variant's
    flotation width.

    ``'none'`` is MALI's boolean kernel (returns ``None``, the hard default); ``'inherit'`` returns
    ``config.dynamic_thickness``, the one config-derived width `extent.floating_fraction` documents
    as the physical choice: inherited, never tuned, so admitting it as a mode adds no knob. Any
    other value raises. This is the path a deck takes; the providers' explicit
    ``smooth_flotation_width`` argument stays for the gates, and the round-trip rows cover the
    deck's path.

    Args:
        config: The case's configuration.

    Returns:
        The width [m], or None for MALI's boolean kernel.

    Raises:
        NotImplementedError: If the mode is neither ``'none'`` nor ``'inherit'``.
    """
    mode = config.bmb_flotation_smoothing
    if mode == "none":
        return None
    if mode == "inherit":
        return float(config.dynamic_thickness)
    raise NotImplementedError(
        f"bmb_flotation_smoothing = {mode!r} is not a supported mode "
        "('none' or 'inherit') — no silent defaults"
    )


def mismip_basal_melt(
    thickness: jax.Array,
    bed_topography: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
) -> jax.Array:
    """The 'mismip' melt field [m ice/yr, negative = melt] at the given state.

    ``lowerSurface`` follows the flotation convention the seam already uses:
    ``max(bed, sea_level - H * rho_i/rho_o)``. Differentiable in ``thickness``
    throughout (tanh and max compose; the max kinks are measure-zero and
    one-sided, like every flotation kink already in the model).

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The melt field [m ice/yr, negative = melt].
    """
    bed = jnp.asarray(bed_topography)
    lower = jnp.maximum(bed, sea_level - thickness * (rho_ice / rho_ocean))
    floating = (thickness > 0.0) & (lower > bed)
    ice_free_ocean = (thickness <= 0.0) & (bed < sea_level)
    h_cavity = lower - bed
    z_draft = lower - sea_level
    melt = -MISMIP_OMEGA * jnp.tanh(h_cavity / MISMIP_H0) * jnp.maximum(MISMIP_Z0 - z_draft, 0.0)
    # Multiply, never `jnp.where`: the gate is boolean here, and `where` is a branch that discards
    # the gate's own derivative once it becomes a fraction (ismip6_tf_at_draft's docstring). MALI
    # does the same: :544 multiplies.
    active = (floating | ice_free_ocean).astype(melt.dtype)
    return melt * active


def connected_ocean_mask(
    mesh: "Mesh",
    thickness: "jax.Array",
    bed_topography: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
) -> "jax.Array":
    """MALI's connected-ocean mask by flood fill from ice-free marine cells.

    MALI's ``connectedOceanMask`` (``mpas_li_iceshelf_melt.F:340-389``): flood fill seeded at
    ice-free marine cells (bed < sea level, no ice), grown through floating ice: floating cells
    reachable from open ocean through the shelf. ``:544`` multiplies every BMB law's output by this
    mask, so isolated sub-shelf water bodies get no melt. Boolean per cell; piecewise-constant
    selection.

    Args:
        mesh: The MPAS mesh.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The connected-ocean bit per cell.
    """
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    lower = jnp.maximum(bed, sea_level - h * (rho_ice / rho_ocean))
    floating = (h > 0.0) & (lower > bed)
    seed = (h <= 0.0) & (bed < sea_level)
    return operators.flood_fill(mesh, seed, floating)


def mismip_bmb_provider(
    mesh: "Mesh",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
    config: "Config | None" = None,
) -> "Callable[[float | jax.Array, ModelState], jax.Array]":
    """A ``bmb_fn(t, state) -> field`` provider for ``continuity_process``.

    time-independent, state-derived (the 'mismip' law above), gated by the connected-ocean mask,
    which ``mpas_li_iceshelf_melt.F:544`` applies to every law's output (asserted by unit test on a
    synthetic isolated shelf).

    ``smooth_flotation_width`` selects the declared variant, proportional connectivity, the
    construction ``ismip6_basal_melt`` carries. ``None`` (the default) keeps the boolean mask, so
    fidelity is the default and the variant is never inferred.

    ``config`` is the deck's path: when the explicit width is unset, ``bmb_flotation_smoothing``
    resolves it via :func:`bmb_flotation_width_from_config` ('none' -> hard, 'inherit' ->
    ``config.dynamic_thickness``). An explicit ``smooth_flotation_width`` always wins; a caller
    wanting the hard model against a variant-selecting config omits ``config``.

    One factor, not two, and MALI's source decides it: ``:544`` multiplies by
    ``connectedOceanMask``, singular. The 'mismip' law is already continuous at the crossing (cavity
    depth -> 0 implies melt -> 0, a kink rather than a staircase), so the flotation ramp must not be
    applied a second time here. It enters only as the fill's growable region, which is what MALI's
    own fill grows through. ``ismip6_basal_melt`` multiplies by ``frac * conn_frac`` because its
    active set is the conjunction (flotation and connectivity) with a jump in the flotation half.

    Args:
        mesh: The MPAS mesh.
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.
        config: The case's configuration, whose ``bmb_flotation_smoothing`` sets the width when
            ``smooth_flotation_width`` is None; or None.

    Returns:
        The provider ``bmb_fn(t, state)``.
    """
    if smooth_flotation_width is None and config is not None:
        smooth_flotation_width = bmb_flotation_width_from_config(config)

    # The hop bound is computed once, here, outside the traced closure
    # (operators.flood_fill_hop_bound): inside model.forward's lax.scan the seed is a tracer.
    _hops = None
    if smooth_flotation_width is not None:
        from jaxmali.mesh.operators import flood_fill_hop_bound

        _hops = flood_fill_hop_bound(mesh)

    def bmb(t: "float | jax.Array", state: "ModelState") -> "jax.Array":
        melt = mismip_basal_melt(
            state.H,
            cast("jax.Array", bed_topography),
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
        )
        if smooth_flotation_width is None:
            conn = connected_ocean_mask(
                mesh,
                state.H,
                cast("jax.Array", bed_topography),
                rho_ice=rho_ice,
                rho_ocean=rho_ocean,
                sea_level=sea_level,
            ).astype(melt.dtype)
        else:
            from jaxmali.mesh.operators import flood_fill_fraction
            from jaxmali.parameterizations.extent import floating_fraction

            h = jnp.asarray(state.H)
            bed = jnp.asarray(bed_topography)
            # The seed stays boolean for connected_ocean_mask's own reason: ice-free marine water is
            # a domain boundary (h <= 0), not a threshold crossing, so there is no flotation
            # question to smooth there.
            seed = (h <= 0.0) & (bed < sea_level)
            frac = floating_fraction(
                h,
                bed,
                rho_ice=rho_ice,
                rho_ocean=rho_ocean,
                sea_level=sea_level,
                width=smooth_flotation_width,
            )
            # The trip count is derived from the mesh (`_hops` above), never picked, and never
            # measured from the state: this closure runs under `lax.scan` where the state is traced.
            # Overshooting is free (the recursion is idempotent at its fixed point). The bound's
            # sufficiency is asserted by the gate against the states the trajectory visits.
            conn = flood_fill_fraction(mesh, seed, frac, hops=cast("int", _hops)).astype(melt.dtype)
        # multiply, not `where` — see mismip_basal_melt.
        return melt * conn

    return bmb


def tf_at_draft(
    tf: "np.ndarray | jax.Array",
    z: "np.ndarray | jax.Array",
    lower_d: "np.ndarray | jax.Array",
    bed: "np.ndarray | jax.Array",
    xp: "types.ModuleType" = jnp,
) -> "np.ndarray | jax.Array":
    """Stage 1's interpolation alone.

    ``tf(layer, cell)`` at the draft ``lower_d`` over the layer centres ``z`` (non-positive,
    shallowest first), with the source's three edge branches, before the active set masks it
    (:func:`_ismip6_tf_draft_and_weight`). ``xp`` is the array module: ``jnp`` in the model,
    ``numpy`` for the run's writer, which books MALI's ``ismip6shelfMelt_TFdraft`` on the host and
    calls no JAX from its callback.

    Args:
        tf: The thermal forcing per layer and cell [K].
        z: The layer centres' elevations [m], non-positive, shallowest first.
        lower_d: The draft per cell [m].
        bed: The bed elevation per cell [m].
        xp: The array module: ``jnp`` or ``numpy``.

    Returns:
        The thermal forcing at the draft per cell [K].
    """
    n_layers = z.shape[0]
    if xp is jnp:

        def take(a: "ArrayLike", i: int) -> "np.ndarray | jax.Array":
            return jnp.take_along_axis(a, i, axis=0, mode="promise_in_bounds")

    else:

        def take(a: "ArrayLike", i: int) -> "np.ndarray | jax.Array":
            return xp.take_along_axis(a, i, axis=0)

    ksup = xp.sum(z[:, None] >= lower_d[None, :], axis=0)  # (n_cells,)
    i_sup = xp.clip(ksup - 1, 0, n_layers - 1)  # 0-based index of layer ksup
    i_inf = xp.clip(ksup, 0, n_layers - 1)
    # each cell reads its own column at its level, row to row: the same elements as
    # `tf[i_sup, arange(n_cells)]`, written so the cell index is the gather's batching dimension
    # rather than an index array the halo derivation cannot tell from a neighbour read
    tf_sup = take(tf, i_sup[None, :])[0]
    tf_inf = take(tf, i_inf[None, :])[0]
    z_sup = z[i_sup]
    z_inf = z[i_inf]
    # Safe denominator: where ksup clips to one layer (grounded cells, drafts above the shallowest
    # or below the deepest centre), z_sup == z_inf and the raw division is 0/0. The value is masked
    # by the outer where, but grad evaluates both branches and the NaN would poison dM/dH on every
    # such cell. The guard changes no selected value: degenerate rows never take the linear branch.
    denom = z_sup - z_inf
    linear = ((z_sup - lower_d) * tf_inf + (lower_d - z_inf) * tf_sup) / xp.where(
        denom != 0.0, denom, 1.0
    )
    deep_corr = tf_sup - (z_sup - lower_d) * DTFREEZE_DZ
    return xp.where(
        ksup == 0,
        tf[0],
        xp.where(
            ksup == n_layers,
            tf[n_layers - 1] - (z[n_layers - 1] - lower_d) * DTFREEZE_DZ,
            xp.where(z_inf < bed, deep_corr, linear),
        ),
    )


def _ismip6_tf_draft_and_weight(
    h: "jax.Array",
    bed: "jax.Array",
    *,
    mesh: "Mesh",
    tf_3d: "ArrayLike",
    z_ocean: "ArrayLike",
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
    draft_thickness: "ArrayLike | None" = None,
) -> tuple:
    """Stage 1 of the ISMIP6 law and the active set.

    ``(tf_draft, a, active)``, the draft TF (masked by ``a`` on the default path, as MALI's
    ``TFdraft`` is), the membership weight the basin mean uses, and the active set. Separate from
    :func:`ismip6_tf_at_draft` so the melt can take the basin mean at the cells as one mesh-wide
    declaration.

    ``draft_thickness``: the thickness the draft is read at when it is not ``h``; under a grounded
    face melt, the step's start (``ModelState.melt_draft_thickness``): MALI's TF interpolation reads
    ``lowerSurface`` as the last velocity solve left it, the active set the cell mask after the face
    melt. None reads both at ``h``, the program unchanged.

    Args:
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        mesh: The MPAS mesh.
        tf_3d: The ocean thermal forcing per layer and cell [K].
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.
        draft_thickness: The thickness stage 1's draft reads, or None for ``h``.

    Returns:
        The draft thermal forcing per cell, the membership weight and the active set.
    """
    tf = jnp.asarray(tf_3d)  # (n_layers, n_cells)
    z = jnp.asarray(z_ocean)  # (n_layers,) non-positive, shallowest first

    lower = jnp.maximum(bed, sea_level - h * (rho_ice / rho_ocean))
    lower_d = (
        lower
        if draft_thickness is None
        else jnp.maximum(bed, sea_level - jnp.asarray(draft_thickness) * (rho_ice / rho_ocean))
    )
    # The active set's flotation half, hard by default and smooth when a width is declared.
    # `smooth_flotation_width=None` keeps `floating` boolean, the default program; a width
    # (config_dynamic_thickness is the physical choice, see extent.floating_fraction) makes dM/dH
    # see a cell crossing flotation, which the boolean cannot.
    floating = (h > 0.0) & (lower > bed)
    conn = connected_ocean_mask(
        mesh, h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
    )
    if smooth_flotation_width is None:
        active = floating & conn
    else:
        from jaxmali.mesh.operators import flood_fill_fraction, flood_fill_hop_bound
        from jaxmali.parameterizations.extent import floating_fraction

        # Both halves are smoothed, and connectivity is the half that matters: a grounded cell
        # crossing into flotation must also become ocean-connected, and with a boolean
        # `connected_ocean_mask` it reads 0, so smoothing flotation alone leaves dM/dH exactly zero
        # there. The form follows from the hard limit: the growable region of MALI's flood fill is
        # floating ice, so the smooth fill grows through the flotation fraction (the same quantity,
        # propagated along the graph), and `flood_fill_fraction` is the boolean recursion with or ->
        # max and and -> multiply, exact at boolean input. The width is inherited from
        # `floating_fraction`, so connectivity adds no second knob. The seed stays boolean for
        # `floating_fraction`'s own reason: the seed is ice-free marine water (h <= 0, bed below sea
        # level), and h = 0 is the domain boundary, not a threshold crossing.
        frac = floating_fraction(
            h,
            bed,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            width=smooth_flotation_width,
        )
        seed = (h <= 0.0) & (bed < sea_level)
        # The trip count is derived from the mesh, not measured from the state: this function runs
        # inside `model.forward`'s `lax.scan` in any transient run, where `seed` is a tracer and
        # `flood_fill_hops`' `np.asarray` raises. Overshooting is free (the recursion is idempotent
        # at its fixed point); undershooting under-reports connectivity, so the bound's sufficiency
        # is asserted by the gates against the states they visit.
        conn_frac = flood_fill_fraction(mesh, seed, frac, hops=flood_fill_hop_bound(mesh))
        active = frac * conn_frac

    # 1 — TF at the draft. ksup = number of layer centers at/above the draft
    # (the source's loop); 1-based like the Fortran, 0 means "above layer 1".
    tf_draft = tf_at_draft(tf, z, lower_d, bed)
    # The membership weight is applied exactly once, and the two branches are separate for that
    # reason. Default: `active` is exactly 0.0 or 1.0, so masking `tf_draft` here is MALI's own
    # ``TFdraft`` field, which the source sets to 0 on inactive cells
    # (`mpas_li_iceshelf_melt.F:1329`). Multiply, do not select: `jnp.where(active, x, 0)` treats
    # any nonzero fraction as True, so it drops the fraction's own contribution to d/dH while
    # keeping the field's (control: tests/unit/test_velocity_inputs.py's
    # test_a_fraction_used_as_a_boolean_predicate_discards_the_derivative). This branch keeps the
    # default path's reverse-mode graph as it is: value identity is not graph identity, and a
    # multiply by 1.0 moves an adjoint. Smooth variant: `active` is a fraction, and the same
    # multiply would apply it a second time, invisibly, because it is idempotent on booleans: the
    # law would be evaluated at `a·TF_raw + deltaT` instead of `TF_raw + deltaT`, a scaled thermal
    # forcing; and the basin mean would become `Σ area·a²·TF_raw / Σ area·a`, which is not a
    # weighted mean of anything. MALI's is `Σ_active area·TFdraft / Σ_active area`
    # (`:1327-1329, 1345`), so the fraction belongs in the weight and not in the quantity averaged.
    # Applied twice, the nonlocal basin mean moves melt across the basin with the opposite sign to
    # the crossing cells' own switch-on, and the gradient takes the wrong sign.
    if smooth_flotation_width is None:
        a = active.astype(tf_draft.dtype)
        tf_draft = tf_draft * a
    else:
        a = active

    return tf_draft, a, active


def _ismip6_basin_mean_table(
    mesh: "Mesh", tf_draft: "jax.Array", a: "jax.Array", basin: "jax.Array", n_basins: int
) -> "jax.Array":
    """Stage 2 of the ISMIP6 law.

    The basin-mean TF over the active set (area-weighted, global), one value per basin. Under the
    variant `a` is the membership weight, so this is MALI's mean with fractional membership; at
    boolean `a`, `a² = a` and the expression is unchanged.

    Args:
        mesh: The MPAS mesh.
        tf_draft: The draft thermal forcing per cell [K].
        a: The membership weight per cell.
        basin: Each cell's ISMIP6 basin.
        n_basins: The number of basins.

    Returns:
        The basin-mean thermal forcing per basin [K].
    """
    # mesh-wide: `jax.ops.segment_sum` on one program
    w = mesh.area_cell * a
    sum_tf = operators.mesh_segment_sum(cast("jax.Array", w * tf_draft), basin, n_basins)
    sum_a = operators.mesh_segment_sum(cast("jax.Array", w), basin, n_basins)
    return jnp.where(sum_a > 0.0, sum_tf / jnp.maximum(sum_a, 1e-30), 0.0)


def ismip6_tf_at_draft(
    thickness: "ArrayLike",
    bed_topography: "ArrayLike",
    *,
    mesh: "Mesh",
    tf_3d: "ArrayLike",
    z_ocean: "ArrayLike",
    basin: "jax.Array",
    n_basins: int,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
) -> tuple:
    """Stages 1-2 of the ISMIP6 law, public so gates can assert the basin-mean-vs-local margin.

    Stages 1-2 of the ISMIP6 law, public so gates can assert the basin-mean-vs-local margin (a
    constant-TF fixture cannot fail the nonlocal path — the fixture-relevance rule). Returns
    ``(tf_draft, mean_tf_per_basin, active_mask)``.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        mesh: The MPAS mesh.
        tf_3d: The ocean thermal forcing per layer and cell [K].
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        basin: Each cell's ISMIP6 basin.
        n_basins: The number of basins.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.

    Returns:
        The draft thermal forcing per cell, the basin-mean table and the active set.
    """
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    basin = jnp.asarray(basin)
    tf_draft, a, active = _ismip6_tf_draft_and_weight(
        h,
        bed,
        mesh=mesh,
        tf_3d=tf_3d,
        z_ocean=z_ocean,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
        sea_level=sea_level,
        smooth_flotation_width=smooth_flotation_width,
    )
    return tf_draft, _ismip6_basin_mean_table(mesh, tf_draft, a, basin, n_basins), active


def ismip6_floating_basal_mass_bal(
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    *,
    mesh: "Mesh",
    tf_3d: "ArrayLike",
    z_ocean: "ArrayLike",
    basin: "ArrayLike",
    delta_t: "float | ArrayLike",
    gamma0: float,
    offset: "float | ArrayLike",
    n_basins: int,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
    draft_thickness: "ArrayLike | None" = None,
) -> "jax.Array":
    """MALI's ``floatingBasalMassBal`` [kg m^-2 s^-1, negative = melt] under the ISMIP6 law.

    The law's three stages (:func:`ismip6_basal_melt`'s docstring) with stage 3 in MALI's order and
    units: ``coef = gamma0 * cste / scyr * rhoi``, then
    ``-1 * coef * (TFdraft + deltaT) * |mean_TF + deltaT| + offset`` on the active cells
    (``mpas_li_iceshelf_melt.F:1366-1373``). The law row holds it to MALI's own field bitwise at
    every cell.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        mesh: The MPAS mesh.
        tf_3d: The ocean thermal forcing per layer and cell [K].
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        basin: Each cell's ISMIP6 basin.
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K].
        gamma0: The ISMIP6 melt coefficient ``gamma0``.
        offset: The melt offset [kg m^-2 s^-1].
        n_basins: The number of basins.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.
        draft_thickness: The thickness stage 1's draft reads, or None for ``thickness``.

    Returns:
        MALI's ``floatingBasalMassBal`` per cell [kg m^-2 s^-1].
    """
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    basin = jnp.asarray(basin)
    tf_draft, a_w, active = _ismip6_tf_draft_and_weight(
        h,
        bed,
        mesh=mesh,
        tf_3d=tf_3d,
        z_ocean=z_ocean,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
        sea_level=sea_level,
        smooth_flotation_width=smooth_flotation_width,
        draft_thickness=draft_thickness,
    )

    # 2: the basin mean at the cells, declared once: the table and its gather back to the cells, on
    # one program. In a world it is gathered whole: its derivative needs the table's total
    # cotangent, which each rank holds only in part, so the unit that keeps the single-program order
    # is the cells-to-cells map, not the table.
    def _basin_mean_at_cells(
        m: "Mesh", tf_draft_: "jax.Array", a_: "jax.Array", basin_: "jax.Array"
    ) -> "jax.Array":
        return _ismip6_basin_mean_table(m, tf_draft_, a_, basin_, n_basins)[basin_]

    mean_at_cells = operators.mesh_wide(
        "basin_mean",
        _basin_mean_at_cells,
        mesh,
        tf_draft,
        a_w,
        basin,
        shape=tf_draft.shape,
        dtype=tf_draft.dtype,
    )

    # 3: the quadratic law in MALI's order and units: `cste` and `coef` as the source forms them
    # (`:1219`, `:1366`), left to right, then the cell's product and the offset (`:1370-1371`)
    cste = (rho_ocean * CP_SEAWATER / (rho_ice * LATENT_HEAT_ICE)) ** 2
    coef = gamma0 * cste / _SCYR * rho_ice
    flux = -1.0 * coef * (tf_draft + delta_t) * jnp.abs(mean_at_cells + delta_t) + offset
    a = active.astype(flux.dtype) if active.dtype == bool else active
    return flux * a


def ismip6_basal_melt(
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    *,
    mesh: "Mesh",
    tf_3d: "ArrayLike",
    z_ocean: "ArrayLike",
    basin: "ArrayLike",
    delta_t: "float | ArrayLike",
    gamma0: float,
    offset: "float | ArrayLike",
    n_basins: int,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
    draft_thickness: "ArrayLike | None" = None,
) -> "jax.Array":
    """The ISMIP6 quadratic thermal-forcing melt field at a state.

    The ISMIP6 quadratic-TF melt field [m ice/yr, negative = melt] at the given state,
    ``mpas_li_iceshelf_melt.F:iceshelf_melt_ismip6`` (:1167-1383;
    ``config_basal_mass_bal_float = 'ismip6'``).

    MALI's flux, :func:`ismip6_floating_basal_mass_bal` (kg m^-2 s^-1, MALI's order), in m of ice
    per year: ``flux / rho_ice * scyr``.

    Three stages, each from source:

    1. TF at the draft: vertical interpolation of ``tf_3d(layer, cell)`` onto ``lowerSurface`` over
       ``z_ocean`` layer centres (negative, shallowest first), with the source's three edge
       branches: above the shallowest centre -> shallowest layer; below the deepest centre or an
       ocean column bottomed by the bed -> deepest valid layer corrected by the freezing-point depth
       dependence; else linear.
    2. Basin-mean TF: area-weighted over floating and connected-ocean cells per basin. dBMB/dH is
       mildly nonlocal through this mean; JAX autodiff carries it with no extra machinery.
    3. Melt: ``-gamma0 * cste * (TFdraft + deltaT) * |meanTF + deltaT|`` [m ice/yr] with
       ``cste = (rho_sw c_p / (rho_i L))^2``, plus ``offset`` (supplied in MALI's kg m^-2 s^-1,
       added in those units), applied on floating and connected-ocean cells only (no ice-free-ocean
       branch, unlike 'mismip').

    ``draft_thickness`` reads stage 1's draft at another thickness than the active set's
    (:func:`_ismip6_tf_draft_and_weight`; under a grounded face melt, the step's start).

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        mesh: The MPAS mesh.
        tf_3d: The ocean thermal forcing per layer and cell [K].
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        basin: Each cell's ISMIP6 basin.
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K].
        gamma0: The ISMIP6 melt coefficient ``gamma0``.
        offset: The melt offset [kg m^-2 s^-1].
        n_basins: The number of basins.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.
        draft_thickness: The thickness stage 1's draft reads, or None for ``thickness``.

    Returns:
        The melt field [m ice/yr, negative = melt].
    """
    flux = ismip6_floating_basal_mass_bal(
        thickness,
        bed_topography,
        mesh=mesh,
        tf_3d=tf_3d,
        z_ocean=z_ocean,
        basin=basin,
        delta_t=delta_t,
        gamma0=gamma0,
        offset=offset,
        n_basins=n_basins,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
        sea_level=sea_level,
        smooth_flotation_width=smooth_flotation_width,
        draft_thickness=draft_thickness,
    )
    return flux / rho_ice * _SCYR


def ismip6_bmb_provider(
    mesh: "Mesh",
    bed_topography: "np.ndarray | jax.Array",
    *,
    tf_3d: "Provider",
    z_ocean: "ArrayLike",
    basin: "ArrayLike",
    delta_t: "float | ArrayLike",
    gamma0: float,
    offset: "float | ArrayLike",
    n_basins: int,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    smooth_flotation_width: float | None = None,
    config: "Config | None" = None,
) -> "Callable[[float | jax.Array, ModelState], jax.Array]":
    """A ``bmb_fn(t, state) -> field`` provider for ``continuity_process``.

    The ISMIP6 quadratic-TF law above. The ocean data (tf_3d, z_ocean, basin, delta_t, gamma0,
    offset) is the supplied forcing, a static field or a clocked stream.

    ``smooth_flotation_width`` selects the declared variant, as :func:`mismip_bmb_provider` does;
    ``None`` (the default) keeps the boolean active set, so fidelity is the default and the variant
    is never inferred. The selector lives on the provider the model composes, so the variant is
    reachable from `model.forward` (test_declared_variants.py's
    `test_every_declared_variant_survives_the_TRACED_prognostic_loop`).

    ``config`` is the deck's path, as :func:`mismip_bmb_provider` documents it: with the explicit
    width unset, ``bmb_flotation_smoothing`` resolves the selector; an explicit
    ``smooth_flotation_width`` always wins.

    Args:
        mesh: The MPAS mesh.
        bed_topography: The bed elevation per cell [m].
        tf_3d: The ocean thermal forcing per layer and cell [K], a static field or a clocked stream.
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        basin: Each cell's ISMIP6 basin.
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K].
        gamma0: The ISMIP6 melt coefficient ``gamma0``.
        offset: The melt offset [kg m^-2 s^-1].
        n_basins: The number of basins.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        smooth_flotation_width: The declared variant's flotation width [m], or None for MALI's
            boolean set.
        config: The case's configuration, whose ``bmb_flotation_smoothing`` sets the width when
            ``smooth_flotation_width`` is None; or None.

    Returns:
        The provider ``bmb_fn(t, state)``.
    """
    if smooth_flotation_width is None and config is not None:
        smooth_flotation_width = bmb_flotation_width_from_config(config)

    def bmb(t: "ArrayLike", state: "ModelState") -> "jax.Array":
        return ismip6_basal_melt(
            state.H,
            bed_topography,
            mesh=mesh,
            # a recurring TF stream's record in force at its last read time
            tf_3d=cast(
                "jax.Array", forcing_at(state, tf_3d, t) if hasattr(tf_3d, "clock_slot") else tf_3d
            ),
            z_ocean=z_ocean,
            basin=basin,
            delta_t=delta_t,
            gamma0=gamma0,
            offset=offset,
            n_basins=n_basins,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            smooth_flotation_width=smooth_flotation_width,
            # under a grounded face melt the draft is the step's start; None else
            draft_thickness=state.melt_draft_thickness,
        )

    return bmb


#: ``oceanFreezingTempDepthDependence`` (``mpas_li_constants.F:66``) [K m^-1]
OCEAN_FREEZING_TEMP_DEPTH_DEPENDENCE = -7.53e-4
#: ``grounded_face_melt_ismip6``'s ``rhow`` (subglacial runoff density) and ``secPerDay``
#: (``mpas_li_iceshelf_melt.F:1764-1765``)
_RUNOFF_DENSITY, _SEC_PER_DAY = 1000.0, 86400.0


def _materialised(x: jax.Array) -> jax.Array:
    """``x`` held: XLA cannot contract a held product into a fused multiply-add.

    Args:
        x: The array.

    Returns:
        ``x``, held.
    """
    return jnp.where(x == x, x, 0.0)


def ismip6_tf_at_seafloor(
    tf_3d: jax.Array, z_ocean: jax.Array, bed: jax.Array, delta_t: jax.Array
) -> jax.Array:
    """MALI 175ca1c47's 'seafloor' 2-D thermal forcing for the face melt.

    MALI 175ca1c47's 'seafloor' 2-D thermal forcing for the face melt
    (``config_TF_vertical_calc = 'seafloor'``, ``mpas_li_iceshelf_melt.F:1900-1933``): on a marine
    cell, the layer index ``kk`` the loop ``do while (zOcean(kk) >= bed .and. kk < n)`` stops at;
    the first layer's TF there if ``kk`` is 1, layer ``kk``'s depth-corrected TF if the loop ran to
    the last layer, else layer ``kk - 1``'s, ``TF - (z - bed) * dT/dz``; zero off the marine cells;
    then ``+ deltaT`` everywhere. ``tf_3d`` (L, C), ``z_ocean`` (L,) shallowest first. The product
    is held, as MALI's build rounds it.

    Args:
        tf_3d: The ocean thermal forcing per layer and cell [K].
        z_ocean: The ocean layer centres' elevations [m], shallowest first.
        bed: The bed elevation per cell [m].
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K].

    Returns:
        The 2-D thermal forcing per cell [K].
    """
    tf = jnp.asarray(tf_3d)
    z = jnp.asarray(z_ocean)
    b = jnp.asarray(bed)
    n = z.shape[0]
    above = z[:, None] >= b[None, :]
    lead = jnp.sum(jnp.cumprod(above.astype(jnp.int32), axis=0), axis=0)
    kk = jnp.minimum(lead, n - 1)  # 0-based, where the loop stops
    col = jnp.arange(b.shape[0])
    at_last = kk == n - 1
    k_use = jnp.where(at_last, kk, jnp.maximum(kk - 1, 0))
    corrected = tf[k_use, col] - _materialised(
        (z[k_use] - b) * OCEAN_FREEZING_TEMP_DEPTH_DEPENDENCE
    )
    tf2 = jnp.where(kk == 0, tf[0, col], corrected)
    return jnp.where(b < 0.0, tf2, 0.0) + jnp.asarray(delta_t)


def runoff_factor(runoff: jax.Array, alpha: float) -> jax.Array:
    """The face-melt law's runoff term ``(runoff / ρw · 86400)^α``.

    The face-melt law's runoff term ``(runoff / ρw · 86400)^α`` (``mpas_li_iceshelf_melt.F:1643``)
    in :func:`ismip6_face_melt_speed`'s arithmetic, MALI's zero at a zero runoff. The law is linear
    in it, so a step's mean of the melt MALI applies month by month is the law at the step's mean of
    this factor (``runoff_step_rule = window_mean``).

    Args:
        runoff: The runoff [kg m^-2 s^-1].
        alpha: The runoff exponent ``α``.

    Returns:
        The runoff factor.
    """
    r = jnp.asarray(runoff, jnp.float64)
    q = _materialised(r / jax.lax.optimization_barrier(jnp.full_like(r, _RUNOFF_DENSITY)))
    q = _materialised(q * _SEC_PER_DAY)
    q_pos = q > 0.0
    return jnp.where(q_pos, jnp.power(jnp.where(q_pos, q, 1.0), alpha), 0.0)


def runoff_of_factor(factor: jax.Array, alpha: float) -> jax.Array:
    """The inverse of the runoff factor.

    :func:`runoff_factor`'s inverse [kg m^-2 s^-1]: the runoff whose factor is ``factor``, to
    round-off (a zero factor is a zero runoff). ``runoff_step_rule = window_mean`` hands the face
    melt this runoff for the step's mean factor, so the law it applies is the mean of MALI's.

    Args:
        factor: The runoff factor.
        alpha: The runoff exponent ``α``.

    Returns:
        The runoff [kg m^-2 s^-1].
    """
    f = jnp.asarray(factor, jnp.float64)
    pos = f > 0.0
    q = jnp.where(pos, jnp.power(jnp.where(pos, f, 1.0), 1.0 / alpha), 0.0)
    return q / _SEC_PER_DAY * _RUNOFF_DENSITY


def ismip6_face_melt_speed(
    bed: jax.Array,
    runoff: jax.Array,
    tf: jax.Array,
    *,
    sea_level: float,
    coefficient: float,
    alpha: float,
    intercept: float,
    beta: float,
    add_tf: float,
) -> jax.Array:
    """MALI 175ca1c47's ISMIP6 grounded face-melt speed [m s^-1].

    MALI 175ca1c47's ISMIP6 grounded face-melt speed [m s^-1] (``grounded_face_melt_ismip6``,
    ``mpas_li_iceshelf_melt.F:1941-1958``):
    ``(A · d · (runoff / ρw · 86400)^α + B) · max(0, TF + ΔTF)^β / 86400`` with ``d`` the water
    depth on marine cells, zero elsewhere, in MALI's order. ``runoff`` [kg m^-2 s^-1] as MALI reads
    ``ismip6Runoff``. The constant divisors are held from XLA's reciprocal rewrite at the quotient's
    shape (a scalar divisor broadcast is rewritten still, `energy.py:265`'s class), the products
    from its contraction, and a zero runoff takes MALI's zero without a NaN tangent.

    Args:
        bed: The bed elevation per cell [m].
        runoff: The runoff [kg m^-2 s^-1].
        tf: The 2-D thermal forcing per cell [K].
        sea_level: The sea level [m].
        coefficient: The coefficient ``A``.
        alpha: The runoff exponent ``α``.
        intercept: The intercept ``B``.
        beta: The thermal-forcing exponent ``β``.
        add_tf: The thermal-forcing correction ``ΔTF`` [K].

    Returns:
        The face-melt speed per cell [m s^-1].
    """
    b = jnp.asarray(bed)
    depth = jnp.where(b < 0.0, sea_level - b, 0.0)
    q_alpha = runoff_factor(runoff, alpha)
    head = _materialised(_materialised(coefficient * depth) * q_alpha) + intercept
    tf_pos = jnp.maximum(0.0, jnp.asarray(tf) + add_tf)
    warm = tf_pos > 0.0
    tf_beta = jnp.where(warm, jnp.power(jnp.where(warm, tf_pos, 1.0), beta), 0.0)
    flux = _materialised(head * tf_beta)
    return flux / jax.lax.optimization_barrier(jnp.full_like(flux, _SEC_PER_DAY))


def grounded_fringe_excluded(
    bmb_fn: Callable[..., jax.Array],
    *,
    mask_adjacency: "MaskAdjacency",
    bed_topography: "np.ndarray | jax.Array",
    config: "Config",
) -> Callable[..., jax.Array]:
    """MALI's shelf melt under a grounded face melt.

    MALI's shelf melt under a grounded face melt (``li_basal_melt_floating_ice``,
    ``mpas_li_iceshelf_melt.F:549-579``): when ``config_front_mass_bal_grounded`` is not 'none', a
    floating non-dynamic cell with a grounded neighbour takes no ice-shelf melt: dynamic floating
    ice and stranded non-dynamic cells melt, the floating fringe of a grounded margin does not.
    After the law and its connected-ocean factor, as MALI orders them; the basin means are the law's
    own, fringe included (``:1281``, ``:1327``).

    The masks are MALI's at the melt's state, the one after the step's face melt, as MALI's own run
    shows: the rule on the masks after the face melt reproduces MALI's raw melt active set at every
    cell, and the step's start's masks do not. The provider is handed that state under both
    integrators (the face melt leads the step).

    Args:
        bmb_fn: The shelf-melt provider.
        mask_adjacency: The mesh's mask adjacency.
        bed_topography: The bed elevation per cell [m].
        config: The case's configuration.

    Returns:
        The provider with the grounded-floating fringe's melt removed.
    """
    from jaxmali.parameterizations.extent import (
        MASK_DYNAMIC_ICE,
        MASK_FLOATING,
        MASK_ICE,
        mali_masks_traced,
    )

    bed = jnp.asarray(bed_topography)
    coc = jnp.asarray(mask_adjacency.cells_on_cell)
    valid = jnp.arange(coc.shape[1])[None, :] < jnp.asarray(mask_adjacency.n_edges_on_cell)[:, None]
    rho = dict(rho_ice=config.rho_ice, rho_ocean=config.rho_ocean, sea_level=config.sea_level)

    def bmb(t: "float | jax.Array", state: "ModelState") -> "jax.Array":
        melt = bmb_fn(t, state)
        cm, _ = mali_masks_traced(
            mask_adjacency,
            state.H,
            bed,
            dynamic_thickness=config.dynamic_thickness,
            fed_tip=config.fed_tip_rule == "ceiling",
            **rho,
        )
        floating = (cm & MASK_FLOATING) != 0
        grounded = ((cm & MASK_ICE) != 0) & ~floating
        # the pad slot (`MaskAdjacency`'s n_cells) reads False, as MALI's loop to nEdgesOnCell
        nb = jnp.concatenate([grounded, jnp.zeros(1, bool)])[coc]
        fringe = floating & ((cm & MASK_DYNAMIC_ICE) == 0) & jnp.any(valid & nb, axis=1)
        return jnp.where(fringe, 0.0, melt)

    return bmb


def bmb_fn_from_config(
    mesh: "Mesh",
    config: "Config",
    *,
    bed_topography: "np.ndarray | jax.Array",
    bmb_data: dict | None = None,
    bmb_file: "Provider | None" = None,
    mask_adjacency: "MaskAdjacency | None" = None,
) -> "Callable[[float | jax.Array, ModelState], jax.Array] | None":
    """The melt laws' own config resolver.

    The BMB provider ``config_basal_mass_bal_float`` selects, or ``None`` for 'none'. The 'ismip6'
    law requires its ocean-forcing data (`bmb_data`, the kwargs of :func:`ismip6_bmb_provider`);
    composing without it would silently run no sub-shelf melt, so it raises by name. Both providers
    take ``config=`` so the flotation-smoothing mode rides along. Under a grounded face melt
    (``config_front_mass_bal_grounded`` not 'none') the 'ismip6' law is
    :func:`grounded_fringe_excluded`, which reads MALI's masks and so requires ``mask_adjacency``;
    'mismip' is refused there; MALI's 'file' passthrough is unchanged.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        bed_topography: The bed elevation per cell [m].
        bmb_data: The 'ismip6' law's ocean forcing, :func:`ismip6_bmb_provider`'s arguments, or
            None.
        bmb_file: The 'file' law's ``floatingBasalMassBal`` provider, or None.
        mask_adjacency: The mesh's mask adjacency, or None.

    Returns:
        The provider, or None under ``'none'``.

    Raises:
        NotImplementedError: If the law is not served, its forcing is missing, or the pairing with a
            grounded face melt is refused.
    """
    law = config.basal_mass_bal_float
    rho = dict(rho_ice=config.rho_ice, rho_ocean=config.rho_ocean, sea_level=config.sea_level)
    if law == "none":
        return None
    if law == "mismip":
        if config.front_mass_bal_grounded != "none":
            raise NotImplementedError(
                "config_basal_mass_bal_float = 'mismip' under config_front_mass_bal_grounded = "
                f"{config.front_mass_bal_grounded!r}: MALI's shelf melt then reads its draft "
                "before the face melt and its masks after, built for 'ismip6' "
                "and gated on its fixture; no case runs this pairing"
            )
        return mismip_bmb_provider(mesh, bed_topography, config=config, **rho)
    if law == "file":
        # MALI's passthrough: `floatingBasalMassBal` as read, no law and no flood fill
        # (`mpas_li_iceshelf_melt.F:339-341` returns before the connected-ocean mask is built),
        # applied where the cell is floating ice and nowhere else (`mpas_li_advection.F:574-582`:
        # grounded cells take the grounded term, ice-free cells 0). The field is a forcing
        # (`forcing.streams.case_forcing`, a ``t -> m ice/yr`` provider or a clocked stream, read
        # through `core.state.forcing_at`); the selection is the state's, so it lives here with the
        # other laws' applicability sets.
        if bmb_file is None:
            raise NotImplementedError(
                "config_basal_mass_bal_float = 'file': supply bmb_file (the floatingBasalMassBal "
                "provider) — composing without it would silently run no sub-shelf melt"
            )
        if config.bmb_flotation_smoothing != "none":
            raise NotImplementedError(
                "config_basal_mass_bal_float = 'file' with bmb_flotation_smoothing = "
                f"{config.bmb_flotation_smoothing!r}: MALI applies the file on its boolean "
                "floating mask; a smooth gating of a prescribed field is not derived"
            )
        from jaxmali.parameterizations.extent import floating_cells

        bed = jnp.asarray(bed_topography)

        def bmb(t: "ArrayLike", state: "ModelState") -> "jax.Array":
            fl = floating_cells(state.H, bed, **rho)
            # the record in force (a recurring stream's at its last read time)
            return jnp.where(fl, forcing_at(state, bmb_file, t), 0.0)

        return bmb
    if law == "ismip6":
        if bmb_data is None:
            raise NotImplementedError(
                "config_basal_mass_bal_float = 'ismip6': supply bmb_data (the "
                "ocean-forcing kwargs of ismip6_bmb_provider) — composing "
                "without it would silently run no sub-shelf melt"
            )
        return _under_face_melt(
            ismip6_bmb_provider(
                mesh,
                bed_topography,
                config=config,
                **cast("dict[str, Any]", rho),
                **cast("dict[str, Any]", bmb_data),
            ),
            mask_adjacency,
            bed_topography,
            config,
        )
    raise NotImplementedError(f"config_basal_mass_bal_float = {law!r} is not served")


def _under_face_melt(
    bmb_fn: Callable[..., jax.Array],
    mask_adjacency: "MaskAdjacency | None",
    bed_topography: "np.ndarray | jax.Array",
    config: "Config",
) -> Callable[..., jax.Array]:
    """The ISMIP6 provider as MALI applies it.

    :func:`grounded_fringe_excluded` under a grounded face melt (the draft's timing rides the state,
    ``ModelState.melt_draft_thickness``), the provider itself otherwise.

    Args:
        bmb_fn: The ISMIP6 provider.
        mask_adjacency: The mesh's mask adjacency, or None.
        bed_topography: The bed elevation per cell [m].
        config: The case's configuration.

    Returns:
        The provider as MALI applies it.

    Raises:
        NotImplementedError: Under a grounded face melt without ``mask_adjacency``.
    """
    if config.front_mass_bal_grounded == "none":
        return bmb_fn
    if mask_adjacency is None:
        raise NotImplementedError(
            f"config_front_mass_bal_grounded = {config.front_mass_bal_grounded!r}: the shelf melt "
            "then skips the grounded-floating fringe (mpas_li_iceshelf_melt.F:549-579), which "
            "reads MALI's masks — supply mask_adjacency"
        )
    return grounded_fringe_excluded(
        bmb_fn, mask_adjacency=mask_adjacency, bed_topography=bed_topography, config=config
    )
