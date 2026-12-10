"""Mass conservation (the thickness equation): ``dH/dt = -div(u H) + SMB - BMB``.

The depth-averaged step and the layered mass-balance application (the layer-of-application physics);
the advection and remap machinery they pair with is :mod:`jaxmali.conservation.transport`.

First-order upwind edge fluxes are what MALI runs under ``config_thickness_advection = 'fo'``; 'fct'
is MALI's flux-corrected transport (`transport.fct_layer_step`). Per-layer 'fo' equals the
depth-averaged step on same-sign columns (the sigma-remap identity, unit-tested), and
``tests/benchmarks/test_premises.py`` holds both claims against MALI's output.
"""

from typing import TYPE_CHECKING, Any, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp

from jaxmali.conservation.transport import advect_layers, column_sum, fct_layer_step, held
from jaxmali.core.state import forcing_at
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.operators import divergence, upwind_to_edge

if TYPE_CHECKING:
    import numpy as np
    from jax.typing import ArrayLike

    from jaxmali.conservation.transport import FCTScheme
    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState, Provider
    from jaxmali.model import Process


class DrainedBasalMassBalance(NamedTuple):
    """The basal mass balance a stage applies when the thermal solve drains melt.

    The basal mass balance a stage applies when the thermal solve books its drained internal melt
    (``config_thermal_calculate_bmb``), both ways [m/yr ice]: ``drained`` with the column solve's
    ``drainedInternalMeltRate`` subtracted, ``undrained`` without it. MALI subtracts it only where
    the column after the stage's advection is thicker than ``config_thermal_thickness``
    (``li_advection_thickness_tracers``, ``mpas_li_advection.F:593-602`` at MALI ``fab1754df31``,
    ``:594-605`` at ``175ca1c47``), which forward Euler and every Runge-Kutta stage call:
    :func:`basal_mass_balance_after_advection` is that test, in the thickness equation
    (:func:`continuity_process`) and the tracers' mass balance (`energy.temperature_process`) alike.
    """

    drained: jax.Array
    undrained: jax.Array


def basal_mass_balance_after_advection(
    bmb: "jax.Array | DrainedBasalMassBalance", thickness: jax.Array, config: "Config"
) -> "jax.Array":
    """The basal term a stage applies after its advection.

    ``bmb`` as given, or of a :class:`DrainedBasalMassBalance` the drained form where ``thickness``
    — the column after the stage's advection, ``sum(layerThickness, 1)``
    (``mpas_li_advection.F:559``) — exceeds ``config_thermal_thickness``, the undrained form
    elsewhere (MALI's ``thermalCellMask``, ``:593-602``).

    Args:
        bmb: The basal mass balance, or its drained and undrained pair.
        thickness: The ice thickness after the advection [m].
        config: The case's configuration.

    Returns:
        The drained basal mass balance where the ice is thicker than ``config.thermal_thickness``
        and the undrained one elsewhere; ``bmb`` itself when it is not a pair.
    """
    if not isinstance(bmb, DrainedBasalMassBalance):
        return bmb
    return jnp.where(thickness > config.thermal_thickness, bmb.drained, bmb.undrained)


def continuity_step(
    mesh: Mesh,
    thickness: jax.Array,
    u_edge: jax.Array,
    smb: jax.Array,
    dt: float,
) -> jax.Array:
    """One forward-Euler step of mass continuity. Returns updated thickness.

    ``smb`` is the net source (SMB - BMB) per cell [m/yr ice equivalent]. The depth-averaged step
    collapses MALI's layer-of-application distinction (per-layer advection, sigma remap, then SMB to
    the top layer and BMB to the bottom): an approximation, not an identity. Total volume obeys
    ``sum(H*A)_new = sum(H*A)_old + dt * sum(smb*A)`` exactly (interior edges cancel in pairs; the
    synthetic-mesh boundary is implicit no-flux).

    Args:
        mesh: The MPAS mesh.
        thickness: The ice thickness per cell [m].
        u_edge: The edge-normal velocity per edge.
        smb: The surface mass balance per cell, as a thickness rate.
        dt: The step's length [yr].

    Returns:
        The thickness after the step [m].
    """
    h_up = upwind_to_edge(mesh, thickness, u_edge)
    edge_flux = u_edge * h_up * mesh.dv_edge  # volume flux per edge
    return thickness + dt * (smb - divergence(mesh, edge_flux))


def masked_surface_source(
    source: "jax.Array", thickness: "jax.Array", bed: "jax.Array | np.ndarray", config: "Config"
) -> "jax.Array":
    """MALI's SMB application mask.

    MALI's SMB application mask (``mpas_li_advection.F:969-981``): positive SMB is zeroed over
    ice-free ocean cells unconditionally and over bare land cells iff
    ``config_zero_sfcMassBalApplied_over_bare_land``; ablation applies regardless, and iced cells
    are untouched.

    MALI applies one masked surface source to the layered thickness and its tracers in a single call
    (``apply_mass_balance``), so ``conservation/energy``'s temperature step masks identically to
    ``continuity_process``: one rule, two consumers.

    Args:
        source: The surface mass balance per cell.
        thickness: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        config: The case's configuration.

    Returns:
        ``source`` with its positive values zeroed on ice-free ocean cells, and on ice-free land
        where ``config.zero_smb_over_bare_land`` is set.
    """
    bare = thickness <= 0.0
    ocean = bed < config.sea_level
    zero_here = bare & (ocean | bool(config.zero_smb_over_bare_land))
    return jnp.where(zero_here & (source > 0.0), 0.0, source)


def apply_mass_balance_layers(
    layer_thickness: jax.Array,
    tracers: jax.Array | None,
    sfc_mass_balance: jax.Array,
    basal_mass_balance: jax.Array,
    surface_tracers: jax.Array | None,
    basal_tracers: jax.Array | None,
    dt: float,
    negative_layer_rule: str = "none",
) -> "tuple[jax.Array, jax.Array | None]":
    """MALI's layered mass-balance application.

    MALI's layered mass-balance application (``apply_mass_balance``,
    ``mpas_li_advection.F:960-1092``), the layer-of-application physics the depth-averaged step
    collapses: accumulation enters the top layer with the surface tracer blended into the ``H*T``
    product (new basal ice mirrors at the bottom with the basal tracer); ablation eats layers from
    the top down (basal from the bottom up), zeroing the tracer of fully melted layers. Callers pass
    mass balances already converted to ice-thickness rate (m/yr or m/s matching ``dt``) and already
    application-masked and capped (``continuity_process`` semantics); ablation beyond the column
    simply empties it, and the leftover bookkeeping stays with the caller's applied values.

    The order is MALI's per-cell order, and it decides the tracer of a column that melts through to
    its top layer in one step. MALI applies the surface term first (accumulation blended into the
    top layer, ``:984-998``, or ablation eating from the top, ``:1001-1020``) and then the basal
    term (accretion blended into the bottom layer, ``:1032-1047``, or ablation eating from the
    bottom, ``:1049-1069``). The thickness agrees in either order; the tracer does not once basal
    ablation reaches the top layer: MALI blends the step's snow (at ``min(T_air, 0 degC)``) into the
    still-thick top layer and then melts most of it away. A sliver's temperature enters its prisms'
    stiffness, so the order reaches the velocity. The blend is applied only where the accumulation
    is positive, MALI's ``if (sfcMassBalApplied > 0)`` branch, so a column with no accumulation
    carries its tracer through untouched rather than through ``(h*T)/h``.

    A layer at or below zero is a declared variant, not the default. An upwind step over its own raw
    advective bound can leave one, and MALI never computes that state: its fixed-dt mode refuses the
    step (``fe_rk.F:988-994``), as the default does. ``negative_layer_rule = "none"`` (the default)
    is the arithmetic below, which assumes every layer ``>= 0`` and is MALI's on every state a MALI
    run produces; ``"mali_loop"`` (FO mode ``negative_layer_rule``) is MALI's arithmetic on such a
    layer transcribed (F1 and F2 below). Where every layer is positive it reduces to the default
    bitwise at this function's boundary (the default-identity row, `test_continuity.py`); inside the
    compiled scan it reaches the default to the repeat floor. Resolved at trace time, so the
    default's program is unchanged.

    Shapes: layer_thickness (L, C); tracers (T, L, C) or None; sfc/basal_mass_balance (C,);
    surface/basal_tracers (T, C) or None.

    Args:
        layer_thickness: Each layer's thickness per cell [m].
        tracers: Each layer's tracers per cell, or None.
        sfc_mass_balance: The surface mass balance per cell, as a thickness rate.
        basal_mass_balance: The basal mass balance per cell, as a thickness rate.
        surface_tracers: The tracers new surface ice carries, or None.
        basal_tracers: The tracers new basal ice carries, or None.
        dt: The step's length [yr].
        negative_layer_rule: How a layer the ablation drives negative is handled: ``'none'``, or
            MALI's ``'mali_loop'``.

    Returns:
        The layer thicknesses after the mass balance, and the tracers carried with them (None where
        ``tracers`` is).

    Raises:
        ValueError: If ``negative_layer_rule`` is neither ``'none'`` nor ``'mali_loop'``.
    """
    if negative_layer_rule not in ("none", "mali_loop"):
        raise ValueError(
            f"negative_layer_rule must be 'none' or 'mali_loop', got {negative_layer_rule!r}"
        )
    mali_loop = negative_layer_rule == "mali_loop"
    h = layer_thickness
    sfc_acc = jnp.maximum(sfc_mass_balance, 0.0) * dt
    sfc_abl = jnp.maximum(-sfc_mass_balance, 0.0) * dt
    bas_acc = jnp.maximum(basal_mass_balance, 0.0) * dt
    bas_abl = jnp.maximum(-basal_mass_balance, 0.0) * dt

    def eat(h_l: "jax.Array", ablat: "jax.Array", from_top: bool) -> "jax.Array":
        col = h_l if from_top else h_l[::-1]
        c = jnp.cumsum(col, axis=0)
        new = jnp.clip(c - ablat[None, :], 0.0, col)
        # On a column with no negative layer (every state MALI computes) the ablation is MALI's
        # loop's arithmetic (`mpas_li_advection.F:1001-1020`, `:1049-1069`): the demand carried
        # layer by layer (`sfcAblat - layerThickness`), a layer melted whole while it exceeds the
        # layer, the first it does not melted in part (`layerThickness - sfcAblat`), where a closed
        # form would subtract the demand from a running sum. On a layer >= 0 that loop is
        # `layer = max(layer - demand, 0)`, `demand = max(demand - layer, 0)`, each the one
        # operation MALI performs (`x - x` is +0, and the demand never goes negative), so it needs
        # no gate. A column holding a negative layer keeps the closed form, so `mali_loop` below
        # still reduces to this default wherever every layer is positive.
        rem, seq = ablat, []
        for k in range(col.shape[0]):
            seq.append(jnp.maximum(col[k] - rem, 0.0))
            rem = jnp.maximum(rem - col[k], 0.0)
        new = jnp.where((col < 0.0).any(axis=0)[None, :], new, jnp.stack(seq))
        if not mali_loop:
            return new if from_top else new[::-1]
        # F1, `negative_layer_rule = mali_loop`: MALI's ablation loop where a column holds a
        # negative layer (an over-bound upwind step can leave one). `clip(cumsum - ablat, 0, col)`
        # assumes every layer >= 0: a negative layer stays negative and the layers beyond it lose
        # its deficit even at zero ablation. MALI (`mpas_li_advection.F:1004-1015`, `:1054-1063`)
        # enters no loop when the term is zero, and otherwise melts each layer whole while the
        # demand exceeds it (a negative layer is zeroed and its deficit carried) and stops at the
        # first it melts in part. In closed form the loop reaches layer k when the demand exceeds
        # every earlier running sum, melts it whole when it exceeds c_k, and leaves c_k - ablat
        # where it stops. Only a column holding a negative layer takes it, so every other column is
        # the default's `clip` bitwise.
        neg = (col < 0.0).any(axis=0)
        prev = jnp.concatenate(
            [jnp.full((1, c.shape[1]), -jnp.inf, c.dtype), jax.lax.cummax(c, axis=0)[:-1]],
            axis=0,
        )
        reached = ablat[None, :] > prev
        loop = jnp.where(
            reached & (ablat[None, :] > c), 0.0, jnp.where(reached, c - ablat[None, :], col)
        )
        loop = jnp.where(ablat[None, :] > 0.0, loop, col)
        new = jnp.where(neg[None, :], loop, new)
        return new if from_top else new[::-1]

    def accrete(
        h_l: "jax.Array",
        tr: "jax.Array | None",
        k: int,
        acc: "jax.Array",
        tracer_in: "ArrayLike | None",
    ) -> tuple:
        # new ice enters layer k at `tracer_in`, blended into the h*T product, MALI's
        # `thckTracerProducts` (:991-998 top, :1041-1047 bottom), on the accumulating cells only
        # (its `> 0` branch)
        new = h_l[k] + acc
        if tr is not None and tracer_in is not None:
            # each product held from the add (MALI's build has no FMA)
            prod = held(h_l[k][None, :] * tr[:, k, :]) + held(acc[None, :] * tracer_in)
            # Guard the denominator. `jnp.maximum(new, 1e-300)` is not a guard for the derivative:
            # at `new = 0` (a bare column, `h = 0` and `acc = 0`) reverse mode forms
            # `-prod / max(...)**2`, `1e-300**2` underflows to 0.0, `-0/0` is NaN, and the outer
            # `where`'s mask multiplies NaN by zero.
            # `jnp.where(acc > 0, jnp.maximum(new, 1e-300), 1.0)` keeps every selected value bitwise
            # (on that branch `new = h + acc >= acc > 0`, so the maximum is the identity) and the
            # 1.0 lands only on the branch the outer `where` discards. The idiom of
            # `transport.advective_cfl_max_dt` and `transport.vertical_remap`.
            if not mali_loop:
                fresh = acc[None, :] > 0.0
                denom = jnp.where(fresh, jnp.maximum(new[None, :], 1e-300), 1.0)
                t_k = jnp.where(fresh, prod / denom, tr[:, k, :])
                tr = tr.at[:, k, :].set(t_k)
                return h_l.at[k].set(new), tr
            # F2, `negative_layer_rule = mali_loop`: blend only where the new layer is positive.
            # `maximum(new, 1e-300)` assumes `new = h + acc >= acc > 0`, i.e. h >= 0; on a layer the
            # upwind step left negative with acc short of its deficit, new <= 0, the value would
            # read prod / 1e-300 and the derivative NaN (the floor squared). MALI divides by the raw
            # new thickness (`:998`, `:1047`); a layer at or below zero overlaps nothing in the
            # remap (`:2057`), so its tracer is read by nothing downstream, and keeping the advected
            # tracer there gives MALI's column after the remap with a finite derivative. Where
            # new > 0 the selected value is the default's (`maximum(new, 1e-300)` is `new` there).
            fresh = (acc[None, :] > 0.0) & (new[None, :] > 0.0)
            denom = jnp.where(fresh, new[None, :], 1.0)
            t_k = jnp.where(fresh, prod / denom, tr[:, k, :])
            tr = tr.at[:, k, :].set(t_k)
        return h_l.at[k].set(new), tr

    bot_idx = h.shape[0] - 1
    # Surface term (accumulation or ablation per cell, the sign decides), then the basal term, in
    # MALI's own sequence.
    h_s, tracers = accrete(h, tracers, 0, sfc_acc, surface_tracers)
    h1 = eat(h_s, sfc_abl, from_top=True)
    h_b, tracers = accrete(h1, tracers, bot_idx, bas_acc, basal_tracers)
    h2 = eat(h_b, bas_abl, from_top=False)
    if tracers is not None:
        emptied = (h2 == 0.0) & (h > 0.0)
        tracers = jnp.where(emptied[None, :, :], 0.0, tracers)
    return h2, tracers


def dirichlet_cells_from_grid(grid_path: str) -> "np.ndarray":
    """The cells the Dirichlet thickness rule holds.

    A cell with ``dirichletVelocityMask`` set on an interface above the bed, MALI's own lateral set,
    which excludes the basal interface (``mpas_li_mask.F:426-429``: "we don't want to consider
    dirichlet b.c. on the basal boundary"). The grid file's array is
    ``(Time, nCells, nVertInterfaces)``, top-first, so the bed is the last interface. Read only when
    a case selects ``dirichlet_thickness_rule = held``.

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        Each cell's bit: whether ``dirichletVelocityMask`` holds any of its levels but the last.
    """
    import numpy as np
    from netCDF4 import Dataset

    with Dataset(grid_path) as g:
        dm = np.asarray(g["dirichletVelocityMask"][0], dtype=np.int64)
    return dm[:, :-1].max(axis=1) > 0


def continuity_process(
    smb_fn: Callable[[jax.Array], jax.Array] | None = None,
    bed_topography: "np.ndarray | jax.Array | None" = None,
    bmb_fn: "Callable[..., jax.Array] | None" = None,
    layer_fractions: "ArrayLike | None" = None,
    layer_velocity_fn: Callable[[Mesh, Any, Any, Any], jax.Array] | None = None,
    held_cells: "np.ndarray | None" = None,
    fct: "FCTScheme | None" = None,
) -> "Process":
    """Mass continuity on the current ``u_edge``.

    The net source is, in order: the ``smb_fn(t)`` provider when given (time-varying forcing,
    ``forcing/smb.py``), else ``controls.smb``, else zeros. Total volume obeys
    ``sum(H A)_new = sum(H A)_old + dt sum(source A)`` exactly (the continuity step is conservative
    by construction): a telescoping-divergence identity that verifies arithmetic and the provider's
    time indexing, not physics.

    ``bed_topography`` arms MALI's SMB application mask (mpas_li_advection.F:969-981): positive SMB
    is zeroed over ice-free ocean cells unconditionally, and over bare land cells iff
    ``config.zero_smb_over_bare_land``; ablation applies regardless, and iced cells are untouched.
    Without it, the step would deposit SMB onto the open ocean and then calve it, overcounting the
    calving flux. Omit bed (toy meshes) and the source applies raw.

    ``bmb_fn(t, state) -> field`` is the separated basal term: state-derived melt
    (`parameterizations.melt`), added after the SMB application mask; BMB carries its own
    applicability set inside the provider.

    Ablation capping (``mpas_li_advection.F:1001-1074``), armed with ``bed_topography``: MALI melts
    "until the term is used up or the ice is gone" and records the applied value, SMB first (capped
    at the whole post-transport column), then BMB on the post-SMB thickness (capped at the
    remainder), in that order. The conservation identity holds with the applied source, matching
    MALI's own books, where applied-versus-nominal gaps are how capping appears.

    ``layer_fractions`` arms MALI's own per-layer transport. MALI does not advect a depth-averaged
    column: it advects ``layerThickness(k) = layerThicknessFractions(k) * thickness`` with
    ``layerNormalVelocity(k) = 0.5*(normalVelocity(k) + normalVelocity(k+1))`` and sums
    (``fe_rk.F:1538-1556`` for the upwind edge value, ``mpas_li_advection.F`` for the flux,
    ``thickness = sum(layerThickness, 1)``). The two are algebraically the same on a column whose
    layer velocities share a sign (the upwind donor is then the same for every layer and the
    per-layer sum collapses onto ``u_bar * upwind(H)``) and differ only where the velocity reverses
    with depth. That difference is bounded per step and accumulates over a run (test_vs_mali.py's
    ``test_the_per_layer_vs_depth_averaged_thickness_step_is_bounded_over_the_whole_run``).

    ``layer_fractions`` and ``layer_velocity_fn`` arrive together or not at all, and one without the
    other raises. ``layer_velocity_fn(mesh, state, controls, t) -> (n_levels, n_edges)`` is the hook
    ``conservation/energy.temperature_process`` takes, for the same reason: the layer velocities are
    the solver's output in production (``lambda m, s, c, t: s.u_layer``) and recorded fields in the
    machinery gates, and the thickness and the tracer must advect on the same field or they are two
    models. Omitted, the step is the depth-averaged one; there is no silent fallback under a
    per-layer request.

    The sources stay column-level, and that is MALI's arithmetic: ``apply_mass_balance`` melts layer
    by layer but caps the total at the column, so the summed thickness after a layered application
    equals the column application with the same caps. Only the transport is per-layer.

    ``held_cells`` (FO mode ``dirichlet_thickness_rule = held``, a declared variant): a boolean per
    cell whose thickness the step keeps at its value before the step, the lateral Dirichlet cells of
    a regional domain (:func:`dirichlet_cells_from_grid`). Their flux into the domain is still
    computed from that thickness, so the edge admits ``u_D · H₀`` and removes what reaches it. The
    hold is a selection of the step's own result, applied last, so ``None`` (the default, MALI's) is
    this function's program unchanged and an all-False mask is its value bitwise.

    ``fct`` (``config_thickness_advection = 'fct'``): a `transport.FCTScheme`, under which the
    per-layer transport is MALI's flux-corrected one (`transport.fct_layer_step`: the layers as the
    tracer at unit thickness, then ``h + tend·dt``) and the column is their sum in order. It needs
    the per-layer arms. ``None`` is the upwind program unchanged.

    Args:
        smb_fn: The surface mass balance at a time, or None for the controls' ``smb``.
        bed_topography: The bed elevation per cell [m]; None selects the fused toy step.
        bmb_fn: The basal mass balance at a state, or None for none.
        layer_fractions: MALI's layer fractions, which arm the per-layer thickness transport with
            ``layer_velocity_fn``; None for the depth-integrated transport.
        layer_velocity_fn: The layer-midpoint velocities at a state, armed with ``layer_fractions``,
            or None.
        held_cells: The cells the Dirichlet thickness rule holds at the step's starting thickness,
            or None.
        fct: The FCT scheme of ``config_thickness_advection = 'fct'``, or None for upwind.

    Returns:
        The continuity process.

    Raises:
        ValueError: If ``fct`` is given without ``layer_fractions``, or only one of
            ``layer_fractions`` and ``layer_velocity_fn`` is.
    """
    _hold, bed, frac, held, sources = _continuity_parts(
        bed_topography, bmb_fn, fct, held_cells, layer_fractions, layer_velocity_fn, smb_fn
    )

    def stage(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
        step_sources: tuple | None,
    ) -> "ModelState":
        """One transport-and-source update of ``state`` by ``dt`` on the step's ``sources``.

        One transport-and-source update of ``state`` by ``dt`` on the step's ``sources`` (one RK
        stage, or the forward-Euler step).

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            dt: The stage's length [yr].
            t: The step's start [yr].
            step_sources: The step's surface source and basal mass balance (``sources``).

        Returns:
            The state after the stage.

        Raises:
            NotImplementedError: If the fused toy step is handed a drained basal mass balance.
            ValueError: If the process is armed for the per-layer transport and
                ``layer_velocity_fn`` returns None.
        """
        source, bmb = cast("tuple", step_sources)
        if bed is None:
            return _toy_stage(mesh, state, dt, source, bmb, _hold)

        diag = state.diagnostics is not None
        flux_sum, h_t, h_test = _transported(
            mesh, state, controls, dt, t, diag, frac, fct, layer_velocity_fn
        )
        bmb = basal_mass_balance_after_advection(bmb, h_test, config)
        # The cap clamps the thickness, not the rate: MALI's own form, exact zero where a rate cap
        # leaves a rounding residue. `mpas_li_advection.F:1008-1015` melts layer by layer and
        # assigns `layerThickness(iLayer,iCell) = 0.0_RKIND` when the term empties a layer; the
        # applied rate is then reconstructed from what was removed (`:1017-1020`). Capping the rate
        # at `-h_t/dt` and re-multiplying by dt would land an emptied cell at +-1 ulp of zero, since
        # `dt * (h_t / dt)` is not `h_t` in binary floating point, where MALI's stream reads exactly
        # 0.0 on every ice-free cell. That residue is not cosmetic, because `H > 0` is the ice bit
        # (`extent.mali_masks`): a sign at 1e-37 would flip masks, and `fem_geometry_columns` reads
        # those masks. Bitwise wherever the cap does not bind, at the XLA level and not only in
        # algebra: the rewrite `max(h_t + dt*source, 0)` is algebraically the same but removes the
        # `maximum` between the multiply and the add, which lets XLA contract `h_t + dt*b` into an
        # FMA on one route and not the other (`test_smb_bmb_split_identity_and_gradients`'s
        # control-versus-provider row). So the capped rate and its multiply-add are kept and only
        # the result is selected.
        smb_applied = jnp.maximum(source, -h_t / dt)
        h1 = jnp.where(source <= -h_t / dt, 0.0, h_t + dt * smb_applied)
        bmb_applied = None
        if bmb is not None:
            bmb_applied = jnp.maximum(bmb, -h1 / dt)
            h1 = jnp.where(bmb <= -h1 / dt, 0.0, h1 + dt * bmb_applied)
        new = state.with_(H=_hold(state, h1))
        if not diag:
            return new
        # what MALI books for the step (`mpas_li_advection.F:954-1095`): the applied rates (an
        # emptied column's by what it lost, the capped value above), the column's edge flux, and the
        # thickness before and after, the masks MALI's grounding-line flux and its
        # grounded-to-floating volume read (`:647`, `fe_rk.F:571`)
        return new.with_diagnostics(
            sfcMassBalApplied=smb_applied,
            basalMassBalApplied=(jnp.zeros_like(h1) if bmb_applied is None else bmb_applied),
            layerThicknessEdgeFluxSum=cast("jax.Array", flux_sum),
            thicknessBeforeContinuity=state.H,
            thicknessAfterContinuity=new.H,
        )

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        return stage(
            mesh, config, state, controls, dt, t, sources(mesh, config, state, controls, t, dt)
        )

    _tag_continuity_process(bed, bmb_fn, held, process, smb_fn, sources, stage)
    return process


def _toy_stage(
    mesh: "Mesh",
    state: "ModelState",
    dt: float,
    source: "jax.Array",
    bmb: "jax.Array | DrainedBasalMassBalance | None",
    _hold: "Callable[..., jax.Array]",
) -> "ModelState":
    """The fused toy step: the raw source and the basal mass balance in one continuity step.

    Args:
        mesh: The MPAS mesh.
        state: The model state.
        dt: The stage's length [yr].
        source: The surface source per cell [m/yr].
        bmb: The basal mass balance per cell [m/yr], or None for none.
        _hold: The Dirichlet thickness rule's selection of the step's result.

    Returns:
        The state after the step.

    Raises:
        NotImplementedError: If the basal mass balance is a drained one.
    """
    if isinstance(bmb, DrainedBasalMassBalance):
        raise NotImplementedError(
            "the drained internal melt is applied after a stage's advection "
            "(mpas_li_advection.F:593-602), which the fused toy step has no state for: "
            "compose the thermal mass feedback with a bed"
        )
    if bmb is not None:
        source = source + bmb
    return state.with_(H=_hold(state, continuity_step(mesh, state.H, state.u_edge, source, dt)))


def _transported(
    mesh: "Mesh",
    state: "ModelState",
    controls: "Controls",
    dt: float,
    t: "jax.Array",
    diag: bool,
    frac: "jax.Array | None",
    fct: "FCTScheme | None",
    layer_velocity_fn: "Callable[[Mesh, Any, Any, Any], jax.Array] | None",
) -> "tuple[jax.Array | None, jax.Array, jax.Array]":
    """The stage's transport: the column's edge flux, the transported and the tested thickness.

    The column's edge flux per unit length is MALI's layerThicknessEdgeFlux summed down the column
    (`mpas_li_advection.F:665-675`), formed only when a stream reads it.

    Args:
        mesh: The MPAS mesh.
        state: The model state.
        controls: The controls.
        dt: The stage's length [yr].
        t: The step's start [yr].
        diag: Whether a stream reads the step's diagnostics.
        frac: MALI's layer fractions, or None for the depth-integrated transport.
        fct: The FCT scheme, or None for upwind.
        layer_velocity_fn: The layer-midpoint velocities at a state, or None.

    Returns:
        The column's edge flux (None unless ``diag``), the thickness after the transport, and
        MALI's summed layer thickness, which its drained-melt test reads.

    Raises:
        ValueError: If the per-layer transport is armed and ``layer_velocity_fn`` returns None.
    """
    flux_sum = None
    if frac is None:
        h_t = continuity_step(mesh, state.H, state.u_edge, jnp.zeros(mesh.n_cells), dt)
        h_test = h_t
        if diag:
            flux_sum = state.u_edge * upwind_to_edge(mesh, state.H, state.u_edge)
    else:
        u_lay = cast("Callable", layer_velocity_fn)(mesh, state, controls, t)
        if u_lay is None:
            raise ValueError(
                "continuity_process was armed for MALI's per-layer thickness "
                "transport (mpas_li_advection.F) but layer_velocity_fn returned "
                "None. In production that hook reads state.u_layer, which only the "
                "COUPLED thermal solver factories fill (solver/base.velocity_process "
                "fills u_edge alone) — compose without layer_fractions to run the "
                "depth-averaged form, whose difference from MALI's is bounded and "
                "gated at 0.154 m/step, rather than falling back silently"
            )
        if fct is None:
            h_lay, _ = advect_layers(mesh, frac[:, None] * state.H[None, :], u_lay, None, dt)
            h_t = jnp.sum(h_lay, axis=0)
            if diag:
                lay0 = frac[:, None] * state.H[None, :]
                flux_sum = column_sum(
                    jnp.stack(
                        [
                            u_lay[k] * upwind_to_edge(mesh, lay0[k], u_lay[k])
                            for k in range(lay0.shape[0])
                        ]
                    )
                )
        else:
            h_lay, fct_flux, _ = fct_layer_step(
                mesh, fct, state, frac[:, None] * state.H[None, :], u_lay, dt
            )
            h_t = column_sum(h_lay)
            if diag:
                flux_sum = column_sum(fct_flux)
        # MALI's `thickness = sum(layerThickness, 1)` after the advection (`:559`), which its
        # drained-melt test reads
        h_test = column_sum(h_lay)
    return flux_sum, h_t, h_test


def _continuity_parts(
    bed_topography: "np.ndarray | jax.Array | None",
    bmb_fn: "Callable[..., jax.Array] | None",
    fct: "FCTScheme | None",
    held_cells: "np.ndarray | None",
    layer_fractions: "ArrayLike | None",
    layer_velocity_fn: "Callable[[Mesh, Any, Any, Any], jax.Array] | None",
    smb_fn: "Callable[[jax.Array], jax.Array] | None",
) -> tuple[
    Callable[..., jax.Array],
    None | jax.Array,
    None | jax.Array,
    None | jax.Array,
    Callable[..., tuple[Any, ...]],
]:
    """The continuity step's parts: the held-cell rule, the bed, the layers and the sources.

    Args:
        bed_topography: The bed elevation per cell [m]; None selects the fused toy step.
        bmb_fn: The basal mass balance at a state, or None for none.
        fct: The FCT scheme of ``config_thickness_advection = 'fct'``, or None for upwind.
        held_cells: The cells the Dirichlet thickness rule holds at the step's starting thickness,
            or None.
        layer_fractions: MALI's layer fractions, which arm the per-layer thickness transport with
            ``layer_velocity_fn``; None for the depth-integrated transport.
        layer_velocity_fn: The layer-midpoint velocities at a state, armed with ``layer_fractions``,
            or None.
        smb_fn: The surface mass balance at a time, or None for the controls' ``smb``.

    Returns:
        ``_hold``, the held-cell rule: a held cell keeps the step's starting thickness; ``bed``, the
        bed topography, or None to apply the source raw; ``frac``, the layers' thickness fractions,
        or None for the single-layer path; ``held``, the cells whose thickness is held, or None;
        ``sources``, the function giving a step's surface and basal sources.

    Raises:
        ValueError: If FCT is given without the layers, or one of the layers and their velocity
            without the other.
    """
    if fct is not None and layer_fractions is None:
        raise ValueError(
            "config_thickness_advection = 'fct' is MALI's PER-LAYER transport: arm "
            "layer_fractions and layer_velocity_fn (the thermal composition's)"
        )
    if (layer_fractions is None) != (layer_velocity_fn is None):
        raise ValueError(
            "layer_fractions and layer_velocity_fn arm MALI's per-layer thickness "
            "transport together: layer_fractions sets the sigma column and "
            "layer_velocity_fn supplies the layer-midpoint velocities. One without "
            "the other cannot advect anything"
        )
    bed = None if bed_topography is None else jnp.asarray(bed_topography)
    frac = None if layer_fractions is None else jnp.asarray(layer_fractions)
    held = None if held_cells is None else jnp.asarray(held_cells, dtype=bool)

    def _hold(state: "ModelState", h_new: "jax.Array") -> "jax.Array":
        # the Dirichlet thickness rule: the held cells keep the step's starting thickness
        return h_new if held is None else jnp.where(held, state.H, h_new)

    def sources(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        t: "ArrayLike",
        dt: "ArrayLike | None" = None,
    ) -> tuple:
        """The step's surface and basal sources at a state.

        The step's two sources at ``state``, the SMB masked by MALI's application rule on the bed
        path: ``(source, bmb)``. MALI forms them once a step, at its start (the lapse correction,
        ``fe_rk.F:265``; the floating melt, ``:294``; the grounded melt from the column solve,
        ``:300``; the positive-SMB masks on the step's mask, ``fe_rk.F:318``), and every RK stage
        applies the same, so :func:`stage` takes them. ``dt`` is the step's: under
        ``smb_step_rule = window_mean`` the SMB is its mean over the step
        (`forcing.streams.StepMeanField`), and the default ignores it.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            t: The step's start [yr].
            dt: The step's length [yr], for a step rule's mean; None for the record in force.

        Returns:
            The step's surface source and its basal mass balance.
        """
        if smb_fn is not None:
            # the record in force (a recurring stream's at its last read time)
            source = forcing_at(state, cast("Provider", smb_fn), t, dt)
        else:
            smb = getattr(controls, "smb", None)
            source = jnp.zeros(mesh.n_cells) if smb is None else smb
        # The basal term resolves from its provider or its own control, never fused into the net
        # source upstream, so the two can be forced and inverted separately. Applied after the SMB
        # mask, sequentially capped on the MALI path: SMB capped on the column, then BMB on the
        # post-SMB thickness (mpas_li_advection.F:1001-1074), MALI's own association.
        if bmb_fn is not None:
            bmb: jax.Array | None = bmb_fn(t, state)
        else:
            bmb = getattr(controls, "bmb", None)
        if bed is not None:
            # MALI semantics: application mask, then transport, then sequentially capped sources
            # (SMB on the whole column, BMB on the remainder).
            source = masked_surface_source(source, state.H, bed, config)
        return source, bmb

    return _hold, bed, frac, held, sources


def _tag_continuity_process(
    bed: "None | jax.Array",
    bmb_fn: "Callable[..., jax.Array] | None",
    held: "None | jax.Array",
    process: "Callable[..., ModelState]",
    smb_fn: "Callable[[jax.Array], jax.Array] | None",
    sources: "Callable[..., tuple[Any, ...]]",
    stage: "Callable[..., ModelState]",
) -> "None":
    """Attach the continuity process's step limit and the two halves the RK integrator calls.

    Args:
        bed: The bed topography, or None to apply the source raw.
        bmb_fn: The basal mass balance at a state, or None for none.
        held: The cells whose thickness is held, or None.
        process: The continuity process.
        smb_fn: The surface mass balance at a time, or None for the controls' ``smb``.
        sources: The function giving a step's surface and basal sources.
        stage: The continuity stage on a velocity and a step.

    """

    def step_limit_s(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        t: "ArrayLike",
        kind: str,
    ) -> "float | jax.Array":
        """The flotation-crossing step limit.

        The flotation-crossing step limit, declared by the equation whose update crosses the
        switch. ``model.adaptive_head`` asks it under ``dt_limit = "flotation_crossing"`` and min's
        the answer into MALI's proposal before the floor (where MALI's own extra CFL terms enter,
        ``fe_rk.F:1380-1409``).

        The explicit step holds the head's velocity for the whole step. Where that step carries a
        dynamic cell across flotation, its quadrature points lose their friction at the next solve
        and the speed jumps; the next step carries it back, and the alternation can set the CFL step
        repeatedly while the derivative, holding the step, amplifies it. MALI's model does the same
        on a matched state, and the swing is gone at dt/2: a discretisation limit, not physics. The
        limit is local to the switch: the step ends where the explicit update would cross flotation,
        and it is MALI's step wherever no cell crosses (the hard limit). Each term is MALI's own:
        the flotation law (`mpas_li_mask.F`, `extent.floating_cells`:
        ``(rho_i / rho_o) H <= sea_level - bed``), the explicit tendency of this step
        (``continuity_step`` at unit dt, ``source - div(u H)``, linear in dt), the dynamic threshold
        (``config_dynamic_thickness``) and the 1-second step quantum (``fe_rk.F:1435``). No tuned
        parameter enters.

        The term: for each iced dynamic cell (``H > config_dynamic_thickness``) with a marine bed
        (flotation thickness ``H_f = (rho_o / rho_i)(sea_level - bed) > 0``) whose tendency points
        at the switch (grounded and thinning, or floating and thickening), the crossing time is ``|H
        - H_f| / |dH/dt|``; the limit is the smallest over the cells whose crossing time is at least
          MALI's minimum step,
          ``config_min_adaptive_timestep`` (``config.adaptive_min_dt``; ``fe_rk.F:1440-1443`` makes
          a proposal below it a hard error), and the one-second quantum (``fe_rk.F:1435``) where the
          namelist sets none. A cell closer than that is at the switch and crosses freely (the Zeno
          guard: a step MALI cannot take is not a limit); ``inf`` with no such cell, so MALI's
          proposal is unchanged bitwise there. The floor is MALI's minimum, not the quantum, so the
          variant never proposes a step MALI refuses. The predictor is the depth-averaged tendency
          on every path (the per-layer transport differs from it by a bounded amount); it decides a
          step length, never the update. On the toy path (no bed) there is no flotation and no
          limit.

        Its derivative follows the step's spelling: ``held`` floors it to zero as it floors the
        CFL's; ``through`` carries it.

        Args:
            mesh: The MPAS mesh.
            config: The case's configuration.
            state: The model state.
            controls: The controls.
            t: The step's start [yr].
            kind: The step limit asked for: ``'flotation_crossing'``.

        Returns:
            The longest step [s] that takes no cell across flotation; infinite where none binds.

        Raises:
            ValueError: If ``kind`` is not ``'flotation_crossing'``.
        """
        if kind != "flotation_crossing":
            raise ValueError(
                f"continuity_process knows the step limit 'flotation_crossing', not {kind!r}"
            )
        if bed is None:
            return jnp.inf
        from jaxmali.core.constants import SECONDS_PER_YEAR

        if smb_fn is not None:
            source = forcing_at(state, cast("Provider", smb_fn), t)
        else:
            smb = getattr(controls, "smb", None)
            source = jnp.zeros(mesh.n_cells) if smb is None else smb
        source = masked_surface_source(source, state.H, bed, config)
        if bmb_fn is not None:
            bmb: jax.Array | None = bmb_fn(t, state)
        else:
            bmb = getattr(controls, "bmb", None)
        if isinstance(bmb, DrainedBasalMassBalance):
            # the limit projects the tendency at the step's start, before any advection; it takes
            # the drained form, the one a column applies while it stays thermally active
            bmb = bmb.drained
        if bmb is not None:
            source = source + bmb
        h = state.H
        # the explicit tendency [m/yr]: `continuity_step` is linear in dt, so one unit step is it
        rate = continuity_step(mesh, h, state.u_edge, source, 1.0) - h
        h_f = (config.rho_ocean / config.rho_ice) * (config.sea_level - bed)
        grounded = (config.rho_ice / config.rho_ocean) * h > (config.sea_level - bed)
        gap = jnp.where(grounded, h - h_f, h_f - h)
        toward = jnp.where(grounded, rate < 0.0, rate > 0.0)
        # guarded quotient (the where-NaN discipline): the unselected branch divides by 1.0
        t_cross_s = gap / jnp.where(toward, jnp.abs(rate), 1.0) * SECONDS_PER_YEAR
        # the Zeno guard: MALI's minimum step (`config_min_adaptive_timestep`), the quantum below it
        floor_s = max(1.0, float(getattr(config, "adaptive_min_dt", 0.0) or 0.0))
        binding = (h > config.dynamic_thickness) & (h_f > 0.0) & toward & (t_cross_s >= floor_s)
        if held is not None:
            # a held cell's thickness does not move, so it crosses nothing
            binding = binding & ~held
        return jnp.min(jnp.where(binding, t_cross_s, jnp.inf))

    cast("Any", process).step_limit_s = step_limit_s
    # the two halves the RK integrator calls (`model._rk_step`)
    cast("Any", process).sources = sources
    cast("Any", process).stage = stage
    # MALI's step: advection/mass update after the thermal column solve (fe_rk.F:1193 follows :291),
    # consumed by model.compose.
    cast("Any", process).conservation_position = 1


def continuity_process_from_config(
    config: "Config",
    *,
    bed_topography: "np.ndarray",
    smb_fn: "Callable[[jax.Array], jax.Array] | None",
    bmb_fn: "Callable[..., jax.Array] | None",
    layer_fractions: "ArrayLike | None" = None,
    layer_velocity_fn: "Callable[[Mesh, ModelState, Controls, jax.Array], jax.Array] | None" = None,
    held_cells: "np.ndarray | None" = None,
    fct: "FCTScheme | None" = None,
) -> "Process":
    """The mass equation's own config resolver.

    Validates the SMB provenance the namelist declares and composes :func:`continuity_process`:
    ``config_smb_source = 'file'`` (the Registry default) requires the ``smb_fn`` provider, since
    composing without it would silently run zero SMB. The BMB provider arrives already resolved by
    ``melt.bmb_fn_from_config``; the law selection lives with the melt laws.

    ``layer_fractions`` / ``layer_velocity_fn`` arm MALI's per-layer transport (see
    :func:`continuity_process`). They are threaded from the composition site rather than read from
    ``config`` because they are mesh data (``layerThicknessFractions``) and a solver output, not
    namelist options: ``config_thickness_advection = 'fo'`` is per-layer unconditionally in MALI,
    and whether we can perform it depends on whether the solver emits layer velocities.

    ``held_cells`` is the grid's lateral Dirichlet set (:func:`dirichlet_cells_from_grid`), data the
    option names, as the calving mask is the front's: required under
    ``dirichlet_thickness_rule = held`` and refused under ``none`` (a mask handed to the default
    would hold cells the namelist never declared).

    Args:
        config: The case's configuration.
        bed_topography: The bed elevation per cell [m].
        smb_fn: The surface mass balance at a time, or None for the controls' ``smb``.
        bmb_fn: The basal mass balance at a state, or None for none.
        layer_fractions: MALI's layer fractions, which arm the per-layer thickness transport with
            ``layer_velocity_fn``; None for the depth-integrated transport.
        layer_velocity_fn: The layer-midpoint velocities at a state, armed with ``layer_fractions``,
            or None.
        held_cells: The cells the Dirichlet thickness rule holds at the step's starting thickness,
            or None.
        fct: The FCT scheme of ``config_thickness_advection = 'fct'``, or None for upwind.

    Returns:
        The continuity process the configuration selects.

    Raises:
        NotImplementedError: If the configuration's surface mass balance, FCT advection or held
            Dirichlet thickness is selected without what it reads (``smb_fn``, ``fct``,
            ``held_cells``), or its SMB source is not served.
        ValueError: If ``fct`` is given under another thickness advection,
            ``dirichlet_thickness_rule`` is neither ``'none'`` nor ``'held'``, or ``held_cells`` is
            given under ``'none'``.
    """
    rule = getattr(config, "dirichlet_thickness_rule", "none")
    if rule == "held" and held_cells is None:
        raise NotImplementedError(
            "dirichlet_thickness_rule = held: supply held_cells (mass.dirichlet_cells_from_grid) — "
            "composing without them would run MALI's draining rim under a case that "
            "declared the hold"
        )
    if rule == "none" and held_cells is not None:
        raise ValueError(
            "held_cells given under dirichlet_thickness_rule = none: the default holds nothing; "
            "declare `dirichlet_thickness_rule = held` in the case's namelist.jaxmali"
        )
    if rule not in ("none", "held"):
        raise ValueError(f"dirichlet_thickness_rule must be 'none' or 'held', got {rule!r}")
    # the scheme is the namelist's, and its data (`transport.FCTScheme`) is required under 'fct' and
    # refused under 'fo', as the held cells are under their rule
    scheme = getattr(config, "thickness_advection", "fo")
    if scheme == "fct" and fct is None:
        raise NotImplementedError(
            "config_thickness_advection = 'fct': supply fct (transport.fct_scheme_from_config) — "
            "composing without it would advect by upwind under a case that declared FCT"
        )
    if scheme != "fct" and fct is not None:
        raise ValueError(f"fct given under config_thickness_advection = {scheme!r}")
    if config.smb_source == "file":
        if smb_fn is None:
            raise NotImplementedError(
                "config_smb_source = 'file': supply smb_fn (forcing/smb.py's "
                "provider) — composing without it would silently run zero SMB"
            )
    else:  # the reader constrains to {'file'}; refuse anything that slips past
        raise NotImplementedError(f"config_smb_source = {config.smb_source!r} is not served")
    return continuity_process(
        smb_fn=smb_fn,
        bed_topography=bed_topography,
        bmb_fn=bmb_fn,
        layer_fractions=layer_fractions,
        layer_velocity_fn=layer_velocity_fn,
        held_cells=held_cells,
        fct=fct,
    )
