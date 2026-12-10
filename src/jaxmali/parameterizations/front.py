"""Front-maintenance providers: MALI's post-advection extent terms.

Every front-maintenance term is a mass flux at the front carrying a perturbable scalar amplitude
that defaults to the MALI value: ``dJ/d(amplitude)`` is well defined even where ``dJ/dH`` through a
cell-selection switch is not, and the amplitude is the useful sensitivity.

``restore_calving_front``, the ISMIP6 fixed-front protocol
(``mpas_li_calving.F:li_restore_calving_front``):

* Advance removal (implemented): marine cells (``bed < sea_level``) that were not ice-covered at the
  run's initial state lose any ice they carry, entirely; MALI adds the removed volume to
  ``calvingThickness`` → ``totalCalvingFlux``. Ice advancing onto bare land is untouched.
* Retreat restoration (``config_restore_calving_front_prevent_retreat``, not implemented): tops thin
  initial-ice marine cells up to ``0.1 * dynamic_thickness``. It creates mass ("Note: Mass is not
  conserved", the source says), so composition sites refuse ``.true.`` rather than approximate it
  (``Config.restore_prevent_retreat`` exists so they can).

The removal set is static, a function of the run's initial extent and the bed, not of the evolving
state, so this process is linear in ``H`` with two-sided derivatives everywhere.

The initial ice extent is history state (MALI's ``li_mask_ValueInitialIceExtent`` bit): a function
of the run's t0 thickness, not of the current state. The process closes over it, as
``calving_mask_process`` closes over its mask; a restarted run must pass the original run's initial
thickness, never one recomputed from the checkpoint.

Initialization: MALI runs ``li_calve_ice`` at init too (``mpas_li_core.F:838``), so
front-maintenance terms apply once to the initial state before the first step. A composition that
skips this diverges at once on any state the guards would clean (a berg MALI removes at record 0
would be advected and kept). Composition sites apply the enabled front-maintenance processes to
state0.
"""

import types
from typing import TYPE_CHECKING, Callable, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.mesh import operators
from jaxmali.parameterizations.damage import crevasse_depth_calving_process
from jaxmali.parameterizations.extent import floating_cells
from jaxmali.parameterizations.front_geometry import (
    DYN_MARGIN_BIT,
    DYNAMIC_BIT,
    FLOATING_BIT,
    GL_BIT,
    ICE_BIT,
    MARGIN_BIT,
    FrontGeometry,
    declares_dynamic_bit,
    dynamic_bit,
    held_materialised,
    open_ocean,
)

if TYPE_CHECKING:
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState, Provider
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process
    from jaxmali.parameterizations.damage import CrevasseGrid
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.parameterizations.surface import LapsedField


def front_masks(
    h: "np.ndarray | jax.Array",
    bed: "jax.Array",
    config: "Config",
    adj: "MaskAdjacency | None" = None,
) -> tuple:
    """The mask trio the removal ops select on, at the current state.

    The mask trio the removal ops select on, at the current state (MALI recomputes masks before each
    op: li_calve_ice interleaves li_calculate_mask calls). Piecewise-constant selection.

    The dynamic bit is `mali_masks`' own, not a bare thickness test: ``mpas_li_mask.F`` follows
    ``h > config.dynamic_thickness`` with the floating-margin demotion (a floating margin cell
    beside open ocean and thinner than 0.95x its thinnest non-margin iced neighbour loses the bit).
    The bare test is a strict superset, and the extra cells sit outside each island's connected list
    and fail phase 2's closure test (``mpas_li_calving.F:1172-1210``), so islands MALI removes would
    read dynamically connected and be kept.

    ``adj`` is grid adjacency (``extent.MaskAdjacency``), which the demotion needs: the ``Mesh``
    pytree carries ``cells_on_edge`` only, and the culled edge set cannot reconstruct MALI's pad
    slots, whose unguarded reads are part of the rule (a domain-boundary cell reads bed
    0 < sea_level as an open-ocean neighbour). ``adj=None`` therefore runs stage 1 alone and is the
    toy path; :func:`front_processes_from_config` refuses it by name, so no config-composed model
    can reach it.

    Args:
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        config: The case's configuration.
        adj: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the toy path).

    Returns:
        The grounded, floating and dynamic bits per cell.
    """
    ice = h > 0.0
    floating = ice & floating_cells(
        h, bed, rho_ice=config.rho_ice, rho_ocean=config.rho_ocean, sea_level=config.sea_level
    )
    grounded = ice & ~floating
    dynamic = dynamic_bit(cast("jax.Array", h), bed, config, cast("MaskAdjacency", adj))
    return grounded, floating, dynamic


def front_fractions(
    mesh: "Mesh",
    h: "ArrayLike",
    bed: "jax.Array",
    config: "Config",
    width: float | None = None,
    adj: "MaskAdjacency | None" = None,
) -> tuple:
    """The smooth analogue of :func:`front_masks`.

    The front-maintenance declared variant's mask trio as fractions.

    The leaf ramps are the projection kernel (`extent.compact_ramp`), and -> multiply, not -> 1 - x;
    ``ice = h > 0`` stays hard (the domain boundary). The widths are derived, not config values: the
    change of variables ``w = |grad phi| * Dx`` (`operators.neighbor_abs_diff_max`, the mesh-side
    twin of `extent.projection_width`), clipped by the domain bound ``w <= 2 * threshold`` for the
    thickness-space leaves. A config width alone would leave flipping cells outside the support,
    carrying no derivative.

    The hard limit is `front_masks` exactly: where a cell sits at least half a width from both
    thresholds every ramp saturates to 0/1 (compact support), and a locally uniform field reads
    width 0, the boolean.

    Args:
        mesh: The MPAS mesh.
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        config: The case's configuration.
        width: A width that replaces the derived ones, or None to derive them.
        adj: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the toy path).

    Returns:
        The grounded, floating and dynamic fractions per cell.
    """
    from jaxmali.mesh.operators import neighbor_abs_diff_max
    from jaxmali.parameterizations.extent import floating_fraction

    hh = jnp.asarray(h, dtype=jnp.float64)
    ice = (hh > 0.0).astype(hh.dtype)
    jac = neighbor_abs_diff_max(mesh, hh)
    if width is not None:
        jac = jnp.broadcast_to(jnp.asarray(width, dtype=jac.dtype), jac.shape)
    w_dyn = jnp.minimum(jac, 2.0 * config.dynamic_thickness)
    # The demotion is smoothed too, by `extent.dynamic_fraction`, which carries both stages at any
    # width and gates its own hard limit (stage 1 alone disagrees with the boolean). Routing the
    # hard arm through `mali_masks`' bit without routing this one would break
    # `test_every_declared_variants_default_is_BITWISE_the_pre_variant_model`, so both arms use
    # the one rule.
    dyn = dynamic_bit(hh, bed, config, cast("MaskAdjacency", adj), width=w_dyn)
    # flotation through the shared variant kernel (one definition): the excess is a thickness, so
    # the same derived Jacobian is its width. The ice gate inside floating_fraction is the hard
    # domain boundary, as everywhere.
    flot = floating_fraction(
        hh,
        bed,
        rho_ice=config.rho_ice,
        rho_ocean=config.rho_ocean,
        sea_level=config.sea_level,
        width=cast("float | None", jac),
    )
    grounded = ice - flot  # ice and not floating, exact within the ice set
    return grounded, flot, dyn


def _front_smoothing_from_config(config: "Config") -> "float | None":
    """Resolve the front-maintenance smoothing mode to the factories' selector.

    Resolve ``front_maintenance_smoothing``, a mode and never a number, to the factories'
    selector. ``'none'`` is MALI's boolean path (returns ``None``); ``'derived'`` turns the selector
    on (the widths themselves are derived inside :func:`front_fractions`, so the returned 1.0 is a
    flag). Any other value raises. This is the path a deck takes; the factories' explicit
    ``smoothing_width`` argument stays for the gates.

    Args:
        config: The case's configuration.

    Returns:
        1.0, the selector on, or None for MALI's boolean path.

    Raises:
        NotImplementedError: If the mode is neither ``'none'`` nor ``'derived'``.
    """
    mode = config.front_maintenance_smoothing
    if mode == "none":
        return None
    if mode == "derived":
        return 1.0
    raise NotImplementedError(
        f"front_maintenance_smoothing = {mode!r} is not a supported "
        "mode ('none' or 'derived') — no silent defaults"
    )


def remove_icebergs_process(
    bed_topography: "np.ndarray",
    amplitude: float = 1.0,
    smoothing_width: float | None = None,
    mask_adjacency: "MaskAdjacency | None" = None,
) -> "Process":
    """MALI's iceberg removal by flood fill from grounded dynamic ice.

    MALI's ``li_remove_icebergs`` (``mpas_li_calving.F:4434-4588``): flood-fill from
    grounded+dynamic seeds, first through floating+dynamic ice, then a second fill through the
    floating+non-dynamic fringe (which keeps the attached non-dynamic collar itself, while dynamic
    ice isolated behind such a collar stays unreached and is removed, per the source comment:
    isolated dynamic ice breaks the velocity solve); any floating cell left unreached is an iceberg
    and loses its full column (booked into ``calvingThickness`` -> ``totalCalvingFlux``). Compose
    after continuity, after ``remove_small_islands`` (the li_calve_ice order: mask_calving ->
    islands -> icebergs). The RK integrator's extra mid-stage call (``fe_rk.F:554``, before each
    stage's solve) is this process too, called by ``model.ssp_rk_process``.

    ``amplitude`` scales the removal (1.0 = MALI). Selection is a moving set (unlike restore's
    static set): the gradient at removed cells is the one-sided value through ``amplitude``;
    retained cells pass dH through untouched.

    ``smoothing_width`` selects the declared variant: ``None``, the default, is the boolean path
    above, bitwise unchanged. Any other value turns the mask trio into fractions
    (:func:`front_fractions`; the widths are derived, the argument is a selector) and the fills into
    :func:`operators.flood_fill_fraction` by the fixed algebra: or -> max, and -> multiply, and
    ``~dynamic`` becomes ``1 - dyn``. The hop bound is the state-free mesh bound
    (`operators.flood_fill_hop_bound`, sufficient for any grow set by the triangle inequality, which
    the traced loop requires). The removal itself is ``H * (1 - amplitude * berg_fraction)``, the
    boolean ``where``'s arithmetic at 0/1 input.

    Args:
        bed_topography: The bed elevation per cell [m].
        amplitude: The removal's scale (1.0 = MALI).
        smoothing_width: The declared variant's selector, or None for MALI's boolean path.
        mask_adjacency: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the
            toy path).

    Returns:
        The process.
    """
    bed = jnp.asarray(bed_topography)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        h = state.H
        # An unset argument defers to the config the process is handed, so the deck reaches the
        # variant; an explicit argument wins (the gates' path).
        sw = (
            smoothing_width if smoothing_width is not None else _front_smoothing_from_config(config)
        )
        if sw is None:
            grounded, floating, dynamic = front_masks(h, bed, config, mask_adjacency)
            reached = operators.flood_fill(mesh, grounded & dynamic, floating & dynamic)
            reached = operators.flood_fill(mesh, reached, floating & ~dynamic)
            bergs = floating & ~reached
            return state.with_(H=jnp.where(bergs, (1.0 - amplitude) * h, h))
        grounded, floating, dynamic = front_fractions(mesh, h, bed, config, adj=mask_adjacency)
        hops = operators.flood_fill_hop_bound(mesh)
        reached = operators.flood_fill_fraction(
            mesh, grounded * dynamic, floating * dynamic, hops=hops
        )
        reached = operators.flood_fill_fraction(
            mesh, reached, floating * (1.0 - dynamic), hops=hops
        )
        berg_fraction = floating * (1.0 - reached)
        return state.with_(H=h * (1.0 - amplitude * berg_fraction))

    cast("Any", process).applies_at_init = True  # in li_calve_ice, which MALI runs at init
    cast("Any", process).li_calve_ice_position = 2
    # an iceberg's column is booked into calvingThickness (`mpas_li_calving.F:4563`)
    cast("Any", process).books_as = "calving"
    return declares_dynamic_bit(process, bed, mask_adjacency)


def _islands_smooth(
    mesh: "Mesh",
    config: "Config",
    state: "ModelState",
    bed: "jax.Array",
    amplitude: float,
    adj: "MaskAdjacency | None" = None,
) -> "ModelState":
    """The three phases of :func:`remove_small_islands_process` under the fixed algebra.

    The three phases of :func:`remove_small_islands_process` under the fixed algebra (that factory's
    docstring has the derivation). Composition is exact phase for phase; every op reduces to its
    boolean at boolean input.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        state: The state.
        bed: The bed elevation per cell [m].
        amplitude: The removal's scale (1.0 = MALI).
        adj: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the toy path).

    Returns:
        The state after the three phases.
    """
    h = state.H
    grounded, floating, dynamic = front_fractions(mesh, h, bed, config, adj=adj)
    n = mesh.n_cells
    hops = operators.flood_fill_hop_bound(mesh)

    # Phase 1: candidates, as fractions: <= 1 grounded neighbour is not(at_least_two(grounded)); "no
    # dynamic neighbour has > 1 grounded neighbour" is not(max_nb(dyn * at_least_two(grounded))).
    smooth_island_closure = _smooth_island_closure(amplitude, dynamic, grounded, h, mesh, n)

    # Phase 3: stranded-remnant cleanup at the post-removal state, gated by "anything removed" (any
    # -> max) as the boolean guards on a count.
    grounded2, floating2, _dyn2 = front_fractions(
        mesh, smooth_island_closure.h1, bed, config, adj=adj
    )
    ice2 = (smooth_island_closure.h1 > 0.0).astype(
        smooth_island_closure.h1.dtype
    )  # the domain boundary stays hard
    reached = operators.flood_fill_fraction(mesh, grounded2, ice2, hops=hops)
    strays = floating2 * (1.0 - reached)
    any_removed = jnp.max(smooth_island_closure.removed)
    h2 = smooth_island_closure.h1 * (1.0 - amplitude * any_removed * strays)
    return state.with_(H=h2)


def _smooth_island_closure(
    amplitude: "float",
    dynamic: "jax.Array",
    grounded: "jax.Array",
    h: "jax.Array",
    mesh: "Mesh",
    n: "int",
) -> "types.SimpleNamespace":
    """The smooth islands' closure test against frozen fractions, and the ice it removes.

    Args:
        amplitude: The removal's scale (1.0 = MALI).
        dynamic: The dynamic fraction of each cell.
        grounded: The grounded fraction of each cell.
        h: The ice thickness [m].
        mesh: The MPAS mesh.
        n: The cell count.

    Returns:
        A namespace: ``h1``, the thickness with the islands removed [m]; ``removed``, the thickness
        removed [m].
    """
    atl2_g = operators.neighbor_at_least_two(mesh, grounded)
    few_grounded = 1.0 - atl2_g
    worst_nb = operators.neighbor_max(mesh, dynamic * atl2_g)
    island = grounded * few_grounded * (1.0 - worst_nb)

    # Phase 2: the sequential closure test against frozen fractions.
    def nbr_frac_max(cells: "jax.Array") -> "jax.Array":
        return operators.neighbor_max(mesh, cells)

    def body(carry: tuple, i: "jax.Array") -> tuple:
        island_left, remove = carry
        onehot = jnp.zeros(n).at[i].set(1.0)
        nbrs_i = nbr_frac_max(onehot)  # one-hot neighbourhood (graph, not state)
        grounded_nbrs = nbrs_i * grounded
        ell = jnp.maximum(
            onehot,
            jnp.maximum(nbrs_i * dynamic, nbr_frac_max(grounded_nbrs) * dynamic),
        )
        # every dynamic neighbour of L must be inside L: not any(...) -> product
        # form 1 - max_c( nbr_max(L) * dyn * (1 - L) )
        outside = jnp.max(nbr_frac_max(ell) * dynamic * (1.0 - ell))
        isolated = 1.0 - outside
        fire = island_left[i] * isolated
        remove = jnp.maximum(remove, fire * ell)
        island_left = island_left * (1.0 - fire * ell)
        return (island_left, remove), None

    # No `lax.cond` guard here, for the derivative's sake. The boolean path's phase 2 carries one
    # (:func:`remove_small_islands_process`): there ``island_left`` is a bool and the scan carries
    # no cotangent, so skipping a non-firing iteration is the identity. Here ``island_left[i]`` is a
    # differentiable fraction, and at ``island_left[i] == 0`` the true arm still contributes
    # ``d remove / d island_left[i] = isolated * ell``, the term this variant exists to supply; a
    # guard on ``> 0`` would delete it at the ramp's zero end. The variant therefore keeps the
    # O(nCells x nEdges) cost.
    (_, removed), _ = jax.lax.scan(body, (island, jnp.zeros(n)), jnp.arange(n))
    h1 = h * (1.0 - amplitude * removed)
    return types.SimpleNamespace(h1=h1, removed=removed)


def remove_small_islands_process(
    bed_topography: "np.ndarray",
    amplitude: float = 1.0,
    smoothing_width: float | None = None,
    mask_adjacency: "MaskAdjacency | None" = None,
) -> "Process":
    """MALI's removal of small islands, in three phases.

    MALI's ``remove_small_islands`` (``mpas_li_calving.F:1055-1266``), three phases reproduced
    exactly:

    * Phase 1 (parallel): a grounded cell is an island candidate iff it has <= 1 grounded neighbour
      and none of its dynamic neighbours has > 1 grounded neighbour (the pinning-point pre-filter).
    * Phase 2 (sequential over cell index, replicated with ``lax.scan``; MALI's loop carries an
      ``islandMask`` skip against masks frozen at the pre-pass state, so order matters at 2-cell
      dynamic islands): the island's connected set L = {island} ∪ its dynamic neighbours ∪ each
      grounded neighbour's dynamic neighbours; the island is removed iff every dynamic neighbour of
      every member of L is itself in L (dynamically isolated). Removal zeroes all of L, the island
      and its listed dynamic neighbours, and clears their candidacy.
    * Phase 3 (cleanup, only if anything was removed): with masks recomputed at the post-removal
      state, flood-fill from all grounded ice through all ice; unreached floating cells are stranded
      remnants and are removed too.

    Removed volume books into ``calvingThickness`` -> ``totalCalvingFlux`` (the accumulator restore
    and icebergs use). Moving-selection differentiability, as icebergs.

    ``smoothing_width`` selects the declared variant (phases 1 and 2): ``None`` is the boolean path,
    bitwise unchanged. Otherwise the mask trio becomes :func:`front_fractions`, and the three phases
    keep their exact composition under the fixed algebra:

    * phase 1's count predicates are `operators.neighbor_at_least_two` (`max_{i<j}(f_i f_j)`, exact
        at boolean input, no scale) with not -> 1 - x;
    * phase 2 stays the sequential `lax.scan` against masks frozen at the pre-pass state (the smooth
        analogue freezes the pre-pass fractions), with the closure test's booleans as fractions: L
        is a max-composition, "every dynamic neighbour of L is inside L" is
        `1 - max_c(nbr_max(L) * dyn * (1 - L))`, and removal accumulates multiplicatively
        (`remove = max(remove, fire * L)`, `island_left *= 1 - fire * L`);
    * phase 3's guard (anything removed) is `max(remove)` as a factor and the stranded fill is
        :func:`operators.flood_fill_fraction` at the state-free mesh hop bound.

    Every substitution reduces to the boolean op exactly at boolean input, so the variant is bitwise
    the hard path wherever every ramp is saturated.

    Args:
        bed_topography: The bed elevation per cell [m].
        amplitude: The removal's scale (1.0 = MALI).
        smoothing_width: The declared variant's selector, or None for MALI's boolean path.
        mask_adjacency: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the
            toy path).

    Returns:
        The process.
    """
    bed = jnp.asarray(bed_topography)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        h = state.H
        # the deck's path: see remove_icebergs_process.
        sw = (
            smoothing_width if smoothing_width is not None else _front_smoothing_from_config(config)
        )
        if sw is not None:
            return _islands_smooth(mesh, config, state, bed, amplitude, mask_adjacency)
        grounded, floating, dynamic = front_masks(h, bed, config, mask_adjacency)
        n = mesh.n_cells

        # Phase 1: candidates.
        ngn = operators.neighbor_count(mesh, grounded)
        dyn_nb_worst = operators.neighbor_max(mesh, jnp.where(dynamic, ngn, 0))
        island = grounded & (ngn <= 1) & (dyn_nb_worst <= 1)

        # Phase 2: sequential closure test with the islandMask skip, masks frozen at the pre-pass
        # state (MALI recalculates only after the loop). The guard is the source's own,
        # `mpas_li_calving.F:1172`, `if (islandMask(iCell) == 1) then`, wrapping MALI's entire
        # phase-2 body. Without it the loop is O(nCells) with three full-mesh `neighbor_any` calls
        # per iteration, nearly all of a model step outside the velocity solve on a continental
        # mesh. It is exact: `fire = island_left[i] & isolated`, so with `island_left[i]` False the
        # true arm returns `remove | (False & ell) = remove` and
        # `island_left & ~(False & ell) = island_left`, both carries untouched. `island_left` is
        # only ever cleared, so the firing set is bounded by phase 1's candidates: a grounded cell
        # with <= 1 grounded neighbour. `lax.cond` and not `jnp.where`: XLA:CPU lowers a Conditional
        # to a real branch, so the false arm costs a predicate; `where` evaluates both arms. Not
        # vmapped anywhere: a `vmap` turns a cond into a select and would restore the cost. The loop
        # visits the candidates only, in ascending cell index: a non-candidate's iteration is the
        # identity, so iterating the candidates' indices in order makes exactly the scan's `_fire`
        # calls on the same carries
        # (`test_islands_phase2_guard_reproduces_the_unguarded_loop_bitwise`). A `while_loop` over
        # boolean carries composes with the step's derivatives as `flood_fill`'s does below. A
        # function of what it is handed: the mesh and the three frozen masks are arguments, never
        # closures, because a world's gathered form runs this loop on the whole mesh with the masks
        # gathered whole. On one program they are `mesh` and the same arrays.
        _phase2 = _islands_phase2()

        # Mesh-wide: a sequential loop over the candidates in global order, each reading at most
        # three hops round its candidate against the frozen masks; in a world its form gathers the
        # masks whole and runs this loop on the whole mesh.
        removed = operators.mesh_wide(
            "islands_phase2", _phase2, mesh, island, grounded, dynamic, shape=(n,), dtype=bool
        )
        h1 = jnp.where(removed, (1.0 - amplitude) * h, h)

        # Phase 3: stranded-remnant cleanup at the post-removal state, only when something was
        # removed (MALI guards on the removed count; an unguarded fill would do the icebergs op's
        # job here).
        h2 = _stranded_cleanup(mesh, config, bed, mask_adjacency, amplitude, h1, removed)
        return state.with_(H=h2)

    _tag_island_process(process)
    return declares_dynamic_bit(process, bed, mask_adjacency)


def _islands_phase2() -> "Callable[[Mesh, jax.Array, jax.Array, jax.Array], jax.Array]":
    """MALI's phase 2 of the islands' removal, as a function of the mesh and the frozen masks.

    Returns:
        The phase: the mesh, the candidates and the grounded and dynamic masks to the
        cells removed.
    """

    def _phase2(
        m: "Mesh", island: "jax.Array", grounded_: "jax.Array", dynamic_: "jax.Array"
    ) -> "jax.Array":
        n_ = m.n_cells

        # Adjacency as boolean rows is not materializable (n^2); phase 2 uses per-cell one-hot
        # masks through the operators layer instead. Cost is O(nCells x nEdges) per firing
        # candidate; the ``lax.cond`` below keeps the "x nCells" out of it.
        def nbr_mask(cells_mask: "jax.Array") -> "jax.Array":
            """Cells edge-adjacent to any cell in ``cells_mask``.

            Args:
                cells_mask: A bit per cell.

            Returns:
                The cells edge-adjacent to any cell in ``cells_mask``.
            """
            return operators.neighbor_any(m, cells_mask)

        def _fire(carry: "tuple[jax.Array, jax.Array]", i: int) -> tuple:
            island_left, remove = carry
            onehot = jnp.zeros(n_, dtype=bool).at[i].set(True)
            nbrs_i = nbr_mask(onehot)
            grounded_nbrs = nbrs_i & grounded_
            ell = onehot | (nbrs_i & dynamic_) | (nbr_mask(grounded_nbrs) & dynamic_)
            # every dynamic neighbor of L must be inside L
            isolated = ~(nbr_mask(ell) & dynamic_ & ~ell).any()
            fire = island_left[i] & isolated
            remove = remove | (fire & ell)
            island_left = island_left & ~(fire & ell)
            return (island_left, remove)

        # The same rule on the candidate's patch: `ell` and its neighbours lie within three hops
        # of `i`, so the four whole-mesh `neighbor_any` calls above read nothing beyond the 1 +
        # w + w^2 cells of `neighbor_rows`' first two hops and their rows. `ell` is the patch's
        # member list with a flag per entry (a cell may appear at several entries; it is in
        # `ell` when any of its flags is), the closure test compares each neighbour against that
        # list, and the carries change by a scatter-or and a scatter-and over the list, which
        # duplicates cannot reorder. The same sets, so the same booleans: gated bitwise against
        # `_fire` above, which stays the spelling for a traced mesh.
        def _fire_patch(carry: "tuple[jax.Array, jax.Array]", i: int) -> tuple:
            island_left, remove = carry
            n1 = operators.neighbor_rows(m, i)
            n2 = operators.neighbor_rows(m, cast("jax.Array", n1))
            g1 = operators.cell_neighbors(n1, grounded_, False)
            members = jnp.concatenate(
                [
                    jnp.reshape(i, (1,)).astype(cast("jax.Array", cast("jax.Array", n1)).dtype),
                    cast("jax.Array", n1),
                    cast("jax.Array", n2).ravel(),
                ]
            )
            flags = jnp.concatenate(
                [
                    jnp.ones(1, dtype=bool),
                    operators.cell_neighbors(n1, dynamic_, False),
                    (operators.cell_neighbors(n2, dynamic_, False) & g1[:, None]).ravel(),
                ]
            )
            around = operators.neighbor_rows(m, members)
            inside = ((cast("jax.Array", around)[..., None] == members) & flags).any(axis=-1)
            outside = flags[:, None] & operators.cell_neighbors(around, dynamic_, False) & ~inside
            fire = island_left[i] & ~outside.any()
            cleared = fire & flags
            remove = remove.at[members].max(cleared, mode="drop")
            island_left = island_left.at[members].min(~cleared, mode="drop")
            return (island_left, remove)

        fire_step = _fire_patch if operators.neighbor_rows(m, 0) is not None else _fire

        cand = jnp.nonzero(island, size=n_, fill_value=n_)[0]
        n_cand = jnp.sum(island)

        def body(c: tuple) -> tuple:
            k, island_left, remove = c
            i = cand[k]
            island_left, remove = jax.lax.cond(
                island_left[i], fire_step, lambda cc, _i: cc, (island_left, remove), i
            )
            return k + 1, island_left, remove

        return jax.lax.while_loop(
            lambda c: c[0] < n_cand, body, (0, island, jnp.zeros(n_, dtype=bool))
        )[2]

    return _phase2


def _stranded_cleanup(
    mesh: "Mesh",
    config: "Config",
    bed: "jax.Array",
    mask_adjacency: "MaskAdjacency | None",
    amplitude: "float",
    h1: "jax.Array",
    removed: "jax.Array",
) -> "jax.Array":
    """Phase 3: the stranded floating remnants removed, where an island was.

    Args:
        mesh: The MPAS mesh.
        config: The case's configuration.
        bed: The bed elevation per cell [m].
        mask_adjacency: The mesh's mask adjacency, or None.
        amplitude: The fraction of a removed cell's thickness taken.
        h1: The thickness after the islands' removal [m].
        removed: The cells removed as islands.

    Returns:
        The thickness after the cleanup [m].
    """
    grounded2, floating2, _ = front_masks(h1, bed, config, mask_adjacency)
    ice2 = h1 > 0.0
    reached = operators.flood_fill(mesh, grounded2, ice2)
    strays = floating2 & ~reached
    any_removed = operators.mesh_any(removed)
    h2 = jnp.where(any_removed & strays, (1.0 - amplitude) * h1, h1)
    return h2


def _tag_island_process(
    process: "Callable[..., ModelState]",
) -> "None":
    """Attach the island removal's schedule and booking.

    Args:
        process: The island removal.
    """
    cast("Any", process).applies_at_init = True  # in li_calve_ice, which MALI runs at init
    cast("Any", process).li_calve_ice_position = 1
    # an island's ice is booked into calvingThickness (mpas_li_calving.F:4330)
    cast("Any", process).books_as = "calving"


def calving_mask_process(
    calving_mask: "ArrayLike",
    bed_topography: "np.ndarray",
    mask_adjacency: "MaskAdjacency | None" = None,
) -> "Process":
    """MALI's calving mask: remove floating ice under the mask.

    MALI's ``config_apply_calving_mask`` (``mpas_li_calving.F:mask_calving``): a cell that is
    floating at the post-advection state and lies under the mask (``calvingMask >= 1``) calves
    entirely; grounded cells under the mask keep their ice. MALI recomputes the mask at the current
    state before applying, so flotation is evaluated at this step's thickness. Compose it after
    continuity, the post-advection extent guard. Piecewise in H (a projection): the gradient at
    calved cells is the one-sided zero, and probes crossing the flotation boundary belong to the
    mask-flip gate's semantics, not this process.

    Args:
        calving_mask: MALI's ``calvingMask`` per cell.
        bed_topography: The bed elevation per cell [m].
        mask_adjacency: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the
            toy path).

    Returns:
        The process.
    """
    mask = jnp.asarray(calving_mask) >= 1
    bed = jnp.asarray(bed_topography)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        floating = floating_cells(
            state.H,
            bed,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            sea_level=config.sea_level,
        )
        return state.with_(H=jnp.where(mask & floating, 0.0, state.H))

    cast("Any", process).applies_at_init = True  # in li_calve_ice, which MALI runs at init
    cast("Any", process).li_calve_ice_position = 0
    # mask calving is booked into calvingThickness (mpas_li_calving.F:1254)
    cast("Any", process).books_as = "calving"
    # the dynamic bit its cold-start re-mask reads: stage 1 alone without the adjacency, the toy
    # path `dynamic_bit` declares; `front_processes_from_config` hands it the case's
    return declares_dynamic_bit(process, bed, mask_adjacency)


def calving_mask_from_grid(grid_path: str) -> "np.ndarray":
    """The calving mask a case's grid holds at record 0.

    ``calvingMask`` at record 0, the data `config_apply_calving_mask` names, read beside its
    consumer (:func:`calving_mask_process`), as `extent.bed_topography_from_grid` is beside its own.
    MALI reads it from the input stream (`Registry.xml:1342`, an integer per cell) and calves where
    it is ``>= 1`` (`mpas_li_calving.F:4328`), so the raw integers are returned and the process
    applies that test. A grid without the field raises naming the option: composing without it would
    silently skip mask calving.

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        ``calvingMask`` per cell, as integers.

    Raises:
        NotImplementedError: If the grid has no ``calvingMask``.
    """
    import netCDF4
    import numpy as np

    with netCDF4.Dataset(grid_path) as ds:
        if "calvingMask" not in ds.variables:
            raise NotImplementedError(
                f"config_apply_calving_mask = .true.: {grid_path} carries no 'calvingMask'"
            )
        return np.asarray(ds["calvingMask"][:]).squeeze().astype(np.int64)


def restore_calving_front_process(
    initial_thickness: "np.ndarray | None", bed_topography: "np.ndarray", amplitude: float = 1.0
) -> "Process":
    """A post-advection process implementing MALI's advance-removal branch.

    ``amplitude`` scales how much of the out-of-extent ice each step removes; the default 1.0
    reproduces MALI (full removal). It may be a traced scalar, the perturbable calving-flux
    amplitude. Compose after continuity, like the other extent guards.

    Args:
        initial_thickness: The restore target, the initial thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        amplitude: The share of the out-of-extent ice each step removes (1.0 = MALI).

    Returns:
        The process.
    """
    initial_ice = jnp.asarray(initial_thickness) > 0.0
    bed = jnp.asarray(bed_topography)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        removal = (~initial_ice) & (bed < config.sea_level)
        new = state.with_(H=jnp.where(removal, (1.0 - amplitude) * state.H, state.H))
        if state.diagnostics is None or "calvingVelocity" not in state.diagnostics:
            return new
        # MALI sets calvingVelocity to the cell's surfaceSpeed (the last solve's top interface, m/s)
        # where the restore removes ice (`mpas_li_calving.F:640-649`)
        from jaxmali.core.constants import SECONDS_PER_YEAR

        top = cast("jax.Array", cast("tuple[Any, ...]", state.solver_seed)[0])[:, 0, :]
        speed = jnp.sqrt(top[:, 0] ** 2 + top[:, 1] ** 2) / SECONDS_PER_YEAR
        return new.with_diagnostics(
            calvingVelocity=jnp.where(removal & (state.H > 0.0), speed, 0.0), add=False
        )

    # Explicitly not an init process: restore lives in the integrator, not in
    # li_calve_ice (mpas_li_calving.F:414 vs :534) — declaring False is part
    # of the front-maintenance contract (see tests/unit/test_architecture.py).
    cast("Any", process).applies_at_init = False
    cast("Any", process).li_calve_ice_position = None  # integrator-side, not in li_calve_ice
    # the removed advance is booked into calvingThickness (`mpas_li_calving.F:646`)
    cast("Any", process).books_as = "calving"
    return process


def li_calve_ice_sequence(*processes: "Process") -> tuple:
    """The sequence-position contract for the li_calve_ice family.

    MALI runs mask_calving -> remove_small_islands -> li_remove_icebergs, recalculating masks
    between (``mpas_li_calving.F:254-266``), and the order matters (a mask that calves a connector
    cell creates the iceberg the removal ops must then see; the unit test shows a misordering
    changes H). Callers hand family members in any order and get MALI's; a process without a
    position (restore is integrator-side and declares None) is refused rather than appended.

    Args:
        *processes: The family's processes, in any order.

    Returns:
        The processes in MALI's order.

    Raises:
        ValueError: If a process has no position, or two share one.
    """
    keyed = []
    for proc in processes:
        pos = getattr(proc, "li_calve_ice_position", None)
        if pos is None:
            raise ValueError(
                f"{getattr(proc, '__qualname__', proc)} has no li_calve_ice position — "
                "only the mask/islands/icebergs family belongs in this sequence"
            )
        keyed.append((pos, proc))
    if len({k for k, _ in keyed}) != len(keyed):
        raise ValueError("duplicate li_calve_ice positions")
    return tuple(proc for _, proc in sorted(keyed, key=lambda t: t[0]))


def front_processes_from_config(
    config: "Config",
    *,
    bed_topography: "np.ndarray",
    calving_mask: "ArrayLike | None" = None,
    initial_thickness: "np.ndarray | None" = None,
    mask_adjacency: "MaskAdjacency | None" = None,
    front_geometry: "FrontGeometry | None" = None,
    crevasse_grid: "CrevasseGrid | None" = None,
) -> tuple:
    """Front maintenance's own config resolver.

    The parameterization tuple the calving-family flags compose (``config_calving`` /
    ``config_apply_calving_mask`` / ``config_remove_small_islands`` / ``config_remove_icebergs`` /
    ``config_restore_calving_front``). Ordering is not decided here (the composer's
    `li_calve_ice_sequence` owns it); membership is. Every option this resolver cannot serve raises
    naming the option: a value with no build (the vM law), a forbidden combination (prevent_retreat
    creates mass), or a served flag whose data is missing.

    Args:
        config: The case's configuration.
        bed_topography: The bed elevation per cell [m].
        calving_mask: MALI's ``calvingMask`` per cell, or None.
        initial_thickness: The restore target, the initial thickness per cell [m], or None.
        mask_adjacency: The mesh's mask adjacency, or None.
        front_geometry: The front loops' connectivity, or None.
        crevasse_grid: What crevasse-depth calving reads, or None.

    Returns:
        The front processes the case's flags compose.

    Raises:
        NotImplementedError: If an option has no build, a combination is forbidden, or a served
            flag's data is missing.
    """
    procs: "list[Process]" = []
    if config.calving == "none":
        pass
    elif config.calving == "crevasse_depth":
        # MALI 175ca1c47's law, first in li_calve_ice; its data refused by name when absent
        _append_crevasse_calving(
            bed_topography, crevasse_grid, front_geometry, mask_adjacency, procs
        )
    elif config.calving == "von_Mises_stress":
        raise NotImplementedError(
            "config_calving = 'von_Mises_stress': the vM calving law is not "
            "built — the reader admits the value because solve-only "
            "fixtures set it; a COMPOSED run cannot serve it yet"
        )
    else:
        raise NotImplementedError(f"config_calving = {config.calving!r} is not served")
    if config.apply_calving_mask:
        if calving_mask is None:
            raise NotImplementedError(
                "config_apply_calving_mask = .true.: supply calving_mask — "
                "composing without it would silently skip mask calving"
            )
        procs.append(
            calving_mask_process(calving_mask, bed_topography, mask_adjacency=mask_adjacency)
        )
    _append_removals(bed_topography, config, initial_thickness, mask_adjacency, procs)
    return tuple(procs)


def _append_crevasse_calving(
    bed_topography: "np.ndarray",
    crevasse_grid: "CrevasseGrid | None",
    front_geometry: "FrontGeometry | None",
    mask_adjacency: "MaskAdjacency | None",
    procs: "list[Process]",
) -> "None":
    """Append the crevasse calving process, refused without its inputs.

    Args:
        bed_topography: The bed elevation per cell [m].
        crevasse_grid: What crevasse-depth calving reads, or None.
        front_geometry: The front loops' connectivity, or None.
        mask_adjacency: The mesh's mask adjacency, or None.
        procs: The front processes so far, appended to.

    Raises:
        NotImplementedError: If the front geometry, the mask adjacency or the crevasse grid is
            missing.
    """
    missing = [
        what
        for what, v in (
            ("the front geometry", front_geometry),
            ("the mask adjacency", mask_adjacency),
            ("the crevasse grid (crevasse_grid_from_grid)", crevasse_grid),
        )
        if v is None
    ]
    if missing:
        raise NotImplementedError(
            f"config_calving = 'crevasse_depth' composed without {', '.join(missing)}"
        )
    procs.append(
        crevasse_depth_calving_process(
            cast("FrontGeometry", front_geometry),
            cast("MaskAdjacency", mask_adjacency),
            cast("CrevasseGrid", crevasse_grid),
            bed_topography=bed_topography,
        )
    )


def _append_removals(
    bed_topography: "np.ndarray",
    config: "Config",
    initial_thickness: "np.ndarray | None",
    mask_adjacency: "MaskAdjacency | None",
    procs: "list[Process]",
) -> "None":
    """Append the island and iceberg removals, refused without grid adjacency.

    Args:
        bed_topography: The bed elevation per cell [m].
        config: The case's configuration.
        initial_thickness: The restore target, the initial thickness per cell [m], or None.
        mask_adjacency: The mesh's mask adjacency, or None.
        procs: The front processes so far, appended to.

    Raises:
        NotImplementedError: If a removal is asked without the mask adjacency, the restore without
            its target, or the restore's retreat prevention.
    """
    if config.remove_small_islands or config.remove_icebergs:
        # Refusal by option name. Both removals select on `mali_masks`' dynamic bit, whose second
        # stage, the floating-margin demotion, needs grid adjacency the `Mesh` pytree does not
        # carry. Without it the bit is a strict superset and the init-time removal misses cells MALI
        # removes, a silent near-miss in every later thickness comparison.
        if mask_adjacency is None:
            raise NotImplementedError(
                "config_remove_small_islands / config_remove_icebergs: supply "
                "mask_adjacency (extent.load_mask_adjacency(<grid>.nc)) — the "
                "dynamic bit's demotion stage needs grid adjacency, and "
                "composing without it would silently run a SUPERSET dynamic "
                "set and under-remove at init"
            )
    if config.remove_small_islands:
        procs.append(remove_small_islands_process(bed_topography, mask_adjacency=mask_adjacency))
    if config.remove_icebergs:
        procs.append(remove_icebergs_process(bed_topography, mask_adjacency=mask_adjacency))
    if config.restore_calving_front:
        if config.restore_prevent_retreat:
            raise NotImplementedError(
                "config_restore_calving_front_prevent_retreat = .true. creates "
                "mass (retreat restoration) — unimplemented, never approximated"
            )
        if initial_thickness is None:
            raise NotImplementedError(
                "config_restore_calving_front = .true.: supply "
                "initial_thickness (the restore target) — composing without it "
                "would silently let the front advance"
            )
        procs.append(restore_calving_front_process(initial_thickness, bed_topography))


#: ``ablationSmallThk`` (``mpas_li_calving.F:2627``), metres
ABLATION_SMALL_THK = 1.0e-8


#: ``faceMeltingCFLdt``'s Registry default [s] (``Registry.xml:1677``): its value at a start, since
#: neither the input nor the restart stream carries it
FACE_MELT_CFL_DT_DEFAULT_S = 1.0e16


def _scale_edge_length(cos_a: jax.Array, sin_a: jax.Array, u: jax.Array, v: jax.Array) -> jax.Array:
    """MALI's edge-length scale of the velocity's direction.

    ``scale_edge_length`` (``:3292-3304``): ``|u/mag cos + v/mag sin|``, ``mag = sqrt(u² + v²)``
    with 1 for 0, each product held.

    Args:
        cos_a: Each edge's ``angleEdge`` cosine.
        sin_a: Each edge's ``angleEdge`` sine.
        u: The velocity's x component.
        v: The velocity's y component.

    Returns:
        The edge-length scale.
    """
    mag = jnp.sqrt(held_materialised(u * u) + held_materialised(v * v))
    mag = jnp.where(mag == 0.0, 1.0, mag)
    return jnp.abs(held_materialised((u / mag) * cos_a) + held_materialised((v / mag) * sin_a))


def _slot_sum(values: jax.Array, take: jax.Array) -> jax.Array:
    """Fortran's ``s = s + x`` over a cell's slots in order, from zero, where ``take``.

    Args:
        values: The values per cell and slot.
        take: Which slots the sum takes.

    Returns:
        The sum per cell.
    """
    s = jnp.zeros(values.shape[0], values.dtype)
    for k in range(values.shape[1]):
        s = s + jnp.where(take[:, k], values[:, k], 0.0)
    return s


def front_ablation(
    geom: FrontGeometry,
    thickness: jax.Array,
    bed: jax.Array,
    cell_mask: jax.Array,
    edge_mask: jax.Array,
    u_top: jax.Array,
    v_top: jax.Array,
    ablation_velocity: jax.Array,
    dt: "jax.Array",
    *,
    sea_level: float,
    apply_to_grounded: bool,
    apply_to_floating: bool,
    apply_to_grounding_line: bool,
    distribute_unablated: bool,
) -> "tuple[jax.Array, jax.Array]":
    """MALI's front ablation velocity at the marine front, made a thickness change.

    MALI 175ca1c47's ``li_apply_front_ablation_velocity`` (``mpas_li_calving.F:2552-3287``): an
    ablation velocity at the marine front made a thickness to remove, and its CFL bound. Returns
    ``(ablationThickness [m], maxDt [s])``; ``dt`` in seconds, the velocities in m/s
    (``u_top``/``v_top``: ``uReconstructX/Y`` at the top level), the masks MALI's integers.

    MALI's steps in its order: the front mask (``frontAblationMask``, 1 dynamic, 2 its non-dynamic
    floating neighbours, 3 the stranded ones beyond, on the open ocean); the CFL bound
    ``min 0.5 dc / (max(v1, v2) + 1e-18)`` over edges touching it; the non-dynamic cells' height,
    velocity and rate from their dynamic floating neighbours, or from two cells back where a
    grounded neighbour is; the stranded cells' from their non-dynamic neighbours; the required
    volume on each ocean edge, removed up to the cell's volume, the rest passed to the dynamic
    edges; the dynamic cells' removal; the leftover's even distribution among dynamic neighbours;
    the round-off clean-ups. Every sum runs in MALI's slot order and every product is held.

    The two sequential loops are MALI's own order, reached by fixed point: the stranded cells'
    averages (``:2923-2951``) read the cells before them in index order already updated, and the
    leftover's distribution (``:3122-3148``) passes a cell's volume on when its index comes. Each is
    iterated until the values are bitwise stable, which is the sequential result exactly. They are
    ``while_loop``s, so the forward and its tangent run and reverse mode does not (the configuration
    that selects this has its FO derivative refused).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        thickness: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        edge_mask: MALI's edge mask words.
        u_top: MALI's ``uReconstructX`` at the top level [m s^-1].
        v_top: MALI's ``uReconstructY`` at the top level [m s^-1].
        ablation_velocity: The ablation velocity per cell [m s^-1].
        dt: The step [s].
        sea_level: The sea level [m].
        apply_to_grounded: Whether the ablation applies at grounded faces.
        apply_to_floating: Whether it applies at floating faces.
        apply_to_grounding_line: Whether it applies at the grounding line.
        distribute_unablated: Whether the volume left unablated passes to the dynamic edges.

    Returns:
        ``ablationThickness`` [m] and ``maxDt`` [s].
    """
    h = jnp.asarray(thickness, jnp.float64)
    ablation_inputs = _ablation_inputs(bed, cell_mask, edge_mask, geom, h)
    ablation_neighbours = _ablation_neighbours(
        ablation_inputs.b,
        ablation_inputs.dyn,
        ablation_inputs.flo,
        geom,
        ablation_inputs.gl,
        ablation_inputs.grounded,
        h,
        ablation_inputs.ice,
        ablation_inputs.margin,
        ablation_inputs.nb,
        sea_level,
    )

    # ---- step 0: the front mask ------------------------------------------------------------
    av, fam, masked, max_dt = _ablation_velocity(
        ablation_velocity,
        apply_to_floating,
        apply_to_grounded,
        apply_to_grounding_line,
        ablation_inputs.bit,
        ablation_inputs.cm,
        ablation_inputs.dyn,
        ablation_inputs.flo,
        geom,
        ablation_inputs.grounded,
        ablation_neighbours.marine,
        ablation_inputs.n,
        ablation_neighbours.n_dyn,
        ablation_neighbours.n_flo,
        ablation_neighbours.n_gl,
        ablation_neighbours.n_h,
        ablation_neighbours.n_margin,
        ablation_neighbours.n_marine,
        ablation_neighbours.n_oo,
        ablation_inputs.nb,
        ablation_inputs.pad,
        ablation_inputs.valid,
    )

    # ---- step 1: the non-dynamic cells' height, velocities and rate --------------------------
    thk, uu, vv, av, nondyn, vol = _front_fields(
        av, fam, h, masked, ablation_inputs, ablation_neighbours, u_top, v_top
    )

    # ---- b: the non-dynamic cells' ocean edges, and their removal ----------------------------
    abl, unabl_d, vol = _front_removed(
        av, dt, geom, masked, nondyn, ablation_inputs, ablation_neighbours, thk, uu, vol, vv
    )
    abl = jnp.where(jnp.abs(abl - h) < ABLATION_SMALL_THK, h, abl)

    if distribute_unablated:
        # ---- 3a: the leftover's cascade in index order (`:3122-3148`) --------------------------
        final = _distribute_leftover(
            ablation_inputs.area,
            ablation_inputs.coc,
            ablation_inputs.dyn,
            geom,
            ablation_neighbours.marine,
            ablation_inputs.n,
            ablation_inputs.nb,
            ablation_inputs.pad,
            unabl_d,
            ablation_inputs.valid,
            vol,
        )
        # ---- 3b: its removal ------------------------------------------------------------------
        abl = _take_distributed(
            abl,
            ablation_inputs.area,
            ablation_inputs.area_d,
            ablation_inputs.dyn,
            final,
            h,
            ablation_neighbours.marine,
            vol,
        )

    abl = _remove_stranded_floating(
        abl,
        apply_to_floating,
        ablation_inputs.dyn,
        ablation_inputs.flo,
        h,
        ablation_neighbours.n_dyn,
        ablation_inputs.valid,
    )
    return abl, max_dt


def _front_fields(
    av: "jax.Array",
    fam: "jax.Array",
    h: "jax.Array",
    masked: "jax.Array",
    ablation_inputs: "types.SimpleNamespace",
    ablation_neighbours: "types.SimpleNamespace",
    u_top: "jax.Array",
    v_top: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]":
    """The front cells' height, velocities and rate, the stranded cells' filled in.

    The non-dynamic cells' fields from their neighbours (step 1), then those of the cells
    two back from the front, in MALI's slot order.

    Args:
        av: The ablation velocity per cell [m/s].
        fam: The front ablation mask per cell.
        h: The ice thickness [m].
        masked: The cells the ablation velocity is masked to.
        ablation_inputs: The ablation's inputs.
        ablation_neighbours: The ablation's neighbour fields.
        u_top: The top-surface x velocity per cell [m/s].
        v_top: The top-surface y velocity per cell [m/s].

    Returns:
        The height, the two velocities, the ablation velocity, the non-dynamic cells and
        the volume.
    """
    cnt1, fields, n_grounded_nb, nondyn, sums1, vol = _ablation_field_sums(
        ablation_inputs.area,
        av,
        ablation_inputs.dyn,
        h,
        masked,
        ablation_neighbours.n_dyn,
        ablation_neighbours.n_flo,
        ablation_neighbours.n_gl,
        ablation_neighbours.n_grounded,
        ablation_inputs.nb,
        u_top,
        v_top,
        ablation_inputs.valid,
    )
    # two cells back: the ice neighbours in slot order, then each one's dynamic neighbours not
    # already listed (MALI's `any(oneCellBackList == kCell)` / `any(twoCellsBackList == kCell)`)
    cand_ok, first_candidates = _two_back_candidates(ablation_inputs, ablation_neighbours)
    fields = _fill_stranded_cells(
        cand_ok,
        cnt1,
        ablation_inputs.coc,
        fam,
        fields,
        first_candidates.head,
        ablation_inputs.n,
        ablation_neighbours.n_dyn,
        ablation_neighbours.n_flo,
        n_grounded_nb,
        ablation_inputs.nb,
        nondyn,
        first_candidates.p_n,
        ablation_inputs.pad,
        first_candidates.srt,
        sums1,
        first_candidates.two_id,
        ablation_inputs.valid,
    )
    thk, uu, vv, av = fields
    return thk, uu, vv, av, nondyn, vol


def _two_back_candidates(
    ablation_inputs: "types.SimpleNamespace",
    ablation_neighbours: "types.SimpleNamespace",
) -> "tuple[list[jax.Array], types.SimpleNamespace]":
    """The cells two back from the front: each ice neighbour's dynamic neighbours not yet listed.

    The ice neighbours in slot order, then each one's dynamic neighbours not already listed
    (MALI's `any(oneCellBackList == kCell)` / `any(twoCellsBackList == kCell)`).

    Args:
        ablation_inputs: The ablation's inputs.
        ablation_neighbours: The ablation's neighbour fields.

    Returns:
        Each candidate's validity, and the first candidates in MALI's order.
    """
    oneback = ablation_inputs.valid & ablation_neighbours.n_ice
    m = ablation_inputs.coc.shape[1]
    cand, cand_ok = cast("list[jax.Array]", []), cast("list[jax.Array]", [])
    for j in range(m):
        cj = jnp.where(oneback[:, j], ablation_inputs.coc[:, j], ablation_inputs.n)
        for k in range(m):
            _add_two_back_candidates(
                cand,
                cand_ok,
                cj,
                ablation_inputs.coc,
                ablation_inputs.dyn,
                j,
                k,
                m,
                ablation_inputs.n,
                oneback,
                ablation_inputs.pad,
                ablation_inputs.valid,
            )
    first_candidates = _first_candidates(cand, cand_ok, ablation_inputs.n)
    return cand_ok, first_candidates


def _front_removed(
    av: "jax.Array",
    dt: "jax.Array",
    geom: "FrontGeometry",
    masked: "jax.Array",
    nondyn: "jax.Array",
    ablation_inputs: "types.SimpleNamespace",
    ablation_neighbours: "types.SimpleNamespace",
    thk: "jax.Array",
    uu: "jax.Array",
    vol: "jax.Array",
    vv: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The front's removal: the non-dynamic cells' ocean edges, then the dynamic cells'.

    Args:
        av: The ablation velocity per cell [m/s].
        dt: The step's length [s].
        geom: The mesh's connectivity as MALI's front loops read it.
        masked: The cells the ablation velocity is masked to.
        nondyn: The non-dynamic front cells.
        ablation_inputs: The ablation's inputs.
        ablation_neighbours: The ablation's neighbour fields.
        thk: The front cells' height [m].
        uu: The front cells' x velocity [m/s].
        vol: The ablated volume so far per cell [m^3].
        vv: The front cells' y velocity [m/s].

    Returns:
        The ablated thickness, the dynamic cells' unablated volume and the volume.
    """
    abl, dv, dv_s, em_s, required, scale, unabl_nd, vol = _required_ablation(
        ablation_inputs.area_d,
        av,
        ablation_inputs.bit,
        dt,
        ablation_inputs.em,
        ablation_inputs.eoc,
        geom,
        ablation_neighbours.marine,
        ablation_neighbours.n_ice,
        ablation_neighbours.n_marine,
        nondyn,
        ablation_inputs.pad,
        thk,
        uu,
        ablation_inputs.valid,
        vol,
        vv,
    )

    # ---- 2a1: a grounded dynamic margin's height from the row behind -------------------------
    thk = _margin_thickness_from_behind(
        ablation_inputs.grounded,
        ablation_inputs.margin,
        masked,
        ablation_neighbours.n_dyn,
        ablation_neighbours.n_grounded,
        ablation_neighbours.n_margin,
        ablation_inputs.nb,
        thk,
        ablation_inputs.valid,
    )

    # ---- 2a / 2b: the dynamic edges' required volume -----------------------------------------
    req_dyn_edge = _dynamic_edge_requirement(
        av,
        ablation_inputs.bit,
        dv,
        dv_s,
        ablation_inputs.dyn,
        em_s,
        ablation_inputs.eoc,
        ablation_inputs.margin,
        masked,
        ablation_neighbours.n_ice,
        ablation_neighbours.n_marine,
        required,
        scale,
        thk,
        unabl_nd,
        ablation_inputs.valid,
    )

    # ---- 2c: the dynamic cells' removal ------------------------------------------------------
    abl, unabl_d, vol = _ablate_dynamic_cells(
        abl,
        ablation_inputs.area_d,
        ablation_inputs.dyn,
        ablation_inputs.eoc,
        ablation_neighbours.marine,
        req_dyn_edge,
        ablation_inputs.valid,
        vol,
    )
    return abl, unabl_d, vol


def _ablation_inputs(
    bed: "jax.Array",
    cell_mask: "jax.Array",
    edge_mask: "jax.Array",
    geom: "FrontGeometry",
    h: "jax.Array",
) -> "types.SimpleNamespace":
    """The ablation's inputs as arrays: the masks, the geometry and the cell metrics.

    Args:
        bed: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        edge_mask: MALI's edge mask words.
        geom: The mesh's connectivity as MALI's front loops read it.
        h: The ice thickness [m].

    Returns:
        A namespace: ``area``, the cell areas [m^2]; ``area_d``, the cell areas, a divisor kept from
        the reciprocal multiply; ``b``, the bed elevation [m]; ``bit``, whether a mask has a bit
        set; ``cm``, the cell mask; ``coc``, the cells' neighbours; ``dyn``, the dynamic cells;
        ``em``, the edge mask; ``eoc``, the cells' edges; ``flo``, the floating cells; ``gl``, the
        grounding-line cells; ``grounded``, the grounded ice cells; ``ice``, the ice cells;
        ``margin``, the margin cells; ``n``, the cell count; ``nb``, a field at each cell's
        neighbours, the pad value where none; ``pad``, a field with one pad value appended;
        ``valid``, the cells' real neighbour slots.
    """
    b = jnp.asarray(bed, jnp.float64)
    cm = jnp.asarray(cell_mask)
    em = jnp.asarray(edge_mask)
    n = h.shape[0]
    coc = jnp.asarray(geom.cells_on_cell)
    eoc = jnp.asarray(geom.edges_on_cell)
    valid = jnp.asarray(geom.valid)
    area = jnp.asarray(geom.area_cell)
    # a divisor XLA would otherwise fold into a reciprocal multiply
    area_d = jax.lax.optimization_barrier(area)

    def pad(x: "jax.Array", fill: int = 0) -> "jax.Array":
        return jnp.concatenate([x, jnp.full((1,), fill, x.dtype)])

    def nb(x: "jax.Array", fill: int = 0) -> "jax.Array":
        return pad(x, fill)[coc]

    def bit(m: "jax.Array", v: int) -> "jax.Array":
        return (m & v) != 0

    ice, flo, dyn = bit(cm, ICE_BIT), bit(cm, FLOATING_BIT), bit(cm, DYNAMIC_BIT)
    grounded = ice & ~flo
    margin, gl = bit(cm, MARGIN_BIT), bit(cm, GL_BIT)
    return types.SimpleNamespace(
        area=area,
        area_d=area_d,
        b=b,
        bit=bit,
        cm=cm,
        coc=coc,
        dyn=dyn,
        em=em,
        eoc=eoc,
        flo=flo,
        gl=gl,
        grounded=grounded,
        ice=ice,
        margin=margin,
        n=n,
        nb=nb,
        pad=pad,
        valid=valid,
    )


def _ablation_neighbours(
    b: "jax.Array",
    dyn: "jax.Array",
    flo: "jax.Array",
    geom: "FrontGeometry",
    gl: "jax.Array",
    grounded: "jax.Array",
    h: "jax.Array",
    ice: "jax.Array",
    margin: "jax.Array",
    nb: "Callable[..., jax.Array]",
    sea_level: "float",
) -> "types.SimpleNamespace":
    """The cells' marine and open-ocean flags and their neighbours' masks.

    Args:
        b: The bed elevation [m].
        dyn: The dynamic cells.
        flo: The floating cells.
        geom: The mesh's connectivity as MALI's front loops read it.
        gl: The grounding-line cells.
        grounded: The grounded ice cells.
        h: The ice thickness [m].
        ice: The ice cells.
        margin: The margin cells.
        nb: A field at each cell's neighbours, the pad value where none.
        sea_level: The sea level [m].

    Returns:
        A namespace: ``marine``, the cells with the bed below sea level; ``n_dyn``, each neighbour's
        dynamic flag; ``n_flo``, each neighbour's floating flag; ``n_gl``, each neighbour's
        grounding-line flag; ``n_grounded``, each neighbour's grounded flag; ``n_h``, each
        neighbour's thickness; ``n_ice``, each neighbour's ice flag; ``n_margin``, each neighbour's
        margin flag; ``n_marine``, each neighbour's marine flag; ``n_oo``, each neighbour's
        open-ocean flag.
    """
    marine = b < sea_level
    oo = open_ocean(geom, b, dyn, sea_level)
    n_ice, n_flo, n_dyn = nb(ice, False), nb(flo, False), nb(dyn, False)
    n_margin, n_gl, n_grounded = nb(margin, False), nb(gl, False), nb(grounded, False)
    n_oo, n_h, n_marine = nb(oo, False), nb(h), nb(marine, False)
    return types.SimpleNamespace(
        marine=marine,
        n_dyn=n_dyn,
        n_flo=n_flo,
        n_gl=n_gl,
        n_grounded=n_grounded,
        n_h=n_h,
        n_ice=n_ice,
        n_margin=n_margin,
        n_marine=n_marine,
        n_oo=n_oo,
    )


def _ablation_velocity(
    ablation_velocity: "jax.Array",
    apply_to_floating: "bool",
    apply_to_grounded: "bool",
    apply_to_grounding_line: "bool",
    bit: "Callable[..., jax.Array]",
    cm: "jax.Array",
    dyn: "jax.Array",
    flo: "jax.Array",
    geom: "FrontGeometry",
    grounded: "jax.Array",
    marine: "jax.Array",
    n: "int",
    n_dyn: "jax.Array",
    n_flo: "jax.Array",
    n_gl: "jax.Array",
    n_h: "jax.Array",
    n_margin: "jax.Array",
    n_marine: "jax.Array",
    n_oo: "jax.Array",
    nb: "Callable[..., jax.Array]",
    pad: "Callable[..., jax.Array]",
    valid: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array, jax.Array]":
    """The ablation velocity on the cells it applies to, their family, and the step bound.

    Args:
        ablation_velocity: The ablation velocity per cell [m s^-1].
        apply_to_floating: Whether it applies at floating faces.
        apply_to_grounded: Whether the ablation applies at grounded faces.
        apply_to_grounding_line: Whether it applies at the grounding line.
        bit: Whether a mask has a bit set.
        cm: The cell mask.
        dyn: The dynamic cells.
        flo: The floating cells.
        geom: The mesh's connectivity as MALI's front loops read it.
        grounded: The grounded ice cells.
        marine: The cells with the bed below sea level.
        n: The cell count.
        n_dyn: Each neighbour's dynamic flag.
        n_flo: Each neighbour's floating flag.
        n_gl: Each neighbour's grounding-line flag.
        n_h: Each neighbour's thickness.
        n_margin: Each neighbour's margin flag.
        n_marine: Each neighbour's marine flag.
        n_oo: Each neighbour's open-ocean flag.
        nb: A field at each cell's neighbours, the pad value where none.
        pad: A field with one pad value appended.
        valid: The cells' real neighbour slots.

    Returns:
        ``av``, the ablation velocity [m s^-1]; ``fam``, the front family: 1 at the front, 2 and 3
        the floating non-dynamic cells behind it; ``masked``, the cells of the front family;
        ``max_dt``, the largest step the ablation allows [s].
    """
    fam = jnp.zeros(n, jnp.int32)
    if apply_to_grounded or apply_to_grounding_line:
        empty = ((n_h == 0.0) & n_marine & n_oo) | (n_flo & n_oo & n_margin & ~n_dyn)
        fam = jnp.where(grounded & marine & dyn & jnp.any(valid & empty, axis=1), 1, fam)
    if apply_to_grounding_line:
        fam = jnp.where(flo & dyn & jnp.any(valid & n_gl, axis=1), 1, fam)
    if apply_to_floating:
        fam = jnp.where(flo & bit(cm, DYN_MARGIN_BIT) & jnp.any(valid & n_oo, axis=1), 1, fam)
    fam = jnp.where(flo & ~dyn & jnp.any(valid & (nb(fam) == 1), axis=1), 2, fam)
    fam = jnp.where((fam == 0) & flo & ~dyn & jnp.any(valid & (nb(fam) == 2), axis=1), 3, fam)
    masked = fam > 0

    av = jnp.asarray(ablation_velocity, jnp.float64)
    coe = jnp.asarray(geom.cells_on_edge)
    fam_p, av_p = pad(fam), pad(av)
    touch = (fam_p[coe[:, 0]] > 0) | (fam_p[coe[:, 1]] > 0)
    bound = (0.5 * jnp.asarray(geom.dc_edge)) / (
        jnp.maximum(av_p[coe[:, 0]], av_p[coe[:, 1]]) + 1.0e-18
    )
    max_dt = jnp.min(jnp.where(touch, bound, 1.0e16), initial=1.0e16)
    return av, fam, masked, max_dt


def _ablation_field_sums(
    area: "jax.Array",
    av: "jax.Array",
    dyn: "jax.Array",
    h: "jax.Array",
    masked: "jax.Array",
    n_dyn: "jax.Array",
    n_flo: "jax.Array",
    n_gl: "jax.Array",
    n_grounded: "jax.Array",
    nb: "Callable[..., jax.Array]",
    u_top: "jax.Array",
    v_top: "jax.Array",
    valid: "jax.Array",
) -> "tuple[jax.Array, tuple[jax.Array, ...], jax.Array, jax.Array, list[jax.Array], jax.Array]":
    """The cells' volume, the fields to extrapolate, and the first pass's neighbour sums.

    Args:
        area: The cell areas [m^2].
        av: The ablation velocity [m s^-1].
        dyn: The dynamic cells.
        h: The ice thickness [m].
        masked: The cells of the front family.
        n_dyn: Each neighbour's dynamic flag.
        n_flo: Each neighbour's floating flag.
        n_gl: Each neighbour's grounding-line flag.
        n_grounded: Each neighbour's grounded flag.
        nb: A field at each cell's neighbours, the pad value where none.
        u_top: MALI's ``uReconstructX`` at the top level [m s^-1].
        v_top: MALI's ``uReconstructY`` at the top level [m s^-1].
        valid: The cells' real neighbour slots.

    Returns:
        ``cnt1``, the first pass's neighbour count per cell; ``fields``, the thickness, velocity
        components and ablation velocity, extrapolated; ``n_grounded_nb``, the count of grounded
        neighbours outside the first pass; ``nondyn``, the front family's non-dynamic cells;
        ``sums1``, the first pass's neighbour sums of each field; ``vol``, the ice volume left per
        cell [m^3].
    """
    vol = area * h
    thk, uu, vv = h, jnp.asarray(u_top, jnp.float64), jnp.asarray(v_top, jnp.float64)
    fields: tuple[jax.Array, ...] = (thk, uu, vv, av)
    nondyn = masked & ~dyn
    one = valid & n_dyn & n_flo
    n_grounded_nb = jnp.sum(valid & ~one & (n_gl | n_grounded), axis=1)
    sums1 = [_slot_sum(nb(f), one) for f in fields]
    cnt1 = jnp.sum(one, axis=1)
    return cnt1, fields, n_grounded_nb, nondyn, sums1, vol


def _add_two_back_candidates(
    cand: "list[jax.Array]",
    cand_ok: "list[jax.Array]",
    cj: "jax.Array",
    coc: "jax.Array",
    dyn: "jax.Array",
    j: "int",
    k: "int",
    m: "int",
    n: "int",
    oneback: "jax.Array",
    pad: "Callable[..., jax.Array]",
    valid: "jax.Array",
) -> "None":
    """Append the candidates two cells back along neighbour ``k``.

    Args:
        cand: The two-back candidate cells, one array per neighbour pair.
        cand_ok: Whether each candidate qualifies.
        cj: The neighbours one back along neighbour ``j``, the pad cell where none.
        coc: The cells' neighbours.
        dyn: The dynamic cells.
        j: The neighbour slot one back.
        k: The neighbour slot two back.
        m: The neighbour slots of a cell.
        n: The cell count.
        oneback: The cells' neighbours with ice.
        pad: A field with one pad value appended.
        valid: The cells' real neighbour slots.
    """
    kc = pad(coc[:, k], n)[cj]
    ok = oneback[:, j] & pad(valid[:, k], False)[cj] & pad(dyn, False)[kc]
    for jj in range(m):
        ok = ok & ~(oneback[:, jj] & (coc[:, jj] == kc))
    cand.append(kc)
    cand_ok.append(ok)


def _first_candidates(
    cand: "list[jax.Array]",
    cand_ok: "list[jax.Array]",
    n: "int",
) -> "types.SimpleNamespace":
    """The first occurrence of each candidate id, in candidate order.

    Args:
        cand: The two-back candidate cells, one array per neighbour pair.
        cand_ok: Whether each candidate qualifies.
        n: The cell count.

    Returns:
        A namespace: ``head``, the first occurrence of each candidate id; ``p_n``, the candidate
        count per cell; ``srt``, the candidates' order by id, stable; ``two_id``, the candidates'
        cell ids.
    """
    two_id = jnp.stack(cand, axis=1)
    p_n = two_id.shape[1]
    # the first occurrence of each id in candidate order: a stable sort by id, the head of each run
    key = jnp.where(jnp.stack(cand_ok, axis=1), two_id, n + 1 + jnp.arange(p_n)[None, :])
    srt = jnp.argsort(key, axis=1, stable=True)
    ks = jnp.take_along_axis(key, srt, axis=1)
    head = jnp.concatenate([jnp.ones((n, 1), bool), ks[:, 1:] != ks[:, :-1]], axis=1)
    return types.SimpleNamespace(head=head, p_n=p_n, srt=srt, two_id=two_id)


def _fill_stranded_cells(
    cand_ok: "list[jax.Array]",
    cnt1: "jax.Array",
    coc: "jax.Array",
    fam: "jax.Array",
    fields: "tuple[jax.Array, ...]",
    head: "jax.Array",
    n: "int",
    n_dyn: "jax.Array",
    n_flo: "jax.Array",
    n_grounded_nb: "jax.Array",
    nb: "Callable[..., jax.Array]",
    nondyn: "jax.Array",
    p_n: "int",
    pad: "Callable[..., jax.Array]",
    srt: "jax.Array",
    sums1: "list[jax.Array]",
    two_id: "jax.Array",
    valid: "jax.Array",
) -> "tuple[jax.Array, ...]":
    """The fields on the stranded cells, Gauss-Seidel in index order.

    Args:
        cand_ok: Whether each candidate qualifies.
        cnt1: The first pass's neighbour count per cell.
        coc: The cells' neighbours.
        fam: The front family: 1 at the front, 2 and 3 the floating non-dynamic cells behind it.
        fields: The thickness, velocity components and ablation velocity, extrapolated.
        head: The first occurrence of each candidate id.
        n: The cell count.
        n_dyn: Each neighbour's dynamic flag.
        n_flo: Each neighbour's floating flag.
        n_grounded_nb: The count of grounded neighbours outside the first pass.
        nb: A field at each cell's neighbours, the pad value where none.
        nondyn: The front family's non-dynamic cells.
        p_n: The candidate count per cell.
        pad: A field with one pad value appended.
        srt: The candidates' order by id, stable.
        sums1: The first pass's neighbour sums of each field.
        two_id: The candidates' cell ids.
        valid: The cells' real neighbour slots.

    Returns:
        The thickness, velocity components and ablation velocity, extrapolated.
    """
    first = jnp.zeros((n, p_n), bool).at[jnp.arange(n)[:, None], srt].set(head)
    two_ok = jnp.stack(cand_ok, axis=1) & first
    sums2 = [_slot_sum(pad(f)[two_id], two_ok) for f in fields]
    cnt2 = jnp.sum(two_ok, axis=1)
    use2 = n_grounded_nb > 0
    cnt = jnp.where(use2, cnt2, cnt1)
    upd = nondyn & (cnt > 0)
    denom = jnp.where(upd, cnt, 1).astype(jnp.float64)
    fields = tuple(
        jnp.where(upd, jnp.where(use2, s2, s1) / denom, f)
        for f, s1, s2 in zip(fields, sums1, sums2)
    )

    # ---- a2: the stranded cells, Gauss-Seidel in index order (`:2923-2951`) -------------------
    stranded = fam == 3
    take3 = valid & n_flo & ~n_dyn
    cnt3 = jnp.sum(take3, axis=1)
    upd3 = stranded & (cnt3 > 0)
    lower3 = nb(stranded, False) & (coc < jnp.arange(n)[:, None])
    denom3 = jnp.where(upd3, cnt3, 1).astype(jnp.float64)

    def gs(cur: tuple) -> tuple:
        out = []
        for f0, f in zip(fields, cur):
            vals = jnp.where(lower3, nb(f), nb(f0))
            out.append(jnp.where(upd3, _slot_sum(vals, take3) / denom3, f0))
        return tuple(out)

    def gs_body(c: tuple) -> tuple:
        nxt = gs(c[0])
        return nxt, jnp.any(jnp.stack([jnp.any(a != b_) for a, b_ in zip(nxt, c[0])]))

    fields = jax.lax.while_loop(lambda c: c[1], gs_body, (gs(fields), jnp.asarray(True)))[0]
    return fields


def _required_ablation(
    area_d: "jax.Array",
    av: "jax.Array",
    bit: "Callable[..., jax.Array]",
    dt: "jax.Array",
    em: "jax.Array",
    eoc: "jax.Array",
    geom: "FrontGeometry",
    marine: "jax.Array",
    n_ice: "jax.Array",
    n_marine: "jax.Array",
    nondyn: "jax.Array",
    pad: "Callable[..., jax.Array]",
    thk: "jax.Array",
    uu: "jax.Array",
    valid: "jax.Array",
    vol: "jax.Array",
    vv: "jax.Array",
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    Callable[..., jax.Array],
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """The ablation each margin edge requires, and its scale.

    Args:
        area_d: The cell areas, a divisor kept from the reciprocal multiply.
        av: The ablation velocity [m s^-1].
        bit: Whether a mask has a bit set.
        dt: The step [s].
        em: The edge mask.
        eoc: The cells' edges.
        geom: The mesh's connectivity as MALI's front loops read it.
        marine: The cells with the bed below sea level.
        n_ice: Each neighbour's ice flag.
        n_marine: Each neighbour's marine flag.
        nondyn: The front family's non-dynamic cells.
        pad: A field with one pad value appended.
        thk: The thickness, extrapolated [m].
        uu: The velocity's x component, extrapolated [m s^-1].
        valid: The cells' real neighbour slots.
        vol: The ice volume left per cell [m^3].
        vv: The velocity's y component, extrapolated [m s^-1].

    Returns:
        ``abl``, the ablation thickness so far [m]; ``dv``, the edge lengths [m]; ``dv_s``, the edge
        lengths on each cell's edges; ``em_s``, the edge mask on each cell's edges; ``required``,
        the volume an edge requires over the step, from an ablation velocity and a thickness;
        ``scale``, the edge length's scale, from the velocity's direction; ``unabl_nd``, the volume
        the non-dynamic cells leave unabated [m^3]; ``vol``, the ice volume left per cell [m^3].
    """
    ce, se = jnp.asarray(geom.cos_angle), jnp.asarray(geom.sin_angle)
    dv = jnp.asarray(geom.dv_edge)
    ce_s, se_s, dv_s = pad(ce)[eoc], pad(se)[eoc], pad(dv)[eoc]
    em_s = pad(em)[eoc]
    scale = _scale_edge_length(ce_s, se_s, uu[:, None], vv[:, None])

    def required(f_av: "jax.Array", f_thk: "jax.Array") -> "jax.Array":
        return held_materialised(
            held_materialised(
                held_materialised(held_materialised(f_av[:, None] * scale) * dv_s) * f_thk[:, None]
            )
            * dt
        )

    req_e = required(av, thk)
    ocean_e = valid & bit(em_s, MARGIN_BIT) & ~n_ice & n_marine
    req_nd = _slot_sum(req_e, ocean_e & nondyn[:, None])
    remove = jnp.minimum(vol, req_nd)
    abl = jnp.where(nondyn, remove / area_d, 0.0)
    unabl_nd = jnp.where(nondyn, req_nd - remove, 0.0)
    unabl_nd = jnp.where(nondyn & ~marine, 0.0, unabl_nd)
    vol = jnp.where(nondyn, vol - remove, vol)
    return abl, dv, dv_s, em_s, required, scale, unabl_nd, vol


def _margin_thickness_from_behind(
    grounded: "jax.Array",
    margin: "jax.Array",
    masked: "jax.Array",
    n_dyn: "jax.Array",
    n_grounded: "jax.Array",
    n_margin: "jax.Array",
    nb: "Callable[..., jax.Array]",
    thk: "jax.Array",
    valid: "jax.Array",
) -> "jax.Array":
    """The grounded margin cells' thickness, the mean of their dynamic grounded inland neighbours'.

    Args:
        grounded: The grounded ice cells.
        margin: The margin cells.
        masked: The cells of the front family.
        n_dyn: Each neighbour's dynamic flag.
        n_grounded: Each neighbour's grounded flag.
        n_margin: Each neighbour's margin flag.
        nb: A field at each cell's neighbours, the pad value where none.
        thk: The thickness, extrapolated [m].
        valid: The cells' real neighbour slots.

    Returns:
        The thickness, extrapolated [m].
    """
    behind = valid & n_dyn & n_grounded & ~n_margin
    cnt_b = jnp.sum(behind, axis=1)
    upd_b = masked & margin & grounded & (cnt_b > 0)
    thk = jnp.where(
        upd_b, _slot_sum(nb(thk), behind) / jnp.where(upd_b, cnt_b, 1).astype(jnp.float64), thk
    )
    return thk


def _dynamic_edge_requirement(
    av: "jax.Array",
    bit: "Callable[..., jax.Array]",
    dv: "jax.Array",
    dv_s: "jax.Array",
    dyn: "jax.Array",
    em_s: "jax.Array",
    eoc: "jax.Array",
    margin: "jax.Array",
    masked: "jax.Array",
    n_ice: "jax.Array",
    n_marine: "jax.Array",
    required: "Callable[..., jax.Array]",
    scale: "jax.Array",
    thk: "jax.Array",
    unabl_nd: "jax.Array",
    valid: "jax.Array",
) -> "jax.Array":
    """The ablation each edge requires of the dynamic margin cell behind it.

    Args:
        av: The ablation velocity [m s^-1].
        bit: Whether a mask has a bit set.
        dv: The edge lengths [m].
        dv_s: The edge lengths on each cell's edges.
        dyn: The dynamic cells.
        em_s: The edge mask on each cell's edges.
        eoc: The cells' edges.
        margin: The margin cells.
        masked: The cells of the front family.
        n_ice: Each neighbour's ice flag.
        n_marine: Each neighbour's marine flag.
        required: The volume an edge requires over the step, from an ablation velocity and a
            thickness.
        scale: The edge length's scale, from the velocity's direction.
        thk: The thickness, extrapolated [m].
        unabl_nd: The volume the non-dynamic cells leave unabated [m^3].
        valid: The cells' real neighbour slots.

    Returns:
        The volume each edge requires of the dynamic cell behind it [m^3].
    """
    n_edges = dv.shape[0]
    req_dyn_edge = jnp.zeros(n_edges + 1)
    dyn_margin_cell = masked & dyn & margin
    take_a = valid & dyn_margin_cell[:, None] & ~n_ice & n_marine
    req_a = required(av, thk)
    req_dyn_edge = req_dyn_edge.at[jnp.where(take_a, eoc, n_edges)].set(
        jnp.where(take_a, req_a, 0.0)
    )
    passer = ~dyn & (unabl_nd > 0.0)
    dyn_e = valid & bit(em_s, DYNAMIC_BIT) & passer[:, None]
    len_e = held_materialised(scale * dv_s)
    len_cell = _slot_sum(len_e, dyn_e)
    pass_ok = dyn_e & (len_cell > 0.0)[:, None]
    # the cell's length materialised at the edges' shape: XLA divides by a broadcast operand as a
    # multiply by its reciprocal (`energy.py:265`'s class), one ulp from MALI's quotient
    len_cell_b = jax.lax.optimization_barrier(
        jnp.broadcast_to(jnp.where(len_cell > 0.0, len_cell, 1.0)[:, None], len_e.shape)
    )
    passed = held_materialised((len_e / len_cell_b) * unabl_nd[:, None])
    passed_val = jnp.where(n_marine, passed, 0.0)
    req_dyn_edge = req_dyn_edge.at[jnp.where(pass_ok, eoc, n_edges)].set(
        jnp.where(pass_ok, passed_val, 0.0)
    )
    req_dyn_edge = req_dyn_edge.at[n_edges].set(0.0)
    return req_dyn_edge


def _ablate_dynamic_cells(
    abl: "jax.Array",
    area_d: "jax.Array",
    dyn: "jax.Array",
    eoc: "jax.Array",
    marine: "jax.Array",
    req_dyn_edge: "jax.Array",
    valid: "jax.Array",
    vol: "jax.Array",
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """The ablation the dynamic marine cells take, and what they leave unabated.

    Args:
        abl: The ablation thickness so far [m].
        area_d: The cell areas, a divisor kept from the reciprocal multiply.
        dyn: The dynamic cells.
        eoc: The cells' edges.
        marine: The cells with the bed below sea level.
        req_dyn_edge: The volume each edge requires of the dynamic cell behind it [m^3].
        valid: The cells' real neighbour slots.
        vol: The ice volume left per cell [m^3].

    Returns:
        ``abl``, the ablation thickness so far [m]; ``unabl_d``, the volume the dynamic cells leave
        unabated [m^3]; ``vol``, the ice volume left per cell [m^3].
    """
    sink = dyn & marine
    req_dc = _slot_sum(req_dyn_edge[eoc], valid & sink[:, None])
    remove = jnp.minimum(vol, req_dc)
    abl = jnp.where(sink, remove / area_d, abl)
    unabl_d = jnp.where(sink, req_dc - remove, 0.0)
    vol = jnp.where(sink, vol - remove, vol)
    return abl, unabl_d, vol


def _distribute_leftover(
    area: "jax.Array",
    coc: "jax.Array",
    dyn: "jax.Array",
    geom: "FrontGeometry",
    marine: "jax.Array",
    n: "int",
    nb: "Callable[..., jax.Array]",
    pad: "Callable[..., jax.Array]",
    unabl_d: "jax.Array",
    valid: "jax.Array",
    vol: "jax.Array",
) -> "jax.Array":
    """The leftover ablation shared to qualifying cells, in MALI's giver order.

    Args:
        area: The cell areas [m^2].
        coc: The cells' neighbours.
        dyn: The dynamic cells.
        geom: The mesh's connectivity as MALI's front loops read it.
        marine: The cells with the bed below sea level.
        n: The cell count.
        nb: A field at each cell's neighbours, the pad value where none.
        pad: A field with one pad value appended.
        unabl_d: The volume the dynamic cells leave unabated [m^3].
        valid: The cells' real neighbour slots.
        vol: The ice volume left per cell [m^3].

    Returns:
        The leftover each cell receives from its givers.
    """
    qualifies = dyn & marine & (vol > ABLATION_SMALL_THK * area)
    n_q = jnp.sum(valid & nb(qualifies, False), axis=1)
    order = jnp.asarray(geom.index_order)
    coc_o = jnp.take_along_axis(coc, order, axis=1)
    valid_o = jnp.take_along_axis(valid, order, axis=1)
    idx = jnp.arange(n)[:, None]
    # a giver k reaches this cell when the cell qualifies and k distributes; sorted by k
    from_lower = valid_o & (coc_o < idx) & qualifies[:, None]
    from_upper = valid_o & (coc_o > idx) & (coc_o < n) & qualifies[:, None]
    n_q_p = pad(n_q).astype(jnp.float64)

    def shares(t: "jax.Array") -> tuple:
        gives = (pad(t) > 0.0) & (pad(n_q) > 0)
        return gives, jnp.where(gives, pad(t) / jnp.where(gives, n_q_p, 1.0), 0.0)

    def through(t: "jax.Array") -> "jax.Array":
        # MALI's u0 + c1 + c2 ...: a cell's own leftover, then each lower giver's share as the
        # giver's index comes
        gives, share = shares(t)
        s = unabl_d
        for k in range(coc_o.shape[1]):
            j = coc_o[:, k]
            s = s + jnp.where(from_lower[:, k] & gives[j], share[j], 0.0)
        return s

    def t_body(c: tuple) -> tuple:
        nxt = through(c[0])
        return nxt, jnp.any(nxt != c[0])

    t = jax.lax.while_loop(lambda c: c[1], t_body, (through(unabl_d), jnp.asarray(True)))[0]
    gives, share = shares(t)
    final = jnp.where(gives[:n], 0.0, t)
    for k in range(coc_o.shape[1]):
        jk = coc_o[:, k]
        final = final + jnp.where(from_upper[:, k] & gives[jk], share[jk], 0.0)
    return final


def _take_distributed(
    abl: "jax.Array",
    area: "jax.Array",
    area_d: "jax.Array",
    dyn: "jax.Array",
    final: "jax.Array",
    h: "jax.Array",
    marine: "jax.Array",
    vol: "jax.Array",
) -> "jax.Array":
    """The ablation a qualifying cell takes of what was distributed to it.

    Args:
        abl: The ablation thickness so far [m].
        area: The cell areas [m^2].
        area_d: The cell areas, a divisor kept from the reciprocal multiply.
        dyn: The dynamic cells.
        final: The leftover each cell receives from its givers.
        h: The ice thickness [m].
        marine: The cells with the bed below sea level.
        vol: The ice volume left per cell [m^3].

    Returns:
        The ablation thickness so far [m].
    """
    take_b = dyn & marine & (vol > ABLATION_SMALL_THK * area) & (final > 0.0)
    remove = jnp.minimum(vol, final)
    abl = jnp.where(take_b, abl + remove / area_d, abl)
    abl = jnp.where(jnp.abs(abl - h) < ABLATION_SMALL_THK, h, abl)
    return abl


def _remove_stranded_floating(
    abl: "jax.Array",
    apply_to_floating: "bool",
    dyn: "jax.Array",
    flo: "jax.Array",
    h: "jax.Array",
    n_dyn: "jax.Array",
    valid: "jax.Array",
) -> "jax.Array":
    """The ablation with stranded floating non-dynamic ice removed whole.

    Args:
        abl: The ablation thickness so far [m].
        apply_to_floating: Whether it applies at floating faces.
        dyn: The dynamic cells.
        flo: The floating cells.
        h: The ice thickness [m].
        n_dyn: Each neighbour's dynamic flag.
        valid: The cells' real neighbour slots.

    Returns:
        The ablation thickness so far [m].
    """
    if apply_to_floating:
        # ---- 4a: stranded floating non-dynamic ice removed whole ------------------------------
        stranded_f = flo & ~dyn & ~jnp.any(valid & n_dyn, axis=1)
        abl = jnp.where(stranded_f, h, abl)
    abl = jnp.where(jnp.abs(abl - h) < ABLATION_SMALL_THK, h, abl)
    return abl


class FaceMelt(NamedTuple):
    """One face melt's outputs, under MALI's names.

    ``ablation`` ``faceMeltingThickness`` [m], ``max_dt`` ``faceMeltingCFLdt`` [s], ``speed``
    ``faceMeltSpeed`` [m s^-1] and ``tf_2d`` ``ismip6_2dThermalForcing`` [K] (``None`` under
    'uniform').
    """

    ablation: jax.Array
    max_dt: jax.Array
    speed: jax.Array
    tf_2d: "jax.Array | None"


def face_melt(
    geom: FrontGeometry,
    mask_adjacency: "MaskAdjacency",
    config: "Config",
    thickness: "ArrayLike",
    bed_topography: "jax.Array",
    u_top: "jax.Array",
    v_top: "jax.Array",
    dt_s: "jax.Array",
    *,
    tf_3d: "jax.Array | LapsedField | None" = None,
    z_ocean: "jax.Array | None" = None,
    delta_t: "jax.Array | None" = None,
    runoff: "jax.Array | LapsedField | None" = None,
) -> FaceMelt:
    """MALI's grounded-ice face melt under the ISMIP6 law.

    MALI 175ca1c47's ``grounded_face_melt_ismip6`` (``mpas_li_iceshelf_melt.F:1716-1978``) at
    ``thickness``, the top level's velocity ``u_top`` / ``v_top`` [m s^-1] and the step ``dt_s``
    [s], with the forcing in force: the speed is the ISMIP6 law on the 'seafloor' 2-D TF and the
    runoff (melt.py), or 'uniform' ``config_uniform_face_melt_rate``; its depth average
    ``speed · |lowerSurface| / H`` where the ice's base is below sea level (``:1960-1962``,
    ``lowerSurface`` by the mask's floating bit, ``mpas_li_advection.F:821-827``) is the ablation
    velocity :func:`front_ablation` applies at the grounded face, or at the grounding line when no
    floating melt is on (``li_face_melt_grounded_ice``, ``:121-130``). The masks are MALI's
    (`extent.mali_masks_traced`).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        mask_adjacency: The mesh's mask adjacency (``extent.load_mask_adjacency``).
        config: The case's configuration.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        u_top: MALI's ``uReconstructX`` at the top level [m s^-1].
        v_top: MALI's ``uReconstructY`` at the top level [m s^-1].
        dt_s: The step [s].
        tf_3d: The ocean thermal forcing per layer and cell [K], or None.
        z_ocean: The ocean layer centres' elevations [m], shallowest first, or None.
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K], or None.
        runoff: The runoff [kg m^-2 s^-1], or None.

    Returns:
        The face melt's outputs.
    """
    from jaxmali.parameterizations.extent import mali_masks_traced
    from jaxmali.parameterizations.melt import ismip6_face_melt_speed, ismip6_tf_at_seafloor

    h = jnp.asarray(thickness, jnp.float64)
    bed = jnp.asarray(bed_topography, jnp.float64)
    cm, em = mali_masks_traced(
        mask_adjacency,
        h,
        bed,
        rho_ice=config.rho_ice,
        rho_ocean=config.rho_ocean,
        sea_level=config.sea_level,
        dynamic_thickness=config.dynamic_thickness,
        fed_tip=config.fed_tip_rule == "ceiling",
    )
    tf = None
    if config.front_mass_bal_grounded == "ismip6":
        tf = ismip6_tf_at_seafloor(
            cast("jax.Array", tf_3d), cast("jax.Array", z_ocean), bed, cast("jax.Array", delta_t)
        )
        speed = ismip6_face_melt_speed(
            bed,
            cast("jax.Array", runoff),
            tf,
            sea_level=config.sea_level,
            coefficient=config.subglacial_discharge_coefficient,
            alpha=config.alpha_subglacial_discharge,
            intercept=config.subglacial_discharge_intercept,
            beta=config.beta_ocean_thermal_forcing,
            add_tf=config.add_ocean_thermal_forcing,
        )
    else:  # 'uniform'
        speed = jnp.full_like(h, config.uniform_face_melt_rate)
    floating = (cm & FLOATING_BIT) != 0
    lower = jnp.where(floating, config.sea_level - h * (config.rho_ice / config.rho_ocean), bed)
    base = (h > 0.0) & (lower < 0.0)
    avg = jnp.where(base, held_materialised(speed * jnp.abs(lower)) / jnp.where(base, h, 1.0), 0.0)
    shelf_melt = config.basal_mass_bal_float != "none"
    abl, max_dt = front_ablation(
        geom,
        h,
        bed,
        cm,
        em,
        u_top,
        v_top,
        avg,
        dt_s,
        sea_level=config.sea_level,
        apply_to_grounded=shelf_melt,
        apply_to_floating=False,
        apply_to_grounding_line=not shelf_melt,
        distribute_unablated=bool(config.distribute_unablated_volume_dyn_cell),
    )
    return FaceMelt(ablation=abl, max_dt=max_dt, speed=speed, tf_2d=tf)


def face_melt_process(
    geom: FrontGeometry,
    mask_adjacency: "MaskAdjacency",
    *,
    bed_topography: "np.ndarray",
    tf_3d: "ArrayLike | Callable | None" = None,
    z_ocean: "jax.Array | None" = None,
    delta_t: "jax.Array | None" = None,
    runoff: "jax.Array | None" = None,
) -> "Process":
    """MALI's grounded-ice face melt as a process.

    MALI 175ca1c47's ``li_face_melt_grounded_ice`` (``mpas_li_iceshelf_melt.F:81-186``,
    ``config_front_mass_bal_grounded``) as a process, at the step's start (``fe_rk.F:288``: after
    the clock, before the floating melt and the column solve): ``thickness -= faceMeltingThickness``
    (:func:`face_melt`, with the forcing in force at the state and the top level's
    ``uReconstructX/Y`` the threaded seed's, m/a made m/s), and the face-melt CFL bound carried to
    the next step's timestep (``set_timestep`` reads it in ``prepare_advection``, ``:981``, before
    this step's face melt runs), as ``ModelState.face_melt_cfl_s``; the thickness before the
    ablation as ``ModelState.melt_draft_thickness``, the shelf melt's draft.

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        mask_adjacency: The mesh's mask adjacency (``extent.load_mask_adjacency``).
        bed_topography: The bed elevation per cell [m].
        tf_3d: The ocean thermal forcing per layer and cell [K], a field or a provider, or None.
        z_ocean: The ocean layer centres' elevations [m], shallowest first, or None.
        delta_t: The ISMIP6 thermal-forcing correction ``deltaT`` [K], or None.
        runoff: The runoff [kg m^-2 s^-1], or None.

    Returns:
        The process.
    """
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.core.state import forcing_at

    bed = jnp.asarray(bed_topography, jnp.float64)

    def at(
        field: "Provider | ArrayLike | None",
        state: "ModelState",
        t: "ArrayLike",
        dt: "ArrayLike | None" = None,
    ) -> "jax.Array | LapsedField | None":
        return (
            forcing_at(state, cast("Provider", field), t, dt)
            if hasattr(field, "clock_slot") or callable(field)
            else cast("jax.Array | None", field)
        )

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        if state.solver_seed is None:
            raise NotImplementedError(
                "the face melt scales each front edge by the top level's uReconstructX/Y "
                "(mpas_li_calving.F:2816-2818), the threaded seed's: thread it "
                "(`solver_seed=solver.initial_seed()`), as Model.from_case does"
            )
        if state.face_melt_cfl_s is None:
            raise NotImplementedError(
                "the face melt carries its CFL bound to the next step's timestep "
                "(ModelState.face_melt_cfl_s): start it at MALI's Registry default, "
                "FACE_MELT_CFL_DT_DEFAULT_S, as Model.from_case does"
            )
        seed_top = state.solver_seed[0][:, 0, :]
        top = seed_top / jax.lax.optimization_barrier(jnp.full_like(seed_top, SECONDS_PER_YEAR))
        fm = face_melt(
            geom,
            mask_adjacency,
            config,
            state.H,
            bed,
            top[:, 0],
            top[:, 1],
            jnp.rint(dt * SECONDS_PER_YEAR),
            tf_3d=at(tf_3d, state, t),
            z_ocean=z_ocean,
            delta_t=delta_t,
            # the step's mean under runoff_step_rule = window_mean, the record in force otherwise
            runoff=at(cast("jax.Array", runoff), state, t, dt),
        )
        # the thickness before the ablation is the shelf melt's draft (MALI's `lowerSurface`, which
        # the face melt does not refresh; `ModelState.melt_draft_thickness`)
        return state.with_(
            H=state.H - fm.ablation, face_melt_cfl_s=fm.max_dt, melt_draft_thickness=state.H
        )

    cast(
        "Any", process
    ).applies_at_init = False  # a rate process, inert at dt = 0 (not in li_calve_ice)
    cast("Any", process).li_calve_ice_position = None  # not li_calve_ice's: the step's start, below
    # its ablation is MALI's faceMeltingThickness (`mpas_li_calving.F:3234`)
    cast("Any", process).books_as = "face_melt"
    # MALI's step: the face melt at its start (fe_rk.F:288), before the column solve (:300)
    cast("Any", process).conservation_position = -1
    # the carry it adds, at its value at a start (`Model.from_case` starts it there)
    cast("Any", process).initial_face_melt_cfl_s = FACE_MELT_CFL_DT_DEFAULT_S
    return process


def face_melt_process_from_config(
    config: "Config",
    *,
    bed_topography: "np.ndarray",
    mask_adjacency: "MaskAdjacency | None" = None,
    front_geometry: "FrontGeometry | None" = None,
    bmb_data: "dict | None" = None,
    runoff: "jax.Array | None" = None,
    tf_2d: "ArrayLike | None" = None,
) -> "Process | None":
    """The face melt's own config resolver.

    :func:`face_melt_process` as ``config_front_mass_bal_grounded`` selects it, or ``None`` for
    'none'. 'ismip6' on the 3-D forcing (``config_use_3d_thermal_forcing_for_face_melt``) reads the
    ISMIP6 ocean data (``bmb_data``: ``tf_3d``, ``z_ocean``, ``delta_t``) and the runoff; 'uniform'
    reads neither. Each is refused by name without the data it reads.

    The 2-D form (``config_use_3d_thermal_forcing_for_face_melt = .false.``) reads
    ``ismip6_2dThermalForcing`` (``mpas_li_iceshelf_melt.F:1805``) and is not built: refused where
    the case supplies the field (``tf_2d``, through MALI's immutable ``ismip6-gis`` stream). Where
    it does not, MALI's field keeps its zero default, the speed is
    ``(A d q^alpha + B) max(0, 0 + 0)^beta = 0`` (``:1951-1953``) and its face melt ablates nothing;
    what it still does is the front ablation's last clean-up, which removes a cell thinner than
    ``ablationSmallThk`` (1e-8 m, ``mpas_li_calving.F:3202-3207``), and that is not composed here:
    ``None``.

    Args:
        config: The case's configuration.
        bed_topography: The bed elevation per cell [m].
        mask_adjacency: The mesh's mask adjacency, or None.
        front_geometry: The front loops' connectivity, or None.
        bmb_data: The ISMIP6 ocean data (``tf_3d``, ``z_ocean``, ``delta_t``), or None.
        runoff: The runoff (``ismip6Runoff``) [kg m^-2 s^-1], or None.
        tf_2d: The case's ``ismip6_2dThermalForcing``, or None.

    Returns:
        The process, or None under ``'none'`` or an absent 2-D forcing.

    Raises:
        NotImplementedError: If the case supplies the 2-D form's field, or the data the law reads is
            missing.
    """
    law = config.front_mass_bal_grounded
    if law == "none":
        return None
    if law == "ismip6" and not config.use_3d_thermal_forcing_for_face_melt:
        if tf_2d is None:
            return None
        raise NotImplementedError(
            "config_front_mass_bal_grounded = 'ismip6' on the 2-D thermal forcing "
            "(config_use_3d_thermal_forcing_for_face_melt = .false., ismip6_2dThermalForcing "
            "supplied by the case) is not built"
        )
    need: list[tuple[str, object]] = [
        ("the front geometry", front_geometry),
        ("the mask adjacency", mask_adjacency),
    ]
    if law == "ismip6":
        need += [("the ISMIP6 ocean data", bmb_data), ("the runoff (ismip6Runoff)", runoff)]
    missing = [what for what, v in need if v is None]
    if missing:
        raise NotImplementedError(
            f"config_front_mass_bal_grounded = {law!r} composed without {', '.join(missing)}"
        )
    ocean = {} if law == "uniform" else bmb_data
    return face_melt_process(
        cast("FrontGeometry", front_geometry),
        cast("MaskAdjacency", mask_adjacency),
        bed_topography=bed_topography,
        tf_3d=cast("dict[Any, Any]", ocean).get("tf_3d"),
        z_ocean=cast("dict[Any, Any]", ocean).get("z_ocean"),
        delta_t=cast("dict[Any, Any]", ocean).get("delta_t"),
        runoff=runoff,
    )
