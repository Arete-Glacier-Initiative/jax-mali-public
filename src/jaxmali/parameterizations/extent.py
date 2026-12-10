"""The mask, marine-extension and margin rules that define the model's extent.

Model-defining rules: the mask, marine-extension and margin semantics that define which model
this is.

These are MALI's model rules (``li_calculate_mask``, ``marineBdyExtensionMap``, the uphill-margin
cleanup), not solver specifics: any velocity solver for this model consumes them. Solver-blind and
model-specific, distinct from the Albany evaluator mirrors (``solver/mali/marshal.py``).
"""

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

from jaxmali.mesh.operators import cell_neighbors

if TYPE_CHECKING:
    from jax.typing import ArrayLike

MASK_INITIAL_EXTENT = 1
MASK_DYNAMIC_ICE = 2
MASK_FLOATING = 4
MASK_MARGIN = 8
MASK_DYNAMIC_MARGIN = 16
MASK_ICE = 32
MASK_ALBANY_ACTIVE = 64
MASK_ALBANY_MARGIN_NEIGHBOR = 128
MASK_GROUNDING_LINE = 256
MASK_DOMAIN_BOUNDARY = 512

# The interface's thin-extension floor, ``minThickness = 1e-3`` km
# (Interface_velocity_solver.cpp:49) — one constant, two unit frames: the
# metre-frame closures below default to it directly, the km-frame FEM
# geometry to MIN_THICKNESS_M / 1000. Spelled once (the item-3 sweep).
MIN_THICKNESS_M = 1.0


class MaskAdjacency(NamedTuple):
    """Grid adjacency for the mask rules, in MALI's in-memory convention.

    0-based indices with invalid neighbours mapped to the pad slot ``n_cells`` (MPAS's garbage cell:
    mask 0, thickness 0, bed 0), so unguarded Fortran reads are reproduced by padded gathers.
    """

    n_cells: int
    n_edges_on_cell: np.ndarray  # (n_cells,)
    cells_on_cell: np.ndarray  # (n_cells, maxEdges)
    cells_on_vertex: np.ndarray  # (n_vertices, vertexDegree)
    cells_on_edge: np.ndarray  # (n_edges, 2)

    def slots(self) -> "tuple[jax.Array, jax.Array]":
        """The neighbour table and which of each cell's slots are its own edges.

        A slot is the cell's own when ``j = 1..nEdgesOnCell(i)``, the bound of MALI's loops; the
        pad slot is in range where a loop reads it unguarded.

        Returns:
            ``(cells_on_cell, in_range)``, both ``(n_cells, maxEdges)``.
        """
        neigh = jnp.asarray(self.cells_on_cell)
        in_range = jnp.arange(neigh.shape[1])[None, :] < jnp.asarray(self.n_edges_on_cell)[:, None]
        return neigh, in_range


def floating_cells(
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "np.ndarray | jax.Array":
    """MALI's flotation criterion: ice present and thin enough to float.

    ``mpas_li_mask.F``: ice (H > 0) with ``(rho_i/rho_o) H <= sea_level - bed``.
    Boolean per cell; the piecewise switch of the geometry closures below.

    Args:
        thickness: The ice thickness per cell [m], or None.
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The floating bit per cell.
    """
    return (thickness > 0.0) & ((rho_ice / rho_ocean) * thickness <= (sea_level - bed_topography))


def _flotation_ramp(excess: "ArrayLike", width: float) -> "jax.Array":
    """The retained negative-control kernel, on no live path.

    Both flotation fractions share :func:`compact_ramp` (the projection-derived C2 quintic); this
    sigmoid is kept as the declared negative-control kernel, which two gates inject (and assert the
    injection lands).

    ``excess`` is the signed thickness excess of flotation over the actual ice
    (positive = floating), in metres; ``width`` is a length in the same units. The ramp is
    ``sigmoid(excess / width)``: 1/2 exactly at flotation with slope ``1/(4*width)`` in ``excess``,
    monotone, and bounded in [0, 1]. Without compact support it leaves ``sigmoid(-1)`` on every bare
    cell, which is why it is not the kernel.

    Args:
        excess: The gated quantity's excess over its threshold.
        width: The ramp's width.

    Returns:
        The ramp's value.

    Raises:
        ValueError: If ``width`` is not positive.
    """
    # The concrete-scalar path keeps its expression: wrapping the divide in a `jnp.where` leaves the
    # value bitwise identical but reassociates the reverse-mode expression (a 1e-13-relative change,
    # invisible to every FD gate).
    if isinstance(width, (int, float)):
        if not width > 0.0:
            raise ValueError(f"flotation smoothing width must be positive, got {width!r}")
        return jax.nn.sigmoid(jnp.asarray(excess) / width)
    # Per-cell widths are accepted, because the projection method's width is a Jacobian and
    # therefore an array (`extent.projection_width`). The positivity guard can only check a concrete
    # scalar, so the array path handles the zero case as `compact_ramp` does: a guarded denominator
    # with the hard step as the selected value, the sigmoid's own limit.
    e = jnp.asarray(excess)
    w = jnp.asarray(width, dtype=e.dtype)
    live = w > 0.0
    return jnp.where(live, jax.nn.sigmoid(e / jnp.where(live, w, 1.0)), (e > 0.0).astype(e.dtype))


def compact_ramp(excess: "jax.Array", width: "float | ArrayLike") -> "jax.Array":
    """The projection-derived kernel: the C2 quintic on ``[-w/2, w/2]``.

    ``excess`` is the signed distance past the threshold in the gated quantity's own units
    (positive = past it); ``width`` is a length in the same units. Outside ``|excess| > width/2``
    the value is exactly 0 or exactly 1, the property :func:`_flotation_ramp` does not have.

    The form follows from four requirements, with nothing left over:

    1. Compact support: the moment conditions below are integrals over a finite element, so an error
       that does not vanish outside the transition is not localised at all (a sigmoid puts
       ``sigmoid(-1)`` = 0.2689 on every bare cell, ``h <= 0``, and on a padded FEM mesh that is the
       entire padding).
    2. Monotone: ``rho' >= 0``. A negative melt fraction or a negative element weight is
       inadmissible.
    3. C2: a Hessian-vector product needs the objective's second derivative to exist.
    4. Minimal degree at that smoothness, which leaves nothing: six conditions (``rho(-1/2)=0``,
       ``rho(1/2)=1``, ``rho'(+-1/2)=0``, ``rho''(+-1/2)=0``) fix a quintic uniquely.

    No moment condition appears in that list. With ``e = rho - H`` and ``s = excess/width``, both
    projection moments integrate by parts to statements about ``rho'`` as a probability density:

        M0 = int e ds      = -mean(rho')
        M1 = int s e ds    = -1/2 * E[s^2] = -1/2 * Var(rho')

    So M0 = 0 says the ramp is centred (automatic here, by the antisymmetry
    ``rho(1-t) = 1-rho(t)``), and M1 = 0 is impossible for any monotone ramp except the hard step
    itself, because a probability density has zero variance only if it is a point mass. First-moment
    exactness and monotonicity are mutually exclusive: ``M1 = 0`` forces ``rho'`` to take negative
    values, so ``rho`` overshoots ``[0, 1]`` (the unique first-moment-exact quintic,
    ``1/2 + (45/16)s - (25/2)s^3 + 21 s^5``, reaches -0.0611 and +1.0611).

    The first moment is therefore a diagnostic, not a condition, and its value is the kernel's
    variance: ``Var = 1/28`` here (``rho'`` is ``Beta(3,3)``), so ``M1 = -w^2/56``, second order in
    the width: the class changes from a staircase to a kink. The smoothness requirement and the
    moment diagnostic pull the same way: the linear ramp reads ``Var = 1/12`` and the C1 cubic
    ``1/20``.

    ``width = 0`` returns the hard step, and the guard is on the denominator, so every selected
    value is bitwise the boolean by construction.

    Args:
        excess: The gated quantity's excess over its threshold.
        width: The kernel's width, a constant or per cell.

    Returns:
        The kernel's value in [0, 1].
    """
    e = jnp.asarray(excess)
    w = jnp.asarray(width, dtype=e.dtype)
    live = w > 0.0
    # Guard the denominator, not the result: `e / 0` would be inf and `where(live, smooth, hard)`
    # would still carry a NaN cotangent through the unselected branch.
    t = jnp.clip(e / jnp.where(live, w, 1.0) + 0.5, 0.0, 1.0)
    smooth = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    return jnp.where(live, smooth, (e > 0.0).astype(e.dtype))


def floating_fraction(
    thickness: "jax.Array",
    bed_topography: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    width: "float | ArrayLike | None" = None,
) -> "jax.Array":
    """The flotation switch as a fraction in [0, 1], a declared variant of :func:`floating_cells`.

    The default is the hard boolean.

    ``width is None`` returns ``floating_cells``'s own boolean as a float, so every existing caller
    is bitwise unchanged and fidelity stays the default.

    The boolean is a staircase in thickness, so its derivative is zero between flips and the
    gradient cannot see a cell crossing flotation: at a coherent grounding-line crossing the
    gradient predicts none of a sub-shelf melt switch-on (`test_bmb_staircase.py`).

    The width is physical and config-derived, never tuned: ``config_dynamic_thickness``, MALI's own
    declared thickness below which ice is not dynamic. The switch is written in the thickness excess
    over flotation, ``H_flot = (rho_o/rho_i)(sea_level - bed)``, so the argument is a length and the
    width is a length in the same units:

        fraction = compact_ramp(H_flot - H, width)   (the C2 quintic)

    -> 1 where ice floats with margin, -> 0 where it is grounded with margin, and it transitions
    over the thickness scale the model already treats as the resolution of "is there dynamic ice
    here". A caller passing a width from anywhere else is declaring a different variant and owes its
    own criterion.

    This is not an approximation: the true objective is discontinuous in thickness at flotation (a
    staircase; J itself jumps), so it has no classical stationary point there and no gradient exists
    to approximate. The smooth problem is the well-posed one, and the boolean is the artifact.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        width: The smoothing width, or None for the hard boolean.

    Returns:
        The floating fraction per cell.

    Raises:
        ValueError: If ``width`` is not positive.
    """
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    hard = floating_cells(h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level)
    if width is None:
        return jnp.asarray(hard).astype(h.dtype)
    # The config boundary: this width is a config-derived scalar, and a non-positive one is a config
    # failure that raises at build time. `compact_ramp`'s own width -> 0 = hard-step limit is for
    # derived per-cell width arrays (the |grad|*dx Jacobian reaches 0 where the field is uniform); a
    # scalar 0 here is a wiring bug.
    if isinstance(width, (int, float)) and not width > 0.0:
        raise ValueError(f"flotation smoothing width must be positive, got {width!r}")
    h_flot = (rho_ocean / rho_ice) * (sea_level - bed)
    # The shared kernel is the projection-derived one: the sigmoid fails conservation (BMB's own
    # governing metric; M0 = 0 is mass conservation across the transition) and puts 0.2689 on every
    # bare cell. `compact_ramp` is exactly 0/1 outside |excess| > width/2, monotone, C2, and
    # antisymmetric, so complementarity with `albany_grounded_fraction` is preserved. The sigmoid is
    # retained in `_flotation_ramp` as the declared negative-control kernel.
    frac = compact_ramp(h_flot - h, width)
    # Ice present is a separate condition: no ice, no melt. It is not smoothed, because H = 0 is not
    # a threshold crossing; it is the domain boundary, and the melt law is undefined outside it.
    return jnp.where(h > 0.0, frac, 0.0)


def albany_grounded(
    thickness: "jax.Array", bed_topography: "jax.Array", *, rho_ice: float, rho_ocean: float
) -> "jax.Array":
    """Albany's grounded test at each evaluation point.

    Albany's per-evaluation-point grounded test, the boolean the GLP friction zeroing and the
    hydrostatic-N branches switch on (``BasalFrictionCoefficient_Def.hpp:528,713-728``):
    ``ρᵢ·H > −ρ_o·bed``.

    Differences from :func:`floating_cells` (MALI's cell-level criterion), kept because the two are
    different models' laws: multiplicative versus division form (a knife-edge floating-point
    difference exactly at flotation), no ``H > 0`` gate (bare ocean is 'floating' here by
    arithmetic), and no sea-level argument: Albany receives the raw bed and assumes the zero frame
    (a nonzero ``config_sea_level`` would make the two tests disagree; asserted in
    ``tests/unit/test_rheology_laws.py``). Evaluated at QPs on interpolated fields by the FO kernel;
    the GLP staircase (`tests/petsc/test_fo_glp_staircase.py`) lives on this boolean.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].

    Returns:
        The grounded bit at each point.
    """
    return rho_ice * jnp.asarray(thickness) > -rho_ocean * jnp.asarray(bed_topography)


def albany_grounded_fraction(
    thickness: "jax.Array",
    bed_topography: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    width: float | None = None,
) -> "jax.Array":
    """:func:`albany_grounded` as a fraction in [0, 1], the smooth-GLP declared variant.

    The default is the hard boolean.

    ``width is None`` returns ``albany_grounded``'s own boolean as a float, so every existing caller
    is bitwise unchanged and Albany fidelity stays the default.

    The per-QP boolean is the binding staircase on the grounding line: on grounding-line cells no
    companion threshold (the dynamic mask, the FEM grid, the margin and marine-extension staircases)
    co-gates them, so smoothing this one moves the gradient.

    At a nonzero width this is no longer Albany's kernel, so entry identity against the assembly
    bank does not hold and the validation basis is what the variant declares: FD-of-gradient
    self-consistency plus the collapse of the staircase probe. The MALI backend cannot express it
    (Albany runs its flotation test inside ``BasalFrictionCoefficient`` and no deck option selects a
    fraction), so it carries a typed refusal, ``solver/mali/capabilities.py``'s
    ``smooth_grounded_fraction``.

    The width: as :func:`floating_fraction`, ``config_dynamic_thickness``, through the same kernel
    (:func:`compact_ramp`). The width is borrowed, not derived: it is the dynamic-extent threshold's
    length applied to a flotation argument. Dimensionally sound (the excess below is normalised to
    metres of ice) and physically arbitrary for this switch, which makes it a condition the width
    sweep measures (`thresholds.RAMP_SITES`' ``width_provenance``).

    The argument differs from ``floating_fraction``'s by Albany's own convention: Albany's test is
    multiplicative (``rho_i H > -rho_o bed``) with no sea level and no ``H > 0`` gate, so the excess
    is formed in Albany's terms and divided by ``rho_ice`` to put it back in metres of ice. Those
    differences are asserted in ``tests/unit/test_rheology_laws.py``; smoothing must not reconcile
    them.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        width: The smoothing width, or None for the hard boolean.

    Returns:
        The grounded fraction at each point.

    Raises:
        ValueError: If ``width`` is not positive.
    """
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    hard = albany_grounded(h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean)
    if width is None:
        return hard.astype(h.dtype)
    # Same config boundary as floating_fraction: a non-positive scalar width raises; the hard-step
    # limit belongs to derived width arrays only.
    if isinstance(width, (int, float)) and not width > 0.0:
        raise ValueError(f"flotation smoothing width must be positive, got {width!r}")
    # Grounded is the complement of floating, so the excess is negated relative to
    # floating_fraction's: positive => grounded with margin. The same projection kernel as
    # floating_fraction: antisymmetry keeps grounded + floating == 1 at the shared width, the
    # one-kernel assertion's content.
    excess = (rho_ice * h + rho_ocean * bed) / rho_ice
    return compact_ramp(excess, width)


def dynamic_fraction(
    thickness: "jax.Array",
    *,
    dynamic_thickness: float,
    width: "float | ArrayLike | None" = None,
    adj: "MaskAdjacency | None" = None,
    bed_topography: "jax.Array | None" = None,
    rho_ice: float | None = None,
    rho_ocean: float | None = None,
    sea_level: float | None = None,
    fed_tip: bool = False,
) -> "jax.Array":
    """The dynamic-extent switch as a fraction, a declared variant.

    The dynamic-extent switch as a fraction in [0, 1], a declared variant of ``mali_masks``'s
    ``MASK_DYNAMIC_ICE`` stage; the default is the hard boolean.

    ``width is None`` returns the two-stage boolean as a float, so every existing caller is bitwise
    unchanged and fidelity stays the default.

    ``config_dynamic_thickness`` is one threshold with five consumers (the FEM cull, edge-velocity
    zeroing, extension re-selection, front maintenance, and the lateral/front-traction sideset), and
    the boolean makes the adjoint underpredict a coherent crossing
    (`tests/petsc/test_fo_mask_staircase.py`), mostly through the edge-velocity zeroing.

    The mask's dynamic bit is two stages, and this function is both. ``mali_masks`` follows
    ``h > H_dyn`` with a demotion stage, reproduced here term for term from ``mpas_li_mask.F``:

        dynamic = (h > H_dyn)  and not ( margin  and  floating
                                         and open-ocean neighbour
                                         and  h < 0.95 * thinnest_non_margin_nb )

    The smooth form is and -> multiply, not -> 1 - x, with the one continuous condition (``h < 0.95
    * thinnest``) becoming a ramp in ``0.95 * thinnest - h``, a thickness, so the same width applies
      dimensionally.

    What stays hard:

    * ``ice = h > 0`` is a domain boundary, not a threshold crossing (as :func:`floating_fraction`
        keeps it). Margin is built from it and is boolean for the same reason.
    * ``bed < sea_level`` (the open-ocean neighbour test) is a bed-space threshold, not one of
        ``config_dynamic_thickness``'s consumers, and is uncharacterised; smoothing it here would
        fold it into this variant.
    * Flotation is smoothed, through :func:`floating_fraction`, the same declared family; pass
        ``bed_topography`` and the densities.

    The kernel is :func:`compact_ramp`, not :func:`_flotation_ramp`: the projection condition
    ``int (chi~ - chi) psi_i = 0`` is per element, and a kernel without compact support fails it on
    every element the contour does not cross, as a one-sided bias (``sigma(-1) = 0.26894`` on every
    bare cell, the whole padding of a padded FEM mesh). With support ``[H_dyn - w/2, H_dyn + w/2]``,
    a cell reaches exactly 0 before ``h`` does, so no ``h > 0`` domain gate is needed, and there is
    one fewer where-NaN candidate.

    ``width`` may be a scalar or a per-cell array. The array form is the projection's change of
    variables (``w = |grad h| * Dx``, the change in the gated quantity across one mesh spacing,
    :func:`projection_width`); the scalar form is the config-derived width and is what the
    hard-limit arm drives to zero. One kernel, one width convention.

    Raises rather than smoothing one stage: ``width`` without the demotion inputs would fail the
    hard limit. A caller that wants the leaf ramp alone calls :func:`compact_ramp`.

    Args:
        thickness: The ice thickness per cell [m].
        dynamic_thickness: MALI's ``config_dynamic_thickness`` [m].
        width: The smoothing width, or None for the hard boolean.
        adj: The mesh's mask adjacency, or None.
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        fed_tip: Whether the fed-tip rule promotes sentinel cells.

    Returns:
        The dynamic fraction per cell.

    Raises:
        ValueError: If a demotion input is missing.
        NotImplementedError: If ``fed_tip`` is asked with a width.
    """
    h = jnp.asarray(thickness)
    if (
        adj is None
        or bed_topography is None
        or rho_ice is None
        or rho_ocean is None
        or sea_level is None
    ):
        missing = [
            name
            for name, val in (
                ("adj", adj),
                ("bed_topography", bed_topography),
                ("rho_ice", rho_ice),
                ("rho_ocean", rho_ocean),
                ("sea_level", sea_level),
            )
            if val is None
        ]
        raise ValueError(
            f"dynamic_fraction needs the DEMOTION inputs {missing}: the mask's dynamic bit is "
            "`h > H_dyn` AND NOT a four-way demotion test, and carrying only the first stage "
            "fails the hard limit by 1.0 on 14 humboldt cells. Required for BOTH "
            "paths — `width=None` must be BITWISE `mali_masks`' dynamic bit, which is what "
            "VARIANTS declares this variant reduces to. Call compact_ramp for the leaf ramp "
            "alone."
        )
    if width is None:
        # The default is the two-stage boolean, `mali_masks`' own algebra with no ramp anywhere
        # (boolean in, boolean out).
        dyn0 = h > dynamic_thickness
        if fed_tip:
            # The fed-tip rule, `mali_masks`' own `fed_tip` traced: the same fixed point over the
            # same neighbour loop (`fed_tip_promoted`)
            demote, nb_iced_non_margin = _demotion_test(
                h,
                adj,
                bed_topography,
                rho_ice=rho_ice,
                rho_ocean=rho_ocean,
                sea_level=sea_level,
            )
            # the 1e36 sentinel's cells: no iced non-margin neighbour (a reduction, not a threshold)
            sentinel = ~jnp.any(nb_iced_non_margin, axis=1)
            return _fed_tip_dynamic(h, dyn0 & ~demote, dyn0 & demote & sentinel, adj).astype(
                h.dtype
            )
        return (
            dyn0
            & ~demotion_boolean(
                h,
                adj,
                bed_topography,
                rho_ice=rho_ice,
                rho_ocean=rho_ocean,
                sea_level=sea_level,
            )
        ).astype(h.dtype)
    if fed_tip:
        raise NotImplementedError(
            "dynamic_fraction(width=..., fed_tip=True): the fed-tip rule is built on "
            "the BOOLEAN dynamic bit; its smooth form is not derived — a smooth demotion "
            "variant (`dynamic_extent_smoothing`, `front_maintenance_smoothing = derived`) with "
            "`fed_tip_rule = ceiling` is refused rather than run half-applied"
        )
    stage1 = compact_ramp(h - dynamic_thickness, width)
    demote = demotion_fraction(
        h,
        adj,
        bed_topography,
        width=width,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
        sea_level=sea_level,
    )
    return stage1 * (1.0 - demote)


def demotion_boolean(
    h: "jax.Array",
    adj: MaskAdjacency,
    bed_topography: "jax.Array | None",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
) -> "jax.Array":
    """``mali_masks``' demotion test, boolean: the ``width=None`` path.

    Written as the boolean rather than as ``demotion_fraction`` at width 0, because
    ``floating_fraction`` refuses a zero width and a tiny width is a tolerance where the default
    owes an identity. The two are the same four conditions in the same order;
    :func:`demotion_fraction` documents the neighbour-reduction asymmetry both share.

    Args:
        h: The ice thickness per cell [m].
        adj: The mesh's mask adjacency.
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The demoted bit per cell.
    """
    return _demotion_test(
        h, adj, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
    )[0]


def _demotion_test(
    h: "jax.Array",
    adj: MaskAdjacency,
    bed_topography: "jax.Array | None",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
) -> "tuple[jax.Array, jax.Array]":
    hh = jnp.asarray(h)
    bed = jnp.asarray(bed_topography)
    neigh, in_range = adj.slots()
    neigh_valid = in_range & (neigh < adj.n_cells)
    # the neighbour reads go through `mesh/operators.py`, each the
    # `jnp.append(x, fill)[cells_on_cell]` gather
    ice = hh > 0.0
    ice_nb = cell_neighbors(neigh, ice, False)
    h_nb = cell_neighbors(neigh, hh, 0.0)
    margin = ice & (neigh_valid & ~ice_nb).any(axis=1)
    nb_iced_non_margin = in_range & (h_nb > 0.0) & ~cell_neighbors(neigh, margin, False)
    thinnest = jnp.min(jnp.where(nb_iced_non_margin, h_nb, 1.0e36), axis=1)
    open_ocean_nb = (in_range & (cell_neighbors(neigh, bed, 0.0) < sea_level) & ~ice_nb).any(axis=1)
    floating = jnp.asarray(
        floating_cells(hh, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level)
    )
    demote = margin & floating & open_ocean_nb & (hh < 0.95 * thinnest)
    return demote, nb_iced_non_margin


def _fed_tip_dynamic(
    h: "jax.Array", dyn: "ArrayLike", sentinel: "jax.Array", adj: MaskAdjacency
) -> "jax.Array":
    """:func:`fed_tip_promoted`'s fixed point, traced.

    The dynamic set after the fed-tip rule's promotions. A ``lax.while_loop`` over booleans, on
    ``stop_gradient(h)``: the bit carries no derivative (the masks are piecewise-constant
    selections), and holding ``h`` out of the loop's tangent keeps the scan's reverse mode free of a
    while loop.

    Args:
        h: The ice thickness per cell [m].
        dyn: MALI's dynamic bit per cell.
        sentinel: The cells demoted by the sentinel.
        adj: The mesh's mask adjacency.

    Returns:
        The dynamic bit after the promotions.
    """
    hh = jax.lax.stop_gradient(jnp.asarray(h))
    neigh, in_range = adj.slots()
    h_nb = jnp.append(hh, 0.0)[neigh]

    def _promote(carry: "tuple[jax.Array, jax.Array]") -> tuple:
        d, _ = carry
        ref = jnp.min(jnp.where(in_range & jnp.append(d, False)[neigh], h_nb, 1.0e36), axis=1)
        new = sentinel & ~d & ~(hh < 0.95 * ref)
        return d | new, jnp.any(new)

    out, _ = jax.lax.while_loop(lambda c: c[1], _promote, (jnp.asarray(dyn), jnp.asarray(True)))
    return out


def demotion_fraction(
    h: "jax.Array",
    adj: MaskAdjacency,
    bed_topography: "jax.Array | None",
    *,
    width: "ArrayLike",
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
) -> "jax.Array":
    """MALI's floating-margin demotion test as a fraction.

    ``mali_masks``' stage, term for term::

        demote = margin & floating & open_ocean_nb & (h < 0.95 * thinnest_non_margin_nb)

    -> ``margin_hard * floating_frac * open_ocean_hard * ramp(0.95*thinnest - h)``, and -> multiply
    throughout and exact at boolean input. What is and is not smoothed, and why, is in
    :func:`dynamic_fraction`'s docstring.

    The neighbour reductions follow ``mali_masks`` exactly, including the pad slot: the Fortran
    reads are unguarded, so the pad participates with thickness 0, bed 0 and mask 0, and
    ``in_range`` is the ``j = 1..nEdgesOnCell(i)`` bound. Getting this wrong changes which cells
    demote.

    Args:
        h: The ice thickness per cell [m].
        adj: The mesh's mask adjacency.
        bed_topography: The bed elevation per cell [m].
        width: The smoothing width, a constant or per cell.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The demoted fraction per cell.
    """
    hh = jnp.asarray(h)
    bed = jnp.asarray(bed_topography)
    neigh, in_range = adj.slots()
    # The margin test uses the guarded loop and the other two do not, and the asymmetry is MALI's:
    # `mali_masks` computes margin with `neigh_valid = in_range & (neigh < n)` (the pad slot
    # excluded) while the thinnest-neighbour and open-ocean reductions use bare `in_range` (the pad
    # included, with thickness 0 / bed 0 / mask 0), because the Fortran loop is guarded in one place
    # and unguarded in the others. With `in_range` for margin a boundary cell's only iced neighbour
    # would look like a margin cell, its `thinnest` would fall back to the 1e36 sentinel, the
    # `h < 0.95 * thinnest` test would be vacuously true, and the cell would demote.
    neigh_valid = in_range & (neigh < adj.n_cells)
    margin, thinnest, open_ocean_nb = _margin_reductions(
        hh, bed, neigh, neigh_valid, in_range, sea_level
    )

    floating_frac = floating_fraction(
        hh, bed, width=width, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
    )
    thin_frac = compact_ramp(0.95 * thinnest - hh, width)
    hard_and = (margin & open_ocean_nb).astype(hh.dtype)
    return hard_and * floating_frac * thin_frac


def _margin_reductions(
    hh: "jax.Array",
    bed: "jax.Array",
    neigh: "jax.Array",
    neigh_valid: "jax.Array",
    in_range: "jax.Array",
    sea_level: float,
) -> "tuple[jax.Array, jax.Array, jax.Array]":
    h_p = jnp.append(hh, 0.0)
    bed_p = jnp.append(bed, 0.0)

    ice = hh > 0.0
    ice_p = jnp.append(ice, False)
    margin = ice & (neigh_valid & ~ice_p[neigh]).any(axis=1)
    margin_p = jnp.append(margin, False)

    nb_iced_non_margin = in_range & (h_p[neigh] > 0.0) & ~margin_p[neigh]
    thinnest = jnp.min(jnp.where(nb_iced_non_margin, h_p[neigh], 1.0e36), axis=1)
    open_ocean_nb = (in_range & (bed_p[neigh] < sea_level) & ~ice_p[neigh]).any(axis=1)
    return margin, thinnest, open_ocean_nb


def projection_width(
    h: "jax.Array", adj: MaskAdjacency, *, threshold: float, domain_floor: float = 0.0
) -> "jax.Array":
    """The compact kernel's width, derived from two constraints, the tighter winning.

    The first is the change of variables ``int f dx = int f |grad phi|^-1 dphi``: a kernel one mesh
    spacing wide has ``phi``-space width ``|grad phi| * Dx``, the change in the gated quantity
    across one mesh spacing, which for a cell-centred field is the largest neighbour difference on
    the cell's own stencil.

    The second is the domain boundary. On a steep margin the raw change of variables can be many
    times the threshold, so the support ``[H_dyn - w/2, H_dyn + w/2]`` reaches below ``h = 0`` and a
    bare cell would carry dynamic weight. A ramp may not assign dynamic weight to a cell with no
    ice, however steep its neighbours: ``h = 0`` is the domain boundary (the reason
    :func:`floating_fraction` keeps its own ice test boolean), not a threshold with a far side. So
    the support must stay inside the domain:

        H_dyn - w/2 >= domain_floor      =>      w <= 2 * (threshold - floor)

    and the width is the minimum of the two. Each is a separate requirement and neither is tuned:
    the raw width alone breaks the forward on bare cells, and a config width alone (half the
    admissible maximum at ``w = H_dyn``) leaves flipping cells outside the support. A probe of
    amplitude ``eps`` flips ``h in (H_dyn, H_dyn + eps]``, and the support's upper edge is
    ``H_dyn + w/2 = 2*H_dyn`` at the bound, so the flip set is covered for ``eps <= H_dyn``.

    Where the field is locally uniform the width is zero and the ramp returns the boolean: an
    unresolved contour has no sub-mesh position to represent. :func:`compact_ramp` guards its own
    denominator, so a zero width is the hard step with a finite gradient.

    Args:
        h: The ice thickness per cell [m].
        adj: The mesh's mask adjacency.
        threshold: The gated quantity's threshold.
        domain_floor: The domain boundary's value of the gated quantity.

    Returns:
        The width per cell.
    """
    hh = jnp.asarray(h)
    neigh, in_range = adj.slots()
    h_p = jnp.append(hh, 0.0)
    diff = jnp.where(in_range, jnp.abs(h_p[neigh] - hh[:, None]), 0.0)
    jacobian = jnp.max(diff, axis=1)
    return jnp.minimum(jacobian, 2.0 * (threshold - domain_floor))


def _fraction_on(cell_fraction: "jax.Array", cells_on: "np.ndarray", n_cells: int) -> "jax.Array":
    """Each element's cells' dynamic fractions, MPAS's pad slot reading 0.

    ``cells_on`` uses MPAS's pad-slot convention: an out-of-range neighbour reads the appended
    slot, which carries fraction 0, the unguarded-read-with-a-pad pattern ``mali_masks`` itself
    uses.

    Args:
        cell_fraction: The dynamic fraction per cell.
        cells_on: An element's cells (MPAS's ``cellsOnEdge`` or ``cellsOnVertex``), 0-based.
        n_cells: The number of cells.

    Returns:
        The fractions, one row per element.
    """
    frac = jnp.asarray(cell_fraction)
    table = np.asarray(cells_on)
    padded = jnp.concatenate([frac, jnp.zeros((1,), frac.dtype)])
    return padded[jnp.asarray(np.where((table >= 0) & (table < n_cells), table, n_cells))]


def dynamic_fraction_vertices(
    cell_fraction: "jax.Array", cells_on_vertex: "np.ndarray", n_cells: int
) -> "jax.Array":
    """Per-cell dynamic fraction -> per-vertex fraction, by or -> max.

    The sibling of :func:`dynamic_fraction_edges`, by the same rule. MALI's vertexMask stage is a
    boolean any over ``cellsOnVertex`` (`_mali_vertex_mask`'s ``has_dyn``), and the smooth
    counterpart of a logical or is ``max``, which reproduces the boolean bitwise at boolean
    input.

    This, not an area fraction, is the FEM triangle's weight:

    * the hard-limit requirement decides it. A declared variant must reduce to the default in its
      limit, and the default is MALI's any rule. ``max`` over the three cells' fractions -> any
      exactly. A half-plane area cut does not: on a triangle with one dynamic cell and two below
      threshold the area cut returns a fraction in (0, 1) while MALI returns 1. Those mixed
      triangles are the marine-margin band, the cells the variant exists for, so the area form is a
      different model rather than a smooth version of this one;
    * MALI's source fixes the default's form (the ``has_dyn`` above);
    * ``max`` inherits ``dynamic_extent_smoothing``'s width, the width
      :func:`dynamic_fraction_edges` uses, so the FEM half and the edge half are one variant with
      one knob.

    The area cut belongs in :func:`grounded_area_fraction`: GLP's per-quadrature-point grounded
    fraction, where the question is an area and not a membership rule.

    ``cells_on_vertex`` uses MPAS's pad-slot convention: an out-of-range neighbour reads the
    appended slot, which carries fraction 0 and so cannot promote a vertex, the
    unguarded-read-with-a-pad pattern ``mali_masks`` itself uses.

    Args:
        cell_fraction: The dynamic fraction per cell.
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based.
        n_cells: The number of cells.

    Returns:
        The dynamic fraction per vertex.
    """
    return jnp.max(_fraction_on(cell_fraction, cells_on_vertex, n_cells), axis=1)


def dynamic_fraction_edges(
    cell_fraction: "jax.Array", cells_on_edge: "np.ndarray", n_cells: int
) -> "jax.Array":
    """Per-cell dynamic fraction -> per-edge fraction, by or -> max.

    MALI's edge rule is a boolean or over the edge's two cells (`_mali_edge_mask`'s
    ``e_has_dyn``), and the smooth counterpart of a logical or is ``max``, the convention of
    ``mesh/operators.flood_fill_fraction`` (or -> max, and -> multiply), which reproduces the
    boolean bitwise at boolean input, so the hard limit is exact.

    ``cells_on_edge`` uses MPAS's pad-slot convention: an out-of-range neighbour reads the appended
    slot, which carries fraction 0 and so cannot promote an edge, the unguarded-read-with-a-pad
    pattern ``mali_masks`` itself uses.

    Args:
        cell_fraction: The dynamic fraction per cell.
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based.
        n_cells: The number of cells.

    Returns:
        The dynamic fraction per edge.
    """
    return jnp.max(_fraction_on(cell_fraction, cells_on_edge, n_cells), axis=1)


def dynamic_margin_fraction(
    cell_fraction: "jax.Array", cells_on_edge: "np.ndarray", n_cells: int
) -> "jax.Array":
    """The per-edge dynamic-margin membership as a fraction.

    The per-edge dynamic-margin membership as a fraction, the smooth counterpart of `mali_masks`'
    `MASK_DYNAMIC_MARGIN` on edges (``e_has_dyn & e_has_no_dyn``).

    The form is the rule's own composition: an edge is a dynamic margin iff some adjacent cell is
    dynamic and some adjacent cell is not, so with or -> max, and -> multiply and not -> 1-x,

        m_e = max_c f_c  *  max_c (1 - f_c)

    over the edge's two cells. Bitwise the boolean at boolean input (max of 0/1 values is the or,
    and the product is the and), so the hard limit is exact. It rides the caller's cell fraction and
    introduces no width of its own.

    `MASK_DYNAMIC_MARGIN` keys on the dynamic bit, i.e. on ``config_dynamic_thickness``, the
    threshold the variant smooths (unlike `MASK_MARGIN`, the ice-presence rule). A boolean
    membership multiplying a smooth `up` in `uphill_margin_fraction` would still jump by a full 1.0
    at the crossing.

    The pad slot carries fraction 0, as in :func:`dynamic_fraction_edges`, so a pad neighbour can
    supply "not dynamic" and cannot supply "dynamic", the boolean rule's own unguarded-read
    behaviour.

    Args:
        cell_fraction: The dynamic fraction per cell.
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based.
        n_cells: The number of cells.

    Returns:
        The dynamic-margin fraction per edge.
    """
    f_e = _fraction_on(cell_fraction, cells_on_edge, n_cells)
    return jnp.max(f_e, axis=1) * jnp.max(1.0 - f_e, axis=1)


def grounded_area_fraction(phi_nodes: "ArrayLike", *, eps: float = 0.0) -> "jax.Array":
    """The grounded area fraction of a triangle: closed form, no parameter.

    Over one element the flotation function

        phi(x) = rho_i*H(x) + rho_o*b(x)

    is linear, because H and b are P1-interpolated from nodal values. So the grounded region
    ``{phi > 0}`` is a half-plane cut through a triangle and its area has a closed form in the three
    nodal values alone. With ``phi`` sorted ascending:

    * ``phi_0 > 0``            -> 1 (wholly grounded)
    * ``phi_2 <= 0``           -> 0 (wholly floating)
    * one positive (``phi_2``) -> a sub-triangle at that vertex: ``t_0 t_1`` with
        ``t_i = phi_2 / (phi_2 - phi_i)``
    * two positive             -> the complement of the floating sub-triangle: ``1 - s_1 s_2`` with
        ``s_i = phi_0 / (phi_0 - phi_i)``

    No sigmoid, no width, no tuned parameter. It is bitwise the boolean in the wholly grounded and
    wholly floating cases by construction, so the hard-limit requirement holds exactly.

    It is a class change: the area fraction is continuous in the nodal values, so it turns the GLP
    staircase into a kink (J continuous, dJ jumping one-sidedly, FD-visible at ordinary steps with
    bounded error).

    Second derivatives still kink: the formula switches branch when the cut changes topology (a
    nodal ``phi`` crossing zero, sub-triangle <-> quadrilateral). ``d(frac)`` is continuous across
    that switch but ``d2(frac)`` is not. If Hessian-vector products need C1 there, that measure-zero
    transition is where a spline would enter, at second order.

    ``eps`` is a strict-inequality nudge for tie-breaking only, default 0.0; it is not a smoothing
    width and must not be used as one.

    Args:
        phi_nodes: ``(..., 3)`` nodal flotation values, grounded where positive.
        eps: A tie-breaking nudge on the strict inequalities.

    Returns:
        The grounded area fraction per triangle.
    """
    phi = jnp.sort(jnp.asarray(phi_nodes), axis=-1)
    p0, p1, p2 = phi[..., 0], phi[..., 1], phi[..., 2]

    def _safe(num: "jax.Array", den: "jax.Array") -> "jax.Array":
        # The where-NaN trap: guard the denominator, not just the selected value. The test is
        # ``!= 0``, not ``> 0``: in the two-positive branch the denominator ``phi_0 - phi_i`` is
        # negative (phi_0 <= 0 < phi_i) and the ratio is still the correct positive edge parameter;
        # a ``> 0`` guard would zero that branch and return 1.0 for a partially floating element
        # (the closed-form value table has a two-positive row for this).
        ok = den != 0.0
        return jnp.where(ok, num / jnp.where(ok, den, 1.0), 0.0)

    # exactly one positive (the largest): a sub-triangle at that vertex
    one_pos = _safe(p2, p2 - p0) * _safe(p2, p2 - p1)
    # two positive: complement of the floating sub-triangle at the negative vertex
    two_pos = 1.0 - _safe(p0, p0 - p1) * _safe(p0, p0 - p2)

    frac = jnp.where(
        p0 > eps,
        jnp.ones_like(p0),
        jnp.where(
            p2 <= eps,
            jnp.zeros_like(p0),
            jnp.where(p1 <= eps, one_pos, two_pos),
        ),
    )
    return jnp.clip(frac, 0.0, 1.0)


def immersed_ratio(thickness: "jax.Array", surface: "jax.Array") -> "jax.Array":
    """Albany's computed immersed ratio at lateral QPs.

    Albany's computed immersed ratio at lateral QPs (``StokesFOLateralResid_Def.hpp:156-177``): the
    submerged fraction ``r = clip(1 − s/H, 0, 1)``, 0 where ``H ≤ 1e-8`` — the NaN-safe
    guarded-division form the FO kernel traces (gradients through the unselected branch stay
    finite).

    Args:
        thickness: The ice thickness per cell [m].
        surface: The upper surface elevation [m].

    Returns:
        The immersed ratio.
    """
    hq = jnp.asarray(thickness)
    sq = jnp.asarray(surface)
    return jnp.where(hq > 1e-8, jnp.clip(1 - sq / jnp.where(hq > 1e-8, hq, 1.0), 0.0, 1.0), 0.0)


def ocean_back_pressure(
    thickness: "jax.Array",
    surface: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    gravity: float,
) -> "jax.Array":
    """The depth-integrated lateral ocean back-pressure at a calving front.

    The depth-integrated lateral ocean back-pressure at a calving front
    (``StokesFOLateralResid_Def.hpp:156-177``): ``−½·g·H·(ρᵢ − ρ_o·r²)`` with r the
    :func:`immersed_ratio` — the normal traction magnitude the FO lateral BC integrates over margin
    quads. Flotation-geometry physics, placed here with the margin semantics.

    Args:
        thickness: The ice thickness per cell [m].
        surface: The upper surface elevation [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        gravity: The gravitational acceleration [m s^-2].

    Returns:
        The depth-integrated back-pressure.
    """
    hq = jnp.asarray(thickness)
    ratio = immersed_ratio(hq, surface)
    return -0.5 * gravity * hq * (rho_ice - rho_ocean * ratio**2)


def lower_surface(
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    floating: "np.ndarray | jax.Array | None" = None,
) -> "jax.Array":
    """Ice lower surface: flotation depth where floating, the bed elsewhere.

    ``mpas_li_advection.F:821-828``, reproduced exactly: floating ->
    ``sea_level - H * (rho_i/rho_o)``; else -> ``bed``.

    ``floating``: MALI's ``li_update_geometry`` takes the test from the cell mask's floating bit,
    which at an SSP-RK stage's solve is the step start's (``li_velocity_solve`` with
    ``updateMask = .false.``, ``mpas_li_velocity.F:337-340``) while ``H`` is the stage's; the caller
    holding such masks passes their bit, ``floating_cells(mask thickness, bed)``. None: the bit at
    ``thickness`` itself, which is what the mask holds at every state outside a stage.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The lower surface elevation per cell [m].
    """
    if floating is None:
        floating = floating_cells(
            thickness, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
        )
    return jnp.where(floating, sea_level - thickness * (rho_ice / rho_ocean), bed_topography)


def upper_surface(
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """Ice upper surface ``s = lowerSurface + H``.

    Ice upper surface ``s = lowerSurface + H`` (``mpas_li_advection.F:838``): the lapse rule's
    elevation (`parameterizations.surface`) and the level an altimetry set observes
    (`inversion.observations.upper_surface`).

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The upper surface elevation per cell [m].
    """
    h = jnp.asarray(thickness)
    return (
        lower_surface(h, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level)
        + h
    )


def bed_topography_from_grid(grid_path: str) -> np.ndarray:
    """``bedTopography`` at record 0, the static geometry every extent rule is written against.

    Read here, where the bed is used (flotation, the masks, `lower_surface`), so one reader holds
    MALI's variable name and record index.

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The bed elevation per cell [m].
    """
    with netCDF4.Dataset(grid_path) as ds:
        return np.asarray(ds["bedTopography"][0]).astype(np.float64)


def initial_ice_extent_from_grid(grid_path: str) -> "np.ndarray | None":
    """MALI's carried initial ice extent, ``cellMask`` bit 1.

    MALI's carried initial ice extent, ``cellMask`` bit 1 (``li_mask_ValueInitialIceExtent``), when
    the file has a ``cellMask``, else None.

    An initial-condition file has no ``cellMask``; the extent is then the file's own
    ``thickness > 0``, which is what `restore_calving_front_process` closes over and what MALI sets
    the bit from at initialisation (``mpas_li_mask.F:239``). A MALI restart file carries the bit
    from the original run's start, and its thickness is the checkpoint's: recomputing the extent
    from that thickness would turn every cell that retreated to zero since the run began into a
    removal target, removing ice MALI keeps. Returned as the boolean bit; the caller hands the
    restore law a 0/1 field, which the law's ``> 0`` test reads exactly as it reads a thickness.

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The initial extent bit per cell, or None.
    """
    with netCDF4.Dataset(grid_path) as ds:
        if "cellMask" not in ds.variables:
            return None
        return (np.asarray(ds["cellMask"][:]).squeeze().astype(np.int64) & MASK_INITIAL_EXTENT) != 0


def load_mask_adjacency(grid_path: str) -> MaskAdjacency:
    """Adjacency arrays from the MPAS grid file (file stores 0 for invalid).

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The adjacency.
    """
    with netCDF4.Dataset(grid_path) as ds:
        n_cells = ds.dimensions["nCells"].size
        n_edges_on_cell = ds["nEdgesOnCell"][:].filled(0)

        def pad(name: str) -> "np.ndarray":
            idx = ds[name][:].filled(0).astype(np.int64) - 1
            return np.where(idx < 0, n_cells, idx)

        return MaskAdjacency(
            n_cells=n_cells,
            n_edges_on_cell=n_edges_on_cell,
            cells_on_cell=pad("cellsOnCell"),
            cells_on_vertex=pad("cellsOnVertex"),
            cells_on_edge=pad("cellsOnEdge"),
        )


def or_last(a: np.ndarray) -> np.ndarray:
    """``a.any(axis=1)`` for a 2-D boolean array, as an unrolled column or.

    Bitwise identical, for an algebraic reason: boolean or is exact and associative, so no
    association order can change the answer. What changes is the loop numpy runs:
    ``logical_or.reduce`` over the last axis runs several times off its memory bound, where the
    unrolled or sits at it, and :func:`mali_masks` issues many of these per call.

    Args:
        a: The 2-D boolean array.

    Returns:
        Each row's or.
    """
    out = a[:, 0].copy()
    for j in range(1, a.shape[1]):
        np.logical_or(out, a[:, j], out=out)
    return out


def and_last(a: np.ndarray) -> np.ndarray:
    """``a.all(axis=1)`` — :func:`or_last`'s twin, same argument, same shape.

    Args:
        a: The 2-D boolean array.

    Returns:
        Each row's and.
    """
    out = a[:, 0].copy()
    for j in range(1, a.shape[1]):
        np.logical_and(out, a[:, j], out=out)
    return out


def fed_tip_promoted(
    h: np.ndarray,
    h_nb: np.ndarray,
    dyn: np.ndarray,
    sentinel: np.ndarray,
    in_range: np.ndarray,
    neigh: np.ndarray,
) -> np.ndarray:
    """The fed-tip rule's fixed point: which sentinel cells it promotes to the dynamic set.

    ``sentinel`` are the cells MALI demotes by the 1e36 sentinel (`mpas_li_mask.F:401`: a floating
    margin cell beside open ocean with no iced non-margin neighbour, thick enough to be dynamic),
    ``dyn`` MALI's dynamic set, ``h_nb`` the neighbour thickness gather and ``in_range`` / ``neigh``
    MALI's unguarded neighbour loop (the pad slot reads not-dynamic). A sentinel cell takes its
    thinnest dynamic ice neighbour as the reference in MALI's own test: it is promoted unless
    ``h < 0.95 * reference``, the negation of `mpas_li_mask.F:411` exactly, and with no dynamic
    neighbour the reference stays 1e36 and MALI's demotion stands. A promotion makes the cell a
    dynamic neighbour of the next, so the rule runs to a fixed point: promotions only add (the
    reference can only fall as the set grows), so the result is the least fixed point above MALI's
    set and does not depend on cell order; two adjacent tips cannot leave one fed with no ceiling.
    No new parameter: the 0.95 is MALI's. With no sentinel cell it returns all False without a
    gather, which keeps the variant bitwise MALI's where it does not act.

    Args:
        h: The ice thickness per cell [m].
        h_nb: Each cell's neighbours' thickness [m].
        dyn: MALI's dynamic bit per cell.
        sentinel: The cells demoted by the sentinel.
        in_range: Whether each neighbour slot is in range.
        neigh: Each cell's neighbours.

    Returns:
        The promoted cells.
    """
    promoted = np.zeros_like(sentinel, dtype=bool)
    if not sentinel.any():
        return promoted
    dyn = dyn.copy()
    while True:
        ref = np.where(in_range & np.append(dyn, False)[neigh], h_nb, 1.0e36)
        ref_min = ref[:, 0].copy()
        for _j in range(1, ref.shape[1]):
            np.minimum(ref_min, ref[:, _j], out=ref_min)
        new = sentinel & ~promoted & ~(h < 0.95 * ref_min)
        if not new.any():
            return promoted
        promoted |= new
        dyn |= new


def mali_masks(
    adj: MaskAdjacency,
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    dynamic_thickness: float,
    dirichlet_mask: "np.ndarray | None" = None,
    initial_extent: "jax.Array | None" = None,
    fed_tip: bool = False,
    solve_exclude: "np.ndarray | None" = None,
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """MALI's cell/vertex/edge masks, reproduced stage for stage from ``li_calculate_mask``.

    MALI's cell/vertex/edge masks, reproduced stage for stage from ``li_calculate_mask``
    (``mpas_li_mask.F``) for the HO (FO) solver path.

    Two declared variants, both off by default, each bitwise MALI's where it does not act:

    * ``fed_tip``, the fed-tip rule (FO mode ``fed_tip_rule``). MALI's demotion compares a floating
      margin cell beside open ocean with its thinnest non-margin iced neighbour, and a cell with
      none reads the running minimum's starting value, 1e36 (``mpas_li_mask.F:401``): the test is
      then always true and the cell is demoted at any thickness while it floats, so ice flows in
      from a dynamic neighbour and never out (the tip ratchet). Under the rule such a sentinel cell
      takes its thinnest dynamic ice neighbour as the reference in MALI's own 0.95 test
      (:func:`_fed_tip_dynamic`); with no dynamic neighbour MALI's demotion stands (the cell cannot
      receive ice: all its edges are non-dynamic). Evaluated to a fixed point over the dynamic set;
      promotions only add, so the set does not depend on cell order.
    * ``solve_exclude``, the free-component rule's mask for the solve (FO mode
      ``free_component_rule``): cells whose dynamic bit is cleared before the derived stages, so the
      masks handed to the FEM construction leave them out. The caller decides which
      (`free_components.free_fe_components`); the cell mask the rest of the model reads is
      computed without
      it: the component leaves the velocity solve, not ``cellMask``.

    Host-side integer fields (nondifferentiable by nature; evaluated at the linearization point per
    the piecewise-constant convention). ``initial_extent`` (bit 1) is history MALI carries from
    initialization; pass it when bit-1 fidelity matters. ``dirichlet_mask`` is
    ``(n_cells, n_iface_levels)`` ints; None means no Dirichlet conditions (the MISMIP special case
    then never fires). Returns int32 ``(cell_mask, vertex_mask, edge_mask)``.

    The stage order is MALI's and matters: each stage reads the mask word the previous stages have
    written, which is why the per-bit booleans below are threaded forward explicitly (``margin``,
    ``dyn``) instead of being re-extracted from ``cell``. They are the same
    bits: each `_bit` write is the only writer of its bit, so ``_has_bit(cell, B)`` at any later
    point is exactly the boolean carried here.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        dynamic_thickness: MALI's ``config_dynamic_thickness`` [m].
        dirichlet_mask: The Dirichlet bit per cell and interface, or None.
        initial_extent: MALI's initial extent bit per cell, or None.
        fed_tip: Whether the fed-tip rule promotes sentinel cells.
        solve_exclude: The cells left out of the solve's masks, or None.

    Returns:
        The cell, vertex and edge masks, int32.
    """
    cell = _mali_cell_mask(
        adj,
        np.asarray(thickness, dtype=np.float64),
        np.asarray(bed_topography, dtype=np.float64),
        (rho_ice / rho_ocean, sea_level, dynamic_thickness),
        initial_extent,
        fed_tip,
        solve_exclude,
    )
    p = np.append(cell, np.int32(0))
    return cell, _mali_vertex_mask(adj, p, dirichlet_mask), _mali_edge_mask(adj, p)


def _has_bit(mask_p: "np.ndarray", bit: int) -> "np.ndarray":
    return (mask_p & bit) != 0


def _bit(cond: "np.ndarray", b: int) -> "np.ndarray":
    """A bit where a condition holds, in int32.

    Args:
        cond: The condition.
        b: The bit.

    Returns:
        The bit where the condition holds.
    """
    return np.where(cond, np.int32(b), np.int32(0))


def _on_slots(flags: np.ndarray, neigh: np.ndarray) -> np.ndarray:
    """A per-cell boolean on the neighbour slots, pad included.

    The pad slot reads False, which is what ``_has_bit(p[neigh], B)`` gives for the pad's mask word
    0: MALI's unguarded neighbour reads. A bool gather in place of an int32 gather and a mask test.

    Args:
        flags: A per-cell boolean.
        neigh: The neighbour table, pad slot ``n_cells``.

    Returns:
        It on each neighbour slot.
    """
    return np.append(flags, False)[neigh]


def _mali_cell_mask(
    adj: MaskAdjacency,
    h: np.ndarray,
    bed: np.ndarray,
    constants: tuple[float, float, float],
    initial_extent: "jax.Array | None",
    fed_tip: bool,
    solve_exclude: "np.ndarray | None",
) -> np.ndarray:
    """`mali_masks`' cell stages, in MALI's order.

    Args:
        adj: The mesh's mask adjacency.
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        constants: The ratio of the ice and ocean densities, the sea level [m] and the dynamic
            thickness [m].
        initial_extent: The initial extent's bit per cell, or None.
        fed_tip: Whether the fed-tip rule acts.
        solve_exclude: The free-component rule's cells, or None.

    Returns:
        The cell mask, int32.
    """
    density_ratio, sea_level, dynamic_thickness = constants
    # Per-cell neighbor slot validity: Fortran loops run j = 1..nEdgesOnCell(i);
    # guarded loops additionally skip neighbors == nCells+1 (the pad slot).
    in_range = np.arange(adj.cells_on_cell.shape[1])[None, :] < adj.n_edges_on_cell[:, None]
    neigh = adj.cells_on_cell  # (n_cells, maxEdges), pad slot = n_cells
    neigh_valid = in_range & (neigh < adj.n_cells)

    cell = np.zeros(adj.n_cells, dtype=np.int32)
    if initial_extent is not None:
        cell |= np.where(np.asarray(initial_extent), MASK_INITIAL_EXTENT, 0).astype(np.int32)

    # Stage: ice, then flotation (ice thin enough to float).
    ice = h > 0.0
    cell |= _bit(ice, MASK_ICE)
    floating = ice & (density_ratio * h <= (sea_level - bed))
    cell |= _bit(floating, MASK_FLOATING)

    # Stage: margin, an ice cell with at least one non-ice valid neighbour.
    nb_ice = _on_slots(ice, neigh)
    margin = ice & or_last(neigh_valid & ~nb_ice)
    cell |= _bit(margin, MASK_MARGIN)

    # Stage: dynamic ice, then the floating-margin exclusion.
    dyn0 = h > dynamic_thickness
    cell |= _bit(dyn0, MASK_DYNAMIC_ICE)
    demote = _mali_demotion(
        h, bed, (neigh, in_range), (margin, floating, nb_ice, dyn0), sea_level, fed_tip
    )
    if solve_exclude is not None:
        # The free-component rule's solve mask (`mali_masks`): out of the dynamic set for the FEM
        # construction only; the caller's `cellMask` is computed without it
        demote = demote | (dyn0 & np.asarray(solve_exclude, dtype=bool))
    cell &= np.where(demote, ~np.int32(MASK_DYNAMIC_ICE), ~np.int32(0))
    # One spelling of the threshold: `test_every_boolean_gate_on_a_physical_field_is_registered`
    # counts gates by AST walk, and a second `h > dynamic_thickness` would read as an extra gate on
    # a registered function (and would be one, if the two drifted).
    dyn = dyn0 & ~demote

    # Stage: Albany-active cells (HO solvers: exactly the dynamic cells).
    cell |= _bit(dyn, MASK_ALBANY_ACTIVE)

    # Stage: dynamic margin, a dynamic cell with a non-dynamic valid neighbour.
    nb_dyn = _on_slots(dyn, neigh)
    cell |= _bit(dyn & or_last(neigh_valid & ~nb_dyn), MASK_DYNAMIC_MARGIN)

    # Stage: first cell beyond the active extent (unguarded reads, pad joins).
    cell |= _bit(~dyn & or_last(in_range & nb_dyn), MASK_ALBANY_MARGIN_NEIGHBOR)

    # Stage: grounding line — grounded ice with a dynamic floating neighbor
    # (unguarded reads), then domain boundary (a pad-slot neighbor in range).
    cell |= _bit(
        (ice & ~floating) & or_last(in_range & _on_slots(floating, neigh) & nb_dyn),
        MASK_GROUNDING_LINE,
    )
    cell |= _bit(or_last(in_range & (neigh == adj.n_cells)), MASK_DOMAIN_BOUNDARY)
    return cell


def _mali_demotion(
    h: np.ndarray,
    bed: np.ndarray,
    slots: tuple[np.ndarray, np.ndarray],
    stages: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sea_level: float,
    fed_tip: bool,
) -> np.ndarray:
    """The floating-margin exclusion: the dynamic cells MALI's demotion test takes out.

    A floating margin cell next to open ocean loses the dynamic bit if thinner than 0.95 times its
    thinnest non-margin iced neighbour. Unguarded neighbour reads in the source: the pad slot
    participates with thickness 0, bed 0 and mask 0.

    Args:
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        slots: The neighbour table and its in-range slots.
        stages: The margin, floating, iced-neighbour and dynamic booleans of the earlier stages.
        sea_level: The sea level [m].
        fed_tip: Whether the fed-tip rule acts.

    Returns:
        The demoted cells.
    """
    neigh, in_range = slots
    margin, floating, nb_ice, dyn0 = stages
    h_nb = np.append(h, 0.0)[neigh]  # one f64 gather, the function's most expensive
    nb_iced_non_margin = in_range & (h_nb > 0.0) & ~_on_slots(margin, neigh)
    thinnest = np.where(nb_iced_non_margin, h_nb, 1.0e36)
    thin_min = thinnest[:, 0].copy()
    for _j in range(1, thinnest.shape[1]):
        np.minimum(thin_min, thinnest[:, _j], out=thin_min)
    open_ocean_nb = or_last(in_range & (np.append(bed, 0.0)[neigh] < sea_level) & ~nb_ice)
    demote = margin & floating & open_ocean_nb & (h < 0.95 * thin_min)
    if fed_tip:
        # The fed-tip rule (`mali_masks`): the 1e36 sentinel cells take their thinnest dynamic ice
        # neighbour as the 0.95 test's reference, to the fixed point
        demote = demote & ~fed_tip_promoted(
            h, h_nb, dyn0 & ~demote, dyn0 & demote & ~or_last(nb_iced_non_margin), in_range, neigh
        )
    return demote


def _mali_vertex_mask(
    adj: MaskAdjacency, p: np.ndarray, dirichlet_mask: "np.ndarray | None"
) -> np.ndarray:
    """`mali_masks`' vertex stage: every read unguarded, the pad slot a mask word of 0.

    Args:
        adj: The mesh's mask adjacency.
        p: The cell mask with the pad slot's word appended.
        dirichlet_mask: The Dirichlet mask per cell and interface level, or None.

    Returns:
        The vertex mask, int32.
    """
    n = adj.n_cells
    cv = adj.cells_on_vertex  # (n_vertices, vertexDegree), pad slot = n
    vm = p[cv]
    vertex = np.zeros(cv.shape[0], dtype=np.int32)

    # One extraction per bit, reused.
    vm_ice = _has_bit(vm, MASK_ICE)
    vm_dyn = _has_bit(vm, MASK_DYNAMIC_ICE)
    vm_float = _has_bit(vm, MASK_FLOATING)

    has_ice, has_no_ice = or_last(vm_ice), or_last(~vm_ice)
    has_dyn, has_no_dyn = or_last(vm_dyn), or_last(~vm_dyn)
    vertex |= _bit(has_ice, MASK_ICE)
    vertex |= _bit(has_dyn, MASK_DYNAMIC_ICE)
    vertex |= _bit(or_last(vm_float), MASK_FLOATING)
    vertex |= _bit(or_last(vm_float & vm_dyn) & or_last(vm_ice & ~vm_float), MASK_GROUNDING_LINE)
    vertex |= _bit(has_ice & has_no_ice, MASK_MARGIN)
    vertex |= _bit(has_dyn & has_no_dyn, MASK_DYNAMIC_MARGIN)
    vertex |= _bit(or_last(_has_bit(vm, MASK_DOMAIN_BOUNDARY)), MASK_DOMAIN_BOUNDARY)

    # Albany re-loop: active iff any adjacent cell is active and the vertex has a
    # full set of valid cells (it then maps to a Delaunay triangle); plus the
    # MISMIP Dirichlet special case.
    valid_vertex = and_last(cv < n)
    active_v = or_last(_has_bit(vm, MASK_ALBANY_ACTIVE))
    vertex |= _bit(active_v & valid_vertex, MASK_ALBANY_ACTIVE)
    if dirichlet_mask is not None:
        vertex |= _bit(
            _mismip_vertices(dirichlet_mask, cv, vm, valid_vertex),
            MASK_ALBANY_ACTIVE | MASK_ALBANY_MARGIN_NEIGHBOR,
        )
    return vertex


def _mismip_vertices(
    dirichlet_mask: np.ndarray, cv: np.ndarray, vm: np.ndarray, valid_vertex: np.ndarray
) -> np.ndarray:
    """MALI's MISMIP Dirichlet special case: the vertices it makes active.

    Args:
        dirichlet_mask: The Dirichlet mask per cell and interface level.
        cv: Each vertex's cells, pad slot ``n_cells``.
        vm: Each vertex's cells' mask words.
        valid_vertex: Whether each vertex has a full set of valid cells.

    Returns:
        The vertices.
    """
    # The source checks levels 1..nVertInterfaces-1: basal-level Dirichlet
    # conditions are deliberately ignored (mpas_li_mask.F:292 comment).
    vm_dyn = _has_bit(vm, MASK_DYNAMIC_ICE)
    diri_p = np.append(or_last(np.asarray(dirichlet_mask)[:, :-1] > 0).astype(bool), False)
    diri = diri_p[cv]
    n_diri_dyn = (diri & vm_dyn).sum(axis=1)
    n_diri_nondyn = (diri & ~vm_dyn).sum(axis=1)
    n_extended = (~diri & _has_bit(vm, MASK_ALBANY_MARGIN_NEIGHBOR)).sum(axis=1)
    return (n_diri_dyn == 1) & (n_diri_nondyn == 1) & (n_extended == 1) & valid_vertex


def _mali_edge_mask(adj: MaskAdjacency, p: np.ndarray) -> np.ndarray:
    """`mali_masks`' edge stage: both reads unguarded, the pad slot a mask word of 0.

    Args:
        adj: The mesh's mask adjacency.
        p: The cell mask with the pad slot's word appended.

    Returns:
        The edge mask, int32.
    """
    em = p[adj.cells_on_edge]  # (n_edges, 2)
    edge = np.zeros(em.shape[0], dtype=np.int32)
    em_ice = _has_bit(em, MASK_ICE)
    em_dyn = _has_bit(em, MASK_DYNAMIC_ICE)
    em_float = _has_bit(em, MASK_FLOATING)
    e_has_ice, e_has_no_ice = or_last(em_ice), or_last(~em_ice)
    e_has_dyn = or_last(em_dyn)
    edge |= _bit(e_has_ice, MASK_ICE)
    edge |= _bit(e_has_dyn, MASK_DYNAMIC_ICE | MASK_ALBANY_ACTIVE)
    edge |= _bit(or_last(em_float), MASK_FLOATING)
    edge |= _bit(or_last(em_ice & ~em_float) & or_last(em_float & em_dyn), MASK_GROUNDING_LINE)
    edge |= _bit(e_has_ice & e_has_no_ice, MASK_MARGIN)
    e_has_no_dyn = or_last(~em_dyn)
    edge |= _bit(e_has_dyn & e_has_no_dyn, MASK_DYNAMIC_MARGIN)
    edge |= _bit(or_last(_has_bit(em, MASK_DOMAIN_BOUNDARY)), MASK_DOMAIN_BOUNDARY)
    return edge


def mali_masks_traced(
    adj: MaskAdjacency,
    thickness: "jax.Array",
    bed_topography: "jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float,
    dynamic_thickness: float,
    fed_tip: bool = False,
) -> "tuple[jax.Array, jax.Array]":
    """:func:`mali_masks`' cell and edge masks from traced fields.

    :func:`mali_masks`' cell and edge masks from traced fields (the front ablation reads MALI's
    whole mask words inside the step): the one transcription, read on the host through a callback.
    The masks are piecewise constant, so the inputs are cut from every derivative and the outputs
    carry none. Returns int32 ``(cell_mask, edge_mask)``.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        dynamic_thickness: MALI's ``config_dynamic_thickness`` [m].
        fed_tip: Whether the fed-tip rule promotes sentinel cells.

    Returns:
        The cell and edge masks.
    """
    n_edges = int(np.asarray(adj.cells_on_edge).shape[0])

    def host(h: "np.ndarray", b: "np.ndarray") -> "tuple[np.ndarray, np.ndarray]":
        c, _v, e = mali_masks(
            adj,
            np.asarray(h),
            np.asarray(b),
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            dynamic_thickness=dynamic_thickness,
            fed_tip=fed_tip,
        )
        return np.asarray(c, np.int32), np.asarray(e, np.int32)

    spec = (
        jax.ShapeDtypeStruct((adj.n_cells,), jnp.int32),
        jax.ShapeDtypeStruct((n_edges,), jnp.int32),
    )
    return jax.pure_callback(
        host,
        spec,
        jax.lax.stop_gradient(jnp.asarray(thickness, jnp.float64)),
        jax.lax.stop_gradient(jnp.asarray(bed_topography, jnp.float64)),
    )


# ---- marine margin extension (calving-front physics) -------------------------
#
# This is the calving-front closure: a nonlinear state-derived field whose H-dependence has to be
# traced for gradients to be right.
#
# At a marine ice front the last iced cell abuts open ocean, but the FEM mesh extends one cell
# beyond the dynamic mask, so the solver needs a thickness and a surface elevation at cells that
# physically have no ice. MALI fabricates them by extending the fields outward from the calving
# front: each such cell copies the adjacent dynamic cell with the lowest surface elevation, then
# clamps the result so the extended column cannot be unphysically thick or afloat
# (``Interface_velocity_solver.cpp:1186-1271``, ``importFields``).
#
# The extension makes the solver's fields at those cells a function of a neighbour's H. Albany
# differentiates with respect to the thickness it was handed, so its gradient at an extended cell is
# d/dH of the source cell; discarding it (zeroing every non-dynamic cell) undercounts the source
# cell's sensitivity at the margin.
#
# :func:`marine_extension_map` picks the source cells at the linearization point (an integer
# selection, piecewise constant like the masks), and :func:`extended_margin_fields` is a
# differentiable function of thickness, so the transpose comes from autodiff rather than
# hand-written chain factors. Non-marine margins extend to a constant (eps) instead and carry no
# gradient; only marine ones route sensitivity.


class MarineExtension(NamedTuple):
    """Which cells MALI extends the calving-front fields into, and from where.

    ``target`` are non-dynamic cells inside the FEM mesh whose bed is below sea
    level; ``source[k]`` is the dynamic neighbour whose fields ``target[k]``
    copies. Both are 0-based MPAS cell indices; empty arrays mean the fixture has
    no marine margin (the dome), in which case nothing routes.
    """

    target: np.ndarray
    source: np.ndarray


def marine_extension_fraction(
    adj: MaskAdjacency,
    cell_fraction: "ArrayLike",
    bed_topography: "ArrayLike",
    *,
    bed_smoothing: bool = False,
    width: "float | ArrayLike | None" = None,
) -> "jax.Array":
    """The dynamic half of the marine-extension membership as a fraction.

        extended_frac = (1 - dyn_frac) * max_neighbours(dyn_frac) * 1[bed < 0]

    ``MASK_ALBANY_MARGIN_NEIGHBOR`` is ``~ACTIVE & any_neighbour(ACTIVE)`` with
    ``ACTIVE == DYNAMIC`` (:func:`mali_masks`), so not -> 1 - x and or -> max on the same cell
    fraction every other consumer uses: no new kernel, no new width. Exact at boolean input
    (asserted against :func:`marine_extension_map`'s own membership).

    The ``bed < 0`` factor is hard by default, with a bed-space ramp built: it is a bed-space
    threshold, not one of ``config_dynamic_thickness``'s consumers, and
    ``tests/unit/test_velocity_inputs.py`` characterises its blindness on a coherent bed step (the
    derivative through the default is exactly zero while the realised membership flips).
    ``bed_smoothing=True`` selects the smooth factor ``compact_ramp(-bed, w_bed)`` with the width
    derived in bed's own units, ``w_bed = |grad bed| * Dx`` per cell (the largest neighbour bed
    difference, the change-of-variables Jacobian), and no domain clip, because bed has no
    admissibility wall the way ``h = 0`` does. Where the bed is locally uniform ``w_bed -> 0`` and
    the ramp is the strict ``bed < 0`` (ties read 0, `compact_ramp`'s own array-width hard limit).
    The argument is the law's capability, not yet a declared variant: this function has no
    production consumer, and its registration (selector, default-identity driver, round trips,
    refusal) belongs with the commit that wires the extension weight.

    Pad slots read fraction 0 (they cannot promote a margin), mirroring the boolean rule's
    ``neigh < n`` guard.

    Args:
        adj: The mesh's mask adjacency.
        cell_fraction: The dynamic fraction per cell.
        bed_topography: The bed elevation per cell [m].
        bed_smoothing: Whether the marine bed test is smoothed.
        width: The bed test's smoothing width, or None.

    Returns:
        The extended fraction per cell.
    """
    frac = jnp.asarray(cell_fraction, dtype=jnp.float64)
    frac_p = jnp.append(frac, 0.0)
    neigh = jnp.asarray(adj.cells_on_cell)
    in_range = jnp.arange(neigh.shape[1])[None, :] < jnp.asarray(adj.n_edges_on_cell)[:, None]
    valid = in_range & (neigh < adj.n_cells)
    nb_max = jnp.max(jnp.where(valid, frac_p[neigh], 0.0), axis=1)
    bed = jnp.asarray(bed_topography, dtype=jnp.float64)
    if not bed_smoothing:
        marine = bed < 0.0
        return jnp.where(marine, (1.0 - frac) * nb_max, 0.0)
    bed_p = jnp.append(bed, 0.0)
    w_bed = jnp.max(jnp.where(valid, jnp.abs(bed_p[neigh] - bed[:, None]), 0.0), axis=1)
    if width is not None:
        w_bed = jnp.broadcast_to(jnp.asarray(width, dtype=w_bed.dtype), w_bed.shape)
    return (1.0 - frac) * nb_max * compact_ramp(-bed, w_bed)


def marine_extension_map(
    adj: MaskAdjacency,
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray",
    cell_mask: "np.ndarray",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    floating: "np.ndarray | jax.Array | None" = None,
) -> MarineExtension:
    """MALI's marine boundary extension map: each extended cell's front source.

    MALI's ``marineBdyExtensionMap``: the calving-front source for each extended cell
    (``Interface_velocity_solver.cpp:1189-1234``). ``floating``: :func:`lower_surface`'s.

    A cell is extended when it is in the FEM mesh but not dynamic ice, MALI's
    ``!isDynamicIceVertex``, which is exactly the ``ALBANY_MARGIN_NEIGHBOR`` bit :func:`mali_masks`
    derives. Marine means ``bed < 0`` (the source tests the bed against zero, not against
    ``sea_level``). The source is the neighbouring dynamic cell with the lowest surface elevation
    ``lowerSurface + H``; ties go to the lowest local neighbour slot, as the source's strict ``<``
    comparison does while scanning edges in order.

    An integer selection evaluated at the linearization point, so it is host-side numpy; the
    differentiable part is :func:`extended_margin_fields`.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The extension map.
    """
    cell_mask = np.asarray(cell_mask, dtype=np.int64)
    bed = np.asarray(bed_topography, dtype=np.float64)
    h = np.asarray(thickness, dtype=np.float64)

    extended = ((cell_mask & MASK_ALBANY_MARGIN_NEIGHBOR) != 0) & (bed < 0.0)
    if not extended.any():
        empty = np.zeros(0, dtype=np.int64)
        return MarineExtension(target=empty, source=empty)

    lower = np.asarray(
        lower_surface(
            h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level, floating=floating
        )
    )
    elev_p = np.append(lower + h, np.inf)  # pad slot never wins the minimum
    dynamic_p = np.append((cell_mask & MASK_DYNAMIC_ICE) != 0, False)

    neigh = adj.cells_on_cell
    in_range = np.arange(neigh.shape[1])[None, :] < adj.n_edges_on_cell[:, None]
    eligible = in_range & (neigh < adj.n_cells) & dynamic_p[neigh]
    # argmin over eligible slots; +inf elsewhere so ties resolve to the lowest slot.
    scored = np.where(eligible, elev_p[neigh], np.inf)
    slot = np.argmin(scored, axis=1)
    found = eligible.any(axis=1)

    target = np.flatnonzero(extended & found)
    return MarineExtension(target=target, source=neigh[target, slot[target]].astype(np.int64))


def extended_margin_fields(
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    extension: MarineExtension,
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    eps: float = MIN_THICKNESS_M,
    elevation_path: str = "traced",
    floating: "np.ndarray | jax.Array | None" = None,
) -> "tuple[jax.Array, jax.Array]":
    """The thickness and surface elevation MALI hands the solver at extended calving-front cells.

    The thickness and surface elevation MALI hands the solver at extended calving-front cells
    (``Interface_velocity_solver.cpp:1248-1271``). ``floating``: :func:`lower_surface`'s.

    ``elevation_path`` is a declared config variant: ``"traced"`` is our own complete chain and the
    default; ``"severed"`` reproduces MALI's omission: Albany registers ``ice_thickness`` and not
    ``surface_height``, so the elevation cotangent never crosses the seam. The elevation path is a
    tenth of the thickness and bed gradient norms on a regional case, carried on the cells next to
    the targets and exactly 0 on the targets themselves (severing target elevation moves the
    gradient at the sources). Severing the thickness output instead, or both, does not model MALI's
    omission (the two paths partly cancel), so neither is offered.

    Measuring it needs a fresh context per arm: the gradient sweep is jit-cached, so flipping the
    variant between two adjoints on the same backend returns the first arm's compiled executable
    (``test_the_jitted_sweep_carries_no_state_in_its_constants``).

    ``eps`` is the interface's ``minThickness = 1e-3`` km, 1.0 in these (MALI-metre) units
    (``Interface_velocity_solver.cpp:49``): an extension target whose clamped source thickness lands
    below 1 m takes the constant branch, as the interface hands Albany. The band is empty at
    ``config_dynamic_thickness = 10`` (``test_extension_clamp_is_one_metre_and_kills_the_gradient``
    has the derivation) and live below about 8.7 m.

    Differentiable in ``thickness`` through the source cells: ``d elev/dH`` is ``1 - rho_i/rho_o``
    for a floating source and ``1`` for a grounded one (flotation enters via :func:`lower_surface`),
    and the two clamps select which branch carries the derivative. Reproduced in order:

        elev  = lowerSurface[src] + H[src]
        thick = H[src]
        thick = min(thick, elev - bed[target])       # cannot pierce its own bed
        thick = min(thick, rho_o/(rho_o - rho_i) * elev)   # cannot exceed flotation

    then, where ``thick < eps``, both fall back to constants (no gradient). Returns
    ``(thick, elev)`` on ``extension.target``, in MALI's units; the interface's ``unit_length``
    scaling is a constant and irrelevant to the transpose.

    Args:
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        extension: The marine extension map (``marine_extension_map``).
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        eps: MALI's margin nudge [m].
        elevation_path: ``'traced'`` or ``'severed'``.
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The extended thickness and surface elevation per cell.

    Raises:
        ValueError: If ``elevation_path`` is not one of its values.
    """
    src, tgt = extension.source, extension.target
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    lower = lower_surface(
        h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level, floating=floating
    )

    if elevation_path not in ("traced", "severed"):
        raise ValueError(
            f"unsupported elevation_path {elevation_path!r} — 'traced' (the default, our "
            "own complete chain) or 'severed' (MALI's unregistered-surface_height "
            "omission, reproduced for measurement)"
        )
    elev = lower[src] + h[src]
    return _front_columns(
        h[src],
        elev,
        bed,
        tgt,
        (rho_ice, rho_ocean, eps),
        sever=elevation_path == "severed",
    )


def _front_columns(
    thick: "jax.Array",
    elev: "jax.Array",
    bed: "jax.Array",
    tgt: "ArrayLike",
    constants: tuple[float, float, float],
    *,
    sever: bool = False,
) -> "tuple[jax.Array, jax.Array]":
    """MALI's clamps on an extended cell's thickness and elevation, and the thin-column floor.

    Args:
        thick: The source's thickness at each target [m].
        elev: The source's surface elevation at each target [m].
        bed: The bed elevation per cell [m].
        tgt: The extended cells.
        constants: The ice and ocean densities [kg m^-3] and the minimum thickness [m].
        sever: Whether the elevation carries no derivative, the ``severed`` variant of
            `extended_margin_fields`.

    Returns:
        The thickness and the surface elevation at each target [m].
    """
    rho_ice, rho_ocean, eps = constants
    thick = jnp.minimum(thick, elev - bed[tgt])
    thick = jnp.minimum(thick, (rho_ocean / (rho_ocean - rho_ice)) * elev)

    thin = thick < eps
    elev_floor = jnp.maximum(bed[tgt] + eps, (1.0 - rho_ice / rho_ocean) * eps)
    if sever:
        # The declared variant: reproduce MALI's omission on our side so it can be measured. Albany
        # registers ``ice_thickness`` and not ``surface_height``, so no elevation cotangent crosses
        # the seam; the thickness path does route. The omission is the elevation half alone, so this
        # variant severs `elev` only, a model of MALI rather than of no extension.
        elev = jax.lax.stop_gradient(elev)
        elev_floor = jax.lax.stop_gradient(elev_floor)
    return (
        jnp.where(thin, eps, thick),
        jnp.where(thin, elev_floor, elev),
    )


def route_marine_extension_gradient(
    grad: "jax.Array",
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    extension: MarineExtension,
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    eps: float = MIN_THICKNESS_M,
) -> "np.ndarray":
    """Move each extended calving-front cell's thickness gradient to its source.

    The transpose of :func:`extended_margin_fields`, taken by autodiff. ``grad`` is the solver's
    per-cell reduced gradient already in per-m units; the entries on ``extension.target`` are
    ``dJ/d(extended thickness)``, which by the extension is a derivative with respect to the source
    cell's H, so they are pushed there and the target entries left for the caller's non-dynamic mask
    to clear.

    Only the thickness path routes. Albany registers ``ice_thickness`` and not ``surface_height``,
    so no elevation cotangent comes back across the seam; floating and grounding-line cells are
    exact, which they could not be if the flotation surface were an independent input rather than
    something Albany reconstructs from thickness.

    Args:
        grad: The per-cell reduced gradient.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        extension: The marine extension map (``marine_extension_map``).
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        eps: MALI's margin nudge [m].

    Returns:
        The gradient, its extended entries moved to their sources.
    """
    g = np.array(grad, dtype=np.float64, copy=True)
    if extension.target.size == 0:
        return g

    def extended_thickness(h: "np.ndarray | jax.Array") -> "jax.Array":
        thick, _ = extended_margin_fields(
            h,
            bed_topography,
            extension,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            eps=eps,
        )
        return thick

    # Force f64 locally rather than inheriting the caller's jax config: this runs on the adjoint's
    # return path for every backend caller, and in f32 the routed term loses about 8 digits.
    with jax.enable_x64():
        _, vjp = jax.vjp(extended_thickness, jnp.asarray(thickness, dtype=jnp.float64))
        (contribution,) = vjp(jnp.asarray(g[extension.target], dtype=jnp.float64))
    return g + np.asarray(contribution, dtype=np.float64)


class FemGeometrySelection(NamedTuple):
    """Which branch of :func:`fem_geometry_columns` each cell takes, at one linearization point.

    The marine-extension routing, the orphaned marine cells (no dynamic neighbour), and the
    non-marine margin cells.

    Integer and boolean selections, host-side numpy, carrying no derivative as the interface's own
    branches do. Separate so the adjoint can hold the branch structure fixed (the linearization
    point's own) while the field values stay traced; the forward's argmin cannot be recomputed from
    a tracer.
    """

    extension: "MarineExtension"
    orphan: np.ndarray
    nonmarine: np.ndarray
    #: the floating bit the lower surface takes (:func:`lower_surface`'s ``floating``): an SSP-RK
    #: stage's, held at the step's start; ``None`` at every other state
    floating: np.ndarray | None = None


def fem_geometry_selection(
    adj: MaskAdjacency,
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    cell_mask: "ArrayLike",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    floating: "np.ndarray | jax.Array | None" = None,
) -> FemGeometrySelection:
    """:class:`FemGeometrySelection` at a state.

    The branch half of :func:`fem_geometry_columns`, hoisted so both halves have one home.
    ``floating``: :func:`lower_surface`'s, carried on the selection so the columns read the same
    bit.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The selection.
    """
    mask = np.asarray(cell_mask, dtype=np.int64)
    bed_np = np.asarray(bed_topography, dtype=np.float64)
    ext = marine_extension_map(
        adj,
        thickness,
        bed_np,
        mask,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
        sea_level=sea_level,
        floating=floating,
    )
    margin = (mask & MASK_ALBANY_MARGIN_NEIGHBOR) != 0
    bed_neg = bed_np < 0.0
    routed = np.zeros(mask.size, dtype=bool)
    routed[np.asarray(ext.target)] = True
    extra = {}
    if floating is not None:
        extra["floating"] = np.asarray(floating, dtype=bool)
    return FemGeometrySelection(
        extension=ext,
        orphan=margin & bed_neg & ~routed,  # marine, no dynamic neighbour
        nonmarine=margin & ~bed_neg,
        **extra,
    )


def marine_extension_softmin_fields(
    adj: MaskAdjacency,
    thickness: "jax.Array",
    bed_topography: "jax.Array",
    extension: MarineExtension,
    cell_mask: "ArrayLike",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    eps: float = MIN_THICKNESS_M,
    width: "float | ArrayLike | None" = None,
) -> "tuple[jax.Array, jax.Array]":
    """The marine-extension source selection as a softmin, a declared variant.

    The marine-extension source selection as a compact softmin, a declared variant of
    :func:`extended_margin_fields` (the hard argmin stays the default, bitwise untouched).

    The form:

    * the blindness is that the extended cell's fields depend on the selected neighbour alone, so
        the fix makes them depend on all eligible neighbours, weighted;
    * the weight is the projection kernel (:func:`compact_ramp`) of the score gap, compact, so a
        neighbour more than one width above the minimum carries exactly zero (the softmax's
        unbounded tail is what the projection method rules out);
    * the width is derived, in the score's own units: the elevation's change across one mesh spacing
        at the candidate sources (:func:`projection_width`'s construction on the score's field),
        maxed over the eligible slots. A target whose width reads 0 takes the hard argmin;
    * eligibility (dynamic membership) stays hard: it is `config_dynamic_thickness`'s threshold and
        rides its own variant; smoothing it here would fold two thresholds.

    The clamps are :func:`extended_margin_fields`' own, applied to the weighted values, so at the
    hard limit (one-hot weights at the argmin, ties to the lowest slot as the map's strict ``<``)
    the outputs are identical. Returns ``(thick, elev)`` on ``extension.target``, MALI units.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        extension: The marine extension map (``marine_extension_map``).
        cell_mask: MALI's cell mask words.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        eps: MALI's margin nudge [m].
        width: The softmin's width.

    Returns:
        The extended thickness and surface elevation per cell.
    """
    h = jnp.asarray(thickness, dtype=jnp.float64)
    bed_arr = jnp.asarray(bed_topography, dtype=jnp.float64)
    elev_all = (
        lower_surface(h, bed_arr, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level) + h
    )
    elev_p = jnp.append(elev_all, jnp.inf)
    h_p = jnp.append(h, 0.0)
    neigh, eligible = _softmin_eligible(adj, extension.target, cell_mask)

    s = jnp.where(eligible, elev_p[neigh], jnp.inf)
    m = jnp.min(s, axis=1)
    w = _softmin_width(adj, elev_all, neigh, eligible)
    if width is not None:
        w = jnp.broadcast_to(jnp.asarray(width, dtype=w.dtype), w.shape)
    # compact softmin: rho((m + w/2 - s_i) / w) — 1 at the minimum, exactly 0
    # one width above it. Inf scores (ineligible) read exactly 0 by compact
    # support; the subtraction is guarded so no inf - inf forms.
    gap = jnp.where(eligible, m[:, None] + 0.5 * w[:, None] - s, -1.0)
    raw = jnp.where(eligible, compact_ramp(gap, jnp.broadcast_to(w[:, None], gap.shape)), 0.0)
    weights = _normalised_weights(raw, s)

    elev_t = jnp.sum(weights * jnp.where(eligible, elev_p[neigh], 0.0), axis=1)
    thick_t = jnp.sum(weights * jnp.where(eligible, h_p[neigh], 0.0), axis=1)
    return _front_columns(
        thick_t, elev_t, bed_arr, jnp.asarray(extension.target), (rho_ice, rho_ocean, eps)
    )


def _softmin_eligible(
    adj: MaskAdjacency, tgt: "ArrayLike", cell_mask: "ArrayLike"
) -> "tuple[jax.Array, jax.Array]":
    """The softmin's candidate sources: each target's neighbours, and which are dynamic cells.

    Eligibility is mask-valued and carries no derivative, but it is computed with JAX ops, not host
    ones: ``cell_mask`` is concrete on the forward (the backend's Python sees concrete arrays behind
    the seam's ``pure_callback``) and traced in the adjoint, where ``head._sweep`` takes ``cell_m``
    as a traced argument so one executable serves every state, and a host read of it would raise.
    Integer and boolean ops carry no cotangent, so eligibility stays hard by construction, and the
    forward is bitwise (the same integer and, the same gather, the same order).

    Args:
        adj: The mesh's mask adjacency.
        tgt: The extended cells.
        cell_mask: The cell mask.

    Returns:
        Each target's neighbour slots and whether each is an eligible source.
    """
    cm = jnp.asarray(cell_mask, dtype=jnp.int64)
    dynamic_p = jnp.append((cm & MASK_DYNAMIC_ICE) != 0, False)
    # `tgt` is concrete on the forward and traced in the adjoint (`sel_` is a traced argument of
    # `_sweep` for the same one-executable reason), so the stencil gather is a JAX gather. Topology
    # stays host-owned; only the indexing moves.
    tgt_j = jnp.asarray(tgt)
    coc = jnp.asarray(adj.cells_on_cell)
    neigh = coc[tgt_j]
    in_range = jnp.arange(coc.shape[1])[None, :] < jnp.asarray(adj.n_edges_on_cell)[tgt_j][:, None]
    return neigh, in_range & (neigh < adj.n_cells) & dynamic_p[neigh]


def _softmin_width(
    adj: MaskAdjacency, elev_all: "jax.Array", neigh: "jax.Array", eligible: "jax.Array"
) -> "jax.Array":
    """The softmin's derived width: the score's own change-of-variables Jacobian.

    The elevation's variation across one mesh spacing at the candidate sources
    (`projection_width`'s construction on the score's field), maxed over the eligible slots. Not
    the eligible scores' spread: that puts the runner-up exactly at the support edge by construction
    (weight and slope both 0), so a two-candidate target would be degenerate by definition.

    Args:
        adj: The mesh's mask adjacency.
        elev_all: The surface elevation per cell [m].
        neigh: Each target's neighbour slots.
        eligible: Whether each slot is an eligible source.

    Returns:
        The width per target [m].
    """
    all_neigh, all_in_range = adj.slots()
    all_valid = all_in_range & (all_neigh < adj.n_cells)
    elev_pad0 = jnp.append(elev_all, 0.0)
    jac_s = jnp.max(
        jnp.where(all_valid, jnp.abs(elev_pad0[all_neigh] - elev_all[:, None]), 0.0), axis=1
    )
    jac_p = jnp.append(jac_s, 0.0)
    return jnp.max(jnp.where(eligible, jac_p[neigh], 0.0), axis=1)


def _normalised_weights(raw: "jax.Array", s: "jax.Array") -> "jax.Array":
    """The softmin's kernel weights normalised over each target's slots.

    Where the kernel degenerates (``w = 0`` makes `compact_ramp` a strict step, which reads 0 at the
    minimum itself) the weights are the argmin's one-hot, ties to the lowest slot exactly as
    `marine_extension_map`'s strict ``<``.

    Args:
        raw: The kernel's weight per slot.
        s: The score per slot [m].

    Returns:
        The weights per slot.
    """
    total = jnp.sum(raw, axis=1)
    live = total > 0.0
    weights = jnp.where(live[:, None], raw / jnp.where(live[:, None], total[:, None], 1.0), 0.0)
    slot = jnp.argmin(s, axis=1)
    onehot = jax.nn.one_hot(slot, s.shape[1], dtype=jnp.float64)
    return jnp.where(live[:, None], weights, onehot)


def fem_geometry_columns(
    adj: MaskAdjacency,
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    cell_mask: "ArrayLike",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    eps_km: float = MIN_THICKNESS_M / 1000.0,
    selection: FemGeometrySelection | None = None,
    extension_softmin: bool = False,
    floating: "np.ndarray | jax.Array | None" = None,
) -> tuple:
    """The per-cell thickness and elevation columns MALI hands the FEM extrusion.

    The per-cell (thickness, elevation) columns MALI hands the FEM extrusion, in the interface's km
    units: ``importFields`` (``Interface_velocity_solver.cpp:1140-1271``) end to end:

    1. base (every FEM vertex): ``thick = max(H/1000, eps)``, ``elev = lowerSurface/1000 + thick``;
       the floored thickness enters the elevation (:1143-1145);
    2. non-dynamic FEM cells (``MASK_ALBANY_MARGIN_NEIGHBOR``): marine (``bed < 0``) with a dynamic
       neighbour → the :func:`extended_margin_fields` copy-and-clamp (in metres there, so the branch
       values here differ from a pure-km mirror by division ulps, which the gate's derived tolerance
       carries); marine with no dynamic neighbour → ``thick = 3·eps`` floating (:1235-1238);
       non-marine → ``thick = eps``, ``elev = bed + eps`` (:1240-1244).

    Traced in (thickness, bed) through the marine-extension branch, the path
    :func:`route_marine_extension_gradient` transposes; the constant branches carry no gradient, as
    the interface's do. Returns ``(thick_km, elev_km)`` as (n_cells,) jax arrays (meaningful on FEM
    columns; elsewhere the base formula). The extension is ``config_fem_extension_method``'s
    'ismip6-era', the one the coverage contract admits.

    The lower surface every branch reads is MALI's ``lowerSurface`` (``li_update_geometry``,
    ``mpas_li_advection.F:822-838``), whose floating test is the cell mask's: ``floating``
    (:func:`lower_surface`'s) carries an SSP-RK stage's held bit, and rides the selection, so a
    caller handing a ``selection`` hands it there.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        eps_km: MALI's margin nudge [km].
        selection: The selection, or None to form it.
        extension_softmin: Whether the source selection is the softmin variant.
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The thickness and elevation columns [km].

    Raises:
        ValueError: If ``floating`` is given beside ``selection``.
        NotImplementedError: If the softmin is asked where it is not built.
    """
    if selection is not None and floating is not None:
        raise ValueError("fem_geometry_columns: `floating` rides the selection, never beside it")
    h = jnp.asarray(thickness, dtype=jnp.float64)
    bed = jnp.asarray(bed_topography, dtype=jnp.float64)
    sel = (
        fem_geometry_selection(
            adj,
            thickness,
            bed_topography,
            cell_mask,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            floating=floating,
        )
        if selection is None
        else selection
    )
    floating = sel.floating
    lower = lower_surface(
        h, bed, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level, floating=floating
    )

    thick = jnp.maximum(h / 1000.0, eps_km)
    elev = lower / 1000.0 + thick
    bed_km = bed / 1000.0

    ext = sel.extension
    if ext.target.size and extension_softmin and floating is not None:
        raise NotImplementedError(
            "marine_extension_smoothing = softmin at an SSP-RK stage's held masks: the softmin "
            "variant forms its lower surface at the stage's own flotation"
        )
    if ext.target.size and extension_softmin:
        # The declared variant: the compact softmin over eligible neighbours
        # (marine_extension_softmin_fields). A Python branch, so the default graph is untouched. It
        # keeps the compact form: its neighbour reduction is not elementwise, so the full-length
        # rewrite below does not apply to it, and as a declared variant, off by default, its moving
        # shape costs the default path nothing.
        t_m, e_m = marine_extension_softmin_fields(
            adj,
            h,
            bed,
            ext,
            cell_mask,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
        )
        thick = thick.at[ext.target].set(t_m / 1000.0)
        elev = elev.at[ext.target].set(e_m / 1000.0)
    elif ext.target.size:
        # Full length, because the compact shape moves every step: `ext.target`'s size moves with
        # the front, and every eager JAX primitive below is keyed on that size, so a first-sight
        # size costs XLA compiles where a cached one costs none. Evaluating the same law at every
        # cell fixes the shape at `n_cells`, with no padding, no validity mask and no `mode="drop"`.
        # `src_full` is the identity off the target set, so a non-target cell's extended value is
        # computed from itself and then discarded by the `where`.
        #
        # Bitwise, because every operation in `extended_margin_fields` is elementwise on gathered
        # scalars (no reduction, no reassociation), so a target cell's value does not depend on how
        # many cells are evaluated beside it; the `where` writes exactly where the scatter wrote.
        # The gradient is identical: the VJP of `where(is_tgt, v, base)` is `where(is_tgt, ct, 0)`,
        # so the cotangent at a non-target cell is exactly 0 and the scatter-add back through
        # `h[src_full]` adds 0 at `src_full[c] = c`. `route_marine_extension_gradient` transposes
        # `extended_thickness` on its own.
        #
        # `adj.n_cells`, not `cell_mask.size`: `np.asarray(cell_mask)` is a host read, and
        # `head.py`'s theta sweep jits `_sweep` with `cell_m_` as a traced argument. The mask's
        # length is a property of the mesh, which `MaskAdjacency` carries as a Python int.
        full, is_tgt = _full_length_extension(ext, int(adj.n_cells))
        t_m, e_m = extended_margin_fields(
            h,
            bed,
            full,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            floating=floating,
        )
        thick = jnp.where(is_tgt, t_m / 1000.0, thick)
        elev = jnp.where(is_tgt, e_m / 1000.0, elev)

    thick = jnp.where(jnp.asarray(sel.orphan), 3.0 * eps_km, thick)
    elev = jnp.where(jnp.asarray(sel.orphan), (1.0 - rho_ice / rho_ocean) * (3.0 * eps_km), elev)
    thick = jnp.where(jnp.asarray(sel.nonmarine), eps_km, thick)
    elev = jnp.where(jnp.asarray(sel.nonmarine), bed_km + eps_km, elev)
    return thick, elev


def _full_length_extension(
    ext: MarineExtension, n_cells: int
) -> "tuple[MarineExtension, np.ndarray | jax.Array]":
    """An extension map over every cell: each target's source, and every other cell its own.

    The selection can arrive traced: `head.py`'s theta sweep jits `_sweep` with `sel_` as an
    argument, so one compiled sweep serves many states, and ``ext.target`` is a tracer there, where
    the host scatter cannot run. Both branches build the same two maps, an index scatter into
    ``arange`` and a boolean mark. The host branch is the one production takes and where the fixed
    shape matters; the traced branch runs under a jit whose key already carries the target size.

    Args:
        ext: The extension's targets and sources.
        n_cells: The number of cells.

    Returns:
        The full-length extension and whether each cell is a target.
    """
    if isinstance(ext.target, jax.core.Tracer) or isinstance(ext.source, jax.core.Tracer):
        _idx = jnp.asarray(ext.target)
        src_full = jnp.arange(n_cells, dtype=jnp.int64).at[_idx].set(jnp.asarray(ext.source))
        is_tgt = jnp.zeros(n_cells, dtype=bool).at[_idx].set(True)
    else:
        # Out-of-range targets are dropped here too: the FO head pads the selection to a
        # capacity with `n_cells` as the padding index (`FOBackend.kernel_selection`); the
        # traced branch above drops it by JAX's default scatter mode, and this branch builds the
        # same two maps (a kernel run under `jax.disable_jit()` reaches it with the padded
        # arrays). In range, the filter is the identity.
        tgt_np = np.asarray(ext.target, dtype=np.int64)
        src_np = np.asarray(ext.source, dtype=np.int64)
        in_range = tgt_np < n_cells
        tgt_np, src_np = tgt_np[in_range], src_np[in_range]
        src_full = np.arange(n_cells, dtype=np.int64)
        src_full[tgt_np] = src_np
        is_tgt = np.zeros(n_cells, dtype=bool)
        is_tgt[tgt_np] = True
    return MarineExtension(target=np.arange(n_cells, dtype=np.int64), source=src_full), is_tgt


def uphill_margin_edges(
    adj: MaskAdjacency,
    thickness: "np.ndarray | jax.Array",
    bed_topography: "np.ndarray | jax.Array",
    cell_mask: "np.ndarray | jax.Array",
    edge_mask: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    floating: "np.ndarray | jax.Array | None" = None,
) -> np.ndarray:
    """MALI's uphill-margin velocity cleanup.

    Edges whose velocity it zeroes after the solve (``mpas_li_velocity.F:545-558``,
    `li_velocity_solve`'s quality control). ``floating``: :func:`lower_surface`'s; MALI's
    ``upperSurface`` is ``li_update_geometry``'s.

    A dynamic-margin edge is zeroed when the neighbour on the unglaciated side sits higher than the
    glaciated one. MALI's reasoning: a velocity directed into the sheet there does no harm to
    advection because there is no ice to advect in, but it can make the advective CFL needlessly
    restrictive; one directed outward is uphill flow, which is essentially never physical. So it is
    always zeroed.

    The test is on ``upperSurface = lowerSurface + H``, so which edges qualify moves with the
    thickness. Evaluated at the linearization point, piecewise constant, like :func:`mali_masks`, so
    a perturbation that flips an edge in or out of this set crosses a discontinuity rather than
    sampling a derivative.

    Idealised geometries (a radially decreasing dome, a circular shelf, MISMIP+'s channel) never put
    a higher unglaciated cell next to a glaciated one; real topography does. The pad slot reads as
    surface 0, mirroring the unguarded Fortran neighbour reads.

    Returns a boolean mask over file edges, to be zeroed alongside the non-dynamic ones.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        cell_mask: MALI's cell mask words.
        edge_mask: MALI's edge mask words.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        floating: The floating bit per cell, or None to compute it.

    Returns:
        The zeroed edges.
    """
    upper = np.asarray(
        lower_surface(
            thickness,
            bed_topography,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
            sea_level=sea_level,
            floating=floating,
        )
    ) + np.asarray(thickness, dtype=np.float64)
    upper_p = np.append(upper, 0.0)
    dynamic_p = np.append((np.asarray(cell_mask, dtype=np.int64) & MASK_DYNAMIC_ICE) != 0, False)

    c0, c1 = adj.cells_on_edge[:, 0], adj.cells_on_edge[:, 1]
    dynamic_margin = (np.asarray(edge_mask, dtype=np.int64) & MASK_DYNAMIC_MARGIN) != 0
    uphill = (dynamic_p[c0] & (upper_p[c1] > upper_p[c0])) | (
        dynamic_p[c1] & (upper_p[c0] > upper_p[c1])
    )
    return dynamic_margin & uphill


def uphill_margin_fraction(
    adj: MaskAdjacency,
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    cell_fraction: "jax.Array",
    margin: "ArrayLike",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    width: "float | ArrayLike | None" = None,
) -> "jax.Array":
    """The uphill factor as a fraction, the smooth analogue of the uphill margin edges.

    The uphill factor as a fraction in [0, 1], the smooth analogue of
    :func:`uphill_margin_edges`: under the dynamic-extent variant the uphill edges a probe activates
    carry part of the realised change with the derivative exactly zero on them
    (`thresholds.py: uphill_margin_edge_zeroing`).

    The form is the established algebra:

    * the boolean is ``margin and ((dyn_0 and upper_1 > upper_0) or
        (dyn_1 and upper_0 > upper_1))``: and → multiply, or → max;
    * the leaf comparison ``upper_j > upper_i`` is a scalar threshold in the surface-elevation gap,
        so its ramp is the projection kernel (:func:`compact_ramp`) at the derived width: the change
        in ``upper`` across one mesh spacing (:func:`projection_width`'s construction, no domain
        clip: an elevation gap has no domain boundary), evaluated per edge as the max of the two
        cells' Jacobians, in the gap's own units;
    * ``dyn`` rides the caller's ``cell_fraction`` (the same smooth membership the edge and element
        ramps consume);
    * ``margin`` is whatever the caller supplies and is multiplied, so a boolean and a fraction are
        both admissible and the choice is visible in the call. `MASK_DYNAMIC_MARGIN` keys on the
        dynamic bit, i.e. on ``config_dynamic_thickness``, so a boolean margin would leave `keep`
        jumping by a full 1.0 at the crossing; :func:`dynamic_margin_fraction` is the smooth form.

    Hard limit: at boolean ``cell_fraction`` and vanishing derived width (a locally uniform
    ``upper``) this reduces to :func:`uphill_margin_edges` exactly: ``compact_ramp(gap, 0)`` is the
    strict ``gap > 0``, ties read 0 on both sides as the boolean's strict comparisons do, and
    ``max`` of boolean products is the OR. Asserted bitwise in ``tests/unit/test_front.py``.

    The pad slot mirrors the boolean's unguarded Fortran reads: ``upper`` 0, fraction 0, so a pad
    neighbour can appear higher, as it does in :func:`uphill_margin_edges`.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        cell_fraction: The dynamic fraction per cell.
        margin: The dynamic-margin fraction per edge.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].
        width: The smoothing width, or None for the hard boolean.

    Returns:
        The uphill factor per edge.
    """
    h = jnp.asarray(thickness, dtype=jnp.float64)
    upper = (
        jnp.asarray(
            lower_surface(
                h, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
            )
        )
        + h
    )
    # the derived width: the change in `upper` across one mesh spacing, per cell
    # (projection_width's construction on the gap's own field; no domain clip).
    neigh = jnp.asarray(adj.cells_on_cell)
    in_range = jnp.arange(neigh.shape[1])[None, :] < jnp.asarray(adj.n_edges_on_cell)[:, None]
    upper_p = jnp.append(upper, 0.0)
    diff = jnp.where(in_range, jnp.abs(upper_p[neigh] - upper[:, None]), 0.0)
    w_cell = jnp.max(diff, axis=1)
    if width is not None:
        w_cell = jnp.broadcast_to(jnp.asarray(width, dtype=w_cell.dtype), w_cell.shape)
    w_p = jnp.append(w_cell, 0.0)
    frac_p = jnp.append(jnp.asarray(cell_fraction, dtype=jnp.float64), 0.0)

    c0 = jnp.asarray(adj.cells_on_edge[:, 0])
    c1 = jnp.asarray(adj.cells_on_edge[:, 1])
    w_e = jnp.maximum(w_p[c0], w_p[c1])
    gap = upper_p[c1] - upper_p[c0]
    up = jnp.maximum(
        frac_p[c0] * compact_ramp(gap, w_e),
        frac_p[c1] * compact_ramp(-gap, w_e),
    )
    # Multiply, never `jnp.where`: a `where` is a branch and discards the membership's own
    # derivative once the membership is a fraction. At boolean input the multiply is the `where`
    # (0*up = 0, 1*up = up), so the hard limit is unchanged; with `dynamic_margin_fraction` supplied
    # the chain exists.
    return jnp.asarray(margin, dtype=up.dtype) * up


def lateral_margin_fraction(
    cell_fraction: "ArrayLike",
    vertex_fraction: "ArrayLike",
    own_vertex: "ArrayLike",
    across_vertex: "ArrayLike",
    edge_cells: "ArrayLike",
    not_diri: "ArrayLike",
    valid: "ArrayLike",
) -> "jax.Array":
    """The lateral (calving-front) sideset's smooth membership.

    It owes no variant of its own: it rides the dynamic-extent variant (`thresholds.py`'s
    `lateral_front_traction_sideset` row), so the leaf fractions arrive already computed and this is
    combining algebra only.

    The form is the hard rule's own composition (`mesh/fem.py`'s `margin_edge`), fixed by the
    hard-limit requirement:

        margin(t, sd) = [triangle t is in the dynamic mesh]            or->max
                        and [the triangle across the edge is not]      not->1-x
                        and [some edge cell is non-dynamic and non-Dirichlet]

    so, with ``f_v`` the per-vertex OR->max fraction (a triangle is its dual vertex) and ``f_c`` the
    per-cell fraction:

        w = f_v[own] * (1 - f_v[across]) * max_c((1 - f_c[c]) * not_diri[c]) * valid

    Exact at boolean input against `mesh/fem.py`'s `margin_edge` membership, entry for entry: each
    factor is the smooth form of one conjunct. The two host factors carry the state-free parts:
    ``not_diri`` (the file's layer-0 Dirichlet cells, 0/1) and ``valid`` (edges with an invalid MPAS
    vertex are skipped outright in the hard rule, so a pair on such an edge reads exactly 0 rather
    than treating the missing dual triangle as open ocean). ``across_vertex`` uses the pad slot
    (index ``n_vertices``, fraction exactly 0) where the across triangle exists in the mesh but not
    in the capacity; compact support makes that exact for any triangle a full ring below threshold.

    Args:
        cell_fraction: (C,), unpadded: this function appends the pad slot itself.
        vertex_fraction: (V,), unpadded.
        own_vertex: (P,) int.
        across_vertex: (P,) int (across may be V = pad).
        edge_cells: (P, 2) int.
        not_diri: (P, 2) float 0/1.
        valid: (P,) float 0/1.

    Returns:
        (P,) weights in [0, 1].
    """
    fc = jnp.asarray(cell_fraction, dtype=jnp.float64)
    fv = jnp.concatenate(
        [jnp.asarray(vertex_fraction, dtype=jnp.float64), jnp.zeros(1, dtype=jnp.float64)]
    )
    own = fv[jnp.asarray(own_vertex)]
    across = fv[jnp.asarray(across_vertex)]
    edge_f = fc[jnp.asarray(edge_cells)]  # (P, 2)
    cond = jnp.max((1.0 - edge_f) * jnp.asarray(not_diri, dtype=jnp.float64), axis=1)
    return own * (1.0 - across) * cond * jnp.asarray(valid, dtype=jnp.float64)
