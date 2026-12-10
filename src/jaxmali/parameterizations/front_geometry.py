"""The mesh as MALI's front loops read it: its connectivity, the cell mask's bits, the dynamic bit.

The calving front's laws (``front``, ``damage``) read the mesh through `FrontGeometry`, MALI's
``cellsOnCell`` and ``edgesOnCell`` loops as arrays, and the cell mask's bits as MALI sets them
(``mpas_li_mask.F``).
"""

from typing import TYPE_CHECKING, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.model import Process
    from jaxmali.parameterizations.extent import MaskAdjacency


def dynamic_bit(
    h: "jax.Array",
    bed: "jax.Array",
    config: "Config",
    adj: "MaskAdjacency",
    width: "jax.Array | None" = None,
) -> "jax.Array":
    """``mali_masks``' dynamic bit, in JAX, at ``width`` (None = the boolean).

    One accessor for both arms of :func:`front_masks` / :func:`front_fractions`, so the hard path
    and its declared variant cannot drift. ``extent.dynamic_fraction`` is this rule in both forms
    and asserts its own hard limit.

    Args:
        h: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        config: The case's configuration.
        adj: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the toy path).
        width: The smoothing width, or None for the boolean.

    Returns:
        The dynamic bit per cell, or its fraction under ``width``.
    """
    from jaxmali.parameterizations.extent import dynamic_fraction

    if adj is None:
        # Stage 1 alone, declared: see :func:`front_masks`.
        s1 = jnp.asarray(h) - config.dynamic_thickness
        if width is None:
            return s1 > 0.0
        from jaxmali.parameterizations.extent import compact_ramp

        return compact_ramp(s1, width)
    frac = dynamic_fraction(
        h,
        dynamic_thickness=config.dynamic_thickness,
        width=width,
        adj=adj,
        bed_topography=bed,
        rho_ice=config.rho_ice,
        rho_ocean=config.rho_ocean,
        sea_level=config.sea_level,
        # the fill and the islands read the dynamic bit the solve's masks read
        fed_tip=config.fed_tip_rule == "ceiling",
    )
    return frac > 0.5 if width is None else frac


def declares_dynamic_bit(
    process: "Process", bed: "jax.Array", adj: "MaskAdjacency | None"
) -> "Process":
    """The dynamic bit an init-applied process declares for MALI's re-mask.

    An init-applied process's declaration of the dynamic bit MALI re-masks with after
    ``li_calve_ice`` at a cold start: ``li_calve_ice`` recomputes the masks after its removals
    (``mpas_li_calving.F:212``, ``:328-346``), and the first step's transport velocity is zeroed off
    the edges no dynamic cell touches (``mpas_li_mask.F:654-660``,
    ``mpas_li_advection.F:1925-1946``). ``model.after_first_solve`` reads it on the post-projection
    thickness, through this module's one accessor, on the bed and adjacency the process carries.

    Args:
        process: The init-applied process.
        bed: The bed elevation per cell [m].
        adj: The mesh's mask adjacency, or None for the dynamic bit's stage 1 alone (the toy path).

    Returns:
        ``process``, with its ``dynamic_bit`` declared.
    """
    cast("Any", process).dynamic_bit = lambda h, config: dynamic_bit(
        h, bed, config, cast("MaskAdjacency", adj)
    )
    return process


# ---- MALI's front ablation (`li_apply_front_ablation_velocity`) -------------
# MALI's mask bits (`mpas_li_mask.F`), as `extent.mali_masks` writes them
ICE_BIT, FLOATING_BIT, DYNAMIC_BIT, MARGIN_BIT, DYN_MARGIN_BIT, GL_BIT = 32, 4, 2, 8, 16, 256


class FrontGeometry(NamedTuple):
    """The mesh's connectivity as MALI's front-ablation loops read it.

    The mesh's connectivity as MALI's front-ablation loops read it, 0-based, the missing
    neighbour (MALI's ``nCells + 1``) at ``n_cells`` and a slot past ``nEdgesOnCell`` masked by
    ``valid``: ``cells_on_cell`` / ``edges_on_cell`` (C, M) in MALI's slot order, ``valid`` (C, M),
    ``cells_on_edge`` (E, 2), ``dc_edge`` / ``dv_edge`` (E,), ``area_cell`` (C,), and
    ``cos_angle`` / ``sin_angle`` (E,), ``angleEdge``'s cosine and sine by the C library's scalar
    functions (``scale_edge_length``, ``:3292-3304``); ``index_order`` (C, M), each cell's valid
    slots sorted by neighbour index (the unablated volume's cascade arrives in that order).
    """

    cells_on_cell: np.ndarray
    edges_on_cell: np.ndarray
    valid: np.ndarray
    cells_on_edge: np.ndarray
    dc_edge: np.ndarray
    dv_edge: np.ndarray
    area_cell: np.ndarray
    cos_angle: np.ndarray
    sin_angle: np.ndarray
    index_order: np.ndarray


def front_geometry(
    n_edges_on_cell: "ArrayLike",
    edges_on_cell: "ArrayLike",
    cells_on_cell: "ArrayLike",
    cells_on_edge: "np.ndarray",
    dc_edge: "np.ndarray",
    dv_edge: "np.ndarray",
    angle_edge: "np.ndarray",
    area_cell: "np.ndarray",
) -> FrontGeometry:
    """:class:`FrontGeometry` from MPAS's arrays, 0-based with -1 for "none".

    Args:
        n_edges_on_cell: MPAS's ``nEdgesOnCell``.
        edges_on_cell: MPAS's ``edgesOnCell``, 0-based, -1 for none.
        cells_on_cell: MPAS's ``cellsOnCell``, 0-based, -1 for none.
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based, -1 for none.
        dc_edge: MPAS's ``dcEdge`` [m].
        dv_edge: MPAS's ``dvEdge`` [m].
        angle_edge: MPAS's ``angleEdge`` [rad].
        area_cell: MPAS's ``areaCell`` [m^2].

    Returns:
        The geometry.
    """
    import math

    noc = np.asarray(n_edges_on_cell, np.int64)
    n_cells, m = np.asarray(cells_on_cell).shape
    n_edges = np.asarray(cells_on_edge).shape[0]
    valid = np.arange(m)[None, :] < noc[:, None]
    coc = np.where(valid & (np.asarray(cells_on_cell) >= 0), cells_on_cell, n_cells).astype(
        np.int64
    )
    eoc = np.where(valid & (np.asarray(edges_on_cell) >= 0), edges_on_cell, n_edges).astype(
        np.int64
    )
    coe = np.where(np.asarray(cells_on_edge) >= 0, cells_on_edge, n_cells).astype(np.int64)
    ang = np.asarray(angle_edge, np.float64)
    order = np.argsort(np.where(valid, coc, n_cells + 1), axis=1, kind="stable")
    return FrontGeometry(
        cells_on_cell=coc,
        edges_on_cell=eoc,
        valid=valid,
        cells_on_edge=coe,
        dc_edge=np.asarray(dc_edge, np.float64),
        dv_edge=np.asarray(dv_edge, np.float64),
        area_cell=np.asarray(area_cell, np.float64),
        cos_angle=np.array([math.cos(a) for a in ang]),
        sin_angle=np.array([math.sin(a) for a in ang]),
        index_order=order.astype(np.int64),
    )


def front_geometry_from_grid(grid_path: str) -> FrontGeometry:
    """:func:`front_geometry` from an MPAS grid file (the reader beside its consumer).

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The geometry.
    """
    import netCDF4

    with netCDF4.Dataset(grid_path) as ds:

        def idx(name: str) -> np.ndarray:
            return ds[name][:].filled(0).astype(np.int64) - 1

        return front_geometry(
            ds["nEdgesOnCell"][:].filled(0),
            idx("edgesOnCell"),
            idx("cellsOnCell"),
            idx("cellsOnEdge"),
            np.asarray(ds["dcEdge"][:], np.float64),
            np.asarray(ds["dvEdge"][:], np.float64),
            np.asarray(ds["angleEdge"][:], np.float64),
            np.asarray(ds["areaCell"][:], np.float64),
        )


def held_materialised(x: "jax.Array | float") -> jax.Array:
    """``x`` materialised: XLA cannot contract a held product into a fused multiply-add.

    Args:
        x: The array.

    Returns:
        ``x``, held.
    """
    return jnp.where(x == x, x, 0.0)


def open_ocean(
    geom: FrontGeometry, bed: jax.Array, dynamic: jax.Array, sea_level: float
) -> jax.Array:
    """MALI's open ocean: marine non-dynamic cells reached from the domain boundary.

    ``find_open_ocean`` (``mpas_li_calving.F:3313-3391``): the marine non-dynamic cells reached
    by a flood fill from those on the domain boundary (a neighbour slot at ``nCells + 1``).

    Args:
        geom: The mesh's connectivity as MALI's front loops read it.
        bed: The bed elevation per cell [m].
        dynamic: The dynamic bit per cell.
        sea_level: The sea level [m].

    Returns:
        The open-ocean bit per cell.
    """
    n = bed.shape[0]
    grow = (bed < sea_level) & ~dynamic
    boundary = jnp.any(jnp.asarray(geom.valid) & (jnp.asarray(geom.cells_on_cell) == n), axis=1)
    coc = jnp.asarray(geom.cells_on_cell)
    valid = jnp.asarray(geom.valid)

    def step(reached: "jax.Array") -> "jax.Array":
        rp = jnp.concatenate([reached, jnp.zeros(1, bool)])
        return reached | (grow & jnp.any(valid & rp[coc], axis=1))

    def cond(c: tuple) -> "jax.Array":
        return c[1]

    def body(c: tuple) -> tuple:
        nxt = step(c[0])
        return nxt, jnp.any(nxt != c[0])

    return jax.lax.while_loop(cond, body, (grow & boundary, jnp.asarray(True)))[0]
