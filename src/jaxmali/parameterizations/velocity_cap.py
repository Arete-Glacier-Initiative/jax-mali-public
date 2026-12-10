"""MALI's post-solve velocity cap, ``limit_fast_ice``: the speed limit on the solved velocity.

Every cell whose largest interface speed exceeds the cap has its velocity scaled to it, and every
edge touching such a cell has its normal velocity scaled by the cells' speed-weighted factor
(``mpas_li_velocity.F:646``, ``:1027-1144``). The cap acts on the solve's outputs, downstream of the
velocity node, and JAX differentiates it like any closure.
"""

from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from jaxmali.mesh.fem import EdgeInterp


@jax.jit
def _capped_cells(u: jax.Array, cap2: float) -> "tuple[jax.Array, jax.Array, jax.Array]":
    """:func:`limit_fast_ice`'s cell test, one executable when called eagerly.

    Each cell's largest interface speed² (an elementwise chain, so no (cell × interface) array is
    kept), the cells over the cap, and whether any is.

    Args:
        u: The velocity per cell and interface.
        cap2: The cap, squared.

    Returns:
        Each cell's largest speed squared, the capped cells, and whether any is.
    """
    m2 = u[:, 0, 0] ** 2 + u[:, 0, 1] ** 2
    for k in range(1, u.shape[1]):
        m2 = jnp.maximum(m2, u[:, k, 0] ** 2 + u[:, k, 1] ** 2)
    capped = m2 > cap2
    return m2, capped, jnp.any(capped)


def limit_fast_ice(
    seed_uv: "ArrayLike",
    u_edge: "jax.Array",
    *,
    edge_cells: np.ndarray,
    edge_interp: "EdgeInterp",
    layer_fractions: "ArrayLike",
    cap: float,
    u_layer: "jax.Array | None" = None,
    basal_friction_flux: "jax.Array | None" = None,
    max_touched_edges: "int | None" = None,
    edge_rows: "ArrayLike | None" = None,
) -> tuple:
    """MALI's post-solve velocity cap, ``limit_fast_ice``.

    MALI's post-solve velocity cap, ``limit_fast_ice`` (``mpas_li_velocity.F:646``, ``:1027-1144``):
    every cell whose largest interface speed exceeds ``cap`` has its velocity scaled to it, and
    every edge touching such a cell has its normal velocity scaled per interface by
    ``(s1·v1 + s2·v2) / (v1 + v2)``.

    The inputs are the solve's outputs, so the cap sits downstream of the derivative node and JAX
    differentiates it like any closure:

    - ``seed_uv``: the threaded seed's cell × file-interface velocity, MALI's ``uReconstructX/Y``
      layout, in m/a. MALI imports its capped ``uReconstruct`` as the next solve's initial guess
      (``Interface_velocity_solver.cpp:250-262``).
    - ``u_edge`` / ``u_layer``: mesh-edge velocities with the head's ``keep`` already applied.
    - ``edge_cells``: the mesh edges' two cells (the caller passes the mesh's own
      ``cells_on_edge``); ``edge_interp``: the nodal → edge projection, whose row for mesh edge
      ``e`` is ``edge_rows[e]`` (``None``: row ``e``). The FO arm passes the head's own file-edge
      projection and the file's edge map, so the cap holds no copy of it.
    - ``cap``: in m/a.

    The per-interface edge velocity is ``P(seed)``, the head's own map
    (``mesh/fem.apply_edge_projection``). ``u_edge`` and each layer are rescaled by the ratio of the
    scaled to the unscaled mean, which carries ``keep`` through without re-deriving it.

    ``basal_friction_flux`` scales by ``s²``: MALI's ``li_basal_friction`` (``:670``) runs after the
    cap, on the capped ``basalSpeed`` and the uncapped ``betaSolve``.

    Only the touched edges are computed: the cond returns the ratios of at most
    ``max_touched_edges`` edges (default ``ceil(n_edges / 32)``, at least 1024, at most every edge)
    with their indices, and ``u_edge`` / ``u_layer`` are scaled by them in place. Per edge the
    arithmetic is the full-mesh spelling's, so the values are bitwise it at production's compiled
    entry.

    Past the capacity the law still runs, as MALI's does: MALI caps every cell over the threshold
    and logs the count (`mpas_li_velocity.F:1112-1140`), so a state touching more edges than the
    capacity takes the next ``max_touched_edges`` touched edges per chunk, in a static-length scan
    of rematerialised, cond-skipped chunks whose scaled values are set on their disjoint edges, the
    same per-edge arithmetic. Where the first chunk holds every touched edge the scan's chunks all
    skip and set nothing, and under a derivative it stores each chunk's indices only (the chunk is
    computed again, never held).

    Bitwise where it does not bind: the cell outputs are selected by ``where``, the edge ratios are
    1 on edges out of range (dropped), the norms are taken through guarded square roots and the
    denominators are guarded, so a state with no cell over the cap returns its inputs exactly, value
    and cotangent alike.

    Returns ``(seed_uv, u_edge, u_layer, basal_friction_flux)``, with None passed through.

    Args:
        seed_uv: The solve's velocity per cell and interface.
        u_edge: The solve's normal velocity per edge and interface.
        edge_cells: Each edge's two cells.
        edge_interp: The edge interpolation.
        layer_fractions: The layer thickness fractions.
        cap: The speed cap.
        u_layer: The per-layer velocity, or None.
        basal_friction_flux: The basal friction flux per cell, or None.
        max_touched_edges: The most edges a capped cell touches, or None.
        edge_rows: Each cell's edges, or None.

    Returns:
        The capped velocity per cell, normal velocity per edge, per-layer velocity and basal
        friction flux.
    """
    u = jnp.asarray(seed_uv)
    m2, capped, binds = _capped_cells(u, cap * cap)
    # An eager call where nothing binds returns its inputs and builds nothing else: the model's
    # startup diagnostic calls the velocity process eagerly, and every primitive the rest of the law
    # ran there would be one more executable held for the run. A traced call (the scan, any
    # derivative) takes the whole law.
    if not isinstance(binds, jax.core.Tracer) and not bool(binds):
        return u, jnp.asarray(u_edge), u_layer, basal_friction_flux
    ctx = _cap_context(
        u,
        m2,
        capped,
        cap,
        edge_cells,
        layer_fractions,
        u_layer,
        max_touched_edges,
        edge_interp,
        edge_rows,
    )

    # Nothing over the cap -> no ratio, and only one branch executes. The cond carries the selected
    # edges' ratios only: a cond passing the velocity arrays through gives them fresh buffers every
    # step, and computing on every edge sizes its temporaries by the mesh; each raises rank 0's peak
    # memory where the cap never binds.
    idx, r_edge, r_layer, n_touched = jax.lax.cond(
        jnp.any(capped),
        lambda _: _touched_ratios(ctx),
        lambda _: (
            ctx.spare,
            jnp.ones((ctx.n_max,)),
            jnp.ones((ctx.n_lay, ctx.n_max)),
            jnp.int32(0),
        ),
        None,
    )
    seed_out = jnp.where(capped[:, None, None], u * ctx.s[:, None, None], u)
    u_edge_out, u_layer_out = _scaled_edges(ctx, u_edge, u_layer, (idx, r_edge, r_layer), n_touched)
    fric_out = None
    if basal_friction_flux is not None:
        q = jnp.asarray(basal_friction_flux)
        fric_out = jnp.where(capped, q * ctx.s * ctx.s, q)
    return seed_out, u_edge_out, u_layer_out, fric_out


class _Cap(NamedTuple):
    """What the velocity cap's per-edge arithmetic reads at one call."""

    u: "jax.Array"
    s: "jax.Array"
    capped: "jax.Array"
    ec: "jax.Array"
    fr: np.ndarray
    n_edges: int
    n_max: int
    n_lay: int
    spare: "jax.Array"
    edge_interp: "EdgeInterp"
    edge_rows: "ArrayLike | None"


def _cap_context(
    u: "jax.Array",
    m2: "jax.Array",
    capped: "jax.Array",
    cap: float,
    edge_cells: np.ndarray,
    layer_fractions: "ArrayLike",
    u_layer: "jax.Array | None",
    max_touched_edges: "int | None",
    edge_interp: "EdgeInterp",
    edge_rows: "ArrayLike | None",
) -> _Cap:
    """The cap's scale per cell and its edge capacity.

    Args:
        u: The seed velocity.
        m2: The squared speed per cell.
        capped: Whether each cell is over the cap.
        cap: The speed cap.
        edge_cells: Each edge's two cells.
        layer_fractions: The layers' thickness fractions.
        u_layer: The per-layer edge velocity, or None.
        max_touched_edges: The edges one pass scales, or None for the default.
        edge_interp: The edge projection's interpolation weights.
        edge_rows: The rows of ``edge_interp`` each edge reads, or None for the edge's own.

    Returns:
        The context.
    """
    s = jnp.where(capped, cap / jnp.sqrt(jnp.where(capped, m2, 1.0)), 1.0)
    ec = jnp.asarray(edge_cells)
    # host constants stay numpy: `depth_average` reads them with `np.asarray`, and a
    # `jnp.asarray` here is staged as a tracer inside the model's jitted scan
    fr = np.asarray(layer_fractions)
    n_edges = ec.shape[0]
    n_max = (
        min(n_edges, max(1024, -(-n_edges // 32)))
        if max_touched_edges is None
        else int(max_touched_edges)
    )
    n_lay = 0 if u_layer is None else jnp.shape(u_layer)[0]
    # distinct indices past the last edge: a scatter drops them, so an unused slot is a no-op
    spare = n_edges + jnp.arange(n_max, dtype=jnp.int32)
    return _Cap(u, s, capped, ec, fr, n_edges, n_max, n_lay, spare, edge_interp, edge_rows)


def _touched(ctx: _Cap) -> "jax.Array":
    c1, c2 = ctx.ec[:, 0], ctx.ec[:, 1]
    return ctx.capped[c1] | ctx.capped[c2]


def _speed(u: "jax.Array", cells: "jax.Array") -> "jax.Array":
    uc = u[cells]
    sp2 = uc[..., 0] ** 2 + uc[..., 1] ** 2
    moving = sp2 > 0.0
    return jnp.where(moving, jnp.sqrt(jnp.where(moving, sp2, 1.0)), 0.0)


def _ratio(slot: "jax.Array", num: "jax.Array", den_: "jax.Array") -> "jax.Array":
    live = slot & (den_ != 0.0)
    return jnp.where(live, num / jnp.where(live, den_, 1.0), 1.0)


def _edge_factor(ctx: _Cap, sel: "jax.Array", slot: "jax.Array") -> tuple:
    # MALI's per-edge arithmetic (`mpas_li_velocity.F:1083-1132`) on the selected edges
    c1, c2 = ctx.ec[:, 0], ctx.ec[:, 1]
    e1, e2 = c1[sel], c2[sel]
    rows = sel if ctx.edge_rows is None else jnp.asarray(ctx.edge_rows)[sel]
    v1, v2 = _speed(ctx.u, e1), _speed(ctx.u, e2)
    den = v1 + v2
    scaled = slot[:, None] & (den > 0.0)
    factor = jnp.where(
        scaled,
        (ctx.s[e1][:, None] * v1 + ctx.s[e2][:, None] * v2) / jnp.where(scaled, den, 1.0),
        1.0,
    )
    return rows, factor


def _selected_ratios(ctx: _Cap, sel: "jax.Array", slot: "jax.Array") -> tuple:
    from jaxmali.mesh.fem import EdgeInterp, apply_edge_projection, depth_average

    rows, factor = _edge_factor(ctx, sel, slot)
    nv = apply_edge_projection(
        EdgeInterp(*(jnp.asarray(a)[rows] for a in ctx.edge_interp)), ctx.u[..., 0], ctx.u[..., 1]
    )
    nv_cap = nv * factor
    r_edge = _ratio(slot, depth_average(nv_cap, ctx.fr), depth_average(nv, ctx.fr))
    lay = 0.5 * (nv[:, :-1] + nv[:, 1:])
    lay_cap = 0.5 * (nv_cap[:, :-1] + nv_cap[:, 1:])
    r_layer = (
        jnp.stack([_ratio(slot, lay_cap[:, j], lay[:, j]) for j in range(ctx.n_lay)])
        if ctx.n_lay
        else jnp.ones((0, ctx.n_max))
    )
    return r_edge, r_layer


def _touched_ratios(ctx: _Cap) -> tuple:
    touched = _touched(ctx)
    n_touched = jnp.sum(touched)
    sel = jnp.nonzero(touched, size=ctx.n_max, fill_value=0)[0].astype(jnp.int32)
    slot = jnp.arange(ctx.n_max) < n_touched
    r_edge, r_layer = _selected_ratios(ctx, sel, slot)
    return jnp.where(slot, sel, ctx.spare), r_edge, r_layer, n_touched.astype(jnp.int32)


def _scaled_edges(
    ctx: _Cap,
    u_edge: "jax.Array",
    u_layer: "jax.Array | None",
    ratios: tuple,
    n_touched: "jax.Array",
) -> tuple:
    """The edge velocities scaled by the cap's ratios, past the capacity chunk by chunk.

    Args:
        ctx: The cap's context.
        u_edge: The edge velocity.
        u_layer: The per-layer edge velocity, or None.
        ratios: The first chunk's edges and their edge and per-layer ratios.
        n_touched: The number of edges the cap touches.

    Returns:
        The scaled edge velocity and per-layer edge velocity.
    """
    idx, r_edge, r_layer = ratios
    u_edge_out = jnp.asarray(u_edge).at[idx].multiply(r_edge, mode="drop", unique_indices=True)
    u_layer_out = None
    if u_layer is not None:
        u_layer_out = (
            jnp.asarray(u_layer).at[:, idx].multiply(r_layer, mode="drop", unique_indices=True)
        )
    n_chunks = -(-ctx.n_edges // ctx.n_max)
    if n_chunks > 1:
        return _past_capacity(ctx, u_edge, u_layer, (u_edge_out, u_layer_out), n_touched, n_chunks)
    return u_edge_out, u_layer_out


def _past_capacity(
    ctx: _Cap,
    u_edge: "jax.Array",
    u_layer: "jax.Array | None",
    outs: tuple,
    n_touched: "jax.Array",
    n_chunks: int,
) -> tuple:
    """The chunks past the first: chunk k holds the touched edges ranked ``[k n_max, (k+1) n_max)``.

    Disjoint from every other chunk's, so its values are the input's times its ratios and are set;
    a chunk with no edge skips.

    Args:
        ctx: The cap's context.
        u_edge: The edge velocity.
        u_layer: The per-layer edge velocity, or None.
        outs: The first chunk's scaled edge and per-layer edge velocities.
        n_touched: The number of edges the cap touches.
        n_chunks: The number of chunks.

    Returns:
        The scaled edge velocity and per-layer edge velocity.
    """
    ue_in = jnp.asarray(u_edge)
    ul_in = None if u_layer is None else jnp.asarray(u_layer)
    n_max, spare = ctx.n_max, ctx.spare

    def _chunk(k: "int | jax.Array", count: "jax.Array") -> tuple:
        def _run(_: None) -> tuple:
            touched = _touched(ctx)
            rank = jnp.cumsum(touched) - 1
            sel = jnp.nonzero(touched & (rank >= k * n_max), size=n_max, fill_value=0)[0]
            sel = sel.astype(jnp.int32)
            slot = jnp.arange(n_max) < count - k * n_max
            r_e, r_l = _selected_ratios(ctx, sel, slot)
            vl = ul_in[:, sel] * r_l if ul_in is not None else jnp.ones((0, n_max))
            return jnp.where(slot, sel, spare), ue_in[sel] * r_e, vl

        return jax.lax.cond(
            count > k * n_max,
            _run,
            lambda _: (spare, jnp.ones((n_max,)), jnp.ones((ctx.n_lay, n_max))),
            None,
        )

    # rematerialised: under a derivative the scan keeps each chunk's indices, not its work
    _chunk = jax.checkpoint(_chunk)

    def _apply(carry: tuple, k: "jax.Array") -> tuple:
        ue, ul = carry
        i_k, ve, vl = _chunk(k, n_touched)
        ue = ue.at[i_k].set(ve, mode="drop", unique_indices=True)
        if ul is not None:
            ul = ul.at[:, i_k].set(vl, mode="drop", unique_indices=True)
        return (ue, ul), None

    outs, _ = jax.lax.scan(_apply, outs, jnp.arange(1, n_chunks, dtype=jnp.int32))
    return outs
