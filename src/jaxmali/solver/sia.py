"""SIA velocity solver: a solver with no seam.

The shallow-ice constitutive flux law is local and closed-form: no global solve, no backend, no
callback, no ``custom_vjp``, a pure traced function behind the
:class:`~jaxmali.solver.base.VelocitySolver` protocol, so every derivative comes by autodiff.
Reimplemented statement for statement from MALI's ``li_sia_solve`` (``mpas_li_sia.F:184-396``) with
the ``from_vertex_barycentric`` tangent-slope option (what the eismint2 reference ran):

- normal slope ``(s(c1) - s(c2)) / dcEdge`` on dynamic edges (``mpas_li_velocity.F:373``), tangent
  slope from the barycentric cell->vertex surface (``mpas_li_sia.F:317-328``), magnitude by
  quadrature;
- ``u(sig_l) = u(sig_{l+1}) - 0.5 (rho g)^n * slope^{n-1} * dsdn * H_edge^{n+1} * A_edge(l) *
  (sig_l^{n+1} - sig_{l+1}^{n+1})`` accumulated upward from a no-slip bed, with the
  dynamic-cell-weighted A average on edges;
- zero on non-dynamic edges; H on edges by centred average.

Dynamic masks are the simple traced rule (cell: ``H > dynamic_thickness``; edge: either cell), equal
to ``extent.mali_masks``' dynamic bits wherever the floating-margin demotion stage is inert
(all-grounded fixtures; the gate asserts the equivalence per record rather than assuming it).

Real physics with a MALI reference and none of the seam machinery: the cheapest test of whether
``VelocitySolver`` over-specifies.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.operators import barycentric_vertex_weights, cells_to_vertices_bary
from jaxmali.parameterizations.extent import lower_surface
from jaxmali.parameterizations.hydrology import GRAVITY
from jaxmali.parameterizations.rheology import flow_param_a
from jaxmali.solver.capabilities import FieldSpec, ParamSpec, Refusal, SolverCapabilities

SIA_CAPABILITIES = SolverCapabilities(
    differentiable={
        "thickness": ParamSpec(space="cell", units="per m (J in m yr^-1)"),
    },
    refused={
        "muFriction": Refusal(
            cause="SIA as implemented is no-slip at the bed (mpas_li_sia.F:370 "
            "'Assume no sliding') — there is no basal friction field to differentiate",
            receipt="mpas_li_sia.F source read",
        ),
    },
    output=FieldSpec(
        # Fully traced in SI-consumer units throughout: no Albany unit system
        # to leave, so nothing is applied at the boundary.
        units="m yr^-1 [no conversion]",
        space="edge-normal",
        vertical="depth-averaged (sigma-weighted layer means)",
        determinism_atol=0.0,  # fully traced: bitwise-deterministic by construction
    ),
    adjoint_style="traced",
)


@dataclass(frozen=True)
class SIAGeometry:
    """The vertex-block mesh data the SIA needs beyond the ``Mesh`` pytree, as host numpy.

    Tangent slopes live on vertices, so the block is built once, at initialization.
    """

    vertices_on_edge: np.ndarray  # (n_edges, 2), 0-based
    bary_cells: np.ndarray  # (n_vertices, 3), 0-based
    bary_weights: np.ndarray  # (n_vertices, 3)
    bary_contained: np.ndarray  # (n_vertices,) bool — the exactness domain


def sia_geometry_from_grid(grid_path: str) -> SIAGeometry:
    """The vertex block of a planar MPAS grid file.

    ``vertices_on_edge`` is subset onto the mesh's kept edges, by the interior-edge rule
    ``load_mpas_mesh`` orders them by, so it aligns with ``mesh.cells_on_edge`` row for row.

    Args:
        grid_path: The MPAS grid file.

    Returns:
        The grid's vertex block.
    """
    import netCDF4

    from jaxmali.mesh.io import file_edge_map

    with netCDF4.Dataset(grid_path) as ds:
        n_cells = ds.dimensions["nCells"].size
        voe = np.asarray(ds["verticesOnEdge"][:].filled(0), dtype=np.int64) - 1
        cov = np.asarray(ds["cellsOnVertex"][:].filled(0), dtype=np.int64) - 1
        cov = np.where(cov < 0, n_cells, cov)  # pad-slot convention
        cells, weights, contained = barycentric_vertex_weights(
            ds["xCell"][:].filled(0.0),
            ds["yCell"][:].filled(0.0),
            ds["xVertex"][:].filled(0.0),
            ds["yVertex"][:].filled(0.0),
            cov,
            n_cells,
        )
    voe = voe[np.asarray(file_edge_map(grid_path))]
    return SIAGeometry(voe, cells, weights, contained)


def layer_sigma(fractions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The layers' interface and centre sigma, with MALI's sequential normalization.

    MALI's setup sums the fractions in order and moves the sum's departure from 1 onto the top
    layer; this is bit-exact to it (mpas_li_setup.F:213-222).

    Args:
        fractions: The layer thickness fractions, surface first.

    Returns:
        The interface sigma, (L+1,), and the centre sigma, (L,).
    """
    f = np.asarray(fractions, dtype=np.float64).squeeze().copy()
    s = 0.0
    for v in f:
        s += float(v)
    f[0] = f[0] - (s - 1.0)
    iface = np.concatenate([[0.0], np.cumsum(f)])
    center = 0.5 * (iface[:-1] + iface[1:])
    return iface, center


def _tangent_slope(
    mesh: Mesh, geom: SIAGeometry, upper: jax.Array, edge_dyn: jax.Array
) -> jax.Array:
    """The surface slope along each dynamic edge, from the barycentric vertex surface.

    Args:
        mesh: The mesh.
        geom: The vertex block.
        upper: The upper surface on cells.
        edge_dyn: Whether each edge is dynamic.

    Returns:
        The tangent slope on edges, zero off the dynamic edges.
    """
    upper_v = cells_to_vertices_bary(upper, geom.bary_cells, geom.bary_weights)
    v1 = jnp.asarray(geom.vertices_on_edge[:, 0])
    v2 = jnp.asarray(geom.vertices_on_edge[:, 1])
    return jnp.where(edge_dyn, (upper_v[v1] - upper_v[v2]) / mesh.dv_edge, 0.0)


def _edge_flow_a(
    flow_a: jax.Array,
    cell_dyn: jax.Array,
    c1: jax.Array | np.ndarray,
    c2: jax.Array | np.ndarray,
) -> jax.Array:
    """The flow factor on each edge, per layer, weighted by the edge's dynamic cells.

    Args:
        flow_a: The flow factor on cells, (n_cells, n_levels).
        cell_dyn: Whether each cell is dynamic.
        c1: Each edge's first cell.
        c2: Each edge's second cell.

    Returns:
        The flow factor on edges, (n_edges, n_levels).
    """
    d1 = cell_dyn[c1].astype(jnp.float64)
    d2 = cell_dyn[c2].astype(jnp.float64)
    # Dynamic-cell-weighted A on the edge, per layer (excludes the downwind
    # value in non-dynamic cells); denominator guarded on non-dynamic edges
    # where the whole product is masked to zero anyway.
    a = jnp.asarray(flow_a, dtype=jnp.float64)  # (n_cells, n_levels)
    denom = jnp.maximum(d1 + d2, 1.0)
    return (a[c1] * d1[:, None] + a[c2] * d2[:, None]) / denom[:, None]  # (E, L)


def _no_slip_profile(
    slopes: tuple, h_edge: jax.Array, a_edge: jax.Array, sig: jax.Array, params: dict
) -> jax.Array:
    """The velocity at each layer interface, accumulated upward from a no-slip bed.

    Args:
        slopes: The surface slope's magnitude and its edge-normal component, on edges.
        h_edge: The thickness on edges.
        a_edge: The flow factor on edges, per layer.
        sig: The interface sigma, 0 at the surface.
        params: The solver's params, of which Glen's exponent and the ice density are read.

    Returns:
        The velocity at each edge and interface, before the dynamic mask.
    """
    slope, normal_slope = slopes
    n_glen = params.get("flow_law_exponent", 3.0)
    dsig = sig[:-1] ** (n_glen + 1.0) - sig[1:] ** (n_glen + 1.0)  # (L,)
    pif = -0.5 * (params["rho_ice"] * GRAVITY) ** n_glen
    lif = slope ** (n_glen - 1.0) * normal_slope * h_edge ** (n_glen + 1.0)  # (E,)
    inc = pif * lif[:, None] * a_edge * dsig[None, :]  # (E, L): u(l) - u(l+1)
    # No-slip bed, accumulated upward: u(iface l) = sum of inc over layers >= l.
    return jnp.concatenate(
        [jnp.cumsum(inc[:, ::-1], axis=1)[:, ::-1], jnp.zeros((inc.shape[0], 1))], axis=1
    )


def _sia_interface_velocity(
    mesh: Mesh, geom: SIAGeometry, state: ModelState, flow_a: jax.Array, params: dict
) -> jax.Array:
    """The SIA's edge-normal velocity at each layer interface, surface first, in m/s.

    MALI's native layout and units, (n_edges, n_interfaces). The thickness is the state's; the bed,
    the densities, the dynamic thickness, Glen's exponent and the layers are the params'; the sea
    level is 0.

    Args:
        mesh: The mesh.
        geom: The vertex block.
        state: The state, whose thickness is read.
        flow_a: The flow factor on cells, (n_cells, n_levels), SI.
        params: The solver's params.

    Returns:
        The velocity at each edge and interface, zero off the dynamic edges.
    """
    h = jnp.asarray(state.H, dtype=jnp.float64)
    bed = jnp.asarray(params["bed_topography"], dtype=jnp.float64)
    iface = layer_sigma(params["layer_thickness_fractions"])[0]
    sig = jnp.asarray(iface, dtype=jnp.float64)  # (L+1,), 0 at surface
    upper = (
        jnp.asarray(
            lower_surface(
                h, bed, sea_level=0.0, rho_ice=params["rho_ice"], rho_ocean=params["rho_ocean"]
            )
        )
        + h
    )
    c1, c2 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    cell_dyn = h > params["dynamic_thickness"]
    edge_dyn = cell_dyn[c1] | cell_dyn[c2]

    normal_slope = jnp.where(edge_dyn, (upper[c1] - upper[c2]) / mesh.dc_edge, 0.0)
    tangent_slope = _tangent_slope(mesh, geom, upper, edge_dyn)
    slope = jnp.sqrt(normal_slope**2 + tangent_slope**2)

    h_edge = 0.5 * (h[c1] + h[c2])
    a_edge = _edge_flow_a(flow_a, cell_dyn, c1, c2)
    u = _no_slip_profile((slope, normal_slope), h_edge, a_edge, sig, params)
    return jnp.where(edge_dyn[:, None], u, 0.0)


class SIASolver:
    """The SIA behind the :class:`VelocitySolver` protocol, with no seam.

    ``params`` carries the physics configuration: ``layer_thickness_fractions``, ``bed_topography``,
    ``dynamic_thickness``, ``rho_ice``, ``rho_ocean``, ``flow_law_exponent``, and the A(T)
    configuration (``flow_param_a_calculation``, ``default_flow_param_a``). The temperature rides
    ``state.T`` (surface-first layers) for the PB1982 configuration.
    """

    def __init__(self, geometry: SIAGeometry) -> None:
        """The solver on its vertex block.

        Args:
            geometry: The vertex block, from `sia_geometry_from_grid`.
        """
        self.geometry = geometry
        self.capabilities = SIA_CAPABILITIES

    def interface_velocity(self, mesh: Mesh, state: ModelState, params: dict) -> jax.Array:
        """The edge-normal velocity at each layer interface, in m/s.

        It is MALI's ``normalVelocity`` layout, (n_edges, n_interfaces), and the gate's comparison
        object.

        Args:
            mesh: The mesh.
            state: The state: its thickness, and its temperature where A(T) reads it.
            params: The physics configuration.

        Returns:
            The velocity at each edge and interface.
        """
        _, center = layer_sigma(params["layer_thickness_fractions"])
        # state.T is (n_levels, n_cells) surface-first; the closure takes file
        # layout (n_cells, n_levels).
        t_file = None if state.T is None else jnp.asarray(state.T).T
        a = flow_param_a(
            t_file if t_file is not None else jnp.zeros((mesh.n_cells, center.size)),
            state.H,
            jnp.asarray(center),
            calculation=params["flow_param_a_calculation"],
            default_a=params.get("default_flow_param_a", 0.0),
            rho_ice=params["rho_ice"],
        )
        return _sia_interface_velocity(mesh, self.geometry, state, a, params)

    def solve(self, mesh: Mesh, state: ModelState, params: dict) -> jax.Array:
        """The protocol's output: the depth-averaged edge-normal velocity, in m/yr.

        It is the sigma-weighted mean of the layer means, the collapse MALI's own advection uses.

        Args:
            mesh: The mesh.
            state: The state.
            params: The physics configuration.

        Returns:
            The velocity on edges.
        """
        u_if = self.interface_velocity(mesh, state, params)  # (E, L+1) m/s
        iface, _ = layer_sigma(params["layer_thickness_fractions"])
        fractions = jnp.asarray(np.diff(iface))
        layer_mean = 0.5 * (u_if[:, :-1] + u_if[:, 1:])
        return jnp.sum(fractions[None, :] * layer_mean, axis=1) * SECONDS_PER_YEAR
