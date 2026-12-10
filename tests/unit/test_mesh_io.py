"""`load_mpas_mesh` on the real mali-smoke-test grid, and operator identities on it.

Data-gated: point `JAXMALI_REFERENCE_DIR` at a root holding the `mali-smoke-test` bundle.

The bundle grid (an idealized circular-shelf case) is a regular 1250 m planar hex lattice, so the
identities that are exact on the synthetic square lattice hold here too, to accumulated-roundoff
tolerances rather than construction-exact (the grid file carries ~1e-12 relative geometry noise).
"""

import pathlib
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import pytest

from jaxmali.mesh.io import load_mpas_mesh
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.operators import cell_to_edge, divergence, grad_edge
from jaxmali.mesh.synthetic import uniform_flow_on_edges

if TYPE_CHECKING:
    import jax

pytestmark = pytest.mark.benchmark


# ── Loader contract on the known fixture ─────────────────────────────────────────────


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_smoke_grid_counts(smoke_mesh: Mesh) -> None:
    """Fixture-pinned: 1840 cells; 5349 of 5691 edges are interior; 1672 interior cells.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    assert smoke_mesh.n_cells == 1840
    assert smoke_mesh.n_edges == 5349
    assert int(jnp.sum(smoke_mesh.interior_cell_mask)) == 1672


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_indices_zero_based_in_range_nondegenerate(smoke_mesh: Mesh) -> None:
    """The edge connectivity is 0-based int32, in range, and joins two distinct cells.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    coe = smoke_mesh.cells_on_edge
    assert coe.dtype == jnp.int32
    assert int(coe.min()) >= 0
    assert int(coe.max()) < smoke_mesh.n_cells
    assert bool(jnp.all(coe[:, 0] != coe[:, 1]))


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_geometry_positive(smoke_mesh: Mesh) -> None:
    """Cell areas and both edge lengths are positive.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    assert bool(jnp.all(smoke_mesh.area_cell > 0))
    assert bool(jnp.all(smoke_mesh.dv_edge > 0))
    assert bool(jnp.all(smoke_mesh.dc_edge > 0))


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_dc_edge_matches_cell_center_distance(smoke_mesh: Mesh) -> None:
    """The coordinates' edge gradient is a unit normal, so ``dc_edge`` is the center distance.

    This checks the geometry and the connectivity together, through the operators.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    nx = grad_edge(smoke_mesh, cast("jax.Array", smoke_mesh.x_cell))
    ny = grad_edge(smoke_mesh, cast("jax.Array", smoke_mesh.y_cell))
    assert jnp.allclose(nx**2 + ny**2, 1.0, atol=1e-12)


def test_rejects_spherical(tmp_path: pathlib.Path) -> None:
    """A spherical mesh is refused from its attributes alone, before any variable is read.

    Args:
        tmp_path: Where the mesh file is written.
    """
    import xarray as xr

    path = str(tmp_path / "sphere.nc")
    xr.Dataset(attrs={"on_a_sphere": "YES"}).to_netcdf(path)
    with pytest.raises(NotImplementedError, match="spherical"):
        load_mpas_mesh(path)


def _write_line_mesh(
    path: str,
    cells_on_edge: list[tuple[int, int]],
    dc_edge: list[float],
    attrs: dict[str, object],
) -> None:
    """Write three cells at x = 0, 1, 2 (unit spacing) with the given edges.

    Args:
        path: The file to write.
        cells_on_edge: Each edge's two cells, 1-based.
        dc_edge: Each edge's cell-center distance.
        attrs: The file's global attributes.
    """
    import numpy as np
    import xarray as xr

    n_e = len(dc_edge)
    counts = np.zeros(3, dtype=np.int64)
    for a, b in cells_on_edge:
        counts[a - 1] += 1
        counts[b - 1] += 1
    xr.Dataset(
        {
            "cellsOnEdge": (("nEdges", "TWO"), np.asarray(cells_on_edge, dtype=np.int64)),
            "dcEdge": (("nEdges",), np.asarray(dc_edge, dtype=float)),
            "dvEdge": (("nEdges",), np.ones(n_e)),
            "areaCell": (("nCells",), np.ones(3)),
            "xCell": (("nCells",), np.array([0.0, 1.0, 2.0])),
            "yCell": (("nCells",), np.zeros(3)),
            "nEdgesOnCell": (("nCells",), counts),
        },
        attrs=attrs,
    ).to_netcdf(path)


def test_accepts_periodic_attribute_when_connectivity_does_not_wrap(
    tmp_path: pathlib.Path,
) -> None:
    """A grid declared periodic whose connectivity does not wrap is accepted.

    compass's MISMIP+ grid declares ``is_periodic = YES`` but stores non-wrapping connectivity, so
    the attribute must not be the test (`mesh/io.py`'s docstring).

    Args:
        tmp_path: Where the mesh file is written.
    """
    path = str(tmp_path / "declared_periodic.nc")
    _write_line_mesh(path, [(1, 2), (2, 3)], [1.0, 1.0], {"is_periodic": "YES", "x_period": 3.0})
    mesh = load_mpas_mesh(path)
    assert mesh.n_cells == 3
    assert mesh.n_edges == 2


def test_rejects_wrapped_connectivity(tmp_path: pathlib.Path) -> None:
    """Connectivity that wraps is refused.

    An edge joining the two ends: ``dcEdge`` says 1, the coordinates say 2. That would break
    `dofmap.build_edge_interp`'s coordinate differences.

    Args:
        tmp_path: Where the mesh file is written.
    """
    path = str(tmp_path / "wrapped.nc")
    _write_line_mesh(path, [(1, 2), (2, 3), (1, 3)], [1.0, 1.0, 1.0], {"is_periodic": "NO"})
    with pytest.raises(NotImplementedError, match="wrap"):
        load_mpas_mesh(path)


# ── Operator identities, ported from the synthetic mesh (test_mesh_operators.py) ──────


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_divergence_of_uniform_flow_is_zero_interior(smoke_mesh: Mesh) -> None:
    """Uniform flow through constant thickness has zero divergence away from the boundary.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    u = uniform_flow_on_edges(smoke_mesh, vx=100.0, vy=-40.0)
    flux = u * smoke_mesh.dv_edge  # constant "thickness" of 1
    div = divergence(smoke_mesh, flux)
    assert jnp.allclose(jnp.where(smoke_mesh.interior_cell_mask, div, 0.0), 0.0, atol=1e-13)


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_total_divergence_is_zero(smoke_mesh: Mesh) -> None:
    """Boundary edges were dropped at load, so every stored edge cancels in pairs.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    u = uniform_flow_on_edges(smoke_mesh, vx=37.0, vy=91.0)
    flux = u * smoke_mesh.dv_edge * (1.0 + 0.1 * jnp.arange(smoke_mesh.n_edges))
    total = jnp.sum(divergence(smoke_mesh, flux) * smoke_mesh.area_cell)
    assert jnp.abs(total) < 1e-12 * jnp.sum(jnp.abs(flux))


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_grad_edge_exact_for_linear_field(smoke_mesh: Mesh) -> None:
    """Edge-normal gradient of f = a*x + b*y is exactly (a, b) projected on edge normals.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    a, b = 3.0e-3, -7.0e-3
    f = a * smoke_mesh.x_cell + b * smoke_mesh.y_cell
    expected = uniform_flow_on_edges(smoke_mesh, vx=a, vy=b)
    assert jnp.allclose(grad_edge(smoke_mesh, cast("jax.Array", f)), expected, atol=1e-12)


@pytest.mark.fidelity  # reads reference data / constructs a solver — not fast tier
def test_cell_to_edge_preserves_constant(smoke_mesh: Mesh) -> None:
    """A constant cell field is the same constant on every edge.

    Args:
        smoke_mesh: The mali-smoke-test grid.
    """
    assert jnp.allclose(cell_to_edge(smoke_mesh, jnp.full(smoke_mesh.n_cells, 5.0)), 5.0)
