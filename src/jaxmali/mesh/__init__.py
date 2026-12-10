"""The MPAS Voronoi mesh: its pytree, its readers, synthetic meshes and the spatial operators."""

from jaxmali.mesh.io import edge_field_on_mesh, load_mpas_mesh
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.operators import (
    cell_to_edge,
    divergence,
    flood_fill_hops,
    grad_edge,
    halo_pair,
    halo_stencil,
    neighbor_table,
    pang_solve,
    stencil_census,
    stencil_radius,
)
from jaxmali.mesh.synthetic import (
    synthetic_mask_adjacency,
    synthetic_planar_mesh,
    uniform_flow_on_edges,
)

__all__ = [
    "Mesh",
    "divergence",
    "grad_edge",
    "cell_to_edge",
    "edge_field_on_mesh",
    "load_mpas_mesh",
    "synthetic_planar_mesh",
    "flood_fill_hops",
    "halo_pair",
    "halo_stencil",
    "neighbor_table",
    "pang_solve",
    "stencil_census",
    "stencil_radius",
    "synthetic_mask_adjacency",
    "uniform_flow_on_edges",
]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "CellPartition": "jaxmali.mesh.partition",
    "LocalMesh": "jaxmali.mesh.partition",
    "cell_partition": "jaxmali.mesh.partition",
    "fem_triangle_vertices": "jaxmali.mesh.fem",
    "local_mesh": "jaxmali.mesh.partition",
    "sorted_unique": "jaxmali.mesh.fem",
    "uniform_cut": "jaxmali.mesh.partition",
}


def __getattr__(name: str) -> object:
    """Import a name of the package's modules on first use.

    Args:
        name: The attribute requested of the package.

    Returns:
        The named function or class of the module `_LAZY` maps it to.

    Raises:
        AttributeError: The package has no attribute of that name.
    """
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target), name)
