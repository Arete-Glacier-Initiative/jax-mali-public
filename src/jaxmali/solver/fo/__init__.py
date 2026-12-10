"""The JAX-owned first-order (Blatter–Pattyn) solver.

The assembly is Albany's exact FO residual as a plain JAX function, entry-identical to the banked
truth (the ``assemblytruth_*`` bundles) on both the exported grid (`fo_grid_from_bank`) and our
constructed one (`fo_grid_from_construction`: mesh/fem.py with extent's masks, extension and
geometry columns). Physical laws are imported from `parameterizations/` (see assembly.py's
docstring). The solve (PETSc) sits behind the backend protocol.
"""

from jaxmali.solver.fo.assembly import (
    FOGrid,
    capacity_lateral_union,
    cut_triangle_quadrature,
    det3,
    di_qp_layers,
    di_qp_temperature,
    dissipation_block,
    fo_grid_from_bank,
    fo_grid_from_construction,
    fo_lateral_weight_of_thickness,
    fo_residual,
    fo_residual_cotangent,
    fo_residual_second_order,
    fo_residual_tangent,
    geometry_pullback,
    geometry_tangent,
    i4_wedge_basis,
    layered_rule,
    map_elements_into,
    map_elements_pinned,
    n_eff_constant,
    qp_strain_and_viscosity,
    state_tangent,
    theta_state,
    wedge_basis,
)

# `head` pulls in petsc4py through `solve`, so it is imported lazily: a capability probe or a docs
# build must not require PETSc.
_HEAD_NAMES = (
    "FOBackend",
    "FOSolver",
    "fo_thermal_velocity_process",
    "fo_forward_thermal_velocity_process",
)


#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "FOSolveContext": "jaxmali.solver.fo.solve",
    "adjoint_forwarded_options": "jaxmali.solver.fo.solve",
    "ambient_device": "jaxmali.solver.fo.head",
    "balanced_column_cut": "jaxmali.solver.fo.solve",
    "build_fo_jacobian_loops": "jaxmali.solver.fo.jacobian",
    "build_fo_jacobian_vectorised": "jaxmali.solver.fo.jacobian",
    "coarse_prolongator": "jaxmali.solver.fo.solve",
    "column_structure": "jaxmali.solver.fo.solve",
    "element_ownership": "jaxmali.solver.fo.solve",
    "element_ownership_for_rank": "jaxmali.solver.fo.solve",
    "fields_from_payload": "jaxmali.solver.fo.solve",
    "fields_payload": "jaxmali.solver.fo.solve",
    "fo_jacobian_values": "jaxmali.solver.fo.jacobian",
    "fo_solve": "jaxmali.solver.fo.solve",
    "grid_from_payload": "jaxmali.solver.fo.solve",
    "grid_payload": "jaxmali.solver.fo.solve",
    "heating_split": "jaxmali.solver.fo.head",
    "host_ticks": "jaxmali.solver.fo.head",
    "pull_out_of": "jaxmali.solver.fo.head",
    "refuse_in_callback_autotuning": "jaxmali.solver.fo.head",
    "scatter_perm": "jaxmali.solver.fo.jacobian",
    "spatial_column_order": "jaxmali.solver.fo.solve",
    "top_descending": "jaxmali.solver.fo.head",
    "walk_arrays": "jaxmali.solver.fo.solve",
}


def __getattr__(name: str) -> object:
    """Import a name of the package's modules on first use.

    A PETSc-backed name is `jaxmali.solver.fo.head`'s, and any other is the module's that
    `_LAZY` maps it to.

    Args:
        name: The attribute requested of the package.

    Returns:
        The named class or function.

    Raises:
        AttributeError: The package has no attribute of that name.
    """
    target = _LAZY.get(name)
    if target is not None:
        import importlib

        return getattr(importlib.import_module(target), name)
    if name in _HEAD_NAMES:
        import jaxmali.solver.fo.head as _head

        return getattr(_head, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FOGrid",
    "fo_grid_from_bank",
    "fo_grid_from_construction",
    "fo_residual",
    *_HEAD_NAMES,
    "capacity_lateral_union",
    "cut_triangle_quadrature",
    "det3",
    "di_qp_layers",
    "di_qp_temperature",
    "dissipation_block",
    "fo_lateral_weight_of_thickness",
    "fo_residual_cotangent",
    "fo_residual_second_order",
    "fo_residual_tangent",
    "geometry_pullback",
    "geometry_tangent",
    "i4_wedge_basis",
    "layered_rule",
    "map_elements_into",
    "map_elements_pinned",
    "n_eff_constant",
    "qp_strain_and_viscosity",
    "state_tangent",
    "theta_state",
    "wedge_basis",
]
