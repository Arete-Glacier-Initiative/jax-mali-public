"""MALI's side of the comparison: MALI's output format and the readers of MALI's and Albany's files.

``output.py`` writes MALI's output, restart and analysis-member files; ``registry.py`` (with
``registry.json``) is MALI's field registry, ``fields.py`` the field definitions and ``analysis.py``
the analysis members. ``dofmap.py`` maps Albany's degrees of freedom onto the mesh (Albany's Debug
Output, which the assembly gates read), ``adapter.py`` takes Albany's cell velocities to MPAS edges,
``marshal.py`` mirrors Albany's mesh updater, and ``capabilities.py`` is MALI's capability
table, which the cross-solver gates compare with the FO backend's.
"""

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "RunWriter": "jaxmali.solver.mali.output",
    "StreamManager": "jaxmali.solver.mali.output",
    "annual_records": "jaxmali.solver.mali.output",
    "append_output_state": "jaxmali.solver.mali.output",
    "attribute_as_written": "jaxmali.solver.mali.registry",
    "basal_speed": "jaxmali.solver.mali.fields",
    "bmb_applied": "jaxmali.solver.mali.fields",
    "build_edge_interp": "jaxmali.solver.mali.dofmap",
    "closure_inputs": "jaxmali.solver.mali.fields",
    "closure_members": "jaxmali.solver.mali.analysis",
    "days": "jaxmali.solver.mali.fields",
    "fem_vertex_cells": "jaxmali.solver.mali.dofmap",
    "floating_bmb": "jaxmali.solver.mali.fields",
    "forward_edge_velocity": "jaxmali.solver.mali.adapter",
    "forward_layer_velocities": "jaxmali.solver.mali.adapter",
    "global_attrs": "jaxmali.solver.mali.output",
    "global_stats_terms": "jaxmali.solver.mali.analysis",
    "grounded_bmb": "jaxmali.solver.mali.fields",
    "grounded_smb_applied": "jaxmali.solver.mali.fields",
    "grounded_to_floating": "jaxmali.solver.mali.fields",
    "grounding_line_flux": "jaxmali.solver.mali.fields",
    "mali_cells_on_edge": "jaxmali.solver.mali.fields",
    "mask_is_floating_ice_int": "jaxmali.solver.mali.analysis",
    "mask_is_grounded_ice_int": "jaxmali.solver.mali.analysis",
    "mask_is_grounding_line": "jaxmali.solver.mali.analysis",
    "masks": "jaxmali.solver.mali.fields",
    "mesh_attributes_from_grid": "jaxmali.solver.mali.fields",
    "model_inputs": "jaxmali.solver.mali.input",
    "movingtop_consistent_bed": "jaxmali.solver.mali.marshal",
    "movingtop_surface": "jaxmali.solver.mali.marshal",
    "open_output_state": "jaxmali.solver.mali.output",
    "output_record": "jaxmali.solver.mali.output",
    "read_mm_array": "jaxmali.solver.mali.dofmap",
    "read_xtime": "jaxmali.solver.mali.output",
    "regional_stats_terms": "jaxmali.solver.mali.analysis",
    "seconds_to_xtime": "jaxmali.solver.mali.output",
    "sim_start": "jaxmali.solver.mali.fields",
    "smb_applied": "jaxmali.solver.mali.fields",
    "struct_members": "jaxmali.solver.mali.registry",
    "upwind_cell": "jaxmali.solver.mali.analysis",
    "write_output_state": "jaxmali.solver.mali.output",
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
