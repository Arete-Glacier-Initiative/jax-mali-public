"""The parameterizations: state-derived laws.

Melt laws (``melt``), calving and front maintenance (``front``), basal friction (``friction``),
subglacial hydrology (``hydrology``), rheology (``rheology``), the surface climate's corrections
(``surface``), and the ice extent capability (``extent``: flotation geometry, masks, marine
extension).
"""

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "LapsedField": "jaxmali.parameterizations.surface",
    "Threshold": "jaxmali.parameterizations.thresholds",
    "and_last": "jaxmali.parameterizations.extent",
    "bmb_flotation_width_from_config": "jaxmali.parameterizations.melt",
    "by_name": "jaxmali.parameterizations.thresholds",
    "calving_mask_process": "jaxmali.parameterizations.front",
    "connected_ocean_mask": "jaxmali.parameterizations.melt",
    "crevasse_depth_calving_process": "jaxmali.parameterizations.damage",
    "crevasse_depths": "jaxmali.parameterizations.damage",
    "cut_candidates": "jaxmali.parameterizations.free_components",
    "damage_threshold_calving": "jaxmali.parameterizations.damage",
    "demotion_boolean": "jaxmali.parameterizations.extent",
    "effective_pressure_ocean_connection": "jaxmali.parameterizations.hydrology",
    "face_melt_process": "jaxmali.parameterizations.front",
    "fed_tip_promoted": "jaxmali.parameterizations.extent",
    "finalize_damage": "jaxmali.parameterizations.damage",
    "front_ablation": "jaxmali.parameterizations.front",
    "front_fractions": "jaxmali.parameterizations.front",
    "front_geometry": "jaxmali.parameterizations.front_geometry",
    "front_masks": "jaxmali.parameterizations.front",
    "grounded_fringe_excluded": "jaxmali.parameterizations.melt",
    "hanging_pieces": "jaxmali.parameterizations.free_components",
    "hanging_pieces_dfs": "jaxmali.parameterizations.free_components",
    "immersed_ratio": "jaxmali.parameterizations.extent",
    "is_closed": "jaxmali.parameterizations.thresholds",
    "ismip6_basal_melt": "jaxmali.parameterizations.melt",
    "ismip6_bmb_provider": "jaxmali.parameterizations.melt",
    "ismip6_floating_basal_mass_bal": "jaxmali.parameterizations.melt",
    "ismip6_tf_at_draft": "jaxmali.parameterizations.melt",
    "jump_sites": "jaxmali.parameterizations.thresholds",
    "lapse_correction": "jaxmali.parameterizations.surface",
    "mali_vertical_grid": "jaxmali.parameterizations.damage",
    "marine_extension_map": "jaxmali.parameterizations.extent",
    "mismip_basal_melt": "jaxmali.parameterizations.melt",
    "mismip_bmb_provider": "jaxmali.parameterizations.melt",
    "node_graph": "jaxmali.parameterizations.free_components",
    "open_rows": "jaxmali.parameterizations.thresholds",
    "or_last": "jaxmali.parameterizations.extent",
    "principal_strain_rates": "jaxmali.parameterizations.damage",
    "principal_stresses": "jaxmali.parameterizations.damage",
    "ramp_sites_that_cannot_converge": "jaxmali.parameterizations.thresholds",
    "remove_icebergs_process": "jaxmali.parameterizations.front",
    "remove_small_islands_process": "jaxmali.parameterizations.front",
    "restore_calving_front_process": "jaxmali.parameterizations.front",
    "route_marine_extension_gradient": "jaxmali.parameterizations.extent",
    "rows_without_a_closing_gate": "jaxmali.parameterizations.thresholds",
    "scale_separated": "jaxmali.parameterizations.thresholds",
    "screen": "jaxmali.parameterizations.thresholds",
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
