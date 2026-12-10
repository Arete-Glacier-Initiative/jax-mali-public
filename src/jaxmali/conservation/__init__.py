"""The prognostic equations: mass (thickness), energy (temperature) and layer transport.

The composer, what the model is per step, sits above them in :mod:`jaxmali.model`; each equation's
``Process`` factory lives here with its capability (``mass.continuity_process``,
``energy.temperature_process``).
"""

from jaxmali.conservation.mass import continuity_process, continuity_step

__all__ = ["continuity_step", "continuity_process"]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "accumulation_weighted_air_temperature": "jaxmali.conservation.energy",
    "computed_once": "jaxmali.conservation.transport",
    "dsigma_terms": "jaxmali.conservation.energy",
    "fct_geometry": "jaxmali.conservation.transport",
    "fct_layer": "jaxmali.conservation.transport",
    "fct_masks": "jaxmali.conservation.transport",
    "fct_thickness": "jaxmali.conservation.transport",
    "migs": "jaxmali.conservation.transport",
    "temperature_process": "jaxmali.conservation.energy",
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
