"""The model's state, its configuration, its constants and calendar, and the controls."""

from jaxmali.core.state import ModelState

__all__ = ["ModelState"]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "ControlTransform": "jaxmali.core.controls",
    "case_departures": "jaxmali.core.config",
    "check_coverage": "jaxmali.core.coverage",
    "config_from_namelist": "jaxmali.core.config",
    "config_from_template": "jaxmali.core.config",
    "derivation_from_template": "jaxmali.core.config",
    "fo_spellings_from_text": "jaxmali.core.config",
    "forcing_digest": "jaxmali.core.config",
    "forcing_identity": "jaxmali.core.config",
    "forcing_stream_census": "jaxmali.core.streams",
    "namelist_value": "jaxmali.core.config",
    "operator_configuration_ran": "jaxmali.core.config",
    "option_census": "jaxmali.core.coverage",
    "output_streams_from_text": "jaxmali.core.streams",
    "record_forcing_digests": "jaxmali.core.config",
    "reference_build": "jaxmali.core.config",
    "surface_anchored_thickness": "jaxmali.core.controls",
    "verify_forcing_lineage": "jaxmali.core.config",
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
