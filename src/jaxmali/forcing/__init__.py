"""Prescribed forcing: mass-balance providers, the forcing streams and ocean thermal forcing."""

from jaxmali.forcing.smb import (
    constant_smb,
    field_series_from_file,
    piecewise_constant_smb,
    smb_from_file,
)

__all__ = ["constant_smb", "field_series_from_file", "piecewise_constant_smb", "smb_from_file"]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "alarm_grid": "jaxmali.forcing.streams",
    "forcing_records_spelling": "jaxmali.forcing.streams",
    "step_blocks": "jaxmali.forcing.streams",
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
