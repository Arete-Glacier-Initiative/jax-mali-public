"""Validation against MALI: comparison metrics and the backend conformance suite."""

from jaxmali.validation.benchmarks import relative_error

__all__ = ["relative_error"]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "check_adjoint_matches_fd": "jaxmali.validation.conformance",
    "check_derivative_modes_declared": "jaxmali.validation.conformance",
    "check_determinism": "jaxmali.validation.conformance",
    "check_obligations_total": "jaxmali.validation.conformance",
    "check_output_spec": "jaxmali.validation.conformance",
    "check_refusals": "jaxmali.validation.conformance",
    "check_run_directory": "jaxmali.validation.conformance",
    "parse_run_config": "jaxmali.validation.conformance",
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
