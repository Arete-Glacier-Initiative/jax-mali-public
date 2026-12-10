"""The velocity solver family: the momentum balance.

One general engine, several backends: :class:`DiagnosticSolver` carries the callback /
``custom_vjp`` node machinery for any external solver; a solver is a backend + a capability table +
an output convention. The general side is here (``base``, ``capabilities``, ``diagnostic``); the
owned FO solver is :mod:`jaxmali.solver.fo`, and MALI's output format and file readers are
:mod:`jaxmali.solver.mali`. Importing this package does not pull in a backend.

The re-exports are lazy (PEP 562), so importing ``jaxmali.solver.*`` does not import ``base`` and
``diagnostic`` and everything they reach. The names ``__all__`` lists are also imported under
``if TYPE_CHECKING:``, which runs nothing, for the tools that read names. Every call site imports
these names from their submodules.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jaxmali.solver.base import VelocitySolver
    from jaxmali.solver.diagnostic import DiagnosticSolver, OutputConvention

__all__ = [
    "VelocitySolver",
    "DiagnosticSolver",
    "OutputConvention",
]

#: name -> the submodule that defines it, imported on first use
_LAZY = {
    "VelocitySolver": "jaxmali.solver.base",
    "DiagnosticSolver": "jaxmali.solver.diagnostic",
    "OutputConvention": "jaxmali.solver.diagnostic",
    "SIASolver": "jaxmali.solver.sia",
    "layer_sigma": "jaxmali.solver.sia",
    "adjoint_rtol_for_case": "jaxmali.solver.factory",
    "capacity_for_case": "jaxmali.solver.factory",
    "derivative_pc_for_case": "jaxmali.solver.factory",
    "fast_ice_limit": "jaxmali.solver.factory",
    "identity_convention": "jaxmali.solver.diagnostic",
    "linearization_held_for_case": "jaxmali.solver.factory",
    "linearization_retention_for_case": "jaxmali.solver.factory",
    "linearization_scope_for_case": "jaxmali.solver.factory",
}


def __getattr__(name: str) -> object:
    """Resolve a re-export on first use (PEP 562).

    Args:
        name: The attribute requested of the package.

    Returns:
        The named class or function of the submodule `_LAZY` maps it to.

    Raises:
        AttributeError: The package has no attribute of that name.
    """
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target), name)


def __dir__() -> list:
    return sorted(set(globals()) | set(_LAZY))
