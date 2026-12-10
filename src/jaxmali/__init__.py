"""jaxmali: differentiable MALI, a JAX prognostic core around the first-order velocity solve.

JAX owns the prognostic time loop (thickness, temperature and the forcing records, one
``lax.scan``); the first-order (Blatter–Pattyn) velocity is quasi-static, solved to convergence each
step, and enters the scan as one implicit-differentiation node. MALI is the reference: fidelity
tests compare against MALI's own outputs.

Importing the package enables float64, which correctness requires. jax defaults to float32 and
truncates silently: a gradient transpose in float32 loses about 8 digits. ``tests/conftest.py``
enables x64 for the whole suite, so no test would show the loss, and the package does not rely on
its callers to enable it. No configuration computes the gradients of this model in float32.
"""

import jax

jax.config.update("jax_enable_x64", True)

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh

__all__ = ["Mesh", "ModelState"]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "adaptive_dt": "jaxmali.model",
    "adaptive_dt_unaligned": "jaxmali.model",
    "adaptive_head": "jaxmali.model",
    "after_first_solve": "jaxmali.model",
    "cfl_bound_s": "jaxmali.model",
    "cfl_gate": "jaxmali.model",
    "cg_gram": "jaxmali.optimize",
    "cg_projection": "jaxmali.optimize",
    "checkpointed": "jaxmali.model",
    "cold_start_split": "jaxmali.model",
    "compose": "jaxmali.model",
    "compose_from_config": "jaxmali.model",
    "ew_forcing": "jaxmali.optimize",
    "forcing_read": "jaxmali.model",
    "held_step_s": "jaxmali.model",
    "hybrid_length_factor": "jaxmali.optimize",
    "hybrid_next_length": "jaxmali.optimize",
    "inb_theta": "jaxmali.optimize",
    "krylov_hybrid_step": "jaxmali.optimize",
    "noise_length": "jaxmali.optimize",
    "noise_level": "jaxmali.optimize",
    "postflight_adaptive": "jaxmali.model",
    "read_cg_record": "jaxmali.optimize",
    "reference_dir": "jaxmali.reference",
    "remask_after_init": "jaxmali.model",
    "rk_combination_start": "jaxmali.model",
    "save_solver_callbacks": "jaxmali.model",
    "served_hvp": "jaxmali.optimize",
    "ssp_rk_process": "jaxmali.model",
    "steihaug_cg": "jaxmali.optimize",
    "stops_at_violation": "jaxmali.model",
    "to_boundary": "jaxmali.optimize",
    "to_next_force_s": "jaxmali.model",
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
