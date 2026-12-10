"""The inversion layer: the application layer that owns the objective.

The split between the optimizer and the objective:

* `optimize.py` owns the optimizer: the methods (L-BFGS, Gauss–Newton and Newton–CG) and their
  dispatch, the stopping rule and the budget record. It never defines a cost.
* `inversion/` owns the objective: the 4D-Var cost (the weights, the misfit under an error
  covariance, the prior, the Tikhonov regularizer) and the case-target readers, assembled into the
  cost handed to the optimizer.

Observation sets on a case's cells, and the operator that forms the model's value of each, are
`data/`'s; MALI-output readers live with their model (`solver/mali/output.py`). Neither is
`validation/`'s (benchmark metrics and conformance).

`test_architecture.py`'s layer table enforces the direction: it refuses an import of `inversion/` or
`data/` from `optimize.py` and from every model layer, so neither the optimizer nor the model knows
about observations or the cost.
"""

from jaxmali.inversion.objective import (
    thickness_misfit,
    velocity_misfit,
    velocity_misfit_curvature,
)
from jaxmali.inversion.observations import (
    column_rate_factor,
    conversion_effective_pressure,
    nearest_fill,
    set_split,
    split_precision,
    start_masks,
    surface_elevation_change,
    surface_elevation_epochs_from_case,
    surface_velocity_epochs_from_case,
    surface_velocity_observations_from_grid,
    uniform_prior_controls,
    window_series_weight,
)
from jaxmali.inversion.problem import (
    CellSetProblem,
    SurfaceVelocityElevationProblem,
    SurfaceVelocityProblem,
    after_record,
    record_token,
)
from jaxmali.inversion.regularization import (
    CONTROL_GAMMA_SCALE,
    area_balanced_preconditioner,
    prior_preconditioner,
    tikhonov,
    tikhonov_operator,
    tikhonov_terms,
    voronoi_slope_energy,
)

__all__ = [
    "SurfaceVelocityProblem",
    "SurfaceVelocityElevationProblem",
    "surface_elevation_change",
    "surface_elevation_epochs_from_case",
    "tikhonov",
    "tikhonov_operator",
    "prior_preconditioner",
    "area_balanced_preconditioner",
    "voronoi_slope_energy",
    "CONTROL_GAMMA_SCALE",
    "tikhonov_terms",
    "velocity_misfit",
    "velocity_misfit_curvature",
    "thickness_misfit",
    "uniform_prior_controls",
    "column_rate_factor",
    "conversion_effective_pressure",
    "nearest_fill",
    "surface_velocity_observations_from_grid",
    "surface_velocity_epochs_from_case",
    "CellSetProblem",
    "after_record",
    "record_token",
    "set_split",
    "split_precision",
    "start_masks",
    "window_series_weight",
]

#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "ExperimentConfig": "jaxmali.inversion.study",
    "FixedStep": "jaxmali.inversion.walks",
    "LowRankHessian": "jaxmali.inversion.hessian",
    "WalkProtocol": "jaxmali.inversion.walks",
    "background_support": "jaxmali.inversion.cost",
    "cost_from_text": "jaxmali.inversion.cost",
    "dt_lengthen_n": "jaxmali.inversion.walks",
    "dt_retry_n": "jaxmali.inversion.walks",
    "experiment_key": "jaxmali.inversion.study",
    "flicker_census": "jaxmali.inversion.walks",
    "gradient_readout": "jaxmali.inversion.walks",
    "outer_loop_ran": "jaxmali.inversion.study",
    "slopes": "jaxmali.inversion.hessian_taylor",
    "walk_flips": "jaxmali.inversion.walks",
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
