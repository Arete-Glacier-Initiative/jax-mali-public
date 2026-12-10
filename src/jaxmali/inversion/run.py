"""The inversion from a case, as one call.

The cost's head (the case's options, epochs, terms, sets and prior), the walk an evaluation runs,
the method dispatch and the inversion's record.

Gates read its nested walk closures by their text, so they stay in this one function. Its caller
reads argv and the environment and hands it what it needs.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import json
import os
import time
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.inversion.regularization import case_converted_prior, case_rate_factor
from jaxmali.inversion.walks import (
    STATE_REFUSALS,
    bank_point,
    bank_schedule,
    clear_walk_bank,
    closure_check,
    commit_walk,
    dynamic_bit,
    gradient_walk,
    hessian_vector_walk,
    log_walk,
    materialised_or_refused,
    misfit_hessian_vector,
    note_refused,
    note_trial,
    observe_banked,
    observe_support,
    observed_velocity,
    record_point,
    seeded_trial_cost,
    take_walk_bank,
    uv_history_bank,
    velocity_and_thickness,
    velocity_of,
    walk_dynamic,
    walk_key,
    walk_mark,
    walk_spent,
    write_dt_control,
)
from jaxmali.optimize import (
    cg_record_append,
    cg_record_bank,
    cg_record_path,
    descent_table,
    resume_state_path,
    save_loop_state,
    waypoint_bank_entries,
    waypoint_metrics,
)
from jaxmali.runtime.records import (
    GN_FORWARD_MARKER,
    INNER_SOLVE_MARKER,
    JAC_RETAIN_MARKER,
    OUTER_LOOP_MARKER,
    close_arm_meta,
    format_configuration_line,
    jac_store_reading,
    lin_store_line,
    newton_per_solve,
    operator_logs,
    operator_stack,
    peak_rss_table,
    solve_counts,
)
from jaxmali.solver.factory import store_bounds_line

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState
    from jaxmali.inversion.problem import CellSetProblem
    from jaxmali.inversion.study import ExperimentConfig
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Model, Process, Trajectory
    from jaxmali.solver.fo.head import FOSolver

#: What `--resume` carries: ``carry``, the trust region's whole state from the checkpoint's sidecar;
#: ``controls``, the replaced behaviour, the controls alone
RESUME_STATES: tuple = ("carry", "controls")


#: What a held step over its own raw advective bound does: ``abort`` refuses the walk as MALI's
#: fixed-dt mode aborts; ``record`` banks and prints the overs and refuses nothing. A held step is
#: the run's choice and the run has no means of shortening it, so the bound is not a rule it can
#: keep: refused trials on a fast-changing state drive the region to its floor. A walk the step
#: makes unstable still fails, as a forward
DT_CFL_RULES = ("abort", "record")


#: The inversion methods. ``lbfgs`` is `optax.lbfgs` at its defaults (H_0 = gamma_k I); every other
#: name differs from it in exactly one thing, which is what makes the comparison a comparison.
INVERSION_METHODS = (
    "lbfgs",  # the baseline, unpreconditioned
    "lbfgs-precond",  # the same optimizer, H_0 = T^-1
    "gauss-newton",  # trust-region CG on A^T D A + T
    "newton-cg",  # the same loop on the FULL reduced Hessian (Steihaug)
    # ``lbfgs-precond``'s conditioning without its cell-size redistribution: the same optimizer and
    # the same loop as ``lbfgs-precond``; the one thing that differs is the metric
    # (`regularization.area_balanced_preconditioner`)
    "lbfgs-balanced",
)


def run_inversion(
    *,
    model: "Model",
    solver: "FOSolver",
    mesh: "Mesh",
    cfg: "Config",
    template: str,
    out_dir: str,
    tag: str,
    rank: int,
    say: "Callable[..., None]",
    method: str,
    step_capacity: int,
    #: `Model.run`'s `dt_derivative` / `dt_limit` for every walk of the run (empty: the defaults,
    #: `held` and `none`), the caller's arguments in `dt_fixed`'s shape
    forward_opts: "dict | None" = None,
    #: The seam node this run ran on, banked with every operator figure. A parameter rather than a
    #: re-read of the flag, because the caller already resolved the default and a figure quoted
    #: against the wrong node is the confound the operator owner row exists to prevent.
    node_kind: str = "custom_vjp",
    # the model time (whole years from the case start) of a restarted model's state0 (`--state0`); 0
    # is a cold start
    t0_years: int = 0,
    #: the run's options, an `inversion.study.ExperimentConfig`
    xcfg: "ExperimentConfig",
    #: read by the caller (no module of `src/` reads argv or the environment):
    #: ``JAXMALI_INVERT_COLD``, ``JAXMALI_ARTIFACTS_DIR`` and ``--state0``, as it found them
    invert_cold: str,
    artifacts_dir: str,
    state0: "str | None",
) -> int:
    """**The inversion, on the production PATH.**.

    The cost is `model.run(controls=…)`: the same composed tuple, the same traced scan, the same
    velocity node a forward run steps, read through `FOSolver.surface_velocity` and scored by
    `inversion/`'s reproduction of Barnes et al. (2021) eq. 6 + eq. 7. **There is no second seam.**
    The Gauss–Newton and Newton-CG products are `problem.hessian_operator`'s composed `jax.jvp` /
    `jax.vjp` / `jax.jvp(jax.grad(.))` of this same cost through the node. A product assembled by
    hand on the backend object (`be.tangent` / `be.adjoint` / `be.hvp`) would bypass the node the
    forward ran on, so `--node-kind primitive` would reach the forward and not the derivatives, and
    a hand-written chain rule can drop the log10 control's own curvature. The inversion path and the
    production path are the same path rather than two paths gated equal, and this function is what
    that costs.

    **The snapshot is `n_intervals = 0`**, MALI's own record-0 diagnostic
    (`model._forward_startup`), so the same entry serves a snapshot and a transient and the case
    decides which.

    **Checkpoint every improvement, not only at the end**: the measuring-test convention applied to
    a driver, so a run killed mid-descent keeps what it had.

    Args:
        model: The composed model each walk runs.
        solver: The FO solver the velocity node solves with.
        mesh: The MPAS mesh.
        cfg: The case's configuration.
        template: The case directory.
        out_dir: The run's output directory.
        tag: The run's name in its outputs.
        rank: This process's MPI rank.
        say: The run's log.
        method: The optimizer: one of ``INVERSION_METHODS``.
        step_capacity: The slots per forcing interval of a walk's scan.
        forward_opts: ``Model.run``'s step options for every walk, or None for the defaults.
        node_kind: The velocity node the run runs on, banked with every operator figure.
        t0_years: The model time of a restarted ``state0`` [yr]; 0 for a cold start.
        xcfg: The run's options.
        invert_cold: ``JAXMALI_INVERT_COLD`` as the caller found it.
        artifacts_dir: ``JAXMALI_ARTIFACTS_DIR`` as the caller found it.
        state0: The restarted start state's file, or None.

    Returns:
        0 on completion.

    Raises:
        SystemExit: If the run's options are not one of the arms the driver runs, or name what the
            case does not hold.
    """
    # The run's options, bound from the experiment (`inversion.study`), each the expression the
    # caller passed: the body below reads the names it always read
    budget = int(cast("str", xcfg.optimizer.budget))
    max_iters = int(cast("str", xcfg.optimizer.iters))
    gamma_scale = float(cast("str", xcfg.cost.gamma_scale))
    prior_kind = xcfg.cost.prior
    resume = xcfg.chain.resume
    # what `--resume` carries: ``carry``, the trust region's whole state from the checkpoint's
    # sidecar (`<ckpt>.state.json`, written by `optimize.fit_newton_cg`'s `on_step` at every outer
    # iteration); ``controls``, the replaced behaviour (the controls alone: the region restarts at
    # `--tr-radius` and the hybrid budget at no length)
    resume_state = xcfg.chain.resume_state
    # The study's own configuration, as CLI parameters rather than environment variables or driver
    # constants (`inversion.study`):
    max_cg = None if xcfg.optimizer.max_cg is None else int(xcfg.optimizer.max_cg)
    tr_radius = None if xcfg.optimizer.tr_radius is None else float(xcfg.optimizer.tr_radius)
    waypoints = cast("str", xcfg.optimizer.waypoints)
    # the trust-region runs' inner SOLVE (`study.TrustRegionConfig`)
    cg_forcing = None if xcfg.optimizer.cg_forcing is None else float(xcfg.optimizer.cg_forcing)
    ratio_product = xcfg.optimizer.ratio_product
    region_norm = xcfg.optimizer.region_norm
    # the control rows a step moves (`fit_newton_cg`'s ``free``); None, every row
    free_rows = xcfg.optimizer.free_rows
    hessian_linearization = xcfg.optimizer.hessian_linearization
    # The low-rank misfit Hessian as the CG's preconditioner, and the inner solve's stopping test
    # (`study.TrustRegionConfig`)
    hessian_lowrank = (
        None if xcfg.optimizer.hessian_lowrank is None else int(xcfg.optimizer.hessian_lowrank)
    )
    hessian_lowrank_oversample = (
        None
        if xcfg.optimizer.hessian_lowrank_oversample is None
        else int(xcfg.optimizer.hessian_lowrank_oversample)
    )
    cg_stop = xcfg.optimizer.cg_stop
    cg_model_eta = (
        None if xcfg.optimizer.cg_model_eta is None else float(xcfg.optimizer.cg_model_eta)
    )
    # The CG basis, recorded: a reading, each step's Gram matrix (the loss of orthogonality,
    # measured) and the last step's basis, banked
    cg_record = xcfg.optimizer.cg_record
    # FULL re-orthogonalisation of the CG residuals (`optimize.CG_REORTHS`)
    cg_reorth = xcfg.optimizer.cg_reorth
    # The run's DECLARED stop: end at the first accepted J at or below it, with the final bank
    # written, so a run ends at a rung, not by a kill
    stop_cost = None if xcfg.optimizer.stop_cost is None else float(xcfg.optimizer.stop_cost)
    # the CG's own Ritz pairs carried step to step, up to this rank
    cg_recycle = None if xcfg.optimizer.cg_recycle is None else int(xcfg.optimizer.cg_recycle)
    # the inner solve's budget follows CG's superlinear phase (`optimize.CG_BUDGETS`)
    cg_budget = xcfg.optimizer.cg_budget
    cg_forcing_ref = xcfg.optimizer.cg_forcing_ref
    # how the hybrid step's length follows the ratio test (`optimize.HYBRID_LENGTH_RULES`)
    hybrid_length = xcfg.optimizer.hybrid_length
    # the Newton product's Taylor test at the start, then no step
    certify_hessian = xcfg.environment.certify_hessian
    certify_spec = xcfg.environment.certify_spec
    # how the Newton product spells eq. 6 (`problem.NEWTON_MISFIT_FORMS`)
    newton_misfit_form = xcfg.optimizer.newton_misfit_form
    # the trust-region run's outer loop spellings (`study.TRUST_REGION_LOOP`): None is the method's
    # registered default
    globalization = xcfg.optimizer.globalization
    resolve_products = xcfg.optimizer.resolve_products
    # the inner solve's forcing sequence across outer steps (`optimize.FORCING_SEQUENCES`)
    forcing = xcfg.optimizer.forcing
    # what the region does where the cost jumps (`optimize.DISCONTINUITY_RULES`)
    discontinuity = xcfg.optimizer.discontinuity
    # the cost's measured noise: the noise probe's json (`optimize.noise_level`'s reading), never a
    # number; None is the replaced rule
    noise_floor = xcfg.optimizer.noise_floor
    # the trust region never shrinks below this length (`fit_newton_cg`'s ``radius_floor``); None is
    # no floor
    radius_floor = (
        None if xcfg.optimizer.radius_floor is None else float(xcfg.optimizer.radius_floor)
    )
    # the floor derived per point from the cost's measured noise: a json carrying a resolved
    # `sigma`, as `--noise-floor`'s (`fit_newton_cg`'s ``radius_floor_noise``)
    radius_floor_noise = xcfg.optimizer.radius_floor_noise
    # the inner solve's response to a non-positive curvature (`optimize.CG_NEGATIVE_CURVATURES`);
    # None is ``boundary``
    cg_negative_curvature = xcfg.optimizer.cg_negative_curvature
    # how an epoch's modelled velocity is formed (`inversion.observations.EPOCH_OPERATORS`); None is
    # ``instant``
    epoch_operator = xcfg.cost.epoch_operator
    # which observation terms the objective carries (`problem.OBJECTIVE_TERMS`); None is
    # ``velocity``: the velocity-only problem and program, untouched
    objective = xcfg.cost.objective
    # the trust-region loop's in-loop stall stop (`fit_newton_cg`'s `stall_window` / `stall_rel`):
    # the run's stop, not the method's column; None is the loop's own default
    stall_window = None if xcfg.optimizer.stall_window is None else int(xcfg.optimizer.stall_window)
    stall_rel = None if xcfg.optimizer.stall_rel is None else float(xcfg.optimizer.stall_rel)
    # one walk per control (`study.GN_FORWARDS`); None is `study.GN_FORWARD`
    gn_forward = xcfg.optimizer.gn_forward
    # at every accepted point bank the model state, the gradient, the masks, the schedule detail and
    # both epoch operators' velocities
    bank_state = xcfg.optimizer.bank_state
    # a wall budget in seconds from this function's start: the trust-region loop stops where an
    # outer step would begin after it (`fit_newton_cg`'s ``deadline``) and the final bank is
    # written, instead of an external kill losing the per-step rows
    stop_wall = None if xcfg.optimizer.stop_wall is None else float(xcfg.optimizer.stop_wall)
    # the walk's time step: ``cfl`` MALI's adaptive rule, ``fixed`` MALI's own fixed-dt mode held
    # per outer iterate, the step set from each walk's CFL record
    dt_control = xcfg.step.dt_control
    # the walk's steps per interval to START at (None: MALI's adaptive step there)
    dt_n = None if xcfg.step.dt_n is None else int(xcfg.step.dt_n)
    # Hold that n for the whole run (MALI's fixed-dt mode, `config_dt` for the run, its CFL abort
    # the guard) rather than re-reading it at each accepted point (False: the step rule's)
    dt_hold = xcfg.step.dt_hold
    # what a held step over its own raw advective bound does (`DT_CFL_RULES`): ``abort`` refuses the
    # walk, MALI's fixed-dt mode; ``record`` banks it (None: abort)
    dt_cfl = xcfg.step.dt_cfl
    # how the fixed step moves (`DT_STEP_RULES`; None: ``retry``)
    dt_step_rule = xcfg.step.dt_step_rule
    # the walk's opening step (`DT_OPENINGS`; ``hold`` the default)
    dt_opening = cast("str", xcfg.step.dt_opening)
    # Which (cell or pixel, epoch) every velocity term observes (`observations.VELOCITY_SUPPORTS`):
    # ``dynamic`` the scored walk's dynamic ice under each observation's read, ``unmasked`` each
    # term's domain without it (None: the objective's default, ``dynamic``)
    velocity_support = xcfg.cost.velocity_support
    # a json {set name: s}: every staged set at its stated error × s (`cell_sets(sigma_scale=)`);
    # a set it omits, or no file, at its stated error
    set_sigma_scales = xcfg.cost.set_sigma_scales
    # the directory of the case's staged observation sets (`obs_<name>.nc`) the case's cost reads
    # through their footprints (`inversion.cost`, `observations.cell_sets`); None: eq. 6 + eq. 7
    sets = xcfg.datasets.sets
    # the set terms' per-epoch weight (`observations.EPOCH_WEIGHTS`): ``year_fraction`` (an entry
    # weighs the fraction of a year its epoch stands for, at most 1) or ``entry`` (every entry
    # weighs 1, the default)
    set_epoch_weight = xcfg.cost.set_epoch_weight or "entry"
    # the set terms' calibration span closes here while the run reaches its own end
    # (`observations.set_split`'s run_end: an epoch starting inside the span and ending by the run's
    # end is fitted); None: the span is the run's window
    calibration_end = (
        None if xcfg.cost.calibration_end is None else float(xcfg.cost.calibration_end)
    )
    import jax
    import jax.numpy as jnp
    from netCDF4 import Dataset

    from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
    from jaxmali.core.controls import Controls
    from jaxmali.inversion import (
        SurfaceVelocityProblem,
        surface_velocity_observations_from_grid,
    )
    from jaxmali.inversion.regularization import (
        CONTROL_GAMMA_SCALE,
        TIKHONOV_GAMMA_A,
        TIKHONOV_GAMMA_S,
    )
    from jaxmali.optimize import CG_EXITS as _INNER_EXITS
    from jaxmali.optimize import CG_TRACE_COLUMNS as _TRACE_COLUMNS
    from jaxmali.optimize import DISCONTINUITY_COLUMNS as _DISCONTINUITY_COLUMNS
    from jaxmali.optimize import FORCING_COLUMNS as _FORCING_COLUMNS
    from jaxmali.optimize import LINE_SEARCH_COLUMNS as _LS_COLUMNS
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS as _INNER_COLUMNS
    from jaxmali.optimize import fit, fit_newton_cg, preconditioned_lbfgs

    if method not in INVERSION_METHODS:
        raise SystemExit(f"--invert must be one of {list(INVERSION_METHODS)}, got {method!r}")
    from jaxmali.inversion.problem import NEWTON_MISFIT_FORMS

    if newton_misfit_form not in NEWTON_MISFIT_FORMS:
        raise SystemExit(
            f"--newton-misfit-form must be one of {list(NEWTON_MISFIT_FORMS)}, "
            f"got {newton_misfit_form!r}"
        )
    if (
        globalization
        or resolve_products
        or forcing
        or discontinuity
        or noise_floor
        or radius_floor is not None
        or radius_floor_noise
        or cg_negative_curvature
        or stall_window is not None
        or stall_rel
        or gn_forward
    ) and method not in (
        "gauss-newton",
        "newton-cg",
    ):
        raise SystemExit(
            f"--globalization / --resolve-products / --forcing / --discontinuity / --noise-floor / "
            f"--radius-floor / --radius-floor-noise / --cg-negative-curvature / --stall-window / "
            f"--stall-rel / "
            f"--gn-forward configure the trust-region loop "
            f"(`optimize.fit_newton_cg`); --invert {method} does not run it"
        )
    be = getattr(solver, "backend", None)
    if be is None:
        raise SystemExit("--invert needs the FO backend: its mu and stiffness are the controls")
    snapshot = model.n_intervals == 0
    # Gauss–Newton RUNS on a transient. The product is `problem.hessian_operator`'s `jax.jvp` then
    # `jax.vjp` of this forward through the primitive node, and over a trajectory those bind the
    # node's tangent and adjoint per slot through the scan: the composition
    # `tests/petsc/test_fo_forward_mode.py` gates. The firing row is `test_fo_inversion.py`'s
    # transient Gauss–Newton twin.
    if method == "newton-cg" and not snapshot:
        raise SystemExit(
            "--invert newton-cg is not run on a transient: its outer-count line is "
            "CAPPED as STRUCTURAL on the snapshot (the count is "
            "set by the Newton operator's indefiniteness where S outweighs the data's "
            "curvature, and the operator that removes it is Gauss–Newton's), and its product "
            "over a trajectory — `jax.jvp(jax.grad(.))` through the scan, one fused backward "
            "step per slot — has no measured transient arm. --invert gauss-newton runs here"
        )
    if method in ("gauss-newton", "newton-cg") and node_kind != "primitive":
        raise SystemExit(
            f"--invert {method} needs --node-kind primitive: its Hessian-vector product is "
            "jax.jvp of the forward and jax.jvp(jax.grad(.)) of the cost THROUGH the velocity "
            "node, and the default node's custom_vjp has no JVP rule. The "
            "hand-assembled operator that let it run on the default node is deleted"
        )

    # ---- The observation set ------------------------------------------------
    #
    # A transient case carrying annual epochs (`observations.VELOCITY_EPOCHS_FILE`) is inverted
    # against them, each at its DECLARED model instant; every other case against the grid's one
    # field. Which set ran is printed and banked.
    from jaxmali.inversion.observations import (
        VELOCITY_EPOCHS_FILE,
        surface_velocity_epochs_from_case,
    )

    epochs = None
    if not snapshot and os.path.exists(os.path.join(template, VELOCITY_EPOCHS_FILE)):
        epochs = surface_velocity_epochs_from_case(template)
        if t0_years:
            # A restart at whole year `t0_years` from a saved state (`--state0`): the epochs at or
            # before it belong to the run that saved the state; each later one is compared at the
            # close of interval (offset - t0_years) of the restarted run
            _keep = np.asarray(epochs["offset_years"]) > int(t0_years)
            epochs = {
                k: (
                    np.asarray(v)[_keep]
                    if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == _keep.size
                    else v
                )
                for k, v in epochs.items()
            }
            epochs["offset_years"] = np.asarray(epochs["offset_years"]) - int(t0_years)
        obs = epochs
        _offs = [int(o) for o in epochs["offset_years"]]
        # The MODEL-time-to-epoch mapping, checked: an epoch at offset k is the velocity at
        # the close of forcing interval k (k >= 1; the record-0 diagnostic at k = 0), and
        # the case has `n_intervals` of them
        if sorted(set(_offs)) != _offs or _offs[0] < 0 or _offs[-1] > model.n_intervals:
            raise SystemExit(
                f"{VELOCITY_EPOCHS_FILE}: epoch offsets {_offs} must be strictly increasing "
                f"whole years in [0, {model.n_intervals}] (this case's forcing intervals)"
            )
    else:
        obs = surface_velocity_observations_from_grid(cfg.grid_path)
    if bank_state and (epochs is None or method not in ("gauss-newton", "newton-cg")):
        raise SystemExit(
            "--bank-state banks a TRANSIENT trust-region inversion's points (the epoch instants' "
            f"state, gradient and masks); this arm is --invert {method} on "
            f"{'a case without velocity epochs' if epochs is None else 'a transient'}"
        )
    # The epoch operator: ``instant`` reads each epoch at its declared model instant;
    # ``annual_mean`` averages the per-step velocity over the epoch's observation window
    # (`observations.epoch_windows`) and refuses a window the run does not wholly cover: the last
    # epoch's window against the run's end is the case's to provide, never truncated
    from jaxmali.inversion.observations import (
        EPOCH_OPERATORS,
        epoch_windows,
    )

    _epoch_op = epoch_operator or "instant"
    if _epoch_op not in EPOCH_OPERATORS:
        raise SystemExit(
            f"--epoch-operator must be one of {list(EPOCH_OPERATORS)}, got {_epoch_op!r}"
        )
    _annual = _epoch_op == "annual_mean"
    _windows = None
    #: the last forward's instant epoch velocities under the annual mean — a diagnostic banked
    #: as `uv_instant`, so a probe reads both operators' epoch terms at one control
    _instant_uv: list = [None]
    if _annual:
        if epochs is None:
            raise SystemExit(
                "--epoch-operator annual_mean needs a transient case with velocity epochs "
                f"({VELOCITY_EPOCHS_FILE}); this one has none"
            )
        _windows = epoch_windows(epochs["epoch_start_years"], epochs["start_year"])
        if _windows[:, 0].min() < 0.0 or _windows[:, 1].max() > float(model.n_intervals) + 1e-9:
            raise SystemExit(
                f"--epoch-operator annual_mean: the observation windows span "
                f"[{_windows[:, 0].min():.4f}, {_windows[:, 1].max():.4f}) model years and the "
                f"run covers [0, {model.n_intervals}] — the last epoch's window against the "
                "run's end is the case's to cover (stage a longer run), never truncated"
            )
    # ---- The surface term: which observation terms the objective carries -----------------
    #
    # ``velocity`` (None) is the velocity-only problem and program; the other two read the case's
    # staged surface epochs (`observations.SURFACE_EPOCHS_FILE`) and observe the change of MALI's
    # upper surface at each one's instant, the close of its forcing interval
    from jaxmali.inversion.problem import OBJECTIVE_TERMS

    _objective = objective or "velocity"
    if _objective not in OBJECTIVE_TERMS:
        raise SystemExit(f"--objective must be one of {list(OBJECTIVE_TERMS)}, got {_objective!r}")
    surf = None
    # bound with `surf` below; the walk's wrappers pass it on every call (the closures they
    # replaced read it only under ``surf is not None``)
    _soffs = None
    if _objective != "velocity":
        _probes = [
            n
            for n, on in (
                ("--hessian-lowrank", hessian_lowrank),
                ("--certify-hessian", certify_hessian),
            )
            if on
        ]
        if _probes:
            raise SystemExit(
                f"--objective {_objective}: {_probes} read the VELOCITY observable's (n, 2) "
                "channel and are not built for the surface term's"
            )
        # the velocity's annual mean beside the surface term: each term reads its own operator (the
        # velocity its windows, the surface change its interval closes), so the two compose
        if epochs is None or method != "gauss-newton" or t0_years:
            raise SystemExit(
                f"--objective {_objective} runs a TRANSIENT Gauss–Newton inversion at the epochs' "
                "instants from the case start: this arm is "
                f"--invert {method}{' on a case without velocity epochs' if epochs is None else ''}"
                f"{' restarted at a saved year' if t0_years else ''}"
            )
        from jaxmali.inversion.observations import surface_elevation_epochs_from_case

    # the staged sets' options read the sets (--sets), and the sets the case's cost
    for _flag, _given in (
        ("--calibration-end", calibration_end is not None),
        ("--set-epoch-weight", set_epoch_weight != "entry"),
        ("--set-sigma-scales", set_sigma_scales is not None),
    ):
        if _given and sets is None:
            raise SystemExit(f"{_flag} chooses how the staged sets enter the cost: it needs --sets")
    if _objective != "velocity" and sets is None:
        # under --sets the observable's elevation classes are the staged sets', so the case's
        # change epochs (the surface term) are not read
        surf = surface_elevation_epochs_from_case(template)
        _soffs = [int(o) for o in surf["offset_years"]]
        if surf["start_year"] != cast("dict", epochs)["start_year"]:
            raise SystemExit(
                f"the surface epochs were staged against {surf['start_year']}, the velocity epochs "
                f"against {cast('dict', epochs)['start_year']}: one case start"
            )
        if sorted(set(_soffs)) != _soffs or _soffs[0] < 1 or _soffs[-1] > model.n_intervals:
            raise SystemExit(
                f"surface epoch offsets {_soffs} must be strictly increasing whole years in "
                f"[1, {model.n_intervals}] (each the close of a forcing interval)"
            )
    with Dataset(cfg.grid_path) as g:
        area = np.asarray(g["areaCell"][:], float)
        coe = np.asarray(g["cellsOnEdge"][:], int) - 1
        dc = np.asarray(g["dcEdge"][:], float)
        dv = np.asarray(g["dvEdge"][:], float)
        rim = np.asarray(g["dirichletVelocityMask"][0, :, :]).max(axis=1) > 0
        # the grid's reference from the paper where it carries one; a grid derived from a production
        # case carries none, and A is then the case's own, per cell
        grid_a = float(g.glensLawA_SI) if "glensLawA_SI" in g.ncattrs() else None
    a_ref = (
        grid_a * 3.1536e16  # -> Albany's kPa^-3 a^-1
        if grid_a is not None
        else case_rate_factor(template, cfg.grid_path)
    )
    n = area.size
    h0 = np.asarray(model.state0.H, float)
    # The scored set: an observation exists, the ice is dynamic, and the cell is
    # off the prescribed rim — the rim's velocity is imposed, so scoring it would
    # be scoring an input. Which cells carry data is the reader's; which cells the
    # misfit scores is physics and lives here.
    observed = obs["valid"] & (h0 > cfg.dynamic_thickness) & ~rim
    interior = (coe[:, 0] >= 0) & (coe[:, 1] >= 0) & (coe[:, 0] < n) & (coe[:, 1] < n)
    coe_i, dc_i, dv_i = coe[interior], dc[interior], dv[interior]
    say(
        f"  INVERT  {method}: {n} cells, observed set {int(observed.sum())} "
        f"({100 * observed.mean():.1f} %), {int(interior.sum())} interior edges",
        flush=True,
    )
    _epoch_meta = ""
    if epochs is not None:
        # Per-epoch coverage is reported with every transient result: on the scored set, by cell and
        # by area, which is what eq. 6 weights
        _cov = [
            (int(o), int(y), int(m.sum()), 100.0 * float(area[m].sum() / area.sum()))
            for o, y, m in zip(epochs["offset_years"], epochs["epoch_start_years"], observed)
        ]
        for o, y, c, a in _cov:
            say(f"    epoch {y}-{y + 1} at +{o} yr: {c} scored cells, {a:.1f} % of the area")
        _epoch_meta = (
            "observations: epochs="
            + ",".join(str(y) for _, y, _, _ in _cov)
            + " offsets="
            + ",".join(str(o) for o, _, _, _ in _cov)
            + " scored_area_pct="
            + ",".join(f"{a:.2f}" for _, _, _, a in _cov)
            + f" case_start_year={epochs['start_year']} normalisation=time_mean"
            + " sha256="
            + ",".join(s[:12] for s in epochs["source_sha256"])
            # written only when it is not ``instant``, the default
            + (
                ""
                if not _annual
                else " epoch_operator=annual_mean windows="
                + ",".join(f"{a:.4f}-{b:.4f}" for a, b in cast("np.ndarray", _windows))
            )
        )
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_epoch_meta + "\n")

    _bed_np = None
    if surf is not None:
        from jaxmali.parameterizations.extent import bed_topography_from_grid as _bed_from_grid

        _bed_np = np.asarray(_bed_from_grid(cfg.grid_path), float)
        # The surface term's scored set: an observation exists and the case has ice there at t0: the
        # model's surface exists at every cell, so no dynamic or rim condition (clause 4's is the
        # velocity's). A model-state condition (> 5 m above flotation at the cost step) is not
        # applied: a set that moves with the control makes the cost jump
        s_observed = surf["valid"] & (h0 > 0.0)[None, :]
        _n_v = len(cast("dict", epochs)["offset_years"]) if _objective != "surface" else 0
        for o, y, m in zip(cast("list[int]", _soffs), surf["epoch_years"], s_observed):
            say(
                f"    surface epoch {y}.0 at +{o} yr: {int(m.sum())} scored cells, "
                f"{100.0 * float(area[m].sum() / area.sum()):.1f} % of the area"
            )
        _surf_meta = (
            f"objective: terms={_objective} surface_epochs="
            + ",".join(str(int(y)) for y in surf["epoch_years"])
            + " offsets="
            + ",".join(str(o) for o in cast("list[int]", _soffs))
            + " scored_cells="
            + ",".join(str(int(m.sum())) for m in s_observed)
            + f" normalisation=per_data_set n_v={_n_v} n_s={len(cast('list[int]', _soffs))}"
            + " operator=upper_surface_change sha256="
            + ",".join(s[:12] for s in surf["source_sha256"])
        )
        say(f"  {_surf_meta}")
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_surf_meta + "\n")

    gs = TIKHONOV_GAMMA_S * CONTROL_GAMMA_SCALE * gamma_scale
    ga = TIKHONOV_GAMMA_A * CONTROL_GAMMA_SCALE * gamma_scale
    area_j, obs_j = jnp.asarray(area), jnp.asarray(observed)
    u_obs, v_obs = jnp.asarray(obs["u_obs"]), jnp.asarray(obs["v_obs"])
    e_u, e_v = jnp.asarray(obs["err_u"]), jnp.asarray(obs["err_v"])
    if epochs is not None and epochs.get("rep_u") is not None:
        # the case carries the velocity error's MODEL-class term (a mesh ensemble's spread) and the
        # error the misfit weighs by is the two in quadrature: the formal error excludes
        # representativeness, temporal mismatch and discretisation. Data, read from the case: a case
        # without it is unchanged
        e_u = jnp.asarray(np.hypot(obs["err_u"], obs["rep_u"]))
        e_v = jnp.asarray(np.hypot(obs["err_v"], obs["rep_v"]))
        _rep_meta = (
            "velocity errors: formal (+) the paper's mesh-ensemble sigma in quadrature; "
            "total/formal p50 on the scored set "
            + ",".join(
                f"{float(np.median((np.asarray(e_u)[i] / obs['err_u'][i])[observed[i]])):.2f}"
                for i in range(np.asarray(e_u).shape[0])
            )
        )
        say(f"  {_rep_meta}")
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_rep_meta + "\n")
    # ---- The prior is A DECLARED choice, not a default ----------------------
    #
    # `priors1` is the deposited prior of Barnes et al. (2021): spatially uniform and shared across
    # all three models. Its uniformity also resolves eq. 7's `|GRAD(p - p_prior)|` ambiguity
    # outright, because the two readings coincide there.
    #
    # `case` is the case's own `muFriction`/`stiffnessFactor`: the right prior for any inversion
    # whose starting field is its background, including a synthetic twin, where Priors1's uniform
    # 19.95 kPa is an unrelated number on an unrelated domain. It is not uniform, so eq. 7's reading
    # becomes load-bearing and `tikhonov`'s coherent reading is what runs; that is stated here
    # rather than discovered later.
    #
    # Priors1 is a statement in the paper's laws (p = 1/3, a uniform rate factor), and it is carried
    # into the case's laws, read by the solver's own reader (production's are the temperature-based
    # rate factor and p = 0.2), by `uniform_prior_controls`'s stated conversion: the basal stress
    # matched at the cell's observed speed (the grid's snapshot target, nearest-filled, so the
    # snapshot and the transient on one grid share one prior) and the column's integrated hardness
    # at the staged temperature. Where the laws are the paper's the call is the old one, bitwise.
    # `a_ref` becomes the per-cell rate factor there, so every bank's `A = a_ref / s**3` stays the
    # paper's A, and `ua_mu_scale` carries `beta2` / `C` back into the paper's law the same way.
    prior_mu_scale = 1.0
    if prior_kind == "priors1":
        _pr = case_converted_prior(template, cfg.grid_path, a_ref)
        a_ref, prior_mu_scale = _pr["a_ref"], _pr["ua_mu_scale"]
        prior_z = [jnp.asarray(_pr["log10_mu"]), jnp.asarray(_pr["log10_s"])]
        say(_pr["say"])
        if _pr["meta"] and rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_pr["meta"] + "\n")
    elif prior_kind == "case":
        _st = be.static
        prior_z = [
            jnp.log10(jnp.asarray(np.asarray(_st.mu_file, float))),
            jnp.log10(jnp.asarray(np.asarray(_st.stiff_file, float))),
        ]
        say(
            "  prior   the CASE's own fields (NON-uniform, so the "
            "slope-of-deviation reading is load-bearing)"
        )
    else:
        raise SystemExit(f"--prior must be priors1|case, got {prior_kind!r}")

    # ---- The objective is `inversion/`'s, assembled in one call ------------
    #
    # The driver chooses a method and runs it; the cost, the curvature, the metric and the reduced
    # Hessian belong to the layer that owns the objective. Built here, the Hv's linearization point
    # would become a driver-local `dict` that serves one caller.
    _problem_kw = dict(
        u_obs=u_obs,
        v_obs=v_obs,
        err_u=e_u,
        err_v=e_v,
        observed=obs_j,
        cell_area=area_j,
        prior=prior_z,
        cells_on_edge=coe_i,
        dc_edge=dc_i,
        dv_edge=dv_i,
        gamma_s=gs,
        gamma_a=ga,
    )
    # the velocity support (absent: the objective's default, ``dynamic``)
    from jaxmali.inversion.observations import VELOCITY_SUPPORTS

    if velocity_support is not None:
        if velocity_support not in VELOCITY_SUPPORTS:
            raise SystemExit(
                f"--velocity-support must be one of {VELOCITY_SUPPORTS}, got {velocity_support!r}"
            )
        _problem_kw["velocity_support"] = velocity_support
    if sets is not None:
        # The case's 4D-Var cost (`inversion.cost`): the staged observation sets (--sets) through
        # their footprints at the walk's support, each at its own error model, and the
        # regularization the case's `cost.jaxmali` states — a Tikhonov term on each control field
        # and a background term on the stiffness. The trust region's metric stays eq. 7's
        import dataclasses as _dc

        from jaxmali.inversion.cost import COST_FILENAME, case_cost_problem, read_cost
        from jaxmali.inversion.observations import (
            cell_sets,
            read_staged_sets,
        )
        from jaxmali.parameterizations.extent import bed_topography_from_grid

        if snapshot or _objective != "velocity+surface":
            raise SystemExit(
                "--sets is a transient's cost, its observable the velocity epochs' and the staged "
                "sets': --objective velocity+surface on a case with velocity epochs"
            )
        if prior_kind != "priors1":
            raise SystemExit(
                "--sets: the cost's control fields are the conversion `--prior priors1` carries"
            )
        _cost_path = os.path.join(template, COST_FILENAME)
        if not os.path.exists(_cost_path):
            raise SystemExit(f"--sets reads the case's cost configuration: {_cost_path} is absent")
        _cost = read_cost(_cost_path)
        _staged = read_staged_sets(sets)
        _bed = bed_topography_from_grid(cfg.grid_path)
        _scales = (
            None if set_sigma_scales is None else json.load(open(set_sigma_scales))["sigma_scale"]
        )
        # the calibration span is the run's own window (every entry it covers is fitted) unless
        # --calibration-end closes it earlier, the run then covering the epochs that straddle it
        _cal = (
            float(cast("dict", epochs)["start_year"]),
            float(cast("dict", epochs)["start_year"]) + float(model.n_intervals)
            if calibration_end is None
            else float(calibration_end),
        )
        _run_end = (
            None
            if calibration_end is None
            else float(cast("dict", epochs)["start_year"]) + float(model.n_intervals)
        )
        _sets, _census = cell_sets(
            _staged,
            calibration=_cal,
            run_end=_run_end,
            epoch_weight=set_epoch_weight,
            **({} if _scales is None else {"sigma_scale": _scales}),
        )
        if set_sigma_scales is not None:
            _census["sigma_scales"] = set_sigma_scales
        if not _sets:
            raise SystemExit(f"--sets {sets}: no set enters this cost")
        problem: SurfaceVelocityProblem = case_cost_problem(
            _problem_kw,
            cost=_cost,
            control_fields=np.stack(
                [
                    np.broadcast_to(np.asarray(prior_mu_scale, float), (n,)),
                    np.broadcast_to(np.asarray(a_ref, float), (n,)) ** (-1.0 / 3.0),
                ]
            ),
            h0=h0,
            bed=_bed,
            sets=_sets,
        )
        _cost_meta = (
            f"objective: sets={sets} cost={_cost_path} "
            + " ".join(f"{k}={v!r}" for k, v in _dc.asdict(_cost).items())
            + " background_cells="
            + f"{int(np.size(cast('CellSetProblem', problem).background['cells']))}"
            + f" census={json.dumps(_census)}"
        )
        say(f"  {_cost_meta}")
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_cost_meta + "\n")
    elif surf is None:
        problem = SurfaceVelocityProblem(**cast("dict[str, Any]", _problem_kw))
    else:
        # the surface term beside (or instead of) the velocity, clause 5's normalisation: each data
        # set its own time mean, the two added, no weight
        from jaxmali.inversion import SurfaceVelocityElevationProblem

        problem = SurfaceVelocityElevationProblem(
            **cast("dict[str, Any]", _problem_kw),
            ds_obs=jnp.asarray(surf["ds_obs"]),
            err_s=jnp.asarray(surf["err_s"]),
            s_observed=jnp.asarray(s_observed),
            velocity=_objective != "surface",
        )
    # which (cell or pixel, epoch) every velocity term observes, banked with the run
    _support = problem.support() == "dynamic"
    #: what the staged sets' operators read per slot: each slot's thickness (an elevation or
    #: thickness set) and velocity (a velocity set), and the walk's support they need
    _sets = tuple(getattr(problem, "sets", ()))
    _sets_h = any(t.quantity != "surface_velocity" for t in _sets)
    # a grounding-line discharge set reads each slot's velocity too
    _sets_uv = any(t.quantity in ("surface_velocity", "grounding_line_discharge") for t in _sets)
    # an effective-discharge set reads each slot's applied SMB, the step's own book
    # (`ModelState.diagnostics`' ``sfcMassBalApplied``), opened on the walk's start (`_run`)
    _sets_smb = not snapshot and any(t.quantity == "effective_discharge" for t in _sets)
    if _sets and not _support:
        raise SystemExit(
            "--sets: every term reads the walk's own support; --velocity-support unmasked has none"
        )
    if _sets_h and _bed_np is None:
        from jaxmali.parameterizations.extent import bed_topography_from_grid as _bed_from_grid

        _bed_np = np.asarray(_bed_from_grid(cfg.grid_path), float)
    _support_meta = f"velocity support: {problem.velocity_support}"
    say(f"  {_support_meta}")
    if rank == 0:
        with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
            fh.write(_support_meta + "\n")

    def regularization(z: "jax.Array") -> "jax.Array | float":
        return problem.regularization(z)

    # ---- The warm SEED is threaded across optimizer iterations ---------------
    #
    # `Model.run` starts every evaluation from `state0.solver_seed`, which is `initial_seed()`, a
    # genuinely cold seed. That is right for a forward run (MALI's record-0 diagnostic starts cold)
    # and wrong for an inversion, where consecutive evaluations differ by one optimizer step: a cold
    # solve costs ~20 Newton steps, and a good seed saves a large share of them.
    #
    # It does not change the gradient. `du*/dseed = 0` at convergence is the IFT statement, and
    # `solver/diagnostic.py`'s node returns an exactly-zero VJP for the seed input for exactly that
    # reason.
    #
    # What it does change, stated rather than discovered: the cost becomes PATH-dependent at the
    # solver's stopping tolerance (1e-5 scaled), because two evaluations at the same `z` from
    # different seeds land at different points inside the same convergence ball, a relative
    # difference of the tolerance's own width. DECLARED here, banked in the run's meta as `seed=`,
    # and switchable with `JAXMALI_INVERT_COLD=1`.
    #
    # **And it is a one-time warm START, not a threaded one: measured, because the obvious reading
    # of this code is wrong.** `optimize.fit` jits its step, so `seed_holder[0]` is read at trace
    # time, and the `jax.debug.callback` below updates it at runtime with nobody to re-read it. It
    # works at all because `step` traces twice, not once (`JAX_LOG_COMPILES=1`: "Finished tracing
    # step for jit" x2; optax's own state re-triggers it), so the seed is picked up once, after
    # iteration 1, and held from then on. Its saving decays over a long run as the control moves
    # away from iteration 1's root. A genuinely threaded seed needs it to be a traced ARGUMENT of
    # the optimizer's step, a change to `optimize.fit`'s signature that would put a solver concept
    # in the optimizer layer: scoped and not built.
    warm = invert_cold != "1"
    seed_holder: list = [model.state0.solver_seed]
    say(f"  seed    {'WARM (threaded across iterations)' if warm else 'COLD every evaluation'}")

    # ---- The transient's observables are a traced return ------------------------
    #
    # The per-interval states a forward run banks on the host (the record writer) are not the gap: a
    # misfit written on them would be invisible to the tangent and the adjoint. The epochs are the
    # scan's own outputs: the record-0 diagnostic's velocity (slot 0's `observe`: the seed it
    # carries was solved at t0's geometry) and each forcing interval's closing velocity
    # (`observe_interval`: the seed of the interval's last live step), so `jax.jvp` / `jax.vjp` of
    # this forward flow through every epoch.
    _need_t0 = epochs is not None and 0 in [int(o) for o in epochs["offset_years"]]

    def _velocity(_m: "Mesh", st: "ModelState") -> "jax.Array":
        return solver.surface_velocity(st)

    # ---- The point BANK -------------------------------------------------------
    #
    # `--bank-state` makes every forward of the walk emit one host callback carrying the epoch
    # instants' thickness, the end-of-window state (`ModelState.save`'s restart arrays), the live
    # schedule with each step's CFL-limiting edge, and both epoch operators' velocities; and each
    # accepted point is written whole (`<tag>_point_<evaluation>.npz`) with its gradient and the
    # masks computed from the banked thickness. Off, none of these hooks is installed and every
    # traced program is the one it was. The adjoint field is not banked: no diagnostic hook in the
    # solver.
    _walk_bank: list = [None]
    _windows_all = (
        None if epochs is None else epoch_windows(epochs["epoch_start_years"], epochs["start_year"])
    )

    def _velocity_and_thickness(_m: "Mesh", st: "ModelState") -> tuple:
        return velocity_and_thickness(_m, st, solver=solver)

    _dyn_inputs: list = [None]

    def _dynamic_bit(h: "jax.Array") -> "jax.Array":
        return dynamic_bit(h, dyn_inputs=_dyn_inputs, cfg=cfg)

    # The fixed-dt optimizer (`--dt-control fixed`). Off, nothing below is installed and every
    # traced program is the one it was. The fixed-dt step policy and the walk protocol are the
    # inversion layer's: `DT_STEP_RULES`, `FixedStep`, the first iterate's `initial_n` and
    # `WalkProtocol` (`jaxmali.inversion.walks`)
    from jaxmali.inversion.walks import DT_STEP_RULES, held_opening_s

    if (dt_control or "cfl") not in ("cfl", "fixed"):
        raise SystemExit(f"--dt-control must be 'cfl' or 'fixed', got {dt_control!r}")
    _dt_on = dt_control == "fixed"
    if dt_hold and not _dt_on:
        raise SystemExit("--dt-hold holds the fixed-dt optimizer's n; it needs --dt-control fixed")
    if (dt_cfl or "abort") not in DT_CFL_RULES:
        raise SystemExit(f"--dt-cfl must be one of {DT_CFL_RULES}, got {dt_cfl!r}")
    if dt_cfl is not None and not _dt_on:
        raise SystemExit(
            "--dt-cfl is the fixed-dt optimizer's CFL rule; it needs --dt-control fixed"
        )
    if dt_step_rule is not None and dt_step_rule not in DT_STEP_RULES:
        raise SystemExit(f"--dt-step-rule must be one of {DT_STEP_RULES}, got {dt_step_rule!r}")
    if dt_step_rule is not None and not _dt_on:
        raise SystemExit(
            "--dt-step-rule is how the fixed-dt optimizer's step moves; it needs --dt-control fixed"
        )
    # ``mali:<seconds>`` holds the opening a source leg banked (a walk at its accepted point steps
    # as the point's walk did); ``mali`` re-derives it at this run's start, ``hold`` has none
    held_opening_s(dt_opening)
    if dt_opening != "hold" and not _dt_on:
        raise SystemExit(
            "--dt-opening is the fixed-dt walk's opening step; it needs --dt-control fixed"
        )
    if dt_hold and dt_step_rule not in (None, "hold"):
        raise SystemExit(f"--dt-hold is --dt-step-rule hold; got --dt-step-rule {dt_step_rule}")
    _dt_rule = "hold" if dt_hold else (dt_step_rule or "retry")
    if _dt_rule == "retry" and dt_cfl == "record":
        raise SystemExit(
            "--dt-cfl record runs a step past its bound, and --dt-step-rule retry repeats it at a "
            "shorter step: name --dt-step-rule hold or ratchet with record"
        )
    # ``record`` steps PAST MALI's fixed-dt CFL refusal (`fe_rk.F:988-994`), where a layer can reach
    # zero or below: a state MALI never computes, where the default layered mass balance does not
    # hold. Such a run selects the declared variant as a departure, in the case's own file
    if dt_cfl == "record" and cfg.negative_layer_rule != "mali_loop":
        raise SystemExit(
            "--dt-cfl record steps past MALI's fixed-dt CFL refusal, where a layer can reach zero "
            "or below: the case must declare `negative_layer_rule = mali_loop` in its "
            "namelist.jaxmali (and as a departure in derivation.jaxmali)"
        )
    if _dt_on and (epochs is None or not bank_state or method != "gauss-newton"):
        raise SystemExit(
            "--dt-control fixed is the fixed-dt optimizer of a TRANSIENT Gauss–Newton arm: it "
            "reads each walk's CFL record from the walk's bank (--bank-state) and runs under "
            "--invert gauss-newton"
        )

    def _observe_banked(_m: "Mesh", st: "ModelState") -> dict:
        return observe_banked(
            _m, st, dynamic_bit_hook=_dynamic_bit, sets_h=_sets_h, sets_smb=_sets_smb, solver=solver
        )

    def _bank_walk(payload: object) -> None:
        _walk_bank[0] = jax.tree.map(lambda a: np.array(a, copy=True), payload)

    def _take_bank() -> object:
        return take_walk_bank(walk_bank=_walk_bank)

    def _bank_schedule(dts: "np.ndarray", live: tuple) -> None:
        return bank_schedule(dts, live, out_dir=out_dir, rank=rank, tag=tag)

    #: The interval-closure reading, per forward. `steps_per_interval` is a compiled capacity and
    #: its surplus slots are `lax.cond`-skipped; the model's own post-flight skips under a trace, so
    #: a capacity too small to close an interval would hand the misfit a velocity from the wrong
    #: instant and nothing would say so. Each forward reports, per interval, the live steps and the
    #: time they covered; the host refuses the run at the first interval that did not close
    #: (`_closure_check`), and the step counts are banked: the cost model's per-model-year term.
    _closure_log: list = []
    _closure_bad: list = [None]

    def _closure_seen(spans_s: "np.ndarray", counts: "ArrayLike", stopped: "jax.Array") -> None:
        from jaxmali.model import unclosed_intervals

        spans_s = np.asarray(spans_s, float)
        counts = np.asarray(counts, int)
        _closure_log.append(counts.copy())
        want = float(cast("float", cfg.adaptive_force_interval)) * _SPY
        # The MODEL's rule: an interval the abort's stop left short is that walk's refusal, not a
        # capacity (`Trajectory.stopped`)
        bad = unclosed_intervals(spans_s, want, stopped)
        if bad.size and _closure_bad[0] is None:
            _closure_bad[0] = (
                f"forcing interval {int(bad[0])} closed at {spans_s[bad[0]]:.3f} s of "
                f"{want:.3f} ({int(counts[bad[0]])} live steps): the step capacity "
                f"{step_capacity} is too small — the epoch at its close is not at its instant"
            )

    def _closure_check() -> None:
        return closure_check(closure_bad=_closure_bad)

    def _walk_h0(z: "np.ndarray | jax.Array", st0: "ModelState") -> "np.ndarray | jax.Array":
        """The thickness the walk starts from.

        The thickness the walk starts from (`SurfaceVelocityProblem.walk_start`): the state handed
        in.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            st0: The walk's start state.

        Returns:
            The walk's start thickness per cell [m].
        """
        return problem.walk_start(z, st0.H)

    def _observed_velocity(
        traj: "Trajectory", h0: "np.ndarray | jax.Array | None" = None
    ) -> "jax.Array | dict":
        return observed_velocity(
            traj,
            h0,
            annual=_annual,
            bank_schedule_hook=_bank_schedule,
            bank_walk=_bank_walk,
            bed_np=_bed_np,
            closure_seen=_closure_seen,
            dynamic_bit_hook=_dynamic_bit,
            instant_uv=_instant_uv,
            sets=_sets,
            soffs=_soffs,
            support=_support,
            windows=_windows,
            windows_all=_windows_all,
            bank_state=bank_state,
            cfg=cfg,
            epochs=epochs,
            model=model,
            snapshot=snapshot,
            solver=solver,
            step_capacity=step_capacity,
            surf=surf,
        )

    def _observe_support(_m: "Mesh", st: "ModelState") -> dict:
        return observe_support(
            _m,
            st,
            annual=_annual,
            dynamic_bit_hook=_dynamic_bit,
            need_t0=_need_t0,
            sets_h=_sets_h,
            sets_smb=_sets_smb,
            sets_uv=_sets_uv,
            solver=solver,
        )

    #: the per-slot hook: the point bank's, the support's, the epoch operator's, or none (the
    #: ``unmasked`` support's program)
    _slot_hook = (
        _observe_banked
        if bank_state
        else _observe_support
        if (_support and not snapshot)
        else _velocity
        if (epochs is not None and (_need_t0 or _annual))
        else None
    )

    def _run(
        z: "jax.Array",
        st0: "ModelState",
        dt_s: "float | jax.Array | None" = None,
        processes: "tuple[Process, ...] | None" = None,
    ) -> "Trajectory":
        # ``processes``: the model's processes to walk in place of the model's own (absent: the
        # model as built)
        import dataclasses

        _m = model if processes is None else dataclasses.replace(model, processes=processes)
        if _sets_smb and st0.diagnostics is None:
            # the step's applied SMB booked on every slot (`model.py`'s adaptive scan zeroes the
            # books at each step's start and the mass step fills them)
            from jaxmali.core.state import open_diagnostics

            st0 = st0.with_(
                diagnostics=open_diagnostics(
                    ("sfcMassBalApplied",), int(np.shape(st0.H)[-1]), int(np.size(st0.u_edge))
                )
            )
        return _m.run(
            controls=Controls(
                mu_friction=10.0 ** z[0],
                stiffness_factor=10.0 ** z[1],
            ),
            state0=st0,
            # a restart's clock starts at its year (forcing, records, no cold start)
            t0=float(t0_years),
            step_capacity=step_capacity,
            # the fixed-dt optimizer's step (absent: MALI's adaptive rule), and its CFL rule as the
            # MODEL's: the model's traced gate hands the walk's record to `FixedStep.check_record`,
            # which refuses under ``abort`` before the backward
            **(
                cast(
                    "dict[str, Any]",
                    {}
                    if dt_s is None
                    else {
                        "dt_fixed": dt_s,
                        "dt_cfl": _dtc_holder[0].cfl,
                        "cfl_record": _dtc_holder[0].check_record,
                    },
                )
            ),
            # the adaptive step's derivative spelling and limit (absent: the defaults)
            **(forward_opts or {}),
            **(
                cast(
                    "dict[str, Any]",
                    {}
                    if epochs is None
                    else {
                        "observe_interval": _velocity_and_thickness
                        if (bank_state or surf is not None)
                        else _velocity,
                    },
                )
            ),
            # the per-step hook (`_slot_hook`): the t0 epoch's record-0 velocity, or every step's
            # velocity for the annual-mean operator; under `--bank-state` every step's velocity and
            # CFL-limiting entry; under the ``dynamic`` support every step's dynamic bit
            **(cast("dict[str, Any]", {} if _slot_hook is None else {"observe": _slot_hook})),
        )

    def surface_of(z: "jax.Array") -> "jax.Array | dict":
        """The production PATH: controls -> `model.run` -> the solver's own surface-velocity decode.

        No backend is touched here.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The model's surface velocity at ``z``.
        """
        st0 = model.state0 if not warm else model.state0.with_(solver_seed=seed_holder[0])
        traj = _run(z, st0)
        if warm:
            jax.debug.callback(
                lambda *s: seed_holder.__setitem__(0, tuple(jnp.asarray(x) for x in s)),
                *cast("tuple", traj.state.solver_seed),
            )
        return _observed_velocity(traj, _walk_h0(z, st0))

    def surface_and_seed(z: "jax.Array", seed: tuple) -> tuple:
        """The threaded SEED for the Hessian methods.

        The note above records why `surface_of` is a one-time warm start: `seed_holder` is read at
        trace time inside a jit. `fit_newton_cg`'s loop is host Python and the driver owns its
        jitted pieces, so for that loop the seed can be a traced ARGUMENT (in, and the trajectory's
        own seed out) without touching `optimize.fit`'s signature. A seed frozen at z0 costs several
        Newton steps on every solve after an accepted step.

        On a transient the seed out is the last step's, so the next evaluation's record-0 solve
        starts from the window's closing velocity rather than its own t0 root: a start, never an
        answer (`du*/dseed = 0` at convergence), priced in its Newton count and declared rather than
        threaded per slot.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            seed: The solver's seed.

        Returns:
            The model's surface velocity at ``z``, and the solver's seed after the walk.
        """
        st0 = model.state0.with_(solver_seed=seed) if warm else model.state0
        traj = _run(z, st0)
        return _observed_velocity(traj, _walk_h0(z, st0)), traj.state.solver_seed

    def surface_and_seed_dt(z: "jax.Array", seed: tuple, dt_s: "float | jax.Array") -> tuple:
        """The surface and seed at the fixed step, its CFL record checked first.

        `surface_and_seed` at the fixed-dt optimizer's step ``dt_s`` [s], its CFL record checked
        before the walk's backward in the MODEL (`model.cfl_gate` calls `FixedStep.check_record`
        with it, `_run`).

        Args:
            z: The control, ``(n_fields, n_cells)``.
            seed: The solver's seed.
            dt_s: The fixed step [s].

        Returns:
            The model's surface velocity at ``z``, and the solver's seed after the walk.
        """
        st0 = model.state0.with_(solver_seed=seed) if warm else model.state0
        traj = _run(z, st0, dt_s)
        return _observed_velocity(traj, _walk_h0(z, st0)), traj.state.solver_seed

    def misfit_of(uv: "jax.Array | dict") -> "jax.Array":
        return problem.misfit(uv)

    def cost(z: "jax.Array") -> "jax.Array":
        return problem.cost(surface_of(z), z)

    # ---- The checkpoint, before any verdict ---------------------------------
    art = artifacts_dir
    os.makedirs(art, exist_ok=True)
    ckpt = os.path.join(out_dir, f"{tag}_invert_ckpt.npz")
    best = {"J": np.inf}
    history: list = []
    t0 = time.time()

    #: The waypoint ladder. `z` is banked the first time `J` crosses each rung, so a later
    #: comparison can score `|r|`, the field's distribution or anything else at A COMMON `J` without
    #: re-running. The rungs are `inversion.study.waypoint_ladder`'s: a geometric sequence from this
    #: run's own starting `J` with the study's anchors folded in, built on the first evaluation, so
    #: nothing fires spuriously and a resumed run has rungs beneath it by construction.
    _ladder: list = []
    _waypoints_hit: dict = {}

    #: the last modelled surface velocity seen, banked as `uv_final`; under the surface term the
    #: observable is ``{"uv", "ds"}`` and its surface change rides as `ds_final`
    _last_uv: list = [None]
    #: the first evaluation's velocity, banked as `uv_first`: from a run started at the prior
    #: fields, the model at the prior (the velocity's Desroziers background)
    _first_uv: list = [None]
    _last_ds: list = [None]
    #: the joint snapshot's mass-balance observable (``∇·(H ū)`` per cell) at the same evaluation,
    #: banked as `mb_final` (its o−a, the σ_m consistency read)
    _last_mb: list = [None]
    #: the cost's terms at every recorded evaluation (with staged sets only)
    _terms_log: list = []
    #: a snapshot's velocity at every recorded evaluation (staged sets only), banked as `uv_history`
    #: (float32) with `uv_history_evaluations`, so the descent's per-iterate misfit split (grounded,
    #: floating, the grounding-line band, by basin) is read at 0 solves. A transient's accepted
    #: points carry their observables already (`--bank-state`)
    _uv_hist: list = []
    _uv_hist_eval: list = []

    def _uv_history_bank() -> dict:
        return uv_history_bank(uv_hist=_uv_hist, uv_hist_eval=_uv_hist_eval)

    def _vel_of(obs: dict) -> "jax.Array | None":
        return velocity_of(obs)

    def _record(
        z_np: "np.ndarray",
        j: float,
        uv: dict | None = None,
        counts: "np.ndarray | None" = None,
        seconds: float | None = None,
    ) -> None:
        return record_point(
            z_np,
            j,
            uv,
            counts,
            seconds,
            closure_check=_closure_check,
            first_uv=_first_uv,
            ladder=_ladder,
            last_ds=_last_ds,
            last_mb=_last_mb,
            last_uv=_last_uv,
            terms_log=_terms_log,
            uv_hist=_uv_hist,
            uv_hist_eval=_uv_hist_eval,
            uv_bank=_uv_history_bank,
            waypoints_hit=_waypoints_hit,
            a_ref=a_ref,
            be=be,
            best=best,
            ckpt=ckpt,
            history=history,
            method=method,
            t0=t0,
            waypoints=waypoints,
        )

    #: the accepted points banked, ``(evaluation, J, point file)``, and the last gradient, both
    #: written into the final bank
    _points: list = []
    _points_z: list = []
    _last_g: list = [None]
    _mask_inputs: list = [None]
    #: the last banked point's walk (its dynamic bits, epoch-instant rows and control): what each
    #: trial's flips are counted against; and one row per trial walk
    _base_walk: list = [None]
    _trial_log: list = []

    def _walk_dynamic(payload: dict) -> "tuple[np.ndarray, np.ndarray]":
        return walk_dynamic(payload, epochs=epochs, model=model, step_capacity=step_capacity)

    def _note_trial(
        payload: dict, z_try: "ArrayLike", j: float, kind: str, record: tuple | None = None
    ) -> None:
        return note_trial(
            payload,
            z_try,
            j,
            kind,
            record,
            base_walk=_base_walk,
            terms_log=_terms_log,
            trial_log=_trial_log,
            walk_dynamic=_walk_dynamic,
            windows_all=_windows_all,
            out_dir=out_dir,
            rank=rank,
            say=say,
            tag=tag,
        )

    def _note_refused(z_try: "ArrayLike", refused: object) -> None:
        return note_refused(
            z_try,
            refused,
            base_walk=_base_walk,
            trial_log=_trial_log,
            out_dir=out_dir,
            rank=rank,
            say=say,
            tag=tag,
        )

    def _bank_point(
        payload: dict, z_pt: "ArrayLike", j: float, g: "ArrayLike", evaluation: int
    ) -> None:
        return bank_point(
            payload,
            z_pt,
            j,
            g,
            evaluation,
            base_walk=_base_walk,
            epoch_op=_epoch_op,
            last_g=_last_g,
            mask_inputs=_mask_inputs,
            points=_points,
            points_z=_points_z,
            product_log=_product_log,
            soffs=_soffs,
            walk_dynamic=_walk_dynamic,
            walk_log=_walk_log,
            windows_all=_windows_all,
            be=be,
            best=best,
            cfg=cfg,
            ckpt=ckpt,
            epochs=epochs,
            model=model,
            out_dir=out_dir,
            rank=rank,
            say=say,
            step_capacity=step_capacity,
            tag=tag,
        )

    # The logged cost is the objective's: `problem.cost_of` closes the cost over this driver's
    # forward and its host record, with its derivative's plumbing
    logged_cost = problem.cost_of(surface_of, record=_record)

    _reg_of = jax.jit(problem.regularization)
    _area_np = np.asarray(area_j, dtype=np.float64)
    _prior_np = np.asarray(jnp.stack(prior_z), dtype=np.float64)

    #: The trust region's whole state: the loop's last `on_step` record, and the one a resumed leg
    #: started from (None: a fresh start, or ``controls``)
    _tr_state: list = [None]
    #: the fixed-dt optimizer's step and record (`inversion.walks.FixedStep`), `--dt-control fixed`
    _dtc_holder: list = [None]
    _resume_state: "dict | None" = None
    _k0 = 0
    if resume_state not in RESUME_STATES:
        raise SystemExit(f"--resume-state must be one of {RESUME_STATES}, got {resume_state!r}")
    if resume:
        z0 = jnp.asarray(np.load(resume)["z"])
        say(f"  resuming from {resume} (cost {float(np.load(resume)['cost']):.6e})")
        _side = resume_state_path(resume)
        if resume_state == "carry":
            if not os.path.exists(_side):
                raise SystemExit(
                    f"--resume-state carry: no trust-region state beside the checkpoint "
                    f"({_side}); a checkpoint without one carries the controls "
                    "alone — resume it with --resume-state controls, and say so"
                )
            with open(_side) as fh:
                _resume_state = json.load(fh)
            _k0 = int(_resume_state["k"])
            say(
                f"  resuming the trust region's state: step {_k0}, radius "
                f"{_resume_state['delta']:.4g}, hybrid length {_resume_state.get('hyb_len')}, "
                f"improving history {len(_resume_state['improving'])}, stalled "
                f"{_resume_state['stalled']}"
            )
        else:
            say("  resuming the CONTROLS ALONE (--resume-state controls): the region restarts")
    else:
        z0 = jnp.stack(prior_z)
    if int(np.shape(z0)[0]) != 2:
        raise SystemExit(
            f"the start control has {np.shape(z0)[0]} rows: the controls are two fields, the "
            "friction and the stiffness"
        )

    def _save_state(state: dict) -> None:
        return save_loop_state(
            state, dtc_holder=_dtc_holder, tr_state=_tr_state, ckpt=ckpt, rank=rank
        )

    # ---- The metric, one factorization for the whole run ---------------------
    precond = None
    if method in ("lbfgs-precond", "gauss-newton", "newton-cg", "lbfgs-balanced"):
        t_lu = time.time()
        _balanced = method == "lbfgs-balanced"
        precond = problem.preconditioner(n_fields=int(np.shape(z0)[0]), balanced=_balanced)
        say(
            f"  metric  {'D^(1/2) T^-1 D^(1/2) (AREA-BALANCED)' if _balanced else 'T^-1'} "
            f"factorized in {time.time() - t_lu:.2f} s "
            f"(nnz {problem.regularization_operator.nnz})",
            flush=True,
        )

    # ---- The run ------------------------------------------------------------
    #
    # (gradient index, product index, wall, newton inside it, the linearize's share of that wall)
    # per Hessian-vector product: the entry's own timing: a product is timed whole where production
    # calls it and attributed inside from the op-logs, whose walls must sum to at most this
    _hv_walls: list = []
    #: The walks and what each derivative was read from: one row per forward walk of the
    #: trust-region loop (its kind, the control's and the starting seed's digests, the walk key, its
    #: `J`, the solves and Newton steps it made), one per gradient (the walk key it was transposed
    #: or differentiated from) and one per product (the walk key of the push it applied, and the
    #: derivative calls inside it with their linearization misses, off the backend's own
    #: `memo_hit`). Banked as JSON, both spellings, so the replaced one is the negative control on
    #: the same instrument
    _walk_log: list = []
    _gradient_log: list = []
    _gradient0: list = [None]  # evaluation 0's gradient vector, banked
    _product_log: list = []
    #: every product's and every CG row's record as it is produced (`cg_record_path`)
    _rec = cg_record_path(out_dir, tag) if rank == 0 else None
    if _rec is not None:
        open(_rec, "w").close()
    #: ``(J, uv)`` of every trial walked at the trust region's current point, kept under the jump
    #: test (`--discontinuity`) and banked when the loop stops on one
    _trials_here: list = []
    _gnf = "separate"
    #: the trust-region run's resolved `study.TrustRegionConfig`, banked with the run
    _tr_banked: dict = {}
    #: trial costs the forward REFUSED (`walks.STATE_REFUSALS`): each a failed trial
    _trial_refusals: list = [0]
    #: the low-rank preconditioner's factorisation and its price, when one ran
    _lowrank_bank: dict = {}
    #: the Ritz-pair recycling's per-step record: empty unless the run recycled
    _recycle_log: list = []
    if method in ("lbfgs", "lbfgs-precond", "lbfgs-balanced"):
        opt = preconditioned_lbfgs(precondition=precond)
        res = fit(logged_cost, z0, opt, max_iters=max_iters, linesearch=True, log_every=1)
    else:
        # Gauss-Newton / Newton-CG: the reduced Hessian is the composed operator through the
        # velocity node: no field vocabulary, no hand chain, no backend call in this block: the
        # objective differentiates this driver's own forward with JAX and the node binds the
        # backend's kernels.
        _hv_count = [0]
        _vg_count = [0]

        # **Jitted once.** `fit_newton_cg` calls these eagerly (its outer loop is host Python: the
        # inner CG is a Python loop over PETSc solves, so there is nothing to jit at the loop
        # level), and an un-jitted `jax.value_and_grad(cost)` re-traces and re-compiles the whole
        # reverse graph on every call: minutes per evaluation at 10^5 cells. `optimize.fit`'s own
        # step is jitted for the same reason; this is the caller doing it for the loop that is not.
        # And the SEED is a traced ARGUMENT of each of them: the trajectory's own seed comes back as
        # an output and the host threads it into the next call, so every solve after the first
        # adopts. Both jitted graphs are the objective's own (`problem.cost_seeded` /
        # `problem.value_and_grad_seeded`): this driver hands them its forward and its record.
        _cost_jit = problem.cost_seeded(surface_and_seed)
        _vg_jit = problem.value_and_grad_seeded(surface_and_seed, record=_record)
        _seed = [seed_holder[0]]
        # The Hv's forward starts from the ROOT the gradient established at z, never from the last
        # trial's: a rejected step leaves `_seed` at the rejected root, possibly decades off, and
        # the next Hv would re-solve from it
        _hv_seed = [seed_holder[0]]

        def _walk_key(z: "jax.Array", seed: object) -> bytes:
            return walk_key(z, seed)

        def _mark() -> tuple:
            return walk_mark(be=be)

        def _spent(m0: tuple) -> dict:
            return walk_spent(m0, mark=_mark)

        def _log_walk(kind: str, z: "jax.Array", key: bytes, j: float, m0: tuple) -> None:
            return log_walk(
                kind,
                z,
                key,
                j,
                m0,
                spent=_spent,
                vg_count=_vg_count,
                walk_key_hook=_walk_key,
                walk_log=_walk_log,
            )

        def value_and_grad(z: "jax.Array") -> tuple:
            return gradient_walk(
                z,
                bank_point_hook=_bank_point,
                closure_check_hook=_closure_check,
                gradient0=_gradient0,
                gradient_log=_gradient_log,
                hv_seed=_hv_seed,
                log_walk_hook=_log_walk,
                mark=_mark,
                seed=_seed,
                take_bank=_take_bank,
                vg_count=_vg_count,
                vg_jit=_vg_jit,
                walk_bank=_walk_bank,
                walk_key_hook=_walk_key,
                walk_log=_walk_log,
                bank_state=bank_state,
                epochs=epochs,
            )

        # ---- The reduced Hessian is the composed operator ----------------------
        #
        # `problem.hessian_operator` differentiates the same traced forward the gradient is
        # `jax.grad` of (`jax.jvp` / `jax.vjp` of it for Gauss–Newton, `jax.jvp(jax.grad(.))` for
        # Newton), and through the primitive node those bind the backend's tangent, adjoint and
        # fused adjoint-jvp: the composition `tests/petsc/test_fo_forward_mode.py` certifies (the
        # composed tangent and hvp are the backend's operators and cost no extra forward; jvp and
        # jvp-of-grad against central FD; every HVP spelling agrees), the HVP-vs-FD row of
        # `test_fo_adjoint.py` gates and `test_fo_perf_ratchet.py`'s t/h ratchet prices. Jitted once
        # with the seed a traced argument, as the gradient is. The heartbeat's Newton count is the
        # instrument that says an Hv solved nothing.
        from jaxmali.inversion.study import TrustRegionConfig

        # The method's defaults are resolved by `for_method` from the DECLARED keyed table
        # (`study.TRUST_REGION_METHODS`): `linearization` (``held`` is bitwise for Gauss–Newton, and
        # for Newton-CG under the curvature misfit form), `cg_budget` (``hybrid`` in both columns)
        # and `cg_forcing_ref`; a flag given here overrides its table
        _tr = TrustRegionConfig.for_method(
            method,
            **{
                k: v
                for k, v in (
                    ("max_cg", None if max_cg is None else int(max_cg)),
                    ("radius", None if tr_radius is None else float(tr_radius)),
                    ("cg_forcing", None if cg_forcing is None else float(cg_forcing)),
                    ("ratio_product", ratio_product),
                    ("region_norm", region_norm),
                    ("linearization", hessian_linearization or None),
                    ("lowrank_rank", None if hessian_lowrank is None else int(hessian_lowrank)),
                    (
                        "lowrank_oversample",
                        None
                        if hessian_lowrank_oversample is None
                        else int(hessian_lowrank_oversample),
                    ),
                    ("cg_stop", cg_stop),
                    ("cg_model_eta", None if cg_model_eta is None else float(cg_model_eta)),
                    ("cg_record", bool(cg_record) or None),
                    ("cg_reorth", cg_reorth),
                    ("cg_recycle", cg_recycle),
                    ("cg_budget", cg_budget or None),
                    ("cg_forcing_ref", cg_forcing_ref or None),
                    ("hybrid_length", hybrid_length),
                )
                if v is not None
            },
        )
        say(f"  trust region: {_tr}", flush=True)
        import dataclasses as _dc

        from jaxmali.inversion.study import trust_region_loop

        # The outer loop's spellings, registered beside the column, not cells of it: the method's
        # `study.TRUST_REGION_LOOP` entry with any flag over it, validated there
        _loop = trust_region_loop(
            method,
            globalization=globalization,
            resolve_products=resolve_products,
            forcing=forcing,
            discontinuity=discontinuity,
        )
        say(f"  outer loop: {_loop}", flush=True)
        # The noise in the cost is measured, never chosen: read from the probe's own record, refused
        # when the probe did not resolve it, its file's digest in the meta
        _noise = None
        if noise_floor:
            import hashlib as _hl
            import json as _js

            with open(noise_floor, "rb") as _fh:
                _raw = _fh.read()
            _nf = _js.loads(_raw)
            if not _nf.get("resolved") or not isinstance(_nf.get("sigma"), (int, float)):
                raise SystemExit(
                    f"--noise-floor {noise_floor}: no RESOLVED measured sigma in it (the noise "
                    "probe's reader writes `sigma` and `resolved`); the noise is measured, never "
                    "chosen"
                )
            _noise = float(_nf["sigma"])
            say(
                f"  noise floor: sigma={_noise:.6g} scale={_nf.get('scale')} "
                f"from {os.path.abspath(noise_floor)} sha256={_hl.sha256(_raw).hexdigest()[:16]}",
                flush=True,
            )
        # the radius floor derived per point from the measured noise, read as the noise floor's is
        # (a resolved `sigma`, its digest in the meta), never beside a fixed floor
        _rfn = None
        if radius_floor_noise:
            import hashlib as _hl
            import json as _js

            if radius_floor is not None:
                raise SystemExit(
                    "--radius-floor-noise derives the floor per point: drop --radius-floor"
                )
            with open(radius_floor_noise, "rb") as _fh:
                _raw = _fh.read()
            _rf = _js.loads(_raw)
            if not _rf.get("resolved") or not isinstance(_rf.get("sigma"), (int, float)):
                raise SystemExit(
                    f"--radius-floor-noise {radius_floor_noise}: no RESOLVED measured sigma in it; "
                    "the noise is measured, never chosen"
                )
            _rfn = float(_rf["sigma"])
            say(
                f"  radius floor from the noise: sigma={_rfn:.6g} from "
                f"{os.path.abspath(radius_floor_noise)} sha256={_hl.sha256(_raw).hexdigest()[:16]}",
                flush=True,
            )
        # The walks per control: `study.GN_FORWARD` with the flag over it, refused where the
        # spelling has no meaning (Newton-CG, a backtracking loop, a per-product linearization)
        # rather than silently run as ``separate``
        from jaxmali.inversion.study import gn_forward_for

        try:
            _gnf = gn_forward_for(
                method,
                gn_forward,
                globalization=_loop["globalization"],
                linearization=_tr.linearization,
            )
        except ValueError as _e:
            raise SystemExit(f"--gn-forward: {_e}") from None
        say(f"  gn forward: {_gnf}", flush=True)
        if _dt_on and (_gnf != "shared" or _loop["globalization"] != "trust_region"):
            raise SystemExit(
                "--dt-control fixed serves an accepted trial's walk as the next base (the trial "
                "LINEARIZES and transposes, --gn-forward shared) under the trust region; got gn "
                f"forward {_gnf!r}, globalization {_loop['globalization']!r}"
            )

        if _dt_on:
            if dt_n is not None:
                _n0 = int(dt_n)
                say(f"  dt-control: the step DECLARED, {_n0} per interval (--dt-n)")
            elif _resume_state is not None and _resume_state.get("dt_n") is not None:
                _n0 = int(_resume_state["dt_n"])
                say(f"  dt-control: the step carried from the previous leg, {_n0} per interval")
            else:
                # The first iterate's step: the step MALI's adaptive rule takes at the start state —
                # the startup solve at z0 (one solve) — as n steps per forcing interval
                # (`inversion.walks.initial_n`, the model stating its step)
                from jaxmali.inversion.walks import initial_n

                _n0, _cfl0 = initial_n(
                    model,
                    z0,
                    lambda zz: Controls(mu_friction=10.0 ** zz[0], stiffness_factor=10.0 ** zz[1]),
                )
                say(
                    f"  dt-control: MALI's adaptive step at the start is {_cfl0 / 86400:.3f} d -> "
                    f"{_n0} steps per interval",
                    flush=True,
                )
            from jaxmali.inversion.walks import FixedStep, initial_n, walk_opening

            # the walk's opening (`walks.walk_opening`): a source leg's banked value, or MALI's
            # adaptive step at this run's start (the startup solve at z0)
            _open_s = walk_opening(
                dt_opening,
                lambda: initial_n(
                    model,
                    z0,
                    lambda zz: Controls(mu_friction=10.0 ** zz[0], stiffness_factor=10.0 ** zz[1]),
                )[1],
                say,
            )

            def _dt_write(record: dict) -> None:
                return write_dt_control(record, out_dir=out_dir, rank=rank, tag=tag)

            _dtc_holder[0] = FixedStep(
                _n0,
                cfl=dt_cfl or "abort",
                rule=_dt_rule,
                floor=int((_resume_state or {}).get("dt_floor", 1)),
                opening_s=_open_s,
                config=cfg,
                capacity=step_capacity,
                n_intervals=model.n_intervals,
                say=say,
                write=_dt_write,
            )
            if rank == 0:
                with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                    fh.write(f"dt control: fixed n0={_n0} dt0_s={_dtc_holder[0].dt_s:.0f}\n")
                    if dt_hold:
                        fh.write(f"dt control: HELD at n={_n0} for the whole arm (--dt-hold)\n")
                    if dt_cfl == "record":
                        fh.write("dt control: CFL overs RECORDED, not refused (--dt-cfl record)\n")
                    fh.write(f"dt control: step rule {_dt_rule} (--dt-step-rule)\n")
                    if _open_s is not None:
                        fh.write(
                            f"dt control: opening held at {_dtc_holder[0].opening_s:.0f} s "
                            f"(--dt-opening {dt_opening})\n"
                        )
        _dtc = _dtc_holder[0]

        def trial_cost(z: "jax.Array") -> float:
            return seeded_trial_cost(
                z,
                closure_check_hook=_closure_check,
                cost_jit=_cost_jit,
                log_walk_hook=_log_walk,
                mark=_mark,
                note_refused_hook=_note_refused,
                seed=_seed,
                trial_refusals=_trial_refusals,
                walk_key_hook=_walk_key,
                epochs=epochs,
                say=say,
            )

        _tr_banked.update(_dc.asdict(_tr))
        # The inner SOLVE, resolved, into the meta: the other half of the operator-configuration
        # enumeration, so a flipped default shows in the run's own record
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(format_configuration_line(INNER_SOLVE_MARKER, _tr_banked) + "\n")
                # The Newton product's spelling of eq. 6: ``curvature`` is fold-invariant (held is
                # motion under it), ``composed`` the replaced spelling
                fh.write(f"newton misfit form: {newton_misfit_form}\n")
                # The outer loop: a run without this line ran ``trust_region`` / ``recomputed``, the
                # only spellings there were
                fh.write(format_configuration_line(OUTER_LOOP_MARKER, _loop) + "\n")
                # The walks per control: a run without this line ran ``separate``
                fh.write(f"{GN_FORWARD_MARKER} {_gnf}\n")
                # The store bounds as resolved: the J store's is a registered setting
                # (`core/config.FO_SETTINGS`), so a run records the bound it ran at
                fh.write(store_bounds_line() + "\n")
                # Which fills the J store keeps: a registered setting, so a run records the
                # direction it ran at
                from jaxmali.solver.fo.solve import jacobian_retain

                fh.write(f"{JAC_RETAIN_MARKER} {jacobian_retain()}\n")
                # The run's stop: the rung, and the in-loop stall stop when declared
                fh.write(
                    f"stop rule: stop_cost={stop_cost} stall_window={stall_window} "
                    f"stall_rel={stall_rel}"
                    + ("" if stop_wall is None else f" stop_wall={float(stop_wall):.0f}")
                    # the floor ends the loop at a rejection there; absent, no floor
                    + ("" if radius_floor is None else f" radius_floor={float(radius_floor)!r}")
                    # the floor derived per point, its noise json named
                    + (
                        ""
                        if not radius_floor_noise
                        else f" radius_floor_noise={radius_floor_noise}"
                    )
                    + "\n"
                )
                if free_rows is not None:
                    # written off the default only: a run without the line stepped every control row
                    fh.write(f"free rows: {free_rows}\n")
                if cg_negative_curvature not in (None, "boundary"):
                    # written off the default only: a run without the line ran Steihaug's boundary
                    # walk, the only response there was
                    fh.write(f"cg negative curvature: {cg_negative_curvature}\n")
                if t0_years:
                    # a restarted walk says what it started from; absent, a cold start
                    fh.write(
                        f"restart: state0={state0} t0_years={int(t0_years)} "
                        f"intervals={model.n_intervals} "
                        f"epochs={[int(y) for y in cast('dict', epochs)['epoch_start_years']]}\n"
                    )
        _newton = method == "newton-cg"
        _hv_jit = jax.jit(
            lambda z, v, seed: problem.hessian_operator(
                lambda zz: surface_and_seed(zz, seed)[0],
                newton=_newton,
                misfit_form=newton_misfit_form,
            )(z, v)
        )
        # ---- The linearization, held across an outer step's products ------------------
        #
        # `_hv_jit` (the per-product spelling) re-traces the forward inside every product, and
        # through the primitive node that binds the SOLVE primitive per product: a store hit or a
        # 0-Newton walk, never a Newton step, invisible to the heartbeat's count; and its `install`
        # displaces the retained derivative state, so the tangent behind it re-fills on every
        # product. Held, the forward is linearized once per control (`_lin_jit`, the same node, the
        # same traced forward) and each product is its tangent and adjoint on the retained (J, PC).
        # ``held`` in both methods' columns: bitwise for Gauss–Newton (the same two primitives,
        # nothing split), and for Newton-CG under the ``curvature`` misfit form. TWO executables,
        # each compiled once: the push-forward is a pytree of residuals and crosses the jit
        # boundary. Keyed on the control's and the root's bytes: a memo keyed on theta alone
        # restores a linearization one ulp away.
        _lin_jit = jax.jit(
            lambda z, seed: problem.hessian_linearize(
                lambda zz: surface_and_seed(zz, seed)[0],
                z,
                newton=_newton,
                misfit_form=newton_misfit_form,
            )
        )
        _prod_jit = jax.jit(lambda push, z, v: problem.hessian_product(push, z, v, newton=_newton))
        # ---- The walk protocol ---------------------------------------------------------
        #
        # One walk per control, and the fixed step's moves around it, are the inversion's
        # (`inversion.walks.WalkProtocol`): this driver hands it its forward, its seed cells, the
        # step policy and its reporting (the commit below, the walk ledger, the banks)
        from jaxmali.inversion.walks import WalkProtocol

        def _commit_walk(w: dict, z: "jax.Array") -> tuple:
            return commit_walk(
                w,
                z,
                bank_point_hook=_bank_point,
                gradient0=_gradient0,
                gradient_log=_gradient_log,
                record=_record,
                vg_count=_vg_count,
                bank_state=bank_state,
            )

        def _clear_bank() -> None:
            return clear_walk_bank(walk_bank=_walk_bank)

        _walks = WalkProtocol(
            problem=problem,
            # under `--dt-control fixed` the same one walk at the fixed step, a traced argument of
            # the executable; under ``separate`` with the adaptive step, no walk
            forward=(
                surface_and_seed_dt if _dt_on else (surface_and_seed if _gnf == "shared" else None)
            ),
            lin_jit=_lin_jit,
            gnf=_gnf,
            step=_dtc,
            capacity=step_capacity,
            seed=_seed,
            hv_seed=_hv_seed,
            walk_key=_walk_key,
            mark=_mark,
            log_walk=_log_walk,
            counts=lambda: solve_counts(be),
            t0=t0,
            closure_check=_closure_check if epochs is not None else None,
            take_bank=_take_bank if bank_state else None,
            clear_bank=_clear_bank if bank_state else None,
            note_trial=_note_trial,
            note_refused=_note_refused,
            commit=_commit_walk,
            track_trials=_loop["discontinuity"] != "none",
            trials_here=_trials_here,
            vel_of=_vel_of,
            trial_refusals=_trial_refusals,
            say=say,
            materialised_or_refused=materialised_or_refused,
            refusals=STATE_REFUSALS,
        )
        # the products read the held linearization (`_held_push`; `hvp` logs its key)
        _held, _held_push = _walks.held, _walks.held_push
        if _gnf == "shared":
            value_and_grad = _walks.value_and_grad
            # every outer loop's trial cost: the backtracking loops' and the trust region's
            trial_cost = _walks.trial_cost

        def hvp(z: "jax.Array", v: "ArrayLike") -> "jax.Array":
            return hessian_vector_walk(
                z,
                v,
                held=_held,
                held_push=_held_push,
                hv_count=_hv_count,
                hv_jit=_hv_jit,
                hv_seed=_hv_seed,
                hv_walls=_hv_walls,
                mark=_mark,
                newton=_newton,
                prod_jit=_prod_jit,
                product_log=_product_log,
                rec=_rec,
                spent=_spent,
                tr=_tr,
                vg_count=_vg_count,
                be=be,
                method=method,
                say=say,
            )

        # ---- The low-rank misfit Hessian as the CG's preconditioner -------------------
        #
        # The factorisation of `H_mis v = λ T v` at the run's starting control, over the
        # Gauss–Newton misfit product whichever method runs, applied as `(T + H_mis)^-1` in place of
        # `T^-1` for the whole run. Its products are real products (a tangent and an adjoint solve
        # each, counted in the run's pair by the context's own ledgers), so they are heart-beaten
        # and banked beside the loop's, never hidden in a setup line. The flag's presence builds,
        # its value is the rank: an explicit `--hessian-lowrank 0 --hessian-lowrank-oversample 0`
        # reaches the factorisation's `m == 0` short circuit (the object that is `T^-1`), which is
        # how the twin gate holds the rank-0 limit bitwise through the driver rather than in a unit
        # row alone
        if hessian_lowrank is not None:
            _t_lr = time.perf_counter()
            _lin_gn = jax.jit(
                lambda z, seed: problem.hessian_linearize(
                    lambda zz: surface_and_seed(zz, seed)[0], z, newton=False
                )
            )
            _misfit_jit = jax.jit(lambda push, z, v: problem.misfit_hessian_product(push, z, v))
            # The linearization at z0 is built on the first product, not before: at m == 0 the
            # factorisation issues no product, and an eager linearize here would SOLVE at z0 before
            # the loop's own first gradient: one solve more than the plain run and its z one ulp off
            # (a repeat of a cold first solve)
            _push0: list = [None]
            _lr_count = [0]

            def _misfit_hvp(v: "ArrayLike") -> "np.ndarray":
                return misfit_hessian_vector(
                    v,
                    hv_seed=_hv_seed,
                    lin_gn=_lin_gn,
                    lr_count=_lr_count,
                    misfit_jit=_misfit_jit,
                    push0=_push0,
                    be=be,
                    say=say,
                    z0=z0,
                )

            lr = problem.low_rank_preconditioner(
                _misfit_hvp,
                rank=int(_tr.lowrank_rank),
                oversample=int(_tr.lowrank_oversample),
                seed=int(_tr.lowrank_seed),
                n_fields=2,
            )
            _spec = (
                f"{lr.eigenvalues[0]:.4g} .. {lr.eigenvalues[-1]:.4g} "
                f"({int(np.sum(lr.eigenvalues > 1.0))} above 1)"
                if lr.rank
                else "EMPTY — the m == 0 short circuit, T^-1 itself"
            )
            say(
                f"  low-rank preconditioner BUILT at z0: rank {lr.rank} + oversample "
                f"{int(_tr.lowrank_oversample)} = {lr.n_products} products in "
                f"{time.perf_counter() - _t_lr:.1f} s; generalized eigenvalues {_spec}",
                flush=True,
            )
            _lowrank_bank = dict(
                lowrank_eigenvalues=np.asarray(lr.eigenvalues, dtype=np.float64),
                lowrank_vectors=np.asarray(lr.vectors, dtype=np.float64),
                lowrank_products=int(lr.n_products),
                lowrank_seconds=float(time.perf_counter() - _t_lr),
                lowrank_source="built",
            )

            # `T^-1` reaches the CG as a jax array (a `pure_callback`) and the factorisation's apply
            # is plain numpy, so the apply is handed over as a jax array and the loop's `add_scale`
            # runs the same fused op under either metric.
            def _low_rank_apply(v: "ArrayLike") -> jax.Array:
                return jnp.asarray(lr(v))

            precond = _low_rank_apply
        # ---- The CG's own Ritz pairs, carried step to step ----------------------------
        #
        # After every outer step the solve's recorded Lanczos process gives its Ritz pairs
        # (`optimize.cg_ritz_pairs`, no product) and the carried low-rank set absorbs them in the
        # prior's metric (`LowRankHessian.recycled`); the next CG runs with it. The first step runs
        # with `T^-1`, as the control does. Each step's rank, new pairs and top value are printed
        # and banked (`recycle_log`).
        _recycle_hook = None
        if int(_tr.cg_recycle) > 0:
            from jaxmali.optimize import CG_TRACE_COLUMNS as _TC
            from jaxmali.optimize import cg_basis_arrays, cg_lanczos, cg_ritz_pairs

            _n_ctl = int(np.asarray(z0).size)
            _carried = [problem.low_rank_from_bank(np.zeros(0), np.zeros((_n_ctl, 0)), n_fields=2)]

            def _recycle_hook(
                basis: list, trace: "Sequence", _k: int = int(_tr.cg_recycle)
            ) -> "Callable[[jax.Array], jax.Array]":
                r_b, y_b, rz_b = cg_basis_arrays(basis)
                alpha, beta, m = cg_lanczos(np.asarray(trace)[:, _TC.index("curv")], rz_b)
                theta, u, _rep = cg_ritz_pairs(r_b, y_b, rz_b, alpha, beta, m, max_pairs=_k)
                _carried[0] = _carried[0].recycled(theta, u, max_rank=_k)
                c = _carried[0]
                top = float(1.0 + c.eigenvalues[0]) if c.rank else float("nan")
                _recycle_log.append((float(m), float(theta.size), float(c.rank), top))
                say(
                    f"    recycle: {theta.size} Ritz pairs from {m} Lanczos steps; carried rank "
                    f"{c.rank}, top {top:.4g}",
                    flush=True,
                )

                def _recycled(v: "jax.Array") -> "jax.Array":
                    return jnp.asarray(c(v))

                return _recycled

        # ---- The Newton product certified: A Taylor test ------------------------------
        #
        # `--certify-hessian`: at the run's START (the prior), along CG's own first direction
        # `T^-1 g` and a smooth random `T^-1 xi` (both unit), the run's product (`hvp` above, the
        # closure the loop calls, so its operator proof fires here too) against the gradient's
        # Taylor remainder on `inversion/hessian_taylor.py`'s ladder. Every perturbed gradient
        # starts from the prior's root (a fixed start, so the ladder's points differ only by `eps`).
        # The remainder of a dropped chain term (`ln10 · g_I ⊙ v`, g_I the misfit's z-gradient)
        # comes from the same gradients: the coverage. Gauss–Newton's product at the same (z, v) is
        # a reading. A reading, never a lever: the run then takes no step.
        if certify_hessian:
            # `--certify-spec <json>`: {"start": <npz with "z">, "directions": <npz of named
            # vectors>}: the same instrument at another state and along given directions (the
            # negative-curvature direction a recorded CG met). Without it: the run's start and the
            # two directions above.
            _spec_c = {}
            if certify_spec:
                with open(certify_spec) as _spec_fh:
                    _spec_c = json.load(_spec_fh)
            # ``"taylor": false``: the split alone along many directions: the products, the chain
            # term and the tangent, no gradient ladder
            _taylor = bool(_spec_c.get("taylor", True))
            # under gauss-newton the run's product is the Gauss–Newton product, so the split alone
            # reads the run's own curvature along given directions: `hvp`, its held linearization at
            # its own forward (a fixed-dt run's walk), never a second linearization of the
            # adaptive-dt map, and no tangent or observation walk beside it
            _gn_c = method == "gauss-newton" and not _taylor
            if method != "newton-cg" and not _gn_c:
                raise SystemExit(
                    "--certify-hessian certifies the NEWTON product; run it under --invert "
                    'newton-cg (under gauss-newton the split alone, `"taylor": false` in '
                    "--certify-spec: the line's own product along given directions)"
                )
            from jaxmali.inversion import hessian_taylor as _ht

            _t_cert = time.perf_counter()
            _zc = jnp.asarray(z0)
            if "start" in _spec_c:
                _zc = jnp.asarray(np.load(_spec_c["start"])["z"])
            _fc, _gc = value_and_grad(_zc)
            _gc = np.asarray(_gc)
            _root_c = _seed[0]
            _g_reg = np.asarray(jax.jit(jax.grad(problem.regularization))(_zc))
            _g_mis = _gc - _g_reg
            _m_c = (lambda v: v) if precond is None else precond
            if "directions" in _spec_c:
                with np.load(_spec_c["directions"]) as _dd:
                    _dirs_c = {
                        k: np.asarray(_dd[k], dtype=np.float64).reshape(_gc.shape)
                        for k in _dd.files
                    }
                _dirs_c = {k: v / np.linalg.norm(v) for k, v in _dirs_c.items()}
            else:
                _v1 = np.asarray(_m_c(jnp.asarray(_gc)))
                _xi = np.random.default_rng(_ht.SEED).standard_normal(_gc.shape)
                _v2 = np.asarray(_m_c(jnp.asarray(_xi)))
                _dirs_c = {
                    "pg": _v1 / np.linalg.norm(_v1),
                    "smooth": _v2 / np.linalg.norm(_v2),
                }
            say(f"  certify at J {float(_fc):.6e}, directions {sorted(_dirs_c)}", flush=True)
            _hv_c, _hgn_c, _du_c = {}, {}, {}
            _u_c = None
            if _gn_c:
                for _nm, _v in _dirs_c.items():
                    _hv_c[_nm] = _hgn_c[_nm] = np.asarray(hvp(_zc, jnp.asarray(_v)))
            else:
                _lin_gn_c = jax.jit(
                    lambda z, seed: problem.hessian_linearize(
                        lambda zz: surface_and_seed(zz, seed)[0], z, newton=False
                    )
                )
                _prod_gn_c = jax.jit(
                    lambda push, z, v: problem.hessian_product(push, z, v, newton=False)
                )
                # One Gauss–Newton linearization at the state serves every direction: its push is
                # the forward's tangent, so `du` for the per-cell sensitivity costs one tangent
                _push_gn = jax.block_until_ready(_lin_gn_c(_zc, _hv_seed[0]))
                _tan_c = jax.jit(lambda push, v: push(v))
                _u_c = np.asarray(
                    jax.jit(lambda z, seed: surface_and_seed(z, seed)[0])(_zc, _hv_seed[0])
                )
                for _nm, _v in _dirs_c.items():
                    _hv_c[_nm] = np.asarray(hvp(_zc, jnp.asarray(_v)))
                    _hgn_c[_nm] = np.asarray(
                        jax.block_until_ready(_prod_gn_c(_push_gn, _zc, jnp.asarray(_v)))
                    )
                    _du_c[_nm] = np.asarray(
                        jax.block_until_ready(_tan_c(_push_gn, jnp.asarray(_v)))
                    )
            _eps_c = _ht.ladder()
            _cert_rows: dict = {}
            _cert_bank: dict = {
                "g0": _gc,
                "g_misfit": _g_mis,
                "eps": np.asarray(_eps_c),
                "J": float(_fc),
                **({} if _u_c is None else {"u": _u_c}),
            }
            for _nm, _v in _dirs_c.items():
                _c = _ht.chain_term(_g_mis, _v)
                _sp = _ht.split(_hv_c[_nm], _c, _v, hgn=_hgn_c[_nm], u=_u_c, du=_du_c.get(_nm))
                _bank_nm = {
                    f"v_{_nm}": _v,
                    f"hv_{_nm}": _hv_c[_nm],
                    f"hgn_{_nm}": _hgn_c[_nm],
                    f"chain_{_nm}": _c,
                    **({f"du_{_nm}": _du_c[_nm]} if _nm in _du_c else {}),
                }
                if _taylor:
                    _grads = []
                    for _eps in _eps_c:
                        _seed[0] = _root_c
                        _, _ge = value_and_grad(_zc + _eps * jnp.asarray(_v))
                        _grads.append(np.asarray(_ge))
                    _cert_rows[_nm] = {
                        **_ht.verdict(_gc, _grads, _eps_c, _hv_c[_nm], _c, hgn=_hgn_c[_nm]),
                        **_sp,
                    }
                    _bank_nm[f"grads_{_nm}"] = np.stack(_grads)
                else:
                    _cert_rows[_nm] = _sp
                _cert_bank.update(_bank_nm)
            _seed[0] = _root_c
            _hv_seed[0] = _root_c
            if _taylor:
                say(_ht.report(_cert_rows), flush=True)
            say(_ht.report_split(_cert_rows), flush=True)
            _ok = all(r.get("hc1", True) and r.get("hc2", True) for r in _cert_rows.values())
            say(
                f"  CERTIFY {'PASS' if _ok else 'FAIL'}"
                + ("" if _taylor else " (split only — no Taylor ladder)")
                + ": "
                + " ".join(
                    f"{n}(hc1={r.get('hc1')},hc2={r.get('hc2')})" for n, r in _cert_rows.items()
                )
                + f"  [{time.perf_counter() - _t_cert:.1f} s]",
                flush=True,
            )
            if rank == 0:
                np.savez(
                    os.path.join(out_dir, f"{tag}_certify.npz"),
                    rows=json.dumps(_cert_rows),
                    **_cert_bank,
                )
                with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                    fh.write(
                        "certify: "
                        + " ".join(
                            f"{n}_hc1={r.get('hc1')} {n}_hc2={r.get('hc2')} "
                            f"{n}_ratio={r.get('ratio_forward_over_chain', float('nan')):.4e}"
                            for n, r in _cert_rows.items()
                        )
                        + "\n"
                    )
            max_iters = 0

        _free = None
        if free_rows is not None:
            # a 0/1 mask over z0's rows: the step moves the named rows only
            _rows = sorted({int(r) for r in str(free_rows).split(",") if r.strip()})
            _nz = int(np.shape(z0)[0])
            if not _rows or any(r < 0 or r >= _nz for r in _rows) or np.ndim(z0) != 2:
                raise SystemExit(
                    f"--free-rows {free_rows}: rows of a ({_nz}, n) control, comma-separated"
                )
            if _recycle_hook is not None:
                raise SystemExit(
                    "--free-rows with --cg-recycle: the recycled preconditioner is not projected"
                )
            _fm = np.zeros(np.shape(z0))
            _fm[_rows] = 1.0
            _free = jnp.asarray(_fm)
            say(f"  free rows: {_rows} of {_nz} (a step moves those control rows only)", flush=True)
        res = fit_newton_cg(
            value_and_grad,
            hvp,
            z0,
            free=_free,
            # every outer loop evaluates trials the forward may refuse: the backtracking loops (the
            # line search, the inexact Newton method) and the trust region. A refused trial is +inf,
            # so ρ = −inf and the ratio test rejects and shrinks it. Every trial the forward solves
            # costs what it did
            cost_fn=trial_cost,
            precondition=precond,
            max_iters=max_iters,
            max_cg=int(_tr.max_cg),
            cg_forcing=float(_tr.cg_forcing),
            radius=float(_tr.radius),
            ratio_product=_tr.ratio_product,
            region_norm=_tr.region_norm,
            cg_stop=_tr.cg_stop,
            cg_model_eta=float(_tr.cg_model_eta),
            cg_record=bool(_tr.cg_record),
            cg_reorth=_tr.cg_reorth,
            cost_target=stop_cost,
            deadline=None if stop_wall is None else t0 + float(stop_wall),
            cg_recycle=_recycle_hook,
            cg_budget=_tr.cg_budget,
            cg_forcing_ref=_tr.cg_forcing_ref,
            hybrid_length=_tr.hybrid_length,
            globalization=_loop["globalization"],
            resolve_products=_loop["resolve_products"],
            forcing=_loop["forcing"],
            discontinuity=_loop["discontinuity"],
            noise=_noise,
            radius_floor=None if radius_floor is None else float(radius_floor),
            radius_floor_noise=_rfn,
            cg_negative_curvature=cg_negative_curvature or "boundary",
            log_every=1,
            # the trust region's whole state, carried across legs
            resume_state=_resume_state,
            on_step=_save_state,
            # the inner solve's rows on disk as each is produced
            on_record=None
            if _rec is None
            else (lambda kind, row: cg_record_append(_rec, kind, row)),
            # the step is part of the objective (``retry`` only: every other rule's loop is the one
            # without it)
            objective_epoch=(
                (lambda: _dtc_holder[0].n)
                if (_dtc_holder[0] is not None and _dtc_holder[0].rule == "retry")
                else None
            ),
            **(
                cast(
                    "dict[str, Any]",
                    {} if stall_window is None else {"stall_window": int(stall_window)},
                )
            ),
            **(
                cast("dict[str, Any]", {} if stall_rel is None else {"stall_rel": float(stall_rel)})
            ),
        )

    wall = time.time() - t0
    z = np.asarray(res.controls)
    mu, s = 10.0 ** z[0], 10.0 ** z[1]
    # The benchmark's own numbers: the ranks' `VmHWM`, summed. Each rank writes its own file (the
    # workers from `serve_fo_workers`, this one here), so there is no collective on an exit path. A
    # run that cannot state its footprint is not a benchmark.
    peak = peak_rss_table(out_dir, rank, 3.0)
    out = os.path.join(out_dir, f"{tag}_invert.npz")
    _n_solves, _newton, _ksp_newton, _ksp_linear = solve_counts(be)
    if rank == 0:
        # The per-state store as it stands at the end: one meta line, the same counters the npz
        # banks (`jac_store_reading`), so a log can read them
        _ls = lin_store_line(be)
        if _ls is not None:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_ls + "\n")
    np.savez(
        out,
        z=z,
        mu=mu,
        stiffness=s,
        # The paper's β² and C (the prior's conversion inverted: 1 in the paper's laws)
        beta2=1000.0 * mu * prior_mu_scale,
        C=(mu * prior_mu_scale) ** -3.0,
        A=a_ref / s**3,
        # evaluation 0's gradient vector (the resumed control's), so an FD run can be cut along it
        # and a per-cell reading needs no second walk
        **(cast("dict[str, Any]", {} if _gradient0[0] is None else {"gradient0": _gradient0[0]})),
        # z at every accepted point, the point files, and the last gradient: each point file holds
        # the rest (state, gradient, masks, schedule, both operators)
        **(
            cast(
                "dict[str, Any]",
                {}
                if not bank_state
                else {
                    "z_accepted": np.stack(_points_z) if _points_z else np.zeros((0,)),
                    "evaluation_accepted": np.asarray([p[0] for p in _points], dtype=int),
                    "J_accepted": np.asarray([p[1] for p in _points], dtype=float),
                    "point_files": np.asarray([os.path.basename(p[2]) for p in _points]),
                    **({} if _last_g[0] is None else {"gradient_last": _last_g[0]}),
                    # every trial walk's flips against its point (`_note_trial`)
                    "trial_log": json.dumps(_trial_log),
                },
            )
        ),
        cost0=res.cost0,
        cost=res.cost,
        n_iters=res.n_iters,
        n_cost=res.n_cost,
        n_grad=res.n_grad,
        n_hvp=res.n_hvp,
        n_neg_curvature=res.n_neg_curvature,
        stopped=str(getattr(res, "stopped", "")),
        #: whether the method's stopping rule fired (`FitResult.converged`): `stopped` names the
        #: rule, and an L-BFGS run's is "" either way
        converged=bool(getattr(res, "converged", False)),
        #: The inner SOLVE, one row per outer step: CG iterations, why it stopped (an index into
        #: `inner_exits`), the region and forcing it ran under, the ratio test's verdict and the
        #: solve's wall. Empty for a first-order run.
        inner=np.asarray(getattr(res, "inner", []) or np.zeros((0, 11)), dtype=float),
        inner_columns=np.asarray(_INNER_COLUMNS),
        inner_exits=np.asarray(_INNER_EXITS),
        #: Every CG iteration: (outer step, *`optimize.CG_TRACE_COLUMNS`). Nested, so one long solve
        #: prices every `max_cg` below its length
        inner_trace=np.asarray(
            getattr(res, "inner_trace", []) or np.zeros((0, 1 + len(_TRACE_COLUMNS))), dtype=float
        ),
        inner_trace_columns=np.asarray(("k", *_TRACE_COLUMNS)),
        #: The outer loop: under ``line_search`` one row per outer step
        #: (`optimize.LINE_SEARCH_COLUMNS`), and the products a ``recorded`` re-solve was served
        #: rather than formed: empty / 0 under the trust region's spellings
        line_search=np.asarray(
            getattr(res, "line_search", []) or np.zeros((0, len(_LS_COLUMNS))), dtype=float
        ),
        line_search_columns=np.asarray(_LS_COLUMNS),
        n_hvp_served=int(getattr(res, "n_hvp_served", 0)),
        #: The forcing sequence: under ``inexact_newton`` one row per outer step
        #: (`optimize.FORCING_COLUMNS`): the Eisenstat–Walker term each solve ran at, its raw value
        #: and safeguard floor, |g|_M, the linear model at the step taken, the carried term
        forcing=np.asarray(
            getattr(res, "forcing", []) or np.zeros((0, len(_FORCING_COLUMNS))), dtype=float
        ),
        forcing_columns=np.asarray(_FORCING_COLUMNS),
        # each jump the loop detected (`optimize.DISCONTINUITY_COLUMNS`), written only when there is
        # one, so a run that met none banks exactly the keys it always did
        **(
            cast(
                "dict[str, Any]",
                {}
                if not getattr(res, "discontinuity", None)
                else {
                    "discontinuity": np.asarray(res.discontinuity, dtype=float),
                    "discontinuity_columns": np.asarray(_DISCONTINUITY_COLUMNS),
                    # the cause, at 0 solves: each rejected trial's J and epoch velocities at the
                    # point the loop stopped (`gn_forward = shared` walks keep them)
                    **(
                        {}
                        if not _trials_here
                        else {
                            "rejected_J": np.asarray([t[0] for t in _trials_here], dtype=float),
                            "rejected_uv": np.stack([t[1] for t in _trials_here]),
                        }
                    ),
                },
            )
        ),
        # The CG basis, with `--cg-record`: per outer step the Gram matrix of the M-normalised
        # residuals (NaN-padded to the longest solve), the loss of orthogonality measured, and the
        # last step's basis rows `(r_j, M r_j, rz_j)`, from which that solve's Ritz pairs follow
        # (`optimize.cg_ritz_pairs`)
        **cast("dict[str, Any]", cg_record_bank(res)),
        #: the Ritz-pair recycling, per outer step (Lanczos steps, new Ritz pairs, carried rank,
        #: carried top value): empty when the run did not recycle
        recycle_log=np.asarray(_recycle_log or np.zeros((0, 4)), dtype=float),
        trust_region=json.dumps(_tr_banked),
        #: the loop's state at its last outer iteration, and the step this leg resumed from (0: a
        #: fresh start): what the next leg carries
        trust_region_state=json.dumps(_tr_state[0] or {}),
        resumed_from_step=np.array([int(_k0)]),
        hv_walls=np.asarray(_hv_walls or np.zeros((0, 5)), dtype=float),
        hv_walls_columns=np.asarray(["gradient", "product", "wall_s", "newton", "linearize_s"]),
        #: the walks per control and what each derivative was read from
        gn_forward=str(_gnf),
        walk_log=json.dumps(_walk_log),
        gradient_log=json.dumps(_gradient_log),
        product_log=json.dumps(_product_log),
        #: Every derivative fill and restore (the context's `fill_log`: caller, state key,
        #: root digest, wall) — what "no derivative call re-fills J" is counted from
        fill_log=json.dumps(
            list(getattr(getattr(be, "ctx", None), "fill_log", None) or []), default=float
        ),
        #: rank 0's J store at the end and the row ownership: the store's sizing reads these
        **cast("dict[str, Any]", jac_store_reading(be)),
        #: (evaluation, J, seconds, solves, newton, ksp_newton, ksp_linear) —
        #: cumulative at that evaluation, so J can be plotted against any of the
        #: four cost axes rather than against iterations alone.
        history=np.asarray(history, dtype=float),
        history_columns=np.asarray(
            ["evaluation", "J", "seconds", "solves", "newton", "ksp_newton", "ksp_linear"]
        ),
        solves=_n_solves,
        newton=_newton,
        newton_per_solve=np.asarray(newton_per_solve(be), dtype=int),
        ksp=_ksp_newton + _ksp_linear,
        ksp_newton=_ksp_newton,
        ksp_linear=_ksp_linear,
        wall=wall,
        observed=observed,
        gamma_s=gs,
        gamma_a=ga,
        a_ref=a_ref,
        method=method,
        budget=budget,
        # The per-operator RECORD and the stack it was measured on. Without these a run states a
        # total and no figure in it isolates an operator, so a spelling flip would mean running
        # again.
        **cast("dict[str, Any]", operator_logs(be)),
        **cast(
            "dict[str, Any]",
            {f"stack_{_k}": _v for _k, _v in operator_stack(be, node_kind).items()},
        ),
        # The low-rank factorisation and its price: eigenvalues (whether they straddle 1), vectors
        # (another run can load them: the staleness read), the products it cost and where it came
        # from
        **cast("dict[str, Any]", _lowrank_bank),
        # The waypoint ladder: `z` and the cost columns at the first crossing of each
        # declared `J`, so a common-`J` comparison never again needs a re-run.
        **waypoint_bank_entries(_waypoints_hit),
        uv_final=np.zeros((0, 2)) if _last_uv[0] is None else _last_uv[0],
        **(cast("dict[str, Any]", {} if _first_uv[0] is None else {"uv_first": _first_uv[0]})),
        **(cast("dict[str, Any]", {} if _last_ds[0] is None else {"ds_final": _last_ds[0]})),
        **(cast("dict[str, Any]", {} if _last_mb[0] is None else {"mb_final": _last_mb[0]})),
        # the cost's terms at every recorded evaluation (with staged sets only)
        **(cast("dict[str, Any]", {} if not _terms_log else {"terms_log": json.dumps(_terms_log)})),
        **cast("dict[str, Any]", _uv_history_bank()),
        # The transient's RECORD: the live steps per forcing interval of every forward this run ran
        # (one row per forward, in order: the cost model's per-model-year term), and the epoch set
        # it was scored against
        steps_per_interval=np.asarray(_closure_log or np.zeros((0, 0)), dtype=int),
        # the epoch operator and its windows, written only when it is not ``instant`` (so the
        # default's banks keep their keys)
        **(
            cast(
                "dict[str, Any]",
                {}
                if not _annual
                else {
                    "epoch_operator": "annual_mean",
                    "epoch_windows": np.asarray(_windows),
                    **({} if _instant_uv[0] is None else {"uv_instant": _instant_uv[0]}),
                },
            )
        ),
        epoch_offsets=np.asarray([] if epochs is None else epochs["offset_years"], dtype=int),
        epoch_start_years=np.asarray(
            [] if epochs is None else epochs["epoch_start_years"], dtype=int
        ),
        epoch_meta=str(_epoch_meta),
        step_capacity=int(step_capacity),
        waypoints_hit=np.asarray(sorted(_waypoints_hit), dtype=float),
        waypoint_spec=str(waypoints),
        waypoint_ladder=np.asarray(_ladder, dtype=float),
        # The derived metrics at each waypoint: `R` makes chi free, `chi_rms = sqrt(2 (J - R))` is
        # the error-normalised misfit against 1 sigma, `Q1/Q5` is the cell-size discriminator, and
        # the field's distance to the previous waypoint (median and p05-p95 width of `z - z_prev` on
        # the friction field, in decades) is the reference-free convergence clause.
        **cast(
            "dict[str, Any]",
            waypoint_metrics(
                area_np=_area_np, prior_np=_prior_np, reg_of=_reg_of, waypoints_hit=_waypoints_hit
            ),
        ),
    )
    _stk = operator_stack(be, node_kind)
    say(
        "  operator stack: "
        + " ".join(f"{_k}={_v}" for _k, _v in _stk.items())
        + f"\n  operator calls: solve {len(getattr(be, 'solve_log', []) or [])} "
        f"adjoint {len(getattr(be, 'adjoint_log', []) or [])} "
        f"tangent {len(getattr(be, 'tangent_log', []) or [])} "
        f"hvp {len(getattr(be, 'hvp_log', []) or [])}"
        + f"\n  waypoints banked: {sorted(_waypoints_hit)}",
        flush=True,
    )
    say(
        f"\n  INVERT DONE  {method}: J {res.cost0:.6e} -> {res.cost:.6e} "
        f"({res.cost0 / max(res.cost, 1e-300):.4g}x) in {res.n_iters} iters; "
        f"cost {res.n_cost} grad {res.n_grad} hvp {res.n_hvp} negcurv {res.n_neg_curvature}; "
        f"{_n_solves} solves, {_newton} NEWTON, {_ksp_newton + _ksp_linear} KSP "
        f"({_ksp_newton} in the Newton solves + {_ksp_linear} in the tangent/transpose "
        f"solves), {wall / 3600:.3f} h",
        flush=True,
    )
    say(descent_table(np.asarray(history, dtype=float)))
    say(f"  banked -> {out}")
    # the ``hybrid`` budget's fallbacks to the cap iterate: the reading of whether an indefinite
    # subspace solve would have anything to act on
    _fallbacks = sum(
        int(r[_INNER_COLUMNS.index("exit")]) == _INNER_EXITS.index("fallback")
        for r in (getattr(res, "inner", None) or [])
    )
    if rank == 0:
        with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
            fh.write(
                f"invert: method={method} J0={res.cost0:.9e} J={res.cost:.9e} "
                f"iters={res.n_iters} cost={res.n_cost} grad={res.n_grad} hvp={res.n_hvp} "
                f"negcurv={res.n_neg_curvature} "
                f"second_order={len(getattr(be, 'hvp_log', None) or [])} "
                f"fallback={_fallbacks} served={int(getattr(res, 'n_hvp_served', 0))} "
                f"refused={_trial_refusals[0]} "
                f"solves={_n_solves} newton={_newton} "
                f"ksp={_ksp_newton + _ksp_linear} ksp_newton={_ksp_newton} "
                f"ksp_linear={_ksp_linear} wall_s={wall:.1f} "
                f"seed={'warm' if warm else 'cold'}\n"
            )
            if bank_state:
                # a run without this line banked no points
                fh.write(
                    f"bank state: points={len(_points)} "
                    f"files={','.join(os.path.basename(p[2]) for p in _points)}\n"
                )
        say(
            f"  peak RSS/rank (VmHWM): max {peak.max():.0f} MB  min {peak.min():.0f} MB  "
            f"sum {peak.sum() / 1024:.1f} GB over {peak.size} ranks"
            if peak.size
            else "  peak RSS/rank: <unmeasured>"
        )
        close_arm_meta(
            out_dir,
            wall_s=f"{wall:.1f}",
            solves=_n_solves,
            newton=_newton,
            ksp=_ksp_newton + _ksp_linear,
            ksp_newton=_ksp_newton,
            ksp_linear=_ksp_linear,
            peak_rss_sum_mb=f"{float(peak.sum()):.1f}" if peak.size else "<unmeasured>",
            peak_rss_ranks=int(peak.size),
            objective=f"{res.cost:.9e}",
            objective0=f"{res.cost0:.9e}",
            method=method,
            seed="warm" if warm else "cold",
        )
    be.close()
    return 0
