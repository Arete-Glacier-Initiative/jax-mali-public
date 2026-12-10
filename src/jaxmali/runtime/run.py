"""The run of an experiment from a case, as one call, on rank 0 of the launch.

The run of an experiment from a case, as one call, on rank 0 of the launch (on every rank in the
replicated shape): the world, the XLA pool, the run's meta, the model built by `Model.from_case`,
the run in its modes through `Model.run` (which owns the time coupling) with their derivative runs,
the writer, the checkpoint and the exit table. The `--invert` branch hands the built model to the
inversion.

Gates read its nested closures by their text, so they keep their text here. Its caller reads argv
and the environment and hands it the inversion's names it reads and `validation/`'s run-config
format: `runtime/` imports no `inversion/`, and the forward tree no `validation/`.
"""

import json
import os
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from jaxmali.model import restart_state
from jaxmali.runtime import size_xla_pool
from jaxmali.runtime.petsc import fo_served, petsc_event_report
from jaxmali.runtime.records import (
    OPERATOR_CONFIGURATION_MARKER,
    close_arm_meta,
    format_configuration_line,
    forward_rows_of,
    jac_store_reading,
    linear_ksp_of,
    open_arm_meta,
    operator_walls,
    peak_rss_table,
    print_solve_log,
    record_fields,
    rows_brief,
    timed_checkpoint,
    write_checkpoint,
)
from jaxmali.runtime.records import repo_git as _repo_git
from jaxmali.solver.factory import (
    active_spelling,
    backend_store_spelling,
    diss_budget_mb,
    operator_configuration,
)

if TYPE_CHECKING:
    from jaxmali.core.state import ModelState
    from jaxmali.inversion.study import ExperimentConfig
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.fo.head import FOBackend


def run_experiment(
    _mpi: None,
    worker_ledger: str,
    *,
    xcfg: "ExperimentConfig",
    src_dir: str,
    fo_elem_block: "str | None",
    fo_kernel_placement: "str | None",
    invert_cold: str,
    artifacts_dir: str,
    state0: "str | None",
    fo_petsc_log: "str | None",
    fo_census: "str | None",
    held_opening_s: Callable[..., Any],
    BackendConfig: type,
    linearization_retention_for: Callable[..., Any],
    linearization_store_for: Callable[..., Any],
    model_options: Callable[..., Any],
    thickness_misfit: Callable[..., Any],
    write_experiment: Callable[..., Any],
    run_inversion: Callable[..., Any],
    fd_direction: Callable[..., Any],
    thickness_target: Callable[..., Any],
    format_run_config: Callable[..., Any],
) -> int:
    """Run the experiment ``xcfg`` on its case, in its modes, and write what it banks.

    Args:
        worker_ledger: The ``--worker-ledger`` spelling, written to the arm's meta.
        xcfg: The experiment, resolved once by the caller from the command line (or its
            ``--experiment`` file) and never mutated: every option the run reads is its field, so
            the run reads no argv.
        src_dir: The source tree beside the script, put first on the import path.
        fo_elem_block: ``JAXMALI_FO_ELEM_BLOCK``, as the caller found it, or None.
        fo_kernel_placement: ``JAXMALI_FO_KERNEL_PLACEMENT``, as the caller found it, or None.
        invert_cold: ``JAXMALI_INVERT_COLD``, as the caller found it.
        artifacts_dir: ``JAXMALI_ARTIFACTS_DIR``, as the caller found it.
        state0: The ``--state0`` path, or None.
        fo_petsc_log: ``JAXMALI_FO_PETSC_LOG``, as the caller found it, or None.
        fo_census: ``JAXMALI_FO_CENSUS``, as the caller found it, or None.
        held_opening_s: The inversion's spelling of the walks' opening.
        BackendConfig: The study's backend choices.
        linearization_retention_for: The study's linearization retention.
        linearization_store_for: The study's linearization store.
        model_options: The study's model options.
        thickness_misfit: The cost.
        write_experiment: The experiment's bank writer.
        run_inversion: The inversion entry the ``--invert`` branch hands the built model to.
        fd_direction: The cost's FD direction.
        thickness_target: The cost's target.
        format_run_config: `validation/`'s run-config line format.

    Returns:
        0 once the run has written what it banks.

    Raises:
        SystemExit: If the experiment's options are refused.
    """
    template = xcfg.case.template
    out_dir = cast("str", xcfg.case.out_dir)
    tag = cast("str", xcfg.case.tag)
    # The stepping mode is not a flag. There is one path: a single traced scan at a fixed
    # per-interval step capacity, with the slots past an interval's close skipped by `lax.cond`
    # (zero solves, bitwise inert), so no flag chooses between a differentiable path and a
    # production path.
    #
    # `--dt-schedule <json>` runs FO on MALI's own realised dt sequence instead of deriving one. The
    # two questions are disjoint: *does our trajectory match MALI's given the same steps* (this
    # flag) and *does our adaptive rule choose MALI's dt at a matched state* (gated against MALI's
    # own `deltat` records, `tests/benchmarks/test_adaptive_dt.py`). One run answering both carries
    # a schedule confound it cannot separate from a fidelity one. The file is
    # ``{"dts_years": [...]}``, the shape a gradient run banks its own in
    # (`<tag>_dt_schedule.json`). Per-year slices are what the loop consumes, so checkpointing and
    # the annual comparison instants are unchanged.
    dt_schedule = xcfg.step.dt_schedule
    # ---- The gradient configuration ---------------------------------------------
    #
    # `--gradient` runs the same `model.run` under `jax.value_and_grad` over
    # `Controls(mu_friction=...)` with an objective from `inversion/`, and banks theta_bar beside
    # the trajectory; `--perturb <eps>` runs the forward at the case's mu scaled by
    # `1 + eps * s(x, y)` for the FD runs that judge it. Neither is a second entry point: the scan,
    # the schedule, the observers and the checkpoint are the ones a forward run uses, so the
    # gradient is of the production trajectory and not of a path gated equal to it.
    grad_on = xcfg.environment.gradient
    perturb = xcfg.environment.perturb
    # ---- `--fd-control mu|stiffness|both`: which control ---------------------------
    #
    # The control the gradient run differentiates and its FD runs perturb. `mu` (the default) moves
    # the friction field; `stiffness` moves the case's `stiffnessFactor` along the same s(x, y)
    # instead; `both` differentiates (mu, stiffnessFactor) in one reverse pass and banks
    # `theta_bar_stiffness` beside `theta_bar` (an FD run perturbs one field, so `both` is the
    # gradient's only). Under `stiffness` / `both` the two fields ride in `Controls` together, the
    # unperturbed one at the case's own values, so a gradient run and its FD runs build one
    # structure.
    fd_control = xcfg.environment.fd_control
    if fd_control not in ("mu", "stiffness", "both"):
        raise SystemExit(f"--fd-control must be mu|stiffness|both, got {fd_control!r}")
    if fd_control == "both" and perturb:
        raise SystemExit("--fd-control both is the gradient's: an FD arm perturbs ONE field")
    # ---- `--dt-fixed-n N`: the fixed-dt optimizer's step on a forward run ----------
    #
    # The inversion's fixed step, ceil(interval / N) whole seconds (`model.fixed_step_s`), on the
    # adaptive scan's `dt_fixed`, so the fixed-dt derivative is measured as the adaptive one is:
    # `--gradient` differentiates the scan at the fixed step and its FD runs run on the gradient
    # run's banked schedule (`--dt-schedule`), which is the fixed step's.
    dt_fixed_n = xcfg.step.dt_fixed_n
    # the run-wide gate: `hold` / `mali` anywhere, `mali:<seconds>` (a source leg's banked opening,
    # which `run_inversion` and the plain forward both hold)
    _open_banked = held_opening_s(xcfg.step.dt_opening)
    if xcfg.step.dt_opening != "hold" and dt_fixed_n is None and xcfg.step.dt_control != "fixed":
        raise SystemExit(
            "--dt-opening is a held step's opening: it needs --dt-fixed-n or --dt-control fixed"
        )
    if (
        xcfg.step.dt_opening != "hold"
        and dt_fixed_n is not None
        and (grad_on or xcfg.environment.tangent)
    ):
        raise SystemExit(
            "--dt-opening on a forward is the plain forward's: --gradient / --tangent hold the "
            "declared step"
        )
    # ---- `--dt-derivative held|through`, `--dt-limit none|flotation_crossing` -----
    #
    # The adaptive step's derivative spelling and its DECLARED limit, the caller's arguments of
    # `Model.run` in `dt_fixed`'s shape (`model.DT_DERIVATIVES` / `DT_LIMITS`; the module comment
    # there). `through` carries the step's dependence on its CFL velocity in the derivatives
    # `--gradient` and an `--invert` run's walks take (`--tangent`'s call steps the default), with
    # the forward bitwise MALI's; `flotation_crossing` ends a step where a dynamic cell's explicit
    # update would cross flotation. Both are off by default and recorded in meta.txt.
    dt_derivative = xcfg.step.dt_derivative
    dt_limit = xcfg.step.dt_limit
    # ---- `--tangent`: forward mode over the production trajectory -----------------
    #
    # The same `model.run` again, under `jax.jvp` and `jax.jvp(jax.grad(.))` along the same FD
    # direction `--perturb` uses. It composes the model with `node_kind="primitive"` (the only thing
    # it changes about the run) and banks the jvp, the HVP and their walls beside the trajectory.
    #
    # It is not a second entry point for the same reason `--gradient` is not: the scan, the
    # schedule, the observers, the checkpoint and the objective are a forward run's.
    tangent_on = xcfg.environment.tangent
    # ---- `--node-kind primitive`: the seam node, on any run -----------------------
    #
    # The two kinds' forward and transpose are the same host calls, so a plain forward on the
    # primitive node, compared against the default node's on the same boot, shows the program
    # behaves identically where production runs it. `--tangent` implies it, because forward mode
    # does not exist on the other node.
    node_kind = cast("str", xcfg.backend.node_kind)
    # ---- `--rev-over-rev`: the comparison run, opt-in ------------------------------
    #
    # `jax.grad(<jax.grad(.), v>)` has to transpose the whole inner reverse pass of a multi-year
    # scan, and that trace/compile is silent long enough for a stall watchdog to kill it, after the
    # jvp and the jvp-of-grad have succeeded, taking the run's npz with them. So `--tangent` alone
    # never reaches it: a comparison that cannot terminate must not cost the measurement the run
    # exists for.
    rev_over_rev = xcfg.environment.rev_over_rev
    if rev_over_rev and not tangent_on:
        raise SystemExit("--rev-over-rev is --tangent's comparison arm; it needs --tangent")
    if tangent_on and node_kind != "primitive":
        raise SystemExit("--tangent needs --node-kind primitive (the default it implies)")
    # ---- The inversion run ---------------------------------------------------------
    #
    # `--invert <method>` runs an optimization over the same `model.run` the forward and
    # `--gradient` runs step: the case decides whether that is a snapshot (`n_intervals = 0`, MALI's
    # record-0 diagnostic) or a transient. It is a mode of this driver rather than a second one
    # because the MPI shape, the XLA pool sizing, the run's meta and the per-rank RSS census are all
    # already here, and a second driver would have to copy them to be comparable.
    invert = xcfg.optimizer.invert
    # ---- The compiled step capacity is A DECLARED run-time option -----------------
    #
    # `model.DEFAULT_STEP_CAPACITY` (8) is the premise-safe default: a dead slot costs no solve and
    # is bitwise inert (`test_the_capacity_padding_is_bitwise_inert`), so the forward never pays for
    # it. The gradient does: reverse mode stacks every slot's checkpointed residuals over the
    # compiled capacity, dead slots included. `--step-capacity N` compiles a tighter capacity from a
    # schedule already banked; the host post-flight below refuses a capacity that failed to close an
    # interval, so a wrong choice is an error, never a wrong answer.
    step_capacity_flag = xcfg.step.step_capacity
    # `--bank-steps` banks every live step's velocity (`step_u_edge`, the edge-normal u the step
    # advected with: `state.u_edge` at the slot's end; and the surface velocity at the cells) beside
    # `step_thickness`, so a step's front maintenance can be re-run outside the scan at 0 solves
    # from the run's own velocity. Off by default: the observe tuple, the npz and every banked
    # digest are unchanged.
    bank_steps = xcfg.environment.bank_steps
    # the mass budget booked from the model's own step: `--bank-layers` also banks each live step's
    # layer velocities (`step_u_layer`, `state.u_layer` at the slot's end: the per-layer transport's
    # velocity, `conservation/mass.py`), so a step's thickness update can be re-run term by term
    # outside the scan at 0 solves. Off by default; the observable's other entries keep their
    # indices from both ends.
    bank_layers = xcfg.environment.bank_layers
    if bank_layers and not bank_steps:
        raise SystemExit(
            "--bank-layers banks beside --bank-steps's per-step velocity: it needs --bank-steps"
        )
    if dt_fixed_n is not None and dt_schedule:
        raise SystemExit(
            "--dt-fixed-n runs the adaptive scan at the inversion's fixed step; a prescribed "
            "--dt-schedule is the FD arms' route to the same schedule, not a second fixed step"
        )
    if (dt_derivative != "held" or dt_limit != "none") and (
        dt_fixed_n is not None or dt_schedule or xcfg.step.dt_control == "fixed"
    ):
        raise SystemExit(
            f"--dt-derivative {dt_derivative} / --dt-limit {dt_limit} are the ADAPTIVE step's: a "
            "fixed or prescribed step has no CFL dependence to carry and no proposal to limit"
        )
    if grad_on and dt_schedule:
        raise SystemExit(
            "--gradient differentiates the ADAPTIVE scan (the production path); it does "
            "not combine with --dt-schedule. Its FD arms (--perturb) DO: they run on the "
            "gradient arm's own banked `<tag>_dt_schedule.json`"
        )
    # The backend: `fo`, the owned FO solver, is the one backend a run drives.
    backend_kind = xcfg.backend.backend
    if backend_kind != "fo":
        raise SystemExit(
            f"--backend must be fo, the one backend a run drives, got {backend_kind!r}"
        )

    sys.path.insert(0, src_dir)
    import jax.numpy as jnp

    from jaxmali.core.config import (
        fo_modes_from_template,
        refuse_config_delta,
        resolution_report,
    )
    from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
    from jaxmali.model import DEFAULT_STEP_CAPACITY, Model
    from jaxmali.parameterizations.extent import bed_topography_from_grid, load_mask_adjacency

    step_capacity = DEFAULT_STEP_CAPACITY if step_capacity_flag is None else int(step_capacity_flag)
    if step_capacity < 1:
        raise SystemExit(f"--step-capacity must be >= 1, got {step_capacity}")

    # The assembly is `Model.from_case`'s: `case -> mesh -> backend -> composed model` produces a
    # `Model`, so it is a `Model` constructor; what is left in this function is the option checks,
    # the stepping call, logging, checkpointing and wall accounting.
    from jaxmali.runtime import configure_compilation_cache
    from jaxmali.solver.mali.output import (
        RunWriter,
    )

    t_wall0 = time.time()
    # ---- The XLA:CPU pool is sized before anything compiles --------------------------
    #
    # The pool is read once and baked in at compile time. This rank runs the prognostic scan, so
    # `size_xla_pool` leaves it at whatever jax builds from the rank's mask (a narrowed pool hangs
    # the scan) and returns the observed width for the record and the cache key.
    #
    # Why here and not in the binding: the launch's binding owns the mask; how wide a thread pool
    # the FO driver wants on that mask is the driver's own declaration, and keeping it here leaves
    # `JAXMALI_XLA_POOL` a pure override, which is what lets a run's `run config:` line stay
    # comparable with every run banked before it.
    _pool = size_xla_pool(runs_the_model=True)
    cache = configure_compilation_cache()
    #: The pre-loop startup, decomposed: each phase boundary below (`_phase`) stamps this dict; the
    #: driver prints the split before the loop and banks it in the npz.
    startup_s: dict = {}
    _t_phase = [time.time()]

    def _phase(name: str) -> None:
        now = time.time()
        startup_s[name] = startup_s.get(name, 0.0) + (now - _t_phase[0])
        _t_phase[0] = now

    # ---- The WORLD: served (the default) or replicated -----------------------------
    #
    # Rank 0 drives with the workers serving, or every rank runs the whole model
    # (`JAXMALI_FO_REPLICATED=1`). In the served shape `launch` sends the workers to
    # `serve_fo_workers` and only rank 0 reaches this body. In the replicated shape the JAX
    # prognostic loop executes redundantly on every rank, correct by construction (deterministic
    # inputs; `FOSolveContext.solve` scatters u* to all). The `rank == 0` guards below protect the
    # replicated shape (every rank writing the same checkpoint files and printing every line) and
    # cost nothing in the served one.
    #
    # The WORLD is the backend's: FO initializes PETSc's MPICH world.
    from jaxmali.runtime.petsc import communicator, ensure_initialized

    ensure_initialized()
    rank = communicator().getRank()
    size = communicator().getSize()
    # Whether every rank's VmHWM file is current at a checkpoint: a served FO world's workers write
    # theirs after every command (`serve_fo`, `serve_fo_workers`), and a single rank writes its own
    # just before reading, so the checkpoint's grace (for ranks that run this body themselves and
    # may land their file late) would only delay rank 0 there
    hwm_current = backend_kind == "fo" and (size == 1 or fo_served())

    def say(*a: object, **k: object) -> None:
        if rank == 0:
            print(*a, **cast("dict[str, Any]", k))

    # ---- The MODEL, built: one call ------------------------------------------------
    #
    # Reading a case and returning a runnable model is a MODEL constructor
    # (`case -> mesh -> backend -> composed model`), which is why it is `Model.from_case` and not a
    # layer. The three ISMIP6 input filenames come from `<case>/streams.landice` rather than being
    # hard-coded, so a case whose SMB file has another name runs.
    _phase("mpi_world")
    # The node kind is the one thing `--node-kind` changes: the two kinds' forward and transpose are
    # the same host calls with the same arguments, so the trajectory this run walks is the
    # trajectory every other run walks.
    #
    # The derivative path's preconditioner is the study's, per backend
    # (`inversion.study.BackendConfig`); unset, the factory resolves it from the case. The
    # derivative linear solves' tolerance, the same way (`--adjoint-rtol`).
    #
    # The per-state linearization store's spelling is the composition's default
    # (`linearization_retention_for`: Gauss–Newton under the trust region with a held linearization)
    # with the flag over it, resolved from the method flags here, where the backend is built, before
    # any method's configuration exists
    from jaxmali.core.config import case_config_from_template

    # the store serves a revisited state, and a snapshot (`run_years` 0, MALI's record-0 diagnostic:
    # one state per control, the θ-keyed slot's own hit) has none: the composition resolves `single`
    # there, read off the case before the backend is built
    _transient = int(case_config_from_template(template).run_years or 0) > 0
    try:
        _lin_ret = linearization_retention_for(
            invert,
            xcfg.backend.linearization_retention,
            globalization=xcfg.optimizer.globalization,
            linearization=xcfg.optimizer.hessian_linearization,
            transient=_transient,
        )
    except ValueError as _e:
        raise SystemExit(f"--linearization-retention: {_e}") from None
    # what the store holds and for which controls is the composition's default too
    # (`linearization_store_for`: `lean` / `current` for the transient Gauss–Newton inversion, the
    # flags over them; any other composition leaves both to the factory, the table)
    try:
        _lin_held, _lin_scope = linearization_store_for(
            invert,
            _lin_ret,
            xcfg.backend.linearization_held,
            xcfg.backend.linearization_scope,
            globalization=xcfg.optimizer.globalization,
            linearization=xcfg.optimizer.hessian_linearization,
            transient=_transient,
        )
    except ValueError as _e:
        raise SystemExit(f"--linearization-held / --linearization-scope: {_e}") from None
    study_backend = BackendConfig(
        derivative_pc=xcfg.backend.derivative_pc,
        adjoint_rtol=None
        if xcfg.backend.adjoint_rtol is None
        else float(xcfg.backend.adjoint_rtol),
        # the derivative θ-kernels' element block (`--derivative-elem-block`)
        derivative_elem_block=None
        if xcfg.backend.derivative_elem_block is None
        else int(xcfg.backend.derivative_elem_block),
        # the FO backend's store spelling (`backend_store_spelling`): another backend builds without
        # it
        linearization_retention=backend_store_spelling(
            _lin_ret, xcfg.backend.linearization_retention, backend_kind
        ),
        # the held set and the scope: the caller's flags over the composition's default; `None` lets
        # the factory resolve them (the override, the case's file, the table default)
        linearization_held=_lin_held,
        linearization_scope=_lin_scope,
        capacity=xcfg.backend.capacity,  # `one_ring` | `mesh`; unset, the case decides
    )
    # the backend's spellings, FCT's fluxes and the forcing's spelling (held on a derivative walk)
    # are the study's (`inversion.study.model_options`)
    model = Model.from_case(
        template,
        backend=backend_kind,
        node_kind=node_kind,
        **model_options(xcfg, study_backend),
    )
    _phase("model_from_case")
    # The restart: a forward from a saved end-of-window state (`<tag>_point_<n>_state.npz`,
    # `ModelState.save`'s layout) at whole year `--state0-years` of the case. The model keeps
    # everything the case composed (the restore's t0 front is the case grid's, built into its
    # processes) and starts from that state for the remaining intervals, on the clock's year
    _t0_years = 0
    _restart_line = None
    if xcfg.chain.state0:
        import dataclasses as _dcs

        from jaxmali.core.state import ModelState as _MS

        if xcfg.chain.state0_years is None:
            raise SystemExit(
                "--state0 restarts a walk or a forward and needs --state0-years (the state's model "
                "time, whole years from the case start)"
            )
        # a plain forward restarts too, on the same model and clock as the inversion's restart; it
        # is the forward alone: no opening (a restart's first step is the held one, as every
        # forecast's), no prescribed schedule, no derivative or FD run
        if not invert and (
            xcfg.step.dt_opening != "hold"
            or dt_schedule
            or grad_on
            or xcfg.environment.tangent
            or perturb
        ):
            raise SystemExit(
                "--state0 on a forward restarts the plain forward alone: no --dt-opening, "
                "--dt-schedule, --gradient, --tangent or --perturb"
            )
        _t0_years = int(xcfg.chain.state0_years)
        if not 0 < _t0_years < model.n_intervals:
            raise SystemExit(f"--state0-years {_t0_years} is outside (0, {model.n_intervals})")
        model = _dcs.replace(
            model,
            state0=restart_state(model.state0, _MS.load(xcfg.chain.state0)),
            n_intervals=model.n_intervals - _t0_years,
        )
        if not invert:
            # the forward's restart line, in the inversion's own spelling (`run_inversion`)
            _rl = (
                f"restart: state0={xcfg.chain.state0} t0_years={_t0_years} "
                f"intervals={model.n_intervals}"
            )
            say(f"  {_rl}", flush=True)
            _restart_line = _rl  # into meta.txt once the run has declared itself (below)
    cfg = cfg_run = model.config  # the case, unmodified. Nothing here may rewrite a field.
    _fwd_dt: dict = {}
    # the adaptive step's spelling and limit ride the same dict as the fixed step, so the forward,
    # `--gradient` and (through `forward_opts`) the inversion's walks take them, and nothing
    # resolves them from state
    if dt_derivative != "held":
        _fwd_dt["dt_derivative"] = dt_derivative
    if dt_limit != "none":
        _fwd_dt["dt_limit"] = dt_limit
    if _fwd_dt:
        say(
            f"  DT SPELLING: derivative {dt_derivative}, limit {dt_limit} (model.DT_DERIVATIVES / "
            "DT_LIMITS)",
            flush=True,
        )
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"dt derivative: {dt_derivative}\ndt limit: {dt_limit}\n")
    if xcfg.step.fct_fluxes != "fused":
        # FCT's fluxes spelling, a declared variant (the forward and the VJP the default's; the JVP
        # AD through the fluxes computed once)
        say(f"  FCT FLUXES: {xcfg.step.fct_fluxes} (transport.FCT_FLUXES)", flush=True)
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"fct fluxes: {xcfg.step.fct_fluxes}\n")
    if dt_fixed_n is not None:
        # the step the model states for a declared n (`model.fixed_step_s`)
        from jaxmali.model import fixed_step_s

        _fwd_dt = {"dt_fixed": jnp.asarray(fixed_step_s(cfg_run, int(dt_fixed_n)))}
        # the fixed step's CFL rule as an inversion walk declares it (`--dt-cfl`), so a forward at a
        # stop's controls steps as the stop's walk did; unset, the model's default
        if xcfg.step.dt_cfl is not None:
            _fwd_dt["dt_cfl"] = xcfg.step.dt_cfl
        say(
            f"  DT FIXED: {int(dt_fixed_n)} steps per interval, {float(_fwd_dt['dt_fixed']):.0f} s",
            flush=True,
        )
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"dt fixed: n={int(dt_fixed_n)} dt_s={float(_fwd_dt['dt_fixed']):.0f}\n")
                if "dt_cfl" in _fwd_dt:
                    fh.write(f"dt cfl: {_fwd_dt['dt_cfl']}\n")
    mesh, h0 = model.mesh, np.asarray(model.state0.H)
    grid_path, n_years = cfg.grid_path, cfg.run_years
    thermal_on = cfg.thermal_solver != "none"
    if bank_layers and not thermal_on:
        raise SystemExit(
            "--bank-layers banks state.u_layer, which only a thermal case's solver fills"
        )
    procs, slv, _params = model.processes, model.solver, model.params
    # What the writer needs and the MODEL does not carry, through the same readers the constructor
    # uses: a `Model` holds what it was composed against, not the case it was built from, so the
    # bed, the mask adjacency and the FO modes are read here rather than ferried on a spec object
    # that exists to be unpacked.
    bed = bed_topography_from_grid(grid_path)
    _adj = load_mask_adjacency(grid_path)
    modes = fo_modes_from_template(template)
    os.makedirs(out_dir, exist_ok=True)
    # The run declares itself before it RUNS: the commit, the box, the command, the launch layer and
    # the page/allocator configuration, into the run directory, as `RUN_CONTRACT` requires.
    if rank == 0:
        _arm_meta = open_arm_meta(
            out_dir,
            template,
            size,
            backend_kind,
            pool=_pool,
            git=_repo_git,
            worker_ledger=worker_ledger,
            diss_budget_mb=diss_budget_mb(),
            format_run_config=format_run_config,
        )
        say(f"  META    {_arm_meta}")
        # the run banks its experiment and its key beside its meta
        say(f"  EXPERIMENT {write_experiment(out_dir, tag, xcfg, git=_repo_git)}")
        if node_kind != "custom_vjp":
            # a non-default seam node is a DECLARED run-time option and the run says so, as the
            # tolerance and pool overrides do
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"seam node kind: {node_kind}\n")
        if _restart_line is not None:
            # a forward's restart, in the inversion's own spelling
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(_restart_line + "\n")
        # Where the FO kernels run. JAX runs a `pure_callback`'s host function under
        # `default_device(<cpu 0>)`, so on a box with an accelerator the scan would run on the
        # device and every FO kernel on the host. The backend enters the device it was built on
        # (`fo_kernel_placement = ambient`); the run records that device, and an explicit selector,
        # as lines (never a `run config:` key, which would make every run banked before it
        # incomparable). Written only off the default path (an accelerator, or the selector set), so
        # every CPU run keeps its meta.
        if fo_elem_block:
            # The element block is A DECLARED run-time parameter: 32 is the host form and the
            # default; a device wants ~1024. Bitwise on the host, not on the device, so a run that
            # overrides it says so and cannot become the host bank.
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"elem block override: {fo_elem_block}\n")
        _kdev = getattr(getattr(slv, "backend", None), "kernel_device", None)
        _kplace = fo_kernel_placement
        if _kplace or getattr(_kdev, "platform", "cpu") != "cpu":
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(f"kernel device: {_kdev}\n")
                if _kplace:
                    fh.write(f"kernel placement override: {_kplace}\n")
        # The resolved operator configuration, on every FO run: after the factory has installed the
        # case's file, so the values are the ones this process resolved, not the table's defaults.
        _op_conf = None
        if backend_kind == "fo":
            _op_conf = operator_configuration(
                node_kind,
                derivative_pc=slv.backend.derivative_pc,
                adjoint_rtol=slv.backend.adjoint_rtol,
                derivative_elem_block=slv.backend.derivative_elem_block,
                linearization_retention=slv.backend.linearization_retention,
                linearization_held=slv.backend.linearization_held,
                linearization_scope=slv.backend.linearization_scope,
                capacity=slv.backend.capacity,
            )
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(format_configuration_line(OPERATOR_CONFIGURATION_MARKER, _op_conf) + "\n")
        # The case's resolution under the registry's three headings: output only, to the run's
        # stdout and never into `meta.txt`, which rows read
        say(resolution_report(modes, _op_conf))
    # The backend comes off the solver, not off a separate construction call: `solver/factory`
    # builds the backend, wraps it in its head and returns the bound process, so there is no
    # half-built object for this file to hold, only the one the model already carries, for `close()`
    # and the solve log.
    be = cast("FOBackend", getattr(slv, "backend", None))
    st = getattr(be, "static", None)
    _seed = model.state0.solver_seed
    # ---- The inversion run branches here, and nowhere later ------------------------
    #
    # Everything above is the run's own setup (the MPI world, the XLA pool, the model, the run's
    # meta) and everything below is the trajectory loop, its writer and its checkpoint. An inversion
    # is a different loop over the same model, so it takes the model and returns; it does not thread
    # a flag through the stepping control.
    if invert:
        return run_inversion(
            model=model,
            solver=slv,
            mesh=mesh,
            cfg=cfg,
            template=template,
            out_dir=out_dir,
            tag=tag,
            rank=rank,
            say=say,
            # the adaptive step's derivative spelling and limit, for every walk
            forward_opts={k: v for k, v in _fwd_dt.items() if k in ("dt_derivative", "dt_limit")},
            method=invert,
            step_capacity=step_capacity,
            node_kind=node_kind,
            t0_years=_t0_years,
            xcfg=xcfg,
            invert_cold=invert_cold,
            artifacts_dir=artifacts_dir,
            state0=state0,
        )
    # The control and the objective, built once: the case's own mu (scaled along the FD direction
    # when perturbed) as the model's `Controls`, and MALI's thickness record at the cost's target
    # year as the objective's target.
    controls = None
    grad_bank: dict = {}
    fd_eps = float(perturb) if perturb else 0.0
    h_target = mu_run = None
    if grad_on or perturb or tangent_on:
        from jaxmali.core.controls import Controls

        if st is None:
            raise SystemExit(
                "--gradient / --perturb / --tangent need the FO backend: its mu field "
                "is the control"
            )
        mu_case = np.asarray(st.mu_file, dtype=np.float64)
        s_dir = fd_direction(mesh)
        sf_run = None
        if fd_control == "mu":
            mu_run = mu_case * (1.0 + fd_eps * s_dir)
            controls = Controls(mu_friction=jnp.asarray(mu_run))
        else:
            if tangent_on:
                raise SystemExit("--tangent moves mu along s; --fd-control is the gradient's")
            mu_run = mu_case
            sf_run = np.asarray(st.stiff_file, dtype=np.float64) * (1.0 + fd_eps * s_dir)
            controls = Controls(
                mu_friction=jnp.asarray(mu_run), stiffness_factor=jnp.asarray(sf_run)
            )
        target_year = int(cast("str", xcfg.cost.target_year))
        h_target, target_src = thickness_target(template, target_year)
        if h_target is None:
            raise SystemExit(
                f"--gradient / --perturb: no MALI thickness record at start year + "
                f"{target_year} under {template}/output — the objective has no target"
            )
        grad_bank.update(
            control_mu=mu_run,
            fd_eps=np.array([fd_eps]),
            fd_direction=s_dir,
            target_thickness=h_target,
            objective_target=target_src,
        )
        _cname = {"mu": "mu_friction", "stiffness": "stiffness_factor"}.get(
            fd_control, "mu_friction+stiffness_factor"
        )
        if fd_control != "mu":
            grad_bank.update(control_stiffness=sf_run, fd_control=np.array([fd_control]))
        _mark = "gradient" if grad_on else ("tangent" if tangent_on else "perturb")
        if rank == 0:
            with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                fh.write(
                    f"{_mark}: control={_cname} eps={fd_eps:g} objective=thickness_misfit "
                    f"target={target_src}\n"
                )
        say(
            f"  {_mark.upper()}: control {_cname} (eps={fd_eps:g} along the cos-cos "
            f"direction); objective thickness_misfit vs {target_src}",
            flush=True,
        )

    config_delta: dict = {}
    if dt_schedule:
        # A prescribed schedule is a config delta, banked as one: the run is no
        # longer exercising `config_adaptive_timestep`'s own rule, and a
        # trajectory comparison that does not say so is comparing two things.
        config_delta["dt_source"] = ("config_adaptive_timestep", f"prescribed:{dt_schedule}")

    case_name = os.path.basename(template.rstrip("/"))
    say(
        f"TRANSIENT  backend={backend_kind}  np={size}  case={case_name}  "
        f"cache={cache}  seed={'backend-resident' if _seed is None else 'caller-threaded'}",
        flush=True,
    )
    say("  MODES " + "  ".join(f"{k}={v}" for k, v in sorted(modes.items())), flush=True)
    if st is not None:
        say(
            f"  RESOLVED glp_mode={st.params['glp_mode']} dyn_extent_width={st.dyn_extent_width} "
            f"softmin={st.marine_ext_softmin} lateral={st.lateral_smoothing} "
            f"margin={st.margin_smoothing}",
            flush=True,
        )
        say(
            f"  DECK basal_power={st.params['basal_power']} u_norm_reg={st.params['u_norm_reg']} "
            f"n_eff_type={st.params['n_eff_type']} n_eff_const={st.params['n_eff_const']} "
            f"flow_rate={st.params['flow_rate_type']} cub_deg={st.params['cub_vert_deg']}",
            flush=True,
        )
    say(f"  PROCESSES {[p.__qualname__.split('.')[0] for p in procs]}", flush=True)
    say(f"  CONFIG DELTA vs hist_08's namelist: {config_delta}", flush=True)
    say(
        f"  MESH cells {mesh.n_cells} edges {mesh.n_edges}  |H0| max {h0.max():.1f} m  "
        f"years {n_years}  stepping "
        + (
            f"PRESCRIBED from {os.path.basename(str(dt_schedule))}"
            if dt_schedule
            else (
                f"ONE SCAN over {model.n_intervals} forcing intervals, step capacity "
                f"{step_capacity} (padding is lax.cond-skipped: 0 solves"
                + (
                    ")"
                    if step_capacity == DEFAULT_STEP_CAPACITY
                    else f"; --step-capacity, the default is {DEFAULT_STEP_CAPACITY})"
                )
            )
        ),
        flush=True,
    )

    # ---- The delta refuses ---------------------------------------------------------
    #
    # A printed delta that nothing reads is no check: a run that is not the namelist's model would
    # run anyway. There are two links, case -> config and config -> model, and this check is the
    # first: nothing rewrote what the case declared.
    #
    # **A contract that validates its input cannot defend against something that rewrites its
    # input.** A composition handed a `cfg_run` that says `thermal_solver='none'` correctly composes
    # nothing and correctly passes, so this refuses the class, for every field, including ones
    # nobody has added yet.
    #
    # `--because "<reason>"` is the only escape and the reason is banked (`config_delta_census.json`
    # under the artifacts directory): a reason nobody can read is not a reason.
    _because = xcfg.environment.because
    _art = artifacts_dir
    try:
        refuse_config_delta(config_delta, _because, census_dir=_art)
    except ValueError as _e:
        raise SystemExit(str(_e)) from _e
    if config_delta:
        say(f"  CONFIG DELTA DECLARED: --because {_because!r} -> {_art}", flush=True)
    elif _because:
        say("  NOTE: --because given with an EMPTY config delta — nothing to declare", flush=True)

    state = model.state0
    _phase("case_reads_and_delta")
    _t_start = time.time()
    # the solver is first by compose(); a restart's startup solve is at its year
    state = procs[0](mesh, cfg_run, state, None, 0.0, float(_t0_years))
    _phase("startup_solve")
    say(
        f"  STARTUP SOLVE (MALI's record-0 diagnostic): {time.time() - _t_start:.1f}s  "
        f"|u_edge|max {float(jnp.max(jnp.abs(state.u_edge))):.4f} m/yr",
        flush=True,
    )
    # ---- RECORD 0 is the post-`li_calve_ice` state, as MALI'S is -------------------
    #
    # MALI's cold init runs `li_calve_ice` with dt forced to 0 (`mpas_li_core.F:820-843`) before it
    # writes record 0, so its record-0 thickness differs from `landice_grid.nc`. Banking `h0` would
    # write the pre-removal state: the trajectory right and the record a step behind the convention
    # it claims to follow.
    #
    # `forward` applies True-flagged processes on cold starts, so this is the same call it makes,
    # applied here only to produce the record, and the state handed to `forward` is untouched. Where
    # `forward` applies them is MALI's own order (`model.cold_start_split`): after the startup
    # velocity solve (`mpas_li_core.F:819` solves on the state as read, :838 calves at dt = 0), so
    # the first step advects the post-removal thickness with the pre-removal velocity, which is also
    # `u_edge_start`.
    h_rec0 = np.asarray(h0)
    # a restart is no cold start (`model.cold_start_split`: a resumed run applies none)
    if procs and not _t0_years:
        _init_state = state
        for _p in procs:
            if getattr(_p, "applies_at_init", False):
                _init_state = _p(mesh, cfg_run, _init_state, None, 0.0, 0.0)
        h_rec0 = np.asarray(_init_state.H)
        _n0 = int(((np.asarray(h0) > 0.0) & (h_rec0 == 0.0)).sum())
        say(f"  INIT-TIME REMOVAL (MALI's li_calve_ice at dt=0): {_n0} cells zeroed", flush=True)
    # record 0 at the run's own start, the case start plus a restart's year (one frame: every
    # record's time is physical, the model's `t_ends` measured from the case start)
    Hs, times, dts_all, walls, fallbacks = cast(
        "tuple[list, list, list, list, list]", ([h_rec0.copy()], [float(_t0_years)], [], [], [])
    )
    #: The MODEL step, split. `walls[i]` closes at the callback's entry and `_tick[0]` is reset
    #: there, so the callback's own host work (the `rec`/`observed` array copies, the per-step
    #: series, the logging, the checkpoint) is charged to `walls[i+1]`. That leaves the per-interval
    #: model step unsplit between three things: the prognostic scan, the device->host sync at the
    #: callback boundary, and the host transfer inside it. This series is that third part, measured
    #: from the same `_tick[0]` reset to the end of the callback, so `sum(walls) - sum(cb_walls)` is
    #: scan + sync. Additive by construction: nothing here changes what `wall_s` means, so every
    #: banked run keeps its loop wall.
    cb_walls: list[float] = []
    # The temperature, banked per RECORD when the thermal solver is stepped, so a thermal run is
    # checked against MALI's own 3-D `temperature` restarts law to law, rather than inferred from
    # the thickness. (n_records, n_layers, n_cells), float64.
    Ts: list = [np.asarray(state.T).copy()] if thermal_on else []
    basal_Ts: list = [np.asarray(state.basal_T).copy()] if thermal_on else []
    # The basal water film, per RECORD and per step: the field whose exhaustion decides MALI's
    # 0.01 K back-off. A cell that exhausted its film under supply-limited freeze-on in the step
    # producing a record lands on the pinned or the backed-off branch by the last bit of the film
    # (MALI's own arithmetic, `conservation/energy.py`'s basal branch), and MALI's own two runs of a
    # case differ there too.
    basal_ws: list = [np.asarray(state.basal_water).copy()] if thermal_on else []
    # Per-step thickness, via the scan's own observable. The annual checkpoints are the comparable
    # instants on an adaptive schedule (both sides close the forcing interval), but on a prescribed
    # schedule every step is comparable, and MALI writes its flux stream at every timestep, so the
    # finer comparison is available on the reference side. `observe` returns the volume and H:
    # volume is `forward`'s default and the conservation check, H is what a trajectory comparison
    # needs.
    step_H: list = []
    step_t: list = []
    step_u: list = []  # per-step `u_edge` under `--bank-steps`
    step_uv: list = []  # per-step surface velocity at the cells, `--bank-steps`
    step_ul: list = []  # per-step layer velocities, `--bank-layers`
    # and, on a thermal run, the step's 3-D temperature: the whole prognostic state per step, so a
    # step's solve (a stall's state, MALI's solve on it) is rebuilt from the bank alone
    step_T: list = []
    # the per-step CFL record the model emits: each live step's raw advective bound [yr] and the
    # entry that set it
    step_cfl_bound: list = []
    step_cfl_edge: list = []
    # The per-step thermal state: the basal temperature, the basal water and the grounded basal mass
    # balance at every step's end, so an FD pair can be censused for the basal state machine's
    # switches (the PMP clamp, the film exhaustion, the 0.01 K back-off) at the step rather than the
    # yearly record.
    step_Tb: list = []
    step_w: list = []
    step_bmb: list = []
    u_edge0 = None
    _logged = 0
    npz_path = os.path.join(out_dir, f"{tag}_hist_trajectory.npz")
    # Time: the model carries it in whole seconds, MALI's own dt quantum (`Model.run`,
    # `_forward_adaptive`): summed years let `a/c + b/c != (a+b)/c` move an annual instant off the
    # boundary, and every comparison in this file keys on that instant. The schedule here is sliced
    # in years, a year closing where the running sum is within 1e-9 of a whole number.
    #
    # The prescribed schedule, sliced by forcing interval. MALI closes every 365 d boundary exactly,
    # so the slice boundaries are the annual instants and every `year` of the loop below is the same
    # interval on both sides.
    sched: list | None = None
    if dt_schedule:
        with open(dt_schedule) as fh:
            _sc = json.load(fh)
        _yrs = [float(x) for x in _sc["dts_years"]]
        _cum, sched, _cur = 0.0, [], []
        for _d in _yrs:
            _cur.append(_d)
            _cum += _d
            if abs(_cum - round(_cum)) < 1.0e-9:
                sched.append(_cur)
                _cur = []
        if _cur:
            raise SystemExit(
                f"{dt_schedule}: the last {len(_cur)} step(s) do not close a year "
                "boundary — a truncated schedule would shift every annual record"
            )
        if len(sched) < n_years:
            raise SystemExit(
                f"{dt_schedule} carries {len(sched)} closed years, --years asks for {n_years}"
            )
        say(
            f"  DT SCHEDULE PRESCRIBED from {dt_schedule}: {len(_yrs)} steps, "
            f"{len(sched)} closed years, steps/year {[len(y) for y in sched[:n_years]]}",
            flush=True,
        )

    # The end-of-run peaks, read once in the `finally` below and banked from here. The read is
    # collective-free (a file per rank, rank 0 reads), which is what makes a `finally` safe: a
    # collective there deadlocks the moment one rank takes a different path out, and the run would
    # hang instead of failing.
    peak_rss_holder: list = [np.zeros(0)]
    #: per-interval peak RSS series, the instrument that tells a bounded footprint from a growing
    #: one. A step up at a new shape family followed by a plateau confirms a finite shape set and
    #: bounds the footprint, so longer runs are safe; a series that keeps climbing means no measured
    #: peak is a ceiling, and every longer-run or higher-rank feasibility claim is unbounded.
    rss_series: list = []
    rss_interval_kb: list = []
    #: domain-summed `thermal_bmb` per interval — see the npz keys below
    tbmb_series: list = []
    #: and the per-cell field at each of those instants (the applicability set)
    tbmb_fields: list = []

    #: **The I/O timer bucket.** `checkpoint()` is called after `wall` closes and before `cum`
    #: prints, so it falls in the gap between two timers and no other timer sees it. A bucket that
    #: cannot see a write placed in that gap is not an instrument, so this one wraps the call
    #: itself.
    io_s = [0.0]
    #: The same bucket, split: the npz half and the `.nc` half, banked as two cumulative series
    #: beside the total.
    io_npz_s = [0.0]
    io_nc_s = [0.0]
    #: The latest RECORD's fields, filled by `_monitor` at each forcing-interval close: with one
    #: traced scan there is no intermediate state on the host, and the record is what a checkpoint
    #: writes.
    _last: dict = {}
    #: its cumulative value at each record, banked in the npz
    io_series: list = []
    io_npz_series: list = []
    io_nc_series: list = []

    # ---- The npz is banked linearly ------------------------------------------------
    #
    # The bank writes the new rows of each growing array per interval and the whole file once at the
    # end; a crash leaves `<npz>.parts/`, which `TrajectoryBank.assemble` turns back into the same
    # dict. Gated bitwise both ways and linear in bytes by `test_output_writer_cost.py`'s
    # `test_the_npz_checkpoint_is_LINEAR_in_run_length_and_the_crash_path_is_BITWISE`.
    from jaxmali.runtime.records import TrajectoryBank

    bank = TrajectoryBank(npz_path)

    def checkpoint(final: bool = False) -> None:
        return timed_checkpoint(final, checkpoint_impl=_checkpoint_impl, io_s=io_s)

    def _trajectory_arrays() -> tuple[dict, dict]:
        """The arrays the npz carries, split by whether they gain rows.

        (growing, index): every array the npz carries, split by whether its
        leading axis is a record/step axis that gains rows over the run.

        Returns:
            The arrays that gain rows over the run, and the others.
        """
        _sl = getattr(slv.backend, "solve_log", [])
        # The lists themselves, not `np.asarray(list)`: the bank stacks only the rows it has not
        # banked, so the per-interval checkpoint costs O(new records) of memory as well as of bytes.
        # `finalize` stacks each list whole, once, at the end of the run. An empty list keeps the
        # empty placeholder shape every reader expects.
        growing = {
            "thickness": Hs,
            "step_thickness": step_H if step_H else np.zeros((0, 0)),
            "step_u_edge": step_u if step_u else np.zeros((0, 0)),
            "step_surface_velocity": step_uv if step_uv else np.zeros((0, 0, 2)),
            "step_u_layer": step_ul if step_ul else np.zeros((0, 0, 0)),
            "step_temperature": step_T if step_T else np.zeros((0, 0)),
            "step_basal_temperature": step_Tb if step_Tb else np.zeros((0, 0)),
            "step_basal_water": step_w if step_w else np.zeros((0, 0)),
            "step_thermal_bmb": step_bmb if step_bmb else np.zeros((0, 0)),
            "temperature": Ts if Ts else np.zeros(0),
            "basal_temperature": basal_Ts if basal_Ts else np.zeros(0),
            "basal_water": basal_ws if basal_ws else np.zeros(0),
            "thermal_bmb_series": tbmb_fields if tbmb_fields else np.zeros((0, 0)),
        }
        index = {
            "peak_rss_mb_per_rank": peak_rss_holder[0],
            "peak_rss_mb_series": np.asarray(rss_series, dtype=float),
            # rank 0's VmRSS (kB) per interval at [after step, after npz, after nc]
            "rss_interval_kb": np.asarray(rss_interval_kb, dtype=np.int64).reshape(-1, 3),
            "thermal_bmb_sum_series": np.asarray(tbmb_series, dtype=float),
            "thermal_bmb_final": (
                np.asarray(_last["thermal_bmb"])
                if _last.get("thermal_bmb") is not None
                else np.zeros(0)
            ),
            "t_years": np.asarray(times),
            "dts_years": np.asarray(dts_all),
            "wall_s": np.asarray(walls),
            # the monitor callback's own host work per interval: the part of `wall_s[i+1]` that is
            # not interval i+1's scan
            "cb_wall_s": np.asarray(cb_walls, dtype=float),
            "io_s_series": np.asarray(io_series, dtype=float),
            "io_npz_s_series": np.asarray(io_npz_series, dtype=float),
            "io_nc_s_series": np.asarray(io_nc_series, dtype=float),
            "startup_s": json.dumps(startup_s),
            "cold_fallbacks": np.asarray(fallbacks),
            "step_t_days": np.asarray(step_t),
            # the per-step limiting entry and its raw bound, from the model's record
            "step_cfl_edge": np.asarray(step_cfl_edge, dtype=np.int64),
            "step_cfl_bound_years": np.asarray(step_cfl_bound, dtype=np.float64),
            "u_edge_start": np.asarray(u_edge0) if u_edge0 is not None else np.zeros(0),
            "solve_newton": np.asarray([r["newton"] for r in _sl]),
            "solve_f0": np.asarray([r["f_norm_start"] for r in _sl]),
            "solve_wall": np.asarray([r["wall_s"] for r in _sl]),
            "solve_ksp": np.asarray([r["ksp"] for r in _sl]),
            "solve_ledger": json.dumps(
                [
                    {
                        k: r.get(k)
                        for k in (
                            "newton",
                            "ksp",
                            "driver_s",
                            "phase_s",
                            "grid_phase_s",
                            "seed_diag",
                            "timings",
                            "ctx_peaks",
                            # the structure ledger: what moved between consecutive grids and what
                            # the backend did about it
                            "operator_moves",
                            "lateral_rebinds",
                            "lateral_shapes",
                            "structure_moved",
                            # keys no FO solve row carries (`r.get` banks them as None)
                            "regen_s",
                            "total_s",
                            "regenerated",
                            "rss_kb",
                            "phase_rss_kb",
                            "phase_hwm_inc_mb",
                            # The order-independent one: per leaf phase, [resident_at_entry_mb,
                            # own_peak_mb]. Banked beside the increments, which stay for continuity
                            # with every run already on disk.
                            "phase_peak_mb",
                            "solve_rss_kb",
                            "solve_hwm_inc_mb",
                            # the FO solve's RSS attribution per phase
                            "rss",
                        )
                    }
                    for r in _sl
                ]
            ),
            "seed_norms": json.dumps(
                [[float(a), float(b)] for a, b in getattr(slv.backend, "seed_norms", [])]
            ),
            "bed": bed,
            "config_delta": json.dumps(config_delta),
            "modes": json.dumps(modes),
            "n_years": n_years,
            # the compiled step capacity the scan ran at: the default or `--step-capacity`; the FD
            # runs' prescribed path has no capacity
            "step_capacity": np.array([step_capacity], dtype=np.int64),
            # the gradient run's control, objective, theta_bar and the backward's per-step ledger; a
            # perturbed run's control and objective
            **grad_bank,
            # The V-cycle attribution on the trajectory BANK too: `operator_logs` banks it for the
            # inversion paths only, so a `--tangent` or forward run under `JAXMALI_FO_PETSC_LOG=1`
            # would begin the log and drop its report. The condition is the one the log was begun
            # under, so a non-FO backend never initialises PETSc here.
            **(
                {"petsc_events": json.dumps(petsc_event_report())}
                if xcfg.backend.backend == "fo" and fo_petsc_log == "1"
                else {}
            ),
        }
        return growing, index

    def _checkpoint_impl(final: bool) -> None:
        return write_checkpoint(
            final,
            last=_last,
            trajectory_arrays=_trajectory_arrays,
            bank=bank,
            hwm_current=hwm_current,
            io_nc_s=io_nc_s,
            io_nc_series=io_nc_series,
            io_npz_s=io_npz_s,
            io_npz_series=io_npz_series,
            io_s=io_s,
            io_series=io_series,
            out_dir=out_dir,
            rank=rank,
            rss_interval_kb=rss_interval_kb,
            rss_series=rss_series,
            tbmb_fields=tbmb_fields,
            tbmb_series=tbmb_series,
        )

    u_edge0 = np.asarray(state.u_edge)
    _phase("record0_and_writer_setup")
    # The SNES half of the startup SOLVE, split out so the driver-side remainder
    # of that phase (first grid, first context, first trace) is its own number.
    _sl0 = getattr(getattr(slv, "backend", None), "solve_log", [])
    if _sl0:
        startup_s["startup_solve_snes"] = float(_sl0[0].get("wall_s", 0.0))
        startup_s["startup_solve_driver"] = float(_sl0[0].get("driver_s", 0.0))
    startup_s["total"] = time.time() - t_wall0
    say(
        "  STARTUP "
        + "  ".join(f"{k} {v:.1f}s" for k, v in startup_s.items())
        + f"  (load {os.getloadavg()[0]:.2f})",
        flush=True,
    )

    # ---- What the run observes, and at which instants -------------------------------
    #
    # Per step: `_obs` (the volume, the conservation check, and H; on a thermal run the basal
    # state). Per forcing interval: the fields a record is written from. The instants are the
    # MODEL's (`config_adaptive_timestep_force_interval` is MALI's own record alarm), which is why
    # `observe_interval` exists rather than this file slicing a per-step stack it would first have
    # to make big enough to hold every slot's velocity.
    _bmb_on = state.thermal_bmb is not None

    def _obs(m: "Mesh", st_: "ModelState") -> tuple:
        """The per-step observable.

        The per-step observable: the volume (conservation) and H; on a thermal run the basal
        temperature and the basal water, and the grounded basal mass balance where the state carries
        it: the fields whose switches decide whether an FD pair sits inside one branch. Under
        `--bank-steps` the velocities follow.

        Args:
            m: The mesh.
            st_: The state.

        Returns:
            The per-step observable.
        """
        out: tuple = (jnp.sum(st_.H * m.area_cell), st_.H)
        if thermal_on:
            out = out + (st_.basal_T, st_.basal_water)
        if _bmb_on:
            out = out + (st_.thermal_bmb,)
        if bank_steps:
            if bank_layers:
                # the step's layer velocities, before the surface velocity, so every
                # entry indexed from either end keeps its index
                out = out + (st_.u_layer,)
            # the step's surface velocity at the cells — what a velocity set reads
            # (`solver.surface_velocity`, the cost's own observable) — before the temperature
            # and the edge velocity, which keep their trailing positions
            out = out + (slv.surface_velocity(st_),)
            # the step's temperature, before the velocity, which stays last
            if thermal_on:
                out = out + (st_.T,)
            # last, so every positional reader above keeps its index
            out = out + (st_.u_edge,)
        return out

    def _rec_fields(m: "Mesh", st_: "ModelState") -> dict:
        return record_fields(m, st_, thermal_on=thermal_on)

    _logged = 0

    def _print_solve_log() -> None:
        nonlocal _logged
        _logged = print_solve_log(
            getattr(getattr(slv, "backend", None), "solve_log", []), _logged, rank
        )

    _tick = [time.time()]
    #: **The time outside the solves, reported.** The year line's `io` is the checkpoint's bucket
    #: and nothing else, so the writer's ordered callback (`RunWriter.host_step`, inside the scan)
    #: would spend its time with nothing in the log saying so. Each year line splits its `wall` into
    #: the solves' walls (`solve_log`'s `wall_s` since the last line) and the rest, the writer's
    #: host step named inside it; the run's end prints the same split with the writer's close beside
    #: it. `_writer` holds the run's `RunWriter` once it exists; `_outside` the running sums
    #: [solve_log index, writer host seconds, solves' seconds, wall seconds]. The index starts past
    #: the ledger's entries so far: the startup solve is booked in startup, before `_tick` opens the
    #: first interval (counted there, the first line's `outside` would be negative).
    _writer: list = [None]
    _outside: list = [len(getattr(getattr(slv, "backend", None), "solve_log", [])), 0.0, 0.0, 0.0]

    def _monitor(
        t_ends_yr: "np.ndarray",
        dts_yr: "np.ndarray",
        live: "np.ndarray",
        observed: tuple,
        rec: dict,
        cfl_bound_yr: "np.ndarray | None" = None,
        cfl_edge: "np.ndarray | None" = None,
    ) -> None:
        """The DRIVER'S per-forcing-interval hook.

        Logging, checkpointing and wall accounting on the host, while the model owns the loop. The
        two trailing arguments are the model's per-step CFL record: the step's raw advective bound
        and the entry that set it.

        On the adaptive path it is a `jax.debug.callback` fired at the interval's closing instant
        (`model._forward_adaptive`); on a prescribed schedule `Model.run` calls it on the host after
        each interval. **AD is transparent to it** (`jax.grad` runs straight through an ordered
        debug callback inside a scan), so attaching a monitor does not make the production path a
        different path from the one an inversion takes, which is why this run is one scan.

        Args:
            t_ends_yr: Each slot's end [yr].
            dts_yr: Each slot's step [yr].
            live: Whether each slot ran.
            observed: The slots' observables.
            rec: The interval's closing record.
            cfl_bound_yr: Each step's raw advective bound [yr], or None.
            cfl_edge: The entry that set each step's bound, or None.
        """
        m = np.asarray(live).astype(bool)
        if not m.any():
            # a walk the model stopped (its fixed-dt CFL abort, `model.cfl_violations`) closes its
            # later intervals with no live step: nothing to record, and the model's post-flight
            # raises the refusal. Read here it would be an IndexError, which XLA re-raises as a
            # CpuCallback error in its place
            return
        d = [float(x) for x in np.asarray(dts_yr)[m]]
        ends = [float(x) for x in np.asarray(t_ends_yr)[m]]
        t_years = ends[-1]
        year = len(times)  # `times` opens with record 0, so this is the 1-based year
        wall = time.time() - _tick[0]
        _tick[0] = time.time()

        _last.clear()
        _last.update({k: np.asarray(v) for k, v in rec.items()})
        Hs.append(np.asarray(rec["H"]).copy())
        if thermal_on:
            Ts.append(np.asarray(rec["T"]).copy())
            basal_Ts.append(np.asarray(rec["basal_T"]).copy())
            basal_ws.append(np.asarray(rec["basal_water"]).copy())
        # The per-step series, from the model's own axis. `t_ends` is the scan's clock read off the
        # carry, not a sum this file computes.
        for _k, (_d, _e) in enumerate(zip(d, ends)):
            step_t.append(_e * 365.0)
            _row = np.nonzero(m)[0][_k]
            step_H.append(np.asarray(observed[1])[_row].copy())
            if cfl_bound_yr is not None:
                step_cfl_bound.append(float(np.asarray(cfl_bound_yr)[_row]))
                step_cfl_edge.append(int(np.asarray(cfl_edge)[_row]))
            if bank_steps:
                step_u.append(np.asarray(observed[-1])[_row].copy())
                if thermal_on:
                    step_T.append(np.asarray(observed[-2])[_row].copy())
                step_uv.append(np.asarray(observed[-3 if thermal_on else -2])[_row].copy())
                if bank_layers:
                    step_ul.append(np.asarray(observed[-4 if thermal_on else -3])[_row].copy())
            if thermal_on:
                step_Tb.append(np.asarray(observed[2])[_row].copy())
                step_w.append(np.asarray(observed[3])[_row].copy())
            if _bmb_on:
                step_bmb.append(np.asarray(observed[2 + 2 * int(thermal_on)])[_row].copy())
        times.append(t_years)
        dts_all.extend(d)
        walls.append(wall)
        # The warm claim, net of fallbacks: a run that quietly falls back on half its steps has lost
        # the warm-start benefit it is priced with, so the counter is reported per interval.
        fallbacks.append(int(getattr(getattr(slv, "backend", None), "cold_fallbacks", 0)))
        _slog = getattr(getattr(slv, "backend", None), "solve_log", [])
        _sw = float(sum(_r.get("wall_s", 0.0) for _r in _slog[_outside[0] :]))
        _wr = _writer[0]
        _wh = float(_wr.timing["host_step_s"]) if _wr is not None and _wr.writes else 0.0
        _dw = _wh - _outside[1]
        _outside[:] = [len(_slog), _wh, _outside[2] + _sw, _outside[3] + wall]
        _print_solve_log()
        checkpoint()  # before anything can fail on the next interval
        say(
            f"  [year {year}/{n_years}] t={t_years:7.3f} yr  "
            f"spi={len(d)} dt={['%.1f' % (x * 365) for x in d]} d"
            f"  |H|max {float(np.abs(np.asarray(rec['H'])).max()):8.1f} m  vol "
            f"{float(np.sum(np.asarray(rec['H']) * np.asarray(mesh.area_cell))):.6e} m3"
            f"  wall {wall:.1f}s  io {io_s[0]:.1f}s (npz {io_npz_s[0]:.1f} nc {io_nc_s[0]:.1f})"
            f"  cum {time.time() - t_wall0:.0f}s"
            f"  cold_fallbacks {fallbacks[-1]}"
            f"  solves {_sw:.1f}s outside {wall - _sw:.1f}s (writer {_dw:.1f}s)",
            flush=True,
        )
        # Last line of the callback, so the term is the whole of its host work.
        cb_walls.append(time.time() - _tick[0])

    try:
        if sched is not None:
            # Prescribed: the fidelity comparison, the same model on MALI's own realised dt
            # sequence. **Not the production path, and not a second implementation of it**: the
            # schedule is an input here, so no dt decision is made in this file, and the run is a
            # DECLARED config delta that `refuse_config_delta` above has already refused unless
            # `--because` was given. `Model.run` steps it one forcing interval per call, the records
            # being the interval ends, and calls the monitor after each.
            #
            # The per-step series come from `_monitor` alone: a second appender here would bank
            # every step twice. The monitor fires on this path exactly as on the adaptive one.
            traj = model.run(
                observe=_obs,
                observe_interval=_rec_fields,
                monitor=_monitor,
                dts=sched[:n_years],
                state0=state,
                # The FD RUNS run here: the case's mu scaled along the direction, on the gradient
                # run's realised schedule held, so the difference quotient answers for the model the
                # adjoint differentiated; `controls` is None on a plain prescribed fidelity run.
                controls=controls,
                # MALI's fixed-dt CFL abort on the held schedule: a prescribed step above its own
                # raw advective bound (`fe_rk.F:988-994`) is a step MALI would not have taken, and
                # this run, the one place a schedule is an input, is REFUSED on it by the MODEL (the
                # time coupling's own rule, `model.cfl_gate`); MALI's own realised schedule never
                # trips it
                dt_cfl="abort",
            )
            if controls is not None:
                grad_bank["objective"] = np.array(
                    [
                        float(
                            thickness_misfit(
                                traj.state.H, jnp.asarray(h_target), cell_area=mesh.area_cell
                            )
                        )
                    ]
                )
                say(f"  OBJECTIVE  J={float(grad_bank['objective'][0]):.9e}", flush=True)
        else:
            # ---- One scan over the whole trajectory -----------------------
            # The stepping control, the schedule and the record instants are the
            # model's; this file supplies what to observe and a monitor. The
            # per-interval step count is data-dependent and the trip count is
            # not, which is reconciled by a compiled capacity whose padding
            # `lax.cond` skips — zero solves, bitwise inert.
            if tangent_on:
                # Forward mode over the production trajectory. This run BANKS a baseline rather than
                # checking one.
                #
                # The `<g, v>` identity is the correctness anchor, and it is EXACT for a scalar
                # objective: the jvp and the gradient come out of the same program pair, so they
                # must agree to the transpose solves' tolerance, not to an FD class. The tangent is
                # the adjoint's mirror over the same retained tables, so its per-moved-state cost
                # should land near the adjoint's own, and far off that means something is being
                # rebuilt.
                import jax

                def _objective_t(mu: "jax.Array") -> "jax.Array":
                    tr = model.run(
                        observe=_obs,
                        observe_interval=_rec_fields,
                        monitor=_monitor,
                        state0=state,
                        controls=Controls(mu_friction=mu),
                        step_capacity=step_capacity,
                    )
                    return thickness_misfit(
                        tr.state.H, jnp.asarray(h_target), cell_area=mesh.area_cell
                    )

                _mu_j = jnp.asarray(mu_run)
                # the direction is `--perturb`'s own, scaled to the control: one direction for the
                # jvp, the HVP and any FD run that follows
                _v_j = jnp.asarray(np.asarray(mu_run) * fd_direction(mesh))
                _t_jv = time.time()
                j_val, dj = jax.jvp(_objective_t, (_mu_j,), (_v_j,))
                jax.block_until_ready((j_val, dj))
                _jvp_wall = time.time() - _t_jv
                _tlog = list(getattr(be, "solve_log", []) or [])
                _n_tan = int(getattr(be, "n_tangents", 0))
                say(
                    f"  TANGENT DONE  J={float(j_val):.9e}  dJ={float(dj):.9e}  "
                    f"jvp {_jvp_wall:.1f}s  tangents {_n_tan}  solves {len(_tlog)}",
                    flush=True,
                )
                _s_comp = len(getattr(be, "solve_log", []) or [])
                _t_hv = time.time()
                (g_val, hv_val) = jax.jvp(jax.grad(_objective_t), (_mu_j,), (_v_j,))
                jax.block_until_ready((g_val, hv_val))
                _hvp_wall = time.time() - _t_hv
                _comp_rows = forward_rows_of(be, _s_comp)
                g_val = np.asarray(g_val)
                hv_val = np.asarray(hv_val)
                _alog = list(getattr(be, "adjoint_log", []) or [])
                _gv = float(np.dot(g_val, np.asarray(_v_j)))
                _rel = abs(float(dj) - _gv) / max(abs(_gv), 1e-300)
                grad_bank.update(
                    objective=np.array([float(j_val)]),
                    jvp=np.array([float(dj)]),
                    theta_bar=g_val,
                    hvp=hv_val,
                    adjoint_gv=np.array([_gv]),
                    jvp_vs_adjoint_rel=np.array([_rel]),
                    # The run's walls: the whole composed call over the trajectory, forward
                    # included, named as a run's: the per-operator sums are `tangent_wall_s` /
                    # `hvp_wall_s` (`operator_walls`), as `adjoint_wall_s` is the sum of
                    # `adjoint_log`'s per-call walls.
                    jvp_arm_wall_s=np.array([_jvp_wall]),
                    jvp_grad_arm_wall_s=np.array([_hvp_wall]),
                    tangent_direction=np.asarray(_v_j),
                    n_tangents=np.array([int(getattr(be, "n_tangents", 0))]),
                    n_hvps=np.array([int(getattr(be, "n_hvps", 0))]),
                    n_adjoints=np.array([int(getattr(be, "n_adjoints", 0))]),
                    adjoint_log=json.dumps(_alog),
                    # The other TWO OPERATORS' own ledgers: `adjoint_log`'s shape for the tangent
                    # and the HVP, so a transient run reports a per-call wall for each of the four
                    # operators rather than one total per composed call.
                    tangent_log=json.dumps(list(getattr(be, "tangent_log", []) or [])),
                    hvp_log=json.dumps(list(getattr(be, "hvp_log", []) or [])),
                    # Every linear solve's identity record: which (J, rhs) was solved, its Krylov
                    # count and whether the memo served it; the instrument the backward step's
                    # structure is read from
                    linear_solve_log=json.dumps(list(getattr(be, "linear_solve_log", None) or [])),
                    n_fused=np.array([int(getattr(be, "n_fused", 0))]),
                    # every derivative fill's caller and state
                    fill_log=json.dumps(
                        list(getattr(getattr(be, "ctx", None), "fill_log", []) or [])
                    ),
                    jac_store_mb=np.array(
                        [
                            float(
                                getattr(getattr(be, "ctx", None), "jac_store_bytes", lambda: 0)()
                                / 1e6
                            )
                        ]
                    ),
                    tangent_stash_mb=np.array(
                        [
                            float(be.tangent_stash_bytes() / 1e6)
                            if hasattr(be, "tangent_stash_bytes")
                            else 0.0
                        ]
                    ),
                    thermal_timings=json.dumps(
                        dict(getattr(getattr(be, "ctx", None), "thermal_timings", {}) or {})
                    ),
                    sweep_timings=json.dumps(
                        dict(getattr(getattr(be, "ctx", None), "sweep_timings", {}) or {})
                    ),
                )
                say(
                    f"  HVP DONE  |Hv|max {np.abs(hv_val).max():.4e}  finite "
                    f"{bool(np.isfinite(hv_val).all())}  jvp(grad) {_hvp_wall:.1f}s  "
                    f"tangents {int(getattr(be, 'n_tangents', 0))} hvps "
                    f"{int(getattr(be, 'n_hvps', 0))} adjoints {int(getattr(be, 'n_adjoints', 0))} "
                    f"fused {int(getattr(be, 'n_fused', 0))}",
                    flush=True,
                )
                say(
                    f"  IDENTITY  jvp {float(dj):.12e} vs <g,v> {_gv:.12e}  rel {_rel:.3e}",
                    flush=True,
                )
                grad_bank["composed_forward_rows"] = json.dumps(_comp_rows)
                say(f"  COMPOSED FORWARD (where, newton, ksp)  {_comp_rows}", flush=True)
                grad_bank.update(
                    solution_retention=np.array([active_spelling("fo_solution_retention")]),
                    u_store_mb=np.array([float(getattr(be, "u_store_bytes", lambda: 0)() / 1e6)]),
                    u_store_hits=np.array([int(getattr(be, "n_u_store_hits", 0))]),
                    # the J store as it stands and every rank's rows: the bytes per state a bound in
                    # states is sized from, as the inversion run banks it
                    **jac_store_reading(be),
                )
                # ---- Reverse-over-reverse, priced against the above ----------------------------
                #
                # `jax.grad(<jax.grad(.), v>)` evaluates the same HVP; what differs is the ordering
                # and what is taped, and on a trajectory that is a memory question rather than an
                # arithmetic one. The hand-written forward-over-reverse path stays the default
                # whatever this reads; the comparison is the deliverable, not a switch.
                _t_rr = time.time()
                # the comparison's failure, the opt-in's refusal included
                _rr_failure: "Exception | None" = None
                if not rev_over_rev:
                    _rr_failure = RuntimeError(
                        "opt-in: `--rev-over-rev`. Killed by the stall watchdog at "
                        "1227 s and again at 3613 s of silence on this case; "
                        "the hand-written forward-over-reverse path is "
                        "the default regardless"
                    )
                else:
                    try:
                        # And the flag does not buy a hang: the composition's own budget refuses
                        # before the trace, with the receipt, rather than after an hour of silence.
                        # The trip count is what decides it and this is where it is known; a short
                        # scan and every snapshot run are under it and untouched.
                        from jaxmali.model import check_reverse_over_reverse

                        # the scan's compiled trip count, which is what the outer grad has
                        # to transpose: intervals x the per-interval step capacity
                        check_reverse_over_reverse(int(model.n_intervals) * int(step_capacity))
                        hv_rr = jax.grad(lambda m: jnp.vdot(jax.grad(_objective_t)(m), _v_j))(_mu_j)
                        jax.block_until_ready(hv_rr)
                        _rr_wall = time.time() - _t_rr
                        hv_rr = np.asarray(hv_rr)
                        _rr_rel = float(
                            np.linalg.norm(hv_rr - hv_val) / max(np.linalg.norm(hv_val), 1e-300)
                        )
                        grad_bank.update(
                            hvp_rev_over_rev=hv_rr,
                            hvp_rev_over_rev_wall_s=np.array([_rr_wall]),
                            hvp_rev_over_rev_rel=np.array([_rr_rel]),
                        )
                        say(
                            f"  REV-OVER-REV  jax.grad(<grad,v>) {_rr_wall:.1f}s against "
                            f"forward-over-reverse {_hvp_wall:.1f}s  rel {_rr_rel:.3e}",
                            flush=True,
                        )
                    except Exception as _e:
                        _rr_failure = _e
                if _rr_failure is not None:
                    # a comparison run: it is reported when it fails, never fatal to the measurement
                    # the run exists for
                    grad_bank["hvp_rev_over_rev_error"] = np.array(
                        [f"{type(_rr_failure).__name__}: {str(_rr_failure).splitlines()[0][:200]}"]
                    )
                    say(
                        f"  REV-OVER-REV  FAILED {type(_rr_failure).__name__}: "
                        f"{str(_rr_failure)[:200]}",
                        flush=True,
                    )
                traj = model.run(
                    observe=_obs,
                    observe_interval=_rec_fields,
                    monitor=_monitor,
                    state0=state,
                    controls=Controls(mu_friction=_mu_j),
                    step_capacity=step_capacity,
                )
            elif grad_on:
                # The gradient of the production trajectory: the same call, under `value_and_grad`,
                # the trajectory returned as the auxiliary so the checkpoint and the records are the
                # forward's own.
                import jax

                def _objective(
                    ctl: "jax.Array | tuple[jax.Array, jax.Array]", st0: "ModelState"
                ) -> tuple:
                    # `ctl` is mu (`--fd-control mu`), stiffnessFactor (`stiffness`) or the pair
                    # (`both`); the other field at the case's values
                    if fd_control == "mu":
                        _c = Controls(mu_friction=cast("jax.Array", ctl))
                    elif fd_control == "stiffness":
                        _c = Controls(
                            mu_friction=jnp.asarray(mu_run), stiffness_factor=cast("jax.Array", ctl)
                        )
                    else:
                        _c = Controls(mu_friction=ctl[0], stiffness_factor=ctl[1])
                    tr = model.run(
                        observe=_obs,
                        observe_interval=_rec_fields,
                        monitor=_monitor,
                        state0=st0,
                        controls=_c,
                        step_capacity=step_capacity,
                        **_fwd_dt,
                    )
                    return thickness_misfit(
                        tr.state.H, jnp.asarray(h_target), cell_area=mesh.area_cell
                    ), tr

                if fd_control == "mu":
                    _ctl0: jax.Array | tuple[jax.Array, jax.Array] = jnp.asarray(mu_run)
                elif fd_control == "stiffness":
                    _ctl0 = jnp.asarray(sf_run)
                else:
                    _ctl0 = (jnp.asarray(mu_run), jnp.asarray(sf_run))
                # The eager caller readies its inputs: `value_and_grad` runs eagerly here, the
                # scan's host callbacks re-enter JAX, and a node called on a pending input runs
                # asynchronously while the dependent eager ops queued behind it fill XLA:CPU's
                # in-flight bound. Values unmoved.
                state, _ctl0 = jax.block_until_ready((state, _ctl0))
                # And under a traced stiffness the whole `value_and_grad` is one PROGRAM:
                # `--fd-control both` deadlocked at np = 16 served before its first step, rank 0's
                # main thread in `PjitFunction::Call` → `xla::Semaphore::Acquire` and the scan's
                # callback kernel in the same wait. The pair's transpose queues more dependent eager
                # ops than mu's alone, and a barrier cannot reach inside the backward's own eager
                # chain; one jitted program queues none (the inversion's walks' shape,
                # `WalkProtocol.lin_cost`). `mu` keeps the eager call, bitwise as banked, under the
                # held step only: `--dt-derivative through` on mu deadlocked the same way at np = 16
                # served, its transpose carrying the step's dependence on its CFL velocity as more
                # queued eager ops.
                #
                # the state CLOSED over, as the inversion's jitted walks hold it: `model.run`'s
                # preflight reads a concrete state0 and skips a traced one
                _vg = jax.value_and_grad(lambda c: _objective(c, state), has_aux=True)
                if fd_control != "mu" or dt_derivative != "held":
                    _vg = jax.jit(_vg)
                _t_vg = time.time()
                (j_val, traj), theta_bar = _vg(_ctl0)
                theta_bar_stiffness = None
                if fd_control == "both":
                    theta_bar, theta_bar_stiffness = theta_bar
                elif fd_control == "stiffness":
                    theta_bar, theta_bar_stiffness = None, theta_bar
                # Block before the tick: JAX dispatches asynchronously, and the reverse pass's
                # trailing XLA work (the per-slot checkpoint's recompute after the last adjoint
                # callback) would still be running when the tick was taken, an impossible partition
                # of the wall into intervals and adjoints.
                jax.block_until_ready((j_val, theta_bar, theta_bar_stiffness))
                _vg_wall = time.time() - _t_vg
                if theta_bar_stiffness is not None:
                    theta_bar_stiffness = np.asarray(theta_bar_stiffness)
                    grad_bank.update(theta_bar_stiffness=theta_bar_stiffness)
                theta_bar = (
                    np.asarray(theta_bar) if theta_bar is not None else np.zeros_like(mu_run)
                )
                _alog = list(getattr(be, "adjoint_log", []) or [])
                grad_bank.update(
                    objective=np.array([float(j_val)]),
                    theta_bar=theta_bar,
                    value_and_grad_wall_s=np.array([_vg_wall]),
                    adjoint_log=json.dumps(_alog),
                    linear_solve_log=json.dumps(list(getattr(be, "linear_solve_log", None) or [])),
                    fill_log=json.dumps(
                        list(getattr(getattr(be, "ctx", None), "fill_log", []) or [])
                    ),
                    thermal_timings=json.dumps(
                        dict(getattr(getattr(be, "ctx", None), "thermal_timings", {}) or {})
                    ),
                    # the sweep's cumulative (bcast, kernel, reduce) over the backward
                    sweep_timings=json.dumps(
                        dict(getattr(getattr(be, "ctx", None), "sweep_timings", {}) or {})
                    ),
                )
                if theta_bar_stiffness is not None:
                    say(
                        f"  GRADIENT (stiffnessFactor)  |theta_bar_stiffness|max "
                        f"{np.abs(theta_bar_stiffness).max():.4e}  finite "
                        f"{bool(np.isfinite(theta_bar_stiffness).all())}",
                        flush=True,
                    )
                say(
                    f"  GRADIENT DONE  J={float(j_val):.9e}  |theta_bar|max "
                    f"{np.abs(theta_bar).max():.4e}  finite {bool(np.isfinite(theta_bar).all())}  "
                    f"value_and_grad {_vg_wall:.1f}s  adjoints {len(_alog)}  "
                    f"adjoint wall {sum(float(r.get('wall', 0.0)) for r in _alog):.1f}s",
                    flush=True,
                )
            else:
                if xcfg.step.dt_opening != "hold":
                    if _open_banked is not None:
                        # the opening a source leg banked, held as its walks held it
                        _open_s = _open_banked
                    else:
                        # the opening held at MALI's adaptive step at this forward's start (one
                        # startup solve, `initial_n`'s), beside the declared n
                        import jax

                        _st0 = jax.jit(
                            lambda c, s: model.run(controls=c, state0=s, n_intervals=0).state
                        )(controls, jax.block_until_ready(state))
                        _open_s = float(
                            round(float(model.adaptive_step_s(jax.block_until_ready(_st0))))
                        )
                    _fwd_dt = {
                        **_fwd_dt,
                        "dt_fixed": jnp.asarray(
                            [min(_open_s, float(_fwd_dt["dt_fixed"])), float(_fwd_dt["dt_fixed"])]
                        ),
                    }
                    _src = "banked" if _open_banked is not None else "mali"
                    say(
                        f"  DT OPENING: {_open_s:.0f} s (--dt-opening {xcfg.step.dt_opening})",
                        flush=True,
                    )
                    if rank == 0:
                        with open(os.path.join(out_dir, "meta.txt"), "a") as fh:
                            fh.write(f"dt opening: {_open_s:.0f} s ({_src})\n")
                # the case's output streams, written as MALI writes them
                _mo = RunWriter(
                    template, model, out_dir, backend=be, n_ranks=size, writes=rank == 0
                )
                _writer[0] = _mo
                traj = model.run(
                    observe=_obs,
                    observe_interval=_rec_fields,
                    monitor=_monitor,
                    observe_step=_mo.observe_step,
                    stack=False,  # the monitor holds each interval's fields
                    state0=_mo.open(state),
                    controls=controls,
                    # a forward restarted from a banked state runs on its year's clock (forcing,
                    # records, no cold start), as the inversion's restart does
                    t0=float(_t0_years),
                    step_capacity=step_capacity,
                    **_fwd_dt,
                )
                _slog = getattr(be, "solve_log", [])
                _n0, _tc = len(_slog), time.time()
                _recs = _mo.close(traj.state, controls, float(traj.t_ends[-1]))
                _tc = time.time() - _tc
                _cs = float(sum(_r.get("wall_s", 0.0) for _r in _slog[_n0:]))
                say(f"  MALI OUTPUT {_recs}")
                if _mo.writes:
                    # the writer's whole cost, and the forward's time outside the solves
                    _st = _mo.manager.timing
                    _ss = sum(
                        sum(v for k, v in t.items() if k.endswith("_s")) for t in _st.values()
                    )
                    say(
                        f"  WRITER host step {_mo.timing['host_step_s']:.1f}s over "
                        f"{_mo.timing['steps']} steps (startup record "
                        f"{_mo.timing['startup_s']:.1f}s, "
                        f"records {_mo.timing['write_s']:.1f}s); close {_tc:.1f}s = closing solve "
                        f"{_cs:.1f}s ({len(_slog) - _n0} solve(s), ledger {_n0 + 1}"
                        f"{'' if len(_slog) - _n0 == 1 else '-' + str(len(_slog))}) + write "
                        f"{_tc - _cs:.1f}s; the streams {_ss:.1f}s",
                        flush=True,
                    )
                    say(
                        f"  FORWARD OUTSIDE THE SOLVES: intervals {_outside[3]:.1f}s = solves "
                        f"{_outside[2]:.1f}s + outside {_outside[3] - _outside[2]:.1f}s (writer "
                        f"{_outside[1]:.1f}s, the checkpoint {io_s[0]:.1f}s); the close {_tc:.1f}s "
                        f"(solve {_cs:.1f}s)",
                        flush=True,
                    )
                if controls is not None:
                    grad_bank["objective"] = np.array(
                        [
                            float(
                                thickness_misfit(
                                    traj.state.H, jnp.asarray(h_target), cell_area=mesh.area_cell
                                )
                            )
                        ]
                    )
                    say(f"  OBJECTIVE  J={float(grad_bank['objective'][0]):.9e}", flush=True)
            # The adaptive post-flight, on the host: under a trace the scan's outputs are tracers
            # and `model.postflight_adaptive` skips, so the closure of every forcing interval is
            # checked here on the concrete trajectory: the premise the compiled capacity buys, and
            # the one thing a `value_and_grad` run could otherwise pass silently.
            if getattr(traj, "live", None) is not None:
                # The MODEL's rule on the MODEL's spans: the intervals the scan had to close are
                # `force_targets_s`'s from the run's start (a restart's year included), the year
                # interval or a calendar's force grid alike; one fixed year interval would refuse
                # every walk on a calendar's grid
                from jaxmali.model import force_targets_s, unclosed_intervals

                _cap = step_capacity
                _step_s = np.asarray(traj.dts).reshape(-1, _cap) * _SPY
                _m = np.asarray(traj.live).reshape(-1, _cap).astype(bool)
                _sums = (_step_s * _m).sum(axis=1)
                _t0s = float(_t0_years) * float(cfg_run.adaptive_force_interval) * _SPY
                _want = np.diff(
                    np.concatenate([[_t0s], force_targets_s(cfg_run, _t0s, _sums.size)])
                )
                _bad = unclosed_intervals(_sums, _want)
                if _bad.size or (_step_s[_m] <= 0.0).any():
                    raise SystemExit(
                        f"forcing interval {int(_bad[0]) if _bad.size else '?'} did not close on "
                        "the host post-flight (or a live step collapsed): the step capacity "
                        f"{_cap} was too small — the trajectory is banked, the verdict is not"
                    )
        state = traj.state
    finally:
        # The end of the run writes the whole file once, after the per-interval banking. The gather
        # is collective-free (a file per rank), so it is safe inside a `finally`, and the one write
        # lands after it so the per-rank peaks are in the file.
        peak_rss_holder[0] = peak_rss_table(out_dir, rank)
        checkpoint(final=True)
        # The gradient run BANKS the schedule its FD RUNS must hold: the realised live steps, in the
        # shape `--dt-schedule` reads. The adjoint is the realised-schedule model's; an FD run that
        # re-chooses its steps measures the schedule's response as well.
        if grad_on and rank == 0 and dts_all:
            with open(os.path.join(out_dir, f"{tag}_dt_schedule.json"), "w") as fh:
                json.dump({"dts_years": [float(x) for x in dts_all], "source": tag}, fh, indent=1)
        # Rank 0's half of the census, written before `be.close()`: the driver holds the static, the
        # mesh, the model and the backend, which is exactly what a worker does not hold, and the two
        # files together are the run's whole footprint. `close` would drop the backend's context, so
        # this is the last moment the walk sees it.
        if fo_census:
            from jaxmali.solver.fo.solve import worker_census

            d = fo_census
            os.makedirs(d, exist_ok=True)
            cen = worker_census(
                {
                    "backend": be,
                    "model": model,
                    "state": state,
                }
            )
            cen["role"] = "driver"
            with open(os.path.join(d, f"rank{rank}.json"), "w") as fh:
                json.dump(cen, fh)
        be.close()

    if rank == 0 and peak_rss_holder[0].size:
        _pr = peak_rss_holder[0]
        say(
            f"  peak RSS/rank (VmHWM): max {_pr.max():.0f} MB  min {_pr.min():.0f} MB  "
            f"sum {_pr.sum() / 1024:.1f} GB over {_pr.size} ranks"
        )
    if rank == 0:
        _pr = peak_rss_holder[0]
        _led = getattr(getattr(slv, "backend", None), "solve_log", []) or []
        close_arm_meta(
            out_dir,
            wall_s=f"{time.time() - t_wall0:.1f}",
            solve_wall_s=f"{sum(walls):.1f}",
            intervals=len(walls),
            solves=len(_led),
            newton=sum(int(r.get("newton", 0)) for r in _led),
            ksp=sum(int(r.get("ksp", 0)) for r in _led),
            # The non-SNES Krylov WORK, which `ksp` ABOVE does not carry. `solve_log` is the SNES's,
            # so `ksp` counts only the forward's linear solves, and a derivative run's transpose,
            # tangent and HVP solves add nothing to it. The counter is complete at
            # `FOSolveContext.linear_solve`, and `linear_ksp_of` reads it, so a derivative run's
            # iteration count stands in the record beside its wall and memory.
            ksp_linear=linear_ksp_of(cast("FOBackend", getattr(slv, "backend", None))),
            peak_rss_sum_mb=f"{float(_pr.sum()):.1f}" if _pr.size else "<unmeasured>",
            peak_rss_ranks=int(_pr.size),
            # the objective's value on a gradient or perturbed run, and the backward pass's wall:
            # the sum of every adjoint's own segments
            **(
                {"objective": f"{float(grad_bank['objective'][0]):.9e}"}
                if "objective" in grad_bank
                else {}
            ),
            **(
                {
                    "value_and_grad_wall_s": f"{float(grad_bank['value_and_grad_wall_s'][0]):.1f}",
                }
                if "value_and_grad_wall_s" in grad_bank
                else {}
            ),
            **(
                {
                    "adjoint_wall_s": "{:.1f}".format(
                        sum(float(r.get("wall", 0.0)) for r in json.loads(grad_bank["adjoint_log"]))
                    ),
                    "adjoints": len(json.loads(grad_bank["adjoint_log"])),
                }
                if "adjoint_log" in grad_bank
                else {}
            ),
            # the forward-mode run's own two walls and the identity that anchors it, read straight
            # off `meta.txt` like every other run figure, because a number that lives only in an npz
            # is a number nobody cites
            **(
                {
                    "jvp": f"{float(grad_bank['jvp'][0]):.9e}",
                    "jvp_arm_wall_s": f"{float(grad_bank['jvp_arm_wall_s'][0]):.1f}",
                    "jvp_grad_arm_wall_s": f"{float(grad_bank['jvp_grad_arm_wall_s'][0]):.1f}",
                    "jvp_vs_adjoint_rel": f"{float(grad_bank['jvp_vs_adjoint_rel'][0]):.3e}",
                    "tangents": int(grad_bank["n_tangents"][0]),
                    "hvps": int(grad_bank["n_hvps"][0]),
                }
                if "jvp_arm_wall_s" in grad_bank
                else {}
            ),
            # the u* store: the spelling in effect, what it holds and served, and the composed
            # call's forward ledger
            **(
                {
                    "solution_retention": str(grad_bank["solution_retention"][0]),
                    "u_store_mb": f"{float(grad_bank['u_store_mb'][0]):.2f}",
                    "u_store_hits": int(grad_bank["u_store_hits"][0]),
                    "composed_forward": rows_brief(grad_bank["composed_forward_rows"]),
                }
                if "solution_retention" in grad_bank
                else {}
            ),
            # the per-operator walls, the sum of each log's own per-call `wall` (`adjoint_wall_s`'
            # definition, for the other two operators). A run's wall (above) is the trajectory's;
            # these are the operators'.
            **operator_walls(grad_bank),
        )
    # The role file: what this rank did. A served worker writes `model_steps: 0` from
    # `serve_fo_workers` (when its worker ledger is on); this rank ran the loop. In the replicated
    # shape every rank writes `driver`, which is what lets a reader tell the two shapes apart rather
    # than pass on either.
    try:
        import json as _json

        from jaxmali.runtime.petsc import in_served_world as _in_served

        os.makedirs(os.path.join(out_dir, "_ranks"), exist_ok=True)
        # Every rank writes its own per-solve SNES ticks: in the replicated shape each rank's head
        # has its own ledger and only rank 0's reaches the npz, so the per-rank spread of kernel
        # walls (whether a served worker is slower than a replicated rank) would go unmeasured.
        _log = list(getattr(getattr(slv, "backend", None), "solve_log", []) or [])
        with open(os.path.join(out_dir, "_ranks", f"rank{rank}.json"), "w") as _fh:
            _json.dump(
                {
                    "role": "driver",
                    "served_world": bool(_in_served()) and backend_kind == "fo",
                    "size": int(size),
                    "model_steps": int(len(dts_all)),
                    "solves": int(len(_log)),
                    "solve_ticks": [
                        {k: [float(v[0]), int(v[1])] for k, v in (r.get("timings") or {}).items()}
                        for r in _log
                    ],
                    "solve_os": [r.get("os") or {} for r in _log],
                },
                _fh,
            )
    except Exception as _e:  # the role file is a receipt, never a reason to fail a run
        say(f"  (role file not written: {type(_e).__name__}: {_e})")
    say(
        f"TRANSIENT DONE  backend={backend_kind}  {len(walls)} intervals  "
        f"cold_fallbacks {fallbacks[-1] if fallbacks else 0}  {sum(walls):.0f}s solve wall  "
        f"(callback host {sum(cb_walls):.1f}s)  "
        f"total {time.time() - t_wall0:.0f}s\n  banked -> {npz_path}\n"
        f"  banked -> {out_dir}/{tag}_output_state_*.nc",
        flush=True,
    )
    return 0
