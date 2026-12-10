"""FO convergence diagnostic — the linear-consistency probe, and a capped Newton run.

    python -m jaxmali.runtime.launch <np> tests/harness/fo_diagnose.py <template_dir> \
        --config <name> [--start cold|file] [--probe linear|newton] [--max-newton N] [--out <npz>]
        [--mali-state <out.nc>:<rec>] [--seed-state <out.nc>:<rec>]
        [--temperature-from <rst.nc>[:rec]]   # the frozen-thermal attribution arm

**The question the `linear` probe answers, and it has exactly two answers with opposite remedies.**
When Newton stalls (the full step raises ‖F‖ and the line search shrinks to a fixed small lambda
every step), either the linear solve is not delivering ``-J⁻¹F``, or it is and the true Newton
direction is genuinely bad:

* ``rel_raw`` SMALL (at the KSP tolerance) -> J and the solve are CONSISTENT, ``J d = -F`` holds,
  and the direction is the true Newton direction. The remedy is a better starting point
  (continuation, or the file's own velocity) — never the linear algebra.
* ``rel_raw`` LARGE -> the KSP returned something that is not ``-J⁻¹F``. No line search and no
  continuation can fix that; the remedy is the preconditioner or the assembly.

**``rel_raw`` IS THE NUMBER, AND ``rel`` IS NOT.** ``linear_solve`` runs iterative refinement, so
its returned ``rel`` is the residual after up to eight extra KSP passes — a quantity the SNES's own
Newton step never sees. The SNES takes exactly one raw KSP solve, which is ``last_refine_trace[0]``.
Reporting ``rel`` here would be an instrument that cannot fail on its target: it would read small
whenever refinement works, which is precisely the case where the un-refined Newton direction is
worst. The gap between the two is the finding, and both are banked.

And the KSP's own verdict is not the number either, for the same reason stated at
``solve.py:linear_solve``: **GMRES's convergence test is on the preconditioned residual, and under
the MG recipe it overstates convergence badly — measured 2.5e-03 true at a nominal rtol of 1e-8 on
humboldt.** So ``CONVERGED_RTOL`` in a log is compatible with either branch above, and a log cannot
settle it. The probe computes the TRUE residual with an explicit matvec.

**The START is A DECLARED choice, because Albany's is not zero.**
``interfaceWithMPAS/Interface.cpp:236-238`` writes ``sol[0] = velocityOnVertices[j]`` before the
solve and ``:244`` says what that array is — "velocityOnVertices stores initial guess and dirichlet
velocities". MALI fills it from ``uReconstructX/Y``. So a TEMPLATE run starting at ``u = 0`` is not
the reference solver's problem; ``--start file`` is (``assembly.fo_file_velocity``). The default is
``cold`` so the two are never confused by inheritance — the flag is printed in the header.

Why this is a committed tool and not a scratch script: numbers from uncommitted scripts cannot be
invoked by a gate or read in review.
"""

import os
import sys
import time
import types
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    import jax
    from petsc4py import PETSc

    from jaxmali.mesh.fem import FemGrid
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic
    from jaxmali.solver.fo.solve import FOSolveContext, FOSolveResult


def _flag(name: str, default: str | None = None) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main() -> int:
    """Run one diagnostic on a template, as the command line selects.

    Returns:
        The exit status.

    Raises:
        SystemExit: If ``--start`` or ``--probe`` names no known choice.
    """
    options = _options()
    from jaxmali.solver.fo.assembly import fo_file_velocity, fo_grid_at_state

    # Called in the rank that compiles: the cache directory is keyed on this process's XLA:CPU
    # parallelism, which is what sets its reduction order, and under `-bind-to core` a rank's
    # affinity is not its launcher's.
    setup = _setup(options.cfg, options.template)

    # --mali-state puts FO at MALI'S own state, and it is the sharpest available test that FO's
    # residual is MALI's. A reference run's `output_state_*.nc` record carries both the geometry
    # MALI solved on and the velocity it converged to, at the same instant: record 0 is the t=0
    # startup write, after init-time calving (`li_calve_ice` at dt = 0) and after the startup
    # velocity solve. So `‖F(u*_MALI)‖` at that state is a MODEL-difference meter with no Newton
    # path in it at all. The state must come with the velocity. The production case's own record 0
    # differs from its `landice_grid.nc` by up to 152.7 m of thickness precisely because of that
    # init-time calving, so pairing MALI's velocity with the file's geometry would measure the
    # geometry difference and call it a model difference.
    state_over: dict = {}
    urx = ury = None
    _temperature_over(setup, options, state_over)
    urx, ury = _mali_state_over(setup, options, state_over, urx, ury)

    grid, fields, fg = cast(
        "tuple",
        fo_grid_at_state(
            setup.static, dyn_extent_width=setup.static.dyn_extent_width, **state_over
        ),
    )
    setup.mark("fo_grid_at_state")
    dv = fields.get("dirichlet_values")
    # The SEED'S own RECORD, read before the grid is built so the two are never
    # confused: `urx/ury` stay the state's velocity (they set the Dirichlet values,
    # which must move with the state) and `surx/sury` are the SEED's.
    surx = sury = None
    surx, sury = _seed_velocity(setup, options, surx, sury)

    if urx is not None and dv is not None:
        # The prescribed values move with the state. `fo_state_fields` derives them from the
        # template's `uReconstruct`, so under `--mali-state` the Dirichlet nodes would be pinned to
        # the file's velocity while everything around them starts at MALI's: a self-inflicted
        # inconsistency of up to 344 m/yr on the production case. The constrained rows carry zero
        # residual either way, but their neighbours see the prescribed value through the element
        # stiffness.
        dv = fo_file_velocity(setup.static, fg, urx=urx, ury=ury)[fg.dirichlet_nodes]
    solve_inputs = _solve_inputs(
        fg, fields, grid, options.start, setup.static, surx, sury, urx, ury
    )
    # EXTRA PETSc options, so a solver-configuration A/B is a flag rather than an
    # edit. Needed the moment the `linear` probe returns its "the raw KSP did not
    # deliver -J^-1 F" verdict: the remedy it names is the preconditioner or the
    # KSP, and testing one costs a run, not a patch.
    #   --petsc ksp_pc_side=right,ksp_norm_type=unpreconditioned
    _petsc_overrides(solve_inputs)
    # The heating-memory probe RUNS before the context and returns from here:
    # `FOSolveContext` costs 28.2 s and is resident at AIS scale, and this probe
    # is measuring an allocation, so building the thing it is not measuring first
    # would put the solve's own footprint under every phase.
    if options.probe == "heatmem":
        return _heatmem(setup.static, grid, fields, fg, options.template, setup.mark)
    # Same placement, same reason: this probe measures an allocation, so building
    # the 28 s resident `FOSolveContext` it is not measuring would put the solve's
    # own footprint under every phase.
    if options.probe == "patternmem":
        return _patternmem(grid, [int(x) for x in str(_flag("--nps", "1,2,4,8,16,32")).split(",")])
    solve_context = _solve_context(
        grid, setup.mark, options.max_newton, solve_inputs.opts, options.template
    )

    if solve_context.rank == 0:
        print(
            f"FO DIAGNOSE  np={solve_context.size}  config={options.cfg}  probe={options.probe}  "
            f"start={'seed-state:' + options.seed_state if options.seed_state else options.start}"
            + (f"  state={options.mali_state}" if options.mali_state else ""),
            flush=True,
        )
        print(
            f"  cache {setup.cache}  parallelism {len(os.sched_getaffinity(0))} on this rank",
            flush=True,
        )
        # The arm in the header: all declared modes and what they resolved to. The arm is the most
        # load-bearing fact for reading a convergence failure, and a log that leaves it to be
        # inferred from an exclusion row cannot be read.
        _print_resolution(
            solve_context.ctx,
            grid,
            setup.modes,
            solve_inputs.n_nodes,
            setup.static,
            solve_inputs.u0,
        )

    banked = _bank_header(
        solve_context.ctx,
        solve_inputs.n_nodes,
        options.probe,
        solve_context.rank,
        solve_context.size,
        options.start,
    )

    _run_probe(
        banked,
        solve_context.comm,
        solve_context.ctx,
        dv,
        solve_inputs.f0,
        fg,
        grid,
        setup.mark,
        solve_inputs.n_nodes,
        options.out,
        solve_context.petsc_mod,
        setup.phases,
        options.probe,
        solve_context.rank,
        solve_context.size,
        setup.static,
        solve_inputs.u0,
    )
    return 0


def _temperature_over(
    setup: "types.SimpleNamespace",
    options: "types.SimpleNamespace",
    state_over: "dict",
) -> "None":
    """``--temperature-from``: the temperature read from its record into the state's fields.

    Args:
        setup: The run's setup: its phase marker, modes and static FO inputs.
        options: The command line's options.
        state_over: The state's fields the grid is built at, by name, which the reader adds to.
    """
    if options.temperature_from is not None:
        import netCDF4 as _nc

        tpath, _, trec_s = options.temperature_from.partition(":")
        with _nc.Dataset(tpath) as _tds:
            state_over["temperature"] = np.asarray(_tds["temperature"][int(trec_s or 0)])
        setup.mark(f"temperature from {os.path.basename(tpath)}")


def _mali_state_over(
    setup: "types.SimpleNamespace",
    options: "types.SimpleNamespace",
    state_over: "dict",
    urx: "np.ndarray | None",
    ury: "np.ndarray | None",
) -> "tuple[np.ndarray | None, np.ndarray | None]":
    """``--mali-state``: MALI's state from its record into the state's fields, with its velocity.

    Args:
        setup: The run's setup: its phase marker, modes and static FO inputs.
        options: The command line's options.
        state_over: The state's fields the grid is built at, by name, which the reader adds to.
        urx: MALI's x velocity per node so far [m/yr], or None.
        ury: MALI's y velocity per node so far [m/yr], or None.

    Returns:
        MALI's x and y velocity per node [m/yr], or the ones given where no state is named.
    """
    if options.mali_state is not None:
        from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
        from jaxmali.solver.mali.output import open_output_state

        path, _, rec_s = options.mali_state.partition(":")
        rec = int(rec_s or 0)
        ds = open_output_state(path)
        state_over["thickness"] = np.asarray(ds["thickness"].isel(Time=rec).values)
        if "bedTopography" in ds:
            state_over["bed_topography"] = np.asarray(ds["bedTopography"].isel(Time=rec).values)
        # m/s -> the interface's m/yr, the units `static.urx` is already held in.
        urx = np.asarray(ds["uReconstructX"].isel(Time=rec).values) * _SPY
        ury = np.asarray(ds["uReconstructY"].isel(Time=rec).values) * _SPY
        ds.close()
        setup.mark(f"mali state (rec {rec})")
    return urx, ury


def _seed_velocity(
    setup: "types.SimpleNamespace",
    options: "types.SimpleNamespace",
    surx: "np.ndarray | None",
    sury: "np.ndarray | None",
) -> "tuple[np.ndarray | None, np.ndarray | None]":
    """``--seed-state``: the seed's velocity read from its own record.

    Args:
        setup: The run's setup: its phase marker, modes and static FO inputs.
        options: The command line's options.
        surx: The seed's x velocity per node so far [m/yr], or None.
        sury: The seed's y velocity per node so far [m/yr], or None.

    Returns:
        The seed's x and y velocity per node [m/yr], or the ones given where no seed is named.
    """
    if options.seed_state is not None:
        from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY2
        from jaxmali.solver.mali.output import open_output_state

        spath, _, srec_s = options.seed_state.partition(":")
        sds = open_output_state(spath)
        srec = int(srec_s or 0)
        surx = np.asarray(sds["uReconstructX"].isel(Time=srec).values) * _SPY2
        sury = np.asarray(sds["uReconstructY"].isel(Time=srec).values) * _SPY2
        sds.close()
        setup.mark(f"seed state (rec {srec})")
    return surx, sury


def _petsc_overrides(
    solve_inputs: "types.SimpleNamespace",
) -> "None":
    """``--petsc``: each ``key=value`` given set in the solve's PETSc options.

    Args:
        solve_inputs: The solve's inputs, its PETSc options among them.
    """
    for _kv in filter(None, str(_flag("--petsc", "")).split(",")):
        _k, _, _v = _kv.partition("=")
        solve_inputs.opts[_k.strip()] = _v.strip()


def _options() -> "types.SimpleNamespace":
    """The command line's options, the start and the probe checked against their choices.

    Returns:
        A namespace: ``cfg``, the configuration's name; ``mali_state``, ``--mali-state``: MALI's
        output and its record, or None; ``max_newton``, ``--max-newton``: the Newton iterations'
        cap; ``out``, ``--out``: where the bank is written, or None; ``probe``, ``--probe``: the
        diagnostic run; ``seed_state``, ``--seed-state``: the seed's output and its record, or None;
        ``start``, ``--start``: ``cold`` or ``file``; ``temperature_from``, ``--temperature-from``:
        the temperature's file and its record, or None; ``template``, the case's template directory.

    Raises:
        SystemExit: ``--start`` or ``--probe`` names no known choice.
    """
    template = sys.argv[1]
    cfg = _flag("--config", "mali")
    start = _flag("--start", "cold")
    probe = _flag("--probe", "linear")
    mali_state = _flag("--mali-state")
    # The matched warm-START experiment. `--start file` under `--mali-state` seeds from the same
    # record's velocity, i.e. from the answer, which measures nothing about warm starting. A warm
    # start seeds state k+1 with u* at state k, so the seed's record has to be nameable separately
    # from the state's. `--seed-state <output_state.nc>:<rec>` does exactly that: a MALI-quality
    # seed at a matched state, which neither FO-cold against MALI-warm nor FO's own seed is.
    seed_state = _flag("--seed-state")
    # --temperature-from <restart.nc>[:rec] overrides the frozen temperature. The composed transient
    # holds temperature at the grid file's values because `fo_thermal_velocity_process` freezes the
    # FEM structure at state0 and a margin-moving run cannot use a frozen structure: a DECLARED
    # omission, and "frozen thermal, declared" is not an attribution. Temperature reaches the
    # momentum solve through exactly one channel (the rate factor A(T), hence the viscosity), so
    # running the same state twice and swapping only this field measures that channel's whole
    # contribution to u*. The production case's restarts carry `temperature (nCells, 5)` at years
    # 1-3, which is where the arm is available.
    temperature_from = _flag("--temperature-from")
    max_newton = int(cast("str", _flag("--max-newton", "50")))
    out = _flag("--out")
    if start not in ("cold", "file"):
        raise SystemExit(f"--start must be 'cold' or 'file', got {start!r}")
    _PROBES = (
        "linear",
        "newton",
        "residual",
        "assembly",
        "kernel",
        "kernelblock",
        "kernelparts",
        "partition",
        "heatmem",
        "patternmem",
    )
    if probe not in _PROBES:
        raise SystemExit(f"--probe must be one of {_PROBES}, got {probe!r}")

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    return types.SimpleNamespace(
        cfg=cfg,
        mali_state=mali_state,
        max_newton=max_newton,
        out=out,
        probe=probe,
        seed_state=seed_state,
        start=start,
        temperature_from=temperature_from,
        template=template,
    )


def _setup(
    cfg: "str | None",
    template: "str",
) -> "types.SimpleNamespace":
    """The compilation cache, the phase marker and the case's static FO inputs under its modes.

    Args:
        cfg: The configuration's name.
        template: The case's template directory.

    Returns:
        A namespace: ``cache``, the compilation cache's directory; ``mark``, Records a phase's wall
        time under a name; ``modes``, the configuration's FO modes; ``phases``, each phase's name
        and wall time [s]; ``static``, the case's static FO inputs.
    """
    from jaxmali.reference import named_config_modes
    from jaxmali.runtime import configure_compilation_cache
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_static

    t0 = time.time()
    cache = configure_compilation_cache()
    phases = []

    def mark(name: str) -> None:
        phases.append((name, time.time() - t0))
        print(f"  [phase] {name:<22} t={phases[-1][1]:8.2f}s", flush=True)

    modes = named_config_modes(cast("str", cfg))
    static = apply_fo_modes(fo_static(template), modes)
    mark("fo_static")
    return types.SimpleNamespace(cache=cache, mark=mark, modes=modes, phases=phases, static=static)


def _solve_inputs(
    fg: "FemGrid",
    fields: "dict",
    grid: "FOGrid",
    start: "str | None",
    static: "FOStatic",
    surx: "np.ndarray | None",
    sury: "np.ndarray | None",
    urx: "np.ndarray | None",
    ury: "np.ndarray | None",
) -> "types.SimpleNamespace":
    """The solve's fields, its node count, its PETSc options and its starting velocity.

    Args:
        fg: The finite-element grid.
        fields: The case's fields at the state.
        grid: The FO grid at the state.
        start: ``--start``: ``cold`` or ``file``.
        static: The case's static FO inputs.
        surx: The seed's x velocity per node [m/yr], or None.
        sury: The seed's y velocity per node [m/yr], or None.
        urx: MALI's x velocity per node [m/yr], or None.
        ury: MALI's y velocity per node [m/yr], or None.

    Returns:
        A namespace: ``f0``, the case's fields at the state, the Dirichlet values aside;
        ``n_nodes``, the grid's node count; ``opts``, the solve's PETSc options; ``u0``, the initial
        velocity per node [m/yr].
    """
    from jaxmali.solver.fo.assembly import fo_file_velocity

    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    n_nodes = int(np.asarray(grid.coords).shape[0])
    if surx is not None:
        # The matched arm: state from `--mali-state`, seed from `--seed-state`.
        # `--start` is IGNORED here and the header says so, because a seed given
        # explicitly is not a choice between cold and file.
        u0 = fo_file_velocity(static, fg, urx=surx, ury=sury)
    elif start == "cold":
        u0 = np.zeros((n_nodes, 2))
    else:
        u0 = fo_file_velocity(static, fg, urx=urx, ury=ury)

    # The monitors go on at construction, because `setFromOptions` reads the database in the
    # constructor, and they need the context's options prefix (the context's `setOptionsPrefix`): a
    # bare `-snes_monitor` in the global database comes back "option left unused" and the run flies
    # blind.
    opts = {
        "snes_monitor": "",
        "snes_linesearch_monitor": "",
        "ksp_converged_reason": "",
    }
    return types.SimpleNamespace(f0=f0, n_nodes=n_nodes, opts=opts, u0=u0)


def _solve_context(
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    max_newton: "int",
    opts: "dict[Any, Any] | None",
    template: "str",
) -> "types.SimpleNamespace":
    """The FO solve context on the grid, with its communicator, rank and size.

    Args:
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        max_newton: ``--max-newton``: the Newton iterations' cap.
        opts: The solve's PETSc options.
        template: The case's template directory.

    Returns:
        A namespace: ``comm``, the solve context's communicator; ``ctx``, the FO solve context on
        the case; ``petsc_mod``, petsc4py's PETSc module, initialised; ``rank``, This rank;
        ``size``, the world's rank count.
    """
    from jaxmali.solver.factory import derivative_pc_for_case
    from jaxmali.solver.fo.solve import FOSolveContext

    ctx = FOSolveContext(
        grid,
        petsc_options=opts,
        max_newton=max_newton,
        derivative_pc=derivative_pc_for_case(template),
    )
    mark("FOSolveContext")
    comm = ctx.mat.getComm()
    rank, size = comm.getRank(), comm.getSize()
    petsc_mod = ctx.petsc
    return types.SimpleNamespace(comm=comm, ctx=ctx, petsc_mod=petsc_mod, rank=rank, size=size)


def _print_resolution(
    ctx: "FOSolveContext",
    grid: "FOGrid",
    modes: "dict",
    n_nodes: "int",
    static: "FOStatic",
    u0: "np.ndarray",
) -> "None":
    """The modes and the resolved options printed, with the grid's sizes.

    Args:
        ctx: The FO solve context on the case.
        grid: The FO grid at the state.
        modes: The configuration's FO modes.
        n_nodes: The grid's node count.
        static: The case's static FO inputs.
        u0: The initial velocity per node [m/yr].
    """
    print("  MODES " + "  ".join(f"{k}={v}" for k, v in sorted(modes.items())), flush=True)
    print(
        f"  RESOLVED glp_mode={static.params['glp_mode']} "
        f"dyn_extent_width={static.dyn_extent_width} "
        f"softmin={static.marine_ext_softmin} lateral={static.lateral_smoothing} "
        f"margin={static.margin_smoothing}",
        flush=True,
    )
    print(
        f"  DECK basal_power={static.params['basal_power']} "
        f"u_norm_reg={static.params['u_norm_reg']} "
        f"n_eff_type={static.params['n_eff_type']} "
        f"flow_rate={static.params['flow_rate_type']} "
        f"homotopy={static.params['homotopy']} cub_deg={static.params['cub_vert_deg']}",
        flush=True,
    )
    print(
        f"  MESH nodes {n_nodes}  elements {np.asarray(grid.conn).shape[0]}  "
        f"dofs {ctx.n_dofs}  line_dofs {ctx.line_dofs}",
        flush=True,
    )
    print(
        f"  START |u0|_max {np.abs(u0).max():.6e} m/yr  "
        f"nonzero nodes {int((np.abs(u0).sum(1) > 0).sum())}/{n_nodes}",
        flush=True,
    )


def _bank_header(
    ctx: "FOSolveContext",
    n_nodes: "int",
    probe: "str | None",
    rank: "int",
    size: "int",
    start: "str | None",
) -> "dict":
    """The bank's header: the run's sizes and choices; the context's build split printed.

    Args:
        ctx: The FO solve context on the case.
        n_nodes: The grid's node count.
        probe: ``--probe``: the diagnostic run.
        rank: This rank.
        size: The world's rank count.
        start: ``--start``: ``cold`` or ``file``.

    Returns:
        The run's banked arrays, which the probe adds to.
    """
    banked: dict = dict(np=size, n_nodes=n_nodes, n_dofs=ctx.n_dofs, start=start, probe=probe)
    # The build split: measured at np=1 on a smaller host and inferred at np=16 from that share,
    # reported here so the inference becomes a measurement on the next AIS run rather than staying a
    # flagged assumption.
    if getattr(ctx, "build_timings", None):
        _tot_b = sum(ctx.build_timings.values())
        if rank == 0:
            print(f"  BUILD SPLIT ({_tot_b:.2f}s total)", flush=True)
            for _k, _v in ctx.build_timings.items():
                if _v > 0.005:
                    print(f"    {_k:24s} {_v:8.3f} s  {100 * _v / _tot_b:5.1f} %", flush=True)
        banked.update(
            build_phase=np.array(list(ctx.build_timings), dtype=object),
            build_secs=np.array(list(ctx.build_timings.values())),
        )
    return banked


def _run_probe(
    banked: "dict",
    comm: "PETSc.Comm",
    ctx: "FOSolveContext",
    dv: "np.ndarray | None",
    f0: "dict",
    fg: "FemGrid",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    n_nodes: "int",
    out: "str | None",
    petsc_mod: "types.ModuleType",
    phases: "list[tuple[str, float]]",
    probe: "str | None",
    rank: "int",
    size: "int",
    static: "FOStatic",
    u0: "np.ndarray",
) -> "None":
    """The probe the command line names, run; the phases and the peak memory banked and written.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        comm: The solve context's communicator.
        ctx: The FO solve context on the case.
        dv: The Dirichlet velocities, or None where the case has none.
        f0: The case's fields at the state, the Dirichlet values aside.
        fg: The finite-element grid.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        n_nodes: The grid's node count.
        out: ``--out``: where the bank is written, or None.
        petsc_mod: petsc4py's PETSc module, initialised.
        phases: Each phase's name and wall time [s].
        probe: ``--probe``: the diagnostic run.
        rank: This rank.
        size: The world's rank count.
        static: The case's static FO inputs.
        u0: The initial velocity per node [m/yr].
    """
    if probe == "kernel":
        # Why does Albany not pay the quadrature cost the same way?
        #
        # Albany's evaluators are templated on EvalT and the Jacobian eval type instantiates them
        # with Sacado Fad scalars — AD on both sides. The decisive difference is its type
        # separation: ScalarT is Fad while MeshScalarT stays a plain double, so everything
        # derived from coordinates — geometry, shape-function gradients, detJ, the measure — is
        # computed once in plain arithmetic even during the Jacobian pass.
        #
        # `_asm.volume_kernel` has exactly that split and no type to express it:
        # `qp_geometry(xc, ...)`, `wbf`, `wgrad`, `sgrad` and `frc0` are all u-independent, and
        # `jacfwd` differentiates only `w = ue` with xe/se/fe/ke CLOSED over (`fo_jacobian_blocks`).
        # JAX propagates zero tangents through that half so it does no derivative work there — but
        # the primal half is inside the differentiated closure and is recomputed per tangent unless
        # XLA hoists it across the 12 basis vectors.
        #
        #   ratio ~12 and rising with degree -> no hoist; the u-independent half is
        #       recomputed per tangent and the fix is to lift it out of the closure
        #   ratio ~2-3 and flat in degree     -> XLA hoists it; jacfwd is not the
        #       gap and this hypothesis dies for the price of a few seconds
        #
        # And the degree is the lever: degree 8 is 80 quadrature points against degree 3's 12, so a
        # per-tangent geometry recompute is 6.7x larger there. That is why a penalty would appear on
        # the production case's deck and not on mismip's.
        _probe_kernel(banked, f0, grid, mark, rank, size, u0)
    elif probe == "kernelblock":
        # The element axis, blocked: the one axis the degree sweep holds fixed (a single
        # 8192-element batch).
        #
        # Why it is the traceable route to the kernel's 7.9x. The compiled kernel moves 804.6 MB per
        # call of which **351.3 MB is XLA temps, counted twice** (write then read) — so ~700 MB of
        # the 804.6 is temp traffic that exists only because `vmap` materialises every intermediate
        # across the whole element axis at once. Fusing the kernel would remove it, but a fused
        # primal and a `jacfwd` Jacobian are Jacobians of different functions (`fo_jacobian_blocks`;
        # the line search died at fnorm 2.01e+01). Blocking does not have that problem:
        # `jax.lax.map(f, xs, batch_size=B)` is a `scan` over `vmap`ed chunks, `jacfwd`
        # differentiates through a `scan` exactly as it does through a `vmap`, and J stays the
        # Jacobian of the same function. The only thing that changes is the LIVE set: a chunk's
        # temps are B/n_elem of the full ones, and at small enough B they never leave L2/L3.
        #
        # The discriminator, and it can fail in both directions:
        #   s/element falls as B shrinks  -> temps were reaching DRAM; blocking is
        #       a real traffic reduction and the fix is `lax.map` in the two
        #       kernels (`assembly.fo_residual`, `jacobian.fo_jacobian_blocks`).
        #   s/element flat (or rising)    -> the temps were already cache-resident
        #       or the scan overhead eats the win; the hypothesis dies here, for
        #       the price of one probe and no solve.
        #
        # Bitwise is asserted, not assumed: `lax.map` reassociates nothing (each element is
        # independent), so blocked and unblocked outputs must agree to the last bit, and a mismatch
        # means the chunking changed the function.
        _probe_kernelblock(banked, f0, grid, mark, rank, size, static, u0)
    elif probe == "kernelparts":
        # The other 56 %. A profile attributes 43.4 % of the primal to `qp_geometry` and 19.4 % to
        # `qp_strain_and_viscosity`, leaving 37.2 % as "the assembly contractions", one bucket with
        # no breakdown. That matters for the rewrite's scope: fixing only the geometry leaves the
        # rest at ~7.8x MALI and lands the residual at ~6.2 s against Albany's 0.785, so the shares
        # decide what gets rewritten.
        #
        # Method: cumulative prefixes along the dependency chain. Each stage returns its own
        # outputs, so XLA cannot dead-code-eliminate the work below it, and each stage's outputs
        # genuinely depend on the previous stage's: the increment is then that stage's own cost.
        # Fusion boundaries differ from the full kernel's, so these are shares and not absolutes;
        # the full-kernel row at the bottom is the absolute.
        _probe_kernelparts(banked, f0, grid, mark, rank, size, u0)
    elif probe == "partition":
        # The element partition, 0 solves and no MPI. Per-rank timings inside a real solve measure
        # the imbalance (57.78-122.67 s, 2.12x); this predicts it from the mesh alone, for any rank
        # count, and prices the work-balanced cut against the column-uniform one. Run it before
        # spending a 16-rank solve on the question.
        _probe_partition(banked, grid, mark, rank)
    elif probe == "assembly":
        # The CSR handoff, isolated. `jacobian_setvalues` is 36.0 % of the AIS Newton wall and 8.60x
        # super-linear against nnz, and it is petsc4py host code, so a jax profile cannot see it.
        #
        # The TWO candidates have different remedies. `setValuesCSR` on an MPIAIJ matrix routes
        # every entry into the diagonal or off-diagonal block by lookup, ~32.5 M times per fill at
        # AIS against 860 k at 8 km — cheap small, ruinous large. PETSc's COO interface precomputes
        # that routing once (`setPreallocationCOO`) and each later fill is a gather-add.
        #   COO much faster  -> the cost is the per-entry routing; the pattern is
        #                       fixed, so it should be paid once, not per Newton.
        #   COO no better    -> the cost is raw memory traffic over 260 MB and no
        #                       API change helps; the remedy is fewer/bigger fills.
        _probe_assembly(banked, comm, ctx, mark, rank)
    elif probe == "residual":
        # Zero solves: install the state, evaluate F, report the norm. The whole
        # question is whether the point handed in is a ROOT, and a Newton loop
        # can only obscure that.
        _probe_residual(banked, ctx, dv, f0, fg, grid, mark, n_nodes, rank, u0)
    elif probe == "linear":
        # One linear SOLVE, no Newton loop. `adopt` installs the state without
        # solving and returns the IFT premise's own norm; `residual` then hands
        # back F as a vector, which is the Newton right-hand side.
        _probe_linear(banked, ctx, dv, f0, mark, rank, u0)
    else:
        _probe_newton(banked, comm, ctx, dv, f0, mark, petsc_mod, rank, size, u0)

    import resource

    banked["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if rank == 0:
        banked["phase_names"] = np.array([n for n, _ in phases])
        banked["phase_secs"] = np.array([t for _, t in phases])
        print("PHASES " + "  ".join(f"{n}={t:.2f}" for n, t in phases), flush=True)
        print(f"  peak RSS this rank {banked['rss_mb'] / 1024.0:.2f} GB", flush=True)
        if out:
            np.savez(out, **banked)
            print(f"  banked -> {out}", flush=True)
    ctx.close()


def _probe_kernel(
    banked: "dict",
    f0: "dict",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    rank: "int",
    size: "int",
    u0: "np.ndarray",
) -> "None":
    """The element kernel's cost: the residual and Jacobian kernels timed at each degree, banked.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        f0: The case's fields at the state, the Dirichlet values aside.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        rank: This rank.
        size: The world's rank count.
        u0: The initial velocity per node [m/yr].
    """
    import time as _t

    import jax as _jax

    from jaxmali.solver.fo import assembly as _asm

    kernel_batch = _kernel_batch(f0, grid, u0)

    def _time(fn: "Callable[..., Any]", *a: object) -> float:
        out = _jax.block_until_ready(fn(*a))
        del out
        t = _t.perf_counter()
        for _ in range(kernel_batch.reps):
            _jax.block_until_ready(fn(*a))
        return (_t.perf_counter() - t) / kernel_batch.reps

    # And the hoist's own arms. The geometry is u-independent and `coords` are fixed for a whole
    # Newton solve, so the same three quantities can be computed once per state and passed in.
    # Timing the cached kernel against the uncached one measures what the hoist actually buys: a
    # saving read arithmetically off a profile share (1.56x from 43.4 %) need not track the
    # share in either direction, because the kernel is neither flop- nor bandwidth-bound.
    rows = []
    for deg in sorted(_asm.VOLUME_RULES):
        kernel_routes = _kernel_routes(
            deg, kernel_batch.ffh, kernel_batch.n_gl, kernel_batch.rho_g, kernel_batch.xc_b
        )
        t_p = _time(
            kernel_routes.prim,
            kernel_batch.ue_b,
            kernel_batch.xc_b,
            kernel_batch.se_b,
            kernel_batch.ff_el,
            kernel_batch.ke_b,
        )
        t_j = _time(
            kernel_routes.jacf,
            kernel_batch.ue_b,
            kernel_batch.xc_b,
            kernel_batch.se_b,
            kernel_batch.ff_el,
            kernel_batch.ke_b,
        )
        t_g = _time(kernel_routes.geo, kernel_batch.xc_b)
        t_pc = _time(
            kernel_routes.prim_c,
            kernel_batch.ue_b,
            kernel_batch.xc_b,
            kernel_batch.se_b,
            kernel_batch.ff_el,
            kernel_batch.ke_b,
            kernel_routes.gg_b,
            kernel_routes.gm_b,
        )
        t_jc = _time(
            kernel_routes.jacf_c,
            kernel_batch.ue_b,
            kernel_batch.xc_b,
            kernel_batch.se_b,
            kernel_batch.ff_el,
            kernel_batch.ke_b,
            kernel_routes.gg_b,
            kernel_routes.gm_b,
        )
        # And the answer must not move. The claim is bitwise, so the probe
        # asserts it on the batch it just timed rather than trusting the
        # separate hash gate to have covered this degree.
        same = bool(
            np.array_equal(
                np.asarray(
                    kernel_routes.prim(
                        kernel_batch.ue_b,
                        kernel_batch.xc_b,
                        kernel_batch.se_b,
                        kernel_batch.ff_el,
                        kernel_batch.ke_b,
                    )
                ),
                np.asarray(
                    kernel_routes.prim_c(
                        kernel_batch.ue_b,
                        kernel_batch.xc_b,
                        kernel_batch.se_b,
                        kernel_batch.ff_el,
                        kernel_batch.ke_b,
                        kernel_routes.gg_b,
                        kernel_routes.gm_b,
                    )
                ),
            )
        )
        rows.append(
            (deg, kernel_routes.n_qp, t_p, t_j, t_j / max(t_p, 1e-12), t_g, t_pc, t_jc, same)
        )
    mark("kernel probe")
    if rank == 0:
        print(
            f"  BATCH {kernel_batch.batch} elements, {kernel_batch.reps} reps, np={size} "
            "(per-rank timing)",
            flush=True,
        )
        print(
            f"  {'deg':>4} {'QPs':>5} {'primal s':>11} {'jacfwd s':>11} {'ratio':>8}",
            flush=True,
        )
        for deg, nq, tp, tj, r, *_rest in rows:
            print(f"  {deg:4d} {nq:5d} {tp:11.5f} {tj:11.5f} {r:8.2f}x", flush=True)
        lo, hi = rows[0], rows[-1]
        trend = hi[4] / max(lo[4], 1e-12)
        print(
            f"\n  ratio at degree {lo[0]} = {lo[4]:.2f}x, at degree {hi[0]} = {hi[4]:.2f}x"
            f"   (x{trend:.2f} across the degree range)",
            flush=True,
        )
        print(
            "  VERDICT: "
            + (
                "NO HOIST — the u-independent half is recomputed per tangent, and "
                "lifting it out of the differentiated closure is the fix (Albany's "
                "MeshScalarT separation, in JAX)"
                if hi[4] > 6.0
                else "XLA HOISTS IT — jacfwd is not the gap; the ratio is near the "
                "12-tangent floor and does not run away with degree"
            ),
            flush=True,
        )
    if rank == 0:
        print(
            f"\n  THE HOIST, per {kernel_batch.batch}-element batch — geometry ONCE per state\n"
            f"  {'deg':>4} {'QPs':>5} {'geom s':>10} {'primal':>10} {'prim|c':>10} "
            f"{'jacfwd':>10} {'jacf|c':>10} {'kernels/N':>10} {'saving':>8} "
            f"{'bitwise':>8}",
            flush=True,
        )
        for deg, nq, tp, tj, _r, tg, tpc, tjc, same in rows:
            # Per Newton, at the measured call counts: the residual runs 1.33x per Newton and
            # the Jacobian 1.00x. The geometry is amortized over a 12-Newton solve, which is the
            # production case's own count: stated rather than hidden, since a 1-Newton solve
            # would amortize nothing.
            _print_kernel_row(deg, nq, same, tg, tj, tjc, tp, tpc)
    banked.update(
        kernel_deg=np.array([r[0] for r in rows]),
        kernel_qp=np.array([r[1] for r in rows]),
        kernel_primal_s=np.array([r[2] for r in rows]),
        kernel_jacfwd_s=np.array([r[3] for r in rows]),
        kernel_ratio=np.array([r[4] for r in rows]),
        kernel_geom_s=np.array([r[5] for r in rows]),
        kernel_primal_cached_s=np.array([r[6] for r in rows]),
        kernel_jacfwd_cached_s=np.array([r[7] for r in rows]),
        kernel_cached_bitwise=np.array([r[8] for r in rows]),
    )


def _kernel_batch(
    f0: "dict",
    grid: "FOGrid",
    u0: "np.ndarray",
) -> "types.SimpleNamespace":
    """The element kernel's inputs on one batch of elements.

    Args:
        f0: The case's fields at the state, the Dirichlet values aside.
        grid: The FO grid at the state.
        u0: The initial velocity per node [m/yr].

    Returns:
        A namespace: ``batch``, the batch's element count; ``ff_el``, the flow factor on the batch's
        elements; ``ffh``, the homotopy's flow-factor scale; ``ke_b``, the stiffness on the batch's
        elements; ``n_gl``, Glen's exponent; ``reps``, the repetitions timed; ``rho_g``, the ice's
        density times gravity; ``se_b``, the strain's inputs on the batch's elements; ``ue_b``, the
        velocity on the batch's elements; ``xc_b``, the coordinates on the batch's elements.
    """
    import jax.numpy as jnp

    from jaxmali.core.constants import GRAVITY
    from jaxmali.solver.fo import assembly as _asm

    batch = int(cast("str", _flag("--batch", "4096")))
    reps = int(cast("str", _flag("--reps", "5")))
    coords_a = jnp.asarray(grid.coords)
    conn_a = jnp.asarray(grid.conn)[:batch]
    u0j = jnp.asarray(u0)
    s_n = jnp.asarray(f0["surface"])
    stiff_n = jnp.asarray(f0["stiffness_log"])
    xc_b = coords_a[conn_a]
    ff_el = _asm.flow_factor_el(
        grid, f0, coords_a[jnp.asarray(grid.conn)], s_n, jnp.asarray(grid.conn)
    )[:batch]
    ue_b, se_b, ke_b = u0j[conn_a], s_n[conn_a], stiff_n[conn_a]
    n_gl = grid.n_glen
    ffh = 10.0 ** (-10.0 * grid.homotopy)
    rho_g = grid.rho_ice * GRAVITY
    return types.SimpleNamespace(
        batch=batch,
        ff_el=ff_el,
        ffh=ffh,
        ke_b=ke_b,
        n_gl=n_gl,
        reps=reps,
        rho_g=rho_g,
        se_b=se_b,
        ue_b=ue_b,
        xc_b=xc_b,
    )


def _kernel_routes(
    deg: "int",
    ffh: "float",
    n_gl: "float",
    rho_g: "float",
    xc_b: "jax.Array",
) -> "types.SimpleNamespace":
    """The kernel's routes at one degree: plain, and with the geometry cached.

    Args:
        deg: The quadrature degree.
        ffh: The homotopy's flow-factor scale.
        n_gl: Glen's exponent.
        rho_g: The ice's density times gravity.
        xc_b: The coordinates on the batch's elements.

    Returns:
        A namespace: ``geo``, the geometry at the quadrature points; ``gg_b``, the cached geometry's
        gradients on the batch; ``gm_b``, the cached geometry's measures on the batch; ``jacf``, the
        kernel's Jacobian; ``jacf_c``, the kernel's Jacobian with the geometry cached; ``n_qp``, the
        quadrature point count; ``prim``, the kernel's primal; ``prim_c``, the kernel's primal with
        the geometry cached.
    """
    import jax as _jax
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as _asm

    qw, nb, dnb = _asm.VOLUME_RULES[deg]
    qwj, nbj, dnbj = jnp.asarray(qw), jnp.asarray(nb), jnp.asarray(dnb)
    n_qp = int(np.asarray(qw).size)

    def _k(
        w: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> "jax.Array":
        return _asm.volume_kernel(w, xe, se, fe, ke, _q, _n, _d, n_gl, ffh, rho_g)

    def _kc(
        w: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> "jax.Array":
        return _asm.volume_kernel(w, xe, se, fe, ke, _q, _n, _d, n_gl, ffh, rho_g, geom=(gg, gm))

    prim = _jax.jit(_jax.vmap(_k))
    jacf = _jax.jit(_jax.vmap(lambda ue, xe, se, fe, ke: _jax.jacfwd(_k)(ue, xe, se, fe, ke)))
    geo = _jax.jit(_jax.vmap(lambda xe, _q=qwj, _d=dnbj: _asm.qp_geometry(xe, _q, _d)))
    gg_b, gm_b = _jax.block_until_ready(geo(xc_b))
    prim_c = _jax.jit(_jax.vmap(_kc))
    jacf_c = _jax.jit(
        _jax.vmap(lambda ue, xe, se, fe, ke, gg, gm: _jax.jacfwd(_kc)(ue, xe, se, fe, ke, gg, gm))
    )
    return types.SimpleNamespace(
        geo=geo, gg_b=gg_b, gm_b=gm_b, jacf=jacf, jacf_c=jacf_c, n_qp=n_qp, prim=prim, prim_c=prim_c
    )


def _print_kernel_row(
    deg: "int",
    nq: "int",
    same: "bool",
    tg: "float",
    tj: "float",
    tjc: "float",
    tp: "float",
    tpc: "float",
) -> "None":
    """One degree's timings printed as the table's row.

    Args:
        deg: The quadrature degree.
        nq: The quadrature point count.
        same: Whether the cached route is bitwise the plain one.
        tg: The geometry's time [s].
        tj: The Jacobian's time [s].
        tjc: The cached Jacobian's time [s].
        tp: The primal's time [s].
        tpc: The cached primal's time [s].
    """
    base = 1.33 * tp + tj
    cached = 1.33 * tpc + tjc + tg / 12.0
    print(
        f"  {deg:4d} {nq:5d} {tg:10.5f} {tp:10.5f} {tpc:10.5f} "
        f"{tj:10.5f} {tjc:10.5f} {base:10.5f} "
        f"{base / max(cached, 1e-12):7.2f}x {str(same):>8}",
        flush=True,
    )


def _probe_kernelblock(
    banked: "dict",
    f0: "dict",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    rank: "int",
    size: "int",
    static: "FOStatic",
    u0: "np.ndarray",
) -> "None":
    """The element kernel blocked along the element axis: each block size timed and checked bitwise.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        f0: The case's fields at the state, the Dirichlet values aside.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        rank: This rank.
        size: The world's rank count.
        static: The case's static FO inputs.
        u0: The initial velocity per node [m/yr].
    """
    import jax as _jax

    from jaxmali.solver.fo import assembly as _asm

    deg = int(cast("str", _flag("--deg", str(static.params["cub_vert_deg"]))))
    block_batch = _block_batch(f0, grid, u0)
    block_rule = _block_rule(deg, grid)
    gg_b, gm_b = _jax.block_until_ready(block_rule.geo_fn(block_batch.xc_b))

    def _k(
        w: "jax.Array", xe: "jax.Array", se: "jax.Array", fe: "jax.Array", ke: "jax.Array"
    ) -> "jax.Array":
        return _asm.volume_kernel(
            w,
            xe,
            se,
            fe,
            ke,
            block_rule.qwj,
            block_rule.nbj,
            block_rule.dnbj,
            block_rule.n_gl,
            block_rule.ffh,
            block_rule.rho_g,
        )

    def _kc(
        w: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
    ) -> "jax.Array":
        return _asm.volume_kernel(
            w,
            xe,
            se,
            fe,
            ke,
            block_rule.qwj,
            block_rule.nbj,
            block_rule.dnbj,
            block_rule.n_gl,
            block_rule.ffh,
            block_rule.rho_g,
            geom=(gg, gm),
        )

    xs: "tuple[jax.Array, ...]"
    if block_rule.use_geom:
        _k = cast("Any", _kc)
        xs = (
            block_batch.ue_b,
            block_batch.xc_b,
            block_batch.se_b,
            block_batch.ff_el,
            block_batch.ke_b,
            gg_b,
            gm_b,
        )
    else:
        xs = (
            block_batch.ue_b,
            block_batch.xc_b,
            block_batch.se_b,
            block_batch.ff_el,
            block_batch.ke_b,
        )

    def _prim_plain(*a: "jax.Array") -> "jax.Array":
        return _jax.vmap(_k)(*a)

    def _jac_plain(*a: "jax.Array") -> "jax.Array":
        # Arity-agnostic: the cached arm maps 7 operands, the uncached 5.
        # `jacfwd` differentiates argument 0 in both, which is `fo_jacobian_blocks`'
        # own convention (`jacobian.py`: `jax.jacfwd(lambda w: kernel(w, ...))(ue)`).
        return _jax.vmap(lambda *t: _jax.jacfwd(_k)(*t))(*a)

    rows = _time_blocks(_jac_plain, _k, _prim_plain, block_batch.blocks, mark, block_batch.reps, xs)
    if rank == 0:
        base = rows[0]
        print(
            f"\n  ELEMENT-AXIS BLOCKING — deg {deg} ({block_rule.n_qp} QPs), {block_batch.nelem} "
            f"elements of {block_batch.n_all} local, {block_batch.reps} reps, np={size}, geometry "
            f"{'CACHED (production)' if block_rule.use_geom else 'in-kernel'}",
            flush=True,
        )
        print(
            f"  {'block':>8} {'primal s':>11} {'jacfwd s':>11} {'per-N s':>10} "
            f"{'us/elem':>9} {'speedup':>8} {'max rel':>10}",
            flush=True,
        )
        for label, bs, tp, tj, same in rows:
            per_n = 1.33 * tp + tj
            base_n = 1.33 * base[2] + base[3]
            print(
                f"  {label:>8} {tp:11.5f} {tj:11.5f} {per_n:10.5f} "
                f"{1e6 * per_n / block_batch.nelem:9.3f} {base_n / max(per_n, 1e-12):7.2f}x "
                f"{same:10.2e}",
                flush=True,
            )
        best = min(rows[1:], key=lambda r: 1.33 * r[2] + r[3]) if len(rows) > 1 else base
        bn = 1.33 * best[2] + best[3]
        b0 = 1.33 * base[2] + base[3]
        print(
            f"\n  BEST BLOCK {best[0]}: {b0 / max(bn, 1e-12):.2f}x the plain vmap "
            f"({b0:.4f} -> {bn:.4f} s per Newton-equivalent over {block_batch.nelem} elements)",
            flush=True,
        )
        print(
            "  VERDICT: "
            + (
                "BLOCKING WINS — the temps were reaching DRAM; wire `lax.map` "
                "into fo_residual and fo_jacobian_blocks"
                if b0 / max(bn, 1e-12) > 1.10
                else "FLAT — the element axis is not the traffic lever here; "
                "the hypothesis dies with this probe"
            ),
            flush=True,
        )
    banked.update(
        kb_block=np.array([r[1] for r in rows]),
        kb_primal_s=np.array([r[2] for r in rows]),
        kb_jacfwd_s=np.array([r[3] for r in rows]),
        kb_bitwise=np.array([r[4] for r in rows]),
        kb_nelem=block_batch.nelem,
        kb_deg=deg,
    )


def _block_batch(
    f0: "dict",
    grid: "FOGrid",
    u0: "np.ndarray",
) -> "types.SimpleNamespace":
    """The blocked kernel's inputs: the element count, the block sizes and their elements.

    Args:
        f0: The case's fields at the state, the Dirichlet values aside.
        grid: The FO grid at the state.
        u0: The initial velocity per node [m/yr].

    Returns:
        A namespace: ``blocks``, the block sizes, 0 for unblocked; ``ff_el``, the flow factor on the
        batch's elements; ``ke_b``, the stiffness on the batch's elements; ``n_all``, the grid's
        element count; ``nelem``, the elements timed; ``reps``, the repetitions timed; ``se_b``, the
        strain's inputs on the batch's elements; ``ue_b``, the velocity on the batch's elements;
        ``xc_b``, the coordinates on the batch's elements.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as _asm

    n_all = int(np.asarray(grid.conn).shape[0])
    nelem = int(cast("str", _flag("--nelem", str(n_all))))
    nelem = min(nelem, n_all)
    blocks = [int(b) for b in str(_flag("--blocks", "0,256,512,1024,2048,4096,8192")).split(",")]
    reps = int(cast("str", _flag("--reps", "3")))

    coords_a = jnp.asarray(grid.coords)
    conn_full = jnp.asarray(grid.conn)
    conn_a = conn_full[:nelem]
    u0j = jnp.asarray(u0)
    s_n = jnp.asarray(f0["surface"])
    stiff_n = jnp.asarray(f0["stiffness_log"])
    xc_b = coords_a[conn_a]
    ff_el = _asm.flow_factor_el(grid, f0, coords_a[conn_full], s_n, conn_full)[:nelem]
    ue_b, se_b, ke_b = u0j[conn_a], s_n[conn_a], stiff_n[conn_a]
    return types.SimpleNamespace(
        blocks=blocks,
        ff_el=ff_el,
        ke_b=ke_b,
        n_all=n_all,
        nelem=nelem,
        reps=reps,
        se_b=se_b,
        ue_b=ue_b,
        xc_b=xc_b,
    )


def _block_rule(
    deg: "int",
    grid: "FOGrid",
) -> "types.SimpleNamespace":
    """The quadrature rule at one degree and the geometry's route.

    Args:
        deg: The quadrature degree.
        grid: The FO grid at the state.

    Returns:
        A namespace: ``dnbj``, the shape functions' gradients at the quadrature points; ``ffh``, the
        homotopy's flow-factor scale; ``geo_fn``, the geometry's route; ``n_gl``, Glen's exponent;
        ``n_qp``, the quadrature point count; ``nbj``, the shape functions at the quadrature points;
        ``qwj``, the quadrature weights; ``rho_g``, the ice's density times gravity; ``use_geom``,
        ``--geom``: whether the geometry is cached.
    """
    import jax as _jax
    import jax.numpy as jnp

    from jaxmali.core.constants import GRAVITY
    from jaxmali.solver.fo import assembly as _asm

    n_gl = grid.n_glen
    ffh = 10.0 ** (-10.0 * grid.homotopy)
    rho_g = grid.rho_ice * GRAVITY
    qw, nb, dnb = _asm.VOLUME_RULES[deg]
    qwj, nbj, dnbj = jnp.asarray(qw), jnp.asarray(nb), jnp.asarray(dnb)
    n_qp = int(np.asarray(qw).size)

    # The production form is the cached one (`--geom 1`, the default). Every in-solve call
    # passes `geometry=` (the hoist), so a block swept on the uncached kernel is swept on a
    # function production never calls, and the two have different live sets (the cached one
    # reads `gg`/`gm` as extra mapped operands instead of recomputing them per element). Both
    # arms are available because the uncached one is the one the traffic figure above was
    # measured on.
    use_geom = _flag("--geom", "1") != "0"
    geo_fn = _jax.jit(_jax.vmap(lambda xe: _asm.qp_geometry(xe, qwj, dnbj)))
    return types.SimpleNamespace(
        dnbj=dnbj,
        ffh=ffh,
        geo_fn=geo_fn,
        n_gl=n_gl,
        n_qp=n_qp,
        nbj=nbj,
        qwj=qwj,
        rho_g=rho_g,
        use_geom=use_geom,
    )


def _time_blocks(
    _jac_plain: "Callable[..., jax.Array]",
    _k: "Callable[..., jax.Array]",
    _prim_plain: "Callable[..., jax.Array]",
    blocks: "list[int]",
    mark: "Callable[[str], None]",
    reps: "int",
    xs: "tuple[jax.Array, ...]",
) -> "list[tuple]":
    """Each block size's primal and Jacobian timed against the unblocked ones, checked bitwise.

    Args:
        _jac_plain: The unblocked Jacobian of the kernel.
        _k: The element kernel.
        _prim_plain: The unblocked primal kernel.
        blocks: The block sizes, 0 for unblocked.
        mark: Records a phase's wall time under a name.
        reps: The repetitions timed.
        xs: The kernel's inputs.

    Returns:
        The table's rows.
    """
    import time as _t

    import jax as _jax

    def _mk_blocked(fn: "Callable[..., jax.Array]", bs: int) -> "Callable[..., jax.Array]":
        def g(*a: "jax.Array") -> "jax.Array":
            return _jax.lax.map(lambda t: fn(*t), a, batch_size=bs)

        return g

    # the single-element forms `lax.map` maps; `vmap` inside is what
    # `batch_size` supplies, so these are the un-vmapped kernels.
    def _prim_one(t: tuple) -> "jax.Array":
        return _k(*t)

    def _jac_one(t: tuple) -> "jax.Array":
        return _jax.jacfwd(_k)(*t)

    def _time(fn: "Callable[..., Any]", *a: object) -> float:
        _jax.block_until_ready(fn(*a))
        t = _t.perf_counter()
        for _ in range(reps):
            _jax.block_until_ready(fn(*a))
        return (_t.perf_counter() - t) / reps

    ref_p = None
    ref_j = None
    rows = []
    for bs in blocks:
        if bs <= 0:
            fp = _jax.jit(_prim_plain)
            fj = _jax.jit(_jac_plain)
            label = "vmap"
        else:
            fp = _jax.jit(lambda *a, _b=bs: _jax.lax.map(_prim_one, a, batch_size=_b))
            fj = _jax.jit(lambda *a, _b=bs: _jax.lax.map(_jac_one, a, batch_size=_b))
            label = str(bs)
        op = np.asarray(_jax.block_until_ready(fp(*xs)))
        oj = np.asarray(_jax.block_until_ready(fj(*xs)))
        if ref_p is None:
            ref_p, ref_j = op, oj
            same = 0.0
        else:
            # Not a bool. `lax.map` reassociates nothing across elements, but XLA is free to
            # vectorise a chunk differently from the full axis (different lane widths => a
            # different fma/reduction schedule inside one element's 80-QP sum). A bool cannot
            # tell that from a wrong answer, so the probe reports the size: ~1e-16 relative is
            # reassociation, anything larger is a defect.
            same = float(
                max(
                    np.abs(op - ref_p).max() / max(np.abs(ref_p).max(), 1e-300),
                    np.abs(oj - ref_j).max() / max(np.abs(cast("np.ndarray", ref_j)).max(), 1e-300),
                )
            )
        t_p = _time(fp, *xs)
        t_j = _time(fj, *xs)
        del op, oj
        rows.append((label, bs, t_p, t_j, same))
    mark("kernelblock probe")
    return rows


def _probe_kernelparts(
    banked: "dict",
    f0: "dict",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    rank: "int",
    size: "int",
    u0: "np.ndarray",
) -> "None":
    """The element kernel's stages, timed as cumulative prefixes along its dependency chain.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        f0: The case's fields at the state, the Dirichlet values aside.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        rank: This rank.
        size: The world's rank count.
        u0: The initial velocity per node [m/yr].
    """
    import time as _t

    import jax as _jax

    from jaxmali.solver.fo import assembly as _asm

    parts_batch = _kernel_batch(f0, grid, u0)

    def _time(fn: "Callable[..., Any]", *a: object) -> float:
        _jax.block_until_ready(fn(*a))
        t = _t.perf_counter()
        for _ in range(parts_batch.reps):
            _jax.block_until_ready(fn(*a))
        return (_t.perf_counter() - t) / parts_batch.reps

    rows = []
    for deg in sorted(_asm.VOLUME_RULES):
        stage_prefixes = _stage_prefixes(deg, parts_batch.ffh, parts_batch.n_gl, parts_batch.rho_g)

        # And the TWO pieces of the geometry, separately: the jacobian
        # einsum against `det3`/`_inv3` + the gradient map, because those are
        # the 18 scalar slices and 4 stacks the rewrite targets.
        jacobian_stages = _jacobian_stages(stage_prefixes.dnbj)

        # The cached chain, which is the LIVE path now that the geometry is hoisted: the same
        # prefixes with `(grad, qmeas)` supplied. Scoping the rewrite against the uncached
        # shares would target a term that runs once per state instead of ~2.33 times per Newton.
        c_full, c_stress, c_visc, c_weights = _contraction_stages(
            stage_prefixes.dnbj,
            parts_batch.ffh,
            parts_batch.n_gl,
            stage_prefixes.nbj,
            stage_prefixes.qwj,
            parts_batch.rho_g,
        )

        gg_b, gm_b = _jax.block_until_ready(
            _jax.jit(_jax.vmap(stage_prefixes.s_geom))(parts_batch.xc_b)
        )
        t = {
            "c_weights": _time(_jax.jit(_jax.vmap(c_weights)), gg_b, gm_b),
            "c_visc": _time(
                _jax.jit(_jax.vmap(c_visc)),
                parts_batch.ue_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
                gg_b,
                gm_b,
            ),
            "c_stress": _time(
                _jax.jit(_jax.vmap(c_stress)),
                parts_batch.ue_b,
                parts_batch.se_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
                gg_b,
                gm_b,
            ),
            "c_full": _time(
                _jax.jit(_jax.vmap(c_full)),
                parts_batch.ue_b,
                parts_batch.xc_b,
                parts_batch.se_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
                gg_b,
                gm_b,
            ),
            "jac": _time(_jax.jit(_jax.vmap(jacobian_stages.s_jac_only)), parts_batch.xc_b),
            "det": _time(_jax.jit(_jax.vmap(jacobian_stages.s_det_only)), parts_batch.xc_b),
            "geom": _time(_jax.jit(_jax.vmap(stage_prefixes.s_geom)), parts_batch.xc_b),
            "weights": _time(_jax.jit(_jax.vmap(stage_prefixes.s_weights)), parts_batch.xc_b),
            "visc": _time(
                _jax.jit(_jax.vmap(stage_prefixes.s_visc)),
                parts_batch.ue_b,
                parts_batch.xc_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
            ),
            "stress": _time(
                _jax.jit(_jax.vmap(stage_prefixes.s_stress)),
                parts_batch.ue_b,
                parts_batch.xc_b,
                parts_batch.se_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
            ),
            "full": _time(
                _jax.jit(_jax.vmap(stage_prefixes.s_full)),
                parts_batch.ue_b,
                parts_batch.xc_b,
                parts_batch.se_b,
                parts_batch.ff_el,
                parts_batch.ke_b,
            ),
        }
        rows.append((deg, stage_prefixes.n_qp, t))
    mark("kernelparts probe")
    if rank == 0:
        print(
            f"  BATCH {parts_batch.batch} elements, {parts_batch.reps} reps, np={size}. "
            "CUMULATIVE PREFIXES; the increment is that stage's own cost.",
            flush=True,
        )
        for deg, nq, t in rows:
            inc = [
                ("jacobian einsum", t["jac"]),
                ("det+inv+gradmap", t["geom"] - t["jac"]),
                ("qp weights", t["weights"] - t["geom"]),
                ("strain+viscosity", t["visc"] - t["weights"]),
                ("stress+body force", t["stress"] - t["visc"]),
                ("assembly contractions", t["full"] - t["stress"]),
            ]
            tot = t["full"]
            print(
                f"\n  deg {deg}  QPs {nq}  FULL PRIMAL {tot:.5f} s"
                f"   ({parts_batch.batch * nq / tot / 1e6:.2f} M QP/s)",
                flush=True,
            )
            for name, dt in inc:
                print(
                    f"    {name:24s} {dt:9.5f} s  {100.0 * dt / tot:6.2f} %"
                    f"   {parts_batch.batch * nq / max(dt, 1e-12) / 1e6:8.2f} M QP/s",
                    flush=True,
                )
            print(
                f"    {'(of which det3 alone)':24s} {t['det'] - t['jac']:9.5f} s"
                f"  {100.0 * (t['det'] - t['jac']) / tot:6.2f} %",
                flush=True,
            )
            ctot = t["c_full"]
            cinc = [
                ("qp weights", t["c_weights"]),
                ("strain+viscosity", t["c_visc"] - t["c_weights"]),
                ("stress+body force", t["c_stress"] - t["c_visc"]),
                ("assembly contractions", ctot - t["c_stress"]),
            ]
            print(
                f"    -- CACHED GEOMETRY (the live path): {ctot:.5f} s"
                f"   {tot / max(ctot, 1e-12):.2f}x the uncached kernel",
                flush=True,
            )
            for name, dt in cinc:
                print(
                    f"    {name:24s} {dt:9.5f} s  {100.0 * dt / ctot:6.2f} %"
                    f"   {parts_batch.batch * nq / max(dt, 1e-12) / 1e6:8.2f} M QP/s",
                    flush=True,
                )
    for deg, nq, t in rows:
        for k, v in t.items():
            banked[f"kp_{k}_deg{deg}"] = np.array(v)
        banked[f"kp_qp_deg{deg}"] = np.array(nq)


def _stage_prefixes(
    deg: "int",
    ffh: "float",
    n_gl: "float",
    rho_g: "float",
) -> "types.SimpleNamespace":
    """The kernel's cumulative stage prefixes at one degree.

    Args:
        deg: The quadrature degree.
        ffh: The homotopy's flow-factor scale.
        n_gl: Glen's exponent.
        rho_g: The ice's density times gravity.

    Returns:
        A namespace: ``dnbj``, the shape functions' gradients at the quadrature points; ``n_qp``,
        the quadrature point count; ``nbj``, the shape functions at the quadrature points; ``qwj``,
        the quadrature weights; ``s_full``, the whole kernel as a stage; ``s_geom``, the geometry as
        a stage; ``s_stress``, the stress as a stage; ``s_visc``, the viscosity as a stage;
        ``s_weights``, the weighted geometry as a stage.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as _asm

    qw, nb, dnb = _asm.VOLUME_RULES[deg]
    qwj, nbj, dnbj = jnp.asarray(qw), jnp.asarray(nb), jnp.asarray(dnb)
    n_qp = int(np.asarray(qw).size)

    def s_geom(
        xe: "jax.Array", _q: "jax.Array" = qwj, _d: "jax.Array" = dnbj
    ) -> "tuple[jax.Array, jax.Array]":
        return _asm.qp_geometry(xe, _q, _d)

    def s_weights(
        xe: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> tuple:
        grad, qmeas = _asm.qp_geometry(xe, _q, _d)
        return _n * qmeas[:, None], grad * qmeas[:, None, None]

    def s_visc(
        ue: "jax.Array",
        xe: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> tuple:
        grad, qmeas = _asm.qp_geometry(xe, _q, _d)
        ugrad, eps, mu = _asm.qp_strain_and_viscosity(ue, grad, fe, ke, _n, n_gl, ffh)
        return _n * qmeas[:, None], grad * qmeas[:, None, None], ugrad, eps, mu

    def s_stress(
        ue: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> tuple:
        grad, qmeas = _asm.qp_geometry(xe, _q, _d)
        ugrad, _eps, mu = _asm.qp_strain_and_viscosity(ue, grad, fe, ke, _n, n_gl, ffh)
        sgrad = jnp.einsum("n,qnd->qd", se, grad)
        return (
            _n * qmeas[:, None],
            grad * qmeas[:, None, None],
            2 * mu * (2 * ugrad[..., 0, 0] + ugrad[..., 1, 1]),
            2 * mu * (2 * ugrad[..., 1, 1] + ugrad[..., 0, 0]),
            mu * (ugrad[..., 1, 0] + ugrad[..., 0, 1]),
            mu * ugrad[..., 0, 2],
            mu * ugrad[..., 1, 2],
            rho_g * sgrad[..., 0],
            rho_g * sgrad[..., 1],
        )

    def s_full(
        ue: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> "jax.Array":
        return _asm.volume_kernel(ue, xe, se, fe, ke, _q, _n, _d, n_gl, ffh, rho_g)

    return types.SimpleNamespace(
        dnbj=dnbj,
        n_qp=n_qp,
        nbj=nbj,
        qwj=qwj,
        s_full=s_full,
        s_geom=s_geom,
        s_stress=s_stress,
        s_visc=s_visc,
        s_weights=s_weights,
    )


def _jacobian_stages(
    dnbj: "jax.Array",
) -> "types.SimpleNamespace":
    """The geometry's Jacobian, and its determinant, each as a stage alone.

    Args:
        dnbj: The shape functions' gradients at the quadrature points.

    Returns:
        A namespace: ``s_det_only``, the Jacobian's determinant as a stage; ``s_jac_only``, the
        geometry's Jacobian as a stage.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as _asm

    def s_jac_only(xe: "jax.Array", _d: "jax.Array" = dnbj) -> "jax.Array":
        return jnp.einsum("qni,nj->qij", _d, xe)

    def s_det_only(xe: "jax.Array", _d: "jax.Array" = dnbj) -> "jax.Array":
        return _asm.det3(jnp.einsum("qni,nj->qij", _d, xe))

    return types.SimpleNamespace(s_det_only=s_det_only, s_jac_only=s_jac_only)


def _contraction_stages(
    dnbj: "jax.Array",
    ffh: "float",
    n_gl: "float",
    nbj: "jax.Array",
    qwj: "jax.Array",
    rho_g: "float",
) -> "tuple[Callable[..., object], ...]":
    """The assembly contractions' stages: the viscosity, the stress, the weights and the whole.

    Args:
        dnbj: The shape functions' gradients at the quadrature points.
        ffh: The homotopy's flow-factor scale.
        n_gl: Glen's exponent.
        nbj: The shape functions at the quadrature points.
        qwj: The quadrature weights.
        rho_g: The ice's density times gravity.

    Returns:
        ``c_full``, the whole kernel as a stage; ``c_stress``, the stress contraction's stage;
        ``c_visc``, the viscosity contraction's stage; ``c_weights``, the weighted contraction's
        stage.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as _asm

    def c_visc(
        ue: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
        _n: "jax.Array" = nbj,
    ) -> tuple:
        ugrad, eps, mu = _asm.qp_strain_and_viscosity(ue, gg, fe, ke, _n, n_gl, ffh)
        return _n * gm[:, None], gg * gm[:, None, None], ugrad, eps, mu

    def c_stress(
        ue: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
        _n: "jax.Array" = nbj,
    ) -> tuple:
        ugrad, _eps, mu = _asm.qp_strain_and_viscosity(ue, gg, fe, ke, _n, n_gl, ffh)
        sgrad = jnp.einsum("n,qnd->qd", se, gg)
        return (
            _n * gm[:, None],
            gg * gm[:, None, None],
            2 * mu * (2 * ugrad[..., 0, 0] + ugrad[..., 1, 1]),
            2 * mu * (2 * ugrad[..., 1, 1] + ugrad[..., 0, 0]),
            mu * (ugrad[..., 1, 0] + ugrad[..., 0, 1]),
            mu * ugrad[..., 0, 2],
            mu * ugrad[..., 1, 2],
            rho_g * sgrad[..., 0],
            rho_g * sgrad[..., 1],
        )

    def c_full(
        ue: "jax.Array",
        xe: "jax.Array",
        se: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        gg: "jax.Array",
        gm: "jax.Array",
        _q: "jax.Array" = qwj,
        _n: "jax.Array" = nbj,
        _d: "jax.Array" = dnbj,
    ) -> "jax.Array":
        return _asm.volume_kernel(ue, xe, se, fe, ke, _q, _n, _d, n_gl, ffh, rho_g, geom=(gg, gm))

    def c_weights(gg: "jax.Array", gm: "jax.Array", _n: "jax.Array" = nbj) -> tuple:
        return _n * gm[:, None], gg * gm[:, None, None]

    return c_full, c_stress, c_visc, c_weights


def _probe_partition(
    banked: "dict",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    rank: "int",
) -> "None":
    """The element partition's imbalance predicted from the mesh alone, for each rank count.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        rank: This rank.
    """
    from jaxmali.solver.fo.solve import balanced_column_cut, element_ownership

    partition_rows = _partition_rows(grid, rank)
    for p_np in partition_rows.nps:
        uni = np.array(
            [
                partition_rows.n_cols // p_np + (1 if r < partition_rows.n_cols % p_np else 0)
                for r in range(p_np)
            ],
            dtype=np.int64,
        )
        cands = []
        for oname, omap in partition_rows.orders.items():
            ci = omap[partition_rows.col_idx]
            cands.append((f"{oname}/uniform", ci, uni))
            cands.append(
                (
                    f"{oname}/balanced",
                    ci,
                    balanced_column_cut(partition_rows.conn, ci, partition_rows.n_cols, p_np),
                )
            )
        for tag, ci, cp in cands:
            _o, _pm, _st, _h, inc = element_ownership(partition_rows.conn, ci, cp)
            cnt = np.array([i.size for i in inc], dtype=np.float64)
            owned = np.bincount(_o, minlength=p_np).astype(np.float64)
            ghost = 100.0 * (cnt.sum() - owned.sum()) / cnt.sum()
            if rank == 0:
                print(
                    f"  {p_np:4d} {tag:>17} {cnt.min():9.0f} {cnt.mean():9.0f} "
                    f"{cnt.max():9.0f} {cnt.max() / cnt.min():8.2f} "
                    f"{cnt.max() / cnt.mean():9.2f} {ghost:8.2f}",
                    flush=True,
                )
            partition_rows.rows.append((p_np, tag, cnt))
    mark("partition probe")
    if rank == 0:
        for p_np in partition_rows.nps:
            u = next(c for (n, t, c) in partition_rows.rows if n == p_np and t == "file/uniform")
            b = min(
                (c for (n, t, c) in partition_rows.rows if n == p_np and t != "file/uniform"),
                key=lambda c: c.max(),
            )
            bt = next(
                t
                for (n, t, c) in partition_rows.rows
                if n == p_np and t != "file/uniform" and c.max() == b.max()
            )
            # The pace is the slowest rank, so the speedup is max/max — not
            # the imbalance ratio, which would double-count the mean's move.
            print(
                f"  np={p_np:3d}  BEST is {bt}: slowest-rank work "
                f"{u.max():.0f} -> {b.max():.0f}"
                f"   SPEEDUP {u.max() / b.max():.3f}x"
                f"   (ideal-at-perfect-balance was {u.max() / u.mean():.3f}x)",
                flush=True,
            )
    for p_np, tag, cnt in partition_rows.rows:
        banked[f"part_{tag}_np{p_np}"] = cnt


def _partition_rows(
    grid: "FOGrid",
    rank: "int",
) -> "types.SimpleNamespace":
    """Each rank count's element partition, column-uniform and work-balanced, and its imbalance.

    Args:
        grid: The FO grid at the state.
        rank: This rank.

    Returns:
        A namespace: ``col_idx``, the column of each node; ``conn``, the elements' nodes;
        ``n_cols``, the column count; ``nps``, the rank counts; ``orders``, the column orders
        compared; ``rows``, the table's rows.
    """
    from jaxmali.solver.fo.solve import column_structure, spatial_column_order

    _n_if, n_cols, col_idx, _lev = column_structure(grid)
    conn = np.asarray(grid.conn)
    ne = int(conn.shape[0])
    nps = [int(x) for x in cast("str", _flag("--nps", "4,8,16,32")).split(",")]
    # The column order is a candidate, not a given. A contiguous rank slice of the file's order
    # is a geographic scatter, so the ghost set is enormous (57.28 % at AIS/np=16); a compact
    # curve makes it a patch whose ghost set is its perimeter.
    col_xy = np.asarray(grid.coords)[np.argsort(col_idx * _n_if + _lev)[::_n_if], :2]
    orders = {"file": np.arange(n_cols, dtype=np.int64)}
    for curve in ("morton", "hilbert"):
        new_of_old = np.empty(n_cols, dtype=np.int64)
        new_of_old[spatial_column_order(col_xy, curve=curve)] = np.arange(n_cols)
        orders[curve] = new_of_old
    if rank == 0:
        print(
            f"  MESH {ne} elements  {n_cols} columns  {_n_if} interfaces",
            flush=True,
        )
        print(
            f"  {'np':>4} {'order/cut':>17} {'min':>9} {'mean':>9} {'max':>9} "
            f"{'max/min':>8} {'max/mean':>9} {'ghost %':>8}",
            flush=True,
        )
    rows: "list[tuple]" = []
    return types.SimpleNamespace(
        col_idx=col_idx, conn=conn, n_cols=n_cols, nps=nps, orders=orders, rows=rows
    )


def _probe_assembly(
    banked: "dict",
    comm: "PETSc.Comm",
    ctx: "FOSolveContext",
    mark: "Callable[[str], None]",
    rank: "int",
) -> "None":
    """The CSR handoff to PETSc isolated: each fill route timed against the matrix's entries.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        comm: The solve context's communicator.
        ctx: The FO solve context on the case.
        mark: Records a phase's wall time under a name.
        rank: This rank.
    """
    petsc = ctx.petsc
    ip, ii = ctx.loc_indptr, ctx.loc_indices
    nnz_local = int(ii.size)
    rstart, rend = ctx.rstart, ctx.rend
    n = ctx.n_dofs
    rows_local = rend - rstart
    rng = np.random.default_rng(20260825)
    data = rng.standard_normal(nnz_local)
    reps = int(cast("str", _flag("--reps", "5")))

    # (1) the current path, on the context's own Mat
    _time_fills(
        banked,
        comm,
        ctx,
        data,
        ii,
        ip,
        mark,
        n,
        nnz_local,
        petsc,
        rank,
        rend,
        reps,
        rows_local,
        rstart,
    )


def _time_fills(
    banked: "dict",
    comm: "PETSc.Comm",
    ctx: "FOSolveContext",
    data: "np.ndarray",
    ii: "np.ndarray",
    ip: "np.ndarray",
    mark: "Callable[[str], None]",
    n: "int",
    nnz_local: "int",
    petsc: "types.ModuleType",
    rank: "int",
    rend: "int",
    reps: "int",
    rows_local: "int",
    rstart: "int",
) -> "None":
    """The CSR and the COO fill of the matrix timed and compared, and banked.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        comm: The solve context's communicator.
        ctx: The FO solve context on the case.
        data: The matrix's local values.
        ii: The matrix's local column indices.
        ip: The matrix's local row pointers.
        mark: Records a phase's wall time under a name.
        n: The matrix's global row count.
        nnz_local: The matrix's local nonzero count.
        petsc: petsc4py's PETSc module, initialised.
        rank: This rank.
        rend: The end of this rank's rows.
        reps: The repetitions timed.
        rows_local: This rank's row count.
        rstart: The start of this rank's rows.
    """
    import time as _t

    ctx.mat.setValuesCSR(ip, ii, data)
    ctx.mat.assemble()  # warm
    t_csr, t_asm = 0.0, 0.0
    for _ in range(reps):
        _a0 = _t.perf_counter()
        ctx.mat.setValuesCSR(ip, ii, data)
        _a1 = _t.perf_counter()
        ctx.mat.assemble()
        _a2 = _t.perf_counter()
        t_csr += _a1 - _a0
        t_asm += _a2 - _a1

    # (2) the COO path: routing precomputed once, then gather-add
    coo_i = np.repeat(np.arange(rstart, rend, dtype=np.int32), np.diff(ip)).astype(np.int32)
    coo_j = np.asarray(ii, dtype=np.int32)
    m2 = petsc.Mat().create(comm=comm)
    m2.setSizes(((rows_local, n), (rows_local, n)))
    m2.setType("aij")
    _p0 = _t.perf_counter()
    m2.setPreallocationCOO(coo_i, coo_j)
    t_prealloc = _t.perf_counter() - _p0
    m2.setValuesCOO(data)
    m2.assemble()  # warm
    t_coo, t_asm2 = 0.0, 0.0
    for _ in range(reps):
        _a0 = _t.perf_counter()
        m2.setValuesCOO(data)
        _a1 = _t.perf_counter()
        m2.assemble()
        _a2 = _t.perf_counter()
        t_coo += _a1 - _a0
        t_asm2 += _a2 - _a1
    same = bool(np.allclose(m2.getValuesCSR()[2], ctx.mat.getValuesCSR()[2]))
    m2.destroy()
    mark("assembly probe")
    if rank == 0:
        gb = nnz_local * 8 / 1e9
        print(f"  LOCAL nnz {nnz_local}  ({gb:.3f} GB of values)  rows {rows_local}", flush=True)
        print(
            f"  setValuesCSR  {t_csr / reps:8.4f} s/fill   assemble {t_asm / reps:8.4f} s"
            f"   TOTAL {(t_csr + t_asm) / reps:8.4f} s",
            flush=True,
        )
        print(
            f"  setValuesCOO  {t_coo / reps:8.4f} s/fill   assemble {t_asm2 / reps:8.4f} s"
            f"   TOTAL {(t_coo + t_asm2) / reps:8.4f} s"
            f"   (one-off setPreallocationCOO {t_prealloc:.3f} s)",
            flush=True,
        )
        sp = (t_csr + t_asm) / max(t_coo + t_asm2, 1e-12)
        print(f"  SPEEDUP {sp:.2f}x   values identical: {same}", flush=True)
        print(
            "  VERDICT: "
            + (
                "ROUTING — the per-entry lookup is the cost and the fixed pattern "
                "should pay it once"
                if sp > 2.0
                else "MEMORY TRAFFIC — the API is not the bottleneck; the remedy is "
                "fewer/bigger fills, not COO"
            ),
            flush=True,
        )
        print(
            f"  effective bandwidth: CSR {gb / (t_csr / reps):.2f} GB/s   "
            f"COO {gb / max(t_coo / reps, 1e-12):.2f} GB/s",
            flush=True,
        )
    banked.update(
        nnz_local=nnz_local,
        t_csr=t_csr / reps,
        t_asm=t_asm / reps,
        t_coo=t_coo / reps,
        t_asm2=t_asm2 / reps,
        t_prealloc=t_prealloc,
        same=same,
    )


def _probe_residual(
    banked: "dict",
    ctx: "FOSolveContext",
    dv: "np.ndarray | None",
    f0: "dict",
    fg: "FemGrid",
    grid: "FOGrid",
    mark: "Callable[[str], None]",
    n_nodes: "int",
    rank: "int",
    u0: "np.ndarray",
) -> "None":
    """Zero solves: the state installed, the residual evaluated and its norm reported.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        ctx: The FO solve context on the case.
        dv: The Dirichlet velocities, or None where the case has none.
        f0: The case's fields at the state, the Dirichlet values aside.
        fg: The finite-element grid.
        grid: The FO grid at the state.
        mark: Records a phase's wall time under a name.
        n_nodes: The grid's node count.
        rank: This rank.
        u0: The initial velocity per node [m/yr].
    """
    u, f_scaled = ctx.adopt(f0, u0, dirichlet_values=dv)
    mark("adopt (F at u0)")
    _u_cold, f_cold = ctx.adopt(f0, np.zeros((n_nodes, 2)), dirichlet_values=dv)
    mark("adopt (F at u=0)")
    if rank == 0:
        print(
            f"  ‖F(u0)‖₂/√n      {f_scaled:.6e}   (NOX tol {ctx.norm_f_scaled_tol:.1e})",
            flush=True,
        )
        print(f"  ‖F(u=0)‖₂/√n     {f_cold:.6e}   the u-INDEPENDENT scale", flush=True)
        print(
            f"  RATIO ‖F(u0)‖/‖F(0)‖  {f_scaled / max(f_cold, 1e-300):.6e}\n"
            "    A CONVERGED VELOCITY SHOULD DRIVE THIS TO ~0: at u = 0 the residual is\n"
            "    essentially the driving stress, and at a root the viscous and basal terms\n"
            "    cancel it. A ratio >= 1 means the point handed in is not a root of THIS\n"
            "    residual — i.e. the two models disagree at this state, with no Newton\n"
            "    path involved.",
            flush=True,
        )
    # The field, not just the norm. "A measuring test persists the underlying
    # arrays, not only the decision number" — and here the arrays are the next
    # question: a residual that concentrates on floating shelves indicts a
    # different term from one that concentrates on fast grounded streams.
    # `residual_gathered`, never `residual`: the local array is a partial sum
    # off this rank's own rows.
    f_nodal = ctx.residual_gathered(u)
    f_cold_nodal = ctx.residual_gathered(_u_cold)
    mark("gathered residual fields")
    if rank == 0:
        banked.update(
            f_nodal=f_nodal,
            f_cold_nodal=f_cold_nodal,
            u0=u0,
            node_cell=np.asarray(fg.node_cell),
            node_level=np.asarray(fg.node_level),
            coords=np.asarray(grid.coords),
            thickness=np.asarray(f0["thickness"]),
            surface=np.asarray(f0["surface"]),
            bed=np.asarray(f0["bed"]),
            mu=np.asarray(f0["mu"]),
        )
    banked.update(f_scaled=f_scaled, f_cold=f_cold, ratio=f_scaled / max(f_cold, 1e-300))


def _probe_linear(
    banked: "dict",
    ctx: "FOSolveContext",
    dv: "np.ndarray | None",
    f0: "dict",
    mark: "Callable[[str], None]",
    rank: "int",
    u0: "np.ndarray",
) -> "None":
    """One linear solve with no Newton loop: the tangent solve of J d = -F at the state.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        ctx: The FO solve context on the case.
        dv: The Dirichlet velocities, or None where the case has none.
        f0: The case's fields at the state, the Dirichlet values aside.
        mark: Records a phase's wall time under a name.
        rank: This rank.
        u0: The initial velocity per node [m/yr].
    """
    u, f_scaled = ctx.adopt(f0, u0, dirichlet_values=dv)
    mark("adopt (F at u0)")
    f_vec = ctx.residual(u)
    # ‖F‖ comes from PETSc, not from the host array, and the difference is not cosmetic. Under
    # element partitioning a rank's local residual array is correct only on that rank's own rows
    # — every other entry is a partial sum over the elements this rank happened to evaluate — so
    # `np.linalg.norm` over it is meaningless (`solve.py:__init__` records 0.5419 against a true
    # 6.9e-07 at np=4). Measured at np=16 on the production case: the host norm reads 8.23e+05
    # where the true global norm is 2.22e+06, a factor 2.70, and the true one matches the SNES
    # log's `SNES Function norm` to ten figures. `f_scaled` is PETSc's own reduction over owned
    # rows, so it is the one that can be compared with a SNES log. `tangent_solve` is
    # unaffected: it slices each rank's own rows out of `f_vec`, which is exactly where it is
    # correct.
    f_norm = f_scaled * np.sqrt(ctx.n_dofs)
    # `mode="one_ksp"`: the SNES's own GMRES, one pass, what a Newton step gets (the production
    # tangent runs the adjoint's FGMRES)
    d, rel_refined, reason = ctx.tangent_solve(-f_vec, u, mode="one_ksp")
    mark("tangent_solve (J d = -F)")
    trace = list(ctx.last_refine_trace)
    passes: list[Any] = list(ctx.last_transpose_ksp_passes)
    rel_raw = trace[0]
    if rank == 0:
        # The bands are the gate's, measured on mismip8km cold: 3.574e-06
        # healthy against 9.735e-01 for a deliberately crippled KSP
        # (tests/petsc/test_fo_convergence_probe.py).
        small = rel_raw <= 1.0e-4
        print(
            f"  RESIDUAL  ‖F(u0)‖₂ {f_norm:.6e} (PETSc reduction)   "
            f"‖F‖₂/√n {f_scaled:.6e}  "
            f"(NOX tol {ctx.norm_f_scaled_tol:.1e})",
            flush=True,
        )
        print(
            f"  ‖J d + F‖/‖F‖  RAW KSP SOLVE (what SNES's Newton step gets): "
            f"{rel_raw:.6e}   KSP its {passes[0]}  reason {reason}",
            flush=True,
        )
        print(
            f"    after {len(trace)} refinement pass(es): {rel_refined:.6e}   "
            f"trace {['%.3e' % t for t in trace]}   passes {passes}",
            flush=True,
        )
        print(f"    |d|_max {np.abs(d).max():.6e} m/yr", flush=True)
        print(
            "  VERDICT: "
            + (
                "SMALL -> J and the solve are CONSISTENT; the true Newton direction is "
                "bad, so the remedy is the STARTING POINT (continuation / the file's "
                "velocity), NOT the linear algebra"
                if small
                else "LARGE -> the raw KSP did NOT deliver -J⁻¹F; the remedy is the "
                "PRECONDITIONER or the assembly, and no continuation helps"
            ),
            flush=True,
        )
    banked.update(
        f_norm=f_norm,
        f_scaled=f_scaled,
        rel_raw=rel_raw,
        rel_refined=rel_refined,
        ksp_reason=reason,
        refine_trace=np.array(trace),
        ksp_passes=np.array(passes),
        d_max=float(np.abs(d).max()),
    )


def _probe_newton(
    banked: "dict",
    comm: "PETSc.Comm",
    ctx: "FOSolveContext",
    dv: "np.ndarray | None",
    f0: "dict",
    mark: "Callable[[str], None]",
    petsc_mod: "types.ModuleType",
    rank: "int",
    size: "int",
    u0: "np.ndarray",
) -> "None":
    """The Newton solve from the state, timed, its iterations and residual history banked.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        comm: The solve context's communicator.
        ctx: The FO solve context on the case.
        dv: The Dirichlet velocities, or None where the case has none.
        f0: The case's fields at the state, the Dirichlet values aside.
        mark: Records a phase's wall time under a name.
        petsc_mod: petsc4py's PETSc module, initialised.
        rank: This rank.
        size: The world's rank count.
        u0: The initial velocity per node [m/yr].
    """
    t = time.time()
    res = ctx.solve(f0, u0, dirichlet_values=dv)
    wall = time.time() - t
    mark("solve")
    if rank == 0:
        print(
            f"  NEWTON  converged={res.converged} reason={res.reason} "
            f"newton={res.newton_iterations} ksp={res.ksp_iterations} "
            f"ksp/newton={res.ksp_iterations / max(res.newton_iterations, 1):.1f}",
            flush=True,
        )
        print(
            f"  ‖F(u*)‖₂/√n {res.f_norm_scaled:.6e}  (NOX tol "
            f"{ctx.norm_f_scaled_tol:.1e})   wall {wall:.2f}s  "
            f"{wall / max(res.newton_iterations, 1):.2f}s/newton",
            flush=True,
        )
        print(f"    |u*|_max {np.abs(res.u).max():.6e} m/yr", flush=True)
    # Per-rank timings, gathered — the split that a rank-0 table cannot make.
    # `jacobian_setvalues` reads 15.346 s/Newton at AIS while the operation it
    # brackets (setValuesCSR + assemble) measures 0.0448 s/fill by direct probe
    # — a factor of 343, i.e. ~4111 calls over 12 Newton steps, which is
    # impossible for a once-per-Newton fill. The remaining candidate is that
    # `assemble()` is collective and absorbs the element partition's load
    # imbalance: a rank that finished its JAX kernels early waits there.
    #   large spread across ranks, anti-correlated with jacobian_blocks
    #        -> Synchronisation. The target is load balance, not the CSR API.
    #   uniform across ranks at ~0.045 s/fill
    #        -> the tick really is CSR work and the direct probe is wrong.
    _bank_timings(banked, comm, petsc_mod, rank, res, size, wall)


def _bank_timings(
    banked: "dict",
    comm: "PETSc.Comm",
    petsc_mod: "types.ModuleType",
    rank: "int",
    res: "FOSolveResult",
    size: "int",
    wall: "float",
) -> "None":
    """The solve's per-phase timings gathered over the ranks, printed and banked.

    Args:
        banked: The run's banked arrays, which the probe adds to.
        comm: The solve context's communicator.
        petsc_mod: petsc4py's PETSc module, initialised.
        rank: This rank.
        res: The solve's result.
        size: The world's rank count.
        wall: The solve's wall time [s].
    """
    keys = sorted(res.timings)
    per = np.array([res.timings[k][0] for k in keys])
    calls = np.array([res.timings[k][1] for k in keys])
    nper = len(keys)
    tv = petsc_mod.Vec().createMPI((nper, nper * size), comm=comm)
    tv.setValues([nper * rank + i for i in range(nper)], per.tolist())
    tv.assemble()
    sct, tall = petsc_mod.Scatter.toAll(tv)
    sct.scatter(tv, tall, mode="forward")
    per_rank = tall.getArray(readonly=True).reshape(size, nper).copy()
    if rank == 0:
        print(f"\n  PER-RANK TIMINGS (s, whole solve), {size} ranks", flush=True)
        print(f"  {'phase':24s} {'min':>9s} {'median':>9s} {'max':>9s} {'spread':>9s}", flush=True)
        for i, k in enumerate(keys):
            col = per_rank[:, i]
            sp = (col.max() - col.min()) / max(col.max(), 1e-12)
            print(
                f"  {k:24s} {col.min():9.2f} {np.median(col):9.2f} {col.max():9.2f} "
                f"{100 * sp:8.1f}%",
                flush=True,
            )
        jb = per_rank[:, keys.index("jacobian_blocks")]
        sv = per_rank[:, keys.index("jacobian_setvalues")]
        r = float(np.corrcoef(jb, sv)[0, 1]) if jb.std() > 0 else float("nan")
        print(f"\n  corr(jacobian_blocks, jacobian_setvalues) across ranks = {r:+.3f}", flush=True)
        print(
            "  VERDICT: "
            + (
                "SYNCHRONISATION — the fast ranks wait at the collective assemble; "
                "the target is LOAD BALANCE, not the CSR API"
                if r < -0.5
                else "NOT a simple wait-at-collective — the spread does not anti-correlate"
            ),
            flush=True,
        )
    banked.update(
        per_rank_timings=per_rank,
        timing_calls=calls,
        u_star=res.u,
        converged=res.converged,
        reason=res.reason,
        newton=res.newton_iterations,
        ksp=res.ksp_iterations,
        f_norm_scaled=res.f_norm_scaled,
        wall=wall,
        timing_keys=np.array(sorted(res.timings)),
        timing_secs=np.array([res.timings[k][0] for k in sorted(res.timings)]),
    )


def _reset_hwm() -> float:
    """Return the process's peak RSS (MB) to its current RSS, and report it.

    TWO steps, and both are needed. `malloc_trim` makes `free` actually return the pages, so the
    next phase's allocation is new resident memory rather than a reuse of resident-but-free heap —
    without it the same call measured 0.2693 -> 0.1071 -> 0.1360 -> 0.0838 GiB on four repeats, i.e.
    the first reading is the only honest one. clear_refs then lowers `mm->hiwater_rss` to the
    current RSS so `VmHWM` measures this phase.
    """
    import ctypes

    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass
    return _hwm_mb()


def _hwm_mb() -> float:
    from jaxmali.solver.fo.solve import vm_hwm_mb

    return vm_hwm_mb()


def _patternmem(grid: "FOGrid", nps: list) -> int:
    """The CSR pattern build's per-rank peak, at any rank count, 0 solves.

    **The question**: does the pattern build's memory divide with rank count? A build in which every
    rank builds the whole mesh's pattern and keeps its own rows does not: on the production case it
    peaks at **5296.5 MB** from a base of 528.7 (delta 4767.7 MB, 16.52 s) for a retained product of
    669.8 MB, the same at np=8/16/32 within 1.5 %, so at np=16 76 of 85 GB go to computing one thing
    sixteen times, and it sets the model's rank ceiling.

    **Why one process is a measurement and not a simulation.** The build is a pure function of
    ``(grid, own_node, elems, basal_sel)`` — no communication, no rank-dependent state — so the
    arrays rank r allocates are exactly the arrays this process allocates when handed rank r's sets.
    What one process cannot see is contention, and this probe reports no wall-clock ratio for that
    reason. Anchored against the real thing: `test_fo_scaling.py`'s MPI sweep reads 119.6 / 59.9 /
    30.0 / 17.7 MB at np=1/2/4/8 on mismip8km.

    **The worst rank, not rank 0.** Rank 0 owns every element touching a rank-0 column (`owner` is
    `el_ranks.min(axis=1)`), so it has no ghosts and is the cheapest rank at every count — reporting
    it would understate the peak that actually has to fit.

    **Descending np, then the control**, because `VmHWM` is monotone: measuring the full mesh first
    would leave every later reading at 0. Each phase resets the high-water with `malloc_trim` +
    clear_refs (see :func:`_reset_hwm`).

    Args:
        grid: The FO grid.
        nps: The rank counts measured.

    Returns:
        0 on completion.
    """
    import time

    from jaxmali.solver.fo.jacobian import build_fo_jacobian

    pattern_columns = _pattern_columns(grid)
    for P in sorted(nps, reverse=True):
        incident, keep_basal, own_node, owned, worst = _rank_sets(
            P, pattern_columns.col_idx, grid, pattern_columns.n_cols
        )
        base = _reset_hwm()
        t0 = time.perf_counter()
        jac = build_fo_jacobian(grid, own_node=own_node, elems=incident, basal_sel=keep_basal)
        wall = time.perf_counter() - t0
        peak = _hwm_mb()
        retained = (
            jac.indptr.nbytes + jac.indices.nbytes + jac.pos_volume.nbytes + jac.pos_basal.nbytes
        ) / 1048576.0
        pattern_columns.rows.append(
            (
                P,
                worst,
                int(incident.size),
                1.0 - owned.size / max(incident.size, 1),
                int(jac.indices.size),
                retained,
                base,
                peak,
                peak - base,
                wall,
            )
        )
        print(
            f"  {P:>4} {worst:>10} {incident.size:>10} "
            f"{100 * (1 - owned.size / max(incident.size, 1)):>8.2f} {jac.indices.size:>12} "
            f"{retained:>12.2f} {base:>9.1f} {peak:>9.1f} {peak - base:>9.1f} {wall:>7.2f}",
            flush=True,
        )
        del jac, own_node, incident, owned, keep_basal

    # The control, last: the unrestricted entry point, the shape every rank paid before the build
    # was restricted to its own rows. Not an injection: it is `build_fo_jacobian(grid)`, still what
    # every gate outside `FOSolveContext` calls.
    base = _reset_hwm()
    t0 = time.perf_counter()
    full = build_fo_jacobian(grid)
    wall = time.perf_counter() - t0
    peak = _hwm_mb()
    retained = (
        full.indptr.nbytes + full.indices.nbytes + full.pos_volume.nbytes + full.pos_basal.nbytes
    ) / 1048576.0
    print(
        f"  {'FULL':>4} {'(control)':>10} {pattern_columns.ne:>10} {0.0:>8.2f} "
        f"{full.indices.size:>12} {retained:>12.2f} {base:>9.1f} {peak:>9.1f} {peak - base:>9.1f} "
        f"{wall:>7.2f}",
        flush=True,
    )
    r1 = next((r for r in pattern_columns.rows if r[0] == 1), None)
    if r1 is not None:
        print(
            "\n  DIVISION: np=1 rise "
            f"{r1[8]:.1f} MB -> "
            + "  ".join(
                f"np={r[0]}: {r[8]:.1f} MB ({r1[8] / max(r[8], 1e-9):.2f}x)"
                for r in sorted(pattern_columns.rows)
                if r[0] > 1
            ),
            flush=True,
        )
        print(
            f"  CONTROL (full mesh, every rank pays it): {peak - base:.1f} MB — "
            f"{(peak - base) / max(pattern_columns.rows[0][8], 1e-9):.2f}x the "
            f"np={pattern_columns.rows[0][0]} rank's",
            flush=True,
        )
    return 0


def _pattern_columns(
    grid: "FOGrid",
) -> "types.SimpleNamespace":
    """The columns in their spatial order, and the elements' rows.

    Args:
        grid: The FO grid.

    Returns:
        A namespace: ``col_idx``, the column of each node; ``n_cols``, the column count; ``ne``, the
        element count; ``rows``, the table's rows.
    """
    import numpy as np

    from jaxmali.solver.fo.solve import column_structure, spatial_column_order

    n_if, n_cols, col_idx, lev = column_structure(grid)
    # The production column order. `column_structure` returns the file order and
    # `FOSolveContext` permutes it; three places in this repo have had to be
    # corrected for asking the file order and reporting a partition nothing ships.
    col_first0 = np.argsort(col_idx * n_if + lev)[::n_if]
    new_of_old = np.empty(n_cols, dtype=np.int64)
    new_of_old[spatial_column_order(np.asarray(grid.coords)[col_first0, :2])] = np.arange(n_cols)
    col_idx = new_of_old[col_idx]
    ne = int(np.asarray(grid.conn).shape[0])
    print(
        f"  MESH {ne} elements  {n_cols} columns  {n_if} interfaces  "
        f"{2 * int(np.asarray(grid.coords).shape[0])} dofs",
        flush=True,
    )
    print(
        f"  {'np':>4} {'worst rank':>10} {'incident':>10} {'ghost %':>8} {'nnz':>12} "
        f"{'retained MB':>12} {'base MB':>9} {'peak MB':>9} {'RISE MB':>9} {'s':>7}",
        flush=True,
    )
    rows: "list[tuple]" = []
    return types.SimpleNamespace(col_idx=col_idx, n_cols=n_cols, ne=ne, rows=rows)


def _rank_sets(
    P: "int",
    col_idx: "np.ndarray",
    grid: "FOGrid",
    n_cols: "int",
) -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]":
    """The worst rank's owned and incident elements and nodes at one rank count.

    Args:
        P: The rank count.
        col_idx: The column of each node.
        grid: The FO grid.
        n_cols: The column count.

    Returns:
        ``incident``, the elements incident to the worst rank's nodes; ``keep_basal``, the basal
        faces the worst rank keeps; ``own_node``, the nodes the worst rank owns; ``owned``, the
        elements the worst rank owns; ``worst``, the worst-loaded rank.
    """
    import numpy as np

    from jaxmali.solver.fo.assembly import subset_elements
    from jaxmali.solver.fo.solve import element_ownership_for_rank

    cols_per = [n_cols // P + (1 if r < n_cols % P else 0) for r in range(P)]
    col_start = np.concatenate([[0], np.cumsum(cols_per)])
    sets = [
        element_ownership_for_rank(grid.conn, col_idx, cast("np.ndarray", cols_per), r)
        for r in range(P)
    ]
    worst = int(np.argmax([s[1].size for s in sets]))
    owned, incident, _halo = sets[worst]
    _lg, _lf, keep_basal, _kl = subset_elements(grid, {}, incident)
    own_node = (col_idx >= col_start[worst]) & (col_idx < col_start[worst + 1])
    del sets, _lg, _lf
    return incident, keep_basal, own_node, owned, worst


def _heatmem(
    static: "FOStatic",
    grid: "FOGrid",
    ffields: dict,
    fg: "FemGrid",
    template: str,
    mark: "Callable[[str], None]",
) -> int:
    """Where the thermal step's ~10 GB/rank transient lives. 0 solves.

    The anomaly. Enabling the thermal process moved the AIS per-rank peak from ~6 GB to 15-17.7 GiB:
    a periodic spike, once per step, not a leak, and enough to OOM-kill an np=16 arm. The
    dissipation path runs batched (`DISSIPATION_BLOCK`), so an unattributed 10 GB allocated and
    freed every step is very likely costing wall clock too.

    The method is `tests/petsc/test_fo_memory.py`'s, reused rather than reinvented: the high-water
    mark is process-lifetime, so it is reset between phases by writing "5" to
    `/proc/self/clear_refs` (which clears `mm->hiwater_rss`, read back as `VmHWM`). Each phase
    therefore reports its own peak, not the largest that came before: the same trap as timing a tier
    from inside it. The reset is checked: a phase whose post-reset baseline exceeds the previous
    phase's peak is reported as a failed reset, its deltas not attributable.

    Only shipping entry points are measured (`fo_dissipation_elements` and
    `FOBackend.heating_from_nodes`), so nothing here re-implements the path it is attributing, and
    "everything else in heating" is their difference rather than a separate transcription.

    The velocity is the file's. A memory footprint is shape-determined, and using the file's `u`
    keeps this at 0 solves; it is stated rather than implied because a physically-converged `u`
    would not change the allocation.

    Args:
        static: The FO head's static.
        grid: The FO grid.
        ffields: The FO fields per node.
        fg: The FEM grid.
        template: The template directory.
        mark: The phase clock's mark.

    Returns:
        0 on completion.
    """
    import json
    import resource

    import numpy as np

    from jaxmali.solver.fo.assembly import DISSIPATION_BLOCK
    from jaxmali.solver.fo.solve import column_structure

    def peak_gb() -> float:
        # `VmHWM`, not `ru_maxrss`: `getrusage` returns the max of the task's inherited rusage
        # accumulator and `mm->hiwater_rss`, and clear_refs lowers only the second, so in a child
        # of a fatter parent every delta reads 0. Measured: a child of a 1.701 GB parent reports
        # `ru_maxrss` 1.701 GB after clear_refs and after allocating 0.19 GB, while `VmHWM` reads
        # 0.025 -> 0.212. The probe's own banked numbers do not move: it is launched directly, so
        # its parent is small and the two agree to the page.
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1048576.0
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0

    def reset() -> float:
        try:
            with open("/proc/self/clear_refs", "w") as f:
                f.write("5")
        except OSError:
            pass
        return peak_gb()

    n_el = int(np.asarray(grid.conn).shape[0])
    _n_if, n_cols, _ci, _lv = column_structure(grid)
    print(
        f"\n  ELEMENTS {n_el}  COLUMNS {n_cols}  block {DISSIPATION_BLOCK}"
        f"  -> {-(-n_el // DISSIPATION_BLOCK)} blocks (ALWAYS batched:"
        f" the threshold and the un-batched branch are deleted)",
        flush=True,
    )
    # Walked is the owned set: the dissipation path is partitioned, so a rank walks the elements it
    # owns, and the count is asked of the real ownership map (`element_ownership_for_rank`) rather
    # than approximated as `n_el // p_np`, so the ratio is the one the code produces rather than an
    # even split. The block count above is the global one; each rank's own count sets its blocks,
    # printed per rank count below.
    heat_phases = _heat_phases(
        _ci, _lv, _n_if, ffields, fg, grid, n_cols, n_el, peak_gb, reset, static, template
    )

    # ---- Where inside the kernel, and the batch sweep says it is not the block.
    # 160000 -> 8000 (5 -> 90 blocks) moved the peak 9.121 -> 9.099 GiB: flat.
    # So the allocation is not one block's QP temporaries; it is something sized
    # by the whole element set and computed outside `lax.map`. The only such
    # thing in `fo_dissipation_elements` is `flow_factor_el`, which builds
    # `jac = einsum("qni,enj->eqij", dnb, xc)` — (n_elems, n_qp, 3, 3) — plus
    # `det`, `wdet` and `z_q` over every element at once, then passes the result
    # into the batched loop. This splits the kernel at that line.
    import jaxmali.solver.fo.assembly as _asm

    _heat_kernel_phase(ffields, grid, n_el, heat_phases.phase)

    # Now that the flow factor is inside the block, the batch size controls the
    # peak — which it demonstrably did not before (160000 -> 8000 moved it
    # 9.121 -> 9.099 GiB, flat). This re-prices the knob against the fix.
    sweep = [int(x) for x in str(_flag("--batches", "160000,80000,40000,20000")).split(",")]
    print("\n  BATCH SWEEP, POST-FIX", flush=True)
    _orig = _asm.DISSIPATION_BLOCK
    try:
        for b in sweep:
            _asm.DISSIPATION_BLOCK = b
            nb = -(-n_el // b) if n_el > b else 1
            heat_phases.phase(
                f"  dissipation @ block {b} ({nb} blocks)",
                lambda: _asm.fo_dissipation_elements(
                    heat_phases.u0, grid, ffields, dirichlet_values=ffields.get("dirichlet_values")
                ),
            )
    finally:
        _asm.DISSIPATION_BLOCK = _orig
    mark("heatmem probe")
    # The reset's own control: if clear_refs silently failed, later baselines
    # would inherit earlier peaks and every delta below the first would be junk.
    for i in range(1, len(heat_phases.rows)):
        if heat_phases.rows[i][1] > heat_phases.rows[i - 1][2] + 1e-6:
            print(
                f"  !! clear_refs RESET FAILED before {heat_phases.rows[i][0]}: baseline "
                f"{heat_phases.rows[i][1]:.3f} exceeds the previous phase's peak "
                f"{heat_phases.rows[i - 1][2]:.3f} "
                "— these deltas are not attributable",
                flush=True,
            )
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "heatmem_probe.json"), "w") as fh:
        json.dump(
            {
                "template": template,
                "n_elements": n_el,
                "n_columns": n_cols,
                "dissipation_block": DISSIPATION_BLOCK,
                "phases": [
                    {"name": n, "baseline_gb": b, "peak_gb": p, "delta_gb": d, "wall_s": w}
                    for n, b, p, d, w in heat_phases.rows
                ],
            },
            fh,
            indent=2,
        )
    print(f"  banked -> {art}/heatmem_probe.json", flush=True)
    return 0


def _heat_phases(
    _ci: "np.ndarray",
    _lv: "np.ndarray",
    _n_if: "int",
    ffields: "dict",
    fg: "FemGrid",
    grid: "FOGrid",
    n_cols: "int",
    n_el: "int",
    peak_gb: "Callable[[], float]",
    reset: "Callable[[], float]",
    static: "FOStatic",
    template: "str",
) -> "types.SimpleNamespace":
    """The dissipation's phases, each run with its peak memory measured.

    Args:
        _ci: The column of each node.
        _lv: The level of each node.
        _n_if: The number of interfaces in a column.
        ffields: The FO fields per node.
        fg: The FEM grid.
        grid: The FO grid.
        n_cols: The column count.
        n_el: The grid's element count.
        peak_gb: Reads the process's peak resident memory [GB].
        reset: Resets the peak memory's counter and reads it [GB].
        static: The FO head's static.
        template: The template directory.

    Returns:
        A namespace: ``phase``, Runs one phase and records its wall time and peak memory; ``rows``,
        the table's rows; ``u0``, the initial velocity per node [m/yr].
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.solver.factory import derivative_pc_for_case
    from jaxmali.solver.fo.assembly import (
        DISSIPATION_BLOCK,
        fo_dissipation_elements,
        fo_file_velocity,
    )
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import element_ownership_for_rank as _eofr
    from jaxmali.solver.fo.solve import spatial_column_order as _sco

    # The production column order, not the file's: `column_structure` returns the file order and
    # `FOSolveContext` permutes it (`spatial_column_order`). Asking the file order here reports
    # np=16 owning 68,375 elements where the shipped context owns ~44,900: the min-rank owner rule
    # skews hard when a contiguous rank slice is a geographic scatter, the defect class of the file
    # order's 57.28 % ghost set.
    _cf0 = np.argsort(_ci * _n_if + _lv)[::_n_if]
    _new_of_old = np.empty(n_cols, dtype=np.int64)
    _new_of_old[_sco(np.asarray(grid.coords)[_cf0, :2])] = np.arange(n_cols)
    _cip = _new_of_old[_ci]
    for p_np in (1, 4, 16):
        _cp = np.array(
            [n_cols // p_np + (1 if r < n_cols % p_np else 0) for r in range(p_np)],
            dtype=np.int64,
        )
        _own = _eofr(grid.conn, _cip, _cp, 0)[0].size
        print(
            f"    at np={p_np:2d}: this rank OWNS {_own} elements and the dissipation "
            f"path walks {_own} — {n_el / max(_own, 1):.1f}x fewer than the mesh; "
            f"{-(-_own // DISSIPATION_BLOCK)} blocks",
            flush=True,
        )

    be = FOBackend(template, derivative_pc=derivative_pc_for_case(template))
    be.static = static
    u0 = jnp.asarray(fo_file_velocity(static, fg))
    rows = []

    def phase(name: str, fn: "Callable[[], object]") -> object:
        # Wall beside the peak. The dissipation path is always batched, so the block size is its one
        # knob, and it trades peak against scan overhead: a sweep that reports one without the other
        # cannot choose. The production case is 36 blocks at 20,000 against 5 at 160,000.
        import time as _pt

        base = reset()
        _t0 = _pt.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        wall = _pt.perf_counter() - _t0
        pk = peak_gb()
        rows.append((name, base, pk, pk - base, wall))
        print(
            f"    {name:<34} baseline {base:7.3f}  peak {pk:7.3f}  DELTA {pk - base:7.3f} GiB"
            f"  wall {wall:7.3f} s",
            flush=True,
        )
        return out

    print("\n  PHASES (ru_maxrss, clear_refs-reset between)", flush=True)
    diss = phase(
        "fo_dissipation_elements",
        lambda: fo_dissipation_elements(
            u0, grid, ffields, dirichlet_values=ffields.get("dirichlet_values")
        ),
    )
    del diss
    phase("heating_from_nodes (whole)", lambda: be.heating_from_nodes(u0, grid, ffields, fg))
    # The ordering control, and it reconciles two readings that otherwise sit side by side
    # unexplained. The high-water after a clear_refs reset counts new resident pages, not
    # allocation size, so every phase after the first satisfies part of its allocation out of the
    # freed-but-resident heap its predecessors left behind. Measured on mismipplus 8 km at 0 solves,
    # the same call four times in the probe's own order: 0.2693 -> (heating_from_nodes) 0.1071 ->
    # 0.1360 -> 0.0838 GiB. That is why `heating_from_nodes` reads BELOW the callee it wraps (1.453
    # against 2.223) and why the batch sweep's `20000 -> 1.142` sits below the same block size's
    # 2.223: they are warm re-readings of one allocation, not smaller allocations. The first reading
    # is the number to cite; every later one is a lower bound. This phase makes the artefact visible
    # in the probe's own output.
    phase(
        "fo_dissipation_elements (REPEAT)",
        lambda: fo_dissipation_elements(
            u0, grid, ffields, dirichlet_values=ffields.get("dirichlet_values")
        ),
    )
    return types.SimpleNamespace(phase=phase, rows=rows, u0=u0)


def _heat_kernel_phase(
    ffields: "dict",
    grid: "FOGrid",
    n_el: "int",
    phase: "Callable[[str, Callable[[], object]], object]",
) -> "None":
    """The dissipation kernel at the quadrature points, run as one phase.

    Args:
        ffields: The FO fields per node.
        grid: The FO grid.
        n_el: The grid's element count.
        phase: Runs one phase and records its wall time and peak memory.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    import jaxmali.solver.fo.assembly as _asm

    qw, nb, dnb = _asm.VOLUME_RULES[grid.cub_vert_deg]
    n_qp = int(np.asarray(qw).size)
    conn_a = jnp.asarray(grid.conn)
    coords_a = jnp.asarray(grid.coords)
    print(
        f"\n  KERNEL SPLIT  cub_vert_deg {grid.cub_vert_deg}  n_qp {n_qp}  "
        f"flow_rate_type {grid.flow_rate_type!r}\n"
        f"    jac alone is (n_elems, n_qp, 3, 3) = "
        f"{n_el * n_qp * 9 * 8 / 2**30:.3f} GiB",
        flush=True,
    )
    xc_a = coords_a[conn_a]
    s_n_a = jnp.asarray(ffields["surface"])
    phase(
        "flow_factor_el (OUTSIDE lax.map)",
        lambda: _asm.flow_factor_el(grid, ffields, xc_a, s_n_a, conn_a),
    )
    ff = _asm.flow_factor_el(grid, ffields, xc_a, s_n_a, conn_a)
    ff = jax.block_until_ready(ff)


if __name__ == "__main__":
    raise SystemExit(main())
