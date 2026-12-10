"""The FO forward worker at np > 1, run under the pinned mpiexec, the petsc4py build's own MPI.

    $PETSC_DIR/bin/mpiexec -n 4 python tests/harness/fo_np4_worker.py <bank_dir> <out.npz>
    $PETSC_DIR/bin/mpiexec -n 4 python tests/harness/fo_np4_worker.py <template_dir> <out.npz>
        --config <name> [--dissipation-block N] [--full-pattern]

Every rank builds the same grid deterministically (the construction is a pure function of the bank)
and enters one FOSolveContext on COMM_WORLD; PETSc distributes the rows. Rank 0 writes u*, both
linear directions at u* (the adjoint's transpose solve and the tangent-linear's forward solve, the
rank-sensitive half of the gradient; the dJ/dtheta sweep after them is pure JAX and replicated,
hence identical on every rank by construction), the counts, and the split-and-communication coverage
the gate asserts: owned rows per rank (> 0 everywhere or the decomposition is fake), per-rank
off-diagonal nnz (> 0 everywhere or no rank ever communicates: one rank holding everything proves
nothing), and the per-rank row range against the line size, so the gate can check the
column-partitioning precondition (every vertical line wholly owned by one rank) rather than trust
it.

It reports the element partition's own coverage too: per rank the owned element count (a partition
of unity, summing to the mesh), the ghost count (elements it also evaluates because they touch a
column it owns: the redundancy that buys a bitwise reduction without an exchange), and peak RSS.
"""

import sys
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.solve import FOSolveContext


def _options() -> types.SimpleNamespace:
    """The worker's command line.

    Returns:
        ``bank_dir`` and ``out_path``, the input and the npz; ``config_name``, the named
        configuration a template runs under, or None for a bank; ``diss_block``, the dissipation
        kernel's block size, or None for its default; and ``full_pattern``, whether every rank
        builds the whole mesh's pattern.
    """
    bank_dir, out_path = sys.argv[1], sys.argv[2]
    # Two input kinds, one worker. A bank is an Albany dump bundle: it carries `rhs_map-000.mm` and
    # `sol-000.mm`, which give the entry-identity comparison its gids and its warm start. A template
    # is a case directory (`landice_grid.nc` + deck + namelist) and has neither, so it starts cold.
    # The production case is a template. The two kinds are a branch here rather than two launchers,
    # so the rank split is written once.
    #
    #   bank:     fo_np4_worker.py <bank_dir> <out.npz>
    #   template: fo_np4_worker.py <template_dir> <out.npz> --config <name>
    #
    # `--config` names a file (`configs/<name>.jaxmali`) and is required for a template: the
    # production case carries no `namelist.jaxmali`, so an unselected run resolves to the resolver's
    # defaults (glp='cut', not MALI's kernel), and a comparison against MALI would then measure the
    # mode, not the seam.
    config_name = None
    if "--config" in sys.argv:
        config_name = sys.argv[sys.argv.index("--config") + 1]
    # `--dissipation-block N` sets `DISSIPATION_BLOCK`. There is no threshold: the dissipation
    # kernel always batches, so the only knob is the block size, and the only question it answers is
    # how the peak and the wall trade against it.
    diss_block = None
    if "--dissipation-block" in sys.argv:
        diss_block = int(sys.argv[sys.argv.index("--dissipation-block") + 1])
    # `--full-pattern` is the unrestricted shape: every rank builds the whole mesh's CSR pattern and
    # keeps its own rows. It is the memory law's negative control, and a flag rather than a source
    # edit, so the shape the run built is reported (`pattern_restricted_per_rank`) and the
    # injection's landing is structural rather than read from a patched file.
    full_pattern = "--full-pattern" in sys.argv
    return types.SimpleNamespace(
        bank_dir=bank_dir,
        out_path=out_path,
        config_name=config_name,
        diss_block=diss_block,
        full_pattern=full_pattern,
    )


def _inputs(opts: types.SimpleNamespace, _mark: Callable[[str], None]) -> types.SimpleNamespace:
    """The grid and the solve's fields, from a template's case or from a bank.

    Args:
        opts: The command line (`_options`).
        _mark: Stamps a phase boundary.

    Returns:
        ``grid`` and ``fields``; ``dv``, the Dirichlet values, and ``f0``, the fields without them;
        and ``u0``, the bank's Albany solution as the warm start, or None for a template.
    """
    import os

    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.mali import dofmap as dm

    if opts.config_name is not None:
        from jaxmali.reference import named_config_modes
        from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static

        _mark("imports")
        static = apply_fo_modes(fo_static(opts.bank_dir), named_config_modes(opts.config_name))
        _mark("fo_static")
        grid, fields, _fg = cast(
            "tuple", fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
        )
        _mark("fo_grid_at_state")
        dv = fields.get("dirichlet_values")
        f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
        u0 = None  # cold: a template has no banked Albany solution to start from
    else:
        grid, fields = fo_grid_from_bank(opts.bank_dir)
        dv = fields.get("dirichlet_values")
        f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
        gids = np.asarray(dm.read_mm_array(os.path.join(opts.bank_dir, "rhs_map-000.mm")))[
            0::2
        ].astype(np.int64)
        gpos = {g: i for i, g in enumerate(gids)}
        idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
        idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
        sol0 = np.asarray(dm.read_mm_array(os.path.join(opts.bank_dir, "sol-000.mm")))
        u0 = np.stack([sol0[idx0], sol0[idx1]], 1)
    return types.SimpleNamespace(grid=grid, fields=fields, dv=dv, f0=f0, u0=u0)


def _context(
    inp: types.SimpleNamespace, opts: types.SimpleNamespace
) -> tuple["FOSolveContext", float, float, float | None]:
    """The rank's FO solve context, and the peak-memory bracket around its pattern build.

    Args:
        inp: The grid and fields (`_inputs`).
        opts: The command line (`_options`).

    Returns:
        The context; the peak before the pattern work and after the context exists, in MB; and the
        control's own full-mesh build's rise, or None when the context builds its pattern.
    """
    from jaxmali.solver.factory import derivative_pc_for_case
    from jaxmali.solver.fo.solve import FOSolveContext, vm_hwm_mb

    # The monitors go on before the context, because the constructor reads the options database
    # (`_build_petsc_operator`'s `snes.setFromOptions()`), and they need the context's options
    # prefix (the SNES's `setOptionsPrefix` there): a bare `-snes_monitor` in the global database
    # comes back "option left unused". The context already takes a `petsc_options` dict and scopes
    # it. The control path hands the context a full-mesh pattern: `FOSolveContext` already accepts
    # `jac=` and already slices a full-frame one to the rank's elements, the retained, reachable
    # path. The peak is measured across the whole pattern and context build, from before any
    # pattern work to after the context exists, because that is the only bracket both arms share:
    # `--full-pattern` builds outside the context, so a reading inside a phase would credit it
    # nothing and report the control as cheaper than what it controls. `VmHWM` is monotone, so the
    # delta is exactly how much this stretch raised the ceiling.
    _jac_kw = {}
    pat_pre_mb = vm_hwm_mb()
    build_rise_mb = None
    if opts.full_pattern:
        from jaxmali.solver.fo.jacobian import build_fo_jacobian as _bfj

        # measured in its own bracket, so the control is like for like with the restricted arm's
        # `csr_pattern` phase. The control is not an injected shape: it is the retained full-mesh
        # entry point, called as every gate outside `FOSolveContext` still calls it, so there is
        # nothing to assert about an injection having landed.
        _hwm0 = vm_hwm_mb()
        _jac_kw["jac"] = _bfj(inp.grid)
        build_rise_mb = vm_hwm_mb() - _hwm0
    ctx = (
        FOSolveContext(
            inp.grid,
            **cast("dict[str, Any]", _jac_kw),
            derivative_pc=derivative_pc_for_case(opts.bank_dir),
            petsc_options={
                "snes_monitor": "",
                # the discriminator between "the preconditioner is too weak" and "the Jacobian is
                # wrong": if the KSP converges and the Newton step still barely moves the residual,
                # the direction is bad for a reason the linear solver is not responsible for
                "ksp_converged_reason": "",
                "snes_linesearch_monitor": "",
            },
        )
        if opts.config_name is not None
        else FOSolveContext(
            inp.grid,
            **cast("dict[str, Any]", _jac_kw),
            derivative_pc=derivative_pc_for_case(opts.bank_dir),
        )
    )
    pat_post_mb = vm_hwm_mb()
    return ctx, pat_pre_mb, pat_post_mb, build_rise_mb


def _solve_twice(
    ctx: "FOSolveContext",
    inp: types.SimpleNamespace,
    opts: types.SimpleNamespace,
    _mark: Callable[[str], None],
) -> types.SimpleNamespace:
    """The rank's place in the communicator, and two solves from the same start, each timed.

    The first solve's wall includes JIT compilation, and the np=1 baseline this is compared with is
    a warm context, so both walls are reported: they separate compilation from the solve, and a
    fast second solve makes the first one's excess a once-per-run cost that a transient amortises
    over every step.

    Args:
        ctx: The solve context.
        inp: The grid and fields (`_inputs`).
        opts: The command line (`_options`).
        _mark: Stamps a phase boundary.

    Returns:
        ``comm``, ``rank`` and ``size``; ``first`` and ``result``, the two solves' results; and
        ``t_solve1`` and ``t_solve2``, their walls.
    """
    import time as _time

    comm = ctx.mat.getComm()
    rank, size = comm.getRank(), comm.getSize()
    _s1 = _time.time()
    first = ctx.solve(inp.f0, inp.u0, dirichlet_values=inp.dv)
    t_solve1 = _time.time() - _s1
    if opts.config_name is not None:
        _mark("solve#1 (with compile)")
    _s2 = _time.time()
    result = ctx.solve(inp.f0, inp.u0, dirichlet_values=inp.dv)
    t_solve2 = _time.time() - _s2
    if opts.config_name is not None:
        _mark("solve#2 (cached)")
    return types.SimpleNamespace(
        comm=comm,
        rank=rank,
        size=size,
        first=first,
        result=result,
        t_solve1=t_solve1,
        t_solve2=t_solve2,
    )


def _directions(ctx: "FOSolveContext", run: types.SimpleNamespace) -> types.SimpleNamespace:
    """Both linear directions at u*, on the retained Jacobian and preconditioner, and the peak RSS.

    The adjoint's transpose solve and the tangent-linear's forward solve. The seed is deterministic,
    so np=1 and np=4 are driven with the same right-hand side to the last bit.

    Args:
        ctx: The solve context.
        run: The solves (`_solve_twice`).

    Returns:
        ``lam``, ``lam_rel`` and ``lam_reason``, the adjoint direction, its relative residual and
        its reason; ``tan``, ``tan_rel`` and ``tan_reason``, the tangent's; and ``rss_mb``, the
        process's peak RSS after them, in MB.
    """
    import resource

    seed = np.random.default_rng(20260822).standard_normal(run.result.u.shape)
    lam, lam_rel, lam_reason = ctx.adjoint_solve(seed, run.result.u)
    tan, tan_rel, tan_reason = ctx.tangent_solve(seed, run.result.u)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return types.SimpleNamespace(
        lam=lam,
        lam_rel=lam_rel,
        lam_reason=lam_reason,
        tan=tan,
        tan_rel=tan_rel,
        tan_reason=tan_reason,
        rss_mb=rss_mb,
    )


def _heating(
    ctx: "FOSolveContext",
    run: types.SimpleNamespace,
    inp: types.SimpleNamespace,
    opts: types.SimpleNamespace,
) -> types.SimpleNamespace:
    """The dissipation kernel per rank, run warm and then measured.

    A memory-division law that reads the solve alone cannot see the heating walk: a configuration's
    heating is part of its coverage, so it is run and measured here, per rank, the way the heating
    memory probe measures it: ``ru_maxrss`` with a ``/proc/self/clear_refs`` reset, so the number is
    this phase's high-water and not the solve's. Both the baseline and the peak are recorded: the
    law wants the delta, and a baseline above the previous peak says the reset failed.

    Each rank compiles its own kernel shape (its own element count), and that compilation is a floor
    of tens of MB at bundle scale, which would read as a division of memory with the rank count; so
    the kernel runs once to warm, and the measured delta is then its arrays.

    Args:
        ctx: The solve context.
        run: The solves (`_solve_twice`).
        inp: The grid and fields (`_inputs`).
        opts: The command line (`_options`); ``diss_block`` sets the kernel's block size.

    Returns:
        ``heat_wall_cold`` and ``heat_wall``, the warming and the measured walls; ``heat_walked``
        and ``heat_owned``, the elements the kernel walked and this rank contributed;
        ``heat_base`` and ``heat_peak``, the peak's reset baseline and its high-water, in MB; and
        ``heat_sum``, the dissipation's sum.
    """
    import resource
    import time as _t

    def _reset_peak() -> float:
        try:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
        except OSError:
            pass
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    if opts.diss_block is not None:
        from jaxmali.solver.fo import assembly as _asm

        _asm.DISSIPATION_BLOCK = opts.diss_block
    _h0 = _t.time()
    ctx.dissipation_elements(run.result.u, inp.grid, inp.fields)
    heat_wall_cold = _t.time() - _h0
    # the count comes from the call, not from `ctx.owned_elems`: the law has to read what the kernel
    # was handed, or a regression to the replicated grid still reports a partitioned count and the
    # gate stays green
    heat_walked = int(ctx.diss_elems_walked)
    # walked is the cover the kernel traversed, and owned what this rank contributed: the production
    # export walks the incident cover to read the install's QP table in place and selects its owned
    # rows after, so the partition of unity is asserted on owned and the cover's excess is reported
    heat_owned = int(getattr(ctx, "diss_elems_owned", heat_walked))
    heat_base = _reset_peak()
    _h1 = _t.time()
    diss = ctx.dissipation_elements(run.result.u, inp.grid, inp.fields)
    heat_wall = _t.time() - _h1
    heat_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    heat_sum = float(np.asarray(diss).sum())
    return types.SimpleNamespace(
        heat_wall_cold=heat_wall_cold,
        heat_walked=heat_walked,
        heat_owned=heat_owned,
        heat_base=heat_base,
        heat_wall=heat_wall,
        heat_peak=heat_peak,
        heat_sum=heat_sum,
    )


def _pattern_census(
    ctx: "FOSolveContext", pat_pre_mb: float, pat_post_mb: float, build_rise_mb: float | None
) -> types.SimpleNamespace:
    """The rank's Jacobian pattern: what it retains, what its build raised the peak by, its shape.

    Args:
        ctx: The solve context.
        pat_pre_mb: The peak before the pattern work, in MB.
        pat_post_mb: The peak after the context exists, in MB.
        build_rise_mb: The control's own full-mesh build's rise, or None.

    Returns:
        ``pattern_mb``, the retained pattern's size; ``pat_base_mb`` and ``pat_peak_mb``, the
        bracket's ends; ``pattern_rise_mb``, how much the pattern build alone raised this rank's
        peak; ``pattern_nnz``; ``pattern_restricted``, 1 when the pattern was built on this rank's
        rows and 0 for the whole mesh; ``pattern_digest``, a digest of the retained local pattern;
        and ``rows_local`` and ``offdiag_local``, the rank's rows and its off-diagonal entries.
    """
    import hashlib as _hl

    # The retained pattern's bytes per rank (local positions and local indices), which divide with
    # the rank count, and a tripwire that the full-frame arrays really were freed.
    jl = ctx.jac_local
    pattern_mb = (jl.pos_volume.nbytes + jl.pos_basal.nbytes + ctx.loc_indices.nbytes) / 1048576.0
    # The pattern build's own transient, per rank. The retained product cannot see a replicated
    # full-mesh build; only a per-phase peak can. `ctx.build_peaks` is `VmHWM` (never `ru_maxrss`;
    # see `solve.vm_hwm_mb`) read at each phase boundary, and it is monotone, so
    # `csr_pattern - local_grid_subset` is exactly how much the pattern build raised this rank's
    # ceiling.
    _bp = ctx.build_peaks
    pat_base_mb = float(pat_pre_mb)
    pat_peak_mb = float(pat_post_mb)
    # The law's quantity: how much the pattern build alone raised this rank's ceiling, measured the
    # same way in both arms: the `csr_pattern` phase when the context builds it, the worker's own
    # bracket when the control builds the full mesh outside. It is the transient, not the retained
    # product, since the retained pattern divides with the rank count where the RSS per rank need
    # not.
    pattern_rise_mb = (
        float(build_rise_mb)
        if build_rise_mb is not None
        else float(_bp.get("csr_pattern", 0.0) - _bp.get("local_grid_subset", 0.0))
    )
    pattern_nnz = int(ctx.loc_indices.size)
    # the shape this rank actually built, reported so the negative control's injection is
    # structural rather than asserted about: 1 = restricted to this rank's rows, 0 = the full mesh
    # (the unrestricted shape, still reachable by handing `build_fo_jacobian(grid)` in as `jac=`)
    pattern_restricted = 1.0 if ctx.pattern_local_frame else 0.0
    # a 52-bit digest of the retained local pattern, so the bitwise receipt travels in the same
    # float64 vector as everything else (13 hex digits < 2**53, exact)
    _h = _hl.sha256()
    for _a in (
        np.ascontiguousarray(ctx.loc_indptr),
        np.ascontiguousarray(ctx.loc_indices),
        np.ascontiguousarray(jl.pos_volume),
        np.ascontiguousarray(jl.pos_basal),
        np.ascontiguousarray(jl.diri_diag_pos),
    ):
        _h.update(_a.tobytes())
    pattern_digest = float(int(_h.hexdigest()[:13], 16))
    assert ctx.jac.pos_volume is None and ctx.jac.pos_basal is None, (
        "the full-frame pattern is still retained — the memory milestone rebase regressed"
    )
    rows_local = ctx.rend - ctx.rstart
    offdiag_local = int(((ctx.loc_indices < ctx.rstart) | (ctx.loc_indices >= ctx.rend)).sum())
    return types.SimpleNamespace(
        pattern_mb=pattern_mb,
        pat_base_mb=pat_base_mb,
        pat_peak_mb=pat_peak_mb,
        pattern_rise_mb=pattern_rise_mb,
        pattern_nnz=pattern_nnz,
        pattern_restricted=pattern_restricted,
        pattern_digest=pattern_digest,
        rows_local=rows_local,
        offdiag_local=offdiag_local,
    )


def _per_rank(
    ctx: "FOSolveContext",
    run: types.SimpleNamespace,
    lin: types.SimpleNamespace,
    heat: types.SimpleNamespace,
    pat: types.SimpleNamespace,
) -> np.ndarray:
    """Every rank's row of counts and measurements, gathered to every rank.

    Args:
        ctx: The solve context.
        run: The solves (`_solve_twice`).
        lin: The linear directions and the peak RSS (`_directions`).
        heat: The dissipation kernel's measurements (`_heating`).
        pat: The pattern's census (`_pattern_census`).

    Returns:
        A rank × 20 array, in the order the npz's per-rank columns read it.
    """
    # an allgather without mpi4py, through a PETSc Vec on the context's communicator
    petsc = ctx.petsc
    # the tripwire: how many elements this rank actually assembled, measured from the Jacobian's
    # block array rather than inferred from the grid; the gate asserts that it equals this rank's
    # owned plus ghost elements, and that the owned counts partition the mesh
    nper = 20
    diag = petsc.Vec().createMPI((nper, nper * run.size), comm=run.comm)
    diag.setValues(
        [nper * run.rank + i for i in range(nper)],
        [
            float(pat.rows_local),
            float(pat.offdiag_local),
            float(ctx.rstart),
            float(ctx.elems_assembled),
            float(ctx.n_owned_elems),
            float(ctx.n_ghost_elems),
            float(lin.rss_mb),
            float(pat.pattern_mb),
            float(heat.heat_walked),
            float(heat.heat_base),
            float(heat.heat_peak),
            float(heat.heat_wall),
            float(heat.heat_wall_cold),
            float(pat.pat_base_mb),
            float(pat.pat_peak_mb),
            float(pat.pattern_rise_mb),
            float(pat.pattern_nnz),
            pat.pattern_restricted,
            pat.pattern_digest,
            float(heat.heat_owned),
        ],
    )
    diag.assemble()
    sct, dall = petsc.Scatter.toAll(diag)
    sct.scatter(diag, dall, mode="forward")
    per_rank = dall.getArray(readonly=True).reshape(run.size, nper).copy()
    return per_rank


def main() -> int:
    """Run the worker on this rank: build, solve twice, take both directions, measure, gather.

    Rank 0 prints the walls, counts and phases of a template's run, and writes the npz.

    Returns:
        The exit status.
    """
    opts = _options()
    import os

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    from jaxmali.runtime import configure_compilation_cache

    # called here, in the rank that compiles: the cache directory is keyed on this process's XLA:CPU
    # parallelism because that is what sets its reduction order, and a rank's affinity need not
    # match its launcher's
    cache_dir = configure_compilation_cache()
    # phase timestamps: every phase boundary is stamped, so a slow run says which phase is slow
    import time as _time

    _t0 = _time.time()
    _phases = []

    def _mark(name: str) -> None:
        _phases.append((name, _time.time() - _t0))
        if os.environ.get("JAXMALI_PHASE_ECHO", "1") != "0":
            print(f"  [phase] {name:<22} t={_phases[-1][1]:8.2f}s", flush=True)

    inp = _inputs(opts, _mark)
    ctx, pat_pre_mb, pat_post_mb, build_rise_mb = _context(inp, opts)
    if opts.config_name is not None:
        _mark("FOSolveContext")
    run = _solve_twice(ctx, inp, opts, _mark)
    lin = _directions(ctx, run)
    heat = _heating(ctx, run, inp, opts)
    # read after `_heating`, which sets it from `--dissipation-block`
    from jaxmali.solver.fo.assembly import DISSIPATION_BLOCK as _BL

    pat = _pattern_census(ctx, pat_pre_mb, pat_post_mb, build_rise_mb)
    per_rank = _per_rank(ctx, run, lin, heat, pat)

    if run.rank == 0:
        print(
            f"cache: {cache_dir}  (parallelism {len(os.sched_getaffinity(0))} on this rank)",
            flush=True,
        )
        if opts.config_name is not None:
            print(
                f"WALLS  solve#1 {run.t_solve1:.2f}s (compile-inclusive)  "
                f"solve#2 {run.t_solve2:.2f}s (cached)  "
                f"ratio {run.t_solve1 / max(run.t_solve2, 1e-9):.1f}x",
                flush=True,
            )
            print(
                f"COUNTS solve#1 newton {run.first.newton_iterations} "
                f"ksp {run.first.ksp_iterations}"
                f"  |  solve#2 newton {run.result.newton_iterations} "
                f"ksp {run.result.ksp_iterations}"
                f"  ksp/newton "
                f"{run.result.ksp_iterations / max(run.result.newton_iterations, 1):.1f}",
                flush=True,
            )
            print("PHASES " + "  ".join(f"{n}={t:.2f}" for n, t in _phases), flush=True)
        np.savez(
            opts.out_path,
            u_star=run.result.u,
            converged=run.result.converged,
            reason=run.result.reason,
            newton=run.result.newton_iterations,
            ksp=run.result.ksp_iterations,
            f_norm_scaled=run.result.f_norm_scaled,
            size=run.size,
            rows_per_rank=per_rank[:, 0],
            offdiag_per_rank=per_rank[:, 1],
            rstart_per_rank=per_rank[:, 2],
            elems_assembled_per_rank=per_rank[:, 3],
            owned_elems_per_rank=per_rank[:, 4],
            ghost_elems_per_rank=per_rank[:, 5],
            rss_mb_per_rank=per_rank[:, 6],
            pattern_mb_per_rank=per_rank[:, 7],
            heat_walked_per_rank=per_rank[:, 8],
            heat_base_mb_per_rank=per_rank[:, 9],
            heat_peak_mb_per_rank=per_rank[:, 10],
            heat_wall_per_rank=per_rank[:, 11],
            heat_wall_cold_per_rank=per_rank[:, 12],
            pattern_base_mb_per_rank=per_rank[:, 13],
            pattern_peak_mb_per_rank=per_rank[:, 14],
            pattern_rise_mb_per_rank=per_rank[:, 15],
            pattern_nnz_per_rank=per_rank[:, 16],
            pattern_restricted_per_rank=per_rank[:, 17],
            pattern_digest_per_rank=per_rank[:, 18],
            heat_owned_per_rank=per_rank[:, 19],
            ctx_build_keys=np.array(sorted(ctx.build_peaks)),
            ctx_build_peaks=np.array([ctx.build_peaks[k] for k in sorted(ctx.build_peaks)]),
            ctx_build_secs=np.array(
                [ctx.build_timings.get(k, 0.0) for k in sorted(ctx.build_peaks)]
            ),
            heat_sum=heat.heat_sum,
            dissipation_block=int(_BL),
            timing_keys=np.array(sorted(run.result.timings)),
            timing_secs=np.array([run.result.timings[k][0] for k in sorted(run.result.timings)]),
            timing_calls=np.array([run.result.timings[k][1] for k in sorted(run.result.timings)]),
            lam=lin.lam,
            lam_rel=lin.lam_rel,
            lam_reason=lin.lam_reason,
            tangent=lin.tan,
            tan_rel=lin.tan_rel,
            tan_reason=lin.tan_reason,
            n_elems_grid=int(np.asarray(inp.grid.conn).shape[0]),
            line_dofs=ctx.line_dofs,
            n_dofs=ctx.n_dofs,
        )
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
