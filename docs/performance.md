# Performance options

A **performance option** chooses how a run is computed, never what is computed: a store, a
preconditioner, a retention, a placement. Two spellings of one option give the same answer to
solver tolerance, and most give it bitwise. Each option names the gate that proves this
(`gated_by`), and the replaced spelling stays selectable so that gate has a control to run.

The options live in `src/jaxmali/core/`:

- `FO_SPELLINGS` (`variants.py`): enumerated spellings, each with its values, its default and its
  gate;
- `FO_SETTINGS` (`config.py`): numeric settings (the stores' memory bounds);
- the node kind, `solver/diagnostic.py`'s `NODE_KINDS`.

The last two sections cover what is configured beside these tables: two values the run records
with them, the case's PETSc options, the inversion's Newton seed, and the launch.
`tests/unit/test_performance_doc.py` holds this document to the registry: every option the run
records, and every entry of both tables, has its own section, and every section names one.

**How a value resolves.** A process spelling reads its environment variable first (the run-level
override, so one boot can compare two spellings), then the case's `namelist.jaxmali`, then the
default. A few are per-backend arguments instead, resolved once from the case by
`solver/factory.py` (`fo_derivative_preconditioner`, `fo_linearization_retention`,
`fo_linearization_held`, `fo_linearization_scope`, `fo_capacity`), so two backends in one process
may differ. An unknown value raises. Every run prints the values it resolved under
`RESOLUTION 3. performance options` (`core.config.resolution_report`), from
`solver.factory.operator_configuration`.

**Five entries change arithmetic between their values**, and their own comments say so:
`fo_failed_solve_krylov`, `fo_forward_preconditioner`, `fo_flow_rate_branches`,
`fo_heating_verdict` and `fo_heating_u_dirichlet`. They choose a solver path, not a physics
option, so they sit in this table and not among the declared variants (`docs/variants.md`). The
sections below say what each value changes.

Each scan slot's body is wrapped in `jax.checkpoint` under a policy that saves the solver node's
outputs (`model.py`, `STEP_CHECKPOINT` and `save_solver_callbacks`). This is rematerialization.
The backward pass recomputes each slot's per-step algebra instead of stacking it over the compiled
capacity, and it never re-runs a velocity solve, because the solve's products are saved.
Undifferentiated, the checkpoint lowers as a plain inline, so the forward-only program is
unchanged. This is how the model is built, not an option: `JAXMALI_STEP_CHECKPOINT=0` exists only
for negative controls and attribution runs.

The sections below follow the path a run takes: the node, the forward solve, the stores that
memoize solves and linearizations, the derivative kernels, and the heating export on a served MPI
world.

## The velocity node

### `node_kind`

`custom_vjp` (default) | `primitive`. How the quasi-static velocity enters JAX's graph
(`docs/design.md`). `custom_vjp` gives reverse mode, the gradient. `primitive` registers the solve
as a JAX primitive with JVP and transpose rules, so `jax.jvp` and `jax.jvp(jax.grad(.))` compose
through the scan: tangents and Hessian-vector products, which the Gauss–Newton and Newton-CG
products need. `Model.from_case` takes it as an argument. `examples/run_case.py`'s `--node-kind`
defaults to `primitive` under `--tangent` and to `custom_vjp` otherwise.

## The forward solve

### `fo_forward_preconditioner`

`krylov` (default) | `linear`. The forward Newton–Krylov solve's preconditioner. `krylov` has a
Krylov method inside it at both levels: GMRES(4) on the column blocks, and GMRES on GAMG at the 2-D
coarse level. So it is not a linear map, and the outer GMRES can report convergence on directions it
has not solved. `linear` uses Chebyshev(4) on the same blocks and one GAMG cycle (SOR Richardson on
the levels), as MALI's Belos GMRES over MueLu does. At a state where `krylov` fails, `linear`
reaches MALI's root to about 3e-12. A declared variant of the solve, off by default. Gate:
`tests/unit/test_forward_preconditioner.py`.

### `fo_failed_solve_krylov`

`gmres` (default) | `fgmres`. What the outer Krylov method is after a warm-started solve fails.
`gmres` goes straight to the cold fallback. `fgmres` first re-solves on the same context, seed and
preconditioner with the outer method set to FGMRES, which tolerates a nonlinear preconditioner, and
only then falls back cold. A walk with no failed warm solve is bitwise the same under both. A
declared variant, off by default. Gate: `tests/petsc/test_fo_solve_krylov_retry.py`.

### `fo_coarse_prolongator`

`options` (default) | `per_solve`. When the coarse GAMG level builds its prolongator. Under
`options` PETSc builds it at the first set-up and reuses it, so later set-ups do only the Galerkin
products. `per_solve` resets the coarse preconditioner at the start of each velocity solve, so each
solve builds its prolongator at its own state. That costs one build per solve and keeps the coarse
space matched to a moving state. The derivative path's own preconditioner is not touched. Gate:
`tests/petsc/test_fo_coarse_prolongator_solve.py`.

### `fo_capacity`

`one_ring` (default) | `mesh` | `state` | `restore`. The fixed-capacity vertex set: padding to
static shapes, so XLA compiles the solve once for the whole run.
- `one_ring`: the initial dynamic vertices and one ring around them.
- `mesh`: every vertex. No evolution can leave it, at about a 42 % element cost on the continent.
- `restore`: exact under MALI's calving-front restore, about 0.71 of the mesh; it is refused where
  the namelist does not restore.
- `state`: no padding. Each solve builds its own culled grid, as MALI does, recompiling when the
  structure moves; it is the bitwise reference.

A margin that advances past the padding makes the build refuse loudly; it never truncates. Gate:
`tests/benchmarks/test_fem_construction.py`.

### `fo_kernel_placement`

`ambient` (default) | `callback`. Where the backend's re-entrant kernels run. JAX runs a
`pure_callback`'s host function on CPU 0, so on a machine with an accelerator the solver's kernels
would silently run on the host while the scan ran on the device. `ambient` enters the device the
backend was built on; `callback` is JAX's own placement. On a CPU-only machine the two are the same.
Gate: `tests/unit/test_gpu_readiness.py`.

### `fo_flow_rate_branches`

`shared` (default) | `own_domain`. How Albany's two-branch Paterson–Budd rate factor is written
under a traced `where`. `shared` evaluates both branches at every temperature. Its value is
Albany's everywhere, but the unselected branch's derivative is `inf × 0 = NaN` at 0 K, a
temperature the ice-free cells carry. `own_domain` keeps each branch inside its own domain: the
same value everywhere, the same derivatives wherever they are finite, and finite at 0 K. A
declared variant, off by default. Gate: `tests/unit/test_rheology_laws.py`.

## Stores: memoizing solves and linearizations

A transient's derivative walks the trajectory forward and back, and an inversion walks it again at
each control. These stores keep what a later sweep would otherwise recompute, keyed by the state's
content, so a miss is always safe.

### `fo_solution_retention`

`hold_across_calls` (default) | `resolve`. Memoizing a solve. The converged velocity is held per
(state, starting iterate) across calls, so a repeat walk at a fixed control, such as every CG step
of a Gauss–Newton or Newton-CG outer iteration after the first, adopts the root instead of running
Newton again: 0 Newton steps at under half the wall. Only a forward tangent sweep stores; every
forward call looks up. `resolve` solves at every step. Gate:
`tests/petsc/test_fo_thermal_forward_mode.py`.

### `fo_store_install`

`skip_when_held` (default) | `always`. A store hit at the state the solver context already holds
is served in place. Re-installing freshly built arrays for that state would clear the retained
derivative state, and the tangent behind the forward would re-fill: about half of each
Hessian-vector product's tangent cost. The hit's content key decides; anything else takes the full
install. Motion for every run. Gate: `tests/petsc/test_fo_thermal_forward_mode.py`.

### `fo_jacobian_retention`

`refill` (default) | `hold_across_sweeps`. Caching the Jacobian across the forward→backward gap.
Under `hold_across_sweeps` the derivative fill's Jacobian values are kept per state in a bounded
store on each rank. A backward step at a state the forward tangent filled restores the Jacobian
and recomputes only the sensitivity. It is shelved, not the default: at one derivative walk per
control it saved 0.4 % of wall for 2.6 % more memory. The table records the multi-walk workload on
which it becomes the default. Gate: `tests/petsc/test_fo_adjoint.py`.

### `fo_jacobian_retain`

`directed` (default) | `first_visit`. Under `hold_across_sweeps`, which fills the Jacobian store
keeps: only a forward tangent's (`directed`), or every fill whatever the sweep's direction. Gate:
`tests/petsc/test_fo_thermal_forward_mode.py`.

### `fo_jacobian_store_mb`

A number, default 96: the Jacobian store's bound in MB per rank, oldest out. At the default the
store is bitwise the one it replaced. Override: `JAXMALI_FO_JAC_STORE_MB`.

### `fo_linearization_retention`

`single` (default) | `per_state`. Caching the linearization (the Jacobian with its preconditioner)
across forward and backward sweeps. `single` holds one linearization, so a derivative sweep over a
trajectory's states rebuilds the construction, the install, the Jacobian, the preconditioner and
the sensitivity at every state but one: about half of a derivative call. `per_state` keeps a store
per (state, root) on every rank: the installed fields, the Jacobian as its own matrix, and its own
derivative Krylov solver and preconditioner, set up once. A revisit recomputes only the quadrature
geometry and the sensitivity. Rank 0 decides evictions and carries them to the workers, so every
rank holds the same keys. The inversion selects `per_state` for Gauss–Newton under the trust
region, the composition that walks a control more than once
(`inversion.study.linearization_retention_for`). It is refused with
`fo_derivative_preconditioner = shared`. Gate: `tests/petsc/test_fo_adjoint.py`.

### `fo_linearization_held`

`all` (default) | `no_fields` | `no_fields_construct` | `operator` | `jacobian` | `none` |
`no_krylov` | `lean`. What a `per_state` entry holds, over seven components: the installed fields,
the rebind's products, the Jacobian, its coarse copy, the preconditioner with its set-up, the
Krylov workspace, and rank 0's construction. Each value trades memory for rebuild time. `lean`
holds `no_krylov`'s set and keeps each worker's node-length arrays only at the rows its elements
read. Inert without `per_state`. Gate: `tests/petsc/test_fo_adjoint.py`.

### `fo_linearization_scope`

`all` (default) | `control` | `current`. Which controls' entries the `per_state` store keeps:
every control up to the bound; the current control and its pending trial; or only the control the
derivative calls are at. A control is the parameters without the model's prognostic fields, so a
store keyed on it keeps one walk's states, not one state of two walks. Gate:
`tests/petsc/test_fo_adjoint.py`.

### `fo_linearization_store_mb`

A number, default 4096: the `per_state` store's bound in MB per rank, oldest out by count. Override:
`JAXMALI_FO_LIN_STORE_MB`.

## Derivative kernels

### `fo_tangent_spelling`

`retained` (default) | `closure`. The tangent is forward mode over the retained linearization, with
no closure rebuilt. `closure` is the `jax.jvp` it replaced, much slower at production scale. Gate:
`tests/petsc/test_fo_adjoint.py`.

### `fo_hvp_spelling`

`retained` (default) | `recompute` | `taped`. The Hessian-vector product's second-order kernel.
`retained` fuses it into one pass over the retained linearization. `recompute` is the
cross-implementation reference. `taped` is the jvp-of-vjp. All three agree near 1e-12 at the
backend's entry. Gate: `tests/petsc/test_fo_adjoint.py`.

### `fo_thermal_second_order`

`superposed` (default) | `standalone`. The element dissipation's second-order term rides the
residual's own element traversal instead of a separate walk. Gate:
`tests/petsc/test_fo_thermal_forward_mode.py`.

### `fo_backward_fusion`

`fused` (default) | `separate`. The fused backward step. A composed `jvp(grad(.))` takes each
backward step in one host call: the adjoint and its directional derivative from one linearization,
one compiled cotangent chain, and the forward's tangent from a multi-slot stash. `separate` is
three primitives per step. Gate: `tests/petsc/test_fo_thermal_forward_mode.py`.

### `fo_output_pushforward`

`apply` (default) | `jvp`. The tangent pushes the velocity's tangent through the output map by
applying the map, which is linear in the velocity on the default path. `jvp` also computes and
discards the primal map, about a tenth of a product. Gate: `tests/petsc/test_fo_adjoint.py`.

### `fo_derivative_preconditioner`

`own` (default) | `shared`. Which preconditioner the derivative path's linear solves use; the
tangent's, adjoint's and Hessian-vector product's are most of a trust-region run's Krylov
iterations. `own` sets up a second two-level multigrid once per linearization on the same
Jacobian, with its coarse prolongator rebuilt per linearization. It prices a derivative FGMRES
iteration at 0.69× the shared one's. `shared` reuses the forward solve's preconditioner object. The
forward solve is untouched under both. A per-backend argument. Gate:
`tests/petsc/test_fo_vcycle_attribution.py`.

## The heating export on a served MPI world

Under rank-0-drives (`docs/design.md`) the workers hold a share of the mesh. These options decide
what the heating export (the strain heating a temperature step reads, and its derivative) sends
them when the driving rank's check of the installed state fails.

### `fo_heating_verdict`

`identity` (default) | `declared`. Who decides that the export's state is the installed one.
`identity` compares array memory, so a re-solved state built fresh takes the payload walk, whose
fusion rounds differently from the installed walk. `declared` has the backend declare it by the
head's invariant, so the export is the installed walk at every (state, root). A declared variant,
off by default. Gate: `tests/petsc/test_fo_heating.py`.

### `fo_heating_payload`

`whole` (default) | `cover`. What a failed check of the forward export sends. `whole` broadcasts
the grid and fields, about 0.55 GB a worker on a 4 km mesh, a surge that can kill a high-rank run.
`cover` sends each worker the rows its own elements read; the same values reach the same walk.
Gate: `tests/petsc/test_fo_served.py`.

### `fo_heating_u_payload`

`whole` (default) | `dirichlet`. The same choice for the heating's velocity pullback in a served
adjoint. `whole` broadcasts the grid and fields, about 0.4 GB a worker on a 4 km mesh. A worker's
kernel reads only the Dirichlet values, so `dirichlet` sends those alone; the same bytes reach the
same kernel. Gate: `tests/petsc/test_fo_served.py`.

### `fo_heating_u_dirichlet`

`installed` (default) | `dropped`. Which Dirichlet velocities a served worker's heating pullback
reads: its installed values, as the driving rank does, or none, which prescribes zero velocity at
the worker's Dirichlet nodes. It changes the served adjoint on a case with non-zero Dirichlet
velocities (an inflow edge) and is bitwise wherever they are zero. A record made before the key
existed ran `dropped`. Gate: `tests/petsc/test_fo_served.py`.

## Values the run records beside the tables

The node kind, the adjoint tolerance and the derivative element block are recorded with the
tables' values (`solver.factory.operator_configuration`) but are not table entries, so no
`gated_by` names their rows. The rows that hold them are `tests/unit/test_forward_mode_node.py`'s
node rows, `tests/petsc/test_fo_adjoint.py`'s
`test_a_LOOSER_adjoint_tolerance_is_a_DIFFERENT_operator_PRICED_and_BOUNDED_by_the_tight_one` and
`tests/unit/test_gpu_readiness.py`'s
`test_the_element_block_is_a_DECLARED_run_time_parameter_and_its_default_is_the_HOST_form`, and
`tests/unit/test_run_provenance.py` holds the record of all three. `core.variants.FO_OPERATORS`
prices each derivative operator with a ratchet row; the forward solve has none, and its cost is
read from a run's record.

### `fo_adjoint_rtol`

A number, default 1e-9: the relative tolerance on the true residual of the derivative path's
linear solves (the tangent, the adjoint and the Hessian-vector product). It is a stopping
tolerance, so it limits a run and does not choose a spelling. It comes from the caller
(`examples/run_case.py`'s `--adjoint-rtol`, the inversion's backend configuration) or from the
declared override `JAXMALI_FO_ADJOINT_RTOL`. No case file and no table default can move it, and a
caller's value that disagrees with a set override raises (`solver.factory.adjoint_rtol_for_case`).

### `fo_derivative_elem_block`

The element block the derivative kernels walk. The FO kernels map over the elements in fixed-size
chunks (a `lax.map` over blocks of a `vmap`), so a chunk's temporaries stay in cache. On a CPU this
is several times faster per Newton step than one `vmap` over every element. The forward's block is
8. `JAXMALI_FO_ELEM_BLOCK` overrides it, and `none` gives the plain `vmap`, the form a GPU wants.
The derivative kernels keep 32, the block every derivative bank was made at. On XLA:CPU the full
blocks are bitwise across block sizes and the remainder is not, so any other block is a declared
configuration, and the run records it here (`solver/fo/assembly.py`, `ELEM_BLOCK`).

### PETSc options (`petsc.jaxmali`)

A case's `petsc.jaxmali` sets PETSc options for the FO solver: the forward solve's, under the
SNES's prefix, and the derivative preconditioner's own keys, with an `adj_` prefix. They are
PETSc's option space, so they are not checked against a closed list; PETSc reports an option left
unused. Nothing in the file reaches `Config` (`core.config.fo_petsc_options_from_template`).

The defaults are PETSc's, and a case that needs another option carries it in its own file. GMRES
with left preconditioning, PETSc's default, tests the preconditioned residual: its relative test
can be met while the unpreconditioned residual is still large. On MALI's Antarctic case the Newton
solve then stalls in the seventh year of the 15-year run, and with right preconditioning, under
which GMRES tests the true residual, it converges (`tests/petsc/test_fo_convergence_probe.py`). The
forward example therefore ships its case's file, `examples/forward/petsc.jaxmali`, with
`ksp_pc_side = right`. Every other run keeps its own options, so the default is unchanged.

### The inversion's Newton seed

`JAXMALI_INVERT_COLD`. An inversion's forward solves start warm, from a root the run has already
found, which saves about a quarter of the Newton steps. Each solve still meets the deck's
tolerance. The cost then depends on the path at the solver's stopping tolerance: two evaluations
at the same control from different seeds land at different points inside the same convergence
ball. `JAXMALI_INVERT_COLD=1` starts every solve cold. The run's record states which (`seed=`;
`inversion/run.py`).

## The launch

### Rank-0-drives

`--backend fo` at more than one rank runs in one of two shapes. Under rank-0-drives, the default,
rank 0 runs the whole prognostic loop once. Every other rank holds only a solver context and enters
each PETSc collective when rank 0 broadcasts the command. It holds no model, mesh, forcings or
full-domain grid. The trajectory is bitwise the replicated one, and the summed peak memory falls by
the replicated copies. `JAXMALI_FO_REPLICATED=1` runs the whole model on every rank
(`runtime/petsc.py`, `launch`). Gate: `tests/petsc/test_fo_served.py`.

### CPU binding and the XLA pool

`python -m jaxmali.runtime.launch <np> <script> [args...]` is the launcher. It runs PETSc's own
MPICH and binds each rank to whole physical cores (`runtime/launch.py`, its `--bind` step). The
binding is needed because JAX sizes its XLA:CPU thread pool from the CPU affinity and ignores the
thread-count option, so unbound ranks oversubscribe the machine. `JAXMALI_XLA_POOL=<n>` forms the
pool at `n` threads before anything compiles; it is a launcher override, never a default. The
persistent compilation cache is keyed on the pool's observed width. A different width gives a
different reduction order, so an executable compiled at one width is never reused at another
(`runtime/__init__.py`).

### Repeatability at more than two ranks

At more than two ranks two runs of one command agree to the FO solver's tolerance, not bitwise.
PETSc's algebraic multigrid forms each coarse operator by a Galerkin product, `MatPtAP`, whose
default parallel form sends each rank's off-process coarse rows through the matrix stash with
`ADD_VALUES`, and the owning rank adds them in the order the messages complete (PETSc 3.25.4,
`mpiptap.c:1965-1981`, `matstash.c:940`). The first Newton iterates then differ in their last
digits, and the converged velocity within the solve's tolerance. At two ranks each row has one
sender, and runs repeat bitwise. PETSc's `allatonce` form of the product (`-matptap_via
allatonce`, `mpiptap.c:785-829`) adds in a fixed order; it changes every coarse operator's
summation at more than two ranks, so it is not the default.

Where a rule branches on a value exactly, the last digits can then take a cell down the other
branch: MALI backs the bed off the melting point by 0.01 K when the basal water film a step leaves
is exactly zero (`mpas_li_thermal.F:2933-2936`), so two runs can differ there by 0.01 K and, from
that cell, in thickness a year later. `examples/forward/README.md` gives the separation on its
case over 15 years.

### What a run needs

Each test tier declares the memory one worker holds at its peak and the floor below which a broad
selection of it is refused, and a session sizes its workers to the host it starts on
(`tests/README.md`, What a run needs). Each MALI reference run declares its ranks and each rank's
peak memory, and is started only on a host that holds them (`tools/mali_reference/README.md`,
Resources). The forward example gives its case's wall time, each rank's peak memory and the disk
it needs (`examples/forward/README.md`). A run measures its own peak resident memory on each rank
(`VmHWM`) and records the sum over its ranks.

## Environment variables

Beside the tables' run-level overrides and the two recorded values' (`JAXMALI_FO_ADJOINT_RTOL`,
`JAXMALI_FO_ELEM_BLOCK`), `src` reads `JAXMALI_*` variables of four kinds:

- where things live: the data and reference roots, the evidence directory and the compilation
  cache (`JAXMALI_DATA`, `JAXMALI_REFERENCE_DIR`, `JAXMALI_ARTIFACTS_DIR`,
  `JAXMALI_JAX_CACHE_DIR`, `JAXMALI_JAX_CACHE_ROOT`);
- the launch: the ranks' placement, the allocator and the XLA pool (`JAXMALI_FO_RANK0_*`,
  `JAXMALI_FO_BIND_LAYOUT`, `JAXMALI_FO_CPUS_PER_CORE`, `JAXMALI_MALLOC_PAIR*`,
  `JAXMALI_XLA_POOL`, `JAXMALI_COMPILE_SLOTS`), the MPI world's shape (`JAXMALI_FO_REPLICATED`,
  `JAXMALI_FO_SERVED`), and the launcher's own record of the launch (`JAXMALI_LAUNCH`);
- diagnostics that write more and compute the same: PETSc's event log, the census and memory
  readings, the failed-solve bank and the served workers' wake interval
  (`JAXMALI_FO_PETSC_LOG`, `JAXMALI_FO_CENSUS`, `JAXMALI_MEM_CENSUS`, `JAXMALI_FO_PHASE_PEAKS`,
  `JAXMALI_FO_FAILED_SOLVE_BANK`, `JAXMALI_FO_WAKE_SLEEP_S`);
- controls for negative controls and attribution runs: the step's checkpoint
  (`JAXMALI_STEP_CHECKPOINT`), the eager head (`JAXMALI_HEAD_EAGER`), where the forcing records
  reside (`JAXMALI_FORCING_RECORDS`), the FO solve's tolerance and the dissipation budget
  (`JAXMALI_FO_NORM_F_TOL`, `JAXMALI_FO_DISS_PEAK_MB`, both printed in the run's meta when set),
  and the inversion's seed (`JAXMALI_INVERT_COLD`).

A run's implementation can therefore depend on the environment it starts in. The run records the
`JAXMALI_*` variables that were set (`environment.variables` in its experiment record) beside the
values it resolved.
