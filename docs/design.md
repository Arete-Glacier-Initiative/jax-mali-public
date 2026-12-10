# Design

jax-mali is a differentiable translation of MALI, the MPAS land-ice model. It solves MALI's
equations on MALI's Voronoi mesh, reads MALI's case files, and writes MALI's output format. Its
point is the derivative: the gradient, tangent and Hessian-vector product of a whole transient run
with respect to its controls (`core/controls.py`: basal friction, the stiffness factor, and the
surface and basal mass balance).

## The physics, and how a run is built

Ice is a viscous fluid whose momentum balance is quasi-static: at each instant the velocity is the
solution of the first-order (Blatter–Pattyn) Stokes approximation for the current geometry,
temperature and basal friction, with no inertia. Thickness, temperature and the forcing records
are prognostic: they evolve in time under mass and energy conservation, driven by the surface and
basal mass balance, the calving front and the thermal boundary conditions.

A run is `Model.from_case(case_dir)`, then `Model.run(controls)` (`src/jaxmali/model.py`).

- `Model.from_case` reads the case's MALI files once (`core/config.py`, `core/streams.py`), builds the mesh, the
  forcing and the velocity solver, and composes the model: the ordered tuple of processes one step
  applies. It reads a case that declares the grid and the ISMIP6 surface mass balance, ocean
  thermal forcing and melt coefficient streams (`core.config.REQUIRED_STREAMS`), and refuses one
  that lacks any of them, naming it. MALI's idealized test cases (dome, MISMIP+, EISMINT2) declare
  none of the forcing streams, and MALI runs them on its own fallbacks (the surface mass balance
  read from the grid, no ocean forcing); `Model.from_case` does not read them, and the gates
  against them build their models directly.
- `compose` enforces MALI's step order, each rule cited to MALI's time integrator
  (`mpas_li_time_integration_fe_rk.F`):
  1. the velocity solve at the step's state; the adaptive step's CFL bound reads that velocity;
  2. the forcings that update the state;
  3. conservation: energy (the thermal column solve) before mass and tracer transport;
  4. the parameterizations that maintain the front (MALI's `li_calve_ice` sequence) after the
     prognostic update;
  5. the read of the recurring forcing streams last, so a record read at the end of a step is in
     force from the next (`mpas_li_core.F:489-502`).
- `Model.run` advances the state over the case's forcing intervals and returns the trajectory.
  Nothing else steps the model.

## The transient as one traced scan

The whole transient is one `lax.scan`. Its carry is the prognostic state (thickness, the layered
temperature, the forcing clock), and each slot of the scan is one time step. Because the scan is
traced, JAX's transformations apply to the whole run. Reverse mode through the scan *is* the
discrete transient adjoint, and forward mode through it is the tangent linear model. Neither is
written by hand.

Two things make the scan practical.

- **A fixed capacity.** `lax.scan` needs its trip count at compile time, while MALI's adaptive step
  closes a forcing interval in a number of steps that depends on the data. The model compiles a
  fixed number of slots per interval (`DEFAULT_STEP_CAPACITY`), and a slot past the interval's close
  is skipped by `lax.cond`. A skipped slot costs no velocity solve and is bitwise the unpadded run.
  A production forward that is not differentiated has no capacity: it runs chunks of slots until
  the interval closes.
- **Rematerialization.** Each slot's body is under `jax.checkpoint` with a policy that saves the
  velocity node's outputs and recomputes the rest. The backward pass stores a slot's carry and its
  solve, never re-runs a solve, and does not stack every slot's intermediates
  (`docs/performance.md`).

## The velocity as an implicit-differentiation node

The velocity `u*` is the root of the momentum residual, `F(u*; θ) = 0`, where θ is the state and
parameters it depends on (thickness, friction, stiffness, temperature). Differentiating through
the Newton iterations that find it would be expensive and wrong: the derivative of an iterative
solve is not the derivative of its root. The implicit function theorem gives the root's
derivative directly. With `J = ∂F/∂u` at `u*`:

```
du*/dθ = −J⁻¹ ∂F/∂θ                      (tangent:  one linear solve with J)
θ̄      = −(∂F/∂θ)ᵀ λ,   Jᵀ λ = ū          (adjoint:  one linear solve with Jᵀ)
```

`λ` is the adjoint variable, the Lagrange multiplier of the momentum constraint. The solve is
therefore one node in JAX's graph, and its derivatives are linear solves with the Jacobian at the
converged root (`solver/diagnostic.py`). The node's contracts are that the
solve has converged (a non-converged root violates the theorem's premise and raises) and that it is
a pure function of its inputs.

### The two node kinds

`solver/diagnostic.py` builds the node in one of two forms, chosen per model (`node_kind`):

- **`custom_vjp`** (the default): a `jax.custom_vjp` over a `jax.pure_callback`. It defines a
  reverse-mode rule, the adjoint solve, and so gives gradients: `jax.grad` of a cost of the whole
  transient. `jax.jvp` cannot pass through it.
- **`primitive`**: a JAX primitive with three rules: the solve, the tangent (linear in its direction
  and transposed by the adjoint), and the adjoint (linear in its cotangent, whose own derivative is
  the backend's second-order product). With these, `jax.jvp`, `jax.grad`, `jax.jvp(jax.grad(.))`
  and `jax.grad` of a directional derivative all compose through the scan. That gives tangents,
  and Hessian-vector products of a transient cost, which Gauss–Newton and Newton–CG need.

Both kinds run the same solver and give the same gradient.

### The solvers behind the node

A solver is a backend behind the one node engine (`solver/backend.py`): it owns a warm solver
context and exposes `solve` and `adjoint`, and only state-sized vectors cross the seam.

- **The owned FO solver** (`solver/fo/`): Albany's first-order residual written as a plain JAX
  function on the prismatic finite-element grid MALI builds, with the physical laws imported from
  `parameterizations/`. PETSc solves it: Newton–Krylov with a two-level multigrid preconditioner.
  The Jacobian is assembled from `jacfwd` of the residual's own element kernels
  (`solver/fo/jacobian.py`), so the forward, the adjoint and the second-order products share one
  statement of the physics.
- **The toy backend** (`tests/unit/toy.py`): a small residual solved in process, behind the same
  engine with no special cases. It is the tests' own: a run never uses it.
- **SIA** (`solver/sia.py`): the shallow-ice velocity, closed-form and local, translated from MALI's
  `li_sia_solve`. It needs no node: every derivative comes from autodiff.

## The layers

The model is composed from layers, each with one role. `tests/unit/test_architecture.py` enforces
the import directions between them.

| layer | home | holds |
|---|---|---|
| mesh | `mesh/` | the MPAS Voronoi mesh; every spatial operator goes through `mesh/operators.py` |
| configuration | `core/` | MALI's options (`config.py`, its census `coverage.py`, `streams.py`), the declared variants (`variants.py`) and the performance options, as data |
| prognostic equations | `conservation/` | mass, energy and tracer transport |
| forcing | `forcing/` | prescribed source terms, functions of space and time only |
| parameterizations | `parameterizations/` | state-derived laws: friction, melt, calving and front, extent, hydrology |
| solver | `solver/` | the velocity node, the FO solver, SIA; MALI's output format (`solver/mali/`) |
| model | `model.py` | the composed model and the time coupling |
| runtime | `runtime/` | the MPI world, rank-0-drives transport, the launch, a run's record |
| optimizer | `optimize.py` | the methods (L-BFGS, Gauss–Newton, Newton–CG) and their dispatch |
| objective | `inversion/` | the 4D-Var cost: weights, misfit under an error covariance, prior, Tikhonov regularizer |
| data | `data/` | observation sets on a case's cells, the operator that forms the model's value of each, and readers that open a source in place |

Three rules hold the layers apart:

- No physics module imports a solver backend.
- `forcing/` takes no state.
- A law is written once, in `parameterizations/`, and every solver imports it.

Adding a capability is one more entry in its category of `compose`, not an edit across the model.

## Inversion

An inversion fits the controls (for example the basal friction field) so that a transient matches
observations. The work splits three ways:

- `data/` builds the observation sets on a case's cells: values, errors, epochs, footprint, and the
  operator that forms the model's value of each.
- `inversion/` assembles the 4D-Var cost: the misfit under an error covariance, which may couple
  sets, and the prior and Tikhonov regularizer.
- `optimize.py` minimizes it: L-BFGS, plain or preconditioned by the prior's metric or its
  area-balanced form (`inversion/problem.py`), and Gauss–Newton and Newton–CG under a trust region
  or a line search. The optimizer never defines a cost.

The gradient is `jax.grad` of the cost through the scan, and a Hessian-vector product is
`jax.jvp(jax.grad(.))` under the `primitive` node. An inversion builds its model with the same
`Model.from_case` a forward run uses.

## MPI: rank-0-drives

The FO solver runs under MPI with PETSc's own MPICH. Under rank-0-drives, the default at more than
one rank, rank 0 runs the whole model once: the scan, the conservation steps, the forcing, the
output. Every other rank holds only a solver context, with no model, mesh or forcing. When rank
0's solver context reaches a PETSc collective (an assembly, a solve, an adjoint), it broadcasts
the command and the workers enter it. The trajectory is bitwise the one
in which every rank runs the whole model, and the memory of the replicated copies is saved
(`runtime/petsc.py`, `rank0_drives`; `docs/performance.md`).

## Configuration

A case is a MALI case directory, read as MALI reads it. Departures from MALI are declared variants,
and how a run is computed is a set of performance options. `docs/variants.md` describes all three
kinds, `docs/performance.md` each performance option, and `docs/fidelity.md` how the translation is
held to MALI.
