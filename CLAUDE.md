# jax-mali

jax-mali is a differentiable translation of MALI, the MPAS land-ice model. JAX owns the prognostic
time loop: thickness, temperature and the forcing records advance in one traced `lax.scan`. The
first-order (Blatter–Pattyn) velocity is quasi-static: each step solves it to convergence, and it
enters the scan as one implicit-differentiation node. Gradients, tangents and Hessian-vector
products of a whole transient therefore come from JAX's transformations of that scan.
`docs/design.md` explains the structure; `docs/performance.md` explains the options that make it
fast.

## How the harness works

1. **MALI is the reference.** Every translated rule is held against MALI's own output on a MALI
   test case (`docs/fidelity.md`). A divergence from MALI is work, not an observation: read MALI's
   source first, localise the cause with plain scripts, keep a hypothesis table with `file:line`,
   fix it in the right layer, and gate the fix against MALI's reference. A departure that cannot
   be closed becomes a declared variant (below). It is never recorded and left.
2. **Every gate and test must be able to fail.** A gate carries a negative control that is red on
   the defect it targets, and states why its fixture exercises the mechanism (the mechanism acts in
   MALI's output). Before reading a control's verdict, check that its injection landed. A gate
   that cannot fail is not evidence. A tolerance is never widened to admit a disagreement that is
   not understood.
3. **MALI's results come from banks, never from copies of its code.** A row that compares with a
   committed bank of MALI's results (`tests/baselines/banked/mali_*`) is a fast row: reading it
   costs no solve and needs no reference data, and only making it needs MALI. A test's reference is
   never a copy of MALI's code in Python, which is our reading of MALI's source. A bank changes only
   when code replaces it, and the replaced one is kept at its hash. The exception is a bank of
   MALI's own results: the pinned reference makes and re-makes it at its commit, through
   `tests/baselines/core.py`'s capture with its reason declared, and a superseded one is left to
   git (`docs/fidelity.md`).

The gates and their banks hold the model to MALI. The fidelity harness's support is in `src/`:
`reference.py` registers the MALI reference cases the gates read, and `validation/` holds the
metrics and conformance checks they compare with.

## Configuration

jax-mali's configuration follows MALI's. A case is a MALI case directory: `namelist.landice`,
`streams.landice` and `albany_input.yaml` are read as MALI reads them, and an option is supported,
constrained, ignored with a reason, or refused, never silently defaulted. `namelist.jaxmali` beside
them carries two further kinds of entry:

- **declared variants**: a departure from MALI's arithmetic or physics. Each names MALI's value,
  reduces to it where it does not act, and is gated against MALI. A forward default is MALI's.
- **performance options**: how a run is computed (stores, preconditioners, retention,
  placement). They never change what is computed beyond solver tolerance.

The MALI version a case reproduces is part of its configuration. `docs/variants.md` shows how a
variant is declared.

## Layers

The layers are part of the harness. Code goes in the layer its role names, and
`tests/unit/test_architecture.py` enforces the layers stated here.

| layer | home | holds |
|---|---|---|
| mesh | `mesh/` | the MPAS Voronoi mesh; all spatial operators go through `mesh/operators.py` |
| configuration | `core/` | MALI's options (`config.py`, its census `coverage.py`, `streams.py`), the variants (`variants.py`) and the performance options, as data |
| prognostic equations | `conservation/` | mass, energy and tracer transport |
| forcing | `forcing/` | prescribed source terms, functions of space and time only |
| parameterizations | `parameterizations/` | state-derived laws: friction, melt, calving and front, extent, hydrology |
| solver | `solver/` | the velocity node (`diagnostic.py`), the owned FO solver (`solver/fo/`), SIA; MALI's output format (`solver/mali/`) |
| model | `model.py` | the composed model and the time coupling: a run is `Model.from_case`, then `Model.run` |
| runtime | `runtime/` | the MPI world, rank-0-drives transport, the launch, a run's record |
| optimizer | `optimize.py` | the methods (L-BFGS, Gauss–Newton, Newton–CG) and their dispatch; never defines a cost |
| objective | `inversion/` | the 4D-Var cost: the weights, the misfit under an error covariance that may couple sets, the prior, the Tikhonov regularizer; the case-target readers |
| data | `data/` | observation sets on a case's cells (values, named errors, epochs, footprint), the operator that forms the model's value, and the general classes that read a source in place |

No physics module imports a solver backend. `forcing/` takes no state. Laws are written once in
`parameterizations/` and the solvers import them.

**Placement.**

- Configuration is data: read once from the case's files into `Config`, never at the point of use.
- Name the layer first. When no layer fits, stop and ask; do not tuck the work into the nearest
  module.
- Minimal surface within a layer: extend an existing function or class, and the existing protocols
  (`solver/base.py`, `solver/backend.py`, `mesh/operators.py`), before adding one. A missing layer
  is not surface growth.
- Time coupling is `model.py`'s. Nothing else steps the model.
- Inversion work stays in `inversion/` and `optimize.py`. A change to a model layer made for an
  inversion states why it cannot live there.
- Code that participates in the model sits inside the architecture test's sweep. Work that lands
  outside the walked tree extends the walk in the same commit.
- No product or study is named in code, tests or banks. What a calibration uses is a configuration
  of the general structure. MALI's own option, field and test-case names are MALI's.

## Code rules

Each rule holds in `src`, `examples`, `tests` and `tools`, and names the check that enforces it.
`.pre-commit-config.yaml` runs ruff, pylint, mypy and the code-rule rows
(`tests/unit/test_code_standards.py` and `tests/unit/test_code_rules.py`) at locked versions, and
CI runs it on every push. A rule no check can hold says so, and review holds it.

- **Format.** `ruff format` lays out every file, at most 100 characters a line
  (`line-length = 100`). pycodestyle's errors and warnings (`E`, `W`) and pyflakes (`F`) hold the
  rest, and imports are sorted and grouped (`I`). Imports lead their module, after its docstring
  and a change of `sys.path` or `os.environ` (`E402`), or after a call that sets what they read:
  `jax.config.update`, the precision of the arrays the imported modules build as they load.
  Ruff reads no such call, so
  `test_an_import_follows_only_imports_and_what_sets_what_it_reads` holds `E402` in its place.
- **Imports.** A module imports what it uses (`F401`). A package's `__init__.py` re-exports through
  `__all__`; `noqa: F401` there is the one inline suppression the checks accept
  (`test_no_inline_suppression_but_a_kept_import_in_an_init_module`). A private name stays in
  its module: no module imports another's private name (`PLC2701`,
  `test_no_module_imports_another_modules_private_name`) or a private module of the tree, and a
  library's private module only where the library exports no route to what the code needs
  (jax's `jax._src`, the standard library's `_thread`;
  `test_only_a_library_s_private_module_is_imported`). No code uses another object's private
  member that the tree defines (`SLF001`); a member the tree defines nowhere (a library's with no
  public query, such as a jitted function's `_cache_size`) and a member of a module built from
  another commit's source (a pre-fix arm's) are the case
  (`test_a_private_member_the_tree_defines_is_used_only_by_its_object`). Ruff cannot tell the
  tree's privates from a library's, so these rows hold `PLC2701` and `SLF001` in its place.
- **Annotations.** Every function's arguments and return are annotated (`ANN`), and mypy checks
  that the annotations hold (`[tool.mypy]`; each conftest alone, since pytest imports each as
  `conftest`). It runs at its defaults, which check the body of every annotated function;
  `--strict` asks JAX's `Array` and NumPy's `ndarray` for a precision they do not carry, so it
  would demand annotations rather than find wrong types. mypy reads the dependencies' own types,
  and petsc4py's from the stubs of its locked sdist where it is not installed
  (`.github/petsc4py_stubs.py`). An import it cannot read as written is named in an override
  with its reason: a dependency the project does not carry, one that ships no type marker, or a
  test module imported in package form.
- **Docstrings.** Every public module, class, method and function has a Google-style docstring
  (`D`, `convention = "google"`): a one-line summary, a blank line, then the body. It documents
  each argument (`D417`, and pylint's `missing-param-doc` and `missing-any-param-doc`), what it
  returns (`DOC201`) and what it raises (`DOC501`). A module's docstring leads with its purpose. A
  docstring says what a thing is, does, takes and returns, physics first, keeping MALI `file:line`
  citations, with no history (review).
- **References.** A docstring or comment refers only to what exists: a backticked name resolves in
  the tree or is MALI's. It names no record, section, date or commit, and writes no word in
  capitals for emphasis; an acronym is a name
  (`test_docstrings_and_comments_resolve_and_name_no_record`). A custom derivative rule is named in
  the docstring of a public derivative method, `Model`'s for the model's rules and the inversion's
  for its own (`test_every_custom_derivative_rule_is_named_where_its_derivative_is_documented`).
  No code is commented out (`ERA`).
- **Size.** A function's complexity is at most 10 (`C901`, `max-complexity = 10`). It has at most
  6 returns (`PLR0911`, `max-returns = 6`), 12 branches (`PLR0912`, `max-branches = 12`),
  15 locals (`PLR0914`, `max-locals = 15`), 50 statements (`PLR0915`, `max-statements = 50`),
  5 terms in one condition (`PLR0916`, `max-bool-expr = 5`) and 5 nested blocks (`PLR1702`,
  `max-nested-blocks = 5`). Its arguments are not counted: a physics function takes the mesh, the
  state, its fields and the configuration, and jax addresses arguments by position (vmap's
  `in_axes`, jit's `static_argnums`, custom_vjp's `nondiff_argnums`). A class has at most 20 public
  methods (`PLR0904`, `max-public-methods = 20`), and a module at most 3,000 lines (pylint's
  `too-many-lines`, `max-module-lines = 3000`): a module too long to read as one splits along what
  it holds, and one long because it holds one coherent set stays whole. Seven modules over it are
  excepted from this rule alone, in `.pre-commit-config.yaml`, where pylint's second hook runs
  every other check on them: `src/jaxmali/model.py`, `src/jaxmali/optimize.py`,
  `src/jaxmali/solver/fo/assembly.py`, `src/jaxmali/solver/fo/head.py`,
  `src/jaxmali/solver/fo/solve.py`, `tests/petsc/test_fo_adjoint.py` and
  `tests/petsc/test_fo_transient.py`. The exception holds only modules over the limit
  (`test_only_the_modules_over_the_length_limit_skip_its_check`). Function size is deferred in
  seven files, excepted from the size rules alone (complexity, returns, branches, locals,
  statements, terms in one condition, nesting and public methods) in ruff's `per-file-ignores`,
  and pass every other check: `src/jaxmali/inversion/run.py`, `src/jaxmali/runtime/run.py`,
  `src/jaxmali/solver/fo/assembly.py`, `src/jaxmali/solver/fo/head.py`,
  `src/jaxmali/solver/fo/solve.py`, `tests/petsc/test_fo_adjoint.py` and
  `tests/petsc/test_fo_transient.py`.
- **Scope.** A name lives at its narrowest scope (review). A public function is used by another
  module, and a public method by code outside its class; one used only at home is private
  (`test_a_public_function_or_method_is_used_outside_its_module_or_class`). A method that never
  uses `self` is a function (`PLR6301`); a method a subclass overrides with one that uses `self`
  is the case, a hook the class's own code reaches through `self`. Ruff cannot see the override,
  so `test_a_method_not_using_self_is_a_function_unless_a_subclass_override_uses_self`
  holds `PLR6301` in its place.
- **Layers.** Code sits in the layer its role names (the table above). Each top-level entry of the
  package is a home the table names (`test_each_src_entry_is_a_layer_home_CLAUDE_md_names`), no
  layer imports one it may not (`test_imports_follow_the_layers`), forcing takes no state
  (`test_forcing_takes_no_state`), and the owned solver imports its laws and spells none of their
  constants (`test_the_owned_solver_imports_its_laws_and_defines_none`). Each is red on its
  injected violation (`test_each_rule_is_red_on_its_injected_violation`).
- **`src`.** It holds Python modules and the data they read, and a launcher is a Python entry point
  (`test_src_holds_python_modules_and_the_data_they_read`). Nothing names a machine but the MPI
  rank count, and a bank records the host it was read on
  (`test_nothing_names_a_machine_but_the_mpi_rank_count`). Functions are pure on pytrees, state is
  frozen dataclasses, and nothing is mutated in place. A placeholder raises `NotImplementedError`
  stating its contract; there is no silent stub, and an `except` names the errors it means (review).
- **No exceptions.** The exception list (ruff's `per-file-ignores`) excepts files that exist from
  the size rules alone, pylint ignores no path and mypy excuses no module
  (`test_the_exception_list_is_one_list`), and a file leaves the list once its functions are within
  the size rules. No inline suppression (`noqa`, `fmt: skip`, `type: ignore`, a coverage pragma)
  stands in for a rule (`test_no_inline_suppression_but_a_kept_import_in_an_init_module`); where a
  rule cannot apply, its statement here names the case and the check that holds it. This section
  states every rule the checks enforce (`test_claude_md_states_every_rule_a_check_enforces`).

## Working

- Search before computing: the module's docstrings, then `docs/`, then MALI's source, then a run.
- Plain Python for localisation, pytest for gating: write the gate once the answer is known.
- Gradient tests run in float64. A measuring test writes its evidence before its asserts.
- Before every commit, over the whole tree: `ruff format`, `ruff check`, pylint (in its own tool
  environment, through its two hooks: `pre-commit run pylint --all-files`), mypy
  (`python -m mypy`, and each conftest alone) and the code-rule rows (the code rules above).
