# Running the gates

Every run tests this checkout's own `src/jaxmali`. `tests/conftest.py` refuses a session that
imported `jaxmali` from anywhere else. A shared environment's editable install can point at another
checkout, so set `PYTHONPATH=<checkout>/src` when it does. The report's header line names the
directory `jaxmali` was loaded from.

```bash
source .venv/bin/activate                   # the environment the root README makes
export PYTHONPATH=$PWD/src

python -m pytest -n 16                      # the small rows: unit tests and the architecture test

# the solve tiers run under a launch's page policy, read by glibc as the process starts
export GLIBC_TUNABLES="$(python -m jaxmali.runtime.launch --page-policy)"
python -m pytest -n 8 -m fidelity           # the gates against MALI and the FD gradient gates
python -m pytest -n 8 --dist loadfile -m "petsc and not timing" tests/petsc
python -m pytest -m "petsc and timing" tests/petsc   # the timing rows, alone on the machine
```

The default run selects `not fidelity and not petsc` (`pyproject.toml`). It needs no reference
data and no solver. The PETSc tier runs in two passes: its rows in parallel, a file's rows on one
worker, then the rows marked `timing`, one at a time, because a wall-clock ceiling holds only with
nothing else running. The page policy is the one every launched FO run uses, so the solve tiers'
timings and memory figures are read in the environment they predict.

## What a run needs

Each tier declares the memory one worker holds at its peak and a floor below which a broad
selection of it (a directory, as each command above is) is refused (`_TIER_NEEDS` in
`tests/conftest.py`). A session reads its host as it starts: the memory available (the kernel's
`MemAvailable`, within the control group's limit) and the cores free (the CPUs the session may use,
less the one-minute load). It caps the workers, `-n N` and `-n auto` alike, to the cores free and to
the memory available over the largest per-worker need of the tiers it selects. It refuses a broad
selection of a tier whose floor the host lacks, and names the figure; one file or row still runs.
The report's header shows the sizing (`host: … workers 8 of 16 asked, at 5.2 GiB each`).

| tier | workers | memory per worker | floor | measured |
|---|---|---|---|---|
| default | 16 | 5.2 GiB | 5.2 GiB | one worker's peak 3.69 to 5.17 GiB; 8.93 GiB at two workers |
| `petsc` | 8 | 9.0 GiB | 9.0 GiB | about 2.5 GB a worker at `-n 8`, the worst worker 8.90 GiB |
| `fidelity` | 8 | 9.5 GiB | 16 GiB | 9.49 GB of pytest beside MALI; a 15 GB host killed it twice |

The tiers run in parallel with pytest-xdist's `-n`, at the workers above (`-n auto` takes the
host's cores); either way the cap applies. The reference harness sizes MALI's runs the same way
(`tools/mali_reference/README.md`, Resources).

## What the directories hold

| directory | rows | mark |
|---|---|---|
| `unit/` | small rows at 0 solves: laws, operators, configuration, the registry, the architecture test, and comparisons with committed banks of MALI's results (`docs/fidelity.md`) | default |
| `benchmarks/` | gates against MALI's and Albany's output: MALI ran, we read and compare; and the production case's finite-difference gradient gate (`benchmarks/test_transient_adjoint_hist08.py`) | `fidelity` |
| `gradient/` | the coupled gates against MALI's evolution (transport, basal melt, front maintenance, thermal, stiffness), the mask staircase, and finite-difference gradients through the scan on the toy backend, in float64 (`gradient/fd_harness.py` is their harness) | `fidelity` |
| `integration/` | forward runs end to end, and a case's inputs against MALI's | `fidelity` |
| `petsc/` | the FO solver in process; rows named `np2` or `np4` launch PETSc's own `mpiexec` | `petsc` |
| `harness/` | the scripts the MPI rows launch; not collected as tests | |
| `baselines/` | the banks of MALI's results with their capture (`CLAUDE.md`, rule 3), the banks other rows read, and the pre-fix sources the negative controls load (`baselines/banked/pre_fix/`) | |

The `fidelity` and `petsc` marks are set by directory at collection (`tests/conftest.py`). Other
marks: `timing` (the row asserts a wall-clock time and is valid only with nothing else running on
the machine), `gradient`, `benchmark` and `solver`.

## The environment

The default run compares with the banks of MALI's results committed in `tests/baselines/banked/`.
The other tiers read MALI's cases and outputs from directories outside the repository, named by
these settings:

- `JAXMALI_DATA`: the data root, under which the staged cases (its `reference` and `inversion`
  directories) and the banked fixtures live.
- `JAXMALI_REFERENCE_DIR`: MALI's reference bundles (`src/jaxmali/reference.py` names each one,
  its MALI test case and the gates that read it), usually `$JAXMALI_DATA/reference`.
- `JAXMALI_RUNS_DIR`: MALI's own runs that the gates compare with, usually
  `$JAXMALI_DATA/artifacts`.
- `JAXMALI_ARTIFACTS_DIR`: where a row keeps the evidence it banks (`measurement_memo` in
  `tests/conftest.py`); unset, `jaxmali-artifacts-<uid>` under the temporary directory, one per
  user.

A bundle or a run of MALI is MALI's output on a MALI case: `tools/mali_reference/README.md` builds
MALI from public sources and runs it, and COMPASS sets a case up from MALI's public input database
(as `examples/forward/README.md` sets hist_08 up).

A row whose data is absent **skips**, and its message names the variable or file it needs. A skip
therefore means the row's data is absent, never that it passed.

**Some rows read MALI's runs that are not yet published**, so they skip outside the environment
that holds them. Their cases are public, MALI's and COMPASS's, but MALI's runs of them are not
published yet. The banks of MALI's results made from those runs are committed
(`baselines/banked/`), so the rows that read a bank run everywhere.

## Reading a result

- **Evidence comes before the asserts.** A row that measures prints what it measured first, so a
  red row still shows the numbers. Run with `-s` to see them.
- **Every row can fail.** A gate carries a negative control that is red on the defect it targets.
  Most run it in the row, on a copy with the defect injected, and assert that it fails. The
  control's injection is checked to have landed before its verdict is read.
- **A row whose physics does not act is an error, not a pass.** `assert_physics_live` (in
  `tests/conftest.py`) raises `COVERAGE` when the term a row targets is below the size the row can
  discriminate on its fixture.
- **Bands are stated in the row**: bitwise where both sides run the same arithmetic, about 1e-5
  where the two solvers differ, and a measured floor for a trajectory (`docs/fidelity.md`). A band
  is never widened to admit a disagreement that is not understood.
- A declared variant's gate runs with the variant selected (`docs/variants.md`).
