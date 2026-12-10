# Fidelity: holding the translation to MALI

MALI is the reference. Every rule jax-mali translates from MALI is held against MALI's own output on
a MALI test case, and a divergence from MALI is work to close, not an observation to record. This
document describes the parts of the harness that do this, and the conventions for closing a
divergence.

## The harness

### 1. The MALI pin

`configs/mali.jaxmali` selects MALI's value at every declared-variant site (`docs/variants.md`).
Every gate that compares with MALI loads it (`reference.named_config_modes("mali")`,
`reference.pin_mali_modes`, `reference.pin_mali_config`), so it runs MALI's arithmetic and never
inherits a default. `tests/unit/test_registry_separation.py` holds the file to the registry's
MALI values.

### 2. The namelist census

`core/coverage.py` classes every MALI option `core/config.py` reads (`SUPPORTED`, `CONSTRAINED`,
`IGNORED`). An option is supported, constrained to the values implemented, ignored with a stated
reason, or refused. None is silently defaulted. Supporting an option is a claim about a set of
operations, so `CONFIG_OBLIGATIONS` names each operation MALI performs under a supported option.
Each is cited to MALI's source, with the callable on our side that performs it. A resolver refuses a
composition that lacks the data an obligation needs, exactly as it refuses an unsupported option.
`validation.conformance` counts the obligations against a case's census.

### 3. The reference registry

`src/jaxmali/reference.py`'s `REGISTRY` names each MALI reference bundle. Each entry gives the
MALI test case that made it (its COMPASS test), its run directory, and the gates that read it, or,
where none does, a recorded reason it is kept. `reference.resolve` refuses a bundle whose declared
run directory is absent, and `python -m jaxmali.reference list` prints the registry. The bundles
live under `JAXMALI_REFERENCE_DIR`.

### 4. Source citation

A translated rule cites MALI's source as `file:line`, for example `mpas_li_calving.F:3892-3924`.
These citations are kept when prose is trimmed: they are how a reader checks the translation. The
MALI field registry jax-mali reads is banked from MALI `fab1754df3`, and its provenance is recorded
in `solver/mali/registry.json`. A rule that differs between the two MALI builds a case may
reproduce names the build in its citation (`docs/variants.md`).

### 5. The comparison row

A gate that holds a rule to MALI:

- reads MALI's output through `solver/mali/output.py`;
- runs ours at MALI's configuration (the pin above);
- compares within a stated band: bitwise where both run the same arithmetic, about 1e-5 where the
  two solvers differ, and a measured floor for a trajectory;
- asserts coverage: the mechanism acts in MALI's output on the fixture, so the comparison can see
  it (a state where nothing is near a switch cannot fire);
- writes its evidence before its asserts, so a red row still shows what it measured;
- carries a negative control that is red on the defect it targets. Before the control's verdict is
  read, the injection is checked to have landed.

A declared variant is gated with the variant selected. A gate run at the default cannot see it.
`validation/` holds the metrics and conformance checks these rows use.

### 6. Banks of MALI's results

A comparison row can read MALI's output from a committed bank rather than a staged case:
`tests/baselines/banked/mali_<mechanism>.{json,npz}`. The `.npz` holds the fixture's mesh and
inputs, and the fields MALI wrote at its runs' start and after their step. The `.json` holds each
array's digest, each run's options, and the provenance the reference wrote beside the runs: the
build, the image, MALI's commit and the pins of the recipe that rebuilds the container.

- **Read by a fast row.** Reading a bank costs no solve and needs no reference data, so a row that
  reads one runs in the default `pytest` set (the `mali_bank` fixture). Only making the bank needs
  MALI. The reader refuses an array that is not the one its leaf names.
- **No copy of MALI's code.** A test's reference is MALI's output, never a copy of MALI's code in
  Python. A copy is our reading of MALI's source, tied to the build it was read from, so it holds
  nothing against MALI.
- **Made by the reference.** A script beside the harness writes the fixture
  (`tools/mali_reference/author_*_fixture.py`), a state in which the mechanism visibly acts in
  MALI's output. MALI runs it in its container at the pinned commit
  (`tools/mali_reference/run_staged.sh`), and `tests/baselines/capture_mali_bank.py` captures the
  runs through `tests/baselines/core.py`'s capture. The row asserts the mechanism's reach from
  MALI's own fields. `tools/mali_reference/README.md`'s Fixtures section gives each fixture, the
  state it sets, and how its runs become a bank.
- **Fixed, with one exception.** A bank changes only when code replaces it, and the replaced bank is
  kept at its hash, because a re-bank must never settle a red on unchanged code. A bank of MALI's
  own results is the exception: it records the reference, not our code. The reference makes and
  re-makes it at its pinned commit, through the capture with its reason declared (`--because`),
  and a superseded one is left to git, since it names a commit that is no longer the reference.

## Closing a divergence

When ours and MALI's disagree:

1. **Ask the coverage question first.** Is the cell inside a set that an existing MALI-validated
   probe covers? If it is, that probe should have seen the disagreement, and the question is why it
   did not. If it is not, nothing has held the cell against MALI yet.
2. **Read MALI's source first**, then our own source for the same rule. The answer is usually in
   one of them.
3. **Localise with plain scripts.** Start from the smallest reproducer, from banked states, before
   any sweep. Trace the divergence to the operation where it starts before proposing any remedy.
4. **Keep a hypothesis table** with `file:line` for each candidate, on both sides, and the
   evidence for and against it.
5. **Fix it in the right layer** (`CLAUDE.md`'s layers). Do not patch a solver to absorb one state.
6. **Gate the fix against MALI's reference**, with a negative control that is red on the tree
   before the fix.

A departure that cannot be closed becomes a **declared variant**: it names MALI's value, reduces
to it where it does not act, and is gated against MALI (`docs/variants.md`). It is never recorded
and left.

A tolerance is never widened to admit a disagreement that is not understood.

## What only a whole run holds

Most rules are held against MALI one at a time: a row runs the rule on MALI's own state, or steps
the model on MALI's saved velocity (`tests/benchmarks/test_vs_mali.py`'s dome rollout), and
compares with MALI's output. Four properties of the coupled evolution are held only by comparing
whole runs with MALI's, where the model's velocity also differs from MALI's: on MISMIP+ at 8 km,
the composed run under the `mismip` melt (`tests/petsc/test_fo_composition.py`) and the
free-running transient (`tests/petsc/test_fo_transient.py`), and on hist_08 the staged 15-year
series (`tests/benchmarks/test_adaptive_dt.py`).

- **Multi-step transport at a moving grounding line.** The single steps and the per-edge flux
  have their own rows.
- **Each cell's evolution under a sub-shelf melt.** The `mismip` melt's per-step flux is held on
  MALI's states (`test_mismip_bmb_flux_reproduces_global_stats`).
- **Each cell's evolution with the calving front's restore.** The restored volume per step is held
  on MALI's states and velocities (`test_restore_flux_reproduces_total_calving_flux`).
- **The closure of the temperature–velocity loop**: which temperature a solve reads and which
  heating a step reads. Each edge has its own row: the flow factor from temperature, the FO
  assembly at the temperature-based viscosity, the dissipation heating against MALI's, and the
  temperature step.

A divergence in one of the four shows only in a whole run, beside the velocity's own difference.
Holding one in isolation needs a fixture whose MALI run writes its velocity at every step, and a
row that steps the model on it, as the dome rollout does.
