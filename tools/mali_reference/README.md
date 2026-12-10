# MALI reference harness

The harness runs MALI, the reference jax-mali is held to (CLAUDE.md, rule 1). It stages a case,
runs it at a pinned build, and harvests the output into a bundle. Gates read the bundles, and the
banks of MALI's results are made from them (`docs/fidelity.md`).

## Settings

`settings.sh` holds the reference's settings, and every script here sources it. A setting already
in the environment is kept, so a run selects another build, container or root without an edit.

| setting | what |
|---|---|
| `MALI_REFERENCE_BUILD` | the build, named by its MALI commit: `fab1754df3` (default) or `ff9d3cc150` |
| `MALI_REFERENCE_DIGEST` | the image ID of the build's container, which the caller passes |
| `MALI_REFERENCE_MALI_COMMIT`, `MALI_REFERENCE_ALBANY_COMMIT` | the build's MALI and Albany commits |
| `MALI_REFERENCE_RECIPE`, `MALI_REFERENCE_PINS`, `MALI_REFERENCE_PIN_<name>` | the recipe that builds the container, and the build's pins |
| `MALI_REFERENCE_SOURCE`, `MALI_REFERENCE_MODEL` | the MALI source and executable inside the container |
| `MALI_REFERENCE_COMPASS_VERSION`, `MALI_REFERENCE_CONDA`, `MALI_REFERENCE_COMPASS_ENV`, `MALI_REFERENCE_COMPASS_CFG` | COMPASS, which stages the cases |
| `MALI_REFERENCE_WORK_ROOT`, `MALI_REFERENCE_BUNDLE_ROOT` | where runs work and where bundles are harvested |

A build is a set of pins: the commits of MALI, Albany, Trilinos, Scorpio and COMPASS, the Ubuntu
image under them, the commits of Albany's container files, and the build options.
Both builds hold MALI, Albany and COMPASS, so either stages a COMPASS case and runs it.

| pin | `fab1754df3` | `ff9d3cc150` |
|---|---|---|
| MALI (MALI-Dev) | `fab1754df3` | `ff9d3cc150` |
| Albany | `94618f8977` | `dfe1ca372c` |
| Trilinos | `b3fa71fbda` | `3c043582e1` |
| Scorpio | `6d4f2f3d4a` | `0ccd7b061e` |
| COMPASS (MPAS-Dev) | `0e2066c614` | `0e2066c614` |
| Albany's `gcc-serial` and `mali-gcc-serial` files | `94618f8977`, `ef0b4738ec` | `94618f8977`, `ef0b4738ec` |
| Ubuntu 24.04 image | `sha256:84e77dee7d…` | `sha256:a2d43bffc4…` |
| Albany as shared libraries | no (Albany's own) | yes |
| Albany's FAD types | Albany's own | SLFad, size 24 |
| MALI with FastIsostasy | no | yes |

- `fab1754df3` is the build of the banks the image at `sha256:4169d20cd39f…` made, the production
  case's among them, and of COMPASS's land-ice bundles; it rebuilds that image's MALI, Albany and
  COMPASS.
- `ff9d3cc150` is the build of the authored fixtures' banks. Its
  options are those of the image at `sha256:3383bcbdca7a…`, which held MALI `175ca1c47b`: MALI-Dev's
  `ff9d3cc150` and one commit after it, which changes only the FastIsostasy submodule's URL and
  commit. Its Ubuntu is the one under that image's base. The runs of the banks that
  image made, rerun from their own inputs in this build, write the same values
  (Reproducing a bank).

COMPASS is MPAS-Dev's `0e2066c614` in both, the last commit before its deployment moved from
`conda/configure_compass_env.py`, which Albany's `mali-gcc-serial` file runs, to `deploy.py`.

`run_case.sh` and `run_staged.sh` refuse a container whose MALI source is not the build's commit.
A bundle's `manifest.json` records the build's image ID, commits, recipe and pins, and
`run_staged.sh` writes the same record (`mali_reference.json`) beside its run. A MALI built
outside a container is selected the same way: `MALI_REFERENCE_SOURCE` and `MALI_REFERENCE_MODEL`
point at the build, and `MALI_REFERENCE_MALI_COMMIT` names its commit.

## Building the references

One recipe builds every reference from source, at the pins `settings.sh` holds for the build:
`build_container.sh <build> <image name>`. It needs Docker Engine with BuildKit and `docker buildx`
(Docker's own packages for Ubuntu carry both), `git` and `curl`, a user in the `docker` group, and
access to github.com, Docker Hub, Ubuntu's archive and conda-forge. On a 32-core host a build
compiles for about 50 minutes. The two builds side by side held 17 GiB of memory at their peak, left
images of 18.2 and 18.3 GB, and took 60 GB of disk together, build cache included. From the
repository root:

```bash
tools/mali_reference/build_container.sh fab1754df3 mali-ref:fab1754df3
tools/mali_reference/build_container.sh ff9d3cc150 mali-ref:ff9d3cc150
```

The recipe is Albany's own container files, fetched from github.com/sandialabs/Albany at their
pinned commits rather than copied, base included:

1. Albany's `tools/containers/gcc-serial` (Ubuntu's compilers, MPI and libraries, and Trilinos at its pin)
   on Ubuntu 24.04 pinned by digest, through a BuildKit named context that takes the place of the
   file's floating `FROM` (`docker.io/ubuntu:latest`).
2. Albany's `tools/containers/mali-gcc-serial` (Albany, Scorpio, MALI and COMPASS) on gcc-serial.

apt installs from Ubuntu's own archive, as Albany's files do, so a build's packages are the
versions the archive holds when it runs. The reference's provenance is its source commits, which
the pins hold; Ubuntu's package set under the image the banks were made with is not one of them.

Where `mali-gcc-serial` lacks an option a build sets (Albany's shared libraries, its SLFad size,
MALI's FastIsostasy), the script extends the fetched file, each edit checked to land once and
marked in the file it edits; the build's log shows the difference from Albany's file. Every build
argument is a pin: a file declaring an argument no pin sets is refused, and the Dockerfile
frontend is pinned by digest. Another version is built by changing the pins. The script checks
each stage as it lands (the Ubuntu layer under gcc-serial is the pinned image's, the container's
MALI is the pinned commit), and its last line is the container's image ID. A build that fails
resumes at the step that failed when the same command is run again.

## Reproducing a bank

A bank of MALI's results (`docs/fidelity.md`) records the runs it was made from, and a build
reproduces it from those runs' own inputs: rerun each run in the build's container as it was run
(the fixtures' runs through `run_staged.sh` at one rank; a case's runs at the ranks its bank
records), then capture the bank again with `tests/baselines/capture_mali_bank.py` (`--because`
naming the build) and compare it with the committed one (`git diff`). The arrays' digests and the
runs' settings are the comparison. The provenance (the build, its image ID, the `git_version` MALI
writes) names the build and differs by design, and so does a run's namelist where `run_staged.sh`
sets the I/O layout (`config_pio_num_iotasks`), which changes no value written.

## Running

The scripts run inside the build's container as the `runner` user (uid 1001, as Albany's
`gcc-serial` file makes it), with this repository and a scratch directory mounted at the same paths,
and the container's image ID passed as `MALI_REFERENCE_DIGEST`. A directory a run writes must be
writable by that uid (`chmod a+rwX`, or owned by 1001):

```bash
docker run -d --name ref --entrypoint sleep -v "$PWD:$PWD" -v /scratch:/scratch \
    mali-ref:fab1754df3 infinity
docker exec -u runner -e MALI_REFERENCE_DIGEST="$(docker inspect -f '{{.Image}}' ref)" ref \
    bash -lc "cd $PWD && tools/mali_reference/run_case.sh landice/dome/2000m/fo_smoke_test /scratch/work/dome"
```

A staged case runs the same way at the other build: `MALI_REFERENCE_BUILD=ff9d3cc150
tools/mali_reference/run_staged.sh <run_dir> <ranks>` in a container of
`mali-ref:ff9d3cc150`.

## Scripts

- `run_case.sh <test_path> <work_dir> [KEY=VALUE ...]`: `compass setup` and `compass run` for one
  case, with Open MPI's hyperthread count, the `globalStats` member, the output stream topped up to
  the variables the gates read, and COMPASS's `cores_per_node`. `KEY=VALUE` patches
  `namelist.landice`, in Fortran quoting (`'fct'` for a string). Grep the run's log for the option
  to confirm the value MALI parsed.
- `run_staged.sh <run_dir> <ranks>`: MALI on a staged case directory, at the selected build,
  with the run's provenance written beside it. It sets one I/O task at
  stride 1 in the run's namelist, so a case staged at one rank count runs at any other: MALI
  refuses a stride past the run's ranks, and the I/O layout changes no value written.
- `build_container.sh <build> <image name>`: a build's container, built from source by the recipe
  (Building the references).
- `run_batch.sh <cases.tsv> [work_root] [bundle_root] [results_jsonl]`: a list of cases
  (`cases/*.tsv`), each run and harvested.
- `harvest_bundle.py`: copies the mesh, namelist, streams, Albany input, output, `globalStats.nc`,
  logs and `doctoring.json` out of a work directory into a bundle, with a `manifest.json` (the
  build's provenance, and a sha256 per file).
- `setup_mesh_only.sh <test_path> <work_dir> <bundle_dir> <notes>`: `compass setup` only, for a
  case whose solve needs more ranks than the box has. For Humboldt and Thwaites it harvests the
  configuration only: COMPASS makes their meshes in the run step.
- `stage_case_template.py <test_path> <work_dir> <template_dir>`: a COMPASS case staged as a
  zero-duration template, its mesh and input files beside it.
- `patch_streams.py`: the `streams.landice` changes `run_case.sh` makes.
- `build_index.py --bundles-root DIR --out FILE`: every bundle's manifest in one
  `reference_index.json`.

## Resources

The memory each run needs, per rank, so a host can be chosen that holds it:

| run | ranks | peak memory per rank | declared |
|---|---|---|---|
| hist_08 | 1 | 119.5 GB, the run alone on its host | |
| hist_08 | 16 | 13.58 GiB on rank 0 | |
| COMPASS's land-ice cases (`run_case.sh`) | the case's | | 4 GiB (`settings.sh`) |
| the fixtures' one-step runs on small meshes (`run_staged.sh`), each under a second | 1 | 0.13 GiB on the largest process | 1 GiB |
| the assembly-truth solve pass on the humboldt-3km template, the largest it is run on | 1 | 1.43 GiB | 5 GiB |
| the SIA diagnostic's EISMINT2 runs (`author_sia_diag_fixture.py`) | 1 | 0.20 GiB | 1 GiB |

## Fixtures

The `author_*` and `doctor_*` scripts build the fixtures gates read. Each takes a COMPASS case or a
bundle's run directory and sets a state in which its mechanism acts in MALI's output, and the
doctor scripts write the planted cells to `doctoring.json`, which the bundle carries. The steps
they share (copying a case, patching its namelist and output stream, reading its cells, writing
the record) are `fixture_case.py`'s.

A bank of MALI's results (`docs/fidelity.md`) is made from a fixture's runs. For example,
`author_face_melt_fixture.py` writes the front-ablation fixture's cases from a mesh and a build's
default namelist. `run_staged.sh` runs each case at that build, and
`tests/baselines/capture_mali_bank.py` captures the runs as a bank. A fixture that needs a grid
smaller than a COMPASS case's makes one with `make_planar_grid.py`, which runs MPAS's mesh tools in
COMPASS's environment as the dome case does; `author_fct_fixture.py` starts from such a grid.

A bank is captured from MALI outputs that already exist wherever they reach the branch: a registry
bundle's runs, for one, through `tests/baselines/capture_mali_bank.py`'s `BUNDLE_BANKS`, each file
checked against the bundle's manifest; or a run directory's, through
`tests/baselines/mali_run_banks.py`'s `RUN_BANKS`, at the cells where each class of the mechanism
acts in MALI's output (`tests/baselines/mali_run_classes.py`), each output's build
read from its version attribute. A run bank of fields on no cell, the vertical grid's, holds them
whole, with the lines of its runs' files that record a setting or MALI's refusal. A run bank may
also read a partition file of its case (`graph.info.part.<ranks>`, MALI's decomposition at that
rank count), so that a run at one rank is drawn where another decomposition would read a halo. A
fixture is made only for a branch no existing output reaches.
`author_fct_fixture.py`'s mass-balance runs (a floating shelf, surface and basal mass balance on
every arm), its source runs (five sources that leave a layer below zero inside MALI's advective
bound) and its Runge-Kutta runs (the mass-balance case at each of MALI's weight tables, with no
velocity solve between the stages, so the step's record holds the combination) are such.

`author_assembly_truth.py`'s passes are banked through `tests/baselines/capture_mali_bank.py`'s
`ASSEMBLY_BANKS`:
a pass's case with Albany's solution and residual at named Newton iterates, or, from its ascii pass
(`--ascii-only`, no solve), the case with the fields MALI hands Albany at each FE vertex.

The adjoint, shared-direction and transient-trajectory banks are Albany's own results at the
fixtures' states, called through MALI's interface to Albany; each bank's manifest records how it was
made.

### Each fixture, its MALI test case and its banks

The tables map every fixture the gates read to the MALI test case it is made from, the MALI build
its runs are at, and each bank of MALI's results made from it with the commit of this repository
that made the bank. A bank's `because` and `provenance` leaves record the same
(`tests/baselines/banked/mali_*.json`), and a bundle's `manifest.json` records its build. The
builds are `fab1754df3` and `ff9d3cc150` (Settings). The `ff9d3cc150` runs were made in the image
that held MALI `175ca1c47b`, whose code is `ff9d3cc150`'s, so its bundles and banks record
`175ca1c47b`, and the tables name it. A bundle is registered in `src/jaxmali/reference.py`, which names the rows that read it.

**Fixtures the harness authored**, each from a COMPASS case or a planar grid made as COMPASS's dome
case makes one:

| fixture | MALI test case | made by | build | bundles, and banks (commit) |
|---|---|---|---|---|
| front ablation | a planar marine margin, one step under the build's default namelist: the grounded face melt (ISMIP6 and uniform speeds, with and without a shelf) and rate-based calving | `author_face_melt_fixture.py`, `make_planar_grid.py` | `175ca1c47b` | `mali_front_ablation`, `mali_face_melt` (`58cf8062`) |
| FCT | a small planar grid with jittered geometry, one step of thickness and temperature transport at every order MALI accepts; its mass-balance case; that case under Runge-Kutta at order 2 and at order 3 with 3 and 4 stages | `author_fct_fixture.py`, `make_planar_grid.py` | `175ca1c47b` | `mali_fct` (`f75acd63`), `mali_fct_step` and `mali_negative_layer` (`ed087fb4`), `mali_ssp_rk` (`a278d2b6`) |
| assembly truth | Albany's assembled system at each Newton iterate on COMPASS's dome at 2 km, the MISMIP+ 8 km template, the stiffness fixture's case, the humboldt-3km template and the shelf-smoke template with its five thickest cells carved | `author_assembly_truth.py` | `fab1754df3` | `assemblytruth_dome2km`, `_mismip8km`, `_stiffness8km`, `_humboldt3km`, `_shelf_carved`; `mali_grounded_node_pressure` (`a1e9c314`, three passes on the 8 km case, at two constant effective pressures and a field), `mali_depth_integrated` (`1f451269`, humboldt-3km with Albany's depth-integrated model) |
| SIA diagnostic | COMPASS's `landice/eismint2/decomposition_test` at its records 0, 15 and 30, run for no time | `author_sia_diag_fixture.py` | `fab1754df3` | `eismint2_25km_siadiag` |
| per-layer advection | EISMINT2 at 25 km under experiment F's forcing, 200 years at a fixed 1-year step | `author_advection_fixture.py` | `fab1754df3` | `eismint2f_25km_thermaladv200y` |
| thermal evolution | COMPASS's `landice/enthalpy_benchmark/A`, phase 1 warmed to 268.15 K, the column solve alone | `author_thermal_fixture.py` | `fab1754df3` | `enthalpybenchA_1000m_temp100k_warm` |
| ISMIP6 melt | COMPASS's MISMIP+ at 2 km, spun up, with ISMIP6 ocean forcing painted | `author_ismip6_fixture.py` | `fab1754df3` | `mismipplus_2000m_bmbismip6_10y_gl`; `mali_masks_boundary` (`1058d57d`, its record 5) |
| coupled thermal | COMPASS's MISMIP+ at 8 km, spun up, temperature evolving under a temperature-based flow rate | `author_coupled_thermal_fixture.py` | `fab1754df3` | `mismipplus_8000m_coupledtherm10y_gl` |
| stiffness | COMPASS's MISMIP+ at 8 km, spun up, `stiffnessFactor` painted 0.5 to 2.0 | `author_stiffness_fixture.py` | `fab1754df3` | `mismipplus_8000m_stiffness2y_gl` |
| fed tip, hinge, free body | COMPASS's MISMIP+ at 8 km from the restore run, with a planted tongue or piece | `doctor_fedtip_fixture.py`, `doctor_hinge_fixture.py`, `doctor_freebody_fixture.py` | `fab1754df3` | `mismipplus_8000m_fedtip4y_gl`, `_hinge4y_gl`, `_freebody4y_gl` |
| removal | COMPASS's MISMIP+ at 8 km, spun up, with a planted iceberg or grounded islet | `doctor_removal_fixture.py` | `fab1754df3` | `mismipplus_8000m_removalberg10y_gl`, `_removalislet10y_gl` |

**COMPASS's cases as COMPASS sets them up**, run by `run_case.sh` or `run_batch.sh` (`cases/*.tsv`)
at `fab1754df3`, some with one namelist option changed as the bundle's provenance names:

| MALI test case | bundles | banks (commit) |
|---|---|---|
| `landice/dome/2000m/fo_smoke_test`, `landice/dome/variable_resolution` | `dome_2000m_fo_smoke_test_longrun`, `dome_variable_resolution_fo` | `mali_vertical_grid` (`ed087fb4`); `mali_vertical_grid_setup` (`bab25c5b`, the dome rerun cold, from a restart and refused, on grids whose layer fractions sum off 1) |
| `landice/eismint2/decomposition_test` | `eismint2_decomposition_test` | |
| `landice/enthalpy_benchmark/A` | `enthalpy_benchmark_A` | |
| `landice/mismipplus` at 2 km: the spun state at zero duration with and without GLP, a 10-year transient, and the `mismip` melt | `mismipplus_2000m_fo_gl`, `_fo_gl_noglp`, `_transient10y_gl`, `_bmbmismip10y_gl` | `mali_velocity_cap` and `mali_velocity_cap_friction` (`032edf33`, the transient's case run from one state at three caps); `mali_mismip_melt` (`032edf33`, the melt's case shortened to two steps with the melt written). `tests/benchmarks/test_stage_lower_surface_vs_mali.py` reads the transient's records, where cells cross flotation: the lower surface at an SSP-RK stage |
| `landice/mismipplus` at 8 km: the spin-up and its 100-year variant, a 10-year transient, the `mismip` melt and the calving front's restore | `mismipplus_8000m_spin_up_gl`, `_spin100_gl`, `_transient10y_gl`, `_bmbmismip10y_gl`, `_restore10y_gl` | |
| `landice/humboldt`, velocity solver none, staged as a template | `humboldt-3km`, `humboldt-3km-ringconsistent` (its margin ring made consistent) | the assembly-truth pass above. `tests/benchmarks/test_prior_on_mali_case.py` reads the template (the driver's prior and the deck's laws). On a twin of the case, `tests/petsc/test_newton_product_on_twin.py` and `tests/petsc/test_thermal_gradient_on_dirichlet.py` read its assembly-truth bundle, and the twin's inversions are banked as the trust-region bars and the spectra the CG rows calibrate on (`tests/baselines/banked/trust_region_bars_twin.json`, `tests/baselines/banked/trust_region_bars_transient_twin.json`, `tests/baselines/banked/spectra_twin.json`) |

**MALI's runs of other cases**, whose existing outputs the banks were captured from:

| MALI test case | build | banks (commit) |
|---|---|---|
| `landice/ismip6_run/ismip6_ais_proj2300`, experiment hist at 8 km (hist_08): its run, its restart from 2008 and its run with `config_damage_gl_setting = 'extrapolate'` | `fab1754df3` | `mali_damage` (`b5dc3aca`), `mali_damage_np1` (`329e0b36`, one rank), `mali_damage_gl_extrapolate` (`5de88401`), `mali_film_exhaustion` (`f7816963`) |
| hist_08 under the drained internal melt | `fab1754df3` | `mali_drained_melt` (`810c80e9`) |

**Rows with no MALI test case.** A row whose subject is not a MALI law reads literal inputs: the
inversion's effective-discharge operator and the discharge pair's cost terms
(`tests/unit/test_discharge_pair.py`), whose values are the operator's statement computed by hand.

The harness's Python is held to the repository's code rules (CLAUDE.md) by the same checks as
`src/`: ruff, pylint and `tests/unit/test_code_standards.py`, through `.pre-commit-config.yaml`.

## Where bundles live

`src/jaxmali/reference.py` finds a registered bundle at
`$JAXMALI_REFERENCE_DIR/jaxmali-reference/<image digest, 12 characters>/bundles/<name>`. Harvest
into that layout, and re-run `build_index.py` after adding a bundle so the index and the bundles
agree. Bundles from different builds are kept apart by the digest directory, never mixed.
