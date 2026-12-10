# The forward example

MALI's Antarctic case, set up by COMPASS from MALI's public inputs and run forward by jax-mali under
MPI, writing MALI's output format.

## The case

hist_08 is COMPASS's `landice/ismip6_run/ismip6_ais_proj2300` test case, experiment `hist`, at
8 km: the Antarctic Ice Sheet on MALI's 8-to-30 km mesh from 2000 to 2015. It runs the first-order
velocity solver, the temperature solver, a surface mass balance read from file, the ISMIP6
sub-shelf melt parameterization under observed ocean thermal forcing, and the calving front
restored to its initial position, with MALI's adaptive time step. Its inputs are in MALI's public
input database, and COMPASS writes the case directory MALI runs from.

`examples/run_case.py` builds the model with `Model.from_case`, which reads a case declaring the
grid and the ISMIP6 surface mass balance, ocean thermal forcing and melt coefficient streams
(`core.config.REQUIRED_STREAMS`); hist_08 declares all four.

## Setting the case up with COMPASS

COMPASS runs in the `fab1754df3` reference container, which `tools/mali_reference/README.md` builds
from public sources and runs scripts in: as the `runner` user, with this repository mounted and a
work directory the host shares. In the container, from the repository:

```bash
source tools/mali_reference/settings.sh
mkdir -p <work> && cd <work>
curl -O https://web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-albany-landice/\
mali_ismip6_8km.tar
tar -xf mali_ismip6_8km.tar
sed -e "s|<path>|$PWD|" -e "s|^exp_list = .*|exp_list = hist|" \
    mali_ismip6_8km/ismip6_ais_proj2300_8km_nersc.cfg > hist.cfg
cat "$MALI_REFERENCE_COMPASS_CFG" >> hist.cfg
sed -i "/^\[parallel\]/a cores_per_node = $(nproc)" hist.cfg
source "$MALI_REFERENCE_CONDA"
conda activate "$MALI_REFERENCE_COMPASS_ENV"
compass setup -t landice/ismip6_run/ismip6_ais_proj2300 -w work -f hist.cfg
cd work/landice/ismip6_run/ismip6_ais_proj2300/hist_08
gpmetis graph.info 16
```

- The archive (4.5 GB, sha256 `a1a284a7841d9a4111f6b7720d6fc63db067e84478813f35cdbb220519193120`)
  holds the mesh and initial condition, the region masks, the melt coefficients, the forcing of
  the control experiment (`ctrlAE`, which `hist` reads) and of one projection (`expAE05`), and the
  campaign's configuration, `ismip6_ais_proj2300_8km_nersc.cfg`, whose input paths are `<path>`.
- The configuration is completed with the archive's directory, the `hist` experiment alone, the
  container's machine settings, and the cores per node that COMPASS's job script reads.
- `compass setup` writes the case: `namelist.landice`, `streams.landice` and `albany_input.yaml`
  beside copies of the inputs.
- `gpmetis graph.info 16` writes MALI's decomposition at 16 ranks, `graph.info.part.16`, as
  COMPASS's run step does before MALI starts. The output stream asks for it (`cellProcID`).

Then, on the host, as a user who can write the case directory (the container's `runner` wrote it),
in `<work>/work/landice/ismip6_run/ismip6_ais_proj2300/hist_08`:

```bash
ln -s AIS_8to30km_r01_20220906.smooth3.*_muCap.nc landice_grid.nc
cp <repository>/configs/mali.jaxmali namelist.jaxmali
cp <repository>/examples/forward/petsc.jaxmali petsc.jaxmali
```

- COMPASS links MALI's executable and the test case's configuration into the case by paths inside
  the container (`landice_model`, `ismip6_ais_proj2300.cfg`). jax-mali records the content of
  every file in the case directory in the run's key; on the host the two links resolve to nothing,
  and each is recorded by its target.
- The FO solver reads the grid's edge geometry from `landice_grid.nc`, MALI's name for a case's
  grid; the COMPASS case keeps the initial condition's own name.
- `namelist.jaxmali` selects MALI's arithmetic at every declared-variant site
  (`docs/variants.md`).
- `petsc.jaxmali`, the example's own (`examples/forward/petsc.jaxmali`), holds the FO solver's
  PETSc options (`docs/performance.md`). It selects right preconditioning, so GMRES tests the true
  residual: with left preconditioning it tests the preconditioned residual, and on this case it
  stops before the linear solve has converged.

## The run

From the repository root, with jax-mali installed in `.venv` there as the root `README.md` installs
it (the launcher runs each rank on the interpreter that runs it, under PETSc's own `mpiexec`), and
`<case>` the case directory:

```bash
.venv/bin/python -m jaxmali.runtime.launch 16 examples/run_case.py <case> --out-dir <case>/jaxmali
```

The run prints the configuration it resolved under three headings (MALI's configuration, the
declared variants, the performance options), and steps by the case's own rule. It writes MALI's
output format under `--out-dir`, so the result compares directly with MALI's own run of the case:

- `output/output_state_<year>.nc`: the yearly state, one file per five years, as the case's
  `output` stream declares;
- `output/output_flux_all_timesteps_<year>.nc`: every step's fluxes, one file per year;
- `output/globalStats.nc` and `output/regionalStats.nc`: MALI's analysis members, at every step;
- `rst.<year>-01-01.nc`: the yearly restart;
- `meta.txt` and `jaxmali_experiment.json`: the run's record and its resolved configuration.

Beside MALI's format it writes its own record of the run:

- `jaxmali_hist_trajectory.npz`: the yearly thickness and temperature, the per-step thickness,
  velocities, temperatures, basal water and melt, the step times and sizes, and the wall and memory
  of each output interval (about 210 MB for this case);
- `_ranks/rank<k>.json` and `_rss/rank<k>.txt`: each rank's solve ledger and its peak memory.

`examples/run_case.py`'s docstring lists the other modes, and `docs/performance.md` the
launcher's binding and the options a run records.

## What it takes and what it gives

At 16 ranks, each bound to one physical core, the run takes about 37 minutes: 30 adaptive steps
and 32 velocity solves (520 Newton iterations), 88 % of the time in the solves. Rank 0, which runs
the model, peaks at 4.8 GiB resident and each other rank at 1.7 GiB, 30 GiB summed; the host's
available memory fell by at most 26.5 GiB. The setup needs 9 GB of disk for the archive and its
contents, which can go once the case is set up, and 0.2 GB for the case. The run writes 6.9 GB,
3.5 GB of it the yearly restarts.

The step schedule is MALI's own at all 30 steps. At 2015 the thickness is within 1.9 mm of MALI's
own run of the case at every cell, 0.012 mm RMS over the ice.

## Repeating a run

Two runs of this command agree to the FO solver's tolerance, not bitwise (`docs/performance.md`,
repeatability at more than two ranks): after a year their thickness differs by about 1e-12 m.
Where a cell's basal water film runs out under freeze-on, MALI backs the bed off the melting point
by 0.01 K when the film left is exactly zero (`mpas_li_thermal.F:2933-2936`), so the film's last
bits can move that cell's basal temperature by 0.01 K and, a year later, its thickness by about
1e-6 m. At 2015 two 16-rank runs differ by at most 0.2 mm, well below either's difference from
MALI's run (1.9 mm). MALI's own runs of the case at two nearby builds separate the same way.
