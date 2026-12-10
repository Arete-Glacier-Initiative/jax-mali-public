# jax-mali

jax-mali is a differentiable translation of MALI, the MPAS land-ice model, into JAX. It reads
MALI's case files, solves MALI's equations on MALI's Voronoi mesh, and writes MALI's output format.
Every translated rule is held against MALI's own output on a MALI test case.

The whole transient is one traced `lax.scan`: thickness, temperature and the forcing records
advance together. The first-order (Blatter–Pattyn) velocity is solved to convergence at each step
and enters the scan as one implicit-differentiation node. So the gradient of a cost over a whole
run, its tangent, and its Hessian-vector products come from JAX's own transformations. An
inversion fits controls such as basal friction and ice stiffness to observations, with L-BFGS,
Gauss–Newton or Newton–CG.

## Installing

jax-mali needs Linux, Python 3.11 or later, a C compiler, and PETSc 3.25.4 with its own MPI:
petsc4py 3.25.4 is built from source against the PETSc that `PETSC_DIR` names, and the FO solver
runs under that PETSc's MPI. The other dependencies (JAX, NumPy, xarray, netCDF4, optax) come from
`uv.lock`. On Ubuntu 24.04:

```bash
sudo apt-get update
sudo apt-get install -y build-essential python3-dev git curl
```

PETSc, into a directory of your own (`$HOME/petsc` here; the build takes a few minutes on a
multi-core host):

```bash
curl -LO https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-3.25.4.tar.gz
tar xzf petsc-3.25.4.tar.gz
cd petsc-3.25.4
./configure --prefix=$HOME/petsc --download-mpich --with-fc=0 --with-debugging=0 \
  --download-f2cblaslapack COPTFLAGS="-O3 -march=native" CXXOPTFLAGS="-O3 -march=native"
make all
make install
cd ..
export PETSC_DIR=$HOME/petsc
```

Then [uv](https://docs.astral.sh/uv/) and the environment, from the repository root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env   # puts uv on this shell's PATH
uv sync                 # creates .venv from uv.lock, building petsc4py against $PETSC_DIR
uv sync --extra data    # adds the readers the data layer uses for observation products
```

## Data

A run and the gates read MALI's cases and outputs from directories you choose, named in the
environment. A launch asks for `JAXMALI_REFERENCE_DIR`, the reference tree (usually
`$JAXMALI_DATA/reference`); `tests/README.md` names the rest and says what each holds.

## MALI

MALI's own runs are the reference. `tools/mali_reference/README.md` builds each MALI build the
gates are held to from public sources (MALI, Albany, Trilinos, Scorpio and COMPASS at pinned
commits, in Docker), runs MALI's cases in it, and gives what each run needs.

## A forward run

```bash
export JAXMALI_REFERENCE_DIR=<a directory of your own>
.venv/bin/python -m jaxmali.runtime.launch 16 examples/run_case.py <case> --out-dir <case>/jaxmali
```

A case is a MALI case directory (`namelist.landice`, `streams.landice`, `albany_input.yaml` and the
grid) that declares four streams (`core.config.REQUIRED_STREAMS`): the grid (`input`), and the
ISMIP6 surface mass balance (`ismip6_smb`), ocean thermal forcing (`ismip6_TF`) and melt
coefficients (`ismip6_params`). `examples/forward/README.md` sets MALI's Antarctic case hist_08 up
with COMPASS and runs it at 16 ranks, with what the run takes and how it compares with MALI's own.

## Tests

```bash
PYTHONPATH=$PWD/src .venv/bin/python -m pytest
```

This runs the small rows, with no reference data and no solver. `tests/README.md` covers the gates
against MALI, the gradient gates and the solver rows, and how to read their results. Some gates
compare with MALI on data that is not yet public, and they skip outside the environment that holds
it.

## Reading on

- `docs/design.md`: the physics and the model's structure: the scan, the velocity node and its
  two kinds, the layers, MPI.
- `docs/variants.md`: MALI's configuration, the declared variants and how one is declared, with a
  worked example.
- `docs/performance.md`: every performance option, what it does and when a run uses it.
- `docs/fidelity.md`: how the translation is held to MALI, and how a divergence is closed.
- `CLAUDE.md`: how the harness works, for anyone changing the code.

## Development

jax-mali's code was developed with AI coding assistants. It is held to MALI by the gates
`tests/README.md` describes.

## License

jax-mali is licensed under the Apache License, Version 2.0 (`LICENSE`). It translates rules from
MALI, the MPAS framework and Albany, and `NOTICE` carries their copyright notices and licenses.
