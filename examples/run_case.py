"""Run a case: a forward run, its derivative arms, or an inversion, writing MALI's output format.

    python -m jaxmali.runtime.launch <np> examples/run_case.py <case_dir> --out-dir <dir> [options]

The case directory defines the run, read as MALI reads it: ``namelist.landice`` (the physics and
the run's length), ``streams.landice`` and ``albany_input.yaml``, and beside them
``namelist.jaxmali`` (the declared variants and performance spellings) and ``petsc.jaxmali`` (the FO
solver's PETSc options). The command line chooses the rank count, the stepping, the derivative
arms and where output lands (``--out-dir``, ``--tag``). A difference between the case's
configuration and the composed model's raises, unless ``--because "<reason>"`` declares it, and the
reason is recorded.

By default the step follows the case's own rule, MALI's adaptive step or its fixed ``config_dt``,
evaluated on the host at each step start. ``--dt-schedule <json>`` prescribes a schedule (MALI's
realised one, for a comparison with MALI), and ``--dt-control fixed`` a fixed step.
``--gradient``, ``--tangent`` and ``--perturb`` add the derivative arms, and ``--invert <method>``
hands the built model to the inversion (``jaxmali.inversion.run``). The full option set is
``inversion.study.ExperimentConfig``.

Output is MALI's own format. Each forcing interval appends to the checkpoint and rewrites the
output, so a run stopped at any point leaves a readable pair.

``main`` reads the command line and the environment and dispatches. The FO world's shape
(rank-0-drives or replicated) is ``runtime.petsc.launch``'s, and the run is
``runtime.run.run_experiment``.
"""

import os
import sys
from typing import cast

# the cost, which the caller hands `_body`
from jaxmali.inversion import thickness_misfit

# a case's staged thickness target
from jaxmali.inversion.observations import thickness_target
from jaxmali.inversion.run import run_inversion

# the experiment the caller resolves from the command line and hands `_body`, its bank, and the
# study's backend choices
from jaxmali.inversion.study import (
    BackendConfig,
    ExperimentConfig,
    linearization_retention_for,
    linearization_store_for,
    model_options,
    write_experiment,
)

# the walks' opening hold and the FD arms' direction in control space
from jaxmali.inversion.walks import fd_direction, held_opening_s

# the FO world's shape, rank-0-drives or replicated
from jaxmali.runtime.petsc import launch
from jaxmali.runtime.records import artifacts_dir
from jaxmali.runtime.run import run_experiment as _body

# the served workers' program
from jaxmali.solver.factory import serve_fo

# the run-config line's format, which the caller hands `_body`
from jaxmali.validation.conformance import format_run_config


def _flag(name: str, default: str | None = None) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main() -> int:
    """Dispatch on the backend, and nothing else.

    The FO world's shape (served or replicated, and the PETSc event log) is
    `runtime.petsc.launch`'s.

    Returns:
        The run's exit status.

    Raises:
        SystemExit: ``--worker-ledger`` is neither ``on`` nor ``off``.
    """
    # the ledger switch is read once, here, and handed to the worker program and the arm meta
    worker_ledger = _flag("--worker-ledger", "on")
    if worker_ledger not in WORKER_LEDGER:
        raise SystemExit(
            f"--worker-ledger must be one of {WORKER_LEDGER}, got {_flag('--worker-ledger')!r}"
        )
    return launch(
        lambda: _body(
            None,
            worker_ledger,
            xcfg=ExperimentConfig.from_argv(sys.argv),
            src_dir=os.path.join(os.path.dirname(__file__), "..", "src"),
            fo_elem_block=os.environ.get("JAXMALI_FO_ELEM_BLOCK"),
            fo_kernel_placement=os.environ.get("JAXMALI_FO_KERNEL_PLACEMENT"),
            invert_cold=os.environ.get("JAXMALI_INVERT_COLD", "0"),
            artifacts_dir=artifacts_dir(),
            state0=_flag("--state0"),
            fo_petsc_log=os.environ.get("JAXMALI_FO_PETSC_LOG"),
            fo_census=os.environ.get("JAXMALI_FO_CENSUS"),
            held_opening_s=held_opening_s,
            BackendConfig=BackendConfig,
            linearization_retention_for=linearization_retention_for,
            linearization_store_for=linearization_store_for,
            model_options=model_options,
            thickness_misfit=thickness_misfit,
            write_experiment=write_experiment,
            run_inversion=run_inversion,
            fd_direction=fd_direction,
            thickness_target=thickness_target,
            format_run_config=format_run_config,
        ),
        lambda: serve_fo(
            cast("str", _flag("--out-dir", os.path.join(sys.argv[1], "output"))), worker_ledger
        ),
        fo=_flag("--backend", "fo") == "fo",
        petsc_log=os.environ.get("JAXMALI_FO_PETSC_LOG") == "1",
    )


#: Whether the served workers are handed a ledger path. ``on`` (the default): each worker writes
#: `serve_fo_workers`' ledger to ``<out-dir>/_ranks/rank<k>.json``. ``off``: no path, so no worker
#: writes one. The ledger is performance instrumentation inside the solver, it has slowed
#: production twice, and what it records is measured from outside it: each rank's peak by
#: ``hwm_file`` (``_rss/rank<k>.txt``, kept), and its RSS over time and its placement by probes
#: outside the run. An arm run ``off`` loses the per-command ``memory`` rows and the per-solve
#: ``solve_ticks`` / ``solve_faults`` / ``solve_os`` of every worker, and their counters; rank 0's
#: own role file (``<out-dir>/_ranks/rank0.json``, with its ``solve_ticks`` and ``solve_os``) is
#: written either way.
WORKER_LEDGER = ("on", "off")


if __name__ == "__main__":
    raise SystemExit(main())
