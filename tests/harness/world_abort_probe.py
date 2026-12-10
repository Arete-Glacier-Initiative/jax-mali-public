"""A raise on any rank ends the world at once.

`tests/petsc/test_world_abort.py` runs this probe at np = 2:

    mpiexec -n 2 python tests/harness/world_abort_probe.py <hook|control>

Rank 1 raises an uncaught `ValueError` while rank 0 waits in a collective (a barrier). With the hook
(`runtime.petsc.ensure_initialized` installs it when the world has more than one rank) the raise
prints its traceback and `MPI_Abort`s the world, so every rank ends within seconds. ``control``
restores Python's own hooks after PETSc starts, which is the world without the hook: rank 0 waits.
"""

import sys
import threading
import time


def main() -> int:
    """Start the world, raise on rank 1, and wait in a barrier on rank 0.

    Returns:
        0, once rank 0 leaves the barrier.

    Raises:
        ValueError: On rank 1: the planted raise the probe exists for.
    """
    from jaxmali.runtime import petsc as P

    P.ensure_initialized()
    if sys.argv[1] == "control":
        sys.excepthook = sys.__excepthook__
        threading.excepthook = threading.__excepthook__
    comm = P.communicator()
    rank = comm.getRank()
    print(f"rank {rank} of {comm.getSize()} up", flush=True)
    if rank == 1:
        time.sleep(1.0)
        raise ValueError("planted: rank 1 raises while rank 0 waits in a collective")
    comm.barrier()
    print("rank 0 left the barrier", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
