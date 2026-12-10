"""A raise on any rank ends the world at once.

This row exists because a raising rank ran its exit handlers while the others waited in a collective
for it: a worker's `KeyError` held rank 0 to its row's 1,500 s timeout, and a 181-rank launch's last
rank sat 40 min after 180 had raised. `runtime.petsc.ensure_initialized` installs a hook that
`MPI_Abort`s the world on an uncaught exception, so a launch failure costs its seconds and not its
run's timeout.

The negative control is the same world with Python's own hooks restored: rank 0 must still be
waiting at the control's short timeout, so this row can fail on a world that waits.
"""

import os
import signal
import subprocess
import sys
import time

import pytest

pytestmark = [pytest.mark.petsc]
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROBE = os.path.join(_REPO, "tests", "harness", "world_abort_probe.py")
_ENDS_WITHIN_S = 30.0
_CONTROL_WAITS_S = 20.0


def _world(mode: str, timeout: float) -> tuple[int | None, float, str]:
    mpiexec = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(mpiexec):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(_REPO, "src"), env.get("PYTHONPATH", "")])
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [mpiexec, "-n", "2", sys.executable, _PROBE, mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, time.monotonic() - t0, out
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return None, time.monotonic() - t0, out


def test_a_RAISE_on_one_rank_ENDS_the_world_and_a_world_without_the_hook_WAITS() -> None:
    """A raise on one rank ends the world in seconds, and the world without the hook waits.

    The second half is the negative control.
    """
    rc, wall, out = _world("hook", 120.0)
    print(f"\n  hook: rc {rc} after {wall:.1f} s\n{out[-1500:]}")
    assert rc is not None and rc != 0, f"the world did not end on rank 1's raise (rc {rc}):\n{out}"
    assert wall < _ENDS_WITHIN_S, f"the world took {wall:.1f} s to end"
    assert "planted" in out and "ending the world" in out, f"rank 1's traceback is missing:\n{out}"
    assert "rank 0 left the barrier" not in out
    # the negative control: Python's own hooks, and rank 0 waits
    rc, wall, out = _world("control", _CONTROL_WAITS_S)
    print(f"  control: rc {rc} after {wall:.1f} s")
    assert rc is None, (
        f"the world without the hook ended by itself (rc {rc}, {wall:.1f} s), so this row cannot "
        f"tell a world that waits from one that ends:\n{out[-1500:]}"
    )
