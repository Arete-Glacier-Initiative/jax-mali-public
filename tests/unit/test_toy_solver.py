"""The toy solver behind the one general engine.

The toy is a stateful backend bound behind the same :class:`DiagnosticSolver` that drives the FO
solver: forward convergence, FD-vs-AD through the engine's callback adjoint (both control fields),
a stateful backend's lifecycle (warm seeding observable, loud non-convergence, a real ``close()``),
and composition with the prognostic loop, at unit tier in milliseconds. FD is ground truth; any unit
or transpose error anywhere in the engine/convention/backend chain fails the ratio, the same
enforcement the FO gates use.
"""

from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from toy import TOY_CAPABILITIES, ToyBackend, toy_residual, toy_solver

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh

if TYPE_CHECKING:
    from typing import Any


def _setup(mesh: Mesh) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(8)
    r2 = (mesh.x_cell - jnp.mean(mesh.x_cell)) ** 2 + (mesh.y_cell - jnp.mean(mesh.y_cell)) ** 2
    h = 800.0 * jnp.exp(-r2 / (2 * (2000.0**2))) + 50.0
    mu = jnp.asarray(1.0 + 0.5 * rng.random(mesh.n_cells))
    return h, mu


def test_forward_converges_and_responds(mesh: Mesh) -> None:
    """The forward converges to a flowing root, and a repeat stays within the determinism bound.

    Args:
        mesh: The synthetic planar mesh.
    """
    solver = toy_solver(mesh)
    b = solver.backend
    h, mu = _setup(mesh)
    state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
    u = solver.solve(mesh, state, {"muFriction": mu})
    res = toy_residual(
        mesh,
        jnp.asarray(u),
        h,
        mu,
        u_ref=cast("Any", b).u_ref,
        kappa=cast("Any", b).kappa,
        c_drive=cast("Any", b).c_drive,
    )
    assert float(jnp.abs(res).max()) < 1e-8, "Newton did not converge"
    assert float(jnp.abs(u).max()) > 1.0, "no flow — the fixture exercises nothing"
    # Determinism (the VelocitySolver contract): same inputs, same converged u
    # within the declared bound (warm repeats move by at most a terminal step).
    u2 = solver.solve(mesh, state, {"muFriction": mu})
    gap = float(jnp.abs(u - u2).max())
    assert gap <= TOY_CAPABILITIES.output.determinism_atol, gap


def test_ift_adjoint_matches_fd(mesh: Mesh) -> None:
    """The adjoint matches FD through the general engine, for both control fields.

    The units-contract prototype: adjoint/FD ratio 1.0 in declared units, for every differentiable
    input, through the general engine (callback forward, callback pullback into the backend's IFT) —
    a dropped factor anywhere in the chain fails as a clean ratio.

    Args:
        mesh: The synthetic planar mesh.
    """
    solver = toy_solver(mesh)
    h0, mu0 = _setup(mesh)
    cot = jnp.asarray(np.random.default_rng(9).standard_normal(mesh.n_edges))

    def cost(h: jax.Array, mu: jax.Array) -> jax.Array:
        state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
        return jnp.vdot(cot, solver.solve(mesh, state, {"muFriction": mu}))

    g_h, g_mu = jax.grad(cost, argnums=(0, 1))(h0, mu0)
    rng = np.random.default_rng(10)
    for name, x0, grad, argnum, eps in (
        ("H", h0, g_h, 0, 1e-2),
        ("mu", mu0, g_mu, 1, 1e-5),
    ):
        d = jnp.asarray(rng.standard_normal(x0.shape))
        args = [h0, mu0]
        args[argnum] = x0 + eps * d
        cp = cost(*args)
        args[argnum] = x0 - eps * d
        cm = cost(*args)
        fd = (cp - cm) / (2 * eps)
        ad = jnp.vdot(grad, d)
        assert abs(float(ad - fd)) <= 1e-5 * max(abs(float(fd)), 1.0), (
            f"{name}: AD {float(ad):.10e} vs FD {float(fd):.10e}"
        )


def test_backend_lifecycle_warm_seed_and_close(mesh: Mesh) -> None:
    """Warm seeding is real, cold mode is bitwise, and close() finalizes the backend.

    The lifecycle rows: warm seeding is real and observable (a repeat solve re-enters at the
    root and takes fewer Newton iterations), cold mode is bitwise, and close() finalizes the
    context: further calls raise instead of computing.

    Args:
        mesh: The synthetic planar mesh.
    """
    h, mu = _setup(mesh)
    fields = {"thickness": np.asarray(h), "muFriction": np.asarray(mu)}

    b = ToyBackend(mesh)
    u1 = b.solve(fields)
    k_cold = b.last_iterations
    u2 = b.solve(fields)
    k_warm = b.last_iterations
    assert cast("int", k_warm) < cast("int", k_cold), (cast("int", k_warm), cast("int", k_cold))
    assert float(np.abs(u1 - u2).max()) <= TOY_CAPABILITIES.output.determinism_atol
    # The adjoint restores an explicit linearization point (scan-backward
    # semantics) and answers exactly the requested wrt names.
    seed = np.random.default_rng(11).standard_normal(mesh.n_edges)
    grads = b.adjoint(seed, wrt=("muFriction", "thickness"), fields=fields)
    assert set(grads) == {"muFriction", "thickness"}
    with pytest.raises(KeyError, match="wrt"):
        b.adjoint(seed, wrt=("temperature",), fields=fields)
    b.close()
    with pytest.raises(RuntimeError, match="closed"):
        b.solve(fields)
    with pytest.raises(RuntimeError, match="closed"):
        b.adjoint(seed, fields=fields)

    # Cold mode (warm_start=False) is the restart-bitwise mode.
    b_cold = ToyBackend(mesh, warm_start=False)
    np.testing.assert_array_equal(b_cold.solve(fields), b_cold.solve(fields))
    b_cold.close()


def test_backend_nonconvergence_raises(mesh: Mesh) -> None:
    """A solve that cannot converge raises.

    The IFT premise guard: a solve that cannot converge fails loudly (the toy's
    albanyVelocityError), never returns a non-root.

    Args:
        mesh: The synthetic planar mesh.
    """
    h, mu = _setup(mesh)
    b = ToyBackend(mesh, max_iters=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        b.solve({"thickness": np.asarray(h), "muFriction": np.asarray(mu)})
    b.close()


def test_toy_drives_the_prognostic_loop(mesh: Mesh, state: ModelState) -> None:
    """The toy drives the prognostic loop, and the transient adjoint runs through the scan.

    The composition gate: the toy slots into the loop exactly where MALISolver does — the model
    cannot tell the difference (the seam test).

    Args:
        mesh: The synthetic planar mesh.
        state: The dome on that mesh.
    """
    from jaxmali.model import run

    solver = toy_solver(mesh)
    mu = jnp.full(mesh.n_cells, 2.0)

    def velocity_fn(m: Mesh, s: ModelState) -> jax.Array:
        return solver.solve(m, s, {"muFriction": mu})

    result = run(mesh, velocity_fn, state, jnp.zeros(mesh.n_cells), dt=0.1, n_steps=3)
    assert result.state.H.shape == (mesh.n_cells,)
    assert bool(jnp.all(jnp.isfinite(result.state.H)))

    # And the transient adjoint through the scan, toy end to end:
    def cost(h0: jax.Array) -> jax.Array:
        r = run(mesh, velocity_fn, state.with_(H=h0), jnp.zeros(mesh.n_cells), dt=0.1, n_steps=3)
        return jnp.sum(r.state.H**2)

    g = jax.grad(cost)(state.H)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.abs(g).max()) > 0.0


def test_undeclared_traced_param_fails_at_trace_time(mesh: Mesh) -> None:
    """A traced param the capability table does not declare fails at trace time.

    ``wrt`` is driven by capabilities ∩ traced params: a traced param the capability table neither
    declares nor refuses must fail loudly at trace time (the toy declares (muFriction, thickness)
    only), not reach the backend as an unknown field.

    Args:
        mesh: The synthetic planar mesh.
    """
    import pytest

    solver = toy_solver(mesh)
    h, mu = _setup(mesh)
    state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
    params = {"muFriction": mu, "stiffnessFactor": jnp.ones(mesh.n_cells)}
    with pytest.raises(KeyError, match="declared differentiable set"):
        solver.solve(mesh, state, params)


#: The caller's barrier, spelled once: the eager walk in `tests/petsc/test_fo_coupled_thermal.py`
#: carries this line before it calls a process, and the reproducer below carries it too; the control
#: is the reproducer without it.
_CALLER_BARRIER = "state = jax.block_until_ready(state)"

#: The reproducer on our engine: the toy's Newton is jitted, so its host re-enters JAX; `h` is the
#: output of a matmul still running, so without the barrier the node's computation is dispatched
#: asynchronously, and 40 eager ops queued on its output fill XLA:CPU's in-flight bound.
_EAGER_NODE_SCRIPT = f"""
import os
print("AFFINITY", len(os.sched_getaffinity(0)), flush=True)
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from toy import toy_solver
mesh = synthetic_planar_mesh(nx=8, ny=6, dx=1000.0)
solver = toy_solver(mesh)
r2 = (mesh.x_cell - jnp.mean(mesh.x_cell)) ** 2 + (mesh.y_cell - jnp.mean(mesh.y_cell)) ** 2
mu = jnp.asarray(1.0 + 0.5 * np.random.default_rng(8).random(mesh.n_cells))
big = jnp.ones((3000, 3000))
h = 800.0 * jnp.exp(-r2 / (2 * (2000.0**2))) + 50.0 + 1e-30 * (big @ big)[0, 0]
state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
{_CALLER_BARRIER}
u = solver.solve(mesh, state, {{"muFriction": mu}})
for _ in range(40):
    u = u + 1.0
print("COMPLETED", float(jnp.abs(u).max()))
"""


def test_an_EAGER_CALLER_readies_a_nodes_inputs_so_its_host_cannot_be_starved() -> None:
    """An eager caller readies a node's inputs, so its host cannot be starved.

    **The barrier belongs to the eager caller.** A node's host callback re-enters JAX (the toy's
    Newton, the FO kernels), and XLA:CPU admits a
    bounded number of executions in flight. Called eagerly on a pending input the node's computation
    runs asynchronously and returns at once; dependent eager ops queued behind it fill the bound and
    the host's next kernel waits for a unit only its own computation can release. It hung a `petsc`
    pass (`test_fo_coupled_thermal.py`'s walk). Production's scan is traced and cannot meet it, so
    the barrier is not in the engine: it sits where the eager walk is, and a ready input runs the
    node inline.

    1. the injection lands: the control is this reproducer with exactly the barrier removed;
    2. the barrier arm completes;
    3. the control hangs: the hazard is live on this engine and JAX, so the barrier is load-bearing
       (if it completes, the hazard is gone and the barrier is re-decided: red);
    4. the walk the `petsc` tier runs carries the same barrier before it calls a process.

    Subprocesses with timeouts, because the failure is a hang, not a wrong value.

    **Both arms run pinned to four CPUs**, the parallelism the hazard is characterised at (a 4-CPU
    process hangs at 6 dependent ops and completes at 4). It is a race between the host's next
    kernel and the caller's dispatches, and its threshold moves with the CPUs the process sees:
    unpinned on 32 CPUs, the 40-op control completes. The pin is asserted to have landed; on a
    four-CPU box it is a no-op.
    """
    import os
    import pathlib
    import shutil
    import subprocess
    import sys

    import jaxmali

    control_script = _EAGER_NODE_SCRIPT.replace(_CALLER_BARRIER + "\n", "")
    # 1 — assert the injection landed before reading the control's verdict
    assert _EAGER_NODE_SCRIPT.count(_CALLER_BARRIER) == 1, "the reproducer lost its barrier"
    assert _CALLER_BARRIER not in control_script, "the control still carries the barrier"
    # 4 — the caller the tier runs carries the same barrier, before the process call
    walk_file = pathlib.Path(__file__).resolve().parents[1] / "petsc" / "test_fo_coupled_thermal.py"
    src = walk_file.read_text()
    i = src.index('    def walk(proc: "Callable[..., ModelState]") -> "list[ModelState]":')
    body = src[i : src.index("return out", i)]
    assert _CALLER_BARRIER in body and body.index(_CALLER_BARRIER) < body.index("= proc("), (
        "test_fo_coupled_thermal.py's eager walk calls a process without the caller's barrier"
    )

    # the package and the toy backend beside this row
    src = os.path.dirname(os.path.dirname(jaxmali.__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.path.dirname(__file__)]))
    pin = ["taskset", "-c", "0-3"] if (os.cpu_count() or 1) > 4 else []
    assert not pin or shutil.which("taskset"), "a box above four CPUs without taskset"
    control = subprocess.Popen(
        [*pin, sys.executable, "-c", control_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out = ""
    try:
        # 2 — the barrier arm completes
        done = subprocess.run(
            [*pin, sys.executable, "-c", _EAGER_NODE_SCRIPT],
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
        assert done.returncode == 0 and "COMPLETED" in done.stdout, done.stderr[-3000:]
        # the pin landed (or the box has at most four CPUs)
        cpus = int(done.stdout.split("AFFINITY", 1)[1].split()[0])
        assert cpus <= 4, f"the arms saw {cpus} CPUs — the pin did not land"
        # 3 — the control, started alongside, has had as long plus 15 s: it must still be stuck
        try:
            out, _ = control.communicate(timeout=15)
            control_hung = False
        except subprocess.TimeoutExpired:
            control_hung = True
    finally:
        if control.poll() is None:
            control.kill()
            control.communicate()
    assert control_hung, (
        "the control (no barrier) COMPLETED: the hazard the barrier guards is not reproduced on "
        f"this engine/JAX — re-decide the barrier and this row. stdout tail {out[-300:]!r}"
    )
