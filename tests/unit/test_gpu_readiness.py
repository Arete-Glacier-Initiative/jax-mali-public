"""The seam primitives, gated CPU-side: the DLPack handoff and the NamedSharding batch axis.

No solver and no reference data: fast tier.

DLPack is the decided handoff (our seam is already outside the XLA graph, so `jax.ffi` addresses a
problem we do not have; its trigger stays the kernel-launch-overhead measurement). These rows wire
and gate it CPU->CPU so the device move changes the device, not the mechanism.
"""

import subprocess
import sys
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any


def test_dlpack_jax_to_petsc_is_zero_copy_and_back() -> None:
    """JAX hands an array to PETSc through DLPack without a copy, and PETSc hands one back."""
    petsc4py = pytest.importorskip("petsc4py")
    petsc4py.init([])
    import jax
    import jax.numpy as jnp
    from petsc4py import PETSc

    x = jnp.arange(16.0)
    v = PETSc.Vec().createWithDLPack(x)
    np.testing.assert_array_equal(np.asarray(x), v.getArray(readonly=True))
    # Zero copy, proven by mutation: write through one PETSc view, observe
    # through a second view of the same buffer. A copying handoff passes the
    # value check above and fails this one.
    v2 = PETSc.Vec().createWithDLPack(x)
    v.getArray()[0] = 123.0
    assert float(v2.getArray(readonly=True)[0]) == 123.0, "the handoff copied"
    # and the reverse direction: PETSc -> jax.
    w = PETSc.Vec().createSeq(8)
    w.setArray(cast("Any", np.arange(8.0)))
    xw = jax.dlpack.from_dlpack(w)
    np.testing.assert_array_equal(np.asarray(xw), np.arange(8.0))


def test_the_batch_axis_shards_with_no_collectives() -> None:
    """The batch axis, sharded, compiles with no collectives.

    NamedSharding semantics, testable today with host devices: the batch-emit pattern (a vmapped
    element kernel + segment_sum scatter, the same shape `fo_residual`'s batch takes) sharded on the
    batch axis compiles with no collectives: the axis is embarrassingly parallel by construction,
    which is the property the GPU batch case rests on. Runs in a subprocess because the host device
    count is a process-level XLA flag.
    """
    code = r"""
import os
flag = " --xla_force_host_platform_device_count=4"
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + flag
import jax, jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)
assert jax.device_count() == 4, jax.device_count()
from jax.sharding import NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((4,), ("batch",))
n_el, n_nodes = 64, 40
rng = np.random.default_rng(0)
conn = rng.integers(0, n_nodes, size=(n_el, 6))

def emit(u):
    # the batch-emit shape: element kernel (a stand-in polynomial) + a
    # segment-sum-class scatter to nodes — no cross-batch term anywhere.
    # THE INTEGRATION FACT THIS PINS (JAX 0.11 sharding-in-types): the
    # batch-sharded scatter needs an EXPLICIT out_sharding (replicated node
    # axis), or tracing fails with "out sharding could not be resolved
    # unambiguously"; and the whole computation must run under jax.set_mesh.
    ue = u[conn]
    r_el = ue**3 + 2.0 * ue
    return jnp.zeros(n_nodes).at[jnp.asarray(conn.ravel())].add(
        r_el.ravel(), out_sharding=NamedSharding(mesh, P()))

batched = jax.vmap(emit)
u_b = jnp.asarray(rng.standard_normal((8, n_nodes)))
with jax.set_mesh(mesh):
    out_plain = np.asarray(jax.jit(batched)(u_b))
    sharded = jax.device_put(u_b, NamedSharding(mesh, P("batch")))
    compiled = jax.jit(batched).lower(sharded).compile()
    hlo = compiled.as_text()
    ops = ("all-reduce", "all-gather", "all-to-all", "collective-permute", "reduce-scatter")
    bad = [op for op in ops if op in hlo]
    assert not bad, f"collectives in the batch-axis HLO: {bad}"
    out_sharded = np.asarray(jax.jit(batched)(sharded))
assert np.array_equal(out_sharded, out_plain), "sharding changed the values"
print("OK: no collectives, values identical")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"sharding subprocess failed:\n{proc.stderr[-2000:]}"
    assert "OK: no collectives" in proc.stdout


def test_the_FO_backends_kernels_run_where_the_MODEL_runs_not_where_the_CALLBACK_puts_them() -> (
    None
):
    """The FO backend's kernels run where the model runs, not where JAX's callback puts them.

    **Placement is a reading.** `test_fo_structural.py` proves the FO kernels host-free, which is
    necessary and not sufficient for device-resident: JAX runs a `pure_callback`'s host function
    under `config.default_device(<cpu 0>)` (`jax._src.callback.pure_callback_impl`, and the lowered
    path calls the same impl), the SNES loop re-enters JAX from inside that callback, and its kernel
    arguments are `jnp.asarray(<numpy>)`: uncommitted, so they follow the default device. On a GPU,
    called directly the kernels run on the device; called through the node (the only way production
    calls them) they run on `cpu:0`, with the answer right and nothing to show for it but the wall.

    The convention is `solver/fo/head._serialised`'s: every public operator enters the device the
    backend was built on, beside the host lock. **It needs no GPU to fire**: two host devices
    reproduce the defect exactly (the ambient device is cpu 1, JAX's callback device is cpu 0),
    which is why this is a `fast` row.

    Both directions, and the negative control is the replaced placement's own selector: it
    (`JAXMALI_FO_KERNEL_PLACEMENT=callback`) stays selectable and must land where JAX's callback
    puts it. No solver is constructed: the dummy carries the two attributes the wrapper reads and
    nothing else. A subprocess, because the host device count is a process-level XLA flag.
    """
    code = r"""
import os, threading
flag = " --xla_force_host_platform_device_count=2"
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + flag
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.pop("JAXMALI_FO_KERNEL_PLACEMENT", None)
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from jaxmali.solver.fo import head

d0, d1 = jax.devices()
kern = jax.jit(lambda u: jnp.tanh(u) * 2.0)
seen = []

class Backend:  # what `_serialised` reads, and nothing else
    def __init__(self):
        self.host_lock = threading.RLock()
        self.kernel_device = head.ambient_device()

    @head._serialised
    def op(self, u):
        out = kern(jnp.asarray(np.asarray(u)))
        seen.append((str(jax.config.jax_default_device), sorted(str(d) for d in out.devices())))
        return np.asarray(out)

spec = jax.ShapeDtypeStruct((8,), jnp.float64)
with jax.default_device(d1):  # the model's device is NOT JAX's callback device
    b = Backend()
    assert b.kernel_device == d1, b.kernel_device
    x = jnp.arange(8.0)
    via_node = jax.jit(lambda v: jax.pure_callback(b.op, spec, v))(x)
    assert seen[-1][1] == [str(d1)], f"the kernel did not run where the model runs: {seen[-1]}"
    # NEGATIVE CONTROL — the replaced placement is what JAX does on its own
    os.environ["JAXMALI_FO_KERNEL_PLACEMENT"] = "callback"
    ctl = jax.jit(lambda v: jax.pure_callback(b.op, spec, v))(x + 0.0)
    assert seen[-1] == ("cpu:0", [str(d0)]), f"control not on the callback device: {seen[-1]}"
    assert np.array_equal(np.asarray(via_node), np.asarray(ctl)), "the two placements disagree"
    os.environ["JAXMALI_FO_KERNEL_PLACEMENT"] = "nonsense"
    try:
        b.op(np.arange(8.0))
    except ValueError as e:
        assert "JAXMALI_FO_KERNEL_PLACEMENT" in str(e)
    else:
        raise AssertionError("an unknown placement was silently accepted")
print("PLACEMENT_OK", seen)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"placement subprocess failed:\n{proc.stderr[-3000:]}"
    assert "PLACEMENT_OK" in proc.stdout


def test_the_backend_REFUSES_the_one_configuration_that_DEADLOCKS_on_a_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend refuses the one configuration that deadlocks on a device.

    **A hang is not a failure mode a tier can see, so this one is a build-time raise.** With the
    kernels on the device (`fo_kernel_placement = ambient`) their first compile happens inside a
    `pure_callback`, and XLA's GPU autotuner, which runs candidate kernels on the device at compile
    time, deadlocks there: a production-size run at np=1 under default flags never reaches its first
    SNES line (its threads in ``futex_do_wait``, the GPU idle), and a small case reproduces it in
    seconds when its first compile is inside the callback. `--xla_gpu_autotune_level=0` and
    `--xla_gpu_deterministic_ops=true` both run. The guard is pure configuration logic, so it fires
    with no device: a stand-in carrying only `.platform`. Every clause, both directions.

    Args:
        monkeypatch: Sets and clears the placement selector and ``XLA_FLAGS``.
    """
    from types import SimpleNamespace

    from jaxmali.solver.fo import head

    gpu, cpu = SimpleNamespace(platform="gpu"), SimpleNamespace(platform="cpu")
    monkeypatch.delenv("JAXMALI_FO_KERNEL_PLACEMENT", raising=False)
    # the refusal, and it names its own fix
    with pytest.raises(RuntimeError, match="xla_gpu_autotune_level=0"):
        head.refuse_in_callback_autotuning(gpu, xla_flags="")
    with pytest.raises(RuntimeError, match="DEADLOCKS"):
        head.refuse_in_callback_autotuning(gpu, xla_flags="--xla_gpu_enable_triton_gemm=false")
    # a flag that merely contains the token is not the flag (autotune_level=01, =0x…)
    with pytest.raises(RuntimeError):
        head.refuse_in_callback_autotuning(gpu, xla_flags="--xla_gpu_autotune_level=04")
    # either measured-safe flag admits the build, among others
    for ok in head.NO_AUTOTUNE_FLAGS:
        head.refuse_in_callback_autotuning(gpu, xla_flags=f"--xla_foo=1 {ok}")
    # a CPU device has no GPU autotuner; nothing to refuse, whatever the flags
    head.refuse_in_callback_autotuning(cpu, xla_flags="")
    # and the host placement compiles for the host, so it is admitted on a device
    monkeypatch.setenv("JAXMALI_FO_KERNEL_PLACEMENT", "callback")
    head.refuse_in_callback_autotuning(gpu, xla_flags="")
    # the environment is what is read when no flags are handed in
    monkeypatch.delenv("JAXMALI_FO_KERNEL_PLACEMENT", raising=False)
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    head.refuse_in_callback_autotuning(gpu)
    monkeypatch.setenv("XLA_FLAGS", "")
    with pytest.raises(RuntimeError):
        head.refuse_in_callback_autotuning(gpu)


def test_the_element_block_is_a_DECLARED_run_time_parameter_and_its_default_is_the_HOST_form() -> (
    None
):
    """The element block is a declared run-time parameter, and its default is the host form.

    **`ELEM_BLOCK` is a CPU cache size, and a device wants another number.** Its own comment says
    the constant must not travel to a GPU: on one GPU the element kernels run several times faster
    at 1024 than at 32. Every entry point binds the block as a default argument at import, so the
    parameter is read once, from `JAXMALI_FO_ELEM_BLOCK`, and everything downstream inherits it with
    no new code.

    Asserted, in fresh interpreters because the binding happens at import: unset -> 8 (the forward's
    host form) and the entry points' defaults are that value; an override reaches both the constant
    and the defaults; `none` is the plain `vmap`; and a value that is not a block raises rather than
    defaulting: a silently-defaulted knob is how a run measures a block it did not run.

    Under the remainder pin the trailing `n % 32` elements run as block 32 runs them, so the forward
    at 8 is bitwise block 32's; the derivative kernels keep 32 (`solve.banked_block_kw`).
    """
    import os

    probe = (
        "import inspect, jaxmali.solver.fo.assembly as A, jaxmali.solver.fo.jacobian as J;"
        "fns = (A.fo_residual, A.fo_qp_geometry, A.fo_residual_cotangent,"
        " A.fo_residual_tangent, A.fo_residual_second_order, J.fo_jacobian_blocks);"
        "d = {f.__name__: inspect.signature(f).parameters['elem_block'].default for f in fns};"
        "print('BLOCK', A.ELEM_BLOCK, sorted(set(map(str, d.values()))))"
    )

    def run(value: str | None) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if k != "JAXMALI_FO_ELEM_BLOCK"}
        if value is not None:
            env["JAXMALI_FO_ELEM_BLOCK"] = value
        return subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, timeout=300, env=env
        )

    for value, want in ((None, "8"), ("1024", "1024"), ("none", "None")):
        proc = run(value)
        assert proc.returncode == 0, proc.stderr[-2000:]
        assert f"BLOCK {want} ['{want}']" in proc.stdout, (value, proc.stdout)
    for bad in ("0", "-8", "fast"):
        proc = run(bad)
        assert proc.returncode != 0 and "JAXMALI_FO_ELEM_BLOCK" in proc.stderr, (bad, proc.stderr)
