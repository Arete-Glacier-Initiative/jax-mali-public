"""The halo exchange and its program-level VJP in a real MPI world, run at np = 2 over `FoMpi`.

`tests/petsc/test_halo_world.py` runs it as the served rows run:

    mpiexec -n 2 python tests/harness/halo_world.py <out prefix>

Each rank compiles its own program at its own length, which the `fast` rows (every rank's cells laid
end to end in one program) cannot show. Every rank rebuilds the whole mesh, so it computes its own
reference. It checks:
1. the exchange (`halo_plan`, `halo_exchange`): every ghost its owner's bytes, the ids sent as
   float64 bytes;
2. the program-level VJP: a radius-2 step through `halo_stencil` on 4-ring local meshes, every owned
   cell's gradient bitwise the whole-mesh VJP, and the summed directional derivative against central
   FD; the same step one ring short (3 rings, under the private pair, which the combinator refuses)
   must differ;
3. the adjoint dot test at 4 rings, and its control, a wrong transpose (a restrict whose backward
   exchanges nothing), which must raise;
4. the order: two independent halo steps in one checkpointed scan step under jit, jvp, grad and
   remat, each rank logging the order its collectives were issued in; and the control, the same two
   updates as unordered `pure_callback`s with a rank-skewed delay (rank 0 holds A, rank 1 holds B),
   whose logs must differ. Each rank writes ``<out prefix>.r<k>.json``.
"""

import json
import sys
import threading
import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from jax import Array

    from jaxmali.mesh.mesh import Mesh
    from jaxmali.mesh.partition import CellPartition, LocalMesh


def fixture(size: int) -> tuple["Mesh", "CellPartition"]:
    """A 37 × 23 planar mesh and a partition of an irregular blob of its cells over the ranks.

    Args:
        size: The number of ranks.

    Returns:
        The mesh, and the partition of the blob's cells.
    """
    from jaxmali.mesh.partition import cell_partition
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(37, 23, dx=1.0e3)
    x, y = np.asarray(mesh.x_cell), np.asarray(mesh.y_cell)
    cx, cy = x.mean(), y.mean()
    blob = ((x - cx) / 14e3) ** 2 + ((y - cy) / 8e3) ** 2 + 0.3 * np.sin(x / 3e3) < 1.0
    cols = np.random.default_rng(20261030).permutation(np.flatnonzero(blob))
    return mesh, cell_partition(x, y, cols, size)


def _stencils() -> tuple[Callable, Callable]:
    """A radius-1 stencil of the mesh operators, and the radius-2 stencil that applies it twice.

    Returns:
        The two stencils, each a function of the mesh and a cell field.
    """
    import jax.numpy as jnp

    from jaxmali.mesh import operators

    def r1(mesh: "Mesh", x: "Array") -> "Array":  # `tests/unit/test_halo.py`'s, the operators alone
        dv = jnp.asarray(mesh.dv_edge)
        flux = jnp.tanh(1e3 * operators.grad_edge(mesh, x)) * dv
        mean = operators.divergence(mesh, operators.cell_to_edge(mesh, x) * dv)
        return x - 0.3 * operators.divergence(mesh, flux) + 1e4 * mean**2

    def r2(mesh: "Mesh", x: "Array") -> "Array":
        return r1(mesh, r1(mesh, x))

    return r1, r2


def _setup() -> types.SimpleNamespace:
    """The rank's world, mesh, stencils and fields, and the two closures every check uses.

    Returns:
        ``rank`` and ``size``; ``rec``, the rank's record; ``mesh`` and ``part``; ``r1`` and ``r2``,
        the stencils; ``rng`` and the fields ``x``, ``w`` and ``d``; ``gsum``, a sum over the ranks;
        and ``local``, the rank's local mesh and halo exchange at a ring count.
    """
    import jax

    jax.config.update("jax_enable_x64", True)

    from jaxmali.mesh.partition import local_mesh
    from jaxmali.runtime import petsc as P

    comm = P.communicator()
    rank, size = comm.getRank(), comm.getSize()
    rec = {"rank": rank, "size": size}
    mesh, part = fixture(size)
    r1, r2 = _stencils()
    rng = np.random.default_rng(5)
    x, w, d = (rng.normal(size=mesh.n_cells) for _ in range(3))

    def gsum(s: float) -> float:
        return float(P.reduce_add([np.asarray([s])])[0][0])

    def local(rings: int) -> tuple:
        lm = local_mesh(mesh, part, rank, rings=rings)
        plan = P.halo_plan(lm.cells, lm.n_owned, part.owner[lm.cells[lm.n_owned :]])
        return lm, (lambda z, plan=plan: P.halo_exchange(z, plan))

    return types.SimpleNamespace(
        rank=rank,
        size=size,
        rec=rec,
        mesh=mesh,
        part=part,
        r1=r1,
        r2=r2,
        rng=rng,
        x=x,
        w=w,
        d=d,
        gsum=gsum,
        local=local,
    )


def _exchange(env: types.SimpleNamespace) -> None:
    """Check 1, the exchange: every ghost its owner's bytes, into the record.

    Args:
        env: The rank's setup (`_setup`).
    """
    lm, exch = env.local(1)
    f = env.rng.normal(size=(env.mesh.n_cells, 3))
    loc = f[lm.cells].copy()
    loc[lm.n_owned :] = np.nan
    env.rec["exchange_bitwise"] = bool(np.array_equal(exch(loc), f[lm.cells]))
    env.rec["ghosts"] = int(lm.cells.size - lm.n_owned)


def _vjp(env: types.SimpleNamespace) -> None:
    """Check 2, the program-level VJP at 4 rings and one ring short, and central FD, recorded.

    Args:
        env: The rank's setup (`_setup`).
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.mesh import operators

    whole = np.asarray(
        jax.grad(lambda z: jnp.sum(jnp.asarray(env.w) * env.r2(env.mesh, z)))(jnp.asarray(env.x))
    )
    for rings in (4, 3):
        lm, exch = env.local(rings)
        xl = env.x[lm.cells].copy()
        xl[lm.n_owned :] = np.nan  # the ghosts arrive only by the exchange
        if rings == 4:
            step = operators.halo_stencil(lambda z, m=lm.mesh: env.r2(m, z), lm, exch)
        else:
            try:
                operators.halo_stencil(lambda z, m=lm.mesh: env.r2(m, z), lm, exch)(jnp.asarray(xl))
                env.rec["combinator_refused_3"] = False
            except operators.HaloReachError:
                env.rec["combinator_refused_3"] = True
            upd, res = operators.halo_pair(exch, np.flatnonzero(lm.ring > 0), "world_nc")

            def step(
                z: "Array",
                m: "Mesh" = lm.mesh,
                u: Callable[["Array"], "Array"] = upd,
                r: Callable[["Array"], "Array"] = res,
            ) -> "Array":
                return r(env.r2(m, u(z)))

        wl = env.w[lm.cells].copy()
        wl[lm.n_owned :] = 0.0  # the loss reads owned outputs only
        g = np.asarray(jax.grad(lambda z: jnp.sum(jnp.asarray(wl) * step(z)))(jnp.asarray(xl)))
        own = lm.cells[: lm.n_owned]
        env.rec[f"vjp_moved_{rings}"] = int(np.count_nonzero(g[: lm.n_owned] != whole[own]))
        if rings == 4:
            env.rec["ghost_rows_zero"] = bool(np.all(g[lm.n_owned :] == 0.0))
            env.rec["ad"] = env.gsum(float(np.dot(g[: lm.n_owned], env.d[own])))
            # owned cells with a cell owned by another rank within the radius
            coe = np.asarray(env.mesh.cells_on_edge, dtype=np.int64)
            reach = np.zeros(env.mesh.n_cells, dtype=bool)
            reach[env.part.owner != env.rank] = True
            for _ in range(2):
                hit = reach[coe].any(axis=1)
                reach[coe[hit].ravel()] = True
            env.rec["spans"] = int(reach[own].sum())
    eps = 1e-6

    def loss(z: np.ndarray) -> float:
        return float(jnp.sum(jnp.asarray(env.w) * env.r2(env.mesh, jnp.asarray(z))))

    env.rec["fd"] = (loss(env.x + eps * env.d) - loss(env.x - eps * env.d)) / (2 * eps)


def adjoint_dot_test(
    step: Callable,
    cells: object,
    local: "LocalMesh",
    global_sum: Callable[[float], float],
    *,
    seed: int = 0,
    rtol: float = 1e-10,
) -> float:
    """The distributed step's adjoint check.

    ⟨J v, w⟩ against ⟨v, Jᵀ w⟩ at random ``v`` and ``w``, each inner product over this rank's owned
    rows and summed over the ranks by ``global_sum`` (injected, a collective). One jvp and one vjp
    of ``step`` (the step's non-solve part), about two step evaluations. It catches a wrong
    transpose (a halo built outside :func:`halo_stencil`, a primitive's rule) and raises when the
    two disagree by more than ``rtol``. It does not guard the halo's depth (a radius-2 step at 2
    rings passes it with a wrong gradient); the program-level row against the whole-mesh VJP does.
    Returns the relative difference.

    Args:
        step: The distributed step.
        cells: The input pytree.
        local: The rank's local mesh.
        global_sum: The sum over the ranks.
        seed: The random vectors' seed.
        rtol: The relative tolerance.

    Returns:
        The relative difference.

    Raises:
        ValueError: If the relative difference exceeds ``rtol``.
    """
    import jax
    import jax.numpy as jnp

    owned = np.flatnonzero(np.asarray(local.ring) == 0)
    rng = np.random.default_rng(seed)

    def draw(tree: "object") -> object:
        return jax.tree_util.tree_map(lambda a: jnp.asarray(rng.standard_normal(np.shape(a))), tree)

    def owned_dot(a: object, b: object) -> float:
        pairs = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True)
        return sum(float(np.sum(np.asarray(x)[owned] * np.asarray(y)[owned])) for x, y in pairs)

    v = draw(cells)
    out, jv = jax.jvp(step, (cells,), (v,))
    w = draw(out)
    _, pull = jax.vjp(step, cells)
    (jtw,) = pull(w)
    lhs, rhs = global_sum(owned_dot(jv, w)), global_sum(owned_dot(v, jtw))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), np.finfo(float).tiny)
    if not rel <= rtol:
        raise ValueError(
            f"adjoint_dot_test: <J v, w> = {lhs!r} against <v, J^T w> = {rhs!r} (relative "
            f"{rel:.3e} > {rtol:.0e}): the distributed step's backward is not its transpose — "
            "a halo built outside halo_stencil, or a primitive's rule"
        )
    return rel


def _dot_test(env: types.SimpleNamespace) -> None:
    """Check 3, the adjoint dot test, and a wrong transpose that must raise, into the record.

    The wrong transpose is a restrict whose backward exchanges nothing.

    Args:
        env: The rank's setup (`_setup`).
    """
    import jax.numpy as jnp

    from jaxmali.mesh import operators

    lm, exch = env.local(4)
    st = operators.halo_stencil(lambda z, m=lm.mesh: env.r2(m, z), lm, exch)
    xl = jnp.asarray(np.where(lm.ring > 0, np.nan, env.x[lm.cells]))
    env.rec["dot_rel"] = adjoint_dot_test(st, xl, lm, env.gsum)
    upd, _ = operators.halo_pair(exch, np.flatnonzero(lm.ring > 0), "world_dot_nc")
    ghost = jnp.asarray(np.flatnonzero(lm.ring > 0))

    def wrong(z: "Array", m: "Mesh" = lm.mesh) -> "Array":
        return env.r2(m, upd(z)).at[ghost].set(0.0)

    try:
        adjoint_dot_test(wrong, xl, lm, env.gsum)
        env.rec["dot_wrong_transpose_raised"] = False
    except ValueError:
        env.rec["dot_wrong_transpose_raised"] = True


def _ordered(env: types.SimpleNamespace) -> types.SimpleNamespace:
    """Check 4, the order: two independent halo steps in one checkpointed scan step, logged.

    Under jit, jvp, grad and jit of grad, each rank logs the order its collectives were issued in,
    into the record.

    Args:
        env: The rank's setup (`_setup`).

    Returns:
        ``lm``, the 2-ring local mesh; ``a`` and ``b``, the two steps' inputs; ``log``, the order
        log; ``logged``, which wraps the exchange to log its label; ``sa`` and ``sb``, the two
        halo steps; ``body``, the scan step; and ``walk``, the scanned loss.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.mesh import operators

    lm, exch = env.local(2)
    a, b = (
        jnp.asarray(np.where(lm.ring > 0, np.nan, env.rng.normal(size=env.mesh.n_cells)[lm.cells]))
        for _ in range(2)
    )
    ta, tb = (jnp.asarray(env.rng.normal(size=lm.cells.size)) for _ in range(2))
    log: list = []
    lock = threading.Lock()

    def logged(label: str, skew: bool) -> Callable:
        def host(z: np.ndarray) -> np.ndarray:
            if skew and (env.rank, label) in ((0, "A"), (1, "B")):
                time.sleep(0.5)  # rank 0 holds A, rank 1 holds B
            with lock:  # one MPI call at a time in this process
                log.append(label)
                return exch(z)

        return host

    sa = operators.halo_stencil(lambda z, m=lm.mesh: env.r1(m, z), lm, logged("A", True))
    sb = operators.halo_stencil(lambda z, m=lm.mesh: jnp.cos(env.r1(m, z)), lm, logged("B", True))

    def body(c: tuple, _: None) -> tuple:
        p, q = c
        return (sa(p), sb(q)), None

    def walk(p: "Array", q: "Array") -> "Array":
        (p, q), _ = jax.lax.scan(jax.checkpoint(body), (p, q), None, length=2)
        own = np.flatnonzero(lm.ring == 0)
        return jnp.sum(p[own] ** 2) + jnp.sum(jnp.sin(q[own]))

    forms = {
        "jit": lambda: jax.jit(walk)(a, b),
        "jvp": lambda: jax.jvp(walk, (a, b), (ta, tb)),
        "grad": lambda: jax.grad(walk, (0, 1))(a, b),
        "jit grad": lambda: jax.jit(jax.grad(walk, (0, 1)))(a, b),
    }
    env.rec["order"] = {}
    for name, fn in forms.items():
        log.clear()
        jax.block_until_ready(fn())
        env.rec["order"][name] = list(log)
    return types.SimpleNamespace(
        lm=lm, a=a, b=b, log=log, logged=logged, sa=sa, sb=sb, body=body, walk=walk
    )


def _unordered_control(env: types.SimpleNamespace, od: types.SimpleNamespace) -> Callable:
    """The order's control: the same two updates as unordered callbacks under the same skew.

    Each update is a `pure_callback` of its own primitive; the logged order goes into the record.

    Args:
        env: The rank's setup (`_setup`).
        od: The ordered forms (`_ordered`).

    Returns:
        The control's jitted step.
    """
    import jax
    from jax.extend import core as jex_core
    from jax.interpreters import mlir

    def unordered(label: str) -> Callable:
        prim = jex_core.Primitive(f"unordered_{label}")
        host = od.logged(label, True)

        def impl(z: "Array") -> "Array":
            spec = jax.ShapeDtypeStruct(z.shape, z.dtype)
            return jax.pure_callback(lambda v: np.asarray(host(np.asarray(v))), spec, z)

        prim.def_impl(impl)
        prim.def_abstract_eval(lambda z: jax.core.ShapedArray(z.shape, z.dtype))
        mlir.register_lowering(prim, mlir.lower_fun(impl, multiple_results=False))
        return prim.bind

    ua, ub = unordered("A"), unordered("B")
    od.log.clear()
    unordered_step = jax.jit(lambda p, q: (env.r1(od.lm.mesh, ua(p)), env.r1(od.lm.mesh, ub(q))))
    jax.block_until_ready(unordered_step(od.a, od.b))
    env.rec["order_control"] = list(od.log)
    return unordered_step


def _lowering(
    env: types.SimpleNamespace, od: types.SimpleNamespace, unordered_step: Callable
) -> None:
    """The order's structure: the halo callbacks of the ordered forms sit on a token chain.

    On JAX 0.11's XLA:CPU the unordered control does not reorder, because Python host callbacks run
    one at a time in program order, so the order clause is shown able to fail two ways that do not
    wait on XLA. This is the first: every halo callback in the ordered forms is a side-effecting
    custom call on the halo's token chain, which is what fixes its order, and the unordered
    spelling's carry no token. Each form's callback count and chained count go into the record.

    Args:
        env: The rank's setup (`_setup`).
        od: The ordered forms (`_ordered`).
        unordered_step: The control's jitted step (`_unordered_control`).
    """
    import jax

    def callbacks(lowered: str) -> tuple:
        calls = [ln for ln in lowered.splitlines() if "xla_ffi_python_cpu_callback" in ln]
        chained = [ln for ln in calls if "has_side_effect = true" in ln and "token" in ln]
        return len(calls), len(chained)

    env.rec["lowering"] = {
        "jit": callbacks(jax.jit(od.walk).lower(od.a, od.b).as_text()),
        "jit grad": callbacks(jax.jit(jax.grad(od.walk, (0, 1))).lower(od.a, od.b).as_text()),
        "unordered control": callbacks(cast("Any", unordered_step).lower(od.a, od.b).as_text()),
    }


def _injected(env: types.SimpleNamespace, od: types.SimpleNamespace) -> None:
    """The order's behaviour: a reorder injected on one rank reads as two orders.

    The second way the order clause is shown able to fail: rank 1's step issues B before A, the
    defect an unordered dispatch would make. The shapes match, so the crossed exchanges complete
    rather than hang. The logged order goes into the record.

    Args:
        env: The rank's setup (`_setup`).
        od: The ordered forms (`_ordered`).
    """
    import jax
    import jax.numpy as jnp

    def body_swapped(c: tuple, _: None) -> tuple:
        p, q = c
        q = od.sb(q)
        return (od.sa(p), q), None

    def walk_injected(p: "Array", q: "Array") -> "Array":
        (p, q), _ = jax.lax.scan(
            jax.checkpoint(body_swapped if env.rank == 1 else od.body), (p, q), None, length=2
        )
        own = np.flatnonzero(od.lm.ring == 0)
        return jnp.sum(p[own] ** 2) + jnp.sum(jnp.sin(q[own]))

    od.log.clear()
    jax.block_until_ready(jax.jit(walk_injected)(od.a, od.b))
    env.rec["order_injected"] = list(od.log)


def main() -> int:
    """Run the four checks on this rank and write its record.

    Returns:
        The exit status.
    """
    env = _setup()
    _exchange(env)
    _vjp(env)
    _dot_test(env)
    od = _ordered(env)
    unordered_step = _unordered_control(env, od)
    _lowering(env, od, unordered_step)
    _injected(env, od)
    with open(f"{sys.argv[1]}.r{env.rank}.json", "w") as fh:
        json.dump(env.rec, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
