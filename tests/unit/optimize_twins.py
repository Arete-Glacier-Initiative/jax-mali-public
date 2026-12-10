"""The analytic twins the optimizer rows share.

Quadratics, the event and rejecting twins and a mutated optimizer: each is a small closed-form
problem whose exact answer the rows compare the optimizer's iterates with, so a row's claim is
about the algorithm rather than a solver.
"""

import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from typing import Any


def conditioned_quadratic(
    n: int = 40, cond: float = 1.0e4, seed: int = 0
) -> tuple[jax.Array, jax.Array]:
    """A quadratic with a known spd Hessian of prescribed condition, its eigenbasis generic.

    ``f(z) = 0.5 z^T H z - b^T z`` with a known spd ``H`` of prescribed condition number and a
    rotationally generic eigenbasis — the hard case, used by every row whose claim is about the
    algorithm rather than the metric.

    Args:
        n: The dimension.
        cond: The condition number.
        seed: The draw's seed.

    Returns:
        ``(H, b)``.
    """
    rng = np.random.default_rng(seed)
    d = np.geomspace(1.0, cond, n)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    h = (q * d) @ q.T
    h = 0.5 * (h + h.T)
    b = rng.standard_normal(n)
    return jnp.asarray(h), jnp.asarray(b)


def quadratic(h: jax.Array, b: jax.Array) -> Callable[[jax.Array], jax.Array]:
    """The quadratic ``z -> z^T h z / 2 - b^T z``.

    Args:
        h: Its Hessian.
        b: Its linear term.

    Returns:
        The function.
    """
    return lambda z: 0.5 * z @ h @ z - b @ z


def event_twin(
    *, margin: float = 1.0e-6, jump: float = 0.5, pull: float = 0.05, seed: int = 0
) -> tuple[Callable, Callable, Callable, jax.Array, float]:
    """A small transient with an engineered discrete event: a stall at it, in sixteen cells.

    Each cell's thickness is stepped explicitly, thinned at a rate set by its control ``exp(z_i)``;
    the speed is observed at four epochs, each read at the start of the epoch's closing step (as the
    transient's ``instant`` operator reads the velocity solved at the start of the interval's last
    step, `inversion/walks.py`); and the observation carries a switch: once the front cell ``j``'s
    thickness at that step's start is below ``h_c`` the cell drops out of the dynamic set and its
    neighbours speed up by ``jump * w`` (MALI's floating-margin demotion, `mpas_li_mask.F:411`, in
    its simplest form). The data were taken with the event on at epochs 3 and 4 while the cell's own
    speed record (``pull`` below the boundary) and the prior pull ``z_j`` down, so the smooth
    descent points across the switch and crossing it raises the cost. The start sits on the event's
    side ``margin`` from the boundary with the other components slightly unconverged.

    Args:
        margin: The start's distance from the boundary, on the event's side.
        jump: The neighbours' speed-up once the front cell drops out.
        pull: How far below the boundary the data put ``z_j``.
        seed: The start's perturbation's seed.

    Returns:
        ``(vg, hvp, cost, z0, boundary)``: the jitted value and gradient, Newton product and cost,
        the start and ``z_j``'s boundary.
    """
    event = _event_trajectory(jump)
    z_data = event.z_true.copy()
    z_data[event.j] = event.boundary - pull
    fast = [jump * event.w if e in (2, 3) else 0.0 for e in range(4)]
    d = jnp.stack([jnp.exp(jnp.asarray(z_data)) * (1.0 + f) for f in fast])
    sig, gamma = 0.02, 0.5

    def cost(z: jax.Array) -> jax.Array:
        r = (event.traj(z) - d) / sig
        return 0.5 * jnp.sum(r * r) / r.size + 0.5 * gamma * jnp.sum(z * z) / event.n

    def hvp(z: jax.Array, v: jax.Array) -> jax.Array:
        _, jv = jax.jvp(event.traj, (z,), (v,))
        _, vjp = jax.vjp(event.traj, z)
        (gv,) = vjp(jv / sig**2 / d.size)
        return gv + gamma * v / event.n

    z0 = event.z_true + 0.05 * np.random.default_rng(seed).standard_normal(event.n)
    z0[event.j] = event.boundary + margin
    return (
        jax.jit(jax.value_and_grad(cost)),
        jax.jit(hvp),
        jax.jit(cost),
        jnp.asarray(z0),
        event.boundary,
    )


def _event_trajectory(jump: float) -> types.SimpleNamespace:
    """Build the event twin's trajectory: sixteen cells stepped explicitly, seen at four epochs.

    Args:
        jump: The neighbours' speed-up once the front cell drops out.

    Returns:
        ``boundary``, ``j``, ``n``, ``traj``, ``w``, ``z_true``, by name.
    """
    n, n_steps, epochs, j, h_c, dt, q = 16, 8, (2, 4, 6, 8), 5, 0.55, 0.25, 0.4
    x = np.arange(n, dtype=float)
    w: Any = np.exp(-0.5 * ((x - j) / 1.5) ** 2)
    w[j] = 0.0
    w = jnp.asarray(w)
    boundary = float(np.log((1.0 - h_c) / (5 * dt * q)))  # h_j at epoch 3's solve == h_c

    def traj(z: jax.Array) -> jax.Array:
        h = jnp.ones(n)
        out = []
        for k in range(1, n_steps + 1):
            ev = (h[j] < h_c).astype(z.dtype)
            if k in epochs:
                out.append(jnp.exp(z) * (1.0 + jump * ev * w))
            h = h - dt * q * jnp.exp(z)
        return jnp.stack(out)

    z_true = 0.25 * np.cos(x / 2.5)
    return types.SimpleNamespace(boundary=boundary, j=j, n=n, traj=traj, w=w, z_true=z_true)


def rejecting_twin(n: int = 24, seed: int = 5) -> tuple[Callable, Callable, dict, jax.Array]:
    """A cost whose quadratic model is optimistic at length, so the trust region rejects steps.

    A cost whose quadratic model is optimistic at length — a quartic and an oscillation on a
    cond-400 quadratic, from a start two units out — so the trust region rejects steps (the served
    re-solve and backtracking rows need rejections to have anything to serve or backtrack).

    Args:
        n: The dimension.
        seed: The draw's seed.

    Returns:
        ``(vg, hv, kw, z0)``: the jitted value and gradient and Newton product, the loop's options
        (the jitted cost among them) and the start.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    a = jnp.asarray((q * np.geomspace(1.0, 400.0, n)) @ q.T)
    target = jnp.asarray(rng.standard_normal(n))

    def cost(z: jax.Array) -> jax.Array:
        r = z - target
        return 0.5 * r @ (a @ r) + 2.0 * jnp.sum(r**4) + 3.0 * jnp.sum(jnp.sin(2.0 * r))

    vg = jax.jit(jax.value_and_grad(cost))
    hv = jax.jit(lambda z, v: jax.jvp(jax.grad(cost), (z,), (v,))[1])
    kw = dict(
        cost_fn=jax.jit(cost),
        precondition=lambda v: v / 3.0,
        max_iters=24,
        max_cg=8,
        radius=3.0,
        stall_window=0,
        cg_reorth="full",
        cg_budget="hybrid",
        hybrid_length="growth",
    )
    return vg, hv, kw, jnp.zeros(n) + 2.0


def optimizer_mutated(old: str, new: str, *more: "tuple[str, str]") -> types.ModuleType:
    """Load `src/jaxmali/optimize.py`, text replaced, into a fresh module: a control's injection.

    Each target must occur exactly once and each replacement must land, so a control that did not
    apply cannot read as one that did not fire.

    Args:
        old: The text replaced.
        new: Its replacement.
        *more: Each further ``(old, new)`` pair.

    Returns:
        The module.
    """
    import sys
    import types

    path = pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali" / "optimize.py"
    src = path.read_text(encoding="utf-8")
    mutated = src
    for o, n in ((old, new), *more):
        assert mutated.count(o) == 1, (
            f"the injection's target occurs {mutated.count(o)} times: {o!r}"
        )
        before = mutated
        mutated = mutated.replace(o, n)
        assert mutated != before and n in mutated, f"the injection did not land: {o!r}"
    name = f"_jaxmali_optimize_mutated_{len(sys.modules)}"
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(mutated, f"mutated:{path}", "exec"), mod.__dict__)
    return mod
