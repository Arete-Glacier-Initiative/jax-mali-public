"""forward mode through the seam: the engine's primitive node.

The default velocity node is ``jax.custom_vjp`` over ``jax.pure_callback`` and carries reverse mode
only — ``jax.jvp`` raises *"can't apply forward-mode autodiff (jvp) to a custom_vjp function"* and
``jax.jvp(jax.grad(.))`` *"Pure callbacks do not support JVP"*. ``node_kind="primitive"`` builds the
same node as a primitive triple (solve / tangent / adjoint, plus the HVP as the adjoint's jvp) and
every mode composes by JAX's own rules.

The external element: a dense IFT backend whose residual is pure JAX, so the oracle is ``jax.grad``
/ ``jax.jvp`` straight through a Newton iteration of that residual — none of the engine's
marshalling, rules, signs or call ordering is shared with it. Each mode is checked at round-off, and
the host is counted: the modes are proven to cost what the docstring says (one solve per step
forward, one adjoint per step backward, one tangent per step under jvp, one hvp + one extra adjoint
per step under jvp-of-grad).
"""

from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from toy import TOY_CAPABILITIES

from jaxmali import model as model_mod
from jaxmali.core.state import ModelState
from jaxmali.solver.capabilities import FieldSpec, ParamSpec, SolverCapabilities, SolverRefusal
from jaxmali.solver.diagnostic import (
    VELOCITY_SOLVE_PRIMITIVE,
    DiagnosticSolver,
    identity_convention,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.fo.head import FOBackend

_N_STEPS = 3
_DT = 0.1
_TOL = 1e-9  # round-off on a dense f64 system, not a tolerance band
_NEWTON = 25

DENSE_CAPABILITIES = SolverCapabilities(
    differentiable={
        "thickness": ParamSpec(space="cell", units="(m yr^-1) per m"),
        "muFriction": ParamSpec(space="cell", units="(m yr^-1) per friction unit"),
        "stiffnessFactor": ParamSpec(space="cell", units="(m yr^-1) per unit stiffness"),
    },
    refused={},
    output=FieldSpec(
        units="m yr^-1 [no conversion]",
        space="edge-normal",
        vertical="depth-averaged",
        determinism_atol=1e-12,
    ),
    adjoint_style="ift",
    derivative_modes=("reverse", "forward", "hvp"),
    seed_output_cotangent=True,
)

_NAMES = ("thickness", "muFriction", "stiffnessFactor")


class DenseIFTBackend:
    """``F(u; h, mu, s) = A u + u^3 - B (h * mu * s)``: u on edges, theta on cells.

    Every derivative the engine asks for is taken on the host by ``jax.jvp`` /
    ``jax.vjp`` over this residual with dense solves — the IFT read forwards and
    backwards, and its jvp for the HVP — exactly the algebra ``FOBackend`` performs
    with PETSc. The seed channel is ``u`` (one leaf, edge space), so the seed
    cotangent and the tangent's seed output are read on the same array.
    """

    def __init__(self, n_edges: int, n_cells: int, seed: int = 0) -> None:
        """Draw the residual's matrices.

        Args:
            n_edges: The edge count.
            n_cells: The cell count.
            seed: The random seed.
        """
        rng = np.random.default_rng(seed)
        a = 2.0 * np.eye(n_edges) + 0.1 * rng.standard_normal((n_edges, n_edges))
        self.A = jnp.asarray(a)  # non-symmetric on purpose: J^T != J
        self.B = jnp.asarray(0.5 * rng.standard_normal((n_edges, n_cells)))
        self.n_edges, self.n_cells = n_edges, n_cells
        self.calls = {"solve": 0, "tangent": 0, "adjoint": 0, "hvp": 0, "adjoint_jvp": 0}
        self.last_seed: tuple[np.ndarray] | None = None
        self.last_tangent_seed: np.ndarray | None = None

    # ---- the residual and its root, pure JAX ---------------------------------
    def residual(self, u: "jax.Array", theta: dict) -> "jax.Array":
        """The residual ``F(u; theta)``.

        Args:
            u: The edge velocity.
            theta: The parameters, by name.

        Returns:
            The residual per edge.
        """
        b = theta["thickness"] * theta["muFriction"] * theta["stiffnessFactor"]
        return self.A @ u + u**3 - self.B @ b

    def root(self, theta: dict, u0: "np.ndarray | None" = None) -> "jax.Array":
        """The residual's root, by Newton's method.

        Args:
            theta: The parameters, by name.
            u0: The start, or None for zero.

        Returns:
            The root.
        """
        u = jnp.zeros(self.n_edges) if u0 is None else jnp.asarray(u0)
        for _ in range(_NEWTON):
            u = u - jnp.linalg.solve(self.A + 3.0 * jnp.diag(u**2), self.residual(u, theta))
        return u

    def theta(self, fields: "Mapping[str, ArrayLike]") -> dict:
        """The parameters of the fields, with a unit stiffness factor where none is given.

        Args:
            fields: The fields, by name.

        Returns:
            The parameters, by name, in float64.
        """
        f = dict(fields)
        f.setdefault("stiffnessFactor", np.ones(self.n_cells))
        return {k: jnp.asarray(f[k], dtype=jnp.float64) for k in _NAMES}

    def _jacobian(self, u: "jax.Array") -> "jax.Array":
        return self.A + 3.0 * jnp.diag(u**2)

    # ---- the protocol ----------------------------------------------------------
    def initial_seed(self) -> "tuple[np.ndarray]":
        """The cold seed: zero velocity.

        Returns:
            The seed.
        """
        return (np.zeros(self.n_edges),)

    def solve(self, fields: "Mapping[str, ArrayLike]", seed: tuple | None = None) -> "np.ndarray":
        """Solve for the root at the fields' parameters, from the seed.

        Args:
            fields: The fields, by name.
            seed: The seed, or None for a cold start.

        Returns:
            The root.
        """
        self.calls["solve"] += 1
        u = self.root(self.theta(fields), None if seed is None else seed[0])
        self.last_seed = (np.asarray(u),)
        return np.asarray(u)

    def tangent(
        self,
        dtheta: dict,
        fields: dict | None = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
    ) -> "np.ndarray":
        """The root's tangent along ``dtheta``, by the IFT.

        Args:
            dtheta: The parameters' tangent, by name.
            fields: The fields, by name.
            guess: The root's warm start, or None.

        Returns:
            The velocity's tangent.
        """
        self.calls["tangent"] += 1
        theta = self.theta(cast("dict[Any, Any]", fields))
        u = self.root(theta, None if guess is None else guess[0])
        d = {k: jnp.asarray(dtheta.get(k, np.zeros(self.n_cells))) for k in theta}
        _, dF = jax.jvp(lambda th: self.residual(u, th), (theta,), (d,))
        du = -jnp.linalg.solve(self._jacobian(u), dF)
        self.last_tangent_seed = np.asarray(du)
        return np.asarray(du)

    def _adjoint_pure(
        self,
        theta: dict,
        seed: "jax.Array",
        seed_cotangent: "jax.Array",
        guess: "np.ndarray | None",
    ) -> dict:
        u = self.root(theta, guess)
        lam = jnp.linalg.solve(self._jacobian(u).T, seed + seed_cotangent)
        _, pull = jax.vjp(lambda th: self.residual(u, th), theta)
        (bars,) = pull(lam)
        return {k: -bars[k] for k in theta}

    def adjoint(
        self,
        seed: "ArrayLike",
        wrt: tuple = ("thickness",),
        fields: dict | None = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
        seed_cotangent: "np.ndarray | None" = None,
    ) -> dict:
        """The parameters' cotangent of the velocity's cotangent, by the IFT.

        Args:
            seed: The velocity's cotangent.
            wrt: The parameters returned.
            fields: The fields, by name.
            guess: The root's warm start, or None.
            seed_cotangent: The seed channel's cotangent, or None for zero.

        Returns:
            Each parameter's cotangent, by name.
        """
        self.calls["adjoint"] += 1
        theta = self.theta(cast("dict[Any, Any]", fields))
        sc = jnp.zeros(self.n_edges) if seed_cotangent is None else jnp.asarray(seed_cotangent)
        g = self._adjoint_pure(theta, jnp.asarray(seed), sc, None if guess is None else guess[0])
        return {k: np.asarray(g[k]) for k in wrt}

    def _adjoint_jvp_pure(
        self,
        seed: "ArrayLike",
        v: dict,
        fields: dict | None,
        guess: "tuple[np.ndarray, ...] | None",
        seed_cotangent: "np.ndarray | None",
        seed_dot: "np.ndarray | None",
        seed_cotangent_dot: "np.ndarray | None",
    ) -> tuple:
        # the jvp of the adjoint along the parameters and the cotangent, by JAX over the
        # dense IFT — the oracle's own arithmetic, none of the engine's
        theta = self.theta(cast("dict[Any, Any]", fields))
        sc = jnp.zeros(self.n_edges) if seed_cotangent is None else jnp.asarray(seed_cotangent)
        d = {k: jnp.asarray(v.get(k, np.zeros(self.n_cells))) for k in theta}
        ds = jnp.zeros(self.n_edges) if seed_dot is None else jnp.asarray(seed_dot)
        dsc = (
            jnp.zeros(self.n_edges)
            if seed_cotangent_dot is None
            else jnp.asarray(seed_cotangent_dot)
        )
        g0 = None if guess is None else guess[0]
        return jax.jvp(
            lambda th, s_, c_: self._adjoint_pure(th, s_, c_, g0),
            (theta, jnp.asarray(seed), sc),
            (d, ds, dsc),
        )

    def hvp(
        self,
        seed: "ArrayLike",
        v: dict,
        wrt: tuple = ("thickness",),
        fields: dict | None = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
        seed_cotangent: "np.ndarray | None" = None,
        reuse_tangent: bool = False,
        seed_dot: "np.ndarray | None" = None,
        seed_cotangent_dot: "np.ndarray | None" = None,
    ) -> dict:
        """The adjoint's jvp along ``v``.

        Args:
            seed: The velocity's cotangent.
            v: The parameters' tangent, by name.
            wrt: The parameters returned.
            fields: The fields, by name.
            guess: The root's warm start, or None.
            seed_cotangent: The seed channel's cotangent, or None for zero.
            reuse_tangent: Whether to reuse the tangent last handed; the dense backend recomputes
                it.
            seed_dot: The tangent of ``seed``, or None for zero.
            seed_cotangent_dot: The tangent of ``seed_cotangent``, or None for zero.

        Returns:
            Each parameter's Hessian-vector product, by name.
        """
        self.calls["hvp"] += 1
        _, dg = self._adjoint_jvp_pure(
            seed, v, fields, guess, seed_cotangent, seed_dot, seed_cotangent_dot
        )
        return {k: np.asarray(dg[k]) for k in wrt}

    def adjoint_jvp(
        self,
        seed: "ArrayLike",
        v: dict,
        wrt: tuple = ("thickness",),
        fields: dict | None = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
        seed_cotangent: "np.ndarray | None" = None,
        reuse_tangent: bool = False,
        seed_dot: "np.ndarray | None" = None,
        seed_cotangent_dot: "np.ndarray | None" = None,
    ) -> tuple[dict, dict]:
        # The fused backward step: the adjoint and its jvp from one call
        """The adjoint and its jvp along ``v``, from one call.

        Args:
            seed: The velocity's cotangent.
            v: The parameters' tangent, by name.
            wrt: The parameters returned.
            fields: The fields, by name.
            guess: The root's warm start, or None.
            seed_cotangent: The seed channel's cotangent, or None for zero.
            reuse_tangent: Whether to reuse the tangent last handed; the dense backend recomputes
                it.
            seed_dot: The tangent of ``seed``, or None for zero.
            seed_cotangent_dot: The tangent of ``seed_cotangent``, or None for zero.

        Returns:
            ``(adjoint, its jvp)``, each by parameter.
        """
        self.calls["adjoint_jvp"] += 1
        g, dg = self._adjoint_jvp_pure(
            seed, v, fields, guess, seed_cotangent, seed_dot, seed_cotangent_dot
        )
        return {k: np.asarray(g[k]) for k in wrt}, {k: np.asarray(dg[k]) for k in wrt}

    def close(self) -> None:
        """Release nothing: the backend holds no external resource."""
        pass

    def reset(self) -> None:
        """Zero the call counts."""
        for k in self.calls:
            self.calls[k] = 0


def _problem(mesh: "Mesh", seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    n_c, n_e = int(mesh.n_cells), int(mesh.n_edges)
    return dict(
        theta0=(
            jnp.asarray(1.0 + 0.2 * rng.random(n_c)),
            jnp.asarray(1.0 + 0.2 * rng.random(n_c)),
            jnp.asarray(1.0 + 0.1 * rng.random(n_c)),
        ),
        v=(
            jnp.asarray(rng.standard_normal(n_c)),
            jnp.asarray(rng.standard_normal(n_c)),
            jnp.asarray(0.3 * rng.standard_normal(n_c)),
        ),
        obs=jnp.asarray(rng.standard_normal(n_c)),
        w_edge=jnp.asarray(rng.standard_normal(n_e)),
    )


def _objective(
    mesh: "Mesh",
    be: "DenseIFTBackend",
    prob: dict,
    node_fn: "Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]",
    *,
    checkpoint: bool = True,
    policy: "Callable[..., bool] | None" = None,
) -> "Callable[[tuple], jax.Array]":
    """The 3-step scan ``h -> u -> h``.

    The objective reads the final thickness, the final edge velocity and the final seed channel, so
    the second output's tangent and cotangent are both exercised.

    Args:
        mesh: The synthetic mesh.
        be: The dense backend.
        prob: The problem.
        node_fn: The velocity node, ``node_fn(h, mu, s, seed) -> (u, seed)``.
        checkpoint: Whether the scan's step is checkpointed.
        policy: The checkpoint policy, or None for the model's.

    Returns:
        The objective of the controls.
    """
    policy = model_mod.save_solver_callbacks if policy is None else policy

    def objective(theta: tuple) -> "jax.Array":
        h, mu, s = theta

        def step(carry: "tuple[jax.Array, jax.Array]", _: None) -> tuple:
            hh, seed = carry
            u, seed_out = node_fn(hh, mu, s, seed)
            flux = be.B.T @ u
            hh = hh - _DT * 0.01 * flux + _DT * jnp.sin(flux)
            return (hh, seed_out), u

        body = jax.checkpoint(step, policy=policy) if checkpoint else step
        (h_T, seed_T), us = jax.lax.scan(body, (h, jnp.zeros(mesh.n_edges)), None, length=_N_STEPS)
        return (
            0.5 * jnp.sum((h_T - prob["obs"]) ** 2)
            + 0.1 * jnp.sum(prob["w_edge"] * us[-1] ** 2)
            + 0.2 * jnp.sum(seed_T**2)
        )

    return objective


def _oracle_node_fn(
    be: "DenseIFTBackend", *, h_fixed: bool = False
) -> "Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]":
    def node_fn(h: "jax.Array", mu: "jax.Array", s: "jax.Array", seed: "jax.Array") -> tuple:
        hh = jax.lax.stop_gradient(h) if h_fixed else h
        u = be.root({"thickness": hh, "muFriction": mu, "stiffnessFactor": s})
        return u, u

    return node_fn


def _engine_node_fn(
    eng: "DiagnosticSolver", mesh: "Mesh", extra_params: dict | None = None
) -> "Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]":
    def node_fn(
        h: "jax.Array", mu: "jax.Array", s: "jax.Array", seed: "jax.Array"
    ) -> "tuple[jax.Array, jax.Array]":
        st = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges), solver_seed=(seed,))
        return cast(
            "tuple[jax.Array, jax.Array]",
            eng.solve(mesh, st, {"muFriction": mu, "stiffnessFactor": s, **(extra_params or {})}),
        )

    return node_fn


def _rel(a: "np.ndarray", b: "ArrayLike") -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _flat(t: tuple) -> "np.ndarray":
    return np.concatenate([np.asarray(x).ravel() for x in t])


@pytest.fixture
def rig(mesh: "Mesh") -> dict:
    """A dense backend on the mesh and its problem.

    Args:
        mesh: The synthetic mesh.

    Returns:
        The backend, the problem, its start controls and its direction.
    """
    be = DenseIFTBackend(int(mesh.n_edges), int(mesh.n_cells))
    prob = _problem(mesh)
    return dict(be=be, prob=prob, theta0=prob["theta0"], v=prob["v"])


def _reference(
    mesh: "Mesh", rig: dict, **oracle_kw: bool
) -> "tuple[float, np.ndarray, float, np.ndarray]":
    f = _objective(mesh, rig["be"], rig["prob"], _oracle_node_fn(rig["be"], **oracle_kw))
    th, v = rig["theta0"], rig["v"]
    J = float(f(th))
    g = jax.grad(f)(th)
    _, dJ = jax.jvp(f, (th,), (v,))
    _, Hv = jax.jvp(jax.grad(f), (th,), (v,))
    return J, _flat(g), float(dJ), _flat(Hv)


def _engine(
    mesh: "Mesh", rig: dict, node_kind: str, extra_params: dict | None = None, **obj_kw: object
) -> tuple:
    eng = DiagnosticSolver(rig["be"], DENSE_CAPABILITIES, identity_convention, node_kind=node_kind)
    obj = _objective(
        mesh,
        rig["be"],
        rig["prob"],
        _engine_node_fn(eng, mesh, extra_params),
        **cast("dict[str, Any]", obj_kw),
    )
    return eng, obj


def test_the_primitive_node_carries_every_mode_through_a_checkpointed_scan_at_round_off(
    mesh: "Mesh", rig: dict
) -> None:
    """Jit + the production checkpoint policy.

    Value, grad, jvp, jvp(grad) and grad(<grad, v>) against the pure-JAX oracle, and the host
    counted per mode.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    J_ref, g_ref, dJ_ref, Hv_ref = _reference(mesh, rig)
    eng, obj = _engine(mesh, rig, "primitive")
    be, th, v = rig["be"], rig["theta0"], rig["v"]
    n = _N_STEPS

    be.reset()
    assert _rel(jax.jit(obj)(th), J_ref) < _TOL
    assert be.calls == {"solve": n, "tangent": 0, "adjoint": 0, "hvp": 0, "adjoint_jvp": 0}, (
        be.calls
    )

    be.reset()
    g = jax.jit(jax.grad(obj))(th)
    assert _rel(_flat(g), g_ref) < _TOL, _rel(_flat(g), g_ref)
    assert be.calls == {"solve": n, "tangent": 0, "adjoint": n, "hvp": 0, "adjoint_jvp": 0}, (
        be.calls
    )

    be.reset()
    Jv, dJ = jax.jit(lambda t, d: jax.jvp(obj, (t,), (d,)))(th, v)
    assert _rel(Jv, J_ref) < _TOL and _rel(dJ, dJ_ref) < _TOL, (float(dJ), dJ_ref)
    assert be.calls == {"solve": n, "tangent": n, "adjoint": 0, "hvp": 0, "adjoint_jvp": 0}, (
        be.calls
    )

    be.reset()
    g2, Hv = jax.jit(lambda t, d: jax.jvp(jax.grad(obj), (t,), (d,)))(th, v)
    assert _rel(_flat(g2), g_ref) < _TOL
    assert _rel(_flat(Hv), Hv_ref) < _TOL, _rel(_flat(Hv), Hv_ref)
    # per step: the solve and the tangent forward; one fused call backward: the adjoint, its jvp
    # along the parameters (the second-order half) and along the cotangent's tangent (the
    # Gauss-Newton half), one linearization
    _assert_node_calls(Hv_ref, be, mesh, n, obj, rig, th, v)


def _assert_node_calls(
    Hv_ref: "np.ndarray",
    be: "DenseIFTBackend",
    mesh: "Mesh",
    n: "int",
    obj: "Callable[..., jax.Array]",
    rig: "dict[Any, Any]",
    th: "jax.Array",
    v: "jax.Array",
) -> "None":
    """Assert the node's solve, tangent, adjoint and product counts, with and without remat.

    Args:
        Hv_ref: The reference Hessian product.
        be: The rig's backend.
        mesh: The synthetic mesh.
        n: The step count.
        obj: The objective.
        rig: The dense backend and its problem.
        th: The initial controls.
        v: The direction.
    """
    assert be.calls == {
        "solve": n,
        "tangent": n,
        "adjoint": 0,
        "hvp": 0,
        "adjoint_jvp": n,
    }, be.calls

    def dot_grad(t: tuple, d: tuple) -> tuple:
        return jax.grad(lambda tt: sum(jnp.vdot(a, b) for a, b in zip(jax.grad(obj)(tt), d)))(t)

    be.reset()
    rr = jax.jit(dot_grad)(th, v)
    assert _rel(_flat(rr), Hv_ref) < _TOL, _rel(_flat(rr), Hv_ref)
    # ...and without the checkpoint, so the fused primitive is linearized under the trace-level
    # partial-eval rule rather than the checkpoint's jaxpr-level one: the two registrations the
    # fused primitive declares, each exercised
    _, obj_nc = _engine(mesh, rig, "primitive", checkpoint=False)
    be.reset()
    rr2 = jax.jit(
        lambda t, d: jax.grad(
            lambda tt: sum(jnp.vdot(a, b) for a, b in zip(jax.grad(obj_nc)(tt), d))
        )(t)
    )(th, v)
    assert _rel(_flat(rr2), Hv_ref) < _TOL, _rel(_flat(rr2), Hv_ref)
    assert be.calls == {
        "solve": n,
        "tangent": n,
        "adjoint": 2 * n,
        "hvp": n,
        "adjoint_jvp": 0,
    }, be.calls
    # Reverse-over-reverse takes the linearization rule, not the fused primitive: the primal by
    # `adjoint_p` and the linear part by `hvp_p` (with the cotangent's tangent), whose transposes
    # are `hvp_p` and `tangent_p`. Two host calls per step there, on the path the trajectory budget
    # refuses.
    assert be.calls == {
        "solve": n,
        "tangent": n,
        "adjoint": 2 * n,
        "hvp": n,
        "adjoint_jvp": 0,
    }, be.calls


def test_the_default_node_is_UNTOUCHED_and_raises_the_banked_string_under_jvp(
    mesh: "Mesh", rig: dict
) -> None:
    """Gate 2's fast half.

    The default engine still builds a `jax.custom_vjp`, its grad still matches, and `jax.jvp`
    through it raises JAX's reverse-only error. The primitive engine's node is the triple, by name.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    J_ref, g_ref, _, _ = _reference(mesh, rig)
    eng, obj = _engine(mesh, rig, "custom_vjp")
    th, v = rig["theta0"], rig["v"]
    assert _rel(jax.jit(obj)(th), J_ref) < _TOL
    assert _rel(_flat(jax.jit(jax.grad(obj))(th)), g_ref) < _TOL
    (node,) = eng.nodes.values()
    assert isinstance(node, jax.custom_vjp), type(node)
    with pytest.raises(TypeError, match="can't apply forward-mode autodiff"):
        jax.jvp(obj, (th,), (v,))

    eng_p, obj_p = _engine(mesh, rig, "primitive")
    jax.jit(obj_p)(th)
    (node_p,) = eng_p.nodes.values()
    names = tuple(p.name for p in node_p.primitives)
    assert names == (
        VELOCITY_SOLVE_PRIMITIVE,
        "jaxmali_velocity_tangent",
        "jaxmali_velocity_adjoint",
        "jaxmali_velocity_hvp",
        "jaxmali_velocity_adjoint_jvp",
    ), names


def test_the_checkpoint_policy_NAMES_the_solve_primitive_or_the_backward_RE_SOLVES(
    mesh: "Mesh", rig: dict
) -> None:
    """`model.save_solver_callbacks` carries the primitive's name as a string.

    This row binds it to `diagnostic.VELOCITY_SOLVE_PRIMITIVE` and shows the negative control: a
    policy without the name re-solves every step in the backward (2n solves against n), which is the
    cost the name exists to prevent.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """

    class _P:
        def __init__(self, name: str) -> None:
            self.name = name

    assert model_mod.save_solver_callbacks(cast("Any", _P(VELOCITY_SOLVE_PRIMITIVE)))
    assert model_mod.save_solver_callbacks(cast("Any", _P("custom_vjp_call")))
    assert not model_mod.save_solver_callbacks(cast("Any", _P("add")))

    _, g_ref, _, _ = _reference(mesh, rig)
    be, th = rig["be"], rig["theta0"]
    n = _N_STEPS

    def without_the_name(prim: "jax.extend.core.Primitive", *_: object, **__: object) -> bool:
        return prim.name in ("pure_callback", "custom_vjp_call")

    _, obj_nc = _engine(mesh, rig, "primitive", policy=without_the_name)
    be.reset()
    g = jax.jit(jax.grad(obj_nc))(th)
    assert _rel(_flat(g), g_ref) < _TOL  # still correct — only the cost moves
    assert be.calls["solve"] == 2 * n, be.calls  # the backward re-solved every step

    _, obj = _engine(mesh, rig, "primitive")
    be.reset()
    jax.jit(jax.grad(obj))(th)
    assert be.calls["solve"] == n, be.calls


def test_h_cotangent_zero_ok_makes_thickness_a_NON_differentiable_input_in_both_modes(
    mesh: "Mesh", rig: dict
) -> None:
    """The default node drops the h cotangent under `h_cotangent_zero_ok`.

    The primitive node makes thickness a non-differentiable input of the SOLVE in forward mode too
    (the oracle: `stop_gradient` on the solve's h), so the two readings cannot diverge at second
    order. grad, jvp and jvp(grad) at round-off against that oracle; a thickness-only direction
    costs no tangent call.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    J_ref, g_ref, dJ_ref, Hv_ref = _reference(mesh, rig, h_fixed=True)
    be, th, v = rig["be"], rig["theta0"], rig["v"]
    _, obj = _engine(mesh, rig, "primitive", {"h_cotangent_zero_ok": True})
    assert _rel(jax.jit(obj)(th), J_ref) < _TOL
    assert _rel(_flat(jax.jit(jax.grad(obj))(th)), g_ref) < _TOL
    _, dJ = jax.jit(lambda t, d: jax.jvp(obj, (t,), (d,)))(th, v)
    assert _rel(dJ, dJ_ref) < _TOL
    _, Hv = jax.jit(lambda t, d: jax.jvp(jax.grad(obj), (t,), (d,)))(th, v)
    assert _rel(_flat(Hv), Hv_ref) < _TOL, _rel(_flat(Hv), Hv_ref)
    # a thickness-only differentiation (mu, s closed over, so their tangents are
    # symbolic zeros — an explicit zero array is not one): no direction the solve
    # accepts reaches the node, so the tangent is never called
    be.reset()
    _, dJ_h = jax.jit(lambda h, d: jax.jvp(lambda hh: obj((hh, th[1], th[2])), (h,), (d,)))(
        th[0], v[0]
    )
    assert be.calls["tangent"] == 0, be.calls
    _, dJ_h_ref = jax.jvp(
        lambda hh: _objective(mesh, be, rig["prob"], _oracle_node_fn(be, h_fixed=True))(
            (hh, th[1], th[2])
        ),
        (th[0],),
        (v[0],),
    )
    assert _rel(dJ_h, dJ_h_ref) < _TOL


def test_a_backend_without_forward_mode_is_REFUSED_at_the_node_build(mesh: "Mesh") -> None:
    """The capability table drives.

    The toy declares `forward_mode` refused, so asking its engine for the primitive node raises the
    typed refusal rather than reaching a `tangent` the backend does not have; an unknown node kind
    is refused at construction.

    Args:
        mesh: The synthetic mesh.
    """
    from toy import ToyBackend

    be = ToyBackend(mesh)
    eng = DiagnosticSolver(
        cast("FOBackend", be), TOY_CAPABILITIES, identity_convention, node_kind="primitive"
    )
    st = ModelState(H=jnp.ones(mesh.n_cells), u_edge=jnp.zeros(mesh.n_edges))
    with pytest.raises(SolverRefusal):
        eng.solve(mesh, st, {"muFriction": jnp.ones(mesh.n_cells)})
    with pytest.raises(ValueError, match="node_kind"):
        DiagnosticSolver(
            cast("FOBackend", be), TOY_CAPABILITIES, identity_convention, node_kind="sibling"
        )


def test_the_primitive_node_is_cached_across_traces(mesh: "Mesh", rig: dict) -> None:
    """The primitive node is built once and reused across traces.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    eng, obj = _engine(mesh, rig, "primitive")
    th = rig["theta0"]
    jax.jit(obj)(th)
    assert len(eng.nodes) == 1
    jax.jit(jax.grad(obj))(th)
    assert len(eng.nodes) == 1


# -----------------------------------------------------------------------------
# The thermal node's twin: the source half of the forward-mode rows
# -----------------------------------------------------------------------------
#
# The FO head's thermal node (`FOSolver.solve_thermal`) is what a
# `config_thermal_solver = 'temperature'` case composes (production's path), and its default builder
# is a `custom_vjp`. The rows below are the ones that need no solver: the default builder is
# untouched and still a `custom_vjp`, the primitive family is a sibling selected by `node_kind`, the
# remat policy names its solve primitive, and the closed algebra has exactly one definition in the
# tree. The behavioural half (the forward and the transpose bitwise the default's, the tangent's
# transpose identity, the FD arms) is `tests/petsc/test_fo_thermal_forward_mode.py`, because it
# needs a real FO backend.


def _head_source() -> str:
    import pathlib

    import jaxmali.solver.fo.head as _h

    return pathlib.Path(_h.__file__).read_text(encoding="utf-8")


def test_the_DEFAULT_thermal_node_is_a_custom_vjp_and_the_primitive_family_is_a_SIBLING() -> None:
    """Gate 2 for the thermal node.

    The default builder still declares `@jax.custom_vjp` and hands all four cotangents to
    `FOBackend.adjoint`, the primitive builder exists beside it, and `solve_thermal` reaches the
    second one only through `node_kind`.

    It reads source because the alternative needs a solver. What it can fail on is
    the thing that would actually go wrong: the primitive family quietly becoming the
    default, or the default builder growing a branch of its own.
    """
    from jaxmali.solver.fo.head import FOSolver

    src = _head_source()
    default = src[
        src.index("    def _build_thermal_node(") : src.index(
            "    def _build_primitive_thermal_node("
        )
    ]
    sibling = src[src.index("    def _build_primitive_thermal_node(") :]
    sibling = sibling[: sibling.index("\n    def initial_seed(")]

    assert "@jax.custom_vjp" in default and "thermal_cotangents=(" in default, (
        "FOSolver.solve_thermal's DEFAULT node is not a custom_vjp handing the thermal "
        "cotangents to FOBackend.adjoint"
    )
    # the default builder carries no node-kind branch: the dispatch is the caller's
    assert "node_kind" not in default and "primitive_family" not in default, (
        "the default thermal builder reaches the primitive family — it must stay the "
        "node it was, with the branch in `solve_thermal`"
    )
    assert "primitive_family(" in sibling and "@jax.custom_vjp" not in sibling
    # and the dispatch is on the constructor's argument, defaulting to the custom_vjp
    import inspect

    # The default is the owner's value, read through the owner: the default is
    # `diagnostic.DEFAULT_NODE_KIND`, and the dispatch goes through the one selector rather than
    # re-spelling the value set.
    from jaxmali.solver.diagnostic import DEFAULT_NODE_KIND

    assert inspect.signature(FOSolver.__init__).parameters["node_kind"].default == DEFAULT_NODE_KIND
    dispatch = src[src.index("        node = self._thermal_nodes.get(key)") :][:1200]
    assert "select_node_builder(" in dispatch, dispatch[:400]
    assert '"primitive"' not in dispatch, (
        "the thermal dispatch re-spells the node-kind value set; `diagnostic` owns it"
    )


def test_the_checkpoint_policy_NAMES_the_THERMAL_solve_primitive_too() -> None:
    """`model.save_solver_callbacks` carries the thermal node's solve primitive as a string.

    This row binds it to `solver/fo/head.THERMAL_SOLVE_PRIMITIVE`.

    Recomputing that node in the backward is a velocity solve plus the same-step
    heating export — strictly more than the engine node's, whose own negative control
    is measured above at 4 solves against 2.
    """
    from jaxmali.solver.fo.head import THERMAL_PRIMITIVE_PREFIX, THERMAL_SOLVE_PRIMITIVE

    class _P:
        def __init__(self, name: str) -> None:
            self.name = name

    assert THERMAL_SOLVE_PRIMITIVE == f"{THERMAL_PRIMITIVE_PREFIX}_solve"
    assert THERMAL_SOLVE_PRIMITIVE != VELOCITY_SOLVE_PRIMITIVE
    assert model_mod.save_solver_callbacks(cast("Any", _P(THERMAL_SOLVE_PRIMITIVE)))
    # the sibling primitives are not saved — recomputing a tangent or an adjoint is
    # what remat is for; only the SOLVE is the thing that must not run twice
    for suffix in ("tangent", "adjoint", "hvp", "adjoint_jvp"):
        assert not model_mod.save_solver_callbacks(
            cast("Any", _P(f"{THERMAL_PRIMITIVE_PREFIX}_{suffix}"))
        )


def test_the_primitive_ALGEBRA_HAS_EXACTLY_ONE_DEFINITION_in_the_tree() -> None:
    """A convention holds only with a firing test, here on the thing that now has two callers.

    The six rules that close the primitive family (`solve.jvp`, `tangent.transpose`, `adjoint.jvp`,
    `adjoint.transpose`, `hvp.transpose`) are registered in one place.

    The engine's velocity node and the FO head's thermal node differ in their signature and their
    marshalling and not at all in the algebra, so a second registration site would be a second copy
    of the IFT transpose relationships — exactly the drift this repo's conventions name. Enforced by
    counting the registration sites, which is what a copy would add.
    """
    import pathlib

    import jaxmali

    root = pathlib.Path(jaxmali.__file__).parent
    sites = {
        p.relative_to(root).as_posix(): (
            p.read_text(encoding="utf-8").count("ad.primitive_jvps[")
            + p.read_text(encoding="utf-8").count("ad.primitive_transposes[")
            # the fused primitive's two partial-eval rules: registries the public shim does not
            # expose, so they are imported by name and counted by that name
            + p.read_text(encoding="utf-8").count("_pe.custom_partial_eval_rules[")
            + p.read_text(encoding="utf-8").count("_pe.partial_eval_jaxpr_custom_rules[")
        )
        for p in root.rglob("*.py")
    }
    nonzero = {k: v for k, v in sites.items() if v}
    assert nonzero == {"solver/diagnostic.py": 7}, nonzero
    # ...and both node builders reach it by call
    from jaxmali.solver.diagnostic import primitive_family

    assert callable(primitive_family)
    assert "primitive_family(" in _head_source()


def test_the_fused_backward_steps_JAX_couplings_are_DECLARED_and_present(
    mesh: "Mesh", rig: dict
) -> None:
    """The fused primitive rides four JAX registries.

    The public `ad.primitive_jvps` / `ad.primitive_transposes` and the two partial-eval registries
    the public shim only partly exposes — and a JAX bump could stop consulting one of them without
    an error at import. This row binds each registry to the entry it must hold for a built family,
    and records the configuration that selects the path at all: direct linearize on (JAX 0.11's
    default), which is why reverse-over-reverse reaches the checkpoint's jaxpr-level partial eval
    rather than a linearization rule. The version is printed, not asserted — a bump is a
    re-measurement, not a red row.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    from jax._src.interpreters import ad as _ad
    from jax._src.interpreters import partial_eval as _pe

    eng, obj = _engine(mesh, rig, "primitive")
    jax.jit(obj)(rig["theta0"])
    (node,) = eng.nodes.values()
    solve_p, tangent_p, adjoint_p, hvp_p, fused_p = node.primitives
    assert solve_p in _ad.primitive_jvps and adjoint_p in _ad.primitive_jvps
    assert tangent_p in _ad.primitive_transposes and adjoint_p in _ad.primitive_transposes
    assert hvp_p in _ad.primitive_transposes
    assert fused_p in _pe.custom_partial_eval_rules, "the trace-level split is not registered"
    assert fused_p in _pe.partial_eval_jaxpr_custom_rules, "the jaxpr-level split is not registered"
    assert fused_p not in _ad.primitive_transposes  # not linear: it holds the primal output
    assert adjoint_p not in _ad.primitive_linearizations  # the split rules, not a linearization
    assert jax.config.jax_use_direct_linearize is True, (
        "direct linearize is OFF — the path the record measured and gated is not the one JAX takes"
    )
    print(
        f"\ncouplings on jax {jax.__version__}: jvps {{solve, adjoint}}, transposes "
        "{tangent, adjoint, hvp}, partial-eval {trace, jaxpr} for the fused primitive; "
        f"direct_linearize={jax.config.jax_use_direct_linearize}"
    )


def test_the_tangent_stash_is_bounded_in_BYTES_and_evicts_the_OLDEST() -> None:
    """The tangent stash is bounded in bytes and evicts the oldest.

    The stash that serves the HVP's stage 1 from the forward's tangents holds full nodal velocity
    fields on rank 0, so its bound is a BYTE budget, not a slot count, and beyond it the oldest
    entry goes — the backward visits the latest steps first, so the ones kept are the ones hit
    first. Exercised on the backend's own method over a bare instance (no solver): fill it past the
    budget with 8 MB arrays, assert the resident bytes stay under the budget, the newest entries
    survive and the oldest are gone; and a budget of one entry still holds the last tangent (a stash
    that could hold nothing would break `reuse_tangent` on the one-state composition).
    """
    import numpy as np

    from jaxmali.solver.fo import head as head_mod

    be = head_mod.FOBackend.__new__(head_mod.FOBackend)
    be.tangent_stash = {}
    mb = 8
    du = np.ones(mb * 1_000_000 // 8, dtype=np.float64)  # 8 MB
    n = int(head_mod.TANGENT_STASH_MB // mb) + 10
    for i in range(n):
        be.stash_tangent(b"k%03d" % i, b"d", du, 0.0)
    assert be.tangent_stash_bytes() <= head_mod.TANGENT_STASH_MB * 1e6
    keys = list(be.tangent_stash)
    assert keys[-1] == (b"k%03d" % (n - 1), b"d"), "the newest entry was evicted"
    assert (b"k000", b"d") not in be.tangent_stash, "the oldest entry survived"
    assert len(keys) == int(head_mod.TANGENT_STASH_MB // mb), len(keys)
    # a budget smaller than one entry still keeps the last tangent
    old = head_mod.TANGENT_STASH_MB
    try:
        head_mod.TANGENT_STASH_MB = 1
        be.stash_tangent(b"last", b"d", du, 0.0)
        assert list(be.tangent_stash) == [(b"last", b"d")]
    finally:
        head_mod.TANGENT_STASH_MB = old


def test_the_jacobian_store_is_bounded_in_BYTES_and_evicts_the_OLDEST() -> None:
    """The per-rank store of retained Jacobians is a byte budget, oldest out.

    The per-rank store of retained Jacobians (one per rank per state) is a BYTE budget, oldest out,
    exercised on the context's own methods over a bare instance: fill it past the budget, assert the
    bytes stay under it, the newest survive, the oldest is gone, and a `refill` spelling retains
    nothing.
    """
    import os

    import numpy as np

    from jaxmali.solver.fo import solve as solve_mod

    ctx = solve_mod.FOSolveContext.__new__(solve_mod.FOSolveContext)
    ctx.jac_store = {}
    mb = 8
    vals = np.ones(mb * 1_000_000 // 8, dtype=np.float64)
    prev = os.environ.get(solve_mod.JACOBIAN_RETENTION_ENV)
    try:
        os.environ[solve_mod.JACOBIAN_RETENTION_ENV] = "hold_across_sweeps"  # default: refill
        n = int(solve_mod.JAC_STORE_MB // mb) + 5
        for i in range(n):
            cast("Any", ctx).last_fill_values = vals
            ctx.retain_jacobian(b"k%03d" % i, 1e-9, "root")
        assert ctx.jac_store_bytes() <= solve_mod.JAC_STORE_MB * 1e6
        keys = list(ctx.jac_store)
        assert keys[-1] == b"k%03d" % (n - 1) and b"k000" not in ctx.jac_store
        assert len(keys) == int(solve_mod.JAC_STORE_MB // mb), len(keys)
        os.environ[solve_mod.JACOBIAN_RETENTION_ENV] = "refill"
        cast("Any", ctx).last_fill_values = vals
        ctx.retain_jacobian(b"refill", 1e-9, "root")
        assert b"refill" not in ctx.jac_store, "the refill spelling retained a Jacobian"
    finally:
        if prev is None:
            os.environ.pop(solve_mod.JACOBIAN_RETENTION_ENV, None)
        else:
            os.environ[solve_mod.JACOBIAN_RETENTION_ENV] = prev


def test_the_jacobian_store_BOUND_is_a_REGISTERED_setting_whose_DEFAULT_is_the_constant(
    monkeypatch: "pytest.MonkeyPatch",
) -> None:
    """`hold_across_sweeps`' bound is a registered setting.

    `hold_across_sweeps`' bound is a registered setting
    (`core/config.FO_SETTINGS["fo_jacobian_store_mb"]`). Four clauses: the registered default is the
    constant `JAC_STORE_MB` and an unset override resolves to it (the store bitwise the store it
    was); the override reaches the resolver; a non-positive or unparseable value raises; and the
    store evicts by the resolved bound (8 MB entries under a 40 MB override hold five, where the
    default holds twelve).

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    import numpy as np

    from jaxmali.core.config import FO_SETTINGS
    from jaxmali.solver.fo import solve as solve_mod

    spec = FO_SETTINGS["fo_jacobian_store_mb"]
    assert spec["default"] == solve_mod.JAC_STORE_MB == 96
    assert spec["env"] == solve_mod.JAC_STORE_MB_ENV
    monkeypatch.delenv(spec["env"], raising=False)
    assert solve_mod.jacobian_store_mb() is solve_mod.JAC_STORE_MB
    monkeypatch.setenv(spec["env"], "40")
    assert solve_mod.jacobian_store_mb() == 40.0
    for bad in ("0", "-5", "lots"):
        monkeypatch.setenv(spec["env"], bad)
        with pytest.raises(ValueError, match=spec["env"]):
            solve_mod.jacobian_store_mb()
    monkeypatch.setenv(spec["env"], "40")
    monkeypatch.setenv(solve_mod.JACOBIAN_RETENTION_ENV, "hold_across_sweeps")
    ctx = solve_mod.FOSolveContext.__new__(solve_mod.FOSolveContext)
    ctx.jac_store = {}
    vals = np.ones(8 * 1_000_000 // 8, dtype=np.float64)
    for i in range(20):
        cast("Any", ctx).last_fill_values = vals
        ctx.retain_jacobian(b"k%03d" % i, 1e-9, "root")
    assert len(ctx.jac_store) == 5 and b"k019" in ctx.jac_store, list(ctx.jac_store)
    monkeypatch.delenv(spec["env"])
    ctx.jac_store = {}
    for i in range(20):
        cast("Any", ctx).last_fill_values = vals
        ctx.retain_jacobian(b"k%03d" % i, 1e-9, "root")
    assert len(ctx.jac_store) == 12, len(ctx.jac_store)


def test_the_linearization_store_BOUND_is_a_REGISTERED_setting_and_the_store_EVICTS_by_a_COUNT(
    monkeypatch: "pytest.MonkeyPatch",
) -> None:
    """The per-state linearization store's bound.

    The per-state linearization store's bound (`FO_SETTINGS["fo_linearization_store_mb"]`,
    `solve.linearization_store_mb`) and its eviction. Four clauses: the registered default is the
    module constant and an unset override resolves to it; the override reaches the resolver; a
    non-positive or unparseable value raises; and the store evicts oldest-first by a count — the one
    rank 0 fixes and the workers adopt (`take_lin_max`) — never by a per-rank byte reading, so every
    rank drops the same key at the same command.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.core.config import FO_SETTINGS
    from jaxmali.solver.fo import solve as solve_mod

    spec = FO_SETTINGS["fo_linearization_store_mb"]
    assert spec["default"] == solve_mod.LIN_STORE_MB == 4096
    assert spec["env"] == solve_mod.LIN_STORE_MB_ENV
    monkeypatch.delenv(spec["env"], raising=False)
    assert solve_mod.linearization_store_mb() is solve_mod.LIN_STORE_MB
    monkeypatch.setenv(spec["env"], "512")
    assert solve_mod.linearization_store_mb() == 512.0
    for bad in ("0", "-5", "lots"):
        monkeypatch.setenv(spec["env"], bad)
        with pytest.raises(ValueError, match=spec["env"]):
            solve_mod.linearization_store_mb()

    class _Held:
        def __init__(self) -> None:
            self.destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    ctx = solve_mod.FOSolveContext.__new__(solve_mod.FOSolveContext)
    ctx.lin_held, ctx.lin_served, ctx.lin_store_evictions = {}, None, 0
    ctx.lin_max_states = None
    held = {}
    for i in range(6):
        held[(b"k%d" % i, "root")] = ctx.lin_held[(b"k%d" % i, "root")] = _Held()
        ctx.evict_linearizations()  # no count yet: nothing leaves
    assert len(ctx.lin_held) == 6 and ctx.lin_store_evictions == 0
    ctx.take_lin_max({"lin_max": 3})
    ctx.lin_served = (b"k0", "root")
    ctx.evict_linearizations()
    assert [k[0] for k in ctx.lin_held] == [b"k3", b"k4", b"k5"], list(ctx.lin_held)
    assert ctx.lin_store_evictions == 3
    assert all(held[(b"k%d" % i, "root")].destroyed for i in range(3))
    assert ctx.lin_served is None, "an evicted entry stayed the served one"
    ctx.take_lin_max({})  # a command without the key leaves the count as it was
    assert ctx.lin_max_states == 3


def test_the_u_star_store_is_bounded_in_BYTES_DIRECTED_and_SCOPED() -> None:
    """The velocity-root store is bounded in bytes, directed and scoped.

    The store of forward roots holds full nodal velocity fields on rank 0, so it is a BYTE
    budget, oldest out, exercised on the backend's own insert over a bare instance (no solver). Four
    clauses: past the budget the bytes stay under it, the newest survive and the oldest are gone; a
    linearization with no forward origin (a derivative's own re-linearization) retains nothing; the
    `resolve` spelling retains nothing; and a moved scope (the static template swapped — what
    `_pin_mali_modes` does to a gate's backend) empties the store at the next lookup rather than
    serving a root solved under the old one.
    """
    import os

    import numpy as np

    from jaxmali.solver.fo import head as head_mod
    from jaxmali.solver.fo import solve as solve_mod

    be = head_mod.FOBackend.__new__(head_mod.FOBackend)
    be.u_store, be.u_store_scope = {}, None
    be.static, be.norm_f_scaled_tol, be.petsc_options = cast("Any", object()), 1e-9, None
    mb = 8
    u = np.ones(mb * 1_000_000 // 8, dtype=np.float64)  # 8 MB
    prev = os.environ.get(solve_mod.SOLUTION_RETENTION_ENV)
    try:
        os.environ[solve_mod.SOLUTION_RETENTION_ENV] = "hold_across_calls"  # default: resolve
        n = int(head_mod.U_STORE_MB // mb) + 5
        for i in range(n):
            be.retain_solution(b"k%03d" % i, {"u": u, "origin": b"seed", "solved": (1, 1, 0.0)})
        assert be.u_store_bytes() <= head_mod.U_STORE_MB * 1e6
        keys = list(be.u_store)
        assert keys[-1] == (b"k%03d" % (n - 1), b"seed") and (b"k000", b"seed") not in be.u_store
        assert len(keys) == int(head_mod.U_STORE_MB // mb), len(keys)
        assert be.held_solution(b"k%03d" % (n - 1), b"seed") is not None
        assert be.held_solution(b"k%03d" % (n - 1), b"other") is None, "the origin is not keyed"
        before = dict(be.u_store)
        be.retain_solution(b"no-origin", {"u": u, "origin": None})
        assert be.u_store == before, "a root with no forward origin was retained"
        os.environ[solve_mod.SOLUTION_RETENTION_ENV] = "resolve"
        be.retain_solution(b"resolve", {"u": u, "origin": b"seed"})
        assert (b"resolve", b"seed") not in be.u_store, "the resolve spelling retained a root"
        # a moved scope: the next lookup clears and misses
        be.static = cast("Any", object())
        assert be.held_solution(b"k%03d" % (n - 1), b"seed") is None
        assert be.u_store == {} and be.u_store_bytes() == 0
    finally:
        if prev is None:
            os.environ.pop(solve_mod.SOLUTION_RETENTION_ENV, None)
        else:
            os.environ[solve_mod.SOLUTION_RETENTION_ENV] = prev


def test_the_reverse_over_reverse_BUDGET_refuses_above_it_and_LEAVES_THIS_RIG_ALONE() -> None:
    """`jax.grad(<jax.grad(J), v>)` over a trajectory is sound.

    The row above holds it to the pure-JAX oracle at 1e-9 through a 3-step checkpointed scan — and
    it is not bounded: on a production-length scan the outer grad's trace/compile does not finish.
    So the guard is a budget on the trip count, and this row pins both halves, because a guard
    refusing any scan in the traced program would turn the row above red.

    The negative control is the rig itself: `_N_STEPS` must sit under the budget, or the gate that
    proves the composition works would be refusing instead.
    """
    from jaxmali.model import MAX_REVERSE_OVER_REVERSE_STEPS, check_reverse_over_reverse

    assert _N_STEPS < MAX_REVERSE_OVER_REVERSE_STEPS, (
        "the toy rig's scan is at or over the budget, so the row that proves "
        "reverse-over-reverse composes would itself be refused"
    )
    check_reverse_over_reverse(_N_STEPS)  # the rig: allowed, and it returns
    check_reverse_over_reverse(MAX_REVERSE_OVER_REVERSE_STEPS)  # the boundary: allowed
    check_reverse_over_reverse(0)  # a snapshot objective: no scan, always allowed
    with pytest.raises(SolverRefusal) as ei:
        check_reverse_over_reverse(MAX_REVERSE_OVER_REVERSE_STEPS + 1)
    msg = str(ei.value)
    # the refusal carries the receipt and the path that finishes — a refusal that
    # says only "no" is the information-free event it replaces
    assert "3613" in msg and "384.2" in msg and "jax.jvp(jax.grad" in msg, msg
    with pytest.raises(SolverRefusal):
        check_reverse_over_reverse(130)  # the production trajectory that hung


def test_a_HELD_linearization_makes_ONE_solve_per_control_and_its_products_are_the_nodes_own(
    mesh: "Mesh", rig: dict
) -> None:
    """The host-call census of a held Gauss–Newton linearization.

    The registered gate of `held` as Gauss–Newton's default, and what the node's rules do under
    `jax.linearize`. A Gauss–Newton product written as `jvp` + `vjp` of the forward binds the SOLVE
    primitive once per product — a store hit or a 0-Newton walk on a real backend, never a Newton
    step, which is why the driver's `(0 newton)` heartbeat could not see it. `jax.linearize` of the
    same forward stages the node's tangent primitive with the converged seed as a residual, and
    `jax.linear_transpose` of that binds the adjoint primitive — the node's own rules, nothing new.

    **Why it is bitwise, and why that does not transfer to Newton.** This product never traces
    `jax.grad` of a cost: held stages `tangent_p` and binds its registered transpose `adjoint_p` —
    the same two primitives `jvp` / `vjp` bound, nothing split, nothing re-grouped — and the census
    below shows it (`hvp` 0, `adjoint_jvp` 0 under both spellings). A held `jvp(grad(.))` is a
    different object — partial evaluation cuts the fused backward primitive and the cotangent
    arithmetic compiles in a split program: `test_fo_thermal_forward_mode.py`'s held row reads that
    gradient at round-off, not bitwise, which is why held is Gauss–Newton's default and not
    Newton-CG's. Three clauses:

    1. On this rig the held product is the per-product one bitwise, with the push-forward handed
       across a `jax.jit` boundary (the driver's shape);
    2. **The census** — per product: one tangent and one adjoint host call under both spellings; per
       control: one solve held, against one per product otherwise. No `hvp` and no fused
       `adjoint_jvp` call in either (the Gauss–Newton pair is first order);
    3. the product executable compiles once across controls.

    Args:
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    be = rig["be"]
    eng = DiagnosticSolver(be, DENSE_CAPABILITIES, identity_convention, node_kind="primitive")
    _assert_held_products(be, eng, mesh, rig)


def _assert_held_products(
    be: "DenseIFTBackend",
    eng: "DiagnosticSolver",
    mesh: "Mesh",
    rig: "dict[Any, Any]",
) -> "None":
    """Assert a held linearization's products are the node's, from one executable.

    Args:
        be: The rig's backend.
        eng: The diagnostic solver on the primitive node.
        mesh: The synthetic mesh.
        rig: The dense backend and its problem.
    """
    n_c, n_e = int(mesh.n_cells), int(mesh.n_edges)
    rng = np.random.default_rng(4)
    h = rig["theta0"][0]
    d = jnp.asarray(0.5 + rng.random(n_e))
    seed0 = jnp.zeros(n_e)

    def forward(z: "jax.Array", seed: "jax.Array") -> "jax.Array":
        st = ModelState(H=h, u_edge=jnp.zeros(n_e), solver_seed=(seed,))
        params = {"muFriction": 10.0 ** z[0], "stiffnessFactor": 10.0 ** z[1]}
        return eng.solve(mesh, st, params)[0]

    @jax.jit
    def per_product(z: "jax.Array", v: "jax.Array", seed: "jax.Array") -> "jax.Array":
        _, du = jax.jvp(lambda zz: forward(zz, seed), (z,), (v,))
        _, pull = jax.vjp(lambda zz: forward(zz, seed), z)
        return pull(d * du)[0]

    @jax.jit
    def linearize(z: "jax.Array", seed: "jax.Array") -> "Callable[[jax.Array], jax.Array]":
        return jax.linearize(lambda zz: forward(zz, seed), z)[1]

    @jax.jit
    def product(push: "Callable", z: "jax.Array", v: "jax.Array") -> "jax.Array":
        return jax.linear_transpose(push, z)(d * push(v))[0]

    n_products = 4
    for _ in range(3):
        z = jnp.asarray(0.05 * rng.standard_normal((2, n_c)))
        vs = [jnp.asarray(rng.standard_normal((2, n_c))) for _ in range(n_products)]
        be.reset()
        ref = [np.asarray(per_product(z, v, seed0)) for v in vs]
        calls_pp = dict(be.calls)
        be.reset()
        push = linearize(z, seed0)
        held = [np.asarray(product(push, z, v)) for v in vs]
        calls_held = dict(be.calls)
        assert all(np.array_equal(a, b) for a, b in zip(ref, held)), "the held product moved"
        first_order = {"tangent": n_products, "adjoint": n_products, "hvp": 0, "adjoint_jvp": 0}
        assert calls_pp == {"solve": n_products, **first_order}, calls_pp
        assert calls_held == {"solve": 1, **first_order}, calls_held
    assert cast("Any", product)._cache_size() == 1, (
        f"{cast('Any', product)._cache_size()} product executables"
    )
