"""The general diagnostic (momentum) solve node, model-independent.

Any external velocity solver enters the JAX graph through this one engine: ``jax.pure_callback``
inside a ``custom_vjp`` (or the primitive triple below), node caching keyed on the call signature
(re-tracing must reuse the same callable or jit recompiles), and the backward pass wired through
``backend.adjoint`` at the ``(H, mu)`` linearization point. Model-specificity enters only as
configuration:

- the backend (:class:`jaxmali.solver.backend.SolverBackend`-shaped): one warm solver context,
  ``solve(fields)``, ``adjoint(seed, wrt, fields)``, ``close()``;
- the capability table (:class:`SolverCapabilities`): the checked vocabulary; the ``wrt`` names this
  engine hands the backend are validated against ``capabilities.differentiable`` (a declared ceiling
  raises the typed :class:`SolverRefusal`; an undeclared name is a declaration bug and fails at
  trace time);
- the output convention (:class:`OutputConvention`): the pure pair taking the solver's native output
  to the protocol's edge field and the edge cotangent back to the native adjoint seed (identity for
  a solver already on the protocol's layout, the toy; the file-edge subset / sigma average /
  SECONDS_PER_YEAR pair for MALI's layout), supplied per solve by a
  ``convention_for(backend, mesh, params)`` hook so per-call data (layer fractions) stay out of the
  engine.

The node contracts: convergence is verified inside the backend (a non-converged ``u*`` violates the
IFT premise and raises), the node is pure and deterministic in its inputs (so callback
caching/elision semantics hold), and no forward->backward state travels outside JAX's own residuals;
anything the pullback needs beyond ``(h, mu)`` is a static property of the backend context or the
convention.
"""

import functools
import operator
from typing import TYPE_CHECKING, Any, Callable, NamedTuple

import jax
import jax.extend.core as jex_core
import jax.numpy as jnp
import numpy as np
from jax._src import core as _jcore
from jax._src.interpreters import partial_eval as _pe
from jax.interpreters import ad, mlir

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.solver.capabilities import SolverCapabilities, SolverRefusal

if TYPE_CHECKING:
    from collections.abc import Sequence

    #: a partial-evaluation rule's split: the known and the staged equations, which outputs are
    #: unknown and which instantiated, and the residuals
    _EqnSplit = tuple[
        _jcore.JaxprEqn | None,
        _jcore.JaxprEqn | None,
        Sequence[bool],
        Sequence[bool],
        list[_jcore.Var],
    ]

    from jaxmali.solver.fo.head import FOBackend

# The protocol-level field vocabulary: the names the engine marshals across the seam, validated
# against each solver's capability declaration (one home, never bare strings at call sites).
#
# ``wrt`` is driven by ``capabilities.differentiable`` intersected with the traced params. A traced
# param is a ``_TRACED_PARAMS`` name supplied in ``params`` (mu's convention, extended): each
# becomes a traced node input and joins the adjoint's ``wrt``; a name the capability table neither
# declares nor refuses fails loudly at trace time.
_H = "thickness"
_MU = "muFriction"
# Optional traced params beyond mu, in the engine's marshaling order.
# Extending the vocabulary = appending here + the backend declaring it.
_TRACED_PARAMS = ("stiffnessFactor",)

# ---- forward mode through the seam ---------------------------------------
# The engine builds one of two node kinds per signature, chosen at construction:
#
# - "custom_vjp", the default: `jax.custom_vjp` over `pure_callback`, reverse mode only (`jax.jvp`
#   raises "can't apply forward-mode autodiff (jvp) to a custom_vjp function");
# - "primitive": a primitive triple (`_build_primitive_node`): the solve, the IFT tangent (linear in
#   the direction, transposed by the adjoint) and the adjoint (linear in its cotangent, its jvp the
#   backend's HVP), so `jax.jvp`, `jax.grad`, `jax.jvp(jax.grad(.))` and
#   `jax.grad(<jax.grad(.), v>)` all compose through the scan.
#
# The default is owned here: the model, the factory and the FO head take it by this name.
DEFAULT_NODE_KIND = "custom_vjp"
PRIMITIVE_NODE_KIND = "primitive"
NODE_KINDS = (DEFAULT_NODE_KIND, PRIMITIVE_NODE_KIND)


def is_primitive_node(node_kind: str) -> bool:
    """The one place a node kind is compared: does this kind want the primitive triple?

    An unknown kind raises rather than falling through to the default branch: a comparison that is
    merely false is a working program that silently builds the other node.

    Args:
        node_kind: The node's kind.

    Returns:
        Whether the kind wants the primitive triple.

    Raises:
        ValueError: If ``node_kind`` is not a node kind.
    """
    if node_kind not in NODE_KINDS:
        raise ValueError(f"node_kind must be one of {NODE_KINDS}, got {node_kind!r}")
    return node_kind == PRIMITIVE_NODE_KIND


def select_node_builder(
    node_kind: str, *, default: "Callable[..., Callable]", primitive: "Callable[..., Callable]"
) -> "Callable[..., Callable]":
    """The one place a node kind becomes a builder, ``default`` or ``primitive``.

    Two sites build a node from this switch (`DiagnosticSolver._build_node` and `FOSolver`'s thermal
    node). Where the default branch is inline rather than a callable, the same decision is taken by
    :func:`is_primitive_node`, which this delegates to: one definition, two shapes of caller.

    Args:
        node_kind: The node's kind.
        default: The default node's builder.
        primitive: The primitive triple's builder.

    Returns:
        The builder the kind selects.
    """
    return primitive if is_primitive_node(node_kind) else default


#: The solve primitive's name, matched by `model.save_solver_callbacks`: the
#: per-slot checkpoint must save this node's outputs exactly as it saves the
#: default's `custom_vjp_call` — recomputing either is a velocity solve. Measured
#: on the two-step toy: 4 solves against 2 for one `grad` when the policy lacks it.
VELOCITY_SOLVE_PRIMITIVE = "jaxmali_velocity_solve"


class OutputConvention(NamedTuple):
    """The solver-native <-> protocol output map, packaged per solve."""

    forward: Callable[[np.ndarray], "np.ndarray | jax.Array"]
    """Native solver output -> ``(n_edges,)`` edge field in declared units."""
    transpose: Callable[[np.ndarray], "np.ndarray | jax.Array"]
    """``(n_edges,)`` edge cotangent -> the native adjoint seed."""
    key: tuple
    """Hashable identity; participates in the node cache key."""


def identity_convention(backend: "FOBackend", mesh: Mesh, params: dict) -> OutputConvention:
    """For a solver whose native output already is the protocol's edge field.

    Args:
        backend: The backend.
        mesh: The MPAS mesh.
        params: The solver's parameters.

    Returns:
        The identity convention.
    """
    return OutputConvention(lambda u: u, lambda cot: cot, key=("identity",))


class DiagnosticSolver:
    """A :class:`~jaxmali.solver.base.VelocitySolver` over any warm backend."""

    def __init__(
        self,
        backend: "FOBackend",
        capabilities: SolverCapabilities,
        convention_for: Callable[..., OutputConvention] = identity_convention,
        *,
        node_kind: str = DEFAULT_NODE_KIND,
        backward_fused: bool = True,
    ) -> None:
        """Bind the engine to ``backend`` under its declared capabilities.

        Args:
            backend: The warm backend.
            capabilities: The backend's declared capabilities.
            convention_for: The output convention's builder, ``(backend, mesh, params)``.
            node_kind: The node's kind: the default ``custom_vjp`` node or the primitive triple.
            backward_fused: Whether the primitive node's backward step is one fused host call.
        """
        is_primitive_node(node_kind)  # validates; the value set has one owner
        self.backend = backend
        self.capabilities = capabilities
        self._convention_for = convention_for
        self._node_kind = node_kind
        #: the primitive node's backward-step shape: one fused host call (the default) or the
        #: replaced three-primitive rule, `primitive_family`'s `fused`; the FO head reads its own
        #: from `solve.backward_fusion()`
        self._backward_fused = bool(backward_fused)
        # One custom_vjp callable per node signature, built once (see
        # _build_node): re-tracing solve() must reuse the same callable or
        # jit recompiles.
        self.nodes: dict = {}

    def solve(self, mesh: Mesh, state: ModelState, params: dict) -> jax.Array:
        """Converged edge-normal transport velocity from the external solve.

        jit/scan-safe: the external solve runs on the host through ``jax.pure_callback``
        (legitimate: the node is pure and deterministic in its inputs, so callback caching/elision
        semantics hold) inside a ``custom_vjp``. ``mesh`` and ``params`` are trace-time constants;
        ``state.H`` flows through the graph, and so does ``params["muFriction"]`` (basal friction
        coefficient, cell order) when supplied: the differentiable inputs of the backward pass.

        Backward: the cotangent is pushed through the output convention's transpose and handed to
        :meth:`backend.adjoint` at this call's ``(h, mu)`` linearization point.
        ``params["h_cotangent_zero_ok"] = True`` opts a fixed-geometry study out of the H gradient
        (its cotangent returns as exact zeros, explicitly).

        Args:
            mesh: The MPAS mesh.
            state: The state.
            params: The solver's parameters, ``muFriction`` and its extras traced.

        Returns:
            The edge-normal velocity, with the seed's output under a threaded seed.

        Raises:
            ValueError: If a traced extra parameter is supplied without a traced ``muFriction``.
        """
        conv = self._convention_for(self.backend, mesh, params)
        mu = params.get(_MU)
        h_fixed = bool(params.get("h_cotangent_zero_ok"))
        seed = getattr(state, "solver_seed", None)
        extras = tuple(
            (name, params[name]) for name in _TRACED_PARAMS if params.get(name) is not None
        )
        if extras and mu is None:
            raise ValueError(
                "traced params beyond muFriction require muFriction traced too "
                f"(supplied: {[n for n, _ in extras]}) — the forward-only node "
                "variant carries no backward and no extra-param marshaling"
            )
        key = (
            conv.key,
            mesh.n_edges,
            jnp.shape(state.H),
            np.dtype(state.H.dtype).name,
            None if mu is None else jnp.shape(mu),
            tuple((name, jnp.shape(v)) for name, v in extras),
            h_fixed,
            None if seed is None else tuple(jnp.shape(s) for s in seed),
        )
        node = self.nodes.get(key)
        if node is None:
            dtype = state.H.dtype
            node = self.nodes[key] = self._build_node(
                mesh,
                conv,
                jax.ShapeDtypeStruct(jnp.shape(state.H), dtype),
                None if mu is None else jnp.shape(mu),
                h_fixed,
                None
                if seed is None
                else tuple(jax.ShapeDtypeStruct(jnp.shape(s), dtype) for s in seed),
                tuple((name, jax.ShapeDtypeStruct(jnp.shape(v), dtype)) for name, v in extras),
            )
        extra_vals = tuple(v for _, v in extras)
        if seed is None:
            return node(state.H) if mu is None else node(state.H, mu, *extra_vals)
        if mu is None:
            return node(state.H, *seed)
        return node(state.H, mu, *extra_vals, *seed)

    def _adjoint_wrt(self, h_fixed: bool, extra_names: tuple = ()) -> tuple:
        """The ``wrt`` tuple handed to ``backend.adjoint``.

        The traced set (mu + the supplied extras + thickness unless opted out), each name validated
        against the capability declaration: a declared ceiling raises the typed refusal; an
        undeclared name fails loudly at trace time.

        Args:
            h_fixed: Whether thickness is held out of the derivative (``h_cotangent_zero_ok``).
            extra_names: The supplied traced extras' names.

        Returns:
            The names.

        Raises:
            KeyError: If a name is not in the declared differentiable set.
            SolverRefusal: If a name's ceiling is declared.
        """
        names = (_MU, *extra_names) if h_fixed else (_MU, *extra_names, _H)
        for name in names:
            if name in self.capabilities.differentiable:
                continue
            refusal = self.capabilities.refused.get(name)
            if refusal is not None:
                raise SolverRefusal(name, refusal)
            raise KeyError(
                f"{name} is not in this solver's declared differentiable set "
                f"{sorted(self.capabilities.differentiable)} — declare the "
                "parameter or its refusal in the capability table"
            )
        return names

    def _build_node(
        self,
        mesh: Mesh,
        conv: OutputConvention,
        h_spec: "jax.ShapeDtypeStruct",
        mu_shape: tuple[int, ...] | None,
        h_fixed: bool,
        seed_specs: tuple | None = None,
        extra_specs: tuple = (),
    ) -> "Callable":
        """The custom_vjp node for one signature, cached by :meth:`solve`.

        Repeated traces reuse the same callable (no recompilation), and no forward->backward state
        travels outside JAX's own residuals; what the pullback scatters into is static
        backend/convention data.

        Seeded variant (``seed_specs`` set): the warm seed is an explicit traced input and the
        converged native iterate an explicit output, ``node(h, mu, *seed) -> (u_edge, *seed_out)``.
        The node is then a pure function of its inputs (warm start included), and the backward
        re-enters the adjoint's forward stage at this call's own converged ``u*`` (``seed_out``
        rides the residuals), not at a later step's resident seed. The seed input's VJP is exactly
        zero: du*/dseed = 0 at convergence is the IFT statement, not an approximation.

        The ``seed_out`` cotangent is carried when the backend declares it. Dropping it is exact for
        a forward trajectory, whose only consumer of the channel is the next step's zero-VJP seed
        input, and wrong for an inversion that reads the channel (a per-component surface ``(u, v)``
        misfit at cells). ``capabilities.seed_output_cotangent`` selects; on the carrying path the
        cotangent is added to ``(P A')^T seed`` before the transpose solve and costs no extra solve
        (the adjoint is linear in its cotangent).

        Args:
            mesh: The MPAS mesh.
            conv: The output convention.
            h_spec: The thickness's shape and dtype.
            mu_shape: The friction's shape, or None without a traced friction.
            h_fixed: Whether thickness is held out of the derivative (``h_cotangent_zero_ok``).
            seed_specs: The warm seed's shapes and dtypes, or None without a seed.
            extra_specs: The traced extra parameters' names and specs.

        Returns:
            The node.
        """
        # the one branch, through the one comparison: everything below is the default node.
        if is_primitive_node(self._node_kind):
            return self._build_primitive_node(
                mesh, conv, h_spec, mu_shape, h_fixed, seed_specs, extra_specs
            )
        result_spec = jax.ShapeDtypeStruct((mesh.n_edges,), h_spec.dtype)
        extra_names = tuple(name for name, _ in extra_specs)
        host_solve = _host_solve(self.backend, conv, result_spec, mu_shape, extra_names, seed_specs)
        out_specs = result_spec if seed_specs is None else (result_spec, *seed_specs)
        if mu_shape is None:
            return _frictionless_node(host_solve, out_specs)
        wrt = self._adjoint_wrt(h_fixed, extra_names)
        mu_spec = jax.ShapeDtypeStruct(mu_shape, result_spec.dtype)
        # the second output's cotangent, routed or dropped: the backend's own declaration decides,
        # never a sniff of its signature.
        carries_seed_cot = bool(
            seed_specs is not None and getattr(self.capabilities, "seed_output_cotangent", False)
        )
        host_pullback = _host_pullback(
            self.backend,
            conv,
            wrt,
            (h_spec, result_spec),
            extra_specs,
            0 if seed_specs is None else len(seed_specs),
            carries_seed_cot,
        )
        if seed_specs is None and not extra_specs:
            return _pair_node(host_solve, host_pullback, out_specs, (h_spec, mu_spec))
        return _seeded_node(
            host_solve,
            host_pullback,
            out_specs,
            (h_spec, mu_spec, *(spec for _, spec in extra_specs)),
            len(extra_specs),
            seed_specs,
            carries_seed_cot,
        )

    # ------------------------------------------------------------------
    # Forward mode through the seam: the primitive triple
    # ------------------------------------------------------------------
    def _forward_modes(self) -> tuple:
        """The backend's declared derivative modes, which must include forward mode.

        Returns:
            The modes.

        Raises:
            KeyError: If the solver declares neither the forward mode nor its refusal.
            SolverRefusal: If the forward mode's refusal is declared.
        """
        modes = tuple(getattr(self.capabilities, "derivative_modes", ("reverse",)))
        if "forward" not in modes:
            refusal = self.capabilities.refused.get("forward_mode")
            if refusal is not None:
                raise SolverRefusal("forward_mode", refusal)
            raise KeyError(
                "this solver declares no 'forward' derivative mode and no "
                "'forward_mode' refusal — declare one or the other in the capability "
                "table before asking for node_kind='primitive'"
            )
        return modes

    def _build_primitive_node(
        self,
        mesh: Mesh,
        conv: OutputConvention,
        h_spec: "jax.ShapeDtypeStruct",
        mu_shape: tuple[int, ...] | None,
        h_fixed: bool,
        seed_specs: tuple | None = None,
        extra_specs: tuple = (),
    ) -> "Callable":
        """The node as a primitive triple, with the default ``custom_vjp`` node's signature.

        The node as a primitive triple, ``node(h, mu, *extras, *seed) -> (u_edge, *seed_out)`` with
        the same signature, marshalling, cache discipline and host calls as the default
        ``custom_vjp`` node, and every derivative mode the backend declares reachable by JAX's own
        rules:

        * ``solve_p``: impl ``backend.solve`` (the callback the default node makes); jvp: primal by
          ``solve_p``, tangent by ``tangent_p``.
        * ``tangent_p``: impl ``backend.tangent`` at the node's own linearization point
          (``seed_out`` handed back as the ``guess``, so an established state costs 0 Newton);
          linear in the direction; its transpose is ``adjoint_p``: the IFT tangent
          ``dθ ↦ -J⁻¹(∂F/∂θ)dθ`` transposes to ``ū ↦ -(∂F/∂θ)ᵀJ⁻ᵀū``, the adjoint the backend
          already has.
        * ``adjoint_p``: impl ``backend.adjoint`` (the default node's pullback: the output
          convention's transpose, ``wrt`` from the capability table, the carried seed cotangent);
          linear in its cotangent; its jvp along the parameters is ``hvp_p`` and along the cotangent
          is itself (linearity: one more transpose solve, the Gauss–Newton half of a nonlinear
          misfit's Hessian that the standalone ``hvp`` never computes because it holds the seed
          fixed); its transpose is ``tangent_p``.
        * ``hvp_p``: impl ``backend.hvp``; linear in the direction; its transpose is itself (the
          Hessian of ``<seed, u*(θ)>`` is symmetric).

        A primitive rather than a ``custom_jvp`` sibling: a primitive carries ``jvp`` and
        ``transpose`` rules independently, which is how every built-in primitive serves both modes
        from one definition. A ``custom_jvp`` whose tangent is a callback carries ``jax.jvp`` and
        raises under ``jax.grad`` ("Pure callbacks do not support transpose"), so it could never
        compose ``jvp(grad(.))``.

        What does not change: ``jax.grad`` through this node makes the same host calls as the
        default node (``solve`` per step forward, ``adjoint`` per step backward) with the same
        arguments; the memo the backend keys on θ is hit or missed on the same schedule. ``jax.jvp``
        adds ``tangent`` per step and nothing else; ``jax.jvp(jax.grad(.))`` replaces the backward's
        ``adjoint`` per step with one ``adjoint_jvp``: the adjoint and its directional derivative
        along the parameters and the cotangent's own tangent, from one linearization. The seed
        inputs' tangents are ignored and their cotangents are exact zeros (``du*/dseed = 0`` at
        convergence), and ``h_cotangent_zero_ok`` makes thickness a non-differentiable input in both
        modes rather than a differentiable input with a dropped cotangent; the two readings differ
        at second order.

        The remat policy (``model.save_solver_callbacks``) matches :data:`VELOCITY_SOLVE_PRIMITIVE`
        so the per-slot checkpoint saves the solve's outputs on this node kind as it saves the
        ``custom_vjp_call``.

        Args:
            mesh: The MPAS mesh.
            conv: The output convention.
            h_spec: The thickness's shape and dtype.
            mu_shape: The friction's shape, or None without a traced friction.
            h_fixed: Whether thickness is held out of the derivative (``h_cotangent_zero_ok``).
            seed_specs: The warm seed's shapes and dtypes, or None without a seed.
            extra_specs: The traced extra parameters' names and specs.

        Returns:
            The node.

        Raises:
            KeyError: If the solver declares neither the forward mode nor its refusal.
            SolverRefusal: If the forward mode's refusal is declared.
        """
        if mu_shape is None:
            raise NotImplementedError(
                "the forward-mode node differentiates basal friction: supply "
                "params['muFriction'] as the traced input (the mu-less node is "
                "forward-only on both kinds)"
            )
        modes = self._forward_modes()
        dtype = h_spec.dtype
        result_spec = jax.ShapeDtypeStruct((mesh.n_edges,), dtype)
        extra_names = tuple(name for name, _ in extra_specs)
        seed_specs = () if seed_specs is None else tuple(seed_specs)
        n_seed = len(seed_specs)
        if n_seed > 1:
            raise NotImplementedError(
                f"the seed tuple has {n_seed} leaves; the forward-mode node carries ONE "
                "(the backend's `last_tangent_seed` names one channel)"
            )
        wrt = self._adjoint_wrt(h_fixed, extra_names)
        carries_seed_cot = bool(
            n_seed and getattr(self.capabilities, "seed_output_cotangent", False)
        )
        theta_names = (_H, _MU, *extra_names)
        theta_specs = (
            h_spec,
            jax.ShapeDtypeStruct(mu_shape, dtype),
            *(spec for _, spec in extra_specs),
        )
        n_theta = len(theta_names)
        out_specs = (result_spec, *seed_specs)
        ct_specs = (result_spec, *(seed_specs if carries_seed_cot else ()))
        host = _PrimitiveHost(
            self.backend,
            conv,
            (theta_names, theta_specs),
            seed_specs,
            wrt,
            carries_seed_cot,
            len(ct_specs),
        )
        prims = primitive_family(
            "jaxmali_velocity",
            (host.solve, host.tangent, host.adjoint, host.hvp, host.adjoint_jvp),
            out_specs=out_specs,
            theta_specs=theta_specs,
            seed_specs=seed_specs,
            n_seed=n_seed,
            carries_seed_cot=carries_seed_cot,
            # h_cotangent_zero_ok: thickness is not a differentiable input, in either mode.
            movable=tuple(range(1, n_theta)) if h_fixed else tuple(range(n_theta)),
            modes=modes,
            capabilities=self.capabilities,
            fused=self._backward_fused,
        )
        return _PrimitiveVelocityNode(prims, n_seed)


def primitive_family(
    prefix: str,
    hosts: tuple,
    *,
    out_specs: tuple,
    theta_specs: tuple,
    seed_specs: tuple,
    n_seed: int,
    carries_seed_cot: bool,
    movable: tuple,
    modes: tuple,
    capabilities: "SolverCapabilities",
    fused: bool = True,
) -> "tuple[jax.extend.core.Primitive, ...]":
    """The closed primitive algebra of an external solve node, as one definition.

    Five ``jex_core.Primitive`` objects and the rules that close them, returned as
    ``(solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)``:

    * ``<prefix>_solve``: impl ``hosts[0]``; jvp: primal by itself, tangent by ``tangent_p``.
    * ``<prefix>_tangent``: impl ``hosts[1]``; linear in the direction; its transpose is
      ``adjoint_p`` (the IFT tangent ``dtheta -> -J^-1 (dF/dtheta) dtheta`` transposes to
      ``ubar -> -(dF/dtheta)^T J^-T ubar``).
    * ``<prefix>_adjoint``: impl ``hosts[2]``; linear in its cotangent; its jvp along the parameters
      and the cotangent is one primitive, ``adjoint_jvp_p`` (below); its transpose is ``tangent_p``.
    * ``<prefix>_hvp``: impl ``hosts[3]``; linear in the direction and, with ``with_dct``, in the
      cotangent's tangent too; its transpose is itself on the direction slots (the Hessian of
      ``<seed, u*(theta)>`` is symmetric) and ``tangent_p`` on the cotangent-tangent slots (exactly
      ``adjoint_transpose``).
    * ``<prefix>_adjoint_jvp``: impl ``hosts[4]``, outputs ``(*theta_bar, *theta_bar_dot)``: the
      adjoint and its directional derivative along ``(dtheta, dcts)`` from one host call at one
      linearization. It is not linear (it holds the primal output), so it carries no transpose rule;
      it carries a partial-evaluation rule: under reverse-over-reverse the checkpointed body is
      linearized by jvp-then-partial-eval, and a primitive with known primals and unknown tangents
      would otherwise be staged whole, primal output included. The rule splits it: the primal by
      ``adjoint_p`` now, the linear part staged as ``hvp_p`` (whose transposes close it). Two host
      calls per step there, on the path the trajectory budget refuses anyway
      (`model.check_reverse_over_reverse`).

    The backward step is one primitive. Binding ``adjoint_p`` for the primal, ``hvp_p`` for the
    direction and a second ``adjoint_p`` for the cotangent's tangent makes three host callbacks at
    one state, with the HVP calling a full adjoint as its root on a memo miss: more transpose solves
    per backward step than a Hessian-vector product needs (two), the forward's tangent re-solved in
    the HVP's stage 1, and, because XLA:CPU dispatches independent ``pure_callback``s on its thread
    pool, the primal adjoint and the HVP's root entering concurrently on one backend and both
    rebuilding the linearization. One primitive per backward step gives one linearization, one
    cotangent chain, one lambda, and the cotangent-tangent's transpose riding the second solve by
    linearity (``J^T (dlam + lam') = rhs2 + c'``), the superposition this tree uses for the seed and
    thermal cotangents.

    Under it JAX derives every higher order by differentiating first-order rules and no second-order
    registry exists, which is what makes ``jax.jvp``, ``jax.grad``, ``jax.jvp(jax.grad(.))`` and
    ``jax.grad(<jax.grad(.), v>)`` all compose through a traced ``lax.scan``. A ``jax.custom_jvp``
    sibling cannot: its callback tangent has no transpose ("Pure callbacks do not support
    transpose"), so it carries forward mode and nothing reverse.

    One function, because there are two nodes. The engine's velocity node
    (:meth:`DiagnosticSolver._build_primitive_node`) and the FO head's thermal node
    (``solver/fo/head.py``, the node a ``config_thermal_solver = 'temperature'`` case composes)
    differ only in their signature and their marshalling (four outputs against one, a transposed
    layer axis, a second theta), not in the algebra. A test row holds it to one
    ``ad.primitive_jvps`` registration site in ``src/``.

    The shape contract, which is all this needs to know about a node:

    * the primal inputs are ``(*theta, *seed)``: ``theta_specs`` differentiable, the seeds not
      (``du*/dseed = 0`` at convergence is the IFT statement);
    * the outputs are ``out_specs``, whose last ``n_seed`` entries are the seed outputs; the rest
      are the node's own channels;
    * the adjoint accepts a cotangent per non-seed channel, plus the seed channels when
      ``carries_seed_cot`` (the backend declares it), one of which a caller may hand as a symbolic
      zero, in which case no host call is made at all;
    * ``movable`` names the theta indices that may carry a direction (thickness drops out under
      ``h_cotangent_zero_ok``, which makes it non-differentiable in both modes rather than
      differentiable with a dropped cotangent; the two readings differ at second order);
    * ``hosts`` are ``(solve, tangent, adjoint, hvp, adjoint_jvp)``; the tangent, the HVP and the
      fused call take a ``moving`` keyword naming which theta the direction arrays belong to, and
      the last two a ``with_dct`` flag saying whether the cotangent's tangent follows the direction;
      a direction that moves nothing and a cotangent that does not move make no host call.

    A backend without ``"forward"`` in ``modes`` never reaches here (the caller refuses at the node
    build); one without ``"hvp"`` is refused at the first second-order trace, where the capability
    is needed.

    ``fused=False`` selects the replaced shape of the backward step (``adjoint_p`` for the primal,
    ``hvp_p`` for the direction and a second ``adjoint_p`` for the cotangent's tangent, three host
    calls at one state), kept selectable as a same-boot control; the FO head selects it through
    ``solve.backward_fusion()`` (`fo_backward_fusion` in `namelist.jaxmali`,
    `JAXMALI_FO_BACKWARD_FUSION=separate` the arm-level override). The family closes under the
    shipped default by choice: reverse-over-reverse composes through the fused rule by the two
    partial-evaluation registrations below, so the toy oracle row exercises production's rules in
    every mode; the price is those two registrations, declared in a row bound to the JAX version
    that selects this path.

    Args:
        prefix: The primitives' name prefix.
        hosts: The host calls ``(solve, tangent, adjoint, hvp, adjoint_jvp)``.
        out_specs: The outputs' specs, the seed outputs last.
        theta_specs: The differentiable inputs' specs.
        seed_specs: The seed inputs' specs.
        n_seed: The number of seed outputs.
        carries_seed_cot: Whether the adjoint takes the seed channels' cotangents.
        movable: The theta indices that may carry a direction.
        modes: The backend's declared derivative modes.
        capabilities: The backend's declared capabilities.
        fused: Whether the backward step is one fused primitive.

    Returns:
        ``(solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)``.
    """
    host_solve, host_tangent, host_adjoint, host_hvp, host_adjoint_jvp = hosts
    # ---- the primitives: impl, abstract_eval and lowering all through the
    #      callback, so the jaxpr declares the shapes exactly as the default does
    solve_p = _primitive(f"{prefix}_solve", host_solve, lambda: out_specs)
    tangent_p = _primitive(f"{prefix}_tangent", host_tangent, lambda moving: out_specs)
    adjoint_p = _primitive(f"{prefix}_adjoint", host_adjoint, lambda: theta_specs)
    hvp_p = _primitive(f"{prefix}_hvp", host_hvp, lambda moving, with_dct=False: theta_specs)
    adjoint_jvp_p = _primitive(
        f"{prefix}_adjoint_jvp",
        host_adjoint_jvp,
        lambda moving, with_dct=False: theta_specs + theta_specs,
    )
    prims = (solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)
    family = _Family(
        prims,
        (out_specs, theta_specs),
        n_seed,
        carries_seed_cot,
        movable,
        functools.partial(_needs_hvp, modes, capabilities),
        fused,
    )
    # ---- the rules ------------------------------------------------------
    ad.primitive_jvps[solve_p] = family.solve_jvp
    ad.primitive_transposes[tangent_p] = family.tangent_transpose
    ad.primitive_jvps[adjoint_p] = family.adjoint_jvp
    _pe.custom_partial_eval_rules[adjoint_jvp_p] = family.adjoint_jvp_partial_eval
    _pe.partial_eval_jaxpr_custom_rules[adjoint_jvp_p] = family.adjoint_jvp_partial_eval_jaxpr
    ad.primitive_transposes[adjoint_p] = family.adjoint_transpose
    ad.primitive_transposes[hvp_p] = family.hvp_transpose
    return prims


def _host_solve(
    backend: "FOBackend",
    conv: OutputConvention,
    result_spec: "jax.ShapeDtypeStruct",
    mu_shape: tuple[int, ...] | None,
    extra_names: tuple[str, ...],
    seed_specs: tuple | None,
) -> "Callable[..., np.ndarray | tuple]":
    """The default node's host solve: the node's arguments marshalled into the backend's solve.

    Args:
        backend: The warm backend.
        conv: The output convention.
        result_spec: The edge velocity's shape and dtype.
        mu_shape: The friction's shape, or None without a traced friction.
        extra_names: The traced extra parameters' names.
        seed_specs: The warm seed's shapes and dtypes, or None without a seed.

    Returns:
        The host call ``(h, *rest) -> u_edge`` or ``(u_edge, *seed_out)``.
    """
    n_extra = len(extra_names)

    def host_solve(h: "np.ndarray", *rest: "np.ndarray") -> "np.ndarray | tuple":
        # rest = (mu?, *extras, *seed) by the node signature binding this closure.
        fields = {_H: np.asarray(h)}
        seed_arg: tuple = ()
        if mu_shape is not None:
            fields[_MU] = np.asarray(rest[0])
            for name, val in zip(extra_names, rest[1 : 1 + n_extra]):
                fields[name] = np.asarray(val)
            seed_arg = rest[1 + n_extra :]
        else:
            seed_arg = rest
        if seed_specs is None:
            u_native = np.asarray(backend.solve(fields))
            return np.asarray(conv.forward(u_native)).astype(result_spec.dtype)
        u_native = np.asarray(backend.solve(fields, seed=tuple(np.asarray(s) for s in seed_arg)))
        u = np.asarray(conv.forward(u_native)).astype(result_spec.dtype)
        seed_out = tuple(
            np.asarray(s).astype(spec.dtype) for s, spec in zip(_kept_seed(backend), seed_specs)
        )
        return (u, *seed_out)

    return host_solve


def _host_pullback(
    backend: "FOBackend",
    conv: OutputConvention,
    wrt: tuple,
    specs: "tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]",
    extra_specs: tuple,
    n_seed: int,
    carries_seed_cot: bool,
) -> "Callable[..., tuple]":
    """The default node's host pullback: the cotangent through the backend's adjoint.

    Args:
        backend: The warm backend.
        conv: The output convention.
        wrt: The names the adjoint differentiates.
        specs: The thickness's and the edge velocity's shapes and dtypes.
        extra_specs: The traced extra parameters' names and specs.
        n_seed: The number of seed outputs.
        carries_seed_cot: Whether the seed outputs' cotangents ride the call.

    Returns:
        The host call ``(cot, h, mu, *rest) -> (h_bar, mu_bar, *extra_bars)``.
    """
    h_spec, result_spec = specs
    extra_names = tuple(name for name, _ in extra_specs)
    n_extra = len(extra_specs)

    def host_pullback(
        cot: "np.ndarray", h: "np.ndarray", mu_val: "np.ndarray", *rest: "np.ndarray"
    ) -> tuple:
        # rest = (*extras, *seed_out, [*seed_cot]), this call's linearization point: under a
        # scan backward the staged case belongs to a later step and the backend restores it
        # first, re-entering at this call's own converged iterate when threaded. When the
        # backend carries the second output's cotangent it is appended, one array per seed leaf.
        seed = conv.transpose(np.asarray(cot))
        fields = {_H: np.asarray(h), _MU: np.asarray(mu_val)}
        for name, val in zip(extra_names, rest[:n_extra]):
            fields[name] = np.asarray(val)
        tail = rest[n_extra:]
        seed_cot: tuple = ()
        if carries_seed_cot:
            seed_out, seed_cot = tail[:n_seed], tail[n_seed:]
        else:
            seed_out = tail
        if seed_out:
            guess = tuple(np.asarray(s) for s in seed_out)
            kw: dict[str, Any] = {}
            if carries_seed_cot:
                # One leaf, and the check is the declaration: the FO seed tuple is
                # `(u* on cells x interfaces x 2,)`. A second leaf would need the backend to say
                # which channel it is, so it fails here rather than being summed into the first.
                if len(seed_cot) != 1:
                    raise NotImplementedError(
                        f"seed_output_cotangent is declared but the seed tuple has "
                        f"{len(seed_cot)} leaves; `backend.adjoint` takes ONE "
                        "`seed_cotangent` and a multi-leaf seed needs the backend to "
                        "name which channel each leaf is"
                    )
                kw["seed_cotangent"] = np.asarray(seed_cot[0])
            grads = backend.adjoint(seed, wrt=wrt, fields=fields, guess=guess, **kw)
        else:
            # an unseeded call binds the backend's plain signature, which a backend without a
            # guess also takes
            grads = backend.adjoint(seed, wrt=wrt, fields=fields)
        h_bar = grads.get(_H, np.zeros(h_spec.shape))
        return (
            h_bar.astype(h_spec.dtype),
            grads[_MU].astype(result_spec.dtype),
            *(grads[name].astype(spec.dtype) for name, spec in extra_specs),
        )

    return host_pullback


def _frictionless_node(host_solve: "Callable", out_specs: object) -> "Callable":
    """The default node without a traced friction, forward only.

    Args:
        host_solve: The host solve.
        out_specs: The outputs' shapes and dtypes.

    Returns:
        The node ``(h, *seed)``.
    """

    @jax.custom_vjp
    def velocity_node(h: "jax.Array", *seed: "jax.Array") -> "jax.Array | tuple":
        return jax.pure_callback(host_solve, out_specs, h, *seed)

    def fwd(h: "jax.Array", *seed: "jax.Array") -> tuple:
        return velocity_node(h, *seed), None

    def bwd(_: None, cot: "jax.Array") -> tuple:
        raise NotImplementedError(
            "this backward differentiates basal friction: supply "
            "params['muFriction'] as the traced input."
        )

    velocity_node.defvjp(fwd, bwd)
    return velocity_node


def _pair_node(
    host_solve: "Callable", host_pullback: "Callable", out_specs: object, pullback_specs: tuple
) -> "Callable":
    """The default node on ``(h, mu)`` alone: no seed, no traced extras.

    Args:
        host_solve: The host solve.
        host_pullback: The host pullback.
        out_specs: The outputs' shapes and dtypes.
        pullback_specs: The thickness's and the friction's shapes and dtypes.

    Returns:
        The node ``(h, mu)``.
    """

    @jax.custom_vjp
    def velocity_node(h: "jax.Array", mu_in: "jax.Array | None") -> "jax.Array | tuple":
        return jax.pure_callback(host_solve, out_specs, h, mu_in)

    def fwd(h: "jax.Array", mu_in: "jax.Array | None") -> tuple:
        return velocity_node(h, mu_in), (h, mu_in)

    def bwd(res: tuple, cot: "jax.Array") -> tuple:
        h, mu_in = res
        h_bar, mu_bar = jax.pure_callback(host_pullback, pullback_specs, cot, h, mu_in)
        return h_bar, mu_bar

    velocity_node.defvjp(fwd, bwd)
    return velocity_node


def _seeded_node(
    host_solve: "Callable",
    host_pullback: "Callable",
    out_specs: object,
    pullback_specs: tuple,
    n_extra: int,
    seed_specs: tuple | None,
    carries_seed_cot: bool,
) -> "Callable":
    """The default node on ``(h, mu, *extras, *seed)``.

    Args:
        host_solve: The host solve.
        host_pullback: The host pullback.
        out_specs: The outputs' shapes and dtypes.
        pullback_specs: The differentiable inputs' shapes and dtypes.
        n_extra: The number of traced extra parameters.
        seed_specs: The warm seed's shapes and dtypes, or None without a seed.
        carries_seed_cot: Whether the seed outputs' cotangents ride the pullback.

    Returns:
        The node.
    """
    n_seed = 0 if seed_specs is None else len(seed_specs)

    @jax.custom_vjp
    def velocity_node(
        h: "jax.Array", mu_in: "jax.Array | None", *rest: "jax.Array"
    ) -> "jax.Array | tuple":
        return jax.pure_callback(host_solve, out_specs, h, mu_in, *rest)

    def fwd(h: "jax.Array", mu_in: "jax.Array | None", *rest: "jax.Array") -> tuple:
        out = velocity_node(h, mu_in, *rest)
        # Residuals carry the traced params and, when seeded, the node's
        # own converged iterate (the outputs beyond u_edge), not the
        # incoming seed: the backward's linearization re-entry point.
        extras_in = rest[:n_extra]
        seed_out = out[1:] if n_seed else ()
        return out, (h, mu_in, *extras_in, *seed_out)

    def bwd(res: tuple, cots: "jax.Array | tuple") -> tuple:
        h, mu_in = res[0], res[1]
        rest = res[2:]
        cot_u = cots[0] if n_seed else cots
        # The second output's cotangent rides the same host call and the same transpose solve
        # (one transpose solve serves both, because the adjoint is linear in its cotangent).
        # A backend that does not declare the channel drops it.
        cot_seed = tuple(cots[1:]) if carries_seed_cot else ()
        bars = jax.pure_callback(host_pullback, pullback_specs, cot_u, h, mu_in, *rest, *cot_seed)
        # du*/dseed = 0 at convergence: the seed inputs' VJPs are exact zeros.
        seed_zeros = (
            () if seed_specs is None else tuple(jnp.zeros(s.shape, s.dtype) for s in seed_specs)
        )
        return (*bars, *seed_zeros)

    velocity_node.defvjp(fwd, bwd)
    return velocity_node


class _PrimitiveVelocityNode:
    """The primitive node's callable: the solve primitive bound on the node's signature."""

    def __init__(self, prims: tuple, n_seed: int) -> None:
        """Hold the node's family.

        Args:
            prims: The family ``(solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)``.
            n_seed: The number of seed outputs.
        """
        self.primitives = prims
        self.n_seed = n_seed

    def __call__(
        self, h: "jax.Array", mu_in: "jax.Array | None", *rest: "jax.Array"
    ) -> "jax.Array | tuple":
        """The node's outputs, by the solve primitive.

        Args:
            h: The thickness.
            mu_in: The friction.
            *rest: The traced extras, then the seed.

        Returns:
            The edge velocity, with the seed outputs when seeded.
        """
        out = self.primitives[0].bind(h, mu_in, *rest)
        return out[0] if not self.n_seed else tuple(out)


def _kept_seed(backend: "FOBackend") -> tuple:
    """The converged seed the backend's last seeded solve kept.

    Args:
        backend: The warm backend, after a seeded solve.

    Returns:
        The seed.

    Raises:
        RuntimeError: If the backend kept none.
    """
    if backend.last_seed is None:
        raise RuntimeError("the backend's seeded solve kept no converged seed")
    return backend.last_seed


def _guess(seed_out: tuple) -> tuple | None:
    return tuple(np.asarray(s) for s in seed_out) if seed_out else None


class _PrimitiveHost:
    """The primitive node's host side: the default node's marshalling, one method per call."""

    def __init__(
        self,
        backend: "FOBackend",
        conv: OutputConvention,
        theta: tuple[tuple[str, ...], tuple],
        seed_specs: tuple,
        wrt: tuple,
        carries_seed_cot: bool,
        n_ct: int,
    ) -> None:
        """Bind the host calls to the backend and the node's signature.

        Args:
            backend: The warm backend.
            conv: The output convention.
            theta: The differentiable inputs' names and specs.
            seed_specs: The seed inputs' specs.
            wrt: The names the adjoint differentiates.
            carries_seed_cot: Whether the seed outputs' cotangents ride the adjoint.
            n_ct: The number of cotangent channels.
        """
        self.backend = backend
        self.conv = conv
        self.theta_names, self.theta_specs = theta
        self.seed_specs = seed_specs
        self.wrt = wrt
        self.carries_seed_cot = carries_seed_cot
        self.dtype = self.theta_specs[0].dtype
        self.n_theta = len(self.theta_names)
        self.n_seed = len(seed_specs)
        self.n_prim = self.n_theta + self.n_seed  # the primal inputs every primitive carries
        self.n_ct = n_ct

    def _fields(self, theta: tuple) -> dict:
        return {name: np.asarray(v) for name, v in zip(self.theta_names, theta)}

    def _direction(self, dtheta: tuple, moving: tuple) -> dict:
        return {self.theta_names[i]: np.asarray(d) for i, d in zip(moving, dtheta)}

    def _cotangent_kw(self, seed_out: tuple, cts: tuple) -> dict:
        kw: dict[str, Any] = {}
        if seed_out:
            kw["guess"] = _guess(seed_out)
        if self.carries_seed_cot:
            kw["seed_cotangent"] = np.asarray(cts[1])
        return kw

    def _theta_tuple(self, d: dict) -> tuple:
        return tuple(
            np.asarray(d.get(name, np.zeros(spec.shape))).astype(spec.dtype)
            for name, spec in zip(self.theta_names, self.theta_specs)
        )

    def solve(self, *args: "np.ndarray") -> tuple:
        """The solve at ``(*theta, *seed)``.

        Args:
            *args: The differentiable inputs, then the seed.

        Returns:
            ``(u_edge, *seed_out)``.
        """
        theta, seed = args[: self.n_theta], args[self.n_theta :]
        fields = self._fields(theta)
        if not self.n_seed:
            u_native = np.asarray(self.backend.solve(fields))
            return (np.asarray(self.conv.forward(u_native)).astype(self.dtype),)
        u_native = np.asarray(self.backend.solve(fields, seed=tuple(np.asarray(s) for s in seed)))
        u = np.asarray(self.conv.forward(u_native)).astype(self.dtype)
        seed_out = tuple(
            np.asarray(s).astype(spec.dtype)
            for s, spec in zip(_kept_seed(self.backend), self.seed_specs)
        )
        return (u, *seed_out)

    def tangent(self, *args: "np.ndarray", moving: tuple) -> tuple:
        """The tangent at the node's own linearization point.

        Args:
            *args: The differentiable inputs, the seed outputs, then the direction.
            moving: The theta indices the direction moves.

        Returns:
            ``(du_edge, *dseed_out)``.
        """
        theta, seed_out = args[: self.n_theta], args[self.n_theta : self.n_prim]
        dtheta = args[self.n_prim :]
        du_native = np.asarray(
            self.backend.tangent(
                self._direction(dtheta, moving), fields=self._fields(theta), guess=_guess(seed_out)
            )
        )
        # `conv.forward` is linear (a gather, a sigma average, a unit factor): its jvp is
        # itself.
        du = np.asarray(self.conv.forward(du_native)).astype(self.dtype)
        if not self.n_seed:
            return (du,)
        return (du, np.asarray(self.backend.last_tangent_seed).astype(self.seed_specs[0].dtype))

    def adjoint(self, *args: "np.ndarray") -> tuple:
        """The adjoint of the cotangent at the node's own linearization point.

        Args:
            *args: The differentiable inputs, the seed outputs, then the cotangents.

        Returns:
            The cotangent of each differentiable input.
        """
        theta, seed_out = args[: self.n_theta], args[self.n_theta : self.n_prim]
        cts = args[self.n_prim :]
        grads = self.backend.adjoint(
            self.conv.transpose(np.asarray(cts[0])),
            wrt=self.wrt,
            fields=self._fields(theta),
            **self._cotangent_kw(seed_out, cts),
        )
        return self._theta_tuple(grads)

    def _split_second_order(self, args: tuple, moving: tuple, with_dct: bool) -> tuple:
        # (theta, seed_out, cts, dtheta[moving], dcts): the fused call's and the
        # HVP's shared argument layout
        n_prim, n_ct = self.n_prim, self.n_ct
        theta, seed_out = args[: self.n_theta], args[self.n_theta : n_prim]
        cts = args[n_prim : n_prim + n_ct]
        n_dir = len(moving)
        dtheta = args[n_prim + n_ct : n_prim + n_ct + n_dir]
        dcts = args[n_prim + n_ct + n_dir :] if with_dct else ()
        return theta, seed_out, cts, dtheta, dcts

    def _dct_kw(self, dcts: tuple) -> dict:
        # the cotangent's tangent: the same channels as the cotangent, marshalled the same way,
        # riding the second transpose solve by linearity
        if not len(dcts):
            return {}
        kw = {"seed_dot": self.conv.transpose(np.asarray(dcts[0]))}
        if self.carries_seed_cot:
            kw["seed_cotangent_dot"] = np.asarray(dcts[1])
        return kw

    def hvp(self, *args: "np.ndarray", moving: tuple, with_dct: bool = False) -> tuple:
        """The Hessian-vector product of ``<cotangent, u*(theta)>`` along the direction.

        Args:
            *args: The differentiable inputs, the seed outputs, the cotangents, the direction and,
                with ``with_dct``, the cotangents' tangent.
            moving: The theta indices the direction moves.
            with_dct: Whether the cotangents' tangent follows the direction.

        Returns:
            The product on each differentiable input.
        """
        theta, seed_out, cts, dtheta, dcts = self._split_second_order(args, moving, with_dct)
        # `reuse_tangent`: the backend takes stage 1's du from the tangent it
        # retained for this state and this direction (a one-state composition's
        # forward tangent is exactly that) and recomputes on any other
        d = self.backend.hvp(
            self.conv.transpose(np.asarray(cts[0])),
            self._direction(dtheta, moving),
            wrt=self.wrt,
            fields=self._fields(theta),
            reuse_tangent=True,
            **self._cotangent_kw(seed_out, cts),
            **self._dct_kw(dcts),
        )
        return self._theta_tuple(d)

    def adjoint_jvp(self, *args: "np.ndarray", moving: tuple, with_dct: bool = False) -> tuple:
        """The adjoint and its directional derivative from one linearization.

        Args:
            *args: As :meth:`hvp` takes them.
            moving: The theta indices the direction moves.
            with_dct: Whether the cotangents' tangent follows the direction.

        Returns:
            The adjoint on each differentiable input, then its derivative on each.
        """
        # the backward step's one host call: the adjoint and its directional derivative from one
        # linearization
        theta, seed_out, cts, dtheta, dcts = self._split_second_order(args, moving, with_dct)
        g, d = self.backend.adjoint_jvp(
            self.conv.transpose(np.asarray(cts[0])),
            self._direction(dtheta, moving),
            wrt=self.wrt,
            fields=self._fields(theta),
            reuse_tangent=True,
            **self._cotangent_kw(seed_out, cts),
            **self._dct_kw(dcts),
        )
        return (*self._theta_tuple(g), *self._theta_tuple(d))


def _primitive(name: str, host: Callable, specs_of: Callable) -> "jax.extend.core.Primitive":
    """One primitive whose impl, abstract evaluation and lowering are the host call.

    Args:
        name: The primitive's name.
        host: The host call.
        specs_of: The outputs' specs, from the primitive's parameters.

    Returns:
        The primitive.
    """
    prim = jex_core.Primitive(name)
    prim.multiple_results = True

    def impl(*args: "jax.Array", **params: object) -> tuple:
        fn = functools.partial(host, **params) if params else host
        return tuple(jax.pure_callback(fn, specs_of(**params), *args))

    prim.def_impl(impl)
    prim.def_abstract_eval(
        lambda *args, **params: [
            jax.core.ShapedArray(spec.shape, spec.dtype) for spec in specs_of(**params)
        ]
    )
    mlir.register_lowering(prim, mlir.lower_fun(impl, multiple_results=True))
    return prim


def _instantiate(cts: tuple, specs: tuple) -> list:
    return [
        jnp.zeros(spec.shape, spec.dtype) if type(c) is ad.Zero else c
        for c, spec in zip(cts, specs)
    ]


def _all_zero(cts: tuple) -> bool:
    return all(type(c) is ad.Zero for c in cts)


def _zero_like(o: "jax.Array") -> "ad.Zero":
    # a symbolic zero, so a step nothing moves through hands the next step symbolic zeros too
    # and no host call is made for a zero direction
    return ad.Zero(jax.typeof(o).to_tangent_aval())


def _needs_hvp(modes: tuple, capabilities: "SolverCapabilities", moving: tuple) -> None:
    if moving and "hvp" not in modes:
        refusal = capabilities.refused.get("hvp")
        if refusal is not None:
            raise SolverRefusal("hvp", refusal)
        raise KeyError(
            "second order through the seam needs the 'hvp' derivative mode "
            "declared (or refused) in the capability table"
        )


class _Family:
    """The rules that close a solve node's five primitives, over the node's shape contract."""

    def __init__(
        self,
        prims: tuple,
        specs: tuple[tuple, tuple],
        n_seed: int,
        carries_seed_cot: bool,
        movable: tuple,
        check_hvp: "Callable[[tuple], None]",
        fused: bool,
    ) -> None:
        """Hold the primitives and the shape contract `primitive_family` states.

        Args:
            prims: ``(solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)``.
            specs: The outputs' specs (the seed outputs last) and the differentiable inputs'.
            n_seed: The number of seed outputs.
            carries_seed_cot: Whether the adjoint takes the seed channels' cotangents.
            movable: The theta indices that may carry a direction.
            check_hvp: Refuses a direction when the backend declares no HVP.
            fused: Whether the backward step is one fused primitive.
        """
        self.solve_p, self.tangent_p, self.adjoint_p, self.hvp_p, self.adjoint_jvp_p = prims
        out_specs, theta_specs = specs
        self.theta_specs = theta_specs
        self.movable = movable
        self.n_theta = len(theta_specs)
        self.n_prim = self.n_theta + n_seed
        n_out = len(out_specs)
        self.n_main = n_out - n_seed  # the node's own channels, before the seed outputs
        #: which output each cotangent channel belongs to: the non-seed channels always, the seed
        #: outputs only when the backend declares it carries their cotangent
        self.ct_to_out = tuple(range(self.n_main)) + (
            tuple(range(self.n_main, n_out)) if carries_seed_cot else ()
        )
        self.ct_specs = tuple(out_specs[j] for j in self.ct_to_out)
        self.n_ct = len(self.ct_specs)
        self.check_hvp = check_hvp
        self.fused = fused

    def _moving(self, tangents: tuple) -> tuple:
        return tuple(i for i in self.movable if type(tangents[i]) is not ad.Zero)

    def solve_jvp(
        self,
        primals: "tuple[jax.Array, jax.Array, jax.Array]",
        tangents: "tuple[jax.Array, jax.Array, jax.Array]",
    ) -> tuple:
        """The solve's jvp: the primal by itself, the tangent by ``tangent_p``.

        Args:
            primals: The solve's inputs.
            tangents: Their tangents.

        Returns:
            The outputs and their tangents.
        """
        out = self.solve_p.bind(*primals)
        moving = self._moving(tangents[: self.n_theta])
        if not moving:
            return out, [_zero_like(o) for o in out]
        dout = self.tangent_p.bind(
            *primals[: self.n_theta],
            *out[self.n_main :],
            *(tangents[i] for i in moving),
            moving=moving,
        )
        return out, list(dout)

    def tangent_transpose(self, cts: tuple, *args: object, moving: tuple) -> list:
        """The tangent's transpose: the adjoint on the channels it accepts.

        Args:
            cts: The tangent outputs' cotangents.
            *args: The tangent's inputs, linear in the direction (the last ``len(moving)``).
            moving: The theta indices the direction moves.

        Returns:
            The direction's cotangents, None for the primal inputs.
        """
        # linear in the direction (the last len(moving) args); the linearization
        # point is defined
        prim = args[: self.n_prim]
        used = tuple(cts[j] for j in self.ct_to_out)  # the channels the adjoint accepts
        if _all_zero(used):
            return [None] * len(args)
        bars = self.adjoint_p.bind(*prim, *_instantiate(used, self.ct_specs))
        return [None] * self.n_prim + [bars[i] for i in moving]

    def adjoint_jvp(
        self,
        primals: "tuple[jax.Array, jax.Array, jax.Array]",
        tangents: "tuple[jax.Array, jax.Array, jax.Array]",
    ) -> tuple:
        """The adjoint's jvp along the parameters and the cotangent, one host call.

        Args:
            primals: The adjoint's inputs.
            tangents: Their tangents.

        Returns:
            The adjoint and its tangent.
        """
        # The backward step is one host call: the adjoint and its directional derivative along the
        # parameters and the cotangent from one linearization. A cotangent's tangent alone (the
        # Gauss-Newton half at a fixed state) takes the same call with an empty direction.
        moving = self._moving(tangents[: self.n_theta])
        dct = tangents[self.n_prim :]
        with_dct = not _all_zero(dct)
        if not moving and not with_dct:
            out = self.adjoint_p.bind(*primals)
            return out, [_zero_like(o) for o in out]
        self.check_hvp(moving)
        if not self.fused:
            return self._adjoint_jvp_separate(primals, tangents, moving, dct, with_dct)
        res = self.adjoint_jvp_p.bind(
            *primals,
            *(tangents[i] for i in moving),
            *(_instantiate(dct, self.ct_specs) if with_dct else ()),
            moving=moving,
            with_dct=with_dct,
        )
        return list(res[: self.n_theta]), list(res[self.n_theta :])

    def _adjoint_jvp_separate(
        self, primals: tuple, tangents: tuple, moving: tuple, dct: tuple, with_dct: bool
    ) -> tuple:
        # The replaced shape, selectable: the primal, the HVP along the direction and (the
        # adjoint is linear in its cotangent) one more adjoint at the cotangent's tangent, three
        # host calls at one state
        out = self.adjoint_p.bind(*primals)
        parts = []
        if moving:
            parts.append(self.hvp_p.bind(*primals, *(tangents[i] for i in moving), moving=moving))
        if with_dct:
            parts.append(
                self.adjoint_p.bind(*primals[: self.n_prim], *_instantiate(dct, self.ct_specs))
            )
        return out, [
            functools.reduce(operator.add, [part[i] for part in parts]) for i in range(self.n_theta)
        ]

    def adjoint_jvp_partial_eval(
        self, trace: "_pe.JaxprTrace", *tracers: "_pe.JaxprTracer", moving: tuple, with_dct: bool
    ) -> list:
        """The fused step's partial evaluation: the primal now, the linear part staged.

        Args:
            trace: The partial-evaluation trace.
            *tracers: The fused primitive's inputs.
            moving: The theta indices the direction moves.
            with_dct: Whether the cotangents' tangent follows the direction.

        Returns:
            The outputs: the primal known, the tangent staged.

        Raises:
            NotImplementedError: If a primal input is unknown.
        """
        # Reverse-over-reverse reaches the fused primitive with known primals and unknown tangents
        # (the checkpointed body has no linearization rule of its own, so JAX jvp's it under partial
        # evaluation). Staged whole, its primal output would be unknown too and the linearization
        # would fail. Split it: the primal now by `adjoint_p`, the linear part staged as `hvp_p`,
        # whose transpose rules close the family. All known: bind it whole, one host call.
        n_in_prim = self.n_prim + self.n_ct
        params = dict(moving=moving, with_dct=with_dct)
        known = [t.pval.is_known() for t in tracers]
        if all(known):
            return trace.default_process_primitive(self.adjoint_jvp_p, tracers, params)
        if not all(known[:n_in_prim]):
            raise NotImplementedError(
                "the fused backward step (adjoint_jvp) was partially evaluated with an "
                "UNKNOWN primal input — a differentiation order this family does not "
                "close (the primals of a solve node's adjoint are always known)"
            )
        out = self.adjoint_p.bind(*[t.pval.get_known() for t in tracers[:n_in_prim]])
        staged = trace.default_process_primitive(self.hvp_p, list(tracers), params)
        return [trace.new_const(o) for o in out] + list(staged)

    def adjoint_jvp_partial_eval_jaxpr(
        self,
        _saveable: "Callable[..., object]",
        unks_in: "Sequence[bool]",
        inst_in: "Sequence[bool]",
        eqn: "jax.extend.core.JaxprEqn",
    ) -> "_EqnSplit":
        """The fused step's split at the jaxpr level, for a checkpointed body.

        Args:
            _saveable: The checkpoint's policy, unused.
            unks_in: Which inputs are unknown.
            inst_in: Which inputs are instantiated.
            eqn: The fused primitive's equation.

        Returns:
            The known equation, the staged one, which outputs are unknown and instantiated, and
            the residuals.

        Raises:
            NotImplementedError: If a primal input is unknown.
        """
        # The same split at the jaxpr level. `jax.checkpoint`'s own partial-eval rule walks its
        # body's eqns and consults this registry; the
        # trace-based rule above is never reached for a fused primitive inside a checkpointed scan
        # step, which is where the production composition puts it. Known eqn: `adjoint_p` on the
        # primals -> the primal outputs. Staged eqn: `hvp_p` on the primals (residuals) and the
        # tangent slots -> the tangent outputs. An eqn with nothing unknown stays.
        n_in_prim = self.n_prim + self.n_ct
        n_out = len(eqn.outvars)
        if not any(unks_in):
            return eqn, None, [False] * n_out, [False] * n_out, []
        if any(unks_in[:n_in_prim]):
            raise NotImplementedError(
                "the fused backward step (adjoint_jvp) was partially evaluated with an "
                "UNKNOWN primal input — a differentiation order this family does not "
                "close (the primals of a solve node's adjoint are always known)"
            )
        n_theta = self.n_theta
        eqn_known = _pe.new_jaxpr_eqn(
            list(eqn.invars[:n_in_prim]),
            list(eqn.outvars[:n_theta]),
            self.adjoint_p,
            {},
            eqn.effects,
            eqn.source_info,
            eqn.ctx,
        )
        eqn_staged = _pe.new_jaxpr_eqn(
            list(eqn.invars),
            list(eqn.outvars[n_theta:]),
            self.hvp_p,
            dict(moving=eqn.params["moving"], with_dct=eqn.params["with_dct"]),
            eqn.effects,
            eqn.source_info,
            eqn.ctx,
        )
        # every known input the staged eqn reads becomes a residual unless it is
        # already instantiated (the walker's own bookkeeping)
        residuals = [
            x
            for x, unk, inst in zip(eqn.invars, unks_in, inst_in)
            if type(x) is _jcore.Var and not unk and not inst
        ]
        unks_out = [False] * n_theta + [True] * n_theta
        inst_out = [False] * n_theta + [True] * n_theta
        return eqn_known, eqn_staged, unks_out, inst_out, residuals

    def adjoint_transpose(self, cts: tuple, *args: object) -> list:
        """The adjoint's transpose: the tangent along the theta cotangents.

        Args:
            cts: The adjoint outputs' cotangents.
            *args: The adjoint's inputs, linear in the cotangent inputs (the last ``n_ct``).

        Returns:
            The cotangent inputs' cotangents, None for the primal inputs.
        """
        # linear in the cotangent inputs (the last n_ct); its transpose is the
        # tangent along the theta-cotangents, read on the channels it accepts
        prim = args[: self.n_prim]
        if _all_zero(cts):
            return [None] * len(args)
        direction = _instantiate(cts, self.theta_specs)
        dout = self.tangent_p.bind(
            *prim, *(direction[i] for i in self.movable), moving=self.movable
        )
        return [None] * self.n_prim + [dout[j] for j in self.ct_to_out]

    def hvp_transpose(
        self, cts: tuple, *args: object, moving: tuple, with_dct: bool = False
    ) -> list:
        """The HVP's transpose: itself on the direction, the tangent on the cotangent's tangent.

        Args:
            cts: The HVP outputs' cotangents.
            *args: The HVP's inputs.
            moving: The theta indices the direction moves.
            with_dct: Whether the cotangents' tangent follows the direction.

        Returns:
            The linear inputs' cotangents, None for the primal inputs and the cotangents.
        """
        # linear in the direction (len(moving) slots after the primals and the cotangents) and in
        # the cotangent's tangent (the n_ct slots after those, when `with_dct`): the Hessian of
        # <seed, u*(theta)> is symmetric, so the direction's cotangent is the operator itself; the
        # cotangent-tangent's is the tangent, exactly as `adjoint_transpose` reads it
        n_lead = self.n_prim + self.n_ct
        prim = args[:n_lead]
        if _all_zero(cts):
            return [None] * len(args)
        direction = _instantiate(cts, self.theta_specs)
        dbars = self.hvp_p.bind(*prim, *(direction[i] for i in self.movable), moving=self.movable)
        out = [None] * n_lead + [dbars[i] for i in moving]
        if with_dct:
            dout = self.tangent_p.bind(
                *prim[: self.n_prim], *(direction[i] for i in self.movable), moving=self.movable
            )
            out += [dout[j] for j in self.ct_to_out]
        return out
