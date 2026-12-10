"""The toy velocity solver as a stateful backend.

The toy binds behind the same general engine as the FO solver,
:class:`~jaxmali.solver.diagnostic.DiagnosticSolver`, with no special cases. What is toy-specific is
exactly what is solver-specific for a real solver: the backend (:class:`ToyBackend`), the capability
table (:data:`TOY_CAPABILITIES`), and the output convention (identity: the toy's native output
already is the protocol's edge field).

:class:`ToyBackend` is a lifecycle, not a stateless function: one warm context per instance (the
mesh and its jitted Newton solve), a warm seed cache (``warm_start``: the last converged solution
seeds the next solve), tolerance-based convergence that fails loudly (the toy's
``albanyVelocityError``: a non-converged ``u*`` violates the IFT premise), an in-backend IFT adjoint
at an explicit linearization point (re-converged there first), and a real ``close()`` after which
calls raise. It can run under ``mpirun`` through an injected world handle.

Physics: a cubic-augmented drag balance with membrane-style coupling, per edge, on any
:class:`~jaxmali.mesh.mesh.Mesh`:

    F_e(u; H, mu) = mu_e * u_e * (1 + (u_e/u_ref)^2)
                    + kappa * (grad_edge . div)(u)_e
                    + c_drive * H_e * ds/dn_e = 0

with ``s = H`` (flat bed) and ``mu_e``/``H_e`` cell-to-edge means. Monotone in ``u`` (dF/du >=
mu > 0), so the root is unique and full Newton converges globally from the linear drag balance.
Units are the protocol's contract: ``u_edge`` in m/yr, edge-normal, depth-averaged (trivially: the
toy is vertically integrated by construction).
"""

from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
from implicit import ift_pullback

from jaxmali.mesh import operators
from jaxmali.mesh.mesh import Mesh
from jaxmali.solver.capabilities import FieldSpec, ParamSpec, Refusal, SolverCapabilities
from jaxmali.solver.diagnostic import DiagnosticSolver

if TYPE_CHECKING:
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.solver.fo.head import FOBackend

TOY_CAPABILITIES = SolverCapabilities(
    differentiable={
        "muFriction": ParamSpec(space="cell", units="(m yr^-1) per friction unit"),
        "thickness": ParamSpec(space="cell", units="(m yr^-1) per m"),
    },
    refused={
        "forward_mode": Refusal(
            cause=(
                "the toy exports a residual and solves J^T lambda densely; no jvp "
                "rule is written, so there is no tangent-linear or HVP here. Not a "
                "ceiling in principle — simply unimplemented, and declared so a "
                "driver sees a refusal rather than an absence"
            ),
            receipt="declared with the derivative_modes field",
        ),
    },
    output=FieldSpec(
        # In-process JAX throughout, no foreign unit system to leave.
        units="m yr^-1 [no conversion]",
        space="edge-normal",
        vertical="depth-averaged",
        # A warm repeat re-enters Newton at the converged root and moves by at most one terminal
        # step (the step tolerance class); cold mode (warm_start=False) is bitwise.
        determinism_atol=1e-8,
    ),
    adjoint_style="ift",
)


def toy_residual(
    mesh: Mesh,
    u: "jax.Array",
    h: "jax.Array",
    mu: "jax.Array",
    *,
    u_ref: float,
    kappa: float,
    c_drive: float,
) -> "jax.Array":
    """The momentum residual ``F(u; H, mu)`` per edge.

    Pure JAX, differentiable in every argument; the backend's Newton and its IFT adjoint both
    linearize it.

    Args:
        mesh: The MPAS mesh.
        u: The edge-normal velocity [m/yr].
        h: The ice thickness per cell [m].
        mu: The friction coefficient per cell.
        u_ref: The cubic drag term's velocity scale [m/yr].
        kappa: The membrane-coupling strength.
        c_drive: The driving-stress coefficient.

    Returns:
        The residual per edge.
    """
    mu_e = operators.cell_to_edge(mesh, mu)
    h_e = operators.cell_to_edge(mesh, h)
    friction = mu_e * u * (1.0 + (u / u_ref) ** 2)
    membrane = kappa * operators.grad_edge(mesh, operators.divergence(mesh, u * mesh.dv_edge))
    driving = c_drive * h_e * operators.grad_edge(mesh, h)
    return friction + membrane + driving


class ToyBackend:
    """One warm toy solver context (``SolverBackend``-shaped, in-process).

    Args:
        mesh: the solver context's grid.
        u_ref: velocity scale of the cubic drag term [m/yr].
        kappa: membrane-coupling strength.
        c_drive: driving-stress coefficient (sets the m/yr response scale).
        max_iters: Newton iteration cap; exceeding it raises (IFT premise guard).
        step_rtol: convergence tolerance on the Newton step,
            ``max|du| <= step_rtol * (1 + max|u|)``.
        warm_start: seed each solve with the last converged solution.
    """

    def __init__(
        self,
        mesh: Mesh,
        u_ref: float = 100.0,
        kappa: float = 2.0e5,
        c_drive: float = 0.1,
        max_iters: int = 50,
        step_rtol: float = 1.0e-12,
        warm_start: bool = True,
    ) -> None:
        """Open a warm toy solver context on ``mesh``.

        Args:
            mesh: The solver context's grid.
            u_ref: The cubic drag term's velocity scale [m/yr].
            kappa: The membrane-coupling strength.
            c_drive: The driving-stress coefficient (sets the m/yr response scale).
            max_iters: The Newton iteration cap; exceeding it raises (the IFT premise's guard).
            step_rtol: The convergence tolerance on the Newton step,
                ``max|du| <= step_rtol * (1 + max|u|)``.
            warm_start: Whether each solve is seeded with the last converged solution.
        """
        self._mesh = mesh
        self.u_ref = float(u_ref)
        self.kappa = float(kappa)
        self.c_drive = float(c_drive)
        self.max_iters = int(max_iters)
        self.step_rtol = float(step_rtol)
        self.warm_start = bool(warm_start)
        self._guess = None  # warm seed: the last converged solution
        self._last: tuple[Any, Any] | None = None  # (h, mu) — the last solve's linearization point
        self.last_iterations: int | None = None  # observability: warm < cold
        self._closed = False
        self._newton_jit = jax.jit(self._newton)  # the warm compiled context

    # ---- native output layout (identity: mesh edges are the file rows) ----
    @property
    def n_file_edges(self) -> int:
        """The number of file edges: the mesh's."""
        return self._mesh.n_edges

    @property
    def edge_file_map(self) -> np.ndarray:
        """Each file row's mesh edge: the identity."""
        return np.arange(self._mesh.n_edges)

    # ---- the solve ---------------------------------------------------------
    def _residual(self, u: "ArrayLike", h: "jax.Array", mu: "jax.Array") -> "jax.Array":
        return toy_residual(
            self._mesh,
            cast("jax.Array", u),
            h,
            mu,
            u_ref=self.u_ref,
            kappa=self.kappa,
            c_drive=self.c_drive,
        )

    def _newton(
        self, u0: "np.ndarray", h: "jax.Array", mu: "jax.Array"
    ) -> "tuple[jax.Array, jax.Array, jax.Array]":
        """Newton to the step tolerance.

        Newton to the step tolerance (jitted once per context): returns
        ``(u, last_step_norm, iterations)``. Monotone residual -> globally convergent and quadratic
        at the root, so the step norm is a sound error proxy; convergence is verified host-side by
        the caller.

        Args:
            u0: The start [m/yr].
            h: The ice thickness per cell [m].
            mu: The friction coefficient per cell.

        Returns:
            The solution, the last step's norm and the iteration count.
        """

        def tol(u: "jax.Array") -> "jax.Array":
            return self.step_rtol * (1.0 + jnp.max(jnp.abs(u)))

        def body(carry: "tuple[jax.Array, jax.Array, jax.Array]") -> tuple:
            u, _, k = carry
            f = self._residual(u, h, mu)
            jac = jax.jacobian(lambda v: self._residual(v, h, mu))(u)
            du = jnp.linalg.solve(jac, f)
            return u - du, jnp.max(jnp.abs(du)), k + 1

        def cond(carry: "tuple[jax.Array, jax.Array, jax.Array]") -> "jax.Array":
            u, step, k = carry
            return (step > tol(u)) & (k < self.max_iters)

        init = (cast("jax.Array", u0), jnp.asarray(jnp.inf, u0.dtype), jnp.asarray(0))
        return jax.lax.while_loop(cond, body, init)

    def _cold_start(self, h: "jax.Array", mu: "jax.Array") -> "jax.Array":
        # The linear drag balance (membrane and cubic ignored): monotone
        # residual, so full Newton converges from here globally.
        mu_e = operators.cell_to_edge(self._mesh, mu)
        tau = (
            self.c_drive
            * operators.cell_to_edge(self._mesh, h)
            * operators.grad_edge(self._mesh, h)
        )
        return -tau / mu_e

    def _converge(self, h: "jax.Array", mu: "jax.Array") -> tuple:
        h, mu = jnp.asarray(h), jnp.asarray(mu)
        warm = self.warm_start and self._guess is not None
        u0 = self._guess if warm else self._cold_start(h, mu)
        u, step, k = self._newton_jit(u0, h, mu)
        self.last_iterations = int(k)
        if not float(step) <= self.step_rtol * (1.0 + float(jnp.max(jnp.abs(u)))):
            raise RuntimeError(
                f"toy Newton did not converge in {self.max_iters} iterations "
                f"(last step {float(step):.3e}) — a non-converged u* violates "
                "the IFT premise"
            )
        if self.warm_start:
            self._guess = u
        return u, h, mu

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ToyBackend is closed — the context was finalized")

    def solve(self, fields: dict, seed: tuple | None = None) -> np.ndarray:
        """Forward solve at the marshaled fields -> converged native ``u*``.

        Forward solve at the marshaled fields -> converged native ``u*`` (``(n_edges,)`` in m/yr,
        already the protocol layout; the identity convention).

        ``seed`` is accepted for protocol uniformity and ignored: the toy's Newton converges from a
        fixed interior start and carries no warm state, so its cold solve is already the pure map.
        ``last_seed`` is the converged solution, so a threaded caller's chain is well-defined.

        Args:
            fields: The marshaled fields.
            seed: Ignored: accepted for the protocol's uniformity.

        Returns:
            The converged ``u*`` per edge [m/yr].
        """
        self._check_open()
        u, h, mu = self._converge(fields["thickness"], fields["muFriction"])
        self._last = (h, mu)
        self.last_seed = (np.asarray(u),)
        return np.asarray(u)

    def adjoint(
        self,
        seed: np.ndarray,
        wrt: tuple = ("muFriction",),
        fields: dict | None = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
    ) -> dict:
        """IFT adjoint at the linearization point ``fields``.

        IFT adjoint at the linearization point ``fields`` (None = the last solve's; a prior solve is
        then required): re-converge there (warm), then ``lam = J^{-T} seed`` and
        ``theta_bar = -(dF/dtheta)^T lam`` per ``wrt`` name: the same math the traced
        ``make_implicit_solver`` wrapper carries, behind the seam instead.

        Args:
            seed: The cotangent on ``u*``.
            wrt: The field names the adjoint differentiates.
            fields: The linearization point, or None for the last solve's.
            guess: Unused: accepted for the protocol's uniformity.

        Returns:
            Each ``wrt`` name's ``theta_bar``.

        Raises:
            KeyError: If a ``wrt`` name is not one this backend differentiates.
            RuntimeError: If ``fields`` is None and no solve has run.
        """
        self._check_open()
        known = ("muFriction", "thickness")
        for name in wrt:
            if name not in known:
                raise KeyError(f"unknown wrt name {name!r}: this backend differentiates {known}")
        if fields is None:
            if self._last is None:
                raise RuntimeError("adjoint requires a prior solve (no linearization point)")
            h, mu = self._last
        else:
            h, mu = fields["thickness"], fields["muFriction"]
        u_star, h, mu = self._converge(h, mu)
        h_bar, mu_bar = cast(
            "tuple[jax.Array, jax.Array]",
            ift_pullback(
                lambda v, th: self._residual(
                    v,
                    cast("tuple[jax.Array, jax.Array]", th)[0],
                    cast("tuple[jax.Array, jax.Array]", th)[1],
                ),
                u_star,
                (h, mu),
                jnp.asarray(seed),
            ),
        )
        grads = {"thickness": np.asarray(h_bar), "muFriction": np.asarray(mu_bar)}
        return {name: grads[name] for name in wrt}

    def close(self) -> None:
        """Finalize the context: drop the warm state; further calls raise."""
        self._closed = True
        self._guess = None
        self._last = None


def toy_solver(mesh: Mesh, **backend_kwargs: float | int | bool) -> DiagnosticSolver:
    """The toy solver over a warm toy backend.

    The toy solver: the general engine over a warm :class:`ToyBackend`, with the identity
    convention, the toy capability table, and not one special case in the engine.

    Args:
        mesh: The MPAS mesh.
        **backend_kwargs: The :class:`ToyBackend` settings.

    Returns:
        The solver.
    """
    return DiagnosticSolver(
        cast("FOBackend", ToyBackend(mesh, **cast("dict[str, Any]", backend_kwargs))),
        TOY_CAPABILITIES,
    )
