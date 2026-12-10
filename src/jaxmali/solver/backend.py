"""The JAX <-> solver seam: the backend protocol.

A backend owns one warm solver context (mesh loaded, operators warm), a lifecycle rather than a
function, and exposes exactly the operations below. Only state-sized vectors cross the seam, never
distributed matrices. The general :class:`~jaxmali.solver.diagnostic.DiagnosticSolver` drives any
backend of this shape from inside the JAX graph; the implementations are the owned FO solver
(:class:`~jaxmali.solver.fo.head.FOBackend`, PETSc behind ``jax.pure_callback``), and the tests'
in-process toy (`ToyBackend`, IFT over an exported residual).

Two per-solve contracts: the dofmap / active-cell mapping is exchanged with every solve (the FEM
grid is the dynamic-ice subset, rebuilt per solve), and convergence is verified
(``albanyVelocityError`` and its analogues): a non-converged ``u*`` violates the IFT premise and
raises.
"""

from typing import Protocol

import numpy as np


class SolverBackend(Protocol):
    """One warm solver context; numpy at this boundary (below ``pure_callback``)."""

    @property
    def n_file_edges(self) -> int:
        """The edge count of the solver's native output row space, static per context.

        The template grid's ``nEdges``, or the mesh's edge count where the layout is the identity.
        The output convention's transpose scatters into it: a static dimension query, not data
        across the seam.
        """
        ...

    def solve(
        self, fields: dict[str, np.ndarray], seed: tuple[np.ndarray, ...] | None = None
    ) -> np.ndarray:
        """Solve forward for the input fields and return the converged ``u*``.

        Arrays are in the backend's native ordering; the solver head's
        :class:`~jaxmali.solver.diagnostic.OutputConvention` converts from and to the protocol's
        mesh-edge field on the JAX side.

        With a ``seed`` the solve is a pure function of ``(fields, seed)`` and consults no resident
        warm state. After every solve the ``last_seed`` attribute holds the converged native iterate
        the caller carries forward; a backend with no warm state holds whatever makes the chain well
        defined (the toy: its solution).

        Args:
            fields: The input fields (H, beta, T, ...) by name, in native ordering.
            seed: An optional caller-owned warm-start iterate, a tuple of native arrays. ``None``
                keeps the backend's own seeding.

        Returns:
            The converged velocity ``u*``, in the backend's native ordering.
        """
        ...

    def adjoint(
        self,
        seed: np.ndarray,
        wrt: tuple = ...,
        fields: dict[str, np.ndarray] | None = ...,
        guess: tuple[np.ndarray, ...] | None = ...,
    ) -> dict[str, np.ndarray]:
        """Solve ``J^T lam = seed`` and return ``-(dF/dtheta)^T lam`` for each ``wrt`` name.

        Under a scan's backward pass the engine always passes the fields explicitly, so the backend
        restores the right state first, and passes ``guess``, that step's own converged iterate, so
        the internal forward stage re-enters at the right point rather than at a later step's
        resident seed. The engine validates the ``wrt`` names against the solver's capability
        declaration before they reach the backend.

        Args:
            seed: The adjoint's right-hand side, the cotangent of ``u*`` in native ordering.
            wrt: The parameter names to differentiate, from the solver's capability declaration.
            fields: The linearization point; ``None`` is the last solve's, and a prior
                :meth:`solve` is then required.
            guess: The forward iterate the internal forward stage re-enters at.

        Returns:
            The gradient for each ``wrt`` name, in the backend's native ordering.
        """
        ...

    def close(self) -> None:
        """Finalize the context (MPI worlds, warm caches); further calls raise.

        A backend is a lifecycle: every implementation's close finalizes, and none is a no-op.
        """
        ...
