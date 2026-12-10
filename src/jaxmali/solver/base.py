"""Velocity solver protocol.

The momentum balance is quasi-static (first-order Stokes): velocity is a pure function of the
current state, ``u* = S(H, beta, T)``, defined by the residual root ``F(u; theta) = 0``.

The adjoint contract is that ``solve`` returns a reverse-differentiable node. One implementation
holds the node machinery, the general :class:`~jaxmali.solver.diagnostic.DiagnosticSolver`, and a
solver is a backend behind it (FO and the toy: the in-backend IFT over the residual);
``capabilities.adjoint_style`` names which. Callers differentiate the node; there is no separate
``adjoint`` method.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

from typing import TYPE_CHECKING, Any, Callable, Protocol, cast

if TYPE_CHECKING:
    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.model import Process

import jax

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.solver.capabilities import SolverCapabilities


class VelocitySolver(Protocol):
    """Contract for a diagnostic velocity solver."""

    capabilities: SolverCapabilities
    """What this solver differentiates, in what units/conventions, and what it
    refuses — typed, consumed by the conformance suite and generic drivers."""

    def solve(self, mesh: Mesh, state: ModelState, params: dict) -> jax.Array:
        """The converged edge-normal velocity for the current state.

        Return converged edge-normal velocity ``u*`` for the current state, on the declared
        ``capabilities.output`` spec, as a reverse-differentiable node.

        Must be deterministic in (state, params) within the declared ``determinism_atol``: warm
        starts may speed convergence but must not change the converged solution beyond it.

        Seeded form: when ``state.solver_seed`` is not None the return is ``(u_edge, seed_out)``:
        the seed is a traced input with an exactly-zero VJP and the converged native iterate an
        output the caller carries to the next step (:func:`velocity_process` does).
        ``state.solver_seed is None`` keeps the single-array return.

        Args:
            mesh: The MPAS mesh.
            state: The state.
            params: The solver's parameters.
        """
        ...


def params_from_controls(params: dict, controls: "Controls") -> dict:
    """The model's ``Controls`` bound to the solver's field vocabulary.

    One definition, used by every FO velocity process.

    ``Controls.mu_friction`` (MPAS cell order) is the solver's traced ``muFriction``; a control that
    is ``None`` stays absent, so a forward run passing ``controls=None`` builds the plain node (the
    template's constant mu, no cotangent asked). This binding is what makes
    ``Model.run(controls=…)`` reach the velocity solve: the process protocol hands every process the
    controls, and a process closing over a fixed ``params`` dict would drop them.

    It lives with the protocol rather than in the factory because it is the contract between the
    model's control vector and any solver behind :class:`VelocitySolver`, not a property of one
    backend.

    The map is a table and the table is the contract. ``stiffness_factor`` joins ``mu_friction``
    because a joint inversion is what the cost function is written for (Barnes et al. 2021 eq. 7
    sums over ``k = 1, 2``), and a capability gated at one parameter cannot see a defect that
    appears only when two are registered together. Both names are in ``solver/diagnostic.py``'s
    marshaling vocabulary (``_MU`` and ``_TRACED_PARAMS``) and in
    ``FO_CAPABILITIES.differentiable``.

    Args:
        params: The solver's fixed parameters.
        controls: The model's controls, or None.

    Returns:
        ``params`` with each control that is not None under its solver field name.
    """
    out = params
    for attr, field in CONTROL_TO_SOLVER_FIELD:
        value = getattr(controls, attr, None)
        if value is not None:
            out = {**out, field: value}
    return out


#: ``Controls`` attribute -> the solver's own field name, in the engine's
#: marshaling order (``muFriction`` first: ``solver/diagnostic.py`` refuses a
#: traced extra param without it, because the forward-only node variant carries
#: no backward and no extra-param marshaling).
CONTROL_TO_SOLVER_FIELD = (
    ("mu_friction", "muFriction"),
    ("stiffness_factor", "stiffnessFactor"),
)


def velocity_process(velocity_fn: Callable[[Mesh, ModelState, Any], jax.Array]) -> "Process":
    """A process refreshing the edge velocity from a solver-shaped callable.

    A process refreshing the ``u_edge`` diagnostic from any solver-shaped
    callable ``(mesh, state, controls) -> u_edge`` — the MALI node, a prescribed
    field, or a future JAX-native reference. With a threaded warm seed
    (``state.solver_seed`` not None) the callable returns ``(u_edge,
    seed_out)`` and the seed rides the carry (the scan's structure stays
    static: initialize ``state0.solver_seed`` via the solver's
    ``initial_seed()``).

    Args:
        velocity_fn: A solver-shaped callable ``(mesh, state, controls) -> u_edge``.

    Returns:
        The process.
    """

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        out = velocity_fn(mesh, state, controls)
        if state.solver_seed is None:
            return state.with_(u_edge=out)
        u_edge, *seed_out = out
        return state.with_(u_edge=u_edge, solver_seed=tuple(seed_out))

    # The declaration the adaptive loop reads (never inferred): this process is a pure diagnostic of
    # the state (it reads neither ``dt`` nor ``t``), so ``model._forward_adaptive`` may run it
    # before setting the step's dt, which is where MALI reads the CFL from (fe_rk.F:258 reading the
    # solve at :639). ``compose`` refuses a ``solver=`` that does not declare it.
    cast("Any", process).refreshes_velocity = True
    return process


def limited_velocity_process(process: "Process", limit: Callable) -> "Process":
    """A velocity process followed by MALI's post-solve velocity cap.

    A velocity process followed by MALI's post-solve velocity cap, which ``li_velocity_solve``
    applies after every external solve (``limit_fast_ice``, ``mpas_li_velocity.F:646``).

    ``limit`` is ``parameterizations.velocity_cap.limit_fast_ice`` bound to the edge projection and
    the case's threshold; the edges' two cells are the mesh's own ``cells_on_edge``, passed per
    call. It reads the threaded seed (cell × interface velocity), so a state without one cannot be
    capped and is refused at trace time rather than passed through uncapped. The declaration the
    adaptive loop reads is kept: the cap is part of the diagnostic, applied before the CFL is read
    from it, as in MALI.

    Args:
        process: The velocity process.
        limit: ``limit_fast_ice`` bound to the edge projection and the case's threshold.

    Returns:
        The process with the cap.
    """

    def limited(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        new = process(mesh, config, state, controls, dt, t)
        if new.solver_seed is None:
            raise NotImplementedError(
                "MALI's velocity cap (limit_fast_ice) reads the cell × interface velocity "
                "from the threaded seed, and this state carries none (solver_seed is None). "
                "Thread it (`solver_seed=solver.initial_seed()`), as Model.from_case does"
            )
        seed0, u_edge, u_layer, fric = limit(
            new.solver_seed[0],
            new.u_edge,
            edge_cells=mesh.cells_on_edge,
            u_layer=new.u_layer,
            basal_friction_flux=new.basal_friction_flux,
        )
        out = new.with_(u_edge=u_edge, solver_seed=(seed0, *new.solver_seed[1:]))
        if u_layer is not None:
            out = out.with_(u_layer=u_layer)
        if fric is not None:
            out = out.with_(basal_friction_flux=fric)
        return out

    cast("Any", limited).refreshes_velocity = getattr(process, "refreshes_velocity", False)
    cast("Any", limited).stage_masks = getattr(
        process, "stage_masks", None
    )  # an SSP-RK stage's held masks
    return limited


def grounded_friction_process(process: "Process", rule: Callable) -> "Process":
    """A thermal velocity process followed by the end of ``li_velocity_solve``.

    ``li_basal_friction`` (``mpas_li_velocity.F:677``), after the velocity cap (``:648``), keeps the
    basal friction flux on grounded ice only.

    ``rule(flux, thickness)`` is ``parameterizations.friction.grounded_ice_friction_flux`` bound to
    the case's bed and densities. The thickness is the one the solve's masks were computed on: an
    SSP-RK stage's held masks (``state.mask_thickness``; MALI does not update the mask inside the RK
    loop, ``:337-339``), else the state's.

    Args:
        process: The thermal velocity process.
        rule: ``grounded_ice_friction_flux`` bound to the case's bed and densities.

    Returns:
        The process with the basal friction flux on grounded ice only.
    """

    def grounded(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        new = process(mesh, config, state, controls, dt, t)
        if new.basal_friction_flux is None:
            return new
        mask_h = getattr(state, "mask_thickness", None)
        h = state.H if mask_h is None else mask_h
        return new.with_(basal_friction_flux=rule(new.basal_friction_flux, h))

    cast("Any", grounded).refreshes_velocity = getattr(process, "refreshes_velocity", False)
    cast("Any", grounded).stage_masks = getattr(
        process, "stage_masks", None
    )  # an SSP-RK stage's held masks
    return grounded
