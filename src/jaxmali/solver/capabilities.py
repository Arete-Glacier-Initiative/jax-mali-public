"""Solver capability declaration: typed data on the solver protocol.

What a solver can differentiate, in what units and conventions, and what it refuses with the
measured cause, as data a generic driver can consult and the conformance suite asserts against
(declared == behaved). A refused request raises :class:`SolverRefusal` at the protocol: a typed
answer, not a solver abort three layers down.
"""

from typing import NamedTuple


class FieldSpec(NamedTuple):
    """The solver's output contract, as data the conformance suite consumes."""

    units: str  # e.g. "m yr^-1"
    space: str  # e.g. "edge-normal"
    vertical: str  # e.g. "depth-averaged"
    # |u - u'| bound for repeated identical solves, and its scope is the output field `u`, not the
    # adjoint. On the FO solver `u` is bitwise across XLA:CPU parallelism while the adjoint is not
    # (a few entries differ at 1e-15 between compiles at different core counts: jax sizes the
    # intra-op pool from CPU affinity and bakes the parallel-task partition into the executable). At
    # fixed parallelism the adjoint is bitwise, which is what `tests/conftest.py` keys the
    # compilation-cache directory on. No field declares the adjoint's determinism: it would have
    # no consumer, and the conformance arm that would consume it (a second adjoint per solver) costs
    # a solve.
    determinism_atol: float
    # ---- the unit boundary, declared -----------------------------------------
    # `solver/fo/` inherits Albany's internal unit system by construction, as a consequence of entry
    # identity: coordinates, thickness and surface in km, velocity in m/yr, stress in kPa, A in
    # Pa^-n s^-1 (`solver/fo/assembly.py`'s module docstring). Anything leaving for an SI consumer
    # has to be converted at the boundary, and every new export has to remember it.
    #
    # So each output states its disposition, and the two states are distinguishable, because
    # "converted" and "forgotten" are otherwise the same empty field:
    # * `conversion` non-empty: the module-level symbols applied at the boundary. Each must resolve,
    #     so renaming one orphans the citation.
    # * `conversion` empty: legal only when `units` carries the explicit token `[no conversion]`
    #     (internal and external units coincide) or `[Albany-native]` (deliberately exported raw,
    #     for comparison against Albany's own arrays).
    conversion: tuple = ()


class ParamSpec(NamedTuple):
    """One differentiable parameter: where it lives and what dJ/dp means."""

    space: str  # "cell" | "edge" | "scalar"
    units: str  # units of dJ/dp for J in the output's units
    constraints: str = ""  # e.g. "joint-with:thickness", "log-registered"


class Refusal(NamedTuple):
    """One measured ceiling: the cause and where its evidence lives."""

    cause: str
    receipt: str
    # ---- the shared key -------------------------------------------------------
    # Which `config_` options this refusal removes from the solver's obligation set. Empty is the
    # common and correct case, and declaring it empty is the point of the field.
    #
    # `validation.conformance.check_obligations_total` computes *chosen, not refused*, and the two
    # sides speak different vocabularies: refusals are keyed by capability name (`forward_mode`,
    # `glenExponent`, `surfaceHeight`) and a case's options by `config_` name, so without a shared
    # key the intersection is empty by typing and "chosen, not refused" means "chosen".
    #
    # A refusal of a derivative mode, a smooth variant, or an adjoint parameter removes no config
    # option: the solver still performs every option the case sets, and such a refusal declares
    # `()`, so the empty subtraction is a checked fact rather than a typing accident. A refusal that
    # does remove one names it here, and the arithmetic then bites.
    options: tuple = ()


class SolverCapabilities(NamedTuple):
    """The full declaration a :class:`VelocitySolver` carries."""

    differentiable: dict[str, ParamSpec]
    refused: dict[str, Refusal]
    output: FieldSpec
    adjoint_style: str  # "native" (solver-internal adjoint) | "ift" (residual export)
    # Which derivative modes the solver offers, declared, because a generic driver cannot otherwise
    # discover it. ``backend.py``'s protocol says nothing about modes, so ``tangent``/``hvp`` are
    # off-protocol methods that exist on one backend and not another. A Gauss-Newton or Newton-CG
    # driver branches on this rather than on hasattr.
    #   "reverse"  - vjp / adjoint only
    #   "forward"  - jvp / tangent-linear
    #   "hvp"      - second order, forward-over-reverse
    # A mode absent from this tuple and absent from ``refused`` is undeclared, not unavailable; the
    # conformance row asserts the pair is consistent.
    derivative_modes: tuple = ("reverse",)
    # ---- second and further solver outputs ------------------------------------
    # `output` above is the velocity field. The heating exports (`FOBackend.heating()`) return
    # dissipation and basal friction flux alongside the velocity, and an undeclared output is one a
    # generic driver cannot discover and the conformance suite cannot check.
    #
    # Keyed by the name the backend returns. Every key a backend's export returns must appear here,
    # asserted structurally against the source so a new export cannot arrive undeclared.
    aux_outputs: dict = {}
    # ---- the seeded node's second output: carried, or dropped -------------------
    # The seeded solve returns ``(u_edge, *seed_out)``: the converged iterate in the solver's own
    # layout, which for the FO solver is ``u*`` on the cell x interface channel. Dropping that
    # output's cotangent is exact only while its sole consumer is the next step's zero-VJP seed
    # input; an observation operator that reads the channel (a per-component surface ``(u, v)``
    # misfit at cells, which projecting onto edge normals would fuse into one scalar per edge, a
    # different functional) needs its gradient.
    #
    # Declared rather than sniffed, because the two states must be distinguishable: `True` means
    # ``backend.adjoint`` takes ``seed_cotangent`` and the engine routes it (FO: it is added to
    # ``(P A')^T seed`` before the transpose solve and costs no extra solve, the adjoint being
    # linear in its cotangent). `False` means the cotangent is dropped, which is exact only while
    # the channel's sole consumer is the next step's own zero-VJP seed input, so a backend declaring
    # `False` must also carry the matching entry in ``refused`` (MALI's is
    # ``thermal_output_cotangents``).
    seed_output_cotangent: bool = False


class SolverRefusal(NotImplementedError):
    """A declared ceiling, raised at the protocol when requested.

    Subclasses ``NotImplementedError`` so existing guard tests keep passing; carries the declaration
    so a driver can branch on it instead of parsing message strings.
    """

    def __init__(self, name: str, refusal: Refusal) -> None:
        """Build the refusal of one requested capability.

        Args:
            name: The capability requested, as the declaration keys it.
            refusal: The declared ceiling: its cause and the receipt of its evidence.
        """
        self.name = name
        self.refusal = refusal
        super().__init__(f"{name}: {refusal.cause} (receipt: {refusal.receipt})")
