"""The backend factory: a kind and a case in, a bound velocity process out.

What `solver/` owes the model is what the model consumes: a ready ``Process`` satisfying
``solver/base.py``'s ``velocity_process`` contract (``refreshes_velocity`` declared,
``(mesh, config, state, controls, dt, t)``), over a solver satisfying the ``VelocitySolver``
Protocol. Composition takes it as an argument exactly as ``model.compose(solver=…)`` does, and no
backend name reaches anything above this module.

It takes a case directory, not a `Case` object, and reads the backend's own configuration itself.
``namelist.jaxmali`` (the FO declared-variant modes and spellings), ``petsc.jaxmali`` (the linear
solver) and the PETSc monitors are the solver's configuration, not the physics half; an assembly
function that read them and handed them down would route solver configuration through the model
layer. So the arguments are where the case is (``template_dir``), where its grid is (``grid_path``),
whether it runs a thermal solver, and the case's ``Config``. ``rho_ice`` is accepted and read by no
arm (the SIA arm and the friction binding take the ``Config``'s);
`tests/petsc/test_fo_front_variants.py` passes it.

The imports are lazy, and that is required: ``solver/fo/head`` pulls petsc4py and PETSc's MPI, and
the identity and SIA arms, a capability probe and the 0-solve rows must not require them. This
module imports no backend at module level, and ``solver/__init__`` does not import it.

A backend with no seam is the point of the dispatch, and one is wired: ``solver/sia.py`` has no
backend, no callback and no ``custom_vjp``, every derivative by autodiff, and selecting it from a
case is what shows the dispatch is keyed on the protocol rather than on an adapter. It is an arm
here like any other; the case's own ``config_flowParamA_calculation`` reaches it.
"""

import os
from typing import TYPE_CHECKING, Any, NamedTuple, cast

# `store_bounds_line` writes its meta line here, under the meta format's key
# (`STORE_BOUNDS_MARKER`)
from jaxmali.runtime import size_xla_pool
from jaxmali.runtime.records import STORE_BOUNDS_MARKER

# The node kind's owner. `diagnostic` is the engine, not a backend (it pulls jax and numpy, no
# petsc4py and no adapter), so this one module-level import does not break the lazy-import
# requirement above. A default has to be evaluated at def time, so it cannot be lazy.
from jaxmali.solver.diagnostic import DEFAULT_NODE_KIND

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState
    from jaxmali.solver.fo.head import FOBackend, FOSolver

#: The PETSc monitors every production run turns on. Rung (b) of the diagnosis
#: ladder is only free if the run asks for it: the first 15-year attempt produced
#: a 46-line log with no SNES output, so whether a warm attempt reached
#: ``max_newton`` (slow convergence -> the preconditioner) or collapsed in the
#: line search (bad direction -> the seed) was unmeasurable after 4.9 h of
#: compute, and the two have different remedies. They live here, with the other
#: PETSc option names, rather than in the module that composes the model.
PRODUCTION_MONITORS = {
    "snes_monitor": "",
    "snes_converged_reason": "",
    "snes_linesearch_monitor": "",
    "ksp_converged_reason": "",
}


#: The derivative preconditioner's declared arm-level override, read in `derivative_pc_for_case` and
#: nowhere else, beside the two other arm-level overrides this module reads
#: (`JAXMALI_FO_NORM_F_TOL`, `JAXMALI_FO_ADJOINT_RTOL`). It is the `env` of
#: `FO_SPELLINGS["fo_derivative_preconditioner"]`, so an arm's meta written before the configuration
#: line still maps back to its key.
_DERIVATIVE_PC_KEY = "fo_derivative_preconditioner"
_DERIVATIVE_PC_ENV = "JAXMALI_FO_DERIVATIVE_PC"


def derivative_pc_for_case(template_dir: str, requested: "str | None" = None) -> str:
    """The one resolver of the derivative path's preconditioner.

    The spelling is a per-backend argument (`FOBackend(derivative_pc=)`, carried to `FOSolveContext`
    and broadcast to the served workers with the build), never process state resolved inside the
    solve. Resolved here, once, where the case is read:

    1. ``requested``: the caller's value (`inversion.study.BackendConfig`, the driver's
       ``--derivative-pc``, a gate pinning one spelling);
    2. ``JAXMALI_FO_DERIVATIVE_PC``: the declared arm-level override, so one boot can run two
       spellings;
    3. the case's ``namelist.jaxmali``;
    4. the table default (`FO_SPELLINGS`, ``own``).

    A caller's value that disagrees with a set override raises, rather than one of them winning
    silently: an arm whose launcher says one spelling and whose command says another measures the
    wrong thing. An unknown value raises at every rung. Pure but for the one environment read and
    the case file.

    Args:
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The derivative preconditioner's spelling.

    Raises:
        ValueError: If ``requested`` disagrees with a set override, or a value is not a declared
            spelling.
    """
    from jaxmali.core.config import fo_spellings_from_template
    from jaxmali.core.variants import FO_SPELLINGS

    values = tuple(FO_SPELLINGS[_DERIVATIVE_PC_KEY]["values"])
    override = os.environ.get(_DERIVATIVE_PC_ENV, "")
    for where, v in (("derivative_pc", requested), (_DERIVATIVE_PC_ENV, override)):
        if v and v not in values:
            raise ValueError(f"{where}={v!r}: not one of {values}")
    if requested and override and requested != override:
        raise ValueError(
            f"derivative_pc={requested!r} disagrees with {_DERIVATIVE_PC_ENV}={override!r}: "
            "the caller and the arm-level override name different preconditioners, and "
            "neither wins silently"
        )
    return requested or override or fo_spellings_from_template(template_dir)[_DERIVATIVE_PC_KEY]


#: The per-state linearization store's spelling: the second per-backend argument spelling, resolved
#: here exactly as the derivative PC is
_LIN_RETENTION_KEY = "fo_linearization_retention"
_LIN_RETENTION_ENV = "JAXMALI_FO_LINEARIZATION_RETENTION"


def linearization_retention_for_case(template_dir: str, requested: "str | None" = None) -> str:
    """The one resolver of `fo_linearization_retention`.

    How many of the forward's linearizations the FO backend holds (`single` | `per_state`). A
    per-backend argument (`FOBackend(linearization_retention=)`, carried to `FOSolveContext` and to
    the served workers with the build), never process state. Resolved once, where the case is read:
    ``requested`` (the caller's: `inversion.study.BackendConfig`, which the driver fills from
    `linearization_retention_for`, the composition's default), then the declared arm-level override
    ``JAXMALI_FO_LINEARIZATION_RETENTION``, then the case's ``namelist.jaxmali``, then the table
    default (`single`). A caller's value that disagrees with a set override raises; an unknown value
    raises at every rung.

    Args:
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The linearization retention's spelling.

    Raises:
        ValueError: If ``requested`` disagrees with a set override, or a value is not a declared
            spelling.
    """
    from jaxmali.core.config import fo_spellings_from_template
    from jaxmali.core.variants import FO_SPELLINGS

    values = tuple(FO_SPELLINGS[_LIN_RETENTION_KEY]["values"])
    override = os.environ.get(_LIN_RETENTION_ENV, "")
    for where, v in (("linearization_retention", requested), (_LIN_RETENTION_ENV, override)):
        if v and v not in values:
            raise ValueError(f"{where}={v!r}: not one of {values}")
    if requested and override and requested != override:
        raise ValueError(
            f"linearization_retention={requested!r} disagrees with {_LIN_RETENTION_ENV}="
            f"{override!r}: the caller and the arm-level override name different stores, "
            "and neither wins silently"
        )
    return requested or override or fo_spellings_from_template(template_dir)[_LIN_RETENTION_KEY]


_LIN_HELD_KEY = "fo_linearization_held"
_LIN_HELD_ENV = "JAXMALI_FO_LIN_HELD"
_LIN_SCOPE_KEY = "fo_linearization_scope"
_LIN_SCOPE_ENV = "JAXMALI_FO_LIN_SCOPE"


def _argument_spelling_for_case(
    key: str, env: str, arg: str, template_dir: str, requested: "str | None"
) -> str:
    """The one resolver's order for a per-backend argument spelling.

    The one resolver's order for a per-backend argument spelling (the shape
    `linearization_retention_for_case` states): the caller's value, then the declared arm-level
    override ``env``, then the case's ``namelist.jaxmali``, then the table default. A caller's value
    that disagrees with a set override raises, an unknown value at any rung raises, and nothing
    falls back to a nearest match.

    Args:
        key: The spelling's key in ``FO_SPELLINGS``.
        env: The declared arm-level override's environment variable.
        arg: The argument's name, for the refusal.
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The spelling.

    Raises:
        ValueError: If ``requested`` disagrees with a set override, or a value is not a declared
            spelling.
    """
    from jaxmali.core.config import fo_spellings_from_template
    from jaxmali.core.variants import FO_SPELLINGS

    values = tuple(FO_SPELLINGS[key]["values"])
    override = os.environ.get(env, "")
    for where, v in ((arg, requested), (env, override)):
        if v and v not in values:
            raise ValueError(f"{where}={v!r}: not one of {values}")
    if requested and override and requested != override:
        raise ValueError(
            f"{arg}={requested!r} disagrees with {env}={override!r}: the caller and the "
            "arm-level override name different configurations, and neither wins silently"
        )
    return requested or override or fo_spellings_from_template(template_dir)[key]


def linearization_held_for_case(template_dir: str, requested: "str | None" = None) -> str:
    """The one resolver of `fo_linearization_held`.

    Which components a per-state entry holds (`all` | `no_fields` | `no_fields_construct` |
    `operator` | `jacobian` | `none`), a per-backend argument refining `fo_linearization_retention`,
    resolved as it is.

    Args:
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The held set's spelling.
    """
    return _argument_spelling_for_case(
        _LIN_HELD_KEY, _LIN_HELD_ENV, "linearization_held", template_dir, requested
    )


def linearization_scope_for_case(template_dir: str, requested: "str | None" = None) -> str:
    """The one resolver of `fo_linearization_scope`.

    Which controls' entries the store keeps (`all` | `control`), a per-backend argument.

    Args:
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The store scope's spelling.
    """
    return _argument_spelling_for_case(
        _LIN_SCOPE_KEY, _LIN_SCOPE_ENV, "linearization_scope", template_dir, requested
    )


_CAPACITY_KEY = "fo_capacity"
_CAPACITY_ENV = "JAXMALI_FO_CAPACITY"


def capacity_for_case(template_dir: str, requested: "str | None" = None) -> str:
    """The one resolver of `fo_capacity`.

    The fixed capacity's vertex set the backend's static is built with (`one_ring`: the file state's
    dynamic vertices plus their one-ring; `mesh`: every vertex, the superset no evolution can
    leave), a per-backend argument (`FOBackend(capacity=)` → `fo_static`), resolved as the other
    four are: the caller, the declared `JAXMALI_FO_CAPACITY`, the case's `namelist.jaxmali`, the
    table default; a disagreement raises.

    Args:
        template_dir: The case directory.
        requested: The caller's value, or None to resolve it.

    Returns:
        The capacity's spelling.
    """
    return _argument_spelling_for_case(
        _CAPACITY_KEY, _CAPACITY_ENV, "capacity", template_dir, requested
    )


#: The linear solves' tolerance's declared arm-level override, read in `adjoint_rtol_for_case` and
#: nowhere else
_ADJOINT_RTOL_ENV = "JAXMALI_FO_ADJOINT_RTOL"


def adjoint_rtol_for_case(requested: "float | None" = None) -> "float | None":
    """The derivative linear solves' tolerance for a case.

    The one resolver of the derivative linear solves' tolerance, `adjoint_rtol`, on the true
    residual of the tangent, adjoint and HVP solves.

    A per-backend argument (`FOBackend(adjoint_rtol=)`, forwarded to every context and carried to
    the served workers by the build), resolved here once, as :func:`derivative_pc_for_case` resolves
    the preconditioner:

    1. ``requested``: the caller's value (`inversion.study.BackendConfig`, the driver's
       ``--adjoint-rtol``);
    2. ``JAXMALI_FO_ADJOINT_RTOL``: the declared arm-level override, kept so a banked launcher still
       means what it meant;
    3. ``None``: the context's own default (1e-9), every banked derivative's operator.

    A caller's value that disagrees with a set override raises (neither wins silently), and a value
    outside (0, 1) raises at either rung. Unlike the preconditioner, a tolerance changes what the
    operator is, so no case file and no table default can move it: a value arrives only from the
    caller or the declared override.

    Args:
        requested: The caller's value, or None to resolve it.

    Returns:
        The tolerance, or None for the context's own default.

    Raises:
        ValueError: If ``requested`` disagrees with a set override, or a value is outside (0, 1).
    """

    def _parse(where: str, v: "float | str | None") -> "float | None":
        if v is None or v == "":
            return None
        x = float(v)
        if not (0.0 < x < 1.0):
            raise ValueError(f"{where}={v!r}: a linear-solve tolerance lies in (0, 1)")
        return x

    caller = _parse("adjoint_rtol", requested)
    override = _parse(_ADJOINT_RTOL_ENV, os.environ.get(_ADJOINT_RTOL_ENV))
    if caller is not None and override is not None and caller != override:
        raise ValueError(
            f"adjoint_rtol={caller!r} disagrees with {_ADJOINT_RTOL_ENV}={override!r}: the "
            "caller and the arm-level override name different operators, and neither wins "
            "silently"
        )
    return caller if caller is not None else override


def _grounded_friction(
    template_dir: str, config: "Config | None", backend: "FOBackend"
) -> "Callable[..., jax.Array]":
    """``friction.grounded_ice_friction_flux`` bound to the case's densities and sea level.

    ``friction.grounded_ice_friction_flux`` bound to the case's densities and sea level (its
    ``Config``; the case's own when ``config`` is None) and to the FO head's bed
    (``FOStatic.bed_file``, the bed the solve runs on: no control moves it,
    ``solver/base.CONTROL_TO_SOLVER_FIELD``): MALI's ``li_basal_friction`` mask. A backend without a
    static (the core baseline capture's stub) gets the same bed read from the case's grid.

    Args:
        template_dir: The case directory.
        config: The case's configuration, or None for the case's own.
        backend: The FO backend.

    Returns:
        The bound law.
    """
    import functools

    import numpy as np

    from jaxmali.core.config import case_config_from_template
    from jaxmali.parameterizations.extent import bed_topography_from_grid
    from jaxmali.parameterizations.friction import grounded_ice_friction_flux

    cfg = case_config_from_template(template_dir) if config is None else config
    st = getattr(backend, "static", None)
    bed = (
        bed_topography_from_grid(os.path.join(template_dir, "landice_grid.nc"))
        if st is None
        else st.bed_file
    )
    return functools.partial(
        grounded_ice_friction_flux,
        bed_topography=np.asarray(bed, dtype=np.float64),
        rho_ice=float(cfg.rho_ice),
        rho_ocean=float(cfg.rho_ocean),
        sea_level=float(cfg.sea_level),
    )


def fast_ice_limit(
    template_dir: str, config: "Config | None", backend: "FOBackend | None" = None
) -> "Callable[..., tuple]":
    """The velocity cap bound to the case's edge projection and limit.

    ``velocity_cap.limit_fast_ice`` bound to the case's edge projection and its
    ``config_unrealistic_velocity``. The nodal → edge projection is the FO head's own
    (``backend.interp``, read by ``mesh/io.edge_projection_from_file``), on the file's edges, with
    ``mesh/io.file_edge_map`` naming each mesh edge's row; without a backend that holds one (the SIA
    arm, the core baseline capture's stub) the same projection is read from the case's grid file.
    The edges' two cells are the mesh's own ``cells_on_edge``, which the wrapper passes per call.
    The law uses the projection and the layer fractions only inside ratios. ``config=None`` takes
    the Config default, MALI's Registry value, since that is what MALI applies to a namelist that
    omits the option.

    The projection is the head's own arrays, not a copy, which would hold it twice on rank 0.
    Contiguous whole arrays cost the scan's call nothing; column views would be converted to device
    buffers at every call.

    Args:
        template_dir: The case directory.
        config: The case's configuration, or None for the Config default.
        backend: The FO backend, or None to read the projection from the grid.

    Returns:
        The bound cap.
    """
    import functools

    import numpy as np

    from jaxmali.core.config import Config
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.mesh.io import edge_projection_from_file, file_edge_map, layer_fractions_from_grid
    from jaxmali.parameterizations.velocity_cap import limit_fast_ice

    grid = os.path.join(template_dir, "landice_grid.nc")
    it = getattr(backend, "interp", None)
    if it is None:
        it = edge_projection_from_file(grid)
    cap_ms = (
        cast("float", Config.__dataclass_fields__["unrealistic_velocity"].default)
        if config is None
        else float(config.unrealistic_velocity)
    )
    return functools.partial(
        limit_fast_ice,
        # `ascontiguousarray` returns the head's array itself when it is contiguous
        edge_interp=type(it)(*(np.ascontiguousarray(a) for a in it)),
        edge_rows=np.asarray(file_edge_map(grid), dtype=np.int32),
        layer_fractions=np.asarray(layer_fractions_from_grid(grid), dtype=np.float64),
        cap=cap_ms * SECONDS_PER_YEAR,
    )


class SolverBinding(NamedTuple):
    """What a backend gives the model.

    The four things composition needs and nothing about which backend produced them.

    ``process`` is the composable ``Process`` (``model.compose(solver=…)``); ``solver`` is the
    ``VelocitySolver`` behind it, kept because a caller owns its lifetime (``close()``) and its
    instrumentation (``solve_log``); ``seed`` initialises ``state0.solver_seed`` and is the
    backend's decision, not the model's; ``params`` is the per-solve dict the process closed over,
    exposed because the adapter's convention data lives in it.
    """

    process: Any
    solver: Any
    seed: "tuple | None"
    params: dict


def _fo_velocity(
    adjoint_rtol: "float | None",
    capacity: "str | None",
    config: "Config | None",
    derivative_elem_block: "int | None",
    derivative_pc: "str | None",
    linearization_held: "str | None",
    linearization_retention: "str | None",
    linearization_scope: "str | None",
    node_kind: "str",
    nonconvergence_error: "bool | None",
    template_dir: "str",
    thermal: "bool",
) -> "tuple[FOBackend, dict[Any, Any], tuple[Any, ...], FOSolver, Callable[..., ModelState]]":
    """The FO backend and its bound velocity process, configured from the case.

    Args:
        adjoint_rtol: The derivative linear solves' tolerance, or None to resolve it.
        capacity: The static's fixed-capacity vertex set, or None to resolve it.
        config: The case's configuration, or None.
        derivative_elem_block: The element block the derivative kernels walk, or None for the
            forward's.
        derivative_pc: The derivative preconditioner, or None to resolve it.
        linearization_held: The per-state store's held set, or None to resolve it.
        linearization_retention: The linearization retention, or None to resolve it.
        linearization_scope: The per-state store's scope, or None to resolve it.
        node_kind: The FO head's seam node: ``'custom_vjp'`` or ``'primitive'``.
        nonconvergence_error: Whether a nonconverged FO solve raises, or None for the case's.
        template_dir: The case directory.
        thermal: Whether the case runs a thermal solver.

    Returns:
        ``backend``, the FO backend; ``params``, the case's parameters, the solver's; ``seed``, the
        first solve's seed; ``solver``, the FO solver; ``vel``, the velocity process.
    """
    from jaxmali.core.config import (
        fo_modes_from_template,
        fo_petsc_options_from_template,
        fo_spellings_from_template,
    )
    from jaxmali.solver.base import limited_velocity_process, params_from_controls, velocity_process
    from jaxmali.solver.fo.assembly import apply_fo_modes
    from jaxmali.solver.fo.head import FOBackend, FOSolver, fo_forward_thermal_velocity_process
    from jaxmali.solver.fo.solve import set_active_spellings

    modes = fo_modes_from_template(template_dir)
    # The derivative spellings are the case's too, installed here for the reason the modes and
    # the PETSc options are read here: the backend's own configuration is the factory's. They
    # must be active before `FOBackend` builds anything, because `_sweep_kernels` keys its memo
    # on the resolved pair. An absent file resolves to the shipping (fast) spellings, as an
    # absent file resolves the modes to their defaults; unlike the modes there is no
    # completeness refusal, because a spelling changes no physics and a fidelity case has no
    # business stating one (see `FO_SPELLINGS`' own note).
    #
    # Except the derivative preconditioner and the per-state store's spelling: per-backend
    # arguments, each resolved once below and handed to the backend; `set_active_spellings`
    # refuses both keys.
    _spellings = fo_spellings_from_template(template_dir)
    _spellings.pop(_DERIVATIVE_PC_KEY, None)
    _spellings.pop(_LIN_RETENTION_KEY, None)
    _spellings.pop(_LIN_HELD_KEY, None)  # the third and fourth arguments
    _spellings.pop(_LIN_SCOPE_KEY, None)
    _spellings.pop(_CAPACITY_KEY, None)  # the fifth, the static's
    set_active_spellings(_spellings)
    # A probe instrument, not a configuration channel: `JAXMALI_FO_NORM_F_TOL` overrides the
    # deck's NOX Test 0 (1e-5) on the FO arm so a restart probe can ask whether a divergence
    # lives inside the Newton stopping ball. The run writes `fo tolerance override:` into the
    # arm's meta; unset, the backend takes the deck's own value.
    _tol_override = os.environ.get("JAXMALI_FO_NORM_F_TOL")
    # The adjoint tolerance: `adjoint_rtol` (1e-9 on the true transpose residual) serves the
    # tangent, the adjoint and the HVP's solves, two linear solves of every Hessian-vector
    # product. Resolved once by `adjoint_rtol_for_case` (the caller, then the declared
    # `JAXMALI_FO_ADJOINT_RTOL`); unset, the context keeps its own 1e-9. A looser tolerance
    # changes what the operator is, so it is the caller's decision on an arm, never a default
    # here.
    backend = FOBackend(
        template_dir,
        norm_f_scaled_tol=None if not _tol_override else float(_tol_override),
        adjoint_rtol=adjoint_rtol_for_case(adjoint_rtol),
        petsc_options={
            **PRODUCTION_MONITORS,
            **fo_petsc_options_from_template(template_dir),
        },
        derivative_pc=derivative_pc_for_case(template_dir, derivative_pc),
        derivative_elem_block=0 if derivative_elem_block is None else derivative_elem_block,
        linearization_retention=linearization_retention_for_case(
            template_dir, linearization_retention
        ),
        linearization_held=linearization_held_for_case(template_dir, linearization_held),
        linearization_scope=linearization_scope_for_case(template_dir, linearization_scope),
        capacity=capacity_for_case(template_dir, capacity),
        nonconvergence_error=nonconvergence_error,
    )
    backend.static = apply_fo_modes(backend.static, modes)
    solver = FOSolver(backend, node_kind=node_kind)
    # The seed is backend-owned and caller-threaded.
    seed = solver.initial_seed()
    params: dict = {}
    # The controls reach the solve: both FO arms bind `Controls.mu_friction` to the node's
    # traced `muFriction` through the one definition in `solver/base.py`, so
    # `Model.run(controls=…)` differentiates the same process a forward run steps.
    # `controls=None` is the plain node.
    if thermal:
        vel = fo_forward_thermal_velocity_process(solver, params)
    else:
        vel = velocity_process(lambda m, s, c: solver.solve(m, s, params_from_controls(params, c)))
    # MALI's post-solve velocity cap, the default: `li_velocity_solve` applies `limit_fast_ice`
    # after every external solve, before the CFL is read (mpas_li_velocity.F:646). Downstream of
    # the node: the node's operators are untouched and JAX differentiates the cap like any
    # closure. Bitwise where no cell exceeds the threshold. `none`, a declared departure, leaves
    # the process unwrapped.
    if modes["velocity_cap_rule"] == "limit_fast_ice":
        vel = limited_velocity_process(vel, fast_ice_limit(template_dir, config, backend))
    return backend, params, seed, solver, vel


def solver_from_case(
    kind: "str | None",
    *,
    template_dir: str = "",
    grid_path: str = "",
    thermal: bool = False,
    rho_ice: float = 0.0,
    config: "Config | None" = None,
    node_kind: str = DEFAULT_NODE_KIND,
    derivative_pc: "str | None" = None,
    adjoint_rtol: "float | None" = None,
    derivative_elem_block: "int | None" = None,
    linearization_retention: "str | None" = None,
    linearization_held: "str | None" = None,
    linearization_scope: "str | None" = None,
    capacity: "str | None" = None,  # the static's fixed-capacity vertex set
    nonconvergence_error: "bool | None" = None,  # the FO backend's; None the case's
) -> SolverBinding:
    """The one place a backend name is turned into something the model can run.

    ``kind=None`` is the identity velocity (the carried ``u_edge``, 0 solves), which the 0-solve
    probes and the config-coverage rows use. It is an arm of this dispatch rather than a caller's
    special case, because "which velocity does this model use" is one question with three answers.

    ``sia`` is the arm that shows the dispatch is keyed on the protocol. It has no backend, no seam
    and no adapter: ``SIASolver`` is a traced function behind ``base.py``'s ``VelocitySolver``, so
    the binding it returns carries ``seed=None`` and a solver with no lifetime to close. Its
    ``params`` are the case's own: ``sia_geometry_from_grid(grid_path)``,
    ``layerThicknessFractions`` and ``bedTopography`` from the grid, and
    ``flow_param_a_calculation`` / ``default_flow_param_a`` / ``dynamic_thickness`` / ``rho_ice`` /
    ``rho_ocean`` / ``flow_law_exponent`` from ``Config``, so the law name reaching the solve comes
    from the namelist.

    ``node_kind`` selects the FO head's seam node: ``"custom_vjp"``, the default and every banked
    run's, or ``"primitive"``, the additive family that carries forward mode. It is not a physical
    configuration and cannot change a trajectory: the two node kinds' forward and transpose are the
    same host calls with the same arguments, measured bitwise. It is an argument rather than an
    environment variable because a caller asking for ``jax.jvp`` of the production composition has
    to say so, and the one place a case becomes a running solver is this function.

    The FO backend's per-backend arguments; every other backend refuses the first six:

    - ``derivative_pc``: the derivative preconditioner (`fo_derivative_preconditioner`); ``None``
      lets :func:`derivative_pc_for_case` resolve it (the declared override, the case, the table
      default). A performance choice: ``own`` and ``shared`` solve the same systems to the same
      tolerance.
    - ``adjoint_rtol``: the derivative linear solves' tolerance; ``None`` lets
      :func:`adjoint_rtol_for_case` resolve it (the declared override, else the context's own 1e-9).
    - ``derivative_elem_block``: the element block the derivative θ-kernels walk the element axis
      in; ``None`` inherits the forward's `ELEM_BLOCK` (the kernels built exactly as before). A
      performance choice gated bitwise, so no case file and no override moves it.
    - ``linearization_retention``: how many of the forward's linearizations the backend holds
      (`fo_linearization_retention`: `single`, one; or `per_state`, one per visited state, served on
      a revisit with only the geometry and S recomputed); ``None`` lets
      :func:`linearization_retention_for_case` resolve it. A performance choice gated bitwise at
      np=1.
    - ``linearization_held`` and ``linearization_scope``: refinements of the per-state store,
      resolved by their own resolvers as ``linearization_retention`` is.
    - ``capacity`` (the static's fixed-capacity vertex set, :func:`capacity_for_case`) and
      ``nonconvergence_error`` (None takes the case's) reach the FO backend alone; another arm does
      not read them.

    Args:
        kind: The backend: None (the identity velocity), ``'fo'`` or ``'sia'``.
        template_dir: The case directory.
        grid_path: The case's MPAS grid file.
        thermal: Whether the case runs a thermal solver.
        rho_ice: Accepted and read by no arm.
        config: The case's configuration, or None.
        node_kind: The FO head's seam node: ``'custom_vjp'`` or ``'primitive'``.
        derivative_pc: The derivative preconditioner, or None to resolve it.
        adjoint_rtol: The derivative linear solves' tolerance, or None to resolve it.
        derivative_elem_block: The element block the derivative kernels walk, or None for the
            forward's.
        linearization_retention: The linearization retention, or None to resolve it.
        linearization_held: The per-state store's held set, or None to resolve it.
        linearization_scope: The per-state store's scope, or None to resolve it.
        capacity: The static's fixed-capacity vertex set, or None to resolve it.
        nonconvergence_error: Whether a nonconverged FO solve raises, or None for the case's.

    Returns:
        The binding.

    Raises:
        ValueError: If a spelling is not a declared one.
        SolverRefusal: If the SIA backend is asked for a derivative it refuses.
        NotImplementedError: If the backend is unknown, the SIA case lacks an option, or another
            backend is given an FO argument.
    """
    from jaxmali.solver.base import grounded_friction_process, velocity_process

    _refuse_fo_derivative_options(
        derivative_elem_block,
        derivative_pc,
        kind,
        linearization_held,
        linearization_retention,
        linearization_scope,
    )
    if adjoint_rtol is not None and kind != "fo":
        raise NotImplementedError(
            f"adjoint_rtol={adjoint_rtol!r} is the FO backend's derivative linear-solve "
            f"tolerance; backend {kind!r} has none to select"
        )

    if kind == "sia" and template_dir:
        # The front variants and MALI's velocity cap are the FO backend's: the SIA arm solves on
        # its own dynamic set and cannot honour them, so a case selecting one is refused.
        _refuse_front_variants_on_sia(template_dir)

    if kind is None:
        identity = velocity_process(lambda m, s, c: s.u_edge)
        # no solve, so no masks to hold in an SSP-RK stage
        cast("Any", identity).stage_masks = "none"
        return SolverBinding(identity, None, None, {})

    if kind == "fo":
        # The mode set's completeness is the case contract and is checked by `Model.from_case`, not
        # here: it must fire on every backend including the identity arm, which never reaches this
        # branch.
        backend, params, seed, solver, vel = _fo_velocity(
            adjoint_rtol,
            capacity,
            config,
            derivative_elem_block,
            derivative_pc,
            linearization_held,
            linearization_retention,
            linearization_scope,
            node_kind,
            nonconvergence_error,
            template_dir,
            thermal,
        )
        # And then `li_basal_friction`: the thermal arm's basal friction flux on grounded ice only,
        # by the cell mask of the state solved at (mpas_li_velocity.F:677); the head's nodal product
        # is nonzero wherever Albany's traction is, a margin neighbour on bare land and a cell
        # Albany grounds while MALI's mask floats it included
        if thermal:
            vel = grounded_friction_process(vel, _grounded_friction(template_dir, config, backend))
        return SolverBinding(vel, solver, seed, params)

    if node_kind != DEFAULT_NODE_KIND:
        raise NotImplementedError(
            f"node_kind={node_kind!r} is the FO head's seam node; backend "
            f"{kind!r} carries only the default `custom_vjp` node. The MALI seam's "
            "forward-mode node is refused"
        )

    if kind == "sia":
        # The arm with no seam. Nothing is imported from an adapter, nothing is
        # constructed on a host, and there is no backend object: the whole solver
        # is a traced function over the mesh, so `SolverBinding.solver` satisfies
        # the Protocol with `seed=None` and no lifetime to close.
        from jaxmali.mesh.io import layer_fractions_from_grid
        from jaxmali.parameterizations.extent import bed_topography_from_grid
        from jaxmali.solver.sia import SIASolver, sia_geometry_from_grid

        for opt, val in (
            ("config_velocity_solver", getattr(config, "velocity_solver", "")),
            ("config_flowParamA_calculation", getattr(config, "flow_param_a_calculation", "")),
        ):
            if not val:
                raise NotImplementedError(
                    f"the SIA backend needs {opt}, which this case's Config does not "
                    "carry. An empty value means the namelist did not say; there is "
                    "no default, because the value decides the rheology"
                )
        sia_solver = SIASolver(sia_geometry_from_grid(grid_path))
        # The physics configuration, from the case. `SIASolver`'s docstring names exactly this set;
        # every entry is a `Config` field read from `namelist.landice`, so a hard-coded law string
        # cannot reach the solve.
        params = {
            "layer_thickness_fractions": layer_fractions_from_grid(grid_path),
            "bed_topography": bed_topography_from_grid(grid_path),
            "flow_param_a_calculation": cast("Config", config).flow_param_a_calculation,
            "default_flow_param_a": cast("Config", config).default_flow_param_a,
            "dynamic_thickness": cast("Config", config).dynamic_thickness,
            "rho_ice": cast("Config", config).rho_ice,
            "rho_ocean": cast("Config", config).rho_ocean,
            "flow_law_exponent": cast("Config", config).flow_law_exponent,
        }
        return SolverBinding(
            velocity_process(lambda m, s, c: sia_solver.solve(m, s, params)),
            sia_solver,
            None,
            params,
        )

    raise NotImplementedError(f"backend must be None (identity), 'fo' or 'sia', got {kind!r}")


def _refuse_fo_derivative_options(
    derivative_elem_block: "int | None",
    derivative_pc: "str | None",
    kind: "str | None",
    linearization_held: "str | None",
    linearization_retention: "str | None",
    linearization_scope: "str | None",
) -> "None":
    """Refuse the FO backend's derivative and linearization options on another backend.

    Args:
        derivative_elem_block: The element block the derivative kernels walk, or None for the
            forward's.
        derivative_pc: The derivative preconditioner, or None to resolve it.
        kind: The backend: None (the identity velocity), ``'fo'`` or ``'sia'``.
        linearization_held: The per-state store's held set, or None to resolve it.
        linearization_retention: The linearization retention, or None to resolve it.
        linearization_scope: The per-state store's scope, or None to resolve it.

    Raises:
        NotImplementedError: If a derivative or linearization option is given for a backend other
            than the FO's.
    """
    if derivative_pc is not None and kind != "fo":
        raise NotImplementedError(
            f"derivative_pc={derivative_pc!r} is the FO backend's derivative preconditioner; "
            f"backend {kind!r} has none to select"
        )
    if derivative_elem_block is not None and kind != "fo":
        raise NotImplementedError(
            f"derivative_elem_block={derivative_elem_block!r} is the FO backend's derivative "
            f"kernels' element block; backend {kind!r} has none to select"
        )
    if linearization_retention is not None and kind != "fo":
        raise NotImplementedError(
            f"linearization_retention={linearization_retention!r} is the FO backend's "
            f"per-state linearization store; backend {kind!r} has none to select"
        )
    for _n, _v in (
        ("linearization_held", linearization_held),
        ("linearization_scope", linearization_scope),
    ):
        if _v is not None and kind != "fo":
            raise NotImplementedError(
                f"{_n}={_v!r} refines the FO backend's per-state linearization store; "
                f"backend {kind!r} has none to select"
            )


def _refuse_front_variants_on_sia(
    template_dir: "str",
) -> "None":
    """Refuse the case's front and velocity-cap variants on the SIA arm.

    Args:
        template_dir: The case directory.

    Raises:
        SolverRefusal: If the case selects a front variant or the fast-ice velocity cap.
    """
    from jaxmali.core.config import fo_modes_from_template

    _m = fo_modes_from_template(template_dir)
    _on = {
        k: name
        for k, name in (
            ("fed_tip_rule", "front_fed_tip_ceiling"),
            ("free_component_rule", "front_free_component_out_of_solve"),
            ("velocity_cap_rule", "velocity_cap_limit_fast_ice"),
        )
        if _m[k] != "none"
    }
    if _on:
        from jaxmali.solver.capabilities import Refusal, SolverRefusal

        raise SolverRefusal(
            f"sia:{','.join(_on)}",
            Refusal(
                cause=(
                    f"the case selects {sorted(_on)} (namelist.jaxmali); the SIA arm solves "
                    "on its own dynamic set and cannot honour a front variant, and threads "
                    "no cell × interface velocity for MALI's cap to read"
                ),
                receipt="the SIA arm (solver/sia.py)",
            ),
        )


def store_bounds_line() -> str:
    """The stores' bounds [MB], as the run's meta records them.

    Returns:
        The line.
    """
    from jaxmali.solver.fo import head as _hd
    from jaxmali.solver.fo import solve as _sv

    return (
        f"{STORE_BOUNDS_MARKER} u_store={_hd.U_STORE_MB:g} "
        f"tangent_stash={_hd.TANGENT_STASH_MB:g} jac_store={_sv.jacobian_store_mb():g} "
        f"lin_store={_sv.linearization_store_mb():g}"
    )


def operator_configuration(
    node_kind: str,
    *,
    derivative_pc: str,
    adjoint_rtol: "float | None" = None,
    derivative_elem_block: int = 0,
    linearization_retention: "str | None" = None,
    linearization_held: "str | None" = None,
    linearization_scope: "str | None" = None,
    capacity: "str | None" = None,  # the static's fixed-capacity vertex set
) -> dict:
    """The seam node kind and every FO derivative spelling the process resolved.

    ``{key: value}``: the seam node kind and every FO derivative spelling as the process resolved
    it (`solve.active_spellings`, the one resolver `meta.txt`, the probes and the gates all read).
    Called after the backend is built, because the case's own `namelist.jaxmali` is installed by the
    factory and a value read before that is the table default, not the arm's.

    ``derivative_pc`` is the backend's (`FOBackend.derivative_pc`): a per-backend argument is not
    process state, so the line records what the context was built with, under the same key, so every
    banked arm's line still compares key for key. ``adjoint_rtol`` likewise: the value the backend
    was built with, ``None`` meaning the context's own default. ``derivative_elem_block`` likewise,
    recorded as the block the kernels walk: 0 is the forward's `ELEM_BLOCK`, so two arms that ran
    the same kernels carry the same value.

    Args:
        node_kind: The seam node's kind.
        derivative_pc: The backend's derivative preconditioner.
        adjoint_rtol: The backend's derivative tolerance, or None for the context's own.
        derivative_elem_block: The block the derivative kernels walk, 0 for the forward's.
        linearization_retention: The backend's linearization retention, or None.
        linearization_held: The per-state store's held set, or None.
        linearization_scope: The per-state store's scope, or None.
        capacity: The static's fixed-capacity vertex set, or None.

    Returns:
        ``{key: value}``: the node kind and every FO derivative spelling.

    Raises:
        ValueError: If a spelling is not a declared one.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo.solve import active_spellings

    out = {"node_kind": str(node_kind)}
    out.update({str(k): str(v) for k, v in active_spellings().items()})
    if derivative_pc not in FO_SPELLINGS["fo_derivative_preconditioner"]["values"]:
        raise ValueError(f"derivative_pc={derivative_pc!r} is not a declared spelling")
    out["fo_derivative_preconditioner"] = str(derivative_pc)
    # the per-state linearization store's spelling, the backend's (its argument, as `derivative_pc`
    # is); unset, the table default: the constant, never the environment
    _lr = FO_SPELLINGS["fo_linearization_retention"]
    _lin = _lr["default"] if linearization_retention is None else linearization_retention
    if _lin not in _lr["values"]:
        raise ValueError(f"linearization_retention={_lin!r} is not a declared spelling")
    out["fo_linearization_retention"] = str(_lin)
    # the held set and the scope, the backend's arguments as `derivative_pc` is; unset, the table
    # default: the constant, never the environment
    for _key, _given in (
        ("fo_linearization_held", linearization_held),
        ("fo_linearization_scope", linearization_scope),
        ("fo_capacity", capacity),  # the fifth argument, the static's
    ):
        _spec = FO_SPELLINGS[_key]
        _v = _spec["default"] if _given is None else _given
        if _v not in _spec["values"]:
            raise ValueError(f"{_key}={_v!r} is not a declared spelling")
        out[_key] = str(_v)
    # The linear solves' tolerance is part of the configuration: a value, not a spelling, so it is
    # not in `FO_SPELLINGS`, and it is enumerated here for the same reason the spellings are: two
    # arms differing only in it must not carry identical metas. The backend's, as built: the
    # factory's resolver read the caller and the declared override once; unset, the context's own
    # default, read off its signature (one definition, not a copy).
    import inspect

    from jaxmali.solver.fo.solve import FOSolveContext

    _default = inspect.signature(FOSolveContext.__init__).parameters["adjoint_rtol"].default
    out["fo_adjoint_rtol"] = f"{float(_default if adjoint_rtol is None else adjoint_rtol):g}"
    from jaxmali.solver.fo.assembly import ELEM_BLOCK
    from jaxmali.solver.fo.solve import banked_block_kw

    # the block the kernels walk: the caller's, else what inherit resolves to
    out["fo_derivative_elem_block"] = str(
        int(derivative_elem_block)
        if derivative_elem_block
        else banked_block_kw().get("elem_block", ELEM_BLOCK)
    )
    return out


def diss_budget_mb() -> int:
    """The heating export's effective peak budget [MB].

    The heating export's effective peak budget, MB, recorded in every arm's meta because a
    verdict can turn on it.

    Returns:
        The budget [MB].
    """
    from jaxmali.solver.fo.assembly import DISSIPATION_PEAK_BYTES

    return DISSIPATION_PEAK_BYTES // 1_000_000


def active_spelling(key: str) -> str:
    """The derivative spelling a run actually used, through the one resolver.

    Args:
        key: The spelling's key.

    Returns:
        The spelling, empty where the run resolved none.
    """
    from jaxmali.solver.fo.solve import active_spellings

    return str(active_spellings().get(key, ""))


def serve_fo(out_dir: str, worker_ledger: str) -> int:
    """A worker rank's whole program.

    Its XLA:CPU pool sized, the compilation cache keyed on it (this rank compiles the three FO
    kernels itself), then the serve loop until rank 0 releases it. It builds no model and reads no
    case (the `build` command carries the grid and the solver options), and it writes its `VmHWM`
    after every command, so the run's peak-memory record reads a current file for every rank.

    The pool is formed here too, and it is not an optimisation. A worker compiles its own
    executables, so a worker that skipped this would keep the SMT-sibling pool exactly where the
    Jacobian kernels run, and, because the cache directory is keyed on the pool, would compile out
    of a different cache from rank 0's. The same width on every rank is also what makes the served
    trajectory bitwise: the parallelism sets the reduction order, and a rank's own partition is
    evaluated by that rank alone.

    ``worker_ledger`` is the script's `--worker-ledger` (the selector reads no flag).

    Args:
        out_dir: The run's output directory.
        worker_ledger: The script's ``--worker-ledger``.

    Returns:
        0 once rank 0 releases the worker.
    """
    from jaxmali.runtime import configure_compilation_cache
    from jaxmali.runtime.petsc import communicator
    from jaxmali.solver.fo.solve import serve_fo_workers

    size_xla_pool(runs_the_model=False)
    configure_compilation_cache()
    rank = communicator().getRank()
    os.makedirs(os.path.join(out_dir, "_rss"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "_ranks"), exist_ok=True)
    serve_fo_workers(
        hwm_file=os.path.join(out_dir, "_rss", f"rank{rank}.txt"),
        role_file=(
            os.path.join(out_dir, "_ranks", f"rank{rank}.json") if worker_ledger == "on" else None
        ),
    )
    return 0


def backend_store_spelling(resolved: str, given: "str | None", backend_kind: str) -> "str | None":
    """The composition's store spelling for the backend the arm builds.

    ``resolved`` is `inversion.study.linearization_retention_for`'s answer, which is `single` for
    every composition but one and is never None; it names the FO backend's per-state store, which
    `solver.factory.solver_from_case` refuses on any other backend. So it reaches the factory for
    the FO backend, and for another backend only when the caller gave it (``given``), where the
    factory refuses it by name.

    Args:
        resolved: The composition's store spelling.
        given: The caller's spelling, or None.
        backend_kind: The backend the arm builds.

    Returns:
        The spelling the factory receives, or None.
    """
    return resolved if backend_kind == "fo" or given is not None else None
